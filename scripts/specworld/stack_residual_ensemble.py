"""Stack Arm A's residual on ideate-system's fixed five-checkpoint Forward-v4 ensemble, on W1-200.

The residual was fitted on the stock Forward-v4.0 anchor. This read asks whether it adds over the ensemble
(`fwd_ens_ll`: the arithmetic mean of the stock and the four stock-recipe 75% endpoints' raw log-likelihoods,
docs/experiments/2026-11-28_ideate-system_forward-checkpoint-ensemble.md) or recovers the same variance. The
residual is applied unchanged, with its fitted anchor scale, to the ensemble mean: no weight is refitted on W1.
Each tape is checked against the digest the ensemble's receipt recorded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.metric import grouped_rr
from casmi.specworld.data import check_unsealed
from scripts.iso_unified.evaluate import paired

ENSEMBLE = Path("data/tmp/ideate_system_20261128/forward-checkpoint-ensemble.json")
LANE = Path("data/tmp/specworld_physics_v6_20261128/continuation-eval/w1.parquet")
ENDPOINTS = [Path(f"data/tmp/forward_data_scaling_20261128/stock75-fit{i}-score/w1.parquet") for i in range(4)]
CASES = Path("data/tmp/specreader_analog_20261128/near-first/final-cases")
DRAWS = 5000


def sealed(path: Path, inputs: dict) -> Path:
    digest = receipt.file_digest(path)
    if inputs[str(path.resolve())] != digest:
        raise ValueError(f"{path} differs from the ensemble receipt's input")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual", type=Path, required=True, help="w1-200-residual-epoch<N>.parquet")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = json.loads(check_unsealed(ENSEMBLE).read_text())["inputs"]
    keys = ["bag_id", "row"]
    rows = pl.read_parquet(check_unsealed(CASES / "w1.parquet")).join(
        pl.read_parquet(sealed(LANE, inputs), columns=[*keys, "cell_index", "formula", "forward_v4"]).cast(
            {"bag_id": pl.UInt32}), on=keys, how="left", validate="1:1")
    for i, path in enumerate(ENDPOINTS):
        tape = pl.read_parquet(sealed(path, inputs), columns=[*keys, "forward_v3_ll"])
        rows = rows.join(tape.rename({"forward_v3_ll": f"fit{i}"}), on=keys, how="left", validate="1:1")
    residual = pl.read_parquet(args.residual)
    rows = rows.join(residual.select(*keys, "cell_index", "residual"), on=[*keys, "cell_index"], how="left",
                     validate="1:1").sort(keys)
    if rows.null_count().sum_horizontal().item() or rows["bag_id"].n_unique() != 200:
        raise ValueError("W1-200 rows lack an ensemble or residual score")
    scale = float(residual["anchor_scale"].unique().item())

    ids = rows["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    truth, key = rows["is_true"].to_numpy(), rows["key"].to_numpy()
    families = rows["formula"].to_numpy()[starts]
    stock = rows["forward_v4"].to_numpy()
    ensemble = rows.select(pl.mean_horizontal("forward_v4", *(f"fit{i}" for i in range(4)))).to_series().to_numpy()
    res = rows["residual"].to_numpy()
    arms = {"stock": stock, "ensemble": ensemble, "stock+residual": scale * stock + res,
            "ensemble+residual": scale * ensemble + res}
    rr = {name: grouped_rr(starts, truth, score, key) for name, score in arms.items()}

    def delta(a, b):
        return paired(rr[a] - rr[b], families, draws=DRAWS)

    residual_gain, ensemble_gain = rr["stock+residual"] - rr["stock"], rr["ensemble"] - rr["stock"]
    stacked_gain = rr["ensemble+residual"] - rr["stock"]
    moved = (residual_gain != 0) | (ensemble_gain != 0)
    report = {
        "residual": receipt.file_digest(args.residual), "anchor_scale": scale, "bags": len(starts),
        "rows": len(rows), "mrr": {name: float(v.mean()) for name, v in rr.items()},
        "paired": {"ensemble-stock": delta("ensemble", "stock"),
                   "stock+residual-stock": delta("stock+residual", "stock"),
                   "ensemble+residual-ensemble": delta("ensemble+residual", "ensemble"),
                   "ensemble+residual-stock": delta("ensemble+residual", "stock")},
        # How much of the two separate gains survives stacking: 1 is additive, 0 is fully shared.
        "additivity": float(stacked_gain.mean() / (residual_gain.mean() + ensemble_gain.mean())),
        "bag_gain_correlation": float(np.corrcoef(residual_gain[moved], ensemble_gain[moved])[0, 1]),
        "first": {name: int(((v == 1) & (rr["stock"] < 1)).sum()) - int(((v < 1) & (rr["stock"] == 1)).sum())
                  for name, v in rr.items() if name != "stock"},
        "score_correlation": {"residual~ensemble-stock": float(np.corrcoef(res, ensemble - stock)[0, 1])},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
