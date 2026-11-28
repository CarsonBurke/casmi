"""Apply the v8 replacement gates against the exact frozen Physics-v5 slates."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.metric import grouped_rr
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import _family_grid
from scripts.specworld.replay_lattice_hybrid import IDENTITY, frozen_archive

W1_V5 = .41229196136232116
H1_V5 = .5757975159760873


def w1(data, held, seal):
    rows, bags = (require_digest(check_unsealed(held / name), seal["outputs"][name])
                  for name in ("w1.parquet", "w1-rr.parquet"))
    fitted = pl.scan_parquet(rows).select(*IDENTITY, "key", "formula", "is_true", "scan_count", v8=pl.col("physics"))
    base = pl.scan_parquet(frozen_archive(data, "w1")).select(*IDENTITY, "scan_count", v5=pl.col("physics"))
    guard = pl.scan_parquet(bags).filter("disjoint_1713").select("bag_id", "truth_formula")
    aligned = fitted.join(base, on=IDENTITY, validate="1:1")
    counts = [plan.select(pl.len()).collect().item() for plan in (fitted, base, aligned)]
    if counts != [351_632] * 3:
        raise ValueError("hybrid W1 changed the complete signed v5 drawing slate")
    joined = aligned.join(guard, on="bag_id", validate="m:1")
    if joined.select((pl.col("scan_count") != pl.col("scan_count_right")).any()).collect().item():
        raise ValueError("hybrid W1 differed in v5's physical acquisitions")
    same = (joined.filter(pl.col("formula") == pl.col("truth_formula"))
            .group_by("bag_id", "truth_formula", "key").agg(pl.col("v5", "v8").max(), pl.col("is_true").any())
            .filter(pl.col("is_true").any().over("bag_id") & (pl.len().over("bag_id") > 1))
            .sort("bag_id", "key").collect())
    starts = np.r_[0, np.flatnonzero(np.diff(same["bag_id"].to_numpy())) + 1]
    if len(starts) != 1181:
        raise ValueError("hybrid W1 lost competitive true-formula bags")
    label = same["is_true"].to_numpy()
    ross = [grouped_rr(starts, label, same[k].to_numpy()) for k in ("v5", "v8")]
    series = np.column_stack([*ross, ross[1] - ross[0]])
    family = same["truth_formula"].gather(starts).rank("dense").to_numpy().astype(np.int64) - 1
    n = len(starts)
    points, draws = _family_grid(series, family, [(np.arange(n), np.ones(n), 1.)], int(family.max()) + 1, 5000)
    if not np.isclose(points[0], W1_V5, rtol=0., atol=1e-12):
        raise ValueError("W1 control failed to reproduce signed v5 MRR")
    interval = np.quantile(draws, [.025, .975], axis=0).T
    return {name: {"value": float(value), "ci95": ci.tolist()}
            for name, value, ci in zip(("v5", "v8", "delta"), points, interval, strict=True)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--held", type=Path, required=True)
    cli.add_argument("--h1", type=Path, required=True)
    cli.add_argument("--h1-scores", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data, held, h1, out = (check_unsealed(p) for p in (args.data, args.held, args.h1, args.out))
    if out.exists():
        raise FileExistsError(out)
    panel = json.loads(check_unsealed(held / "report.json").read_text())
    h1_scope = json.loads(h1.read_text())
    h1_manifest = require_digest(check_unsealed(args.h1_scores / "manifest.json"), h1_scope["score"])
    if json.loads(h1_manifest.read_text())["checkpoint"] != panel["checkpoint"]:
        raise ValueError("held and fixed H1 gates use different hybrid checkpoints")
    h = h1_scope["report"]["plain"]["metrics"]
    if not np.isclose(h["v5_mrr25"]["estimate"], H1_V5, rtol=0., atol=1e-12) or h["v5_delta_recall"]["estimate"] != 0:
        raise ValueError("H1 challenger changed the frozen v5 control scope")
    w = w1(data, held, panel)
    swap = panel["swap_guard"]["physics"]
    gates = {"w1_same_formula": w["v8"]["value"] > W1_V5, "h1_k512": h["candidate_mrr25"]["estimate"] > H1_V5,
             "permutation": swap["table_perm_mrr_at_25"] <= .090, "rho": swap["median_rho"] <= .15}
    result = {"w1_same_formula": w, "h1_k512": h, "swap_guard": swap, "gates": gates,
              "pass": all(gates.values()), "panel": receipt.file_digest(held / "report.json"),
              "h1": receipt.file_digest(h1), "checkpoint": panel["checkpoint"]}
    receipt.write(out, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
