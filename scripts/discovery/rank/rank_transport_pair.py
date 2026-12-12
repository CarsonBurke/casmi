"""Apply the rank stress to a future validated control and trial.

Use python -m scripts.discovery.rank_transport_pair CONTROL TRIAL.
The cumulative screen registers the pair before the diagnostic sees outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval import acquisition_replay, cumulative, deltas, screen, transfer
from casmi.eval.replay import require
from scripts.discovery import rank_transport as study
from scripts.discovery.target_premise_shift import INDICES, SCORES, decode_rr

FRAME = "tmp/redteam_20261208/panel/w1_frame.parquet"


def historical_ranks(data, exact):
    """Read only both anchor tapes and the signed identifier lookup."""
    files = {k: transfer.checked(data / k, deltas.SOURCES[k]) for k in (INDICES, FRAME, SCORES)}
    lookup = pl.read_parquet(files[INDICES], columns=["mol_id"]).with_row_index("qid")
    rows = (
        exact.select(pl.col("uid").str.split(":").list.get(1).cast(pl.Int64).alias("mol_id"))
        .join(lookup, on="mol_id", how="left", validate="1:1", maintain_order="left")
        .select("qid")
    )
    for file, name in ((FRAME, "W1"), (SCORES, "rr_score_oof")):
        anchor = pl.read_parquet(files[file], columns=["qid", name]).with_columns(
            pl.col("qid").cast(pl.UInt32)
        )
        rows = rows.join(anchor, on="qid", how="left", validate="1:1", maintain_order="left")
    require(len(rows) == 845 and not any(rows.null_count().row(0)), "unresolved rank reference")
    return {"W1": decode_rr(rows["W1"].to_numpy()), "v7-fix": decode_rr(rows["rr_score_oof"].to_numpy())}


def compare(data, control, trial):
    panel, cells, rr, bindings = screen.read_pair(data, control, trial)
    exact, masks, keep = deltas.exact_roster(panel, cells)
    design, _, initial = cumulative.load_design(data / cumulative.ROOT / cumulative.PREFIX)
    member = masks["v13_C1C2"]
    receipt = bindings["trial"]["cumulative"]
    key = cumulative.digest(
        cumulative.encode(["panel", bindings["control"]["receipt"], bindings["trial"]["receipt"]])
    )
    require(
        design.roster == cumulative.digest(cumulative.encode(exact["uid"].to_list()))
        and np.array_equal(design.member, member)
        and receipt["comparison"] == key
        and receipt["allow_promotion"] is False,
        "invalid registered pair",
    )
    pairs = []
    for label, suffix in screen.ROW_NAMES.items():
        a, b = (rr[arm + suffix][keep] for arm in ("trial", "control"))
        diff = a - b
        score = 0.85 * diff[member].mean() + 0.15 * diff[~member].mean()
        require(abs(score - receipt["scores"][label]["delta"]) < 1e-12, "registered contrast mismatch")
        pairs.append(study.Pair(label, a, b))
    ranks = historical_ranks(data, exact)
    metadata = acquisition_replay.frozen(data, exact)
    out = study.analyze(pairs, ranks, masks, metadata, {}, float(np.quantile(initial, 0.95)))
    out["bindings"] = bindings
    out["scope"] = (
        "Registered adaptive fixed-slate development, trial minus control. "
        "Only the original exact mixture carries the cumulative intervals in bindings. "
        "The two-anchor sensitivity has historically forced wrong directions."
    )
    out.pop("aggregate")
    out.pop("historical_excluding_respective_anchor")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(study.DATA, args.control, args.trial), indent=2, allow_nan=False))
