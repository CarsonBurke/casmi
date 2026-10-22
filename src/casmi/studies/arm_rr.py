"""Per-query expected reciprocal ranks of ranked tables, as extra systems for `casmi.studies.lb_calibration`.

`casmi.studies.query_rr` scores the leaderboard systems on the plain pool; an ablation arm is any `casmi.rank`
output (qid, ik14, is_true, rank_score, rank_score_non_np), on whichever pool it ranked. Each arm gets a column
of expected RR (ties broken at random, as a submission's are) and `<arm>_clr` from `rank_score_non_np` (its
truths cleared of COCONUT/LOTUS membership), 0 where the truth is not among its candidates, over every query.
With them, `lb_calibration --extra <out> --predict <arms> --reference <arm>` gives each arm's predicted hidden
score and its paired difference to the reference under the posterior composition.

    python -m casmi.studies.arm_rr --arm W1bag=data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet --out arms.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.queries import read_queries
from casmi.studies.query_rr import per_query

ROOT = Path(__file__).resolve().parents[3]


def arm_rr(ranked: Path, name: str) -> pl.DataFrame:
    t = pl.read_parquet(ranked, columns=["qid", "ik14", "is_true", "rank_score", "rank_score_non_np"]).sort("qid", "ik14")
    starts = np.flatnonzero(np.r_[True, np.diff(t["qid"].to_numpy()) != 0])
    is_true = t["is_true"].to_numpy()
    cols = {}
    for col, score in ((name, "rank_score"), (f"{name}_clr", "rank_score_non_np")):
        s = t[score].cast(pl.Float64).fill_null(np.nan).to_numpy()
        cols[col] = per_query(starts, is_true, s)
    return pl.DataFrame({"qid": t["qid"].to_numpy()[starts], **cols})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=RANKED")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = read_queries(args.queries).select("qid")
    for spec in args.arm:
        name, path = spec.split("=", 1)
        rr = arm_rr(Path(path), name)
        out = out.join(rr.with_columns(pl.col("qid").cast(out.schema["qid"])), on="qid", how="left")
    out = out.with_columns(pl.exclude("qid").fill_nan(0.0).fill_null(0.0))
    out.write_parquet(args.out)
    print(out.drop("qid").mean())


if __name__ == "__main__":
    main()
