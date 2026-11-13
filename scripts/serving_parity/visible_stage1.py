"""CPU: the guided Stage-1 score of the visible rehearsal pool with recomputed inverse evidence on its shortlist.

Takes the rehearsal's guided pool and evidence (as `casmi.rehearsal` finalize does), replaces the inverse
columns of the rows recomputed by visible_neural.py (the Stage-2 shortlist) with that run's values, and scores
the pool with the A3 overlay's `ranker_guided`. Rows outside the shortlist keep the rehearsal's (bf16) values.
Writes <out>: qid, ik14, score (pool order).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.rank import KEYS, aligned, predict

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", type=Path, required=True)
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--inverse", type=Path, help="visible_neural.py inverse.parquet (omit: the rehearsal's own)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pool = aligned(pl.read_parquet(args.phases / "guided/pool.parquet"),
                   pl.read_parquet(args.phases / "guided-evidence/evidence.parquet"))
    if args.inverse is not None:
        inv = pl.read_parquet(args.inverse)
        cols = [c for c in inv.columns if c not in KEYS]
        new = pool.select(KEYS).join(inv, on=KEYS, how="left", maintain_order="left")
        hit = new[cols[0]].is_not_null()
        pool = pool.with_columns(pl.when(hit).then(new[c]).otherwise(pl.col(c)).alias(c) for c in cols)
        print(f"replaced {cols} on {int(hit.sum())} of {pool.height} rows", flush=True)
    score = predict(args.tree / "data/models/ranker_guided", pool)
    pool.select(KEYS).with_columns(pl.Series("score", score)).write_parquet(args.out)


if __name__ == "__main__":
    main()
