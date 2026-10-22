"""Stage 2's candidates (`casmi.rank.shortlist`) with their SMILES and formulas, for the expensive scores
(`casmi.forward.score --candidates`) and the per-peak evidence (`casmi.peaks`, `casmi.inverse.score --peaks`).

    uv run python -m casmi.eval.shortlist --ranked data/eval_v2/ranked_v3_frag_hn.parquet \
        --pool data/eval_v2/pool.parquet --out data/eval_v2/shortlist_v3_frag_hn.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.rank import shortlist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", type=Path, required=True, help="a stage-1 casmi.rank --out table")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    short = (pl.scan_parquet(args.ranked).filter(shortlist(args.top)).select("qid", "ik14")
             .join(pl.scan_parquet(args.pool).select("qid", "ik14", "smiles", "formula"), on=["qid", "ik14"])
             .sort("qid", "ik14").collect())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    short.write_parquet(args.out)
    per = short.group_by("qid").len()["len"]
    print(f"{short.height} candidates over {per.len()} queries (median {per.median()}); "
          f"{short['smiles'].n_unique()} structures")


if __name__ == "__main__":
    main()
