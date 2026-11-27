"""Frozen-overlay handoff wrapper for `active-v7`: captures Stage-1 + legacy Stage-2 shortlist & fallback.

Runs `casmi.submit.main()` from the attached frozen overlay (`marvintmb/casmi-overlay-c3-v5`) with zero edits
to the overlay's source tree:
  1. Intercepts `submit.predict` to capture the Stage-2 shortlist's `fwd_ll` & `fwd_explained` columns
     (so `Stage2-v5.3 capped_prior_shelf_s1` receives all 7 live `s1_*` features with exact train/serve parity).
  2. Intercepts `submit.top_answers` to export:
       - `<work>/v7-proposals.parquet`: top-500 shortlist per query with all Stage-1, DB metadata, legacy
         `fwd_ll`/`fwd_explained`, and final legacy Stage-2 `score` (zero `pc_sids`!).
       - `<work>/v7-all-cands.parquet`: full candidate pool `(qid, ik14, smiles, formula, score)` for tail
         completion & fallback safety.
       - `<work>/v7-legacy-baseline.parquet`: frozen legacy Stage-2 answers.
  3. Lets `submit.main()` write the verified legacy `submission.csv` fallback and exit cleanly, releasing
     100% of legacy CUDA allocator memory before `v7_pipeline.py` launches the 7-engine Stage-2 + 3-engine C3 pass.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

KEYS = ["qid", "ik14"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test", type=Path, required=True, help="converted test directory (TREE/data/test)")
    ap.add_argument("--work", type=Path, required=True, help="handoff work directory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shortlist-k", type=int, default=500, help="shortlist rows per query to save in v7-proposals")
    ap.add_argument("submit", nargs=argparse.REMAINDER, help="-- followed by casmi.submit arguments")
    args = ap.parse_args()
    if args.submit[:1] != ["--"] or "--test" in args.submit:
        ap.error("frozen casmi.submit arguments must follow `--` (without --test)")

    from casmi import submit

    orig_predict = submit.predict
    orig_top_answers = submit.top_answers
    captured_fwd: list[pl.DataFrame] = []

    def hooked_predict(ranker, df: pl.DataFrame, *p_args, **p_kwargs):
        if "fwd_ll" in df.columns and "fwd_explained" in df.columns:
            captured_fwd.clear()
            captured_fwd.append(
                df.select(
                    "qid",
                    "ik14",
                    pl.col("fwd_ll").cast(pl.Float64),
                    pl.col("fwd_explained").cast(pl.Float64),
                ).unique(KEYS, keep="first")
            )
        return orig_predict(ranker, df, *p_args, **p_kwargs)

    def hooked_top_answers(cands: pl.DataFrame, score: str, workers: int) -> pl.DataFrame:
        chosen = orig_top_answers(cands, score, workers)
        args.work.mkdir(parents=True, exist_ok=True)
        chosen.write_parquet(args.work / "v7-legacy-baseline.parquet")

        clean = cands.drop("pc_sids") if "pc_sids" in cands.columns else cands
        all_cols = [c for c in ("qid", "ik14", "smiles", "formula", "score") if c in clean.columns]
        clean.select(all_cols).write_parquet(args.work / "v7-all-cands.parquet")

        short = (
            clean.sort(["qid", score, "ik14"], descending=[False, True, False])
            .unique(KEYS, keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True)
            .head(args.shortlist_k)
        )
        if captured_fwd:
            fwd_df = captured_fwd[-1].cast({"qid": short.schema["qid"]})
            drop_existing = [c for c in ("fwd_ll", "fwd_explained") if c in short.columns]
            if drop_existing:
                short = short.drop(drop_existing)
            short = short.join(fwd_df, on=KEYS, how="left", validate="1:1", maintain_order="left")
        short.write_parquet(args.work / "v7-proposals.parquet")
        print(
            f"v7_handoff: saved {short.height} shortlist proposals ({short['qid'].n_unique()} queries, "
            f"{len(short.columns)} cols, has_s1_fwd={'fwd_ll' in short.columns}) and {clean.height} total cands",
            flush=True,
        )
        return chosen

    submit.predict = hooked_predict
    submit.top_answers = hooked_top_answers
    sys.argv = [sys.argv[0], "--test", str(args.test), *args.submit[1:]]
    submit.main()


if __name__ == "__main__":
    main()
