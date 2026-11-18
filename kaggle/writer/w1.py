"""A frozen release's `casmi.submit` with a writer's fusion between its ranking and its answers.

    PYTHONPATH=FROZEN/src python w1.py --source WRITER/src --run WRITER/run --weight W --top 500 --test DIR \
        --work DIR [--keep DIR] -- --mode ranker --sample SAMPLE.csv --out submission.csv

The frozen release (W1: the source its overlay dataset carries) is run as it was scored, with one seam: the ranking
it hands to `top_answers` first has its stage-2 shortlist reordered within formula by `casmi.aligned.serve`. That
stage runs as its own process from the writer release's source (`--source`), since the two source trees are
different versions of one package; it reads the shortlist from `--work` and returns the fused scores there. Nothing
of the frozen source is edited, so its ranking is the scored release's.

`--keep DIR` also leaves there what a rehearsal compares: the frozen release's own submission (`plain.csv`), the
shortlist before and after (`ranked.parquet`, `fused.parquet`) and the stage's report (`report.json`).

A failure of the stage fails the run, and so does a stage that read a group of under `MIN_READ` of the queries: a
file of the frozen ranking alone would score as that release does and say nothing of the writer.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

KEYS = ["qid", "ik14"]
MIN_READ = 0.5  # of the queries; the visible test and the evaluation's are read in full


def fused(cands: pl.DataFrame, args: argparse.Namespace) -> pl.DataFrame:
    """`cands` (the release's final ranking: qid, ik14, smiles, formula, score) with its shortlist's scores fused."""
    import torch

    start = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    ranked, out = args.work / "ranked.parquet", args.work / "fused.parquet"
    short = (cands.select(*KEYS, "smiles", "formula", "score")
             .filter(pl.col("score").rank("ordinal", descending=True).over("qid") <= args.top))
    short.write_parquet(ranked)
    print(f"writer stage: {short.height} shortlist rows of {cands.height}", flush=True)
    if torch.cuda.is_initialized():  # the stage's process needs the card this one has finished with
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"writer stage: GPU {free / 2**30:.1f} of {total / 2**30:.1f} GiB free", flush=True)
    subprocess.run([sys.executable, "-m", "casmi.aligned.serve", "--ranked", ranked, "--test", args.test, "--run", args.run,
                    "--weight", str(args.weight), "--top", str(args.top), "--work", args.work, "--workers", str(args.workers),
                    "--out", out],
                   check=True, cwd=args.source.parent, env={**os.environ, "PYTHONPATH": str(args.source)})
    read = json.loads((args.work / "report.json").read_text())["read_share_of_queries"]
    if read < MIN_READ:
        raise ValueError(f"the writer read a group of only {read:.2f} of the queries: the ranking would be the frozen release's")
    new = pl.read_parquet(out)
    if new.height != short.height or new.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("the writer stage did not return the shortlist it was given")
    result = cands.update(new, on=KEYS)
    if result.height != cands.height or not result["score"].is_finite().all():
        raise ValueError("the fused ranking lost rows or scores")
    print(f"writer stage: {time.monotonic() - start:.0f} s", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True, help="the writer release's source tree (its `src`)")
    ap.add_argument("--run", type=Path, required=True, help="the writer's run directory (its best.pt)")
    ap.add_argument("--weight", type=float, required=True)
    ap.add_argument("--top", type=int, required=True, help="the frozen release's stage-2 shortlist per query")
    ap.add_argument("--test", type=Path, required=True, help="the frozen release's converted test set")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    ap.add_argument("--keep", type=Path, help="leave the frozen release's own submission and the stage's tables here")
    ap.add_argument("submit", nargs=argparse.REMAINDER, help="-- and the frozen `casmi.submit`'s arguments")
    args = ap.parse_args()
    if args.submit[:1] != ["--"] or "--test" in args.submit:
        ap.error("the frozen release's arguments follow `--`, and its --test is this command's")

    from casmi import submit

    answers, write = submit.top_answers, submit.write_submission
    plain: list[pl.DataFrame] = []

    def top_answers(cands: pl.DataFrame, score: str, workers: int) -> pl.DataFrame:
        if args.keep is not None:
            plain.append(answers(cands, score, workers))
        return answers(fused(cands, args), score, workers)

    def write_submission(chosen: pl.DataFrame, queries: pl.DataFrame, sample: Path, out: Path) -> None:
        if args.keep is not None:
            args.keep.mkdir(parents=True, exist_ok=True)
            write(plain.pop(), queries, sample, args.keep / "plain.csv")
            for name in ("ranked.parquet", "fused.parquet", "report.json"):
                shutil.copy(args.work / name, args.keep / name)
        write(chosen, queries, sample, out)

    submit.top_answers, submit.write_submission = top_answers, write_submission
    sys.argv = [sys.argv[0], "--test", str(args.test), *args.submit[1:]]
    submit.main()


if __name__ == "__main__":
    main()
