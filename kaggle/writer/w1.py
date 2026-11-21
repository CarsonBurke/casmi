"""A frozen release's `casmi.submit` with a writer's stage between its ranking and its answers.

    PYTHONPATH=FROZEN/src python w1.py --release WRITER --source WRITER_SRC --test DIR --work DIR [--keep DIR] \
        -- --mode ranker --sample SAMPLE.csv --out submission.csv

The frozen release (W1: the source its overlay dataset carries) is run as it was scored, with one seam: the ranking
it hands to `top_answers` goes through `casmi.aligned.serve` first, and the answers are taken from the table that
stage returns (the ranking with its shortlist fused within formula, or what the release's policy makes of it and of
the writer's own structures). The stage runs as its own process from the writer release's source (a writable copy,
`--source`), since the two source trees are different versions of one package, with the arguments the release's
header gives (`casmi-writer.json`: `arguments`). Nothing of the frozen source is edited, so its ranking is the scored
release's.

`--keep DIR` also leaves there what a rehearsal compares: the frozen release's own submission (`plain.csv`), each
query's best `KEPT` rows before and after (`ranked.parquet`, `answers.parquet`), the stage's report (`report.json`)
and what the writer wrote (`written.parquet`).

A failure of the stage fails the run, and so does a stage that read under `MIN_READ` of the queries: a file of the
frozen ranking alone would score as that release does and say nothing of the writer.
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
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "generated")  # provenance a slot-fill stage reads (casmi.aligned.serve)
MIN_READ = 0.5  # of the queries; the visible test and the evaluation's are read in full
KEPT = 500


def stage_arguments(release: Path) -> list[str]:
    """`casmi.aligned.serve`'s arguments of a writer release: its checkpoint and its header's `arguments`."""
    header = json.loads((release / "casmi-writer.json").read_text())
    return ["--run", str(release / "run"), *(x for k, v in header["arguments"].items() for x in (f"--{k}", str(v)))]


def best(t: pl.DataFrame, n: int) -> pl.DataFrame:
    return t.filter(pl.col("score").rank("ordinal", descending=True).over("qid") <= n)


def staged(cands: pl.DataFrame, args: argparse.Namespace) -> pl.DataFrame:
    """The table the answers are taken from (qid, ik14, smiles, score), of the release's final ranking `cands`."""
    import torch

    start = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    ranked, out = args.work / "ranked.parquet", args.work / "answers.parquet"
    cands.select(*KEYS, "smiles", "formula", "score", *(c for c in FLAGS if c in cands.columns)).write_parquet(ranked)
    print(f"writer stage: {cands.height} rows of {cands['qid'].n_unique()} queries", flush=True)
    if torch.cuda.is_initialized():  # the stage's process needs the card this one has finished with
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"writer stage: GPU {free / 2**30:.1f} of {total / 2**30:.1f} GiB free", flush=True)
    compiler = args.release / "compile_cache.py"
    serve = [compiler, args.release] if compiler.is_file() else ["-m", "casmi.aligned.serve"]
    subprocess.run([sys.executable, *serve, "--ranked", ranked, "--test", args.test, *stage_arguments(args.release),
                    "--work", args.work, "--workers", str(args.workers), "--out", out],
                   check=True, cwd=args.source.parent, env={**os.environ, "PYTHONPATH": str(args.source)})
    report = json.loads((args.work / "report.json").read_text())
    queries = cands["qid"].n_unique()
    read = min(share for share in (report.get("read_share_of_queries"),
                                   report["written"]["decoded_queries"] / queries if "written" in report else None)
               if share is not None)
    if read < MIN_READ:
        raise ValueError(f"the writer read only {read:.2f} of the queries: the answers would not be the stage's")
    answers = pl.read_parquet(out)
    if answers.is_empty() or answers.select(pl.struct(KEYS).is_duplicated().any()).item() or not answers["score"].is_finite().all():
        raise ValueError("the writer stage returned no table to take answers from")
    if args.keep is not None:
        args.keep.mkdir(parents=True, exist_ok=True)
        best(pl.read_parquet(ranked), KEPT).write_parquet(args.keep / "ranked.parquet")
        best(answers, KEPT).write_parquet(args.keep / "answers.parquet")
        for name in ("report.json", "written.parquet"):
            if (args.work / name).exists():
                shutil.copy(args.work / name, args.keep / name)
    print(f"writer stage: {time.monotonic() - start:.0f} s", flush=True)
    return answers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", type=Path, required=True, help="the writer release: casmi-writer.json, run/best.pt")
    ap.add_argument("--source", type=Path, required=True, help="a writable copy of the release's source tree (its `src`)")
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
        return answers(staged(cands, args), score, workers)

    def write_submission(chosen: pl.DataFrame, queries: pl.DataFrame, sample: Path, out: Path) -> None:
        if args.keep is not None:
            write(plain.pop(), queries, sample, args.keep / "plain.csv")
        write(chosen, queries, sample, out)

    submit.top_answers, submit.write_submission = top_answers, write_submission
    sys.argv = [sys.argv[0], "--test", str(args.test), *args.submit[1:]]
    submit.main()


if __name__ == "__main__":
    main()
