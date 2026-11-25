"""Verify and join the frozen IsoFormer 1B comparative reads of the current W1 slate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.cache import write_durable
from casmi.receipt import file_digest, receipt
from scripts.setrank.audit import rank_rows, summaries
from scripts.setrank.current_w1 import ID, SOURCES

CHANNELS = ("score", "ll_weighted", "r_iso", "w_ll")


def collect(directory: Path, checkpoint: Path, snapshot: Path) -> tuple[pl.DataFrame, dict]:
    plan = directory.parent / "w1-current-top64.parquet"
    queries_path = directory.parent / "w1-current-queries.parquet"
    roster = pl.read_parquet(plan)
    q = pl.read_parquet(queries_path).sort("qid")
    plan_receipt = directory.parent / "w1-current.json"
    expected = json.loads(plan_receipt.read_text())["outputs"]
    if any(file_digest(path) != expected[path.stem] for path in (plan, queries_path)):
        raise ValueError("current W1 roster changed after binding")
    inputs = {"queries": queries_path, "plan": plan, "plan_receipt": plan_receipt,
              "checkpoint": checkpoint, "scorer": snapshot / "src/casmi/isoformer/eval.py",
              "snapshot": snapshot / "WORKTREE.json"}
    parts = []
    for name in SOURCES:
        scores_path = directory / f"{name}-scores.parquet"
        proposal_path = directory / f"{name}-proposal.parquet"
        rows = roster.filter(pl.col("source") == name)
        if not rows.select(*ID, "score").equals(pl.read_parquet(proposal_path)):
            raise ValueError(f"{name}: proposal does not match the frozen current nominations")
        reads = (pl.scan_parquet(scores_path).filter("scored_by_iso").select(*ID, *CHANNELS).collect()
                 .rename({"score": "iso1b"}))
        if reads.height != rows.height:
            raise ValueError(f"{name}: expected {rows.height} comparative reads, got {reads.height}")
        rows = rows.rename({"score": "kin2"}).join(reads, on=ID, how="inner", validate="1:1")
        cols = ("iso1b", *CHANNELS[1:])
        if rows.height != reads.height or rows.select(
            pl.any_horizontal(~pl.col(c).is_finite().fill_null(False) for c in cols).any(),
        ).item():
            raise ValueError(f"{name}: incomplete or nonfinite comparative scores")
        parts.append(rows)
        inputs.update({f"{name}_scores": scores_path, f"{name}_proposal": proposal_path})
    x = pl.concat(parts).join(q.select("qid", "metric_key"), on="qid", validate="m:1").with_columns(
        is_true=pl.col("metric_key") == pl.col("mkey"),
    )
    metrics = rank_rows(x, q["qid"], ("kin2", "iso1b", "r_iso"))
    record = {
        "binding": receipt(inputs, {"mode": "union-topk", "topk": 64, "max_units": 4,
                                    "snapshot": snapshot.name}),
        "n": len(q), "rows": len(x), "rr25": summaries(q, metrics),
    }
    return x.drop("metric_key", "is_true"), record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    args = p.parse_args()
    x, record = collect(args.directory, args.checkpoint, args.snapshot)
    temp = args.directory / "current.tmp"
    x.write_parquet(temp)
    temp.replace(args.directory / "current.parquet")
    write_durable(json.dumps(record, indent=2) + "\n", args.directory / "read.json")
    print(json.dumps(record["rr25"], indent=2), flush=True)


if __name__ == "__main__":
    main()
