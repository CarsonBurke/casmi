"""Check the injected C3 fault against the same run's native pure legacy +2q parent."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import polars as pl

from casmi.queries import read_queries
from casmi.submit import top_answers, write_submission


def digest(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    work = run / "tree/writer/work"
    sample = run / "input/competition/sample_submission.csv"
    parent = work / "answers.parquet"
    actual = run / "work/submission.csv"
    queries = run / "tree/data/test/queries.parquet"
    ledger_path = run / "tree/ledger.jsonl"
    writer_path = work / "report.json"
    events = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    faults = [event for event in events if event.get("event") in {"fell_back", "raised"}]
    if len(faults) != 1 or faults[0].get("stage") != "c3" or "injected fault" not in faults[0].get("error", ""):
        raise ValueError(f"unexpected fallback ledger {faults}")
    info = json.loads(writer_path.read_text())
    if (info.get("policy"), info.get("weight"), info.get("top")) != ("fused", 2.0, 500):
        raise ValueError("the fallback parent is outside the requested pure legacy +2q gauge")
    answers = top_answers(pl.read_parquet(parent), "score", 2)
    frozen = work / "c3-baseline.parquet"
    if not answers.sort("qid").equals(pl.read_parquet(frozen).sort("qid")):
        raise ValueError("same-run pure +2q reconstruction differs from the writer's frozen C3 baseline")
    with tempfile.TemporaryDirectory(dir=run, prefix="fallback-check-") as directory:
        expected = Path(directory) / "expected.csv"
        settled = Path(directory) / "settled.csv"
        write_submission(answers, read_queries(queries), sample, expected)
        # The outer kernel's secure writer normalizes valid rows to csv.writer's
        # line endings after the candidate process writes them through Polars.
        with expected.open(newline="") as src, settled.open("w", newline="") as dst:
            csv.writer(dst).writerows(csv.reader(src))
        if settled.read_bytes() != actual.read_bytes():
            raise ValueError("C3 fault submission differs from its same-run pure +2q parent")
    files = {k: digest(v) for k, v in {
        "parent": parent, "sample": sample, "queries": queries, "submission": actual, "ledger": ledger_path,
        "writer": writer_path, "frozen_answers": frozen, "ranker_source": run / "tree/src/casmi/submit.py",
    }.items()}
    report = {"format": "casmi-c3-fallback-parity-v1", "files": files,
              "fallback": faults[0]["error"], "rows_in_parent": len(answers), "byte_equal": True}
    args.receipt.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(f"C3 injected fault retained same-run pure +2q submission byte for byte ({len(answers)} queries).")


if __name__ == "__main__":
    main()
