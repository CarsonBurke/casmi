"""Write a bench split's peak strata (`casmi.bench.Bench.cleaned_peaks`, `peak_strata`) as a per-query table, for
readers whose `casmi` predates them (the ranker lab reads omni-full's src):

    python scripts/npchem/peak_strata.py [--bench data/bench/v3/dev] [--out data/tmp/npchem_20261121/peaks/bench_v3_dev.parquet]

Columns: qid, query_id, pool, cls, cleaned_peaks (the richest spectrum's peak count after the library search's
cleaning) and peaks ("single" at most `SINGLE_PEAK`, else "multi"). A receipt (`.json` beside it) binds the bench.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.bench import SINGLE_PEAK, Bench, peak_strata

ROOT = Path("/home/marvin/Documents/repositories/casmi")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", type=Path, default=ROOT / "data/bench/v3/dev")
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/npchem_20261121/peaks/bench_v3_dev.parquet")
    a = ap.parse_args()
    b = Bench(a.bench, ROOT / "data")
    n = b.cleaned_peaks()
    t = b.queries.select("qid", "query_id", "pool", "cls").with_columns(
        cleaned_peaks=pl.Series(n), peaks=pl.Series(peak_strata(n)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.write_parquet(a.out)
    rec = receipt.receipt({"bench": a.bench / "binding.json", "scans": a.bench / "scans.parquet"},
                          {"single_peak": SINGLE_PEAK})
    receipt.write(a.out.with_suffix(".json"), rec | {"outputs": {a.out.name: receipt.file_digest(a.out)}})
    print(t.group_by("pool", "cls", "peaks").len().sort("pool", "cls", "peaks"))


if __name__ == "__main__":
    main()
