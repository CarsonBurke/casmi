"""Count blinded incumbent replay requests without materializing candidate pools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from pyarrow.parquet import ParquetFile

from casmi import receipt, usage
from casmi.eval.candidates import query_masses
from casmi.queries import read_queries


def count(db: Path, windows: np.ndarray, ppm: float) -> np.ndarray:
    lows = windows * (1 - ppm * 1e-6)
    highs = windows * (1 + ppm * 1e-6)
    counts = np.zeros(len(lows), np.int64)
    previous = -np.inf
    for block in ParquetFile(db).iter_batches(columns=["mono"], batch_size=1 << 18, use_threads=False):
        masses = block.column("mono").to_numpy()
        if masses[0] < previous or np.any(masses[:-1] > masses[1:]):
            raise ValueError("W1 database masses are not monotone in their native order")
        previous = masses[-1]
        hit = (lows <= masses[-1]) & (highs >= masses[0])
        counts[hit] += np.searchsorted(masses, highs[hit], side="right") - np.searchsorted(masses, lows[hit])
    return counts


def build(data: Path, out: Path) -> dict:
    panels = ("enveda-series", "np-series")
    args = []
    for name in panels:
        home = data / "bench" / name
        test = home / "input-v1/input"
        q = read_queries(test / "queries.parquet").sort("qid")
        meta = pl.read_parquet(test / "spectra_store/meta.parquet", columns=["adduct", "precursor_mz"])
        size = q["spectra"].list.len().to_numpy().astype(np.int64)
        masses = query_masses(q, meta).sort("qid")
        if not q["qid"].equals(masses["qid"]):
            raise ValueError("neutral masses must cover every blinded query")
        roster = pl.read_parquet(home / "catalogue-v1/rosters.parquet").select("molecule_id", "isomer_start", "isomer_stop")
        widths = q.select("molecule_id").join(roster, on="molecule_id", maintain_order="left", validate="1:1")
        formula = (widths["isomer_stop"] - widths["isomer_start"]).to_numpy()
        args.append((name, masses["query_mass"].to_numpy(), size, formula, q))
    db = data / "kaggle/assets/data/db/structures.parquet"
    widths = count(db, np.concatenate([item[1] for item in args]), 10.0)
    start = 0
    reports = {}
    for name, _, scans, formula, queries in args:
        n = len(scans)
        base = widths[start:start + n]
        start += n
        table = queries.select("qid", "molecule_id").with_columns(
            scans=pl.Series(scans), base_catalogue_rows=pl.Series(base), truth_formula_rows=pl.Series(formula),
            base_candidate_scan_pairs=pl.Series(base * scans),
        )
        table.write_parquet(out / f"{name}.parquet")
        reports[name] = {
            "owners": n, "scans": int(scans.sum()), "catalogue_window_rows": int(base.sum()),
            "catalogue_candidate_scan_pairs": int(base @ scans),
            "catalogue_window_median_rows": float(np.median(base)),
            "shortlist_row_limit": 500 * n, "shortlist_candidate_scan_limit": 500 * int(scans.sum()),
            "formula_rows": int(formula.sum()), "formula_candidate_scan_pairs": int(formula @ scans),
            "writer_trajectories": 512 * n,
        }
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True, interval=0.05) as scope:
        report = build(args.data, args.out)
    receipt.write(args.out / "report.json", report | {"scope": scope.report()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
