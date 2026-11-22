"""Bind signed residual Judge rows to fragment records and price peak cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest

ROOT = Path("data/tmp/toys_20261119/astra/challenge_c2_510/placement")
TABLE = Path("data/aligned/c2tables/v1/eval")
FRAGMENTS = Path("data/tmp/physics_20261119/c2_roster_recovered")
OFFSETS = Path("data/corpus/spectra_store/peak_off.npy")
KEYS = ["qid", "drawing_id"]


def bind(out):
    paths = {"slot_inputs": ROOT / "slot_inputs.parquet", "pairs": TABLE / "pairs.parquet",
             "folds": TABLE / "folds.parquet"}
    manifest = json.loads((ROOT / "binding.json").read_text())
    sources = {name: file_digest(path) for name, path in paths.items()}
    if any(value["sha256"] != manifest[f"{name}_sha256"] for name, value in sources.items()):
        raise ValueError("The signed residual Judge rows or folds changed")
    receipt = json.loads((FRAGMENTS / "usage.json").read_text())
    roster_path = FRAGMENTS / "roster.parquet"
    movable = (pl.scan_parquet(paths["slot_inputs"]).with_row_index("slot_row")
               .filter(pl.col("eligible") & pl.col("compatible"))
               .select("slot_row", *KEYS, "metric_key", "old_rank")
               .join(pl.scan_parquet(paths["pairs"]).select(*KEYS, "metric_key"),
                     on=[*KEYS, "metric_key"], how="inner", validate="1:1", maintain_order="left")
               .collect())
    if movable.height != 922_852 or not movable.select("qid", "old_rank").equals(
        movable.select("qid", "old_rank").sort("qid", "old_rank")
    ):
        raise ValueError("Failed to reproduce the signed residual Judge roster")
    physical = pl.read_parquet(roster_path, columns=[*KEYS, "row", "fragment_status", "spectrum_rows"])
    roster = movable.join(physical, on=KEYS, how="left", validate="1:1", maintain_order="left")
    folds = pl.read_parquet(paths["folds"], columns=["qid", "fold"])
    roster = roster.join(folds, on="qid", how="left", validate="m:1", maintain_order="left")
    if roster["fragment_status"].null_count() or roster["fold"].null_count():
        raise ValueError("Some residual Judge rows have no fragment or fold binding")

    per_bag = roster.select("qid", "spectrum_rows").unique(maintain_order=True)
    if per_bag["qid"].is_duplicated().any():
        raise ValueError("Candidate acquisition scope changes within a query")
    scans = per_bag.explode("spectrum_rows", empty_as_null=False).rename({"spectrum_rows": "spectrum_row"})
    off = np.load(OFFSETS, mmap_mode="r")
    ids = scans["spectrum_row"].to_numpy()
    if (ids < 0).any() or (ids >= len(off) - 1).any():
        raise ValueError("A candidate scan is outside the native spectra store")
    scans = scans.with_columns(pl.Series("full_peaks", off[ids + 1] - off[ids]))
    per_bag = scans.group_by("qid").agg(
        views=pl.len(), full_peaks=pl.col("full_peaks").sum(),
        cap128_peaks=pl.col("full_peaks").clip(upper_bound=128).sum(),
    )
    strata = (roster.group_by("qid", "fragment_status").agg(rows=pl.len())
              .join(per_bag, on="qid", how="left", validate="m:1")
              .group_by("fragment_status").agg(
                  rows=pl.col("rows").sum(), views=(pl.col("rows") * pl.col("views")).sum(),
                  full_cells=(pl.col("rows") * pl.col("full_peaks")).sum(),
                  cap128_cells=(pl.col("rows") * pl.col("cap128_peaks")).sum(),
              ).sort("fragment_status"))
    roster.write_parquet(out / "roster.parquet")
    return {"bindings": sources | {"fragment_roster": file_digest(roster_path), "peak_off": file_digest(OFFSETS)},
            "fragment_source": {k: receipt[k] for k in ("fragment_cache", "cache_generation",
                                "overflow_generation", "overflow_rows")},
            "rows": roster.height, "queries": roster["qid"].n_unique(), "scans": scans["spectrum_row"].n_unique(),
            "strata": strata.to_dicts(), "roster": file_digest(out / "roster.parquet")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        report = bind(args.out)
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
