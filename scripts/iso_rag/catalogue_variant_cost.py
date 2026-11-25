"""Count exact-key lookups and cold spellings for a complete curated drawing release."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.data.catalogue_variants import (
    cache_directory,
    compare_sources,
    eligible,
    primary_drawings,
    source_drawings,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    db = args.data / "db/structures.parquet"
    raw = args.data / "raw"
    coconut = raw / "coconut/coconut_csv-10-2026.csv"
    chebi = raw / "chebi/structures.tsv.gz"
    compounds = raw / "chebi/compounds.tsv.gz"
    cache = MetricKeys(cache_directory(args.data) / MetricKeys.NAME)
    with usage.Scope() as scope, duckdb.connect(config={"threads": min(3, grant()), "memory_limit": "2GB"}) as con:
        rows = eligible(source_drawings(con, coconut, chebi, compounds))
        reps = primary_drawings(con, db, rows)
        wanted = compare_sources(rows, reps)
        smiles = pl.concat([wanted["smiles"], wanted["primary_smiles"]]).drop_nulls().unique()
        held = cache.held(smiles)
        cold = smiles.filter(~smiles.is_in(held["smiles"].implode()))
        counts = {
            "eligible_rows": rows.group_by("source").len().sort("source").to_dicts(),
            "different_spelling": wanted.group_by("source").len().sort("source").to_dicts(),
            "primary_standard_keys_read": reps.height,
            "distinct_source_standard_keys": rows["source_ik14"].n_unique(),
            "required_distinct_spellings": len(smiles),
            "held_exact_spellings": len(held),
            "cold_exact_spellings": len(cold),
            "cold_spelling_length_quantiles": [cold.str.len_bytes().quantile(p) for p in (0.25, 0.5, 0.75, 0.95, 0.99)],
        }
        result = receipt.receipt({"database": db, "coconut": coconut, "chebi": chebi, "compounds": compounds},
                                 {"format": "catalogue-variant-cost-v1", "counts": counts})
    result["usage"] = scope.report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, result)
    print(counts, result["usage"], flush=True)


if __name__ == "__main__":
    main()
