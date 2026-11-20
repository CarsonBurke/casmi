"""Bind c2-rank candidate drawings and acquisitions to existing fragment records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.e2s.fragment_overflow import ExactFragmentStore
from casmi.molstore import mol_cache
from casmi.receipt import file_digest

EVAL = Path("data/eval_lists/v1")
PAIRS = Path("data/aligned/c2tables/v1/eval/pairs.parquet")


def bind():
    # Bind the exact scored drawing, never the alternate submitted drawing of its metric key.
    pairs = pl.scan_parquet(PAIRS).select("qid", "drawing_id", "source", "is_true", "truth_formula")
    drawings = (pl.scan_parquet(EVAL / "structures.parquet").select("drawing_id", "smiles")
                .join(pairs.select("drawing_id").unique(), on="drawing_id", how="semi").collect(engine="streaming"))
    cache = mol_cache()
    found = cache.found(drawings["smiles"])
    bound = drawings.join(found, on="smiles", how="left", validate="m:1")
    rows = bound["row"].fill_null(-1).to_numpy()
    status = np.full(bound.height, -1, np.int8)
    have = rows >= 0
    store = ExactFragmentStore(cache)
    status[have] = store.status[rows[have]]
    status[(status == 1) & np.isin(rows, list(store.extra))] = 0
    drawing_rows = bound.select("drawing_id", "row").with_columns(fragment_status=pl.Series(status))
    bags = pl.scan_parquet(EVAL / "queries.parquet").select("qid", spectrum_rows="q_spectra")
    result = (pairs.join(drawing_rows.lazy(), on="drawing_id", how="left", validate="m:1")
              .join(bags, on="qid", how="left", validate="m:1").collect(engine="streaming"))
    if result["fragment_status"].null_count():
        raise ValueError("A c2-rank drawing is absent from the frozen structure manifest")
    if result["spectrum_rows"].null_count() or result.select("qid", "drawing_id").is_duplicated().any():
        raise ValueError("Ambiguous or absent c2-rank acquisition binding")
    return result, {"unique_drawings": drawings.height, "fragment_cache": cache.root.name,
                    "cache_generation": cache.generation(), "overflow_generation": store.overflow.generation(),
                    "overflow_rows": len(store.extra)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        result, info = bind()
        result.write_parquet(args.out / "roster.parquet")
        coverage = (result.group_by("source", "is_true", "truth_formula", "fragment_status")
                    .agg(rows=pl.len(), views=pl.col("spectrum_rows").list.len().sum().cast(pl.UInt64))
                    .sort("source", "is_true", "truth_formula", "fragment_status"))
        coverage.write_csv(args.out / "coverage.tsv", separator="\t")
        sources = [PAIRS, EVAL / "structures.parquet", EVAL / "queries.parquet"]
        info.update(rows=result.height, coverage=coverage.to_dicts(), bindings={str(p): file_digest(p) for p in sources})
    info.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
