"""Same-formula decoys: database isomers of every training formula, for discriminative training.

For each neutral formula in the corpus, up to `--per-formula` database structures with that formula
(a deterministic pseudo-random subset), plus every corpus structure with that formula. Rows carry
their metric key, so training excludes a molecule's own structure exactly.

Output: data/decoys/decoys.parquet sorted by formula (formula, key, smiles, source) and
data/decoys/fp/ (inverse-model fingerprints, same row order).

    uv run python -m casmi.data.decoys
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import polars as pl

from casmi.eval.candidates import metric_keys
from casmi.inverse.data import build_fp_store

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/decoys"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-formula", type=int, default=48)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles", "formula", "charge"])
    corpus = corpus.filter(pl.col("charge") == 0)
    con = duckdb.connect()
    con.execute(f"SET threads={args.workers}")
    con.register("formulas", corpus.select("formula").unique().to_arrow())
    db = con.execute(f"""
        SELECT formula, smiles FROM (
            SELECT d.formula, d.smiles,
                   row_number() OVER (PARTITION BY d.formula ORDER BY hash(d.ik14)) AS r
            FROM read_parquet('{ROOT / "data/db/structures.parquet"}') d
            JOIN formulas f USING (formula)
        ) WHERE r <= {args.per_formula}
    """).pl()
    keys = metric_keys(db["smiles"].to_list(), args.workers)
    db = db.join(keys, on="smiles", how="left").filter(pl.col("key").is_not_null()).with_columns(source=pl.lit("db"))
    rows = (
        pl.concat([corpus.select("formula", "key", "smiles", source=pl.lit("corpus")), db.select("formula", "key", "smiles", "source")])
        .unique(subset=["formula", "key"], keep="first", maintain_order=True)
        .sort("formula", "key")
    )
    rows.write_parquet(OUT / "decoys.parquet")
    build_fp_store(rows["smiles"].to_list(), OUT / "fp", args.workers)
    per = rows.group_by("formula").len()["len"]
    print(f"decoy rows {rows.height}, formulas {per.len()}, per-formula median {per.median()} p10 {per.quantile(0.1)}")


if __name__ == "__main__":
    main()
