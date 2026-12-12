"""Profile of the structures a test C2 query can have: known, but without public spectra.

The reference set is every COCONUT/LOTUS structure whose standard InChIKey14 has no spectrum in the
corpus. Prints the joint distribution of a random sample over library coverage (`casmi.eval.coverage`,
`COVERAGE_EDGES`) and database popularity (`POPULARITY_EDGES`), the `NO_SPECTRA_SHARE` constant of
`casmi.eval.report`, next to the eval C2/C3 truths' distributions per pool.

    uv run python -m casmi.studies.c2_reference
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.coverage import library_coverage
from casmi.eval.report import COVERAGE_EDGES, POPULARITY_EDGES, coverage_bin, popularity_bin, prior_score
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spectra = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["train_ik14s"]).explode(
        "train_ik14s", empty_as_null=False)["train_ik14s"].drop_nulls()
    db = pl.read_parquet(ROOT / "data/db/structures.parquet",
                         columns=["ik14", "smiles", "in_coconut", "in_lotus", "pc_literature", "pc_patents", "pc_synonyms"])
    ref = db.filter((pl.col("in_coconut") | pl.col("in_lotus")) & ~pl.col("ik14").is_in(spectra.implode()))
    print(f"reference: {ref.height} COCONUT/LOTUS structures without spectra; sampling {args.sample}")
    ref = ref.sample(args.sample, seed=args.seed).select("smiles", prior_score().alias("pop"))
    # No reference structure has spectra, so every library structure is another structure.
    ref = ref.with_columns(pl.Series("nn_lib", library_coverage(ref["smiles"].to_list(), [None] * ref.height)))

    joint = (ref.group_by(coverage_bin(pl.col("nn_lib")).alias("cov"), popularity_bin(pl.col("pop")).alias("pop"))
             .len().with_columns(share=pl.col("len") / pl.col("len").sum()))
    table = np.zeros((len(COVERAGE_EDGES), len(POPULARITY_EDGES)))
    for c, p, s in joint.select("cov", "pop", "share").iter_rows():
        table[c, p] = s
    print(f"NO_SPECTRA_SHARE (rows: coverage from {COVERAGE_EDGES}; columns: popularity from {POPULARITY_EDGES}):")
    print(np.array2string(table, separator=", ", formatter={"float_kind": lambda x: f"{x:.4f}"}))
    print(f"coverage quantiles 10/25/50/75/90 %: {np.quantile(ref['nn_lib'].to_numpy(), [0.1, 0.25, 0.5, 0.75, 0.9]).round(3)}")

    queries = read_queries(args.queries).filter(pl.col("cls") != "C1")
    truth = (pl.scan_parquet(args.pool).filter(pl.col("is_true"))
             .group_by("qid").agg(prior_score().max().alias("pop")).collect())
    t = queries.select("qid", "pool", "cls", "nn_lib").join(truth, on="qid", how="left")
    print("eval truths: coverage quantiles and joint shares per pool and class")
    print(t.group_by("pool", "cls").agg(pl.len(), *[pl.col("nn_lib").quantile(q).round(3).alias(f"q{int(100 * q)}")
                                                     for q in (0.1, 0.25, 0.5, 0.75, 0.9)]).sort("pool", "cls"))
    print(t.group_by("pool", "cls", coverage_bin(pl.col("nn_lib")).alias("cov"), popularity_bin(pl.col("pop")).alias("pop"))
          .len().with_columns(share=(pl.col("len") / pl.col("len").sum().over("pool", "cls")).round(3))
          .sort("pool", "cls", "cov", "pop"))


if __name__ == "__main__":
    main()
