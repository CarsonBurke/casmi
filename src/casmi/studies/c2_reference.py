"""Popularity profile of the structures a test C2 query can have: known, but without public spectra.

The reference set is every COCONUT/LOTUS structure whose standard InChIKey14 has no spectrum in the
corpus. Prints its distribution over `casmi.eval.report.POPULARITY_EDGES` (the `NO_SPECTRA_SHARE`
constant) next to the eval C2 truths' distribution per pool, plus a finer view of the low end.

    uv run python -m casmi.studies.c2_reference
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi.eval.report import POPULARITY_EDGES, popularity_bin, prior_score

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    spectra = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["train_ik14s"]).explode(
        "train_ik14s", empty_as_null=False)["train_ik14s"].drop_nulls()
    db = pl.read_parquet(ROOT / "data/db/structures.parquet",
                         columns=["ik14", "in_coconut", "in_lotus", "pc_literature", "pc_patents", "pc_synonyms"])
    ref = db.filter((pl.col("in_coconut") | pl.col("in_lotus")) & ~pl.col("ik14").is_in(spectra.implode()))
    ref = ref.with_columns(pop=prior_score())
    print(f"reference: {ref.height} COCONUT/LOTUS structures without spectra; popularity 0: "
          f"{(ref['pop'] == 0).mean():.3f}")
    shares = ref.group_by(popularity_bin(pl.col("pop")).alias("bin")).len().sort("bin").with_columns(
        share=(pl.col("len") / pl.col("len").sum()).round(3), left_edge=pl.Series(POPULARITY_EDGES))
    print(shares)

    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").filter(pl.col("cls") == "C2")
    truth = (pl.scan_parquet(ROOT / "data/eval/candidates.parquet").filter(pl.col("is_true"))
             .select("qid", "pc_literature", "pc_patents", "pc_synonyms").collect()
             .group_by("qid").agg(prior_score().max().alias("pop")))
    t = queries.select("qid", "pool").join(truth, on="qid")
    print(t.group_by("pool", popularity_bin(pl.col("pop")).alias("bin")).len()
          .with_columns(share=(pl.col("len") / pl.col("len").sum().over("pool")).round(3)).sort("pool", "bin"))


if __name__ == "__main__":
    main()
