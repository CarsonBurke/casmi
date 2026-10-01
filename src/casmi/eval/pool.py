"""Candidate pool: retrieved candidates plus generated analogs, one row per (qid, ik14).

    uv run python -m casmi.eval.pool --out data/eval/pool.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]


def merge_generated(cands: pl.DataFrame, gen: pl.DataFrame, truth: pl.DataFrame | None, workers: int) -> pl.DataFrame:
    """Add generated products as candidates: one row per (qid, ik14); products that coincide with a
    retrieved candidate only mark it `generated` and add provenance.

    `truth` (qid, true_key, true_formula, true_smiles) labels the new rows; None for the test set.
    """
    g = (
        gen.sort("seed_organisms", "seed_literature", descending=True)
        .group_by("qid", "ik14", maintain_order=True)
        .agg(
            pl.col("smiles").first().alias("gen_smiles"),
            pl.col("formula").first().alias("gen_formula"),
            pl.col("mono").first().alias("gen_mono"),
            pl.col("edit_name").first(),
            pl.col("seed_np_likeness").first(),
            pl.col("seed_organisms").first(),
            pl.col("seed_literature").first(),
            pl.col("n_routes").sum(),
        )
    )
    query_mass = cands.group_by("qid").agg(pl.col("query_mass").first())
    out = (
        cands.join(g, on=["qid", "ik14"], how="full", coalesce=True)
        .drop("query_mass")
        .join(query_mass, on="qid", how="left")
        .with_columns(
            pl.coalesce("smiles", "gen_smiles").alias("smiles"),
            pl.coalesce("formula", "gen_formula").alias("formula"),
            pl.coalesce("mono", "gen_mono").alias("mono"),
            pl.col("gen_smiles").is_not_null().alias("generated"),
            pl.col("is_true").is_null().alias("_new"),
            pl.col("edit_name").str.split(":").list.first().alias("edit_kind"),
        )
        .drop("gen_smiles", "gen_formula", "gen_mono")
        .with_columns(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus", "in_library", "is_true"))
        .with_columns(pl.col(c).fill_null(0) for c in ("pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms",
                                                       "n_routes"))
    )
    if truth is not None:
        from casmi.eval.candidates import label_truth

        new = out.filter(pl.col("_new"))
        hit = new.filter(label_truth(new, truth, workers)).select("qid", "ik14", pl.lit(True).alias("_hit"))
        out = out.join(hit, on=["qid", "ik14"], how="left").with_columns(
            (pl.col("is_true") | pl.col("_hit").fill_null(False)).alias("is_true")).drop("_hit")
    return out.drop("_new").sort("qid", "ik14")


def dedupe_tautomers(cands: pl.DataFrame, score: str, workers: int) -> pl.DataFrame:
    """Merge rows that are the same structure under the metric (tautomers with different standard
    InChIKeys), keeping the best-scored row; `is_true` is the OR over merged rows. Meant for a
    ranked shortlist, since it computes the metric key for every row."""
    from casmi.eval.candidates import metric_keys

    keys = metric_keys(cands["smiles"].unique().to_list(), workers)
    c = cands.join(keys, on="smiles", how="left").with_columns(pl.coalesce("key", "ik14").alias("key"))
    return (
        c.with_columns(pl.col("is_true").any().over("qid", "key").alias("is_true"))
        .sort(score, descending=True)
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .sort("qid", "ik14")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--generated", type=Path, default=ROOT / "data/eval/generated.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = pl.read_parquet(args.queries)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    truth = None
    if "key" in queries.columns:
        truth = queries.select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                               pl.col("smiles").alias("true_smiles"))
    pool = merge_generated(pl.read_parquet(args.candidates), pl.read_parquet(args.generated), truth, args.workers)
    pool.write_parquet(args.out)
    print(f"pool: {pool.height} rows ({pool['generated'].sum()} generated) over {pool['qid'].n_unique()} queries")
    if truth is not None:
        hit = pool.group_by("qid").agg(pl.col("is_true").any().alias("hit"), pl.len().alias("n"))
        print(queries.select("qid", "pool", "cls").join(hit, on="qid", how="left").group_by("pool", "cls").agg(
            pl.col("hit").fill_null(False).mean().alias("recall"), pl.col("n").median().alias("median_cands"),
            pl.col("n").quantile(0.9).alias("p90_cands"),
        ).sort("pool", "cls"))


if __name__ == "__main__":
    main()
