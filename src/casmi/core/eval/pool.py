"""Candidate pool: retrieved candidates plus generated analogs, one row per (qid, ik14).

    uv run python -m casmi.eval.pool --out data/eval/pool.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]


def generated_structures(gen: pl.DataFrame) -> pl.DataFrame:
    """Generated products (`casmi.generate.pipeline.generate`) as structures: one row per (qid, ik14), with the
    SMILES and provenance of its product from the best-studied seed and the routes of all its products."""
    return (
        gen.sort("seed_organisms", "seed_literature", descending=True)
        .group_by("qid", "ik14", maintain_order=True)
        .agg(
            pl.col("smiles").first(),
            pl.col("formula").first(),
            pl.col("mono").first(),
            pl.col("edit_name").first(),
            pl.col("seed_np_likeness").first(),
            pl.col("seed_organisms").first(),
            pl.col("seed_literature").first(),
            pl.col("n_routes").sum(),
        )
    )


def merge_generated(cands: pl.DataFrame, gen: pl.DataFrame, truth: pl.DataFrame | None, workers: int) -> pl.DataFrame:
    """Add generated products as candidates: one row per (qid, ik14); products that coincide with a
    retrieved candidate only mark it `generated` and add provenance.

    `truth` (qid, true_key, true_formula, true_smiles) labels the new rows; None for the test set.
    """
    g = generated_structures(gen).rename({"smiles": "gen_smiles", "formula": "gen_formula", "mono": "gen_mono"})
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


def merge_guided(pool: pl.DataFrame, guided: pl.DataFrame, truth: pl.DataFrame | None, workers: int) -> pl.DataFrame:
    """Add spectrum-guided products (`casmi.generate.guided`) to a pool: one row per (qid, ik14); a product
    that is already a candidate only marks it `guided` and adds its provenance (`guided_kind`, `guided_sim`:
    its seed's similarity to the query's top stage-1 candidates, `guided_seed_literature`, `guided_routes`).

    Kept apart from the NP-seeded generation's columns, which stage 1 reads as NP-database membership
    (`casmi.rank.NP_DB`): these seeds come from any source. `truth` labels the new rows; None for the test.
    Once per pool: a pool that already holds guided products is refused.
    """
    assert "guided" not in pool.columns, "pool already merged with guided products"
    g = guided.select(
        "qid", "ik14", pl.col("smiles").alias("g_smiles"), pl.col("formula").alias("g_formula"), pl.col("mono").alias("g_mono"),
        pl.lit(True).alias("guided"), pl.col("edit_name").str.split(":").list.first().alias("guided_kind"),
        pl.col("seed_sim").cast(pl.Float32).alias("guided_sim"), pl.col("seed_literature").alias("guided_seed_literature"),
        pl.col("n_routes").cast(pl.UInt32).alias("guided_routes"),
    ).cast({"qid": pool.schema["qid"]})
    query_mass = pool.group_by("qid").agg(pl.col("query_mass").first())
    assert g.join(query_mass, on="qid", how="anti").is_empty(), "guided products for queries absent from the pool"
    out = (
        pool.with_columns(pl.lit(False).alias("_old_absent"))
        .join(g, on=["qid", "ik14"], how="full", coalesce=True)
        .with_columns(pl.col("_old_absent").is_null().alias("_new"))
        .drop("query_mass", "_old_absent")
        .join(query_mass, on="qid", how="left")
        .with_columns(
            pl.coalesce("smiles", "g_smiles").alias("smiles"),
            pl.coalesce("formula", "g_formula").alias("formula"),
            pl.coalesce("mono", "g_mono").alias("mono"),
            pl.col("guided").fill_null(False),
            pl.col("guided_routes").fill_null(0),
        )
        .drop("g_smiles", "g_formula", "g_mono")
        .with_columns(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus", "in_library", "is_true",
                                                           "generated"))
        .with_columns(pl.col(c).fill_null(0) for c in ("pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "n_routes",
                                                       *(["pc_sids"] if "pc_sids" in pool.columns else [])))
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
    ap.add_argument("--guided", type=Path, default=None,
                    help="`casmi.generate.guided` products, added to the pool given as --candidates")
    ap.add_argument("--new-rows", type=Path, default=None, help="with --guided: write the pool's new rows here")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = read_queries(args.queries)
    truth = None
    if "key" in queries.columns:
        truth = queries.select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                               pl.col("smiles").alias("true_smiles"))
    if args.guided is not None:
        # Onto a built pool (`--candidates`), whose score tables `--new-rows` lets one extend.
        base = pl.read_parquet(args.candidates)
        pool = merge_guided(base, pl.read_parquet(args.guided), truth, args.workers)
        if args.new_rows is not None:
            pool.join(base.select("qid", "ik14"), on=["qid", "ik14"], how="anti").write_parquet(args.new_rows)
    else:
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
