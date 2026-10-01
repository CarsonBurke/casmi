"""Learned candidate ranking: LightGBM lambdarank over per-candidate evidence.

Two stages share this module. Stage 1 ranks every retrieved and generated candidate with cheap
evidence (database priors, formula-level aggregates, inverse-model scores) and keeps the top K per
query; stage 2 adds the expensive scores (forward likelihood, library similarity) on that shortlist.

Evidence is made comparable across queries by query-relative transforms: for every score, its gap
to the query's best and its percentile within the query; for formula-level evidence, aggregates
over the candidate's same-formula group (the formula is usually far better determined than the
structure, and isomer-level evidence should be read relative to it).

Training uses the eval queries with GroupKFold by query; reported numbers are out-of-fold. Queries
are weighted so each (pool, class) cell contributes in proportion to the test class mix.

    uv run python -m casmi.rank --scores data/eval/scores/inv_base.parquet ... --out data/eval/ranked.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.eval.report import report

ROOT = Path(__file__).resolve().parents[2]

PRIOR_COUNTS = ("pc_literature", "pc_patents", "pc_synonyms", "pc_n_cids", "coconut_organisms", "lotus_organisms",
                "seed_organisms", "seed_literature")
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "in_library", "generated")
# Scores where larger is better, relativised within each query (and within the formula group).
SCORES = ("prior", "inv_mean", "inv_max", "fwd_ll", "fwd_ll_mean", "fwd_explained", "lib_sim_max", "lib_sim_mean",
          "lib_frag_max")
EDIT_KINDS = ("attach", "detach", "redox", "move")
# NPClassifier pathways (COCONUT); a structure can carry several.
PATHWAYS = ("Alkaloids", "Amino acids and Peptides", "Carbohydrates", "Fatty acids", "Polyketides",
            "Shikimates and Phenylpropanoids", "Terpenoids")
CATEGORICAL = ("edit_kind",)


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


def features(cands: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Feature table (aligned with `cands`) and the feature column names.

    Needs qid, formula, query_mass and whatever evidence columns exist; missing evidence is skipped.
    """
    df = cands
    for c in ("edit_kind", "np_pathway"):
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, pl.String).alias(c))
    if "generated" not in df.columns:
        df = df.with_columns(generated=pl.lit(False))

    cols: list[pl.Expr] = []
    names: list[str] = []

    def add(name: str, expr: pl.Expr) -> None:
        cols.append(expr.alias(name))
        names.append(name)

    for c in PRIOR_COUNTS:
        if c in df.columns:
            add(f"log_{c}", pl.col(c).cast(pl.Float64).fill_null(0).log1p())
    for c in FLAGS:
        if c in df.columns:
            add(c, pl.col(c).cast(pl.Float64))
    for c in ("np_likeness", "seed_np_likeness", "n_routes"):
        if c in df.columns:
            add(c, pl.col(c).cast(pl.Float64))
    ppm = (pl.col("mono") - pl.col("query_mass")) / pl.col("query_mass") * 1e6
    add("ppm", ppm)
    add("abs_ppm", ppm.abs())
    add("query_mass", pl.col("query_mass"))
    add("n_cands", pl.len().over("qid").cast(pl.Float64).log1p())
    add("n_formulas", pl.col("formula").n_unique().over("qid").cast(pl.Float64))
    add("formula_isomers", pl.len().over("qid", "formula").cast(pl.Float64).log1p())
    add("formula_share", pl.len().over("qid", "formula") / pl.len().over("qid"))
    add("formula_literature", pl.col("pc_literature").cast(pl.Float64).fill_null(0).sum().over("qid", "formula").log1p())
    add("formula_np", (pl.col("in_coconut") | pl.col("in_lotus")).cast(pl.Float64).sum().over("qid", "formula").log1p())
    add("formula_library", pl.col("in_library").cast(pl.Float64).sum().over("qid", "formula"))

    # A cheap combined prior, relativised like the model scores.
    prior = (pl.col("pc_literature").cast(pl.Float64).fill_null(0).log1p()
             + pl.col("pc_patents").cast(pl.Float64).fill_null(0).log1p()
             + 0.5 * pl.col("pc_synonyms").cast(pl.Float64).fill_null(0).log1p())
    df = df.with_columns(prior.alias("prior"))
    for c in SCORES:
        if c not in df.columns:
            continue
        x = pl.col(c).cast(pl.Float64)
        if c != "prior":
            add(c, x)
        add(f"{c}_gap", x - x.max().over("qid"))
        add(f"{c}_pct", x.rank("average").over("qid") / pl.len().over("qid"))
        add(f"{c}_fgap", x - x.max().over("qid", "formula"))
        add(f"{c}_fmax_gap", x.max().over("qid", "formula") - x.max().over("qid"))
        add(f"{c}_fmean", x.mean().over("qid", "formula"))
    # Fixed encodings, so codes agree between training and test-time feature tables.
    add("edit_kind", pl.col("edit_kind").cast(pl.Enum(EDIT_KINDS)).to_physical().cast(pl.Float64))
    for i, pathway in enumerate(PATHWAYS):
        add(f"pathway_{i}", pl.col("np_pathway").str.contains(pathway, literal=True).cast(pl.Float64))
    return df.select("qid", *cols), names


def query_weights(queries: pl.DataFrame) -> pl.DataFrame:
    """Per-query weight: each (pool, class) cell gets total weight proportional to the test class mix."""
    n = queries.group_by("pool", "cls").len("cell_n")
    return queries.join(n, on=["pool", "cls"]).select(
        "qid", (pl.col("cls").replace_strict(CLASS_MIX, return_dtype=pl.Float64) / pl.col("cell_n")).alias("w")
    )


PARAMS = {
    "objective": "lambdarank",
    "metric": "map",
    "eval_at": [25],
    "lambdarank_truncation_level": 25,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "num_threads": 16,
}


def _dataset(x: pl.DataFrame, names: list[str], label: np.ndarray, qids: np.ndarray, w: dict[int, float]) -> lgb.Dataset:
    _, sizes = np.unique(qids, return_counts=True)
    weights = np.array([w[q] for q in qids], np.float64)
    return lgb.Dataset(x.select(names).to_numpy(), label=label, group=sizes, weight=weights, feature_name=names,
                       categorical_feature=[c for c in CATEGORICAL if c in names], free_raw_data=False)


def fit_oof(cands: pl.DataFrame, queries: pl.DataFrame, folds: int = 5, rounds: int = 600,
            params: dict | None = None, seed: int = 0) -> tuple[np.ndarray, list[lgb.Booster]]:
    """Out-of-fold scores for `cands` (sorted by qid) and the per-fold boosters.

    Folds split queries; training uses only queries whose true structure is among the candidates.
    """
    assert cands["qid"].is_sorted()
    params = {**PARAMS, **(params or {}), "seed": seed}
    x, names = features(cands)
    qids = cands["qid"].to_numpy()
    label = cands["is_true"].cast(pl.Int32).to_numpy()
    w = dict(query_weights(queries).iter_rows())
    uq = np.unique(qids)
    fold_of = dict(zip(uq, np.random.default_rng(seed).permutation(len(uq)) % folds, strict=True))
    fold = np.vectorize(fold_of.get)(qids)
    keep = np.isin(qids, np.unique(qids[label == 1]))
    oof = np.full(len(cands), -np.inf)
    boosters = []
    for f in range(folds):
        tr = (fold != f) & keep
        te = fold == f
        dtrain = _dataset(x.filter(pl.Series(tr)), names, label[tr], qids[tr], w)
        booster = lgb.train(params, dtrain, num_boost_round=rounds)
        oof[te] = booster.predict(x.filter(pl.Series(te)).select(names).to_numpy())
        boosters.append(booster)
    return oof, boosters


def importance(boosters: list[lgb.Booster]) -> pl.DataFrame:
    names = boosters[0].feature_name()
    gain = np.mean([b.feature_importance("gain") for b in boosters], 0)
    return pl.DataFrame({"feature": names, "gain": gain / gain.sum()}).sort("gain", descending=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--generated", type=Path, default=None, help="generated products (merged as candidates)")
    ap.add_argument("--scores", type=Path, nargs="*", default=[], help="(qid, key, score columns) parquet files")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = pl.read_parquet(args.queries)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    cands = pl.read_parquet(args.candidates)
    if args.generated is not None:
        truth = queries.select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                               pl.col("smiles").alias("true_smiles"))
        cands = merge_generated(cands, pl.read_parquet(args.generated), truth, args.workers)
    for path in args.scores:
        cands = cands.join(pl.read_parquet(path), on=["qid", "ik14"], how="left")
    cands = cands.sort("qid", "ik14")

    oof, boosters = fit_oof(cands, queries, args.folds, args.rounds)
    cands = cands.with_columns(pl.Series("rank_score", oof))
    for name, score in (("prior", "pc_literature"), ("ranker", "rank_score")):
        table, headline = report(cands, queries, score)
        print(f"{name}: headline {headline:.4f}")
        print(table)
    print(importance(boosters).head(30))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cands.select("qid", "ik14", "smiles", "is_true", "rank_score").write_parquet(args.out)


if __name__ == "__main__":
    main()
