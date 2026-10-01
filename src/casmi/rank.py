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


def merge_generated(cands: pl.DataFrame, gen: pl.DataFrame, keys: pl.DataFrame, true_keys: pl.DataFrame) -> pl.DataFrame:
    """Add generated products as candidates: one row per (qid, key); products that coincide with a
    retrieved candidate only mark it `generated` and add provenance.

    `keys` maps smiles -> key (the metric key); `true_keys` maps qid -> true_key (None for the test).
    """
    g = (
        gen.join(keys, on="smiles", how="inner")
        .filter(pl.col("key").is_not_null())
        .sort("seed_organisms", "seed_literature", descending=True)
        .group_by("qid", "key", maintain_order=True)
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
        cands.join(g, on=["qid", "key"], how="full", coalesce=True)
        .drop("query_mass")
        .join(query_mass, on="qid", how="left")
        .with_columns(
            pl.coalesce("smiles", "gen_smiles").alias("smiles"),
            pl.coalesce("formula", "gen_formula").alias("formula"),
            pl.coalesce("mono", "gen_mono").alias("mono"),
            pl.col("gen_smiles").is_not_null().alias("generated"),
            pl.col("edit_name").str.split(":").list.first().alias("edit_kind"),
        )
        .drop("gen_smiles", "gen_formula", "gen_mono", "is_true")
        .join(true_keys, on="qid", how="left")
        .with_columns(is_true=(pl.col("key") == pl.col("true_key")).fill_null(False))
        .drop("true_key")
        .with_columns(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus", "in_library"))
        .with_columns(pl.col(c).fill_null(0) for c in ("n_ik14", "pc_n_cids", "pc_literature", "pc_patents",
                                                       "pc_synonyms", "n_routes"))
    )
    return out.sort("qid", "key")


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
    for c in ("np_likeness", "seed_np_likeness", "n_ik14", "n_routes"):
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
        from casmi.eval.candidates import metric_keys

        gen = pl.read_parquet(args.generated)
        keys = metric_keys(gen["smiles"].unique().to_list(), args.workers)
        cands = merge_generated(cands, gen, keys, queries.select("qid", pl.col("key").alias("true_key")))
    for path in args.scores:
        cands = cands.join(pl.read_parquet(path), on=["qid", "key"], how="left")
    cands = cands.sort("qid", "key")

    oof, boosters = fit_oof(cands, queries, args.folds, args.rounds)
    cands = cands.with_columns(pl.Series("rank_score", oof))
    for name, score in (("prior", "pc_literature"), ("ranker", "rank_score")):
        table, headline = report(cands, queries, score)
        print(f"{name}: headline {headline:.4f}")
        print(table)
    print(importance(boosters).head(30))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cands.select("qid", "key", "smiles", "is_true", "rank_score").write_parquet(args.out)


if __name__ == "__main__":
    main()
