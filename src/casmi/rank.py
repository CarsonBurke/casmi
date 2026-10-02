"""Learned candidate ranking: LightGBM lambdarank over per-candidate evidence.

Two stages share this module. Stage 1 ranks every retrieved and generated candidate with cheap
evidence (database priors, formula-level aggregates, inverse-model scores) and keeps the top K per
query; stage 2 adds the expensive scores (forward likelihood) on that shortlist. Library and spectral-analog
evidence (`casmi.eval.library`, `casmi.analogs`) is cheap enough for stage 1.

Evidence is made comparable across queries by query-relative transforms: for every score, its gap
to the query's best and its percentile within the query; for formula-level evidence, aggregates
over the candidate's same-formula group (the formula is usually far better determined than the
structure, and isomer-level evidence should be read relative to it).

Training uses the eval queries with GroupKFold by query; reported numbers are out-of-fold.
The candidate pool (retrieved plus generated, `casmi.eval.pool`) is built once. Queries
are weighted as in the headline (`casmi.eval.report.query_weights`): pool-balanced within each class,
classes at the test mix, C2 queries reweighted toward the literature profile of structures without
public spectra.

    uv run python -m casmi.rank --scores data/eval/scores/inv_base.parquet --out data/eval/ranked.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.eval.report import (
    TRAIN_POOLS,
    bootstrap,
    headlines,
    prior_score,
    query_weights,
    report,
    truth_popularity,
)

ROOT = Path(__file__).resolve().parents[2]

PRIOR_COUNTS = ("pc_literature", "pc_patents", "pc_synonyms", "pc_n_cids", "coconut_organisms", "lotus_organisms",
                "seed_organisms", "seed_literature")
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "in_library", "generated")
# Scores where larger is better, relativised within each query (and within the formula group).
SCORES = ("prior", "inv_mean", "inv_max", "fwd_ll", "fwd_ll_mean", "fwd_explained", "lib_sim_max", "lib_sim_mean",
          "lib_frag_max", "ana_max", "ana_wmean", "ana_t1", "ana_tmax5")
EDIT_KINDS = ("attach", "detach", "redox", "move")
# NPClassifier pathways (COCONUT); a structure can carry several.
PATHWAYS = ("Alkaloids", "Amino acids and Peptides", "Carbohydrates", "Fatty acids", "Polyketides",
            "Shikimates and Phenylpropanoids", "Terpenoids")
CATEGORICAL = ("edit_kind",)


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
    for c in ("np_likeness", "seed_np_likeness", "n_routes", "ana_s1"):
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

    # The combined prior, relativised like the model scores.
    df = df.with_columns(prior_score().alias("prior"))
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
    return df.select("qid", *[c.cast(pl.Float32) for c in cols]), names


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
            params: dict | None = None, seed: int = 0, max_neg: int | None = 2000,
            drop: tuple[str, ...] = ()) -> tuple[np.ndarray, list[lgb.Booster]]:
    """Out-of-fold scores for `cands` (sorted by qid) and the per-fold boosters.

    Folds split queries; training uses only queries whose true structure is among the candidates, with
    at most `max_neg` random negatives per query (features are computed on the full lists first, so
    query-relative features are unaffected). Every candidate is scored. `drop` leaves features out.
    """
    assert cands["qid"].is_sorted()
    params = {**PARAMS, **(params or {}), "seed": seed}
    x, names = features(cands)
    unknown = set(drop) - set(names)
    assert not unknown, f"cannot drop unknown features: {sorted(unknown)}"
    names = [n for n in names if n not in drop]
    qids = cands["qid"].to_numpy()
    label = cands["is_true"].cast(pl.Int32).to_numpy()
    w = dict(query_weights(queries, truth_popularity(cands), pools=TRAIN_POOLS).iter_rows())
    uq = np.unique(qids)
    fold_of = dict(zip(uq, np.random.default_rng(seed).permutation(len(uq)) % folds, strict=True))
    fold = np.vectorize(fold_of.get)(qids)
    keep = np.isin(qids, np.unique(qids[label == 1]))
    if max_neg is not None:
        # Random rank of each negative within its query; keep the first max_neg.
        r = np.random.default_rng(seed).random(len(qids))
        neg_rank = pl.DataFrame({"q": qids, "r": r}).select(pl.col("r").rank("ordinal").over("q"))["r"].to_numpy()
        keep &= (label == 1) | (neg_rank <= max_neg)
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


def save_boosters(boosters: list[lgb.Booster], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("fold*.txt"):
        f.unlink()
    for i, b in enumerate(boosters):
        b.save_model(out / f"fold{i}.txt")


def predict(model_dir: Path, cands: pl.DataFrame) -> np.ndarray:
    """Test-time score: the mean of the fold boosters' predictions (each was trained on 4/5 of the
    eval queries; averaging them is a bagged ensemble)."""
    boosters = [lgb.Booster(model_file=str(f)) for f in sorted(model_dir.glob("fold*.txt"))]
    assert boosters, f"no boosters in {model_dir}"
    x, names = features(cands)
    expected = boosters[0].feature_name()
    missing = set(expected) - set(names)
    assert not missing, f"features missing at test time: {sorted(missing)}"
    m = x.select(expected).to_numpy()
    return np.mean([b.predict(m) for b in boosters], 0)


def importance(boosters: list[lgb.Booster]) -> pl.DataFrame:
    names = boosters[0].feature_name()
    gain = np.mean([b.feature_importance("gain") for b in boosters], 0)
    return pl.DataFrame({"feature": names, "gain": gain / gain.sum()}).sort("gain", descending=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--scores", type=Path, nargs="*", default=[], help="(qid, ik14, score columns) parquet files")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--max-neg", type=int, default=2000)
    ap.add_argument("--model-out", type=Path, default=None, help="directory for the fold boosters (test-time model)")
    ap.add_argument("--drop", nargs="*", default=[], help="feature names to leave out (ablations)")
    args = ap.parse_args()

    queries = pl.read_parquet(args.queries)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    # Only what the features read: the pool's SMILES and annotation strings alone are several GB.
    drop = {"smiles", "coconut_id", "np_superclass", "np_class", "edit_name", "lib_mol_id"}
    cands = pl.read_parquet(args.pool, columns=[c for c in pl.read_parquet_schema(args.pool) if c not in drop])
    for path in args.scores:
        cands = cands.join(pl.read_parquet(path), on=["qid", "ik14"], how="left")
    cands = cands.sort("qid", "ik14")

    oof, boosters = fit_oof(cands, queries, args.folds, args.rounds, max_neg=args.max_neg, drop=tuple(args.drop))
    if args.model_out is not None:
        save_boosters(boosters, args.model_out)
    cands = cands.with_columns(pl.Series("rank_score", oof))
    cands = cands.with_columns(prior_score().alias("prior"))
    for name, score in (("prior", "prior"), ("ranker", "rank_score")):
        table, _ = report(cands, queries, score)
        print(f"{name}: headline by C2 obscurity " + " ".join(f"{a:g}: {h:.4f}" for a, h in headlines(cands, queries, score).items()))
        print(table)
    print("headline with 90 % bootstrap intervals (paired differences to the prior):")
    print(bootstrap(cands, queries, ["prior", "rank_score"]))
    print(importance(boosters).head(30))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cands.select("qid", "ik14", "is_true", "rank_score").write_parquet(args.out)


if __name__ == "__main__":
    main()
