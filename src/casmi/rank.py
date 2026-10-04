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
The candidate pool (retrieved plus generated, `casmi.eval.pool`) is built once. Queries are
weighted as in the headline (`casmi.eval.report.query_weights`: pool-balanced within each class,
classes at the test mix, unseen queries reweighted toward the popularity and library coverage of
structures without public spectra), over the training pools (`--train-pools`, default `TRAIN_POOLS`:
the headline pools; adding `e180`, test-instrument spectra of synthetic chemistry, costs 0.024).

Every eval C1/C2 truth is a COCONUT/LOTUS member, while a share `NON_NP_SHARE` of the hidden test's are
not (`casmi.eval.report`). Out of fold, each query is also scored with its truths' NP-database annotations
cleared (`as_non_np`; `rank_score_non_np`), which the headline mixes in. `--non-np-share f` trains on the
same mixture: each query with a member truth also enters training as a cleared copy, in its own fold,
the two sharing the query's weight as (1 - f, f).

Stage 2 (`--rerank`, a stage-1 `--out`): the stage-1 shortlist (`shortlist`) is ranked again with all the
evidence, the expensive scores included, and placed above the rest of each query in stage-1 order (which
MRR@25 never reaches). Its features are relative to the shortlist. The shortlist depends only on each
query's own out-of-fold stage-1 scores and stage 2 keeps stage 1's folds; the stage-1 scores themselves
are not features, as those of a training query came from boosters that saw the held-out fold.

    uv run python -m casmi.rank --scores data/eval/scores/inv_base.parquet --out data/eval/ranked.parquet
    uv run python -m casmi.rank --scores ... data/eval/scores/fwd.parquet --rerank data/eval/ranked.parquet \
        --out data/eval/ranked_s2.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.eval.report import (
    NON_NP_SHARE,
    TRAIN_POOLS,
    bootstrap,
    headlines,
    prior_score,
    query_weights,
    report,
    truth_popularity,
)
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[2]

PRIOR_COUNTS = ("pc_literature", "pc_patents", "pc_synonyms", "pc_n_cids", "coconut_organisms", "lotus_organisms",
                "seed_organisms", "seed_literature")
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "in_library", "generated")
# Scores where larger is better, relativised within each query (and within the formula group).
SCORES = ("prior", "inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max", "fwd_ll", "fwd_ll_mean", "fwd_explained", "lib_sim_max", "lib_sim_mean",
          "lib_frag_max", "ana_max", "ana_wmean", "ana_t1", "ana_tmax5")
EDIT_KINDS = ("attach", "detach", "redox", "move")
# NPClassifier pathways (COCONUT); a structure can carry several.
PATHWAYS = ("Alkaloids", "Amino acids and Peptides", "Carbohydrates", "Fatty acids", "Polyketides",
            "Shikimates and Phenylpropanoids", "Terpenoids")
CATEGORICAL = ("edit_kind",)
# What a candidate has because it is a COCONUT/LOTUS member, with its value for a structure in neither:
# the databases' annotations (np_likeness and np_pathway are COCONUT's), and being reached by generation,
# whose seeds are members only (`casmi.generate.pipeline`; 76 % of member truths are also generated, 4.5 %
# of non-member truths). Not undone: isomers generated from the truth itself as a seed.
NP_DB = {"in_coconut": False, "in_lotus": False, "np_likeness": None, "coconut_organisms": None,
         "coconut_collections": None, "lotus_organisms": None, "np_pathway": None,
         "generated": False, "n_routes": 0, "edit_kind": None, "edit_name": None,
         "seed_np_likeness": None, "seed_organisms": None, "seed_literature": None}
NON_NP_QID = 1 << 24  # added to a query's qid for its cleared training copy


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
    # Scores of further models arrive as `{model}.{score}` (`load_scores`) and are relativised the same way.
    # A missing score (null, or NaN from older score tables) stays missing: polars ranks NaN above every
    # number, which would give an unscored candidate the query's best percentile.
    scored = [c for c in df.columns if c.rsplit(".", 1)[-1] in SCORES]
    df = df.with_columns(pl.col(c).cast(pl.Float64).fill_nan(None) for c in scored)
    for c in sorted(scored, key=lambda c: (SCORES.index(c.rsplit(".", 1)[-1]), c)):
        x = pl.col(c)
        if c != "prior":
            add(c, x)
        add(f"{c}_gap", x - x.max().over("qid"))
        add(f"{c}_pct", x.rank("average").over("qid") / pl.len().over("qid"))
        add(f"{c}_fgap", x - x.max().over("qid", "formula"))
        add(f"{c}_fmax_gap", x.max().over("qid", "formula") - x.max().over("qid"))
        add(f"{c}_fmean", x.mean().over("qid", "formula"))
    # Agreement of the models: each score's within-query percentile averaged over the models carrying it.
    for base in SCORES:
        members = [c for c in scored if c.rsplit(".", 1)[-1] == base]
        if len(members) > 1:
            add(f"ens_{base}_pct", pl.mean_horizontal(pl.col(c).rank("average").over("qid")
                                                      / pl.len().over("qid") for c in members))
    # Fixed encodings, so codes agree between training and test-time feature tables.
    add("edit_kind", pl.col("edit_kind").cast(pl.Enum(EDIT_KINDS)).to_physical().cast(pl.Float64))
    for i, pathway in enumerate(PATHWAYS):
        add(f"pathway_{i}", pl.col("np_pathway").str.contains(pathway, literal=True).cast(pl.Float64))
    return df.select("qid", *[c.cast(pl.Float32) for c in cols]), names


def named_scores(scores: pl.DataFrame, name: str | None) -> pl.DataFrame:
    """Score columns of one model, renamed `{name}.{score}` when `name` is given: an ensemble's further
    models, whose features `features` builds alongside the unnamed model's."""
    if name is None:
        return scores
    return scores.rename({c: f"{name}.{c}" for c in scores.columns if c not in ("qid", "ik14")})


def load_scores(spec: str) -> pl.DataFrame:
    """A score table given as `path` or `name=path` (`named_scores`)."""
    name, _, path = spec.rpartition("=")
    return named_scores(pl.read_parquet(path), name or None)


def shortlist(top: int, score: str = "rank_score") -> pl.Expr:
    """Stage 2's candidates: each query's `top` by the stage-1 `score`, as at test time. The cleared
    copy (`as_non_np`) is reranked over the same rows: its truth enters even where its own stage-1 score
    would have left it out, which matters only when stage 2 lifts it from beyond `top` into the top
    MAX_RANK."""
    return pl.col(score).rank("ordinal", descending=True).over("qid") <= top


def above_shortlist(stage1: np.ndarray, short: np.ndarray, stage2: np.ndarray) -> np.ndarray:
    """`stage1` with the `short` rows' scores replaced by `stage2`, lifted above every other row of their
    query (which keep their stage-1 order)."""
    lift = 2 * max(float(np.abs(stage1).max()), float(np.abs(stage2).max())) + 1
    out = stage1 - lift
    out[short] = stage2 + lift
    return out


def above_stage1(stage1: pl.DataFrame, short: np.ndarray, oof: np.ndarray, oof_non_np: np.ndarray) -> pl.DataFrame:
    """`stage1` (with its `rank_score`, `rank_score_non_np`) with stage 2's `oof` and `oof_non_np` on the
    `short` rows (`above_shortlist`)."""
    return stage1.with_columns(pl.Series(c, above_shortlist(stage1[c].to_numpy(), short, x))
                               for c, x in (("rank_score", oof), ("rank_score_non_np", oof_non_np)))


def as_non_np(cands: pl.DataFrame) -> pl.DataFrame:
    """`cands` with the true structures' NP-database annotations cleared: the same queries had their
    truths been PubChem compounds outside COCONUT and LOTUS (popularity and spectra unchanged)."""
    truth = pl.col("is_true")
    return cands.with_columns(pl.when(truth).then(pl.lit(v, cands.schema[c])).otherwise(pl.col(c)).alias(c)
                              for c, v in NP_DB.items() if c in cands.columns)


def member_truth_queries(cands: pl.DataFrame) -> np.ndarray:
    """Queries with a true structure in PubChem and COCONUT or LOTUS: those `as_non_np` changes."""
    member = (pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False) & pl.col("in_pubchem").fill_null(False)
    return np.unique(cands.filter(pl.col("is_true") & member)["qid"].to_numpy())


def feature_blocks(cands: pl.DataFrame, qids: np.ndarray | None = None, non_np: bool = False, block: int = 256):
    """Yields (row positions in `cands`, `features` of those rows, optionally after `as_non_np`) for
    the queries `qids` (None: all), `block` queries of `cands` (sorted by qid) at a time. Features are
    query-relative, so blocks are exact, and the full feature table of a large pool (~100 float
    columns per candidate) is never held at once."""
    all_q = cands["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, all_q[1:] != all_q[:-1]])
    bounds = np.r_[starts[::block], len(all_q)]
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        sub = cands.slice(a, b - a)
        rows = a + np.arange(b - a)
        if qids is not None:
            sel = np.isin(all_q[a:b], qids)
            rows, sub = rows[sel], sub.filter(pl.Series(sel))
        if len(rows):
            yield rows, features(as_non_np(sub) if non_np else sub)[0]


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
            drop: tuple[str, ...] = (), pools: dict[str, float] = TRAIN_POOLS,
            non_np_share: float = 0.0, hard_neg: int = 0, hard_by: str = "inv_mean",
            popularity: pl.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, list[lgb.Booster]]:
    """Out-of-fold scores for `cands` (sorted by qid), as is and with each query's truths cleared
    (`as_non_np`; equal for queries it does not change), and the per-fold boosters.

    Folds split queries; training uses only queries whose true structure is among the candidates, with
    at most `max_neg` random negatives per query plus its `hard_neg` best by `hard_by` (the competitors
    that matter: a random sample of thousands is mostly ones no model ranks high). Features are computed
    on the full lists first, so query-relative features are unaffected. Every candidate is scored. `drop` leaves features out;
    `pools` weights the pools (queries of other pools are not trained on, only scored). With
    `non_np_share` f, member-truth training queries also enter as cleared copies at weight f, the
    originals keeping 1 - f. `popularity` (`truth_popularity`) defaults to that of `cands`; a shortlist
    passes its full candidate set's, so query weights do not depend on which truths it kept.
    """
    assert cands["qid"].is_sorted()
    params = {**PARAMS, **(params or {}), "seed": seed}
    names = features(cands.head(0))[1]
    unknown = set(drop) - set(names)
    assert not unknown, f"cannot drop unknown features: {sorted(unknown)}"
    names = [n for n in names if n not in drop]
    qids = cands["qid"].to_numpy()
    assert qids.max() < NON_NP_QID
    label = cands["is_true"].cast(pl.Int32).to_numpy()
    popularity = truth_popularity(cands) if popularity is None else popularity
    w = dict(query_weights(queries, popularity, pools=pools).iter_rows())
    uq = np.unique(qids)
    fold_of = dict(zip(uq, np.random.default_rng(seed).permutation(len(uq)) % folds, strict=True))
    fold = np.vectorize(fold_of.get)(qids)
    keep = np.isin(qids, np.unique(qids[label == 1])) & np.isin(qids, np.fromiter(w, np.int64))
    if max_neg is not None:
        # Random rank of each negative within its query; keep the first max_neg.
        r = np.random.default_rng(seed).random(len(qids))
        neg_rank = pl.DataFrame({"q": qids, "r": r}).select(pl.col("r").rank("ordinal").over("q"))["r"].to_numpy()
        sampled = neg_rank <= max_neg
        if hard_neg:
            hard = cands.select(pl.col(hard_by).rank("ordinal", descending=True).over("qid"))[hard_by].to_numpy()
            sampled |= hard <= hard_neg
        keep &= (label == 1) | sampled

    def kept(blocks) -> tuple[np.ndarray, pl.DataFrame]:
        """The training rows of feature blocks: (row positions, their features)."""
        parts = [(rows[keep[rows]], xb.filter(pl.Series(keep[rows])).select(names)) for rows, xb in blocks]
        if not parts:
            return np.zeros(0, np.int64), pl.DataFrame(schema={n: pl.Float32 for n in names})
        return np.concatenate([r for r, _ in parts]), pl.concat([xb for _, xb in parts])

    train_rows, x = kept(feature_blocks(cands, qids[keep]))
    members = member_truth_queries(cands)
    aug_rows, aug_x = kept(())
    if non_np_share > 0:
        trained = members[np.isin(members, np.fromiter(w, np.int64))]
        aug_rows, aug_x = kept(feature_blocks(cands, trained, non_np=True))
        for q in trained:
            w[int(q) + NON_NP_QID] = non_np_share * w[q]
            w[q] *= 1 - non_np_share
    boosters = []
    for f in range(folds):
        tr, aug = fold[train_rows] != f, fold[aug_rows] != f
        dtrain = _dataset(pl.concat([x.filter(pl.Series(tr)), aug_x.filter(pl.Series(aug))]), names,
                          np.concatenate([label[train_rows[tr]], label[aug_rows[aug]]]),
                          np.concatenate([qids[train_rows[tr]].astype(np.int64),
                                          qids[aug_rows[aug]].astype(np.int64) + NON_NP_QID]), w)
        boosters.append(lgb.train(params, dtrain, num_boost_round=rounds))
    del x, aug_x

    def score(blocks, out: np.ndarray) -> None:
        """Each row of the feature blocks scored by the booster of its query's held-out fold."""
        for rows, xb in blocks:
            m = xb.select(names).to_numpy()
            for f in range(folds):
                sel = fold[rows] == f
                if sel.any():
                    out[rows[sel]] = boosters[f].predict(m[sel])

    oof = np.full(len(cands), -np.inf)
    score(feature_blocks(cands), oof)
    oof_non_np = oof.copy()
    score(feature_blocks(cands, members, non_np=True), oof_non_np)
    return oof, oof_non_np, boosters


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
    ap.add_argument("--scores", nargs="*", default=[],
                    help="(qid, ik14, score columns) parquet files, as path or name=path (an ensemble's further models)")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--max-neg", type=int, default=2000)
    ap.add_argument("--model-out", type=Path, default=None, help="directory for the fold boosters (test-time model)")
    ap.add_argument("--hard-neg", type=int, default=0, help="also train on each query's best negatives by --hard-by")
    ap.add_argument("--hard-by", default="inv_mean")
    ap.add_argument("--drop", nargs="*", default=[], help="feature names to leave out (ablations)")
    ap.add_argument("--train-pools", nargs="*", default=[f"{p}={w:g}" for p, w in TRAIN_POOLS.items()],
                    help="training pool weights as pool=weight (pools left out are not trained on)")
    ap.add_argument("--non-np-share", type=float, default=NON_NP_SHARE,
                    help="weight of the training copies whose truths are outside the NP databases")
    ap.add_argument("--rerank", type=Path, default=None, help="stage 2 over this stage-1 table's shortlist")
    ap.add_argument("--top", type=int, default=500, help="stage-2 shortlist size per query")
    args = ap.parse_args()

    queries = read_queries(args.queries)
    # Only what the features read: the pool's SMILES and annotation strings alone are several GB.
    drop = {"smiles", "coconut_id", "np_superclass", "np_class", "edit_name", "lib_mol_id"}
    cands = pl.read_parquet(args.pool, columns=[c for c in pl.read_parquet_schema(args.pool) if c not in drop])
    for spec in args.scores:
        cands = cands.join(load_scores(spec), on=["qid", "ik14"], how="left")
    cands = cands.sort("qid", "ik14")
    popularity = truth_popularity(cands)
    short = None
    if args.rerank is not None:
        stage1 = pl.read_parquet(args.rerank, columns=["qid", "ik14", "rank_score", "rank_score_non_np"])
        cands = cands.join(stage1, on=["qid", "ik14"], how="left")
        short = cands.select(shortlist(args.top))["rank_score"].to_numpy()
        full, cands = cands, cands.filter(pl.Series(short)).drop("rank_score", "rank_score_non_np")

    pools = {p: float(w) for p, w in (s.split("=") for s in args.train_pools)}
    oof, oof_non_np, boosters = fit_oof(cands, queries, args.folds, args.rounds, max_neg=args.max_neg,
                                        drop=tuple(args.drop), pools=pools, non_np_share=args.non_np_share,
                                        hard_neg=args.hard_neg, hard_by=args.hard_by, popularity=popularity)
    if args.model_out is not None:
        save_boosters(boosters, args.model_out)
    if short is not None:
        cands = above_stage1(full, short, oof, oof_non_np)
    else:
        cands = cands.with_columns(pl.Series("rank_score", oof), pl.Series("rank_score_non_np", oof_non_np))
    cands = cands.with_columns(prior_score().alias("prior"))
    for name, score in (("prior", "prior"), ("ranker", "rank_score")):
        table, _ = report(cands, queries, score)
        print(f"{name}: headline by obscurity " + " ".join(f"{a:g}: {h:.4f}" for a, h in headlines(cands, queries, score).items()))
        print(table)
    print("headline with 90 % bootstrap intervals (paired differences to the prior):")
    print(bootstrap(cands, queries, ["prior", "rank_score"]))
    print(importance(boosters).head(30))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cands.select("qid", "ik14", "is_true", "rank_score", "rank_score_non_np").write_parquet(args.out)


if __name__ == "__main__":
    main()
