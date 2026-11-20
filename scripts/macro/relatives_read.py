"""Readout of relatives.py: coverage, truth-vs-blocker pairwise wins, standalone and fused reorder RR.

Population: the eval_lists v1 candidates (listed key reps at weight-2 rank <= 30, plus the truth). RR is computed
within that set (expected over ties), judge-weighted for np/pub and unweighted for e180. Placebo arms replace the
query's spectra with those of another query of nearest mass, so real-minus-placebo is the spectral part.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.chem import morgan_cache, pack_morgan
from casmi.metric import expected_rr

OUT = Path("/home/marvin/Documents/repositories/casmi/data/tmp/macro_20261120/relatives")
MODES = ("dep", "rel")
SCORES = ["tan", "smax", "tws", "s1", "smax_pl", "tws_pl", "s1_pl"]


def rr_by(df: pl.DataFrame, col: str, descending: bool = True) -> pl.DataFrame:
    """Expected RR of the truth per query when ranking by col (nulls rank below every finite score)."""
    sgn = 1.0 if descending else -1.0
    d = df.with_columns(v=(pl.col(col).cast(pl.Float64) * sgn).fill_null(-1e18).fill_nan(-1e18))
    t = d.filter(pl.col("is_true")).group_by("qid").agg(tv=pl.col("v").max())
    c = (
        d.join(t, on="qid")
        .filter(~pl.col("is_true"))
        .group_by("qid")
        .agg(better=(pl.col("v") > pl.col("tv")).sum(), tie=(pl.col("v") == pl.col("tv")).sum())
    )
    c = t.join(c, on="qid", how="left").with_columns(pl.col("better", "tie").fill_null(0))
    return c.with_columns(rr=pl.Series(expected_rr(c["better"].to_numpy(), c["tie"].to_numpy()))).select(
        "qid", "rr"
    )


def summarize(df: pl.DataFrame, rr: pl.DataFrame) -> dict:
    q = df.select("qid", "pool", "cls", "judge_weight").unique("qid").join(rr, on="qid")
    out = {}
    j = q.filter(pl.col("judge_weight").is_not_null())
    out["judge"] = float((j["rr"] * j["judge_weight"]).sum() / j["judge_weight"].sum())
    for (pool,), g in q.group_by("pool"):
        out[pool] = float(g["rr"].mean())
    for (cls,), g in j.group_by("cls"):
        out[f"judge_{cls}"] = float((g["rr"] * g["judge_weight"]).sum() / g["judge_weight"].sum())
    return out


def pair_table(df: pl.DataFrame) -> pl.DataFrame:
    t = df.filter(pl.col("is_true")).select(
        "qid",
        pl.col("incumbent_rank").alias("tr"),
        pl.col("smiles").alias("ts"),
        *[pl.col(f"{s}_{m}").alias(f"T{s}_{m}") for s in SCORES for m in MODES],
    )
    b = df.filter(~pl.col("is_true")).join(t, on="qid").filter(pl.col("incumbent_rank") < pl.col("tr"))
    cache = morgan_cache()
    idx, _, off = cache.arrays()
    fa = pack_morgan(np.asarray(idx), np.asarray(off), cache.rows(b["ts"], workers=8))
    fb = pack_morgan(np.asarray(idx), np.asarray(off), cache.rows(b["smiles"], workers=8))
    inter = np.bitwise_count(fa & fb).sum(1)
    union = np.bitwise_count(fa).sum(1) + np.bitwise_count(fb).sum(1) - inter
    return b.with_columns(tt=pl.Series(inter / np.maximum(union, 1))).with_columns(
        band=pl.when(pl.col("tt") < 0.5)
        .then(pl.lit("far"))
        .when(pl.col("tt") < 0.7)
        .then(pl.lit("mid"))
        .otherwise(pl.lit("near"))
    )


def band_table(cc: pl.DataFrame) -> dict:
    """Best spectral similarity to the query by relation, for np/pub truths and blockers on the filtered population.

    For each candidate and Tanimoto band, the best shift-augmented similarity over its relatives in that band (own key
    removed), plus its own key's best similarity where it has a measured own key. Medians over candidates with any
    relative in the band; and a within-query paired readout: for each query, truth vs each blocker, both having a
    relative in the band.
    """
    r = pl.read_parquet(OUT / "relations.parquet")
    roles = cc.select("c", "qid", "role", "pool")
    r = r.join(roles, on=["c", "qid"]).filter(pl.col("pool").is_in(["np", "pub"]), pl.col("role") != "other")
    r = r.with_columns(
        band=pl.when(pl.col("own"))
        .then(pl.lit("own key"))
        .when(pl.col("tan") >= 0.85)
        .then(pl.lit(">=.85"))
        .when(pl.col("tan") >= 0.7)
        .then(pl.lit(".7-.85"))
        .when(pl.col("tan") >= 0.5)
        .then(pl.lit(".5-.7"))
        .otherwise(pl.lit("<.5"))
    )
    best = r.group_by("c", "qid", "role", "band").agg(s=pl.col("s").max(), s_pl=pl.col("s_pl").max())
    med = best.group_by("band", "role").agg(n=pl.len(), s=pl.col("s").median(), s_pl=pl.col("s_pl").median())
    t = best.filter(pl.col("role") == "truth").select(
        "qid", "band", pl.col("s").alias("ts"), pl.col("s_pl").alias("tp")
    )
    bl = best.filter(pl.col("role") == "blocker").join(t, on=["qid", "band"])
    pair = bl.group_by("band").agg(
        n=pl.len(),
        win=(
            (pl.col("ts") > pl.col("s")).cast(pl.Float64)
            + 0.5 * (pl.col("ts") == pl.col("s")).cast(pl.Float64)
        ).mean(),
        win_pl=(
            (pl.col("tp") > pl.col("s_pl")).cast(pl.Float64)
            + 0.5 * (pl.col("tp") == pl.col("s_pl")).cast(pl.Float64)
        ).mean(),
    )
    # Like for like: candidates that have both a measured own key and a >= .85 relative.
    both = best.filter(pl.col("band").is_in(["own key", ">=.85"])).pivot(
        "band", index=["c", "role"], values="s"
    )
    both = both.drop_nulls()
    lfl = both.group_by("role").agg(
        n=pl.len(), own=pl.col("own key").median(), rel85=pl.col(">=.85").median()
    )
    return {
        "median": med.sort("band", "role").to_dicts(),
        "paired": pair.sort("band").to_dicts(),
        "like_for_like": lfl.to_dicts(),
    }


def pair_wins(p: pl.DataFrame) -> dict:
    res = {}
    for m in MODES:
        for s in SCORES:
            a, b = pl.col(f"T{s}_{m}").fill_null(-1.0), pl.col(f"{s}_{m}").fill_null(-1.0)
            w = p.with_columns(win=(a > b).cast(pl.Float64) + 0.5 * (a == b).cast(pl.Float64))
            res[f"{s}_{m}"] = {
                "all": float(w["win"].mean()),
                **{f"{k}": float(g["win"].mean()) for (k,), g in w.group_by("band")},
                **{f"pool_{k}": float(g["win"].mean()) for (k,), g in w.group_by("pool")},
            }
    res["n"] = {
        "all": p.height,
        **{k: g.height for (k,), g in p.group_by("band")},
        **{f"pool_{k}": g.height for (k,), g in p.group_by("pool")},
    }
    return res


def cross_fit(df: pl.DataFrame, feats: list[str], folds: int = 5) -> pl.DataFrame:
    """LambdaRank on the given features, folds by formula hash; returns out-of-fold scores."""
    d = (
        df.sort("qid")
        .with_columns(fold=(pl.col("formula").hash(7) % folds))
        .with_columns(y=pl.col("is_true").cast(pl.Int32))
    )
    X = d.select(feats).to_numpy().astype(np.float64)
    y = d["y"].to_numpy()
    f = d["fold"].to_numpy()
    qid = d["qid"].to_numpy()
    pred = np.zeros(len(d))
    for k in range(folds):
        tr, te = f != k, f == k
        _, gtr = np.unique(qid[tr], return_counts=True)
        m = lgb.LGBMRanker(
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1, n_jobs=8
        )
        m.fit(X[tr], y[tr], group=gtr)
        pred[te] = m.predict(X[te])
    return d.with_columns(oof=pl.Series(pred))


def main() -> None:
    c = pl.read_parquet(OUT / "cands.parquet")
    formula = pl.read_parquet(
        "/home/marvin/Documents/repositories/casmi/data/eval_lists/v1/queries.parquet",
        columns=["qid", "formula"],
    )
    w2 = (
        pl.read_parquet(
            "/home/marvin/Documents/repositories/casmi/data/eval_lists/v1/rows.parquet",
            columns=["qid", "metric_key", "source", "is_key_rep", "weight2_score"],
        )
        .filter(pl.col("source") == "listed", pl.col("is_key_rep"))
        .group_by("qid", "metric_key")
        .agg(pl.col("weight2_score").max())
    )
    c = c.join(formula, on="qid").join(w2, on=["qid", "metric_key"], how="left")
    # Queries whose truth is in the set (listed truth); others score 0 in every arm and are dropped from RR here.
    # Only queries whose truth is inside the top-TOP set: a truth added from beyond it would be the only row past
    # rank TOP, a label leak for any fitted arm.
    has = c.filter(pl.col("is_true"), pl.col("incumbent_rank") <= 30).select("qid").unique()
    c = c.join(has, on="qid", how="semi")
    res = {"queries": has.height, "rows": c.height}

    # Coverage: best relative Tanimoto (own key removed) for truths vs blockers vs other rivals.
    tr = c.filter(pl.col("is_true")).select("qid", pl.col("incumbent_rank").alias("trk"))
    cc = c.join(tr, on="qid").with_columns(
        role=pl.when(pl.col("is_true"))
        .then(pl.lit("truth"))
        .when(pl.col("incumbent_rank") < pl.col("trk"))
        .then(pl.lit("blocker"))
        .otherwise(pl.lit("other"))
    )
    cov = (
        cc.group_by("pool", "role")
        .agg(
            n=pl.len(),
            tan_rel_med=pl.col("tan_rel").median(),
            ge7=(pl.col("tan_rel") >= 0.7).mean(),
            ge85=(pl.col("tan_rel") >= 0.85).mean(),
            own_ref=pl.col("own_dep").fill_null(False).mean(),
            tan1_other_key=(pl.col("tan_rel") >= 0.999).mean(),
            smax_rel_med=pl.col("smax_rel").median(),
            smax_pl_rel_med=pl.col("smax_pl_rel").median(),
        )
        .sort("pool", "role")
    )
    res["coverage"] = cov.to_dicts()
    res["bands"] = band_table(cc)

    res["incumbent"] = summarize(c, rr_by(c, "incumbent_rank", descending=False))
    res["standalone"] = {f"{s}_{m}": summarize(c, rr_by(c, f"{s}_{m}")) for m in MODES for s in SCORES}

    p = pair_table(c)
    res["pairs"] = pair_wins(p)

    c = c.with_columns(
        inc=-pl.col("incumbent_rank").cast(pl.Float64).log(), own=pl.col("own_dep").cast(pl.Float64)
    )
    rel_spec = ["smax_rel", "tws_rel", "s1_rel"]
    rel_pl = ["smax_pl_rel", "tws_pl_rel", "s1_pl_rel"]
    dep_spec = ["smax_dep", "tws_dep", "s1_dep"]
    dep_pl = ["smax_pl_dep", "tws_pl_dep", "s1_pl_dep"]
    sets = {}
    # Relatives mode carries no own-key information, so it is free of the protocol artefact (C2/C3 truths never
    # have their own reference, while some rivals do). Deploy mode includes the own-key flag explicitly.
    for b in ("inc", "weight2_score"):
        sets[b] = [b]
        sets[f"{b}+rel_tan"] = [b, "tan_rel"]
        sets[f"{b}+rel_tan+rel_spec"] = [b, "tan_rel", *rel_spec]
        sets[f"{b}+rel_tan+rel_placebo"] = [b, "tan_rel", *rel_pl]
        sets[f"{b}+dep_own+dep_spec"] = [b, "own", "tan_dep", *dep_spec]
        sets[f"{b}+dep_own+dep_placebo"] = [b, "own", "tan_dep", *dep_pl]
    sets["rel_tan+rel_spec"] = ["tan_rel", *rel_spec]
    sets["rel_tan+rel_placebo"] = ["tan_rel", *rel_pl]
    res["fit"] = {}
    for name, f in sets.items():
        d = cross_fit(c.with_columns(pl.col(f).fill_null(-1.0)), f)
        res["fit"][name] = summarize(d, rr_by(d, "oof"))
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("queries", "incumbent", "fit")}, indent=1))


if __name__ == "__main__":
    main()
