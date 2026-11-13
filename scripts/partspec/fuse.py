"""The part-spectrum score (`casmi.generate.partspec`) as a feature of W1's served rows: does it move W1's stage-2
ranking? Served rows only (W1's stage-2 shortlist); no generated row is admitted.

    python scripts/partspec/fuse.py [--work data/tmp/partspec/admit_work]

Arms, each against `w1` (the stored stage-2 score), paired per query:
    blend       s2 + w * (partspec - the query's best partspec), rows without an indexed cut at the query's mean
                deficit; w chosen on the other folds (W1's query folds)
    s3          a LightGBM lambdarank over (s2, its within-query rank and gap to the best, partspec, has_cut,
                partspec's gap to the query's best and rank, the query's share of rows with a cut and number of
                energy classes) boosted from s2 as the
                initial score, out of fold on W1's folds; `s3_nppub` fits on np and pub queries only
                (`casmi.eval.report.TRAIN_POOLS`)
The `_non_np` case (truths cleared of NP annotations) reuses W1's `rank_score_non_np` as s2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi.eval.report import bootstrap, reciprocal_ranks
from casmi.queries import read_queries
from casmi.rank import query_folds

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data/eval_v2g"
KEYS = ["qid", "ik14"]
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32)


def table(work: Path) -> pl.DataFrame:
    f = pl.read_parquet(work / "shortlist_partspec.parquet")
    s2 = (pl.scan_parquet(E / "ranked_v3frag_g_s2.parquet").join(f.lazy().select(KEYS), on=KEYS, how="semi").collect())
    pool = (pl.scan_parquet(E / "pool.parquet").select(*KEYS, "pc_literature", "pc_patents", "pc_synonyms")
            .join(f.lazy().select(KEYS), on=KEYS, how="semi").collect())
    uq = pl.scan_parquet(E / "pool.parquet").select(pl.col("qid").unique()).collect()["qid"].sort().to_numpy()
    folds = pl.DataFrame({"qid": uq, "fold": query_folds(len(uq), 5, 0)}).cast({"qid": pl.UInt32})
    t = f.join(s2, on=KEYS).join(pool, on=KEYS).join(folds, on="qid").sort(KEYS)
    # W1's final score lifts the shortlist above the rest by a per-table constant; within a query only gaps matter.
    lift = pl.col("rank_score").max().over("qid")
    return t.with_columns(
        s2=pl.col("rank_score") - lift, s2_non_np=pl.col("rank_score_non_np") - pl.col("rank_score_non_np").max().over("qid"),
        no_spectrum=pl.col("partspec").is_nan(), has_cut=pl.col("partspec").is_not_nan() & (pl.col("partspec") > 0),
    ).with_columns(ps=pl.when("has_cut").then("partspec"))


def features(t: pl.DataFrame, s2: str) -> pl.DataFrame:
    best = pl.col("ps").max().over("qid")
    return t.select(
        s2=pl.col(s2), s2_rank=pl.col(s2).rank("ordinal", descending=True).over("qid").cast(pl.Float32),
        ps=pl.col("ps"), has_cut=pl.col("has_cut").cast(pl.Float32), ps_gap=best - pl.col("ps"),
        ps_rank=pl.col("ps").rank("min", descending=True).over("qid").cast(pl.Float32),
        cut_share=pl.col("has_cut").mean().over("qid").cast(pl.Float32), ps_best=best,
        ps_z=(pl.col("ps") - pl.col("ps").mean().over("qid")) / pl.col("ps").std().over("qid"))


def blend(t: pl.DataFrame, s2: str, w: float | np.ndarray) -> np.ndarray:
    """s2 + w * deficit, per row weight `w`: deficit is partspec minus the query's best; rows without a cut take the
    mean deficit of the query's rows with one (no evidence, not bad evidence)."""
    d = t.select("qid", d=pl.col("ps") - pl.col("ps").max().over("qid")).with_columns(
        pl.col("d").fill_null(pl.col("d").mean().over("qid")).fill_null(0.0))
    return t[s2].to_numpy() + w * d["d"].to_numpy()


def rr(t: pl.DataFrame, score: np.ndarray, score_nn: np.ndarray, name: str) -> pl.DataFrame:
    c = t.select(*KEYS, "is_true", pl.Series(name, score), pl.Series(f"{name}_non_np", score_nn))
    return reciprocal_ranks(c, name).rename({"rr": name})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/tmp/partspec/admit_work")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    t = table(a.work)
    queries = read_queries(ROOT / "data/splits/queries.parquet").select("qid", "pool", "cls", "nn_lib")
    fold = t["fold"].to_numpy()
    qfold = t.group_by("qid").agg(pl.col("fold").first())
    arms = {"w1": (t["s2"].to_numpy(), t["s2_non_np"].to_numpy())}

    # blend: per held-out fold the weight with the best mean rr on the other folds' queries
    per_w = {w: rr(t, blend(t, "s2", w), blend(t, "s2_non_np", w), "x").join(qfold, on="qid") for w in WEIGHTS}
    chosen, wrow = {}, np.zeros(t.height)
    for f in range(5):
        chosen[f] = max(WEIGHTS, key=lambda w: per_w[w].filter(pl.col("fold") != f)["x"].sum())
        wrow[fold == f] = chosen[f]
    arms["blend"] = (blend(t, "s2", wrow), blend(t, "s2_non_np", wrow))
    sweep = {str(w): float(per_w[w].join(queries, on="qid").filter(pl.col("pool") != "e180")["x"].mean()) for w in WEIGHTS}

    x, x_nn = features(t, "s2"), features(t, "s2_non_np")
    names = x.columns
    s2, s2_nn = arms["w1"]
    y, qid = t["is_true"].to_numpy().astype(np.int32), t["qid"].to_numpy()
    pool_of = dict(zip(queries["qid"], queries["pool"], strict=True))
    nppub = np.array([pool_of[q] != "e180" for q in qid])
    has_truth = np.isin(qid, np.unique(qid[y == 1]))
    params = {"objective": "lambdarank", "lambdarank_truncation_level": 25, "learning_rate": 0.05, "num_leaves": 15,
              "min_data_in_leaf": 200, "feature_fraction": 0.9, "verbose": -1, "num_threads": a.threads, "seed": 0}
    gains = {}
    for arm, train_ok in (("s3", has_truth), ("s3_nppub", has_truth & nppub)):
        out, out_nn = np.zeros(t.height), np.zeros(t.height)
        gain = np.zeros(len(names))
        for f in range(5):
            tr = train_ok & (fold != f)
            groups = np.unique(qid[tr], return_counts=True)[1]  # the table is qid-sorted
            data = lgb.Dataset(x.filter(pl.Series(tr)).to_numpy(), y[tr], group=groups, feature_name=names, init_score=s2[tr])
            b = lgb.train(params, data, 100)
            te = fold == f
            out[te] = s2[te] + b.predict(x.filter(pl.Series(te)).to_numpy(), raw_score=True)
            out_nn[te] = s2_nn[te] + b.predict(x_nn.filter(pl.Series(te)).to_numpy(), raw_score=True)
            gain += b.feature_importance("gain")
        arms[arm] = (out, out_nn)
        gains[arm] = dict(zip(names, (gain / gain.sum()).round(3).tolist(), strict=True))

    per = queries
    for name, (s, s_nn) in arms.items():
        per = per.join(rr(t, s, s_nn, name), on="qid", how="left")
    per = per.with_columns(pl.col(list(arms)).fill_null(0.0))
    cov = t.group_by("qid").agg(pl.col("has_cut").mean().alias("cut_share"), pl.col("no_spectrum").first(),
                                pl.col("has_cut").filter("is_true").any().alias("truth_cut"), pl.col("is_true").any().alias("truth_served"))
    per = per.join(cov, on="qid", how="left")
    per.write_parquet(a.work / "fuse_per_query.parquet")
    rng = np.random.default_rng(0)
    res = {"blend_weights": chosen, "blend_sweep_nppub_mrr": sweep, "gain": gains, "cells": {}}
    cells = [(f"{p} {c}", (pl.col("pool") == p) & (pl.col("cls") == c)) for p, c in per.select("pool", "cls").unique().sort("pool", "cls").iter_rows()]
    cells += [(p, pl.col("pool") == p) for p in ("e180", "np", "pub")]
    cells += [("np+pub, truth has a cut", (pl.col("pool") != "e180") & pl.col("truth_cut").fill_null(False)),
              ("np+pub, truth served without a cut", (pl.col("pool") != "e180") & pl.col("truth_served").fill_null(False) & ~pl.col("truth_cut").fill_null(False))]
    for name, sel in cells:
        c = per.filter(sel)
        cell = {"n": c.height, "w1": round(float(c["w1"].mean()), 4), "cut_share": round(float(c["cut_share"].mean() or 0), 3),
                "truth_cut": round(float(c["truth_cut"].fill_null(False).mean()), 3), "no_spectrum": round(float(c["no_spectrum"].fill_null(True).mean()), 3)}
        for arm in arms:
            if arm == "w1":
                continue
            d = (c[arm] - c["w1"]).to_numpy()
            bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            cell[arm] = {"delta": round(float(d.mean()), 4), "ci95": [round(float(v), 4) for v in np.quantile(bs, [0.025, 0.975])],
                         "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum())}
        res["cells"][name] = cell
    cands = t.select(*KEYS, "is_true", "pc_literature", "pc_patents", "pc_synonyms",
                     *(pl.Series(n, s) for n, (s, _) in arms.items()), *(pl.Series(f"{n}_non_np", s) for n, (_, s) in arms.items()))
    res["headline"] = bootstrap(cands, queries, list(arms), n=4000).to_dicts()
    (a.work / "fuse.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
