"""The class posterior: per query, out of fold, the probability that its truth is in no catalogue (class C3), from
list aggregates over the rows stage 2 scores. In the lab's panel the class is novelty: every C3 truth is in no
catalogue and (bar 1.5% of pub/C1) every C1/C2 truth is in one, so an oracle that knows the class demotes novel rivals in
C1/C2 lists and catalogued rivals in C3 lists, +.050 boardw raw on x-m1:mk@300
(docs/experiments/2026-11-23_ranker_iterations-after-xgb-parity.md).

The aggregates split the list into novel rows (in_pubchem, in_coconut and in_lotus all 0) and catalogued rows: each
spectral score's maximum in each group and their difference, the library match, the catalogued popularity maxima, the
group sizes and the list's shape. No pool flag and no ranker score. A LightGBM binary classifier is trained on every
trainable query of the arm's pools on its own family folds (`lab.arm_folds`), and each query is predicted by the fold
model that did not train on it.

Output (`--out`, a component table for `lab.py variant NAME --extra OUT --parent PARENT`): qid, ik14, `pc3` (the OOF
logit, one value per query) and `pc3_nov` (+pc3 on a novel row, -pc3 on a catalogued one: one split separates the
classes), with the classifier's OOF AUC per pool in OUT.json.

    python scripts/ranker/classpost.py --arm x-m1:mk --out data/tmp/ranker_20261121/classpost/pc3.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import lab

CATALOGUES = ("in_pubchem", "in_coconut", "in_lotus")
SPECTRAL = ("fwd_ll", "fwd_explained", "fwd_readout", "inv_max", "xe_max", "joint_max", "omni_total", "omni_ll",
            "anb_max")
LIBRARY = ("lib_sim_max", "lib_frag_max")
PRIOR = ("log_pc_literature", "log_pc_n_cids", "log_coconut_organisms")
LIST = ("n_cands", "n_formulas", "query_mass", "spec_n")
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 20,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "seed": 0,
          "deterministic": True, "verbosity": -1}
ROUNDS = 300


def list_features(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per qid of `rows` (qid, `novel`, and the SPECTRAL, LIBRARY, PRIOR and LIST columns, NaN missing): the
    aggregates the classifier reads, missing where a group is empty."""
    x = rows.with_columns(pl.col(c).fill_nan(None) for c in (*SPECTRAL, *LIBRARY, *PRIOR, *LIST))
    nov, cat = pl.col("novel"), ~pl.col("novel")
    aggs = [nov.sum().alias("n_novel"), cat.sum().alias("n_cat")]
    for c in SPECTRAL:
        aggs += [pl.col(c).filter(nov).max().alias(f"{c}_nov"), pl.col(c).filter(cat).max().alias(f"{c}_cat")]
    aggs += [pl.col(c).max().alias(c) for c in LIBRARY]
    aggs += [pl.col(c).filter(cat).max().alias(f"{c}_cat") for c in PRIOR]
    aggs += [pl.col(c).first().alias(c) for c in LIST]
    out = x.group_by("qid", maintain_order=True).agg(aggs)
    return out.with_columns((pl.col(f"{c}_nov") - pl.col(f"{c}_cat")).alias(f"{c}_dnov") for c in SPECTRAL).sort("qid")


def oof_logit(feats: np.ndarray, label: np.ndarray, folds: np.ndarray, train: np.ndarray,
              params: dict, rounds: int) -> np.ndarray:
    """Per query, the raw score of the fold model trained on the `train` queries of every other fold."""
    import lightgbm as lgb

    out = np.full(len(label), np.nan)
    for f in np.unique(folds):
        fit = train & (folds != f)
        b = lgb.train(params, lgb.Dataset(feats[fit], label=label[fit]), num_boost_round=rounds)
        out[folds == f] = b.predict(feats[folds == f], raw_score=True)
    return out


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Rank AUC (ties averaged)."""
    from scipy.stats import rankdata

    r = rankdata(score)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="x-m1:mk", help="the arm whose folds, pools and feature matrix are used")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=lab.THREADS)
    args = ap.parse_args()
    t0 = time.time()
    arm = lab.arm_of(args.arm)
    src = lab.tree(arm.variant)
    names = json.loads((src / "prep.json").read_text())["names"]
    X = lab.matrix(src, "X_full")
    need = (*CATALOGUES, *SPECTRAL, *LIBRARY, *PRIOR, *LIST)
    rows = pl.read_parquet(lab.LAB / "rows_full.parquet", columns=["qid", "ik14"])
    rows = rows.with_columns(pl.Series(c, np.asarray(X[:, names.index(c)], np.float64)) for c in need)
    rows = rows.with_columns(novel=pl.sum_horizontal(pl.col(c).fill_nan(0.0).fill_null(0.0) > 0
                                                     for c in CATALOGUES) == 0)
    q = pl.read_parquet(lab.LAB / "queries.parquet")
    # in the query table's order; a query without shortlist rows has every aggregate missing (n_novel, n_cat 0)
    feats = q.select("qid").join(list_features(rows), on="qid", how="left", maintain_order="left").with_columns(
        pl.col("n_novel", "n_cat").fill_null(0))
    print(f"{(feats['n_novel'] + feats['n_cat'] == 0).sum()} of {q.height} queries have no shortlist rows")
    folds = lab.arm_folds(q, arm)
    label = (q["cls"] == "C3").to_numpy().astype(np.int32)
    train = (q["trainable"] & q["pool"].is_in(list(arm.pools))).to_numpy()
    cols = [c for c in feats.columns if c != "qid"]
    F = feats.select(cols).to_numpy().astype(np.float64)
    logit = oof_logit(F, label, folds, train, PARAMS | {"num_threads": args.threads}, ROUNDS)
    pools = q["pool"].to_numpy()
    rep = {"arm": args.arm, "features": cols, "rounds": ROUNDS, "params": PARAMS,
           "auc": {"all": auc(logit[train], label[train])} | {
               p: auc(logit[train & (pools == p)], label[train & (pools == p)]) for p in np.unique(pools)},
           "c3_share": {p: float(label[pools == p].mean()) for p in np.unique(pools)}}
    qlog = pl.DataFrame({"qid": q["qid"], "pc3": logit})
    out = (rows.select("qid", "ik14", "novel").unique(["qid", "ik14"], keep="first", maintain_order=True)
           .join(qlog, on="qid", how="left")
           .with_columns(pc3_nov=pl.when("novel").then(pl.col("pc3")).otherwise(-pl.col("pc3")))
           .select("qid", "ik14", "pc3", "pc3_nov"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)
    rep["wall_s"] = time.time() - t0
    args.out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("auc", "c3_share", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
