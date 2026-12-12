"""Pair-feature control for the reference reader: LightGBM lambdarank over a list's candidates plus a null row.

Each candidate is summarised by `casmi.libmatch.pairs.candidate_features` (the same `S_MAX` scans x `K` drawn
references for every candidate) and by its place in the list (gap to the list's best value of the main
similarities); the null row has no candidate features, only the list's. Training lists are `train_v2` (sampled
with weight ~ count^-1/2 per query collection) plus the C2 twin of every C1 list (the truth's row removed, the null
row the target). 10% of anchor keys are held out for early stopping.

    python -m casmi.libmatch.control     # writes data/libmatch/control/v1/{model.txt, <eval list>.parquet}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.libmatch import pairs
from casmi.libmatch.lists import OUT as LISTS, Lists
from casmi.spectra import ROOT

S_MAX = 4
K = 4
N_TRAIN = 60_000
OUT = ROOT / "data/libmatch/control/v1"
EVAL = ("bench_rivals_v2", "bench_drop_v2", "np-series_drop_v2", "np-series_rivals_v2", "np-series_rivals_served_v2",
        "enveda-series_rivals_served_v2")
RELATIVE = ("ef_max", "ec_max", "es_max", "ef_scan_mean", "rule")


def feature_args() -> tuple:
    from casmi.data.library import reference_store
    from casmi.libmatch import store

    st = reference_store()
    a = store.arrays()
    ce = np.where(np.isnan(a["ce_lo"]), np.nan, (a["ce_lo"] + a["ce_hi"]) / 2).astype(np.float32)
    return (st.mz, st.intensity, st.peak_off, a["mode"], a["adduct"], a["domain"], a["precursor"], a["ce_unit"], ce,
            a["accurate"], a["n"], a["domain"])


def candidate_frame(lists: Lists, args: tuple, seed: int) -> pl.DataFrame:
    """One row per candidate: list index, candidate index within the list, truth flag, features, count."""
    draws = pairs.draw_refs(lists.r_off, K, np.random.default_rng(seed))
    f = pairs.candidate_features(lists.q_off, lists.q_rows, lists.c_off, lists.r_rows, draws, S_MAX, *args[:11])
    nc = np.diff(lists.c_off)
    li = np.repeat(np.arange(len(lists)), nc)
    ci = np.arange(len(li)) - lists.c_off[li]
    q_first = lists.q_rows[lists.q_off[:-1]]
    return pl.DataFrame({"li": li, "ci": ci, "truth": ci == lists.label[li],
                         "count": np.diff(lists.r_off).astype(np.float32),
                         **{n: f[:, j] for j, n in enumerate(pairs.FEATURES)}}).join(
        pl.DataFrame({"li": np.arange(len(lists)), "q_domain": args[11][q_first].astype(np.int8),
                      "q_scans": np.diff(lists.q_off).astype(np.int16)}), on="li")


def with_null(cands: pl.DataFrame, group: str = "g") -> pl.DataFrame:
    """Add list-relative columns and one null row per group; rows sorted by group, null row last."""
    rel = [(pl.col(c) - pl.col(c).max().over(group)).alias(f"{c}_gap") for c in RELATIVE]
    lst = [pl.col("ef_max").max().over(group).alias("list_ef_max"), pl.col("rule").max().over(group).alias("list_rule_max"),
           pl.len().over(group).alias("list_n").cast(pl.Float32)]
    c = cands.with_columns(*rel, *lst, is_null=pl.lit(0, pl.Int8))
    carry = [x for x in ("li",) if x in c.columns and x != group]
    per = c.group_by(group).agg(pl.col("list_ef_max", "list_rule_max", "list_n", "q_domain", "q_scans", *carry).first(),
                                (~pl.col("truth").any()).alias("truth"))
    null = per.with_columns(is_null=pl.lit(1, pl.Int8), ci=pl.lit(-1, pl.Int64))
    return pl.concat([c, null], how="diagonal_relaxed").sort(group, "is_null", "ci")


def columns(frame: pl.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ("g", "li", "ci", "truth", "count", "twin", "key_id", "lib", "w")]


def training_frame(args: tuple, seed: int = 0) -> pl.DataFrame:
    lists = Lists.load(LISTS / "train_v2")
    rng = np.random.default_rng(seed)
    meta = lists.meta.with_row_index("li")
    keep = np.diff(lists.c_off) > 0
    w = meta.with_columns(w=pl.len().over("lib").cast(pl.Float64) ** -0.5)["w"].to_numpy() * keep
    take = np.sort(rng.choice(len(lists), size=min(N_TRAIN, int(keep.sum())), replace=False, p=w / w.sum()))
    sub = _take(lists, take)
    cands = candidate_frame(sub, args, seed).join(
        meta[take].with_row_index("li2").select(pl.col("li2").cast(pl.Int64).alias("li"), "key_id", "lib"), on="li")
    c1 = cands.group_by("li").agg(pl.col("truth").any()).filter(pl.col("truth"))["li"]
    twins = cands.filter(pl.col("li").is_in(c1.implode()) & ~pl.col("truth")).with_columns(twin=pl.lit(True))
    allc = pl.concat([cands.with_columns(twin=pl.lit(False)), twins]).with_columns(
        g=pl.col("li") * 2 + pl.col("twin").cast(pl.Int64))
    return with_null(allc)


def _take(lists: Lists, idx: np.ndarray) -> Lists:
    """Sub-lists `idx` with re-based offsets."""
    def seg(off, data, sel):
        n = np.diff(off)[sel]
        starts = off[:-1][sel]
        pos = np.repeat(starts - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum())
        return np.concatenate([[0], np.cumsum(n)]).astype(np.int64), data[pos], pos

    q_off, q_rows, _ = seg(lists.q_off, lists.q_rows, idx)
    c_off, c_key, cpos = seg(lists.c_off, lists.c_key, idx)
    r_n = np.diff(lists.r_off)[cpos]
    r_starts = lists.r_off[:-1][cpos]
    rpos = np.repeat(r_starts - np.concatenate([[0], np.cumsum(r_n)[:-1]]), r_n) + np.arange(r_n.sum())
    r_off = np.concatenate([[0], np.cumsum(r_n)]).astype(np.int64)
    return Lists(q_off=q_off, q_rows=q_rows, c_off=c_off, c_key=c_key, r_off=r_off, r_rows=lists.r_rows[rpos],
                 label=lists.label[idx], meta=lists.meta[idx])


def train(frame: pl.DataFrame, threads: int = 4, seed: int = 0):
    import lightgbm as lgb

    keys = frame["key_id"].drop_nulls().unique().sort()
    val_keys = keys.sample(fraction=0.1, seed=seed)
    gkey = frame.group_by("g").agg(pl.col("key_id").drop_nulls().first())
    val_g = gkey.filter(pl.col("key_id").is_in(val_keys.implode()))["g"]
    is_val = frame["g"].is_in(val_g.implode()).to_numpy()
    cols = columns(frame)

    def ds(mask):
        f = frame.filter(pl.Series(mask))
        sizes = f.group_by("g", maintain_order=True).len()["len"].to_numpy()
        return lgb.Dataset(f.select(cols).to_numpy().astype(np.float32), label=f["truth"].cast(pl.Int8).to_numpy(),
                           group=sizes, feature_name=cols, free_raw_data=True)

    dtr, dva = ds(~is_val), ds(is_val)
    params = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05, "num_leaves": 63,
              "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambdarank_truncation_level": 30, "num_threads": threads, "seed": seed, "verbose": -1}
    booster = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    return booster, cols


def score(lists: Lists, booster, cols: list[str], args: tuple, seed: int = 1) -> pl.DataFrame:
    """Per candidate and null row (ci = -1) of every list: the control's score and the baseline columns."""
    cands = candidate_frame(lists, args, seed).with_columns(g=pl.col("li"))
    f = with_null(cands)
    s = booster.predict(f.select(cols).to_numpy().astype(np.float32), num_threads=4)
    return f.select("li", "ci", "truth", "count", "rule", "ef_max", "is_null").with_columns(gbm=pl.Series(s))


def rescore(names=EVAL) -> None:
    """Score lists (default: the evaluation lists) with the saved model."""
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(OUT / "model.txt"))
    args = feature_args()
    for name in names:
        score(Lists.load(LISTS / name), booster, booster.feature_name(), args).write_parquet(OUT / f"{name}.parquet")


def main() -> None:
    import sys

    from casmi import usage

    if sys.argv[1:2] == ["rescore"]:
        return rescore(tuple(sys.argv[2:]) or EVAL)

    OUT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        args = feature_args()
        frame = training_frame(args)
        booster, cols = train(frame)
        booster.save_model(str(OUT / "model.txt"))
        for name in EVAL:
            score(Lists.load(LISTS / name), booster, cols, args).write_parquet(OUT / f"{name}.parquet")
    imp = dict(zip(cols, booster.feature_importance("gain").round(1).tolist()))
    report = {"train_groups": int(frame["g"].n_unique()), "rows": frame.height, "best_iteration": booster.best_iteration,
              "gain": dict(sorted(imp.items(), key=lambda x: -x[1])), "usage": scope.report()}
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
