"""Where C2 reciprocal rank is lost on W1's serving lists, and how c2 / F / inverse do standalone on the same rows.

    PYTHONPATH=src python scripts/c2rank/headroom.py OUT_DIR

Rows: W1's ranked shortlist (`ranked_v3frag_g_s2`, rank_score > 0), eval_v2g, every query. Writes `serving.parquet`
(one row per shortlist row with W1's scores, provenance, c2 terms, F readout, inverse) and prints per pool x class:
W1 RR, the truth-formula group's size and composition, and each scorer's within-group RR when it alone orders the
group (other formulas keep W1's values: exact, since the group's multiset of W1 values is permuted).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.metric import expected_rr, grouped_rr

ROOT = Path("/home/marvin/Documents/repositories/casmi")
EV = ROOT / "data/eval_v2g"
C2 = ROOT / "runs/aligned/c2/w1/scores"
KEYS = ["qid", "ik14"]
POOL_COLS = ["generated", "guided", "in_library", "in_coconut", "in_lotus", "pc_literature", "pc_patents", "pc_synonyms", "edit_kind"]


def serving() -> pl.DataFrame:
    ranked = (pl.scan_parquet(EV / "ranked_v3frag_g_s2.parquet").with_row_index("prow")
              .filter(pl.col("rank_score") > 0).collect(engine="streaming"))
    rows = ranked["prow"].to_numpy()
    pool = pl.scan_parquet(EV / "pool.parquet").select("ik14", *POOL_COLS).with_row_index("prow")
    pool = pool.filter(pl.col("prow").is_in(rows)).collect(engine="streaming")
    if not (pool["ik14"] == ranked["ik14"]).all():
        raise ValueError("ranked and pool rows are not aligned")
    df = ranked.hstack(pool.drop("prow", "ik14"))
    f = pl.read_parquet(EV / "shortlist_v3_frag_nosid_f.parquet", columns=[*KEYS, "formula", "smiles"])
    df = df.join(f, on=KEYS, how="left")
    for name, col in (("writer_canon", "c2_canon"), ("writer_prior", "c2_prior"), ("writer_pmi", "c2_pmi")):
        df = df.join(pl.read_parquet(C2 / f"{name}.parquet").rename({"score": col}), on=KEYS, how="left")
    df = df.join(pl.read_parquet(EV / "scores/fwd_v2_readout.parquet"), on=KEYS, how="left")
    inv = pl.scan_parquet(EV / "scores/inv_v3_frag.parquet").select(*KEYS, "joint_mean").join(
        df.lazy().select(KEYS), on=KEYS, how="semi").collect(engine="streaming")
    df = df.join(inv, on=KEYS, how="left")
    # truth as the metric defines it: the row's competition key (casmi.chem.metric_key: stereo-free,
    # tautomer-canonical InChIKey-14, cached by SMILES) equals the query's key. The ranked file's is_true is older and
    # misses keys whose ik14 differs (kept as is_true_ranked for audit).
    from casmi.eval.candidates import metric_keys

    mk = metric_keys(df["smiles"].drop_nulls().unique().to_list(), 4)
    q = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["key"]).with_row_index("qid")
    df = (df.rename({"is_true": "is_true_ranked"}).join(mk.rename({"key": "mkey"}), on="smiles", how="left")
          .join(q.rename({"key": "qkey"}), on="qid", how="left")
          .with_columns(is_true=(pl.col("mkey") == pl.col("qkey")).fill_null(False)).drop("qkey"))
    tf = df.filter("is_true").group_by("qid").agg(tf=pl.col("formula").first())
    return df.join(tf, on="qid", how="left").with_columns(group=pl.col("formula") == pl.col("tf"))


def collapse(mkey: np.ndarray, v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One row per metric key (rows sorted by key; a null key stays its own row): the key's best finite value (NaN if
    none is scored) and whether it is the truth."""
    known = np.array([k is not None for k in mkey])
    if known.all() and len(mkey) and (mkey[1:] != mkey[:-1]).all():
        return v, t
    vk, tk, mk = v[known], t[known], mkey[known]
    start = np.flatnonzero(np.r_[True, mk[1:] != mk[:-1]]) if len(mk) else np.zeros(0, np.int64)
    w = np.where(np.isfinite(vk), vk, -np.inf)
    best = np.maximum.reduceat(w, start) if len(mk) else w
    best = np.where(np.isfinite(best), best, np.nan)
    tt = np.logical_or.reduceat(tk, start) if len(mk) else tk
    return np.r_[best, v[~known]], np.r_[tt, t[~known]]


def rr_reorder(df: pl.DataFrame, col: str | None) -> pl.DataFrame:
    """Per query with a listed truth: expected RR (`casmi.metric.grouped_rr`, the shared missing-score policy) when
    `col` orders the truth-formula group: the group's scored rows take its best W1 values in col's order (col's
    ties share the mean of the values they span), its rows col did not score become unscored (below every finite
    truth, never tied; an unscored truth is a miss); other formulas keep their W1 values. col None = W1 itself."""
    out = []
    for (qid,), g in df.filter(pl.col("tf").is_not_null()).group_by("qid"):
        g = g.sort("mkey")
        v = g["rank_score"].to_numpy().astype(np.float64)
        t = g["is_true"].to_numpy()
        mkey = g["mkey"].to_numpy()
        grp = g["group"].to_numpy()
        new = v.copy()
        if col is not None:
            s = g[col].to_numpy()[grp].astype(np.float64)
            ok = np.isfinite(s)
            gv = np.full(grp.sum(), np.nan)
            if ok.any():
                vals = np.sort(v[grp])[::-1][: ok.sum()]
                o = np.argsort(-s[ok], kind="stable")
                so = s[ok][o]
                rid = np.cumsum(np.r_[True, so[1:] != so[:-1]]) - 1
                m = np.bincount(rid, vals) / np.bincount(rid)
                sv = np.empty(ok.sum())
                sv[o] = m[rid]
                gv[ok] = sv
            new[grp] = gv
        # the issued list holds one row per metric key: each key keeps its best-scored drawing
        new, t = collapse(mkey, new, t)
        out.append((qid, float(grouped_rr(np.zeros(1, np.int64), t, new)[0])))
    return pl.DataFrame(out, schema=["qid", "rr"], orient="row")


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        df = serving()
        df.write_parquet(out / "serving.parquet")
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").select("qid", "pool", "cls")
        g = df.filter("group")
        comp = (g.group_by("qid").agg(
            n_group=pl.len(), gen=pl.col("generated").mean(), lib=pl.col("in_library").mean(),
            np_db=(pl.col("in_coconut") | pl.col("in_lotus")).mean(),
            c2_cov=pl.col("c2_canon").is_not_null().mean(), f_cov=pl.col("fwd_readout").is_not_null().mean(),
            n_list=pl.len()))
        n_list = df.group_by("qid").agg(n_list=pl.len(), n_formulas=pl.col("formula").n_unique())
        res = q.join(n_list, on="qid", how="left").join(comp.drop("n_list"), on="qid", how="left")
        for name, col in (("W1", None), ("c2", "c2_canon"), ("c2prior", "c2_prior"), ("c2pmi", "c2_pmi"),
                          ("F", "fwd_readout"), ("inv", "joint_mean"), ("W1grp", "rank_score")):
            r = rr_reorder(df, col).select("qid", pl.col("rr").alias(f"rr_{name}"))
            res = res.join(r, on="qid", how="left")
        # oracle: truth first within its group (other formulas keep W1 values)
        o = (df.filter(pl.col("tf").is_not_null()).group_by("qid").agg(
            b_orc=(pl.col("rank_score").filter(~pl.col("group")) > pl.col("rank_score").filter("group").max()).sum()))
        o = o.with_columns(rr_orc=pl.Series(expected_rr(o["b_orc"].to_numpy().astype(np.int64), np.zeros(o.height, np.int64))))
        res = res.join(o, on="qid", how="left")
        res.write_parquet(out / "headroom.parquet")
        cols = [c for c in res.columns if c.startswith("rr_")]
        pl.Config.set_tbl_cols(30)
        pl.Config.set_tbl_width_chars(250)
        print(res.with_columns(pl.col(cols).fill_null(0)).group_by("pool", "cls").agg(
            pl.len(), listed=pl.col("n_group").is_not_null().mean(), n_group=pl.col("n_group").median(),
            gen=pl.col("gen").mean(), lib=pl.col("lib").mean(), np_db=pl.col("np_db").mean(),
            c2_cov=pl.col("c2_cov").mean(), *[pl.col(c).mean().round(3) for c in cols]).sort("pool", "cls"))
    print(scope.report())


if __name__ == "__main__":
    main()
