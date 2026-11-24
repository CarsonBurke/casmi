"""Leak-safe anatomy of where and why current scorers fail on the 2-25 band (and 26-500).

Reads frozen evaluation artifacts on disk (no GPU, no new scoring):
  Part A: bench v3 dev W1 shortlist (`data/tmp/ranker_20261121/` + `data/aligned/c2tables/v1/eval/`)
          using strict `mkey` (stereo-free, tautomer-canonical InChIKey14) deduplication.
  Part B: clean series-held-out novel NP panel (`data/tmp/verifier_20261122/np500/` + `s1-p` scores)
          with permuted-spectrum controls and per-channel (`ll`, `r_cell`, `r_list`, `spec_max/mean/min`) reads.

Writes summary JSON + compact tables to `data/tmp/gemini_20261124/diag_2_25/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS",
             "RAYON_NUM_THREADS"):
    os.environ.setdefault(_var, os.environ.get("CASMI_THREADS", "4"))

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from casmi.eval.report import query_weights
from casmi.fusion import fused
from casmi.metric import grouped_rr
from casmi.queries import read_queries

ROOT = Path("/home/marvin/Documents/repositories/casmi")
LAB = ROOT / "data/tmp/ranker_20261121"
C2_DIR = ROOT / "data/aligned/c2tables/v1/eval"
NP500 = ROOT / "data/tmp/verifier_20261122/np500"
S1P_NP500 = ROOT / "data/tmp/inverse2_20261121/s1b/np500/s1-p"
PEAKS_PATH = ROOT / "data/tmp/npchem_20261121/peaks/bench_v3_dev.parquet"
POP_PATH = ROOT / "data/tmp/omnifull_20261120/s2/popularity.parquet"
OUT = ROOT / "data/tmp/gemini_20261124/diag_2_25"

BOARD_MIX = {c: v / 0.96 for c, v in {"C1": 0.22, "C2": 0.55, "C3": 0.19}.items()}
BOARDW = {f"{p}/{c}": w / 2 for c, w in BOARD_MIX.items() for p in ("np", "pub")}


def load_arm_oof(arm: str, rung: int) -> np.ndarray:
    d = LAB / "arms" / arm
    ladder = json.loads((d / "fit.json").read_text())["ladder"]
    oof = np.load(d / "oof.npy", mmap_mode="r")
    return np.asarray(oof[ladder.index(rung)], dtype=np.float64)


def load_variant_cols(variant: str, cols: list[str]) -> dict[str, np.ndarray]:
    vdir = LAB / "variants" / variant
    names = json.loads((vdir / "prep.json").read_text())["names"]
    lay_path = vdir / "layout.json"
    if lay_path.exists():
        lay = json.loads(lay_path.read_text())
        pdir = LAB if not lay["parent"] else LAB / "variants" / lay["parent"]
        pnames = json.loads((pdir / "prep.json").read_text())["names"]
        Xp = np.load(pdir / "X_full.npy", mmap_mode="r")
        Xo = np.load(vdir / "X_full.npy", mmap_mode="r")
        n_p = len(pnames)
        out = {}
        for c in cols:
            idx = names.index(c)
            out[c] = np.asarray(Xp[:, idx] if idx < n_p else Xo[:, idx - n_p], dtype=np.float64)
        return out
    X = np.load(vdir / "X_full.npy", mmap_mode="r")
    return {c: np.asarray(X[:, names.index(c)], dtype=np.float64) for c in cols}


def key_ranks_and_rr(df: pl.DataFrame, score_col: str, key_col: str = "mkey_str") -> pl.DataFrame:
    """Compute strict metric-key deduplicated rank (1-based; null if unlisted/unscored)
    and expected-tie RR@25 via `casmi.metric.grouped_rr` per query."""
    sub = df.select("qid", key_col, "is_true", pl.col(score_col).alias("s")).sort("qid")
    qids = sub["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    uniq_q = qids[starts]
    is_true = sub["is_true"].to_numpy()
    scores = sub["s"].fill_null(np.nan).to_numpy().astype(np.float64)
    scores = np.where(np.isfinite(scores), scores, np.nan)
    keys = sub[key_col].to_numpy()
    rr_vals = grouped_rr(starts, is_true, scores, keys=keys)
    # Key-level truth expected rank (1 + strict better + 0.5*ties) among finite rivals
    kdf = (
        sub.with_columns(pl.when(pl.col("s").is_finite()).then(pl.col("s")).otherwise(None).alias("sf"))
        .group_by("qid", key_col)
        .agg(
            pl.col("is_true").any().alias("is_true"),
            pl.col("sf").max().alias("s"),
        )
    )
    t_s = kdf.filter("is_true").group_by("qid").agg(pl.col("s").max().alias("t_s"))
    j = kdf.join(t_s, on="qid", how="left")
    ranks = (
        j.filter(~pl.col("is_true"))
        .group_by("qid")
        .agg(
            (pl.col("s").is_not_null() & (pl.col("s") > pl.col("t_s"))).sum().alias("n_better"),
            (pl.col("s").is_not_null() & (pl.col("s") == pl.col("t_s"))).sum().alias("n_tied"),
            pl.col("t_s").first().alias("t_s"),
        )
        .with_columns(
            pl.when(pl.col("t_s").is_not_null())
            .then(1.0 + pl.col("n_better") + 0.5 * pl.col("n_tied"))
            .otherwise(None)
            .alias("rank")
        )
        .select("qid", "rank")
    )
    out = pl.DataFrame({"qid": uniq_q.astype(np.uint32), "rr": rr_vals}).join(ranks, on="qid", how="left")
    out = out.join(t_s, on="qid", how="left").with_columns(
        pl.when(pl.col("rank").is_null() & pl.col("t_s").is_not_null()).then(1.0).otherwise(pl.col("rank")).alias("rank")
    ).drop("t_s")
    return out


def fuse_2q_within_formula(df: pl.DataFrame, base_col: str, q_col: str = "c2_q_cond", w: float = 2.0) -> pl.Series:
    """Exact within-(qid, formula) +w*q fusion (only reorders candidates inside each formula group, matching served +2q)."""
    # Match lab.py / readout.fuse_q: shift q inside each (qid, formula) or add w * (q - mean/max)?
    # Let's check: served fusion shifts base + w * q within each formula while preserving formula-group max?
    # Actually let's check readout.fuse_q logic: for a fixed formula group, adding w*q changes within-formula order;
    # to preserve cross-formula order (since q is only calibrated within formula), centre q per (qid, formula) or use
    # q_cond - max(q_cond) per (qid, formula)? Wait: we can check against pairs.parquet's weight2_score vs w1_score!
    # We'll calibrate exact formula shift from pairs.parquet inside part_a.
    raise NotImplementedError


def part_a() -> dict:
    print("=== PART A: bench v3 dev W1 shortlist ===")
    queries = pl.read_parquet(LAB / "queries.parquet")
    # Load obscurity weights matching lab.py
    if POP_PATH.exists():
        w = query_weights(read_queries(ROOT / "data/splits/queries.parquet"), pl.read_parquet(POP_PATH),
                          pools={"np": 1.0, "pub": 1.0})
    else:
        # fallback to finding popularity.parquet
        pop = next(ROOT.glob("data/**/popularity.parquet"))
        w = query_weights(read_queries(ROOT / "data/splits/queries.parquet"), pl.read_parquet(pop),
                          pools={"np": 1.0, "pub": 1.0})
    queries = queries.join(w, on="qid", how="left").with_columns(
        w_obs=(pl.col("w") / pl.col("w").mean().over("pool", "cls")).fill_null(1.0),
        cell=pl.col("pool") + "/" + pl.col("cls"),
    ).drop("w")
    if PEAKS_PATH.exists():
        queries = queries.join(pl.read_parquet(PEAKS_PATH, columns=["qid", "peaks", "max_peaks"]) if "max_peaks" in pl.read_parquet_schema(PEAKS_PATH) else pl.read_parquet(PEAKS_PATH), on="qid", how="left")

    rows = pl.read_parquet(LAB / "rows_full.parquet")
    rows = rows.with_columns(
        pl.col("mkey").cast(pl.String).alias("mkey_str")
    )

    # Load selected raw columns from mk, mk-s1p, mk-m1
    mk_cols = [
        "inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max",
        "fwd_ll", "fwd_explained", "fwd_readout",
        "omni_total", "omni_ll", "omni_r_cell", "omni_r_list",
        "omni_spec_max", "omni_spec_mean", "omni_spec_min",
        "lib_sim_max", "anb_max",
        "log_pc_literature", "log_pc_n_cids", "in_pubchem", "in_coconut", "in_lotus",
        "in_library", "generated", "guided", "n_routes", "spec_n", "query_mass", "formula_isomers",
    ]
    mk_feats = load_variant_cols("mk", mk_cols)
    s1p_feats = load_variant_cols("mk-s1p", ["inv_mean", "xe_mean", "joint_mean"])
    # Check m1 column names
    m1_names = json.loads((LAB / "variants/mk-m1/prep.json").read_text())["names"]
    m1_raw = [n for n in m1_names if "m1" in n and not any(n.endswith(s) for s in ("_gap", "_pct", "_fgap", "_fmax_gap", "_fmean"))]
    m1_feats = load_variant_cols("mk-m1", m1_raw) if m1_raw else {}

    # Load OOF scores
    s_em1 = load_arm_oof("e-m1:mk", 300)
    s_noprov = load_arm_oof("e-m1-noprov:mk", 300)

    df = rows.with_columns(
        pl.Series("s_em1", s_em1),
        pl.Series("s_noprov", s_noprov),
        *(pl.Series(k, v) for k, v in mk_feats.items()),
        pl.Series("s1p_inv", s1p_feats["inv_mean"]),
        pl.Series("s1p_xe", s1p_feats["xe_mean"]),
        pl.Series("s1p_joint", s1p_feats["joint_mean"]),
        *(pl.Series(f"m1_{k.split('.')[-1]}", v) for k, v in m1_feats.items()),
    )

    # Join c2 writer scores & tanimoto by (qid, metric_key)
    c2 = pl.read_parquet(C2_DIR / "pairs.parquet", columns=[
        "qid", "metric_key", "q_cond", "q_prior", "w1_score", "weight2_score", "listed"
    ]).with_columns(pl.read_parquet(C2_DIR / "tanimoto.parquet")["tanimoto"])
    c2_agg = (
        c2.filter(pl.col("q_cond").is_finite())
        .group_by("qid", "metric_key")
        .agg(
            pl.col("q_cond").max().alias("c2_q_cond"),
            pl.col("q_prior").max().alias("c2_q_prior"),
            (pl.col("q_cond") - pl.col("q_prior")).max().alias("c2_pmi"),
            pl.col("tanimoto").max().alias("tanimoto"),
            pl.col("w1_score").max().alias("c2_w1"),
            pl.col("weight2_score").max().alias("c2_w2"),
        )
    )
    df = df.join(c2_agg, left_on=["qid", "mkey_str"], right_on=["qid", "metric_key"], how="left")
    # Exact +2q fusion matching casmi.fusion.fused / readout.fuse_q
    f_in = df.select(
        "qid", "formula",
        pl.when(pl.col("s_em1").is_finite()).then(pl.col("s_em1")).otherwise(None).alias("s_em1_2q"),
        pl.when(pl.col("c2_q_cond").is_finite()).then(pl.col("c2_q_cond")).otherwise(None).alias("q"),
    )
    df = df.with_columns(fused(f_in, "q", 2.0, ["s_em1_2q"])["s_em1_2q"])

    # 1. Rank-band breakdown for s_em1, s_em1_2q, s_noprov across all (pool, cls) cells
    out: dict = {"part_a": {}, "part_b": {}}
    band_summary = {}
    for name, col in [("e-m1:mk@300", "s_em1"), ("e-m1:mk@300+2q", "s_em1_2q"), ("e-m1-noprov@300", "s_noprov")]:
        kr = key_ranks_and_rr(df, col)
        qkr = queries.join(kr, on="qid", how="left").with_columns(
            pl.col("rr").fill_null(0.0),
            band=pl.when(pl.col("rank").is_null()).then(pl.lit("unlisted"))
            .when(pl.col("rank") <= 1.0).then(pl.lit("r1"))
            .when(pl.col("rank") <= 5.0).then(pl.lit("r2_5"))
            .when(pl.col("rank") <= 25.0).then(pl.lit("r6_25"))
            .otherwise(pl.lit("r26_500")),
        )
        cells_res = {}
        bw_rr = 0.0
        bw_loss = {b: 0.0 for b in ("r1", "r2_5", "r6_25", "r26_500", "unlisted")}
        for cell_name in sorted(qkr["cell"].unique().to_list()):
            sub = qkr.filter(pl.col("cell") == cell_name)
            w_arr = sub["w_obs"].to_numpy()
            rr_arr = sub["rr"].to_numpy()
            bands = sub["band"].to_numpy()
            wsum = w_arr.sum()
            rr_w = float((w_arr * rr_arr).sum() / wsum)
            rr_u = float(rr_arr.mean())
            loss_by_band_w = {}
            cnt_by_band = {}
            for b in ("r1", "r2_5", "r6_25", "r26_500", "unlisted"):
                m = bands == b
                loss_by_band_w[b] = float((w_arr[m] * (1.0 - rr_arr[m])).sum() / wsum)
                cnt_by_band[b] = int(m.sum())
                if cell_name in BOARDW:
                    bw_loss[b] += BOARDW[cell_name] * loss_by_band_w[b]
            if cell_name in BOARDW:
                bw_rr += BOARDW[cell_name] * rr_w
            cells_res[cell_name] = {
                "n": int(sub.height),
                "rr_unw": round(rr_u, 4),
                "rr_obs": round(rr_w, 4),
                "loss_obs": {k: round(v, 4) for k, v in loss_by_band_w.items()},
                "counts": cnt_by_band,
            }
        band_summary[name] = {
            "boardw_rr": round(bw_rr, 4),
            "boardw_loss_by_band": {k: round(v, 4) for k, v in bw_loss.items()},
            "cells": cells_res,
        }
    out["part_a"]["rank_bands"] = band_summary

    # 2. Deep anatomy of 2-25 (and 26-500) blocking pairs under e-m1:mk@300+2q AND e-m1-noprov@300
    # Aggregate df to key-level per query, keeping the best drawing under s_em1_2q
    scorers = [
        "omni_total", "omni_ll", "omni_r_cell", "omni_r_list", "omni_spec_mean", "omni_spec_max", "omni_spec_min",
        "fwd_ll", "fwd_explained", "fwd_readout",
        "inv_mean", "xe_mean", "joint_mean",
        "s1p_inv", "s1p_xe", "s1p_joint",
        "c2_q_cond", "c2_q_prior", "c2_pmi",
        "anb_max", "lib_sim_max",
    ]
    if "m1_omni_total" in df.columns:
        scorers.append("m1_omni_total")

    # Key-level deduplication (best drawing per metric_key according to s_em1_2q)
    kdf = (
        df.sort("s_em1_2q", descending=True, nulls_last=True)
        .group_by("qid", "mkey_str", maintain_order=True)
        .agg(
            pl.col("is_true").any().alias("is_true"),
            pl.all().exclude("is_true", "qid", "mkey_str").first(),
        )
    )
    kdf = kdf.with_columns(
        rank_2q=pl.col("s_em1_2q").rank("ordinal", descending=True).over("qid"),
        rank_em1=pl.col("s_em1").rank("ordinal", descending=True).over("qid"),
        rank_noprov=pl.col("s_noprov").rank("ordinal", descending=True).over("qid"),
    )
    # Within-formula standalone MRR@25 for EVERY scorer on C2 & C3 queries (truth formula rows only!)
    truth_f = kdf.filter("is_true").group_by("qid").agg(pl.col("formula").first().alias("tf"))
    wf = kdf.join(truth_f, on="qid", how="inner").filter(pl.col("formula") == pl.col("tf"))
    wf_mrr = {}
    wf_sorted = wf.sort("qid")
    wf_qids = wf_sorted["qid"].to_numpy()
    wf_starts = np.flatnonzero(np.r_[True, wf_qids[1:] != wf_qids[:-1]])
    wf_uq = wf_qids[wf_starts]
    wf_it = wf_sorted["is_true"].to_numpy()
    wf_ks = wf_sorted["mkey_str"].to_numpy()
    for sc in scorers + ["s_em1", "s_em1_2q", "s_noprov"]:
        if sc not in wf_sorted.columns:
            continue
        sv = wf_sorted[sc].fill_null(np.nan).to_numpy().astype(np.float64)
        sv = np.where(np.isfinite(sv), sv, np.nan)
        rrs = grouped_rr(wf_starts, wf_it, sv, keys=wf_ks)
        tmp = queries.join(pl.DataFrame({"qid": wf_uq.astype(np.uint32), "rr": rrs}), on="qid", how="inner")
        res = {}
        for cell in ("np/C2", "np/C3", "pub/C2", "pub/C3", "e180/C2", "e180/C3"):
            sub = tmp.filter(pl.col("cell") == cell)
            if sub.height:
                res[cell] = {
                    "unw": round(float(sub["rr"].mean()), 4),
                    "obs": round(float(np.average(sub["rr"].to_numpy(), weights=sub["w_obs"].to_numpy())), 4),
                }
        wf_mrr[sc] = res
    out["part_a"]["within_formula_standalone_mrr25"] = wf_mrr

    # 3. Pairwise Spearman correlation matrix of within-formula candidate z-scores (on np & pub C2+C3)
    corr_cols = ["omni_total", "omni_ll", "omni_r_cell", "omni_r_list", "fwd_ll", "fwd_readout",
                 "xe_mean", "s1p_xe", "s1p_inv", "c2_pmi", "c2_q_cond", "anb_max"]
    corr_cols = [c for c in corr_cols if c in wf.columns]
    wf_np_pub = wf.join(queries.select("qid", "pool", "cls"), on="qid").filter(
        pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"])
    )
    # Within-query z-score for each scorer over same-formula candidates
    z_exprs = []
    for c in corr_cols:
        x = pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None)
        z_exprs.append(((x - x.mean().over("qid")) / x.std().over("qid").clip(lower_bound=1e-6)).alias(f"z_{c}"))
    wf_z = wf_np_pub.select("qid", "pool", "cls", *z_exprs)
    corr_mats = {}
    for grp_name, flt in [("np_C2C3", pl.col("pool") == "np"), ("pub_C2C3", pl.col("pool") == "pub")]:
        sub = wf_z.filter(flt)
        mat = {}
        arrs = {c: sub[f"z_{c}"].to_numpy() for c in corr_cols}
        for c1 in corr_cols:
            mat[c1] = {}
            for c2_name in corr_cols:
                a, b = arrs[c1], arrs[c2_name]
                m = np.isfinite(a) & np.isfinite(b)
                mat[c1][c2_name] = round(float(spearmanr(a[m], b[m]).statistic), 3) if m.sum() > 50 else None
        corr_mats[grp_name] = mat
    out["part_a"]["within_formula_z_spearman"] = corr_mats

    # 4. Pairwise analysis of 2-25 blocking pairs (truth vs rank-1 blocker) under s_em1_2q AND s_noprov
    def analyze_blockers(rank_col: str, label: str) -> dict:
        truth = kdf.filter("is_true").group_by("qid").agg(pl.all().sort_by(rank_col).first())
        rival = kdf.filter(~pl.col("is_true")).group_by("qid").agg(pl.all().sort_by(rank_col).first())
        pair = truth.join(rival, on="qid", suffix="_r").join(queries, on="qid", how="left")
        pair = pair.with_columns(
            band=pl.when(pl.col(rank_col) <= 1).then(pl.lit("r1"))
            .when(pl.col(rank_col) <= 5).then(pl.lit("r2_5"))
            .when(pl.col(rank_col) <= 25).then(pl.lit("r6_25"))
            .otherwise(pl.lit("r26_500")),
            same_formula=(pl.col("formula") == pl.col("formula_r")),
            rr_val=pl.when(pl.col(rank_col) <= 25).then(1.0 / pl.col(rank_col)).otherwise(0.0),
            loss_val=1.0 - pl.when(pl.col(rank_col) <= 25).then(1.0 / pl.col(rank_col)).otherwise(0.0),
        )
        res = {}
        # Slice by (pool_group, band)
        slices = [
            ("np_pub_C2C3_r2_25", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & pl.col("band").is_in(["r2_5", "r6_25"])),
            ("np_C2C3_r2_25", (pl.col("pool") == "np") & pl.col("cls").is_in(["C2", "C3"]) & pl.col("band").is_in(["r2_5", "r6_25"])),
            ("pub_C2_r2_25", (pl.col("pool") == "pub") & (pl.col("cls") == "C2") & pl.col("band").is_in(["r2_5", "r6_25"])),
            ("pub_C3_r2_25", (pl.col("pool") == "pub") & (pl.col("cls") == "C3") & pl.col("band").is_in(["r2_5", "r6_25"])),
            ("e180_C2C3_r2_25", (pl.col("pool") == "e180") & pl.col("cls").is_in(["C2", "C3"]) & pl.col("band").is_in(["r2_5", "r6_25"])),
            ("np_pub_C2C3_r26_500", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & (pl.col("band") == "r26_500")),
            ("np_pub_C2C3_r2_25_far", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("tanimoto_r") < 0.6)),
            ("np_pub_C2C3_r2_25_near", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("tanimoto_r") >= 0.6)),
            ("np_pub_C2C3_r2_25_vnear", pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]) & pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("tanimoto_r") >= 0.8)),
        ]
        core_spec = ["omni_total", "omni_ll", "omni_r_cell", "omni_r_list", "fwd_ll", "fwd_readout",
                     "xe_mean", "s1p_xe", "s1p_inv", "c2_pmi", "c2_q_cond", "anb_max"]
        indep_set = ["omni_total", "fwd_ll", "s1p_xe", "c2_pmi"]
        for sname, cond in slices:
            sub = pair.filter(cond)
            n = sub.height
            if n == 0:
                continue
            w = (sub["w_obs"] * sub["loss_val"]).to_numpy()
            wsum = w.sum() if w.sum() > 0 else 1.0
            tan = sub["tanimoto_r"].to_numpy()
            tan_ok = np.isfinite(tan)
            info = {
                "n": int(n),
                "same_formula": round(float(sub["same_formula"].mean()), 3),
                "rival_generated": round(float((sub["generated_r"] > 0).mean()), 3),
                "rival_in_library": round(float((sub["in_library_r"] > 0).mean()), 3),
                "tan_lt4": round(float((tan[tan_ok] < 0.4).mean()), 3) if tan_ok.any() else None,
                "tan_4_6": round(float(((tan[tan_ok] >= 0.4) & (tan[tan_ok] < 0.6)).mean()), 3) if tan_ok.any() else None,
                "tan_6_8": round(float(((tan[tan_ok] >= 0.6) & (tan[tan_ok] < 0.8)).mean()), 3) if tan_ok.any() else None,
                "tan_ge8": round(float((tan[tan_ok] >= 0.8).mean()), 3) if tan_ok.any() else None,
                "median_tan": round(float(np.nanmedian(tan)), 3) if tan_ok.any() else None,
                "scorer_truth_beats_blocker_unw": {},
                "scorer_truth_beats_blocker_w": {},
            }
            win_flags = {}
            for sc in core_spec:
                a = sub[sc].to_numpy()
                b = sub[f"{sc}_r"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.any():
                    win = (a > b)
                    info["scorer_truth_beats_blocker_unw"][sc] = round(float(win[ok].mean()), 3)
                    info["scorer_truth_beats_blocker_w"][sc] = round(float((w[ok] * win[ok]).sum() / max(w[ok].sum(), 1e-12)), 3)
                    win_flags[sc] = np.where(ok, win, False)
            # Complementarity over indep_set = [omni_total, fwd_ll, s1p_xe, c2_pmi]
            all_ok = np.ones(n, dtype=bool)
            for sc in indep_set:
                all_ok &= np.isfinite(sub[sc].to_numpy()) & np.isfinite(sub[f"{sc}_r"].to_numpy())
            if all_ok.any():
                any_win = np.zeros(n, dtype=bool)
                all_lose = np.ones(n, dtype=bool)
                for sc in indep_set:
                    w_sc = sub[sc].to_numpy() > sub[f"{sc}_r"].to_numpy()
                    any_win |= w_sc
                    all_lose &= ~w_sc
                omni_lose = ~(sub["omni_total"].to_numpy() > sub["omni_total_r"].to_numpy())
                s1p_win = sub["s1p_xe"].to_numpy() > sub["s1p_xe_r"].to_numpy()
                c2_win = sub["c2_pmi"].to_numpy() > sub["c2_pmi_r"].to_numpy()
                fwd_win = sub["fwd_ll"].to_numpy() > sub["fwd_ll_r"].to_numpy()
                ll_win = sub["omni_ll"].to_numpy() > sub["omni_ll_r"].to_numpy()
                rc_win = sub["omni_r_cell"].to_numpy() > sub["omni_r_cell_r"].to_numpy()
                info["complementarity_4scorers"] = {
                    "n_all_scored": int(all_ok.sum()),
                    "any_beats_blocker_unw": round(float(any_win[all_ok].mean()), 3),
                    "all_4_fail_together_unw": round(float(all_lose[all_ok].mean()), 3),
                    "all_4_fail_together_w": round(float((w[all_ok] * all_lose[all_ok]).sum() / max(w[all_ok].sum(), 1e-12)), 3),
                    "omni_fails_but_s1p_xe_wins": round(float((omni_lose & s1p_win)[all_ok].mean()), 3),
                    "omni_fails_but_c2_pmi_wins": round(float((omni_lose & c2_win)[all_ok].mean()), 3),
                    "omni_fails_but_fwd_ll_wins": round(float((omni_lose & fwd_win)[all_ok].mean()), 3),
                    "omni_ll_wins_but_r_cell_loses": round(float((ll_win & ~rc_win)[all_ok].mean()), 3),
                    "omni_r_cell_wins_but_ll_loses": round(float((~ll_win & rc_win)[all_ok].mean()), 3),
                }
            res[sname] = info
        return res

    out["part_a"]["blockers_em1_2q"] = analyze_blockers("rank_2q", "e-m1:mk@300+2q")
    out["part_a"]["blockers_noprov"] = analyze_blockers("rank_noprov", "e-m1-noprov@300")

    # 5. Covariate stratification of standalone omni_total, s1p_xe, c2_pmi, and e-m1:mk@300+2q on np+pub C2+C3
    truth_cov = kdf.filter("is_true").group_by("qid").agg(
        pl.col("spec_n").first(),
        pl.col("query_mass").first(),
        pl.col("formula_isomers").first(),
    )
    q_rr_map = {}
    for sc in ("s_em1_2q", "s_noprov", "omni_total", "omni_ll", "omni_r_cell", "s1p_xe", "c2_pmi"):
        kr = key_ranks_and_rr(wf, sc) if sc not in ("s_em1_2q", "s_noprov") else key_ranks_and_rr(df, sc)
        q_rr_map[sc] = kr.rename({"rr": f"rr_{sc}", "rank": f"rk_{sc}"})
    cov_df = queries.join(truth_cov, on="qid", how="inner")
    for sc, tbl in q_rr_map.items():
        cov_df = cov_df.join(tbl.select("qid", f"rr_{sc}"), on="qid", how="left")
    cov_sub = cov_df.filter(pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]))
    cov_res = {}
    for cname, expr in [
        ("spec_n", pl.when(pl.col("spec_n") == 1).then(pl.lit("1"))
         .when(pl.col("spec_n") == 2).then(pl.lit("2"))
         .when(pl.col("spec_n") == 3).then(pl.lit("3"))
         .otherwise(pl.lit("4+"))),
        ("query_mass", pl.when(pl.col("query_mass") < 300).then(pl.lit("<300"))
         .when(pl.col("query_mass") < 450).then(pl.lit("300-450"))
         .when(pl.col("query_mass") < 650).then(pl.lit("450-650"))
         .otherwise(pl.lit(">=650"))),
        ("formula_isomers", pl.when(pl.col("formula_isomers") <= 50).then(pl.lit("<=50"))
         .when(pl.col("formula_isomers") <= 200).then(pl.lit("51-200"))
         .when(pl.col("formula_isomers") <= 500).then(pl.lit("201-500"))
         .otherwise(pl.lit(">500"))),
        ("nn_lib", pl.when(pl.col("nn_lib") < 0.5).then(pl.lit("<0.5"))
         .when(pl.col("nn_lib") < 0.7).then(pl.lit("0.5-0.7"))
         .when(pl.col("nn_lib") < 0.85).then(pl.lit("0.7-0.85"))
         .otherwise(pl.lit(">=0.85"))),
    ]:
        g = (
            cov_sub.with_columns(bin=expr)
            .group_by("bin")
            .agg(
                pl.len().alias("n"),
                *(pl.col(f"rr_{sc}").mean().round(4).alias(sc) for sc in ("s_em1_2q", "s_noprov", "omni_total", "omni_ll", "omni_r_cell", "s1p_xe", "c2_pmi")),
            )
            .sort("bin")
        )
        cov_res[cname] = g.to_dicts()
    out["part_a"]["covariate_strata_np_pub_C2C3"] = cov_res
    return out["part_a"]


def part_b() -> dict:
    print("=== PART B: clean series-held-out novel NPs (np500) ===")
    rows = pl.read_parquet(NP500 / "rows.parquet")
    # Keep db pool + truth (same-formula catalogue isomers, clean novel NPs)
    db = rows.filter((pl.col("pool") == "db") | pl.col("is_true"))
    # Load kin2 and m1 channels (right)
    kin2 = pl.read_parquet(NP500 / "table/scores/kin2_channels.parquet").rename(
        {c: f"k2_{c}" for c in ("score", "ll", "r_cell", "r_list", "prior", "spec_max", "spec_mean", "spec_min", "n_spec")}
    )
    m1 = pl.read_parquet(NP500 / "table/scores/m1_channels.parquet").select("qid", "ik14", pl.col("score").alias("m1_score"), pl.col("ll").alias("m1_ll"), pl.col("r_cell").alias("m1_r_cell"))
    # Load f844 right & perm
    f844 = pl.read_parquet(NP500 / "inverse.parquet").rename({c: f"f844_{c}" for c in ("inv_mean", "xe_mean", "joint_mean")}).select("qid", "ik14", "f844_inv_mean", "f844_xe_mean", "f844_joint_mean")
    f844_p = pl.read_parquet(NP500 / "inverse_perm.parquet").rename({c: f"f844p_{c}" for c in ("inv_mean", "xe_mean", "joint_mean")}).select("qid", "ik14", "f844p_inv_mean", "f844p_xe_mean", "f844p_joint_mean")
    # Load S1-P right & perm
    s1p = pl.read_parquet(S1P_NP500 / "inverse.parquet").rename({c: f"s1p_{c}" for c in ("inv_mean", "xe_mean", "joint_mean")}).select("qid", "ik14", "s1p_inv_mean", "s1p_xe_mean", "s1p_joint_mean")
    s1p_p = pl.read_parquet(S1P_NP500 / "inverse_perm.parquet").rename({c: f"s1pp_{c}" for c in ("inv_mean", "xe_mean", "joint_mean")}).select("qid", "ik14", "s1pp_inv_mean", "s1pp_xe_mean", "s1pp_joint_mean")
    # Load w0 writer
    w0 = pl.read_parquet(NP500 / "writer_db.parquet")
    print("w0 cols:", w0.columns)
    w0_cols = [c for c in w0.columns if c not in ("qid", "ik14", "is_true", "smiles", "pool")]
    # Load prior_np & nn
    prior_np = pl.read_parquet(NP500 / "prior_np.parquet")
    print("prior_np cols:", prior_np.columns)
    nn = pl.read_parquet(NP500 / "nn.parquet")
    print("nn cols:", nn.columns)

    # Also compute Morgan r2/2048 Tanimoto from each rival to its query's truth? Let's check if np500 already has it or compute from smiles on 303k rows?
    # Wait: computing Morgan only for truth + top-1 blocker per query is just 1,000 molecules (<0.5 s)!
    df = (
        db.join(kin2, on=["qid", "ik14"], how="left")
        .join(m1, on=["qid", "ik14"], how="left")
        .join(f844, on=["qid", "ik14"], how="left")
        .join(f844_p, on=["qid", "ik14"], how="left")
        .join(s1p, on=["qid", "ik14"], how="left")
        .join(s1p_p, on=["qid", "ik14"], how="left")
    )
    if "ik14" in w0.columns:
        w0_sel = w0.select("qid", "ik14", *[pl.col(c).alias(f"w0_{c}") for c in w0_cols if w0.schema[c].is_numeric()])
        df = df.join(w0_sel, on=["qid", "ik14"], how="left")
    # Contrast scores (right - permuted, removing candidate-only prior f(c))
    df = df.with_columns(
        (pl.col("f844_xe_mean") - pl.col("f844p_xe_mean")).alias("f844_xe_con"),
        (pl.col("f844_joint_mean") - pl.col("f844p_joint_mean")).alias("f844_joint_con"),
        (pl.col("s1p_xe_mean") - pl.col("s1pp_xe_mean")).alias("s1p_xe_con"),
        (pl.col("s1p_joint_mean") - pl.col("s1pp_joint_mean")).alias("s1p_joint_con"),
        (pl.col("k2_ll") + pl.col("k2_r_cell")).alias("k2_ll_rcell"),
    )
    if "w0_graph" in df.columns and "w0_prior" in df.columns:
        df = df.with_columns((pl.col("w0_graph") - pl.col("w0_prior")).alias("w0_pmi"))

    # Add query metadata: instrument / library from np-series scans
    scans_path = ROOT / "data/bench/np-series/v1/scans.parquet"
    q_meta = df.filter("is_true").group_by("qid").agg(
        pl.col("heavy").first(),
        pl.col("n_formula").first(),
        pl.col("k2_n_spec").first().alias("n_spec"),
        pl.col("key_truth").first(),
    )
    if scans_path.exists():
        sc = pl.read_parquet(scans_path)
        dom_map = sc.group_by("qid").agg(
            pl.col("domain").first().alias("domain"),
            pl.col("lib").first().alias("lib"),
            pl.col("n_peaks").median().alias("med_peaks"),
            pl.col("ce").is_not_null().any().alias("has_ce"),
            pl.col("adduct").n_unique().alias("n_adducts"),
        )
        q_meta = q_meta.join(dom_map, on="qid", how="left")
    if "qid" in nn.columns:
        nn_db = nn.filter(pl.col("pool") == "db").select("qid", pl.col("nn_tanimoto").alias("nn_tan"), "n_ge_70") if "pool" in nn.columns else nn
        q_meta = q_meta.join(nn_db, on="qid", how="left")
    df = df.join(prior_np.select("qid", "ik14", "np_score"), on=["qid", "ik14"], how="left")

    # Compute per-query z-sum combinations
    def z(col: str) -> pl.Expr:
        x = pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
        return (x - x.mean().over("qid")) / x.std().over("qid").clip(lower_bound=1e-6)

    df = df.with_columns(
        (z("k2_score") + z("s1p_xe_con")).alias("z_k2_s1pxecon"),
        (z("k2_score") + z("s1p_xe_mean")).alias("z_k2_s1pxe"),
    )
    if "w0_pmi" in df.columns:
        df = df.with_columns(
            (z("k2_score") + z("s1p_xe_con") + z("w0_pmi")).alias("z_k2_s1pxecon_w0pmi"),
            (z("k2_score") + z("w0_pmi")).alias("z_k2_w0pmi"),
        )

    # Metric-key deduplication: use ik14 here (np500 rows are already deduplicated identity representatives; check mkey!)
    # Check if any query has duplicate metric_key among truth + top rivals
    res: dict = {}
    eval_cols = [
        "k2_score", "k2_ll", "k2_r_cell", "k2_r_list", "k2_ll_rcell",
        "k2_spec_mean", "k2_spec_max", "k2_spec_min",
        "m1_score", "m1_ll", "m1_r_cell",
        "f844_inv_mean", "f844_xe_mean", "f844_joint_mean", "f844_xe_con",
        "s1p_inv_mean", "s1p_xe_mean", "s1p_joint_mean", "s1p_xe_con",
        "z_k2_s1pxe", "z_k2_s1pxecon",
    ]
    if "w0_pmi" in df.columns:
        eval_cols += ["w0_graph", "w0_prior", "w0_pmi", "z_k2_w0pmi", "z_k2_s1pxecon_w0pmi"]

    per_scorer = {}
    q_tables = {}
    for sc in eval_cols:
        if sc not in df.columns:
            continue
        kr = key_ranks_and_rr(df, sc, key_col="ik14")
        q_tables[sc] = kr
        j = q_meta.join(kr, on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0))
        r = j["rank"].to_numpy()
        rr = j["rr"].to_numpy()
        entry = {
            "mrr25": round(float(rr.mean()), 4),
            "top1": round(float(np.mean(r == 1.0)), 4),
            "r2_5": round(float(np.mean((r > 1.0) & (r <= 5.0))), 4),
            "r6_25": round(float(np.mean((r > 5.0) & (r <= 25.0))), 4),
            "r26p": round(float(np.mean(np.isnan(r) | (r > 25.0))), 4),
        }
        if "domain" in j.columns:
            for d_lab, mask in [
                ("timstof_e180held", (j["domain"] == "timstof").to_numpy()),
                ("public_np", (j["domain"] != "timstof").to_numpy()),
            ]:
                if mask.any():
                    entry[d_lab] = {
                        "n": int(mask.sum()),
                        "mrr25": round(float(rr[mask].mean()), 4),
                        "top1": round(float(np.mean(r[mask] == 1.0)), 4),
                    }
        # By nearest rival Tanimoto if available in nn
        tan_col = next((c for c in ("max_tan", "nn_tan", "tanimoto", "nearest_db") if c in j.columns), None)
        if tan_col:
            tv = j[tan_col].to_numpy()
            for bname, m in [("tan<0.4", tv < 0.4), ("tan_0.4-0.6", (tv >= 0.4) & (tv < 0.6)),
                             ("tan_0.6-0.8", (tv >= 0.6) & (tv < 0.8)), ("tan>=0.8", tv >= 0.8)]:
                if m.any():
                    entry[bname] = {"n": int(m.sum()), "mrr25": round(float(rr[m].mean()), 4),
                                    "top1": round(float(np.mean(r[m] == 1.0)), 4)}
        per_scorer[sc] = entry
    res["standalone_and_zsum"] = per_scorer

    # Multi-scan bag analysis on kin2 (n_spec >= 2)
    k2_df = df.with_columns(
        rk_k2=pl.col("k2_score").rank("ordinal", descending=True).over("qid"),
    )
    truth = k2_df.filter("is_true").group_by("qid").agg(pl.all().sort_by("rk_k2").first())
    rival = k2_df.filter(~pl.col("is_true")).group_by("qid").agg(pl.all().sort_by("rk_k2").first())
    pair = truth.join(rival, on="qid", suffix="_r").join(q_meta, on="qid", how="left")

    # Compute exact Morgan r2/2048 Tanimoto between truth and kin2's top-1 blocker (only ~500 pairs -> <0.5 s!)
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    blocker_tan = []
    same_murcko = []
    same_generic = []
    for s1, s2 in zip(pair["smiles"].to_list(), pair["smiles_r"].to_list()):
        m1_m = Chem.MolFromSmiles(s1) if s1 else None
        m2_m = Chem.MolFromSmiles(s2) if s2 else None
        if m1_m and m2_m:
            Chem.RemoveStereochemistry(m1_m)
            Chem.RemoveStereochemistry(m2_m)
            blocker_tan.append(float(DataStructs.TanimotoSimilarity(gen.GetFingerprint(m1_m), gen.GetFingerprint(m2_m))))
            try:
                sc1 = MurckoScaffold.MurckoScaffoldSmiles(mol=m1_m, includeChirality=False)
                sc2 = MurckoScaffold.MurckoScaffoldSmiles(mol=m2_m, includeChirality=False)
                same_murcko.append(bool(sc1 == sc2 and sc1 != ""))
            except Exception:
                same_murcko.append(False)
            try:
                g1 = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m1_m)), isomericSmiles=False)
                g2 = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m2_m)), isomericSmiles=False)
                same_generic.append(bool(g1 == g2 and g1 != ""))
            except Exception:
                same_generic.append(False)
        else:
            blocker_tan.append(float("nan"))
            same_murcko.append(False)
            same_generic.append(False)

    pair = pair.with_columns(
        pl.Series("blocker_tan", blocker_tan),
        pl.Series("same_murcko", same_murcko),
        pl.Series("same_generic", same_generic),
        band=pl.when(pl.col("rk_k2") <= 1).then(pl.lit("r1"))
        .when(pl.col("rk_k2") <= 5).then(pl.lit("r2_5"))
        .when(pl.col("rk_k2") <= 25).then(pl.lit("r6_25"))
        .otherwise(pl.lit("r26p")),
    )

    # Dissect kin2's 2-25 (and 26+) misses
    k2_slices = {}
    for sname, cond in [
        ("all_r2_25", pl.col("band").is_in(["r2_5", "r6_25"])),
        ("r2_5", pl.col("band") == "r2_5"),
        ("r6_25", pl.col("band") == "r6_25"),
        ("r26p", pl.col("band") == "r26p"),
        ("r2_25_far_lt0.6", pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("blocker_tan") < 0.6)),
        ("r2_25_near_0.6_0.8", pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("blocker_tan") >= 0.6) & (pl.col("blocker_tan") < 0.8)),
        ("r2_25_vnear_ge0.8", pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("blocker_tan") >= 0.8)),
        ("r2_25_multiscan", pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("n_spec") >= 2)),
        ("r2_25_heavy_le22", pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("heavy") <= 22)),
        ("r2_25_heavy_gt22", pl.col("band").is_in(["r2_5", "r6_25"]) & (pl.col("heavy") > 22)),
    ]:
        sub = pair.filter(cond)
        if sub.height == 0:
            continue
        tan = sub["blocker_tan"].to_numpy()
        info = {
            "n": int(sub.height),
            "median_blocker_tan": round(float(np.nanmedian(tan)), 3),
            "tan_lt4": round(float(np.mean(tan < 0.4)), 3),
            "tan_4_6": round(float(np.mean((tan >= 0.4) & (tan < 0.6))), 3),
            "tan_6_8": round(float(np.mean((tan >= 0.6) & (tan < 0.8))), 3),
            "tan_ge8": round(float(np.mean(tan >= 0.8)), 3),
            "same_murcko": round(float(sub["same_murcko"].mean()), 3),
            "same_generic": round(float(sub["same_generic"].mean()), 3),
            "truth_beats_blocker": {},
        }
        check_cols = ["k2_ll", "k2_r_cell", "k2_r_list", "k2_spec_max", "k2_spec_mean", "k2_spec_min",
                      "m1_score", "f844_xe_mean", "f844_xe_con", "s1p_xe_mean", "s1p_xe_con", "s1p_inv_mean"]
        if "w0_pmi" in sub.columns:
            check_cols += ["w0_graph", "w0_pmi"]
        for c in check_cols:
            a, b = sub[c].to_numpy(), sub[f"{c}_r"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.any():
                info["truth_beats_blocker"][c] = round(float((a[ok] > b[ok]).mean()), 3)
        # Oracle union: how often does ANY of {k2_ll, s1p_xe_con, w0_pmi} beat the kin2 blocker?
        ors = ["k2_ll", "s1p_xe_con"] + (["w0_pmi"] if "w0_pmi" in sub.columns else [])
        ok_all = np.ones(sub.height, bool)
        any_w = np.zeros(sub.height, bool)
        for c in ors:
            a, b = sub[c].to_numpy(), sub[f"{c}_r"].to_numpy()
            ok_all &= np.isfinite(a) & np.isfinite(b)
            any_w |= (a > b)
        info["any_of_ll_s1pxecon_w0pmi_beats_blocker"] = round(float(any_w[ok_all].mean()), 3) if ok_all.any() else None
        k2_slices[sname] = info
    res["kin2_blocker_anatomy"] = k2_slices

    # Stratify np500 by n_spec (1, 2-4, >4) and heavy atoms (<=22, 23-35, >35)
    strat = {}
    j_all = q_meta
    for sc in ("k2_score", "k2_ll", "k2_r_cell", "k2_spec_max", "k2_spec_mean", "s1p_xe_mean", "s1p_xe_con", "z_k2_s1pxecon"):
        j_all = j_all.join(q_tables[sc].select("qid", pl.col("rr").alias(f"rr_{sc}")), on="qid", how="left")
    if "w0_pmi" in q_tables:
        j_all = j_all.join(q_tables["w0_pmi"].select("qid", pl.col("rr").alias("rr_w0_pmi")), on="qid", how="left")
        j_all = j_all.join(q_tables["z_k2_s1pxecon_w0pmi"].select("qid", pl.col("rr").alias("rr_z3")), on="qid", how="left")
    rr_cols = [c for c in j_all.columns if c.startswith("rr_")]
    for cname, expr in [
        ("n_spec", pl.when(pl.col("n_spec") == 1).then(pl.lit("1"))
         .when(pl.col("n_spec") <= 4).then(pl.lit("2-4"))
         .otherwise(pl.lit("5+"))),
        ("heavy", pl.when(pl.col("heavy") <= 22).then(pl.lit("<=22"))
         .when(pl.col("heavy") <= 35).then(pl.lit("23-35"))
         .otherwise(pl.lit(">35"))),
        ("domain", pl.when(pl.col("domain") == "timstof").then(pl.lit("timstof_e180"))
         .otherwise(pl.lit("public_np"))) if "domain" in j_all.columns else ("all", pl.lit("all")),
    ]:
        g = j_all.with_columns(bin=expr).group_by("bin").agg(
            pl.len().alias("n"),
            *(pl.col(c).mean().round(4).alias(c.removeprefix("rr_")) for c in rr_cols),
        ).sort("bin")
        strat[cname] = g.to_dicts()
    res["strata"] = strat

    # Within-query z-score Spearman correlation matrix on np500 db
    ccols = [c for c in ("k2_score", "k2_ll", "k2_r_cell", "k2_r_list", "s1p_xe_mean", "s1p_xe_con", "s1p_inv_mean", "w0_pmi", "w0_graph") if c in df.columns]
    zf = df.select("qid", *[z(c).alias(f"z_{c}") for c in ccols])
    cmat = {}
    arrs = {c: zf[f"z_{c}"].to_numpy() for c in ccols}
    for c1 in ccols:
        cmat[c1] = {}
        for c2_n in ccols:
            a, b = arrs[c1], arrs[c2_n]
            m = np.isfinite(a) & np.isfinite(b)
            cmat[c1][c2_n] = round(float(spearmanr(a[m], b[m]).statistic), 3) if m.sum() > 50 else None
    res["within_formula_z_spearman"] = cmat
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "part_a": part_a(),
        "part_b": part_b(),
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"\nWrote {OUT / 'summary.json'}")
    # Print compact highlights
    print("\n--- PART A: boardw rank bands ---")
    for k, v in result["part_a"]["rank_bands"].items():
        print(k, "boardw_rr=", v["boardw_rr"], "loss_by_band=", v["boardw_loss_by_band"])
    print("\n--- PART A: 2-25 blockers (e-m1:mk@300+2q) ---")
    for k, v in result["part_a"]["blockers_em1_2q"].items():
        print(k, f"n={v['n']} sameF={v['same_formula']} genR={v['rival_generated']} medTan={v['median_tan']} comp={v.get('complementarity_4scorers')}")
    print("\n--- PART B: np500 standalone & z-sum ---")
    for k, v in result["part_b"]["standalone_and_zsum"].items():
        print(f"  {k:22s}: mrr25={v['mrr25']:.4f} top1={v['top1']:.4f} r2_5={v['r2_5']:.4f} r6_25={v['r6_25']:.4f} r26p={v['r26p']:.4f} pub={v.get('public_np', {}).get('mrr25')} e180={v.get('timstof_e180held', {}).get('mrr25')}")
    print("\n--- PART B: np500 kin2 2-25 blocker anatomy ---")
    for k, v in result["part_b"]["kin2_blocker_anatomy"].items():
        print(f"  {k:20s}: n={v['n']:3d} medTan={v['median_blocker_tan']} murcko={v['same_murcko']} any={v['any_of_ll_s1pxecon_w0pmi_beats_blocker']} wins={v['truth_beats_blocker']}")


if __name__ == "__main__":
    main()
