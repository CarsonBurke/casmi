#!/usr/bin/env python3
"""Train & strictly evaluate SpecMaster-ZeroLGBM-Issuer v1 on identical canonical mixed slates.

Stages:
  --stage prep     (CPU via cpujob): Enrich canonical slates with clean non-pc_sids DB columns
                   & route counts, and run Control 1 (`v13-v8contract`) + Control 2 (`Clean LGBM`).
  --stage train    (GPU via mlq + gpuscope): Train 5-fold family-grouped OOF + nested inner-fold
                   `(f+1)%5` selection for `specmaster_slim` (Fwd6b+E2Ev10.2+E2Ev2 ONLY) and
                   `specmaster_full` (Full Stage-B parity control), ZERO LightGBM!
  --stage eval     (CPU via cpujob): Full cross-panel paired evaluation, 5,000-draw family
                   bootstraps, REAL Terminal Mixed-Roster SwapGuard (live C1 + live Pass-2 +
                   incumbent writers), cold `sys.modules["lightgbm"] = None` H1 subprocess check,
                   and `2xT4` runtime savings table.
  --stage cold_h1  (Subprocess): Enforces `sys.modules["lightgbm"] = None` before importing casmi
                   and runs `SpecMasterZeroLGBMIssuer.issue_top25` on real H1 (`154q`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Handle cold_h1 BEFORE importing anything that could touch lightgbm
if "--stage" in sys.argv:
    _si = sys.argv.index("--stage")
    if _si + 1 < len(sys.argv) and sys.argv[_si + 1] == "cold_h1":
        sys.modules["lightgbm"] = None  # type: ignore[assignment]

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.specmaster_issuer import (
    PackedSpecMasterSlates,
    SpecMasterIssuerConfig,
    SpecMasterZeroLGBMIssuer,
    TrainSpecMasterConfig,
    assert_no_lightgbm_loaded,
    extract_specmaster_features,
    make_open_support_targets,
    train_open_arbiter_fold,
    train_specmaster_fold,
)
from casmi.v8_unify.decision import make_family_folds
from casmi.v8_unify.replay import evaluate_swapguard, paired_family_bootstrap

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" if (ROOT / "data/db").is_dir() else ROOT.parents[1] / "data"
CLEAN_SLATES_DIR = DATA / "tmp/v15_mixed_slate_20261205/clean_r2/slates"
INC_PLUS_DIR = DATA / "tmp/ranker_union_20261128/incumbent-plus"
DEFAULT_OUT = DATA / "tmp/specmaster_zero_lgbm_issuer_20261205"


# ---------------------------------------------------------------------------
# Metric Helpers (Canonical `metric_key` Exact-Key MRR@25)
# ---------------------------------------------------------------------------


def _eval_scores_mrr_at_25(
    df: pl.DataFrame,
    scores: np.ndarray,
    owners: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-owner `(rr_at_25, rank)` after canonical `metric_key` dedupe BEFORE Top-25 cap."""
    mk_col = "metric_key" if "metric_key" in df.columns else "key"
    work = pl.DataFrame(
        {
            "qid": df["qid"].cast(pl.Int64),
            "metric_key": df[mk_col].cast(pl.String).fill_null(""),
            "score": pl.Series(scores, dtype=pl.Float64),
        }
    )
    # Dedupe by (qid, metric_key) keeping max score, then rank per qid
    dedup = (
        work.filter(pl.col("score") > -5e5)
        .group_by(["qid", "metric_key"])
        .agg(pl.col("score").max().alias("score"))
        .sort(["qid", "score", "metric_key"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rank"))
        .filter(pl.col("rank") <= 25)
    )
    own = owners.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("truth_key").cast(pl.String).alias("metric_key"),
    )
    hit = own.join(dedup.select("qid", "metric_key", "rank"), on=["qid", "metric_key"], how="left", maintain_order="left")
    ranks = hit["rank"].fill_null(0).to_numpy().astype(np.int32)
    rr = np.where((ranks >= 1) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0).astype(np.float64)
    return rr, ranks


def _eval_issued_df_mrr(issued_df: pl.DataFrame, owners: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    own = owners.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("truth_key").cast(pl.String).alias("metric_key"),
    )
    hit = own.join(
        issued_df.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), pl.col("rank").cast(pl.Int32)),
        on=["qid", "metric_key"],
        how="left",
        maintain_order="left",
    )
    ranks = hit["rank"].fill_null(0).to_numpy().astype(np.int32)
    rr = np.where((ranks >= 1) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0).astype(np.float64)
    return rr, ranks


def _w1_slices(rr: np.ndarray, owners: pl.DataFrame) -> dict[str, float]:
    cls = owners["cls"].to_numpy()
    pool = owners["pool"].to_numpy()
    m_np = pool == "np"
    m_c1 = cls == "C1"
    m_c2 = cls == "C2"
    m_c3 = cls == "C3"
    m_np_db = m_np & (m_c1 | m_c2)
    m_c3_np = m_c3 & m_np
    m_c3_lib = m_c3 & (~m_np)
    return {
        "all": round(float(rr.mean()), 5),
        "envnp": round(float(rr[m_np].mean()), 5) if m_np.any() else 0.0,
        "envnp_db": round(float(rr[m_np_db].mean()), 5) if m_np_db.any() else 0.0,
        "C1": round(float(rr[m_c1].mean()), 5) if m_c1.any() else 0.0,
        "C2": round(float(rr[m_c2].mean()), 5) if m_c2.any() else 0.0,
        "C3": round(float(rr[m_c3].mean()), 5) if m_c3.any() else 0.0,
        "C3_np": round(float(rr[m_c3_np].mean()), 5) if m_c3_np.any() else 0.0,
        "C3_lib": round(float(rr[m_c3_lib].mean()), 5) if m_c3_lib.any() else 0.0,
    }


def _compute_bmg(w1_all: float, w1_envnp: float, h1: float, np500: float) -> float:
    return round(0.25 * (w1_all + w1_envnp + h1 + np500), 5)


def _terminal_issued_median_rho(iss_r: pl.DataFrame, iss_p: pl.DataFrame) -> float:
    """Median Spearman rank correlation across queries between right and permuted Top-25 issued keys."""
    r_by_q: dict[int, dict[str, int]] = {}
    for q, mk, rk in iss_r.select("qid", "metric_key", "rank").iter_rows():
        r_by_q.setdefault(int(q), {})[str(mk)] = int(rk)
    p_by_q: dict[int, dict[str, int]] = {}
    for q, mk, rk in iss_p.select("qid", "metric_key", "rank").iter_rows():
        p_by_q.setdefault(int(q), {})[str(mk)] = int(rk)

    rhos: list[float] = []
    for q in sorted(set(r_by_q) & set(p_by_q)):
        rm = r_by_q[q]
        pm = p_by_q[q]
        keys = sorted(set(rm) | set(pm))
        if len(keys) < 2:
            continue
        rv = np.array([rm.get(k, 26) for k in keys], dtype=np.float64)
        pv = np.array([pm.get(k, 26) for k in keys], dtype=np.float64)
        # Rank-transform for Spearman
        rr_v = np.argsort(np.argsort(rv)).astype(np.float64)
        pp_v = np.argsort(np.argsort(pv)).astype(np.float64)
        rr_c = rr_v - rr_v.mean()
        pp_c = pp_v - pp_v.mean()
        den = math.sqrt(float(np.sum(rr_c * rr_c) * np.sum(pp_c * pp_c)))
        if den > 1e-12:
            rhos.append(float(np.sum(rr_c * pp_c) / den))
    return round(float(np.median(rhos)), 5) if rhos else 0.0


# ---------------------------------------------------------------------------
# Stage 1: Prep Enriched Slates + Controls (`v13-v8contract`, `Clean LGBM 7_ALL_CLEAN`)
# ---------------------------------------------------------------------------


def _enrich_slate(df: pl.DataFrame, struct_df: pl.DataFrame, shelf_df: pl.DataFrame | None) -> pl.DataFrame:
    # Join clean non-pc_sids DB columns (strictly ZERO pc_sids!)
    drop_ov = [c for c in ("pc_n_cids", "coconut_organisms", "lotus_organisms", "pc_sids") if c in df.columns]
    out = df.drop(drop_ov) if drop_ov else df
    if "ik14" in out.columns:
        out = out.join(struct_df, on="ik14", how="left", maintain_order="left")
    if shelf_df is not None and "ik14" in out.columns:
        drop_sh = [c for c in ("n_routes", "guided_flag") if c in out.columns]
        if drop_sh:
            out = out.drop(drop_sh)
        out = out.join(shelf_df, on=["qid", "ik14"], how="left", maintain_order="left")
    if "n_routes" not in out.columns:
        out = out.with_columns(pl.lit(0.0).alias("n_routes"))
    if "guided_flag" not in out.columns:
        out = out.with_columns(pl.lit(0.0).alias("guided_flag"))
    # Explicitly drop any pc_sids column if ever present
    if "pc_sids" in out.columns:
        out = out.drop("pc_sids")
    return out


def _run_clean_lgbm_control(
    w1_df: pl.DataFrame,
    h1_df: pl.DataFrame,
    np_df: pl.DataFrame,
    c3np_df: pl.DataFrame,
    znp_df: pl.DataFrame,
    w1_owners: pl.DataFrame,
    *,
    workers: int = 4,
) -> dict[str, np.ndarray]:
    """Upper-bound Clean LightGBM control (`7_ALL_CLEAN`: D_full + A1 + B + C + E + F, ZERO s2/pc_sids/in_library)."""
    import lightgbm as lgb

    def _flat_matrix(df: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
        p = extract_specmaster_features(df, slim_engines=False)
        n_rows = df.height
        d_tot = p.x_phys.shape[2] + p.x_spec_aux.shape[2] + p.x_prior.shape[2]
        mat = np.zeros((n_rows, d_tot), dtype=np.float32)
        for qi in range(len(p.qids)):
            vm = p.valid_mask[qi]
            nv = int(vm.sum())
            if nv == 0:
                continue
            ridx = p.row_indices[qi, :nv]
            mat[ridx] = np.concatenate([p.x_phys[qi, :nv], p.x_spec_aux[qi, :nv], p.x_prior[qi, :nv]], axis=1)
        names = list(p.phys_feat_names) + list(p.spec_aux_feat_names) + list(p.prior_feat_names)
        return mat, names

    xw, fnames = _flat_matrix(w1_df)
    xh, _ = _flat_matrix(h1_df)
    xn, _ = _flat_matrix(np_df)
    xc3, _ = _flat_matrix(c3np_df)
    xz, _ = _flat_matrix(znp_df)

    w1_folds = make_family_folds(w1_owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    q_to_truth = dict(zip(w1_owners["qid"].to_list(), w1_owners["truth_key"].to_list(), strict=True))
    q_to_pool = dict(zip(w1_owners["qid"].to_list(), w1_owners["pool"].to_list(), strict=True))

    w1_qids = w1_df["qid"].cast(pl.Int64).to_numpy()
    w1_mkeys = w1_df["metric_key"].cast(pl.String).fill_null("").to_list()
    w1_y = np.array([1 if q_to_truth.get(int(q), "") == mk else 0 for q, mk in zip(w1_qids, w1_mkeys, strict=True)], dtype=np.int32)
    w1_rf = np.array([q_to_fold.get(int(q), -1) for q in w1_qids], dtype=np.int32)
    w1_w = np.array([2.5 if q_to_pool.get(int(q)) == "np" else 1.0 for q in w1_qids], dtype=np.float64)

    oof_w1 = np.zeros(w1_df.height, dtype=np.float64)
    p_h1 = np.zeros(h1_df.height, dtype=np.float64)
    p_np = np.zeros(np_df.height, dtype=np.float64)
    p_c3 = np.zeros(c3np_df.height, dtype=np.float64)
    p_z = np.zeros(znp_df.height, dtype=np.float64)

    lgb_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": workers,
        "verbose": -1,
        "seed": 20261205,
    }

    # Fit strictly on DB rows of C1+C2 queries (exact d2_s2_dissection `7_ALL_CLEAN` upper-bound control!)
    w1_db_mask = w1_df["is_db"].fill_null(False).to_numpy()
    q_to_cls = dict(zip(w1_owners["qid"].to_list(), w1_owners["cls"].to_list(), strict=True))
    w1_is_db_truth_q = np.array([q_to_cls.get(int(q)) in ("C1", "C2") for q in w1_qids], dtype=np.bool_)

    for f in range(5):
        tr_m = (w1_rf != f) & (w1_rf >= 0) & w1_db_mask & w1_is_db_truth_q
        va_m = w1_rf == f
        tr_q = w1_qids[tr_m]
        ord_tr = np.argsort(tr_q, kind="mergesort")
        x_tr = xw[tr_m][ord_tr]
        y_tr = w1_y[tr_m][ord_tr]
        q_tr = tr_q[ord_tr]
        w_tr = w1_w[tr_m][ord_tr]
        _, idx, cnts = np.unique(q_tr, return_index=True, return_counts=True)
        keep = np.zeros(len(y_tr), dtype=bool)
        g_sizes = []
        g_weights = []
        for st, cnt in zip(idx, cnts, strict=True):
            if y_tr[st : st + cnt].sum() > 0:
                keep[st : st + cnt] = True
                g_sizes.append(int(cnt))
                g_weights.append(float(w_tr[st]))
        ds = lgb.Dataset(
            x_tr[keep],
            label=y_tr[keep],
            group=g_sizes,
            weight=np.repeat(g_weights, g_sizes),
            feature_name=fnames,
            free_raw_data=True,
        )
        bst = lgb.train(lgb_params, ds, num_boost_round=240)
        oof_w1[va_m] = bst.predict(xw[va_m])
        p_h1 += bst.predict(xh) / 5.0
        p_np += bst.predict(xn) / 5.0
        p_c3 += bst.predict(xc3) / 5.0
        p_z += bst.predict(xz) / 5.0

    return {"w1": oof_w1, "h1": p_h1, "np500": p_np, "c3np": p_c3, "znp": p_z}


def stage_prep(out_dir: Path, *, workers: int = 4) -> None:
    t0 = time.monotonic()
    sl_out = out_dir / "slates"
    sl_out.mkdir(parents=True, exist_ok=True)
    src = check_unsealed(CLEAN_SLATES_DIR)

    w1_raw = pl.read_parquet(src / "w1_full_mixed.parquet")
    h1_raw = pl.read_parquet(src / "h1_mixed.parquet")
    np_raw = pl.read_parquet(src / "np500_mixed.parquet")
    c3np_raw = pl.read_parquet(src / "w1_c3np_dbonly_mixed.parquet")
    znp_raw = pl.read_parquet(src / "z_np_dbdecoys_mixed.parquet")
    sg_r_raw = pl.read_parquet(src / "sg_right.parquet")
    sg_p_raw = pl.read_parquet(src / "sg_perm.parquet")
    sg_wri_r = pl.read_parquet(src / "sg_wri_right.parquet")
    sg_wri_p = pl.read_parquet(src / "sg_wri_perm.parquet")

    # Collect unique ik14 across all slates to stream clean non-pc_sids DB columns ONCE
    ik_parts = [
        d.select(pl.col("ik14").cast(pl.String))
        for d in (w1_raw, h1_raw, np_raw, c3np_raw, znp_raw, sg_r_raw, sg_p_raw, sg_wri_r, sg_wri_p)
        if "ik14" in d.columns
    ]
    all_ik = pl.concat(ik_parts).drop_nulls().unique()
    struct_df = (
        pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
        .select("ik14", "pc_n_cids", "coconut_organisms", "lotus_organisms")
        .join(all_ik.lazy(), on="ik14", how="semi")
        .unique("ik14", keep="first")
        .collect(engine="streaming")
    )

    def _load_shelf(path: Path) -> pl.DataFrame | None:
        if not path.is_file():
            return None
        return (
            pl.scan_parquet(check_unsealed(path))
            .select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("n_routes").cast(pl.Float64).fill_null(0.0),
                pl.col("guided").fill_null(False).cast(pl.Float64).alias("guided_flag"),
            )
            .unique(["qid", "ik14"], keep="first")
            .collect()
        )

    w1_sh = _load_shelf(INC_PLUS_DIR / "w1-shelf/features.parquet")
    h1_sh = _load_shelf(INC_PLUS_DIR / "h1-shelf/features.parquet")
    np_sh = _load_shelf(INC_PLUS_DIR / "np500-shelf/features.parquet")

    w1_df = _enrich_slate(w1_raw, struct_df, w1_sh)
    h1_df = _enrich_slate(h1_raw, struct_df, h1_sh)
    np_df = _enrich_slate(np_raw, struct_df, np_sh)
    c3np_df = _enrich_slate(c3np_raw, struct_df, w1_sh)
    znp_df = _enrich_slate(znp_raw, struct_df, None)
    sg_r_df = _enrich_slate(sg_r_raw, struct_df, np_sh)
    sg_p_df = _enrich_slate(sg_p_raw, struct_df, None)

    w1_df.write_parquet(sl_out / "w1_enriched.parquet")
    h1_df.write_parquet(sl_out / "h1_enriched.parquet")
    np_df.write_parquet(sl_out / "np500_enriched.parquet")
    c3np_df.write_parquet(sl_out / "c3np_enriched.parquet")
    znp_df.write_parquet(sl_out / "znp_enriched.parquet")
    sg_r_df.write_parquet(sl_out / "sg_right_enriched.parquet")
    sg_p_df.write_parquet(sl_out / "sg_perm_enriched.parquet")

    # Save Control 1 (`v13-v8contract` base_score) and Control 2 (`Clean LGBM 7_ALL_CLEAN`) scores
    w1_owners = pl.read_parquet(src / "w1_owners.parquet")
    print(f"[prep] Enriched all slates in {time.monotonic() - t0:.1f}s; fitting Clean LGBM control...", flush=True)
    lgb_sc = _run_clean_lgbm_control(w1_df, h1_df, np_df, c3np_df, znp_df, w1_owners, workers=workers)
    ctrl_dir = out_dir / "controls"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ctrl_dir / "clean_lgbm_scores.npz",
        w1=lgb_sc["w1"],
        h1=lgb_sc["h1"],
        np500=lgb_sc["np500"],
        c3np=lgb_sc["c3np"],
        znp=lgb_sc["znp"],
    )
    print(f"[prep] Done in {time.monotonic() - t0:.1f}s.", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: GPU Training (ZERO LightGBM!) — `specmaster_slim` & `specmaster_full`
# ---------------------------------------------------------------------------


def _slice_packed(p: PackedSpecMasterSlates, mask: np.ndarray) -> PackedSpecMasterSlates:
    idx = np.flatnonzero(mask)
    return PackedSpecMasterSlates(
        qids=p.qids[idx],
        x_phys=p.x_phys[idx],
        x_spec_aux=p.x_spec_aux[idx],
        x_prior=p.x_prior[idx],
        q_gate_ctx=p.q_gate_ctx[idx],
        q_out_feats=p.q_out_feats[idx],
        valid_mask=p.valid_mask[idx],
        is_db=p.is_db[idx],
        is_pass2=p.is_pass2[idx],
        has_core_phys=p.has_core_phys[idx],
        c1_verified_hi=p.c1_verified_hi[idx],
        c1_prob_raw=p.c1_prob_raw[idx],
        phys_consensus=p.phys_consensus[idx],
        row_indices=p.row_indices[idx],
        metric_keys=[p.metric_keys[int(i)] for i in idx],
        cand_hashes=p.cand_hashes[idx],
        phys_feat_names=p.phys_feat_names,
        spec_aux_feat_names=p.spec_aux_feat_names,
        prior_feat_names=p.prior_feat_names,
        abs_val_idx=p.abs_val_idx,
        abs_msk_idx=p.abs_msk_idx,
        phys_cons_idx=p.phys_cons_idx,
        c1_hc_aux_idx=p.c1_hc_aux_idx,
    )


def _train_arm(
    arm_name: str,
    *,
    slim_engines: bool,
    w1_df: pl.DataFrame,
    w1_owners: pl.DataFrame,
    out_dir: Path,
    epochs: int,
    device: str,
) -> dict[str, Any]:
    assert_no_lightgbm_loaded(f"train_arm:{arm_name}")
    t0 = time.monotonic()
    # Train strictly on DB-anchored slates (`is_db` rows of W1):
    # - C1+C2 queries supervise exact-key within-DB ranking (`u_phys`, `u_spec_aux`, `u_prior`, `g_prior`)
    #   with ZERO non-DB writer/edit distortion!
    # - C3 queries supervise `OUT_ABSENT` (`targets = N_max + 1`) so `P_absent(S)` calibrates cleanly!
    w1_db_df = w1_df.filter(pl.col("is_db"))
    packed_w1_db = extract_specmaster_features(w1_db_df, slim_engines=slim_engines)

    w1_folds = make_family_folds(w1_owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    q_to_truth = dict(zip(w1_owners["qid"].to_list(), w1_owners["truth_key"].to_list(), strict=True))
    q_to_cls = dict(zip(w1_owners["qid"].to_list(), w1_owners["cls"].to_list(), strict=True))
    q_to_pool = dict(zip(w1_owners["qid"].to_list(), w1_owners["pool"].to_list(), strict=True))

    targets, truth_hashes = make_open_support_targets(packed_w1_db, q_to_truth, q_to_cls)
    q_folds = np.array([q_to_fold.get(int(q), -1) for q in packed_w1_db.qids.tolist()], dtype=np.int32)

    # 100% W1-only query weights: upweight `np` pool (2.5x) and gentle balance on obscure W1 truths (1.35x)
    pr_pct_idx = packed_w1_db.prior_feat_names.index("clean_prior_alg__pct")
    n_max_db = packed_w1_db.valid_mask.shape[1]
    q_weights = np.ones(len(packed_w1_db.qids), dtype=np.float32)
    for qi, q in enumerate(packed_w1_db.qids.tolist()):
        w = 2.5 if q_to_pool.get(int(q)) == "np" else 1.0
        t_idx = int(targets[qi])
        if 0 <= t_idx < n_max_db:
            if float(packed_w1_db.x_prior[qi, t_idx, pr_pct_idx]) < 0.45:
                w *= 1.35
        elif q_to_cls.get(int(q)) == "C3":
            w *= 0.6
        q_weights[qi] = w

    cfg = SpecMasterIssuerConfig(
        d_phys=packed_w1_db.x_phys.shape[2],
        d_spec_aux=packed_w1_db.x_spec_aux.shape[2],
        d_prior=packed_w1_db.x_prior.shape[2],
        d_model=48,
        n_heads=4,
        n_phys_layers=1,
        n_aux_layers=1,
        n_prior_layers=1,
        dropout=0.25,
        slim_engines=slim_engines,
        abs_val_idx=packed_w1_db.abs_val_idx,
        abs_msk_idx=packed_w1_db.abs_msk_idx,
        phys_cons_idx=packed_w1_db.phys_cons_idx,
        c1_hc_aux_idx=packed_w1_db.c1_hc_aux_idx,
    )

    fold_models = []
    fold_logs = []
    oof_row_scores = np.full(w1_df.height, -1e9, dtype=np.float64)
    oof_p_abs = np.zeros(len(packed_w1_db.qids), dtype=np.float32)
    oof_p_omi = np.zeros(len(packed_w1_db.qids), dtype=np.float32)
    oof_g_prior = np.zeros(len(packed_w1_db.qids), dtype=np.float32)

    w1_row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_df["qid"].cast(pl.Int64).to_list()], dtype=np.int32)

    for f in range(5):
        val_inner = (f + 1) % 5
        tr_m = (q_folds != f) & (q_folds != val_inner) & (q_folds >= 0)
        in_m = q_folds == val_inner
        full_tr_m = (q_folds != f) & (q_folds >= 0)

        # 1. Nested inner-fold `(f+1)%5` selection of optimal epoch `e*` (100% leak-free!)
        t_cfg = TrainSpecMasterConfig(epochs=epochs, seed=20261205 + f)
        _, log = train_specmaster_fold(
            cfg,
            _slice_packed(packed_w1_db, tr_m),
            targets[tr_m],
            q_weights[tr_m],
            truth_hashes[tr_m],
            _slice_packed(packed_w1_db, in_m),
            targets[in_m],
            t_cfg,
            device=device,
        )
        # 2. Refit cleanly on all 4 training folds (`q_folds != f`) for the nested-selected epoch `e*`
        e_star = max(8, int(log["best_epoch"]))
        t_cfg_refit = TrainSpecMasterConfig(epochs=e_star, seed=20261205 + f)
        mdl, _ = train_specmaster_fold(
            cfg,
            _slice_packed(packed_w1_db, full_tr_m),
            targets[full_tr_m],
            q_weights[full_tr_m],
            truth_hashes[full_tr_m],
            _slice_packed(packed_w1_db, in_m),
            targets[in_m],
            t_cfg_refit,
            device=device,
        )
        # 3. Train learned mixed-slate open-support arbiter on FULL mixed W1 folds (u_db & u_phys FROZEN!)
        tr_mix_idx = np.flatnonzero((w1_row_folds != f) & (w1_row_folds != val_inner) & (w1_row_folds >= 0))
        in_mix_idx = np.flatnonzero(w1_row_folds == val_inner)
        arb_log = train_open_arbiter_fold(
            mdl,
            w1_df[tr_mix_idx.tolist()],
            w1_df[in_mix_idx.tolist()],
            q_to_truth,
            q_to_cls,
            q_to_pool,
            epochs=40,
            device=device,
        )
        log.update(arb_log)
        fold_models.append(mdl)
        fold_logs.append(log)

        # Strict OOF inference on FULL mixed outer held-out fold `f` via `issue_top25`!
        va_row_idx = np.flatnonzero(w1_row_folds == f)
        va_df = w1_df[va_row_idx.tolist()]
        single_iss = SpecMasterZeroLGBMIssuer(cfg, [mdl])
        _, qs_f, sc_f, _ = single_iss.issue_top25(va_df, k=25, device=device, enforce_no_lightgbm=True)
        oof_row_scores[va_row_idx] = sc_f
        if qs_f.height > 0:
            q_to_gi = {int(q): i for i, q in enumerate(packed_w1_db.qids.tolist())}
            for q_val, pa, po, gp in qs_f.select("qid", "p_absent", "p_omitted", "g_prior_mean").iter_rows():
                gi = q_to_gi.get(int(q_val))
                if gi is not None:
                    oof_p_abs[gi] = float(pa)
                    oof_p_omi[gi] = float(po)
                    oof_g_prior[gi] = float(gp)
        print(
            f"  [{arm_name}] fold {f}: db_val_mrr={log['best_val_mrr']:.5f} (ep={log['best_epoch']}) "
            f"| mixed_arb_mrr={log['arb_val_mrr']:.5f}",
            flush=True,
        )

    ens = SpecMasterZeroLGBMIssuer(cfg, fold_models)
    mdl_dir = out_dir / "models"
    mdl_dir.mkdir(parents=True, exist_ok=True)
    ens.save(mdl_dir / f"{arm_name}_ensemble.pt")
    np.savez_compressed(
        mdl_dir / f"{arm_name}_w1_oof.npz",
        row_scores=oof_row_scores,
        p_absent=oof_p_abs,
        p_omitted=oof_p_omi,
        g_prior=oof_g_prior,
    )
    wall_s = round(time.monotonic() - t0, 2)
    print(f"[{arm_name}] 5-fold OOF trained & saved in {wall_s:.2f}s (d_phys={cfg.d_phys}, d_saux={cfg.d_spec_aux}, d_prior={cfg.d_prior})", flush=True)
    return {"arm": arm_name, "slim_engines": slim_engines, "wall_s": wall_s, "fold_logs": fold_logs, "cfg": cfg.to_dict()}


def stage_train(out_dir: Path, *, epochs: int = 32, device: str = "cuda") -> None:
    assert_no_lightgbm_loaded("stage_train")
    t0 = time.monotonic()
    sl_dir = out_dir / "slates"
    w1_df = pl.read_parquet(sl_dir / "w1_enriched.parquet")
    w1_owners = pl.read_parquet(check_unsealed(CLEAN_SLATES_DIR / "w1_owners.parquet"))

    with usage.Scope() as scope:
        r_slim = _train_arm("specmaster_slim", slim_engines=True, w1_df=w1_df, w1_owners=w1_owners, out_dir=out_dir, epochs=epochs, device=device)
        r_full = _train_arm("specmaster_full", slim_engines=False, w1_df=w1_df, w1_owners=w1_owners, out_dir=out_dir, epochs=epochs, device=device)

    peak_vram_gib = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3) if torch.cuda.is_available() else 0.0
    rep = {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_vram_gib,
        "scope": scope.report(),
        "arms": {"specmaster_slim": r_slim, "specmaster_full": r_full},
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[train] Completed both 5-fold arms in {rep['wall_s']:.2f}s, peak VRAM={peak_vram_gib:.3f} GiB.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Full Evaluation, Terminal Mixed-Roster SwapGuard & Cold H1 Subprocess
# ---------------------------------------------------------------------------


def _build_mixed_sg_slate(
    sg_db: pl.DataFrame,
    c1_df: pl.DataFrame,
    p2_df: pl.DataFrame,
    wri_df: pl.DataFrame,
) -> pl.DataFrame:
    """Merge live DB + live C1 v4 + live Pass-2 + live incumbent writers for REAL Terminal Mixed-Roster SwapGuard."""
    # Attach live C1 v4 onto sg_db by (qid, metric_key) or (qid, ik14)
    c1_work = c1_df
    if c1_work.height > 0:
        ren = {}
        if "qid" not in c1_work.columns and "bag_id" in c1_work.columns:
            ren["bag_id"] = "qid"
        if "metric_key" not in c1_work.columns and "key" in c1_work.columns:
            ren["key"] = "metric_key"
        if ren:
            c1_work = c1_work.rename(ren)
        if "c1_verified" not in c1_work.columns and "c1_max_n_matched" in c1_work.columns:
            c1_work = c1_work.with_columns((pl.col("c1_max_n_matched").cast(pl.Float64).fill_null(0.0) >= 2.0).alias("c1_verified"))
    c1_cols = [c for c in ("c1_prob", "c1_max_n_matched", "c1_verified") if c in c1_work.columns]
    base = sg_db.drop([c for c in c1_cols if c in sg_db.columns])
    if c1_work.height > 0 and c1_cols and "qid" in c1_work.columns:
        join_key = "metric_key" if ("metric_key" in c1_work.columns and "metric_key" in base.columns) else "ik14"
        c1_clean = (
            c1_work.select([pl.col("qid").cast(pl.Int64), pl.col(join_key).cast(pl.String)] + c1_cols)
            .unique(["qid", join_key], keep="first")
        )
        base = base.join(c1_clean, on=["qid", join_key], how="left", maintain_order="left")
    base = base.with_columns(
        pl.lit(True).alias("is_db"),
        pl.lit(True).alias("is_stagea"),
        pl.lit(False).alias("is_pass2_c3"),
        pl.lit(False).alias("is_gc_v3"),
    )

    parts = [base]
    sg_qids = set(int(q) for q in sg_db["qid"].unique().to_list())
    if wri_df.height > 0:
        w = wri_df.filter(pl.col("qid").cast(pl.Int64).is_in(sg_qids))
        if w.height > 0:
            w = w.with_columns(
                pl.lit(False).alias("is_db"),
                pl.lit(True).alias("is_stagea"),
                pl.lit(True).alias("is_wri_stagea"),
                pl.lit(False).alias("is_pass2_c3"),
                pl.lit(False).alias("is_gc_v3"),
            )
            parts.append(w)
    if p2_df.height > 0:
        p2 = p2_df.filter(pl.col("qid").cast(pl.Int64).is_in(sg_qids))
        if p2.height > 0:
            p2 = p2.with_columns(
                pl.lit(False).alias("is_db"),
                pl.lit(False).alias("is_stagea"),
                pl.lit(True).alias("is_pass2_c3"),
            )
            parts.append(p2)
    return pl.concat(parts, how="diagonal_relaxed")


def _run_terminal_swapguard(
    issuer: SpecMasterZeroLGBMIssuer,
    sg_r_db: pl.DataFrame,
    sg_p_db: pl.DataFrame,
    sg_queries: pl.DataFrame,
    sg_c1_r: pl.DataFrame,
    sg_c1_p: pl.DataFrame,
    sg_p2_r: pl.DataFrame,
    sg_p2_p: pl.DataFrame,
    sg_wri_r: pl.DataFrame,
    sg_wri_p: pl.DataFrame,
) -> dict[str, Any]:
    mix_r = _build_mixed_sg_slate(sg_r_db, sg_c1_r, sg_p2_r, sg_wri_r)
    mix_p = _build_mixed_sg_slate(sg_p_db, sg_c1_p, sg_p2_p, sg_wri_p)

    iss_r, qs_r, sc_r, aud_r = issuer.issue_top25(mix_r, k=25, device="cpu", enforce_no_lightgbm=True)
    iss_p, qs_p, sc_p, aud_p = issuer.issue_top25(mix_p, k=25, device="cpu", enforce_no_lightgbm=True)

    # DB-roster SwapGuard check (exact alignment with sg_r_db / sg_p_db prefix rows)
    n_r = sg_r_db.height
    n_p = sg_p_db.height
    ev_db = evaluate_swapguard(sg_r_db, sg_p_db, sg_queries, sc_r[:n_r], sc_p[:n_p])

    # Terminal Mixed-Roster MRR@25 & median Spearman rho on ACTUAL Top-25 issued keys!
    sg_own = (
        sg_r_db.filter(pl.col("is_true").fill_null(False))
        .select(
            pl.col("qid").cast(pl.Int64),
            pl.col("metric_key").cast(pl.String).alias("truth_key"),
        )
        .unique("qid", keep="first")
    )
    rr_r_mix, _ = _eval_issued_df_mrr(iss_r, sg_own)
    rr_p_mix, _ = _eval_issued_df_mrr(iss_p, sg_own)
    med_rho_mix = _terminal_issued_median_rho(iss_r, iss_p)
    perm_c1_fp = int(aud_p["c1_promoted_queries"])
    right_mix = round(float(rr_r_mix.mean()), 5)
    perm_mix = round(float(rr_p_mix.mean()), 5)

    passed = bool(
        ev_db["passed"]
        and (perm_mix <= 0.100)
        and (med_rho_mix <= 0.250)
        and (perm_c1_fp == 0)
    )
    return {
        "passed": passed,
        "terminal_right_mrr": right_mix,
        "terminal_perm_mrr": perm_mix,
        "terminal_med_rho": med_rho_mix,
        "perm_c1_fp": perm_c1_fp,
        "right_c1_promoted": int(aud_r["c1_promoted_queries"]),
        "right_fit_gate_mean": aud_r["mean_fit_gate"],
        "perm_fit_gate_mean": aud_p["mean_fit_gate"],
        "right_g_prior_mean": aud_r["mean_g_prior"],
        "perm_g_prior_mean": aud_p["mean_g_prior"],
        "right_p_absent_mean": aud_r["mean_p_absent"],
        "perm_p_absent_mean": aud_p["mean_p_absent"],
        "db_roster_swapguard": {
            "passed": bool(ev_db["passed"]),
            "right": round(float(ev_db["right_mrr"]), 5),
            "perm": round(float(ev_db["perm_mrr"]), 5),
            "med_rho": round(float(ev_db["median_rho"]), 5),
        },
    }


def stage_cold_h1(out_dir: Path) -> None:
    """Cold subprocess check with `sys.modules["lightgbm"] = None` on real H1 (154q)."""
    assert sys.modules.get("lightgbm") is None, "Expected lightgbm blocked in sys.modules!"
    assert_no_lightgbm_loaded("cold_h1_start")
    t0 = time.monotonic()
    h1_df = pl.read_parquet(out_dir / "slates/h1_enriched.parquet")
    issuer = SpecMasterZeroLGBMIssuer.load(out_dir / "models/specmaster_slim_ensemble.pt", device="cpu")
    t_inf0 = time.monotonic()
    iss_h1, qs_h1, row_sc, aud = issuer.issue_top25(h1_df, k=25, device="cpu", enforce_no_lightgbm=True)
    inf_s = round(time.monotonic() - t_inf0, 4)
    total_s = round(time.monotonic() - t0, 4)
    n_nan = int(np.isnan(row_sc).sum()) + int(iss_h1["score"].is_nan().sum())
    assert n_nan == 0, f"Found {n_nan} NaNs in cold H1 output!"
    assert_no_lightgbm_loaded("cold_h1_end")
    res = {
        "passed": True,
        "lightgbm_blocked": True,
        "n_queries": int(h1_df["qid"].n_unique()),
        "n_issued_rows": int(iss_h1.height),
        "infer_s": inf_s,
        "total_s": total_s,
        "n_nans": n_nan,
        "audit": aud,
    }
    print(json.dumps(res), flush=True)


def stage_eval(out_dir: Path, *, n_boot: int = 5000) -> None:
    t0 = time.monotonic()
    sl_dir = out_dir / "slates"
    src = check_unsealed(CLEAN_SLATES_DIR)

    w1_df = pl.read_parquet(sl_dir / "w1_enriched.parquet")
    h1_df = pl.read_parquet(sl_dir / "h1_enriched.parquet")
    np_df = pl.read_parquet(sl_dir / "np500_enriched.parquet")
    c3np_df = pl.read_parquet(sl_dir / "c3np_enriched.parquet")
    znp_df = pl.read_parquet(sl_dir / "znp_enriched.parquet")
    sg_r_df = pl.read_parquet(sl_dir / "sg_right_enriched.parquet")
    sg_p_df = pl.read_parquet(sl_dir / "sg_perm_enriched.parquet")

    w1_owners = pl.read_parquet(src / "w1_owners.parquet")
    h1_owners = pl.read_parquet(src / "h1_owners.parquet")
    np_owners = pl.read_parquet(src / "np500_owners.parquet")
    znp_owners = pl.read_parquet(src / "z_np_owners.parquet")
    sg_queries = pl.read_parquet(src / "sg_queries.parquet")
    sg_c1_r = pl.read_parquet(src / "sg_c1_right.parquet")
    sg_c1_p = pl.read_parquet(src / "sg_c1_perm.parquet")
    sg_p2_r = pl.read_parquet(src / "sg_p2_right.parquet")
    sg_p2_p = pl.read_parquet(src / "sg_p2_perm.parquet")
    sg_wri_r = pl.read_parquet(src / "sg_wri_right.parquet")
    sg_wri_p = pl.read_parquet(src / "sg_wri_perm.parquet")

    c3np_qids = set(int(q) for q in c3np_df["qid"].unique().to_list())
    c3np_owners = w1_owners.filter(pl.col("qid").is_in(c3np_qids))

    # 1. Control 1: v13-v8contract (legacy full 15-piece stack)
    v13_w1_sc = w1_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
    v13_h1_sc = h1_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
    v13_np_sc = np_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
    v13_c3_sc = c3np_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()
    v13_z_sc = znp_df["base_score"].cast(pl.Float64).fill_nan(-1e9).fill_null(-1e9).to_numpy()

    # 2. Control 2: Clean LGBM (7_ALL_CLEAN)
    lgb_npz = np.load(out_dir / "controls/clean_lgbm_scores.npz")

    # 3 & 4. SpecMaster-ZeroLGBM-Issuer (Slim & Full)
    arm_rrs: dict[str, dict[str, np.ndarray]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    sg_results: dict[str, Any] = {}

    def _summarize(name: str, sc_w1: np.ndarray, sc_h1: np.ndarray, sc_np: np.ndarray, sc_c3: np.ndarray, sc_z: np.ndarray, extra: dict[str, Any] | None = None) -> None:
        rr_w1, _ = _eval_scores_mrr_at_25(w1_df, sc_w1, w1_owners)
        rr_h1, _ = _eval_scores_mrr_at_25(h1_df, sc_h1, h1_owners)
        rr_np, _ = _eval_scores_mrr_at_25(np_df, sc_np, np_owners)
        rr_c3, _ = _eval_scores_mrr_at_25(c3np_df, sc_c3, c3np_owners)
        rr_z, _ = _eval_scores_mrr_at_25(znp_df, sc_z, znp_owners)
        sl = _w1_slices(rr_w1, w1_owners)
        h1_m = round(float(rr_h1.mean()), 5)
        np_m = round(float(rr_np.mean()), 5)
        c3_m = round(float(rr_c3.mean()), 5)
        z_m = round(float(rr_z.mean()), 5)
        bmg = _compute_bmg(sl["all"], sl["envnp"], h1_m, np_m)
        arm_rrs[name] = {"w1": rr_w1, "h1": rr_h1, "np500": rr_np, "c3np": rr_c3, "znp": rr_z}
        arm_summaries[name] = {
            "BMG": bmg,
            "W1_All": sl["all"],
            "W1_EnvNP": sl["envnp"],
            "W1_EnvNP_DB": sl["envnp_db"],
            "W1_C1": sl["C1"],
            "W1_C2": sl["C2"],
            "W1_C3": sl["C3"],
            "W1_C3_np_full": sl["C3_np"],
            "W1_C3_np_dbonly": c3_m,
            "H1": h1_m,
            "NP500": np_m,
            "z_np_dbdecoys": z_m,
            **(extra or {}),
        }
        print(
            f"  [{name:20s}] BMG={bmg:.5f} | EnvNP_DB={sl['envnp_db']:.5f} C2={sl['C2']:.5f} "
            f"C1={sl['C1']:.5f} W1={sl['all']:.5f} C3={sl['C3']:.5f} | H1={h1_m:.5f} NP500={np_m:.5f} | C3npDB={c3_m:.5f} zNP={z_m:.5f}",
            flush=True,
        )

    print("=== Head-to-Head Evaluation on Identical Canonical Mixed Slates ===", flush=True)
    _summarize("v13_v8contract", v13_w1_sc, v13_h1_sc, v13_np_sc, v13_c3_sc, v13_z_sc)
    _summarize("clean_lgbm_7all", lgb_npz["w1"], lgb_npz["h1"], lgb_npz["np500"], lgb_npz["c3np"], lgb_npz["znp"])

    for arm_name in ("specmaster_slim", "specmaster_full"):
        ens = SpecMasterZeroLGBMIssuer.load(out_dir / f"models/{arm_name}_ensemble.pt", device="cpu")
        oof_npz = np.load(out_dir / f"models/{arm_name}_w1_oof.npz")
        _, qs_h1, sc_h1, aud_h1 = ens.issue_top25(h1_df, k=25, device="cpu", enforce_no_lightgbm=True)
        _, qs_np, sc_np, aud_np = ens.issue_top25(np_df, k=25, device="cpu", enforce_no_lightgbm=True)
        _, _, sc_c3, aud_c3 = ens.issue_top25(c3np_df, k=25, device="cpu", enforce_no_lightgbm=True)
        _, _, sc_z, aud_z = ens.issue_top25(znp_df, k=25, device="cpu", enforce_no_lightgbm=True)
        extra = {
            "gate_diag": {
                "h1_fit_gate": aud_h1["mean_fit_gate"],
                "h1_prior_trust": aud_h1["mean_prior_trust"],
                "h1_g_prior": aud_h1["mean_g_prior"],
                "np500_fit_gate": aud_np["mean_fit_gate"],
                "np500_prior_trust": aud_np["mean_prior_trust"],
                "np500_g_prior": aud_np["mean_g_prior"],
                "w1_oof_g_prior": round(float(oof_npz["g_prior"].mean()), 5),
                "w1_oof_p_absent": round(float(oof_npz["p_absent"].mean()), 5),
                "c3np_p2_elig_q": aud_c3["p2_eligible_queries"],
                "znp_p2_elig_q": aud_z["p2_eligible_queries"],
            }
        }
        _summarize(arm_name, oof_npz["row_scores"], sc_h1, sc_np, sc_c3, sc_z, extra=extra)
        sg_results[arm_name] = _run_terminal_swapguard(
            ens, sg_r_df, sg_p_df, sg_queries, sg_c1_r, sg_c1_p, sg_p2_r, sg_p2_p, sg_wri_r, sg_wri_p
        )
        sg = sg_results[arm_name]
        print(
            f"    [SwapGuard {arm_name}] passed={sg['passed']} | term_right={sg['terminal_right_mrr']:.5f} "
            f"term_perm={sg['terminal_perm_mrr']:.5f} term_rho={sg['terminal_med_rho']:.5f} perm_c1_fp={sg['perm_c1_fp']} "
            f"| fit_gate r/p={sg['right_fit_gate_mean']:.3f}/{sg['perm_fit_gate_mean']:.3f}",
            flush=True,
        )

    # Paired family bootstraps: specmaster_slim vs v13_v8contract (5,000 draws)
    w1_fams = w1_owners["family"].to_numpy()
    h1_fams = h1_owners["family"].to_numpy() if "family" in h1_owners.columns else h1_owners["qid"].to_numpy()
    np_fams = np_owners["family"].to_numpy() if "family" in np_owners.columns else np_owners["qid"].to_numpy()
    boot_vs_v13 = {}
    for arm_name in ("specmaster_slim", "specmaster_full", "clean_lgbm_7all"):
        boot_vs_v13[arm_name] = {
            "W1_All": paired_family_bootstrap(arm_rrs["v13_v8contract"]["w1"], arm_rrs[arm_name]["w1"], w1_fams, draws=n_boot),
            "H1": paired_family_bootstrap(arm_rrs["v13_v8contract"]["h1"], arm_rrs[arm_name]["h1"], h1_fams, draws=n_boot),
            "NP500": paired_family_bootstrap(arm_rrs["v13_v8contract"]["np500"], arm_rrs[arm_name]["np500"], np_fams, draws=n_boot),
        }

    # Cold `sys.modules["lightgbm"] = None` subprocess check on real H1
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--stage", "cold_h1", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    cold_h1_res = json.loads(proc.stdout.strip().splitlines()[-1])
    print(
        f"  [Cold H1 lightgbm=None] passed={cold_h1_res['passed']} infer_s={cold_h1_res['infer_s']:.4f}s "
        f"total_s={cold_h1_res['total_s']:.4f}s n_nans={cold_h1_res['n_nans']}",
        flush=True,
    )

    # Explicit 2xT4 runtime savings quantification (from audit 1454438ff)
    runtime_savings_2xt4 = {
        "scrapped_components_min_per_2000q": {
            "Forward_v5": 12.5,
            "Forward_v4_5": 21.0,
            "TreeCross_v3": 10.0,
            "TreeCross_v7b": 9.0,
            "SpecUni_v29": 17.5,
            "s2_LGBM_plus_Arm1_Arm2": 2.5,
        },
        "total_saved_min_per_2000q": 72.5,
        "surviving_slim_stageb_min_per_2000q": {
            "Forward_v6b": 5.0,
            "E2E_v10_2": 27.5,
            "E2E_v2": 22.5,
            "SpecMaster_ZeroLGBM_Issuer": 0.4,
        },
        "total_surviving_min_per_2000q": 55.4,
    }

    report = {
        "wall_s": round(time.monotonic() - t0, 2),
        "arms": arm_summaries,
        "swapguard": sg_results,
        "boot_vs_v13": boot_vs_v13,
        "cold_h1_subprocess": cold_h1_res,
        "runtime_savings_2xt4": runtime_savings_2xt4,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[eval] Saved full evaluation report to {out_dir / 'eval_report.json'} in {report['wall_s']:.2f}s.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["prep", "train", "eval", "cold_h1"], required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prep":
        stage_prep(args.out_dir, workers=args.workers)
    elif args.stage == "train":
        stage_train(args.out_dir, epochs=args.epochs, device=args.device)
    elif args.stage == "eval":
        stage_eval(args.out_dir, n_boot=args.n_boot)
    elif args.stage == "cold_h1":
        stage_cold_h1(args.out_dir)


if __name__ == "__main__":
    main()
