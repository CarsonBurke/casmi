"""Strict 5-Fold Family-Grouped OOF Evaluation for v13 Track A & Track B (100% CPU, ZERO GPU).

Track A — Channel-Factored IsoDiff-v2 Arbitration + Calibrated Novelty (`v12-Grand` base):
  - Baseline: `v8_release` (0.526 LB) & `v12_grand_base` (`grand_5m_rf_k96_c18`)
  - Legacy pooled reference: `legacy_pooled_ep{1,3}_p55` (`within_channel=False, c1_min_prob=0.55`)
  - Arm A1: `wc_ep{1,3}_p35` (`within_channel=True, c1_min_prob=0.35`, OOF `alpha`)
  - Arm A2: `wc_cal_ep{1,3}_p35` (`within_channel=True, c1_min_prob=0.35` + calibrated OOF `iso_hyp_vs_mem_delta`)
  - Arm A3: `hybrid_ep{1,3}_p35` (`within_channel=True, cross_channel_min_pi=0.50, cross_channel_min_gate=0.85, ce0_scale=0.33, c1_min_prob=0.35`, OOF `alpha`)
  - Arm A4: `hybrid_cal_ep{1,3}_p35` (calibrated OOF `iso_hyp_vs_mem_delta` + hybrid gate)

Track B — C1 Margin-Gated Acceptance (`min_prob=0.50, gap>=0.15, peaks>=3 | p>=0.80`) &
          SpecEmbed-v2 ±max(20ppm, 0.01 Da) Top-5 (`cos >= 0.55`) Slate Injection Audit:
  - B1: Exact TP/FP curve on `w1_gnps_xpol_c1_scores.parquet`, `tcv3_{w1_k96,h1,np500}.parquet`,
        and `specuni_stage2b_pf3_cache/{w1,h1,np500}_c1_scores.parquet`
  - B2: End-to-end 5-fold OOF CommonKey impact of `c1_margin_gate=True`
  - B3: Real-panel `inject_specembed_c1_candidates` rescue & latency audit on W1 C1 missing truths

Strict compliance: ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`, V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    compute_board_w1_weights,
    evaluate_board_matched_gate,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    DEFAULT_ABSENCE_FEATURES,
    RAG_FREE_CONFORMAL_SIGNALS,
    RAG_FREE_NOVELTY_FEATURES,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    IsoDiffArbitrationConfig,
    _compute_route_tables,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
    PurePhysicsModel,
    extract_query_acquisition_features,
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    resolve_metric_keys,
)
from casmi.v8_unify.serve_c1_matcher import inject_specembed_c1_candidates  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    V8_E0_DIR,
    _build_truth_mask,
    _eval_swapguard,
    _load_np500_strata,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ISODIFF_DIR,
    MAIN_ROOT,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _eval_swapguard_with_isodiff,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _exact_k96_w1_plugins,
    _forensic_slice_scores,
    _hyp_at_1_rate,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    ENGINES_4,
    WEIGHTS_4,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)

ALPHA_GRID: tuple[float, ...] = (0.0, 0.08, 0.14, 0.22, 0.30, 0.40)


def _rescues_harms(rr_new: np.ndarray, rr_base: np.ndarray, mask: np.ndarray | None = None) -> dict[str, object]:
    a = rr_new[mask] if mask is not None else rr_new
    b = rr_base[mask] if mask is not None else rr_base
    diff = a - b
    r1_new = a >= 0.999999
    r1_base = b >= 0.999999
    return {
        "delta": round(float(diff.mean()), 5) if len(a) else 0.0,
        "rescues": int((diff > 1e-9).sum()),
        "harms": int((diff < -1e-9).sum()),
        "r1_rescues": int((r1_new & ~r1_base).sum()),
        "r1_harms": int((~r1_new & r1_base).sum()),
    }


def _fit_commonkey_oof_and_full(
    w1_c: pl.DataFrame,
    w1_truth: np.ndarray,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    row_folds: np.ndarray,
    w1_qmeta: pl.DataFrame,
    h1_c: pl.DataFrame,
    h1_qmeta: pl.DataFrame,
    np_c: pl.DataFrame,
    np_qmeta: pl.DataFrame,
    sf_w: slotfill.Weights,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    *,
    abs_feature_names: tuple[str, ...] = DEFAULT_ABSENCE_FEATURES,
    c3_slate_prior: float = 0.18,
    gamma_h_floor: float = 0.60,
    c1_margin_gate: bool = False,
    c1_min_prob: float = 0.80,
    c1_margin_min_prob: float = 0.50,
    c1_margin_min_gap: float = 0.15,
    c1_margin_min_peaks: int = 3,
    version: str = "v13-ck",
) -> tuple[CommonKeyBundle, dict[str, np.ndarray], dict[str, pl.DataFrame], dict[str, object]]:
    """Fit `grand_5m_rf_k96_c18` CommonKey strictly 5-fold OOF on W1 + full fit for zero-shot H1/NP500."""
    phys = PurePhysicsModel(
        engine_cols=ENGINES_4,
        weights=WEIGHTS_4,
        alpha_bilat=1.0,
        w_su_inv_ortho=0.05,
        align_partial_coverage=True,
    )
    oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
    oof_q_parts: list[pl.DataFrame] = []
    fold_iso_weights: list[float] = []
    fold_c1_weights: list[float] = []

    for f in range(5):
        tr_r, va_r = row_folds != f, row_folds == f
        tr_sl, va_sl = w1_c.filter(pl.Series(tr_r)), w1_c.filter(pl.Series(va_r))
        tr_ow = w1_owners.filter(pl.Series(w1_folds != f))
        a1_f = _fit_arm1_wf(tr_sl, w1_truth[tr_r], tr_ow, phys, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
        q_tr, r_tr, _ = _compute_route_tables(
            tr_sl,
            a1_f,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=0.15,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
            rag_free_novelty=True,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        q_va, r_va, _ = _compute_route_tables(
            va_sl,
            a1_f,
            sf_w,
            query_meta=w1_qmeta,
            w_fh_member=0.15,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
            rag_free_novelty=True,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        nov_f = ConformalNoveltyModel.fit(
            q_tr,
            tr_ow,
            protocol_meta=proto,
            signals=RAG_FREE_CONFORMAL_SIGNALS,
            feature_names=RAG_FREE_NOVELTY_FEATURES,
            board_cfg=bcfg,
        )
        ck_f = CommonKeyPosteriorModel.fit_from_tables(
            q_tr,
            r_tr,
            w1_truth[tr_r],
            tr_ow,
            nov_f,
            protocol_meta=proto,
            board_cfg=bcfg,
            abs_feature_names=abs_feature_names,
            c3_slate_prior=c3_slate_prior,
            gamma_h_floor=gamma_h_floor,
            w_fh_member=0.15,
            w_phys_q_gap=float(a1_f.w_phys_q),
            w_fh_gap=float(a1_f.w_fh_m),
            rag_free_novelty=True,
            c1_margin_gate=c1_margin_gate,
            c1_min_prob=c1_min_prob,
            c1_margin_min_prob=c1_margin_min_prob,
            c1_margin_min_gap=c1_margin_min_gap,
            c1_margin_min_peaks=c1_margin_min_peaks,
        )
        lp_va, q_va_pred = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)
        oof_lp[va_r] = lp_va
        oof_q_parts.append(q_va_pred.select("qid", "p_absent", "p_outside_slate", "pi_slate"))
        w_map = dict(zip(ck_f.abs_feature_names, ck_f.abs_weights, strict=True))
        if "iso_hyp_vs_mem_delta" in w_map:
            fold_iso_weights.append(round(float(w_map["iso_hyp_vs_mem_delta"]), 4))
        if "c1_m1_prob" in w_map:
            fold_c1_weights.append(round(float(w_map["c1_m1_prob"]), 4))

    oof_q_pred = pl.concat(oof_q_parts, how="vertical").unique("qid").sort("qid")

    a1_full = _fit_arm1_wf(w1_c, w1_truth, w1_owners, phys, sf_w, w_phys_wf=0.30, hyp_phys_wf=0.80)
    q_w1, r_w1, _ = _compute_route_tables(
        w1_c,
        a1_full,
        sf_w,
        query_meta=w1_qmeta,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
        c1_margin_gate=c1_margin_gate,
        c1_min_prob=c1_min_prob,
        c1_margin_min_prob=c1_margin_min_prob,
        c1_margin_min_gap=c1_margin_min_gap,
        c1_margin_min_peaks=c1_margin_min_peaks,
    )
    q_h1, r_h1, _ = _compute_route_tables(
        h1_c,
        a1_full,
        sf_w,
        query_meta=h1_qmeta,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
        c1_margin_gate=c1_margin_gate,
        c1_min_prob=c1_min_prob,
        c1_margin_min_prob=c1_margin_min_prob,
        c1_margin_min_gap=c1_margin_min_gap,
        c1_margin_min_peaks=c1_margin_min_peaks,
    )
    q_np, r_np, _ = _compute_route_tables(
        np_c,
        a1_full,
        sf_w,
        query_meta=np_qmeta,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
        c1_margin_gate=c1_margin_gate,
        c1_min_prob=c1_min_prob,
        c1_margin_min_prob=c1_margin_min_prob,
        c1_margin_min_gap=c1_margin_min_gap,
        c1_margin_min_peaks=c1_margin_min_peaks,
    )
    nov_full = ConformalNoveltyModel.fit(
        q_w1,
        w1_owners,
        protocol_meta=proto,
        signals=RAG_FREE_CONFORMAL_SIGNALS,
        feature_names=RAG_FREE_NOVELTY_FEATURES,
        board_cfg=bcfg,
    )
    ck_full = CommonKeyPosteriorModel.fit_from_tables(
        q_w1,
        r_w1,
        w1_truth,
        w1_owners,
        nov_full,
        protocol_meta=proto,
        board_cfg=bcfg,
        abs_feature_names=abs_feature_names,
        c3_slate_prior=c3_slate_prior,
        gamma_h_floor=gamma_h_floor,
        w_fh_member=0.15,
        w_phys_q_gap=float(a1_full.w_phys_q),
        w_fh_gap=float(a1_full.w_fh_m),
        rag_free_novelty=True,
        c1_margin_gate=c1_margin_gate,
        c1_min_prob=c1_min_prob,
        c1_margin_min_prob=c1_margin_min_prob,
        c1_margin_min_gap=c1_margin_min_gap,
        c1_margin_min_peaks=c1_margin_min_peaks,
    )
    sc_h1, q_h1_pred = ck_full.score_from_tables(h1_c, q_h1, r_h1, nov_full)
    sc_np, q_np_pred = ck_full.score_from_tables(np_c, q_np, r_np, nov_full)
    bnd = CommonKeyBundle(
        version=version,
        pure_physics=phys,
        arm1_within_formula=a1_full,
        novelty_model=nov_full,
        common_key_posterior=ck_full,
        slot_fill_weights_rel=str(SLOT_WEIGHTS_REL),
        require_fwd5_latent_ce=True,
    )
    full_w_map = dict(zip(ck_full.abs_feature_names, ck_full.abs_weights, strict=True))
    fit_meta = {
        "fold_iso_weights": fold_iso_weights,
        "full_iso_weight": round(float(full_w_map.get("iso_hyp_vs_mem_delta", 0.0)), 4),
        "fold_c1_weights": fold_c1_weights,
        "full_c1_weight": round(float(full_w_map.get("c1_m1_prob", 0.0)), 4),
        "abs_weights": {k: round(float(v), 4) for k, v in full_w_map.items()},
    }
    return (
        bnd,
        {"w1": oof_lp, "h1": sc_h1, "np500": sc_np},
        {"w1": oof_q_pred, "h1": q_h1_pred, "np500": q_np_pred},
        fit_meta,
    )


def _eval_isodiff_arm_oof(
    arm_name: str,
    base_bnd: CommonKeyBundle,
    base_lps: dict[str, np.ndarray],
    base_qpreds: dict[str, pl.DataFrame],
    w1_iso: pl.DataFrame,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    h1_iso: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_iso: pl.DataFrame,
    np_owners: pl.DataFrame,
    np_strata: dict[str, np.ndarray],
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
    ep_tag: str,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    km: dict[str, str],
    workers: int,
    *,
    within_channel: bool,
    c1_min_prob: float,
    cross_channel_min_pi: float | None = None,
    cross_channel_min_gate: float = 0.85,
    ce0_scale: float = 1.0,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
) -> tuple[dict, CommonKeyBundle, dict[str, np.ndarray], dict[str, str]]:
    """5-fold family-grouped OOF alpha selection on W1 + zero-shot H1/NP500/SwapGuard."""
    w1_bw = compute_board_w1_weights(w1_owners, proto, cfg=bcfg)
    rr_by_alpha: dict[float, np.ndarray] = {}
    for a in alpha_grid:
        cfg_a = IsoDiffArbitrationConfig(
            enabled=(a > 0.0),
            alpha=float(a),
            mode="bayes_renorm",
            score_col="iso_gate_delta",
            top_k=8,
            protect_c1=True,
            c1_min_prob=float(c1_min_prob),
            ckpt_tag=f"{ep_tag}_v4clean",
            within_channel=within_channel,
            cross_channel_min_pi=cross_channel_min_pi,
            cross_channel_min_gate=float(cross_channel_min_gate),
            ce0_scale=float(ce0_scale),
        )
        lp_a, _ = apply_isodiff_v2_arbitration(w1_iso, base_lps["w1"], cfg_a, q_pred=base_qpreds["w1"])
        top_a, km = issue_top25_from_scores(w1_iso, lp_a, km, workers=workers)
        rr_a, _, km = eval_issued_rr(top_a, w1_owners, km, workers=workers)
        rr_by_alpha[a] = rr_a

    oof_rr = np.zeros(w1_owners.height, dtype=np.float64)
    fold_alphas: list[float] = []
    for f in range(5):
        tr_q = w1_folds != f
        va_q = w1_folds == f
        w_tr = w1_bw[tr_q]
        best_a = max(alpha_grid, key=lambda a: float(np.sum(w_tr * rr_by_alpha[a][tr_q])))
        fold_alphas.append(float(best_a))
        oof_rr[va_q] = rr_by_alpha[best_a][va_q]

    full_alpha = max(alpha_grid, key=lambda a: float(np.sum(w1_bw * rr_by_alpha[a])))
    iso_cfg_full = IsoDiffArbitrationConfig(
        enabled=(full_alpha > 0.0),
        alpha=float(full_alpha),
        mode="bayes_renorm",
        score_col="iso_gate_delta",
        top_k=8,
        protect_c1=True,
        c1_min_prob=float(c1_min_prob),
        ckpt_tag=f"{ep_tag}_v4clean",
        within_channel=within_channel,
        cross_channel_min_pi=cross_channel_min_pi,
        cross_channel_min_gate=float(cross_channel_min_gate),
        ce0_scale=float(ce0_scale),
    )
    lp_h1, d_h1 = apply_isodiff_v2_arbitration(h1_iso, base_lps["h1"], iso_cfg_full, q_pred=base_qpreds["h1"])
    lp_np, d_np = apply_isodiff_v2_arbitration(np_iso, base_lps["np500"], iso_cfg_full, q_pred=base_qpreds["np500"])
    top_h1, km = issue_top25_from_scores(h1_iso, lp_h1, km, workers=workers)
    top_np, km = issue_top25_from_scores(np_iso, lp_np, km, workers=workers)
    rr_h1, _, km = eval_issued_rr(top_h1, h1_owners, km, workers=workers)
    rr_np, _, km = eval_issued_rr(top_np, np_owners, km, workers=workers)

    ev_dir = check_unsealed(ISODIFF_DIR / f"eval_{ep_tag}_full")
    sg_iso_r = ev_dir / "sg_right_isodiff.parquet"
    sg_iso_p = ev_dir / "sg_perm_isodiff.parquet"
    sg_res = _eval_swapguard_with_isodiff(
        base_bnd.pure_physics,
        sg_r,
        sg_p,
        sg_iso_r if sg_iso_r.is_file() else None,
        sg_iso_p if sg_iso_p.is_file() else None,
        alpha=float(full_alpha),
        score_col="iso_gate_delta",
    )
    bmg = compute_bmg_scalar(
        w1_rr=oof_rr, w1_owners=w1_owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
    )
    bnd = replace(base_bnd, version=f"v13-{arm_name}", isodiff_arbitration=iso_cfg_full)
    rec = {
        "arm": arm_name,
        "epoch": ep_tag,
        "within_channel": within_channel,
        "c1_min_prob": float(c1_min_prob),
        "cross_channel_min_pi": cross_channel_min_pi,
        "cross_channel_min_gate": float(cross_channel_min_gate),
        "ce0_scale": float(ce0_scale),
        "fold_alphas": fold_alphas,
        "full_alpha": float(full_alpha),
        "h1_diag": d_h1,
        "np_diag": d_np,
        "h1_hyp_at_1": _hyp_at_1_rate(top_h1, h1_iso, km),
        "h1_pi_p50": round(float(np.median(base_qpreds["h1"]["pi_slate"].to_numpy())), 4),
        "bmg": bmg,
        "h1_mrr": round(float(rr_h1.mean()), 5),
        "np500_strata": _np500_strata_mrr(rr_np, np_strata),
        "swapguard": sg_res,
    }
    return rec, bnd, {"w1": oof_rr, "h1": rr_h1, "np500": rr_np}, km


def _evaluate_track_b_tp_fp_curve(
    w1_owners: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_owners: pl.DataFrame,
    km: dict[str, str],
    workers: int,
) -> tuple[dict[str, object], dict[str, str]]:
    """Exact CPU TP/FP precision-recall audit for C1 margin-gating across W1, H1, and NP500."""
    # Resolve W1 truth metric_keys
    w1_smis = w1_owners["truth_smiles"].drop_nulls().unique().to_list() if "truth_smiles" in w1_owners.columns else []
    if w1_smis:
        km = resolve_metric_keys(w1_smis, km, workers=workers)
    w1_tkey_col = "truth_key" if "truth_key" in w1_owners.columns else "key"
    w1_truth_df = w1_owners.select(
        pl.col("qid").cast(pl.Int64).alias("bag_id"),
        pl.col("cls").cast(pl.String),
        pl.col(w1_tkey_col).cast(pl.String).alias("truth_key"),
    )

    configs = [
        ("uncond_0.80", 0.80, False, 0.80, 0.0, 1),
        ("raw_0.50", 0.50, False, 0.50, 0.0, 1),
        ("mg_0.50_g15_p3", 0.80, True, 0.50, 0.15, 3),
        ("mg_0.55_g15_p3", 0.80, True, 0.55, 0.15, 3),
        ("mg_0.50_g20_p3", 0.80, True, 0.50, 0.20, 3),
        ("mg_0.60_g15_p3", 0.80, True, 0.60, 0.15, 3),
        ("mg_0.50_g15_p4", 0.80, True, 0.50, 0.15, 4),
    ]

    def _summarize_c1_table(
        df: pl.DataFrame,
        id_col: str,
        key_col: str,
        truth_df: pl.DataFrame | None,
        n_total_q: int,
    ) -> dict[str, dict[str, object]]:
        has_peaks = "c1_max_n_matched" in df.columns
        w = df.select(
            pl.col(id_col).cast(pl.Int64).alias("bag_id"),
            pl.col(key_col).cast(pl.String).alias("key"),
            pl.col("c1_prob").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("p"),
            (
                pl.col("c1_max_n_matched").cast(pl.Int32).fill_null(0)
                if has_peaks
                else pl.lit(99, dtype=pl.Int32)
            ).alias("nm"),
        ).group_by(["bag_id", "key"]).agg(pl.col("p").max(), pl.col("nm").max())
        ranked = w.sort(["bag_id", "p", "nm", "key"], descending=[False, True, True, False])
        q_top = ranked.group_by("bag_id", maintain_order=True).agg(
            p1=pl.col("p").first(),
            p2=pl.col("p").slice(1, 1).first().fill_null(0.0),
            nm1=pl.col("nm").first(),
            k1=pl.col("key").first(),
        )
        if truth_df is not None:
            q_top = q_top.join(truth_df, on="bag_id", how="inner").with_columns(
                is_tp=(pl.col("k1") == pl.col("truth_key"))
            )
        else:
            # Zero-exposure panels (H1 / NP500): ZERO truths in V4-blocked library -> EVERY trigger is an FP!
            q_top = q_top.with_columns(pl.lit("ZERO_EXP").alias("cls"), pl.lit(False).alias("is_tp"))

        out: dict[str, dict[str, object]] = {}
        for nm_c, hi_p, use_mg, lo_p, gap, min_pk in configs:
            if use_mg:
                pk_cond = (pl.col("nm1") >= min_pk) if has_peaks else pl.lit(True)
                trig = (pl.col("p1") >= hi_p) | (
                    (pl.col("p1") >= lo_p) & ((pl.col("p1") - pl.col("p2")) >= gap) & pk_cond
                )
            else:
                trig = pl.col("p1") >= hi_p
            sub = q_top.filter(trig)
            n_trig = sub.height
            n_tp = int(sub["is_tp"].sum()) if n_trig else 0
            n_fp = n_trig - n_tp
            rec_c: dict[str, object] = {
                "n_triggered": n_trig,
                "n_tp": n_tp,
                "n_fp": n_fp,
                "precision": round(n_tp / max(1, n_trig), 4) if n_trig else 1.0,
                "fp_rate_of_panel": round(n_fp / max(1, n_total_q), 4),
            }
            if truth_df is not None:
                for cls_nm in ("C1", "C2", "C3"):
                    cs = sub.filter(pl.col("cls") == cls_nm)
                    rec_c[f"{cls_nm}_trig"] = cs.height
                    rec_c[f"{cls_nm}_tp"] = int(cs["is_tp"].sum()) if cs.height else 0
                    rec_c[f"{cls_nm}_fp"] = cs.height - int(cs["is_tp"].sum()) if cs.height else 0
            out[nm_c] = rec_c
        return out

    report: dict[str, object] = {}
    # 1. w1_gnps_xpol_c1_scores.parquet (with exact c1_max_n_matched)
    xpol_p = check_unsealed(DATA / "tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet")
    report["w1_gnps_xpol_with_peaks"] = _summarize_c1_table(
        pl.read_parquet(xpol_p), "bag_id", "key", w1_truth_df, w1_owners.height
    )
    # 2. Live K=96 tcv3_{w1_k96,h1,np500}.parquet (note: no c1_max_n_matched col)
    report["tcv3_w1_k96_no_peaks"] = _summarize_c1_table(
        pl.read_parquet(check_unsealed(V11_CACHE / "tcv3_w1_k96.parquet")), "qid", "ik14", w1_truth_df, w1_owners.height
    )
    report["tcv3_h1_no_peaks"] = _summarize_c1_table(
        pl.read_parquet(check_unsealed(V11_CACHE / "tcv3_h1.parquet")), "qid", "ik14", None, h1_owners.height
    )
    report["tcv3_np500_no_peaks"] = _summarize_c1_table(
        pl.read_parquet(check_unsealed(V11_CACHE / "tcv3_np500.parquet")), "qid", "ik14", None, np_owners.height
    )
    # 3. specuni_stage2b_pf3_cache/{w1,h1,np500}_c1_scores.parquet (with exact c1_max_n_matched)
    pf3_dir = check_unsealed(DATA / "tmp/specuni_stage2b_pf3_cache")
    report["pf3_cache_w1_with_peaks"] = _summarize_c1_table(
        pl.read_parquet(pf3_dir / "w1_c1_scores.parquet"), "bag_id", "key", w1_truth_df, w1_owners.height
    )
    report["pf3_cache_h1_with_peaks"] = _summarize_c1_table(
        pl.read_parquet(pf3_dir / "h1_c1_scores.parquet"), "bag_id", "key", None, h1_owners.height
    )
    report["pf3_cache_np500_with_peaks"] = _summarize_c1_table(
        pl.read_parquet(pf3_dir / "np500_c1_scores.parquet"), "bag_id", "key", None, np_owners.height
    )
    return report, km


def _evaluate_track_b_specembed_rescue(
    w1_owners: pl.DataFrame,
    w1_c: pl.DataFrame,
    w1_qdf: pl.DataFrame,
    w1_st: SpectrumStore,
    lib_structs: pl.DataFrame,
) -> dict[str, object]:
    """Audit exact `inject_specembed_c1_candidates` rescue on W1 C1 queries missing truth from K=96."""
    w1_tkey_col = "truth_key" if "truth_key" in w1_owners.columns else "key"
    c1_ow = w1_owners.filter(pl.col("cls") == "C1").select(
        pl.col("qid").cast(pl.Int64),
        pl.col(w1_tkey_col).cast(pl.String).alias("truth_key"),
    )
    # Keys present in K=96 scored slate (where fwd5_lce_bilat or tc_v3_rag is finite)
    k96_rows = w1_c.filter(pl.col("tc_v3_rag").is_finite() | pl.col("fwd5_bilat").is_finite())
    k96_keys_by_q: dict[int, set[str]] = {}
    for q_v, mk_v, ik_v in k96_rows.select("qid", "metric_key", "ik14").iter_rows():
        s = k96_keys_by_q.setdefault(int(q_v), set())
        if mk_v:
            s.add(str(mk_v))
        if ik_v:
            s.add(str(ik_v))

    lib_key_set = set(lib_structs["key"].drop_nulls().to_list())
    missing_c1_qids: list[int] = []
    missing_in_lib_qids: list[int] = []
    truth_by_q: dict[int, str] = {}
    for q_v, tk_v in c1_ow.iter_rows():
        qi = int(q_v)
        tk = str(tk_v or "")
        truth_by_q[qi] = tk
        if tk not in k96_keys_by_q.get(qi, set()):
            missing_c1_qids.append(qi)
            if tk in lib_key_set:
                missing_in_lib_qids.append(qi)

    # Run actual `inject_specembed_c1_candidates` on CPU for ALL W1 C1 queries (fast: ~240q -> ~1-2s on CPU!)
    c1_qids_list = sorted(truth_by_q.keys())
    c1_slate = k96_rows.filter(pl.col("qid").is_in(c1_qids_list)).select(
        "qid", "smiles", "ik14", "metric_key", "formula", "member", "written", "generated", "hyp"
    )
    se_ckpt = check_unsealed(MAIN_ROOT / "runs/analogs/specembed_ann_v2/best.pt")
    se_idx = check_unsealed(DATA / "cache/specembed_ann_v2_library_open_v2")
    t0 = time.monotonic()
    aug_slate, tel = inject_specembed_c1_candidates(
        c1_slate,
        w1_qdf,
        w1_st,
        lib_structs,
        se_idx,
        specembed_ckpt=se_ckpt,
        device=torch.device("cpu"),
        max_inject=5,
        min_cos=0.55,
        mass_ppm=20.0,
        mass_min_da=0.01,
        exclude_keys=None,
        exclude_same_lib=True,
        use_fp16=False,
    )
    wall_s = round(time.monotonic() - t0, 3)

    aug_keys_by_q: dict[int, set[str]] = {}
    for q_v, mk_v in aug_slate.select("qid", "metric_key").iter_rows():
        if mk_v:
            aug_keys_by_q.setdefault(int(q_v), set()).add(str(mk_v))

    rescued_all = [q for q in missing_c1_qids if truth_by_q[q] in aug_keys_by_q.get(q, set())]
    rescued_in_lib = [q for q in missing_in_lib_qids if truth_by_q[q] in aug_keys_by_q.get(q, set())]

    # Also test V4 exclude_keys strictly on those rescued keys -> MUST be 0 leaks!
    excl_test = {truth_by_q[q] for q in rescued_in_lib}
    aug_excl, tel_excl = inject_specembed_c1_candidates(
        c1_slate.filter(pl.col("qid").is_in(missing_in_lib_qids[:20] if missing_in_lib_qids else c1_qids_list[:10])),
        w1_qdf,
        w1_st,
        lib_structs,
        se_idx,
        specembed_ckpt=se_ckpt,
        device=torch.device("cpu"),
        max_inject=5,
        min_cos=0.55,
        mass_ppm=20.0,
        mass_min_da=0.01,
        exclude_keys=excl_test,
        exclude_same_lib=True,
        use_fp16=False,
    )
    leaked_excl = int(aug_excl.filter(pl.col("metric_key").is_in(sorted(excl_test))).height) if excl_test else 0

    return {
        "n_w1_c1_total": len(c1_qids_list),
        "n_missing_from_k96": len(missing_c1_qids),
        "n_missing_in_library_open_v2": len(missing_in_lib_qids),
        "n_rescued_of_missing_in_lib": len(rescued_in_lib),
        "n_rescued_total": len(rescued_all),
        "rescue_rate_in_lib": round(len(rescued_in_lib) / max(1, len(missing_in_lib_qids)), 4),
        "wall_s_cpu_all_c1": wall_s,
        "telemetry": tel,
        "v4_exclude_test_leaks": leaked_excl,
        "v4_exclude_tel_leak_check": tel_excl["v4_leak_check"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v13_c1_isodiff_gate_20261204")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/5] Loading unsealed panels, library_open_v2, & v8-release (0.526 LB)...", flush=True)
        lib_structs = pl.read_parquet(
            check_unsealed(DATA / "library_open_v2/structures.parquet"),
            columns=["mol_id", "key", "smiles", "formula", "mass", "libs"],
        )
        lib_keys = set(lib_structs["key"].drop_nulls().to_list())
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

        # Deployed v8-release (0.526 LB)
        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_base.owners.select("qid")
            .join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        h1_v8_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (h1_v8_p, np_v8_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        top_h1_v8, km = issue_top25_from_scores(
            h1_v8_p.slots, score_bundle(h1_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers
        )
        top_np_v8, km = issue_top25_from_scores(
            np_v8_p.slots, score_bundle(np_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers
        )
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_v8_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_v8_p.owners, km, workers=args.workers)
        bmg_v8 = compute_bmg_scalar(
            w1_rr=rr_w1_v8, w1_owners=w1_base.owners, h1_rr=rr_h1_v8, np500_rr=rr_np_v8, protocol_meta=proto, cfg=bcfg
        )
        v8_sl = _detailed_w1_slices(rr_w1_v8, w1_base.owners)
        del h1_v8_p, np_v8_p
        gc.collect()

        # Acquisition + qmeta + SwapGuard
        w1_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        sgp_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))

        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))

        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        sgp_acq = extract_query_acquisition_features(sgp_qdf, np_st)

        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r_base, sg_p_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r_base = _attach_acq_features(sg_r_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq)
        sg_p_base = _attach_acq_features(sg_p_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq)

        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)

        w1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
        h1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
        np_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")
        sg_r = _attach_fwd5_lce(sg_r_base.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_right.parquet")
        sg_p = _attach_fwd5_lce(sg_p_base.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left"), V12_CACHE / "fwd5_lce_sg_perm.parquet")

        w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
        h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
        np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
        w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, args.workers)
        row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)

        # --- Step 2: Baseline v12-Grand (`grand_5m_rf_k96_c18`) ---
        print("\n[2/5] Fitting baseline v12-Grand (`grand_5m_rf_k96_c18`) strictly 5-fold OOF...", flush=True)
        base_bnd, base_lps, base_qpreds, base_fit_meta = _fit_commonkey_oof_and_full(
            w1_c, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
            h1_c, h1_qmeta, np_c, np_qmeta, sf_w, proto, bcfg,
            version="v12-grand-grand_5m_rf_k96_c18",
        )
        top_w1_b, km = issue_top25_from_scores(w1_c, base_lps["w1"], km, workers=args.workers)
        top_h1_b, km = issue_top25_from_scores(h1_c, base_lps["h1"], km, workers=args.workers)
        top_np_b, km = issue_top25_from_scores(np_c, base_lps["np500"], km, workers=args.workers)
        rr_w1_b, _, km = eval_issued_rr(top_w1_b, w1_base.owners, km, workers=args.workers)
        rr_h1_b, _, km = eval_issued_rr(top_h1_b, h1_base.owners, km, workers=args.workers)
        rr_np_b, _, km = eval_issued_rr(top_np_b, np_base.owners, km, workers=args.workers)
        sg_base = _eval_swapguard(base_bnd.pure_physics, sg_r, sg_p)
        bmg_base = compute_bmg_scalar(
            w1_rr=rr_w1_b, w1_owners=w1_base.owners, h1_rr=rr_h1_b, np500_rr=rr_np_b, protocol_meta=proto, cfg=bcfg
        )
        sl_base = _detailed_w1_slices(rr_w1_b, w1_base.owners)
        fsc_base = _forensic_slice_scores(rr_w1_b, f_masks)
        np_st_base = _np500_strata_mrr(rr_np_b, np_strata)
        print(
            f"  v12_grand_base             | BMG={bmg_base['bmg']:.5f} C1={sl_base['C1']:.5f} C2={sl_base['C2']:.5f} "
            f"EnvNP={sl_base['envnp']:.5f} C3={sl_base['C3']:.5f} H1={rr_h1_b.mean():.5f} NP={np_st_base['all']:.5f} "
            f"| SG={'PASS' if sg_base['gate_pass'] else 'FAIL'} ({sg_base['perm_mrr']:.4f}/{sg_base['median_rho']:.4f})",
            flush=True,
        )

        rr_store: dict[str, dict[str, np.ndarray]] = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
            "v12_grand_base": {"w1": rr_w1_b, "h1": rr_h1_b, "np500": rr_np_b},
        }
        arm_results: dict[str, dict] = {
            "v12_grand_base": {
                "arm": "v12_grand_base",
                "bmg": bmg_base,
                "w1_slices": sl_base,
                "forensic_slices": fsc_base,
                "h1_mrr": round(float(rr_h1_b.mean()), 5),
                "h1_hyp_at_1": _hyp_at_1_rate(top_h1_b, h1_c, km),
                "h1_pi_p50": round(float(np.median(base_qpreds["h1"]["pi_slate"].to_numpy())), 4),
                "np500_strata": np_st_base,
                "swapguard": sg_base,
                "fit_meta": base_fit_meta,
            }
        }
        bundles: dict[str, CommonKeyBundle] = {"v12_grand_base": base_bnd}

        # --- Step 3: Track A — Channel-Factored IsoDiff-v2 + Calibrated Novelty + Hybrid Gate ---
        print("\n[3/5] Evaluating Track A (within_channel, calibrated iso_hyp_vs_mem_delta, & hybrid gate)...", flush=True)
        w1_cls = w1_base.owners["cls"].to_numpy()
        abs_feats_iso = (*DEFAULT_ABSENCE_FEATURES, "iso_hyp_vs_mem_delta")

        for ep_tag in ("ep1", "ep3"):
            ev_dir = check_unsealed(ISODIFF_DIR / f"eval_{ep_tag}_full")
            w1_iso, cov_w1 = _attach_isodiff_scores(w1_c, ev_dir / "w1_isodiff.parquet")
            h1_iso, cov_h1 = _attach_isodiff_scores(h1_c, ev_dir / "h1_isodiff.parquet")
            np_iso, cov_np = _attach_isodiff_scores(np_c, ev_dir / "np500_isodiff.parquet")

            # Fit calibrated CommonKey with `iso_hyp_vs_mem_delta` strictly 5-fold OOF for this epoch!
            cal_bnd, cal_lps, cal_qpreds, cal_fit_meta = _fit_commonkey_oof_and_full(
                w1_iso, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
                h1_iso, h1_qmeta, np_iso, np_qmeta, sf_w, proto, bcfg,
                abs_feature_names=abs_feats_iso,
                version=f"v13-cal-{ep_tag}",
            )
            print(
                f"  [{ep_tag}] iso_hyp_vs_mem_delta OOF weights={cal_fit_meta['fold_iso_weights']} "
                f"full={cal_fit_meta['full_iso_weight']} (cov w1/h1/np={cov_w1}/{cov_h1}/{cov_np})",
                flush=True,
            )

            # Also record calibrated-novelty-ONLY (alpha=0) to isolate the calibrated scalar effect cleanly!
            top_w1_c0, km = issue_top25_from_scores(w1_iso, cal_lps["w1"], km, workers=args.workers)
            top_h1_c0, km = issue_top25_from_scores(h1_iso, cal_lps["h1"], km, workers=args.workers)
            top_np_c0, km = issue_top25_from_scores(np_iso, cal_lps["np500"], km, workers=args.workers)
            rr_w1_c0, _, km = eval_issued_rr(top_w1_c0, w1_base.owners, km, workers=args.workers)
            rr_h1_c0, _, km = eval_issued_rr(top_h1_c0, h1_base.owners, km, workers=args.workers)
            rr_np_c0, _, km = eval_issued_rr(top_np_c0, np_base.owners, km, workers=args.workers)
            cal0_nm = f"cal_only_{ep_tag}"
            arm_results[cal0_nm] = {
                "arm": cal0_nm,
                "epoch": ep_tag,
                "bmg": compute_bmg_scalar(w1_rr=rr_w1_c0, w1_owners=w1_base.owners, h1_rr=rr_h1_c0, np500_rr=rr_np_c0, protocol_meta=proto, cfg=bcfg),
                "w1_slices": _detailed_w1_slices(rr_w1_c0, w1_base.owners),
                "forensic_slices": _forensic_slice_scores(rr_w1_c0, f_masks),
                "h1_mrr": round(float(rr_h1_c0.mean()), 5),
                "h1_hyp_at_1": _hyp_at_1_rate(top_h1_c0, h1_iso, km),
                "h1_pi_p50": round(float(np.median(cal_qpreds["h1"]["pi_slate"].to_numpy())), 4),
                "np500_strata": _np500_strata_mrr(rr_np_c0, np_strata),
                "swapguard": sg_base,
                "fit_meta": cal_fit_meta,
            }
            rr_store[cal0_nm] = {"w1": rr_w1_c0, "h1": rr_h1_c0, "np500": rr_np_c0}
            bundles[cal0_nm] = cal_bnd

            arm_configs = [
                (f"legacy_pooled_{ep_tag}_p55", base_bnd, base_lps, base_qpreds, False, 0.55, None, 0.85, 1.0, None),
                (f"wc_{ep_tag}_p35", base_bnd, base_lps, base_qpreds, True, 0.35, None, 0.85, 1.0, None),
                (f"wc_cal_{ep_tag}_p35", cal_bnd, cal_lps, cal_qpreds, True, 0.35, None, 0.85, 1.0, cal_fit_meta),
                (f"hybrid_{ep_tag}_p35", base_bnd, base_lps, base_qpreds, True, 0.35, 0.50, 0.85, 0.33, None),
                (f"hybrid_cal_{ep_tag}_p35", cal_bnd, cal_lps, cal_qpreds, True, 0.35, 0.50, 0.85, 0.33, cal_fit_meta),
            ]
            for nm, bnd_in, lps_in, qp_in, wc, c1p, cc_pi, cc_g, ce0, fmeta in arm_configs:
                rec, bnd_out, rr_out, km = _eval_isodiff_arm_oof(
                    nm, bnd_in, lps_in, qp_in,
                    w1_iso, w1_base.owners, w1_folds,
                    h1_iso, h1_base.owners,
                    np_iso, np_base.owners, np_strata,
                    sg_r, sg_p, ep_tag, proto, bcfg, km, args.workers,
                    within_channel=wc,
                    c1_min_prob=c1p,
                    cross_channel_min_pi=cc_pi,
                    cross_channel_min_gate=cc_g,
                    ce0_scale=ce0,
                )
                sl = _detailed_w1_slices(rr_out["w1"], w1_base.owners)
                fsc = _forensic_slice_scores(rr_out["w1"], f_masks)
                rec["w1_slices"] = sl
                rec["forensic_slices"] = fsc
                if fmeta is not None:
                    rec["fit_meta"] = fmeta
                rec["vs_base_rh"] = {
                    "h1": _rescues_harms(rr_out["h1"], rr_h1_b),
                    "w1_c1": _rescues_harms(rr_out["w1"], rr_w1_b, w1_cls == "C1"),
                    "w1_c2": _rescues_harms(rr_out["w1"], rr_w1_b, w1_cls == "C2"),
                    "w1_c3": _rescues_harms(rr_out["w1"], rr_w1_b, w1_cls == "C3"),
                    "np500": _rescues_harms(rr_out["np500"], rr_np_b),
                }
                arm_results[nm] = rec
                bundles[nm] = bnd_out
                rr_store[nm] = rr_out
                sg = rec["swapguard"]
                rh_h1 = rec["vs_base_rh"]["h1"]
                rh_c1 = rec["vs_base_rh"]["w1_c1"]
                print(
                    f"  {nm:26s} (a={rec['full_alpha']:.2f}, folds={rec['fold_alphas']}) | "
                    f"BMG={rec['bmg']['bmg']:.5f} ({rec['bmg']['bmg']-bmg_base['bmg']:+.5f}) "
                    f"C1={sl['C1']:.5f}({rh_c1['r1_rescues']}:{rh_c1['r1_harms']}) C2={sl['C2']:.5f} C3={sl['C3']:.5f} "
                    f"H1={rec['h1_mrr']:.5f}({rh_h1['rescues']}:{rh_h1['harms']} r1={rh_h1['r1_rescues']}:{rh_h1['r1_harms']}) "
                    f"NP={rec['np500_strata']['all']:.5f} "
                    f"| SG={'PASS' if sg['gate_pass'] else 'FAIL'} ({sg['perm_mrr']:.4f}/{sg['median_rho']:.4f})",
                    flush=True,
                )

        # --- Step 4: Track B — C1 Margin-Gated Acceptance + SpecEmbed-v2 ±20ppm Rescue Audit ---
        print("\n[4/5] Evaluating Track B (C1 TP/FP curve, CommonKey OOF c1_margin_gate, & SpecEmbed-v2 ±20ppm rescue)...", flush=True)
        tb_tp_fp, km = _evaluate_track_b_tp_fp_curve(w1_base.owners, h1_base.owners, np_base.owners, km, args.workers)
        for tbl_nm, tbl_res in tb_tp_fp.items():
            u80 = tbl_res["uncond_0.80"]
            r50 = tbl_res["raw_0.50"]
            mg = tbl_res["mg_0.50_g15_p3"]
            print(
                f"  [C1 {tbl_nm:24s}] p>=0.80: trig={u80['n_triggered']:3d} TP={u80['n_tp']:3d} FP={u80['n_fp']:3d} (prec={u80['precision']:.3f}) | "
                f"raw>=0.50: trig={r50['n_triggered']:3d} TP={r50['n_tp']:3d} FP={r50['n_fp']:3d} (prec={r50['precision']:.3f}) | "
                f"mg(0.50/0.15/3): trig={mg['n_triggered']:3d} TP={mg['n_tp']:3d} FP={mg['n_fp']:3d} (prec={mg['precision']:.3f})",
                flush=True,
            )

        # Attach `c1_max_n_matched` from w1_gnps_xpol / pf3_cache onto w1_c, h1_c, np_c to test CommonKey OOF `c1_margin_gate=True`
        def _attach_c1_peaks(df_c: pl.DataFrame, score_path: Path) -> pl.DataFrame:
            sc = pl.read_parquet(check_unsealed(score_path))
            id_c = "bag_id" if "bag_id" in sc.columns else "qid"
            k_c = "key" if "key" in sc.columns else "ik14"
            pk = (
                sc.select(
                    pl.col(id_c).cast(pl.Int64).alias("qid"),
                    pl.col(k_c).cast(pl.String).alias("__pk_key"),
                    pl.col("c1_max_n_matched").cast(pl.Int32).alias("__c1_nm"),
                )
                .group_by(["qid", "__pk_key"])
                .agg(pl.col("__c1_nm").max())
            )
            j_mk = df_c.select("qid", pl.col("metric_key").cast(pl.String).alias("__pk_key")).join(
                pk, on=["qid", "__pk_key"], how="left", maintain_order="left"
            )["__c1_nm"]
            j_ik = df_c.select("qid", pl.col("ik14").cast(pl.String).alias("__pk_key")).join(
                pk, on=["qid", "__pk_key"], how="left", maintain_order="left"
            )["__c1_nm"]
            nm_col = (
                pl.DataFrame({"a": j_mk, "b": j_ik})
                .select(pl.coalesce("a", "b").fill_null(0).cast(pl.Int32).alias("c1_max_n_matched"))["c1_max_n_matched"]
            )
            base_d = df_c.drop("c1_max_n_matched") if "c1_max_n_matched" in df_c.columns else df_c
            return base_d.with_columns(nm_col)

        w1_c_pk = _attach_c1_peaks(w1_c, DATA / "tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet")
        h1_c_pk = _attach_c1_peaks(h1_c, DATA / "tmp/specuni_stage2b_pf3_cache/h1_c1_scores.parquet")
        np_c_pk = _attach_c1_peaks(np_c, DATA / "tmp/specuni_stage2b_pf3_cache/np500_c1_scores.parquet")

        mg_bnd, mg_lps, mg_qpreds, mg_fit_meta = _fit_commonkey_oof_and_full(
            w1_c_pk, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
            h1_c_pk, h1_qmeta, np_c_pk, np_qmeta, sf_w, proto, bcfg,
            c1_margin_gate=True,
            c1_min_prob=0.80,
            c1_margin_min_prob=0.50,
            c1_margin_min_gap=0.15,
            c1_margin_min_peaks=3,
            version="v13-c1-margin-gate",
        )
        top_w1_mg, km = issue_top25_from_scores(w1_c_pk, mg_lps["w1"], km, workers=args.workers)
        top_h1_mg, km = issue_top25_from_scores(h1_c_pk, mg_lps["h1"], km, workers=args.workers)
        top_np_mg, km = issue_top25_from_scores(np_c_pk, mg_lps["np500"], km, workers=args.workers)
        rr_w1_mg, _, km = eval_issued_rr(top_w1_mg, w1_base.owners, km, workers=args.workers)
        rr_h1_mg, _, km = eval_issued_rr(top_h1_mg, h1_base.owners, km, workers=args.workers)
        rr_np_mg, _, km = eval_issued_rr(top_np_mg, np_base.owners, km, workers=args.workers)
        bmg_mg = compute_bmg_scalar(
            w1_rr=rr_w1_mg, w1_owners=w1_base.owners, h1_rr=rr_h1_mg, np500_rr=rr_np_mg, protocol_meta=proto, cfg=bcfg
        )
        sl_mg = _detailed_w1_slices(rr_w1_mg, w1_base.owners)
        fsc_mg = _forensic_slice_scores(rr_w1_mg, f_masks)
        np_st_mg = _np500_strata_mrr(rr_np_mg, np_strata)
        arm_results["c1_margin_gate_050"] = {
            "arm": "c1_margin_gate_050",
            "bmg": bmg_mg,
            "w1_slices": sl_mg,
            "forensic_slices": fsc_mg,
            "h1_mrr": round(float(rr_h1_mg.mean()), 5),
            "h1_hyp_at_1": _hyp_at_1_rate(top_h1_mg, h1_c_pk, km),
            "h1_pi_p50": round(float(np.median(mg_qpreds["h1"]["pi_slate"].to_numpy())), 4),
            "np500_strata": np_st_mg,
            "swapguard": sg_base,
            "fit_meta": mg_fit_meta,
            "vs_base_rh": {
                "h1": _rescues_harms(rr_h1_mg, rr_h1_b),
                "w1_c1": _rescues_harms(rr_w1_mg, rr_w1_b, w1_cls == "C1"),
                "w1_c2": _rescues_harms(rr_w1_mg, rr_w1_b, w1_cls == "C2"),
                "w1_c3": _rescues_harms(rr_w1_mg, rr_w1_b, w1_cls == "C3"),
                "np500": _rescues_harms(rr_np_mg, rr_np_b),
            },
        }
        rr_store["c1_margin_gate_050"] = {"w1": rr_w1_mg, "h1": rr_h1_mg, "np500": rr_np_mg}
        bundles["c1_margin_gate_050"] = mg_bnd
        print(
            f"  c1_margin_gate_050 (CommonKey OOF) | BMG={bmg_mg['bmg']:.5f} ({bmg_mg['bmg']-bmg_base['bmg']:+.5f}) "
            f"C1={sl_mg['C1']:.5f} C1d={fsc_mg['c1_disjoint']:.5f} C2={sl_mg['C2']:.5f} C3={sl_mg['C3']:.5f} "
            f"H1={rr_h1_mg.mean():.5f} NP={np_st_mg['all']:.5f}",
            flush=True,
        )

        # B3: SpecEmbed-v2 ±20ppm rescue audit on W1 C1 missing truths
        tb_se_rescue = _evaluate_track_b_specembed_rescue(w1_base.owners, w1_c, w1_qdf, w1_st, lib_structs)
        print(
            f"  [SpecEmbed-v2 ±max(20ppm,0.01Da) Top-5] W1 C1 missing from K=96: {tb_se_rescue['n_missing_from_k96']} "
            f"(in library_open_v2: {tb_se_rescue['n_missing_in_library_open_v2']}), "
            f"RESCUED: {tb_se_rescue['n_rescued_of_missing_in_lib']}/{tb_se_rescue['n_missing_in_library_open_v2']} "
            f"({100.0 * tb_se_rescue['rescue_rate_in_lib']:.1f}%), "
            f"mean_inj/q={tb_se_rescue['telemetry']['mean_injected_per_q']}, "
            f"v4_exclude_leaks={tb_se_rescue['v4_exclude_test_leaks']}, wall={tb_se_rescue['wall_s_cpu_all_c1']}s",
            flush=True,
        )

        # --- Step 5: Paired 5,000-Draw Family-Cluster Bootstraps vs BOTH v8-release AND v12-Grand ---
        print("\n[5/5] Computing 5,000-draw paired family-cluster bootstraps vs v8-release AND v12-Grand...", flush=True)
        for nm, r in arm_results.items():
            rr = rr_store[nm]
            r["gate_vs_v8"] = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=rr_store["v8_release"],
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            r["gate_vs_v12_grand"] = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=r["swapguard"],
                baseline=rr_store["v12_grand_base"],
                protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            gv8 = r["gate_vs_v8"]["paired_vs_base"]
            gv12 = r["gate_vs_v12_grand"]["paired_vs_base"]
            print(
                f"  {nm:26s} | vs v12-Grand BMG {gv12['bmg']['delta']:+.5f} [{gv12['bmg']['ci95'][0]:+.5f},{gv12['bmg']['ci95'][1]:+.5f}] "
                f"H1 {gv12['h1']['delta']:+.5f} [{gv12['h1']['ci95'][0]:+.5f},{gv12['h1']['ci95'][1]:+.5f}] "
                f"NP {gv12['np500']['delta']:+.5f} | vs v8 BMG {gv8['bmg']['delta']:+.5f} [{gv8['bmg']['ci95'][0]:+.5f},{gv8['bmg']['ci95'][1]:+.5f}]",
                flush=True,
            )

        rep = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "v8_release": {
                "bmg": bmg_v8,
                "w1_slices": v8_sl,
                "h1_mrr": round(float(rr_h1_v8.mean()), 5),
                "np500_strata": _np500_strata_mrr(rr_np_v8, np_strata),
            },
            "arms": arm_results,
            "track_b_tp_fp_curve": tb_tp_fp,
            "track_b_specembed_rescue": tb_se_rescue,
        }
        out_p = args.out_dir / "v13_isodiff_c1_gate_report.json"
        out_p.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"\nSaved {out_p} in {rep['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
