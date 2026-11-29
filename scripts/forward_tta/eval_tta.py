"""Comprehensive paired family-bootstrap evaluator for Forward-TTA across all 5 sealed panels.

Evaluates Mechanism 1 (stepped-CE superposition), Mechanism 2 (query-shared domain/CE EM,
LSE marginalization, delta_ppm), Mechanism 3 (grass-safe peak reweighting), and combined
TTA recipes on:
  1. H1 K128 (154q, 100% CE=NaN) + strata + v7 fusion
  2. NP500 K128 (500q) + strict K64 SwapGuard (table_perm <= 0.100, median_rho <= 0.25)
  3. enveda-np-examples (all 250 real timsTOF NPs in W1: all-formula, same-formula, clean pairs, stepped vs single)
  4. Locked W1-disjoint (1,181 same-formula bags + 1,713 all-formula + 1,548 clean pairs),
     broken out by stepped-CE vs single-CE vs NaN-CE and timsTOF (NP/E180) vs QTOF vs Orbitrap!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.domains import DOMAIN_INDEX, DOMAINS
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.tta import (
    DELTA_PPM_GRID,
    infer_hierarchical_em,
    infer_query_shared_em,
    infer_scan_shared_em,
    marginalize_lse,
    score_bag_unified_tta,
)
from casmi.metric import grouped_rr
from scripts.forward_tta.score_tta import COL_INDEX, SCORE_COLS
from scripts.forward_v3 import report as native
from scripts.fwd_gap import fit_eval
from scripts.fwd_gap.analyze import wins
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.path_ion_fit import report as fixed
from scripts.path_ion_full.report import H1_CELLS
from scripts.w1_autopsy.inputs import load as load_w1_archive


def _aggregate_simple(arr: np.ndarray, cells: np.ndarray, n_rows: int, col: str) -> np.ndarray:
    """Sum one per-instance column to per-candidate scores."""
    return np.bincount(cells, weights=arr[:, COL_INDEX[col]].astype(np.float64), minlength=n_rows)


def _bag_groups(rows: pl.DataFrame, cells: np.ndarray, i_spec: np.ndarray):
    """Build exact per-bag (candidate_indices, unique_scans, instance_grid_indices) for bag-level EM.

    Returns list of tuples: (bag_id, cand_row_indices (K,), scan_ids (S,), inst_idx (K, S) int64).
    """
    bag_ids = rows["bag_id"].to_numpy()
    inst_bags = bag_ids[cells]
    # Sort instances by (bag_id, cell_index, i_spec) for O(N log N) exact grouping.
    order = np.lexsort((i_spec, cells, inst_bags))
    b_sorted = inst_bags[order]
    c_sorted = cells[order]
    s_sorted = i_spec[order]
    splits = np.r_[0, np.flatnonzero(np.diff(b_sorted)) + 1, len(b_sorted)]

    groups = []
    for a, b in zip(splits[:-1], splits[1:], strict=True):
        bid = int(b_sorted[a])
        cs = c_sorted[a:b]
        ss = s_sorted[a:b]
        idx = order[a:b]
        u_c, c_inv = np.unique(cs, return_inverse=True)
        u_s, s_inv = np.unique(ss, return_inverse=True)
        K, S = len(u_c), len(u_s)
        mat = np.full((K, S), -1, dtype=np.int64)
        mat[c_inv, s_inv] = idx
        if (mat < 0).any():
            raise ValueError(f"bag {bid}: incomplete (candidate, scan) Cartesian grid")
        groups.append((bid, u_c, u_s, mat))
    return groups


def compute_tta_methods_for_panel(
    arr: np.ndarray,
    rows: pl.DataFrame,
    cells: np.ndarray,
    i_spec: np.ndarray,
    sp: PackedSpectra,
) -> dict[str, np.ndarray]:
    """Compute per-candidate scores (length rows.height) for all TTA mechanisms on one panel."""
    n_rows = rows.height
    methods: dict[str, np.ndarray] = {}

    # 1. Direct summed single-column variants (zero cross-candidate interaction).
    direct_cols = (
        "stock",
        "step_unif_truedom",
        "step_wstock_truedom",
        "step_low_truedom",
        "step_high_truedom",
        "step_fullnoise_truedom",
        "d0_c0",  # timstof
        "d1_c0",  # qtof
        "d2_c0",  # orbitrap
        "step_unif_d0",
        "step_unif_d1",
        "step_unif_d2",
        "dom_pmix_all",
        "dom_pmix_qo",
        "dom_pmix_tq",
        "step_dom_pmix_all",
        "step_dom_pmix_qo",
        "noisevar_d0",
        "noisevar_d1",
        "noisevar_d2",
        "coupled_d0",
        "coupled_d1",
        "coupled_d2",
        "grass_clip_005",
        "grass_clip_01",
        "grass_clip_02",
        "grass_clip_05",
        "grass_soft_01",
        "grass_pow_075",
        "grass_pow_100",
        "grass_clip_01_qtof",
        "grass_clip_01_step_qo",
    )
    for col in direct_cols:
        methods[col] = _aggregate_simple(arr, cells, n_rows, col)

    # Simple domain-mean baselines (scan-level arithmetic mean over domains at stock CE).
    methods["dom_mean_all"] = (methods["d0_c0"] + methods["d1_c0"] + methods["d2_c0"]) / 3.0
    methods["dom_mean_qo"] = 0.5 * (methods["d1_c0"] + methods["d2_c0"])
    methods["dom_mean_tq"] = 0.5 * (methods["d0_c0"] + methods["d1_c0"])
    # TimsTOF-only grass clipping (clip <1% on timsTOF scans only, stock elsewhere).
    scan_dom_inst = sp.domain_id[i_spec]
    is_timstof_inst = scan_dom_inst == DOMAIN_INDEX["timstof"]
    w_tt_grass = np.where(
        is_timstof_inst, arr[:, COL_INDEX["grass_clip_01"]], arr[:, COL_INDEX["stock"]]
    ).astype(np.float64)
    methods["grass_clip_01_timstof_only"] = np.bincount(cells, weights=w_tt_grass, minlength=n_rows)
    # TimsTOF-only qtof override (keep true domain on QTOF/Orbitrap/ITFT, swap timsTOF -> qtof or qo).
    w_tt_qtof = np.where(
        is_timstof_inst, arr[:, COL_INDEX["d1_c0"]], arr[:, COL_INDEX["stock"]]
    ).astype(np.float64)
    methods["timstof_to_qtof"] = np.bincount(cells, weights=w_tt_qtof, minlength=n_rows)
    w_tt_qo = np.where(
        is_timstof_inst, arr[:, COL_INDEX["dom_pmix_qo"]], arr[:, COL_INDEX["stock"]]
    ).astype(np.float64)
    methods["timstof_to_qo_pmix"] = np.bincount(cells, weights=w_tt_qo, minlength=n_rows)

    # 2. Bag-level candidate-permutation-invariant EM & LSE methods!
    groups = _bag_groups(rows, cells, i_spec)

    # Pre-index columns for fast slicing.
    dom_ce_cols = np.array([[COL_INDEX[f"d{d}_c{c}"] for c in range(7)] for d in range(3)], dtype=np.int64)  # (3, 7)
    ppm_cols = np.array(
        [COL_INDEX["stock"] if p == 0.0 else COL_INDEX[f"ppm_{'m' if p < 0 else 'p'}{abs(int(p))}"] for p in DELTA_PPM_GRID],
        dtype=np.int64,
    )
    step_dom_cols = np.array([COL_INDEX[f"step_unif_d{d}"] for d in range(3)], dtype=np.int64)

    bag_methods = (
        "ce_lse_b1",
        "ce_lse_b4",
        "ce_em_exp_b2",
        "ce_em_exp_b6",
        "ce_em_lse_b4",
        "ce_em_lse_b8",
        "ce_em_lse_b12",
        "ce_em_lse_neff",
        "ce_em_nan_only_b4",
        "ce_em_nan_only_lse_b4",
        "ce_em_nan_only_lse_b8",
        "ce_lse_nan_only_b4",
        "ce_lse_nan_only_b8",
        "dom_em_exp_b2",
        "dom_em_exp_b6",
        "dom_lse_b2",
        "hier_em_exp_b2",
        "hier_em_exp_b4",
        "hier_em_lse_b4",
        "inst_hier_em_lse_b4",
        "inst_hier_em_lse_b8",
        "inst_hier_step_ppm_b4",
        "inst_hier_step_ppm_b8",
        "inst_hier_step_ppm_grass",
        "ppm_em_b2",
        "ppm_em_b6",
        "ppm_lse_b2",
        "comb_step_ce_em",
        "comb_step_ce_dom_em",
        "comb_step_ce_dom_pmix",
        "comb_step_ce_em_ttqo",
        "prod_ce_ppm_b4",
        "prod_ce_ppm_b8",
        "prod_ce_ppm_grass_b4",
        "forward_tta_v1_full",
        "forward_tta_v1_fast",
        "forward_tta_v1_nograss",
    )
    for name in bag_methods:
        methods[name] = np.full(n_rows, np.nan, dtype=np.float64)

    # Precompute candidate-blind per-scan effective peak count N_eff(s) = 1 / sum_p w_p^2.
    # For a single scan, N_eff * spec_ll approximates the unnormalized log-likelihood scale.
    used_scans_all = np.unique(i_spec)
    n_eff_map = {}
    for sid in used_scans_all:
        a_p, b_p = int(sp.off[sid]), int(sp.off[sid + 1])
        pw = sp.w[a_p:b_p].astype(np.float64)
        denom = float(np.sum(pw * pw))
        n_eff_map[int(sid)] = float(np.clip(1.0 / denom if denom > 0 else 4.0, 2.0, 24.0))

    # Mapping true instrument domain_id -> index in TTA_DOMAINS (fallback to orbitrap for itft, qtof otherwise).
    dom_to_tta = {
        DOMAIN_INDEX["timstof"]: 0,
        DOMAIN_INDEX["qtof"]: 1,
        DOMAIN_INDEX["orbitrap"]: 2,
        DOMAIN_INDEX["itft"]: 2,
    }

    for _bid, u_c, u_s, mat in groups:
        K, S = mat.shape
        n_ce_s = np.isfinite(sp.ce[u_s]).sum(axis=1)  # (S,)
        dom_s = sp.domain_id[u_s]  # (S,)
        tta_d_s = np.array([dom_to_tta.get(int(d), 1) for d in dom_s], dtype=np.int64)
        neff_s = np.array([n_eff_map[int(s)] for s in u_s], dtype=np.float64)  # (S,)

        # Build (K, S, 3, 7) tensor and (S, 7) valid CE mask.
        L_4d = arr[mat[:, :, None, None], dom_ce_cols[None, None, :, :]].astype(np.float64)  # (K, S, 3, 7)
        valid_sc = np.zeros((S, 7), dtype=bool)
        for s_i in range(S):
            nc = int(n_ce_s[s_i])
            if nc == 0:
                valid_sc[s_i, :] = True  # NaN + 10,20,30,40,50,65
            elif nc == 1:
                valid_sc[s_i, :6] = True  # E0 + 4 shifts + NaN
            else:
                # Stepped: stock + E1..Em
                valid_sc[s_i, : min(nc + 1, 7)] = True

        # Extract true-domain CE tensor (K, S, 7).
        L_ce_true = L_4d[:, np.arange(S), tta_d_s, :]  # (K, S, 7)

        # CE-only LSE & EM (all scans).
        methods["ce_lse_b1"][u_c] = marginalize_lse(L_ce_true, valid=valid_sc, beta=1.0)
        methods["ce_lse_b4"][u_c] = marginalize_lse(L_ce_true, valid=valid_sc, beta=4.0)
        methods["ce_em_exp_b2"][u_c], _ = infer_scan_shared_em(L_ce_true, valid=valid_sc, beta=2.0, prior_alpha=0.5, n_iters=3, score_mode="expected")
        methods["ce_em_exp_b6"][u_c], _ = infer_scan_shared_em(L_ce_true, valid=valid_sc, beta=6.0, prior_alpha=0.5, n_iters=3, score_mode="expected")
        methods["ce_em_lse_b4"][u_c], _ = infer_scan_shared_em(L_ce_true, valid=valid_sc, beta=4.0, prior_alpha=0.5, n_iters=3, score_mode="lse")
        methods["ce_em_lse_b8"][u_c], _ = infer_scan_shared_em(L_ce_true, valid=valid_sc, beta=8.0, prior_alpha=0.5, n_iters=3, score_mode="lse")
        methods["ce_em_lse_b12"][u_c], _ = infer_scan_shared_em(L_ce_true, valid=valid_sc, beta=12.0, prior_alpha=0.5, n_iters=3, score_mode="lse")

        # Per-scan N_eff(s)-scaled CE EM + LSE (true unnormalized peak-count likelihood scale!).
        sc_neff = np.zeros(K, dtype=np.float64)
        for s_i in range(S):
            b_eff = 0.5 * neff_s[s_i]
            s_sc, _ = infer_scan_shared_em(
                L_ce_true[:, s_i : s_i + 1, :],
                valid=valid_sc[s_i : s_i + 1, :],
                beta=b_eff,
                prior_alpha=0.5,
                n_iters=3,
                score_mode="lse",
            )
            sc_neff += s_sc
        methods["ce_em_lse_neff"][u_c] = sc_neff

        # CE-only EM/LSE applied ONLY to CE=NaN scans (exact stock on known-CE scans!).
        valid_nan_only = np.zeros((S, 7), dtype=bool)
        for s_i in range(S):
            if n_ce_s[s_i] == 0:
                valid_nan_only[s_i, :] = True
            else:
                valid_nan_only[s_i, 0] = True
        methods["ce_em_nan_only_b4"][u_c], _ = infer_scan_shared_em(
            L_ce_true, valid=valid_nan_only, beta=4.0, prior_alpha=0.5, n_iters=3, score_mode="expected"
        )
        methods["ce_em_nan_only_lse_b4"][u_c], _ = infer_scan_shared_em(
            L_ce_true, valid=valid_nan_only, beta=4.0, prior_alpha=0.5, n_iters=3, score_mode="lse"
        )
        methods["ce_em_nan_only_lse_b8"][u_c], _ = infer_scan_shared_em(
            L_ce_true, valid=valid_nan_only, beta=8.0, prior_alpha=0.5, n_iters=3, score_mode="lse"
        )
        methods["ce_lse_nan_only_b4"][u_c] = marginalize_lse(L_ce_true, valid=valid_nan_only, beta=4.0)
        methods["ce_lse_nan_only_b8"][u_c] = marginalize_lse(L_ce_true, valid=valid_nan_only, beta=8.0)

        # Query-shared domain EM & LSE at stock CE (c=0).
        L_dom = L_4d[:, :, :, 0]  # (K, S, 3)
        methods["dom_em_exp_b2"][u_c], _ = infer_query_shared_em(L_dom, beta=2.0, prior_alpha=0.5, n_iters=3, score_mode="expected")
        methods["dom_em_exp_b6"][u_c], _ = infer_query_shared_em(L_dom, beta=6.0, prior_alpha=0.5, n_iters=3, score_mode="expected")
        methods["dom_lse_b2"][u_c] = marginalize_lse(L_dom, beta=2.0)

        # Hierarchical EM: query-shared domain alpha_q(d) + per-scan energy pi_s(c).
        methods["hier_em_exp_b2"][u_c], _, _ = infer_hierarchical_em(
            L_4d, valid_sc=valid_sc, beta_d=2.0, beta_c=2.0, cand_temp=1.0, alpha_d=0.5, alpha_c=0.5, n_iters=3, score_mode="expected"
        )
        methods["hier_em_exp_b4"][u_c], _, _ = infer_hierarchical_em(
            L_4d, valid_sc=valid_sc, beta_d=4.0, beta_c=4.0, cand_temp=1.0, alpha_d=0.5, alpha_c=0.5, n_iters=3, score_mode="expected"
        )
        methods["hier_em_lse_b4"][u_c], _, _ = infer_hierarchical_em(
            L_4d, valid_sc=valid_sc, beta_d=4.0, beta_c=4.0, cand_temp=1.0, alpha_d=0.5, alpha_c=0.5, n_iters=3, score_mode="lse"
        )

        # Instrument-aware domain prior:
        # Orbitrap/ITFT already matches high-res NP chemistry (anchor strongly on Orbitrap);
        # QTOF gets mild regularization; timsTOF allows EM to adapt between synthetic E180 and real NP chemistry!
        dom_counts = np.bincount(tta_d_s, minlength=3)
        maj_dom = int(np.argmax(dom_counts))
        if maj_dom == 2:  # orbitrap / itft
            prior_d_inst = np.array([0.02, 0.08, 0.90], dtype=np.float64)
            alpha_d_inst = 2.0
        elif maj_dom == 1:  # qtof
            prior_d_inst = np.array([0.20, 0.60, 0.20], dtype=np.float64)
            alpha_d_inst = 0.5
        else:  # timstof
            prior_d_inst = np.array([0.50, 0.25, 0.25], dtype=np.float64)
            alpha_d_inst = 0.5

        methods["inst_hier_em_lse_b4"][u_c], _, _ = infer_hierarchical_em(
            L_4d, valid_sc=valid_sc, prior_d=prior_d_inst, beta_d=4.0, beta_c=4.0,
            cand_temp=1.0, alpha_d=alpha_d_inst, alpha_c=0.5, n_iters=3, score_mode="lse"
        )
        methods["inst_hier_em_lse_b8"][u_c], _, _ = infer_hierarchical_em(
            L_4d, valid_sc=valid_sc, prior_d=prior_d_inst, beta_d=6.0, beta_c=8.0,
            cand_temp=1.0, alpha_d=alpha_d_inst, alpha_c=0.5, n_iters=3, score_mode="lse"
        )

        # Query-shared delta_ppm EM & LSE (pooled across all scans of query q).
        L_ppm = arr[mat[:, :, None], ppm_cols[None, None, :]].astype(np.float64)  # (K, S, 9)
        ppm_prior = np.exp(-0.5 * (np.asarray(DELTA_PPM_GRID) / 3.0) ** 2)
        ppm_prior /= ppm_prior.sum()
        ppm_em2, _ = infer_query_shared_em(L_ppm, prior=ppm_prior, beta=2.0, prior_alpha=0.5, n_iters=3, score_mode="expected")
        methods["ppm_em_b2"][u_c] = ppm_em2
        methods["ppm_em_b6"][u_c], _ = infer_query_shared_em(L_ppm, prior=ppm_prior, beta=6.0, prior_alpha=0.5, n_iters=3, score_mode="expected")
        methods["ppm_lse_b2"][u_c] = marginalize_lse(L_ppm, prior=ppm_prior, beta=2.0)

        stock_sum = np.sum(arr[mat, COL_INDEX["stock"]].astype(np.float64), axis=1)
        ppm_delta = ppm_em2 - stock_sum
        grass_soft_delta = np.sum(arr[mat, COL_INDEX["grass_soft_01"]].astype(np.float64), axis=1) - stock_sum

        # Combined clean physics policies:
        # (a) Stepped scans -> peak-level uniform superposition; NaN-CE scans -> per-scan CE EM (b=4); Single-CE -> stock.
        L_comb_ce = L_ce_true.copy()
        valid_comb = np.zeros((S, 7), dtype=bool)
        step_truedom_s = arr[mat, COL_INDEX["step_unif_truedom"]].astype(np.float64)  # (K, S)
        for s_i in range(S):
            if n_ce_s[s_i] == 0:
                valid_comb[s_i, :] = True
            elif n_ce_s[s_i] >= 2:
                L_comb_ce[:, s_i, 0] = step_truedom_s[:, s_i]
                valid_comb[s_i, 0] = True
            else:
                valid_comb[s_i, 0] = True
        methods["comb_step_ce_em"][u_c], _ = infer_scan_shared_em(
            L_comb_ce, valid=valid_comb, beta=4.0, prior_alpha=0.5, n_iters=3, score_mode="expected"
        )

        # (b) Same + query-shared domain EM over {timstof, qtof, orbitrap}.
        L_comb_4d = L_4d.copy()
        step_d_s = arr[mat[:, :, None], step_dom_cols[None, None, :]].astype(np.float64)  # (K, S, 3)
        for s_i in range(S):
            if n_ce_s[s_i] >= 2:
                L_comb_4d[:, s_i, :, 0] = step_d_s[:, s_i, :]
        methods["comb_step_ce_dom_em"][u_c], _, _ = infer_hierarchical_em(
            L_comb_4d, valid_sc=valid_comb, beta_d=4.0, beta_c=4.0, cand_temp=1.0, alpha_d=0.5, alpha_c=0.5, n_iters=3, score_mode="expected"
        )

        # Instrument-aware hierarchical EM + LSE + Stepped-CE peak-mix + query-shared delta_ppm (+ optional soft grass)!
        ih_b4, _, _ = infer_hierarchical_em(
            L_comb_4d, valid_sc=valid_sc, prior_d=prior_d_inst, beta_d=4.0, beta_c=4.0,
            cand_temp=1.0, alpha_d=alpha_d_inst, alpha_c=0.5, n_iters=3, score_mode="lse"
        )
        ih_b8, _, _ = infer_hierarchical_em(
            L_comb_4d, valid_sc=valid_sc, prior_d=prior_d_inst, beta_d=6.0, beta_c=8.0,
            cand_temp=1.0, alpha_d=alpha_d_inst, alpha_c=0.5, n_iters=3, score_mode="lse"
        )
        methods["inst_hier_step_ppm_b4"][u_c] = ih_b4 + ppm_delta
        methods["inst_hier_step_ppm_b8"][u_c] = ih_b8 + ppm_delta
        methods["inst_hier_step_ppm_grass"][u_c] = ih_b4 + ppm_delta + 0.5 * grass_soft_delta

        # Production ultra-lean TTA: CE EM+LSE + query-shared delta_ppm (+ optional 0.5x soft grass)!
        methods["prod_ce_ppm_b4"][u_c] = methods["ce_em_lse_b4"][u_c] + ppm_delta
        methods["prod_ce_ppm_b8"][u_c] = methods["ce_em_lse_b8"][u_c] + ppm_delta
        methods["prod_ce_ppm_grass_b4"][u_c] = methods["ce_em_lse_b4"][u_c] + ppm_delta + 0.5 * grass_soft_delta

        # Unified production Forward-TTA v1 (instrument-aware physics, zero Orbitrap bias, zero tuning):
        stock_ks = arr[mat, COL_INDEX["stock"]].astype(np.float64)
        grass_soft_ks = arr[mat, COL_INDEX["grass_soft_01"]].astype(np.float64)
        methods["forward_tta_v1_full"][u_c], _ = score_bag_unified_tta(
            L_4d, step_d_s, L_ppm, stock_ks, grass_soft_ks, n_ce_s, tta_d_s, mode="full", grass_weight=0.5
        )
        methods["forward_tta_v1_fast"][u_c], _ = score_bag_unified_tta(
            L_4d, step_d_s, L_ppm, stock_ks, grass_soft_ks, n_ce_s, tta_d_s, mode="fast", grass_weight=0.5
        )
        methods["forward_tta_v1_nograss"][u_c], _ = score_bag_unified_tta(
            L_4d, step_d_s, L_ppm, stock_ks, grass_soft_ks, n_ce_s, tta_d_s, mode="full", grass_weight=0.0
        )

        # (c) Stepped peak-mix + NaN CE EM + domain peak-mix {all}.
        L_dom_pmix_ce = L_comb_ce.copy()
        step_dom_all_s = arr[mat, COL_INDEX["step_dom_pmix_all"]].astype(np.float64)
        for s_i in range(S):
            if n_ce_s[s_i] >= 1:
                L_dom_pmix_ce[:, s_i, 0] = step_dom_all_s[:, s_i]
        methods["comb_step_ce_dom_pmix"][u_c], _ = infer_scan_shared_em(
            L_dom_pmix_ce, valid=valid_comb, beta=4.0, prior_alpha=0.5, n_iters=3, score_mode="expected"
        )

        # (d) Stepped peak-mix + NaN CE EM + timsTOF -> QTOF/Orbitrap peak-mix.
        L_ttqo = L_comb_ce.copy()
        step_dom_qo_s = arr[mat, COL_INDEX["step_dom_pmix_qo"]].astype(np.float64)
        for s_i in range(S):
            if n_ce_s[s_i] >= 1 and dom_s[s_i] == DOMAIN_INDEX["timstof"]:
                L_ttqo[:, s_i, 0] = step_dom_qo_s[:, s_i]
        methods["comb_step_ce_em_ttqo"][u_c], _ = infer_scan_shared_em(
            L_ttqo, valid=valid_comb, beta=4.0, prior_alpha=0.5, n_iters=3, score_mode="expected"
        )

    return methods


def _eval_rr_table(
    bags: pl.DataFrame,
    rows_base: pl.DataFrame,
    methods: dict[str, np.ndarray],
    panel_rows: pl.DataFrame,
    family_col: str = "family",
) -> tuple[pl.DataFrame, dict]:
    """Join method scores onto native_panel rows, compute expected MRR@25 and paired 95% family CIs vs stock."""
    phys_cols = list(fixed.PHYSICAL)
    score_df = panel_rows.select(
        *[pl.col(c).cast(rows_base.schema[c], strict=True) for c in phys_cols],
        *[pl.Series(name, vals) for name, vals in methods.items()],
    )
    joined = rows_base.join(score_df, on=phys_cols, how="left", validate="1:1", maintain_order="left")
    arms = list(methods.keys())
    rr = expected_rr(bags, joined, arms)
    fam = rr[family_col].to_numpy()
    stock_rr = rr["stock"].to_numpy()
    summary = {}
    for arm in arms:
        x = rr[arm].to_numpy()
        d = paired(x - stock_rr, fam, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}
        summary[arm] = {"mrr25": float(x.mean()), "vs_stock": d}
    return rr, summary


def _eval_swapguard(data: Path, right_rows: pl.DataFrame, perm_rows: pl.DataFrame,
                    right_methods: dict[str, np.ndarray], perm_methods: dict[str, np.ndarray],
                    inputs: native.Inputs) -> dict:
    """Exact official K64 SwapGuard check (table_perm <= 0.100, median_rho <= 0.25) for every method."""
    res = {}
    for arm in right_methods:
        rf = right_rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
            pl.Series(native.LL, right_methods[arm]),
            pl.Series("score", right_methods[arm]),
            pl.Series("ll", right_methods[arm]),
        )
        pf = perm_rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
            pl.Series(native.LL, perm_methods[arm]),
            pl.Series("score", perm_methods[arm]),
            pl.Series("ll", perm_methods[arm]),
        )
        r_row, r_q = fixed.score_k64(data, native.RIGHT, rf, inputs)
        p_row, _ = fixed.score_k64(data, native.PERM, pf, inputs)
        rho = native.within_query_spearman(rf, pf)
        perm_mrr = max(p_row["mrr_at_25"]["pathion"], p_row["mrr_at_25"]["pathion_with_tail"])
        res[arm] = {
            "right_mrr": float(r_row["mrr_at_25"]["pathion"]),
            "perm_mrr": float(p_row["mrr_at_25"]["pathion"]),
            "perm_with_tail": float(p_row["mrr_at_25"]["pathion_with_tail"]),
            "median_rho": float(rho["median_rho"]),
            "pass_perm": bool(perm_mrr <= 0.100),
            "pass_rho": bool(rho["median_rho"] <= 0.25),
            "pass_all": bool(perm_mrr <= 0.100 and rho["median_rho"] <= 0.25),
        }
    return res


def _eval_w1_locked_and_strata(
    data: Path,
    w1_panel_rows: pl.DataFrame,
    w1_methods: dict[str, np.ndarray],
    w1_rr_full: pl.DataFrame,
    w1_sp: PackedSpectra,
) -> dict:
    """Evaluate locked W1-disjoint (1,181 bags) + enveda-np-examples (250 bags) + clean pairs (1,548)."""
    v5 = pl.read_parquet(
        data / "tmp/specworld_physics_v5_20261127/eval/w1.parquet",
        columns=["bag_id", "qid", "ik14", "row", "formula", "key", "scan_count", "forward_v4"],
    )
    v6rows = pl.read_parquet(
        data / "tmp/specworld_physics_v6_20261128/continuation-eval/w1.parquet",
        columns=["bag_id", "qid", "ik14", "row", "is_true"],
    )
    # Build bag metadata (stepped/single/nan, dominant instrument, pool).
    meta_rows = []
    for bid, pool, sp_list, fam, guarded, donor in w1_rr_full.select(
        "bag_id", "pool", "spectra", "family", "guarded", "any_candidate_identity_donor"
    ).iter_rows():
        n_ces = [int(np.isfinite(w1_sp.ce[s]).sum()) for s in sp_list]
        doms = sorted(set(DOMAINS[int(w1_sp.domain_id[s])] for s in sp_list))
        ce_cat = "stepped" if any(n >= 2 for n in n_ces) else ("all_nan" if all(n == 0 for n in n_ces) else "single")
        dom_cat = doms[0] if len(doms) == 1 else "mixed"
        meta_rows.append((bid, pool, fam, ce_cat, dom_cat, bool(guarded), bool(donor)))
    bag_meta = pl.DataFrame(
        meta_rows,
        schema=["bag_id", "pool", "family", "ce_cat", "dom_cat", "guarded", "donor"],
        orient="row",
    )

    score_join = w1_panel_rows.select(
        pl.col("bag_id").cast(v5.schema["bag_id"]),
        pl.col("qid").cast(v5.schema["qid"]),
        pl.col("ik14").cast(v5.schema["ik14"]),
        pl.col("row").cast(v5.schema["row"]),
        *[pl.Series(name, vals) for name, vals in w1_methods.items()],
    )
    all_sf = (
        v5.join(w1_rr_full.select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
        .filter(pl.col("formula") == pl.col("truth_formula"))
        .join(v6rows, on=["bag_id", "qid", "ik14", "row"], validate="1:1")
        .join(score_join, on=["bag_id", "qid", "ik14", "row"], how="left", validate="1:1")
        .join(bag_meta, on="bag_id", validate="m:1")
    )

    def _score_subset(df_sub: pl.DataFrame, *, family_key: str = "family") -> dict:
        df_s = df_sub.sort(["bag_id", "ik14"])
        starts = np.r_[0, np.flatnonzero(np.diff(df_s["bag_id"].to_numpy())) + 1]
        truth = df_s["is_true"].to_numpy()
        keys = df_s["key"].to_numpy()
        fam = df_s[family_key].to_numpy()[starts]
        stock_rr = grouped_rr(starts, truth, df_s["stock"].to_numpy(), keys)
        v4_arch_rr = grouped_rr(starts, truth, df_s["forward_v4"].to_numpy(), keys)
        out = {
            "bags": int(len(starts)),
            "stock_vs_archived_max_abs_rr_diff": float(np.max(np.abs(stock_rr - v4_arch_rr))),
            "methods": {},
        }
        for arm in w1_methods:
            rr_a = grouped_rr(starts, truth, df_s[arm].to_numpy(), keys)
            d = paired(rr_a - stock_rr, fam, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}
            out["methods"][arm] = {"mrr25": float(rr_a.mean()), "vs_stock": d}
        return out

    # 1. Locked W1-disjoint 1,181 same-formula bags
    locked = all_sf.filter(
        pl.col("guarded") & (~pl.col("donor"))
        & pl.col("is_true").any().over("bag_id")
        & (~pl.col("is_true")).any().over("bag_id")
    )
    out_w1 = {
        "locked_1181_all": _score_subset(locked),
        "locked_1181_stepped": _score_subset(locked.filter(pl.col("ce_cat") == "stepped")),
        "locked_1181_single": _score_subset(locked.filter(pl.col("ce_cat") == "single")),
        "locked_1181_all_nan": _score_subset(locked.filter(pl.col("ce_cat") == "all_nan")),
        "locked_1181_timstof": _score_subset(locked.filter(pl.col("dom_cat") == "timstof")),
        "locked_1181_timstof_np": _score_subset(locked.filter((pl.col("dom_cat") == "timstof") & (pl.col("pool") == "np"))),
        "locked_1181_timstof_e180": _score_subset(locked.filter((pl.col("dom_cat") == "timstof") & (pl.col("pool") == "e180"))),
        "locked_1181_qtof": _score_subset(locked.filter(pl.col("dom_cat") == "qtof")),
        "locked_1181_orbitrap": _score_subset(locked.filter(pl.col("dom_cat") == "orbitrap")),
    }

    # 2. enveda-np-examples (all 250 real timsTOF NPs!)
    np_sf_present = all_sf.filter(
        (pl.col("pool") == "np") & pl.col("is_true").any().over("bag_id")
    )
    out_w1["enveda_np_sf_present"] = _score_subset(np_sf_present)
    out_w1["enveda_np_sf_stepped"] = _score_subset(np_sf_present.filter(pl.col("ce_cat") == "stepped"))
    out_w1["enveda_np_sf_single"] = _score_subset(np_sf_present.filter(pl.col("ce_cat") == "single"))

    # All-250 all-formula enveda-np-examples (zero exclusions, exact 250 denominator)
    np_all250 = w1_rr_full.filter(pl.col("pool") == "np").join(bag_meta.select("bag_id", "ce_cat"), on="bag_id")
    fam250 = np_all250["family"].to_numpy()
    st250 = np_all250["stock"].to_numpy()
    out_w1["enveda_np_all250_allformula"] = {
        "bags": int(np_all250.height),
        "methods": {
            arm: {
                "mrr25": float(np_all250[arm].to_numpy().mean()),
                "vs_stock": paired(np_all250[arm].to_numpy() - st250, fam250, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
            }
            for arm in w1_methods
        },
    }

    # 3. W1 clean fixed pairs (1,548 total; 143 NP; 851 Pub; 554 E180)
    pair_ref = pl.read_parquet(
        data / "tmp/codex_fwd_cascade_20261127/held-report/pair_margins.parquet"
    ).filter((pl.col("panel") == "w1") & pl.col("both_endpoint_clean"))
    p_scores = w1_panel_rows.select(
        pl.col("bag_id").cast(pair_ref.schema["bag_id"]),
        pl.col("qid").cast(pair_ref.schema["qid"]),
        pl.col("ik14").cast(pair_ref.schema["truth_ik14"]),
        pl.col("row").cast(pair_ref.schema["truth_row"]),
        *[pl.Series(name, vals) for name, vals in w1_methods.items()],
    )
    t_join = pair_ref.select("bag_id", "qid", ik14="truth_ik14", row="truth_row").join(
        p_scores, on=["bag_id", "qid", "ik14", "row"], how="left", validate="m:1", maintain_order="left"
    )
    r_join = pair_ref.select("bag_id", "qid", ik14="rival_ik14", row="rival_row").join(
        p_scores, on=["bag_id", "qid", "ik14", "row"], how="left", validate="m:1", maintain_order="left"
    )
    fam_p = pair_ref["family_component"].to_numpy()
    pool_p = pair_ref["pool"].to_numpy()
    w_stock_all = wins((t_join["stock"] - r_join["stock"]).to_numpy())
    pairs_out = {}
    for scope_name, mask in (
        ("w1_clean_1548", np.ones(len(pair_ref), dtype=bool)),
        ("w1_np_143", pool_p == "np"),
        ("w1_pub_851", pool_p == "pub"),
        ("w1_e180_554", pool_p == "e180"),
    ):
        d_scope = {"pairs": int(mask.sum()), "methods": {}}
        for arm in w1_methods:
            w_a = wins((t_join[arm] - r_join[arm]).to_numpy())[mask]
            w_s = w_stock_all[mask]
            d = paired(w_a - w_s, fam_p[mask], draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}
            d_scope["methods"][arm] = {"win_rate": float(w_a.mean()), "vs_stock": d}
        pairs_out[scope_name] = d_scope
    out_w1["clean_pairs"] = pairs_out
    return out_w1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--tta-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--archived-scores", type=Path, default=Path("data/tmp/codex_fwd_cascade_20261127/held-scores"))
    ap.add_argument("--panels", nargs="+", default=["h1-k128", "np500-k128", "np500-table", "np500-table_perm", "w1"])
    args = ap.parse_args()

    inputs = native.Inputs()
    _, stages, _, _ = fit_eval.registered_inputs(args.data, inputs)
    stage_by_name = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}
    v7_ckpt = receipt.file_digest(inputs.bind(args.data.resolve().parent / native.V7_CKPT, native.V7_SHA))

    panel_methods = {}
    panel_rows = {}
    panel_sp = {}
    parity = {}

    with usage.Scope() as scope:
        for name in args.panels:
            st_path = stage_by_name[name]
            manifest = json.loads((st_path / "manifest.json").read_text())
            sp = PackedSpectra.load(Path(manifest["spectra"]))
            rows = pl.read_parquet(st_path / "rows.parquet")
            cells = np.load(st_path / "cell_index.npy", mmap_mode="r")
            i_spec = np.load(st_path / "i_spec.npy", mmap_mode="r")
            arr = np.load(args.tta_dir / f"{name}.npy", mmap_mode="r")
            assert arr.shape == (len(cells), len(SCORE_COLS)), f"{name}: bad shape {arr.shape}"

            methods = compute_tta_methods_for_panel(arr, rows, cells, i_spec, sp)
            panel_methods[name] = methods
            panel_rows[name] = rows
            panel_sp[name] = sp

            # Verify exact stock parity against archived v4 scores if available.
            arch_p = args.archived_scores / f"{name}.parquet"
            if arch_p.is_file():
                arch = pl.read_parquet(arch_p)
                diff = np.abs(methods["stock"] - arch[native.LL].to_numpy())
                parity[name] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}
                print(f"[parity {name}] max_abs={parity[name]['max_abs_diff']:.6f}, mean_abs={parity[name]['mean_abs_diff']:.6f}", flush=True)

        report: dict = {"parity": parity, "panels": {}}

        if "h1-k128" in panel_methods:
            arch_df = panel_rows["h1-k128"].select("panel", "bag_id", "qid", "row", "ik14").with_columns(
                pl.Series(native.LL, panel_methods["h1-k128"]["stock"]),
                pl.Series("scan_count", np.bincount(np.load(stage_by_name["h1-k128"] / "cell_index.npy"), minlength=panel_rows["h1-k128"].height).astype(np.uint32)),
            )
            bags, rows_base = native.native_panel(args.data, "h1-k128", arch_df, inputs, v7_ckpt)
            h1_rr, h1_sum = _eval_rr_table(bags, rows_base, panel_methods["h1-k128"], panel_rows["h1-k128"])
            # Also evaluate H1 strata (heavy, sodium, chloride) & v7 + fwd fusion!
            h1_strata = {}
            for cell_name, cond in H1_CELLS.items():
                sub = h1_rr.filter(cond)
                fam = sub["family"].to_numpy()
                st = sub["stock"].to_numpy()
                h1_strata[cell_name] = {
                    "queries": int(sub.height),
                    "methods": {
                        arm: {
                            "mrr25": float(sub[arm].to_numpy().mean()),
                            "vs_stock": paired(sub[arm].to_numpy() - st, fam, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
                        }
                        for arm in panel_methods["h1-k128"]
                    },
                }
            # v7 + 0.5 * fwd_zscore fusion on H1 + H1 v7-miss / stage2-miss rescue breakdown!
            h1_v7_fuse = {}
            phys_cols = list(fixed.PHYSICAL)
            score_df = panel_rows["h1-k128"].select(
                *[pl.col(c).cast(rows_base.schema[c], strict=True) for c in phys_cols],
                *[pl.Series(name, vals) for name, vals in panel_methods["h1-k128"].items()],
            )
            rb = rows_base.join(score_df, on=phys_cols, how="left", validate="1:1", maintain_order="left")
            fuse_arms = []
            for arm in panel_methods["h1-k128"]:
                fname = f"v7_plus_{arm}"
                rb = rb.with_columns(
                    pl.when(pl.col("ok")).then(fixed.zscore(native.V7) + 0.5 * fixed.zscore(arm)).alias(fname)
                )
                fuse_arms.append(fname)
            rr_f = expected_rr(bags, rb, [native.V7, "stage2_score", *fuse_arms])
            fam_f = rr_f["family"].to_numpy()
            v7_base = rr_f[native.V7].to_numpy()
            s2_base = rr_f["stage2_score"].to_numpy()
            st_fuse = rr_f["v7_plus_stock"].to_numpy()
            v7_miss_mask = v7_base < 1.0 - 1e-12
            s2_miss_mask = s2_base < 1.0 - 1e-12
            for arm in panel_methods["h1-k128"]:
                x = rr_f[f"v7_plus_{arm}"].to_numpy()
                h1_v7_fuse[arm] = {
                    "mrr25": float(x.mean()),
                    "vs_v7": paired(x - v7_base, fam_f, draws=5000),
                    "vs_v7_stock": paired(x - st_fuse, fam_f, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
                    "on_v7_misses_mrr25": float(x[v7_miss_mask].mean()),
                    "standalone_on_v7_misses": float(h1_rr[arm].to_numpy()[v7_miss_mask].mean()),
                    "standalone_on_s2_misses": float(h1_rr[arm].to_numpy()[s2_miss_mask].mean()),
                }
            report["panels"]["h1-k128"] = {
                "overall": h1_sum,
                "strata": h1_strata,
                "v7_fusion": h1_v7_fuse,
                "n_v7_misses": int(v7_miss_mask.sum()),
                "n_s2_misses": int(s2_miss_mask.sum()),
            }

        if "np500-k128" in panel_methods:
            arch_df = panel_rows["np500-k128"].select("panel", "bag_id", "qid", "row", "ik14").with_columns(
                pl.Series(native.LL, panel_methods["np500-k128"]["stock"]),
                pl.Series("scan_count", np.bincount(np.load(stage_by_name["np500-k128"] / "cell_index.npy"), minlength=panel_rows["np500-k128"].height).astype(np.uint32)),
            )
            bags, rows_base = native.native_panel(args.data, "np500-k128", arch_df, inputs, v7_ckpt)
            np_rr, np_sum = _eval_rr_table(bags, rows_base, panel_methods["np500-k128"], panel_rows["np500-k128"])
            # Also break out NP500 by CE=NaN vs single vs stepped and timsTOF vs QTOF.
            sp = panel_sp["np500-k128"]
            np_meta = []
            for bid, sp_list in np_rr.select("bag_id", "spectra").iter_rows():
                n_ces = [int(np.isfinite(sp.ce[s]).sum()) for s in sp_list]
                doms = sorted(set(DOMAINS[int(sp.domain_id[s])] for s in sp_list))
                ce_cat = "stepped" if any(n >= 2 for n in n_ces) else ("all_nan" if all(n == 0 for n in n_ces) else "single")
                dom_cat = doms[0] if len(doms) == 1 else "mixed"
                np_meta.append((bid, ce_cat, dom_cat))
            np_rr = np_rr.join(pl.DataFrame(np_meta, schema=["bag_id", "ce_cat", "dom_cat"], orient="row"), on="bag_id")
            np_strata = {}
            for sname, cond in (
                ("all_nan", pl.col("ce_cat") == "all_nan"),
                ("single", pl.col("ce_cat") == "single"),
                ("stepped", pl.col("ce_cat") == "stepped"),
                ("timstof", pl.col("dom_cat") == "timstof"),
                ("qtof", pl.col("dom_cat") == "qtof"),
            ):
                sub = np_rr.filter(cond)
                if sub.height == 0:
                    continue
                fam = sub["family"].to_numpy()
                st = sub["stock"].to_numpy()
                np_strata[sname] = {
                    "queries": int(sub.height),
                    "methods": {
                        arm: {
                            "mrr25": float(sub[arm].to_numpy().mean()),
                            "vs_stock": paired(sub[arm].to_numpy() - st, fam, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
                        }
                        for arm in panel_methods["np500-k128"]
                    },
                }
            report["panels"]["np500-k128"] = {"overall": np_sum, "strata": np_strata}

        if "np500-table" in panel_methods and "np500-table_perm" in panel_methods:
            report["panels"]["swapguard_k64"] = _eval_swapguard(
                args.data,
                panel_rows["np500-table"],
                panel_rows["np500-table_perm"],
                panel_methods["np500-table"],
                panel_methods["np500-table_perm"],
                inputs,
            )

        if "w1" in panel_methods:
            arch_df = panel_rows["w1"].select("panel", "bag_id", "qid", "row", "ik14").with_columns(
                pl.Series(native.LL, panel_methods["w1"]["stock"]),
                pl.Series("scan_count", np.bincount(np.load(stage_by_name["w1"] / "cell_index.npy"), minlength=panel_rows["w1"].height).astype(np.uint32)),
            )
            bags, rows_base = native.native_panel(args.data, "w1", arch_df, inputs, v7_ckpt)
            archive = load_w1_archive(args.data)
            bags = bags.join(archive.queries.select("bag_id", "guarded", "any_candidate_identity_donor"), on="bag_id", validate="1:1")
            w1_rr, _ = _eval_rr_table(bags, rows_base, panel_methods["w1"], panel_rows["w1"])
            disj = w1_rr.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
            fam_d = disj["family"].to_numpy()
            st_d = disj["stock"].to_numpy()
            disj_sum = {
                arm: {
                    "mrr25": float(disj[arm].to_numpy().mean()),
                    "vs_stock": paired(disj[arm].to_numpy() - st_d, fam_d, draws=5000) if arm != "stock" else {"delta": 0.0, "ci95": [0.0, 0.0]},
                }
                for arm in panel_methods["w1"]
            }
            w1_locked = _eval_w1_locked_and_strata(args.data, panel_rows["w1"], panel_methods["w1"], w1_rr, panel_sp["w1"])
            report["panels"]["w1"] = {"disjoint_1713_allformula": disj_sum, **w1_locked}

    report["usage"] = scope.report()
    args.out.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out / "tta_report.json", report)

    # Print compact headline table to stdout.
    print("\n=== FORWARD-TTA HEADLINE SUMMARY ===", flush=True)
    key_arms = list(next(iter(panel_methods.values())).keys())
    hdr = f"{'Method':28s} | {'H1(154)':>9s} | {'NP500(500)':>10s} | {'Perm/Rho':>14s} | {'W1-1181':>9s} | {'W1-Step':>9s} | {'EnvNP-SF':>9s} | {'EnvNP-Pr':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for arm in key_arms:
        h1_v = report["panels"].get("h1-k128", {}).get("overall", {}).get(arm, {}).get("mrr25", float("nan"))
        np_v = report["panels"].get("np500-k128", {}).get("overall", {}).get(arm, {}).get("mrr25", float("nan"))
        sg = report["panels"].get("swapguard_k64", {}).get(arm, {})
        sg_s = f"{sg.get('perm_mrr', float('nan')):.4f}/{sg.get('median_rho', float('nan')):.3f}" if sg else "n/a"
        w1_v = report["panels"].get("w1", {}).get("locked_1181_all", {}).get("methods", {}).get(arm, {}).get("mrr25", float("nan"))
        w1s_v = report["panels"].get("w1", {}).get("locked_1181_stepped", {}).get("methods", {}).get(arm, {}).get("mrr25", float("nan"))
        enp_sf = report["panels"].get("w1", {}).get("enveda_np_sf_present", {}).get("methods", {}).get(arm, {}).get("mrr25", float("nan"))
        enp_pr = report["panels"].get("w1", {}).get("clean_pairs", {}).get("w1_np_143", {}).get("methods", {}).get(arm, {}).get("win_rate", float("nan"))
        print(f"{arm:28s} | {h1_v:9.5f} | {np_v:10.5f} | {sg_s:>14s} | {w1_v:9.5f} | {w1s_v:9.5f} | {enp_sf:9.5f} | {enp_pr:9.5f}")


if __name__ == "__main__":
    main()
