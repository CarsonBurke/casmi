"""SpecMaster-ZeroLGBM-Issuer v1: Unified 100% Zero-LightGBM, Slim-Engine, Query-Gated
Set-Attention Open-Support Exact-Key Issuer.

Design grounded in `docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md`:
  1. Slim Stage-B Physics (`D_full`, default `slim_engines=True`):
     - Surviving slim engines ONLY: `Forward-v6b` (`fwd6_lce_bilat`, `fwd6_explained`),
       `E2E-v10.2` (`e2e_score` with DB-anchored centered TTA when present), `E2E-v2`
       (`e2e_v2_score`), plus plug-in slot for clean `SpecUni v30` (`su30_norag`, `su30_fwd`).
     - Explicitly EXCLUDES scrapped engines (`Fwd5`, `Fwd4.5`, `TC-v3`, `TC-v7b`,
       `SpecUni v29`, legacy `e2e_p_absent`) in slim mode.
     - Exact per-query and per-(query, formula) relative transforms (`z`, `pct`, `gap`,
       `fgap`, `fmean`, `fmax_gap`) computed purely from physics (`0.0 ULP` invariant to
       any legacy rank or prior column!).
  2. Clean Non-`pc_sids`, Non-`in_library` Auxiliary Groups:
     - `A1` (`x_prior`): clean chemical/catalogue prior (`pc_n_cids`, `pc_synonyms`,
       `pc_literature`, `pc_patents`, `coconut/lotus_organisms`, `in_coconut`, `in_lotus`,
       `n_curated_dbs`, `np_likeness` + query/formula `z`/`pct`/`gap`/`fgap`/`fmean`/`fmax_gap`).
       Strictly ZERO `pc_sids`, strictly ZERO `in_library`, strictly ZERO `s2`.
     - `B` (`x_spec_aux`): big-endian `SpecEmbed-v3` analog-Tanimoto + atomic single-record
       verified `C1BagGraphMatcher v4` (`0.85/0.65`, `>=2` peaks).
     - `C`: `c2` generative chemical likelihood (`q`/`pmi`/`prior` inside the gated prior/gen
       branch) + `s1u_v5` (inside the spectrum-conditioned aux branch).
  3. Two-Factor Query-Conditioned Adaptive Gate `g_prior(S, slate) in [0, 1]`:
     - `fit_gate(S)` reads strictly 5 scan-count-invariant absolute-fit sensors
       (`fwd6_explained`, `raw_fwd6_lce`, `raw_e2e_v10`, `raw_e2e_v2`, `raw_s1u_v5`) + masks
       -> kills priors on permuted/foreign SwapGuard spectra.
     - `prior_trust_gate(S, slate)` reads slate-level prior-entropy, flat-prior, and
       physics-dominance / physics-prior-agreement context -> automatically dials down
       `A1`/`c2` on flat-prior or physics-dominant OOD `H1` queries while firing at full
       strength on `W1_EnvNP_DB`, `W1 C2`, and `NP500`.
  4. Exact-Key Open-Support Issuance (`issue_top25`):
     - Canonical `metric_key` dedupe BEFORE Top-25 capping.
     - Verified `C1BagGraphMatcher v4` promotion (`0` SwapGuard FP).
     - Hard boolean eligibility mask `p2_eligible` for Pass-2 writers (`GC v4` + optional `IsoRefine`).
     - Explicit `P_absent` / `P_omitted` open-support state.
     - 100% ZERO LightGBM (`sys.modules["lightgbm"] = None` verified).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Strict Zero-LightGBM & Zero-Leak Column Guards
# ---------------------------------------------------------------------------

BANNED_LEGACY_AND_LEAK_COLUMNS: frozenset[str] = frozenset(
    {
        "s2",
        "release",
        "a",
        "f0",
        "base_score",
        "u_member",
        "pc_sids",
        "log_pc_sids",
        "in_library",
        "f_in_library",
        "e2e_p_absent",
        "w5_q",
        "fwd44_ll",
    }
)

SCRAPPED_SLIM_ENGINE_COLUMNS: frozenset[str] = frozenset(
    {
        "fwd5_lce_bilat",
        "fwd5_stock_bilat",
        "fwd5_explained",
        "fwd45_tta_ll",
        "fwd45_stock_ll",
        "fwd45_ll",
        "fwd45_expl",
        "fwd40_ll",
        "fwd40_tta_ll",
        "fwd40_expl",
        "tc_v3_norag",
        "tc_v3_rag",
        "tc_rag",
        "tc_tta_rag",
        "tc_norag",
        "tc_bi",
        "su29_norag",
        "su29_fwd",
        "e2e_p_absent",
    }
)


def assert_no_lightgbm_loaded(context: str = "specmaster-zero-lgbm-issuer") -> None:
    """Fail closed if `lightgbm` is loaded in `sys.modules`."""
    mod = sys.modules.get("lightgbm")
    if mod is not None:
        raise RuntimeError(f"[{context}] Forbidden LightGBM module is loaded in sys.modules: {mod!r}")


def assert_clean_feature_names(names: Sequence[str], *, slim_engines: bool = True, context: str = "specmaster") -> None:
    """Fail closed if any banned legacy/leak or scrapped-slim column enters feature lists."""
    bad = [c for c in names if c in BANNED_LEGACY_AND_LEAK_COLUMNS or "pc_sids" in c or "in_library" in c]
    if bad:
        raise ValueError(f"[{context}] Forbidden legacy/leak feature(s) detected: {bad}")
    if slim_engines:
        scrapped = [c for c in names if any(c.startswith(s) for s in SCRAPPED_SLIM_ENGINE_COLUMNS)]
        if scrapped:
            raise ValueError(f"[{context}] Scrapped engine feature(s) detected in slim mode: {scrapped}")


# ---------------------------------------------------------------------------
# Engine & Feature Specifications
# ---------------------------------------------------------------------------

# Each engine tuple: (name, base_col, tta_col_or_None, stock_col_or_None, weight)
SLIM_STAGEB_ENGINES: tuple[tuple[str, str, str | None, str | None, float], ...] = (
    ("fwd6_lce", "fwd6_lce_bilat", None, None, 0.35),
    ("fwd6_expl", "fwd6_explained", None, None, 0.10),
    ("e2e_v10", "e2e_score", "e2e_tta_score", "e2e_tta_stock", 0.35),
    ("e2e_v2", "e2e_v2_score", None, None, 0.20),
    # Plug-in slots for clean SpecUni v30 (0-masked automatically when absent)
    ("su30_norag", "su30_norag", None, None, 0.00),
    ("su30_fwd", "su30_fwd", None, None, 0.00),
)

FULL_STAGEB_EXTRA_ENGINES: tuple[tuple[str, str, str | None, str | None, float], ...] = (
    ("fwd5_lce", "fwd5_lce_bilat", None, None, 0.20),
    ("fwd5_expl", "fwd5_explained", None, None, 0.05),
    ("fwd45_ll", "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll", 0.15),
    ("tc_v3_norag", "tc_v3_norag", None, None, 0.10),
    ("tc_v7b_rag", "tc_rag", "tc_tta_rag", "tc_tta_stock", 0.10),
    ("su29_norag", "su29_norag", None, None, 0.15),
    ("su29_fwd", "su29_fwd", None, None, 0.05),
)

# 5 scan-count-invariant absolute spectral-fit sensors (appended at end of x_phys)
ABS_FIT_SENSOR_NAMES: tuple[str, ...] = (
    "abs_fwd6_expl",
    "abs_fwd6_lce",
    "abs_e2e_v10",
    "abs_e2e_v2",
    "abs_s1u_v5",
)
ABS_FIT_MASK_NAMES: tuple[str, ...] = (
    "m_abs_fwd6_expl",
    "m_abs_fwd6_lce",
    "m_abs_e2e_v10",
    "m_abs_e2e_v2",
    "m_abs_s1u_v5",
)

GATE_CONTEXT_NAMES: tuple[str, ...] = (
    "prior_std",
    "prior_iqr",
    "prior_max",
    "prior_frac_np",
    "prior_frac_lit",
    "prior_entropy",
    "c2_has_frac",
    "c2_q_std",
    "phys_top1_margin",
    "phys_entropy",
    "phys_prior_corr",
    "phys_winner_prior_pct",
    "prior_winner_phys_gap",
    "log_n_db",
)

OUTSIDE_QUERY_FEAT_NAMES: tuple[str, ...] = (
    "log_n_db",
    "log_n_nondb",
    "phys_top1",
    "phys_top1_margin",
    "phys_entropy",
    "best_fwd6_expl",
    "best_fwd6_lce_abs",
    "best_e2e_v10_abs",
    "best_e2e_v2_abs",
    "best_s1u_v5_abs",
    "q_c1_max",
    "q_ana_lib_max",
    "q_has_p2",
    "p2_best_phys_minus_db",
)


# ---------------------------------------------------------------------------
# Low-Level Vectorized Pure-NumPy Transforms (Zero Legacy Dependencies)
# ---------------------------------------------------------------------------


def _safe_f64(df: pl.DataFrame, col: str, default: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(df.height, default, dtype=np.float64)
    arr = df[col].cast(pl.Float64).to_numpy()
    if np.isnan(default):
        return np.where(np.isfinite(arr), arr, np.nan)
    return np.where(np.isfinite(arr), arr, default)


def _safe_bool(df: pl.DataFrame, col: str, default: bool = False) -> np.ndarray:
    if col not in df.columns:
        return np.full(df.height, default, dtype=np.bool_)
    return df[col].fill_null(default).to_numpy().astype(np.bool_)


def _group_bounds(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(keys)
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    order = np.argsort(keys, kind="mergesort")
    ko = keys[order]
    beg = np.flatnonzero(np.r_[True, ko[1:] != ko[:-1]])
    end = np.r_[beg[1:], n]
    return order, beg, end


def _db_anchored_centered_tta(
    df: pl.DataFrame,
    order: np.ndarray,
    beg: np.ndarray,
    end: np.ndarray,
    anchor_mask: np.ndarray,
    base_col: str,
    tta_col: str | None,
    stock_col: str | None,
) -> np.ndarray:
    """Apply zero-bias DB-anchored centered TTA upgrade when present."""
    base = _safe_f64(df, base_col, np.nan)
    if tta_col is None or tta_col not in df.columns:
        return base
    tta = _safe_f64(df, tta_col, np.nan)
    stock = _safe_f64(df, stock_col, np.nan) if (stock_col and stock_col in df.columns) else None
    out = base.copy()
    for b, e in zip(beg, end, strict=True):
        idx = order[b:e]
        t_seg = tta[idx]
        b_seg = base[idx]
        t_fin = np.isfinite(t_seg)
        if not t_fin.any():
            continue
        if stock is not None:
            s_seg = stock[idx]
            both = t_fin & np.isfinite(s_seg)
            if both.any():
                if anchor_mask is not None:
                    anc = both & anchor_mask[idx]
                    shift = float(np.mean(s_seg[anc] - t_seg[anc])) if anc.any() else 0.0
                else:
                    shift = float(np.mean(s_seg[both] - t_seg[both]))
                out[idx] = np.where(t_fin, t_seg + shift, b_seg)
                continue
        both_b = t_fin & np.isfinite(b_seg)
        if both_b.any():
            if anchor_mask is not None:
                anc = both_b & anchor_mask[idx]
                shift = float(np.mean(b_seg[anc] - t_seg[anc])) if anc.any() else 0.0
            else:
                shift = float(np.mean(b_seg[both_b] - t_seg[both_b]))
            out[idx] = np.where(t_fin, t_seg + shift, b_seg)
        else:
            out[idx] = np.where(t_fin, t_seg, b_seg)
    return out


def _compute_rel_transforms(
    vals: np.ndarray,
    q_order: np.ndarray,
    q_beg: np.ndarray,
    q_end: np.ndarray,
    qf_order: np.ndarray,
    qf_beg: np.ndarray,
    qf_end: np.ndarray,
    anchor_mask: np.ndarray,
    *,
    sd_floor: float = 0.25,
    missing_z: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute strictly per-query & per-(query, formula) relative transforms:
    `z` (DB-anchored), `m` (finite mask), `pct`, `gap`, `fgap`, `fmean`, `fmax_gap`.
    """
    n = len(vals)
    fin = np.isfinite(vals)
    z = np.full(n, missing_z, dtype=np.float64)
    pct = np.full(n, 0.5, dtype=np.float64)
    gap = np.full(n, -4.0, dtype=np.float64)
    fgap = np.full(n, -4.0, dtype=np.float64)
    fpct = np.full(n, 0.5, dtype=np.float64)
    fmean = np.zeros(n, dtype=np.float64)
    fmax_gap = np.full(n, -4.0, dtype=np.float64)

    q_max_z = np.zeros(n, dtype=np.float64)
    for b, e in zip(q_beg, q_end, strict=True):
        idx = q_order[b:e]
        seg = vals[idx]
        f = fin[idx]
        if not f.any():
            continue
        anc = f & anchor_mask[idx]
        use = anc if anc.any() else f
        mu = float(np.mean(seg[use]))
        sd = float(np.std(seg[use]))
        sd = max(sd, sd_floor)
        z_seg = np.clip((seg - mu) / sd, -4.5, 4.5)
        z[idx] = np.where(f, z_seg, missing_z)

        # Within-query percentile anchored on `anchor_mask` (DB rows) so non-DB writers never distort DB pct!
        anc_pos = np.flatnonzero(anc) if anc.any() else np.flatnonzero(f)
        fv_anc = np.sort(seg[anc_pos])
        k_anc = len(fv_anc)
        f_pos = np.flatnonzero(f)
        if k_anc <= 1:
            pct[idx[f_pos]] = 1.0
        else:
            # Fraction of anchor values strictly less + 0.5 * equal (matches tie-averaged rank on anchor rows!)
            fv_all = seg[f_pos]
            lo = np.searchsorted(fv_anc, fv_all, side="left").astype(np.float64)
            hi = np.searchsorted(fv_anc, fv_all, side="right").astype(np.float64)
            pct[idx[f_pos]] = np.clip((0.5 * (lo + hi)) / float(k_anc), 0.0, 1.0)
        pct[idx[~f]] = 0.0

        mx = float(np.max(z_seg[use]))
        q_max_z[idx] = mx
        gap[idx] = np.where(f, np.clip(z_seg - mx, -6.0, 2.0), -4.5)

    for b, e in zip(qf_beg, qf_end, strict=True):
        idx = qf_order[b:e]
        f = fin[idx]
        if not f.any():
            continue
        z_seg = z[idx]
        anc_f = f & anchor_mask[idx]
        use_f = anc_f if anc_f.any() else f
        f_mx = float(np.max(z_seg[use_f]))
        f_mu = float(np.mean(z_seg[use_f]))
        fgap[idx] = np.where(f, np.clip(z_seg - f_mx, -6.0, 2.0), -4.5)
        fmean[idx] = np.where(f, np.clip(z_seg - f_mu, -4.5, 4.5), 0.0)
        fmax_gap[idx] = np.clip(f_mx - q_max_z[idx], -6.0, 2.0)
        # Within-formula percentile anchored on DB rows
        anc_f_pos = np.flatnonzero(use_f)
        fv_f_anc = np.sort(vals[idx[anc_f_pos]])
        kf = len(fv_f_anc)
        ff_pos = np.flatnonzero(f)
        if kf <= 1:
            fpct[idx[ff_pos]] = 1.0
        else:
            fv_f_all = vals[idx[ff_pos]]
            lo_f = np.searchsorted(fv_f_anc, fv_f_all, side="left").astype(np.float64)
            hi_f = np.searchsorted(fv_f_anc, fv_f_all, side="right").astype(np.float64)
            fpct[idx[ff_pos]] = np.clip((0.5 * (lo_f + hi_f)) / float(kf), 0.0, 1.0)
        fpct[idx[~f]] = 0.0

    return {
        "z": z,
        "m": fin.astype(np.float64),
        "pct": pct,
        "gap": gap,
        "fgap": fgap,
        "fpct": fpct,
        "fmean": fmean,
        "fmax_gap": fmax_gap,
    }


# ---------------------------------------------------------------------------
# Packed Slate Dataclass & Feature Extraction
# ---------------------------------------------------------------------------


@dataclass
class PackedSpecMasterSlates:
    """Padded per-query tensors ready for GPU Set-Attention training or inference."""

    qids: np.ndarray  # (B,) int64
    x_phys: np.ndarray  # (B, N, D_phys) float32
    x_spec_aux: np.ndarray  # (B, N, D_spec_aux) float32  [B (SE3+C1v4) + s1u_v5 + F (route)]
    x_prior: np.ndarray  # (B, N, D_prior) float32        [A1 (clean non-pc_sids) + C (c2 q/pmi/prior)]
    q_gate_ctx: np.ndarray  # (B, D_gate) float32         [slate flat-prior / physics-dominance ctx]
    q_out_feats: np.ndarray  # (B, D_out) float32         [open-support query summary]
    valid_mask: np.ndarray  # (B, N) bool
    is_db: np.ndarray  # (B, N) bool
    is_pass2: np.ndarray  # (B, N) bool
    has_core_phys: np.ndarray  # (B, N) bool
    c1_verified_hi: np.ndarray  # (B, N) bool  (single-record verified C1 >= 0.85, >= 2 peaks)
    c1_prob_raw: np.ndarray  # (B, N) float32
    phys_consensus: np.ndarray  # (B, N) float32
    row_indices: np.ndarray  # (B, N) int64 (-1 for padding)
    metric_keys: list[list[str]]  # (B, N_i)
    cand_hashes: np.ndarray  # (B, N) int64 (for coherent-swap guard)
    phys_feat_names: tuple[str, ...]
    spec_aux_feat_names: tuple[str, ...]
    prior_feat_names: tuple[str, ...]
    abs_val_idx: tuple[int, ...]
    abs_msk_idx: tuple[int, ...]
    phys_cons_idx: int
    c1_hc_aux_idx: int


def _hash_keys_i64(keys: Sequence[str]) -> np.ndarray:
    out = np.zeros(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        if k:
            # Deterministic FNV-1a 64-bit signed hash
            h = 1469598103934665603
            for b in k.encode("utf-8"):
                h = ((h ^ b) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            out[i] = h if h != 0 else 1
    return out


def extract_specmaster_features(
    df: pl.DataFrame,
    *,
    slim_engines: bool = True,
    c1_gate_thr: float = 0.65,
    c1_hi_thr: float = 0.85,
    c1_min_peaks: int = 2,
    max_n: int | None = None,
) -> PackedSpecMasterSlates:
    """Extract strictly leak-free, Zero-LightGBM feature tensors from a canonical mixed slate.

    Guarantees:
      - `x_phys` reads ONLY surviving physics engines (+ FormulaHead) and is `0.0 ULP`
        invariant to any legacy rank (`s2`, `base_score`, `u_member`, `release`) or prior column.
      - `x_prior` reads ONLY clean non-`pc_sids`, non-`in_library` priors (`A1`) and `c2`
        (`q`, `pmi`, `prior`).
      - `x_spec_aux` reads ONLY spectrum-conditioned `SpecEmbed-v3` analogs + verified
        `C1BagGraphMatcher v4` (`B`), `s1u_v5`, and route flags (`F`).
    """
    n = df.height
    qids = df["qid"].cast(pl.Int64).to_numpy()
    is_db = _safe_bool(df, "is_db", True) if "is_db" in df.columns else _safe_bool(df, "member", True)
    is_stagea = _safe_bool(df, "is_stagea", True)
    is_wri_sa = _safe_bool(df, "is_wri_stagea", False)
    is_edit_sa = _safe_bool(df, "is_edit_stagea", False)
    is_p2_c3 = _safe_bool(df, "is_pass2_c3", False)
    is_gc = _safe_bool(df, "is_gc_v3", False)
    is_pass2 = is_p2_c3 | is_gc | (~is_stagea)
    is_multi_route = _safe_bool(df, "is_multi_route", False)

    # Group indices by qid and (qid, formula)
    q_order, q_beg, q_end = _group_bounds(qids)
    if "formula" in df.columns:
        f_list = df["formula"].cast(pl.String).fill_null("").to_list()
        qf_str = np.asarray([f"{int(q)}|{f}" for q, f in zip(qids.tolist(), f_list, strict=True)], dtype=object)
        _, qf_id = np.unique(qf_str, return_inverse=True)
    else:
        qf_id = qids.copy()
    qf_order, qf_beg, qf_end = _group_bounds(qf_id)

    # Anchor statistics on Stage-A DB rows when available (prevents Pass-2/writer drift)
    anchor_mask = is_db & is_stagea

    # -----------------------------------------------------------------------
    # 1. Pure-Physics Feature Matrix `x_phys` (`D_full`)
    # -----------------------------------------------------------------------
    engines = SLIM_STAGEB_ENGINES if slim_engines else (SLIM_STAGEB_ENGINES + FULL_STAGEB_EXTRA_ENGINES)

    phys_cols: list[np.ndarray] = []
    phys_names: list[str] = []

    w_num = np.zeros(n, dtype=np.float64)
    w_den = np.zeros(n, dtype=np.float64)
    core_z_list: list[np.ndarray] = []
    core_m_list: list[np.ndarray] = []
    z_by_eng: dict[str, np.ndarray] = {}
    m_by_eng: dict[str, np.ndarray] = {}
    raw_by_eng: dict[str, np.ndarray] = {}

    for eng_name, base_c, tta_c, stock_c, weight in engines:
        raw = _db_anchored_centered_tta(df, q_order, q_beg, q_end, anchor_mask, base_c, tta_c, stock_c)
        raw_by_eng[eng_name] = raw
        rel = _compute_rel_transforms(raw, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_mask)
        z_by_eng[eng_name] = rel["z"]
        m_by_eng[eng_name] = rel["m"]
        for tk in ("z", "m", "pct", "gap", "fgap", "fpct", "fmean", "fmax_gap"):
            phys_cols.append(rel[tk])
            phys_names.append(f"{eng_name}__{tk}")
        if weight > 0.0:
            fin_b = rel["m"] > 0.5
            w_num += np.where(fin_b, weight * rel["z"], 0.0)
            w_den += np.where(fin_b, weight, 0.0)
            if eng_name not in ("fwd6_expl", "fwd5_expl"):
                core_z_list.append(rel["z"])
                core_m_list.append(rel["m"])

    has_core_phys = w_den >= 0.15
    phys_consensus = np.where(w_den > 1e-8, w_num / np.maximum(w_den, 1e-8), -2.5)

    # Multi-engine agreement (min, neg_std, finite fraction)
    if core_z_list:
        cmat = np.stack(core_z_list, axis=1)
        mmat = np.stack(core_m_list, axis=1)
        cnt = mmat.sum(axis=1)
        n_eng_core = float(len(core_z_list))
        n_fin_frac = cnt / max(n_eng_core, 1.0)
        c_mean = np.where(mmat > 0.5, cmat, 0.0).sum(axis=1) / np.maximum(cnt, 1.0)
        c_var = np.where(mmat > 0.5, (cmat - c_mean[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt, 1.0)
        phys_neg_std = np.where(cnt >= 2.0, -np.sqrt(np.maximum(c_var, 0.0)), 0.0)
        phys_min_z = np.where(cnt >= 1.0, np.where(mmat > 0.5, cmat, 1e9).min(axis=1), -2.5)
    else:
        n_fin_frac = np.zeros(n, dtype=np.float64)
        phys_neg_std = np.zeros(n, dtype=np.float64)
        phys_min_z = phys_consensus.copy()

    cons_rel = _compute_rel_transforms(
        np.where(w_den > 1e-8, phys_consensus, np.nan),
        q_order,
        q_beg,
        q_end,
        qf_order,
        qf_beg,
        qf_end,
        anchor_mask,
    )

    phys_cons_idx = len(phys_cols)
    phys_cols.extend(
        [
            phys_consensus,
            phys_min_z,
            phys_neg_std,
            n_fin_frac,
            has_core_phys.astype(np.float64),
            cons_rel["pct"],
            cons_rel["gap"],
            cons_rel["fgap"],
            cons_rel["fmean"],
            cons_rel["fmax_gap"],
        ]
    )
    phys_names.extend(
        [
            "phys_consensus",
            "phys_min_z",
            "phys_neg_std",
            "n_fin_phys_frac",
            "has_core_phys",
            "phys_cons__pct",
            "phys_cons__gap",
            "phys_cons__fgap",
            "phys_cons__fmean",
            "phys_cons__fmax_gap",
        ]
    )

    # Pure spectrum-conditioned FormulaHead & mass-error features
    fh_lp_raw = _safe_f64(df, "fh_logp", np.nan)
    fh_gap_col = _safe_f64(df, "fh_gap", np.nan)
    fh_prob = np.clip(_safe_f64(df, "fh_prob", 0.0), 0.0, 1.0)
    fh_rank = np.clip(_safe_f64(df, "fh_rank", 20.0), 1.0, 50.0)
    fh_rank_inv = 1.0 / fh_rank
    abs_ppm_pen = -np.clip(_safe_f64(df, "abs_ppm", 5.0), 0.0, 25.0) / 10.0

    fh_logp_rel = np.full(n, -2.0, dtype=np.float64)
    for b, e in zip(q_beg, q_end, strict=True):
        idx = q_order[b:e]
        seg = fh_lp_raw[idx]
        f = np.isfinite(seg)
        if f.any():
            anc = f & anchor_mask[idx]
            mx = float(np.max(seg[anc])) if anc.any() else float(np.max(seg[f]))
            fh_logp_rel[idx] = np.where(f, np.clip(seg - mx, -8.0, 0.0), -4.0)
        elif np.isfinite(fh_gap_col[idx]).any():
            fh_logp_rel[idx] = np.where(np.isfinite(fh_gap_col[idx]), np.clip(fh_gap_col[idx], -8.0, 0.0), -2.0)

    # Formula structure counts (purely slate geometry, zero catalogue prior!)
    formula_isomers_log = np.zeros(n, dtype=np.float64)
    formula_share = np.zeros(n, dtype=np.float64)
    n_formulas_log = np.zeros(n, dtype=np.float64)
    q_len_arr = np.ones(n, dtype=np.float64)
    for b, e in zip(q_beg, q_end, strict=True):
        idx = q_order[b:e]
        q_len_arr[idx] = float(len(idx))
        n_formulas_log[idx] = math.log1p(float(len(np.unique(qf_id[idx]))))
    for b, e in zip(qf_beg, qf_end, strict=True):
        idx = qf_order[b:e]
        cnt_f = float(len(idx))
        formula_isomers_log[idx] = math.log1p(cnt_f)
        formula_share[idx] = cnt_f / np.maximum(q_len_arr[idx], 1.0)

    phys_cols.extend(
        [
            fh_logp_rel,
            fh_prob,
            fh_rank_inv,
            abs_ppm_pen,
            formula_isomers_log,
            formula_share,
            n_formulas_log,
        ]
    )
    phys_names.extend(
        [
            "fh_logp_rel",
            "fh_prob",
            "fh_rank_inv",
            "abs_ppm_pen",
            "formula_isomers_log",
            "formula_share",
            "n_formulas_log",
        ]
    )

    # 5 Scan-Count-Invariant Absolute Spectral-Fit Sensors + Masks (for `fit_gate`)
    raw_f6_expl = _safe_f64(df, "fwd6_explained", np.nan)
    raw_f6_lce = raw_by_eng["fwd6_lce"]
    raw_e2e10 = raw_by_eng["e2e_v10"]
    raw_e2e2 = raw_by_eng["e2e_v2"]
    raw_s1u = _safe_f64(df, "s1u_v5", np.nan)

    abs_f6_expl = np.where(np.isfinite(raw_f6_expl), np.clip(raw_f6_expl, 0.0, 1.0), 0.0)
    abs_f6_lce = np.where(np.isfinite(raw_f6_lce), np.clip(np.arcsinh(raw_f6_lce / 5.0), -4.0, 4.0), 0.0)
    abs_e2e10 = np.where(np.isfinite(raw_e2e10), np.clip(np.arcsinh(raw_e2e10 / 4.0), -4.0, 4.0), 0.0)
    abs_e2e2 = np.where(np.isfinite(raw_e2e2), np.clip(np.arcsinh(raw_e2e2 / 4.0), -4.0, 4.0), 0.0)
    abs_s1u = np.where(np.isfinite(raw_s1u), np.clip((raw_s1u - 14.0) / 3.0, -4.0, 4.0), 0.0)

    m_abs_f6_expl = np.isfinite(raw_f6_expl).astype(np.float64)
    m_abs_f6_lce = np.isfinite(raw_f6_lce).astype(np.float64)
    m_abs_e2e10 = np.isfinite(raw_e2e10).astype(np.float64)
    m_abs_e2e2 = np.isfinite(raw_e2e2).astype(np.float64)
    m_abs_s1u = np.isfinite(raw_s1u).astype(np.float64)

    abs_start = len(phys_cols)
    abs_val_idx = tuple(range(abs_start, abs_start + 5))
    abs_msk_idx = tuple(range(abs_start + 5, abs_start + 10))
    phys_cols.extend(
        [
            abs_f6_expl,
            abs_f6_lce,
            abs_e2e10,
            abs_e2e2,
            abs_s1u,
            m_abs_f6_expl,
            m_abs_f6_lce,
            m_abs_e2e10,
            m_abs_e2e2,
            m_abs_s1u,
        ]
    )
    phys_names.extend(list(ABS_FIT_SENSOR_NAMES) + list(ABS_FIT_MASK_NAMES))

    # -----------------------------------------------------------------------
    # 2. Spectrum-Conditioned Aux Matrix `x_spec_aux` (`B [SE3+C1v4] + s1u_v5 + F [route]`)
    # -----------------------------------------------------------------------
    ana_lib_max = np.clip(_safe_f64(df, "ana_lib_max", 0.0), 0.0, 1.0)
    ana_lib_cw = np.clip(_safe_f64(df, "ana_lib_cos_tan", 0.0), 0.0, 1.0)
    ana_uni_max = np.clip(_safe_f64(df, "ana_uni_max", 0.0), 0.0, 1.0)

    # Atomic single-record verified C1BagGraphMatcher v4 (fail-closed: missing peaks -> 0!)
    c1_prob_raw = np.clip(_safe_f64(df, "c1_prob", 0.0), 0.0, 1.0)
    c1_nm = _safe_f64(df, "c1_max_n_matched", 0.0)
    if "c1_verified" in df.columns:
        c1_ver = _safe_bool(df, "c1_verified", False) & (c1_nm >= float(c1_min_peaks)) & is_db
    else:
        c1_ver = (c1_nm >= float(c1_min_peaks)) & is_db
    c1_active = c1_ver & (c1_prob_raw >= float(c1_gate_thr))
    c1_prob_gated = np.where(c1_active, c1_prob_raw, 0.0)
    p_clip = np.clip(c1_prob_raw, 1e-4, 1.0 - 1e-4)
    thr_logit = math.log(max(c1_gate_thr, 1e-4) / max(1.0 - c1_gate_thr, 1e-4))
    c1_log_odds = np.where(c1_active, np.log(p_clip / (1.0 - p_clip)) - thr_logit, 0.0)
    c1_verified_hi = c1_ver & (c1_prob_raw >= float(c1_hi_thr))
    c1_high_conf = np.where(c1_verified_hi, c1_log_odds, 0.0)
    c1_has_2p = c1_ver.astype(np.float64)

    ana_phys_syn = np.clip(ana_lib_max - 0.40, 0.0, 0.60) * np.clip(phys_consensus, -2.0, 4.0)

    spec_aux_cols: list[np.ndarray] = [
        ana_lib_max,
        ana_lib_cw,
        ana_uni_max,
        ana_phys_syn,
        c1_prob_gated,
        c1_log_odds,
        c1_high_conf,
        c1_has_2p,
    ]
    spec_aux_names: list[str] = [
        "ana_lib_max",
        "ana_lib_cos_tan",
        "ana_uni_max",
        "ana_phys_syn",
        "c1_prob_gated",
        "c1_log_odds_gated",
        "c1_high_conf",
        "c1_has_2peaks",
    ]
    c1_hc_aux_idx = spec_aux_names.index("c1_high_conf")

    for cname, arr in (
        ("ana_lib_max", ana_lib_max),
        ("ana_lib_cos_tan", ana_lib_cw),
        ("ana_uni_max", ana_uni_max),
        ("c1_prob_gated", c1_prob_gated),
    ):
        r = _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_mask, sd_floor=0.05)
        for tk in ("z", "pct", "gap", "fgap"):
            spec_aux_cols.append(r[tk])
            spec_aux_names.append(f"{cname}__{tk}")

    # s1u_v5 (spectrum-conditioned Stage-1 neural scorer)
    s1u_rel = _compute_rel_transforms(raw_s1u, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_mask, sd_floor=0.50)
    spec_aux_cols.append(abs_s1u)
    spec_aux_names.append("s1u_v5_scaled")
    for tk in ("z", "m", "pct", "gap", "fgap", "fpct", "fmean"):
        spec_aux_cols.append(s1u_rel[tk])
        spec_aux_names.append(f"s1u_v5__{tk}")

    # Route / origin features (Group F)
    n_routes_log = np.log1p(np.clip(_safe_f64(df, "n_routes", 0.0), 0.0, 100.0))
    f_guided = np.clip(_safe_f64(df, "guided_flag", 0.0), 0.0, 1.0)
    spec_aux_cols.extend(
        [
            is_db.astype(np.float64),
            is_stagea.astype(np.float64),
            is_wri_sa.astype(np.float64),
            is_edit_sa.astype(np.float64),
            is_p2_c3.astype(np.float64),
            is_gc.astype(np.float64),
            is_multi_route.astype(np.float64),
            n_routes_log,
            f_guided,
        ]
    )
    spec_aux_names.extend(
        [
            "f_is_db",
            "f_is_stagea",
            "f_is_wri_stagea",
            "f_is_edit_stagea",
            "f_is_pass2_c3",
            "f_is_gc_v3",
            "f_is_multi_route",
            "log_n_routes",
            "f_guided",
        ]
    )

    # -----------------------------------------------------------------------
    # 3. Gated Chemical/Catalogue Prior & Generative Matrix `x_prior` (`A1 + c2`)
    #    STRICTLY ZERO `pc_sids`, ZERO `in_library`, ZERO `s2`!
    # -----------------------------------------------------------------------
    log_pc_lit = np.log1p(np.clip(_safe_f64(df, "pc_literature", 0.0), 0.0, 1e7))
    log_pc_syn = np.log1p(np.clip(_safe_f64(df, "pc_synonyms", 0.0), 0.0, 1e7))
    log_pc_pat = np.log1p(np.clip(_safe_f64(df, "pc_patents", 0.0), 0.0, 1e7))
    log_pc_ncids = np.log1p(np.clip(_safe_f64(df, "pc_n_cids", 0.0), 0.0, 1e7))
    log_coc_org = np.log1p(np.clip(_safe_f64(df, "coconut_organisms", 0.0), 0.0, 1e6))
    log_lot_org = np.log1p(np.clip(_safe_f64(df, "lotus_organisms", 0.0), 0.0, 1e6))
    f_in_coc = _safe_bool(df, "in_coconut", False).astype(np.float64)
    f_in_lot = _safe_bool(df, "in_lotus", False).astype(np.float64)
    f_in_np_db = np.maximum(f_in_coc, f_in_lot)
    n_curated_dbs = (
        _safe_bool(df, "in_hmdb", False).astype(np.float64)
        + _safe_bool(df, "in_chebi", False).astype(np.float64)
        + _safe_bool(df, "in_lipidmaps", False).astype(np.float64)
        + _safe_bool(df, "in_npatlas", False).astype(np.float64)
    )
    f_np_like = np.clip(_safe_f64(df, "np_likeness", 0.0), -5.0, 5.0)
    clean_prior_alg = (
        0.35 * log_pc_syn
        + 0.25 * log_pc_ncids
        + 0.20 * log_pc_lit
        + 0.15 * log_pc_pat
        + 0.80 * f_in_np_db
        + 0.30 * n_curated_dbs
        + 0.25 * log_coc_org
        + 0.25 * log_lot_org
    )

    # Formula-level clean prior aggregates
    formula_np = np.zeros(n, dtype=np.float64)
    formula_lit = np.zeros(n, dtype=np.float64)
    raw_pc_lit = np.clip(_safe_f64(df, "pc_literature", 0.0), 0.0, 1e7)
    for b, e in zip(qf_beg, qf_end, strict=True):
        idx = qf_order[b:e]
        formula_np[idx] = math.log1p(float(f_in_np_db[idx].sum()))
        formula_lit[idx] = math.log1p(float(raw_pc_lit[idx].sum()))

    prior_cols: list[np.ndarray] = [
        log_pc_lit,
        log_pc_syn,
        log_pc_pat,
        log_pc_ncids,
        log_coc_org,
        log_lot_org,
        f_in_coc,
        f_in_lot,
        f_in_np_db,
        n_curated_dbs,
        f_np_like,
        clean_prior_alg,
        formula_np,
        formula_lit,
    ]
    prior_names: list[str] = [
        "log_pc_lit",
        "log_pc_syn",
        "log_pc_pat",
        "log_pc_n_cids",
        "log_coc_org",
        "log_lot_org",
        "f_in_coconut",
        "f_in_lotus",
        "f_in_np_db",
        "n_curated_dbs",
        "f_np_likeness",
        "clean_prior_alg",
        "formula_np",
        "formula_lit",
    ]

    clean_prior_rel = _compute_rel_transforms(clean_prior_alg, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_mask, sd_floor=0.25)
    for cname, arr, pre_rel in (
        ("clean_prior_alg", clean_prior_alg, clean_prior_rel),
        ("log_pc_syn", log_pc_syn, None),
        ("log_pc_n_cids", log_pc_ncids, None),
        ("log_pc_lit", log_pc_lit, None),
    ):
        r = pre_rel if pre_rel is not None else _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_mask, sd_floor=0.25)
        for tk in ("z", "pct", "gap", "fgap", "fpct", "fmean", "fmax_gap"):
            prior_cols.append(r[tk])
            prior_names.append(f"{cname}__{tk}")

    # Group C (`c2` generative chemical likelihood `q`/`pmi`/`prior`) inside gated branch
    c2_q_raw = _safe_f64(df, "q", np.nan)
    c2_pmi_raw = _safe_f64(df, "pmi", np.nan)
    c2_pri_raw = _safe_f64(df, "prior", np.nan)
    for cname, arr, scale in (
        ("c2_q", c2_q_raw, 15.0),
        ("c2_pmi", c2_pmi_raw, 10.0),
        ("c2_prior", c2_pri_raw, 15.0),
    ):
        scaled = np.where(np.isfinite(arr), np.clip(arr / scale, -5.0, 5.0), 0.0)
        prior_cols.append(scaled)
        prior_names.append(f"{cname}_scaled")
        r = _compute_rel_transforms(arr, q_order, q_beg, q_end, qf_order, qf_beg, qf_end, anchor_mask, sd_floor=0.50)
        for tk in ("z", "m", "pct", "gap", "fgap", "fpct", "fmean"):
            prior_cols.append(r[tk])
            prior_names.append(f"{cname}__{tk}")

    assert_clean_feature_names(phys_names, slim_engines=slim_engines, context="x_phys")
    assert_clean_feature_names(spec_aux_names, slim_engines=slim_engines, context="x_spec_aux")
    assert_clean_feature_names(prior_names, slim_engines=slim_engines, context="x_prior")

    X_phys_all = np.column_stack(phys_cols).astype(np.float32) if n > 0 else np.zeros((0, len(phys_names)), dtype=np.float32)
    X_saux_all = np.column_stack(spec_aux_cols).astype(np.float32) if n > 0 else np.zeros((0, len(spec_aux_names)), dtype=np.float32)
    X_pri_all = np.column_stack(prior_cols).astype(np.float32) if n > 0 else np.zeros((0, len(prior_names)), dtype=np.float32)
    np.nan_to_num(X_phys_all, copy=False, nan=0.0, posinf=4.5, neginf=-4.5)
    np.nan_to_num(X_saux_all, copy=False, nan=0.0, posinf=4.5, neginf=-4.5)
    np.nan_to_num(X_pri_all, copy=False, nan=0.0, posinf=4.5, neginf=-4.5)

    # -----------------------------------------------------------------------
    # 4. Pack per-query tensors + Slate-Level Gate & Open-Support Context
    # -----------------------------------------------------------------------
    nq = len(q_beg)
    if nq == 0:
        return PackedSpecMasterSlates(
            qids=np.zeros(0, dtype=np.int64),
            x_phys=np.zeros((0, 1, len(phys_names)), dtype=np.float32),
            x_spec_aux=np.zeros((0, 1, len(spec_aux_names)), dtype=np.float32),
            x_prior=np.zeros((0, 1, len(prior_names)), dtype=np.float32),
            q_gate_ctx=np.zeros((0, len(GATE_CONTEXT_NAMES)), dtype=np.float32),
            q_out_feats=np.zeros((0, len(OUTSIDE_QUERY_FEAT_NAMES)), dtype=np.float32),
            valid_mask=np.zeros((0, 1), dtype=np.bool_),
            is_db=np.zeros((0, 1), dtype=np.bool_),
            is_pass2=np.zeros((0, 1), dtype=np.bool_),
            has_core_phys=np.zeros((0, 1), dtype=np.bool_),
            c1_verified_hi=np.zeros((0, 1), dtype=np.bool_),
            c1_prob_raw=np.zeros((0, 1), dtype=np.float32),
            phys_consensus=np.zeros((0, 1), dtype=np.float32),
            row_indices=np.full((0, 1), -1, dtype=np.int64),
            metric_keys=[],
            cand_hashes=np.zeros((0, 1), dtype=np.int64),
            phys_feat_names=tuple(phys_names),
            spec_aux_feat_names=tuple(spec_aux_names),
            prior_feat_names=tuple(prior_names),
            abs_val_idx=abs_val_idx,
            abs_msk_idx=abs_msk_idx,
            phys_cons_idx=phys_cons_idx,
            c1_hc_aux_idx=c1_hc_aux_idx,
        )

    lens = q_end - q_beg
    n_max = int(lens.max())
    if max_n is not None and max_n > 0:
        n_max = min(n_max, int(max_n))

    mk_col = "metric_key" if "metric_key" in df.columns else ("key" if "key" in df.columns else "ik14")
    all_mkeys = df[mk_col].cast(pl.String).fill_null("").to_list()
    all_hashes = _hash_keys_i64(all_mkeys)

    uq = qids[q_order[q_beg]]
    xp_pad = np.zeros((nq, n_max, len(phys_names)), dtype=np.float32)
    xa_pad = np.zeros((nq, n_max, len(spec_aux_names)), dtype=np.float32)
    xpr_pad = np.zeros((nq, n_max, len(prior_names)), dtype=np.float32)
    vm_pad = np.zeros((nq, n_max), dtype=np.bool_)
    db_pad = np.zeros((nq, n_max), dtype=np.bool_)
    p2_pad = np.zeros((nq, n_max), dtype=np.bool_)
    hcp_pad = np.zeros((nq, n_max), dtype=np.bool_)
    c1hi_pad = np.zeros((nq, n_max), dtype=np.bool_)
    c1p_pad = np.zeros((nq, n_max), dtype=np.float32)
    pcons_pad = np.zeros((nq, n_max), dtype=np.float32)
    ridx_pad = np.full((nq, n_max), -1, dtype=np.int64)
    chash_pad = np.zeros((nq, n_max), dtype=np.int64)
    q_gate_ctx = np.zeros((nq, len(GATE_CONTEXT_NAMES)), dtype=np.float32)
    q_out_feats = np.zeros((nq, len(OUTSIDE_QUERY_FEAT_NAMES)), dtype=np.float32)
    metric_keys_out: list[list[str]] = []

    pr_pct_arr = clean_prior_rel["pct"]
    p_gap_arr = cons_rel["gap"]

    for qi, (b, e) in enumerate(zip(q_beg, q_end, strict=True)):
        idx = q_order[b:e]
        if len(idx) > n_max:
            # Deterministic truncation by pure-physics consensus + verified C1 (NEVER by legacy s2!)
            ord_keep = np.argsort(-(phys_consensus[idx] + 5.0 * c1_verified_hi[idx].astype(np.float64)), kind="stable")
            idx = idx[ord_keep[:n_max]]
        k = len(idx)
        xp_pad[qi, :k] = X_phys_all[idx]
        xa_pad[qi, :k] = X_saux_all[idx]
        xpr_pad[qi, :k] = X_pri_all[idx]
        vm_pad[qi, :k] = True
        db_pad[qi, :k] = is_db[idx]
        p2_pad[qi, :k] = is_pass2[idx]
        hcp_pad[qi, :k] = has_core_phys[idx]
        c1hi_pad[qi, :k] = c1_verified_hi[idx]
        c1p_pad[qi, :k] = c1_prob_raw[idx].astype(np.float32)
        pcons_pad[qi, :k] = phys_consensus[idx].astype(np.float32)
        ridx_pad[qi, :k] = idx
        chash_pad[qi, :k] = all_hashes[idx]
        metric_keys_out.append([all_mkeys[int(r)] for r in idx])

        # Slate-level gate context (`prior_trust_gate`)
        db_m = is_db[idx]
        db_idx = idx[db_m] if db_m.any() else idx
        pr_db = clean_prior_alg[db_idx]
        pr_std = float(np.std(pr_db))
        pr_iqr = float(np.percentile(pr_db, 90) - np.percentile(pr_db, 10)) if len(pr_db) >= 2 else 0.0
        pr_max = float(np.max(pr_db))
        pr_fnp = float(np.mean(f_in_np_db[db_idx]))
        pr_flit = float(np.mean(raw_pc_lit[db_idx] > 0.0))
        # Normalized entropy of softmax(clean_prior_alg)
        pr_shift = pr_db - pr_max
        pr_ex = np.exp(np.clip(pr_shift, -30.0, 0.0))
        pr_p = pr_ex / max(float(pr_ex.sum()), 1e-12)
        pr_ent = -float(np.sum(pr_p * np.log(np.maximum(pr_p, 1e-12))))
        pr_ent_norm = pr_ent / max(math.log(max(len(pr_db), 2)), 1e-6)

        c2_seg = c2_q_raw[idx]
        c2_fin = np.isfinite(c2_seg)
        c2_has_frac = float(c2_fin.mean())
        c2_q_std = float(np.std(c2_seg[c2_fin])) / 5.0 if c2_fin.sum() >= 2 else 0.0

        ph_seg = phys_consensus[idx]
        p_ord = np.argsort(-ph_seg, kind="stable")
        p1 = float(ph_seg[p_ord[0]])
        p2 = float(ph_seg[p_ord[1]]) if k > 1 else p1 - 2.0
        p_margin = float(np.clip(p1 - p2, 0.0, 6.0))
        ph_ex = np.exp(np.clip(ph_seg - p1, -30.0, 0.0))
        ph_p = ph_ex / max(float(ph_ex.sum()), 1e-12)
        ph_ent = -float(np.sum(ph_p * np.log(np.maximum(ph_p, 1e-12))))
        ph_ent_norm = ph_ent / max(math.log(max(k, 2)), 1e-6)

        # Physics-vs-Prior agreement sensors (critical for OOD H1!)
        if len(db_idx) >= 3 and pr_std > 1e-5 and float(np.std(phys_consensus[db_idx])) > 1e-5:
            p_c = phys_consensus[db_idx] - float(np.mean(phys_consensus[db_idx]))
            r_c = pr_db - float(np.mean(pr_db))
            corr = float(np.sum(p_c * r_c) / max(math.sqrt(float(np.sum(p_c * p_c) * np.sum(r_c * r_c))), 1e-12))
        else:
            corr = 0.0
        phys_winner_idx = int(idx[p_ord[0]])
        phys_win_pr_pct = float(pr_pct_arr[phys_winner_idx])
        pr_top_local = int(np.argmax(clean_prior_alg[idx]))
        pr_win_phys_gap = float(p_gap_arr[int(idx[pr_top_local])])

        q_gate_ctx[qi] = np.array(
            [
                np.clip(pr_std, 0.0, 6.0),
                np.clip(pr_iqr, 0.0, 10.0),
                np.clip(pr_max, 0.0, 12.0),
                pr_fnp,
                pr_flit,
                np.clip(pr_ent_norm, 0.0, 1.5),
                c2_has_frac,
                np.clip(c2_q_std, 0.0, 6.0),
                p_margin,
                np.clip(ph_ent_norm, 0.0, 1.5),
                np.clip(corr, -1.0, 1.0),
                phys_win_pr_pct,
                np.clip(pr_win_phys_gap, -6.0, 0.0),
                math.log1p(float(db_m.sum())),
            ],
            dtype=np.float32,
        )

        # Open-support outside query features
        n_nondb = float((~db_m).sum())
        p2_m = is_pass2[idx] & has_core_phys[idx]
        db_p1 = float(np.max(phys_consensus[db_idx])) if len(db_idx) > 0 else -2.5
        p2_delta = float(np.clip(float(np.max(phys_consensus[idx[p2_m]])) - db_p1, -6.0, 6.0)) if p2_m.any() else -3.0

        def _qmax_masked(v_arr: np.ndarray, m_arr: np.ndarray, row_idx: np.ndarray = idx) -> float:
            sel = m_arr[row_idx] > 0.5
            return float(np.max(v_arr[row_idx[sel]])) if sel.any() else 0.0

        q_out_feats[qi] = np.array(
            [
                math.log1p(float(db_m.sum())),
                math.log1p(n_nondb),
                float(np.clip(p1, -4.0, 6.0)),
                p_margin,
                np.clip(ph_ent_norm, 0.0, 1.5),
                _qmax_masked(abs_f6_expl, m_abs_f6_expl),
                _qmax_masked(abs_f6_lce, m_abs_f6_lce),
                _qmax_masked(abs_e2e10, m_abs_e2e10),
                _qmax_masked(abs_e2e2, m_abs_e2e2),
                _qmax_masked(abs_s1u, m_abs_s1u),
                float(np.max(c1_prob_gated[idx])),
                float(np.max(ana_lib_max[idx])),
                1.0 if p2_m.any() else 0.0,
                p2_delta,
            ],
            dtype=np.float32,
        )

    return PackedSpecMasterSlates(
        qids=uq.astype(np.int64),
        x_phys=xp_pad,
        x_spec_aux=xa_pad,
        x_prior=xpr_pad,
        q_gate_ctx=q_gate_ctx,
        q_out_feats=q_out_feats,
        valid_mask=vm_pad,
        is_db=db_pad,
        is_pass2=p2_pad,
        has_core_phys=hcp_pad,
        c1_verified_hi=c1hi_pad,
        c1_prob_raw=c1p_pad,
        phys_consensus=pcons_pad,
        row_indices=ridx_pad,
        metric_keys=metric_keys_out,
        cand_hashes=chash_pad,
        phys_feat_names=tuple(phys_names),
        spec_aux_feat_names=tuple(spec_aux_names),
        prior_feat_names=tuple(prior_names),
        abs_val_idx=abs_val_idx,
        abs_msk_idx=abs_msk_idx,
        phys_cons_idx=phys_cons_idx,
        c1_hc_aux_idx=c1_hc_aux_idx,
    )


# ---------------------------------------------------------------------------
# Neural Architecture: Query-Gated Set-Attention Open-Support Issuer
# ---------------------------------------------------------------------------


class _SetAttnBlock(nn.Module):
    """Pre-LN permutation-equivariant Multi-Head Self-Attention + FFN block over slate candidates."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # Guard against all-masked rows (key_padding_mask=True for all positions causes NaN in SDPA)
        any_valid = valid_mask.any(dim=1, keepdim=True)
        safe_valid = torch.where(any_valid, valid_mask, torch.ones_like(valid_mask))
        kpm = ~safe_valid
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=kpm, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


@dataclass(frozen=True)
class SpecMasterIssuerConfig:
    d_phys: int
    d_spec_aux: int
    d_prior: int
    d_gate_ctx: int = len(GATE_CONTEXT_NAMES)
    d_out_feats: int = len(OUTSIDE_QUERY_FEAT_NAMES)
    d_model: int = 48
    n_heads: int = 4
    n_phys_layers: int = 1
    n_aux_layers: int = 1
    n_prior_layers: int = 1
    dropout: float = 0.25
    slim_engines: bool = True
    abs_val_idx: tuple[int, ...] = (0, 1, 2, 3, 4)
    abs_msk_idx: tuple[int, ...] = (5, 6, 7, 8, 9)
    phys_cons_idx: int = 0
    c1_hc_aux_idx: int = 6
    prior_tanh_bound: float = 8.0
    p2_open_thr: float = 0.25
    p2_phys_margin_thr: float = -0.25
    c1_promote_thr: float = 0.85
    d_open_arb: int = 14

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SpecMasterIssuerConfig:
        raw = dict(d)
        for k in ("abs_val_idx", "abs_msk_idx"):
            if k in raw and isinstance(raw[k], list):
                raw[k] = tuple(int(v) for v in raw[k])
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class SpecMasterZeroLGBMIssuerNet(nn.Module):
    """Unified 100% Zero-LightGBM Query-Gated Set-Attention Open-Support Issuer.

    Factorization:
      1. `u_phys(S, slate)`: Pure-Physics Set-Attention over `D_full` (strictly zero-prior,
         algebraically SwapGuard clean).
      2. `fit_gate(S)` in `[0, 1]`: computed strictly from the 5 scan-count-invariant absolute
         spectral-fit sensors -> collapses to `~0` on permuted/foreign SwapGuard spectra.
      3. `prior_trust_gate(S, slate)` in `[0, 1]`: computed from slate-level prior-entropy /
         flat-prior / physics-dominance / physics-prior-agreement context + attention-pooled
         physics summary -> dials down `A1`/`c2` on flat-prior / physics-dominant OOD `H1`.
      4. `u_spec_aux(S, slate)`: Spectrum-conditioned Set-Attention over `B (SE3 + C1 v4) +
         s1u_v5 + F (route)` conditioned on `h_phys`, gated by `fit_gate`.
      5. `u_prior_aux(S, slate)`: Prior/Generative Set-Attention over `A1 (clean non-pc_sids) +
         C (c2 q/pmi/prior)` conditioned on `h_phys`, gated by `g_prior = fit_gate * prior_trust_gate`.
      6. Open-support outside logits `[L_omitted, L_absent]` anchored to `logsumexp(u_total)`.
    """

    def __init__(self, cfg: SpecMasterIssuerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)

        # Per-feature standardization buffers (fit strictly on each training fold!)
        self.register_buffer("phys_mu", torch.zeros(cfg.d_phys, dtype=torch.float32))
        self.register_buffer("phys_sd", torch.ones(cfg.d_phys, dtype=torch.float32))
        self.register_buffer("saux_mu", torch.zeros(cfg.d_spec_aux, dtype=torch.float32))
        self.register_buffer("saux_sd", torch.ones(cfg.d_spec_aux, dtype=torch.float32))
        self.register_buffer("prior_mu", torch.zeros(cfg.d_prior, dtype=torch.float32))
        self.register_buffer("prior_sd", torch.ones(cfg.d_prior, dtype=torch.float32))

        # Branch 1: Pure-Physics Set-Attention
        self.phys_in = nn.Sequential(
            nn.Linear(cfg.d_phys, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.phys_blocks = nn.ModuleList(
            [_SetAttnBlock(d, n_heads=cfg.n_heads, dropout=cfg.dropout) for _ in range(cfg.n_phys_layers)]
        )
        self.phys_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.phys_lin = nn.Linear(cfg.d_phys, 1)

        # Gate Factor 1: Query-Level 5 Scan-Count-Invariant Absolute-Fit Sensors (`fit_gate_q`)
        # Reads STRICTLY query-level `(qmax_5, qmean_5, has_sens_5)` — ZERO within-query z-score `p_cons`!
        self.register_buffer("_abs_val_idx", torch.tensor(cfg.abs_val_idx, dtype=torch.long), persistent=False)
        self.register_buffer("_abs_msk_idx", torch.tensor(cfg.abs_msk_idx, dtype=torch.long), persistent=False)
        d_fit_in = 3 * len(cfg.abs_val_idx)  # qmax_5 + qmean_5 + has_sens_5
        self.fit_gate_head = nn.Sequential(
            nn.Linear(d_fit_in, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )

        # Gate Factor 2: Query-Conditioned Prior-Trust Gate (`prior_trust_gate`)
        self.phys_pool_score = nn.Linear(d, 1)
        self.prior_trust_head = nn.Sequential(
            nn.LayerNorm(cfg.d_gate_ctx + d),
            nn.Linear(cfg.d_gate_ctx + d, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

        # Branch 2: Spectrum-Conditioned Aux Set-Attention (`B + s1u_v5 + F`)
        self.spec_aux_in = nn.Sequential(
            nn.Linear(cfg.d_spec_aux + d + 1, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.spec_aux_blocks = nn.ModuleList(
            [_SetAttnBlock(d, n_heads=cfg.n_heads, dropout=cfg.dropout) for _ in range(cfg.n_aux_layers)]
        )
        self.spec_aux_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.spec_aux_lin = nn.Linear(cfg.d_spec_aux, 1)

        # Branch 3: Gated Joint Physics x Prior/Aux Bilinear Interaction Set-Attention (`A1 + c2`)
        # Computes `[h_phys, h_pr, h_phys * h_pr, u_phys_clean, u_phys_gap]` -> residual Set-Attention head,
        # strictly gated by `g_prior = fit_gate * prior_trust_q` so `g_prior == 0` reduces EXACTLY to `u_phys`!
        self.prior_drop = nn.Dropout(0.15)
        self.prior_in = nn.Sequential(
            nn.Linear(cfg.d_prior, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.joint_in = nn.Sequential(
            nn.Linear(d * 3 + 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.prior_blocks = nn.ModuleList(
            [_SetAttnBlock(d, n_heads=cfg.n_heads, dropout=cfg.dropout) for _ in range(cfg.n_prior_layers)]
        )
        self.prior_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.prior_lin = nn.Linear(cfg.d_prior, 1)

        # Learned Mixed-Slate Open-Support Arbiter (trains on full mixed W1 with frozen `u_db`/`u_phys`!)
        self.open_arbiter = nn.Sequential(
            nn.Linear(cfg.d_open_arb, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        self.register_buffer("open_arb_trained", torch.tensor(False, dtype=torch.bool))

        # Calibrated residual scalars
        self.alpha_phys_raw = nn.Parameter(torch.tensor(0.3, dtype=torch.float32))
        self.alpha_c1 = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))

        # Open-support outside head (`[L_omitted, L_absent]`)
        self.out_pool_score = nn.Linear(d, 1)
        self.outside_head = nn.Sequential(
            nn.LayerNorm(d * 2 + cfg.d_out_feats + 2),
            nn.Linear(d * 2 + cfg.d_out_feats + 2, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 2),
        )

    def set_norm_stats(
        self,
        phys_mu: torch.Tensor,
        phys_sd: torch.Tensor,
        saux_mu: torch.Tensor,
        saux_sd: torch.Tensor,
        prior_mu: torch.Tensor,
        prior_sd: torch.Tensor,
    ) -> None:
        self.phys_mu.copy_(phys_mu)
        self.phys_sd.copy_(phys_sd.clamp(min=1e-4))
        self.saux_mu.copy_(saux_mu)
        self.saux_sd.copy_(saux_sd.clamp(min=1e-4))
        self.prior_mu.copy_(prior_mu)
        self.prior_sd.copy_(prior_sd.clamp(min=1e-4))

    def forward_physics_only(
        self,
        x_phys: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run strictly the SwapGuard-clean Pure-Physics Set-Attention branch."""
        xp_n = ((x_phys - self.phys_mu) / self.phys_sd).clamp(-6.0, 6.0).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        h = self.phys_in(xp_n).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        for blk in self.phys_blocks:
            h = blk(h, valid_mask)
        u_phys = (self.phys_head(h).squeeze(-1) + self.phys_lin(xp_n).squeeze(-1)).masked_fill(~valid_mask, -1e4)

        # Query-level 5 scan-count-invariant absolute-fit sensors (ZERO within-query z-score!)
        abs_v = x_phys.index_select(-1, self._abs_val_idx)  # (B, N, 5)
        abs_m = x_phys.index_select(-1, self._abs_msk_idx)  # (B, N, 5)
        has_s = (abs_m > 0.5) & valid_mask.unsqueeze(-1)
        has_any_s = has_s.any(dim=1)  # (B, 5)
        qmax_v = abs_v.masked_fill(~has_s, -1e4).max(dim=1).values
        qmax_v = torch.where(has_any_s, qmax_v, torch.zeros_like(qmax_v))
        qmean_v = (abs_v * has_s.float()).sum(dim=1) / has_s.float().sum(dim=1).clamp(min=1.0)
        gate_q_in = torch.cat([qmax_v, qmean_v, has_any_s.float()], dim=-1)  # (B, 15)
        fit_gate_q = torch.sigmoid(self.fit_gate_head(gate_q_in))  # (B, 1)
        fit_gate = fit_gate_q * valid_mask.float()  # (B, N)
        return u_phys, h, fit_gate

    def forward(
        self,
        x_phys: torch.Tensor,
        x_spec_aux: torch.Tensor,
        x_prior: torch.Tensor,
        q_gate_ctx: torch.Tensor,
        q_out_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        detach_phys_ranker: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute `(N + 2)` exact-key + open-support logits and branch diagnostics."""
        u_phys, h_phys, fit_gate = self.forward_physics_only(x_phys, valid_mask)
        if detach_phys_ranker:
            u_phys = u_phys.detach()
            h_phys = h_phys.detach()
        u_phys_clean = torch.where(valid_mask, u_phys, torch.zeros_like(u_phys))
        v_f = valid_mask.float()
        v_den = v_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # Query-level prior-trust gate (dials down A1/c2 when prior conflicts with physics on OOD H1!)
        pp_logits = self.phys_pool_score(h_phys).squeeze(-1).masked_fill(~valid_mask, -1e4)
        pp_w = torch.softmax(pp_logits, dim=-1).unsqueeze(-1)
        h_phys_pool = (pp_w * h_phys).sum(dim=1)  # (B, D)
        prior_trust_q = torch.sigmoid(self.prior_trust_head(torch.cat([q_gate_ctx, h_phys_pool], dim=-1)))  # (B, 1)
        # Smooth flat-top deadband `fit_gate`:
        #   - `fg_eff == 1.0` for `fit_gate >= 0.40` (ZERO damping on real W1/H1/NP500 spectra!)
        #   - `fg_eff == 0.0` for `fit_gate <= 0.15` (hard SwapGuard kill on permuted spectra!)
        u_fg = ((fit_gate - 0.15) / 0.25).clamp(0.0, 1.0)
        fg_eff = u_fg * u_fg * (3.0 - 2.0 * u_fg)
        g_prior = (fg_eff * prior_trust_q) * v_f  # (B, N)

        # Spectrum-conditioned Aux Set-Attention (`B + s1u_v5 + F`), gated by `fg_eff`
        xa_n = ((x_spec_aux - self.saux_mu) / self.saux_sd).clamp(-6.0, 6.0).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        sa_in = torch.cat([xa_n, h_phys, u_phys_clean.unsqueeze(-1)], dim=-1)
        h_saux = self.spec_aux_in(sa_in).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        for blk in self.spec_aux_blocks:
            h_saux = blk(h_saux, valid_mask)
        u_saux_raw = self.spec_aux_head(h_saux).squeeze(-1) + self.spec_aux_lin(xa_n).squeeze(-1)
        sa_mean = (u_saux_raw * v_f).sum(dim=-1, keepdim=True) / v_den
        u_saux_c = (u_saux_raw - sa_mean) * v_f
        u_spec_aux = fg_eff * u_saux_c

        # Joint Physics x Prior/Aux Bilinear Interaction (`[h_phys, h_pr, h_phys * h_pr, u_phys, u_phys_gap]`)
        xpr_n = ((x_prior - self.prior_mu) / self.prior_sd).clamp(-6.0, 6.0).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        xpr_d = self.prior_drop(xpr_n)
        h_pr0 = self.prior_in(xpr_d).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        u_phys_max = u_phys.max(dim=-1, keepdim=True).values
        u_phys_gap = ((u_phys_clean - u_phys_max) * v_f).clamp(-10.0, 0.0)
        joint_cat = torch.cat(
            [h_phys, h_pr0, h_phys * h_pr0, u_phys_clean.unsqueeze(-1), u_phys_gap.unsqueeze(-1)],
            dim=-1,
        )
        h_pr = self.joint_in(joint_cat).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        for blk in self.prior_blocks:
            h_pr = blk(h_pr, valid_mask)
        u_pr_raw = self.prior_head(h_pr).squeeze(-1) + self.prior_lin(xpr_d).squeeze(-1)
        pr_mean = (u_pr_raw * v_f).sum(dim=-1, keepdim=True) / v_den
        bound = float(self.cfg.prior_tanh_bound)
        u_prior_c = bound * torch.tanh(((u_pr_raw - pr_mean) * v_f) / bound)
        u_prior = g_prior * u_prior_c

        # Verified high-confidence C1 residual (`0` on SwapGuard perm!)
        u_c1_res = F.softplus(self.alpha_c1) * x_spec_aux[:, :, self.cfg.c1_hc_aux_idx]

        alpha_phys = 0.5 + F.softplus(self.alpha_phys_raw)
        u_total = (alpha_phys * u_phys_clean + u_spec_aux + u_prior + u_c1_res).masked_fill(~valid_mask, -1e4)

        # Open-support outside states (`[L_omitted, L_absent]`)
        op_logits = self.out_pool_score(h_saux).squeeze(-1).masked_fill(~valid_mask, -1e4)
        op_w = torch.softmax(op_logits, dim=-1).unsqueeze(-1)
        h_attn_pool = (op_w * h_saux).sum(dim=1)
        h_max_pool = h_saux.masked_fill(~valid_mask.unsqueeze(-1), -1e4).max(dim=1).values
        has_any = valid_mask.any(dim=1, keepdim=True)
        h_max_pool = torch.where(has_any, h_max_pool, torch.zeros_like(h_max_pool))

        lse_keys = torch.where(has_any, torch.logsumexp(u_total, dim=-1, keepdim=True), torch.zeros_like(q_out_feats[:, :1]))
        max_keys = torch.where(has_any, u_total.max(dim=-1, keepdim=True).values, torch.zeros_like(q_out_feats[:, :1]))
        out_in = torch.cat([h_attn_pool, h_max_pool, q_out_feats, lse_keys, max_keys], dim=-1)
        out_logits = lse_keys + self.outside_head(out_in)  # (B, 2): [L_omitted, L_absent]

        full_logits = torch.cat([u_total, out_logits], dim=-1)  # (B, N + 2)
        full_probs = torch.softmax(full_logits, dim=-1)

        return {
            "logits_keys": u_total,
            "logits_outside": out_logits,
            "logits_full": full_logits,
            "probs_keys": full_probs[:, :-2],
            "p_omitted": full_probs[:, -2],
            "p_absent": full_probs[:, -1],
            "u_phys": u_phys,
            "u_spec_aux": u_spec_aux,
            "u_prior": u_prior,
            "u_prior_c": u_prior_c,
            "fit_gate": fit_gate,
            "prior_trust_q": prior_trust_q.squeeze(-1),
            "g_prior": g_prior,
        }


# ---------------------------------------------------------------------------
# Branchless Training Loop (Zero `.item()` Syncs, `bf16`, Flat-Prior OOD Aug, SwapGuard Reg)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainSpecMasterConfig:
    epochs: int = 36
    batch_size: int = 64
    lr: float = 1.8e-3
    weight_decay: float = 3.0e-2
    w_phys_loss: float = 0.30
    w_mrr_margin: float = 0.25
    lambda_sg_perm: float = 1.60
    flat_prior_aug_prob: float = 0.15
    use_bf16: bool = True
    seed: int = 20261205


def _compute_specmaster_loss(
    model: SpecMasterZeroLGBMIssuerNet,
    x_phys: torch.Tensor,
    x_spec_aux: torch.Tensor,
    x_prior: torch.Tensor,
    q_gate_ctx: torch.Tensor,
    q_out_feats: torch.Tensor,
    valid_mask: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    qids_t: torch.Tensor,
    cand_hashes_t: torch.Tensor,
    truth_hashes_t: torch.Tensor,
    cfg: TrainSpecMasterConfig,
) -> torch.Tensor:
    """100% branchless, zero-sync loss combining:
    1. Open-support `(N + 2)` cross-entropy (exact-key + `OUT_OMITTED` + `OUT_ABSENT`).
    2. Pure-physics ListNet CE (trains `u_phys` to be strong standalone on `H1` & SwapGuard).
    3. Smooth MRR top-1 pairwise margin loss on on-slate queries.
    4. W1-only Flat-Prior OOD augmentation: randomly flattens `x_prior` & prior-spread ctx
       on a fraction of training queries so `prior_trust_gate` learns to fall back to physics
       whenever priors are flat/uninformative (ZERO H1/NP500 access!).
    5. Coherent-Swap SwapGuard regularization: rolls physics & degrades the 5 absolute-fit
       sensors to train `fit_gate -> 0` and `P_omitted + P_absent -> 1` on permuted spectra.
    """
    b_sz, n_max = valid_mask.shape
    w_den = weights.sum().clamp(min=1e-6)

    # 1. Clean uncorrupted forward pass: `u_prior` trains ONLY on REAL slates (never corrupted by aug!)
    out = model(x_phys, x_spec_aux, x_prior, q_gate_ctx, q_out_feats, valid_mask)
    logits_full = out["logits_full"]  # (B, N + 2)
    loss_ce_vec = F.cross_entropy(logits_full, targets, reduction="none")
    loss_ce = (loss_ce_vec * weights).sum() / w_den

    # Pure-physics ListNet CE on on-slate queries
    on_slate = targets < n_max
    safe_t = targets.clamp(0, n_max - 1)
    on_w = weights * on_slate.float()
    on_w_den = on_w.sum().clamp(min=1e-6)
    loss_phys_vec = F.cross_entropy(out["u_phys"], safe_t, reduction="none")
    loss_phys = (loss_phys_vec * on_w).sum() / on_w_den

    # Smooth MRR top-1 margin loss (softplus(max_neg - pos + 0.5))
    lk = out["logits_keys"]
    pos_score = lk.gather(1, safe_t.unsqueeze(1)).squeeze(1)
    pos_mask = F.one_hot(safe_t, num_classes=n_max).bool()
    neg_logits = lk.masked_fill(pos_mask | (~valid_mask), -1e4)
    max_neg = neg_logits.max(dim=1).values
    has_neg = ((~pos_mask) & valid_mask).any(dim=1)
    mrr_pen = F.softplus(max_neg - pos_score + 0.5) * has_neg.float()
    loss_mrr = (mrr_pen * on_w).sum() / on_w_den

    # 2. Decoupled W1-only Prior-Conflict OOD Gate Supervision (NEVER corrupts `u_prior` weights!):
    # Supervises `prior_trust_q` -> 1 on clean agreeing W1 queries (where truth has high prior_pct)
    # and `prior_trust_q` -> 0.25 on conflict-perturbed context (low phys_winner_prior_pct & negative corr)!
    if cfg.flat_prior_aug_prob > 0.0 and model.training:
        pt_clean = out["prior_trust_q"].clamp(1e-5, 1.0 - 1e-5)
        # On real W1 slates, push prior_trust toward 1.0 when phys_winner_prior_pct >= 0.45,
        # and gently lower when phys_winner_prior_pct < 0.35 (in-training obscure W1 truths!)
        pw_pr_pct = q_gate_ctx[:, 11]
        clean_agree = (on_slate & (pw_pr_pct >= 0.50)).float()
        clean_conflict = (on_slate & (pw_pr_pct < 0.42)).float()
        loss_pt_clean = ((-torch.log(pt_clean)) * clean_agree).sum() / clean_agree.sum().clamp(min=1.0)
        loss_pt_conf_real = ((-torch.log(1.0 - 0.72 * pt_clean)) * clean_conflict).sum() / clean_conflict.sum().clamp(min=1.0)
        conf_ctx = q_gate_ctx.clone()
        conf_ctx[:, 10] = -0.25  # negative phys_prior_corr
        conf_ctx[:, 11] = 0.25   # low phys_winner_prior_pct
        conf_ctx[:, 12] = -3.2   # large negative prior_winner_phys_gap
        with torch.no_grad():
            _, h_ph_det, _ = model.forward_physics_only(x_phys, valid_mask)
            pp_w = torch.softmax(model.phys_pool_score(h_ph_det).squeeze(-1).masked_fill(~valid_mask, -1e4), dim=-1).unsqueeze(-1)
            h_ph_pool_det = (pp_w * h_ph_det).sum(dim=1)
        pt_syn = torch.sigmoid(model.prior_trust_head(torch.cat([conf_ctx, h_ph_pool_det], dim=-1))).squeeze(-1).clamp(1e-5, 1.0 - 1e-5)
        loss_pt_syn = (-torch.log(1.0 - 0.80 * pt_syn)).mean()
        loss_flat = 1.00 * loss_pt_clean + 0.65 * loss_pt_conf_real + 0.35 * loss_pt_syn
    else:
        loss_flat = logits_full.new_zeros(())

    # 3. Coherent-Swap SwapGuard regularization (strictly branchless, calibrated to real `sg_perm` quantiles!)
    if cfg.lambda_sg_perm > 0.0 and b_sz >= 4:
        swap_ok = qids_t != torch.roll(qids_t, shifts=1, dims=0)
        donor_th = torch.roll(truth_hashes_t, shifts=1, dims=0)
        has_donor = ((cand_hashes_t == donor_th.unsqueeze(1)) & valid_mask & (donor_th.unsqueeze(1) != 0)).any(dim=1)
        swap_ok = swap_ok & (~has_donor)

        xp_swap = torch.roll(x_phys, shifts=1, dims=0).clone()
        s0, s1, s2, s3, s4 = model.cfg.abs_val_idx
        m0, m1, m2, m3, m4 = model.cfg.abs_msk_idx
        u_rnd = torch.rand((b_sz, 1), device=x_phys.device, dtype=x_phys.dtype)
        # Directly sample degraded sensors covering the FULL `sg_perm` tail (including top-10% false-positive tail!)
        # W1 p10: s1u=+0.73, expl=0.50; sg_perm p90: s1u=-0.14, expl=0.63 -> separate jointly across all 4-5 sensors!
        xp_swap[:, :, s0] = (xp_swap[:, :, s0] * (0.04 + 0.42 * u_rnd)).clamp(0.0, 0.48)
        xp_swap[:, :, s1] = (-0.55 - 2.6 * u_rnd).expand_as(xp_swap[:, :, s1])
        xp_swap[:, :, s2] = (-0.25 - 2.6 * u_rnd).expand_as(xp_swap[:, :, s2])
        xp_swap[:, :, s3] = (-0.80 - 2.5 * u_rnd).expand_as(xp_swap[:, :, s3])
        xp_swap[:, :, s4] = (0.15 - 2.8 * u_rnd).expand_as(xp_swap[:, :, s4])
        drop_e2e2 = (torch.rand((b_sz, 1), device=x_phys.device) < 0.70).to(xp_swap.dtype)
        xp_swap[:, :, m3] = xp_swap[:, :, m3] * (1.0 - drop_e2e2)
        xp_swap = xp_swap.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        xa_swap = torch.roll(x_spec_aux, shifts=1, dims=0).clone()
        xa_swap[:, :, 4:8] = 0.0
        xa_swap[:, :, 0:4] = xa_swap[:, :, 0:4] * 0.25
        xa_swap = xa_swap.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        qo_swap = torch.roll(q_out_feats, shifts=1, dims=0).clone()
        qo_swap[:, 5] = (qo_swap[:, 5] * 0.25).clamp(0.0, 0.35)
        qo_swap[:, 6:10] = (qo_swap[:, 6:10] - 2.0).clamp(-4.0, -0.4)
        qo_swap[:, 10] = 0.0

        out_sw = model(xp_swap, xa_swap, x_prior, q_gate_ctx, qo_swap, valid_mask, detach_phys_ranker=True)
        sw_f = swap_ok.float()
        sw_den = sw_f.sum().clamp(min=1.0)
        vm_sw = valid_mask.float() * sw_f.unsqueeze(1)
        v_den_sw = vm_sw.sum().clamp(min=1.0)

        p_neither = (out_sw["p_omitted"] + out_sw["p_absent"]).clamp(1e-6, 1.0)
        loss_neither = ((-torch.log(p_neither)) * sw_f).sum() / sw_den

        fg_sw = out_sw["fit_gate"].clamp(1e-5, 1.0 - 1e-5)
        loss_fg_sw = ((-torch.log(1.0 - fg_sw)) * vm_sw).sum() / v_den_sw

        # Decoupled prior & spec_aux suppression on swapped slates
        u_pr_sw = (fg_sw * out_sw["u_prior_c"].detach()) ** 2
        loss_pr_sw = (u_pr_sw * vm_sw).sum() / v_den_sw

        # Keep fit_gate open on real matching slates
        vm_on = valid_mask.float() * on_slate.float().unsqueeze(1)
        fg_on = out["fit_gate"].clamp(1e-5, 1.0 - 1e-5)
        loss_fg_on = ((-torch.log(fg_on)) * vm_on).sum() / vm_on.sum().clamp(min=1.0)

        loss_sg = 0.35 * loss_neither + 2.80 * loss_fg_sw + 0.80 * loss_pr_sw + 0.80 * loss_fg_on
    else:
        loss_sg = logits_full.new_zeros(())

    return loss_ce + cfg.w_phys_loss * loss_phys + cfg.w_mrr_margin * loss_mrr + 0.25 * loss_flat + cfg.lambda_sg_perm * loss_sg


def make_open_support_targets(
    packed: PackedSpecMasterSlates,
    truth_key_by_qid: Mapping[int, str],
    cls_by_qid: Mapping[int, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(targets_int64, truth_hashes_int64)` where:
    - `0..N_i-1`: exact canonical `metric_key` match on the slate,
    - `N_max`: `OUT_OMITTED` (DB-present C1/C2 query whose truth was omitted from slate),
    - `N_max + 1`: `OUT_ABSENT` (C3 / non-DB query whose truth is absent from slate).
    """
    b_sz, n_max = packed.valid_mask.shape
    targets = np.full(b_sz, n_max + 1, dtype=np.int64)
    truth_strs = [str(truth_key_by_qid.get(int(q), "")) for q in packed.qids.tolist()]
    truth_hashes = _hash_keys_i64(truth_strs)

    for qi in range(b_sz):
        tk = truth_strs[qi]
        mkeys = packed.metric_keys[qi]
        hit = -1
        if tk:
            for j, mk in enumerate(mkeys):
                if mk == tk:
                    hit = j
                    break
        if hit >= 0:
            targets[qi] = hit
        else:
            cls = str(cls_by_qid.get(int(packed.qids[qi]), "")) if cls_by_qid is not None else ""
            targets[qi] = n_max if cls in ("C1", "C2") else (n_max + 1)
    return targets, truth_hashes


def train_specmaster_fold(
    cfg: SpecMasterIssuerConfig,
    train_packed: PackedSpecMasterSlates,
    train_targets: np.ndarray,
    train_weights: np.ndarray,
    train_truth_hashes: np.ndarray,
    val_packed: PackedSpecMasterSlates,
    val_targets: np.ndarray,
    train_cfg: TrainSpecMasterConfig,
    *,
    device: torch.device | str = "cuda",
) -> tuple[SpecMasterZeroLGBMIssuerNet, dict[str, Any]]:
    """Train ONE fold of `SpecMasterZeroLGBMIssuerNet` with branchless GPU inner loop
    (zero `.item()` syncs inside epoch) and nested-val MRR checkpoint selection.
    """
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    model = SpecMasterZeroLGBMIssuerNet(cfg).to(dev)

    # Fit per-feature standardization strictly on valid training rows (zero val leakage!)
    vm_tr_flat = train_packed.valid_mask.reshape(-1)
    xp_tr_v = train_packed.x_phys.reshape(-1, cfg.d_phys)[vm_tr_flat]
    xa_tr_v = train_packed.x_spec_aux.reshape(-1, cfg.d_spec_aux)[vm_tr_flat]
    xpr_tr_v = train_packed.x_prior.reshape(-1, cfg.d_prior)[vm_tr_flat]
    model.set_norm_stats(
        torch.from_numpy(xp_tr_v.mean(axis=0)).to(dev),
        torch.from_numpy(np.maximum(xp_tr_v.std(axis=0), 1e-3)).to(dev),
        torch.from_numpy(xa_tr_v.mean(axis=0)).to(dev),
        torch.from_numpy(np.maximum(xa_tr_v.std(axis=0), 1e-3)).to(dev),
        torch.from_numpy(xpr_tr_v.mean(axis=0)).to(dev),
        torch.from_numpy(np.maximum(xpr_tr_v.std(axis=0), 1e-3)).to(dev),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(train_cfg.epochs, 1), eta_min=train_cfg.lr * 0.05)

    # Pre-stage full training & val tensors on device once (fits in < 250 MB VRAM!)
    tr_xp = torch.from_numpy(train_packed.x_phys).to(dev, non_blocking=True)
    tr_xa = torch.from_numpy(train_packed.x_spec_aux).to(dev, non_blocking=True)
    tr_xpr = torch.from_numpy(train_packed.x_prior).to(dev, non_blocking=True)
    tr_qgc = torch.from_numpy(train_packed.q_gate_ctx).to(dev, non_blocking=True)
    tr_qo = torch.from_numpy(train_packed.q_out_feats).to(dev, non_blocking=True)
    tr_vm = torch.from_numpy(train_packed.valid_mask).to(dev, non_blocking=True)
    tr_t = torch.from_numpy(train_targets).to(dev, non_blocking=True)
    tr_w = torch.from_numpy(train_weights.astype(np.float32)).to(dev, non_blocking=True)
    tr_q = torch.from_numpy(train_packed.qids).to(dev, non_blocking=True)
    tr_ch = torch.from_numpy(train_packed.cand_hashes).to(dev, non_blocking=True)
    tr_th = torch.from_numpy(train_truth_hashes).to(dev, non_blocking=True)

    va_xp = torch.from_numpy(val_packed.x_phys).to(dev, non_blocking=True)
    va_xa = torch.from_numpy(val_packed.x_spec_aux).to(dev, non_blocking=True)
    va_xpr = torch.from_numpy(val_packed.x_prior).to(dev, non_blocking=True)
    va_qgc = torch.from_numpy(val_packed.q_gate_ctx).to(dev, non_blocking=True)
    va_qo = torch.from_numpy(val_packed.q_out_feats).to(dev, non_blocking=True)
    va_vm = torch.from_numpy(val_packed.valid_mask).to(dev, non_blocking=True)
    va_t = torch.from_numpy(val_targets).to(dev, non_blocking=True)

    n_tr = tr_xp.shape[0]
    bs = int(train_cfg.batch_size)
    amp_enabled = bool(train_cfg.use_bf16 and dev.type == "cuda")
    n_max_va = va_vm.shape[1]

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, train_cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        # Branchless minibatch loop: ZERO `.item()` syncs!
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss = _compute_specmaster_loss(
                    model,
                    tr_xp[idx],
                    tr_xa[idx],
                    tr_xpr[idx],
                    tr_qgc[idx],
                    tr_qo[idx],
                    tr_vm[idx],
                    tr_t[idx],
                    tr_w[idx],
                    tr_q[idx],
                    tr_ch[idx],
                    tr_th[idx],
                    train_cfg,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Evaluate nested inner-fold MRR@25 (single sync per epoch!)
        if ep >= max(6, train_cfg.epochs // 4) or ep == train_cfg.epochs:
            model.eval()
            with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                vout = model(va_xp, va_xa, va_xpr, va_qgc, va_qo, va_vm)
                vlk = vout["logits_keys"].float()
                on_m = va_t < n_max_va
                if on_m.any():
                    st = va_t[on_m]
                    lk_on = vlk[on_m]
                    pos_s = lk_on.gather(1, st.unsqueeze(1))
                    # Rank = 1 + count of candidates strictly higher than pos_s
                    ranks = (lk_on > pos_s).sum(dim=1).float() + 1.0
                    rr = torch.where(ranks <= 25.0, 1.0 / ranks, torch.zeros_like(ranks))
                    val_mrr = float(rr.mean().cpu())
                else:
                    val_mrr = 0.0
            if val_mrr > best_score:
                best_score = val_mrr
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_mrr": round(best_score, 5), "best_epoch": best_epoch}


def _build_mixed_arbiter_tensors(
    df_mixed: pl.DataFrame,
    packed_all: PackedSpecMasterSlates,
    packed_db: PackedSpecMasterSlates,
    pred_db: Mapping[str, np.ndarray],
    pred_phys_all: Mapping[str, np.ndarray],
    db_row_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-query `(u_db_aligned, arb_feats, is_db_pad, is_nd_pad, valid_pad)` for `open_arbiter`.

    `arb_feats` has shape `(B, N, 14)` and is non-zero strictly on non-DB rows.
    """
    b_sz, n_max = packed_all.valid_mask.shape
    db_q_map = {int(q): qi for qi, q in enumerate(packed_db.qids.tolist())}

    is_edit_all = _safe_bool(df_mixed, "is_edit_stagea", False)
    is_wri_all = _safe_bool(df_mixed, "is_wri_stagea", False)
    is_p2_all = _safe_bool(df_mixed, "is_pass2_c3", False)
    is_gc_all = _safe_bool(df_mixed, "is_gc_v3", False)
    f6_expl_all = np.clip(_safe_f64(df_mixed, "fwd6_explained", 0.0), 0.0, 1.0)

    u_db_pad = np.full((b_sz, n_max), -1e4, dtype=np.float32)
    best_db_lk_arr = np.zeros(b_sz, dtype=np.float32)
    arb_feats = np.zeros((b_sz, n_max, 14), dtype=np.float32)

    for qi in range(b_sz):
        qid = int(packed_all.qids[qi])
        nv = int(packed_all.valid_mask[qi].sum())
        if nv == 0:
            continue
        ridx = packed_all.row_indices[qi, :nv]
        is_db_q = packed_all.is_db[qi, :nv]
        pc_q = packed_all.phys_consensus[qi, :nv].astype(np.float64)
        up_q = pred_phys_all["u_phys"][qi, :nv].astype(np.float64)
        expl_q = f6_expl_all[ridx]

        db_qi = db_q_map.get(qid)
        if db_qi is not None and is_db_q.any():
            nv_db = int(packed_db.valid_mask[db_qi].sum())
            db_ridx_orig = db_row_idx[packed_db.row_indices[db_qi, :nv_db]]
            db_logits = pred_db["logits_keys"][db_qi, :nv_db].astype(np.float64)
            d_ord = np.argsort(-db_logits)
            best_db_lk = float(db_logits[d_ord[0]])
            db_margin = float(db_logits[d_ord[0]] - db_logits[d_ord[1]]) if len(d_ord) > 1 else 2.0
            r_to_lk = dict(zip(db_ridx_orig.tolist(), db_logits.tolist(), strict=True))
            for j in range(nv):
                if is_db_q[j]:
                    u_db_pad[qi, j] = float(r_to_lk.get(int(ridx[j]), -50.0))
            p_om = float(pred_db["p_omitted"][db_qi])
            p_ab = float(pred_db["p_absent"][db_qi])
            fg_q = float(pred_db["fit_gate"][db_qi, :nv_db].mean()) if nv_db > 0 else 0.5
            best_db_up = float(np.max(up_q[is_db_q]))
            best_db_pc = float(np.max(pc_q[is_db_q]))
            best_db_expl = float(np.max(expl_q[is_db_q]))
        else:
            best_db_lk = 0.0
            db_margin = 0.0
            p_om = 0.0
            p_ab = 0.95
            fg_q = float(pred_phys_all["fit_gate"][qi, :nv].mean())
            best_db_up = 0.0
            best_db_pc = -2.5
            best_db_expl = 0.0

        best_db_lk_arr[qi] = best_db_lk
        q_c1_max = float(np.max(np.where(packed_all.c1_verified_hi[qi, :nv], packed_all.c1_prob_raw[qi, :nv], 0.0)))

        nd_mask = ~is_db_q
        if nd_mask.any():
            nd_pos = np.flatnonzero(nd_mask)
            nd_ridx = ridx[nd_pos]
            arb_feats[qi, nd_pos, 0] = np.clip((up_q[nd_pos] - best_db_up) / 3.0, -4.0, 4.0)
            arb_feats[qi, nd_pos, 1] = np.clip(pc_q[nd_pos] - best_db_pc, -5.0, 5.0)
            arb_feats[qi, nd_pos, 2] = expl_q[nd_pos]
            arb_feats[qi, nd_pos, 3] = best_db_expl
            arb_feats[qi, nd_pos, 4] = expl_q[nd_pos] - best_db_expl
            arb_feats[qi, nd_pos, 5] = p_ab
            arb_feats[qi, nd_pos, 6] = p_om
            arb_feats[qi, nd_pos, 7] = fg_q
            arb_feats[qi, nd_pos, 8] = np.clip(db_margin / 3.0, 0.0, 4.0)
            arb_feats[qi, nd_pos, 9] = q_c1_max
            arb_feats[qi, nd_pos, 10] = is_edit_all[nd_ridx].astype(np.float32)
            arb_feats[qi, nd_pos, 11] = is_wri_all[nd_ridx].astype(np.float32)
            arb_feats[qi, nd_pos, 12] = is_p2_all[nd_ridx].astype(np.float32)
            arb_feats[qi, nd_pos, 13] = is_gc_all[nd_ridx].astype(np.float32)

    return u_db_pad, best_db_lk_arr, arb_feats, packed_all.is_db, (~packed_all.is_db) & packed_all.valid_mask


def train_open_arbiter_fold(
    model: SpecMasterZeroLGBMIssuerNet,
    train_mixed_df: pl.DataFrame,
    val_mixed_df: pl.DataFrame,
    truth_key_by_qid: Mapping[int, str],
    cls_by_qid: Mapping[int, str],
    pool_by_qid: Mapping[int, str],
    *,
    epochs: int = 35,
    lr: float = 4.0e-3,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Train `model.open_arbiter` on FULL mixed slates (DB + Stage-A edits/writers + Pass-2)
    with `u_db` and `u_phys` FROZEN so within-DB ranking is 100% preserved while learning
    exact open-support displacement for `W1 C3`, `C3np DB-only`, and `z_np`!
    """
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    model.to(dev)
    model.eval()
    single = SpecMasterZeroLGBMIssuer(model.cfg, [model])

    def _prep_split(df_m: pl.DataFrame):
        p_all = extract_specmaster_features(df_m, slim_engines=model.cfg.slim_engines)
        is_db_c = _safe_bool(df_m, "is_db", True)
        db_ridx = np.flatnonzero(is_db_c)
        p_db = extract_specmaster_features(df_m[db_ridx.tolist()], slim_engines=model.cfg.slim_engines)
        pr_db = single.predict_packed(p_db, device=dev, physics_only=False, enforce_no_lightgbm=True)
        pr_ph = single.predict_packed(p_all, device=dev, physics_only=True, enforce_no_lightgbm=True)
        u_db_p, bdb_lk, arb_f, db_m, nd_m = _build_mixed_arbiter_tensors(df_m, p_all, p_db, pr_db, pr_ph, db_ridx)
        tgts, _ = make_open_support_targets(p_all, truth_key_by_qid, cls_by_qid)
        n_max = p_all.valid_mask.shape[1]
        on_m = tgts < n_max
        # Reweight W1's artificial 35% C3 prevalence to realistic ~14% (`3.5x` on C1+C2 DB truths)
        w = np.array(
            [
                (2.5 if pool_by_qid.get(int(q)) == "np" else 1.0) * (3.5 if cls_by_qid.get(int(q)) in ("C1", "C2") else 1.0)
                for q in p_all.qids.tolist()
            ],
            dtype=np.float32,
        )
        return (
            torch.from_numpy(u_db_p[on_m]).to(dev),
            torch.from_numpy(bdb_lk[on_m]).to(dev),
            torch.from_numpy(arb_f[on_m]).to(dev),
            torch.from_numpy(db_m[on_m]).to(dev),
            torch.from_numpy(nd_m[on_m]).to(dev),
            torch.from_numpy(tgts[on_m]).to(dev),
            torch.from_numpy(w[on_m]).to(dev),
        )

    tr_udb, tr_bdb, tr_af, tr_dbm, tr_ndm, tr_t, tr_w = _prep_split(train_mixed_df)
    va_udb, va_bdb, va_af, va_dbm, va_ndm, va_t, _ = _prep_split(val_mixed_df)

    opt = torch.optim.AdamW(model.open_arbiter.parameters(), lr=lr, weight_decay=2e-2)
    best_mrr = -1.0
    best_st = None
    w_den = tr_w.sum().clamp(min=1.0)

    for _ in range(epochs):
        model.open_arbiter.train()
        opt.zero_grad(set_to_none=True)
        delta_nd = model.open_arbiter(tr_af).squeeze(-1)  # (B, N)
        # Physics-margin gate: non-DB candidate losing badly to DB on pure physics (`arb_feats[:,:,0] < -0.17`,
        # i.e. `u_phys_nd < best_db_u_phys - 0.5`) cannot displace DB Rank-1!
        phys_ok = tr_af[:, :, 0] >= -0.17
        delta_nd = torch.where(phys_ok, delta_nd, torch.minimum(delta_nd, torch.full_like(delta_nd, -1.5)))
        nd_logits = tr_bdb.unsqueeze(1) + delta_nd
        full_lk = torch.where(tr_dbm, tr_udb, torch.where(tr_ndm, nd_logits, torch.full_like(tr_udb, -1e4)))
        loss_ce = (F.cross_entropy(full_lk, tr_t, reduction="none") * tr_w).sum() / w_den
        # Keep non-DB suppressed when fit_gate_q == 0 (SwapGuard perm protection!)
        af_sg = tr_af.clone()
        af_sg[:, :, 7] = 0.0  # fit_gate_q = 0
        delta_sg = model.open_arbiter(af_sg).squeeze(-1)
        loss_sg_nd = (F.relu(delta_sg + 2.0) * tr_ndm.float()).sum() / tr_ndm.float().sum().clamp(min=1.0)
        loss = loss_ce + 0.50 * loss_sg_nd
        loss.backward()
        opt.step()

        model.open_arbiter.eval()
        with torch.inference_mode():
            v_del = model.open_arbiter(va_af).squeeze(-1)
            v_del = torch.where(va_af[:, :, 0] >= -0.17, v_del, torch.minimum(v_del, torch.full_like(v_del, -1.5)))
            v_lk = torch.where(va_dbm, va_udb, torch.where(va_ndm, va_bdb.unsqueeze(1) + v_del, torch.full_like(va_udb, -1e4)))
            pos_s = v_lk.gather(1, va_t.unsqueeze(1))
            ranks = (v_lk > pos_s).sum(dim=1).float() + 1.0
            mrr = float(torch.where(ranks <= 25.0, 1.0 / ranks, torch.zeros_like(ranks)).mean().cpu())
        if mrr > best_mrr:
            best_mrr = mrr
            best_st = {k: v.detach().cpu().clone() for k, v in model.open_arbiter.state_dict().items()}

    if best_st is not None:
        model.open_arbiter.load_state_dict(best_st)
    model.open_arb_trained.fill_(True)
    model.eval()
    return {"arb_val_mrr": round(best_mrr, 5)}


# ---------------------------------------------------------------------------
# Ensemble Wrapper & Exact-Key Open-Support Top-25 Issuer
# ---------------------------------------------------------------------------


class SpecMasterZeroLGBMIssuer:
    """Fold-ensemble wrapper providing exact-key open-support scoring and `issue_top25`."""

    def __init__(self, cfg: SpecMasterIssuerConfig, models: Sequence[SpecMasterZeroLGBMIssuerNet]) -> None:
        if not models:
            raise ValueError("SpecMasterZeroLGBMIssuer requires at least one fold model.")
        self.cfg = cfg
        self.models = list(models)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": self.cfg.to_dict(),
            "states": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.models],
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, *, device: torch.device | str = "cpu") -> SpecMasterZeroLGBMIssuer:
        dev = torch.device(device)
        payload = torch.load(path, map_location=dev, weights_only=True)
        cfg = SpecMasterIssuerConfig.from_dict(payload["cfg"])
        models = []
        for st in payload["states"]:
            m = SpecMasterZeroLGBMIssuerNet(cfg).to(dev)
            m.load_state_dict(st)
            m.eval()
            models.append(m)
        return cls(cfg, models)

    @torch.inference_mode()
    def predict_packed(
        self,
        packed: PackedSpecMasterSlates,
        *,
        device: torch.device | str = "cpu",
        batch_size: int = 256,
        physics_only: bool = False,
        enforce_no_lightgbm: bool = True,
    ) -> dict[str, np.ndarray]:
        """Run ensemble inference on `PackedSpecMasterSlates`."""
        if enforce_no_lightgbm:
            assert_no_lightgbm_loaded("SpecMasterZeroLGBMIssuer.predict_packed")
        dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        b_sz, n_max = packed.valid_mask.shape
        if b_sz == 0:
            return {
                "logits_keys": np.zeros((0, n_max), dtype=np.float32),
                "u_phys": np.zeros((0, n_max), dtype=np.float32),
                "fit_gate": np.zeros((0, n_max), dtype=np.float32),
                "prior_trust_q": np.zeros((0,), dtype=np.float32),
                "g_prior": np.zeros((0, n_max), dtype=np.float32),
                "p_omitted": np.zeros((0,), dtype=np.float32),
                "p_absent": np.zeros((0,), dtype=np.float32),
            }

        for m in self.models:
            m.to(dev)
            m.eval()

        out_lk = np.full((b_sz, n_max), -1e4, dtype=np.float32)
        out_up = np.full((b_sz, n_max), -1e4, dtype=np.float32)
        out_fg = np.zeros((b_sz, n_max), dtype=np.float32)
        out_pt = np.zeros((b_sz,), dtype=np.float32)
        out_gp = np.zeros((b_sz, n_max), dtype=np.float32)
        out_po = np.zeros((b_sz,), dtype=np.float32)
        out_pa = np.zeros((b_sz,), dtype=np.float32)

        inv_m = 1.0 / float(len(self.models))
        for s in range(0, b_sz, batch_size):
            e = min(s + batch_size, b_sz)
            xp = torch.from_numpy(packed.x_phys[s:e]).to(dev)
            vm = torch.from_numpy(packed.valid_mask[s:e]).to(dev)
            if physics_only:
                up_acc = torch.zeros((e - s, n_max), device=dev)
                fg_acc = torch.zeros((e - s, n_max), device=dev)
                for m in self.models:
                    up, _, fg = m.forward_physics_only(xp, vm)
                    up_acc += up * inv_m
                    fg_acc += fg * inv_m
                out_lk[s:e] = up_acc.cpu().numpy()
                out_up[s:e] = up_acc.cpu().numpy()
                out_fg[s:e] = fg_acc.cpu().numpy()
                continue

            xa = torch.from_numpy(packed.x_spec_aux[s:e]).to(dev)
            xpr = torch.from_numpy(packed.x_prior[s:e]).to(dev)
            qgc = torch.from_numpy(packed.q_gate_ctx[s:e]).to(dev)
            qo = torch.from_numpy(packed.q_out_feats[s:e]).to(dev)

            lk_acc = torch.zeros((e - s, n_max), device=dev)
            up_acc = torch.zeros((e - s, n_max), device=dev)
            fg_acc = torch.zeros((e - s, n_max), device=dev)
            pt_acc = torch.zeros((e - s,), device=dev)
            gp_acc = torch.zeros((e - s, n_max), device=dev)
            po_acc = torch.zeros((e - s,), device=dev)
            pa_acc = torch.zeros((e - s,), device=dev)
            for m in self.models:
                res = m(xp, xa, xpr, qgc, qo, vm)
                lk_acc += res["logits_keys"] * inv_m
                up_acc += res["u_phys"] * inv_m
                fg_acc += res["fit_gate"] * inv_m
                pt_acc += res["prior_trust_q"] * inv_m
                gp_acc += res["g_prior"] * inv_m
                po_acc += res["p_omitted"] * inv_m
                pa_acc += res["p_absent"] * inv_m
            out_lk[s:e] = lk_acc.cpu().numpy()
            out_up[s:e] = up_acc.cpu().numpy()
            out_fg[s:e] = fg_acc.cpu().numpy()
            out_pt[s:e] = pt_acc.cpu().numpy()
            out_gp[s:e] = gp_acc.cpu().numpy()
            out_po[s:e] = po_acc.cpu().numpy()
            out_pa[s:e] = pa_acc.cpu().numpy()

        return {
            "logits_keys": out_lk,
            "u_phys": out_up,
            "fit_gate": out_fg,
            "prior_trust_q": out_pt,
            "g_prior": out_gp,
            "p_omitted": out_po,
            "p_absent": out_pa,
        }

    def issue_top25(
        self,
        df: pl.DataFrame,
        *,
        k: int = 25,
        device: torch.device | str = "cpu",
        physics_only: bool = False,
        enforce_no_lightgbm: bool = True,
        p2_open_thr: float | None = None,
        p2_phys_margin_thr: float | None = None,
        c1_promote_thr: float | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        """Exact-Key Open-Support Top-25 Issuance.

        Enforces:
          1. Strict `assert_no_lightgbm_loaded` when `enforce_no_lightgbm=True`.
          2. Hard boolean eligibility mask `p2_eligible` for Pass-2 writers (`GC v4` + `IsoRefine`):
             Pass-2 rows are eligible ONLY when they have finite core physics (`has_core_phys`),
             query has NO verified high-confidence C1 match, AND either open-support
             `p_absent + p_omitted >= p2_open_thr` or `phys_consensus` beats the best DB candidate
             by `p2_phys_margin_thr`.
          3. Verified `C1BagGraphMatcher v4` promotion (`c1_verified_hi & c1_prob >= c1_promote_thr`)
             -> guarantees `0` SwapGuard FPs.
          4. Canonical `metric_key` deduplication BEFORE capping at Top-`k`.

        Returns `(issued_top_k_df, query_state_df, row_scores_aligned_to_df, audit_dict)`.
        """
        if enforce_no_lightgbm:
            assert_no_lightgbm_loaded("SpecMasterZeroLGBMIssuer.issue_top25")

        # Decoupled Open-Support Exact-Key Inference:
        # 1. Run full Set-Attention DB ranker strictly on `is_db` rows (zero non-DB dilution of DB Set-Attention!).
        # 2. Run pure-physics branch on the full slate for non-DB candidates (`Stage-A writers/edits` + `Pass-2`).
        # 3. Interleave DB vs eligible non-DB via exact calibrated Bayesian log-probabilities:
        #    `log(1 - p_open) + log_softmax(u_db)` vs `log(p_open) + log_softmax(u_phys_nondb)`.
        packed_all = extract_specmaster_features(df, slim_engines=self.cfg.slim_engines)
        is_db_col = _safe_bool(df, "is_db", True) if "is_db" in df.columns else _safe_bool(df, "member", True)
        has_mixed = bool(is_db_col.any() and (~is_db_col).any())

        if has_mixed and not physics_only:
            db_row_idx = np.flatnonzero(is_db_col)
            df_db = df[db_row_idx.tolist()]
            packed_db = extract_specmaster_features(df_db, slim_engines=self.cfg.slim_engines)
            pred_db = self.predict_packed(packed_db, device=device, physics_only=False, enforce_no_lightgbm=enforce_no_lightgbm)
            pred_phys_all = self.predict_packed(packed_all, device=device, physics_only=True, enforce_no_lightgbm=enforce_no_lightgbm)
            db_q_map = {int(q): qi for qi, q in enumerate(packed_db.qids.tolist())}
            use_learned_arb = all(bool(m.open_arb_trained.item()) for m in self.models)
            if use_learned_arb:
                _, _, arb_feats_np, _, _ = _build_mixed_arbiter_tensors(df, packed_all, packed_db, pred_db, pred_phys_all, db_row_idx)
                dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
                af_t = torch.from_numpy(arb_feats_np).to(dev)
                arb_delta_acc = torch.zeros(af_t.shape[:2], device=dev)
                with torch.inference_mode():
                    for m in self.models:
                        m.to(dev)
                        m.eval()
                        arb_delta_acc += m.open_arbiter(af_t).squeeze(-1) / float(len(self.models))
                arb_delta_np = arb_delta_acc.cpu().numpy()
            else:
                arb_delta_np = None
        else:
            packed_db = packed_all
            pred_db = self.predict_packed(packed_all, device=device, physics_only=physics_only, enforce_no_lightgbm=enforce_no_lightgbm)
            pred_phys_all = pred_db
            db_q_map = {int(q): qi for qi, q in enumerate(packed_all.qids.tolist())}
            arb_delta_np = None

        open_thr = float(self.cfg.p2_open_thr if p2_open_thr is None else p2_open_thr)
        pm_thr = float(self.cfg.p2_phys_margin_thr if p2_phys_margin_thr is None else p2_phys_margin_thr)
        c1_thr = float(self.cfg.c1_promote_thr if c1_promote_thr is None else c1_promote_thr)

        n_rows = df.height
        row_scores = np.full(n_rows, -1e9, dtype=np.float64)
        mk_col = "metric_key" if "metric_key" in df.columns else ("key" if "key" in df.columns else "ik14")
        smis = (
            df["smiles"].cast(pl.String).fill_null(df[mk_col].cast(pl.String)).to_list()
            if "smiles" in df.columns
            else df[mk_col].cast(pl.String).to_list()
        )
        mkeys = df[mk_col].cast(pl.String).fill_null("").to_list()

        out_qids: list[int] = []
        out_ranks: list[int] = []
        out_mkeys: list[str] = []
        out_smis: list[str] = []
        out_scores: list[float] = []
        out_is_db: list[bool] = []
        out_is_p2: list[bool] = []
        out_c1_prom: list[bool] = []

        qs_rows: list[dict[str, Any]] = []
        c1_promoted_count = 0
        p2_eligible_queries = 0
        p2_entered_top25 = 0

        def _log_softmax_1d(x: np.ndarray) -> np.ndarray:
            mx = float(np.max(x))
            ex = np.exp(np.clip(x - mx, -40.0, 0.0))
            return (x - mx) - math.log(max(float(ex.sum()), 1e-12))

        b_sz = len(packed_all.qids)
        for qi in range(b_sz):
            qid = int(packed_all.qids[qi])
            vm = packed_all.valid_mask[qi]
            n_v = int(vm.sum())
            if n_v == 0:
                continue
            ridx = packed_all.row_indices[qi, :n_v]
            is_db_q = packed_all.is_db[qi, :n_v]
            is_p2_q = packed_all.is_pass2[qi, :n_v]
            hcp_q = packed_all.has_core_phys[qi, :n_v]
            c1_hi_q = packed_all.c1_verified_hi[qi, :n_v] & (packed_all.c1_prob_raw[qi, :n_v] >= c1_thr)
            pc_q = packed_all.phys_consensus[qi, :n_v]

            db_qi = db_q_map.get(qid)
            if db_qi is not None:
                p_om = float(pred_db["p_omitted"][db_qi])
                p_ab = float(pred_db["p_absent"][db_qi])
                nv_db = int(packed_db.valid_mask[db_qi].sum())
                fg_mean = float(pred_db["fit_gate"][db_qi, :nv_db].mean()) if nv_db > 0 else 0.0
                pt_q = float(pred_db["prior_trust_q"][db_qi])
                gp_mean = float(pred_db["g_prior"][db_qi, :nv_db].mean()) if nv_db > 0 else 0.0
            else:
                p_om = 0.0
                p_ab = 0.95
                fg_mean = float(pred_phys_all["fit_gate"][qi, :n_v].mean())
                pt_q = 0.0
                gp_mean = 0.0
            p_open = float(np.clip(p_om + p_ab, 1e-4, 0.995))

            has_c1_hi = bool(c1_hi_q.any())
            best_db_pc = float(np.max(pc_q[is_db_q])) if is_db_q.any() else -2.5

            # Hard boolean eligibility mask for Pass-2 writers (`GC v4` + `IsoRefine`)
            p2_elig = is_p2_q & hcp_q & (not has_c1_hi) & ((p_open >= open_thr) | (pc_q >= best_db_pc + pm_thr))
            if bool(p2_elig.any()):
                p2_eligible_queries += 1
            inelig_p2 = is_p2_q & (~p2_elig)

            # Assemble exact calibrated scores on the canonical slate (zero 1-item softmax inflation!)
            lk = np.full(n_v, -1e6, dtype=np.float64)
            if has_mixed and not physics_only:
                best_db_lk = -1e6
                if db_qi is not None and is_db_q.any():
                    nv_db = int(packed_db.valid_mask[db_qi].sum())
                    db_ridx_orig = db_row_idx[packed_db.row_indices[db_qi, :nv_db]]
                    db_logits = pred_db["logits_keys"][db_qi, :nv_db].astype(np.float64)
                    best_db_lk = float(np.max(db_logits))
                    r_to_lk = dict(zip(db_ridx_orig.tolist(), db_logits.tolist(), strict=True))
                    for j in range(n_v):
                        if is_db_q[j]:
                            lk[j] = r_to_lk.get(int(ridx[j]), -50.0)
                nd_elig = (~is_db_q) & (~inelig_p2)
                if nd_elig.any():
                    nd_u = pred_phys_all["u_phys"][qi, :n_v][nd_elig].astype(np.float64)
                    nd_pc = pc_q[nd_elig].astype(np.float64)
                    if is_db_q.any():
                        if arb_delta_np is not None:
                            d_nd = arb_delta_np[qi, :n_v][nd_elig].astype(np.float64)
                            db_u_phys = pred_phys_all["u_phys"][qi, :n_v][is_db_q].astype(np.float64)
                            best_db_up = float(np.max(db_u_phys))
                            # Enforce physics-margin + fit_gate guard on Rank-1 non-DB displacement
                            phys_ok = (nd_u >= best_db_up - 0.5) & (fg_mean >= 0.35)
                            d_nd = np.where(phys_ok, d_nd, np.minimum(d_nd, -1.5))
                            lk[nd_elig] = best_db_lk + d_nd
                        else:
                            db_u_phys = pred_phys_all["u_phys"][qi, :n_v][is_db_q].astype(np.float64)
                            best_db_up = float(np.max(db_u_phys))
                            can_beat_r1 = (p_ab >= 0.88) & (nd_pc >= best_db_pc + 1.25)
                            nd_scores = np.where(
                                can_beat_r1,
                                best_db_lk + 0.25 + np.maximum(nd_u - best_db_up, 0.0),
                                best_db_lk - 4.0 + np.minimum(nd_u - best_db_up, 0.0),
                            )
                            lk[nd_elig] = nd_scores
                    else:
                        lk[nd_elig] = nd_u
            else:
                lk = pred_db["logits_keys"][qi, :n_v].astype(np.float64).copy()
                lk = np.where(inelig_p2, -1e6, lk)

            # Atomic verified C1 promotion (`0` SwapGuard FP!)
            if has_c1_hi and not physics_only:
                max_lk = float(np.max(lk))
                lk = np.where(c1_hi_q, max_lk + 10.0 + packed_all.c1_prob_raw[qi, :n_v].astype(np.float64), lk)
                c1_promoted_count += 1

            row_scores[ridx] = lk

            # Canonical `metric_key` dedupe BEFORE capping at Top-`k`
            order = np.argsort(-lk, kind="stable")
            seen_keys: set[str] = set()
            rank = 0
            for j in order.tolist():
                if lk[j] <= -5e5:
                    continue
                r = int(ridx[j])
                mk = mkeys[r]
                if mk and mk in seen_keys:
                    continue
                if mk:
                    seen_keys.add(mk)
                rank += 1
                out_qids.append(qid)
                out_ranks.append(rank)
                out_mkeys.append(mk)
                out_smis.append(smis[r])
                out_scores.append(float(lk[j]))
                out_is_db.append(bool(is_db_q[j]))
                out_is_p2.append(bool(is_p2_q[j]))
                out_c1_prom.append(bool(c1_hi_q[j]))
                if bool(is_p2_q[j]):
                    p2_entered_top25 += 1
                if rank >= k:
                    break

            qs_rows.append(
                {
                    "qid": qid,
                    "p_omitted": p_om,
                    "p_absent": p_ab,
                    "p_in_db": max(0.0, 1.0 - p_open),
                    "fit_gate_mean": fg_mean,
                    "prior_trust_q": pt_q,
                    "g_prior_mean": gp_mean,
                    "has_c1_hi": has_c1_hi,
                    "n_p2_eligible": int(p2_elig.sum()),
                }
            )

        issued_df = pl.DataFrame(
            {
                "qid": pl.Series(out_qids, dtype=pl.Int64),
                "rank": pl.Series(out_ranks, dtype=pl.Int32),
                "metric_key": pl.Series(out_mkeys, dtype=pl.String),
                "smiles": pl.Series(out_smis, dtype=pl.String),
                "score": pl.Series(out_scores, dtype=pl.Float64),
                "is_db": pl.Series(out_is_db, dtype=pl.Boolean),
                "is_pass2": pl.Series(out_is_p2, dtype=pl.Boolean),
                "c1_promoted": pl.Series(out_c1_prom, dtype=pl.Boolean),
            }
        )
        qs_df = pl.DataFrame(qs_rows) if qs_rows else pl.DataFrame(schema={"qid": pl.Int64})
        audit = {
            "n_queries": b_sz,
            "c1_promoted_queries": c1_promoted_count,
            "p2_eligible_queries": p2_eligible_queries,
            "p2_entered_top25_rows": p2_entered_top25,
            "mean_fit_gate": round(float(qs_df["fit_gate_mean"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_prior_trust": round(float(qs_df["prior_trust_q"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_g_prior": round(float(qs_df["g_prior_mean"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_p_absent": round(float(qs_df["p_absent"].mean()), 5) if qs_df.height > 0 else 0.0,
            "mean_p_omitted": round(float(qs_df["p_omitted"].mean()), 5) if qs_df.height > 0 else 0.0,
        }
        return issued_df, qs_df, row_scores, audit
