"""Bilateral Slate-Union Peak Grid Packer for ``E-v33-full`` (``BilateralPairformerV33``).

Constructs the symmetric bilateral peak axis ``P = P_obs(<=max_obs) ∪ P_pred_absent(<=max_absent)``
(default ``64 + 64 = 128``, configurable e.g. ``128 + 64 = 192``) and aligned reference-template
tensors ``(M<=8, P_tmpl)`` from a bag's unmerged scans, candidates' Forward-v10 per-peak predictions
and 6-ch posterior attributions, and query-retrieved clean-library reference templates.

Core physical & epistemic invariants:
1. **Unmerged multi-scan / multi-CE representation with per-scan quota**: ``P_obs`` allocates a
   fair water-filling quota across non-empty scans so one dense/noisy scan never crowds out
   other CEs. Every peak carries its scan's ``(ce_norm, has_ce, adduct_id, instrument_id)``.
2. **Exact physical definition of absent**:
   - Acquisition window: ``scan_low_mz <= bin_mz < precursor_mz - 1.0`` where default
     ``scan_low_mz = max(50.0, min_raw_peak_mz - 5.0)``.
   - Tested against the **RAW pre-denoising peak list** (above ``noise_floor``), observed peaks,
     and optional ``suppressed_mz`` (peaks removed by ringing / mass-defect / grass-tau filters)
     so denoiser-suppressed peaks are NEVER falsely marked absent.
   - Evaluated **per scan/CE** as ``(scan_idx, mz_bin)`` so a peak absent at 10 eV but present at
     40 eV is distinct from absent everywhere.
3. **Disagreement-ranked symmetric slate-union**: ``P_pred_absent`` ranks candidate-predicted
   absent bins by **disagreement across valid candidates** (``max_c p_pred - median_c p_pred``
   with optional within-same-formula disagreement and exact permutation-invariant ``std``
   tie-break), NOT raw ``max`` or ``sum``, surfacing single-rival smoking-gun absent peaks instead
   of majority-shared background fragments.
4. **Exact candidate-permutation equivariance**: Quantizing predicted m/z onto a fixed grid
   ``bin_id = round(mz / bin_width_da)`` and sorting candidate rows before exact float64 statistics
   guarantees bit-identical ``P_obs`` and ``P_pred_absent`` columns regardless of candidate order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from casmi.forward.serve_scorer import POST_ATTR_CHANNELS

# Observed cells use the Forward scorer's exact channel order. The sparse
# packed path fills only slots 2..4 for absent ions (lane flags and row cuts).
# The joint path also fills absent slots 0, 1 and 5 with log(1-p)/log_range,
# clipped -log(p) and edge entropy, and uses edge posteriors for slots 2..4.
ATTRIB_CHANNEL_NAMES: tuple[str, ...] = POST_ATTR_CHANNELS
ATTRIB_DIM: int = len(ATTRIB_CHANNEL_NAMES)
PEAK_STATIC_DIM: int = 15
TMPL_PEAK_FEAT_DIM: int = 8
DEFAULT_SKETCH_DIM: int = 32
DEFAULT_MAX_OBS_PEAKS: int = 64
DEFAULT_MAX_ABSENT_PEAKS: int = 64
DEFAULT_N_TEMPLATES: int = 8
DEFAULT_MAX_TMPL_PEAKS: int = 32

# Exact monoisotopic neutral-loss / edit offsets (Da) used to tag template peak shift classes.
COMMON_TEMPLATE_EDIT_OFFSETS_DA: tuple[float, ...] = (
    2.015650,    # H2 (unsaturation / ring)
    14.015650,   # CH2 (methylation / homolog)
    15.994915,   # O (hydroxylation / oxidation)
    17.026549,   # NH3
    18.010565,   # H2O
    27.994915,   # CO
    28.031300,   # C2H4
    30.010565,   # CH2O (methoxy - H)
    42.010565,   # C2H2O (acetylation)
    43.989829,   # CO2
    132.042259,  # Pentose
    146.057909,  # Deoxyhexose
    162.052824,  # Hexose
    176.032088,  # Glucuronic acid
)


@dataclass(frozen=True)
class BilateralPackConfig:
    """Configuration for ``build_bilateral_peak_grid``."""

    max_obs_peaks: int = DEFAULT_MAX_OBS_PEAKS
    max_absent_peaks: int = DEFAULT_MAX_ABSENT_PEAKS
    absent_min_p_pred: float = 0.02  # zero admits every positive prediction
    absent_bin_width_da: float = 0.01
    absent_tol_da: float = 0.015
    absent_ppm_tol: float = 20.0
    absent_max_above_pmz_da: float = 0.5
    hard_window_clip: bool = False
    exclude_suppressed_from_absent: bool = False
    absent_precursor_margin_da: float = 1.0
    default_min_low_mz: float = 50.0
    low_mz_margin_da: float = 5.0
    absent_rank_mode: str = "max_minus_median"  # "max_minus_median" | "std" | "two_sided_median"
    use_sf_disagreement: bool = True
    absent_std_tiebreak: float = 0.15
    separate_precursor_peak: bool = True
    precursor_ppm_tol: float = 50.0
    precursor_min_da: float = 0.05
    max_templates: int = DEFAULT_N_TEMPLATES
    max_tmpl_peaks: int = DEFAULT_MAX_TMPL_PEAKS
    sketch_dim: int = DEFAULT_SKETCH_DIM
    tmpl_match_tol_da: float = 0.015
    tmpl_match_ppm_tol: float = 20.0

    def __post_init__(self) -> None:
        if self.max_obs_peaks < 1:
            raise ValueError(f"max_obs_peaks must be >= 1, got {self.max_obs_peaks}")
        if self.max_absent_peaks < 0:
            raise ValueError(f"max_absent_peaks must be >= 0, got {self.max_absent_peaks}")
        if not 0.0 <= self.absent_min_p_pred <= 1.0:
            raise ValueError(f"absent_min_p_pred must be in [0, 1], got {self.absent_min_p_pred}")
        if not math.isfinite(self.absent_bin_width_da) or self.absent_bin_width_da <= 0.0:
            raise ValueError(f"absent_bin_width_da must be > 0, got {self.absent_bin_width_da}")
        if self.absent_rank_mode not in ("max_minus_median", "std", "two_sided_median"):
            raise ValueError(f"Unknown absent_rank_mode: {self.absent_rank_mode!r}")

    @property
    def max_peaks(self) -> int:
        return self.max_obs_peaks + self.max_absent_peaks


@dataclass
class ScanPeaks:
    """Unmerged single-scan / single-CE observation & candidate predictions for one scan of a bag.

    Observed arrays are aligned along ``P_s`` denoised query peaks:
      - ``mz (P_s,)``, ``intensity (P_s,)`` (raw or grass-safe normalized intensities).
      - ``obs_peak_ll (C, P_s)``, ``obs_peak_explained (C, P_s)``, ``obs_peak_llr (C, P_s)``,
        ``obs_peak_matched (C, P_s)``, ``obs_p_pred (C, P_s)``.
      - Optional ``obs_attrib (C, P_s, 6)`` (Forward-v10 6-ch posterior attribution).
      - Optional ``obs_sketch (C, P_s, D_sketch)`` (posterior-weighted fragment + complement sketch).

    Raw / denoiser-suppressed peak lists for exact physical absence testing:
      - ``raw_mz (P_raw,)`` & optional ``raw_intensity (P_raw,)`` (pre-denoising peaks).
      - ``suppressed_mz (P_sup,)`` (peaks removed by ringing / mass-defect / grass filters).
      - ``scan_low_mz`` (defaults to ``max(50.0, min(raw_mz or mz) - 5.0)``).
      - ``noise_floor`` (raw peaks with intensity ``> noise_floor`` count as present).

    Predicted candidate spectrum pool for ``P_pred_absent`` (provide EITHER pre-binned grid OR ragged):
      - Pre-binned grid: ``pred_bin_mz (B_s,)``, ``pred_p_pred (C, B_s)``, optional
        ``pred_attrib (C, B_s, 6)``, optional ``pred_sketch (C, B_s, D_sketch)``.
      - Ragged per-candidate: ``pred_ragged_mz`` (list of length ``C`` of 1D arrays),
        ``pred_ragged_p`` (list of length ``C`` of 1D arrays), optional ``pred_ragged_attrib``
        (list of length ``C`` of ``(N_c, 6)`` arrays), optional ``pred_ragged_sketch``
        (list of length ``C`` of ``(N_c, D_sketch)`` arrays).
    """

    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float
    obs_peak_ll: np.ndarray
    obs_peak_explained: np.ndarray
    obs_peak_llr: np.ndarray
    obs_peak_matched: np.ndarray
    obs_p_pred: np.ndarray
    ce_norm: float = 0.0
    has_ce: bool = False
    adduct_id: int = 0
    instrument_id: int = 0
    obs_attrib: np.ndarray | None = None
    obs_sketch: np.ndarray | None = None
    raw_mz: np.ndarray | None = None
    raw_intensity: np.ndarray | None = None
    suppressed_mz: np.ndarray | None = None
    scan_low_mz: float | None = None
    noise_floor: float = 0.0
    scan_id: int | None = None
    # Pre-binned predicted pool (optional)
    pred_bin_mz: np.ndarray | None = None
    pred_p_pred: np.ndarray | None = None
    pred_attrib: np.ndarray | None = None
    pred_sketch: np.ndarray | None = None
    # Ragged per-candidate predicted pool (optional)
    pred_ragged_mz: Sequence[np.ndarray] | None = None
    pred_ragged_p: Sequence[np.ndarray] | None = None
    pred_ragged_attrib: Sequence[np.ndarray] | None = None
    pred_ragged_sketch: Sequence[np.ndarray] | None = None


@dataclass
class TemplateSpectrum:
    """One query-retrieved clean-library reference template ``(S_m, G_m)``."""

    mz: np.ndarray                     # (P_t,)
    intensity: np.ndarray              # (P_t,)
    precursor_mz: float
    sim: float                         # query-template spectral similarity in [0, 1]
    dpmz: float | None = None          # pmz_Q - pmz_m (inferred from query pmz if None)
    sketch: np.ndarray | None = None   # (P_t, D_sketch) posterior-weighted fragment + complement sketch


def _normalize_scan_intensities(intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(i_rel_max [0, 1], w_norm sum=1)`` in float32."""
    raw = np.nan_to_num(np.asarray(intensity, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raw = np.maximum(raw, 0.0)
    if raw.size == 0:
        return raw, raw
    mx = float(raw.max())
    i_rel = raw / mx if mx > 0.0 else np.zeros_like(raw)
    tot = float(raw.sum())
    w_norm = raw / tot if tot > 0.0 else np.full_like(raw, 1.0 / max(1, raw.size))
    return i_rel.astype(np.float32, copy=False), w_norm.astype(np.float32, copy=False)


def _scan_precursor_mask_and_survival(
    sc: ScanPeaks,
    *,
    ppm_tol: float = 50.0,
    min_da: float = 0.05,
) -> tuple[np.ndarray, float]:
    """Return ``(is_precursor_ppm (P_s,) bool, precursor_survival_frac float in [0, 1])`` using ppm proximity."""
    mz = np.asarray(sc.mz, dtype=np.float64)
    raw = np.maximum(np.nan_to_num(np.asarray(sc.intensity, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    if mz.size == 0:
        return np.zeros(0, dtype=np.bool_), 0.0
    pmz = max(float(sc.precursor_mz), 1.0)
    tol = max(float(min_da), float(ppm_tol) * 1e-6 * pmz)
    is_prec = np.abs(mz - pmz) <= tol
    tot = float(raw.sum())
    surv = float(raw[is_prec].sum() / tot) if tot > 0.0 else 0.0
    return is_prec, float(np.clip(surv, 0.0, 1.0))


def _select_obs_peaks_per_scan_quota(
    scans: Sequence[ScanPeaks],
    max_obs_peaks: int,
    *,
    separate_precursor_peak: bool = True,
    precursor_ppm_tol: float = 50.0,
    precursor_min_da: float = 0.05,
) -> tuple[list[tuple[int, np.ndarray]], list[float], list[np.ndarray]]:
    """Select up to ``max_obs_peaks`` observed peaks across unmerged scans using fair water-filling quota.

    When ``separate_precursor_peak=True``, separates surviving precursor peaks (within ppm proximity
    ``max(precursor_min_da, precursor_ppm_tol * 1e-6 * pmz)``) out of ``P_obs`` into a per-scan
    ``precursor_survival`` scalar and renormalizes fragment peak weights strictly over fragment peaks
    (falling back to all peaks only if a scan has zero fragment peaks).
    """
    n_scans = len(scans)
    if n_scans == 0 or max_obs_peaks <= 0:
        return [], [], []

    per_scan_order: list[np.ndarray] = []
    per_scan_rel: list[np.ndarray] = []
    per_scan_w: list[np.ndarray] = []
    per_scan_surv: list[float] = []
    counts = np.zeros(n_scans, dtype=np.int64)
    for s_idx, sc in enumerate(scans):
        mz = np.asarray(sc.mz, dtype=np.float64)
        is_prec, surv = _scan_precursor_mask_and_survival(sc, ppm_tol=precursor_ppm_tol, min_da=precursor_min_da)
        per_scan_surv.append(surv)
        n_all = int(mz.shape[0])
        if n_all == 0:
            per_scan_order.append(np.zeros(0, dtype=np.int64))
            per_scan_rel.append(np.zeros(0, dtype=np.float32))
            per_scan_w.append(np.zeros(0, dtype=np.float32))
            continue

        if separate_precursor_peak and np.any(~is_prec):
            eligible = np.flatnonzero(~is_prec)
        else:
            eligible = np.arange(n_all, dtype=np.int64)

        elig_int = np.asarray(sc.intensity, dtype=np.float32)[eligible]
        i_rel_elig, w_norm_elig = _normalize_scan_intensities(elig_int)
        i_rel_full = np.zeros(n_all, dtype=np.float32)
        w_norm_full = np.zeros(n_all, dtype=np.float32)
        i_rel_full[eligible] = i_rel_elig
        w_norm_full[eligible] = w_norm_elig

        # Deterministic sort among eligible peaks: descending fragment intensity, then ascending m/z.
        local_ord = np.lexsort((mz[eligible], -i_rel_elig.astype(np.float64)))
        order = eligible[local_ord]
        counts[s_idx] = int(order.size)
        per_scan_order.append(order)
        per_scan_rel.append(i_rel_full)
        per_scan_w.append(w_norm_full)

    total_avail = int(counts.sum())
    if total_avail == 0:
        return [], per_scan_surv, per_scan_w
    if total_avail <= max_obs_peaks:
        sel = []
        for s in range(n_scans):
            if counts[s] > 0:
                chosen = per_scan_order[s]
                mz_s = np.asarray(scans[s].mz, dtype=np.float64)[chosen]
                chosen = chosen[np.argsort(mz_s, kind="mergesort")]
                sel.append((s, chosen))
        return sel, per_scan_surv, per_scan_w

    # Water-filling quota allocation across non-empty scans.
    quotas = np.zeros(n_scans, dtype=np.int64)
    remaining = int(max_obs_peaks)
    while remaining > 0:
        active = np.flatnonzero(quotas < counts)
        if active.size == 0:
            break
        share = remaining // int(active.size)
        if share == 0:
            break
        add = np.minimum(share, counts[active] - quotas[active])
        quotas[active] += add
        remaining -= int(add.sum())

    # Distribute final remainder (< n_active) by highest next-peak relative intensity (deterministic tie-break).
    if remaining > 0:
        active = np.flatnonzero(quotas < counts)
        next_scores: list[tuple[float, int]] = []
        for s_idx in active.tolist():
            nxt_local = int(per_scan_order[s_idx][quotas[s_idx]])
            next_scores.append((-float(per_scan_rel[s_idx][nxt_local]), s_idx))
        next_scores.sort()
        for _, s_idx in next_scores[:remaining]:
            quotas[s_idx] += 1

    selected: list[tuple[int, np.ndarray]] = []
    for s_idx in range(n_scans):
        q = int(quotas[s_idx])
        if q > 0:
            # Sort selected peaks within each scan by ascending m/z for clean locality.
            chosen = per_scan_order[s_idx][:q]
            mz_s = np.asarray(scans[s_idx].mz, dtype=np.float64)[chosen]
            chosen = chosen[np.argsort(mz_s, kind="mergesort")]
            selected.append((s_idx, chosen))
    return selected, per_scan_surv, per_scan_w


def _has_match_within_tol(
    sorted_ref_mz: np.ndarray,
    query_mz: np.ndarray,
    tol_da: float,
    ppm_tol: float,
) -> np.ndarray:
    """Vectorized O(Q log R) test of whether each ``query_mz`` has any peak in ``sorted_ref_mz`` within tol."""
    if sorted_ref_mz.size == 0 or query_mz.size == 0:
        return np.zeros(query_mz.shape, dtype=np.bool_)
    tol = np.maximum(float(tol_da), float(ppm_tol) * 1e-6 * np.abs(query_mz))
    pos = np.searchsorted(sorted_ref_mz, query_mz)
    hit = np.zeros(query_mz.shape, dtype=np.bool_)
    lo = pos > 0
    if np.any(lo):
        hit[lo] |= np.abs(sorted_ref_mz[pos[lo] - 1] - query_mz[lo]) <= tol[lo]
    hi = pos < sorted_ref_mz.size
    if np.any(hi):
        hit[hi] |= np.abs(sorted_ref_mz[pos[hi]] - query_mz[hi]) <= tol[hi]
    return hit


def _bin_scan_predicted_pool(
    sc: ScanPeaks,
    n_cands: int,
    bin_width_da: float,
    sketch_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert either pre-binned or ragged predicted peaks for one scan into exact candidate-order-invariant bins.

    Returns ``(bin_ids (B,), bin_mz (B,), p_pred (C, B), attrib (C, B, 6), sketch (C, B, D_sketch))``.
    """
    if sc.pred_bin_mz is not None and sc.pred_p_pred is not None:
        raw_mz = np.asarray(sc.pred_bin_mz, dtype=np.float64)
        p_in = np.asarray(sc.pred_p_pred, dtype=np.float32)
        if raw_mz.size == 0 or p_in.size == 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
                np.zeros((n_cands, 0), dtype=np.float32),
                np.zeros((n_cands, 0, ATTRIB_DIM), dtype=np.float32),
                np.zeros((n_cands, 0, sketch_dim), dtype=np.float32),
            )
        bin_ids = np.round(raw_mz / bin_width_da).astype(np.int64)
        # Canonicalize duplicate bin_ids deterministically if any exist.
        uniq_ids, inv = np.unique(bin_ids, return_inverse=True)
        B = int(uniq_ids.size)
        if B == int(raw_mz.size) and np.all(np.diff(bin_ids) > 0):
            if sc.pred_attrib is not None:
                a_raw = np.nan_to_num(np.asarray(sc.pred_attrib, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if a_raw.shape[-1] == ATTRIB_DIM:
                    attr = a_raw
                else:
                    attr = np.zeros((n_cands, B, ATTRIB_DIM), dtype=np.float32)
                    d_a = min(ATTRIB_DIM, int(a_raw.shape[-1]))
                    attr[:, :, :d_a] = a_raw[:, :, :d_a]
            else:
                attr = np.zeros((n_cands, B, ATTRIB_DIM), dtype=np.float32)
            if sc.pred_sketch is not None:
                s_raw = np.nan_to_num(np.asarray(sc.pred_sketch, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if s_raw.shape[-1] == sketch_dim:
                    sk = s_raw
                else:
                    sk = np.zeros((n_cands, B, sketch_dim), dtype=np.float32)
                    d_s = min(sketch_dim, int(s_raw.shape[-1]))
                    sk[:, :, :d_s] = s_raw[:, :, :d_s]
            else:
                sk = np.zeros((n_cands, B, sketch_dim), dtype=np.float32)
            return bin_ids, raw_mz, np.clip(np.nan_to_num(p_in, nan=0.0), 0.0, 1.0), attr, sk

        bin_mz = uniq_ids.astype(np.float64) * bin_width_da
        p_out = np.zeros((n_cands, B), dtype=np.float64)
        attr_out = np.zeros((n_cands, B, ATTRIB_DIM), dtype=np.float64)
        sk_out = np.zeros((n_cands, B, sketch_dim), dtype=np.float64)
        p_clean = np.clip(np.nan_to_num(p_in.astype(np.float64), nan=0.0), 0.0, 1.0)
        np.add.at(p_out, (slice(None), inv), p_clean)
        if sc.pred_attrib is not None:
            a_in = np.nan_to_num(np.asarray(sc.pred_attrib, dtype=np.float64), nan=0.0)
            d_a = min(ATTRIB_DIM, int(a_in.shape[-1]))
            np.add.at(attr_out, (slice(None), inv, slice(0, d_a)), a_in[:, :, :d_a] * p_clean[:, :, None])
        if sc.pred_sketch is not None:
            s_in = np.nan_to_num(np.asarray(sc.pred_sketch, dtype=np.float64), nan=0.0)
            d_s = min(sketch_dim, int(s_in.shape[-1]))
            np.add.at(sk_out, (slice(None), inv, slice(0, d_s)), s_in[:, :, :d_s] * p_clean[:, :, None])
        denom = np.maximum(p_out, 1e-12)[:, :, None]
        attr_out = np.where(p_out[:, :, None] > 0.0, attr_out / denom, 0.0)
        sk_out = np.where(p_out[:, :, None] > 0.0, sk_out / denom, 0.0)
        return (
            uniq_ids,
            bin_mz,
            np.clip(p_out, 0.0, 1.0).astype(np.float32),
            attr_out.astype(np.float32),
            sk_out.astype(np.float32),
        )

    if sc.pred_ragged_mz is not None and sc.pred_ragged_p is not None:
        if len(sc.pred_ragged_mz) != n_cands or len(sc.pred_ragged_p) != n_cands:
            raise ValueError("pred_ragged_mz / pred_ragged_p length must equal n_cands")
        all_bids: list[np.ndarray] = []
        cand_bids: list[np.ndarray] = []
        cand_ps: list[np.ndarray] = []
        for c in range(n_cands):
            cmz = np.asarray(sc.pred_ragged_mz[c], dtype=np.float64)
            cp = np.clip(np.nan_to_num(np.asarray(sc.pred_ragged_p[c], dtype=np.float64), nan=0.0), 0.0, 1.0)
            if cmz.size > 0:
                bid = np.round(cmz / bin_width_da).astype(np.int64)
                all_bids.append(bid)
                cand_bids.append(bid)
                cand_ps.append(cp)
            else:
                empty_i = np.zeros(0, dtype=np.int64)
                cand_bids.append(empty_i)
                cand_ps.append(np.zeros(0, dtype=np.float64))
        if not all_bids:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
                np.zeros((n_cands, 0), dtype=np.float32),
                np.zeros((n_cands, 0, ATTRIB_DIM), dtype=np.float32),
                np.zeros((n_cands, 0, sketch_dim), dtype=np.float32),
            )
        uniq_ids = np.unique(np.concatenate(all_bids, axis=0))
        B = int(uniq_ids.size)
        bin_mz = uniq_ids.astype(np.float64) * bin_width_da
        p_out = np.zeros((n_cands, B), dtype=np.float64)
        attr_out = np.zeros((n_cands, B, ATTRIB_DIM), dtype=np.float64)
        sk_out = np.zeros((n_cands, B, sketch_dim), dtype=np.float64)
        for c in range(n_cands):
            bid = cand_bids[c]
            if bid.size == 0:
                continue
            pos = np.searchsorted(uniq_ids, bid)
            cp = cand_ps[c]
            np.add.at(p_out[c], pos, cp)
            if sc.pred_ragged_attrib is not None and sc.pred_ragged_attrib[c] is not None:
                ca = np.nan_to_num(np.asarray(sc.pred_ragged_attrib[c], dtype=np.float64), nan=0.0)
                d_a = min(ATTRIB_DIM, int(ca.shape[-1]))
                np.add.at(attr_out[c], (pos, slice(0, d_a)), ca[:, :d_a] * cp[:, None])
            if sc.pred_ragged_sketch is not None and sc.pred_ragged_sketch[c] is not None:
                cs = np.nan_to_num(np.asarray(sc.pred_ragged_sketch[c], dtype=np.float64), nan=0.0)
                d_s = min(sketch_dim, int(cs.shape[-1]))
                np.add.at(sk_out[c], (pos, slice(0, d_s)), cs[:, :d_s] * cp[:, None])
        denom = np.maximum(p_out, 1e-12)[:, :, None]
        attr_out = np.where(p_out[:, :, None] > 0.0, attr_out / denom, 0.0)
        sk_out = np.where(p_out[:, :, None] > 0.0, sk_out / denom, 0.0)
        return (
            uniq_ids,
            bin_mz,
            np.clip(p_out, 0.0, 1.0).astype(np.float32),
            attr_out.astype(np.float32),
            sk_out.astype(np.float32),
        )

    return (
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        np.zeros((n_cands, 0), dtype=np.float32),
        np.zeros((n_cands, 0, ATTRIB_DIM), dtype=np.float32),
        np.zeros((n_cands, 0, sketch_dim), dtype=np.float32),
    )


def _exact_perm_invariant_disagreement(
    p_pred: np.ndarray,
    cand_valid: np.ndarray,
    *,
    formula_ids: np.ndarray | None,
    mode: str,
    use_sf_disagreement: bool,
    std_tiebreak: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly candidate-permutation-invariant disagreement scores across valid candidates.

    Sorting ``p_pred`` along the candidate axis in float64 guarantees exact bit-for-bit invariance
    to candidate ordering even for floating-point summation in ``std``.

    Returns ``(score (B,), p_max (B,), p_std (B,))``.
    """
    valid_idx = np.flatnonzero(cand_valid)
    B = int(p_pred.shape[1])
    if valid_idx.size == 0 or B == 0:
        z = np.zeros(B, dtype=np.float64)
        return z, z, z

    def _group_stats(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Sort along candidate axis 0 -> exact permutation invariance!
        s = np.sort(vals.astype(np.float64, copy=False), axis=0)
        n = s.shape[0]
        p_max = s[-1]
        p_min = s[0]
        if n % 2 == 1:
            p_med = s[n // 2]
        else:
            p_med = 0.5 * (s[n // 2 - 1] + s[n // 2])
        mean = s.sum(axis=0) / float(n)
        var = ((s - mean[None, :]) ** 2).sum(axis=0) / float(n)
        p_std = np.sqrt(np.maximum(var, 0.0))
        if mode == "max_minus_median":
            sc = (p_max - p_med) + float(std_tiebreak) * p_std
        elif mode == "two_sided_median":
            sc = np.maximum(p_max - p_med, p_med - p_min) + float(std_tiebreak) * p_std
        elif mode == "std":
            sc = p_std
        else:
            raise ValueError(f"Unknown mode: {mode!r}")
        return sc, p_max, p_std

    score, p_max, p_std = _group_stats(p_pred[valid_idx])

    if use_sf_disagreement and formula_ids is not None:
        fids = np.asarray(formula_ids)[valid_idx]
        uniq_f, inv_f, cnt_f = np.unique(fids, return_inverse=True, return_counts=True)
        # Only compute within-formula disagreement on multi-isomer formula groups (>= 2).
        for gi in np.flatnonzero(cnt_f >= 2).tolist():
            g_members = valid_idx[inv_f == gi]
            g_sc, _, _ = _group_stats(p_pred[g_members])
            score = np.maximum(score, g_sc)

    return score, p_max, p_std


def _canonical_scan_fracs(ce_vals: Sequence[float], pmz_vals: Sequence[float]) -> np.ndarray:
    """Scan-order-invariant physical scan rank in ``[0, 1]`` sorted by ``(ce, pmz)`` with tie averaging."""
    n = len(pmz_vals)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    keys = [(round(float(ce_vals[i]), 4), round(float(pmz_vals[i]), 3)) for i in range(n)]
    order = sorted(range(n), key=lambda i: keys[i])
    ranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and keys[order[j]] == keys[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return (ranks / float(n - 1)).astype(np.float32)


def pack_templates(
    templates: Sequence[TemplateSpectrum] | None,
    query_pmz: float,
    query_obs_mz: np.ndarray,
    *,
    query_obs_scan_pmz: np.ndarray | None = None,
    max_templates: int = DEFAULT_N_TEMPLATES,
    max_tmpl_peaks: int = DEFAULT_MAX_TMPL_PEAKS,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    tol_da: float = 0.015,
    ppm_tol: float = 20.0,
) -> dict[str, np.ndarray]:
    """Pack up to ``M`` query-retrieved reference templates into aligned arrays ``(M, P_tmpl, ...)``.

    Zero label leakage: depends strictly on query spectrum ``Q`` and retrieved templates ``(S_m, G_m)``.
    When ``query_obs_scan_pmz`` is provided, shifted-peak matching uses each peak's own scan precursor
    ``(q_pmz_i - q_mz_i) ≈ (t_pmz - mz_k)`` for exact per-scan neutral-loss alignment & scan-order invariance.
    """
    M = int(max_templates)
    Pt = int(max_tmpl_peaks)
    Ds = int(sketch_dim)
    tmpl_peak_feat = np.zeros((M, Pt, TMPL_PEAK_FEAT_DIM), dtype=np.float32)
    tmpl_sketch = np.zeros((M, Pt, Ds), dtype=np.float32)
    tmpl_mz = np.zeros((M, Pt), dtype=np.float32)
    tmpl_dpmz = np.zeros((M,), dtype=np.float32)
    tmpl_pmz = np.zeros((M,), dtype=np.float32)
    tmpl_valid = np.zeros((M, Pt), dtype=np.bool_)

    if not templates or M <= 0 or Pt <= 0:
        return {
            "tmpl_peak_feat": tmpl_peak_feat,
            "tmpl_sketch": tmpl_sketch,
            "tmpl_mz": tmpl_mz,
            "tmpl_dpmz": tmpl_dpmz,
            "tmpl_pmz": tmpl_pmz,
            "tmpl_valid": tmpl_valid,
        }

    q_mz_raw = np.asarray(query_obs_mz, dtype=np.float64)
    q_mz_sorted = np.sort(q_mz_raw)
    q_scan_pmz_arr = (
        np.asarray(query_obs_scan_pmz, dtype=np.float64)
        if (query_obs_scan_pmz is not None and len(query_obs_scan_pmz) == q_mz_raw.size)
        else None
    )
    edit_offsets = np.asarray(COMMON_TEMPLATE_EDIT_OFFSETS_DA, dtype=np.float64)

    # Sort templates deterministically by descending sim (tie-break by precursor_mz, original index).
    ranked_templates = sorted(
        enumerate(templates),
        key=lambda it: (-float(np.clip(it[1].sim, 0.0, 1.0)), float(it[1].precursor_mz), it[0]),
    )
    for m_idx, (_, tmpl) in enumerate(ranked_templates[:M]):
        tmz = np.asarray(tmpl.mz, dtype=np.float64)
        if tmz.size == 0:
            continue
        i_rel, _ = _normalize_scan_intensities(tmpl.intensity)
        order = np.lexsort((tmz, -i_rel.astype(np.float64)))[:Pt]
        # Keep ascending m/z order among kept template peaks.
        order = order[np.argsort(tmz[order], kind="mergesort")]
        n_keep = int(order.size)

        mz_k = tmz[order]
        ir_k = i_rel[order]
        t_pmz = float(tmpl.precursor_mz) if tmpl.precursor_mz > 1.0 else max(float(query_pmz), 100.0)
        dpmz = float(tmpl.dpmz) if tmpl.dpmz is not None else float(query_pmz - t_pmz)
        sim_m = float(np.clip(tmpl.sim, 0.0, 1.0))

        is_dmz0 = _has_match_within_tol(q_mz_sorted, mz_k, tol_da, ppm_tol)
        if q_scan_pmz_arr is not None and q_mz_raw.size > 0:
            shifted_q = np.abs(q_scan_pmz_arr - t_pmz) >= 0.05
            if np.any(shifted_q):
                q_nl_sorted = np.sort(q_scan_pmz_arr[shifted_q] - q_mz_raw[shifted_q])
                is_dmz_dpmz = _has_match_within_tol(q_nl_sorted, t_pmz - mz_k, tol_da, ppm_tol)
            else:
                is_dmz_dpmz = np.zeros(n_keep, dtype=np.bool_)
        else:
            is_dmz_dpmz = (
                _has_match_within_tol(q_mz_sorted, mz_k + dpmz, tol_da, ppm_tol)
                if abs(dpmz) >= 0.05
                else np.zeros(n_keep, dtype=np.bool_)
            )
        # Common edit / NL offset check: any query peak at mz_k +/- edit_offset.
        is_common_nl = np.zeros(n_keep, dtype=np.bool_)
        if q_mz_sorted.size > 0 and n_keep > 0:
            # Broadcast (n_keep, 1) - (1, Q_obs) -> small (<=32 x <=128) exact check!
            abs_diff = np.abs(q_mz_sorted[None, :] - mz_k[:, None])  # (n_keep, Q)
            tol_k = np.maximum(float(tol_da), float(ppm_tol) * 1e-6 * np.abs(mz_k))[:, None]
            for off in edit_offsets:
                hit_off = np.any(np.abs(abs_diff - off) <= tol_k, axis=1)
                is_common_nl |= hit_off

        tmpl_mz[m_idx, :n_keep] = mz_k.astype(np.float32)
        tmpl_dpmz[m_idx] = np.float32(dpmz)
        tmpl_pmz[m_idx] = np.float32(t_pmz)
        tmpl_valid[m_idx, :n_keep] = True

        mz_rel = np.clip(mz_k / max(t_pmz, 50.0), 0.0, 2.0)
        nl_rel = np.clip((t_pmz - mz_k) / max(t_pmz, 50.0), -1.0, 2.0)
        tmpl_peak_feat[m_idx, :n_keep, 0] = mz_rel.astype(np.float32)
        tmpl_peak_feat[m_idx, :n_keep, 1] = nl_rel.astype(np.float32)
        tmpl_peak_feat[m_idx, :n_keep, 2] = ir_k
        tmpl_peak_feat[m_idx, :n_keep, 3] = np.log1p(ir_k * 20.0) / 3.0
        tmpl_peak_feat[m_idx, :n_keep, 4] = sim_m
        tmpl_peak_feat[m_idx, :n_keep, 5] = is_dmz0.astype(np.float32)
        tmpl_peak_feat[m_idx, :n_keep, 6] = is_dmz_dpmz.astype(np.float32)
        tmpl_peak_feat[m_idx, :n_keep, 7] = is_common_nl.astype(np.float32)

        if tmpl.sketch is not None:
            sk = np.nan_to_num(np.asarray(tmpl.sketch, dtype=np.float32), nan=0.0)
            d_use = min(Ds, int(sk.shape[-1]))
            tmpl_sketch[m_idx, :n_keep, :d_use] = sk[order, :d_use]

    return {
        "tmpl_peak_feat": tmpl_peak_feat,
        "tmpl_sketch": tmpl_sketch,
        "tmpl_mz": tmpl_mz,
        "tmpl_dpmz": tmpl_dpmz,
        "tmpl_pmz": tmpl_pmz,
        "tmpl_valid": tmpl_valid,
    }


def build_bilateral_peak_grid(
    scans: Sequence[ScanPeaks],
    *,
    ll_fwd: np.ndarray,
    cand_valid: np.ndarray | None = None,
    formula_ids: np.ndarray | None = None,
    same_formula: np.ndarray | None = None,
    cand_phys_feat: np.ndarray | None = None,
    ctx_feat: np.ndarray | None = None,
    is_gen: np.ndarray | None = None,
    templates: Sequence[TemplateSpectrum] | None = None,
    target: int = -1,
    cfg: BilateralPackConfig | None = None,
) -> dict[str, Any]:
    """Build the complete bilateral ``(C, P <= max_obs + max_absent)`` grid for one bag.

    Guarantees:
      - Exact candidate-permutation equivariance (permuting candidate order produces identical
        ``P_obs`` and ``P_pred_absent`` columns and permuted per-candidate rows).
      - Fair per-scan water-filling quota on ``P_obs``.
      - Disagreement-ranked, acquisition-windowed, raw-peak-checked ``P_pred_absent`` evaluated
        per ``(scan_idx, mz_bin)``.
    """
    c_cfg = cfg if cfg is not None else BilateralPackConfig()
    ll_fwd_arr = np.asarray(ll_fwd, dtype=np.float32)
    C = int(ll_fwd_arr.shape[0])
    cv = np.ones(C, dtype=np.bool_) if cand_valid is None else np.asarray(cand_valid, dtype=np.bool_)
    if cv.shape != (C,):
        raise ValueError(f"cand_valid shape {cv.shape} != ({C},)")

    if same_formula is not None:
        sf = np.asarray(same_formula, dtype=np.bool_)
        if formula_ids is None and C > 0:
            sf_self = (sf | np.eye(C, dtype=np.bool_)) & cv[:, None] & cv[None, :]
            formula_ids = np.argmax(sf_self, axis=1).astype(np.int64)
    elif formula_ids is not None:
        fids = np.asarray(formula_ids)
        sf = (fids[:, None] == fids[None, :]) & cv[:, None] & cv[None, :]
    else:
        sf = np.eye(C, dtype=np.bool_) & cv[:, None]

    # 1. Select P_obs using fair per-scan water-filling quota (separating precursor peak when enabled).
    selected_obs, per_scan_surv, per_scan_w_norm = _select_obs_peaks_per_scan_quota(
        scans,
        c_cfg.max_obs_peaks,
        separate_precursor_peak=c_cfg.separate_precursor_peak,
        precursor_ppm_tol=c_cfg.precursor_ppm_tol,
        precursor_min_da=c_cfg.precursor_min_da,
    )
    bag_precursor_survival = float(np.mean(per_scan_surv)) if per_scan_surv else 0.0
    n_scans = max(1, len(scans))

    # Per-scan continuous physical detection context (min observed m/z, noise floor) for PeakDetectionHead.
    per_scan_min_obs_mz: list[float] = []
    per_scan_noise_floor: list[float] = []
    for sc in scans:
        if sc.scan_low_mz is not None:
            min_m = float(sc.scan_low_mz)
        elif sc.raw_mz is not None and np.asarray(sc.raw_mz).size > 0:
            min_m = float(np.min(np.asarray(sc.raw_mz, dtype=np.float64)))
        elif np.asarray(sc.mz).size > 0:
            min_m = float(np.min(np.asarray(sc.mz, dtype=np.float64)))
        else:
            min_m = float(c_cfg.default_min_low_mz)
        per_scan_min_obs_mz.append(min_m)
        per_scan_noise_floor.append(max(0.0, float(sc.noise_floor)))

    obs_mz_list: list[np.ndarray] = []
    obs_feat_list: list[np.ndarray] = []
    obs_w_list: list[np.ndarray] = []
    obs_add_list: list[np.ndarray] = []
    obs_inst_list: list[np.ndarray] = []
    obs_ce_list: list[np.ndarray] = []
    obs_has_ce_list: list[np.ndarray] = []
    obs_scan_id_list: list[np.ndarray] = []
    obs_scan_pmz_list: list[np.ndarray] = []
    scan_fracs = _canonical_scan_fracs(
        [float(sc.ce_norm) if (sc.has_ce and np.isfinite(sc.ce_norm)) else 0.0 for sc in scans],
        [max(float(sc.precursor_mz), 50.0) for sc in scans],
    )

    obs_ll_list: list[np.ndarray] = []
    obs_exp_list: list[np.ndarray] = []
    obs_llr_list: list[np.ndarray] = []
    obs_mat_list: list[np.ndarray] = []
    obs_pp_list: list[np.ndarray] = []
    obs_attr_list: list[np.ndarray] = []
    obs_sk_list: list[np.ndarray] = []

    for s_idx, chosen in selected_obs:
        sc = scans[s_idx]
        n_sel = int(chosen.size)
        mz_s = np.asarray(sc.mz, dtype=np.float64)[chosen]
        w_s = per_scan_w_norm[s_idx][chosen]
        w_max = float(w_s.max()) if w_s.size > 0 else 0.0
        ir_s = (w_s / w_max).astype(np.float32) if w_max > 0.0 else np.zeros_like(w_s)
        pmz = max(float(sc.precursor_mz), 50.0)
        ce_val = float(sc.ce_norm) if (sc.has_ce and np.isfinite(sc.ce_norm)) else 0.0
        has_ce_f = 1.0 if sc.has_ce else 0.0
        scan_frac = float(scan_fracs[s_idx]) if s_idx < len(scan_fracs) else 0.0
        surv_s = float(per_scan_surv[s_idx]) if s_idx < len(per_scan_surv) else 0.0

        feat = np.zeros((n_sel, PEAK_STATIC_DIM), dtype=np.float32)
        feat[:, 0] = np.clip(mz_s / pmz, 0.0, 2.0).astype(np.float32)
        feat[:, 1] = np.clip((pmz - mz_s) / pmz, -1.0, 2.0).astype(np.float32)
        feat[:, 2] = ir_s
        feat[:, 3] = np.log1p(ir_s * 20.0) / 3.0
        feat[:, 4] = ce_val
        feat[:, 5] = has_ce_f
        feat[:, 6] = 0.0  # is_absent_col = 0
        feat[:, 7] = scan_frac
        feat[:, 8] = pmz / 1000.0
        feat[:, 9] = math.log(pmz / 300.0)
        feat[:, 10] = surv_s
        feat[:, 11] = (np.log1p(np.abs(mz_s - pmz) / max(pmz, 1.0) * 1e4) / 10.0).astype(np.float32)
        feat[:, 12] = np.clip((mz_s - per_scan_min_obs_mz[s_idx]) / pmz, -2.0, 2.0).astype(np.float32)
        feat[:, 13] = float(math.log1p(per_scan_noise_floor[s_idx] * 1e3) / 7.0)
        feat[:, 14] = 0.0  # was_denoised_suppressed = 0 on observed peaks

        obs_mz_list.append(mz_s.astype(np.float32))
        obs_feat_list.append(feat)
        obs_w_list.append(w_s.astype(np.float32))
        obs_add_list.append(np.full(n_sel, int(sc.adduct_id), dtype=np.int64))
        obs_inst_list.append(np.full(n_sel, int(sc.instrument_id), dtype=np.int64))
        obs_ce_list.append(np.full(n_sel, ce_val, dtype=np.float32))
        obs_has_ce_list.append(np.full(n_sel, has_ce_f, dtype=np.float32))
        obs_scan_id_list.append(np.full(n_sel, int(s_idx if sc.scan_id is None else sc.scan_id), dtype=np.int64))
        obs_scan_pmz_list.append(np.full(n_sel, float(sc.precursor_mz), dtype=np.float32))

        obs_ll_list.append(np.asarray(sc.obs_peak_ll, dtype=np.float32)[:, chosen])
        obs_exp_list.append(np.asarray(sc.obs_peak_explained, dtype=np.float32)[:, chosen])
        obs_llr_list.append(np.asarray(sc.obs_peak_llr, dtype=np.float32)[:, chosen])
        obs_mat_list.append(np.asarray(sc.obs_peak_matched, dtype=np.float32)[:, chosen])
        obs_pp_list.append(np.asarray(sc.obs_p_pred, dtype=np.float32)[:, chosen])

        if sc.obs_attrib is not None:
            obs_attr_list.append(np.asarray(sc.obs_attrib, dtype=np.float32)[:, chosen, :ATTRIB_DIM])
        else:
            obs_attr_list.append(np.zeros((C, n_sel, ATTRIB_DIM), dtype=np.float32))

        if sc.obs_sketch is not None:
            sk_raw = np.asarray(sc.obs_sketch, dtype=np.float32)[:, chosen, :]
            if sk_raw.shape[-1] == c_cfg.sketch_dim:
                obs_sk_list.append(sk_raw)
            else:
                sk_pad = np.zeros((C, n_sel, c_cfg.sketch_dim), dtype=np.float32)
                d_u = min(c_cfg.sketch_dim, int(sk_raw.shape[-1]))
                sk_pad[:, :, :d_u] = sk_raw[:, :, :d_u]
                obs_sk_list.append(sk_pad)
        else:
            obs_sk_list.append(np.zeros((C, n_sel, c_cfg.sketch_dim), dtype=np.float32))

    # Renormalize w_safe across all selected observed peaks so sum == 1.
    P_obs = sum(int(a.shape[0]) for a in obs_mz_list)
    if P_obs > 0:
        obs_w_cat = np.concatenate(obs_w_list, axis=0)
        w_tot = float(obs_w_cat.sum())
        if w_tot > 0.0:
            obs_w_cat = (obs_w_cat / w_tot).astype(np.float32)
    else:
        obs_w_cat = np.zeros(0, dtype=np.float32)

    # 2. Build per-scan/CE disagreement-ranked P_pred_absent (strictly symmetric & candidate-order invariant!).
    abs_candidates: list[dict[str, Any]] = []
    if c_cfg.max_absent_peaks > 0 and C > 0:
        for s_idx, sc in enumerate(scans):
            bin_ids, bin_mz, p_pred_s, attr_s, sk_s = _bin_scan_predicted_pool(
                sc, C, c_cfg.absent_bin_width_da, c_cfg.sketch_dim
            )
            if bin_ids.size == 0:
                continue

            pmz = max(float(sc.precursor_mz), 50.0)
            # Build raw/observed present peak set (strictly excluding peaks genuinely observed in raw/obs).
            present_parts: list[np.ndarray] = []
            if sc.raw_mz is not None and np.asarray(sc.raw_mz).size > 0:
                rmz = np.asarray(sc.raw_mz, dtype=np.float64)
                if sc.raw_intensity is not None and float(sc.noise_floor) > 0.0:
                    rint = np.asarray(sc.raw_intensity, dtype=np.float64)
                    rmz = rmz[rint > float(sc.noise_floor)]
                if rmz.size > 0:
                    present_parts.append(rmz)
            if np.asarray(sc.mz).size > 0:
                present_parts.append(np.asarray(sc.mz, dtype=np.float64))

            all_present_mz = np.sort(np.concatenate(present_parts, axis=0)) if present_parts else np.zeros(0, dtype=np.float64)
            sup_sorted = (
                np.sort(np.asarray(sc.suppressed_mz, dtype=np.float64))
                if (sc.suppressed_mz is not None and np.asarray(sc.suppressed_mz).size > 0)
                else np.zeros(0, dtype=np.float64)
            )
            was_suppressed = _has_match_within_tol(sup_sorted, bin_mz, c_cfg.absent_tol_da, c_cfg.absent_ppm_tol)

            # Exclude only physically impossible m/z <= 0 or m/z > pmz + 0.5 by default so PeakDetectionHead
            # learns the soft acquisition window! Optional hard_window_clip / exclude_suppressed_from_absent
            # remain available for controlled ablations.
            in_window = (bin_mz > 0.0) & (bin_mz <= pmz + float(c_cfg.absent_max_above_pmz_da))
            if c_cfg.hard_window_clip:
                low_mz = (
                    float(sc.scan_low_mz)
                    if sc.scan_low_mz is not None
                    else max(float(c_cfg.default_min_low_mz), per_scan_min_obs_mz[s_idx] - float(c_cfg.low_mz_margin_da))
                )
                hi_mz = pmz - float(c_cfg.absent_precursor_margin_da)
                in_window = in_window & (bin_mz >= low_mz) & (bin_mz < hi_mz)

            is_present = _has_match_within_tol(all_present_mz, bin_mz, c_cfg.absent_tol_da, c_cfg.absent_ppm_tol)
            if c_cfg.exclude_suppressed_from_absent:
                is_present = is_present | was_suppressed

            score, p_max, p_std = _exact_perm_invariant_disagreement(
                p_pred_s,
                cv,
                formula_ids=formula_ids,
                mode=c_cfg.absent_rank_mode,
                use_sf_disagreement=c_cfg.use_sf_disagreement,
                std_tiebreak=c_cfg.absent_std_tiebreak,
            )

            keep = in_window & (~is_present) & (p_max > 0) & (p_max >= float(c_cfg.absent_min_p_pred))
            keep_idx = np.flatnonzero(keep)
            if keep_idx.size == 0:
                continue
            # At most K bins from any scan can survive the global top K.
            if keep_idx.size > c_cfg.max_absent_peaks:
                order = np.lexsort(
                    (bin_ids[keep_idx], -p_max[keep_idx], -p_std[keep_idx], -score[keep_idx])
                )
                keep_idx = keep_idx[order[: c_cfg.max_absent_peaks]]

            ce_val = float(sc.ce_norm) if (sc.has_ce and np.isfinite(sc.ce_norm)) else 0.0
            has_ce_f = 1.0 if sc.has_ce else 0.0
            scan_frac = float(scan_fracs[s_idx]) if s_idx < len(scan_fracs) else 0.0
            sid_val = int(s_idx if sc.scan_id is None else sc.scan_id)

            for bi in keep_idx.tolist():
                abs_candidates.append(
                    {
                        "score": float(score[bi]),
                        "p_std": float(p_std[bi]),
                        "p_max": float(p_max[bi]),
                        "s_idx": s_idx,
                        "bin_id": int(bin_ids[bi]),
                        "mz": float(bin_mz[bi]),
                        "pmz": pmz,
                        "ce_val": ce_val,
                        "has_ce_f": has_ce_f,
                        "scan_frac": scan_frac,
                        "adduct_id": int(sc.adduct_id),
                        "instrument_id": int(sc.instrument_id),
                        "scan_id": sid_val,
                        "was_suppressed": 1.0 if bool(was_suppressed[bi]) else 0.0,
                        "p_pred": p_pred_s[:, bi],
                        "attrib": attr_s[:, bi, :],
                        "sketch": sk_s[:, bi, :],
                    }
                )

    # Deterministic, strictly candidate-permutation-invariant top-K selection by disagreement!
    abs_candidates.sort(key=lambda d: (-d["score"], -d["p_std"], -d["p_max"], d["s_idx"], d["bin_id"]))
    chosen_abs = abs_candidates[: c_cfg.max_absent_peaks]
    # Canonical ordering among selected absent columns: (scan_idx, bin_id) for clean locality.
    chosen_abs.sort(key=lambda d: (d["s_idx"], d["bin_id"]))
    P_abs = len(chosen_abs)

    P_tot = P_obs + P_abs
    peak_mz = np.zeros(P_tot, dtype=np.float32)
    peak_feat = np.zeros((P_tot, PEAK_STATIC_DIM), dtype=np.float32)
    peak_w_safe = np.zeros(P_tot, dtype=np.float32)
    peak_adduct = np.zeros(P_tot, dtype=np.int64)
    peak_instrument = np.zeros(P_tot, dtype=np.int64)
    peak_ce_norm = np.zeros(P_tot, dtype=np.float32)
    peak_has_ce = np.zeros(P_tot, dtype=np.float32)
    peak_is_absent = np.zeros(P_tot, dtype=np.bool_)
    peak_scan_id = np.zeros(P_tot, dtype=np.int64)
    peak_scan_pmz = np.zeros(P_tot, dtype=np.float32)
    peak_valid = np.ones(P_tot, dtype=np.bool_)

    peak_ll = np.zeros((C, P_tot), dtype=np.float32)
    peak_explained = np.zeros((C, P_tot), dtype=np.float32)
    peak_llr = np.zeros((C, P_tot), dtype=np.float32)
    peak_matched = np.zeros((C, P_tot), dtype=np.float32)
    p_pred = np.zeros((C, P_tot), dtype=np.float32)
    attrib = np.zeros((C, P_tot, ATTRIB_DIM), dtype=np.float32)
    cand_sketch = np.zeros((C, P_tot, c_cfg.sketch_dim), dtype=np.float32)

    if P_obs > 0:
        peak_mz[:P_obs] = np.concatenate(obs_mz_list, axis=0)
        peak_feat[:P_obs] = np.concatenate(obs_feat_list, axis=0)
        peak_w_safe[:P_obs] = obs_w_cat
        peak_adduct[:P_obs] = np.concatenate(obs_add_list, axis=0)
        peak_instrument[:P_obs] = np.concatenate(obs_inst_list, axis=0)
        peak_ce_norm[:P_obs] = np.concatenate(obs_ce_list, axis=0)
        peak_has_ce[:P_obs] = np.concatenate(obs_has_ce_list, axis=0)
        peak_is_absent[:P_obs] = False
        peak_scan_id[:P_obs] = np.concatenate(obs_scan_id_list, axis=0)
        peak_scan_pmz[:P_obs] = np.concatenate(obs_scan_pmz_list, axis=0)

        peak_ll[:, :P_obs] = np.concatenate(obs_ll_list, axis=1)
        peak_explained[:, :P_obs] = np.concatenate(obs_exp_list, axis=1)
        peak_llr[:, :P_obs] = np.concatenate(obs_llr_list, axis=1)
        peak_matched[:, :P_obs] = np.concatenate(obs_mat_list, axis=1)
        p_pred[:, :P_obs] = np.concatenate(obs_pp_list, axis=1)
        attrib[:, :P_obs] = np.concatenate(obs_attr_list, axis=1)
        cand_sketch[:, :P_obs] = np.concatenate(obs_sk_list, axis=1)

    for j, item in enumerate(chosen_abs):
        col = P_obs + j
        mz_v = item["mz"]
        pmz_v = item["pmz"]
        peak_mz[col] = np.float32(mz_v)
        peak_feat[col, 0] = np.float32(np.clip(mz_v / pmz_v, 0.0, 2.0))
        peak_feat[col, 1] = np.float32(np.clip((pmz_v - mz_v) / pmz_v, -1.0, 2.0))
        peak_feat[col, 2] = 0.0  # I_obs == 0
        peak_feat[col, 3] = 0.0
        peak_feat[col, 4] = np.float32(item["ce_val"])
        peak_feat[col, 5] = np.float32(item["has_ce_f"])
        peak_feat[col, 6] = 1.0  # is_absent_col == 1
        peak_feat[col, 7] = np.float32(item["scan_frac"])
        s_i = item["s_idx"]
        feat_surv = float(per_scan_surv[s_i]) if s_i < len(per_scan_surv) else 0.0
        peak_feat[col, 8] = np.float32(pmz_v / 1000.0)
        peak_feat[col, 9] = np.float32(math.log(pmz_v / 300.0))
        peak_feat[col, 10] = np.float32(feat_surv)
        peak_feat[col, 11] = np.float32(math.log1p(abs(mz_v - pmz_v) / max(pmz_v, 1.0) * 1e4) / 10.0)
        peak_feat[col, 12] = np.float32(np.clip((mz_v - per_scan_min_obs_mz[s_i]) / pmz_v, -2.0, 2.0))
        peak_feat[col, 13] = np.float32(math.log1p(per_scan_noise_floor[s_i] * 1e3) / 7.0)
        peak_feat[col, 14] = np.float32(item["was_suppressed"])

        peak_w_safe[col] = 0.0
        peak_adduct[col] = item["adduct_id"]
        peak_instrument[col] = item["instrument_id"]
        peak_ce_norm[col] = np.float32(item["ce_val"])
        peak_has_ce[col] = np.float32(item["has_ce_f"])
        peak_is_absent[col] = True
        peak_scan_id[col] = item["scan_id"]
        peak_scan_pmz[col] = np.float32(pmz_v)

        pp_col = np.clip(item["p_pred"].astype(np.float32), 0.0, 1.0 - 1e-6)
        p_pred[:, col] = pp_col
        # Censored Bernoulli non-observation log-likelihood: log(1 - p_pred)
        ll_abs = np.log1p(-pp_col).astype(np.float32)
        peak_ll[:, col] = ll_abs
        peak_explained[:, col] = 0.0
        peak_llr[:, col] = ll_abs
        peak_matched[:, col] = 0.0
        attrib[:, col, :] = item["attrib"]
        cand_sketch[:, col, :] = item["sketch"]

    # Zero invalid candidate rows cleanly.
    if not np.all(cv):
        inv_c = ~cv
        peak_ll[inv_c] = 0.0
        peak_explained[inv_c] = 0.0
        peak_llr[inv_c] = 0.0
        peak_matched[inv_c] = 0.0
        p_pred[inv_c] = 0.0
        attrib[inv_c] = 0.0
        cand_sketch[inv_c] = 0.0

    # 3. Pack query-retrieved clean-library reference templates.
    bag_pmz = float(scans[0].precursor_mz) if scans else 300.0
    obs_mz_for_tmpl = peak_mz[:P_obs] if P_obs > 0 else np.zeros(0, dtype=np.float32)
    obs_pmz_for_tmpl = peak_scan_pmz[:P_obs] if P_obs > 0 else np.zeros(0, dtype=np.float32)
    tmpl_pack = pack_templates(
        templates,
        query_pmz=bag_pmz,
        query_obs_mz=obs_mz_for_tmpl,
        query_obs_scan_pmz=obs_pmz_for_tmpl,
        max_templates=c_cfg.max_templates,
        max_tmpl_peaks=c_cfg.max_tmpl_peaks,
        sketch_dim=c_cfg.sketch_dim,
        tol_da=c_cfg.tmpl_match_tol_da,
        ppm_tol=c_cfg.tmpl_match_ppm_tol,
    )

    bag: dict[str, Any] = {
        "peak_mz": peak_mz,
        "peak_feat": peak_feat,
        "peak_w_safe": peak_w_safe,
        "peak_adduct": peak_adduct,
        "peak_instrument": peak_instrument,
        "peak_ce_norm": peak_ce_norm,
        "peak_has_ce": peak_has_ce,
        "peak_is_absent": peak_is_absent,
        "peak_scan_id": peak_scan_id,
        "peak_scan_pmz": peak_scan_pmz,
        "peak_valid": peak_valid,
        "peak_ll": peak_ll,
        "peak_explained": peak_explained,
        "peak_llr": peak_llr,
        "peak_matched": peak_matched,
        "p_pred": p_pred,
        "attrib": attrib,
        "cand_sketch": cand_sketch,
        "ll_fwd": ll_fwd_arr,
        "cand_valid": cv,
        "same_formula": sf,
        "target": int(target),
        "n_obs_peaks": int(P_obs),
        "n_absent_peaks": int(P_abs),
        "bag_pmz": float(bag_pmz),
        "precursor_survival": float(bag_precursor_survival),
        **tmpl_pack,
    }
    if cand_phys_feat is not None:
        bag["cand_phys_feat"] = np.asarray(cand_phys_feat, dtype=np.float32)
    if ctx_feat is not None:
        bag["ctx_feat"] = np.asarray(ctx_feat, dtype=np.float32)
    if is_gen is not None:
        bag["is_gen"] = np.asarray(is_gen, dtype=np.bool_)
    return bag


def assign_p_bucket(p_actual: int, p_buckets: Sequence[int]) -> int:
    """Return the smallest static ``P_pad`` bucket ``>= p_actual`` (or the largest bucket)."""
    for bp in p_buckets:
        if p_actual <= int(bp):
            return int(bp)
    return int(p_buckets[-1])


def _as_tensor(x: Any, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def collate_v33_bags(
    bags: Sequence[Mapping[str, Any]],
    *,
    device: torch.device | str | None = None,
    max_peaks: int = DEFAULT_MAX_OBS_PEAKS + DEFAULT_MAX_ABSENT_PEAKS,
    max_obs_peaks: int | None = None,
    max_absent_peaks: int | None = None,
    pad_c: int | None = None,
    pad_p: int | None = None,
    p_buckets: Sequence[int] | None = None,
    drop_absent_peaks: bool = False,
    drop_gen_negatives: bool = False,
    separate_precursor_peak: bool = False,
    precursor_ppm_tol: float = 50.0,
    precursor_min_da: float = 0.05,
    cand_phys_dim: int | None = None,
    ctx_dim: int | None = None,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    max_templates: int = DEFAULT_N_TEMPLATES,
    max_tmpl_peaks: int = DEFAULT_MAX_TMPL_PEAKS,
    pin_memory: bool = False,
) -> dict[str, torch.Tensor]:
    """Collate packed v33 bags into padded batch tensors ready for ``BilateralPairformerV33``."""
    B = len(bags)
    if B == 0:
        raise ValueError("Cannot collate empty bag sequence")

    C_raw = max(1, max(int(b["peak_ll"].shape[0]) for b in bags))
    C_max = max(C_raw, int(pad_c)) if pad_c is not None else C_raw

    # Compute per-bag selected peak indices respecting separate obs/absent caps (never truncating all absent peaks!).
    bag_col_indices: list[torch.Tensor] = []
    P_raw = 1
    for b in bags:
        p_len = int(b["peak_ll"].shape[1])
        abs_b = _as_tensor(b["peak_is_absent"], torch.bool)[:p_len]
        pv_b = _as_tensor(b["peak_valid"], torch.bool)[:p_len]
        obs_idx = torch.nonzero(pv_b & (~abs_b), as_tuple=False).squeeze(-1)
        abs_idx = torch.nonzero(pv_b & abs_b, as_tuple=False).squeeze(-1)
        if drop_absent_peaks:
            abs_idx = abs_idx[:0]
        if max_obs_peaks is not None:
            obs_idx = obs_idx[: int(max_obs_peaks)]
        if max_absent_peaks is not None:
            abs_idx = abs_idx[: int(max_absent_peaks)]
        cols = torch.cat((obs_idx, abs_idx), dim=0)[: int(max_peaks)]
        bag_col_indices.append(cols)
        P_raw = max(P_raw, int(cols.numel()))

    P_cap = min(P_raw, int(max_peaks))
    if pad_p is not None:
        P_max = max(P_cap, int(pad_p))
    elif p_buckets:
        P_max = assign_p_bucket(P_cap, p_buckets)
    else:
        P_max = P_cap

    # Detect optional tensor widths across ALL bags (never just the first bag!).
    has_phys = cand_phys_dim is not None or any(b.get("cand_phys_feat") is not None for b in bags)
    D_phys = (
        int(cand_phys_dim)
        if cand_phys_dim is not None
        else max((int(b["cand_phys_feat"].shape[-1]) for b in bags if b.get("cand_phys_feat") is not None), default=0)
    )
    has_ctx = ctx_dim is not None or any(b.get("ctx_feat") is not None for b in bags)
    D_ctx = (
        int(ctx_dim)
        if ctx_dim is not None
        else max((int(b["ctx_feat"].shape[-1]) for b in bags if b.get("ctx_feat") is not None), default=0)
    )
    tmpl_shapes = [
        (int(b["tmpl_peak_feat"].shape[0]), int(b["tmpl_peak_feat"].shape[1]))
        for b in bags
        if b.get("tmpl_peak_feat") is not None
    ]
    has_tmpl = bool(tmpl_shapes)
    if has_tmpl:
        M_max = min(int(max_templates), max(s[0] for s in tmpl_shapes))
        Pt_max = min(int(max_tmpl_peaks), max(s[1] for s in tmpl_shapes))
    else:
        M_max = int(max_templates)
        Pt_max = int(max_tmpl_peaks)

    out: dict[str, torch.Tensor] = {
        "peak_mz": torch.zeros((B, P_max), dtype=torch.float32),
        "peak_feat": torch.zeros((B, P_max, PEAK_STATIC_DIM), dtype=torch.float32),
        "peak_w_safe": torch.zeros((B, P_max), dtype=torch.float32),
        "peak_adduct": torch.zeros((B, P_max), dtype=torch.long),
        "peak_instrument": torch.zeros((B, P_max), dtype=torch.long),
        "peak_ce_norm": torch.zeros((B, P_max), dtype=torch.float32),
        "peak_has_ce": torch.zeros((B, P_max), dtype=torch.float32),
        "peak_is_absent": torch.zeros((B, P_max), dtype=torch.bool),
        "peak_scan_id": torch.zeros((B, P_max), dtype=torch.long),
        "peak_scan_pmz": torch.zeros((B, P_max), dtype=torch.float32),
        "peak_valid": torch.zeros((B, P_max), dtype=torch.bool),
        "peak_ll": torch.zeros((B, C_max, P_max), dtype=torch.float32),
        "peak_explained": torch.zeros((B, C_max, P_max), dtype=torch.float32),
        "peak_llr": torch.zeros((B, C_max, P_max), dtype=torch.float32),
        "peak_matched": torch.zeros((B, C_max, P_max), dtype=torch.float32),
        "p_pred": torch.zeros((B, C_max, P_max), dtype=torch.float32),
        "attrib": torch.zeros((B, C_max, P_max, ATTRIB_DIM), dtype=torch.float32),
        "cand_sketch": torch.zeros((B, C_max, P_max, int(sketch_dim)), dtype=torch.float32),
        "ll_fwd": torch.zeros((B, C_max), dtype=torch.float32),
        "cand_valid": torch.zeros((B, C_max), dtype=torch.bool),
        "same_formula": torch.zeros((B, C_max, C_max), dtype=torch.bool),
        "target": torch.full((B,), -1, dtype=torch.long),
        "bag_pmz": torch.zeros((B,), dtype=torch.float32),
        "precursor_survival": torch.zeros((B,), dtype=torch.float32),
    }
    if has_phys and D_phys > 0:
        out["cand_phys_feat"] = torch.zeros((B, C_max, D_phys), dtype=torch.float32)
    if has_ctx and D_ctx > 0:
        out["ctx_feat"] = torch.zeros((B, C_max, D_ctx), dtype=torch.float32)
    if has_tmpl and M_max > 0 and Pt_max > 0:
        out["tmpl_peak_feat"] = torch.zeros((B, M_max, Pt_max, TMPL_PEAK_FEAT_DIM), dtype=torch.float32)
        out["tmpl_sketch"] = torch.zeros((B, M_max, Pt_max, int(sketch_dim)), dtype=torch.float32)
        out["tmpl_mz"] = torch.zeros((B, M_max, Pt_max), dtype=torch.float32)
        out["tmpl_dpmz"] = torch.zeros((B, M_max), dtype=torch.float32)
        out["tmpl_pmz"] = torch.zeros((B, M_max), dtype=torch.float32)
        out["tmpl_valid"] = torch.zeros((B, M_max, Pt_max), dtype=torch.bool)

    for i, b in enumerate(bags):
        c_i = int(b["peak_ll"].shape[0])
        cols = bag_col_indices[i]
        p_i = int(cols.numel())
        tgt_i = int(b.get("target", -1))

        cv_i = _as_tensor(b["cand_valid"], torch.bool)[:c_i].clone()
        if drop_gen_negatives and b.get("is_gen") is not None:
            is_gen_i = _as_tensor(b["is_gen"], torch.bool)[:c_i]
            # Strictly mask ALL generated candidates (and drop supervision if target itself was generated)
            # so `--no-gen-negatives` NEVER creates an `is_c3 == 1 => target` shortcut!
            cv_i = cv_i & (~is_gen_i)
            if 0 <= tgt_i < c_i and bool(is_gen_i[tgt_i]):
                tgt_i = -1

        if p_i > 0:
            mz_i = _as_tensor(b["peak_mz"], torch.float32)[cols]
            feat_i = _as_tensor(b["peak_feat"], torch.float32)[cols]
            w_i = _as_tensor(b["peak_w_safe"], torch.float32)[cols].clone()
            abs_i = _as_tensor(b["peak_is_absent"], torch.bool)[cols]
            pv_i = _as_tensor(b["peak_valid"], torch.bool)[cols].clone()
            if drop_absent_peaks:
                pv_i = pv_i & (~abs_i)
            if separate_precursor_peak:
                bag_pmz_i = max(float(b.get("bag_pmz", 300.0)), 1.0)
                prec_tol = max(float(precursor_min_da), float(precursor_ppm_tol) * 1e-6 * bag_pmz_i)
                is_prec = (~abs_i) & ((mz_i - bag_pmz_i).abs() <= prec_tol)
                if bool((pv_i & (~abs_i) & (~is_prec)).any()):
                    pv_i = pv_i & (~is_prec)
                    w_i = torch.where(pv_i & (~abs_i), w_i, torch.zeros_like(w_i))
                    w_sum = float(w_i.sum().item())
                    if w_sum > 0.0:
                        w_i = w_i / w_sum

            out["peak_mz"][i, :p_i] = mz_i
            out["peak_feat"][i, :p_i] = feat_i
            out["peak_w_safe"][i, :p_i] = w_i
            out["peak_adduct"][i, :p_i] = _as_tensor(b["peak_adduct"], torch.long)[cols]
            out["peak_instrument"][i, :p_i] = _as_tensor(b["peak_instrument"], torch.long)[cols]
            out["peak_ce_norm"][i, :p_i] = _as_tensor(b["peak_ce_norm"], torch.float32)[cols]
            out["peak_has_ce"][i, :p_i] = _as_tensor(b["peak_has_ce"], torch.float32)[cols]
            out["peak_is_absent"][i, :p_i] = abs_i
            if b.get("peak_scan_id") is not None:
                out["peak_scan_id"][i, :p_i] = _as_tensor(b["peak_scan_id"], torch.long)[cols]
            if b.get("peak_scan_pmz") is not None:
                out["peak_scan_pmz"][i, :p_i] = _as_tensor(b["peak_scan_pmz"], torch.float32)[cols]
            else:
                out["peak_scan_pmz"][i, :p_i] = feat_i[:, 8] * 1000.0
            out["peak_valid"][i, :p_i] = pv_i

            out["peak_ll"][i, :c_i, :p_i] = _as_tensor(b["peak_ll"], torch.float32)[:c_i, cols]
            out["peak_explained"][i, :c_i, :p_i] = _as_tensor(b["peak_explained"], torch.float32)[:c_i, cols]
            out["peak_llr"][i, :c_i, :p_i] = _as_tensor(b["peak_llr"], torch.float32)[:c_i, cols]
            out["peak_matched"][i, :c_i, :p_i] = _as_tensor(b["peak_matched"], torch.float32)[:c_i, cols]
            out["p_pred"][i, :c_i, :p_i] = _as_tensor(b["p_pred"], torch.float32)[:c_i, cols]
            if b.get("attrib") is not None:
                out["attrib"][i, :c_i, :p_i] = _as_tensor(b["attrib"], torch.float32)[:c_i, cols, :ATTRIB_DIM]
            if b.get("cand_sketch") is not None:
                sk_t = _as_tensor(b["cand_sketch"], torch.float32)[:c_i, cols]
                d_u = min(int(sketch_dim), int(sk_t.shape[-1]))
                out["cand_sketch"][i, :c_i, :p_i, :d_u] = sk_t[:, :, :d_u]

        out["ll_fwd"][i, :c_i] = _as_tensor(b["ll_fwd"], torch.float32)[:c_i]
        out["cand_valid"][i, :c_i] = cv_i
        sf_i = _as_tensor(b["same_formula"], torch.bool)[:c_i, :c_i]
        out["same_formula"][i, :c_i, :c_i] = sf_i & cv_i[:, None] & cv_i[None, :]
        out["target"][i] = tgt_i
        out["bag_pmz"][i] = float(b.get("bag_pmz", 300.0))
        out["precursor_survival"][i] = float(b.get("precursor_survival", 0.0))

        if "cand_phys_feat" in out and b.get("cand_phys_feat") is not None:
            pf = _as_tensor(b["cand_phys_feat"], torch.float32)[:c_i]
            d_u = min(D_phys, int(pf.shape[-1]))
            out["cand_phys_feat"][i, :c_i, :d_u] = pf[:, :d_u]
        if "ctx_feat" in out and b.get("ctx_feat") is not None:
            cf = _as_tensor(b["ctx_feat"], torch.float32)[:c_i]
            d_u = min(D_ctx, int(cf.shape[-1]))
            out["ctx_feat"][i, :c_i, :d_u] = cf[:, :d_u]
        if "tmpl_peak_feat" in out and b.get("tmpl_peak_feat") is not None:
            tf = _as_tensor(b["tmpl_peak_feat"], torch.float32)
            mi = min(M_max, int(tf.shape[0]))
            pti = min(Pt_max, int(tf.shape[1]))
            out["tmpl_peak_feat"][i, :mi, :pti] = tf[:mi, :pti, :TMPL_PEAK_FEAT_DIM]
            if b.get("tmpl_sketch") is not None:
                tsk = _as_tensor(b["tmpl_sketch"], torch.float32)
                d_u = min(int(sketch_dim), int(tsk.shape[-1]))
                out["tmpl_sketch"][i, :mi, :pti, :d_u] = tsk[:mi, :pti, :d_u]
            if b.get("tmpl_mz") is not None:
                out["tmpl_mz"][i, :mi, :pti] = _as_tensor(b["tmpl_mz"], torch.float32)[:mi, :pti]
            if b.get("tmpl_dpmz") is not None:
                out["tmpl_dpmz"][i, :mi] = _as_tensor(b["tmpl_dpmz"], torch.float32)[:mi]
            if b.get("tmpl_pmz") is not None:
                out["tmpl_pmz"][i, :mi] = _as_tensor(b["tmpl_pmz"], torch.float32)[:mi]
            elif b.get("tmpl_dpmz") is not None:
                out["tmpl_pmz"][i, :mi] = float(b.get("bag_pmz", 300.0)) - out["tmpl_dpmz"][i, :mi]
            if b.get("tmpl_valid") is not None:
                out["tmpl_valid"][i, :mi, :pti] = _as_tensor(b["tmpl_valid"], torch.bool)[:mi, :pti]

    if pin_memory and device is not None and torch.device(device).type == "cuda":
        out = {k: v.pin_memory() for k, v in out.items()}
    if device is not None:
        dev = torch.device(device)
        out = {k: v.to(dev, non_blocking=(dev.type == "cuda")) for k, v in out.items()}
    return out
