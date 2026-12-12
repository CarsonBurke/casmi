"""Global-Optimum ``E-v33-full`` Architecture: ``BilateralPairformerV33`` + NorMuon/WSD/EMA + Rule-5 Gates.

Replaces the detached v31/v32 stack with a Protenix/AF3-style unified bilateral pairformer:
1. **Symmetric Bilateral Peak Axis ``P = P_obs ∪ P_pred_absent``** (default ``64 + 64 = 128``,
   configurable e.g. ``128 + 64 = 192``) with Forward-v10 6-ch per-``(c, p)`` posterior attribution
   and exact O(C) rival-relative margins computed in FP32.
2. **CE + Instrument FiLM Conditioning** on the pair state ``(C, P, d)`` using strictly physical
   per-peak ``(ce_norm, has_ce, instrument_id, adduct_id)`` — zero library/catalogue priors.
3. **Learned AF3 Template Cross-Attention Track ``(C, P) <-> (M=8, P_tmpl)``** with posterior-weighted
   fragment + complement sketches, physical peak-shift bias (``dmz=0``, ``dmz=dpmz``, ``is_absent``),
   and a strict zero-initialized residual gate so untrained/missing templates are an exact identity.
4. **True Axial Pairformer Blocks** (Row/Peak attention with bilateral Δm + scan bias, optional
   Column/Candidate attention with same-formula bias, interleaved Template Cross-Attention, and
   SwiGLU FFN with Pre-RMSNorm) using memory-lean grouped SDPA (5D broadcast on CPU, stride-0
   per-bag 4D SDPA on eager CUDA, fused Triton ``flex_attention`` on compiled SM>=8.0) with ZERO
   ``(B, P, H, C, C)`` or ``(B, C, H, P, T)`` float bias materialization.
5. **Three Ablatable Context/Prior Modes**:
   - ``"dual_stream"`` (PRIMARY): Pure-physics Stream A (ZERO ``ctx_feat`` access, exact 0.0
     sensitivity to popularity/DB context) + detached/OOF Stream B context-gated arbitration head
     with unexplained-observed-peak bag summary, strict Rule-5 ``np_likeness == 0`` on ``is_c3 == 1``,
     ``prior_clear_prob`` augmentation, and ``fit_stream_b_only`` OOF cross-fitting mode.
   - ``"context_in_trunk"``: Feeds sanitized ``ctx_feat`` directly into the Pairformer trunk.
   - ``"posthoc_pi_only"``: Pure Stream A only (zero ``ctx_feat``) for downstream Part-5 calibration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention as _flex_attention
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from casmi.optim import Muon, _muon_update, _normuon_update
from casmi.v33.bilateral_packer import (
    ATTRIB_DIM,
    DEFAULT_MAX_ABSENT_PEAKS,
    DEFAULT_MAX_OBS_PEAKS,
    DEFAULT_SKETCH_DIM,
    PEAK_STATIC_DIM,
    TMPL_PEAK_FEAT_DIM,
)
from casmi.v33.cleavage import CleavageExchange, CleavageInput
from casmi.v33.source_odds import CalibratedSource, SourceOdds

# Exact monoisotopic neutral-loss & isotope spacings (Da), including 0.0 for cross-scan alignment.
EXACT_DELTA_M_SPACINGS: tuple[float, ...] = (
    0.000000,    # Same fragment across scans / CEs / adducts
    1.003355,    # 13C isotope spacing
    2.015650,    # H2 (unsaturation / ring)
    14.015650,   # CH2 homologation
    15.023475,   # CH3 radical
    17.026549,   # NH3
    18.010565,   # H2O
    26.015650,   # C2H2
    27.994915,   # CO
    28.031300,   # C2H4
    30.010565,   # CH2O
    32.026215,   # CH3OH
    42.010565,   # C2H2O (ketene / acetyl)
    43.989829,   # CO2
    46.005479,   # CH2O2 (formic acid)
    60.021129,   # C2H4O2 (acetic acid)
    79.956815,   # SO3
    97.976895,   # H3PO4
    132.042259,  # Pentose
    146.057909,  # Deoxyhexose (rhamnose)
    162.052824,  # Hexose (glucose)
    176.032088,  # Glucuronic acid
)

CP_COMP_DIM: int = 15
DETECTION_FEAT_DIM: int = 3    # [p_det, p_det * p_pred, log1p(-p_det * p_pred)]
CAND_SUMMARY_DIM: int = 8      # 4 observed-peak summaries + 4 absent-peak summaries
BAG_UNEXP_DIM: int = 4         # 4 unexplained-observed-peak bag summary channels
STREAM_A_STAT_DIM: int = 10    # [gap_top1, gap_2nd, sf_gap_top1, sf_gap_2nd, margin_all, margin_sf, bag_ent, sf_ent, sf_rank, log_n_sf]
CONTEXT_MODES: tuple[str, ...] = ("dual_stream", "context_in_trunk", "posthoc_pi_only")

_CUDA_FLEX_CAP_CACHE: dict[int, bool] = {}


@torch._dynamo.assume_constant_result
def _cuda_supports_flex_attention(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    ok = _CUDA_FLEX_CAP_CACHE.get(idx)
    if ok is None:
        major, _ = torch.cuda.get_device_capability(idx)
        ok = major >= 8
        _CUDA_FLEX_CAP_CACHE[idx] = ok
    return ok


def _effective_attn_dtype(x: torch.Tensor) -> torch.dtype:
    dev_type = x.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _build_key_pad_bias(key_valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Compact ``(B, 1, 1, L)`` additive key-padding bias with all-masked-row safety."""
    mask_val = -1e4 if dtype == torch.float16 else -1e9
    L = key_valid.shape[-1]
    any_valid = key_valid.any(dim=-1, keepdim=True)
    first_col = torch.arange(L, device=key_valid.device).unsqueeze(0) == 0
    safe_kv = key_valid | (first_col & (~any_valid))
    return torch.where(
        safe_kv[:, None, None, :],
        torch.zeros(1, device=key_valid.device, dtype=dtype),
        torch.full((1,), mask_val, device=key_valid.device, dtype=dtype),
    )


@dataclass(frozen=True)
class BilateralPairformerConfig:
    """Configuration for ``BilateralPairformerV33`` (``E-v33-full``)."""

    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.1
    max_obs_peaks: int = DEFAULT_MAX_OBS_PEAKS
    max_absent_peaks: int = DEFAULT_MAX_ABSENT_PEAKS
    separate_precursor_peak: bool = True
    use_absent_peaks: bool = True
    use_template_track: bool = True
    use_candidate_axis: bool = True
    context_mode: str = "dual_stream"
    sketch_dim: int = DEFAULT_SKETCH_DIM
    attrib_dim: int = ATTRIB_DIM
    frag_post_dim: int = 0
    cand_phys_dim: int = 16
    use_cand_phys: bool = True
    ctx_dim: int = 24
    is_c3_col_idx: int = 0
    np_likeness_col_idx: int = 1
    prior_clear_col_indices: tuple[int, ...] = (2, 3, 4, 5)
    prior_clear_prob: float = 0.5
    n_adducts: int = 32
    d_adduct: int = 8
    n_instruments: int = 16
    d_instrument: int = 8
    dm_rbf_bins: int = 24
    dm_nl_tol_da: float = 0.015
    tmpl_match_tol_da: float = 0.015
    tmpl_match_ppm_tol: float = 20.0
    residual_clip: float = 12.0
    ctx_residual_clip: float = 8.0
    center_output: bool = True
    learn_fwd_scale: bool = False
    grad_checkpoint: bool = False
    source_odds: bool = False
    source_conditioned: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.d_ff < 1:
            raise ValueError(f"d_ff must be >= 1, got {self.d_ff}")
        if self.max_obs_peaks < 1:
            raise ValueError(f"max_obs_peaks must be >= 1, got {self.max_obs_peaks}")
        if self.max_absent_peaks < 0:
            raise ValueError(f"max_absent_peaks must be >= 0, got {self.max_absent_peaks}")
        if self.context_mode not in CONTEXT_MODES:
            raise ValueError(f"context_mode must be one of {CONTEXT_MODES}, got {self.context_mode!r}")
        if (self.source_odds or self.source_conditioned) and self.context_mode != "dual_stream":
            raise ValueError("Source models require dual_stream")
        if self.source_odds and self.source_conditioned:
            raise ValueError("Choose one source model")
        if self.ctx_dim < 1:
            raise ValueError(f"ctx_dim must be >= 1, got {self.ctx_dim}")
        if not (0.0 <= self.prior_clear_prob <= 1.0):
            raise ValueError(f"prior_clear_prob must be in [0, 1], got {self.prior_clear_prob}")
        if self.dm_nl_tol_da <= 0.0 or self.tmpl_match_tol_da <= 0.0:
            raise ValueError("mass tolerances must be strictly positive")
        if self.frag_post_dim < 0:
            raise ValueError(f"frag_post_dim must be >= 0, got {self.frag_post_dim}")

    @property
    def max_peaks(self) -> int:
        return self.max_obs_peaks + (self.max_absent_peaks if self.use_absent_peaks else 0)


# ---------------------------------------------------------------------------
# Exact O(C) & Memory-Bounded Rival-Relative Comparative Primitives (FP32)
# ---------------------------------------------------------------------------


def _loo_max_and_mean(
    x: torch.Tensor, valid: torch.Tensor, n_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(C) leave-one-out max and valid mean along candidate dim 1 on ``x (B, C, D)``."""
    B, C, _ = x.shape
    v = valid[:, :, None]
    if n_valid is None:
        n_valid = valid.sum(dim=1, keepdim=True).unsqueeze(-1)

    x_zero = torch.where(v, x, torch.zeros_like(x))
    mean_all = x_zero.sum(dim=1, keepdim=True) / n_valid.clamp(min=1).float()
    if C == 1:
        return x, mean_all

    neg_inf = torch.full_like(x, -1e9)
    x_masked = torch.where(v, x, neg_inf)
    top2_val, top2_idx = torch.topk(x_masked, k=2, dim=1)
    c_arange = torch.arange(C, device=x.device).view(1, C, 1)
    is_top1 = c_arange == top2_idx[:, 0:1, :]
    loo_max = torch.where(is_top1, top2_val[:, 1:2, :], top2_val[:, 0:1, :])
    has_rival = (n_valid >= 2) & v
    loo_max = torch.where(has_rival, loo_max, x)
    return loo_max, mean_all


def _formula_groups(valid: torch.Tensor, same_formula: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical group id and rival availability are shared across measurements."""
    cv = valid.bool()
    eye = torch.eye(cv.shape[1], device=cv.device, dtype=torch.bool).unsqueeze(0)
    sf_v = (same_formula.bool() | eye) & cv[:, :, None] & cv[:, None, :]
    has_sf_rival = (sf_v.sum(dim=-1, keepdim=True) >= 2) & cv[:, :, None]
    return sf_v.to(torch.int8).argmax(dim=-1), has_sf_rival


def _loo_same_formula_max(
    x: torch.Tensor,
    valid: torch.Tensor,
    same_formula: torch.Tensor,
    groups: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``O(B * C * D)`` LOO max over same-formula rivals via 2-pass ``scatter_reduce_``.

    Zero ``(B, C, C, D)`` allocations (~608x faster and leaner than pairwise expansion at ``C=608``),
    exact even with ties, and strictly candidate-permutation equivariant.
    """
    B, C, D = x.shape
    cv = valid.bool()
    if C == 1:
        return x, torch.zeros((B, 1, 1), device=x.device, dtype=torch.bool)

    gid, has_sf_rival = groups if groups is not None else _formula_groups(cv, same_formula)
    gid_exp = gid.unsqueeze(-1).expand(B, C, D)

    neg_inf = torch.full_like(x, -1e9)
    x_v = torch.where(cv[:, :, None], x, neg_inf)

    # Pass 1: per-group top-1 maximum.
    top1_g = torch.full_like(x, -1e9)
    top1_g.scatter_reduce_(1, gid_exp, x_v, reduce="amax", include_self=True)
    top1_c = top1_g.gather(1, gid_exp)

    # Count how many valid members tie at top-1 in each group.
    is_top1 = cv[:, :, None] & (x_v == top1_c)
    cnt_g = torch.zeros((B, C, D), device=x.device, dtype=torch.int32)
    cnt_g.scatter_add_(1, gid_exp, is_top1.to(torch.int32))
    cnt_c = cnt_g.gather(1, gid_exp)

    # Pass 2: per-group strict second-best (values strictly below top-1).
    x_no_top1 = torch.where(cv[:, :, None] & (~is_top1), x, neg_inf)
    top2_g = torch.full_like(x, -1e9)
    top2_g.scatter_reduce_(1, gid_exp, x_no_top1, reduce="amax", include_self=True)
    top2_c = top2_g.gather(1, gid_exp)

    # Unique argmax member gets top2; all other members (and tied argmaxes) get top1.
    is_unique_top1 = is_top1 & (cnt_c == 1)
    if torch.is_grad_enabled() and x.requires_grad:
        # With m equal maxima, scatter_reduce splits the gradient 1/m,
        # including the candidate being excluded. The correction is zero in
        # value and leaves 1/(m-1) on each tied rival and zero on self.
        tied = is_top1 & (cnt_c > 1)
        correction = (top1_c - x) / (cnt_c - 1).clamp_min(1)
        top1_c = torch.where(tied, top1_c + correction, top1_c)
    sf_max = torch.where(is_unique_top1, top2_c, top1_c)
    sf_max = torch.where(has_sf_rival, sf_max, x)
    return sf_max, has_sf_rival


def compute_bilateral_cp_features(
    peak_ll: torch.Tensor,
    peak_explained: torch.Tensor,
    peak_llr: torch.Tensor,
    peak_matched: torch.Tensor,
    p_pred: torch.Tensor,
    peak_w_safe: torch.Tensor,
    peak_is_absent: torch.Tensor,
    cand_valid: torch.Tensor,
    peak_valid: torch.Tensor,
    same_formula: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly prior-free bilateral per-``(c, p)`` comparative physics features in FP32.

    Returns ``(cp_feat (B, C, P, 15), cand_summary (B, C, 8))`` in FP32.
    """
    with torch.autocast(peak_ll.device.type, enabled=False):
        L = torch.nan_to_num(peak_ll.float(), nan=-20.0, posinf=15.0, neginf=-20.0).clamp(-20.0, 15.0)
        E = torch.nan_to_num(peak_explained.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        llr = torch.nan_to_num(peak_llr.float(), nan=-15.0, posinf=25.0, neginf=-15.0).clamp(-15.0, 25.0)
        M = torch.nan_to_num(peak_matched.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        Pp = torch.nan_to_num(p_pred.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        w = torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        is_abs = peak_is_absent.bool()
        cv = cand_valid.bool()
        pv = peak_valid.bool()
        cp_mask = cv[:, :, None] & pv[:, None, :]

        # Share the membership table across channels. Keep the differentiable
        # comparisons separate to retain the exact summation order at ties.
        groups = _formula_groups(cv, same_formula) if cv.shape[1] > 1 else None
        n_valid = cv.sum(dim=1, keepdim=True).unsqueeze(-1)
        loo_max_L, mean_L = _loo_max_and_mean(L, cv, n_valid)
        sf_max_L, has_sf = _loo_same_formula_max(L, cv, same_formula, groups)
        loo_max_Pp, mean_Pp = _loo_max_and_mean(Pp, cv, n_valid)
        sf_max_Pp, _ = _loo_same_formula_max(Pp, cv, same_formula, groups)
        loo_max_M, _ = _loo_max_and_mean(M, cv, n_valid)
        sf_max_M, _ = _loo_same_formula_max(M, cv, same_formula, groups)

        ll_margin_all = (L - loo_max_L).clamp(-10.0, 10.0)
        ll_delta_mean = (L - mean_L).clamp(-10.0, 10.0)
        ll_margin_sf = torch.where(has_sf, (L - sf_max_L).clamp(-10.0, 10.0), torch.zeros_like(L))

        pp_margin_all = (Pp - loo_max_Pp).clamp(-1.0, 1.0)
        pp_delta_mean = (Pp - mean_Pp).clamp(-1.0, 1.0)
        pp_margin_sf = torch.where(has_sf, (Pp - sf_max_Pp).clamp(-1.0, 1.0), torch.zeros_like(Pp))

        m_margin_all = (M - loo_max_M).clamp(-1.0, 1.0)
        m_margin_sf = torch.where(has_sf, (M - sf_max_M).clamp(-1.0, 1.0), torch.zeros_like(M))

        unexplained = (1.0 - E).clamp(0.0, 1.0)
        abs_f = is_abs[:, None, :].float().expand_as(Pp)

        cp_feat = torch.stack(
            (
                L / 10.0,
                unexplained,
                llr / 10.0,
                M,
                Pp,
                torch.log1p(Pp * 20.0) / 3.0,
                ll_margin_all / 5.0,
                ll_delta_mean / 5.0,
                ll_margin_sf / 5.0,
                pp_margin_all,
                pp_delta_mean,
                pp_margin_sf,
                m_margin_all,
                m_margin_sf,
                abs_f * Pp,
            ),
            dim=-1,
        )
        cp_feat = torch.where(cp_mask.unsqueeze(-1), cp_feat, torch.zeros_like(cp_feat))

        # Observed-peak candidate summary (4 dims).
        obs_mask = cp_mask & (~is_abs[:, None, :])
        w_obs = torch.where(obs_mask, w[:, None, :].expand_as(L), torch.zeros_like(L))
        w_den = w_obs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        s_obs_mall = (w_obs * ll_margin_all).sum(dim=-1, keepdim=True) / (5.0 * w_den)
        s_obs_msf = (w_obs * ll_margin_sf).sum(dim=-1, keepdim=True) / (5.0 * w_den)
        s_obs_unexp = (w_obs * unexplained).sum(dim=-1, keepdim=True) / w_den
        s_obs_match = (w_obs * M).sum(dim=-1, keepdim=True) / w_den

        # Absent-peak candidate summary (4 dims): total predicted absent mass, max predicted absent peak,
        # mean rival excess predicted absent mass, mean sf-rival excess predicted absent mass.
        abs_mask = cp_mask & is_abs[:, None, :]
        abs_cnt = abs_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        pp_abs = torch.where(abs_mask, Pp, torch.zeros_like(Pp))
        s_abs_sum = pp_abs.sum(dim=-1, keepdim=True).clamp(0.0, 10.0) / 2.0
        s_abs_max = pp_abs.amax(dim=-1, keepdim=True) if Pp.shape[-1] > 0 else torch.zeros_like(s_abs_sum)
        s_abs_mall = torch.where(abs_mask, pp_margin_all, torch.zeros_like(Pp)).sum(dim=-1, keepdim=True) / abs_cnt
        s_abs_msf = torch.where(abs_mask, pp_margin_sf, torch.zeros_like(Pp)).sum(dim=-1, keepdim=True) / abs_cnt

        cand_summary = torch.cat(
            (s_obs_mall, s_obs_msf, s_obs_unexp, s_obs_match, s_abs_sum, s_abs_max, s_abs_mall, s_abs_msf),
            dim=-1,
        )
        cand_summary = torch.where(cv.unsqueeze(-1), cand_summary, torch.zeros_like(cand_summary))
        return cp_feat, cand_summary


def compute_bag_unexplained_summary(
    peak_explained: torch.Tensor,
    peak_matched: torch.Tensor,
    peak_w_safe: torch.Tensor,
    peak_feat: torch.Tensor,
    peak_is_absent: torch.Tensor,
    cand_valid: torch.Tensor,
    peak_valid: torch.Tensor,
) -> torch.Tensor:
    """Compute 4 strictly candidate-permutation-invariant unexplained-observed-peak bag summary scalars ``(B, 4)``.

    Quantifies how much of the observed query spectrum NO candidate in the slate can explain,
    calibrating missing-truth / wrong-adduct / C3 uncertainty for Stream B.
    """
    with torch.autocast(peak_explained.device.type, enabled=False):
        E = torch.nan_to_num(peak_explained.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        M = torch.nan_to_num(peak_matched.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        w = torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        i_rel = torch.nan_to_num(peak_feat[..., 2].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        cv = cand_valid.bool()
        obs_pv = peak_valid.bool() & (~peak_is_absent.bool())

        any_c = cv.any(dim=1, keepdim=True)  # (B, 1)
        E_m = torch.where(cv[:, :, None], E, torch.zeros_like(E))
        M_m = torch.where(cv[:, :, None], M, torch.zeros_like(M))
        max_E = E_m.amax(dim=1)  # (B, P)
        max_M = M_m.amax(dim=1)  # (B, P)

        w_obs = torch.where(obs_pv, w, torch.zeros_like(w))
        w_den = w_obs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        unexp_w_frac = (w_obs * (1.0 - max_E)).sum(dim=-1, keepdim=True) / w_den
        unmat_w_frac = (w_obs * (1.0 - max_M)).sum(dim=-1, keepdim=True) / w_den

        obs_f = obs_pv.float()
        obs_cnt = obs_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        unexp_cnt_frac = (obs_f * (max_E < 0.5).float()).sum(dim=-1, keepdim=True) / obs_cnt

        hi_obs = obs_pv & (i_rel >= 0.05)
        hi_f = hi_obs.float()
        hi_cnt = hi_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        has_hi = hi_obs.any(dim=-1, keepdim=True)
        unexp_hi_frac = torch.where(
            has_hi,
            (hi_f * (max_E < 0.5).float()).sum(dim=-1, keepdim=True) / hi_cnt,
            unexp_cnt_frac,
        )

        out = torch.cat((unexp_w_frac, unmat_w_frac, unexp_cnt_frac, unexp_hi_frac), dim=-1)
        has_obs = obs_pv.any(dim=-1, keepdim=True) & any_c
        return torch.where(has_obs, out.clamp(0.0, 1.0), torch.zeros_like(out))


def compute_comparative_cand_features(
    feat: torch.Tensor | None,
    cand_valid: torch.Tensor,
    same_formula: torch.Tensor,
    target_dim: int,
    *,
    clip_val: float = 10.0,
) -> torch.Tensor:
    """Compute ``[raw_clamped, all_rival_loo_margin, sf_rival_loo_margin]`` ``(B, C, 3 * target_dim)`` in FP32."""
    B, C = cand_valid.shape
    D = int(target_dim)
    dev = cand_valid.device
    if feat is None:
        return torch.zeros((B, C, D * 3), device=dev, dtype=torch.float32)

    with torch.autocast(dev.type, enabled=False):
        x = torch.nan_to_num(feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
        d_in = int(x.shape[-1])
        if d_in < D:
            x = torch.cat((x, torch.zeros((B, C, D - d_in), device=dev, dtype=torch.float32)), dim=-1)
        elif d_in > D:
            x = x[..., :D]
        x = x.clamp(-float(clip_val), float(clip_val))
        cv = cand_valid.bool()
        loo_all, _ = _loo_max_and_mean(x, cv)
        loo_sf, has_sf = _loo_same_formula_max(x, cv, same_formula)
        m_all = (x - loo_all).clamp(-float(clip_val), float(clip_val))
        m_sf = torch.where(has_sf, (x - loo_sf).clamp(-float(clip_val), float(clip_val)), torch.zeros_like(x))
        out = torch.cat((x, m_all, m_sf), dim=-1)
        return torch.where(cv.unsqueeze(-1), out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# Architectural Building Blocks
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    """Pre-RMSNorm SwiGLU FFN with fused gate+up projection (``blocks=2`` friendly for NorMuon)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        return self.drop(self.w_down(self.drop(F.silu(gate) * up)))


class CEInstrumentFiLM(nn.Module):
    """Strictly physical per-peak CE + Instrument + Adduct FiLM conditioning on ``(B, C, P, D)``.

    Zero library/catalogue priors. Zero-initialized output so step-0 is an exact identity.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_instruments: int = 16,
        d_instrument: int = 8,
        n_adducts: int = 32,
        d_adduct: int = 8,
        n_freqs: int = 6,
    ) -> None:
        super().__init__()
        self.n_instruments = int(n_instruments)
        self.n_adducts = int(n_adducts)
        self.inst_emb = nn.Embedding(self.n_instruments, int(d_instrument))
        self.adduct_emb = nn.Embedding(self.n_adducts, int(d_adduct))
        self.register_buffer("freqs", torch.exp(torch.linspace(0.0, math.log(32.0), n_freqs)), persistent=False)
        in_dim = 2 + 2 * n_freqs + int(d_instrument) + int(d_adduct)
        self.fc1 = nn.Linear(in_dim, d_model)
        self.norm = nn.RMSNorm(d_model)
        self.fc2 = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        ce_norm: torch.Tensor,
        has_ce: torch.Tensor,
        instrument_id: torch.Tensor,
        adduct_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(gamma, beta)`` each of shape ``(B, 1, P, D)``."""
        with torch.autocast(ce_norm.device.type, enabled=False):
            ce = torch.nan_to_num(ce_norm.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 5.0)
            hce = torch.nan_to_num(has_ce.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            ang = ce.unsqueeze(-1) * (self.freqs * math.pi)
            ce_feat = torch.cat(
                (ce.unsqueeze(-1), hce.unsqueeze(-1), torch.sin(ang), torch.cos(ang)),
                dim=-1,
            )
        inst = self.inst_emb(instrument_id.long().clamp(0, self.n_instruments - 1))
        add = self.adduct_emb(adduct_id.long().clamp(0, self.n_adducts - 1))
        x = torch.cat((ce_feat.to(inst.dtype), inst, add), dim=-1)
        gb = self.fc2(F.gelu(self.norm(self.fc1(x))))
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma.unsqueeze(1), beta.unsqueeze(1)


class PeakDetectionHead(nn.Module):
    """Learned peak-occupancy probability ``p_occ(c, p) in (0, 1)`` with NO ``* p_pred`` multiplicative cap.

    Strictly physical (ZERO library/catalogue priors): reads per-peak acquisition context
    ``(mz_rel, nl_rel, ce_norm, has_ce, pmz_scaled, log_pmz, prec_prox_ppm, scan_min_obs_margin,
    scan_noise_floor, was_denoised_suppressed, instrument_emb)`` PLUS candidate-dependent predicted
    intensity ``(p_pred, log(p_pred + 1e-6)/10, log1p(p_pred * 20)/3)`` as MLP inputs (never a
    multiplicative ceiling!) and directly predicts occupancy probability ``p_occ = sigmoid(occ_logits)``
    alongside uncapped absence log-likelihood ``absent_log_1m_p = log1p(-p_occ)``.
    """

    def __init__(self, n_instruments: int = 16, d_instrument: int = 8, hidden: int = 32) -> None:
        super().__init__()
        self.n_instruments = int(n_instruments)
        self.inst_emb = nn.Embedding(self.n_instruments, int(d_instrument))
        # 10 static detection cols + d_instrument + 3 candidate intensity inputs (p_pred, log(p_pred+1e-6), log1p(20*p_pred))
        in_dim = 10 + int(d_instrument) + 3
        self.fc1 = nn.Linear(in_dim, hidden)
        self.norm = nn.RMSNorm(hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward_with_logits(
        self,
        peak_feat: torch.Tensor,        # (B, P, PEAK_STATIC_DIM)
        peak_instrument: torch.Tensor,  # (B, P)
        p_pred: torch.Tensor,           # (B, C, P)
        cp_mask: torch.Tensor,          # (B, C, P)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(det_feat (B,C,P,3), occ_logits (B,C,P), p_occ (B,C,P), absent_log_1m_p (B,C,P))`` in FP32."""
        B, C, P = p_pred.shape
        with torch.autocast(p_pred.device.type, enabled=False):
            pf = torch.nan_to_num(peak_feat.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-20.0, 20.0)
            # Extract physical detection context columns (pad gracefully if a legacy 10-col tensor is passed).
            if pf.shape[-1] < PEAK_STATIC_DIM:
                pf = torch.cat(
                    (pf, torch.zeros((B, P, PEAK_STATIC_DIM - pf.shape[-1]), device=pf.device, dtype=torch.float32)),
                    dim=-1,
                )
            det_cols = torch.stack(
                (
                    pf[..., 0],   # mz_rel
                    pf[..., 1],   # nl_rel
                    pf[..., 4],   # ce_norm
                    pf[..., 5],   # has_ce
                    pf[..., 8],   # pmz / 1000
                    pf[..., 9],   # log(pmz / 300)
                    pf[..., 11],  # ppm-scale precursor proximity
                    pf[..., 12],  # (mz - scan_min_obs_mz) / pmz
                    pf[..., 13],  # log1p(scan_noise_floor * 1e3) / 7
                    pf[..., 14],  # was_denoised_suppressed
                ),
                dim=-1,
            )  # (B, P, 10)
            inst = self.inst_emb(peak_instrument.long().clamp(0, self.n_instruments - 1)).float()  # (B, P, d_inst)
            p_ctx = torch.cat((det_cols, inst), dim=-1)[:, None, :, :].expand(B, C, P, -1)

            pp = torch.nan_to_num(p_pred.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0 - 1e-6)
            log_pp = torch.log(pp + 1e-6) / 10.0
            log1p_pp = torch.log1p(pp * 20.0) / 3.0
            cand_int = torch.stack((pp, log_pp, log1p_pp), dim=-1)  # (B, C, P, 3)

            x = torch.cat((p_ctx, cand_int), dim=-1)
            occ_logits = self.fc2(F.gelu(self.norm(self.fc1(x)))).squeeze(-1)  # (B, C, P)
            p_occ = torch.sigmoid(occ_logits)
            absent_log_1m_p = torch.log1p(-p_occ.clamp(max=1.0 - 1e-5))
            log_p_occ = torch.log(p_occ.clamp(min=1e-5))
            out = torch.stack((p_occ, absent_log_1m_p / 5.0, log_p_occ / 5.0), dim=-1)
            m = cp_mask.bool()
            det_feat = torch.where(m.unsqueeze(-1), out, torch.zeros_like(out))
            occ_logits_m = torch.where(m, occ_logits, torch.zeros_like(occ_logits))
            p_occ_m = torch.where(m, p_occ, torch.zeros_like(p_occ))
            absent_log_1m_p_m = torch.where(m, absent_log_1m_p, torch.zeros_like(absent_log_1m_p))
            return det_feat, occ_logits_m, p_occ_m, absent_log_1m_p_m

    def forward(
        self,
        peak_feat: torch.Tensor,        # (B, P, PEAK_STATIC_DIM)
        peak_instrument: torch.Tensor,  # (B, P)
        p_pred: torch.Tensor,           # (B, C, P)
        cp_mask: torch.Tensor,          # (B, C, P)
    ) -> torch.Tensor:
        """Return ``(B, C, P, 3)`` FP32 learned occupancy features ``[p_occ, log(1-p_occ)/5, log(p_occ)/5]``."""
        det_feat, _, _, _ = self.forward_with_logits(peak_feat, peak_instrument, p_pred, cp_mask)
        return det_feat


class BilateralDeltaMPairBias(nn.Module):
    """Pairwise bilateral ``Δm = m_p - m_q`` + ``is_absent`` + ``same_scan`` attention bias ``(B, H, P, P)``."""

    def __init__(self, n_heads: int, *, rbf_bins: int = 24, nl_tol_da: float = 0.015) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.rbf_bins = int(rbf_bins)
        self.nl_tol_da = float(nl_tol_da)

        centers = torch.linspace(0.0, math.log1p(500.0), self.rbf_bins, dtype=torch.float32)
        step = float(centers[1] - centers[0]) if self.rbf_bins > 1 else 1.0
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.register_buffer("rbf_inv_2var", torch.tensor(0.5 / (step * step), dtype=torch.float32), persistent=False)
        self.register_buffer("nl_masses", torch.tensor(EXACT_DELTA_M_SPACINGS, dtype=torch.float32), persistent=False)

        # rbf_bins + 22 NL detectors + sign_dm + 4 bilateral pair types + same_scan = +6
        in_dim = self.rbf_bins + len(EXACT_DELTA_M_SPACINGS) + 6
        hidden = max(32, self.n_heads * 8)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, self.n_heads)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_is_absent: torch.Tensor,
        peak_valid: torch.Tensor,
        peak_scan_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.autocast(peak_mz.device.type, enabled=False):
            mz = torch.nan_to_num(peak_mz.float(), nan=0.0, posinf=0.0, neginf=0.0)
            dm = mz[:, :, None] - mz[:, None, :]
            abs_dm = dm.abs()
            sign_dm = torch.tanh(dm * 2.0).unsqueeze(-1)
            log_dm = torch.log1p(abs_dm.clamp(max=2000.0)).unsqueeze(-1)
            rbf = torch.exp(-((log_dm - self.rbf_centers) ** 2) * self.rbf_inv_2var)

            nl_diff = (abs_dm.unsqueeze(-1) - self.nl_masses) / self.nl_tol_da
            nl_det = torch.exp(-0.5 * (nl_diff.clamp(-12.0, 12.0) ** 2))

            abs_i = peak_is_absent.bool()
            obs_i = ~abs_i
            oo = (obs_i[:, :, None] & obs_i[:, None, :]).float().unsqueeze(-1)
            oa = (obs_i[:, :, None] & abs_i[:, None, :]).float().unsqueeze(-1)
            ao = (abs_i[:, :, None] & obs_i[:, None, :]).float().unsqueeze(-1)
            aa = (abs_i[:, :, None] & abs_i[:, None, :]).float().unsqueeze(-1)

            if peak_scan_id is not None:
                same_sc = (peak_scan_id[:, :, None] == peak_scan_id[:, None, :]).float().unsqueeze(-1)
            else:
                same_sc = torch.ones_like(oo)

            pair_feat = torch.cat((rbf, nl_det, sign_dm, oo, oa, ao, aa, same_sc), dim=-1)
            pair_mask = peak_valid[:, :, None] & peak_valid[:, None, :]
            bias = self.fc2(F.gelu(self.fc1(pair_feat)))
            bias = torch.where(pair_mask.unsqueeze(-1), bias, torch.zeros_like(bias))
            return bias.permute(0, 3, 1, 2).contiguous()


class TemplateMatchBias(nn.Module):
    """Bag-level physical peak-shift bias ``(B, H, P, T)`` between bilateral query peaks and ``M*P_tmpl`` template peaks.

    Computed ONCE per bag before the ``L`` Pairformer layers and broadcast across all ``C`` candidates.
    """

    def __init__(self, n_heads: int, *, tol_da: float = 0.015, ppm_tol: float = 20.0) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.tol_da = float(tol_da)
        self.ppm_tol = float(ppm_tol)
        # Features: [unshifted_gauss, shifted_gauss, log_abs_dmz, log_abs_shift_dmz, is_absent_q, sign_dmz]
        self.fc1 = nn.Linear(6, max(24, self.n_heads * 6))
        self.fc2 = nn.Linear(max(24, self.n_heads * 6), self.n_heads)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        peak_mz: torch.Tensor,                      # (B, P)
        peak_is_absent: torch.Tensor,               # (B, P)
        peak_valid: torch.Tensor,                   # (B, P)
        tmpl_mz: torch.Tensor,                      # (B, M, Pt)
        tmpl_dpmz: torch.Tensor | None,             # (B, M) legacy scalar shift fallback
        tmpl_valid: torch.Tensor,                   # (B, M, Pt)
        *,
        peak_scan_pmz: torch.Tensor | None = None,  # (B, P) per-peak scan precursor m/z
        tmpl_pmz: torch.Tensor | None = None,       # (B, M) per-template precursor m/z
    ) -> torch.Tensor:
        B, M, Pt = tmpl_mz.shape
        P = int(peak_mz.shape[1])
        T = M * Pt
        with torch.autocast(peak_mz.device.type, enabled=False):
            qmz = torch.nan_to_num(peak_mz.float(), nan=0.0)[:, :, None]  # (B, P, 1)
            tmz = torch.nan_to_num(tmpl_mz.float(), nan=0.0).reshape(B, 1, T)  # (B, 1, T)
            if (
                peak_scan_pmz is not None
                and tmpl_pmz is not None
                and int(peak_scan_pmz.shape[1]) == P
                and int(tmpl_pmz.shape[1]) == M
            ):
                # Per-scan shift dpmz(b, p, m) = peak_scan_pmz(b, p) - tmpl_pmz(b, m).
                # Simultaneously aligns shifted product peaks qmz - (tmz + dpmz) AND neutral losses (nl_t - nl_q)!
                q_pmz = torch.nan_to_num(peak_scan_pmz.float(), nan=0.0)
                t_pmz = torch.nan_to_num(tmpl_pmz.float(), nan=0.0)
                dpmz_pm = q_pmz.unsqueeze(-1) - t_pmz.unsqueeze(1)  # (B, P, M)
                tdpmz = dpmz_pm.unsqueeze(-1).expand(B, P, M, Pt).reshape(B, P, T)
            elif tmpl_dpmz is not None:
                tdpmz = torch.nan_to_num(tmpl_dpmz.float(), nan=0.0).unsqueeze(-1).expand(B, M, Pt).reshape(B, 1, T)
            else:
                tdpmz = torch.zeros((B, 1, T), device=qmz.device, dtype=torch.float32)
            tv = tmpl_valid.bool().reshape(B, 1, T)
            pv = peak_valid.bool()[:, :, None]

            tol = torch.clamp(qmz.abs() * (self.ppm_tol * 1e-6), min=self.tol_da)
            dm0 = qmz - tmz
            dm_sh = qmz - (tmz + tdpmz)

            g0 = torch.exp(-0.5 * (dm0 / tol).clamp(-12.0, 12.0).square())
            has_shift = (tdpmz.abs() >= 0.05).float()
            g_sh = has_shift * torch.exp(-0.5 * (dm_sh / tol).clamp(-12.0, 12.0).square())

            log_dm0 = torch.log1p(dm0.abs().clamp(max=2000.0)) / 5.0
            log_dm_sh = torch.log1p(dm_sh.abs().clamp(max=2000.0)) / 5.0
            is_abs = peak_is_absent.bool()[:, :, None].float().expand_as(dm0)
            sign_dm0 = torch.tanh(dm0 * 2.0)

            feat = torch.stack((g0, g_sh, log_dm0, log_dm_sh, is_abs, sign_dm0), dim=-1)
            bias = self.fc2(F.gelu(self.fc1(feat)))
            valid_pair = pv & tv
            bias = torch.where(valid_pair.unsqueeze(-1), bias, torch.zeros_like(bias))
            return bias.permute(0, 3, 1, 2).contiguous()


class _GroupedAxialAttention(nn.Module):
    """Memory-lean Pre-RMSNorm grouped axial self-attention on ``(B, G, L, D)`` with compact ``(B, H, L, L)`` bias.

    Never materializes the ``G``-expanded ``(B*G, H, L, L)`` bias tensor:
      - Compiled Ampere+ CUDA (SM >= 8.0, power-of-2 ``head_dim >= 16``): fused Triton ``flex_attention``.
      - Eager CUDA or non-Flex CUDA: per-bag 4D SDPA with zero-copy stride-0 ``expand(G, H, L, L)``.
      - CPU: 5D broadcast ``F.scaled_dot_product_attention`` with ``total_bias.unsqueeze(1)``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.norm = nn.RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, total_bias: torch.Tensor) -> torch.Tensor:
        B, G, L, D = x.shape
        H = self.n_heads
        Dh = self.head_dim
        h = self.norm(x)
        dp = self.dropout if self.training else 0.0

        if (
            torch.compiler.is_compiling()
            and self.training
            and torch.is_grad_enabled()
            and h.is_cuda
            and _cuda_supports_flex_attention(h.device)
            and Dh >= 16
            and (Dh & (Dh - 1)) == 0
        ):
            qkv = self.qkv(h).reshape(B * G, L, 3, H, Dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias_d = total_bias.to(q.dtype)

            def _score_mod(score, b, h_idx, q_idx, kv_idx):
                return score + bias_d[b // G, h_idx, q_idx, kv_idx]

            out = _flex_attention(q, k, v, score_mod=_score_mod)
            out = out.transpose(1, 2).reshape(B, G, L, D)
        elif h.is_cuda:
            qkv = self.qkv(h).reshape(B, G, L, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias_d = total_bias.to(q.dtype)
            if B == 1:
                out = F.scaled_dot_product_attention(
                    q[0], k[0], v[0], attn_mask=bias_d.expand(G, H, L, L), dropout_p=dp
                ).unsqueeze(0)
            else:
                outs = [
                    F.scaled_dot_product_attention(
                        q[bi], k[bi], v[bi], attn_mask=bias_d[bi : bi + 1].expand(G, H, L, L), dropout_p=dp
                    )
                    for bi in range(B)
                ]
                out = torch.stack(outs, dim=0)
            out = out.transpose(2, 3).reshape(B, G, L, D)
        else:
            qkv = self.qkv(h).reshape(B, G, L, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias_d = total_bias.to(q.dtype).unsqueeze(1)  # (B, 1, H, L, L)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias_d, dropout_p=dp)
            out = out.transpose(2, 3).reshape(B, G, L, D)

        return x + self.drop(self.proj(out))


class TemplateCrossAttention(nn.Module):
    """AF3 TemplatePairStack-style cross-attention ``(C, P) <-> (M, P_tmpl)`` with zero-init residual gate.

    - Projects template K/V ONCE per bag ``(B, H, T, Dh)`` and shares across all ``C`` candidates via
      zero-copy stride-0 expand (ZERO ``(B, C, H, P, T)`` materialization!).
    - Incorporates candidate posterior-weighted fragment + complement sketch directly into queries.
    - Strictly zero-initialized ``res_gate`` guarantees untrained/missing templates add exact ``0.0``.
    """

    def __init__(self, d_model: int, n_heads: int, sketch_dim: int = DEFAULT_SKETCH_DIM, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.sketch_dim = int(sketch_dim)
        self.dropout = float(dropout)

        self.q_norm = nn.RMSNorm(self.d_model)
        self.kv_norm = nn.RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.sketch_q_proj = nn.Linear(self.sketch_dim, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()
        # Strict zero-init residual gate: tanh(0) == 0 -> exact identity at init!
        self.res_gate = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,                        # (B, C, P, D)
        tmpl_h: torch.Tensor,                   # (B, T, D)
        tmpl_total_bias: torch.Tensor,          # (B, H, P, T)
        has_any_tmpl: torch.Tensor,             # (B,) bool
        cand_sketch: torch.Tensor | None = None,  # (B, C, P, D_sketch)
    ) -> torch.Tensor:
        B, C, P, D = h.shape
        T = tmpl_h.shape[1]
        if T == 0:
            return h
        H = self.n_heads
        Dh = self.head_dim
        dp = self.dropout if self.training else 0.0

        q_in = self.q_proj(self.q_norm(h))
        if cand_sketch is not None:
            sk = torch.nan_to_num(cand_sketch.to(q_in.dtype), nan=0.0, posinf=0.0, neginf=0.0)
            q_in = q_in + self.sketch_q_proj(sk)
        q = q_in.reshape(B, C, P, H, Dh).permute(0, 1, 3, 2, 4)  # (B, C, H, P, Dh)

        kv = self.kv_proj(self.kv_norm(tmpl_h)).reshape(B, T, 2, H, Dh).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, H, T, Dh)
        bias_d = tmpl_total_bias.to(q.dtype)  # (B, H, P, T)

        if (
            torch.compiler.is_compiling()
            and self.training
            and torch.is_grad_enabled()
            and h.is_cuda
            and _cuda_supports_flex_attention(h.device)
            and Dh >= 16
            and (Dh & (Dh - 1)) == 0
        ):
            q_flat = q.reshape(B * C, H, P, Dh)
            k_exp = k.unsqueeze(1).expand(B, C, H, T, Dh).reshape(B * C, H, T, Dh)
            v_exp = v.unsqueeze(1).expand(B, C, H, T, Dh).reshape(B * C, H, T, Dh)

            def _tmpl_score_mod(score, b, h_idx, q_idx, kv_idx):
                return score + bias_d[b // C, h_idx, q_idx, kv_idx]

            out = _flex_attention(q_flat, k_exp, v_exp, score_mod=_tmpl_score_mod)
            out = out.transpose(1, 2).reshape(B, C, P, D)
        elif h.is_cuda:
            if B == 1:
                out = F.scaled_dot_product_attention(
                    q[0],
                    k.expand(C, H, T, Dh),
                    v.expand(C, H, T, Dh),
                    attn_mask=bias_d.expand(C, H, P, T),
                    dropout_p=dp,
                ).unsqueeze(0)
            else:
                outs = [
                    F.scaled_dot_product_attention(
                        q[bi],
                        k[bi : bi + 1].expand(C, H, T, Dh),
                        v[bi : bi + 1].expand(C, H, T, Dh),
                        attn_mask=bias_d[bi : bi + 1].expand(C, H, P, T),
                        dropout_p=dp,
                    )
                    for bi in range(B)
                ]
                out = torch.stack(outs, dim=0)
            out = out.transpose(2, 3).reshape(B, C, P, D)
        else:
            out = F.scaled_dot_product_attention(
                q,
                k.unsqueeze(1).expand(B, C, H, T, Dh),
                v.unsqueeze(1).expand(B, C, H, T, Dh),
                attn_mask=bias_d.unsqueeze(1),
                dropout_p=dp,
            )
            out = out.transpose(2, 3).reshape(B, C, P, D)

        delta = self.drop(self.out_proj(out))
        delta = torch.where(has_any_tmpl[:, None, None, None], delta, torch.zeros_like(delta))
        gate = torch.tanh(self.res_gate).to(h.dtype).view(1, 1, 1, D)
        return h + gate * delta


class BilateralPairformerBlock(nn.Module):
    """One Axial Pairformer layer: Row(Peak) Attn -> optional Col(Candidate) Attn -> optional Template Cross-Attn -> SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        dropout: float = 0.1,
        use_candidate_axis: bool = True,
        use_template_track: bool = True,
        sketch_dim: int = DEFAULT_SKETCH_DIM,
    ) -> None:
        super().__init__()
        self.use_candidate_axis = bool(use_candidate_axis)
        self.use_template_track = bool(use_template_track)
        self.n_heads = int(n_heads)

        self.peak_attn = _GroupedAxialAttention(d_model, n_heads, dropout=dropout)
        if self.use_candidate_axis:
            self.cand_attn: _GroupedAxialAttention | None = _GroupedAxialAttention(d_model, n_heads, dropout=dropout)
            self.same_formula_bias: nn.Parameter | None = nn.Parameter(torch.zeros(n_heads))
        else:
            self.cand_attn = None
            self.same_formula_bias = None

        if self.use_template_track:
            self.tmpl_attn: TemplateCrossAttention | None = TemplateCrossAttention(
                d_model, n_heads, sketch_dim=sketch_dim, dropout=dropout
            )
        else:
            self.tmpl_attn = None

        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        h: torch.Tensor,
        *,
        dm_total: torch.Tensor,
        cand_pad_bias: torch.Tensor,
        sf_float: torch.Tensor,
        cp_mask: torch.Tensor,
        tmpl_h: torch.Tensor | None = None,
        tmpl_total_bias: torch.Tensor | None = None,
        has_any_tmpl: torch.Tensor | None = None,
        cand_sketch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1. Row Attention along P = P_obs ∪ P_pred_absent for each candidate c.
        h = self.peak_attn(h, dm_total)

        # 2. Column Attention along C across full candidate union for each peak p.
        if self.cand_attn is not None and self.same_formula_bias is not None:
            dt = _effective_attn_dtype(h)
            sf_total = sf_float * self.same_formula_bias.to(dt).view(1, self.n_heads, 1, 1) + cand_pad_bias
            hc = self.cand_attn(h.permute(0, 2, 1, 3), sf_total)
            h = hc.permute(0, 2, 1, 3)

        # 3. Interleaved AF3 Template Cross-Attention (C, P) <-> (M, P_tmpl).
        if (
            self.tmpl_attn is not None
            and tmpl_h is not None
            and tmpl_total_bias is not None
            and has_any_tmpl is not None
        ):
            h = self.tmpl_attn(h, tmpl_h, tmpl_total_bias, has_any_tmpl, cand_sketch=cand_sketch)

        # 4. SwiGLU FFN + strict invalid-cell zeroing.
        h = h + self.ffn(h)
        return torch.where(cp_mask.unsqueeze(-1), h, torch.zeros_like(h))


# ---------------------------------------------------------------------------
# Stream B: Context-Gated Arbitration Head (Detached / Cross-Fitted OOF)
# ---------------------------------------------------------------------------


def _make_prior_clear_mask(ctx_dim: int, prior_clear_col_indices: Sequence[int]) -> torch.Tensor:
    mask = torch.zeros(int(ctx_dim), dtype=torch.bool)
    for col in prior_clear_col_indices:
        ci = int(col)
        if 0 <= ci < int(ctx_dim):
            mask[ci] = True
    return mask


def sanitize_context_features(
    ctx_feat: torch.Tensor | None,
    cand_valid: torch.Tensor,
    *,
    ctx_dim: int,
    is_c3_col_idx: int = 0,
    np_likeness_col_idx: int = 1,
    prior_clear_col_indices: Sequence[int] = (2, 3, 4, 5),
    prior_clear_mask: torch.Tensor | None = None,
    prior_clear_prob: float = 0.0,
    clear_priors: bool = False,
    training: bool = False,
) -> torch.Tensor:
    """Sanitize candidate context features in FP32 with strict Rule-5 & graph-break-free prior-clearing.

    1. Enforces **Rule-5 ``np_likeness == 0`` on ``is_c3 == 1``** unconditionally.
    2. Feeds ALL continuous ``c1_*`` channels with ZERO hand cosine gate.
    3. Graph-break-free ``torch.where`` prior clearing (zero GPU->CPU syncs!).
    """
    B, C = cand_valid.shape
    D = int(ctx_dim)
    dev = cand_valid.device
    if ctx_feat is None:
        return torch.zeros((B, C, D), device=dev, dtype=torch.float32)

    with torch.autocast(dev.type, enabled=False):
        x = torch.nan_to_num(ctx_feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
        d_in = int(x.shape[-1])
        if d_in < D:
            x = torch.cat((x, torch.zeros((B, C, D - d_in), device=dev, dtype=torch.float32)), dim=-1)
        elif d_in > D:
            x = x[..., :D]
        x = x.clamp(-20.0, 20.0)

        # Strict Rule-5: np_likeness MUST be identically 0.0 on is_c3 == 1 (out-of-place, compile-safe!).
        if 0 <= is_c3_col_idx < D and 0 <= np_likeness_col_idx < D:
            is_c3 = x[..., is_c3_col_idx] > 0.5
            np_col = torch.arange(D, device=dev) == int(np_likeness_col_idx)
            x = torch.where(is_c3.unsqueeze(-1) & np_col.view(1, 1, D), torch.zeros_like(x), x)

        # Graph-break-free prior clearing using pre-registered mask buffer (NO .any() GPU->CPU sync!).
        col_mask = (
            prior_clear_mask.to(device=dev, dtype=torch.bool)
            if prior_clear_mask is not None
            else _make_prior_clear_mask(D, prior_clear_col_indices).to(device=dev)
        )
        if clear_priors:
            x = torch.where(col_mask.view(1, 1, D), torch.zeros_like(x), x)
        elif training and prior_clear_prob > 0.0:
            drop_bag = torch.rand((B, 1, 1), device=dev) < float(prior_clear_prob)
            x = torch.where(drop_bag & col_mask.view(1, 1, D), torch.zeros_like(x), x)

        return torch.where(cand_valid.bool().unsqueeze(-1), x, torch.zeros_like(x))


def compute_stream_a_summary_stats(
    ll_phys: torch.Tensor,
    cand_valid: torch.Tensor,
    same_formula: torch.Tensor,
) -> torch.Tensor:
    """Compute 10 strictly permutation-equivariant physics-sharpness stats ``(B, C, 10)`` from detached ``ll_phys``.

    Uses ``O(B * C)`` ``scatter_reduce_`` for all per-formula-group maxima, second-best, LOO margin,
    and group softmax entropy (avoiding redundant ``(B, C, C)`` FP32 materialization).
    """
    with torch.autocast(ll_phys.device.type, enabled=False):
        ll = torch.nan_to_num(ll_phys.float(), nan=0.0, posinf=50.0, neginf=-50.0)
        cv = cand_valid.bool()
        B, C = ll.shape

        loo_max, _ = _loo_max_and_mean(ll.unsqueeze(-1), cv)
        loo_max = loo_max.squeeze(-1)
        margin_all = (ll - loo_max).clamp(-20.0, 20.0) / 5.0

        # Bag-level top1, second-best, and normalized softmax entropy.
        logits = ll.masked_fill(~cv, -1e9)
        any_v = cv.any(dim=-1, keepdim=True)
        safe_logits = torch.where(any_v, logits, torch.zeros_like(logits))
        probs = torch.softmax(safe_logits, dim=-1)
        probs = torch.where(cv, probs, torch.zeros_like(probs))
        ent = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1, keepdim=True)
        n_v = cv.float().sum(dim=-1, keepdim=True).clamp(min=2.0)
        bag_ent = (ent / torch.log(n_v)).clamp(0.0, 1.5).expand(B, C)

        if C >= 2:
            top2 = torch.topk(logits, k=2, dim=-1).values
            top1_ll = top2[:, 0:1].expand(B, C)
            sec_ll = torch.where(cv.sum(dim=-1, keepdim=True) >= 2, top2[:, 1:2], top2[:, 0:1]).expand(B, C)
        else:
            top1_ll = ll
            sec_ll = ll
        gap_top1 = (ll - top1_ll).clamp(-20.0, 20.0) / 5.0
        gap_second = (ll - sec_ll).clamp(-20.0, 20.0) / 5.0

        # Same-formula top1, second-best, LOO margin, and group entropy strictly in O(B * C)!
        eye = torch.eye(C, device=ll.device, dtype=torch.bool).unsqueeze(0)
        sf_valid = (same_formula.bool() | eye) & cv[:, :, None] & cv[:, None, :]
        n_sf = sf_valid.float().sum(dim=-1)  # (B, C)
        has_sf = (n_sf >= 2.0) & cv

        gid = sf_valid.to(torch.int8).argmax(dim=-1)  # (B, C)
        neg_inf = torch.full_like(ll, -1e9)
        ll_v = torch.where(cv, ll, neg_inf)

        sf_top1_g = torch.full_like(ll, -1e9)
        sf_top1_g.scatter_reduce_(1, gid, ll_v, reduce="amax", include_self=True)
        sf_top1 = sf_top1_g.gather(1, gid)

        is_sf_top1 = cv & (ll_v == sf_top1)
        sf_cnt_top1_g = torch.zeros((B, C), device=ll.device, dtype=torch.int32)
        sf_cnt_top1_g.scatter_add_(1, gid, is_sf_top1.to(torch.int32))
        sf_cnt_top1 = sf_cnt_top1_g.gather(1, gid)

        ll_no_top1 = torch.where(cv & (~is_sf_top1), ll, neg_inf)
        sf_sec_g = torch.full_like(ll, -1e9)
        sf_sec_g.scatter_reduce_(1, gid, ll_no_top1, reduce="amax", include_self=True)
        sf_sec_strict = sf_sec_g.gather(1, gid)
        # If >=2 members tie at top1, second-best == top1; else second-best == strict runner-up!
        sf_sec = torch.where(sf_cnt_top1 >= 2, sf_top1, torch.where(has_sf, sf_sec_strict, sf_top1))
        sf_max_other = torch.where(is_sf_top1 & (sf_cnt_top1 == 1), sf_sec, sf_top1)

        margin_sf = torch.where(has_sf, (ll - sf_max_other).clamp(-20.0, 20.0) / 5.0, torch.zeros_like(ll))
        sf_gap_top1 = torch.where(has_sf, (ll - sf_top1).clamp(-20.0, 20.0) / 5.0, torch.zeros_like(ll))
        sf_gap_second = torch.where(has_sf, (ll - sf_sec).clamp(-20.0, 20.0) / 5.0, torch.zeros_like(ll))

        # Exact O(B * C) per-formula-group softmax entropy via scatter_add_!
        exp_sh = torch.where(cv, torch.exp((ll_v - sf_top1).clamp(-40.0, 0.0)), torch.zeros_like(ll))
        z_g = torch.zeros_like(ll)
        z_g.scatter_add_(1, gid, exp_sh)
        z_c = z_g.gather(1, gid).clamp(min=1e-9)
        p_sf = exp_sh / z_c
        ent_term = torch.where(cv, -p_sf * torch.log(p_sf.clamp(min=1e-9)), torch.zeros_like(ll))
        ent_g = torch.zeros_like(ll)
        ent_g.scatter_add_(1, gid, ent_term)
        sf_ent_raw = ent_g.gather(1, gid)
        sf_ent = torch.where(
            has_sf,
            (sf_ent_raw / torch.log(n_sf.clamp(min=2.0))).clamp(0.0, 1.5),
            torch.zeros_like(sf_ent_raw),
        )

        # Exact tie-averaged same-formula rank (boolean compare only; 1 byte/elem).
        sf_other = sf_valid & (~eye)
        ll_i = ll.unsqueeze(2)
        ll_j = ll.unsqueeze(1)
        better = ((ll_j > ll_i) & sf_other).float().sum(dim=-1)
        tied = ((ll_j == ll_i) & sf_other).float().sum(dim=-1)
        sf_rank_norm = torch.where(
            has_sf,
            (better + 0.5 * tied) / (n_sf - 1.0).clamp(min=1.0),
            torch.zeros_like(n_sf),
        )
        log_n_sf = torch.log1p(n_sf.clamp(min=0.0)) / 5.0

        stats = torch.stack(
            (
                gap_top1,
                gap_second,
                sf_gap_top1,
                sf_gap_second,
                margin_all,
                margin_sf,
                bag_ent,
                sf_ent,
                sf_rank_norm,
                log_n_sf,
            ),
            dim=-1,
        )
        return torch.where(cv.unsqueeze(-1), stats, torch.zeros_like(stats))


def _source_context(
    ctx: torch.Tensor, valid: torch.Tensor, same_formula: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local features compare only with rivals from the same proposal source."""
    generated = ctx[..., :1] > 0.5
    same = generated == generated.transpose(1, 2)
    cells = same & same_formula.bool()
    groups = _formula_groups(valid, cells)
    x = torch.cat(
        (
            ctx[..., :1],
            ctx[..., 1:18].masked_fill(generated, 0.0),
            ctx[..., 18:23].masked_fill(~generated, 0.0),
            ctx[..., 23:],
        ),
        -1,
    ).clamp(-10.0, 10.0)
    by_source, _ = _loo_same_formula_max(x, valid, same)
    by_cell, _ = _loo_same_formula_max(x, valid, cells, groups)
    features = torch.cat((x, (x - by_source).clamp(-10, 10), (x - by_cell).clamp(-10, 10)), -1)
    return features, groups[0]


class StreamBContextHead(nn.Module):
    """Context-Gated Arbitration Head operating strictly on detached/OOF Stream-A stats + sanitized ``ctx_feat``."""

    def __init__(
        self,
        ctx_dim: int,
        hidden: int = 64,
        dropout: float = 0.1,
        *,
        residual_clip: float = 8.0,
        center_output: bool = True,
        is_c3_col_idx: int = 0,
        np_likeness_col_idx: int = 1,
        prior_clear_col_indices: Sequence[int] = (2, 3, 4, 5),
        prior_clear_prob: float = 0.5,
        source_odds: bool = False,
        source_conditioned: bool = False,
    ) -> None:
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.residual_clip = float(residual_clip)
        self.center_output = bool(center_output)
        self.is_c3_col_idx = int(is_c3_col_idx)
        self.np_likeness_col_idx = int(np_likeness_col_idx)
        self.prior_clear_col_indices = tuple(int(c) for c in prior_clear_col_indices)
        self.prior_clear_prob = float(prior_clear_prob)
        self.register_buffer("prior_clear_mask", _make_prior_clear_mask(self.ctx_dim, self.prior_clear_col_indices), persistent=False)

        gate_in = STREAM_A_STAT_DIM + BAG_UNEXP_DIM + 1  # +1 for bag precursor_survival
        self.gate_norm = nn.RMSNorm(gate_in)
        self.gate_fc1 = nn.Linear(gate_in, hidden)
        self.gate_fc2 = nn.Linear(hidden, 1)

        ctx_in = gate_in + 3 * self.ctx_dim
        self.ctx_norm = nn.RMSNorm(ctx_in)
        self.ctx_fc1 = nn.Linear(ctx_in, hidden)
        self.ctx_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ctx_fc2 = nn.Linear(hidden, 1)
        # The local residual starts at zero. Optional source normalization
        # changes the initial odds between routes while preserving their order within.
        nn.init.zeros_(self.ctx_fc2.weight)
        nn.init.zeros_(self.ctx_fc2.bias)
        if source_odds and source_conditioned:
            raise ValueError("Choose one source model")
        if (source_odds or source_conditioned) and (
            self.ctx_dim != 24
            or self.is_c3_col_idx != 0
            or self.np_likeness_col_idx != 1
            or sorted(self.prior_clear_col_indices) != list(range(1, 12))
        ):
            raise ValueError("Source models require the v33 24-channel context and prior columns 1 through 11")
        self.source = SourceOdds(hidden) if source_odds else None
        self.conditioned = CalibratedSource() if source_conditioned else None

    def forward(
        self,
        ll_phys_detached: torch.Tensor,     # (B, C) detached or OOF
        ctx_feat: torch.Tensor | None,      # (B, C, ctx_dim)
        cand_valid: torch.Tensor,           # (B, C)
        same_formula: torch.Tensor,         # (B, C, C)
        bag_unexp_summary: torch.Tensor,    # (B, 4)
        precursor_survival: torch.Tensor | None = None,  # (B,)
        *,
        clear_priors: bool = False,
    ) -> torch.Tensor:
        cv = cand_valid.bool()
        B, C = cv.shape
        with torch.autocast(cv.device.type, enabled=False):
            if self.source is not None or self.conditioned is not None:
                if ctx_feat is None or ctx_feat.shape != (B, C, self.ctx_dim):
                    raise ValueError("Source models require complete v33 candidate context")
                ll_phys_detached = ll_phys_detached.detach()
                if precursor_survival is not None:
                    precursor_survival = precursor_survival.detach()
            sa_stats = compute_stream_a_summary_stats(ll_phys_detached, cv, same_formula)
            # max_E in the unexplained fraction depends on live Forward logits.
            # Stream B may inspect that statistic but must not optimize it.
            unexp_exp = bag_unexp_summary.detach().float()[:, None, :].expand(B, C, BAG_UNEXP_DIM)
            if precursor_survival is None:
                surv_exp = torch.zeros((B, C, 1), device=cv.device, dtype=torch.float32)
            else:
                surv_exp = torch.nan_to_num(precursor_survival.float(), nan=0.0).clamp(0.0, 1.0)[:, None, None].expand(B, C, 1)
            phys_state = torch.cat((sa_stats, unexp_exp, surv_exp), dim=-1)

            ctx_clean = sanitize_context_features(
                ctx_feat,
                cv,
                ctx_dim=self.ctx_dim,
                is_c3_col_idx=self.is_c3_col_idx,
                np_likeness_col_idx=self.np_likeness_col_idx,
                prior_clear_col_indices=self.prior_clear_col_indices,
                prior_clear_mask=self.prior_clear_mask,
                prior_clear_prob=self.prior_clear_prob,
                clear_priors=clear_priors,
                training=self.training,
            )
            if self.conditioned is not None:
                ctx_comp, cell = _source_context(ctx_clean, cv, same_formula)
            else:
                ctx_comp = compute_comparative_cand_features(ctx_clean, cv, same_formula, self.ctx_dim, clip_val=10.0)
            if self.source is not None:
                # Hide even relative catalogue prior channels on generated keys.
                generated = ctx_clean[..., :1] > 0.5
                ctx_comp = ctx_comp.masked_fill(generated & self.prior_clear_mask.repeat(3), 0.0)

            gate = torch.sigmoid(self.gate_fc2(F.gelu(self.gate_fc1(self.gate_norm(phys_state))))).squeeze(-1)
            raw_in = torch.cat((phys_state, ctx_comp), dim=-1)
            raw_ctx = self.ctx_fc2(self.ctx_drop(F.gelu(self.ctx_fc1(self.ctx_norm(raw_in))))).squeeze(-1)

            delta = gate * raw_ctx
            if self.residual_clip > 0.0:
                delta = self.residual_clip * torch.tanh(delta / self.residual_clip)
            delta = torch.where(cv, delta, torch.zeros_like(delta))
            if self.conditioned is not None:
                return self.conditioned(
                    ll_phys_detached, delta, ctx_clean, phys_state[..., STREAM_A_STAT_DIM:], cv, cell
                )
            if self.source is not None:
                # The two log partitions set the score gauge. Further centering
                # would shift the generated logits when only DB priors changed.
                return self.source(ll_phys_detached, delta, ctx_clean, phys_state[..., STREAM_A_STAT_DIM:], cv)
            if self.center_output:
                n_v = cv.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                mean_d = delta.sum(dim=1, keepdim=True) / n_v
                delta = torch.where(cv, delta - mean_d, torch.zeros_like(delta))
            return delta


# ---------------------------------------------------------------------------
# Unified Model: BilateralPairformerV33
# ---------------------------------------------------------------------------


class BilateralPairformerV33(nn.Module):
    """Global-Optimum ``E-v33-full`` Bilateral Pairformer with Template Cross-Attention & Dual-Stream Arbitration."""

    def __init__(self, cfg: BilateralPairformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else BilateralPairformerConfig()
        self.cleavage: CleavageExchange | None = None
        c = self.cfg

        # Learned soft peak-detection head (purely physical, replaces hardcoded acquisition/noise cutoffs).
        self.peak_det_head = PeakDetectionHead(
            n_instruments=c.n_instruments,
            d_instrument=c.d_instrument,
            hidden=max(32, c.d_model // 4),
        )
        # Per-cell (c, p) input projection: peak_static + cp_comp + learned detection (3)
        # + Forward-v10 6-ch attribution + optional differentiable posterior fragment state h_post(c, p).
        in_dim = PEAK_STATIC_DIM + CP_COMP_DIM + DETECTION_FEAT_DIM + c.attrib_dim + c.frag_post_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, c.d_model),
            nn.RMSNorm(c.d_model),
            nn.GELU(),
        )
        self.ce_inst_film = CEInstrumentFiLM(
            c.d_model,
            n_instruments=c.n_instruments,
            d_instrument=c.d_instrument,
            n_adducts=c.n_adducts,
            d_adduct=c.d_adduct,
        )
        self.dm_bias = BilateralDeltaMPairBias(c.n_heads, rbf_bins=c.dm_rbf_bins, nl_tol_da=c.dm_nl_tol_da)

        # Optional template encoder + physical peak-shift bias (computed ONCE per bag before L layers).
        if c.use_template_track:
            self.tmpl_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(TMPL_PEAK_FEAT_DIM + c.sketch_dim, c.d_model),
                nn.RMSNorm(c.d_model),
                nn.GELU(),
                nn.Linear(c.d_model, c.d_model),
            )
            self.tmpl_match_bias: TemplateMatchBias | None = TemplateMatchBias(
                c.n_heads, tol_da=c.tmpl_match_tol_da, ppm_tol=c.tmpl_match_ppm_tol
            )
        else:
            self.tmpl_encoder = None
            self.tmpl_match_bias = None

        # Ablation Arm B ("context_in_trunk"): projects sanitized ctx_comp directly into trunk state.
        if c.context_mode == "context_in_trunk":
            self.ctx_trunk_proj: nn.Module | None = nn.Sequential(
                nn.RMSNorm(3 * c.ctx_dim),
                nn.Linear(3 * c.ctx_dim, c.d_model),
            )
            self.register_buffer(
                "trunk_prior_clear_mask",
                _make_prior_clear_mask(c.ctx_dim, c.prior_clear_col_indices),
                persistent=False,
            )
        else:
            self.ctx_trunk_proj = None
            self.trunk_prior_clear_mask = None

        self.layers = nn.ModuleList(
            [
                BilateralPairformerBlock(
                    c.d_model,
                    c.n_heads,
                    c.d_ff,
                    dropout=c.dropout,
                    use_candidate_axis=c.use_candidate_axis,
                    use_template_track=c.use_template_track,
                    sketch_dim=c.sketch_dim,
                )
                for _ in range(c.n_layers)
            ]
        )

        # Stream A readout: 3 physical pools (obs-weighted, absent-weighted, learned bilateral attn)
        # + bilateral candidate summary (8) + optional candidate physics (3 * cand_phys_dim).
        self.pool_gate = nn.Linear(c.d_model, 1)
        head_in_dim = 3 * c.d_model + CAND_SUMMARY_DIM + (3 * c.cand_phys_dim if c.use_cand_phys else 0)
        self.head_norm = nn.RMSNorm(head_in_dim)
        self.head_fc1 = nn.Linear(head_in_dim, c.d_model)
        self.head_drop = nn.Dropout(c.dropout) if c.dropout > 0.0 else nn.Identity()
        self.head_out = nn.Linear(c.d_model, 1)
        nn.init.zeros_(self.head_out.weight)
        nn.init.zeros_(self.head_out.bias)
        self.outside_head: nn.Module | None = None

        # Anchor weight w_0 on ll_fwd (exact 1.0 at init).
        if c.learn_fwd_scale:
            self.raw_w0 = nn.Parameter(torch.tensor(math.log(math.e - 1.0), dtype=torch.float32))
        else:
            self.register_buffer("raw_w0", torch.tensor(math.log(math.e - 1.0), dtype=torch.float32), persistent=False)

        # Stream B context-gated arbitration head (ONLY active in "dual_stream" mode).
        if c.context_mode == "dual_stream":
            self.stream_b: StreamBContextHead | None = StreamBContextHead(
                ctx_dim=c.ctx_dim,
                hidden=max(64, c.d_model // 2),
                dropout=c.dropout,
                residual_clip=c.ctx_residual_clip,
                center_output=c.center_output,
                is_c3_col_idx=c.is_c3_col_idx,
                np_likeness_col_idx=c.np_likeness_col_idx,
                prior_clear_col_indices=c.prior_clear_col_indices,
                prior_clear_prob=c.prior_clear_prob,
                source_odds=c.source_odds,
                source_conditioned=c.source_conditioned,
            )
        else:
            self.stream_b = None

    @property
    def fwd_scale(self) -> torch.Tensor:
        if self.cfg.learn_fwd_scale:
            return F.softplus(self.raw_w0.float())
        return torch.ones((), device=self.raw_w0.device, dtype=torch.float32)

    def set_stream_b_only(self, enabled: bool) -> None:
        """Freeze Stream A and train ONLY Stream B (for cross-fitted OOF calibration, Rule 3)."""
        if enabled and self.stream_b is None:
            raise ValueError(f"set_stream_b_only(True) requires context_mode='dual_stream', got {self.cfg.context_mode!r}")
        for name, p in self.named_parameters():
            is_sb = name.startswith("stream_b.")
            p.requires_grad_(is_sb if enabled else True)

    def forward_stream_b_from_oof(
        self,
        oof_ll_phys: torch.Tensor,
        ctx_feat: torch.Tensor | None,
        cand_valid: torch.Tensor,
        same_formula: torch.Tensor,
        bag_unexp_summary: torch.Tensor,
        precursor_survival: torch.Tensor | None = None,
        *,
        clear_priors: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run Stream B directly on externally cross-fitted OOF ``oof_ll_phys`` (Rule 3 fast OOF path)."""
        if self.stream_b is None:
            raise ValueError("forward_stream_b_from_oof requires context_mode='dual_stream'")
        cv = cand_valid.bool()
        ll_det = torch.where(cv, torch.nan_to_num(oof_ll_phys.detach().float(), nan=0.0, posinf=50.0, neginf=-50.0), torch.zeros_like(oof_ll_phys, dtype=torch.float32))
        delta_ctx = self.stream_b(
            ll_phys_detached=ll_det,
            ctx_feat=ctx_feat,
            cand_valid=cv,
            same_formula=same_formula,
            bag_unexp_summary=bag_unexp_summary.detach().float(),
            precursor_survival=precursor_survival,
            clear_priors=clear_priors,
        )
        return {
            "ll_total": ll_det + delta_ctx,
            "ll_total_stream_b": ll_det + delta_ctx,
            "ll_phys": ll_det,
            "delta_phys": torch.zeros_like(ll_det),
            "delta_ctx": delta_ctx,
            "bag_unexp_summary": bag_unexp_summary.detach().float(),
        }

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_feat: torch.Tensor,
        peak_w_safe: torch.Tensor,
        peak_adduct: torch.Tensor,
        peak_instrument: torch.Tensor,
        peak_ce_norm: torch.Tensor,
        peak_has_ce: torch.Tensor,
        peak_is_absent: torch.Tensor,
        peak_ll: torch.Tensor,
        peak_explained: torch.Tensor,
        peak_llr: torch.Tensor,
        peak_matched: torch.Tensor,
        p_pred: torch.Tensor,
        ll_fwd: torch.Tensor,
        cand_valid: torch.Tensor,
        peak_valid: torch.Tensor,
        same_formula: torch.Tensor,
        *,
        attrib: torch.Tensor | None = None,
        frag_post: torch.Tensor | None = None,
        cleavage: CleavageInput | None = None,
        cand_sketch: torch.Tensor | None = None,
        peak_scan_id: torch.Tensor | None = None,
        peak_scan_pmz: torch.Tensor | None = None,
        cand_phys_feat: torch.Tensor | None = None,
        ctx_feat: torch.Tensor | None = None,
        tmpl_peak_feat: torch.Tensor | None = None,
        tmpl_sketch: torch.Tensor | None = None,
        tmpl_mz: torch.Tensor | None = None,
        tmpl_dpmz: torch.Tensor | None = None,
        tmpl_pmz: torch.Tensor | None = None,
        tmpl_valid: torch.Tensor | None = None,
        precursor_survival: torch.Tensor | None = None,
        clear_priors: bool = False,
        oof_ll_phys: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run full bilateral pairformer forward pass and return FP32 score dictionary."""
        c = self.cfg
        B, C, P = peak_ll.shape
        cv = cand_valid.bool()
        is_abs = peak_is_absent.bool()
        pv = peak_valid.bool()
        if not c.use_absent_peaks:
            pv = pv & (~is_abs)
        cp_mask = cv[:, :, None] & pv[:, None, :]

        # Compute bag-level unexplained observed-peak summary (strictly physical & permutation invariant).
        bag_unexp = compute_bag_unexplained_summary(
            peak_explained=peak_explained,
            peak_matched=peak_matched,
            peak_w_safe=peak_w_safe,
            peak_feat=peak_feat,
            peak_is_absent=is_abs,
            cand_valid=cv,
            peak_valid=pv,
        )

        # Optional fast path when cross-fitted OOF Stream-A scores are supplied directly.
        if oof_ll_phys is not None and self.stream_b is not None:
            return self.forward_stream_b_from_oof(
                oof_ll_phys=oof_ll_phys,
                ctx_feat=ctx_feat,
                cand_valid=cv,
                same_formula=same_formula,
                bag_unexp_summary=bag_unexp,
                precursor_survival=precursor_survival,
                clear_priors=clear_priors,
            )

        # 1. Bilateral rival-relative per-(c, p) physics features (FP32).
        cp_feat, cand_summary = compute_bilateral_cp_features(
            peak_ll=peak_ll,
            peak_explained=peak_explained,
            peak_llr=peak_llr,
            peak_matched=peak_matched,
            p_pred=p_pred,
            peak_w_safe=peak_w_safe,
            peak_is_absent=is_abs,
            cand_valid=cv,
            peak_valid=pv,
            same_formula=same_formula,
        )

        if attrib is None:
            attr_t = torch.zeros((B, C, P, c.attrib_dim), device=peak_ll.device, dtype=torch.float32)
        else:
            attr_t = torch.nan_to_num(attrib.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
            if attr_t.shape[-1] < c.attrib_dim:
                attr_t = torch.cat(
                    (attr_t, torch.zeros((B, C, P, c.attrib_dim - attr_t.shape[-1]), device=attr_t.device)),
                    dim=-1,
                )
            elif attr_t.shape[-1] > c.attrib_dim:
                attr_t = attr_t[..., : c.attrib_dim]
            attr_t = torch.where(cp_mask.unsqueeze(-1), attr_t, torch.zeros_like(attr_t))

        p_static = torch.nan_to_num(peak_feat.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-20.0, 20.0)
        if p_static.shape[-1] < PEAK_STATIC_DIM:
            p_static = torch.cat(
                (p_static, torch.zeros((B, P, PEAK_STATIC_DIM - p_static.shape[-1]), device=p_static.device, dtype=torch.float32)),
                dim=-1,
            )
        elif p_static.shape[-1] > PEAK_STATIC_DIM:
            p_static = p_static[..., :PEAK_STATIC_DIM]
        det_feat, occ_logits, p_occ, absent_log_1m_p = self.peak_det_head.forward_with_logits(
            p_static, peak_instrument, p_pred, cp_mask
        )
        p_static_exp = p_static[:, None, :, :].expand(B, C, P, -1)
        if c.frag_post_dim > 0:
            if frag_post is None:
                fp_t = torch.zeros((B, C, P, c.frag_post_dim), device=peak_ll.device, dtype=torch.float32)
            else:
                fp_t = torch.nan_to_num(frag_post.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
                if fp_t.shape[-1] < c.frag_post_dim:
                    fp_t = torch.cat(
                        (fp_t, torch.zeros((B, C, P, c.frag_post_dim - fp_t.shape[-1]), device=fp_t.device)),
                        dim=-1,
                    )
                elif fp_t.shape[-1] > c.frag_post_dim:
                    fp_t = fp_t[..., : c.frag_post_dim]
                fp_t = torch.where(cp_mask.unsqueeze(-1), fp_t, torch.zeros_like(fp_t))
            x_in = torch.cat((p_static_exp, cp_feat, det_feat, attr_t, fp_t), dim=-1)
        else:
            x_in = torch.cat((p_static_exp, cp_feat, det_feat, attr_t), dim=-1)
        h = self.in_proj(x_in)

        # 2. Strictly physical CE + Instrument + Adduct FiLM conditioning.
        gamma, beta = self.ce_inst_film(peak_ce_norm, peak_has_ce, peak_instrument, peak_adduct)
        h = h * (1.0 + gamma.to(h.dtype)) + beta.to(h.dtype)

        if (self.cleavage is None) != (cleavage is None):
            raise ValueError("Cleavage exchange and Forward site posterior must be enabled together")
        if self.cleavage is not None:
            h = self.cleavage(h, cleavage, cp_mask, is_abs, peak_explained, p_occ)

        # Ablation Arm B ONLY ("context_in_trunk"): inject sanitized ctx_feat into trunk.
        if self.ctx_trunk_proj is not None:
            ctx_clean = sanitize_context_features(
                ctx_feat,
                cv,
                ctx_dim=c.ctx_dim,
                is_c3_col_idx=c.is_c3_col_idx,
                np_likeness_col_idx=c.np_likeness_col_idx,
                prior_clear_col_indices=c.prior_clear_col_indices,
                prior_clear_mask=self.trunk_prior_clear_mask,
                prior_clear_prob=c.prior_clear_prob,
                clear_priors=clear_priors,
                training=self.training,
            )
            ctx_comp = compute_comparative_cand_features(ctx_clean, cv, same_formula, c.ctx_dim, clip_val=10.0)
            h = h + self.ctx_trunk_proj(ctx_comp.to(h.dtype)).unsqueeze(2)

        h = torch.where(cp_mask.unsqueeze(-1), h, torch.zeros_like(h))

        # 3. Precompute compact bag-level attention biases ONCE before L Pairformer blocks.
        attn_dt = _effective_attn_dtype(h)
        dm_b = self.dm_bias(peak_mz, is_abs, pv, peak_scan_id=peak_scan_id)
        dm_total = dm_b.to(attn_dt) + _build_key_pad_bias(pv, attn_dt)       # (B, H, P, P)
        cand_pad_bias = _build_key_pad_bias(cv, attn_dt)                     # (B, 1, 1, C)
        sf_float = same_formula.to(attn_dt)[:, None, :, :]                   # (B, 1, C, C)

        tmpl_h: torch.Tensor | None = None
        tmpl_total_bias: torch.Tensor | None = None
        has_any_tmpl: torch.Tensor | None = None
        if (
            self.tmpl_encoder is not None
            and self.tmpl_match_bias is not None
            and tmpl_peak_feat is not None
            and tmpl_valid is not None
            and tmpl_peak_feat.shape[1] > 0
            and tmpl_peak_feat.shape[2] > 0
        ):
            M_t, Pt_t = tmpl_peak_feat.shape[1], tmpl_peak_feat.shape[2]
            T_tot = M_t * Pt_t
            tv_flat = tmpl_valid.bool().reshape(B, T_tot)
            has_any_tmpl = tv_flat.any(dim=-1)  # (B,)
            tf_flat = torch.nan_to_num(tmpl_peak_feat.float(), nan=0.0).reshape(B, T_tot, TMPL_PEAK_FEAT_DIM)
            if tmpl_sketch is not None:
                tsk_flat = torch.nan_to_num(tmpl_sketch.float(), nan=0.0).reshape(B, T_tot, -1)
                if tsk_flat.shape[-1] < c.sketch_dim:
                    tsk_flat = torch.cat(
                        (tsk_flat, torch.zeros((B, T_tot, c.sketch_dim - tsk_flat.shape[-1]), device=tsk_flat.device)),
                        dim=-1,
                    )
                elif tsk_flat.shape[-1] > c.sketch_dim:
                    tsk_flat = tsk_flat[..., : c.sketch_dim]
            else:
                tsk_flat = torch.zeros((B, T_tot, c.sketch_dim), device=tf_flat.device, dtype=torch.float32)

            tmpl_h = self.tmpl_encoder(torch.cat((tf_flat, tsk_flat), dim=-1).to(h.dtype))
            tmpl_h = torch.where(tv_flat.unsqueeze(-1), tmpl_h, torch.zeros_like(tmpl_h))

            tmpl_pad = _build_key_pad_bias(tv_flat, attn_dt)  # (B, 1, 1, T)
            if tmpl_mz is not None and (tmpl_dpmz is not None or (peak_scan_pmz is not None and tmpl_pmz is not None)):
                tm_b = self.tmpl_match_bias(
                    peak_mz,
                    is_abs,
                    pv,
                    tmpl_mz,
                    tmpl_dpmz,
                    tmpl_valid,
                    peak_scan_pmz=peak_scan_pmz,
                    tmpl_pmz=tmpl_pmz,
                )
                tmpl_total_bias = tm_b.to(attn_dt) + tmpl_pad
            else:
                tmpl_total_bias = tmpl_pad.expand(B, c.n_heads, P, T_tot)

        # 4. Run L Axial Pairformer blocks (optional gradient checkpointing for C=608 VRAM safety).
        for layer in self.layers:
            if self.training and c.grad_checkpoint and torch.is_grad_enabled():
                def _run_layer(h_in, lyr=layer):
                    return lyr(
                        h_in,
                        dm_total=dm_total,
                        cand_pad_bias=cand_pad_bias,
                        sf_float=sf_float,
                        cp_mask=cp_mask,
                        tmpl_h=tmpl_h,
                        tmpl_total_bias=tmpl_total_bias,
                        has_any_tmpl=has_any_tmpl,
                        cand_sketch=cand_sketch,
                    )
                h = _grad_checkpoint(_run_layer, h, use_reentrant=False)
            else:
                h = layer(
                    h,
                    dm_total=dm_total,
                    cand_pad_bias=cand_pad_bias,
                    sf_float=sf_float,
                    cp_mask=cp_mask,
                    tmpl_h=tmpl_h,
                    tmpl_total_bias=tmpl_total_bias,
                    has_any_tmpl=has_any_tmpl,
                    cand_sketch=cand_sketch,
                )

        # 5. Stream A readout in FP32.
        with torch.autocast(h.device.type, enabled=False):
            h32 = h.float()
            obs_mask = cp_mask & (~is_abs[:, None, :])
            abs_mask = cp_mask & is_abs[:, None, :]

            # Pool 1: Observed-peak intensity-weighted pool.
            w_obs = torch.where(
                obs_mask,
                peak_w_safe.float().clamp(0.0, 1.0)[:, None, :].expand(B, C, P),
                torch.zeros((B, C, P), device=h.device, dtype=torch.float32),
            )
            w_obs_norm = w_obs / w_obs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            h_obs_w = (h32 * w_obs_norm.unsqueeze(-1)).sum(dim=2)

            # Pool 2: Absent-peak p_pred-weighted pool.
            w_abs = torch.where(
                abs_mask,
                torch.nan_to_num(p_pred.float(), nan=0.0).clamp(0.0, 1.0),
                torch.zeros((B, C, P), device=h.device, dtype=torch.float32),
            )
            w_abs_norm = w_abs / w_abs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            h_abs_w = (h32 * w_abs_norm.unsqueeze(-1)).sum(dim=2)

            # Pool 3: Learned attention-gated pool over ALL valid bilateral peaks.
            gate_logits = self.pool_gate(h32).squeeze(-1).masked_fill(~cp_mask, -1e9)
            any_pk = cp_mask.any(dim=-1, keepdim=True)
            attn_w = torch.softmax(torch.where(any_pk, gate_logits, torch.zeros_like(gate_logits)), dim=-1)
            attn_w = torch.where(cp_mask, attn_w, torch.zeros_like(attn_w))
            h_attn = (h32 * attn_w.unsqueeze(-1)).sum(dim=2)

            head_parts = [h_obs_w, h_abs_w, h_attn, cand_summary.float()]
            if c.use_cand_phys:
                phys_comp = compute_comparative_cand_features(
                    cand_phys_feat, cv, same_formula, c.cand_phys_dim, clip_val=10.0
                )
                head_parts.append(phys_comp)

            fused = torch.cat(head_parts, dim=-1)
            out_h = self.head_drop(F.gelu(self.head_fc1(self.head_norm(fused))))
            delta_phys = self.head_out(out_h).squeeze(-1)
            if c.residual_clip > 0.0:
                delta_phys = c.residual_clip * torch.tanh(delta_phys / c.residual_clip)
            delta_phys = torch.where(cv, delta_phys, torch.zeros_like(delta_phys))
            if c.center_output:
                n_v = cv.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                mean_dp = delta_phys.sum(dim=1, keepdim=True) / n_v
                delta_phys = torch.where(cv, delta_phys - mean_dp, torch.zeros_like(delta_phys))

            ll_fwd_clean = torch.where(cv, torch.nan_to_num(ll_fwd.float(), nan=0.0), torch.zeros_like(delta_phys))
            ll_phys = self.fwd_scale * ll_fwd_clean + delta_phys

            # 6. Stream B context-gated arbitration (detached Stream A -> ZERO ctx leakage into Stream A!).
            if self.stream_b is not None:
                delta_ctx = self.stream_b(
                    ll_phys_detached=ll_phys.detach(),
                    ctx_feat=ctx_feat,
                    cand_valid=cv,
                    same_formula=same_formula,
                    bag_unexp_summary=bag_unexp,
                    precursor_survival=precursor_survival,
                    clear_priors=clear_priors,
                )
                ll_total_stream_b = ll_phys.detach() + delta_ctx
            else:
                delta_ctx = torch.zeros_like(ll_phys)
                ll_total_stream_b = ll_phys

            ll_total = ll_total_stream_b if c.source_odds or c.source_conditioned else ll_phys + delta_ctx
            result = {
                "ll_total": ll_total,
                "ll_total_stream_b": ll_total_stream_b,
                "ll_phys": ll_phys,
                "delta_phys": delta_phys,
                "delta_ctx": delta_ctx,
                "bag_unexp_summary": bag_unexp,
                "occ_logits": occ_logits,
                "p_occ": p_occ,
                "absent_log_1m_p": absent_log_1m_p,
            }
            if self.outside_head is not None:
                result["outside_logit"] = self.outside_head(out_h, ll_phys, cv, bag_unexp)
            return result


# ---------------------------------------------------------------------------
# Losses, Optimizers (NorMuon + AdamW), LR Schedule (WSD / Cosine), EMA
# ---------------------------------------------------------------------------


def compute_truth_occupancy_bce(
    occ_logits: torch.Tensor,          # (B, C, P)
    p_pred: torch.Tensor,              # (B, C, P)
    peak_matched: torch.Tensor,        # (B, C, P)
    peak_mz: torch.Tensor,             # (B, P)
    peak_feat: torch.Tensor,           # (B, P, PEAK_STATIC_DIM)
    peak_is_absent: torch.Tensor,      # (B, P)
    peak_valid: torch.Tensor,          # (B, P)
    cand_valid: torch.Tensor,          # (B, C)
    target: torch.Tensor,              # (B,)
    *,
    peak_scan_pmz: torch.Tensor | None = None,
) -> torch.Tensor:
    """Truth-only auxiliary occupancy BCE for ``PeakDetectionHead`` (NEVER supervises decoys!).

    - ``y = 1`` on truth's matched observed peaks (``p_pred > 0`` & ``peak_matched > 0.5``).
    - ``y = 0`` on truth's genuinely absent in-window bins (strictly masking out suppressed,
      out-of-acquisition-window, and padded bins).
    """
    B, C, P = occ_logits.shape
    dev = occ_logits.device
    if B == 0 or C == 0 or P == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)

    with torch.autocast(dev.type, enabled=False):
        t_safe = target.long().clamp(0, C - 1)
        has_t = (target >= 0) & (target < C) & cand_valid.bool().gather(1, t_safe.unsqueeze(1)).squeeze(1)
        idx_t = t_safe.view(B, 1, 1).expand(B, 1, P)
        occ_t = occ_logits.float().gather(1, idx_t).squeeze(1)  # (B, P)
        pp_t = p_pred.detach().float().gather(1, idx_t).squeeze(1)
        mat_t = peak_matched.detach().float().gather(1, idx_t).squeeze(1)

        pv = peak_valid.bool()
        is_abs = peak_is_absent.bool()
        pf = peak_feat.float()
        was_sup = (pf[..., 14] > 0.5) if pf.shape[-1] > 14 else torch.zeros_like(pv)
        above_min_mz = (pf[..., 12] >= 0.0) if pf.shape[-1] > 12 else torch.ones_like(pv)
        pmz_p = peak_scan_pmz.float() if peak_scan_pmz is not None else (pf[..., 8] * 1000.0)
        mz_p = peak_mz.float()
        in_acq_window = above_min_mz & (mz_p > 0.0) & (mz_p < (pmz_p - 1.0))

        pos_m = has_t[:, None] & pv & (~is_abs) & (pp_t > 0.0) & (mat_t > 0.5)
        neg_m = has_t[:, None] & pv & is_abs & (~was_sup) & in_acq_window
        sup_m = pos_m | neg_m
        # A single compact index avoids two implicit nonzero calls in
        # boolean indexing and the separate host any() decision. Preserve
        # the reduction order and the unconnected empty-label case.
        active = torch.nonzero(sup_m.flatten(), as_tuple=True)[0]
        if not active.numel():
            return torch.zeros((), device=dev, dtype=torch.float32)
        return F.binary_cross_entropy_with_logits(
            occ_t.flatten().index_select(0, active), pos_m.flatten().index_select(0, active).float()
        )


def _read_metrics(metrics: dict[str, float | torch.Tensor]) -> dict[str, float]:
    """Read all scalar diagnostics in a single host transfer."""
    loss = metrics["loss"]
    assert isinstance(loss, torch.Tensor)
    tensors = [v.detach().to(loss.device) for v in metrics.values() if isinstance(v, torch.Tensor)]
    values = iter(torch.stack(tensors).tolist())
    return {k: next(values) if isinstance(v, torch.Tensor) else v for k, v in metrics.items()}


def bilateral_listwise_loss(
    outputs: Mapping[str, torch.Tensor],
    cand_valid: torch.Tensor,
    same_formula: torch.Tensor,
    target: torch.Tensor,
    *,
    sf_ce_weight: float = 0.5,
    phys_aux_weight: float = 1.0,
    residual_l2: float = 1e-3,
    temperature: float = 1.0,
    stream_b_only: bool = False,
    union_all_bags: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bilateral objectives with floating-point diagnostics for standalone training."""
    loss, metrics = _bilateral_loss_parts(
        outputs, cand_valid, same_formula, target,
        sf_ce_weight=sf_ce_weight, phys_aux_weight=phys_aux_weight, residual_l2=residual_l2,
        temperature=temperature, stream_b_only=stream_b_only, union_all_bags=union_all_bags,
    )
    return loss, _read_metrics(metrics)


def _bilateral_loss_parts(
    outputs: Mapping[str, torch.Tensor],
    cand_valid: torch.Tensor,
    same_formula: torch.Tensor,
    target: torch.Tensor,
    *,
    sf_ce_weight: float = 0.5,
    phys_aux_weight: float = 1.0,
    residual_l2: float = 1e-3,
    temperature: float = 1.0,
    stream_b_only: bool = False,
    union_all_bags: bool = False,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """Compute unified loss with EXACT Rule-5 gradient isolation between Stream A and Stream B.

    - In ``dual_stream`` mode:
        * Stream B is trained on ``ll_total_stream_b = ll_phys.detach() + delta_ctx``, so
          ``dL / d(Stream A)`` has EXACT ``0.0`` dependence on ``ctx_feat``!
        * Stream A is trained purely on ``ll_phys`` (full-union CE + ``sf_ce_weight`` same-formula CE).
    - In ``context_in_trunk`` / ``posthoc_pi_only`` mode (where ``delta_ctx`` has no grad):
        * Computes the listwise loss ONCE on ``ll_total`` without double-counting.
    """
    cv = cand_valid.bool()
    ll_phys = outputs["ll_phys"]
    delta_phys = outputs["delta_phys"]
    delta_ctx = outputs["delta_ctx"]
    has_stream_b_grad = bool(delta_ctx.requires_grad)

    # All four objectives use the same labels and supports. Compute those
    # once. Keep the individual divisions for identical temperature gradients.
    C = cv.shape[1]
    t = target.long().clamp(0, max(0, C - 1))[:, None]
    present = (target >= 0) & (target < C) & cv.gather(1, t).squeeze(1)
    sf = same_formula.bool().gather(1, t.unsqueeze(-1).expand(-1, 1, C)).squeeze(1) & cv
    sf_present = present & sf.gather(1, t).squeeze(1) & (sf.sum(dim=-1) >= 2)
    sf_only, union = sf_present.float(), present.float()
    union_den, sf_den = union.sum().clamp(min=1.0), sf_only.sum().clamp(min=1.0)
    invalid, other_formula = ~cv, ~sf

    def ce(scores, masked, weights, denominator):
        logits = (scores.float() / float(temperature)).masked_fill(masked, -1e9)
        nll = -F.log_softmax(logits, dim=-1).gather(1, t).squeeze(1)
        return (nll * weights).sum() / denominator

    if has_stream_b_grad:
        # Strict gradient isolation: Stream B uses detached ll_phys!
        ll_sb = outputs["ll_total_stream_b"] if "ll_total_stream_b" in outputs else ll_phys.detach() + delta_ctx
        l_union = ce(ll_sb, invalid, union, union_den)
        if union_all_bags:
            # In the joint likelihood a miss has no conditional identity term.
            l_union = l_union * (target >= 0).float().mean()
        l_sf = ce(ll_sb, other_formula, sf_only, sf_den)
        loss = l_union + float(sf_ce_weight) * l_sf

        l_phys_val = 0.0
        if (not stream_b_only) and float(phys_aux_weight) > 0.0 and ll_phys.requires_grad:
            l_phys_u = ce(ll_phys, invalid, union, union_den)
            l_phys_sf = ce(ll_phys, other_formula, sf_only, sf_den)
            l_phys = l_phys_u + float(sf_ce_weight) * l_phys_sf
            loss = loss + float(phys_aux_weight) * l_phys
            l_phys_val = l_phys.detach()
    else:
        # Single-stream modes (context_in_trunk / posthoc_pi_only): compute loss ONCE (no double counting!).
        ll_total = outputs["ll_total"]
        l_union = ce(ll_total, invalid, union, union_den)
        if union_all_bags:
            l_union = l_union * (target >= 0).float().mean()
        l_sf = ce(ll_total, other_formula, sf_only, sf_den)
        loss = l_union + float(sf_ce_weight) * l_sf
        l_phys_val = loss.detach()

    if float(residual_l2) > 0.0:
        cv_f = cv.float()
        den = cv_f.sum().clamp(min=1.0)
        reg = (delta_ctx.float().square() * cv_f).sum() / den
        if not stream_b_only:
            reg = reg + (delta_phys.float().square() * cv_f).sum() / den
        loss = loss + float(residual_l2) * reg

    metrics = {
        "loss": loss.detach(),
        "l_union": l_union.detach(),
        "l_sf": l_sf.detach(),
        "l_phys_aux": l_phys_val,
    }
    return loss, metrics


def compute_lr_scale(
    step: int,
    total_steps: int,
    *,
    warmup_steps: int = 100,
    schedule: str = "wsd",
    stable_frac: float = 0.70,
    min_lr_ratio: float = 0.05,
) -> float:
    """Per-step linear warmup + WSD (warmup-stable-decay) or cosine decay multiplier in ``[min_lr_ratio, 1.0]``."""
    total = max(1, int(total_steps))
    w = max(0, min(int(warmup_steps), total))
    s = max(0, int(step))
    if w > 0 and s < w:
        return float(s + 1) / float(w)
    if s >= total:
        return float(min_lr_ratio)

    post_len = max(1, total - w)
    progress = float(s - w) / float(post_len)

    if schedule == "wsd":
        sf = float(min(max(stable_frac, 0.0), 0.99))
        if progress <= sf:
            return 1.0
        decay_p = (progress - sf) / max(1e-6, 1.0 - sf)
        # Smooth linear-sqrt / cosine cooldown in the final (1 - stable_frac) tail.
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_p)))
    if schedule == "cosine":
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unknown schedule {schedule!r} (expected 'wsd' or 'cosine')")


class V33OptimizerBundle:
    """Unified wrapper over NorMuon (+ AdamW) or pure AdamW with schedule-friendly LR scaling."""

    def __init__(
        self,
        optimizers: Sequence[torch.optim.Optimizer],
        *,
        base_lrs: Sequence[list[float]],
        partition_summary: dict[str, int],
    ) -> None:
        self.optimizers = list(optimizers)
        self.base_lrs = [list(x) for x in base_lrs]
        self.partition_summary = dict(partition_summary)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float) -> None:
        sc = float(scale)
        for opt, group_bases in zip(self.optimizers, self.base_lrs, strict=True):
            for group, base in zip(opt.param_groups, group_bases, strict=True):
                val = base * sc
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(val)
                else:
                    group["lr"] = val

    def state_dict(self) -> list[dict[str, Any]]:
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states: Sequence[dict[str, Any]]) -> None:
        for opt, st in zip(self.optimizers, states, strict=True):
            opt.load_state_dict(st)


def partition_v33_parameters(model: nn.Module, *, use_normuon: bool = True) -> dict[str, list[nn.Parameter]]:
    """Partition trainable parameters into NorMuon trunk matrices, AdamW decay, and AdamW no-decay.

    No-decay strictly captures ALL RMSNorm/LayerNorm weights, biases, embeddings, and 0D/1D scalars.
    """
    no_decay_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.RMSNorm, nn.LayerNorm, nn.Embedding)):
            for p_name, _ in mod.named_parameters(recurse=False):
                full = f"{mod_name}.{p_name}" if mod_name else p_name
                no_decay_names.add(full)

    muon_qkv: list[nn.Parameter] = []       # blocks=3
    muon_swiglu: list[nn.Parameter] = []    # blocks=2
    muon_kv: list[nn.Parameter] = []        # blocks=2 (fused K+V in TemplateCrossAttention)
    muon_trunk: list[nn.Parameter] = []     # blocks=1
    muon_tmpl: list[nn.Parameter] = []      # blocks=1 (separate group in case templates are absent)
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in no_decay_names or p.ndim < 2 or name.endswith(".bias"):
            adam_no_decay.append(p)
            continue

        if use_normuon and name.startswith("layers.") and p.ndim == 2:
            if name.endswith(".qkv.weight") and p.shape[0] % 3 == 0:
                muon_qkv.append(p)
            elif name.endswith(".w_gate_up.weight") and p.shape[0] % 2 == 0:
                muon_swiglu.append(p)
            elif name.endswith(".tmpl_attn.kv_proj.weight") and p.shape[0] % 2 == 0:
                muon_kv.append(p)
            elif name.endswith(".tmpl_attn.sketch_q_proj.weight"):
                # Optional sketch projection goes to AdamW so toggling cand_sketch=None never breaks Muon stacks!
                adam_decay.append(p)
            elif ".tmpl_attn." in name:
                muon_tmpl.append(p)
            else:
                muon_trunk.append(p)
        else:
            adam_decay.append(p)

    return {
        "muon_qkv": muon_qkv,
        "muon_swiglu": muon_swiglu,
        "muon_kv": muon_kv,
        "muon_trunk": muon_trunk,
        "muon_tmpl": muon_tmpl,
        "adam_decay": adam_decay,
        "adam_no_decay": adam_no_decay,
    }


def build_v33_optimizers(
    model: nn.Module,
    *,
    optim: str = "normuon",
    lr: float = 1e-3,
    muon_lr: float = 5e-3,
    weight_decay: float = 0.01,
    muon_wd: float = 0.02,
    muon_momentum: float = 0.95,
    muon_beta2: float = 0.95,
    adam_betas: tuple[float, float] = (0.9, 0.98),
    compile_muon: bool | None = None,
) -> V33OptimizerBundle:
    """Build NorMuon (on 2D Pairformer trunk matrices) + AdamW (decay/no-decay), or pure AdamW."""
    opt_mode = str(optim).strip().lower()
    if opt_mode not in ("normuon", "adamw"):
        raise ValueError(f"optim must be 'normuon' or 'adamw', got {optim!r}")

    parts = partition_v33_parameters(model, use_normuon=(opt_mode == "normuon"))
    optimizers: list[torch.optim.Optimizer] = []
    base_lrs: list[list[float]] = []

    muon_groups: list[dict[str, Any]] = []
    if parts["muon_qkv"]:
        muon_groups.append({"params": parts["muon_qkv"], "lr": muon_lr, "weight_decay": muon_wd, "blocks": 3})
    if parts["muon_swiglu"]:
        muon_groups.append({"params": parts["muon_swiglu"], "lr": muon_lr, "weight_decay": muon_wd, "blocks": 2})
    if parts["muon_kv"]:
        muon_groups.append({"params": parts["muon_kv"], "lr": muon_lr, "weight_decay": muon_wd, "blocks": 2})
    if parts["muon_trunk"]:
        muon_groups.append({"params": parts["muon_trunk"], "lr": muon_lr, "weight_decay": muon_wd, "blocks": 1})
    if parts["muon_tmpl"]:
        muon_groups.append({"params": parts["muon_tmpl"], "lr": muon_lr, "weight_decay": muon_wd, "blocks": 1})

    if muon_groups:
        first_dev = muon_groups[0]["params"][0].device
        use_compiled = (first_dev.type == "cuda") if compile_muon is None else bool(compile_muon)
        opt_muon = Muon(
            muon_groups,
            lr=muon_lr,
            momentum=muon_momentum,
            weight_decay=muon_wd,
            normuon=True,
            beta2=muon_beta2,
        )
        if not use_compiled:
            # Avoid slow CPU Inductor compilation in CPU unit tests while keeping exact NorMuon Polar Express math.
            opt_muon._normuon_step = _normuon_update
            opt_muon._muon_step = _muon_update
        optimizers.append(opt_muon)
        base_lrs.append([float(muon_lr) for _ in muon_groups])

    adam_groups: list[dict[str, Any]] = []
    if parts["adam_decay"]:
        adam_groups.append({"params": parts["adam_decay"], "lr": lr, "weight_decay": weight_decay})
    if parts["adam_no_decay"]:
        adam_groups.append({"params": parts["adam_no_decay"], "lr": lr, "weight_decay": 0.0})
    if adam_groups:
        opt_adam = torch.optim.AdamW(adam_groups, lr=lr, betas=adam_betas, eps=1e-8)
        optimizers.append(opt_adam)
        base_lrs.append([float(lr) for _ in adam_groups])

    summary = {k: sum(p.numel() for p in ps) for k, ps in parts.items()}
    return V33OptimizerBundle(optimizers, base_lrs=base_lrs, partition_summary=summary)


def _unwrap_compiled_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


class ModelEMA:
    """Exponential Moving Average of model parameters (default ``decay=0.995``), ``torch.compile``-safe."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not (0.0 <= float(decay) < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        raw_model = _unwrap_compiled_model(model)
        self.shadow: dict[str, torch.Tensor] = {
            k.removeprefix("_orig_mod."): v.detach().clone()
            for k, v in raw_model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        raw_model = _unwrap_compiled_model(model)
        current, shadow = [], []
        for k, v in raw_model.state_dict().items():
            dest = self.shadow.get(k.removeprefix("_orig_mod."))
            if dest is not None:
                shadow.append(dest)
                current.append(v.to(dest))
        if shadow:
            torch._foreach_lerp_(shadow, current, 1.0 - d)

    @contextmanager
    def average_parameters(self, model: nn.Module):
        """Temporarily swap EMA weights into ``model`` for validation/export, restoring cleanly on exit."""
        raw_model = _unwrap_compiled_model(model)
        sd = raw_model.state_dict()
        backup = {k: sd[k].detach().clone() for k in self.shadow if k in sd}
        try:
            with torch.no_grad():
                for k, v in self.shadow.items():
                    if k in sd:
                        sd[k].copy_(v.to(sd[k].device, dtype=sd[k].dtype))
            yield raw_model
        finally:
            with torch.no_grad():
                for k, v in backup.items():
                    sd[k].copy_(v)

    def state_dict(self) -> dict[str, Any]:
        # Save on CPU so checkpointing never doubles GPU VRAM!
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu().clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any], *, device: torch.device | str | None = None) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        new_shadow: dict[str, torch.Tensor] = {}
        for k, v in state["shadow"].items():
            clean_k = k.removeprefix("_orig_mod.")
            if device is not None:
                tgt_dev = torch.device(device)
            elif clean_k in self.shadow:
                tgt_dev = self.shadow[clean_k].device
            else:
                tgt_dev = v.device
            new_shadow[clean_k] = v.detach().to(device=tgt_dev).clone()
        self.shadow = new_shadow


# ---------------------------------------------------------------------------
# Rule-5 Validation Gates (Swap, Permuted Template, Absent-Bin Perm, Cleared Prior)
# ---------------------------------------------------------------------------


def _binary_auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.bool_).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    if np.isnan(s).any():
        return float("nan")
    # Every positive wins against lower-scored negatives and splits each tie.
    # Per-slate audits have one positive; no sorting is necessary.
    pos, neg = s[y], s[~y]
    if n_pos == 1:
        return (np.count_nonzero(neg < pos[0]) + 0.5 * np.count_nonzero(neg == pos[0])) / n_neg
    neg.sort()
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float((lo + hi).sum() / (2 * n_pos * n_neg))


def _call_model_on_batch(
    model: BilateralPairformerV33,
    b: Mapping[str, torch.Tensor],
    *,
    clear_priors: bool = False,
) -> dict[str, torch.Tensor]:
    return model(
        peak_mz=b["peak_mz"],
        peak_feat=b["peak_feat"],
        peak_w_safe=b["peak_w_safe"],
        peak_adduct=b["peak_adduct"],
        peak_instrument=b["peak_instrument"],
        peak_ce_norm=b["peak_ce_norm"],
        peak_has_ce=b["peak_has_ce"],
        peak_is_absent=b["peak_is_absent"],
        peak_ll=b["peak_ll"],
        peak_explained=b["peak_explained"],
        peak_llr=b["peak_llr"],
        peak_matched=b["peak_matched"],
        p_pred=b["p_pred"],
        ll_fwd=b["ll_fwd"],
        cand_valid=b["cand_valid"],
        peak_valid=b["peak_valid"],
        same_formula=b["same_formula"],
        attrib=b.get("attrib"),
        frag_post=b.get("frag_post"),
        cand_sketch=b.get("cand_sketch"),
        peak_scan_id=b.get("peak_scan_id"),
        peak_scan_pmz=b.get("peak_scan_pmz"),
        cand_phys_feat=b.get("cand_phys_feat"),
        ctx_feat=b.get("ctx_feat"),
        tmpl_peak_feat=b.get("tmpl_peak_feat"),
        tmpl_sketch=b.get("tmpl_sketch"),
        tmpl_mz=b.get("tmpl_mz"),
        tmpl_dpmz=b.get("tmpl_dpmz"),
        tmpl_pmz=b.get("tmpl_pmz"),
        tmpl_valid=b.get("tmpl_valid"),
        precursor_survival=b.get("precursor_survival"),
        clear_priors=clear_priors,
    )


def _derange_list(idxs: list[int], gen: torch.Generator) -> list[int]:
    n = len(idxs)
    p = torch.randperm(n, generator=gen, device="cpu").tolist()
    q = p[1:] + p[:1]
    res = [0] * n
    for pi, qi in zip(p, q, strict=True):
        res[pi] = idxs[qi]
    return res


def _model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _slice_batch_to_device(batch: Mapping[str, torch.Tensor], i0: int, i1: int, device: torch.device) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {k: v[i0:i1].to(device, non_blocking=non_blocking) for k, v in batch.items()}


def swap_v33_same_precursor_batch(
    batch: Mapping[str, torch.Tensor],
    *,
    generator: torch.Generator | None = None,
    bucket_ids: Sequence[str] | None = None,
    pmz_tol_da: float = 5.0,
    permute_cand_phys: bool = True,
    cand_phys_perm_cols: Sequence[int] | None = None,
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Permute candidate-indexed spectrum evidence within each bag AND derange query spectra + templates
    strictly between DIFFERENT bags in the same ``(pmz/bucket)`` group, leaving ``same_formula``,
    ``cand_valid``, ``ctx_feat``, and ``target`` intact!

    ``cand_phys_feat`` MUST contain only spectrum-dependent scalars (``log_p_ppm, log_p_iso, s2fp_*,
    s_ret, c1_*, fwd_*``); pass ``permute_cand_phys=False`` or explicit ``cand_phys_perm_cols`` to
    audit candidate-only columns for spectrum-free leaks.
    """
    gen = generator if generator is not None else torch.Generator().manual_seed(20261212)
    out = {k: v.clone() for k, v in batch.items()}
    B, C = batch["cand_valid"].shape
    dev = batch["cand_valid"].device

    cand_ev_keys = [
        k
        for k in (
            "peak_ll",
            "peak_explained",
            "peak_llr",
            "peak_matched",
            "p_pred",
            "attrib",
            "frag_post",
            "cand_sketch",
            "ll_fwd",
        )
        if k in batch and batch[k] is not None
    ]
    if permute_cand_phys and cand_phys_perm_cols is None and batch.get("cand_phys_feat") is not None:
        cand_ev_keys.append("cand_phys_feat")

    for b in range(B):
        v_idx = torch.nonzero(batch["cand_valid"][b], as_tuple=False).squeeze(-1)
        nv = int(v_idx.numel())
        if nv <= 1:
            continue
        perm = torch.randperm(nv, generator=gen, device="cpu").to(dev)
        src = v_idx[perm]
        for key in cand_ev_keys:
            out[key][b, v_idx] = batch[key][b, src]
        if permute_cand_phys and cand_phys_perm_cols is not None and batch.get("cand_phys_feat") is not None:
            cols = torch.tensor(list(cand_phys_perm_cols), device=dev, dtype=torch.long)
            out["cand_phys_feat"][b][v_idx[:, None], cols[None, :]] = batch["cand_phys_feat"][b][src[:, None], cols[None, :]]

    pmz_np = (
        batch["bag_pmz"].detach().cpu().numpy().astype(np.float64)
        if "bag_pmz" in batch
        else (batch["peak_feat"][:, 0, 8].detach().cpu().numpy().astype(np.float64) * 1000.0)
    )
    swap_src = np.arange(B, dtype=np.int64)
    matched = np.zeros(B, dtype=np.bool_)

    if bucket_ids is not None:
        groups: dict[str, list[int]] = {}
        for bi in range(B):
            groups.setdefault(str(bucket_ids[bi]), []).append(bi)
        for members in groups.values():
            if len(members) >= 2:
                der = _derange_list(members, gen)
                for dst_i, src_i in zip(members, der, strict=True):
                    swap_src[dst_i] = src_i
                    matched[dst_i] = True
    else:
        idxs = sorted(range(B), key=lambda i: pmz_np[i])
        clusters: list[list[int]] = []
        if idxs:
            cur = [idxs[0]]
            for bi in idxs[1:]:
                if (pmz_np[bi] - pmz_np[cur[0]]) <= float(pmz_tol_da) and len(cur) < 16:
                    cur.append(bi)
                else:
                    clusters.append(cur)
                    cur = [bi]
            clusters.append(cur)
        for cl in clusters:
            if len(cl) >= 2:
                der = _derange_list(cl, gen)
                for dst_i, src_i in zip(cl, der, strict=True):
                    swap_src[dst_i] = src_i
                    matched[dst_i] = True
        if int(matched.sum()) < min(4, B) and B >= 2:
            i = 0
            while i + 1 < len(idxs):
                grp = idxs[i : i + 3] if (i + 3 == len(idxs)) else idxs[i : i + 2]
                i += len(grp)
                der = _derange_list(grp, gen)
                for dst_i, src_i in zip(grp, der, strict=True):
                    swap_src[dst_i] = src_i
                    matched[dst_i] = True

    src_dev = torch.from_numpy(swap_src).to(dev)
    for q_key in (
        "peak_mz",
        "peak_feat",
        "peak_w_safe",
        "peak_adduct",
        "peak_instrument",
        "peak_ce_norm",
        "peak_has_ce",
        "peak_is_absent",
        "peak_scan_id",
        "peak_scan_pmz",
        "peak_valid",
        "tmpl_peak_feat",
        "tmpl_sketch",
        "tmpl_mz",
        "tmpl_dpmz",
        "tmpl_pmz",
        "tmpl_valid",
        "precursor_survival",
    ):
        if q_key in batch and batch[q_key] is not None:
            out[q_key] = batch[q_key][src_dev]
    return out, matched


@torch.no_grad()
def compute_v33_same_precursor_swap_gate(
    model: BilateralPairformerV33,
    batch: Mapping[str, torch.Tensor],
    *,
    bucket_ids: Sequence[str] | None = None,
    pmz_tol_da: float = 5.0,
    max_auroc: float = 0.52,
    n_perms: int = 3,
    seed: int = 20261212,
    batch_size: int | None = None,
    score_key: str = "delta_phys",
    permute_cand_phys: bool = True,
    cand_phys_perm_cols: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Rule-5 Same-Formula Precursor-Matched Swap AUROC Gate (<= 0.52) on Stream A ``delta_phys``.

    Fails closed when ``n_matched_bags == 0``. Slices mini-batches onto ``model``'s device so full
    validation panels can remain on CPU without OOMing GPU VRAM.
    """
    was_train = model.training
    model.eval()
    m_dev = _model_device(model)
    B = int(batch["cand_valid"].shape[0])
    step = B if (batch_size is None or batch_size <= 0) else max(1, int(batch_size))
    all_sc: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    bag_aucs: list[float] = []
    sf_bag_aucs: list[float] = []
    n_matched = 0

    try:
        gen = torch.Generator().manual_seed(int(seed))
        for pi in range(max(1, int(n_perms))):
            b_perm, matched = swap_v33_same_precursor_batch(
                batch,
                generator=gen,
                bucket_ids=bucket_ids,
                pmz_tol_da=pmz_tol_da,
                permute_cand_phys=permute_cand_phys,
                cand_phys_perm_cols=cand_phys_perm_cols,
            )
            if pi == 0:
                n_matched = int(matched.sum())
            cv_np = b_perm["cand_valid"].detach().cpu().numpy().astype(bool)
            sf_np = b_perm["same_formula"].detach().cpu().numpy().astype(bool)
            tgt_np = b_perm["target"].detach().cpu().numpy().astype(np.int64)

            for i0 in range(0, B, step):
                i1 = min(B, i0 + step)
                sub = _slice_batch_to_device(b_perm, i0, i1, m_dev)
                res = _call_model_on_batch(model, sub)
                sc_np = res[score_key].detach().float().cpu().numpy()
                for li in range(i1 - i0):
                    bi = i0 + li
                    if not bool(matched[bi]):
                        continue
                    t_i = int(tgt_np[bi])
                    if t_i < 0 or not bool(cv_np[bi, t_i]):
                        continue
                    vm = cv_np[bi]
                    if int(vm.sum()) < 2:
                        continue
                    y_full = np.zeros(cv_np.shape[1], dtype=np.bool_)
                    y_full[t_i] = True
                    all_sc.append(sc_np[li, vm].astype(np.float64))
                    all_y.append(y_full[vm])
                    bag_aucs.append(_binary_auroc_exact(y_full[vm], sc_np[li, vm]))

                    sf_m = sf_np[bi, t_i] & vm
                    if int(sf_m.sum()) >= 2 and bool(sf_m[t_i]):
                        sf_bag_aucs.append(_binary_auroc_exact(y_full[sf_m], sc_np[li, sf_m]))
    finally:
        if was_train:
            model.train()

    overall_auc = _binary_auroc_exact(np.concatenate(all_y), np.concatenate(all_sc)) if all_sc else 0.5
    per_bag_auc = float(np.mean(bag_aucs)) if bag_aucs else 0.5
    sf_auc = float(np.mean(sf_bag_aucs)) if sf_bag_aucs else 0.5
    # Fail closed if zero bags were matched/evaluated!
    passed = (
        (n_matched > 0)
        and (len(bag_aucs) > 0)
        and (overall_auc <= float(max_auroc))
        and (per_bag_auc <= float(max_auroc))
        and (sf_auc <= float(max_auroc))
    )
    return {
        "passed": bool(passed),
        "max_auroc_threshold": float(max_auroc),
        "overall_auroc": round(overall_auc, 4),
        "per_bag_auroc": round(per_bag_auc, 4),
        "same_formula_auroc": round(sf_auc, 4),
        "n_matched_bags": int(n_matched),
    }


def _eval_ranking_metrics(
    scores: np.ndarray,
    cand_valid: np.ndarray,
    same_formula: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    """Score the supplied roster of key-deduplicated slates, including absent/unscored truths.

    Only NLL and the matched-formula diagnostic condition on a scored truth. The latter
    accepts either a full relation matrix or only the truth row of each relation.
    """
    from casmi.metric import grouped_rr, place

    n, width = scores.shape
    if not n or not width:
        return {"n_bags": n, "n_scored": 0, "top1": 0.0, "mrr25": 0.0, "sf_top1": 0.0, "nll": 0.0}

    rows = np.arange(n)
    tgt = np.clip(target, 0, width - 1)
    scored = cand_valid & np.isfinite(scores)
    present = (target == tgt) & scored[rows, tgt]
    s = np.where(scored, scores, np.nan)
    truth = np.zeros_like(cand_valid, dtype=bool)
    truth[rows, tgt] = present
    rr = grouped_rr(rows * width, truth.ravel(), s.ravel())

    above, tied = place(s, s[rows, tgt, None])
    sf = same_formula[rows, tgt] if same_formula.ndim == 3 else same_formula
    sf = sf & cand_valid
    sf_valid = present & sf[rows, tgt] & (sf.sum(axis=1) >= 2)

    def top1(mask: np.ndarray, eligible: np.ndarray) -> float:
        wins = eligible & ~(above & mask).any(axis=1)
        return float(np.sum(wins / np.maximum(1, (tied & mask).sum(axis=1))))

    ll = np.where(scored[present], scores[present], -np.inf).astype(np.float64)
    nll = np.logaddexp.reduce(ll, axis=1) - scores[rows[present], tgt[present]]
    return {
        "n_bags": n,
        "n_scored": int(present.sum()),
        "top1": round(top1(cand_valid, present) / n, 4),
        "mrr25": round(float(np.nansum(rr)) / n, 4),
        "sf_top1": round(top1(sf, sf_valid) / max(1, int(sf_valid.sum())), 4),
        "nll": round(float(nll.mean()), 4) if nll.size else 0.0,
    }


@torch.no_grad()
def compute_v33_permuted_template_gate(
    model: BilateralPairformerV33,
    batch: Mapping[str, torch.Tensor],
    *,
    seed: int = 20261213,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Permuted-Template Control: deranges query templates across bags while keeping obs/absent peaks fixed."""
    was_train = model.training
    model.eval()
    m_dev = _model_device(model)
    B = int(batch["cand_valid"].shape[0])
    step = B if (batch_size is None or batch_size <= 0) else max(1, int(batch_size))
    gen = torch.Generator().manual_seed(int(seed))
    der = _derange_list(list(range(B)), gen) if B >= 2 else [0]
    der_dev = torch.tensor(der, device=batch["cand_valid"].device, dtype=torch.long)

    b_perm = {k: v for k, v in batch.items()}
    for tk in ("tmpl_peak_feat", "tmpl_sketch", "tmpl_mz", "tmpl_dpmz", "tmpl_pmz", "tmpl_valid"):
        if tk in batch and batch[tk] is not None:
            b_perm[tk] = batch[tk][der_dev]

    try:
        right_sc, perm_sc = [], []
        for i0 in range(0, B, step):
            i1 = min(B, i0 + step)
            sub_r = _slice_batch_to_device(batch, i0, i1, m_dev)
            sub_p = _slice_batch_to_device(b_perm, i0, i1, m_dev)
            right_sc.append(_call_model_on_batch(model, sub_r)["ll_phys"].detach().float().cpu().numpy())
            perm_sc.append(_call_model_on_batch(model, sub_p)["ll_phys"].detach().float().cpu().numpy())
    finally:
        if was_train:
            model.train()

    sc_r = np.concatenate(right_sc, axis=0)
    sc_p = np.concatenate(perm_sc, axis=0)
    cv = batch["cand_valid"].detach().cpu().numpy().astype(bool)
    sf = batch["same_formula"].detach().cpu().numpy().astype(bool)
    tgt = batch["target"].detach().cpu().numpy().astype(np.int64)
    m_r = _eval_ranking_metrics(sc_r, cv, sf, tgt)
    m_p = _eval_ranking_metrics(sc_p, cv, sf, tgt)
    diff_rms = float(np.sqrt(np.mean((sc_r[cv] - sc_p[cv]) ** 2))) if np.any(cv) else 0.0
    return {
        "right": m_r,
        "permuted_template": m_p,
        "delta_mrr25_right_minus_perm": round(m_r["mrr25"] - m_p["mrr25"], 4),
        "score_diff_rms": round(diff_rms, 5),
    }


@torch.no_grad()
def compute_v33_absent_bin_permutation_gate(
    model: BilateralPairformerV33,
    batch: Mapping[str, torch.Tensor],
    *,
    seed: int = 20261214,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Absent-Bin Candidate-Permutation Leak Control (Red-team Upgrade #5):

    Shuffles candidate rows ONLY on the absent-bin slice (``peak_is_absent == True``) while keeping
    ALL observed peak columns, ``ll_fwd``, ``same_formula``, ``cand_valid``, and ``target`` fixed.
    """
    was_train = model.training
    model.eval()
    m_dev = _model_device(model)
    B, C = batch["cand_valid"].shape
    dev = batch["cand_valid"].device
    step = B if (batch_size is None or batch_size <= 0) else max(1, int(batch_size))
    gen = torch.Generator().manual_seed(int(seed))

    b_abs_perm = {k: v.clone() for k, v in batch.items()}
    abs_keys = [
        k
        for k in ("peak_ll", "peak_explained", "peak_llr", "peak_matched", "p_pred", "attrib", "cand_sketch")
        if k in batch and batch[k] is not None
    ]
    n_bags_with_absent = 0
    for bi in range(B):
        abs_cols = torch.nonzero(batch["peak_valid"][bi].bool() & batch["peak_is_absent"][bi].bool(), as_tuple=False).squeeze(-1)
        v_idx = torch.nonzero(batch["cand_valid"][bi].bool(), as_tuple=False).squeeze(-1)
        if abs_cols.numel() == 0 or v_idx.numel() <= 1:
            continue
        n_bags_with_absent += 1
        perm = torch.randperm(int(v_idx.numel()), generator=gen, device="cpu").to(dev)
        src = v_idx[perm]
        for key in abs_keys:
            orig_slice = batch[key][bi]  # (C, P, ...)
            b_abs_perm[key][bi][v_idx[:, None], abs_cols[None, :]] = orig_slice[src[:, None], abs_cols[None, :]]

    try:
        right_sc, perm_sc = [], []
        for i0 in range(0, B, step):
            i1 = min(B, i0 + step)
            sub_r = _slice_batch_to_device(batch, i0, i1, m_dev)
            sub_p = _slice_batch_to_device(b_abs_perm, i0, i1, m_dev)
            right_sc.append(_call_model_on_batch(model, sub_r)["ll_phys"].detach().float().cpu().numpy())
            perm_sc.append(_call_model_on_batch(model, sub_p)["ll_phys"].detach().float().cpu().numpy())
    finally:
        if was_train:
            model.train()

    sc_r = np.concatenate(right_sc, axis=0)
    sc_p = np.concatenate(perm_sc, axis=0)
    cv = batch["cand_valid"].detach().cpu().numpy().astype(bool)
    sf = batch["same_formula"].detach().cpu().numpy().astype(bool)
    tgt = batch["target"].detach().cpu().numpy().astype(np.int64)
    m_r = _eval_ranking_metrics(sc_r, cv, sf, tgt)
    m_p = _eval_ranking_metrics(sc_p, cv, sf, tgt)
    diff_rms = float(np.sqrt(np.mean((sc_r[cv] - sc_p[cv]) ** 2))) if np.any(cv) else 0.0
    return {
        "n_bags_with_absent": int(n_bags_with_absent),
        "right": m_r,
        "absent_permuted": m_p,
        "delta_mrr25_right_minus_abs_perm": round(m_r["mrr25"] - m_p["mrr25"], 4),
        "score_diff_rms": round(diff_rms, 5),
    }


@torch.no_grad()
def compute_v33_cleared_prior_eval(
    model: BilateralPairformerV33,
    batch: Mapping[str, torch.Tensor],
    *,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate full-context ``ll_total``, cleared-prior ``ll_total(clear_priors=True)``, and pure ``ll_phys``."""
    was_train = model.training
    model.eval()
    m_dev = _model_device(model)
    B = int(batch["cand_valid"].shape[0])
    step = B if (batch_size is None or batch_size <= 0) else max(1, int(batch_size))

    full_tot, full_phys, cleared_tot = [], [], []
    try:
        for i0 in range(0, B, step):
            i1 = min(B, i0 + step)
            sub = _slice_batch_to_device(batch, i0, i1, m_dev)
            out_full = _call_model_on_batch(model, sub, clear_priors=False)
            out_clr = _call_model_on_batch(model, sub, clear_priors=True)
            full_tot.append(out_full["ll_total"].detach().float().cpu().numpy())
            full_phys.append(out_full["ll_phys"].detach().float().cpu().numpy())
            cleared_tot.append(out_clr["ll_total"].detach().float().cpu().numpy())
    finally:
        if was_train:
            model.train()

    cv = batch["cand_valid"].detach().cpu().numpy().astype(bool)
    sf = batch["same_formula"].detach().cpu().numpy().astype(bool)
    tgt = batch["target"].detach().cpu().numpy().astype(np.int64)
    return {
        "full_total": _eval_ranking_metrics(np.concatenate(full_tot, axis=0), cv, sf, tgt),
        "cleared_prior_total": _eval_ranking_metrics(np.concatenate(cleared_tot, axis=0), cv, sf, tgt),
        "stream_a_phys": _eval_ranking_metrics(np.concatenate(full_phys, axis=0), cv, sf, tgt),
    }
