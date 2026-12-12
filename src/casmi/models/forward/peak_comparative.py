"""Unified Prior-Free Evidence Network ``E`` (``log L(bag | s)``) with Per-Peak Comparative Residual
and Δm Peak-Pair Bias (v31-full Part 4b).

Breaks the scalar bottleneck of pointwise forward scoring (`ForwardPhysicsV5` / `Forward-v8`) and
unifies all prior-free spectral evidence channels at the peak and candidate levels:

1. **Strictly prior-free (R1)**: zero DB flags, zero `pc_lit`, zero `synonyms`, zero `n_cids`, zero
   `is_c3`, zero molecular identity. Only observed spectrum peak physics, per-peak `Forward-v8`
   log-densities / responsibilities, optional clean-library reference-spectrum peak alignment
   (C1 / analogs / SpecDelta unified at peak level), optional Spec2FP bit-posterior agreement &
   precursor physics (`log_p_ppm`, `log_p_iso`), and the symmetric relation `I(formula_k == formula_j)`.
2. **Within-slate rival-relative peak features**: exact O(K) leave-one-out max rival margin on every
   peak `L[k, p] - max_{j != k} L[j, p]`, mean rival delta, same-formula rival margin
   `L[k, p] - max_{j != k, f_j == f_k} L[j, p]`, unexplained-peak residual `1 - E[k, p]`,
   explained-probability rival margin, and predicted-vs-observed intensity delta.
3. **Reference-Spectrum Peak Alignment Channel (optional, backward-compatible)**:
   For the top-R (`R <= 8`) clean-library reference spectra (C1/analog hits), aligns reference peaks
   to the query bag's `P <= 128` peaks along two physical channels:
   - conserved match `|m_q - m_ref| <= tol`
   - mass-shifted match `|m_q - m_ref - (M_cand - M_ref)| <= tol`
   weighted by `Tani(cand_k, ref_r)` and reference spectral similarity, plus `ref_max_tani_match`
   and `c1_peak_match`, with automatic within-slate rival margins.
4. **Spec2FP Bit-Posterior Agreement & Precursor Physics (optional, backward-compatible)**:
   Candidate-level `log_p_ppm`, `log_p_iso`, Bernoulli bit-posterior log-likelihood, precision,
   recall, probabilistic Tanimoto, high-confidence bit-miss contradiction penalty, and cosine,
   plus within-slate & same-formula rival margins.
5. **Δm Peak-Pair Attention Bias (`P x P`)**: log-spaced RBF encoding of `|m_p - m_q|` + 22 exact
   neutral-loss / isotope-spacing detectors (`0.0` cross-scan, `1.00335` 13C, `2.01565` H2,
   `18.01056` H2O, `27.99491` CO, `43.98983` CO2, `162.05282` hexose, etc.) computed once per bag.
6. **Anchored zero-init residual**: ``log L(bag | s) = w_0 * ll_fwd + delta_ll_comp``, initialized
   with `w_0 = 1.0` and `delta_ll_comp = 0.0` identically so it starts from the `Forward-v8` floor.
7. **Permutation equivariant in candidate order, T4 FP16 / Ampere+ BF16 safe, and SwapGuard-clean.**
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention as _flex_attention

# Exact monoisotopic neutral-loss & isotope spacings (Da), including 0.0 for cross-scan peak alignment.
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

PEAK_STATIC_DIM: int = 10
PEAK_COMP_DIM: int = 11
REF_PEAK_RAW_DIM: int = 4   # [ref_conserved_support, ref_shifted_support, ref_max_tani_match, c1_peak_match]
REF_PEAK_COMP_DIM: int = 7  # 4 raw + 3 rival margins (conserved, shifted, c1)
CAND_PHYS_DIM: int = 8      # v31: [log_p_ppm, log_p_iso, s2fp_bit_ll, s2fp_prec, s2fp_rec, s2fp_tani, s2fp_miss, s2fp_cos]
CAND_PHYS_DIM_V32: int = 16 # v32: v31 (0..7) + [s_ret (8), c1_log_lr (9), c1_sim_max (10), c1_frag_max (11), log1p(c1_n_matched)/4 (12), fwd_ll_obs (13), fwd_unmatched_mass (14), fwd_smooth_log_m (15)]
CAND_PHYS_COMP_DIM: int = CAND_PHYS_DIM * 3  # raw + loo_all_margin + loo_sf_margin
DEFAULT_MOTIF_TOKENS: int = 8
DEFAULT_MOTIF_DIM: int = 64
DEFAULT_MOLENCODER_CKPT: Path = Path("runs/molencoder/ssl_12m_v1/best.pt")

DEFAULT_FRAG_TOKENS: int = 8
DEFAULT_FRAG_DIM: int = 64
DEFAULT_FRAG_D_MODEL: int = 32
DEFAULT_FRAG_N_HEADS: int = 4
DEFAULT_FRAG_N_PMZ_BINS: int = 8
DEFAULT_FRAG_DECOY_TRAIN_N: int = 8
DEFAULT_FRAG_DECOY_EVAL_N: int = 16
DEFAULT_FRAG_DECOY_RESERVOIR_N: int = 256
DEFAULT_FRAG_DECOY_MAX_PEAKS: int = 64


@dataclass(frozen=True)
class PeakComparativeConfig:
    """Configuration for ``PeakComparativeResidual`` / Unified Prior-Free Evidence Network ``E``."""

    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 2
    dropout: float = 0.1
    max_peaks: int = 128
    n_adducts: int = 32
    d_adduct: int = 8
    dm_rbf_bins: int = 24
    dm_nl_tol_da: float = 0.015
    center_output: bool = True
    residual_clip: float = 12.0
    use_ref_peak_channel: bool = True
    use_cand_phys_channel: bool = True
    cand_phys_dim: int = CAND_PHYS_DIM
    center_s_ret: bool = False
    learn_fwd_scale: bool = False
    use_motif_branch: bool = False
    motif_dim: int = DEFAULT_MOTIF_DIM
    motif_n_tokens: int = DEFAULT_MOTIF_TOKENS
    use_frag_branch: bool = False
    frag_dim: int = DEFAULT_FRAG_DIM
    frag_n_tokens: int = DEFAULT_FRAG_TOKENS
    frag_d_model: int = DEFAULT_FRAG_D_MODEL
    frag_n_heads: int = DEFAULT_FRAG_N_HEADS
    frag_n_pmz_bins: int = DEFAULT_FRAG_N_PMZ_BINS
    frag_decoy_train_n: int = DEFAULT_FRAG_DECOY_TRAIN_N
    frag_decoy_eval_n: int = DEFAULT_FRAG_DECOY_EVAL_N
    frag_decoy_reservoir_n: int = DEFAULT_FRAG_DECOY_RESERVOIR_N
    frag_decoy_max_peaks: int = DEFAULT_FRAG_DECOY_MAX_PEAKS

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.max_peaks < 1:
            raise ValueError(f"max_peaks must be >= 1, got {self.max_peaks}")
        if self.cand_phys_dim < 1:
            raise ValueError(f"cand_phys_dim must be >= 1, got {self.cand_phys_dim}")
        if self.dm_nl_tol_da <= 0.0:
            raise ValueError(f"dm_nl_tol_da must be > 0, got {self.dm_nl_tol_da}")
        if self.motif_dim < 1:
            raise ValueError(f"motif_dim must be >= 1, got {self.motif_dim}")
        if self.motif_n_tokens < 1:
            raise ValueError(f"motif_n_tokens must be >= 1, got {self.motif_n_tokens}")
        if self.frag_dim < 1:
            raise ValueError(f"frag_dim must be >= 1, got {self.frag_dim}")
        if self.frag_n_tokens < 1:
            raise ValueError(f"frag_n_tokens must be >= 1, got {self.frag_n_tokens}")
        if self.frag_d_model % self.frag_n_heads != 0:
            raise ValueError(
                f"frag_d_model ({self.frag_d_model}) must be divisible by frag_n_heads ({self.frag_n_heads})"
            )
        if self.frag_n_pmz_bins < 1:
            raise ValueError(f"frag_n_pmz_bins must be >= 1, got {self.frag_n_pmz_bins}")
        if self.frag_decoy_train_n < 1 or self.frag_decoy_eval_n < 1 or self.frag_decoy_reservoir_n < 1:
            raise ValueError("frag decoy counts must all be >= 1")
        if self.frag_decoy_max_peaks < 1:
            raise ValueError(f"frag_decoy_max_peaks must be >= 1, got {self.frag_decoy_max_peaks}")


def _loo_max_and_mean(
    x: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(K) leave-one-out max and valid mean along candidate dim 1.

    Args:
        x: ``(B, K, C)`` float32 tensor.
        valid: ``(B, K)`` bool tensor.

    Returns:
        ``(loo_max (B, K, C), mean_all (B, 1, C))`` in float32.
    """
    B, K, C = x.shape
    v = valid[:, :, None]  # (B, K, 1)
    n_valid = valid.sum(dim=1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)

    x_zero = torch.where(v, x, torch.zeros_like(x))
    mean_all = x_zero.sum(dim=1, keepdim=True) / n_valid.clamp(min=1).float()

    if K == 1:
        return x, mean_all

    neg_inf = torch.full_like(x, -1e9)
    x_masked = torch.where(v, x, neg_inf)
    top2_val, top2_idx = torch.topk(x_masked, k=2, dim=1)  # (B, 2, C)
    k_arange = torch.arange(K, device=x.device).view(1, K, 1)
    is_top1 = k_arange == top2_idx[:, 0:1, :]
    loo_max = torch.where(is_top1, top2_val[:, 1:2, :], top2_val[:, 0:1, :])
    has_rival = (n_valid >= 2) & v
    loo_max = torch.where(has_rival, loo_max, x)
    return loo_max, mean_all


def _loo_same_formula_max(
    x: torch.Tensor,
    valid: torch.Tensor,
    same_formula: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave-one-out max over same-formula rivals ``{j != k : same_formula[b, k, j] & valid[b, j]}``.

    Returns ``(sf_max (B, K, C), has_sf_rival (B, K, 1))``.
    """
    B, K, C = x.shape
    eye = torch.eye(K, device=x.device, dtype=torch.bool).unsqueeze(0)
    sf_other = same_formula.bool() & (~eye) & valid[:, None, :] & valid[:, :, None]  # (B, K, K)
    has_sf_rival = sf_other.any(dim=-1, keepdim=True)  # (B, K, 1)

    if K == 1:
        return x, has_sf_rival

    max_elems = 16_000_000
    chunk_b = max(1, max_elems // max(1, K * K * C))
    if chunk_b >= B:
        x_exp = x[:, None, :, :].expand(B, K, K, C)
        masked = x_exp.masked_fill(~sf_other.unsqueeze(-1), -1e9)
        sf_max = masked.amax(dim=2)
    else:
        parts = []
        for b0 in range(0, B, chunk_b):
            b1 = min(B, b0 + chunk_b)
            x_exp = x[b0:b1, None, :, :].expand(b1 - b0, K, K, C)
            masked = x_exp.masked_fill(~sf_other[b0:b1].unsqueeze(-1), -1e9)
            parts.append(masked.amax(dim=2))
        sf_max = torch.cat(parts, dim=0)

    sf_max = torch.where(has_sf_rival, sf_max, x)
    return sf_max, has_sf_rival


def compute_comparative_peak_features(
    peak_ll: torch.Tensor,
    peak_explained: torch.Tensor,
    peak_llr: torch.Tensor,
    peak_matched: torch.Tensor,
    peak_w_safe: torch.Tensor,
    cand_valid: torch.Tensor,
    peak_valid: torch.Tensor,
    same_formula: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly prior-free rival-relative per-(candidate, peak) features in FP32.

    Returns:
        ``(cp_feat (B, K, P, 11), cand_summary (B, K, 4))`` in FP32.
    """
    with torch.autocast(peak_ll.device.type, enabled=False):
        L = torch.nan_to_num(peak_ll.float(), nan=-20.0, posinf=15.0, neginf=-20.0).clamp(-20.0, 15.0)
        E = torch.nan_to_num(peak_explained.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        llr = torch.nan_to_num(peak_llr.float(), nan=-15.0, posinf=25.0, neginf=-15.0).clamp(-15.0, 25.0)
        M = torch.nan_to_num(peak_matched.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        w = torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        cv = cand_valid.bool()
        pv = peak_valid.bool()
        cp_mask = cv[:, :, None] & pv[:, None, :]

        loo_max_L, mean_L = _loo_max_and_mean(L, cv)
        loo_max_E, _ = _loo_max_and_mean(E, cv)
        sf_max_L, has_sf = _loo_same_formula_max(L, cv, same_formula)

        margin_all = (L - loo_max_L).clamp(-10.0, 10.0)
        delta_mean = (L - mean_L).clamp(-10.0, 10.0)
        margin_sf = torch.where(has_sf, (L - sf_max_L).clamp(-10.0, 10.0), torch.zeros_like(L))
        exp_margin_all = (E - loo_max_E).clamp(-1.0, 1.0)
        unexplained = (1.0 - E).clamp(0.0, 1.0)

        w_bkp = w[:, None, :]
        log_w = torch.log(w_bkp.clamp(min=1e-5))
        int_delta = (L - log_w).clamp(-15.0, 15.0)

        w_margin_all = (w_bkp * margin_all).clamp(-5.0, 5.0)
        w_margin_sf = (w_bkp * margin_sf).clamp(-5.0, 5.0)

        cp_feat = torch.stack(
            (
                L / 10.0,
                unexplained,
                llr / 10.0,
                int_delta / 10.0,
                M,
                margin_all / 5.0,
                delta_mean / 5.0,
                margin_sf / 5.0,
                exp_margin_all,
                w_margin_all,
                w_margin_sf,
            ),
            dim=-1,
        )
        cp_feat = torch.where(cp_mask.unsqueeze(-1), cp_feat, torch.zeros_like(cp_feat))

        w_valid = torch.where(cp_mask, w_bkp.expand_as(L), torch.zeros_like(L))
        w_den = w_valid.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        sum_margin_all = (w_valid * margin_all).sum(dim=-1, keepdim=True) / w_den
        sum_margin_sf = (w_valid * margin_sf).sum(dim=-1, keepdim=True) / w_den
        sum_unexp = (w_valid * unexplained).sum(dim=-1, keepdim=True) / w_den
        sum_matched = (w_valid * M).sum(dim=-1, keepdim=True) / w_den
        cand_summary = torch.cat((sum_margin_all / 5.0, sum_margin_sf / 5.0, sum_unexp, sum_matched), dim=-1)
        cand_summary = torch.where(cv.unsqueeze(-1), cand_summary, torch.zeros_like(cand_summary))
        return cp_feat, cand_summary


def compute_comparative_ref_peak_features(
    ref_peak_feat: torch.Tensor | None,
    peak_w_safe: torch.Tensor,
    cand_valid: torch.Tensor,
    peak_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rival-relative reference-spectrum peak alignment features in FP32.

    Args:
        ref_peak_feat: optional ``(B, K, P, 4)`` tensor of
            ``[ref_conserved_support, ref_shifted_support, ref_max_tani_match, c1_peak_match]``.
        peak_w_safe: ``(B, P)`` grass-safe peak weights.
        cand_valid: ``(B, K)`` bool candidate mask.
        peak_valid: ``(B, P)`` bool peak mask.

    Returns:
        ``(ref_cp (B, K, P, 7), ref_summary (B, K, 3))`` in FP32.
    """
    B, K = cand_valid.shape
    P = peak_valid.shape[1]
    dev = cand_valid.device
    if ref_peak_feat is None:
        return (
            torch.zeros((B, K, P, REF_PEAK_COMP_DIM), device=dev, dtype=torch.float32),
            torch.zeros((B, K, 3), device=dev, dtype=torch.float32),
        )

    with torch.autocast(dev.type, enabled=False):
        r = torch.nan_to_num(ref_peak_feat.float(), nan=0.0, posinf=2.0, neginf=0.0).clamp(0.0, 2.0)
        cv = cand_valid.bool()
        pv = peak_valid.bool()
        cp_mask = cv[:, :, None] & pv[:, None, :]

        r_cons = r[..., 0]
        r_shift = r[..., 1]
        r_max_t = r[..., 2]
        r_c1 = r[..., 3]

        loo_cons, _ = _loo_max_and_mean(r_cons, cv)
        loo_shift, _ = _loo_max_and_mean(r_shift, cv)
        loo_c1, _ = _loo_max_and_mean(r_c1, cv)

        m_cons = (r_cons - loo_cons).clamp(-2.0, 2.0)
        m_shift = (r_shift - loo_shift).clamp(-2.0, 2.0)
        m_c1 = (r_c1 - loo_c1).clamp(-2.0, 2.0)

        ref_cp = torch.stack((r_cons, r_shift, r_max_t, r_c1, m_cons, m_shift, m_c1), dim=-1)
        ref_cp = torch.where(cp_mask.unsqueeze(-1), ref_cp, torch.zeros_like(ref_cp))

        w = torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        w_valid = torch.where(cp_mask, w[:, None, :].expand(B, K, P), torch.zeros((B, K, P), device=dev))
        w_den = w_valid.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        s_cons = (w_valid * r_cons).sum(dim=-1, keepdim=True) / w_den
        s_shift = (w_valid * r_shift).sum(dim=-1, keepdim=True) / w_den
        s_c1 = (w_valid * r_c1).sum(dim=-1, keepdim=True) / w_den
        ref_summary = torch.cat((s_cons, s_shift, s_c1), dim=-1)
        ref_summary = torch.where(cv.unsqueeze(-1), ref_summary, torch.zeros_like(ref_summary))
        return ref_cp, ref_summary


def compute_comparative_cand_phys_features(
    cand_phys_feat: torch.Tensor | None,
    cand_valid: torch.Tensor,
    same_formula: torch.Tensor,
    *,
    cand_phys_dim: int = CAND_PHYS_DIM,
    center_s_ret: bool = False,
) -> torch.Tensor:
    """Compute rival-relative candidate-level precursor, Spec2FP, retrieval, C1 & Forward absence features in FP32.

    Args:
        cand_phys_feat: optional ``(B, K, D)`` tensor (``D=8`` v31, ``D=10``/``D=13`` legacy v32, ``D=16`` v32):
            - cols 0..7: ``[log_p_ppm, log_p_iso, s2fp_bit_ll, s2fp_prec, s2fp_rec, s2fp_tani, s2fp_miss, s2fp_cos]``
            - col 8 (v32): ``s_ret`` (Spec2FP retrieval score)
            - col 9 (v32): ``c1_log_lr`` (calibrated C1 log-LR, defaults to 0.0 when absent)
            - col 10 (v32): ``c1_sim_max`` (strictly spectrum-conditioned max C1 cosine, clamped ``[0, 1]``)
            - col 11 (v32): ``c1_frag_max`` (strictly spectrum-conditioned max C1 fragment cosine, clamped ``[0, 1]``)
            - col 12 (v32): ``log1p(max(0, c1_n_matched)) / 4.0`` (clamped ``[0, 3]``)
            - col 13 (v32): ``fwd_ll_obs`` (Forward-v8 observed peak log-likelihood, ``clamp(-200, 50) / 20.0``)
            - col 14 (v32): ``fwd_unmatched_mass`` (Forward-v8 unmatched detectable mass, ``clamp(0, 50) / 5.0``)
            - col 15 (v32): ``fwd_smooth_log_m`` (Forward-v8 smooth log-matched mass, ``clamp(-20, 20) / 5.0``)
        cand_valid: ``(B, K)`` bool candidate mask.
        same_formula: ``(B, K, K)`` symmetric bool matrix ``I(formula_k == formula_j)``.
        cand_phys_dim: target raw feature width (8 for v31, 10/13 legacy v32, 16 for v32). Shorter inputs are
            right-padded with 0.0; wider inputs are sliced to ``cand_phys_dim``.

    Returns:
        ``(B, K, 3 * cand_phys_dim)`` FP32 tensor (raw scaled + all-rival LOO margin + same-formula LOO margin).
    """
    B, K = cand_valid.shape
    D = int(cand_phys_dim)
    dev = cand_valid.device
    if cand_phys_feat is None:
        return torch.zeros((B, K, D * 3), device=dev, dtype=torch.float32)

    with torch.autocast(dev.type, enabled=False):
        x = torch.nan_to_num(cand_phys_feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
        d_in = int(x.shape[-1])
        if d_in < D:
            pad = torch.zeros((B, K, D - d_in), device=dev, dtype=torch.float32)
            x = torch.cat((x, pad), dim=-1)
        elif d_in > D:
            x = x[..., :D]

        cv = cand_valid.bool()
        # Normalize log-likelihoods (cols 0, 1), bit-LL (col 2), bounded Spec2FP moments (cols 3..7),
        # s_ret (col 8), calibrated c1_log_lr (col 9), c1_sim_max (col 10), c1_frag_max (col 11),
        # log1p(max(0, c1_n_matched))/4 (col 12), and Forward-v8 separate absence channels (cols 13..15).
        x_scaled = x.clone()
        if D >= 1:
            x_scaled[..., 0] = x[..., 0].clamp(-20.0, 5.0) / 5.0
        if D >= 2:
            x_scaled[..., 1] = x[..., 1].clamp(-20.0, 5.0) / 5.0
        if D >= 3:
            x_scaled[..., 2] = x[..., 2].clamp(-10.0, 2.0) / 2.0
        if D >= 4:
            hi_s2 = min(8, D)
            x_scaled[..., 3:hi_s2] = x[..., 3:hi_s2].clamp(-2.0, 2.0)
        if D >= 9:
            if center_s_ret:
                # Per-bag valid z-score so Spec2FP-v4 s_ret (eval/serve p50=-26.6, sd=2.6 vs pretrain
                # p50=+5.2, sd=1.4) is location- and scale-invariant and never clipped flat to -5.0.
                # Guards tiny bags (n_valid < 5) and flat bags (sd < 0.5) against noise amplification.
                s8 = x[..., 8]
                cv_f = cv.float()
                n_v = cv_f.sum(dim=-1, keepdim=True)
                m8 = (s8 * cv_f).sum(dim=-1, keepdim=True) / n_v.clamp(min=1.0)
                var8 = (((s8 - m8) ** 2) * cv_f).sum(dim=-1, keepdim=True) / n_v.clamp(min=1.0)
                sd8 = var8.sqrt().clamp(min=0.5)
                z8 = ((s8 - m8) / sd8).clamp(-5.0, 5.0)
                x_scaled[..., 8] = torch.where((n_v >= 5.0) & cv, z8, torch.zeros_like(z8))
            else:
                x_scaled[..., 8] = x[..., 8].clamp(-5.0, 5.0)
        if D >= 10:
            x_scaled[..., 9] = x[..., 9].clamp(-20.0, 20.0) / 5.0
        if D >= 11:
            x_scaled[..., 10] = x[..., 10].clamp(0.0, 1.0)
        if D >= 12:
            x_scaled[..., 11] = x[..., 11].clamp(0.0, 1.0)
        if D >= 13:
            x_scaled[..., 12] = x[..., 12].clamp(0.0, 3.0)
        if D >= 14:
            x_scaled[..., 13] = x[..., 13].clamp(-200.0, 50.0) / 20.0
        if D >= 15:
            x_scaled[..., 14] = x[..., 14].clamp(0.0, 50.0) / 5.0
        if D >= 16:
            x_scaled[..., 15] = x[..., 15].clamp(-20.0, 20.0) / 5.0
        if D > 16:
            x_scaled[..., 16:] = x[..., 16:].clamp(-5.0, 5.0)

        loo_all, _ = _loo_max_and_mean(x_scaled, cv)
        loo_sf, has_sf = _loo_same_formula_max(x_scaled, cv, same_formula)

        m_all = (x_scaled - loo_all).clamp(-5.0, 5.0)
        m_sf = torch.where(has_sf, (x_scaled - loo_sf).clamp(-5.0, 5.0), torch.zeros_like(x_scaled))
        out = torch.cat((x_scaled, m_all, m_sf), dim=-1)
        return torch.where(cv.unsqueeze(-1), out, torch.zeros_like(out))


def compute_ref_peak_alignment(
    query_peak_mz: np.ndarray,
    cand_neutral_mass: np.ndarray,
    ref_peak_mzs: Sequence[np.ndarray],
    ref_peak_ws: Sequence[np.ndarray],
    ref_neutral_mass: np.ndarray,
    ref_spec_sim: np.ndarray,
    cand_ref_tani: np.ndarray,
    *,
    cand_ref_is_c1: np.ndarray | None = None,
    tol_da: float = 0.01,
    ppm_tol: float = 15.0,
    min_shift_da: float = 0.05,
) -> np.ndarray:
    """Align top-R clean-library reference spectra to a query bag's ``P`` peaks for ``K`` candidates.

    Computes 4 strictly prior-free physical peak-alignment channels ``(K, P, 4)``:
      0. ``ref_conserved_support[k, p]``: similarity × Tanimoto weighted conserved match ``|m_q - m_ref| <= tol``.
      1. ``ref_shifted_support[k, p]``: similarity × Tanimoto weighted shifted match
         ``|m_q - (m_ref + M_cand[k] - M_ref[r])| <= tol`` (when ``|M_cand - M_ref| >= min_shift_da``).
      2. ``ref_max_tani_match[k, p]``: ``max_r (Tani(k, r) * sim_r * I(ref_r matches peak p))``.
      3. ``c1_peak_match[k, p]``: ``max_{r: is_c1(k, r)} (sim_r * matched_w_{r, p})``.
    """
    q_mz = np.asarray(query_peak_mz, dtype=np.float64)
    c_mass = np.asarray(cand_neutral_mass, dtype=np.float64)
    K = int(c_mass.shape[0])
    P = int(q_mz.shape[0])
    R = len(ref_peak_mzs)
    out = np.zeros((K, P, REF_PEAK_RAW_DIM), dtype=np.float32)
    if K == 0 or P == 0 or R == 0:
        return out

    r_mass = np.asarray(ref_neutral_mass, dtype=np.float64)
    r_sim = np.clip(np.asarray(ref_spec_sim, dtype=np.float32), 0.0, 1.0)
    tani = np.clip(np.asarray(cand_ref_tani, dtype=np.float32), 0.0, 1.0)
    is_c1 = (
        np.asarray(cand_ref_is_c1, dtype=np.bool_)
        if cand_ref_is_c1 is not None
        else (tani >= 0.9999)
    )
    tol = np.maximum(float(tol_da), float(ppm_tol) * 1e-6 * q_mz)  # (P,)

    def _match_weights_sorted(ref_mz_s: np.ndarray, ref_w_s: np.ndarray, target_mz: np.ndarray, tol_arr: np.ndarray) -> np.ndarray:
        """For each target m/z, return max weight of reference peaks within ``tol_arr`` (0 if none)."""
        if ref_mz_s.size == 0:
            return np.zeros_like(target_mz, dtype=np.float32)
        pos = np.searchsorted(ref_mz_s, target_mz)
        best_w = np.zeros(target_mz.shape, dtype=np.float32)
        lo = pos > 0
        if np.any(lo):
            idx_lo = pos[lo] - 1
            hit_lo = np.abs(ref_mz_s[idx_lo] - target_mz[lo]) <= tol_arr[lo]
            if np.any(hit_lo):
                w_lo = np.zeros(int(lo.sum()), dtype=np.float32)
                w_lo[hit_lo] = ref_w_s[idx_lo[hit_lo]]
                best_w[lo] = np.maximum(best_w[lo], w_lo)
        hi = pos < ref_mz_s.size
        if np.any(hi):
            idx_hi = pos[hi]
            hit_hi = np.abs(ref_mz_s[idx_hi] - target_mz[hi]) <= tol_arr[hi]
            if np.any(hit_hi):
                w_hi = np.zeros(int(hi.sum()), dtype=np.float32)
                w_hi[hit_hi] = ref_w_s[idx_hi[hit_hi]]
                best_w[hi] = np.maximum(best_w[hi], w_hi)
        return best_w

    sim_norm = float(np.sum(r_sim)) + 1e-6
    cons_acc = np.zeros((K, P), dtype=np.float32)
    shift_acc = np.zeros((K, P), dtype=np.float32)
    max_tani = np.zeros((K, P), dtype=np.float32)
    c1_acc = np.zeros((K, P), dtype=np.float32)

    for r in range(R):
        sim_r = float(r_sim[r])
        if sim_r <= 0.0:
            continue
        rmz = np.asarray(ref_peak_mzs[r], dtype=np.float64)
        rw = np.asarray(ref_peak_ws[r], dtype=np.float32)
        if rmz.size == 0:
            continue
        if rmz.size > 1 and np.any(np.diff(rmz) < 0.0):
            ord_r = np.argsort(rmz, kind="mergesort")
            rmz = rmz[ord_r]
            rw = rw[ord_r]
        rw_max = float(np.max(rw))
        if rw_max > 0.0:
            rw = (rw / rw_max).astype(np.float32)

        t_col = tani[:, r]  # (K,)
        w_kr = (sim_r * t_col).astype(np.float32)  # (K,)

        # 1. Conserved peak match (independent of candidate mass -> O(P log P_ref)).
        cons_w_p = _match_weights_sorted(rmz, rw, q_mz, tol)  # (P,)
        cons_hit_p = cons_w_p > 0.0
        if np.any(cons_hit_p):
            cons_acc += w_kr[:, None] * cons_w_p[None, :]
            max_tani = np.maximum(max_tani, w_kr[:, None] * cons_hit_p[None, :].astype(np.float32))
            c1_k = is_c1[:, r]
            if np.any(c1_k):
                c1_acc[c1_k] = np.maximum(c1_acc[c1_k], sim_r * cons_w_p[None, :])

        # 2. Mass-shifted match: group candidates by rounded delta_M (exact for same-formula candidates!).
        dm_k = c_mass - float(r_mass[r])  # (K,)
        valid_shift = np.isfinite(dm_k) & (np.abs(dm_k) >= float(min_shift_da)) & (w_kr > 0.0)
        if np.any(valid_shift):
            # Quantize to 1e-4 Da so same-formula isomers share one vectorized searchsorted call!
            dm_keys = np.round(dm_k[valid_shift] * 1e4).astype(np.int64)
            uniq_keys, inv = np.unique(dm_keys, return_inverse=True)
            shift_idxs = np.flatnonzero(valid_shift)
            for ui, ukey in enumerate(uniq_keys.tolist()):
                dm_val = float(ukey) * 1e-4
                target_shifted = q_mz - dm_val
                sh_w_p = _match_weights_sorted(rmz, rw, target_shifted, tol)
                sh_hit_p = sh_w_p > 0.0
                if not np.any(sh_hit_p):
                    continue
                ks = shift_idxs[inv == ui]
                shift_acc[ks] += w_kr[ks, None] * sh_w_p[None, :]
                max_tani[ks] = np.maximum(max_tani[ks], w_kr[ks, None] * sh_hit_p[None, :].astype(np.float32))

    out[:, :, 0] = np.clip(cons_acc / sim_norm, 0.0, 2.0)
    out[:, :, 1] = np.clip(shift_acc / sim_norm, 0.0, 2.0)
    out[:, :, 2] = np.clip(max_tani, 0.0, 1.0)
    out[:, :, 3] = np.clip(c1_acc, 0.0, 1.0)
    return out


def compute_spec2fp_bit_agreement(
    query_bit_probs: np.ndarray,
    cand_bits: np.ndarray,
    *,
    high_conf_thresh: float = 0.7,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute 6 strictly prior-free Spec2FP bit-posterior agreement features ``(K, 6)``:

    ``[s2fp_bit_ll, s2fp_prec, s2fp_rec, s2fp_tani_exp, s2fp_top_miss, s2fp_cos]``.
    """
    p = np.clip(np.asarray(query_bit_probs, dtype=np.float32).reshape(-1), eps, 1.0 - eps)  # (D,)
    b = np.clip(np.asarray(cand_bits, dtype=np.float32), 0.0, 1.0)  # (K, D)
    K, D = b.shape
    if K == 0 or D == 0:
        return np.zeros((K, 6), dtype=np.float32)

    log_p = np.log(p)
    log_1mp = np.log(1.0 - p)
    # Mean Bernoulli log-likelihood per bit.
    bit_ll = (b @ log_p + (1.0 - b) @ log_1mp) / float(D)

    dot = b @ p  # (K,)
    sum_b = b.sum(axis=1)  # (K,)
    sum_p = float(p.sum())
    prec = dot / np.maximum(sum_b, 1e-4)
    rec = dot / max(sum_p, 1e-4)
    union_exp = sum_b + sum_p - dot
    tani_exp = dot / np.maximum(union_exp, 1e-4)

    hc = p >= float(high_conf_thresh)
    if np.any(hc):
        p_hc = p[hc]
        miss = ((1.0 - b[:, hc]) @ p_hc) / max(float(p_hc.sum()), 1e-4)
    else:
        miss = np.zeros(K, dtype=np.float32)

    norm_p = math.sqrt(float(np.dot(p, p))) + 1e-6
    norm_b = np.sqrt(np.maximum((b * b).sum(axis=1), 0.0)) + 1e-6
    cos = dot / (norm_b * norm_p)

    return np.column_stack((bit_ll, prec, rec, tani_exp, miss, cos)).astype(np.float32)


class DeltaMPairBias(nn.Module):
    """Pairwise ``Δm = m_p - m_q`` attention bias ``(B, H, P, P)`` with log-RBF + exact NL detectors."""

    def __init__(self, n_heads: int, *, rbf_bins: int = 24, nl_tol_da: float = 0.015) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.rbf_bins = int(rbf_bins)
        self.nl_tol_da = float(nl_tol_da)

        centers = torch.linspace(0.0, math.log1p(500.0), self.rbf_bins, dtype=torch.float32)
        step = float(centers[1] - centers[0]) if self.rbf_bins > 1 else 1.0
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.register_buffer("rbf_inv_2var", torch.tensor(0.5 / (step * step), dtype=torch.float32), persistent=False)
        self.register_buffer(
            "nl_masses",
            torch.tensor(EXACT_DELTA_M_SPACINGS, dtype=torch.float32),
            persistent=False,
        )
        in_dim = self.rbf_bins + len(EXACT_DELTA_M_SPACINGS) + 1
        hidden = max(32, self.n_heads * 8)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, self.n_heads)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, peak_mz: torch.Tensor, peak_valid: torch.Tensor) -> torch.Tensor:
        """Compute ``(B, H, P, P)`` attention bias in FP32."""
        with torch.autocast(peak_mz.device.type, enabled=False):
            mz = torch.nan_to_num(peak_mz.float(), nan=0.0, posinf=0.0, neginf=0.0)
            dm = mz[:, :, None] - mz[:, None, :]
            abs_dm = dm.abs()
            sign_dm = torch.tanh(dm * 2.0).unsqueeze(-1)

            log_dm = torch.log1p(abs_dm.clamp(max=2000.0)).unsqueeze(-1)
            rbf = torch.exp(-((log_dm - self.rbf_centers) ** 2) * self.rbf_inv_2var)

            nl_diff = (abs_dm.unsqueeze(-1) - self.nl_masses) / self.nl_tol_da
            nl_det = torch.exp(-0.5 * (nl_diff.clamp(-12.0, 12.0) ** 2))

            pair_feat = torch.cat((rbf, nl_det, sign_dm), dim=-1)
            pair_mask = peak_valid[:, :, None] & peak_valid[:, None, :]
            bias = self.fc2(F.gelu(self.fc1(pair_feat)))
            bias = torch.where(pair_mask.unsqueeze(-1), bias, torch.zeros_like(bias))
            return bias.permute(0, 3, 1, 2).contiguous()


_CUDA_FLEX_CAP_CACHE: dict[int, bool] = {}


@torch._dynamo.assume_constant_result
def _cuda_supports_flex_attention(device: torch.device) -> bool:
    """Return True when ``device`` is an Ampere+ CUDA GPU (SM >= 8.0) suitable for Triton ``flex_attention``."""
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
    """Return the dtype that ``nn.Linear`` (QKV projection) produces under the current autocast context."""
    dev_type = x.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _build_key_pad_bias(key_valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Build compact ``(B, 1, 1, L)`` additive key-padding bias with all-masked-row safety."""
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


def _safe_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: torch.Tensor,
    key_valid: torch.Tensor,
    *,
    dropout_p: float,
    training: bool,
) -> torch.Tensor:
    """FP16/BF16-safe scaled dot-product attention with additive bias and all-masked-row guard."""
    pad_bias = _build_key_pad_bias(key_valid, q.dtype)
    total_bias = attn_bias.to(q.dtype) + pad_bias
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=total_bias,
        dropout_p=dropout_p if training else 0.0,
    )


class _AxialSelfAttention(nn.Module):
    """Pre-LN Multi-Head Self-Attention with additive attention bias + FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        N, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(N, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = _safe_sdpa(q, k, v, attn_bias, valid, dropout_p=self.dropout, training=self.training)
        out = out.transpose(1, 2).reshape(N, L, D)
        x = x + self.drop1(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return torch.where(valid.unsqueeze(-1), x, torch.zeros_like(x))

    def forward_grouped(
        self,
        x: torch.Tensor,
        total_bias: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Grouped axial self-attention on ``x (B, G, L, D)`` with compact ``total_bias (B, H, L, L)``.

        Never materializes the ``G``-expanded ``(B*G, H, L, L)`` bias tensor:
          - Compiled Ampere+ CUDA (SM >= 8.0, power-of-2 ``head_dim >= 16``): fused Triton
            ``flex_attention`` with ``score_mod`` reading ``total_bias[b // G, h, q, kv]`` directly.
          - Eager CUDA (e.g. Kaggle T4 FP16 serving) or non-Flex CUDA: per-bag 4D
            ``EFFICIENT_ATTENTION`` with zero-copy stride-0 ``total_bias[bi:bi+1].expand(G, H, L, L)``.
          - CPU: 5D broadcast ``F.scaled_dot_product_attention`` with ``total_bias.unsqueeze(1)``.
        """
        B, G, L, D = x.shape
        H = self.n_heads
        Dh = self.head_dim
        h = self.norm1(x)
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

            def _score_mod(
                score: torch.Tensor,
                b: torch.Tensor,
                h_idx: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                return score + bias_d[b // G, h_idx, q_idx, kv_idx]

            out = _flex_attention(q, k, v, score_mod=_score_mod)
            out = out.transpose(1, 2).reshape(B, G, L, D)
        elif h.is_cuda:
            qkv = self.qkv(h).reshape(B, G, L, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias_d = total_bias.to(q.dtype)
            if B == 1:
                out = F.scaled_dot_product_attention(
                    q[0],
                    k[0],
                    v[0],
                    attn_mask=bias_d.expand(G, H, L, L),
                    dropout_p=dp,
                ).unsqueeze(0)
            else:
                outs = [
                    F.scaled_dot_product_attention(
                        q[bi],
                        k[bi],
                        v[bi],
                        attn_mask=bias_d[bi : bi + 1].expand(G, H, L, L),
                        dropout_p=dp,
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

        x = x + self.drop1(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        if valid_mask is not None:
            x = torch.where(valid_mask, x, torch.zeros_like(x))
        return x


class AxialComparativeBlock(nn.Module):
    """One axial layer: Peak-axis attention (with Δm bias) -> Candidate-axis attention (with same-formula bias)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.peak_attn = _AxialSelfAttention(d_model, n_heads, d_ff, dropout=dropout)
        self.cand_attn = _AxialSelfAttention(d_model, n_heads, d_ff, dropout=dropout)
        self.same_formula_bias = nn.Parameter(torch.zeros(n_heads))

    def forward(
        self,
        h: torch.Tensor,
        cand_valid: torch.Tensor,
        peak_valid: torch.Tensor,
        dm_bias: torch.Tensor,
        same_formula: torch.Tensor,
        *,
        dm_total: torch.Tensor | None = None,
        cand_pad_bias: torch.Tensor | None = None,
        sf_float: torch.Tensor | None = None,
        cp_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        H = dm_bias.shape[1]
        dt = _effective_attn_dtype(h)

        if dm_total is None:
            dm_total = dm_bias.to(dt) + _build_key_pad_bias(peak_valid, dt)
        if cand_pad_bias is None:
            cand_pad_bias = _build_key_pad_bias(cand_valid, dt)
        if sf_float is None:
            sf_float = same_formula.to(dt)[:, None, :, :]
        if cp_mask is None:
            cp_mask = cand_valid[:, :, None] & peak_valid[:, None, :]

        # Peak-axis attention on (B, K, P, D) with compact (B, H, P, P) dm_total.
        h = self.peak_attn.forward_grouped(h, dm_total)

        # Candidate-axis attention on (B, P, K, D) with compact (B, H, K, K) sf_total.
        hc = h.permute(0, 2, 1, 3)
        sf_total = sf_float * self.same_formula_bias.to(dt).view(1, H, 1, 1) + cand_pad_bias
        hc = self.cand_attn.forward_grouped(hc, sf_total)
        h = hc.permute(0, 2, 1, 3)

        return torch.where(cp_mask.unsqueeze(-1), h, torch.zeros_like(h))


class MolMotifPooler(nn.Module):
    """Lightweight multi-head attention pooler turning ``MolGraphormer`` atom embeddings
    ``h_atoms (N, L, d_in)`` into ``M`` compact motif/substructure tokens ``(N, M, d_motif)``.

    Permutation-invariant over atoms, safe on all-masked/unparsable graphs (outputs exact 0.0),
    and usable both frozen (offline/serving motif-bank extraction) and trainable end-to-end.
    """

    def __init__(
        self,
        d_in: int = 512,
        n_motifs: int = DEFAULT_MOTIF_TOKENS,
        d_motif: int = DEFAULT_MOTIF_DIM,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_motif % n_heads != 0:
            raise ValueError(f"d_motif ({d_motif}) must be divisible by n_heads ({n_heads})")
        self.d_in = int(d_in)
        self.n_motifs = int(n_motifs)
        self.d_motif = int(d_motif)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_motif // self.n_heads

        self.in_norm = nn.LayerNorm(self.d_in)
        self.motif_queries = nn.Parameter(torch.empty(self.n_motifs, self.d_motif))
        nn.init.orthogonal_(self.motif_queries)
        self.k_proj = nn.Linear(self.d_in, self.d_motif)
        self.v_proj = nn.Linear(self.d_in, self.d_motif)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.out_proj = nn.Linear(self.d_motif, self.d_motif)
        self.out_norm = nn.LayerNorm(self.d_motif)

    def forward(self, h_atoms: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Pool ``h_atoms (N, L, d_in)`` with ``valid_mask (N, L)`` -> ``(N, M, d_motif)``."""
        N, L, _ = h_atoms.shape
        if N == 0:
            return h_atoms.new_zeros((0, self.n_motifs, self.d_motif))

        vm = valid_mask.bool()
        any_valid = vm.any(dim=-1, keepdim=True)  # (N, 1)
        safe_vm = vm.clone()
        safe_vm[:, 0] = safe_vm[:, 0] | (~any_valid[:, 0])

        with torch.autocast(h_atoms.device.type, enabled=False):
            h = self.in_norm(torch.nan_to_num(h_atoms.float(), nan=0.0, posinf=0.0, neginf=0.0))
            k = self.k_proj(h).view(N, L, self.n_heads, self.head_dim).transpose(1, 2)  # (N, H, L, dh)
            v = self.v_proj(h).view(N, L, self.n_heads, self.head_dim).transpose(1, 2)
            q = (
                self.motif_queries.float()
                .view(1, self.n_motifs, self.n_heads, self.head_dim)
                .expand(N, -1, -1, -1)
                .transpose(1, 2)
            )  # (N, H, M, dh)

            logits = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)  # (N, H, M, L)
            logits = logits.masked_fill(~safe_vm[:, None, None, :], -1e9)
            attn = torch.softmax(logits, dim=-1)
            attn = torch.where(vm[:, None, None, :], attn, torch.zeros_like(attn))
            attn = self.attn_drop(attn)

            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(N, self.n_motifs, self.d_motif)
            out = self.out_norm(self.out_proj(ctx))
            out = torch.where(any_valid.unsqueeze(-1), out, torch.zeros_like(out))
            return out


class PeakMotifCrossAttention(nn.Module):
    """Zero-initialized gated Peak <-> Motif cross-attention residual with within-slate rival-relative score.

    Given peak states ``h (B, K, P, d_model)`` and candidate motif tokens ``cand_motif_emb (B, K, M, D_motif)``:
      1. Projects ``cand_motif_emb`` -> ``(B, K, M, d_model)``.
      2. Runs per-candidate multi-head cross-attention ``[B*K, P, d_model] -> [B*K, M, d_model]``.
      3. Computes per-peak motif-compatibility score ``S[b, k, p]`` from cross-attention logits and its
         exact O(K) within-slate rival margins ``S[k, p] - max_{j != k} S[j, p]`` and same-formula margin.
      4. Injects both context and rival-relative score features via a strictly zero-initialized gate
         ``tanh(res_gate)`` so at initialization the branch is an exact identity (output delta == 0.0).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        motif_dim: int = DEFAULT_MOTIF_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.motif_dim = int(motif_dim)

        self.motif_proj = nn.Sequential(
            nn.LayerNorm(self.motif_dim),
            nn.Linear(self.motif_dim, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.q_norm = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.score_head = nn.Linear(self.n_heads, 1)
        self.score_to_h = nn.Linear(6, self.d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        # Exact zero-init gate: at init tanh(0) == 0 -> exact identity even on warm-started E!
        self.res_gate = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        cand_motif_emb: torch.Tensor,
        peak_w_safe: torch.Tensor,
        cand_valid: torch.Tensor,
        peak_valid: torch.Tensor,
        same_formula: torch.Tensor,
    ) -> torch.Tensor:
        B, K, P, D = h.shape
        if cand_motif_emb.ndim != 4:
            raise ValueError(
                f"cand_motif_emb must have shape (B, K, M, D_motif), got {tuple(cand_motif_emb.shape)}"
            )
        if cand_motif_emb.shape[0] != B or cand_motif_emb.shape[1] != K or cand_motif_emb.shape[3] != self.motif_dim:
            raise ValueError(
                f"cand_motif_emb shape {tuple(cand_motif_emb.shape)} incompatible with "
                f"(B={B}, K={K}, M=*, D_motif={self.motif_dim})"
            )
        M = cand_motif_emb.shape[2]
        cv = cand_valid.bool()
        pv = peak_valid.bool()
        cp_mask = cv[:, :, None] & pv[:, None, :]

        m_raw = torch.nan_to_num(cand_motif_emb.to(h.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        motif_nonzero = m_raw.detach().float().abs().sum(dim=-1) > 0.0  # (B, K, M)
        motif_valid = cv[:, :, None] & motif_nonzero  # (B, K, M)
        has_motif = motif_valid.any(dim=-1)  # (B, K)
        cpm_mask = cp_mask & has_motif[:, :, None]  # (B, K, P)

        m_emb = self.motif_proj(m_raw)  # (B, K, M, D)
        q = self.q_proj(self.q_norm(h)).reshape(B * K, P, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(m_emb).reshape(B * K, M, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (BK, H, M, dh)

        with torch.autocast(h.device.type, enabled=False):
            q32 = q.float()
            k32 = k.float()
            v32 = v.float()
            logits = torch.matmul(q32, k32.transpose(-2, -1)) * (self.head_dim**-0.5)  # (BK, H, P, M)

            mv_bk = motif_valid.reshape(B * K, M)
            any_mv = mv_bk.any(dim=-1, keepdim=True)
            safe_mv = mv_bk.clone()
            safe_mv[:, 0] = safe_mv[:, 0] | (~any_mv[:, 0])

            logits_masked = logits.masked_fill(~safe_mv[:, None, None, :], -1e9)
            attn_w = torch.softmax(logits_masked, dim=-1)
            attn_w = torch.where(mv_bk[:, None, None, :], attn_w, torch.zeros_like(attn_w))
            attn_w_drop = self.attn_drop(attn_w)
            ctx = torch.matmul(attn_w_drop, v32).transpose(1, 2).contiguous().reshape(B, K, P, D)

            # Per-peak motif-compatibility score S[b, k, p] and exact O(K) rival-relative margins.
            lse = torch.logsumexp(logits_masked, dim=-1)  # (BK, H, P)
            lse = lse.reshape(B, K, self.n_heads, P).permute(0, 1, 3, 2)  # (B, K, P, H)
            S = self.score_head(lse).squeeze(-1)  # (B, K, P)
            S = torch.where(cpm_mask, S.clamp(-20.0, 20.0), torch.zeros_like(S))

            loo_max_S, mean_S = _loo_max_and_mean(S, cv)
            sf_max_S, has_sf = _loo_same_formula_max(S, cv, same_formula)
            margin_all_S = (S - loo_max_S).clamp(-10.0, 10.0)
            delta_mean_S = (S - mean_S).clamp(-10.0, 10.0)
            margin_sf_S = torch.where(has_sf, (S - sf_max_S).clamp(-10.0, 10.0), torch.zeros_like(S))

            w_bkp = torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)[:, None, :]
            w_margin_all_S = (w_bkp * margin_all_S).clamp(-5.0, 5.0)
            w_margin_sf_S = (w_bkp * margin_sf_S).clamp(-5.0, 5.0)

            score_feat = torch.stack(
                (
                    S / 5.0,
                    margin_all_S / 5.0,
                    delta_mean_S / 5.0,
                    margin_sf_S / 5.0,
                    w_margin_all_S,
                    w_margin_sf_S,
                ),
                dim=-1,
            )
            score_feat = torch.where(cpm_mask.unsqueeze(-1), score_feat, torch.zeros_like(score_feat))

        delta_h = self.drop(self.out_proj(ctx.to(h.dtype)) + self.score_to_h(score_feat.to(h.dtype)))
        delta_h = torch.where(cpm_mask.unsqueeze(-1), delta_h, torch.zeros_like(delta_h))
        gate = torch.tanh(self.res_gate).to(h.dtype).view(1, 1, 1, D)
        h_out = h + gate * delta_h
        return torch.where(cp_mask.unsqueeze(-1), h_out, torch.zeros_like(h_out))


def _resolve_molencoder_ckpt(ckpt_path: Path | str | None) -> Path:
    p = Path(ckpt_path) if ckpt_path is not None else DEFAULT_MOLENCODER_CKPT
    if p.exists():
        return p
    if not p.is_absolute():
        # Worktrees often keep large checkpoints under the main repo root.
        for parent in Path(__file__).resolve().parents:
            cand = parent / p
            if cand.exists():
                return cand
    return p


def load_frozen_mol_encoder(
    ckpt_path: Path | str | None = None,
    *,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load frozen ``MolGraphormer`` 12M SSL trunk from ``best.pt`` (eval mode, ``requires_grad=False``)."""
    from casmi.molencoder import MolGraphormer, MolGraphormerConfig

    resolved = _resolve_molencoder_ckpt(ckpt_path)
    ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    valid_fields = set(MolGraphormerConfig.__dataclass_fields__.keys())
    cfg = MolGraphormerConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
    encoder = MolGraphormer(cfg)

    sd = ckpt["encoder_state_dict"] if isinstance(ckpt, dict) and "encoder_state_dict" in ckpt else ckpt
    clean_sd = {k.removeprefix("_orig_mod.").removeprefix("encoder."): v for k, v in sd.items()}
    encoder.load_state_dict(clean_sd, strict=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder.to(device)


def extract_mol_motif_tokens(
    encoder: nn.Module,
    pooler: MolMotifPooler,
    atom_feat: torch.Tensor,
    valid_mask: torch.Tensor,
    bond_u: torch.Tensor,
    bond_v: torch.Tensor,
    bond_code: torch.Tensor,
    bond_valid: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float16,
    pooler_grad: bool = False,
) -> torch.Tensor:
    """Run frozen ``MolGraphormer`` trunk + ``MolMotifPooler`` -> ``(N, M, D_motif)`` motif tokens."""
    from casmi.molencoder import build_gpu_pair_matrices

    dev = next(encoder.parameters()).device
    af = atom_feat.to(dev, dtype=torch.long, non_blocking=True)
    vm = valid_mask.to(dev, dtype=torch.bool, non_blocking=True)
    bu = bond_u.to(dev, dtype=torch.long, non_blocking=True)
    bv = bond_v.to(dev, dtype=torch.long, non_blocking=True)
    bc = bond_code.to(dev, dtype=torch.long, non_blocking=True)
    bval = bond_valid.to(dev, dtype=torch.bool, non_blocking=True)
    max_spd = int(getattr(getattr(encoder, "cfg", None), "max_spd", 8))

    with torch.no_grad():
        spd_mat, edge_mat = build_gpu_pair_matrices(bu, bv, bc, bval, vm, max_spd=max_spd)
        if dev.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, h_atoms = encoder(af, vm, spd_mat, edge_mat, normalize=False)
        else:
            _, h_atoms = encoder(af, vm, spd_mat, edge_mat, normalize=False)

    pool_dev = next(pooler.parameters()).device
    if pooler_grad:
        motifs = pooler(h_atoms.to(pool_dev), vm.to(pool_dev))
    else:
        with torch.no_grad():
            motifs = pooler(h_atoms.to(pool_dev), vm.to(pool_dev))
    return motifs.to(dtype=dtype)


def _resolve_graph_cache() -> Any | None:
    """Return the shared ``graph_drawn_a9_b3`` cache if available (skipped when ``CASMI_CACHE_ROOT`` is overridden)."""
    import os

    if os.environ.get("CASMI_CACHE_ROOT"):
        return None
    try:
        from casmi.structure.graph import graph_cache

        gc = graph_cache()
        if gc.root.exists() and len(gc) > 0:
            return gc
        for parent in Path(__file__).resolve().parents:
            cand_cache = parent / "data/cache"
            if cand_cache.is_dir():
                gc2 = graph_cache(cand_cache)
                if gc2.root.exists() and len(gc2) > 0:
                    return gc2
    except Exception:
        return None
    return None


def _scatter_cached_graphs(
    store_rows: np.ndarray,
    src_atom: np.ndarray,
    src_atom_off: np.ndarray,
    src_bond: np.ndarray,
    src_bfeat: np.ndarray,
    src_bond_off: np.ndarray,
    dst_atom: np.ndarray,
    dst_atom_off: np.ndarray,
    dst_bond: np.ndarray,
    dst_bfeat: np.ndarray,
    dst_bond_off: np.ndarray,
    max_vals: np.ndarray,
    max_atoms: int,
) -> None:
    """Copy and clip cached ``graph_drawn_a9_b3`` records into pre-allocated CSR arrays."""
    from numba import njit

    @njit(cache=True)
    def _kernel(
        rows: np.ndarray,
        sa: np.ndarray,
        sao: np.ndarray,
        sb: np.ndarray,
        sbf: np.ndarray,
        sbo: np.ndarray,
        da: np.ndarray,
        dao: np.ndarray,
        db: np.ndarray,
        dbf: np.ndarray,
        dbo: np.ndarray,
        mvals: np.ndarray,
        max_a: int,
    ) -> None:
        n = len(rows)
        for i in range(n):
            r = rows[i]
            if r < 0:
                continue
            a0 = sao[r]
            a1 = sao[r + 1]
            na = a1 - a0
            if na <= 0 or na > max_a:
                continue
            out_a = dao[i]
            for k in range(na):
                for j in range(9):
                    v = int(sa[a0 + k, j])
                    if j == 2:
                        if v < 0:
                            v = 0
                        elif v > 4:
                            v = 4
                    elif j == 3:
                        if v < -2:
                            v = -2
                        elif v > 2:
                            v = 2
                        v += 2
                    if v < 0:
                        v = 0
                    elif v > int(mvals[j]):
                        v = int(mvals[j])
                    da[out_a + k, j] = np.uint8(v)
            b0 = sbo[r]
            b1 = sbo[r + 1]
            nb = b1 - b0
            out_b = dbo[i]
            for k in range(nb):
                db[out_b + k, 0] = sb[b0 + k, 0]
                db[out_b + k, 1] = sb[b0 + k, 1]
                dbf[out_b + k, 0] = np.uint8(sbf[b0 + k, 0])
                dbf[out_b + k, 1] = np.uint8(sbf[b0 + k, 1])
                dbf[out_b + k, 2] = np.uint8(sbf[b0 + k, 2])

    _kernel(
        store_rows,
        src_atom,
        src_atom_off,
        src_bond,
        src_bfeat,
        src_bond_off,
        dst_atom,
        dst_atom_off,
        dst_bond,
        dst_bfeat,
        dst_bond_off,
        max_vals,
        int(max_atoms),
    )


def _featurize_smiles_csr(
    unique_smiles: Sequence[str],
    *,
    max_atoms: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert SMILES into clipped ``graph_drawn_a9_b3`` CSR arrays for ``MolGraphormer``.

    Reads precomputed records from the shared ``graph_drawn_a9_b3`` store when available and falls
    back to RDKit ``drawn_graph`` only for uncached SMILES (bit-identical output).
    """
    from rdkit import Chem, RDLogger

    from casmi.molencoder.model import ATOM_FEAT_DIMS
    from casmi.structure.graph import drawn_graph

    RDLogger.DisableLog("rdApp.*")
    n = len(unique_smiles)
    if n == 0:
        z0 = np.zeros(1, dtype=np.int64)
        return (
            np.zeros((0, 9), dtype=np.uint8),
            z0,
            np.zeros((0, 2), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.uint8),
            z0.copy(),
            np.zeros(0, dtype=np.int32),
        )

    max_vals = np.asarray([d - 1 for d in ATOM_FEAT_DIMS], dtype=np.int8)

    gc = _resolve_graph_cache() if n >= 64 else None
    if gc is not None:
        import polars as pl

        smi_list = [str(s) for s in unique_smiles]
        found_df = gc.found(pl.Series("smiles", smi_list))
        joined = (
            pl.DataFrame({"smiles": smi_list})
            .join(found_df, on="smiles", how="left")
            .select(pl.col("row").fill_null(-1))
        )
        store_rows = joined["row"].to_numpy().astype(np.int64, copy=False)
        cols = gc.columns()
        src_atom = cols["atom"]
        src_atom_off = cols["atom_off"]
        src_bond = cols["bond"]
        src_bfeat = cols["bond_feat"]
        src_bond_off = cols["bond_off"]

        n_atoms_arr = np.zeros(n, dtype=np.int32)
        n_bonds_arr = np.zeros(n, dtype=np.int32)
        hit_mask = store_rows >= 0
        if np.any(hit_mask):
            hit_r = store_rows[hit_mask]
            na_hit = (src_atom_off[hit_r + 1] - src_atom_off[hit_r]).astype(np.int64)
            nb_hit = (src_bond_off[hit_r + 1] - src_bond_off[hit_r]).astype(np.int64)
            ok_hit = (na_hit > 0) & (na_hit <= max_atoms)
            n_atoms_arr[hit_mask] = np.where(ok_hit, na_hit, 0).astype(np.int32)
            n_bonds_arr[hit_mask] = np.where(ok_hit, nb_hit, 0).astype(np.int32)

        miss_idx = np.flatnonzero(~hit_mask)
        miss_graphs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for i in miss_idx.tolist():
            smi = smi_list[i]
            mol = Chem.MolFromSmiles(smi) if smi else None
            atoms, bonds, bfeats = drawn_graph(mol)
            na = int(atoms.shape[0])
            if 0 < na <= max_atoms:
                a_clip = atoms.copy()
                a_clip[:, 2] = np.clip(a_clip[:, 2], 0, 4)
                a_clip[:, 3] = np.clip(a_clip[:, 3], -2, 2) + 2
                a_clip = np.clip(a_clip, 0, max_vals).astype(np.uint8)
                miss_graphs[i] = (a_clip, bonds.astype(np.uint8, copy=False), bfeats.astype(np.uint8, copy=False))
                n_atoms_arr[i] = na
                n_bonds_arr[i] = int(bonds.shape[0])

        atom_off = np.zeros(n + 1, dtype=np.int64)
        bond_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(n_atoms_arr, out=atom_off[1:])
        np.cumsum(n_bonds_arr, out=bond_off[1:])

        atom_arr = np.empty((int(atom_off[-1]), 9), dtype=np.uint8)
        bond_arr = np.empty((int(bond_off[-1]), 2), dtype=np.uint8)
        bfeat_arr = np.empty((int(bond_off[-1]), 3), dtype=np.uint8)

        if np.any(hit_mask):
            _scatter_cached_graphs(
                store_rows,
                src_atom,
                src_atom_off,
                src_bond,
                src_bfeat,
                src_bond_off,
                atom_arr,
                atom_off,
                bond_arr,
                bfeat_arr,
                bond_off,
                max_vals,
                max_atoms,
            )
        for i, (a_clip, b_u8, bf_u8) in miss_graphs.items():
            atom_arr[atom_off[i] : atom_off[i + 1]] = a_clip
            bond_arr[bond_off[i] : bond_off[i + 1]] = b_u8
            bfeat_arr[bond_off[i] : bond_off[i + 1]] = bf_u8
        return atom_arr, atom_off, bond_arr, bfeat_arr, bond_off, n_atoms_arr

    atom_off = np.zeros(n + 1, dtype=np.int64)
    bond_off = np.zeros(n + 1, dtype=np.int64)
    n_atoms_arr = np.zeros(n, dtype=np.int32)
    atom_chunks: list[np.ndarray] = []
    bond_chunks: list[np.ndarray] = []
    bfeat_chunks: list[np.ndarray] = []

    for i, smi in enumerate(unique_smiles):
        mol = Chem.MolFromSmiles(str(smi)) if smi else None
        atoms, bonds, bfeats = drawn_graph(mol)
        na = int(atoms.shape[0])
        if na == 0 or na > max_atoms:
            atom_off[i + 1] = atom_off[i]
            bond_off[i + 1] = bond_off[i]
            continue
        a_clip = atoms.copy()
        a_clip[:, 2] = np.clip(a_clip[:, 2], 0, 4)
        a_clip[:, 3] = np.clip(a_clip[:, 3], -2, 2) + 2
        a_clip = np.clip(a_clip, 0, max_vals).astype(np.uint8)
        atom_chunks.append(a_clip)
        bond_chunks.append(bonds.astype(np.uint8, copy=False))
        bfeat_chunks.append(bfeats.astype(np.uint8, copy=False))
        n_atoms_arr[i] = na
        atom_off[i + 1] = atom_off[i] + na
        bond_off[i + 1] = bond_off[i] + int(bonds.shape[0])

    atom_arr = np.concatenate(atom_chunks, axis=0) if atom_chunks else np.zeros((0, 9), dtype=np.uint8)
    bond_arr = np.concatenate(bond_chunks, axis=0) if bond_chunks else np.zeros((0, 2), dtype=np.uint8)
    bfeat_arr = np.concatenate(bfeat_chunks, axis=0) if bfeat_chunks else np.zeros((0, 3), dtype=np.uint8)
    return atom_arr, atom_off, bond_arr, bfeat_arr, bond_off, n_atoms_arr


def extract_motif_bank_for_smiles(
    unique_smiles: Sequence[str],
    *,
    encoder: nn.Module | None = None,
    pooler: MolMotifPooler | None = None,
    ckpt_path: Path | str | None = None,
    device: torch.device | str | None = None,
    batch_size: int = 512,
    n_motifs: int = DEFAULT_MOTIF_TOKENS,
    d_motif: int = DEFAULT_MOTIF_DIM,
    n_heads: int = 4,
    pooler_seed: int = 2026,
    dtype: torch.dtype = torch.float16,
    cache_path: Path | str | None = None,
) -> torch.Tensor:
    """Extract cached ``(N_unique, M, D_motif)`` FP16 motif-token bank for unique candidate SMILES.

    Runs frozen ``MolGraphormer 12M SSL`` ONCE per unique SMILES in length-bucketed static-shape batches
    (small ``n_atoms <= 47`` -> ``max_len=48, max_bonds=64``; large ``48..96`` -> ``max_len=97, max_bonds=128``).
    Unparsable or empty SMILES receive exact zeros.
    """
    n_in = len(unique_smiles)
    if n_in == 0:
        return torch.zeros((0, n_motifs, d_motif), dtype=dtype)

    smiles_list = [str(s) for s in unique_smiles]
    smi_hash = hashlib.sha256("\n".join(smiles_list).encode("utf-8")).hexdigest()[:16]
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            cached = torch.load(cp, map_location="cpu", weights_only=False)
            if (
                isinstance(cached, dict)
                and cached.get("smiles_hash") == smi_hash
                and cached.get("n_motifs") == int(n_motifs)
                and cached.get("d_motif") == int(d_motif)
                and isinstance(cached.get("bank"), torch.Tensor)
                and cached["bank"].shape == (n_in, n_motifs, d_motif)
            ):
                return cached["bank"].to(dtype=dtype)

    # Deduplicate internally in case caller passed repeated SMILES.
    uniq_map: dict[str, int] = {}
    uniq_smiles: list[str] = []
    inv_idx = np.empty(n_in, dtype=np.int64)
    for i, s in enumerate(smiles_list):
        u = uniq_map.get(s)
        if u is None:
            u = len(uniq_smiles)
            uniq_map[s] = u
            uniq_smiles.append(s)
        inv_idx[i] = u

    if device is None:
        dev = (
            next(encoder.parameters()).device
            if encoder is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)

    if encoder is None:
        encoder = load_frozen_mol_encoder(ckpt_path=ckpt_path, device=dev)
    else:
        encoder = encoder.eval().to(dev)

    if pooler is None:
        d_in = int(getattr(getattr(encoder, "cfg", None), "d_model", 512))
        rng_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(int(pooler_seed))
            pooler = MolMotifPooler(d_in=d_in, n_motifs=n_motifs, d_motif=d_motif, n_heads=n_heads)
        finally:
            torch.random.set_rng_state(rng_state)
        pooler = pooler.eval().to(dev)
    else:
        pooler = pooler.eval().to(dev)

    from casmi.molencoder.data import _collate_bucket_numba

    atom_arr, atom_off, bond_arr, bfeat_arr, bond_off, n_atoms_arr = _featurize_smiles_csr(uniq_smiles, max_atoms=128)
    n_uniq = len(uniq_smiles)
    bank_uniq = torch.zeros((n_uniq, pooler.n_motifs, pooler.d_motif), dtype=dtype)

    small_idx = np.flatnonzero((n_atoms_arr > 0) & (n_atoms_arr <= 47)).astype(np.int64)
    large_idx = np.flatnonzero((n_atoms_arr > 47) & (n_atoms_arr <= 96)).astype(np.int64)
    xlarge_idx = np.flatnonzero(n_atoms_arr > 96).astype(np.int64)

    bs_small = max(1, int(batch_size))
    bs_large = max(1, bs_small // 2)
    bs_xlarge = max(1, bs_small // 4)

    for bucket_idx, max_len, max_bonds, bs in (
        (small_idx, 48, 64, bs_small),
        (large_idx, 97, 128, bs_large),
        (xlarge_idx, 129, 160, bs_xlarge),
    ):
        for pos in range(0, len(bucket_idx), bs):
            sub = np.ascontiguousarray(bucket_idx[pos : pos + bs], dtype=np.int64)
            af, vm, bu, bv, bc, bval = _collate_bucket_numba(
                sub, atom_arr, atom_off, bond_arr, bfeat_arr, bond_off, max_len, max_bonds
            )
            toks = extract_mol_motif_tokens(
                encoder,
                pooler,
                torch.from_numpy(af),
                torch.from_numpy(vm),
                torch.from_numpy(bu),
                torch.from_numpy(bv),
                torch.from_numpy(bc),
                torch.from_numpy(bval),
                dtype=dtype,
                pooler_grad=False,
            )
            bank_uniq[torch.from_numpy(sub)] = toks.cpu()

    bank = bank_uniq[torch.from_numpy(inv_idx)] if n_uniq != n_in else bank_uniq
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "smiles_hash": smi_hash,
                "n_motifs": int(pooler.n_motifs),
                "d_motif": int(pooler.d_motif),
                "bank": bank,
            },
            cp,
        )
    return bank


def infer_bag_pol_pmz(
    peak_mz: torch.Tensor,
    peak_feat: torch.Tensor,
    peak_w_safe: torch.Tensor,
    peak_valid: torch.Tensor,
    bag_pol: torch.Tensor | None = None,
    bag_pmz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer ``(pol (B,) int64 in {0, 1}, pmz (B,) float32 > 0)`` strictly from pure spectrum peaks.

    ``pol == 0`` denotes positive mode (``peak_feat[..., 8] >= 0``), ``pol == 1`` denotes negative mode.
    ``pmz`` is recovered from ``peak_mz / peak_feat[..., 1]`` where valid, falling back to ``max(peak_mz)``.
    """
    pv = peak_valid > 0.5 if peak_valid.is_floating_point() else peak_valid.bool()
    mz = torch.nan_to_num(peak_mz.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    pf = torch.nan_to_num(peak_feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
    w = torch.where(
        pv,
        torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0),
        torch.zeros_like(mz),
    )
    w_sum = w.sum(dim=-1, keepdim=True)
    w_eff = torch.where(w_sum > 1e-8, w, pv.float())

    if bag_pol is not None:
        pol = (bag_pol.long() != 0).long()
    else:
        pol_score = (pf[..., 8] * w_eff).sum(dim=-1)
        pol = (pol_score < 0.0).long()

    if bag_pmz is not None:
        pmz = torch.nan_to_num(bag_pmz.float(), nan=300.0, posinf=2000.0, neginf=50.0).clamp(min=10.0, max=5000.0)
    else:
        ratio = pf[..., 1]
        ratio_ok = pv & (mz > 10.0) & (ratio > 0.05) & (ratio < 1.45)
        safe_ratio = torch.where(ratio_ok, ratio, torch.ones_like(ratio))
        pmz_p = (mz / safe_ratio).clamp(min=10.0, max=5000.0)
        w_ok = torch.where(ratio_ok, w_eff, torch.zeros_like(w_eff))
        w_ok_sum = w_ok.sum(dim=-1)
        pmz_from_ratio = (w_ok * pmz_p).sum(dim=-1) / w_ok_sum.clamp(min=1e-8)
        max_mz = torch.where(pv, mz, torch.zeros_like(mz)).amax(dim=-1).clamp(min=50.0, max=5000.0)
        pmz = torch.where(w_ok_sum > 1e-8, pmz_from_ratio, max_mz)
    return pol, pmz


class DecoySubtractedFragHead(nn.Module):
    """Standalone Linear ``(polarity, n_pmz_bins)`` Decoy-Subtracted Scalar Fragment Head.

    Strictly prior-free by construction (Rule 5):
      - Reads ONLY pure spectrum query peaks ``Q = (peak_mz, peak_feat, peak_w_safe, peak_valid)``
        (normalized with ``mz / pmz`` and ``(pmz - mz) / pmz``; ZERO ``peak_ll``, ZERO candidate features)
        and candidate basis-invariant fragment-identity tokens ``F_k (M=8, D=64)``.
      - Computes ``delta_frag(b, k) = s_frag(Q_b, F_k) - mean_{d in D(pol_b, pmz_bin)} s_frag(Q_dec[d], F_k)``
        in FP32 so ANY spectrum-independent bias ``f(F_k)`` cancels identically to ``0.0`` (``< 1e-5``).
      - Maintains a persistent deterministic ``(2, n_pmz_bins, N_eval)`` decoy spectrum bank in buffers
        for Rule-4 deterministic, chunk-size-invariant eval/serve, plus a non-persistent training reservoir
        of up to ``reservoir_size`` clean spectra per bin sampled with ``N_train`` decoys/step.
      - Fail-closed: returns exact ``0.0`` for any bin with zero valid decoys, invalid candidates, or
        all-zero fragment tokens. 100% ``torch.compile``-clean (``graph_count=1, graph_break_count=0``).
    """

    def __init__(
        self,
        *,
        frag_dim: int = DEFAULT_FRAG_DIM,
        d_model: int = DEFAULT_FRAG_D_MODEL,
        n_heads: int = DEFAULT_FRAG_N_HEADS,
        n_pmz_bins: int = DEFAULT_FRAG_N_PMZ_BINS,
        n_decoy_train: int = DEFAULT_FRAG_DECOY_TRAIN_N,
        n_decoy_eval: int = DEFAULT_FRAG_DECOY_EVAL_N,
        reservoir_size: int = DEFAULT_FRAG_DECOY_RESERVOIR_N,
        decoy_max_peaks: int = DEFAULT_FRAG_DECOY_MAX_PEAKS,
        raw_score_clip: float = 12.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.frag_dim = int(frag_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_pmz_bins = int(n_pmz_bins)
        self.n_bins_total = 2 * self.n_pmz_bins
        self.n_decoy_train = int(n_decoy_train)
        self.n_decoy_eval = int(n_decoy_eval)
        self.reservoir_size = int(reservoir_size)
        self.decoy_max_peaks = int(decoy_max_peaks)
        self.raw_score_clip = float(raw_score_clip)
        self._has_reservoir: bool = False

        # Strictly dimensionless, scale-free peak encoder (ZERO raw mz/pmz -> blocks gated f(F)*psi(pmz_Q-mass(F))):
        # [mz/pmz, (pmz-mz)/pmz, peak_feat[..., 2:] (8 scale-free cols: log_rel_int, rel_int, w_safe, log_ws, ce, has_ce, pol, cross_sup)] = 10
        peak_in_dim = 2 + (PEAK_STATIC_DIM - 2)
        self.peak_enc = nn.Sequential(
            nn.Linear(peak_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.frag_enc = nn.Sequential(
            nn.LayerNorm(self.frag_dim),
            nn.Linear(self.frag_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        # Non-zero-init scalar head so zero-init outer gate frag_alpha receives non-zero gradient on step 0.
        self.score_head = nn.Sequential(
            nn.Linear(self.d_model + self.n_heads, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

        # Persistent deterministic eval/serve decoy bank buffers (saved inside checkpoints!).
        n_edges = max(1, self.n_pmz_bins - 1)
        default_edges = torch.linspace(180.0, 720.0, n_edges, dtype=torch.float32)
        self.register_buffer("pmz_edges", default_edges[None, :].expand(2, n_edges).clone(), persistent=True)
        self.register_buffer(
            "eval_peak_mz",
            torch.zeros((self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "eval_peak_feat",
            torch.zeros(
                (self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks, PEAK_STATIC_DIM), dtype=torch.float32
            ),
            persistent=True,
        )
        self.register_buffer(
            "eval_peak_w_safe",
            torch.zeros((self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "eval_peak_valid",
            torch.zeros((self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "eval_pmz",
            torch.full((self.n_bins_total, self.n_decoy_eval), 300.0, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "eval_slot_valid",
            torch.zeros((self.n_bins_total, self.n_decoy_eval), dtype=torch.float32),
            persistent=True,
        )

        # Non-persistent training decoy reservoir buffers (populated from clean train bags before training).
        self.register_buffer(
            "res_peak_mz",
            torch.zeros((self.n_bins_total, self.reservoir_size, self.decoy_max_peaks), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "res_peak_feat",
            torch.zeros(
                (self.n_bins_total, self.reservoir_size, self.decoy_max_peaks, PEAK_STATIC_DIM), dtype=torch.float32
            ),
            persistent=False,
        )
        self.register_buffer(
            "res_peak_w_safe",
            torch.zeros((self.n_bins_total, self.reservoir_size, self.decoy_max_peaks), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "res_peak_valid",
            torch.zeros((self.n_bins_total, self.reservoir_size, self.decoy_max_peaks), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "res_pmz",
            torch.full((self.n_bins_total, self.reservoir_size), 300.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "res_count",
            torch.zeros((self.n_bins_total,), dtype=torch.int64),
            persistent=False,
        )

    def _compact_spectrum_np(
        self,
        peak_mz: np.ndarray,
        peak_feat: np.ndarray,
        peak_w_safe: np.ndarray,
        peak_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float] | None:
        mz = np.asarray(peak_mz, dtype=np.float32).reshape(-1)
        pf = np.asarray(peak_feat, dtype=np.float32)
        ws = np.asarray(peak_w_safe, dtype=np.float32).reshape(-1)
        P = int(mz.shape[0])
        if P == 0 or pf.ndim != 2 or pf.shape[0] != P or pf.shape[1] != PEAK_STATIC_DIM or ws.shape[0] != P:
            return None
        if peak_valid is not None:
            pv = np.asarray(peak_valid, dtype=np.bool_).reshape(-1)
            mz = mz[pv]
            pf = pf[pv]
            ws = ws[pv]
            P = int(mz.shape[0])
            if P == 0:
                return None

        mz = np.nan_to_num(mz, nan=0.0, posinf=0.0, neginf=0.0)
        pf = np.nan_to_num(pf, nan=0.0, posinf=0.0, neginf=0.0)
        ws = np.clip(np.nan_to_num(ws, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        w_eff = ws if float(ws.sum()) > 1e-8 else np.ones(P, dtype=np.float32)

        pol_i = 1 if float(np.dot(pf[:, 8], w_eff)) < 0.0 else 0
        ratio = pf[:, 1]
        ok_r = (mz > 10.0) & (ratio > 0.05) & (ratio < 1.45)
        if np.any(ok_r):
            w_ok = w_eff[ok_r]
            pmz_v = float(np.clip(np.dot(w_ok, mz[ok_r] / ratio[ok_r]) / max(float(w_ok.sum()), 1e-8), 10.0, 5000.0))
        else:
            pmz_v = float(np.clip(float(np.max(mz)), 50.0, 5000.0))

        P_cap = self.decoy_max_peaks
        if P > P_cap:
            top_idx = np.argpartition(-ws, P_cap)[:P_cap]
            top_idx = top_idx[np.argsort(mz[top_idx], kind="mergesort")]
            mz = mz[top_idx]
            pf = pf[top_idx]
            ws = ws[top_idx]
            P = P_cap

        out_mz = np.zeros(P_cap, dtype=np.float32)
        out_pf = np.zeros((P_cap, PEAK_STATIC_DIM), dtype=np.float32)
        out_ws = np.zeros(P_cap, dtype=np.float32)
        out_pv = np.zeros(P_cap, dtype=np.float32)
        out_mz[:P] = mz
        out_pf[:P] = pf
        out_ws[:P] = ws
        out_pv[:P] = 1.0
        return out_mz, out_pf, out_ws, out_pv, pol_i, pmz_v

    @torch.no_grad()
    def populate_decoy_bank(
        self,
        bags: Sequence[Mapping[str, Any]],
        *,
        seed: int = 20261211,
        preserve_missing_pol: bool = False,
    ) -> dict[str, Any]:
        """Populate ``(polarity, n_pmz_bins)`` training reservoir and deterministic eval decoy bank from clean bags."""
        dev = self.pmz_edges.device
        by_pol: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = [[], []]
        for bag in bags:
            if bag.get("peak_mz") is None or bag.get("peak_feat") is None or bag.get("peak_w_safe") is None:
                continue
            comp = self._compact_spectrum_np(
                bag["peak_mz"], bag["peak_feat"], bag["peak_w_safe"], bag.get("peak_valid")
            )
            if comp is None:
                continue
            out_mz, out_pf, out_ws, out_pv, pol_i, pmz_v = comp
            if bag.get("bag_pol") is not None:
                pol_i = 1 if int(bag["bag_pol"]) != 0 else 0
            if bag.get("bag_pmz") is not None:
                pmz_v = float(np.clip(float(bag["bag_pmz"]), 10.0, 5000.0))
            by_pol[pol_i].append((out_mz, out_pf, out_ws, out_pv, pmz_v))

        rng = np.random.default_rng(int(seed))
        n_edges = max(1, self.n_pmz_bins - 1)
        edges_np = self.pmz_edges.detach().cpu().numpy().copy()
        for pol_i in (0, 1):
            if by_pol[pol_i]:
                pmzs = np.array([x[4] for x in by_pol[pol_i]], dtype=np.float64)
                if self.n_pmz_bins > 1:
                    q_pts = np.linspace(0.0, 1.0, self.n_pmz_bins + 1)[1:-1]
                    edges_np[pol_i] = np.quantile(pmzs, q_pts).astype(np.float32)
        for pol_i in (0, 1):
            if not by_pol[pol_i] and by_pol[1 - pol_i] and not preserve_missing_pol:
                edges_np[pol_i] = edges_np[1 - pol_i].copy()

        res_mz = np.zeros((self.n_bins_total, self.reservoir_size, self.decoy_max_peaks), dtype=np.float32)
        res_pf = np.zeros(
            (self.n_bins_total, self.reservoir_size, self.decoy_max_peaks, PEAK_STATIC_DIM), dtype=np.float32
        )
        res_ws = np.zeros((self.n_bins_total, self.reservoir_size, self.decoy_max_peaks), dtype=np.float32)
        res_pv = np.zeros((self.n_bins_total, self.reservoir_size, self.decoy_max_peaks), dtype=np.float32)
        res_pmz = np.full((self.n_bins_total, self.reservoir_size), 300.0, dtype=np.float32)
        res_cnt = np.zeros((self.n_bins_total,), dtype=np.int64)

        eval_mz = (
            self.eval_peak_mz.detach().cpu().numpy().copy()
            if preserve_missing_pol
            else np.zeros((self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks), dtype=np.float32)
        )
        eval_pf = (
            self.eval_peak_feat.detach().cpu().numpy().copy()
            if preserve_missing_pol
            else np.zeros(
                (self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks, PEAK_STATIC_DIM), dtype=np.float32
            )
        )
        eval_ws = (
            self.eval_peak_w_safe.detach().cpu().numpy().copy()
            if preserve_missing_pol
            else np.zeros((self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks), dtype=np.float32)
        )
        eval_pv = (
            self.eval_peak_valid.detach().cpu().numpy().copy()
            if preserve_missing_pol
            else np.zeros((self.n_bins_total, self.n_decoy_eval, self.decoy_max_peaks), dtype=np.float32)
        )
        eval_pmz_np = (
            self.eval_pmz.detach().cpu().numpy().copy()
            if preserve_missing_pol
            else np.full((self.n_bins_total, self.n_decoy_eval), 300.0, dtype=np.float32)
        )
        eval_sv = (
            self.eval_slot_valid.detach().cpu().numpy().copy()
            if preserve_missing_pol
            else np.zeros((self.n_bins_total, self.n_decoy_eval), dtype=np.float32)
        )

        for pol_i in (0, 1):
            items_pol = by_pol[pol_i]
            if not items_pol:
                continue
            bins_p: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = [
                [] for _ in range(self.n_pmz_bins)
            ]
            e_pol = edges_np[pol_i]
            for it in items_pol:
                b_i = int(np.sum(it[4] >= e_pol)) if self.n_pmz_bins > 1 else 0
                b_i = max(0, min(self.n_pmz_bins - 1, b_i))
                bins_p[b_i].append(it)
            for bi in range(self.n_pmz_bins):
                g_bin = pol_i * self.n_pmz_bins + bi
                pool = bins_p[bi]
                if not pool:
                    # Fix #6: NEVER borrow decoys from another pmz bin — keep empty bins fail-closed 0.0!
                    res_cnt[g_bin] = 0
                    eval_mz[g_bin] = 0.0
                    eval_pf[g_bin] = 0.0
                    eval_ws[g_bin] = 0.0
                    eval_pv[g_bin] = 0.0
                    eval_pmz_np[g_bin] = 300.0
                    eval_sv[g_bin] = 0.0
                    continue
                ord_p = rng.permutation(len(pool))
                n_res = min(len(pool), self.reservoir_size)
                res_cnt[g_bin] = n_res
                for ri in range(n_res):
                    mz_i, pf_i, ws_i, pv_i, pmz_i = pool[int(ord_p[ri])]
                    res_mz[g_bin, ri] = mz_i
                    res_pf[g_bin, ri] = pf_i
                    res_ws[g_bin, ri] = ws_i
                    res_pv[g_bin, ri] = pv_i
                    res_pmz[g_bin, ri] = pmz_i

                n_ev = min(n_res, self.n_decoy_eval)
                eval_mz[g_bin] = 0.0
                eval_pf[g_bin] = 0.0
                eval_ws[g_bin] = 0.0
                eval_pv[g_bin] = 0.0
                eval_pmz_np[g_bin] = 300.0
                eval_sv[g_bin] = 0.0
                for ei in range(n_ev):
                    eval_mz[g_bin, ei] = res_mz[g_bin, ei]
                    eval_pf[g_bin, ei] = res_pf[g_bin, ei]
                    eval_ws[g_bin, ei] = res_ws[g_bin, ei]
                    eval_pv[g_bin, ei] = res_pv[g_bin, ei]
                    eval_pmz_np[g_bin, ei] = res_pmz[g_bin, ei]
                    eval_sv[g_bin, ei] = 1.0

        self.pmz_edges.copy_(torch.from_numpy(edges_np).to(dev))
        self.res_peak_mz.copy_(torch.from_numpy(res_mz).to(dev))
        self.res_peak_feat.copy_(torch.from_numpy(res_pf).to(dev))
        self.res_peak_w_safe.copy_(torch.from_numpy(res_ws).to(dev))
        self.res_peak_valid.copy_(torch.from_numpy(res_pv).to(dev))
        self.res_pmz.copy_(torch.from_numpy(res_pmz).to(dev))
        self.res_count.copy_(torch.from_numpy(res_cnt).to(dev))

        self.eval_peak_mz.copy_(torch.from_numpy(eval_mz).to(dev))
        self.eval_peak_feat.copy_(torch.from_numpy(eval_pf).to(dev))
        self.eval_peak_w_safe.copy_(torch.from_numpy(eval_ws).to(dev))
        self.eval_peak_valid.copy_(torch.from_numpy(eval_pv).to(dev))
        self.eval_pmz.copy_(torch.from_numpy(eval_pmz_np).to(dev))
        self.eval_slot_valid.copy_(torch.from_numpy(eval_sv).to(dev))
        self._has_reservoir = bool((res_cnt > 0).any())
        return {
            "n_bags_pos": len(by_pol[0]),
            "n_bags_neg": len(by_pol[1]),
            "res_counts": [int(x) for x in res_cnt.tolist()],
            "eval_counts": [int(x) for x in eval_sv.sum(axis=-1).tolist()],
            "pmz_edges": [[round(float(v), 2) for v in row] for row in edges_np.tolist()],
        }

    @torch.no_grad()
    def populate_decoy_bank_from_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        seed: int = 20261211,
        preserve_missing_pol: bool = False,
    ) -> dict[str, Any]:
        """Populate decoy bank directly from a collated tensor batch."""
        B = int(batch["peak_mz"].shape[0])
        mz_np = batch["peak_mz"].detach().cpu().numpy()
        pf_np = batch["peak_feat"].detach().cpu().numpy()
        ws_np = batch["peak_w_safe"].detach().cpu().numpy()
        pv_np = batch["peak_valid"].detach().cpu().numpy()
        bags_list = [
            {"peak_mz": mz_np[i], "peak_feat": pf_np[i], "peak_w_safe": ws_np[i], "peak_valid": pv_np[i]}
            for i in range(B)
        ]
        return self.populate_decoy_bank(bags_list, seed=seed, preserve_missing_pol=preserve_missing_pol)

    def _cap_query_peaks(
        self,
        peak_mz: torch.Tensor,
        peak_feat: torch.Tensor,
        peak_w_safe: torch.Tensor,
        peak_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cap query peaks to the exact same top-``decoy_max_peaks`` by ``peak_w_safe`` used for decoys."""
        P = int(peak_mz.shape[1])
        if P <= self.decoy_max_peaks:
            return peak_mz, peak_feat, peak_w_safe, peak_valid
        pv = peak_valid > 0.5 if peak_valid.is_floating_point() else peak_valid.bool()
        w_key = torch.where(
            pv,
            torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0),
            torch.full_like(peak_w_safe.float(), -1.0),
        )
        top_idx = torch.topk(w_key, k=self.decoy_max_peaks, dim=-1, largest=True, sorted=False).indices
        idx_f = top_idx.unsqueeze(-1).expand(-1, -1, int(peak_feat.shape[-1]))
        return (
            peak_mz.gather(1, top_idx),
            peak_feat.gather(1, idx_f),
            peak_w_safe.gather(1, top_idx),
            peak_valid.gather(1, top_idx),
        )

    def _encode_peaks(
        self,
        peak_mz: torch.Tensor,
        peak_feat: torch.Tensor,
        peak_w_safe: torch.Tensor,
        peak_valid: torch.Tensor,
        pmz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly scale-free spectrum-only peak encoder returning ``(q_h (..., H, P, dh), w_norm (..., P))`` in FP32."""
        pv = peak_valid > 0.5 if peak_valid.is_floating_point() else peak_valid.bool()
        mz = torch.nan_to_num(peak_mz.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 5000.0)
        pmz_s = pmz.float().clamp(min=10.0, max=5000.0).unsqueeze(-1)
        mz_over_pmz = (mz / pmz_s).clamp(0.0, 1.5)
        nl_over_pmz = ((pmz_s - mz) / pmz_s).clamp(-0.5, 1.5)
        # Drop peak_feat[..., 0] (mz/1000 absolute mass) and peak_feat[..., 1] (replaced by exact mz_over_pmz above).
        pf_sf = torch.nan_to_num(peak_feat[..., 2:].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0)
        x = torch.cat((mz_over_pmz.unsqueeze(-1), nl_over_pmz.unsqueeze(-1), pf_sf), dim=-1)
        e_q = self.peak_enc(x)
        e_q = torch.where(pv.unsqueeze(-1), e_q, torch.zeros_like(e_q))
        q_h = self.q_proj(e_q).unflatten(-1, (self.n_heads, self.head_dim)).transpose(-3, -2)  # (..., H, P, dh)

        w = torch.where(
            pv,
            torch.nan_to_num(peak_w_safe.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0),
            torch.zeros_like(mz),
        )
        any_pv = pv.any(dim=-1, keepdim=True)
        w_sum = w.sum(dim=-1, keepdim=True)
        w_eff = torch.where(w_sum > 1e-8, w, torch.where(pv, torch.ones_like(w), torch.zeros_like(w)))
        w_norm = torch.where(any_pv, w_eff / w_eff.sum(dim=-1, keepdim=True).clamp(min=1e-8), torch.zeros_like(w))
        return q_h, w_norm

    def score_raw_pair(
        self,
        q_h: torch.Tensor,
        w_norm: torch.Tensor,
        k_h: torch.Tensor,
        v_h: torch.Tensor,
        frag_valid: torch.Tensor,
        safe_fv: torch.Tensor,
        cand_frag_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute bounded raw compatibility scalar ``s_frag(Q, F_k)`` of shape ``(B, K)`` in FP32.

        Bounding via ``raw_score_clip * tanh(raw / raw_score_clip)`` happens strictly BEFORE
        decoy subtraction so subtraction remains exact and linear.
        """
        del cand_frag_tokens  # available for hooks / adversarial zero-leak verification subclasses
        B, K, H, _, dh = k_h.shape
        scale = dh**-0.5
        logits = torch.matmul(q_h[:, None, :, :, :], k_h.transpose(-2, -1)) * scale  # (B, K, H, P, M)
        logits_masked = logits.masked_fill(~safe_fv[:, :, None, None, :], -1e9)
        attn = torch.softmax(logits_masked, dim=-1)
        attn = torch.where(frag_valid[:, :, None, None, :], attn, torch.zeros_like(attn))
        ctx = torch.matmul(attn, v_h)  # (B, K, H, P, dh)

        w_bk = w_norm[:, None, None, None, :]  # (B, 1, 1, 1, P)
        pooled_ctx = torch.matmul(w_bk, ctx).squeeze(-2).reshape(B, K, H * dh)  # (B, K, d_model)
        lse_p = torch.logsumexp(logits_masked, dim=-1)  # (B, K, H, P)
        pooled_lse = (lse_p * w_norm[:, None, None, :]).sum(dim=-1)  # (B, K, H)
        raw = self.score_head(torch.cat((pooled_ctx, pooled_lse), dim=-1)).squeeze(-1)
        if self.raw_score_clip > 0.0:
            raw = self.raw_score_clip * torch.tanh(raw / self.raw_score_clip)
        return raw

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_feat: torch.Tensor,
        peak_w_safe: torch.Tensor,
        peak_valid: torch.Tensor,
        cand_frag_tokens: torch.Tensor,
        cand_valid: torch.Tensor,
        *,
        bag_pol: torch.Tensor | None = None,
        bag_pmz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute decoy-subtracted ``delta_frag (B, K)`` in FP32."""
        if cand_frag_tokens.ndim != 4:
            raise ValueError(
                f"cand_frag_tokens must have shape (B, K, M, D_frag), got {tuple(cand_frag_tokens.shape)}"
            )
        B, K, M, D_f = cand_frag_tokens.shape
        if D_f != self.frag_dim:
            raise ValueError(f"cand_frag_tokens last dim ({D_f}) != frag_dim ({self.frag_dim})")

        dev = peak_mz.device
        with torch.autocast(dev.type, enabled=False):
            cv = cand_valid.bool()
            f_raw = torch.nan_to_num(cand_frag_tokens.float(), nan=0.0, posinf=0.0, neginf=0.0)
            frag_nonzero = f_raw.detach().abs().sum(dim=-1) > 0.0  # (B, K, M)
            frag_valid = cv[:, :, None] & frag_nonzero
            has_frag = frag_valid.any(dim=-1)  # (B, K)
            safe_fv = frag_valid.clone()
            safe_fv[:, :, 0] = safe_fv[:, :, 0] | (~has_frag)

            e_f = self.frag_enc(f_raw)
            e_f = torch.where(frag_valid.unsqueeze(-1), e_f, torch.zeros_like(e_f))
            k_h = self.k_proj(e_f).view(B, K, M, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            v_h = self.v_proj(e_f).view(B, K, M, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)

            pol, pmz = infer_bag_pol_pmz(peak_mz, peak_feat, peak_w_safe, peak_valid, bag_pol=bag_pol, bag_pmz=bag_pmz)
            any_pv = (peak_valid > 0.5 if peak_valid.is_floating_point() else peak_valid.bool()).any(dim=-1)  # (B,)
            if self.n_pmz_bins > 1:
                edges_b = self.pmz_edges[pol]  # (B, n_pmz_bins - 1)
                pmz_bin = (pmz[:, None] >= edges_b).sum(dim=-1).long().clamp(0, self.n_pmz_bins - 1)
            else:
                pmz_bin = torch.zeros_like(pol)
            bin_idx = pol * self.n_pmz_bins + pmz_bin  # (B,) in [0, 2 * n_pmz_bins - 1]

            # 1. Real query score s_frag(Q_b, F_k) using EXACT same peak cap (top-decoy_max_peaks by w_safe) as decoys!
            q_mz, q_pf, q_ws, q_pv = self._cap_query_peaks(peak_mz, peak_feat, peak_w_safe, peak_valid)
            q_h, w_norm = self._encode_peaks(q_mz, q_pf, q_ws, q_pv, pmz)
            s_query = self.score_raw_pair(q_h, w_norm, k_h, v_h, frag_valid, safe_fv, cand_frag_tokens)

            # 2. Matched-(pol, pmz_bin) decoy score mean_d s_frag(Q_dec[d], F_k)
            if self.training and self._has_reservoir:
                n_dec = self.n_decoy_train
                cnt_b = self.res_count[bin_idx]  # (B,)
                has_dec = cnt_b > 0  # (B,)
                u = torch.rand((B, n_dec), device=dev, dtype=torch.float32)
                r_idx = (u * cnt_b.clamp(min=1)[:, None].float()).long().clamp(max=self.reservoir_size - 1)
                b_exp = bin_idx[:, None].expand(B, n_dec)
                dec_mz = self.res_peak_mz[b_exp, r_idx]  # (B, n_dec, P_dec)
                dec_pf = self.res_peak_feat[b_exp, r_idx]  # (B, n_dec, P_dec, 10)
                dec_ws = self.res_peak_w_safe[b_exp, r_idx]  # (B, n_dec, P_dec)
                dec_pv = self.res_peak_valid[b_exp, r_idx]  # (B, n_dec, P_dec)
                dec_pmz = self.res_pmz[b_exp, r_idx]  # (B, n_dec)
                dec_q_h, dec_w = self._encode_peaks(dec_mz, dec_pf, dec_ws, dec_pv, dec_pmz)
                dec_acc = torch.zeros_like(s_query)
                for d_i in range(n_dec):
                    dec_acc = dec_acc + self.score_raw_pair(
                        dec_q_h[:, d_i], dec_w[:, d_i], k_h, v_h, frag_valid, safe_fv, cand_frag_tokens
                    )
                s_dec_mean = dec_acc / float(n_dec)
            else:
                n_dec = self.n_decoy_eval
                dec_mz = self.eval_peak_mz[bin_idx]  # (B, n_dec, P_dec)
                dec_pf = self.eval_peak_feat[bin_idx]  # (B, n_dec, P_dec, 10)
                dec_ws = self.eval_peak_w_safe[bin_idx]  # (B, n_dec, P_dec)
                dec_pv = self.eval_peak_valid[bin_idx]  # (B, n_dec, P_dec)
                dec_pmz = self.eval_pmz[bin_idx]  # (B, n_dec)
                slot_v = self.eval_slot_valid[bin_idx]  # (B, n_dec)
                slot_cnt = slot_v.sum(dim=-1)  # (B,)
                has_dec = slot_cnt > 0.5
                dec_q_h, dec_w = self._encode_peaks(dec_mz, dec_pf, dec_ws, dec_pv, dec_pmz)
                dec_acc = torch.zeros_like(s_query)
                for d_i in range(n_dec):
                    s_d = self.score_raw_pair(
                        dec_q_h[:, d_i], dec_w[:, d_i], k_h, v_h, frag_valid, safe_fv, cand_frag_tokens
                    )
                    dec_acc = dec_acc + s_d * slot_v[:, d_i : d_i + 1]
                s_dec_mean = dec_acc / slot_cnt.clamp(min=1.0)[:, None]

            valid_out = cv & has_frag & has_dec[:, None] & any_pv[:, None]
            delta_frag = torch.where(valid_out, s_query - s_dec_mean, torch.zeros_like(s_query))
            return delta_frag


class PeakComparativeResidual(nn.Module):
    """Unified Prior-Free Evidence Network ``E`` (``log L(bag | s) = w_0 * ll_fwd + delta_ll_comp``).

    Backward-compatible with Forward-only mode (``ref_peak_feat=None``, ``cand_phys_feat=None``).
    At initialization, ``w_0 == 1.0`` and ``delta_ll_comp == 0.0`` identically.
    """

    def __init__(self, cfg: PeakComparativeConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else PeakComparativeConfig()
        c = self.cfg
        self.adduct_emb = nn.Embedding(c.n_adducts, c.d_adduct)
        in_dim = PEAK_STATIC_DIM + c.d_adduct + PEAK_COMP_DIM + (REF_PEAK_COMP_DIM if c.use_ref_peak_channel else 0)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, c.d_model),
            nn.LayerNorm(c.d_model),
            nn.GELU(),
        )
        self.dm_bias = DeltaMPairBias(c.n_heads, rbf_bins=c.dm_rbf_bins, nl_tol_da=c.dm_nl_tol_da)
        self.layers = nn.ModuleList(
            [AxialComparativeBlock(c.d_model, c.n_heads, c.d_ff, dropout=c.dropout) for _ in range(c.n_layers)]
        )
        self.motif_branch: PeakMotifCrossAttention | None = (
            PeakMotifCrossAttention(
                d_model=c.d_model,
                n_heads=c.n_heads,
                motif_dim=c.motif_dim,
                dropout=c.dropout,
            )
            if c.use_motif_branch
            else None
        )
        self.pool_gate = nn.Linear(c.d_model, 1)
        head_in_dim = (
            2 * c.d_model
            + 4
            + (3 if c.use_ref_peak_channel else 0)
            + (c.cand_phys_dim * 3 if c.use_cand_phys_channel else 0)
        )
        self.head_norm = nn.LayerNorm(head_in_dim)
        self.head_fc1 = nn.Linear(head_in_dim, c.d_model)
        self.head_drop = nn.Dropout(c.dropout)
        self.head_out = nn.Linear(c.d_model, 1)
        # Strict zero initialization -> delta_ll_comp == 0 identically at init.
        nn.init.zeros_(self.head_out.weight)
        nn.init.zeros_(self.head_out.bias)

        # Optional standalone linear (polarity, 8 pmz bins) decoy-subtracted fragment head (Rule 5 exact).
        if c.use_frag_branch:
            self.frag_head: DecoySubtractedFragHead | None = DecoySubtractedFragHead(
                frag_dim=c.frag_dim,
                d_model=c.frag_d_model,
                n_heads=c.frag_n_heads,
                n_pmz_bins=c.frag_n_pmz_bins,
                n_decoy_train=c.frag_decoy_train_n,
                n_decoy_eval=c.frag_decoy_eval_n,
                reservoir_size=c.frag_decoy_reservoir_n,
                decoy_max_peaks=c.frag_decoy_max_peaks,
                raw_score_clip=c.residual_clip,
            )
            self.frag_alpha: nn.Parameter | None = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.frag_head = None
            self.frag_alpha = None

        # Positive forward anchor weight w_0 initialized to exactly 1.0 (softplus(log(e - 1)) = 1.0).
        if c.learn_fwd_scale:
            self.raw_w0 = nn.Parameter(torch.tensor(math.log(math.e - 1.0), dtype=torch.float32))
        else:
            self.register_buffer("raw_w0", torch.tensor(math.log(math.e - 1.0), dtype=torch.float32), persistent=False)

    @property
    def fwd_scale(self) -> torch.Tensor:
        """Positive scalar anchor weight ``w_0`` on ``ll_fwd`` (1.0 at init)."""
        if self.cfg.learn_fwd_scale:
            return F.softplus(self.raw_w0.float())
        return torch.ones((), device=self.raw_w0.device, dtype=torch.float32)

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_feat: torch.Tensor,
        peak_adduct: torch.Tensor,
        peak_w_safe: torch.Tensor,
        peak_ll: torch.Tensor,
        peak_explained: torch.Tensor,
        peak_llr: torch.Tensor,
        peak_matched: torch.Tensor,
        cand_valid: torch.Tensor,
        peak_valid: torch.Tensor,
        same_formula: torch.Tensor,
        *,
        ref_peak_feat: torch.Tensor | None = None,
        cand_phys_feat: torch.Tensor | None = None,
        cand_motif_emb: torch.Tensor | None = None,
        cand_frag_tokens: torch.Tensor | None = None,
        bag_pol: torch.Tensor | None = None,
        bag_pmz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``delta_ll_comp (B, K)`` in FP32 (zero for invalid candidates)."""
        if cand_motif_emb is not None and self.motif_branch is None:
            raise ValueError("cand_motif_emb was provided, but cfg.use_motif_branch is False")
        if cand_frag_tokens is not None and self.frag_head is None:
            raise ValueError("cand_frag_tokens was provided, but cfg.use_frag_branch is False")
        B, K, P = peak_ll.shape
        cv = cand_valid.bool()
        pv = peak_valid.bool()
        cp_mask = cv[:, :, None] & pv[:, None, :]

        cp_feat, cand_summary = compute_comparative_peak_features(
            peak_ll=peak_ll,
            peak_explained=peak_explained,
            peak_llr=peak_llr,
            peak_matched=peak_matched,
            peak_w_safe=peak_w_safe,
            cand_valid=cv,
            peak_valid=pv,
            same_formula=same_formula,
        )

        aid = peak_adduct.long().clamp(0, self.cfg.n_adducts - 1)
        p_emb = self.adduct_emb(aid)
        p_static = torch.cat((peak_feat.to(p_emb.dtype), p_emb), dim=-1)
        p_static_exp = p_static[:, None, :, :].expand(B, K, P, -1)

        in_parts = [p_static_exp, cp_feat.to(p_emb.dtype)]
        ref_summary: torch.Tensor | None = None
        if self.cfg.use_ref_peak_channel:
            ref_cp, ref_summary = compute_comparative_ref_peak_features(
                ref_peak_feat=ref_peak_feat,
                peak_w_safe=peak_w_safe,
                cand_valid=cv,
                peak_valid=pv,
            )
            in_parts.append(ref_cp.to(p_emb.dtype))

        x_in = torch.cat(in_parts, dim=-1)
        h = self.in_proj(x_in)
        h = torch.where(cp_mask.unsqueeze(-1), h, torch.zeros_like(h))

        dm_b = self.dm_bias(peak_mz, pv)
        # Precompute compact bias/padding tensors ONCE before the L axial layers in the active attention dtype!
        attn_dt = _effective_attn_dtype(h)
        dm_total = dm_b.to(attn_dt) + _build_key_pad_bias(pv, attn_dt)  # (B, H, P, P)
        cand_pad_bias = _build_key_pad_bias(cv, attn_dt)                # (B, 1, 1, K)
        sf_float = same_formula.to(attn_dt)[:, None, :, :]              # (B, 1, K, K)
        for layer_idx, layer in enumerate(self.layers):
            h = layer(
                h,
                cv,
                pv,
                dm_b,
                same_formula,
                dm_total=dm_total,
                cand_pad_bias=cand_pad_bias,
                sf_float=sf_float,
                cp_mask=cp_mask,
            )
            if layer_idx == 0 and self.motif_branch is not None and cand_motif_emb is not None:
                h = self.motif_branch(
                    h=h,
                    cand_motif_emb=cand_motif_emb,
                    peak_w_safe=peak_w_safe,
                    cand_valid=cv,
                    peak_valid=pv,
                    same_formula=same_formula,
                )

        with torch.autocast(h.device.type, enabled=False):
            h32 = h.float()
            w = torch.where(
                cp_mask,
                peak_w_safe.float().clamp(0.0, 1.0)[:, None, :].expand(B, K, P),
                torch.zeros_like(peak_ll.float()),
            )
            w_norm = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            h_w = (h32 * w_norm.unsqueeze(-1)).sum(dim=2)

            gate_logits = self.pool_gate(h32).squeeze(-1)
            gate_logits = gate_logits.masked_fill(~cp_mask, -1e9)
            any_pk = cp_mask.any(dim=-1, keepdim=True)
            safe_gate = torch.where(any_pk, gate_logits, torch.zeros_like(gate_logits))
            attn_w = torch.softmax(safe_gate, dim=-1)
            attn_w = torch.where(cp_mask, attn_w, torch.zeros_like(attn_w))
            h_attn = (h32 * attn_w.unsqueeze(-1)).sum(dim=2)

            head_parts = [h_w, h_attn, cand_summary.float()]
            if self.cfg.use_ref_peak_channel:
                assert ref_summary is not None
                head_parts.append(ref_summary.float())
            if self.cfg.use_cand_phys_channel:
                phys_comp = compute_comparative_cand_phys_features(
                    cand_phys_feat=cand_phys_feat,
                    cand_valid=cv,
                    same_formula=same_formula,
                    cand_phys_dim=self.cfg.cand_phys_dim,
                    center_s_ret=self.cfg.center_s_ret,
                )
                head_parts.append(phys_comp.float())

            fused = torch.cat(head_parts, dim=-1)
            out_h = self.head_drop(F.gelu(self.head_fc1(self.head_norm(fused))))
            delta = self.head_out(out_h).squeeze(-1)
            if self.cfg.residual_clip > 0.0:
                delta = self.cfg.residual_clip * torch.tanh(delta / self.cfg.residual_clip)
            delta = torch.where(cv, delta, torch.zeros_like(delta))
            if self.cfg.center_output:
                n_v = cv.sum(dim=1, keepdim=True).clamp(min=1).float()
                mean_d = delta.sum(dim=1, keepdim=True) / n_v
                delta = torch.where(cv, delta - mean_d, torch.zeros_like(delta))
            if self.frag_head is not None and cand_frag_tokens is not None:
                assert self.frag_alpha is not None
                delta_frag = self.frag_head(
                    peak_mz=peak_mz,
                    peak_feat=peak_feat,
                    peak_w_safe=peak_w_safe,
                    peak_valid=pv,
                    cand_frag_tokens=cand_frag_tokens,
                    cand_valid=cv,
                    bag_pol=bag_pol,
                    bag_pmz=bag_pmz,
                )
                # Fix #4: NO nonlinear tanh/clip AFTER decoy subtraction (raw score is bounded inside score_raw_pair
                # BEFORE subtracting decoys so subtraction remains strictly exact and linear!).
                delta_frag = torch.where(cv, delta_frag, torch.zeros_like(delta_frag))
                if self.cfg.center_output:
                    n_v = cv.sum(dim=1, keepdim=True).clamp(min=1).float()
                    mean_df = delta_frag.sum(dim=1, keepdim=True) / n_v
                    delta_frag = torch.where(cv, delta_frag - mean_df, torch.zeros_like(delta_frag))
                delta = delta + torch.tanh(self.frag_alpha.float()) * delta_frag
            return delta

    def forward_log_likelihood(
        self,
        ll_fwd: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute anchored unified prior-free log-likelihood ``(w_0 * ll_fwd + delta, delta)``."""
        delta = self(**kwargs)
        log_l = self.fwd_scale * ll_fwd.float() + delta
        return log_l, delta


def zero_init_untrained_pretrain_cols(model: PeakComparativeResidual) -> dict[str, int]:
    """Zero-initialize input columns untouched during ``t204`` pretraining before fine-tuning.

    During ``t204`` pretraining, ``ref_peak_feat`` is ``None`` (0s) and ``cand_phys_feat[..., :8]``
    (``log_p_ppm``, ``log_p_iso``, ``s2fp_*``) are all ``0.0``, so those linear input columns remain at
    random Kaiming initialization. Zeroing ONLY those columns in ``in_proj[0].weight`` and
    ``head_fc1.weight`` (while leaving ``head_norm.weight`` intact so gradients flow immediately on step 1)
    prevents Epoch-1 random-init shock when warm-starting 5-fold fine-tuning on full-channel slates.
    """
    c = model.cfg
    counts = {"in_proj_ref_cp": 0, "head_fc1_ref_summary": 0, "head_fc1_phys08": 0}
    with torch.no_grad():
        if c.use_ref_peak_channel:
            base_in = PEAK_STATIC_DIM + c.d_adduct + PEAK_COMP_DIM
            in_lin = model.in_proj[0]
            assert isinstance(in_lin, nn.Linear)
            in_lin.weight[:, base_in : base_in + REF_PEAK_COMP_DIM].zero_()
            counts["in_proj_ref_cp"] = REF_PEAK_COMP_DIM

        off = 2 * c.d_model + 4
        if c.use_ref_peak_channel:
            model.head_fc1.weight[:, off : off + 3].zero_()
            counts["head_fc1_ref_summary"] = 3
            off += 3
        if c.use_cand_phys_channel:
            D = int(c.cand_phys_dim)
            n_u = min(CAND_PHYS_DIM, D)
            if n_u > 0:
                for blk in range(3):
                    s = off + blk * D
                    model.head_fc1.weight[:, s : s + n_u].zero_()
                counts["head_fc1_phys08"] = 3 * n_u
    return counts


def compute_cross_scan_support(
    scan_mzs: Sequence[np.ndarray],
    *,
    abs_tol_da: float = 0.01,
    ppm_tol: float = 15.0,
) -> list[np.ndarray]:
    """For each peak in each scan of a bag, return the fraction of scans in the bag containing a matching m/z."""
    n_scans = len(scan_mzs)
    if n_scans == 0:
        return []
    if n_scans == 1:
        return [np.ones(len(scan_mzs[0]), dtype=np.float32)]

    sorted_scans = [np.sort(np.asarray(m, dtype=np.float64)) for m in scan_mzs]
    out: list[np.ndarray] = []
    for si, mz_arr in enumerate(scan_mzs):
        mz = np.asarray(mz_arr, dtype=np.float64)
        if mz.size == 0:
            out.append(np.empty(0, dtype=np.float32))
            continue
        tol = np.maximum(abs_tol_da, ppm_tol * 1e-6 * mz)
        cnt = np.ones(mz.size, dtype=np.float32)
        for sj, other in enumerate(sorted_scans):
            if sj == si or other.size == 0:
                continue
            pos = np.searchsorted(other, mz)
            hit = np.zeros(mz.size, dtype=np.bool_)
            lo = pos > 0
            if np.any(lo):
                hit[lo] |= np.abs(other[pos[lo] - 1] - mz[lo]) <= tol[lo]
            hi = pos < other.size
            if np.any(hi):
                hit[hi] |= np.abs(other[pos[hi]] - mz[hi]) <= tol[hi]
            cnt += hit.astype(np.float32)
        out.append((cnt / float(n_scans)).astype(np.float32))
    return out


def pack_bag_per_peak(
    per_peak: Mapping[str, Any],
    query_idx: int,
    cand_indices: np.ndarray,
    formula_ids: np.ndarray,
    ll_fwd: np.ndarray,
    *,
    max_peaks: int = 128,
    ref_peak_feat: np.ndarray | None = None,
    cand_phys_feat: np.ndarray | None = None,
    cand_motif_emb: np.ndarray | None = None,
    cand_frag_tokens: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Pack per-peak ``ForwardPhysicsV5`` outputs (and optional ref-peak / cand-phys arrays) for one query bag."""
    cand_indices = np.asarray(cand_indices, dtype=np.int64)
    formula_ids = np.asarray(formula_ids, dtype=np.int64)
    ll_fwd_f32 = np.asarray(ll_fwd, dtype=np.float32)
    K = len(cand_indices)

    packed_sp = per_peak["packed_sp"]
    sids = np.asarray(per_peak["q_valid_sids"][int(query_idx)], dtype=np.int64)
    sp_off = np.asarray(packed_sp.off, dtype=np.int64)
    inst_cand = np.asarray(per_peak["inst_cand"], dtype=np.int64)
    inst_spec = np.asarray(per_peak["inst_spec"], dtype=np.int64)
    inst_q = np.asarray(per_peak["inst_q"], dtype=np.int64) if "inst_q" in per_peak else None
    inst_spos = np.asarray(per_peak["inst_spos"], dtype=np.int64) if "inst_spos" in per_peak else None
    inst_pk_off = np.asarray(per_peak["inst_pk_off"], dtype=np.int64)

    cs_to_inst: dict[tuple[int, int], int] = {}
    if K > 0 and len(sids) > 0:
        sid_set = set(sids.tolist())
        n_sids = len(sids)
        c2i = per_peak.get("_cand_to_insts")
        if c2i is not None:
            for c_idx in cand_indices.tolist():
                for ii in c2i.get(int(c_idx), ()):
                    s_id = int(inst_spec[ii])
                    if s_id in sid_set:
                        cs_to_inst[(int(c_idx), s_id)] = int(ii)
                    elif (
                        inst_spos is not None
                        and (inst_q is None or int(inst_q[ii]) == int(query_idx))
                    ):
                        spos = int(inst_spos[ii])
                        if 0 <= spos < n_sids:
                            canon_sid = int(sids[spos])
                            if (int(inst_pk_off[ii + 1]) - int(inst_pk_off[ii])) == (
                                int(sp_off[canon_sid + 1]) - int(sp_off[canon_sid])
                            ):
                                cs_to_inst.setdefault((int(c_idx), canon_sid), int(ii))
        else:
            mask = np.isin(inst_cand, cand_indices)
            if inst_q is not None:
                mask &= (inst_q == int(query_idx))
            for ii in np.flatnonzero(mask).tolist():
                c_i = int(inst_cand[ii])
                s_id = int(inst_spec[ii])
                if s_id in sid_set:
                    cs_to_inst[(c_i, s_id)] = int(ii)
                elif inst_spos is not None:
                    spos = int(inst_spos[ii])
                    if 0 <= spos < n_sids:
                        canon_sid = int(sids[spos])
                        if (int(inst_pk_off[ii + 1]) - int(inst_pk_off[ii])) == (
                            int(sp_off[canon_sid + 1]) - int(sp_off[canon_sid])
                        ):
                            cs_to_inst.setdefault((c_i, canon_sid), int(ii))

    scan_mzs: list[np.ndarray] = []
    scan_ws: list[np.ndarray] = []
    scan_wsafe: list[np.ndarray] = []
    for s_id in sids.tolist():
        a, b = int(sp_off[s_id]), int(sp_off[s_id + 1])
        scan_mzs.append(np.asarray(packed_sp.mz[a:b], dtype=np.float64))
        scan_ws.append(np.asarray(packed_sp.w[a:b], dtype=np.float32))
        ws_s: np.ndarray | None = None
        for c_idx in cand_indices.tolist():
            ii = cs_to_inst.get((int(c_idx), int(s_id)))
            if ii is not None:
                pa, pb = int(inst_pk_off[ii]), int(inst_pk_off[ii + 1])
                ws_s = np.asarray(per_peak["peak_w_safe"][pa:pb], dtype=np.float32)
                break
        if ws_s is None:
            ws_s = scan_ws[-1].copy()
        scan_wsafe.append(ws_s)

    cross_sup = compute_cross_scan_support(scan_mzs)

    all_entries: list[tuple[int, int, float]] = []
    tot_peaks = sum(len(m) for m in scan_mzs)
    if tot_peaks <= max_peaks:
        for si, m in enumerate(scan_mzs):
            for pj in range(len(m)):
                all_entries.append((si, pj, float(scan_wsafe[si][pj])))
    else:
        n_s = len(scan_mzs)
        base_quota = max(1, max_peaks // max(1, n_s))
        chosen: set[tuple[int, int]] = set()
        rem_pool: list[tuple[float, int, int]] = []
        for si, ws_s in enumerate(scan_wsafe):
            order = np.argsort(-ws_s, kind="mergesort")
            for rank_i, pj in enumerate(order.tolist()):
                if rank_i < base_quota and len(chosen) < max_peaks:
                    chosen.add((si, pj))
                else:
                    rem_pool.append((float(ws_s[pj]), si, pj))
        if len(chosen) < max_peaks and rem_pool:
            rem_pool.sort(key=lambda t: -t[0])
            for _, si, pj in rem_pool:
                if len(chosen) >= max_peaks:
                    break
                chosen.add((si, pj))
        for si, pj in chosen:
            all_entries.append((si, pj, float(scan_wsafe[si][pj])))

    all_entries.sort(key=lambda t: (float(scan_mzs[t[0]][t[1]]), t[0], t[1]))
    P = len(all_entries)

    peak_mz = np.zeros(P, dtype=np.float32)
    peak_feat = np.zeros((P, PEAK_STATIC_DIM), dtype=np.float32)
    peak_adduct = np.zeros(P, dtype=np.int64)
    peak_w_safe_out = np.zeros(P, dtype=np.float32)

    scan_pmz = np.asarray(packed_sp.precursor_mz, dtype=np.float64)
    scan_aid = np.asarray(packed_sp.adduct_id, dtype=np.int64)
    scan_chg = np.asarray(packed_sp.charge, dtype=np.int64)
    scan_ce = np.asarray(packed_sp.ce, dtype=np.float32)
    scan_max_w = [float(np.max(w)) if w.size else 1.0 for w in scan_ws]

    for p_out, (si, pj, _) in enumerate(all_entries):
        s_id = int(sids[si])
        mz_v = float(scan_mzs[si][pj])
        w_v = float(scan_ws[si][pj])
        ws_v = float(scan_wsafe[si][pj])
        rel_int = float((w_v / max(scan_max_w[si], 1e-12)) ** 2)
        pmz_v = float(scan_pmz[s_id])
        mz_over_pmz = float(np.clip(mz_v / max(pmz_v, 1.0), 0.0, 1.5))
        ce_row = scan_ce[s_id]
        ce_ok = np.isfinite(ce_row) & (ce_row > 0.0)
        has_ce = 1.0 if np.any(ce_ok) else 0.0
        ce_norm = float(np.clip(np.mean(ce_row[ce_ok]) / 100.0, 0.0, 2.0)) if np.any(ce_ok) else 0.0
        pol = 1.0 if int(scan_chg[s_id]) >= 0 else -1.0

        peak_mz[p_out] = mz_v
        peak_adduct[p_out] = int(scan_aid[s_id])
        peak_w_safe_out[p_out] = ws_v
        peak_feat[p_out] = (
            mz_v / 1000.0,
            mz_over_pmz,
            math.log1p(rel_int * 100.0) / math.log1p(100.0),
            rel_int,
            ws_v,
            math.log(max(ws_v, 1e-5)) / 10.0,
            ce_norm,
            has_ce,
            pol,
            float(cross_sup[si][pj]),
        )

    peak_ll_mat = np.full((K, P), -20.0, dtype=np.float32)
    peak_exp_mat = np.zeros((K, P), dtype=np.float32)
    peak_llr_mat = np.full((K, P), -15.0, dtype=np.float32)
    peak_mt_mat = np.zeros((K, P), dtype=np.float32)
    cand_valid = np.zeros(K, dtype=np.bool_)

    pp_ll = per_peak["peak_ll"]
    pp_exp = per_peak["peak_explained"]
    pp_llr = per_peak["peak_llr"]
    pp_mt = per_peak["peak_matched"]

    scan_to_out_and_local: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    tmp_groups: dict[int, list[tuple[int, int]]] = {}
    for p_out, (si, pj, _) in enumerate(all_entries):
        tmp_groups.setdefault(si, []).append((p_out, pj))
    for si, pairs in tmp_groups.items():
        scan_to_out_and_local[si] = (
            np.fromiter((t[0] for t in pairs), dtype=np.int64, count=len(pairs)),
            np.fromiter((t[1] for t in pairs), dtype=np.int64, count=len(pairs)),
        )

    for k_i, c_idx in enumerate(cand_indices.tolist()):
        got_any = False
        for si, (out_pos, loc_pos) in scan_to_out_and_local.items():
            ii = cs_to_inst.get((int(c_idx), int(sids[si])))
            if ii is None:
                continue
            got_any = True
            pa = int(inst_pk_off[ii])
            src_idx = pa + loc_pos
            peak_ll_mat[k_i, out_pos] = pp_ll[src_idx]
            peak_exp_mat[k_i, out_pos] = pp_exp[src_idx]
            peak_llr_mat[k_i, out_pos] = pp_llr[src_idx]
            peak_mt_mat[k_i, out_pos] = pp_mt[src_idx].astype(np.float32)
        cand_valid[k_i] = got_any and bool(np.isfinite(ll_fwd_f32[k_i]))

    bag_out: dict[str, np.ndarray] = {
        "peak_mz": peak_mz,
        "peak_feat": peak_feat,
        "peak_adduct": peak_adduct,
        "peak_w_safe": peak_w_safe_out,
        "peak_ll": peak_ll_mat,
        "peak_explained": peak_exp_mat,
        "peak_llr": peak_llr_mat,
        "peak_matched": peak_mt_mat,
        "cand_valid": cand_valid,
        "formula_id": formula_ids,
        "ll_fwd": np.where(np.isfinite(ll_fwd_f32), ll_fwd_f32, -1e4).astype(np.float32),
    }
    for src_k, dst_k in (
        ("cand_ll_obs", "fwd_ll_obs"),
        ("cand_unmatched_mass", "fwd_unmatched_mass"),
        ("cand_smooth_log_m", "fwd_smooth_log_m"),
    ):
        arr_raw = per_peak.get(src_k)
        if arr_raw is not None:
            if K > 0:
                arr_c = np.asarray(arr_raw, dtype=np.float32)[cand_indices]
                bag_out[dst_k] = np.nan_to_num(arr_c, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            else:
                bag_out[dst_k] = np.zeros(0, dtype=np.float32)
    if ref_peak_feat is not None:
        bag_out["ref_peak_feat"] = np.asarray(ref_peak_feat, dtype=np.float32)
    if cand_phys_feat is not None:
        bag_out["cand_phys_feat"] = np.asarray(cand_phys_feat, dtype=np.float32)
    if cand_motif_emb is not None:
        bag_out["cand_motif_emb"] = np.asarray(cand_motif_emb, dtype=np.float16)
    if cand_frag_tokens is not None:
        bag_out["cand_frag_tokens"] = np.nan_to_num(
            np.asarray(cand_frag_tokens, dtype=np.float16), nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float16)
    elif per_peak.get("cand_frag_tokens") is not None:
        ft_all = np.asarray(per_peak["cand_frag_tokens"], dtype=np.float16)
        if K > 0:
            ft_c = ft_all[cand_indices]
            bag_out["cand_frag_tokens"] = np.nan_to_num(ft_c, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
        else:
            bag_out["cand_frag_tokens"] = np.zeros((0, *ft_all.shape[1:]), dtype=np.float16)
    return bag_out


def collate_bag_batch(
    bags: Sequence[Mapping[str, Any]],
    *,
    device: torch.device | None = None,
    max_peaks: int | None = None,
    cand_phys_dim: int | None = None,
    pad_k: int | None = None,
    pad_p: int | None = None,
    pad_b: int | None = None,
    pin_memory: bool = False,
) -> dict[str, torch.Tensor]:
    """Pad a list of packed bag dicts to ``(B_out, K_max, P_max)`` tensors (with optional ref-peak & cand-phys).

    Supports static-shape right-padding via ``pad_b``, ``pad_k``, ``pad_p`` (for zero-recompile
    ``torch.compile`` training/eval) and optional pinned host memory for async CUDA H2D copies.

    Supports v31 8-col, legacy v32 10/13-col, and v32 16-col ``cand_phys_feat`` cleanly: if ``s_ret`` (col 8),
    ``c1_log_lr`` (col 9), ``c1_sim_max`` (col 10), ``c1_frag_max`` (col 11), ``c1_n_matched`` /
    ``c1_n_matched_peaks`` (col 12, ``log1p(max(0, arr)) / 4.0``), ``fwd_ll_obs`` (col 13),
    ``fwd_unmatched_mass`` (col 14), or ``fwd_smooth_log_m`` (col 15) are passed as top-level bag arrays (or
    ``cand_phys_dim=16``), they are mapped cleanly into ``cand_phys_feat`` (defaulting missing keys to 0.0).
    """
    B_raw = len(bags)
    B = max(B_raw, int(pad_b)) if (pad_b is not None and int(pad_b) > 0) else B_raw
    K_raw_max = max(1, max(int(b["peak_ll"].shape[0]) for b in bags))
    K_max = max(K_raw_max, int(pad_k)) if (pad_k is not None and int(pad_k) > 0) else K_raw_max
    P_raw_max = max(1, max(int(b["peak_ll"].shape[1]) for b in bags))
    P_cap = min(P_raw_max, int(max_peaks)) if max_peaks is not None else P_raw_max
    P_max = max(P_cap, int(pad_p)) if (pad_p is not None and int(pad_p) > 0) else P_cap
    if max_peaks is not None and pad_p is not None and int(pad_p) > int(max_peaks):
        P_max = int(pad_p)

    has_ref = any("ref_peak_feat" in b and b["ref_peak_feat"] is not None for b in bags)
    has_extra_phys = any(
        (b.get("s_ret") is not None)
        or (b.get("c1_log_lr") is not None)
        or (b.get("c1_sim_max") is not None)
        or (b.get("c1_frag_max") is not None)
        or (b.get("c1_n_matched") is not None)
        or (b.get("c1_n_matched_peaks") is not None)
        or (b.get("fwd_ll_obs") is not None)
        or (b.get("fwd_unmatched_mass") is not None)
        or (b.get("fwd_smooth_log_m") is not None)
        for b in bags
    )
    phys_widths = [
        int(np.asarray(b["cand_phys_feat"]).shape[-1])
        for b in bags
        if b.get("cand_phys_feat") is not None
    ]
    has_phys = bool(phys_widths) or has_extra_phys or (cand_phys_dim is not None)
    if has_phys:
        inferred_phys_dim = max(phys_widths) if phys_widths else CAND_PHYS_DIM
        if has_extra_phys:
            inferred_phys_dim = max(inferred_phys_dim, CAND_PHYS_DIM_V32)
        phys_dim = int(cand_phys_dim) if cand_phys_dim is not None else inferred_phys_dim
    else:
        phys_dim = CAND_PHYS_DIM

    motif_sample = next((b["cand_motif_emb"] for b in bags if b.get("cand_motif_emb") is not None), None)
    has_motif = motif_sample is not None
    frag_sample = next((b["cand_frag_tokens"] for b in bags if b.get("cand_frag_tokens") is not None), None)
    has_frag = frag_sample is not None

    peak_mz = np.zeros((B, P_max), dtype=np.float32)
    peak_feat = np.zeros((B, P_max, PEAK_STATIC_DIM), dtype=np.float32)
    peak_adduct = np.zeros((B, P_max), dtype=np.int64)
    peak_w_safe = np.zeros((B, P_max), dtype=np.float32)
    peak_valid = np.zeros((B, P_max), dtype=np.bool_)

    peak_ll = np.full((B, K_max, P_max), -20.0, dtype=np.float32)
    peak_explained = np.zeros((B, K_max, P_max), dtype=np.float32)
    peak_llr = np.full((B, K_max, P_max), -15.0, dtype=np.float32)
    peak_matched = np.zeros((B, K_max, P_max), dtype=np.float32)
    ref_peak_feat = np.zeros((B, K_max, P_max, REF_PEAK_RAW_DIM), dtype=np.float32) if has_ref else None
    cand_phys_feat = np.zeros((B, K_max, phys_dim), dtype=np.float32) if has_phys else None
    cand_motif_emb = (
        np.zeros((B, K_max, int(motif_sample.shape[1]), int(motif_sample.shape[2])), dtype=np.float16)
        if has_motif and motif_sample is not None
        else None
    )
    cand_frag_tokens = (
        np.zeros((B, K_max, int(frag_sample.shape[1]), int(frag_sample.shape[2])), dtype=np.float16)
        if has_frag and frag_sample is not None
        else None
    )
    cand_valid = np.zeros((B, K_max), dtype=np.bool_)
    same_formula = np.zeros((B, K_max, K_max), dtype=np.bool_)
    ll_fwd = np.full((B, K_max), -1e4, dtype=np.float32)
    target = np.full(B, -1, dtype=np.int64)

    for bi, bag in enumerate(bags):
        K, P_raw = bag["peak_ll"].shape
        P_lim = min(P_max, int(max_peaks)) if max_peaks is not None else P_max
        P = min(P_raw, P_lim)
        if P > 0:
            peak_mz[bi, :P] = bag["peak_mz"][:P]
            peak_feat[bi, :P] = bag["peak_feat"][:P]
            peak_adduct[bi, :P] = bag["peak_adduct"][:P]
            peak_w_safe[bi, :P] = bag["peak_w_safe"][:P]
            peak_valid[bi, :P] = True
        if K > 0:
            if P > 0:
                peak_ll[bi, :K, :P] = bag["peak_ll"][:, :P]
                peak_explained[bi, :K, :P] = bag["peak_explained"][:, :P]
                peak_llr[bi, :K, :P] = bag["peak_llr"][:, :P]
                peak_matched[bi, :K, :P] = bag["peak_matched"][:, :P]
                if ref_peak_feat is not None and bag.get("ref_peak_feat") is not None:
                    ref_peak_feat[bi, :K, :P] = bag["ref_peak_feat"][:, :P]
            if cand_phys_feat is not None:
                src_d = 0
                if bag.get("cand_phys_feat") is not None:
                    src = np.asarray(bag["cand_phys_feat"], dtype=np.float32)
                    src_d = int(src.shape[-1])
                    copy_d = min(src_d, phys_dim)
                    cand_phys_feat[bi, :K, :copy_d] = src[:, :copy_d]
                if phys_dim >= 9 and src_d < 9 and bag.get("s_ret") is not None:
                    cand_phys_feat[bi, :K, 8] = np.nan_to_num(
                        np.asarray(bag["s_ret"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
                if phys_dim >= 10 and src_d < 10 and bag.get("c1_log_lr") is not None:
                    cand_phys_feat[bi, :K, 9] = np.nan_to_num(
                        np.asarray(bag["c1_log_lr"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
                if phys_dim >= 11 and src_d < 11 and bag.get("c1_sim_max") is not None:
                    cand_phys_feat[bi, :K, 10] = np.nan_to_num(
                        np.asarray(bag["c1_sim_max"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
                if phys_dim >= 12 and src_d < 12 and bag.get("c1_frag_max") is not None:
                    cand_phys_feat[bi, :K, 11] = np.nan_to_num(
                        np.asarray(bag["c1_frag_max"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
                if phys_dim >= 13 and src_d < 13:
                    n_mat_raw = bag.get("c1_n_matched")
                    if n_mat_raw is None:
                        n_mat_raw = bag.get("c1_n_matched_peaks")
                    if n_mat_raw is not None:
                        arr_nm = np.nan_to_num(
                            np.asarray(n_mat_raw, dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                        )
                        cand_phys_feat[bi, :K, 12] = np.log1p(np.maximum(0.0, arr_nm)) / 4.0
                if phys_dim >= 14 and src_d < 14 and bag.get("fwd_ll_obs") is not None:
                    cand_phys_feat[bi, :K, 13] = np.nan_to_num(
                        np.asarray(bag["fwd_ll_obs"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
                if phys_dim >= 15 and src_d < 15 and bag.get("fwd_unmatched_mass") is not None:
                    cand_phys_feat[bi, :K, 14] = np.nan_to_num(
                        np.asarray(bag["fwd_unmatched_mass"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
                if phys_dim >= 16 and src_d < 16 and bag.get("fwd_smooth_log_m") is not None:
                    cand_phys_feat[bi, :K, 15] = np.nan_to_num(
                        np.asarray(bag["fwd_smooth_log_m"], dtype=np.float32).reshape(K), nan=0.0, posinf=0.0, neginf=0.0
                    )
            if cand_motif_emb is not None and bag.get("cand_motif_emb") is not None:
                cand_motif_emb[bi, :K] = np.asarray(bag["cand_motif_emb"], dtype=np.float16)
            if cand_frag_tokens is not None and bag.get("cand_frag_tokens") is not None:
                cand_frag_tokens[bi, :K] = np.asarray(bag["cand_frag_tokens"], dtype=np.float16)
            cand_valid[bi, :K] = bag["cand_valid"]
            fids = bag["formula_id"]
            same_formula[bi, :K, :K] = (fids[:, None] == fids[None, :])
            ll_fwd[bi, :K] = bag["ll_fwd"]
        if "target" in bag:
            target[bi] = int(bag["target"])

    out: dict[str, torch.Tensor] = {
        "peak_mz": torch.from_numpy(peak_mz),
        "peak_feat": torch.from_numpy(peak_feat),
        "peak_adduct": torch.from_numpy(peak_adduct),
        "peak_w_safe": torch.from_numpy(peak_w_safe),
        "peak_valid": torch.from_numpy(peak_valid),
        "peak_ll": torch.from_numpy(peak_ll),
        "peak_explained": torch.from_numpy(peak_explained),
        "peak_llr": torch.from_numpy(peak_llr),
        "peak_matched": torch.from_numpy(peak_matched),
        "cand_valid": torch.from_numpy(cand_valid),
        "same_formula": torch.from_numpy(same_formula),
        "ll_fwd": torch.from_numpy(ll_fwd),
        "target": torch.from_numpy(target),
    }
    if ref_peak_feat is not None:
        out["ref_peak_feat"] = torch.from_numpy(ref_peak_feat)
    if cand_phys_feat is not None:
        out["cand_phys_feat"] = torch.from_numpy(cand_phys_feat)
    if cand_motif_emb is not None:
        out["cand_motif_emb"] = torch.from_numpy(cand_motif_emb)
    if cand_frag_tokens is not None:
        out["cand_frag_tokens"] = torch.from_numpy(cand_frag_tokens)
    if device is not None:
        if pin_memory and device.type == "cuda":
            out = {k: v.pin_memory().to(device, non_blocking=True) for k, v in out.items()}
        else:
            out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    elif pin_memory and torch.cuda.is_available():
        out = {k: v.pin_memory() for k, v in out.items()}
    return out


def listwise_comparative_loss(
    ll_fwd: torch.Tensor,
    delta_ll_comp: torch.Tensor,
    cand_valid: torch.Tensor,
    target: torch.Tensor,
    *,
    fwd_scale: torch.Tensor | float = 1.0,
    temperature: float = 1.0,
    residual_l2: float = 1e-3,
    same_formula: torch.Tensor | None = None,
    sf_ce_weight: float = 0.0,
) -> torch.Tensor:
    """Graph-break-free listwise softmax CE on ``(fwd_scale * ll_fwd + delta_ll_comp) / temperature``,
    with optional same-formula-restricted listwise CE auxiliary loss ``sf_ce_weight * L_sf_ce``."""
    cv = cand_valid.bool()
    K = int(delta_ll_comp.shape[1])
    scores = (fwd_scale * ll_fwd.float() + delta_ll_comp.float()) / float(temperature)
    logits = scores.masked_fill(~cv, -1e9)
    t_safe = target.long().clamp(min=0, max=max(0, K - 1))
    target_valid = cv.gather(1, t_safe.unsqueeze(1)).squeeze(1)
    has_target = (target >= 0) & (target < K) & target_valid

    log_p = F.log_softmax(logits, dim=-1)
    nll = -log_p.gather(1, t_safe.unsqueeze(1)).squeeze(1)
    has_t_f = has_target.float()
    loss = (nll * has_t_f).sum() / has_t_f.sum().clamp(min=1.0)

    if same_formula is not None and float(sf_ce_weight) > 0.0:
        sf_idx = t_safe.view(-1, 1, 1).expand(-1, 1, K)
        sf_mask = same_formula.bool().gather(1, sf_idx).squeeze(1) & cv
        target_in_sf = sf_mask.gather(1, t_safe.unsqueeze(1)).squeeze(1)
        has_sf_multi = has_target & target_in_sf & (sf_mask.sum(dim=-1) >= 2)
        logits_sf = scores.masked_fill(~sf_mask, -1e9)
        log_p_sf = F.log_softmax(logits_sf, dim=-1)
        nll_sf = -log_p_sf.gather(1, t_safe.unsqueeze(1)).squeeze(1)
        sf_f = has_sf_multi.float()
        sf_ce = (nll_sf * sf_f).sum() / sf_f.sum().clamp(min=1.0)
        loss = loss + float(sf_ce_weight) * sf_ce

    if residual_l2 > 0.0:
        reg = (delta_ll_comp.float().square() * cv.float()).sum() / cv.float().sum().clamp(min=1.0)
        loss = loss + float(residual_l2) * reg
    return loss


def swapguard_permute_batch(
    batch: Mapping[str, torch.Tensor],
    *,
    generator: torch.Generator | None = None,
    permute_formula: bool = True,
    permute_query_spectra: bool = False,
) -> dict[str, torch.Tensor]:
    """SwapGuard: randomly permute all per-candidate spectrum evidence within each bag.

    Permutes ``peak_ll``, ``peak_explained``, ``peak_llr``, ``peak_matched``, ``ll_fwd``,
    and (when present) ``ref_peak_feat`` and ``cand_phys_feat`` across valid candidates.
    Candidate-only tensors (e.g. ``cand_motif_emb``, ``cand_frag_tokens``) are NEVER permuted,
    so any spectrum-free structure prior is exposed rather than masked.
    Setting ``permute_formula=False`` additionally verifies R2 (no shortcut via formula-group size).
    Setting ``permute_query_spectra=True`` additionally deranges query spectra
    ``(peak_mz, peak_feat, peak_adduct, peak_w_safe, peak_valid)`` across bags so pure-spectrum
    heads like ``DecoySubtractedFragHead`` are tested against mismatched spectra while keeping
    candidate-only ``cand_frag_tokens`` strictly unpermuted.
    """
    out = {k: v.clone() for k, v in batch.items()}
    B, K = batch["cand_valid"].shape
    dev = batch["cand_valid"].device
    ev_keys = [
        k
        for k in (
            "peak_ll",
            "peak_explained",
            "peak_llr",
            "peak_matched",
            "ll_fwd",
            "ref_peak_feat",
            "cand_phys_feat",
        )
        if k in batch and batch[k] is not None
    ]
    for b in range(B):
        valid_idx = torch.nonzero(batch["cand_valid"][b], as_tuple=False).squeeze(-1)
        nv = int(valid_idx.numel())
        if nv <= 1:
            continue
        perm_local = torch.randperm(nv, generator=generator, device="cpu").to(dev)
        src_idx = valid_idx[perm_local]
        for key in ev_keys:
            out[key][b, valid_idx] = batch[key][b, src_idx]
        if permute_formula:
            sf_b = batch["same_formula"][b]
            sf_new = sf_b.clone()
            sf_sub = sf_b[src_idx][:, src_idx]
            sf_new[valid_idx[:, None], valid_idx[None, :]] = sf_sub
            out["same_formula"][b] = sf_new
    if permute_query_spectra and B > 1:
        p = torch.randperm(B, generator=generator, device="cpu")
        q = torch.roll(p, shifts=1, dims=0)
        derang = torch.empty(B, dtype=torch.long)
        derang[p] = q
        derang_dev = derang.to(dev)
        for q_key in ("peak_mz", "peak_feat", "peak_adduct", "peak_w_safe", "peak_valid"):
            if q_key in batch and batch[q_key] is not None:
                out[q_key] = batch[q_key][derang_dev]
    return out


def _binary_auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based binary AUROC with tie midranks (returns 0.5 when degenerate)."""
    y = np.asarray(y_true, dtype=np.bool_).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = s_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        mid_rank = 0.5 * (i + 1 + j)  # 1-based midrank
        ranks[i:j] = mid_rank
        i = j
    pos_rank_sum = float(ranks[y_sorted].sum())
    u = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


def _default_predict_delta(model: PeakComparativeResidual, b: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return model(
        peak_mz=b["peak_mz"],
        peak_feat=b["peak_feat"],
        peak_adduct=b["peak_adduct"],
        peak_w_safe=b["peak_w_safe"],
        peak_ll=b["peak_ll"],
        peak_explained=b["peak_explained"],
        peak_llr=b["peak_llr"],
        peak_matched=b["peak_matched"],
        cand_valid=b["cand_valid"],
        peak_valid=b["peak_valid"],
        same_formula=b["same_formula"],
        ref_peak_feat=b.get("ref_peak_feat"),
        cand_phys_feat=b.get("cand_phys_feat"),
        cand_motif_emb=(b.get("cand_motif_emb") if model.motif_branch is not None else None),
        cand_frag_tokens=(b.get("cand_frag_tokens") if model.frag_head is not None else None),
    )


@torch.no_grad()
def compute_permuted_spectrum_auroc_gate(
    model_or_fn: PeakComparativeResidual | Callable[[dict[str, torch.Tensor]], torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    cell_ids: Sequence[str] | None = None,
    max_auroc: float = 0.52,
    min_cell_n: int = 50,
    n_perms: int = 3,
    seed: int = 20261211,
    batch_size: int | None = None,
    raise_on_fail: bool = False,
) -> dict[str, Any]:
    """Rule-5 standing gate: permute spectrum-side tensors across candidates while keeping
    candidate-only tensors (e.g. ``cand_motif_emb``), ``same_formula``, ``cand_valid``, and
    ``target`` intact, and verify per-cell ``delta_ll_E`` AUROC ``<= max_auroc`` (default 0.52).

    Any spectrum-free prior leak (via formula-group size, candidate-only motifs, or candidate
    index shortcuts) keeps ``delta_ll_E`` correlated with ``target`` after spectrum permutation
    and is caught immediately.
    """
    B = int(batch["cand_valid"].shape[0])
    if cell_ids is None:
        cells = ["ALL"] * B
    else:
        cells = [str(c) for c in cell_ids]
        if len(cells) != B:
            raise ValueError(f"cell_ids length ({len(cells)}) must match batch size B ({B})")

    if isinstance(model_or_fn, PeakComparativeResidual):
        was_training = model_or_fn.training
        model_or_fn.eval()

        def _pred(sub_b: dict[str, torch.Tensor]) -> torch.Tensor:
            return _default_predict_delta(model_or_fn, sub_b)
    else:
        was_training = False
        _pred = model_or_fn

    step = B if (batch_size is None or batch_size <= 0) else max(1, int(batch_size))
    cell_scores: dict[str, list[np.ndarray]] = {}
    cell_labels: dict[str, list[np.ndarray]] = {}
    cell_bag_aurocs: dict[str, list[float]] = {}
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_bag_aurocs: list[float] = []

    try:
        gen = torch.Generator().manual_seed(int(seed))
        perm_q_spec = batch.get("cand_frag_tokens") is not None
        for _ in range(max(1, int(n_perms))):
            b_perm = swapguard_permute_batch(
                batch,
                generator=gen,
                permute_formula=False,
                permute_query_spectra=perm_q_spec,
            )
            cv_np = b_perm["cand_valid"].detach().cpu().numpy().astype(bool)
            tgt_np = b_perm["target"].detach().cpu().numpy().astype(np.int64)

            for i0 in range(0, B, step):
                i1 = min(B, i0 + step)
                sub_b = {k: v[i0:i1] for k, v in b_perm.items()}
                delta = _pred(sub_b)
                d_np = delta.detach().float().cpu().numpy()
                for local_i in range(i1 - i0):
                    bi = i0 + local_i
                    t_i = int(tgt_np[bi])
                    if t_i < 0 or not bool(cv_np[bi, t_i]):
                        continue
                    valid_mask = cv_np[bi]
                    if int(valid_mask.sum()) < 2:
                        continue
                    sc_v = d_np[local_i, valid_mask].astype(np.float64)
                    lbl_v = np.zeros(cv_np.shape[1], dtype=np.bool_)
                    lbl_v[t_i] = True
                    y_v = lbl_v[valid_mask]
                    bag_auc = _binary_auroc_exact(y_v, sc_v)

                    cname = cells[bi]
                    cell_scores.setdefault(cname, []).append(sc_v)
                    cell_labels.setdefault(cname, []).append(y_v)
                    cell_bag_aurocs.setdefault(cname, []).append(bag_auc)
                    all_scores.append(sc_v)
                    all_labels.append(y_v)
                    all_bag_aurocs.append(bag_auc)
    finally:
        if isinstance(model_or_fn, PeakComparativeResidual) and was_training:
            model_or_fn.train()

    per_cell: dict[str, dict[str, Any]] = {}
    failed_cells: list[str] = []
    max_cell_auroc = 0.0
    for cname in sorted(cell_scores):
        sc_cat = np.concatenate(cell_scores[cname], axis=0)
        y_cat = np.concatenate(cell_labels[cname], axis=0)
        auc = _binary_auroc_exact(y_cat, sc_cat)
        bag_auc_mean = float(np.mean(cell_bag_aurocs[cname])) if cell_bag_aurocs[cname] else 0.5
        n_cell_bags = int(len(cell_bag_aurocs[cname]) // max(1, int(n_perms)))
        ok = (auc <= float(max_auroc)) and (bag_auc_mean <= float(max_auroc))
        per_cell[cname] = {
            "auroc": round(auc, 4),
            "per_bag_auroc": round(bag_auc_mean, 4),
            "n_bags": n_cell_bags,
            "passed": bool(ok),
            "gated": bool(n_cell_bags >= int(min_cell_n)),
        }
        if n_cell_bags >= int(min_cell_n):
            max_cell_auroc = max(max_cell_auroc, auc, bag_auc_mean)
            if not ok:
                failed_cells.append(cname)

    overall_auroc = (
        _binary_auroc_exact(np.concatenate(all_labels, axis=0), np.concatenate(all_scores, axis=0))
        if all_scores
        else 0.5
    )
    overall_bag_auroc = float(np.mean(all_bag_aurocs)) if all_bag_aurocs else 0.5
    passed = (
        (overall_auroc <= float(max_auroc))
        and (overall_bag_auroc <= float(max_auroc))
        and (len(failed_cells) == 0)
    )

    result: dict[str, Any] = {
        "passed": bool(passed),
        "max_auroc_threshold": float(max_auroc),
        "overall_auroc": round(overall_auroc, 4),
        "overall_per_bag_auroc": round(overall_bag_auroc, 4),
        "max_cell_auroc": round(max(max_cell_auroc, overall_auroc, overall_bag_auroc), 4),
        "per_cell": per_cell,
        "failed_cells": failed_cells,
    }
    if raise_on_fail and not passed:
        raise AssertionError(
            f"Rule 5 permuted-spectrum delta_ll_E AUROC gate FAILED (> {max_auroc:.2f}): "
            f"overall={overall_auroc:.4f} (per_bag={overall_bag_auroc:.4f}), "
            f"failed_cells={failed_cells}, per_cell={per_cell}"
        )
    return result


def swapguard_same_precursor_permute_batch(
    batch: Mapping[str, torch.Tensor],
    *,
    generator: torch.Generator | None = None,
    bucket_ids: Sequence[str] | None = None,
    pmz_tol_da: float = 5.0,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    """SwapGuard Same-Precursor Permutation: permute candidate-indexed spectrum evidence within each bag
    AND derange query spectra ``(peak_mz, peak_feat, peak_adduct, peak_w_safe, peak_valid)`` strictly
    between DIFFERENT bags inside the SAME ``(polarity, bucket/pmz)`` group!

    Leaves candidate-only tensors (``cand_frag_tokens``, ``cand_motif_emb``), ``same_formula``,
    ``cand_valid``, and ``target`` strictly UNPERMUTED so any gated prior leak
    ``f(F) * psi(pmz_Q - mass(F))`` stays activated and is immediately exposed.

    Returns ``(permuted_batch, matched_mask (B,) bool, abs_dpmz (B,) float64)``.
    """
    out = swapguard_permute_batch(
        batch, generator=generator, permute_formula=False, permute_query_spectra=False
    )
    B = int(batch["cand_valid"].shape[0])
    dev = batch["cand_valid"].device
    pol_t, pmz_t = infer_bag_pol_pmz(
        batch["peak_mz"], batch["peak_feat"], batch["peak_w_safe"], batch["peak_valid"]
    )
    pol_np = pol_t.detach().cpu().numpy().astype(np.int64)
    pmz_np = pmz_t.detach().cpu().numpy().astype(np.float64)
    has_pk = batch["peak_valid"].bool().any(dim=-1).detach().cpu().numpy()

    def _derange_indices(idxs: list[int]) -> list[int]:
        n = len(idxs)
        p = torch.randperm(n, generator=generator, device="cpu").tolist()
        q = p[1:] + p[:1]
        res = [0] * n
        for pi, qi in zip(p, q, strict=True):
            res[pi] = idxs[qi]
        return res

    swap_src = np.arange(B, dtype=np.int64)
    matched = np.zeros(B, dtype=np.bool_)

    if bucket_ids is not None:
        if len(bucket_ids) != B:
            raise ValueError(f"bucket_ids length ({len(bucket_ids)}) != B ({B})")
        groups: dict[tuple[int, str], list[int]] = {}
        for bi in range(B):
            if has_pk[bi]:
                groups.setdefault((int(pol_np[bi]), str(bucket_ids[bi])), []).append(bi)
        for members in groups.values():
            if len(members) >= 2:
                der = _derange_indices(members)
                for dst_i, src_i in zip(members, der, strict=True):
                    swap_src[dst_i] = src_i
                    matched[dst_i] = True
    else:
        # Cluster bags within each polarity by tight pmz window (<= pmz_tol_da).
        for pol_v in (0, 1):
            idxs_p = [bi for bi in range(B) if has_pk[bi] and int(pol_np[bi]) == pol_v]
            if len(idxs_p) < 2:
                continue
            idxs_p.sort(key=lambda i: pmz_np[i])
            clusters: list[list[int]] = []
            cur: list[int] = [idxs_p[0]]
            for bi in idxs_p[1:]:
                if (pmz_np[bi] - pmz_np[cur[0]]) <= float(pmz_tol_da) and len(cur) < 16:
                    cur.append(bi)
                else:
                    clusters.append(cur)
                    cur = [bi]
            clusters.append(cur)
            for cl in clusters:
                if len(cl) >= 2:
                    der = _derange_indices(cl)
                    for dst_i, src_i in zip(cl, der, strict=True):
                        swap_src[dst_i] = src_i
                        matched[dst_i] = True

        # Fallback on very sparse/tiny panels: pair adjacent sorted nearest-pmz neighbors within polarity.
        if int(matched.sum()) < min(4, B):
            for pol_v in (0, 1):
                idxs_p = [bi for bi in range(B) if has_pk[bi] and int(pol_np[bi]) == pol_v]
                if len(idxs_p) < 2:
                    continue
                idxs_p.sort(key=lambda i: pmz_np[i])
                i = 0
                while i + 1 < len(idxs_p):
                    if i + 3 == len(idxs_p):
                        grp = idxs_p[i : i + 3]
                        i += 3
                    else:
                        grp = idxs_p[i : i + 2]
                        i += 2
                    der = _derange_indices(grp)
                    for dst_i, src_i in zip(grp, der, strict=True):
                        swap_src[dst_i] = src_i
                        matched[dst_i] = True

    src_dev = torch.from_numpy(swap_src).to(dev)
    for q_key in ("peak_mz", "peak_feat", "peak_adduct", "peak_w_safe", "peak_valid"):
        if q_key in batch and batch[q_key] is not None:
            out[q_key] = batch[q_key][src_dev]
    abs_dpmz = np.abs(pmz_np - pmz_np[swap_src])
    return out, matched, abs_dpmz


@torch.no_grad()
def compute_same_precursor_swap_auroc_gate(
    model_or_fn: PeakComparativeResidual | Callable[[dict[str, torch.Tensor]], torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    cell_ids: Sequence[str] | None = None,
    bucket_ids: Sequence[str] | None = None,
    pmz_tol_da: float = 5.0,
    max_auroc: float = 0.52,
    min_cell_n: int = 50,
    n_perms: int = 3,
    seed: int = 20261212,
    batch_size: int | None = None,
    raise_on_fail: bool = False,
) -> dict[str, Any]:
    """Rule-5 Same-Precursor Swap AUROC Gate: swaps query spectra strictly between DIFFERENT bags
    inside the same ``(polarity, pmz/formula bucket)`` while keeping candidate-only tensors
    (``cand_frag_tokens``, ``cand_motif_emb``), ``same_formula``, ``cand_valid``, and ``target``
    intact, verifying per-cell AUROC ``<= max_auroc`` (default 0.52).

    Specifically catches gated mass-matched prior leaks ``f(F) * psi(pmz_Q - mass(F))`` that a
    random cross-mass swap would hide.
    """
    B = int(batch["cand_valid"].shape[0])
    if cell_ids is None:
        cells = ["ALL"] * B
    else:
        cells = [str(c) for c in cell_ids]
        if len(cells) != B:
            raise ValueError(f"cell_ids length ({len(cells)}) must match batch size B ({B})")

    if isinstance(model_or_fn, PeakComparativeResidual):
        was_training = model_or_fn.training
        model_or_fn.eval()

        def _pred(sub_b: dict[str, torch.Tensor]) -> torch.Tensor:
            return _default_predict_delta(model_or_fn, sub_b)
    else:
        was_training = False
        _pred = model_or_fn

    step = B if (batch_size is None or batch_size <= 0) else max(1, int(batch_size))
    cell_scores: dict[str, list[np.ndarray]] = {}
    cell_labels: dict[str, list[np.ndarray]] = {}
    cell_bag_aurocs: dict[str, list[float]] = {}
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_bag_aurocs: list[float] = []
    dpmz_vals: list[float] = []
    n_matched_unique = 0

    try:
        gen = torch.Generator().manual_seed(int(seed))
        for p_i in range(max(1, int(n_perms))):
            b_perm, matched_m, abs_dpmz = swapguard_same_precursor_permute_batch(
                batch, generator=gen, bucket_ids=bucket_ids, pmz_tol_da=pmz_tol_da
            )
            if p_i == 0:
                n_matched_unique = int(matched_m.sum())
            cv_np = b_perm["cand_valid"].detach().cpu().numpy().astype(bool)
            tgt_np = b_perm["target"].detach().cpu().numpy().astype(np.int64)

            for i0 in range(0, B, step):
                i1 = min(B, i0 + step)
                sub_b = {k: v[i0:i1] for k, v in b_perm.items()}
                delta = _pred(sub_b)
                d_np = delta.detach().float().cpu().numpy()
                for local_i in range(i1 - i0):
                    bi = i0 + local_i
                    if not bool(matched_m[bi]):
                        continue
                    t_i = int(tgt_np[bi])
                    if t_i < 0 or not bool(cv_np[bi, t_i]):
                        continue
                    valid_mask = cv_np[bi]
                    if int(valid_mask.sum()) < 2:
                        continue
                    dpmz_vals.append(float(abs_dpmz[bi]))
                    sc_v = d_np[local_i, valid_mask].astype(np.float64)
                    lbl_v = np.zeros(cv_np.shape[1], dtype=np.bool_)
                    lbl_v[t_i] = True
                    y_v = lbl_v[valid_mask]
                    bag_auc = _binary_auroc_exact(y_v, sc_v)

                    cname = cells[bi]
                    cell_scores.setdefault(cname, []).append(sc_v)
                    cell_labels.setdefault(cname, []).append(y_v)
                    cell_bag_aurocs.setdefault(cname, []).append(bag_auc)
                    all_scores.append(sc_v)
                    all_labels.append(y_v)
                    all_bag_aurocs.append(bag_auc)
    finally:
        if isinstance(model_or_fn, PeakComparativeResidual) and was_training:
            model_or_fn.train()

    per_cell: dict[str, dict[str, Any]] = {}
    failed_cells: list[str] = []
    max_cell_auroc = 0.0
    for cname in sorted(cell_scores):
        sc_cat = np.concatenate(cell_scores[cname], axis=0)
        y_cat = np.concatenate(cell_labels[cname], axis=0)
        auc = _binary_auroc_exact(y_cat, sc_cat)
        bag_auc_mean = float(np.mean(cell_bag_aurocs[cname])) if cell_bag_aurocs[cname] else 0.5
        n_cell_bags = int(len(cell_bag_aurocs[cname]) // max(1, int(n_perms)))
        ok = (auc <= float(max_auroc)) and (bag_auc_mean <= float(max_auroc))
        per_cell[cname] = {
            "auroc": round(auc, 4),
            "per_bag_auroc": round(bag_auc_mean, 4),
            "n_bags": n_cell_bags,
            "passed": bool(ok),
            "gated": bool(n_cell_bags >= int(min_cell_n)),
        }
        if n_cell_bags >= int(min_cell_n):
            max_cell_auroc = max(max_cell_auroc, auc, bag_auc_mean)
            if not ok:
                failed_cells.append(cname)

    overall_auroc = (
        _binary_auroc_exact(np.concatenate(all_labels, axis=0), np.concatenate(all_scores, axis=0))
        if all_scores
        else 0.5
    )
    overall_bag_auroc = float(np.mean(all_bag_aurocs)) if all_bag_aurocs else 0.5
    passed = (
        (overall_auroc <= float(max_auroc))
        and (overall_bag_auroc <= float(max_auroc))
        and (len(failed_cells) == 0)
    )
    result: dict[str, Any] = {
        "passed": bool(passed),
        "max_auroc_threshold": float(max_auroc),
        "overall_auroc": round(overall_auroc, 4),
        "overall_per_bag_auroc": round(overall_bag_auroc, 4),
        "max_cell_auroc": round(max(max_cell_auroc, overall_auroc, overall_bag_auroc), 4),
        "n_matched_bags": int(n_matched_unique),
        "median_abs_dpmz": round(float(np.median(dpmz_vals)), 3) if dpmz_vals else 0.0,
        "max_abs_dpmz": round(float(np.max(dpmz_vals)), 3) if dpmz_vals else 0.0,
        "per_cell": per_cell,
        "failed_cells": failed_cells,
    }
    if raise_on_fail and not passed:
        raise AssertionError(
            f"Rule 5 same-precursor swap AUROC gate FAILED (> {max_auroc:.2f}): "
            f"overall={overall_auroc:.4f} (per_bag={overall_bag_auroc:.4f}, "
            f"median_dpmz={result['median_abs_dpmz']}), failed_cells={failed_cells}, per_cell={per_cell}"
        )
    return result
