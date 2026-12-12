"""C1PeakFormer: Peak-Set Bi-Directional Cross-Attention + Neutral-Loss Invariance + Within-Bag Competition.

Replaces `C1NeuralMatcher v3`'s aligned-peak-only scalar encoder and independent candidate scoring with:
  1. SpecDenoise ABC + Top-48 Peak-Set Representation per scan (47 denoised fragments + optional precursor
     survival token), carrying `[m/z, nl = pmz - mz, log_intensity, rel_intensity, is_precursor, rank_norm]`.
  2. Intra-Scan Peak Self-Attention (run ONCE per unique scan for 20x+ inference speedup) followed by
     2-layer Symmetric Bi-Directional Cross-Attention between `Q_peaks (P, d)` and `R_peaks (P, d)` with
     continuous pairwise `(Delta_mz, Delta_nl, Delta_carrier)` multi-scale RBF/ppm/signed-drift attention bias.
     Directly observes unmatched intense fragments, cross-CE subset/superset cascades, precursor survival,
     and cross-adduct neutral-loss / carrier-shift alignment, fused with `v3`'s 28-dim exact 3-coordinate
     drift-coherence & compatible-scan features.
  3. Within-Bag Competitive Set Self-Attention Head: 1-layer permutation-equivariant set self-attention over
     all library-matched candidates `{c_1, ..., c_M}` in the SAME query bag, trained jointly with binary BCE +
     hard-FP penalty + `(M+1)`-way absent-option listwise cross-entropy.

Strict zero-leakage & SwapGuard invariants:
  - Strictly permutation-invariant within each peak set and scan-pair bag, and strictly permutation-equivariant
    across candidates in a query bag.
  - Zero catalog-count or library-size shortcuts.
  - Candidates with 0 matched fragment peaks (`mz < pmz - 1.6`) are masked out of competition and hard-floored
    to `ZERO_MATCH_FLOOR = -15.0` (exact `c1_prob = 0.0`).
  - FP16/BF16 safe (`< 5s` Kaggle 400q inference, `<= 2.0 GiB` inference VRAM).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange

from casmi.isoformer.c1_matcher import (
    _PMA,
    DEFAULT_M_MAX,
    PAIR_CTX_DIM,
    ZERO_MATCH_FLOOR,
    build_adduct_carrier_table,
    extract_scan_pair_features,
    pre_rank_score,
)
from casmi.spectra import SpectrumStore
from casmi.specuni.denoise import (
    ABOVE_PMZ_DA,
    DEFECT_NEG_INTERCEPT,
    DEFECT_NEG_SLOPE,
    DEFECT_POS_INTERCEPT,
    DEFECT_POS_SLOPE,
    RINGING_MAX_DA,
    RINGING_MIN_DA,
)

PEAK_IN_DIM = 6
PAIR_BIAS_DIM = 14
PF_BAG_STAT_DIM = 8
DEFAULT_P_MAX = 48


def compute_compat_match_fracs_v2(
    n_matched: np.ndarray,
    same_pol: np.ndarray,
    same_adduct: np.ndarray,
    ce_diff: np.ndarray,
    ce_known: np.ndarray,
) -> tuple[float, float, float]:
    """Compute pre-truncation `(compat_pol_mf, compat_add_mf, compat_ce_mf)` over compatible scans.

    Strictly permutation-invariant and library-count-invariant:
      - `compat_pol_mf`: fraction of same-polarity pairs with `n_matched >= 2` (fallback: all).
      - `compat_add_mf`: fraction of same-adduct pairs with `n_matched >= 2` (fallback: `compat_pol_mf`).
      - `compat_ce_mf`: fraction of same-polarity CE-compatible (`ce_known < 0.5` or `ce_diff <= 0.40`,
        i.e., `|ce_q - ce_r| <= 20 eV`) pairs with `n_matched >= 2` (fallback: `compat_pol_mf`).
    """
    n = len(n_matched)
    if n == 0:
        return 0.0, 0.0, 0.0
    hit = n_matched >= 2
    pol_m = same_pol > 0.5
    add_m = same_adduct > 0.5
    ce_m = pol_m & ((ce_known < 0.5) | (ce_diff <= 0.40))
    pol_frac = float(hit[pol_m].mean()) if bool(pol_m.any()) else float(hit.mean())
    add_frac = float(hit[add_m].mean()) if bool(add_m.any()) else pol_frac
    ce_frac = float(hit[ce_m].mean()) if bool(ce_m.any()) else pol_frac
    return pol_frac, add_frac, ce_frac


@njit(cache=True)
def _extract_one_scan_peaks(
    s_idx: int,
    row: int,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    off_all: np.ndarray,
    prec_all: np.ndarray,
    ad_all: np.ndarray,
    pol_tbl: np.ndarray,
    p_max: int,
    min_rel: float,
    log101: float,
    peak_feat: np.ndarray,
    peak_mz: np.ndarray,
    peak_nl: np.ndarray,
    peak_mask: np.ndarray,
) -> None:
    p0 = off_all[row]
    p1 = off_all[row + 1]
    n_raw = p1 - p0
    if n_raw <= 0:
        return

    pmz = float(prec_all[row])
    pmz_ok = np.isfinite(pmz) and pmz > 0.0
    ad = int(ad_all[row])
    # Apply Filter C (mass defect) for singly-charged spectra (default when polarity != 0 or unknown)
    use_defect = True
    if ad >= 0 and ad < len(pol_tbl) and pol_tbl[ad] == 0:
        use_defect = False

    # Pass 1: apply SpecDenoise ABC with < min_peaks_keep(2) safety fallback
    keep = np.zeros(n_raw, dtype=np.uint8)
    n_fin = 0
    n_keep = 0
    w_keep = 0.0
    for i in range(n_raw):
        m = float(mz_all[p0 + i])
        v = float(in_all[p0 + i])
        if not (np.isfinite(m) and np.isfinite(v) and v > 0.0 and m > 0.0):
            continue
        n_fin += 1
        ok = True
        if pmz_ok:
            delta = abs(m - pmz)
            # Filter A: precursor ringing sidelobes
            if delta > RINGING_MIN_DA and delta < RINGING_MAX_DA:
                ok = False
            # Filter B: above-precursor noise / C13 precursor isotopes
            if m > pmz + ABOVE_PMZ_DA:
                ok = False
        if ok and use_defect:
            # Filter C: chemically impossible mass defect (|charge| == 1)
            frac = m - math.floor(m)
            max_pos = DEFECT_POS_SLOPE * m + DEFECT_POS_INTERCEPT
            max_neg = DEFECT_NEG_SLOPE * m + DEFECT_NEG_INTERCEPT
            if frac > max_pos and frac < (1.0 - max_neg):
                ok = False
        if ok:
            keep[i] = 1
            n_keep += 1
            w_keep += v

    if n_fin == 0:
        return

    min_need = 2 if n_fin >= 2 else n_fin
    if n_keep < min_need or w_keep <= 0.0:
        # Safety fallback: keep all finite positive peaks
        for i in range(n_raw):
            m = float(mz_all[p0 + i])
            v = float(in_all[p0 + i])
            keep[i] = 1 if (np.isfinite(m) and np.isfinite(v) and v > 0.0 and m > 0.0) else 0

    # Pass 2: find precursor peak (most intense within |mz - pmz| <= 0.05) and fragment base peak (< pmz - 1.6)
    best_prec_i = -1
    best_prec_v = 0.0
    max_frag_v = 0.0
    for i in range(n_raw):
        if keep[i] == 0:
            continue
        m = float(mz_all[p0 + i])
        v = float(in_all[p0 + i])
        if pmz_ok and abs(m - pmz) <= 0.05:
            if v > best_prec_v:
                best_prec_v = v
                best_prec_i = i
        elif ((not pmz_ok) or (m < pmz - 1.6)) and v > max_frag_v:
            max_frag_v = v

    base_v = max_frag_v if max_frag_v > 0.0 else best_prec_v
    if base_v <= 0.0:
        return

    thr = min_rel * base_v
    # Collect eligible fragment peaks
    frag_cnt = 0
    for i in range(n_raw):
        if keep[i] == 0 or i == best_prec_i:
            continue
        m = float(mz_all[p0 + i])
        v = float(in_all[p0 + i])
        if ((not pmz_ok) or (m < pmz - 1.6)) and v >= thr:
            frag_cnt += 1

    has_prec = 1 if best_prec_i >= 0 else 0
    max_frags = p_max - has_prec
    n_take_frag = frag_cnt if frag_cnt < max_frags else max_frags

    out_pos = 0
    if has_prec == 1 and out_pos < p_max:
        m_p = float(mz_all[p0 + best_prec_i])
        rel_p = min(best_prec_v / base_v, 5.0)
        peak_mask[s_idx, out_pos] = True
        peak_mz[s_idx, out_pos] = np.float32(m_p)
        peak_nl[s_idx, out_pos] = np.float32(0.0)
        peak_feat[s_idx, out_pos, 0] = np.float32(min(m_p / 1000.0, 2.0))
        peak_feat[s_idx, out_pos, 1] = np.float32(0.0)
        peak_feat[s_idx, out_pos, 2] = np.float32(math.log1p(100.0 * rel_p) / log101)
        peak_feat[s_idx, out_pos, 3] = np.float32(min(rel_p, 2.0))
        peak_feat[s_idx, out_pos, 4] = np.float32(1.0)
        peak_feat[s_idx, out_pos, 5] = np.float32(0.0)
        out_pos += 1

    if n_take_frag > 0:
        fm = np.empty(frag_cnt, dtype=np.float64)
        neg_fv = np.empty(frag_cnt, dtype=np.float64)
        k = 0
        for i in range(n_raw):
            if keep[i] == 0 or i == best_prec_i:
                continue
            m = float(mz_all[p0 + i])
            v = float(in_all[p0 + i])
            if ((not pmz_ok) or (m < pmz - 1.6)) and v >= thr:
                fm[k] = m
                neg_fv[k] = -(v / base_v)
                k += 1

        ord_f = np.argsort(neg_fv)
        for rk in range(n_take_frag):
            idx = ord_f[rk]
            m_f = fm[idx]
            rel_f = -neg_fv[idx]
            nl_f = max(0.0, pmz - m_f) if pmz_ok else 0.0
            peak_mask[s_idx, out_pos] = True
            peak_mz[s_idx, out_pos] = np.float32(m_f)
            peak_nl[s_idx, out_pos] = np.float32(nl_f)
            peak_feat[s_idx, out_pos, 0] = np.float32(min(m_f / 1000.0, 2.0))
            peak_feat[s_idx, out_pos, 1] = np.float32(min(nl_f / 1000.0, 2.0))
            peak_feat[s_idx, out_pos, 2] = np.float32(math.log1p(100.0 * rel_f) / log101)
            peak_feat[s_idx, out_pos, 3] = np.float32(min(rel_f, 2.0))
            peak_feat[s_idx, out_pos, 4] = np.float32(0.0)
            peak_feat[s_idx, out_pos, 5] = np.float32(float(rk) / float(p_max))
            out_pos += 1


@njit(parallel=True, cache=True)
def _extract_denoised_top_peaks_kernel(
    scan_rows: np.ndarray,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    off_all: np.ndarray,
    prec_all: np.ndarray,
    ad_all: np.ndarray,
    pol_tbl: np.ndarray,
    p_max: int = DEFAULT_P_MAX,
    min_rel: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numba parallel SpecDenoise ABC + Top-`p_max` peak extractor per unique scan.

    Returns
    -------
    peak_feat: (N_s, p_max, 6) float32 `[mz/1000, nl/1000, log_int, rel_int, is_prec, rank_norm]`
    peak_mz:   (N_s, p_max) float32 exact m/z
    peak_nl:   (N_s, p_max) float32 exact neutral loss `max(0, pmz - mz)`
    peak_mask: (N_s, p_max) bool
    """
    n_s = len(scan_rows)
    peak_feat = np.zeros((n_s, p_max, PEAK_IN_DIM), dtype=np.float32)
    peak_mz = np.zeros((n_s, p_max), dtype=np.float32)
    peak_nl = np.zeros((n_s, p_max), dtype=np.float32)
    peak_mask = np.zeros((n_s, p_max), dtype=np.bool_)
    log101 = math.log(101.0)

    # Delegate per-scan work to a non-parfor helper so Numba's parfor pass never
    # lowers nested array expressions (`-fv`, `np.zeros`) inside `prange` (avoids
    # LLVM parfor pointer corruption on 64-bit heaps).
    for s_idx in prange(n_s):
        _extract_one_scan_peaks(
            s_idx,
            int(scan_rows[s_idx]),
            mz_all,
            in_all,
            off_all,
            prec_all,
            ad_all,
            pol_tbl,
            p_max,
            min_rel,
            log101,
            peak_feat,
            peak_mz,
            peak_nl,
            peak_mask,
        )

    return peak_feat, peak_mz, peak_nl, peak_mask


def extract_denoised_scan_peaks(
    scan_rows: np.ndarray,
    store: SpectrumStore,
    *,
    p_max: int = DEFAULT_P_MAX,
    min_rel: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract SpecDenoise ABC top-`p_max` peaks for unique `scan_rows` in `store`."""
    rows_i = np.ascontiguousarray(scan_rows, dtype=np.int64)
    _, pol_tbl = build_adduct_carrier_table(store.adducts.names)
    return _extract_denoised_top_peaks_kernel(
        rows_i,
        np.asarray(store.mz, dtype=np.float32),
        np.asarray(store.intensity, dtype=np.float32),
        np.asarray(store.peak_off, dtype=np.int64),
        np.asarray(store.precursor_mz, dtype=np.float64),
        np.asarray(store.adduct_id, dtype=np.int16),
        pol_tbl,
        p_max,
        min_rel,
    )


def compute_pair_carrier_deltas(
    qa: np.ndarray,
    rb: np.ndarray,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(delta_carrier, has_carrier_shift)` float32/bool arrays for `(qa, rb)` scan pairs."""
    car_q, _ = build_adduct_carrier_table(qstore.adducts.names)
    car_r, _ = build_adduct_carrier_table(rstore.adducts.names)
    aq = np.asarray(qstore.adduct_id, dtype=np.int64)[qa]
    ar = np.asarray(rstore.adduct_id, dtype=np.int64)[rb]
    ok_q = (aq >= 0) & (aq < len(car_q))
    ok_r = (ar >= 0) & (ar < len(car_r))
    cq = np.where(ok_q, car_q[np.clip(aq, 0, max(0, len(car_q) - 1))], np.nan) if len(car_q) else np.full_like(aq, np.nan, dtype=np.float64)
    cr = np.where(ok_r, car_r[np.clip(ar, 0, max(0, len(car_r) - 1))], np.nan) if len(car_r) else np.full_like(ar, np.nan, dtype=np.float64)
    both = np.isfinite(cq) & np.isfinite(cr)
    delta = np.where(both, cq - cr, 0.0).astype(np.float32)
    has_shift = (both & (np.abs(delta) > 0.05)).astype(np.bool_)
    return delta, has_shift


@dataclass
class C1PeakFormerConfig:
    d_model: int = 160
    n_heads: int = 4
    n_self_layers: int = 1
    n_cross_layers: int = 2
    d_ff: int = 320
    dropout: float = 0.10
    p_max: int = DEFAULT_P_MAX
    peak_in_dim: int = PEAK_IN_DIM
    pair_bias_dim: int = PAIR_BIAS_DIM
    pair_ctx_dim: int = PAIR_CTX_DIM
    bag_stat_dim: int = PF_BAG_STAT_DIM
    m_max: int = DEFAULT_M_MAX
    n_bag_seeds: int = 2
    suppress_only: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> C1PeakFormerConfig:
        """Load config from a checkpoint dict, defaulting `suppress_only=False` for v1 checkpoints."""
        d = dict(data)
        d.setdefault("suppress_only", False)
        return cls(**d)


class _SDPASelfAttnBlock(nn.Module):
    """Permutation-equivariant Pre-Norm Self-Attention block using fused `F.scaled_dot_product_attention`."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout_p = float(dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # valid_mask: (B, L) bool, caller guarantees >= 1 True per row
        b, seq_len, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_bias = torch.zeros((b, 1, 1, seq_len), dtype=q.dtype, device=x.device)
        attn_bias = attn_bias.masked_fill(~valid_mask[:, None, None, :], -1e4)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        x = x + self.drop(self.o_proj(out))
        x = x + self.ff(self.ln2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class _BiasedCrossAttn(nn.Module):
    """Multi-head cross-attention with continuous pairwise `(Delta_mz, Delta_nl, Delta_carrier)` bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout_p = float(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        # q_in: (B, P_q, d), kv_in: (B, P_r, d), attn_bias: (B, H, P_q, P_r)
        b, pq, _ = q_in.shape
        pr = kv_in.shape[1]
        q = self.q_proj(q_in).view(b, pq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(kv_in).view(b, pr, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, pr, self.n_heads, self.d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, pq, self.d_model)
        return self.o_proj(out)


class _BiCrossAttnLayer(nn.Module):
    """Symmetric Bi-Directional Peak-Set Cross-Attention + FFN layer (shared Q<->R weights)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.xattn = _BiasedCrossAttn(d_model, n_heads, dropout)
        self.drop = nn.Dropout(dropout)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        hq: torch.Tensor,
        hr: torch.Tensor,
        q_mask: torch.Tensor,
        r_mask: torch.Tensor,
        bias_qr: torch.Tensor,
        bias_rq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Simultaneous symmetric bi-directional cross-attention
        q_norm = self.ln_q(hq)
        r_norm = self.ln_q(hr)
        q_kv = self.ln_kv(hq)
        r_kv = self.ln_kv(hr)

        dq = self.drop(self.xattn(q_norm, r_kv, bias_qr))
        dr = self.drop(self.xattn(r_norm, q_kv, bias_rq))

        hq = hq + dq
        hr = hr + dr
        hq = hq + self.ff(self.ln_ff(hq))
        hr = hr + self.ff(self.ln_ff(hr))

        hq = hq * q_mask.unsqueeze(-1).to(hq.dtype)
        hr = hr * r_mask.unsqueeze(-1).to(hr.dtype)
        return hq, hr


def _compute_pairwise_mass_features(
    q_mz: torch.Tensor,
    q_nl: torch.Tensor,
    r_mz: torch.Tensor,
    r_nl: torch.Tensor,
    delta_carrier: torch.Tensor,
    has_carrier: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 14-dim pairwise `(Delta_mz, Delta_nl, Delta_carrier)` features for `Q->R` and `R->Q`.

    Differences are computed in float32 for exact mDa/ppm resolution under `torch.no_grad()` (inputs are
    non-differentiable mass/adduct constants, avoiding autograd retention of intermediate `(B, P, P)` tensors),
    then cast to `out_dtype` (BF16/FP16 on GPU) to halve memory bandwidth in the pairwise bias MLP.
    """
    with torch.no_grad():
        qm = q_mz.float().unsqueeze(2)  # (B, P_q, 1)
        rm = r_mz.float().unsqueeze(1)  # (B, 1, P_r)
        qnl = q_nl.float().unsqueeze(2)
        rnl = r_nl.float().unsqueeze(1)

        diff_mz = qm - rm
        abs_mz = diff_mz.abs()
        denom = torch.maximum(qm, rm).clamp_min(100.0)
        ppm_mz = abs_mz / denom * 1e6
        drift_mz = (diff_mz / 0.030).clamp(-1.0, 1.0) * (abs_mz < 0.035).float()

        diff_nl = qnl - rnl
        abs_nl = diff_nl.abs()
        ppm_nl = abs_nl / denom * 1e6
        drift_nl = (diff_nl / 0.030).clamp(-1.0, 1.0) * (abs_nl < 0.035).float()

        dc = delta_carrier.float().view(-1, 1, 1)
        hc = has_carrier.float().view(-1, 1, 1)
        abs_car = (diff_mz - dc).abs()

        dt = out_dtype if out_dtype is not None else torch.float32
        f_mz_4 = torch.exp(-(abs_mz * (1.0 / 0.004)).pow(2)).to(dt)
        f_mz_12 = torch.exp(-(abs_mz * (1.0 / 0.012)).pow(2)).to(dt)
        f_mz_30 = torch.exp(-(abs_mz * (1.0 / 0.030)).pow(2)).to(dt)
        f_mz_ppm = torch.exp(-(ppm_mz * (1.0 / 15.0)).pow(2)).to(dt)
        f_mz_log = (torch.log1p(abs_mz * 50.0) * 0.1).to(dt)
        d_mz = drift_mz.to(dt)

        f_nl_4 = torch.exp(-(abs_nl * (1.0 / 0.004)).pow(2)).to(dt)
        f_nl_12 = torch.exp(-(abs_nl * (1.0 / 0.012)).pow(2)).to(dt)
        f_nl_30 = torch.exp(-(abs_nl * (1.0 / 0.030)).pow(2)).to(dt)
        f_nl_ppm = torch.exp(-(ppm_nl * (1.0 / 15.0)).pow(2)).to(dt)
        f_nl_log = (torch.log1p(abs_nl * 50.0) * 0.1).to(dt)
        d_nl = drift_nl.to(dt)

        f_car_15 = (torch.exp(-(abs_car * (1.0 / 0.015)).pow(2)) * hc).to(dt)
        f_car_35 = (torch.exp(-(abs_car * (1.0 / 0.035)).pow(2)) * hc).to(dt)

        feat_qr = torch.stack(
            [
                f_mz_4, f_mz_12, f_mz_30, f_mz_ppm, d_mz, f_mz_log,
                f_nl_4, f_nl_12, f_nl_30, f_nl_ppm, d_nl, f_nl_log,
                f_car_15, f_car_35,
            ],
            dim=-1,
        )
        # Exact R->Q symmetry: flip signed drifts and transpose (P_q, P_r) -> (P_r, P_q)
        feat_rq = torch.stack(
            [
                f_mz_4, f_mz_12, f_mz_30, f_mz_ppm, -d_mz, f_mz_log,
                f_nl_4, f_nl_12, f_nl_30, f_nl_ppm, -d_nl, f_nl_log,
                f_car_15, f_car_35,
            ],
            dim=-1,
        ).transpose(1, 2).contiguous()
    return feat_qr, feat_rq


class C1PeakFormer(nn.Module):
    """Peak-Set Bi-Directional Cross-Attention + Within-Bag Competitive Set-Attention C1 Matcher."""

    def __init__(self, cfg: C1PeakFormerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or C1PeakFormerConfig()
        d = self.cfg.d_model

        # Stage 0: Intra-scan peak encoder (runs once per unique scan!)
        self.peak_proj = nn.Sequential(
            nn.Linear(self.cfg.peak_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.self_blocks = nn.ModuleList(
            [
                _SDPASelfAttnBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_self_layers)
            ]
        )

        # Stage 1: Pairwise (Delta_mz, Delta_nl, Delta_carrier) bias + Bi-Directional Cross-Attention
        self.bias_mlp = nn.Sequential(
            nn.Linear(self.cfg.pair_bias_dim, 32),
            nn.GELU(),
            nn.Linear(32, self.cfg.n_heads),
        )
        self.cross_layers = nn.ModuleList(
            [
                _BiCrossAttnLayer(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_cross_layers)
            ]
        )
        self.peak_pma = _PMA(d, self.cfg.n_heads, n_seeds=1, dropout=self.cfg.dropout)
        self.ctx_proj = nn.Sequential(
            nn.Linear(self.cfg.pair_ctx_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.pair_fuse = nn.Sequential(
            nn.Linear(4 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        self.pair_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Stage 2: Candidate-bag PMA pooler -> (cand_emb, marg_logit, max_pair_logit)
        self.bag_pma = _PMA(d, self.cfg.n_heads, n_seeds=self.cfg.n_bag_seeds, dropout=self.cfg.dropout)
        bag_in_dim = self.cfg.n_bag_seeds * d + self.cfg.bag_stat_dim
        self.bag_proj = nn.Sequential(
            nn.LayerNorm(bag_in_dim),
            nn.Linear(bag_in_dim, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        self.marg_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 1),
        )
        self.pair_logit_scale = nn.Parameter(torch.tensor(0.5))

        # Stage 3: Within-Bag Competitive Set Self-Attention Head (permutation-equivariant)
        self.comp_in_proj = nn.Linear(4, d)
        self.comp_block = _SDPASelfAttnBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
        self.comp_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        # Learned absent-option ("no match in bag") logit for (M+1)-way listwise CE
        self.null_logit = nn.Parameter(torch.tensor(0.0))

        # V4-clean selection Platt/temperature calibration buffers
        self.register_buffer("cal_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.tensor(0.0, dtype=torch.float32))

    def calibrated_logit(self, logit: torch.Tensor) -> torch.Tensor:
        cal = (logit.float() + self.cal_bias) / self.cal_temp.clamp_min(0.05)
        return torch.where(logit <= ZERO_MATCH_FLOOR + 1e-3, torch.full_like(cal, ZERO_MATCH_FLOOR), cal)

    def calibrated_prob(self, logit: torch.Tensor) -> torch.Tensor:
        cal = self.calibrated_logit(logit)
        prob = torch.sigmoid(cal.clamp(-30.0, 30.0))
        return torch.where(logit <= ZERO_MATCH_FLOOR + 1e-3, torch.zeros_like(prob), prob)

    def encode_scans(self, peak_feat: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
        """Encode unique scans `(N_s, P, 6)` -> `(N_s, P, d)` with permutation-equivariant self-attention."""
        h = self.peak_proj(peak_feat) * peak_mask.unsqueeze(-1).to(peak_feat.dtype)
        has_any = peak_mask.any(dim=-1, keepdim=True)
        safe_mask = peak_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_any[:, 0])
        for blk in self.self_blocks:
            h = blk(h, safe_mask)
        return h * peak_mask.unsqueeze(-1).to(h.dtype)

    def encode_scan_pairs(
        self,
        q_emb: torch.Tensor,
        q_mz: torch.Tensor,
        q_nl: torch.Tensor,
        q_mask: torch.Tensor,
        r_emb: torch.Tensor,
        r_mz: torch.Tensor,
        r_nl: torch.Tensor,
        r_mask: torch.Tensor,
        delta_carrier: torch.Tensor,
        has_carrier: torch.Tensor,
        pair_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bi-directional cross-attention over `(Q_peaks, R_peaks)` fused with `pair_ctx` -> `(pair_emb, pair_logit)`."""
        dtype = q_emb.dtype
        feat_qr, feat_rq = _compute_pairwise_mass_features(
            q_mz, q_nl, r_mz, r_nl, delta_carrier, has_carrier, out_dtype=dtype
        )
        bias_qr = self.bias_mlp(feat_qr).permute(0, 3, 1, 2).contiguous()  # (B, H, P_q, P_r)
        bias_rq = self.bias_mlp(feat_rq).permute(0, 3, 1, 2).contiguous()  # (B, H, P_r, P_q)

        # Safe key masking (ensure >= 1 unmasked key per row to avoid NaN softmax for empty scans)
        r_has = r_mask.any(dim=-1, keepdim=True)
        r_safe = r_mask.clone()
        r_safe[:, 0] = r_safe[:, 0] | (~r_has[:, 0])
        q_has = q_mask.any(dim=-1, keepdim=True)
        q_safe = q_mask.clone()
        q_safe[:, 0] = q_safe[:, 0] | (~q_has[:, 0])

        mask_val = -1e4
        bias_qr = bias_qr.masked_fill(~r_safe[:, None, None, :], mask_val)
        bias_rq = bias_rq.masked_fill(~q_safe[:, None, None, :], mask_val)

        hq = q_emb
        hr = r_emb
        for layer in self.cross_layers:
            hq, hr = layer(hq, hr, q_mask, r_mask, bias_qr, bias_rq)

        uq, _ = self.peak_pma(hq, q_mask)
        ur, _ = self.peak_pma(hr, r_mask)
        uq = uq[:, 0]
        ur = ur[:, 0]

        u_sym = 0.5 * (uq + ur)
        u_diff = (uq - ur).abs()
        u_prod = uq * ur
        u_ctx = self.ctx_proj(pair_ctx.to(dtype))

        pair_emb = self.pair_fuse(torch.cat([u_sym, u_diff, u_prod, u_ctx], dim=-1))
        pair_logit = self.pair_head(pair_emb).squeeze(-1)
        return pair_emb, pair_logit

    def pool_candidate_bags(
        self,
        pair_emb: torch.Tensor,
        pair_logit: torch.Tensor,
        pair_mask: torch.Tensor,
        has_any_peak_match: torch.Tensor | None = None,
        compat_pol_match_frac: torch.Tensor | None = None,
        compat_add_match_frac: torch.Tensor | None = None,
        compat_ce_match_frac: torch.Tensor | None = None,
        same_pol_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `(B_c, M, d)` scan-pair embeddings into `(cand_emb, marg_logit, max_pair_logit)`."""
        b = pair_emb.shape[0]
        pooled, weights = self.bag_pma(pair_emb, pair_mask)

        if same_pol_mask is not None:
            cm = pair_mask & same_pol_mask
            compat_mask = torch.where(cm.any(dim=-1, keepdim=True), cm, pair_mask)
        else:
            compat_mask = pair_mask
        compat_f = compat_mask.to(pair_logit.dtype)
        compat_cnt = compat_f.sum(dim=-1).clamp_min(1.0)

        w_avg = weights.float().mean(dim=1) * pair_mask.float()
        w_denom = w_avg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn_logit = ((w_avg / w_denom) * pair_logit.float()).sum(dim=-1).to(pair_logit.dtype)

        compat_mean_logit = (pair_logit * compat_f).sum(dim=-1) / compat_cnt
        compat_consist = (
            (torch.sigmoid(pair_logit.float().clamp(-20.0, 20.0)) * compat_mask.float()).sum(dim=-1)
            / compat_cnt.float()
        ).to(pair_logit.dtype)

        pol_mf = compat_pol_match_frac.to(pair_logit.dtype) if compat_pol_match_frac is not None else compat_consist
        add_mf = compat_add_match_frac.to(pair_logit.dtype) if compat_add_match_frac is not None else pol_mf
        ce_mf = compat_ce_match_frac.to(pair_logit.dtype) if compat_ce_match_frac is not None else pol_mf

        neg_fill = torch.full_like(pair_logit, ZERO_MATCH_FLOOR)
        max_logit = torch.where(pair_mask, pair_logit, neg_fill).max(dim=-1).values

        flat = pooled.reshape(b, -1)
        stats = torch.stack(
            [
                attn_logit,
                max_logit - attn_logit,
                compat_mean_logit,
                max_logit - compat_mean_logit,
                compat_consist,
                pol_mf,
                add_mf,
                ce_mf,
            ],
            dim=-1,
        )
        cand_emb = self.bag_proj(torch.cat([flat, stats], dim=-1))
        marg_logit = self.marg_head(cand_emb).squeeze(-1) + self.pair_logit_scale * attn_logit

        valid_bag = pair_mask.any(dim=-1)
        if has_any_peak_match is not None:
            valid_bag = valid_bag & has_any_peak_match
        floor = torch.full_like(marg_logit, ZERO_MATCH_FLOOR)
        marg_logit = torch.where(valid_bag, marg_logit, floor)
        max_logit = torch.where(valid_bag, max_logit, floor)
        cand_emb = cand_emb * valid_bag.unsqueeze(-1).to(cand_emb.dtype)
        return cand_emb, marg_logit, max_logit

    def compete_query_bags(
        self,
        cand_emb: torch.Tensor,
        marg_logit: torch.Tensor,
        max_pair_logit: torch.Tensor,
        cand_mask: torch.Tensor,
        has_any_peak_match: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Within-bag permutation-equivariant competitive set self-attention over `(B_q, C, d)` candidates.

        Returns `comp_logit (B_q, C)`, hard-floored to `ZERO_MATCH_FLOOR` on inactive/zero-match candidates.
        """
        bq, c_max, _ = cand_emb.shape
        active = cand_mask if has_any_peak_match is None else (cand_mask & has_any_peak_match)
        dtype = cand_emb.dtype

        n_active = active.sum(dim=-1, keepdim=True)  # (B_q, 1)
        is_sole = (n_active <= 1).to(dtype).expand(bq, c_max)

        # Exact O(C) leave-one-out max marginal logit (permutation-equivariant)
        neg_inf = torch.full_like(marg_logit, -1e4)
        act_marg = torch.where(active, marg_logit, neg_inf)
        if c_max >= 2:
            top2_val, top2_idx = torch.topk(act_marg, k=2, dim=-1)
            max1 = top2_val[:, 0:1]
            max2 = top2_val[:, 1:2]
            is_top1 = torch.arange(c_max, device=cand_emb.device).unsqueeze(0) == top2_idx[:, 0:1]
            other_max = torch.where(is_top1, max2, max1)
        else:
            other_max = torch.zeros_like(marg_logit)

        margin = torch.where(n_active > 1, marg_logit - other_max, torch.zeros_like(marg_logit))
        rel_feats = torch.stack(
            [
                marg_logit.clamp(-15.0, 15.0) * 0.2,
                margin.clamp(-15.0, 15.0) * 0.2,
                max_pair_logit.clamp(-15.0, 15.0) * 0.2,
                is_sole,
            ],
            dim=-1,
        ).to(dtype)

        h = (cand_emb + self.comp_in_proj(rel_feats)) * active.unsqueeze(-1).to(dtype)

        # Safe mask for empty query bags (all inactive)
        has_any = active.any(dim=-1, keepdim=True)
        safe_active = active.clone()
        safe_active[:, 0] = safe_active[:, 0] | (~has_any[:, 0])

        h = self.comp_block(h, safe_active)
        delta_comp = self.comp_head(h).squeeze(-1)
        if self.cfg.suppress_only:
            # Pure competitive suppression: rivals can ONLY suppress weaker isomers and can NEVER
            # inflate any candidate above its own spectral match evidence `marg_logit` (exact equality when M=1).
            has_other = (n_active > 1).to(marg_logit.dtype)
            suppression = F.softplus(delta_comp.float()).to(marg_logit.dtype)
            comp_logit = marg_logit - has_other * suppression
        else:
            comp_logit = marg_logit + delta_comp

        floor = torch.full_like(comp_logit, ZERO_MATCH_FLOOR)
        return torch.where(active, comp_logit, floor)


@torch.no_grad()
def score_candidate_pairs_peakformer(
    pairs: pl.DataFrame,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
    model: C1PeakFormer,
    device: torch.device,
    *,
    m_max: int = DEFAULT_M_MAX,
    scan_batch_size: int = 2048,
    pair_batch_size: int = 1024,
    bag_batch_size: int = 2048,
    query_batch_size: int = 512,
    use_fp16: bool = True,
) -> pl.DataFrame:
    """Score V4-clean candidate-anchored `(bag_id, row, key, query_row, lib_row)` pairs with `C1PeakFormer`.

    Pipeline (all deduplicated for < 5s Kaggle 400q and <= 2.0 GiB VRAM):
      1. Deduplicate unique query & ref scans -> SpecDenoise ABC top-48 -> `encode_scans` ONCE per scan.
      2. Deduplicate unique `(query_row, lib_row)` pairs -> Numba `pair_ctx` + `encode_scan_pairs` in FP16.
      3. Pool top-`m_max` pairs per `(bag_id, row, key)` -> `(cand_emb, marg_logit, max_pair_logit)`.
      4. Group candidates by `bag_id` -> `compete_query_bags` -> calibrated `c1_logit` & `c1_prob`!
    """
    schema = {
        "bag_id": pl.Int64,
        "row": pl.Int64,
        "key": pl.String,
        "c1_logit": pl.Float32,
        "c1_prob": pl.Float32,
        "c1_marg_logit": pl.Float32,
        "c1_max_pair_logit": pl.Float32,
        "c1_max_n_matched": pl.Int32,
        "c1_match_frac": pl.Float32,
        "c1_compat_pol_match_frac": pl.Float32,
        "c1_compat_add_match_frac": pl.Float32,
        "c1_compat_ce_match_frac": pl.Float32,
        "c1_n_pairs": pl.UInt32,
    }
    if pairs.is_empty():
        return pl.DataFrame(schema=schema)

    model.eval()
    amp = bool(use_fp16 and device.type == "cuda")
    p_max = model.cfg.p_max
    d = model.cfg.d_model

    # 1. Deduplicate scan pairs & compute cheap Numba pair_ctx / pre-rank features BEFORE any GPU work
    uniq = pairs.select("query_row", "lib_row").unique().sort("query_row", "lib_row").with_row_index("_pid")
    qa = uniq["query_row"].to_numpy().astype(np.int64)
    rb = uniq["lib_row"].to_numpy().astype(np.int64)

    _, _, pair_ctx, n_matched = extract_scan_pair_features(qa, rb, qstore, rstore, t_max=1)
    pre_rank = pre_rank_score(pair_ctx)
    all_same_add = (pair_ctx[:, 21] > 0.5).astype(np.bool_)
    all_same_pol = (pair_ctx[:, 22] > 0.5).astype(np.bool_)
    all_ce_compat = (all_same_pol & ((pair_ctx[:, 20] < 0.5) | (pair_ctx[:, 19] <= 0.40))).astype(np.bool_)

    # 2. Group scan pairs into (bag_id, row, key) candidate bags & keep ONLY top-m_max pairs BEFORE GPU encoding.
    # Because `pre_rank` depends solely on `pair_ctx` and candidates with `c1_max_n_matched == 0` are hard-floored
    # to ZERO_MATCH_FLOOR / 0.0 in `pool_candidate_bags` and `compete_query_bags`, encoding only the surviving
    # active pairs & scans is 0.0 ULP identical while cutting GPU work 3x-20x on multi-scan panels.
    uniq_meta = uniq.with_columns(
        pl.Series("_pre", pre_rank),
        pl.Series("_nm", n_matched),
        pl.Series("_same_pol", all_same_pol),
        pl.Series("_same_add", all_same_add),
        pl.Series("_ce_compat", all_ce_compat),
    )
    joined = (
        pairs.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("row").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            "query_row",
            "lib_row",
        )
        .join(uniq_meta, on=["query_row", "lib_row"], how="left", validate="m:1")
    )
    grouped = (
        joined.sort(["bag_id", "row", "key", "_pre", "_pid"], descending=[False, False, False, True, False])
        .group_by("bag_id", "row", "key", maintain_order=True)
        .agg(
            pl.col("_pid").head(m_max).alias("_pids"),
            pl.col("_nm").max().alias("c1_max_n_matched"),
            (pl.col("_nm") >= 2).mean().cast(pl.Float32).alias("c1_match_frac"),
            ((pl.col("_nm") >= 2) & pl.col("_same_pol")).sum().alias("_pol_hit"),
            pl.col("_same_pol").sum().alias("_pol_tot"),
            ((pl.col("_nm") >= 2) & pl.col("_same_add")).sum().alias("_add_hit"),
            pl.col("_same_add").sum().alias("_add_tot"),
            ((pl.col("_nm") >= 2) & pl.col("_ce_compat")).sum().alias("_ce_hit"),
            pl.col("_ce_compat").sum().alias("_ce_tot"),
            pl.len().cast(pl.UInt32).alias("c1_n_pairs"),
        )
        .with_columns(
            pl.when(pl.col("_pol_tot") > 0)
            .then(pl.col("_pol_hit") / pl.col("_pol_tot"))
            .otherwise(pl.col("c1_match_frac"))
            .cast(pl.Float32)
            .alias("c1_compat_pol_match_frac"),
        )
        .with_columns(
            pl.when(pl.col("_add_tot") > 0)
            .then(pl.col("_add_hit") / pl.col("_add_tot"))
            .otherwise(pl.col("c1_compat_pol_match_frac"))
            .cast(pl.Float32)
            .alias("c1_compat_add_match_frac"),
            pl.when(pl.col("_ce_tot") > 0)
            .then(pl.col("_ce_hit") / pl.col("_ce_tot"))
            .otherwise(pl.col("c1_compat_pol_match_frac"))
            .cast(pl.Float32)
            .alias("c1_compat_ce_match_frac"),
        )
    )

    n_cands = grouped.height
    pids_list = grouped["_pids"].to_list()
    max_nm = grouped["c1_max_n_matched"].to_numpy()
    compat_pol_mf = grouped["c1_compat_pol_match_frac"].to_numpy().astype(np.float32)
    compat_add_mf = grouped["c1_compat_add_match_frac"].to_numpy().astype(np.float32)
    compat_ce_mf = grouped["c1_compat_ce_match_frac"].to_numpy().astype(np.float32)

    cand_embs = np.zeros((n_cands, d), dtype=np.float32)
    marg_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    max_pair_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    comp_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    comp_probs = np.zeros(n_cands, dtype=np.float32)

    active_cand_idx = np.flatnonzero(max_nm > 0)
    if len(active_cand_idx) > 0:
        active_pids = np.unique(
            np.concatenate([np.asarray(pids_list[i], dtype=np.int64) for i in active_cand_idx])
        )
        qa_act = qa[active_pids]
        rb_act = rb[active_pids]
        pair_ctx_act = pair_ctx[active_pids]
        delta_car_act, has_car_act = compute_pair_carrier_deltas(qa_act, rb_act, qstore, rstore)

        # Encode ONLY the unique query & ref scans referenced by surviving top-m_max active pairs
        emb_np_dtype = np.float16 if amp else np.float32
        same_store = qstore is rstore
        if same_store:
            u_scans = np.unique(np.concatenate([qa_act, rb_act]))
            s_feat, s_mz, s_nl, s_mask = extract_denoised_scan_peaks(u_scans, qstore, p_max=p_max)
            s_emb = np.empty((len(u_scans), p_max, d), dtype=emb_np_dtype)
            for i0 in range(0, len(u_scans), scan_batch_size):
                i1 = min(i0 + scan_batch_size, len(u_scans))
                ft = torch.from_numpy(s_feat[i0:i1]).to(device, non_blocking=True)
                mt = torch.from_numpy(s_mask[i0:i1]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    et = model.encode_scans(ft, mt)
                s_emb[i0:i1] = (et.half() if amp else et.float()).cpu().numpy()
            q_emb_tbl, q_mz_tbl, q_nl_tbl, q_mask_tbl = s_emb, s_mz, s_nl, s_mask
            r_emb_tbl, r_mz_tbl, r_nl_tbl, r_mask_tbl = s_emb, s_mz, s_nl, s_mask
            qa_loc = np.searchsorted(u_scans, qa_act)
            rb_loc = np.searchsorted(u_scans, rb_act)
        else:
            uq_scans = np.unique(qa_act)
            ur_scans = np.unique(rb_act)
            q_feat, q_mz_tbl, q_nl_tbl, q_mask_tbl = extract_denoised_scan_peaks(uq_scans, qstore, p_max=p_max)
            r_feat, r_mz_tbl, r_nl_tbl, r_mask_tbl = extract_denoised_scan_peaks(ur_scans, rstore, p_max=p_max)
            q_emb_tbl = np.empty((len(uq_scans), p_max, d), dtype=emb_np_dtype)
            r_emb_tbl = np.empty((len(ur_scans), p_max, d), dtype=emb_np_dtype)
            for i0 in range(0, len(uq_scans), scan_batch_size):
                i1 = min(i0 + scan_batch_size, len(uq_scans))
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    et = model.encode_scans(
                        torch.from_numpy(q_feat[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(q_mask_tbl[i0:i1]).to(device, non_blocking=True),
                    )
                q_emb_tbl[i0:i1] = (et.half() if amp else et.float()).cpu().numpy()
            for i0 in range(0, len(ur_scans), scan_batch_size):
                i1 = min(i0 + scan_batch_size, len(ur_scans))
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    et = model.encode_scans(
                        torch.from_numpy(r_feat[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(r_mask_tbl[i0:i1]).to(device, non_blocking=True),
                    )
                r_emb_tbl[i0:i1] = (et.half() if amp else et.float()).cpu().numpy()
            qa_loc = np.searchsorted(uq_scans, qa_act)
            rb_loc = np.searchsorted(ur_scans, rb_act)

        # 3. Encode surviving unique scan pairs via bi-directional peak-set cross-attention
        n_act_pairs = len(qa_act)
        act_emb = np.empty((n_act_pairs, d), dtype=np.float32)
        act_logit = np.empty(n_act_pairs, dtype=np.float32)
        for i0 in range(0, n_act_pairs, pair_batch_size):
            i1 = min(i0 + pair_batch_size, n_act_pairs)
            ql = qa_loc[i0:i1]
            rl = rb_loc[i0:i1]
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                emb_t, log_t = model.encode_scan_pairs(
                    torch.from_numpy(q_emb_tbl[ql]).to(device, dtype=torch.float16 if amp else torch.float32, non_blocking=True),
                    torch.from_numpy(q_mz_tbl[ql]).to(device, non_blocking=True),
                    torch.from_numpy(q_nl_tbl[ql]).to(device, non_blocking=True),
                    torch.from_numpy(q_mask_tbl[ql]).to(device, non_blocking=True),
                    torch.from_numpy(r_emb_tbl[rl]).to(device, dtype=torch.float16 if amp else torch.float32, non_blocking=True),
                    torch.from_numpy(r_mz_tbl[rl]).to(device, non_blocking=True),
                    torch.from_numpy(r_nl_tbl[rl]).to(device, non_blocking=True),
                    torch.from_numpy(r_mask_tbl[rl]).to(device, non_blocking=True),
                    torch.from_numpy(delta_car_act[i0:i1]).to(device, non_blocking=True),
                    torch.from_numpy(has_car_act[i0:i1]).to(device, non_blocking=True),
                    torch.from_numpy(pair_ctx_act[i0:i1]).to(device, non_blocking=True),
                )
            act_emb[i0:i1] = emb_t.float().cpu().numpy()
            act_logit[i0:i1] = log_t.float().cpu().numpy()

        # Pool ONLY active candidates (inactive candidates stay at exact 0.0 / ZERO_MATCH_FLOOR)
        n_act_cands = len(active_cand_idx)
        for a0 in range(0, n_act_cands, bag_batch_size):
            a1 = min(a0 + bag_batch_size, n_act_cands)
            c_idx = active_cand_idx[a0:a1]
            bs = len(c_idx)
            m_cur = max(len(pids_list[ci]) for ci in c_idx)
            emb_b = np.zeros((bs, m_cur, d), dtype=np.float32)
            log_b = np.full((bs, m_cur), ZERO_MATCH_FLOOR, dtype=np.float32)
            msk_b = np.zeros((bs, m_cur), dtype=np.bool_)
            sp_b = np.zeros((bs, m_cur), dtype=np.bool_)
            for i, ci in enumerate(c_idx):
                pids = pids_list[ci]
                k = len(pids)
                idx = np.asarray(pids, dtype=np.int64)
                loc = np.searchsorted(active_pids, idx)
                emb_b[i, :k] = act_emb[loc]
                log_b[i, :k] = act_logit[loc]
                msk_b[i, :k] = True
                sp_b[i, :k] = all_same_pol[idx]
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                ce_t, ml_t, mpl_t = model.pool_candidate_bags(
                    torch.from_numpy(emb_b).to(device, non_blocking=True),
                    torch.from_numpy(log_b).to(device, non_blocking=True),
                    torch.from_numpy(msk_b).to(device, non_blocking=True),
                    has_any_peak_match=torch.ones(bs, dtype=torch.bool, device=device),
                    compat_pol_match_frac=torch.from_numpy(compat_pol_mf[c_idx]).to(device, non_blocking=True),
                    compat_add_match_frac=torch.from_numpy(compat_add_mf[c_idx]).to(device, non_blocking=True),
                    compat_ce_match_frac=torch.from_numpy(compat_ce_mf[c_idx]).to(device, non_blocking=True),
                    same_pol_mask=torch.from_numpy(sp_b).to(device, non_blocking=True),
                )
            cand_embs[c_idx] = ce_t.float().cpu().numpy()
            marg_logits[c_idx] = ml_t.float().cpu().numpy()
            max_pair_logits[c_idx] = mpl_t.float().cpu().numpy()

        # 4. Within-bag competitive set self-attention ONLY on bags that have >= 1 active candidate
        bag_ids = grouped["bag_id"].to_numpy()
        change = np.ones(n_cands, dtype=bool)
        change[1:] = bag_ids[1:] != bag_ids[:-1]
        q_starts = np.flatnonzero(change)
        q_ends = np.append(q_starts[1:], n_cands)
        has_pk_all = (max_nm > 0).astype(np.bool_)
        active_q = [qi for qi in range(len(q_starts)) if bool(has_pk_all[q_starts[qi] : q_ends[qi]].any())]

        for aq0 in range(0, len(active_q), query_batch_size):
            aq_slice = active_q[aq0 : aq0 + query_batch_size]
            bs = len(aq_slice)
            c_max = max(int(q_ends[qi] - q_starts[qi]) for qi in aq_slice)
            ce_q = np.zeros((bs, c_max, d), dtype=np.float32)
            ml_q = np.full((bs, c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
            mpl_q = np.full((bs, c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
            cm_q = np.zeros((bs, c_max), dtype=np.bool_)
            hp_q = np.zeros((bs, c_max), dtype=np.bool_)
            for i, qi in enumerate(aq_slice):
                s = int(q_starts[qi])
                e = int(q_ends[qi])
                k = e - s
                ce_q[i, :k] = cand_embs[s:e]
                ml_q[i, :k] = marg_logits[s:e]
                mpl_q[i, :k] = max_pair_logits[s:e]
                cm_q[i, :k] = True
                hp_q[i, :k] = has_pk_all[s:e]
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                cl_t = model.compete_query_bags(
                    torch.from_numpy(ce_q).to(device, non_blocking=True),
                    torch.from_numpy(ml_q).to(device, non_blocking=True),
                    torch.from_numpy(mpl_q).to(device, non_blocking=True),
                    torch.from_numpy(cm_q).to(device, non_blocking=True),
                    has_any_peak_match=torch.from_numpy(hp_q).to(device, non_blocking=True),
                )
                cp_t = model.calibrated_prob(cl_t)
            cl_np = cl_t.float().cpu().numpy()
            cp_np = cp_t.float().cpu().numpy()
            for i, qi in enumerate(aq_slice):
                s = int(q_starts[qi])
                e = int(q_ends[qi])
                k = e - s
                comp_logits[s:e] = cl_np[i, :k]
                comp_probs[s:e] = cp_np[i, :k]

    return (
        grouped.select(
            "bag_id",
            "row",
            "key",
            "c1_max_n_matched",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_compat_ce_match_frac",
            "c1_n_pairs",
        )
        .with_columns(
            pl.Series("c1_logit", comp_logits),
            pl.Series("c1_prob", comp_probs),
            pl.Series("c1_marg_logit", marg_logits),
            pl.Series("c1_max_pair_logit", max_pair_logits),
        )
        .select(
            "bag_id",
            "row",
            "key",
            "c1_logit",
            "c1_prob",
            "c1_marg_logit",
            "c1_max_pair_logit",
            "c1_max_n_matched",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_compat_ce_match_frac",
            "c1_n_pairs",
        )
    )
