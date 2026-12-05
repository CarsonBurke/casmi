"""SpecEmbed-ANN v1: Tanimoto-Supervised Multi-Scan / Single-Scan Spectral Analog Encoder.

Replaces `FlashEntropySearch` (`_clean` 82.7% peak loss, fixed 0.02 Da tolerance, 0% cross-polarity)
with a lightweight (~4M param), `torch.compile`-friendly 4L Transformer + 2-slot PMA encoder reading
`SpecDenoise ABC` peaks (`m/z`, `neutral_loss = pmz - mz`, `log_int`, `rel_int`, `is_precursor`,
`adduct_emb`, `polarity_emb`, `neutral_mass`) and producing L2-normalized `256-d` embeddings `z`
whose cosine similarity directly approximates Morgan2-2048 Tanimoto similarity.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.chem import parse_adduct
from casmi.spectra import SpectrumStore
from casmi.specuni.denoise import DenoiseConfig, denoise_scan

DENOISE_ABC = DenoiseConfig.from_mode("ABC")
MAX_ADDUCT_ID = 63


@dataclass(frozen=True)
class SpecEmbedConfig:
    """Architecture configuration for SpecEmbed-ANN v1 (~4.0M parameters)."""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ffn_mult: int = 4
    n_pma_slots: int = 2
    max_peaks: int = 96
    n_adducts: int = 64
    n_polarities: int = 3
    n_freq: int = 32
    dropout: float = 0.05
    init_temp: float = 0.07

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SpecEmbedV2Config:
    """Architecture configuration for SpecEmbed-ANN v2 (Mass-Invariant Dual-Channel Encoder, ~6.9M params)."""

    d_model: int = 256
    n_layers: int = 3
    n_heads: int = 8
    ffn_mult: int = 4
    n_pma_slots: int = 2
    max_peaks: int = 96
    n_adducts: int = 64
    n_polarities: int = 3
    n_freq: int = 32
    dropout: float = 0.05
    init_temp: float = 0.07
    prec_mask_da: float = 1.5

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SpecEmbedV3Config:
    """Architecture configuration for SpecEmbed-ANN v3 (CE-Aware Mass-Invariant Dual-Channel Encoder, ~9.5M params)."""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ffn_mult: int = 4
    n_pma_slots: int = 4
    max_peaks: int = 96
    n_adducts: int = 64
    n_polarities: int = 3
    n_freq: int = 32
    n_ce_freq: int = 8
    dropout: float = 0.05
    init_temp: float = 0.07
    prec_mask_da: float = 1.5

    def to_dict(self) -> dict:
        return asdict(self)


def extract_mean_ce_ev(ce_arr: np.ndarray | None) -> np.ndarray:
    """Extract per-scan mean positive finite collision energy (eV) from `(N, K)` or `(N,)` `SpectrumStore.ce`.

    Missing / non-finite / `<= 0.0` entries map identically to `0.0` (bit-exact `CE=0.0 == CE=NaN` sentinel).
    """
    if ce_arr is None:
        return np.zeros(0, dtype=np.float32)
    a = np.asarray(ce_arr, dtype=np.float32)
    if a.ndim == 1:
        known = np.isfinite(a) & (a > 0.0)
        return np.where(known, np.clip(a, 0.0, 200.0), 0.0).astype(np.float32, copy=False)
    known = np.isfinite(a) & (a > 0.0)
    ce_sum = np.where(known, a, 0.0).sum(axis=-1)
    ce_cnt = known.sum(axis=-1)
    mean_ce = np.where(ce_cnt > 0, ce_sum / np.maximum(ce_cnt, 1), 0.0)
    return np.clip(mean_ce, 0.0, 200.0).astype(np.float32, copy=False)


def adduct_neutral_offset_lut(adduct_names: list[str] | tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Build `(offset_lut, polarity_lut)` indexed by `adduct_id` (`0..len-1`).

    `offset_lut[aid]` is `neutral_mass(0)` so `neutral_mass = pmz + offset_lut[aid]`.
    `polarity_lut[aid]` is `1` for positive, `2` for negative, `0` for unknown.
    """
    n = max(len(adduct_names), 1)
    offsets = np.zeros(n, dtype=np.float32)
    pols = np.zeros(n, dtype=np.int64)
    for i, name in enumerate(adduct_names):
        s = str(name or "").strip()
        if not s:
            continue
        ion = parse_adduct(s)
        if ion is not None:
            if ion.n_mol == 1 and abs(ion.charge) == 1:
                offsets[i] = float(ion.neutral_mass(0.0))
            if ion.charge > 0:
                pols[i] = 1
            elif ion.charge < 0:
                pols[i] = 2
        else:
            if s.endswith("+"):
                pols[i] = 1
            elif s.endswith("-"):
                pols[i] = 2
    return offsets, pols


def tokenize_single_scan(
    mz: np.ndarray,
    intensity: np.ndarray,
    pmz: float,
    adduct_id: int,
    polarity_id: int,
    neutral_mass: float,
    *,
    max_peaks: int = 96,
    denoise_cfg: DenoiseConfig = DENOISE_ABC,
    charge: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Apply `SpecDenoise ABC` and extract top-`max_peaks` peak arrays for one scan.

    Returns `(p_mz, p_nl, p_int, p_mask, n_valid)` where:
      - `p_mz`: `(max_peaks,)` float32 peak m/z
      - `p_nl`: `(max_peaks,)` float32 neutral loss `pmz - mz`
      - `p_int`: `(max_peaks,)` float32 normalized intensity (`sum = 1` over kept peaks)
      - `p_mask`: `(max_peaks,)` bool valid peak mask
      - `n_valid`: number of valid peaks in `[0, max_peaks]`
    """
    p_mz = np.zeros(max_peaks, dtype=np.float32)
    p_nl = np.zeros(max_peaks, dtype=np.float32)
    p_int = np.zeros(max_peaks, dtype=np.float32)
    p_mask = np.zeros(max_peaks, dtype=np.bool_)

    if len(mz) == 0 or not np.isfinite(pmz) or pmz <= 0.0:
        return p_mz, p_nl, p_int, p_mask, 0

    mz_d, w_d, _ = denoise_scan(mz, intensity, float(pmz), denoise_cfg, charge=charge)
    n = len(mz_d)
    if n == 0:
        return p_mz, p_nl, p_int, p_mask, 0

    if n > max_peaks:
        top_idx = np.argpartition(w_d, -max_peaks)[-max_peaks:]
        top_idx = top_idx[np.argsort(-w_d[top_idx])]
        mz_k = mz_d[top_idx].astype(np.float32, copy=False)
        w_k = w_d[top_idx].astype(np.float32, copy=False)
    else:
        order = np.argsort(-w_d)
        mz_k = mz_d[order].astype(np.float32, copy=False)
        w_k = w_d[order].astype(np.float32, copy=False)

    w_sum = float(w_k.sum())
    if w_sum > 0.0:
        w_k = w_k / w_sum

    k = len(mz_k)
    p_mz[:k] = mz_k
    p_nl[:k] = np.clip(float(pmz) - mz_k, -1.0, 2000.0)
    p_int[:k] = w_k
    p_mask[:k] = True
    return p_mz, p_nl, p_int, p_mask, k


def pack_scans_batch(
    mz_list: list[np.ndarray],
    int_list: list[np.ndarray],
    pmz_arr: np.ndarray,
    adduct_id_arr: np.ndarray,
    polarity_id_arr: np.ndarray,
    neutral_mass_arr: np.ndarray,
    *,
    max_peaks: int = 96,
    denoise_cfg: DenoiseConfig = DENOISE_ABC,
    charge_arr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Tokenize a batch of scans into contiguous numpy arrays ready for `SpecEmbedEncoder`."""
    b = len(mz_list)
    p_mz = np.zeros((b, max_peaks), dtype=np.float32)
    p_nl = np.zeros((b, max_peaks), dtype=np.float32)
    p_int = np.zeros((b, max_peaks), dtype=np.float32)
    p_mask = np.zeros((b, max_peaks), dtype=np.bool_)
    n_valid = np.zeros(b, dtype=np.int32)

    for i in range(b):
        chg = int(charge_arr[i]) if charge_arr is not None else 1
        m_i, nl_i, w_i, mk_i, nv_i = tokenize_single_scan(
            mz_list[i],
            int_list[i],
            float(pmz_arr[i]),
            int(adduct_id_arr[i]),
            int(polarity_id_arr[i]),
            float(neutral_mass_arr[i]),
            max_peaks=max_peaks,
            denoise_cfg=denoise_cfg,
            charge=chg,
        )
        p_mz[i] = m_i
        p_nl[i] = nl_i
        p_int[i] = w_i
        p_mask[i] = mk_i
        n_valid[i] = nv_i

    return {
        "p_mz": p_mz,
        "p_nl": p_nl,
        "p_int": p_int,
        "p_mask": p_mask,
        "pmz": np.asarray(pmz_arr, dtype=np.float32),
        "neutral_mass": np.asarray(neutral_mass_arr, dtype=np.float32),
        "adduct_id": np.clip(np.asarray(adduct_id_arr, dtype=np.int64), 0, MAX_ADDUCT_ID),
        "polarity_id": np.clip(np.asarray(polarity_id_arr, dtype=np.int64), 0, 2),
        "n_valid": n_valid,
    }


class SinusoidalMassEncoder(nn.Module):
    """Multi-scale sinusoidal encoder spanning 0.02 Da (exact mass defect) to 1000 Da."""

    def __init__(self, n_freq: int = 32, min_period: float = 0.02, max_period: float = 1000.0) -> None:
        super().__init__()
        freqs = torch.exp(
            torch.linspace(math.log(2.0 * math.pi / max_period), math.log(2.0 * math.pi / min_period), n_freq)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (...,) -> (..., 2 * n_freq)
        ang = x.unsqueeze(-1).float() * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(x.dtype)


class _TransformerBlock(nn.Module):
    """Pre-norm Transformer block using fused `F.scaled_dot_product_attention`."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        d_ff = d_model * ffn_mult
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(out)
        h2 = self.norm2(x)
        x = x + self.fc2(F.silu(self.fc1(h2)))
        return x


class _PMAPooling(nn.Module):
    """2-slot Pooling by Multihead Attention (Set Transformer PMA) with fused SDPA."""

    def __init__(self, d_model: int, n_heads: int, n_slots: int = 2, ffn_mult: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_slots = n_slots
        self.seeds = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm_ff = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * ffn_mult)
        self.fc2 = nn.Linear(d_model * ffn_mult, d_model)

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), key_bias: (B, 1, 1, T)
        b, t, d = x.shape
        q_in = self.seeds.expand(b, -1, -1)
        q = self.q_proj(self.norm_q(q_in)).view(b, self.n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(x)).view(b, t, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias)
        out = out.transpose(1, 2).contiguous().view(b, self.n_slots, d)
        s = q_in + self.out_proj(out)
        s = s + self.fc2(F.silu(self.fc1(self.norm_ff(s))))
        return s.reshape(b, self.n_slots * d)


class SpecEmbedEncoder(nn.Module):
    """SpecEmbed-ANN v1: 4L Transformer + 2-slot PMA -> L2-normalized 256-d embedding."""

    def __init__(self, cfg: SpecEmbedConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpecEmbedConfig()
        d = self.cfg.d_model
        nf = self.cfg.n_freq

        self.mz_enc = SinusoidalMassEncoder(n_freq=nf, min_period=0.02, max_period=1000.0)
        self.nl_enc = SinusoidalMassEncoder(n_freq=nf, min_period=0.02, max_period=1000.0)
        # Coarse-only global mass encoding (min_period=50 Da) to prevent exact-mass InfoNCE shortcut
        self.glob_mass_enc = SinusoidalMassEncoder(n_freq=nf, min_period=50.0, max_period=2000.0)

        self.adduct_emb = nn.Embedding(self.cfg.n_adducts, d)
        self.polarity_emb = nn.Embedding(self.cfg.n_polarities, d)

        # Peak features: 2*nf (mz) + 2*nf (nl) + 7 scalars (mz, nl, log_int, rel_int, sqrt_int, is_prec, rank)
        peak_in = 4 * nf + 7
        self.peak_in_proj = nn.Sequential(
            nn.Linear(peak_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Global token features: 2*nf (neutral_mass) + 2*nf (pmz) + 3 scalars (neutral_mass, pmz, log_n_peaks)
        glob_in = 4 * nf + 3
        self.glob_in_proj = nn.Sequential(
            nn.Linear(glob_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(d, self.cfg.n_heads, self.cfg.ffn_mult, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)
        self.pma = _PMAPooling(d, self.cfg.n_heads, self.cfg.n_pma_slots, self.cfg.ffn_mult)
        self.head = nn.Sequential(
            nn.Linear(self.cfg.n_pma_slots * d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Lightweight learned scan quality gate for multi-scan bag pooling
        self.scan_gate = nn.Linear(d, 1)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / self.cfg.init_temp), dtype=torch.float32))

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(1.0, 100.0)

    def forward(
        self,
        p_mz: torch.Tensor,
        p_nl: torch.Tensor,
        p_int: torch.Tensor,
        p_mask: torch.Tensor,
        pmz: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of scans into `(z_norm, scan_weight_logit)`.

        Args:
            p_mz: `(B, P)` peak m/z
            p_nl: `(B, P)` neutral loss `pmz - mz`
            p_int: `(B, P)` normalized intensity
            p_mask: `(B, P)` bool valid peak mask
            pmz: `(B,)` precursor m/z
            neutral_mass: `(B,)` adduct-invariant neutral mass
            adduct_id: `(B,)` int64 in `[0, n_adducts)`
            polarity_id: `(B,)` int64 in `[0, n_polarities)`
        Returns:
            z: `(B, D)` L2-normalized embedding
            gate: `(B,)` scan quality logit for multi-scan pooling
        """
        b, p = p_mz.shape
        dtype = p_mz.dtype

        log_int = torch.log1p(p_int.clamp_min(0.0) * 100.0) / math.log(101.0)
        sqrt_int = torch.sqrt(p_int.clamp_min(0.0))
        is_prec = (torch.abs(p_mz - pmz.unsqueeze(1)) <= 0.05).to(dtype)
        rank = torch.arange(p, device=p_mz.device, dtype=dtype).unsqueeze(0).expand(b, -1) / float(max(p, 1))

        peak_feats = torch.cat(
            [
                self.mz_enc(p_mz),
                self.nl_enc(p_nl),
                (p_mz / 1000.0).unsqueeze(-1),
                (p_nl / 1000.0).unsqueeze(-1),
                log_int.unsqueeze(-1),
                p_int.unsqueeze(-1),
                sqrt_int.unsqueeze(-1),
                is_prec.unsqueeze(-1),
                rank.unsqueeze(-1),
            ],
            dim=-1,
        )
        ctx = self.adduct_emb(adduct_id) + self.polarity_emb(polarity_id)  # (B, D)
        peak_tok = self.peak_in_proj(peak_feats) + ctx.unsqueeze(1)
        peak_tok = peak_tok * p_mask.unsqueeze(-1).to(peak_tok.dtype)

        n_peaks_log = torch.log1p(p_mask.sum(dim=-1).to(dtype)) / 5.0
        glob_feats = torch.cat(
            [
                self.glob_mass_enc(neutral_mass),
                self.glob_mass_enc(pmz),
                (neutral_mass / 1000.0).unsqueeze(-1),
                (pmz / 1000.0).unsqueeze(-1),
                n_peaks_log.unsqueeze(-1),
            ],
            dim=-1,
        )
        glob_tok = (self.glob_in_proj(glob_feats) + ctx).unsqueeze(1)  # (B, 1, D)

        x = torch.cat([glob_tok, peak_tok], dim=1)  # (B, 1 + P, D)
        valid = torch.cat([torch.ones((b, 1), device=p_mask.device, dtype=torch.bool), p_mask], dim=1)
        # Additive float mask for fused SDPA: 0 for valid, -1e4 for padded (safe in BF16/FP16)
        key_bias = torch.where(valid, torch.zeros((), device=x.device, dtype=x.dtype), torch.full((), -1e4, device=x.device, dtype=x.dtype))
        key_bias = key_bias[:, None, None, :]  # (B, 1, 1, 1 + P)

        for blk in self.blocks:
            x = blk(x, key_bias)
        x = self.final_norm(x)
        pooled = self.pma(x, key_bias)
        raw_z = self.head(pooled)
        z = F.normalize(raw_z.float(), dim=-1)
        gate = self.scan_gate(raw_z).squeeze(-1).float()
        return z, gate


class SpecEmbedEncoderV2(nn.Module):
    """SpecEmbed-ANN v2: Mass-Invariant Dual-Channel (Fragment-m/z + Neutral-Loss) Transformer Encoder.

    Eliminates the `p_mz + p_nl = pmz` exact-mass shortcut of v1 by:
      1. Taking ZERO precursor mass (`pmz`) or `neutral_mass` global features.
      2. Masking unfragmented precursor peaks (`p_nl <= prec_mask_da`, fallback to all peaks if <2 remain)
         and re-normalizing fragment intensities over kept peaks for collision-energy invariance.
      3. Encoding fragment m/z (`p_mz`) and neutral losses (`p_nl`) in two completely separate Transformer
         streams (no token ever sees both `p_mz` and `p_nl` together), fused only after PMA pooling.
    """

    def __init__(self, cfg: SpecEmbedV2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpecEmbedV2Config()
        d = self.cfg.d_model
        nf = self.cfg.n_freq

        self.mz_enc = SinusoidalMassEncoder(n_freq=nf, min_period=0.02, max_period=1000.0)
        self.nl_enc = SinusoidalMassEncoder(n_freq=nf, min_period=0.02, max_period=1000.0)

        self.adduct_emb = nn.Embedding(self.cfg.n_adducts, d)
        self.polarity_emb = nn.Embedding(self.cfg.n_polarities, d)

        # Single-channel peak features: 2*nf (mass) + 5 scalars (mass/1000, log_int, rel_int, sqrt_int, rank)
        ch_in = 2 * nf + 5
        self.frag_in_proj = nn.Sequential(
            nn.Linear(ch_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.nl_in_proj = nn.Sequential(
            nn.Linear(ch_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Mass-free global summary tokens (only log peak count + adduct/polarity context)
        self.frag_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.nl_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.npeak_proj = nn.Linear(1, d)

        self.frag_blocks = nn.ModuleList(
            [
                _TransformerBlock(d, self.cfg.n_heads, self.cfg.ffn_mult, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.nl_blocks = nn.ModuleList(
            [
                _TransformerBlock(d, self.cfg.n_heads, self.cfg.ffn_mult, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.frag_norm = nn.LayerNorm(d)
        self.nl_norm = nn.LayerNorm(d)
        self.frag_pma = _PMAPooling(d, self.cfg.n_heads, self.cfg.n_pma_slots, self.cfg.ffn_mult)
        self.nl_pma = _PMAPooling(d, self.cfg.n_heads, self.cfg.n_pma_slots, self.cfg.ffn_mult)

        fused_dim = 2 * self.cfg.n_pma_slots * d
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 2 * d),
            nn.LayerNorm(2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
        )
        self.scan_gate = nn.Linear(d, 1)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / self.cfg.init_temp), dtype=torch.float32))

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(1.0, 50.0)

    def forward(
        self,
        p_mz: torch.Tensor,
        p_nl: torch.Tensor,
        p_int: torch.Tensor,
        p_mask: torch.Tensor,
        pmz: torch.Tensor,  # noqa: ARG002 - intentionally ignored for strict mass invariance
        neutral_mass: torch.Tensor,  # noqa: ARG002 - intentionally ignored for strict mass invariance
        adduct_id: torch.Tensor,
        polarity_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, p = p_mz.shape
        dtype = p_mz.dtype

        # Strip unfragmented precursor peaks (p_nl <= prec_mask_da) when >= 2 fragment peaks remain
        non_prec = p_mask & (p_nl > float(self.cfg.prec_mask_da))
        use_non_prec = non_prec.sum(dim=-1, keepdim=True) >= 2
        eff_mask = torch.where(use_non_prec, non_prec, p_mask)

        # Re-normalize peak intensities over eff_mask (collision-energy invariance)
        w_eff = p_int.clamp_min(0.0) * eff_mask.to(dtype)
        w_sum = w_eff.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rel_int = w_eff / w_sum
        log_int = torch.log1p(rel_int * 100.0) / math.log(101.0)
        sqrt_int = torch.sqrt(rel_int.clamp_min(0.0))
        rank = torch.arange(p, device=p_mz.device, dtype=dtype).unsqueeze(0).expand(b, -1) / float(max(p, 1))

        ctx = self.adduct_emb(adduct_id) + self.polarity_emb(polarity_id)  # (B, D)
        n_peaks_log = (torch.log1p(eff_mask.sum(dim=-1).to(dtype)) / 5.0).unsqueeze(-1)
        npeak_emb = self.npeak_proj(n_peaks_log)  # (B, D)
        eff_f = eff_mask.unsqueeze(-1).to(dtype)

        # Stream A: Fragment m/z ONLY
        frag_feats = torch.cat(
            [
                self.mz_enc(p_mz),
                (p_mz / 1000.0).unsqueeze(-1),
                log_int.unsqueeze(-1),
                rel_int.unsqueeze(-1),
                sqrt_int.unsqueeze(-1),
                rank.unsqueeze(-1),
            ],
            dim=-1,
        )
        frag_tok = (self.frag_in_proj(frag_feats) + ctx.unsqueeze(1)) * eff_f
        frag_g = self.frag_cls.expand(b, -1, -1) + (ctx + npeak_emb).unsqueeze(1)
        x_frag = torch.cat([frag_g, frag_tok], dim=1)

        # Stream B: Neutral loss ONLY
        nl_feats = torch.cat(
            [
                self.nl_enc(p_nl),
                (p_nl / 1000.0).unsqueeze(-1),
                log_int.unsqueeze(-1),
                rel_int.unsqueeze(-1),
                sqrt_int.unsqueeze(-1),
                rank.unsqueeze(-1),
            ],
            dim=-1,
        )
        nl_tok = (self.nl_in_proj(nl_feats) + ctx.unsqueeze(1)) * eff_f
        nl_g = self.nl_cls.expand(b, -1, -1) + (ctx + npeak_emb).unsqueeze(1)
        x_nl = torch.cat([nl_g, nl_tok], dim=1)

        valid = torch.cat([torch.ones((b, 1), device=p_mask.device, dtype=torch.bool), eff_mask], dim=1)
        key_bias = torch.where(
            valid,
            torch.zeros((), device=x_frag.device, dtype=x_frag.dtype),
            torch.full((), -1e4, device=x_frag.device, dtype=x_frag.dtype),
        )[:, None, None, :]

        for blk in self.frag_blocks:
            x_frag = blk(x_frag, key_bias)
        for blk in self.nl_blocks:
            x_nl = blk(x_nl, key_bias)

        p_frag = self.frag_pma(self.frag_norm(x_frag), key_bias)
        p_nl_out = self.nl_pma(self.nl_norm(x_nl), key_bias)
        raw_z = self.head(torch.cat([p_frag, p_nl_out], dim=-1))
        z = F.normalize(raw_z.float(), dim=-1)
        gate = self.scan_gate(raw_z).squeeze(-1).float()
        return z, gate


class SpecEmbedEncoderV3(nn.Module):
    """SpecEmbed-ANN v3: CE-Aware Mass-Invariant Dual-Channel Transformer with Trained Bag Gate.

    Preserves strict v2 mass invariance (ZERO `pmz`/`neutral_mass` features, separate Fragment-m/z &
    Neutral-Loss Transformer streams, unfragmented precursor peak masking `p_nl <= prec_mask_da`) while adding:
      1. Optional collision-energy conditioning (`ce` in eV) with bit-exact `ce=None == ce<=0 == ce=NaN`
         missing-CE parity (trained with 50% CE-dropout so 0%-CE Orbitrap H1 maps into the exact same space).
      2. Deeper 4L per-stream Transformers + 4-slot PMA pooling (~9.5M params, same 256-d output embedding).
      3. Balanced `std=0.02` context embedding initialization and a 2-layer `scan_gate` MLP trained end-to-end
         via multi-scan `pool_bag_embeddings`.
      4. Dedicated C1 contrastive temperature `log_temp_c1` alongside cross-mass analog temperature `log_temp`.
    """

    accepts_ce: bool = True

    def __init__(self, cfg: SpecEmbedV3Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpecEmbedV3Config()
        d = self.cfg.d_model
        nf = self.cfg.n_freq
        nce = self.cfg.n_ce_freq

        self.mz_enc = SinusoidalMassEncoder(n_freq=nf, min_period=0.02, max_period=1000.0)
        self.nl_enc = SinusoidalMassEncoder(n_freq=nf, min_period=0.02, max_period=1000.0)
        self.ce_enc = SinusoidalMassEncoder(n_freq=nce, min_period=4.0, max_period=200.0)

        self.adduct_emb = nn.Embedding(self.cfg.n_adducts, d)
        self.polarity_emb = nn.Embedding(self.cfg.n_polarities, d)
        nn.init.normal_(self.adduct_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.polarity_emb.weight, mean=0.0, std=0.02)

        self.ce_proj = nn.Sequential(
            nn.Linear(2 * nce + 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.ce_missing_emb = nn.Parameter(torch.randn(1, d) * 0.02)

        ch_in = 2 * nf + 5
        self.frag_in_proj = nn.Sequential(
            nn.Linear(ch_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.nl_in_proj = nn.Sequential(
            nn.Linear(ch_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.frag_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.nl_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.npeak_proj = nn.Linear(1, d)

        self.frag_blocks = nn.ModuleList(
            [
                _TransformerBlock(d, self.cfg.n_heads, self.cfg.ffn_mult, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.nl_blocks = nn.ModuleList(
            [
                _TransformerBlock(d, self.cfg.n_heads, self.cfg.ffn_mult, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.frag_norm = nn.LayerNorm(d)
        self.nl_norm = nn.LayerNorm(d)
        self.frag_pma = _PMAPooling(d, self.cfg.n_heads, self.cfg.n_pma_slots, self.cfg.ffn_mult)
        self.nl_pma = _PMAPooling(d, self.cfg.n_heads, self.cfg.n_pma_slots, self.cfg.ffn_mult)

        fused_dim = 2 * self.cfg.n_pma_slots * d
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 2 * d),
            nn.LayerNorm(2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
        )
        self.scan_gate = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / self.cfg.init_temp), dtype=torch.float32))
        self.log_temp_c1 = nn.Parameter(torch.tensor(math.log(1.0 / self.cfg.init_temp), dtype=torch.float32))

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(1.0, 50.0)

    @property
    def logit_scale_c1(self) -> torch.Tensor:
        return self.log_temp_c1.exp().clamp(1.0, 50.0)

    def forward(
        self,
        p_mz: torch.Tensor,
        p_nl: torch.Tensor,
        p_int: torch.Tensor,
        p_mask: torch.Tensor,
        pmz: torch.Tensor,  # noqa: ARG002 - intentionally ignored for strict mass invariance
        neutral_mass: torch.Tensor,  # noqa: ARG002 - intentionally ignored for strict mass invariance
        adduct_id: torch.Tensor,
        polarity_id: torch.Tensor,
        ce: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, p = p_mz.shape
        dtype = p_mz.dtype

        # Strip unfragmented precursor peaks (p_nl <= prec_mask_da) when >= 2 fragment peaks remain
        non_prec = p_mask & (p_nl > float(self.cfg.prec_mask_da))
        use_non_prec = non_prec.sum(dim=-1, keepdim=True) >= 2
        eff_mask = torch.where(use_non_prec, non_prec, p_mask)

        # Re-normalize peak intensities over eff_mask (collision-energy invariance)
        w_eff = p_int.clamp_min(0.0) * eff_mask.to(dtype)
        w_sum = w_eff.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rel_int = w_eff / w_sum
        log_int = torch.log1p(rel_int * 100.0) / math.log(101.0)
        sqrt_int = torch.sqrt(rel_int.clamp_min(0.0))
        rank = torch.arange(p, device=p_mz.device, dtype=dtype).unsqueeze(0).expand(b, -1) / float(max(p, 1))

        # Bit-exact missing-CE handling: ce=None, ce<=0.0, and ce=NaN produce identical embeddings
        if ce is None:
            ce_emb = self.ce_missing_emb.to(dtype).expand(b, -1)
        else:
            ce_f = ce.float()
            has_ce = torch.isfinite(ce_f) & (ce_f > 0.0)
            ce_safe = torch.where(has_ce, ce_f.clamp(0.0, 200.0), torch.zeros_like(ce_f))
            ce_norm = torch.log1p(ce_safe) / math.log(201.0)
            ce_feats = torch.cat(
                [self.ce_enc(ce_safe), ce_norm.unsqueeze(-1), (ce_safe / 100.0).unsqueeze(-1)],
                dim=-1,
            ).to(dtype)
            ce_known_emb = self.ce_proj(ce_feats)
            ce_emb = torch.where(has_ce.unsqueeze(-1), ce_known_emb, self.ce_missing_emb.to(dtype).expand(b, -1))

        ctx = self.adduct_emb(adduct_id) + self.polarity_emb(polarity_id) + ce_emb  # (B, D)
        n_peaks_log = (torch.log1p(eff_mask.sum(dim=-1).to(dtype)) / 5.0).unsqueeze(-1)
        npeak_emb = self.npeak_proj(n_peaks_log)  # (B, D)
        eff_f = eff_mask.unsqueeze(-1).to(dtype)

        # Stream A: Fragment m/z ONLY
        frag_feats = torch.cat(
            [
                self.mz_enc(p_mz),
                (p_mz / 1000.0).unsqueeze(-1),
                log_int.unsqueeze(-1),
                rel_int.unsqueeze(-1),
                sqrt_int.unsqueeze(-1),
                rank.unsqueeze(-1),
            ],
            dim=-1,
        )
        frag_tok = (self.frag_in_proj(frag_feats) + ctx.unsqueeze(1)) * eff_f
        frag_g = self.frag_cls.expand(b, -1, -1) + (ctx + npeak_emb).unsqueeze(1)
        x_frag = torch.cat([frag_g, frag_tok], dim=1)

        # Stream B: Neutral loss ONLY
        nl_feats = torch.cat(
            [
                self.nl_enc(p_nl),
                (p_nl / 1000.0).unsqueeze(-1),
                log_int.unsqueeze(-1),
                rel_int.unsqueeze(-1),
                sqrt_int.unsqueeze(-1),
                rank.unsqueeze(-1),
            ],
            dim=-1,
        )
        nl_tok = (self.nl_in_proj(nl_feats) + ctx.unsqueeze(1)) * eff_f
        nl_g = self.nl_cls.expand(b, -1, -1) + (ctx + npeak_emb).unsqueeze(1)
        x_nl = torch.cat([nl_g, nl_tok], dim=1)

        valid = torch.cat([torch.ones((b, 1), device=p_mask.device, dtype=torch.bool), eff_mask], dim=1)
        key_bias = torch.where(
            valid,
            torch.zeros((), device=x_frag.device, dtype=x_frag.dtype),
            torch.full((), -1e4, device=x_frag.device, dtype=x_frag.dtype),
        )[:, None, None, :]

        for blk in self.frag_blocks:
            x_frag = blk(x_frag, key_bias)
        for blk in self.nl_blocks:
            x_nl = blk(x_nl, key_bias)

        p_frag = self.frag_pma(self.frag_norm(x_frag), key_bias)
        p_nl_out = self.nl_pma(self.nl_norm(x_nl), key_bias)
        raw_z = self.head(torch.cat([p_frag, p_nl_out], dim=-1))
        z = F.normalize(raw_z.float(), dim=-1)
        gate = self.scan_gate(raw_z).squeeze(-1).float()
        return z, gate


def pool_bag_embeddings(
    z_scans: torch.Tensor,
    gate_scans: torch.Tensor,
    bag_ids: torch.Tensor,
    n_bags: int,
) -> torch.Tensor:
    """Attention-weighted pooling of variable-length scan embeddings per bag -> `(n_bags, D)` unit norm."""
    d = z_scans.shape[-1]
    device = z_scans.device
    # Stabilize softmax per bag
    w = torch.sigmoid(gate_scans.float()).clamp_min(1e-3).unsqueeze(-1)  # (N, 1)
    out = torch.zeros((n_bags, d), device=device, dtype=torch.float32)
    out.index_add_(0, bag_ids, z_scans.float() * w)
    return F.normalize(out, dim=-1, eps=1e-8)


@torch.no_grad()
def search_specembed_ann(
    z_query: torch.Tensor,
    z_lib: torch.Tensor,
    top_k: int = 32,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact GPU cosine ANN retrieval (`z_query @ z_lib.T`), returning `(indices, sims)` of shape `(Q, top_k)`."""
    q = z_query.shape[0]
    k = min(top_k, z_lib.shape[0])
    out_idx = np.empty((q, k), dtype=np.int64)
    out_sim = np.empty((q, k), dtype=np.float32)
    z_lib_t = z_lib.T.contiguous()
    for start in range(0, q, chunk_size):
        end = min(start + chunk_size, q)
        sims = torch.matmul(z_query[start:end], z_lib_t)
        vals, idx = torch.topk(sims, k=k, dim=-1, largest=True, sorted=True)
        out_idx[start:end] = idx.cpu().numpy()
        out_sim[start:end] = vals.float().cpu().numpy()
    return out_idx, out_sim


def merge_union_rankings(
    se_keys: list[list[str]],
    se_sims: list[list[float]],
    fl_keys: list[list[str]],
    fl_sims: list[list[float]],
    *,
    se_top: int = 32,
    fl_top: int = 16,
    out_top: int = 25,
    rrf_k: float = 10.0,
) -> list[list[str]]:
    """Merge `SpecEmbed-ANN` top-`se_top` + `FlashHybrid` top-`fl_top` into top-`out_top` unique keys via RRF + score tie-break."""
    merged: list[list[str]] = []
    for sk, ss, fk, fs in zip(se_keys, se_sims, fl_keys, fl_sims, strict=True):
        scores: dict[str, float] = {}
        for r, (k, s) in enumerate(zip(sk[:se_top], ss[:se_top], strict=False)):
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + r + 1.0) + 0.15 * max(0.0, float(s))
        for r, (k, s) in enumerate(zip(fk[:fl_top], fs[:fl_top], strict=False)):
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + r + 1.0) + 0.15 * max(0.0, float(s))
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:out_top]
        merged.append([k for k, _ in ranked])
    return merged


def load_specembed_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Load a trained `SpecEmbedEncoder` (v1), `SpecEmbedEncoderV2` (v2), or `SpecEmbedEncoderV3` (v3) onto `device`."""
    import hashlib

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"SpecEmbed checkpoint not found: {p}")
    with p.open("rb") as fh:
        ckpt_sha256 = hashlib.file_digest(fh, "sha256").hexdigest()
    ck = torch.load(p, map_location="cpu", weights_only=False)
    arch = str(ck.get("arch", "specembed_ann_v1"))
    sd = ck["state_dict"] if "state_dict" in ck else ck["model"]
    if arch == "specembed_ann_v3":
        cfg = SpecEmbedV3Config(**ck["cfg"])
        model: nn.Module = SpecEmbedEncoderV3(cfg).to(device)
    elif arch == "specembed_ann_v2":
        cfg = SpecEmbedV2Config(**ck["cfg"])
        model = SpecEmbedEncoderV2(cfg).to(device)
    else:
        cfg = SpecEmbedConfig(**ck["cfg"])
        model = SpecEmbedEncoder(cfg).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    meta = {
        "arch": arch,
        "ckpt": str(p),
        "ckpt_sha256": ckpt_sha256,
        "params": int(sum(param.numel() for param in model.parameters())),
        "d_model": int(cfg.d_model),
        "max_peaks": int(cfg.max_peaks),
    }
    return model, meta


@torch.no_grad()
def encode_query_bags_specembed(
    model: nn.Module,
    pack_queries: pl.DataFrame,
    query_store: SpectrumStore,
    device: torch.device,
    *,
    max_peaks: int | None = None,
    batch_size: int = 2048,
    use_fp16: bool = True,
    force_zero_ce: bool = False,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Encode query scan bags into L2-normalized FP16 `(Q, D)` embeddings on `device`.

    Handles empty bags (`0` scans), empty spectra (`0` peaks), unknown adducts, and
    non-finite precursors without NaNs.

    Returns ``(z_q_fp16, qids, q_is_neg_only)``.
    """
    n_q = pack_queries.height
    d = int(model.cfg.d_model)
    p_max = int(max_peaks if max_peaks is not None else model.cfg.max_peaks)
    qids = pack_queries["qid"].cast(pl.Int64).to_numpy()
    if n_q == 0:
        return (
            torch.zeros((0, d), device=device, dtype=torch.float16),
            qids,
            np.zeros(0, dtype=np.bool_),
        )

    adducts = list(query_store.adducts.names)
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)
    n_lut = len(add_off_lut)
    n_store = len(query_store)

    q_modes = query_store.meta["mode"].to_list()
    q_add_ids = query_store.meta["adduct_id"].to_numpy().astype(np.int64)
    q_pmz_all = query_store.precursor_mz
    off = query_store.peak_off
    mz_all = query_store.mz
    int_all = query_store.intensity

    q_rows: list[int] = []
    q_bidx: list[int] = []
    q_is_neg_only = np.zeros(n_q, dtype=np.bool_)
    spectra_lists = pack_queries["spectra"].to_list()
    for i, sl in enumerate(spectra_lists):
        if not sl:
            continue
        modes_i: set[str] = set()
        for r in sl:
            if r is None:
                continue
            r_i = int(r)
            if 0 <= r_i < n_store:
                q_rows.append(r_i)
                q_bidx.append(i)
                m_str = str(q_modes[r_i] or "")
                if m_str:
                    modes_i.add(m_str)
        if "negative" in modes_i and "positive" not in modes_i:
            q_is_neg_only[i] = True

    if not q_rows:
        return (
            torch.zeros((n_q, d), device=device, dtype=torch.float16),
            qids,
            q_is_neg_only,
        )

    n_scans = len(q_rows)
    z_scans = torch.empty((n_scans, d), dtype=torch.float32)
    g_scans = torch.empty(n_scans, dtype=torch.float32)
    amp_dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    accepts_ce = bool(getattr(model, "accepts_ce", False))
    store_ce_ev = (
        extract_mean_ce_ev(query_store.ce)
        if (accepts_ce and (not force_zero_ce) and getattr(query_store, "ce", None) is not None)
        else None
    )

    for start in range(0, n_scans, batch_size):
        end = min(start + batch_size, n_scans)
        sl_rows = q_rows[start:end]
        b = len(sl_rows)
        mz_list: list[np.ndarray] = []
        int_list: list[np.ndarray] = []
        pmz_arr = np.zeros(b, dtype=np.float32)
        neu_arr = np.zeros(b, dtype=np.float32)
        aid_arr = np.zeros(b, dtype=np.int64)
        pol_arr = np.zeros(b, dtype=np.int64)
        chg_arr = np.ones(b, dtype=np.int32)
        ce_arr = np.zeros(b, dtype=np.float32)
        for j, r_i in enumerate(sl_rows):
            lo, hi = int(off[r_i]), int(off[r_i + 1])
            mz_list.append(mz_all[lo:hi])
            int_list.append(int_all[lo:hi])
            pmz = float(q_pmz_all[r_i])
            if not np.isfinite(pmz) or pmz <= 0.0:
                pmz = 0.0
            aid = int(q_add_ids[r_i])
            m_str = str(q_modes[r_i] or "")
            chg = 1 if m_str == "positive" else (-1 if m_str == "negative" else 0)
            chg_arr[j] = abs(chg) if chg != 0 else 1
            if 0 <= aid < n_lut:
                aid_c = min(aid, MAX_ADDUCT_ID)
                a_off = float(add_off_lut[aid])
                pol = int(add_pol_lut[aid])
                if pol == 0:
                    pol = 1 if chg > 0 else (2 if chg < 0 else 0)
            else:
                aid_c = 0
                a_off = 0.0
                pol = 1 if chg > 0 else (2 if chg < 0 else 0)
            pmz_arr[j] = np.float32(pmz)
            neu_arr[j] = np.float32(pmz + a_off if pmz > 0.0 else 0.0)
            aid_arr[j] = aid_c
            pol_arr[j] = pol
            if store_ce_ev is not None and r_i < len(store_ce_ev):
                ce_arr[j] = store_ce_ev[r_i]

        batch = pack_scans_batch(
            mz_list,
            int_list,
            pmz_arr,
            aid_arr,
            pol_arr,
            neu_arr,
            max_peaks=p_max,
            charge_arr=chg_arr,
        )
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and use_fp16)):
            fwd_args = (
                torch.from_numpy(batch["p_mz"]).to(device, non_blocking=True),
                torch.from_numpy(batch["p_nl"]).to(device, non_blocking=True),
                torch.from_numpy(batch["p_int"]).to(device, non_blocking=True),
                torch.from_numpy(batch["p_mask"]).to(device, non_blocking=True),
                torch.from_numpy(batch["pmz"]).to(device, non_blocking=True),
                torch.from_numpy(batch["neutral_mass"]).to(device, non_blocking=True),
                torch.from_numpy(batch["adduct_id"]).to(device, non_blocking=True),
                torch.from_numpy(batch["polarity_id"]).to(device, non_blocking=True),
            )
            if accepts_ce:
                z_b, g_b = model(*fwd_args, ce=torch.from_numpy(ce_arr).to(device, non_blocking=True))
            else:
                z_b, g_b = model(*fwd_args)
        z_b_f = torch.nan_to_num(z_b.float(), nan=0.0, posinf=0.0, neginf=0.0)
        g_b_f = torch.nan_to_num(g_b.float(), nan=0.0, posinf=0.0, neginf=0.0)
        z_scans[start:end] = z_b_f.cpu()
        g_scans[start:end] = g_b_f.cpu()

    z_q = pool_bag_embeddings(
        z_scans.to(device, dtype=torch.float32),
        g_scans.to(device, dtype=torch.float32),
        torch.tensor(q_bidx, device=device, dtype=torch.long),
        n_bags=n_q,
    )
    z_q = torch.nan_to_num(z_q, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float16)
    return z_q, qids, q_is_neg_only


def read_specembed_cache_meta(index_dir: Path) -> dict[str, object]:
    """Read and parse `meta.json` from a SpecEmbed embedding cache directory (fails closed if missing)."""
    meta_path = Path(index_dir) / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"SpecEmbed embedding cache is missing required meta.json: {meta_path} "
            "(cannot verify encoder SHA-256 digest binding)"
        )
    raw = json.loads(meta_path.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f"SpecEmbed cache meta.json is not a JSON object: {meta_path}")
    return dict(raw)


def validate_specembed_index_compatibility(
    index_dir: Path,
    *,
    se_ckpt_path: Path | None = None,
    se_model_meta: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Verify that a SpecEmbed embedding cache (`meta.json`) matches the encoder checkpoint's SHA-256 & metadata.

    Always fails CLOSED if `meta.json` is missing or lacks a recorded encoder checkpoint SHA-256 digest,
    preventing silent mixing of v1/v2 or mismatched encoder checkpoints with an incompatible ANN index.
    """
    meta = read_specembed_cache_meta(index_dir)
    m_sub = meta.get("model") if isinstance(meta.get("model"), Mapping) else {}
    ckpt_dig = meta.get("ckpt_digest") if isinstance(meta.get("ckpt_digest"), Mapping) else {}

    exp_sha: str | None = None
    if ckpt_dig.get("sha256"):
        exp_sha = str(ckpt_dig["sha256"])
    elif meta.get("se_ckpt_sha256"):
        exp_sha = str(meta["se_ckpt_sha256"])
    elif meta.get("ckpt_sha256"):
        exp_sha = str(meta["ckpt_sha256"])
    elif m_sub.get("ckpt_sha256"):
        exp_sha = str(m_sub["ckpt_sha256"])

    if not exp_sha:
        raise ValueError(
            f"SpecEmbed index cache {index_dir}/meta.json is missing a recorded encoder SHA-256 digest "
            "(`ckpt_digest.sha256` / `ckpt_sha256`); refusing to fail open on unverified index embeddings."
        )

    exp_arch = str(m_sub["arch"]) if m_sub.get("arch") else (str(meta["arch"]) if meta.get("arch") else None)
    exp_dim_raw = meta.get("dim", m_sub.get("d_model"))
    exp_dim = int(exp_dim_raw) if exp_dim_raw is not None else None
    exp_params_raw = m_sub.get("params")
    exp_params = int(exp_params_raw) if exp_params_raw is not None and int(exp_params_raw) > 0 else None

    obs: dict[str, object] = {}
    if se_model_meta is not None:
        obs = dict(se_model_meta)
    if se_ckpt_path is not None:
        p = Path(se_ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"SpecEmbed checkpoint not found: {p}")
        if not obs.get("ckpt_sha256"):
            with p.open("rb") as fh:
                obs["ckpt_sha256"] = hashlib.file_digest(fh, "sha256").hexdigest()
        # Read lightweight checkpoint metadata if arch/d_model/params are needed and not already supplied
        if (exp_arch is not None and not obs.get("arch")) or (exp_dim is not None and obs.get("d_model") is None):
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                if isinstance(ck, Mapping):
                    obs.setdefault("arch", str(ck.get("arch", "specembed_ann_v1")))
                    cfg = ck.get("cfg") or {}
                    if isinstance(cfg, Mapping) and "d_model" in cfg:
                        obs.setdefault("d_model", int(cfg["d_model"]))
                    sd = ck.get("state_dict") if "state_dict" in ck else ck.get("model")
                    if isinstance(sd, Mapping) and len(sd) > 0:
                        obs.setdefault(
                            "params",
                            int(sum(int(v.numel()) for v in sd.values() if isinstance(v, torch.Tensor))),
                        )
            except Exception:
                # Non-torch dummy checkpoint in unit tests: SHA-256 check still runs strictly below.
                pass
    elif se_model_meta is None:
        raise ValueError("validate_specembed_index_compatibility requires se_ckpt_path or se_model_meta")

    obs_sha = str(obs["ckpt_sha256"]) if obs.get("ckpt_sha256") else None
    if not obs_sha:
        raise ValueError(
            f"SpecEmbed index {index_dir} requires encoder sha256={exp_sha[:16]}..., "
            "but no checkpoint hash was provided"
        )
    if obs_sha != exp_sha:
        raise ValueError(
            f"SpecEmbed index/encoder SHA-256 mismatch for {index_dir}: "
            f"index meta.json expects {exp_sha[:16]}..., got encoder {obs_sha[:16]}... "
            f"(ckpt={obs.get('ckpt') or se_ckpt_path})"
        )

    obs_arch = str(obs["arch"]) if obs.get("arch") else None
    if exp_arch is not None and obs_arch is not None and obs_arch != exp_arch:
        raise ValueError(
            f"SpecEmbed index/encoder architecture mismatch for {index_dir}: "
            f"index requires {exp_arch!r}, got encoder {obs_arch!r}"
        )

    obs_dim = int(obs["d_model"]) if obs.get("d_model") is not None else None
    if exp_dim is not None and obs_dim is not None and obs_dim != exp_dim:
        raise ValueError(
            f"SpecEmbed index/encoder embedding dim mismatch for {index_dir}: "
            f"index dim={exp_dim}, got encoder d_model={obs_dim}"
        )

    obs_params = int(obs["params"]) if obs.get("params") is not None and int(obs["params"]) > 0 else None
    if exp_params is not None and obs_params is not None and obs_params != exp_params:
        raise ValueError(
            f"SpecEmbed index/encoder parameter count mismatch for {index_dir}: "
            f"index expects {exp_params}, got encoder {obs_params}"
        )

    return {
        "arch": obs_arch or exp_arch,
        "d_model": obs_dim if obs_dim is not None else exp_dim,
        "params": obs_params if obs_params is not None else exp_params,
        "ckpt_sha256": exp_sha,
    }


def build_union_rag_hits(
    pack_queries: pl.DataFrame,
    query_store: SpectrumStore,
    specembed_ckpt: Path,
    specembed_index_dir: Path,
    reference_root: Path,
    out_hits_path: Path,
    device: torch.device,
    *,
    flash_hits: Path | None = None,
    flash_reference_root: Path | None = None,
    exclude_keys: set[str] | None = None,
    se_top: int = 32,
    fl_top: int = 16,
    out_top: int = 32,
    rrf_k: float = 10.0,
    use_fp16: bool = True,
) -> tuple[Path, dict]:
    """Build V4-clean Union RAG hits (`SpecEmbed-ANN v1` top-32 + `FlashHybrid` top-16 -> top-`out_top`).

    Writes a `build_live_library`-compatible `(qid, mol_id, lib_row, sim)` parquet referencing
    `reference_root` (`data/library_gnps` 404k), strictly enforcing `exclude_keys` (`v4_leak_check == 0`)
    and selecting polarity-matched `lib_row`s when available.
    """
    t0 = time.monotonic()
    idx_dir = Path(specembed_index_dir)
    emb_path = idx_dir / "embeddings.npy"
    keys_path = idx_dir / "keys.parquet"
    if not emb_path.is_file() or not keys_path.is_file():
        raise FileNotFoundError(f"SpecEmbed library cache missing embeddings.npy or keys.parquet in {idx_dir}")

    keys_df = pl.read_parquet(keys_path)
    lib_keys = keys_df["key"].to_list()
    lib_mol_ids = keys_df["mol_id"].to_numpy().astype(np.int64)
    lib_rep_rows = keys_df["rep_lib_row"].to_numpy().astype(np.int64)
    lib_pos_rows = (
        keys_df["pos_lib_row"].to_numpy().astype(np.int64)
        if "pos_lib_row" in keys_df.columns
        else lib_rep_rows
    )
    lib_neg_rows = (
        keys_df["neg_lib_row"].to_numpy().astype(np.int64)
        if "neg_lib_row" in keys_df.columns
        else lib_rep_rows
    )
    key_to_idx = {k: i for i, k in enumerate(lib_keys)}
    excl = set(exclude_keys) if exclude_keys else set()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, model_meta = load_specembed_checkpoint(specembed_ckpt, device)
    validate_specembed_index_compatibility(idx_dir, se_ckpt_path=specembed_ckpt, se_model_meta=model_meta)
    z_q, qids, q_is_neg_only = encode_query_bags_specembed(
        model, pack_queries, query_store, device, use_fp16=use_fp16
    )
    del model

    emb_mm = np.load(emb_path, mmap_mode="r")
    if emb_mm.shape[0] != len(lib_keys):
        raise ValueError(
            f"SpecEmbed cache mismatch: embeddings rows {emb_mm.shape[0]} != keys.parquet {len(lib_keys)}"
        )
    if emb_mm.ndim != 2 or int(emb_mm.shape[1]) != int(model_meta["d_model"]):
        raise ValueError(
            f"SpecEmbed cache dim mismatch: embeddings shape {tuple(emb_mm.shape)}, "
            f"encoder d_model={int(model_meta['d_model'])}"
        )
    search_dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    z_q_s = z_q.to(device=device, dtype=search_dtype)
    # Apply `exclude_keys` BEFORE top-K ranking so excluded donors can never consume top-K slots.
    if excl:
        keep_lib_idx = np.array([i for i, lk in enumerate(lib_keys) if lk not in excl], dtype=np.int64)
    else:
        keep_lib_idx = np.arange(len(lib_keys), dtype=np.int64)
    if len(keep_lib_idx) > 0:
        z_lib = torch.from_numpy(np.array(emb_mm[keep_lib_idx], dtype=np.float16, copy=True)).to(
            device=device, dtype=search_dtype
        )
        overfetch = min(max(se_top * 2, 64), z_lib.shape[0])
        se_idx_sub, se_sims = search_specembed_ann(z_q_s, z_lib, top_k=overfetch)
        se_idx = keep_lib_idx[se_idx_sub]
        del z_lib
    else:
        se_idx = np.zeros((len(qids), 0), dtype=np.int64)
        se_sims = np.zeros((len(qids), 0), dtype=np.float32)
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    del z_q, z_q_s
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load optional FlashHybrid hits and map mol_id -> key in reference_root
    fl_by_qid: dict[int, tuple[list[str], list[float]]] = {}
    fl_raw_rows = 0
    fl_mapped_rows = 0
    if flash_hits is not None and Path(flash_hits).is_file():
        fh_df = pl.read_parquet(flash_hits, columns=["qid", "mol_id", "sim"]).with_columns(
            pl.col("qid").cast(pl.Int64),
            pl.col("mol_id").cast(pl.Int64),
            pl.col("sim").cast(pl.Float64),
        )
        fl_raw_rows = fh_df.height
        fl_ref = Path(flash_reference_root) if flash_reference_root is not None else Path(reference_root)
        fl_struct_p = fl_ref / "structures.parquet"
        fl_struct = pl.read_parquet(fl_struct_p, columns=["mol_id", "key"]).with_columns(
            pl.col("mol_id").cast(pl.Int64), pl.col("key").cast(pl.String)
        )
        fh_k = (
            fh_df.filter(pl.col("sim").is_finite() & (pl.col("sim") > 0.0))
            .join(fl_struct, on="mol_id", how="inner")
            .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
        )
        if excl:
            fh_k = fh_k.filter(~pl.col("key").is_in(pl.Series(sorted(excl), dtype=pl.String).implode()))
        fh_k = fh_k.sort(["qid", "sim"], descending=[False, True]).unique(
            ["qid", "key"], keep="first", maintain_order=True
        )
        for q_key, grp in fh_k.group_by("qid", maintain_order=True):
            qid_i = int(q_key[0])
            fk_list: list[str] = []
            fs_list: list[float] = []
            for k_str, s_val in zip(grp["key"].to_list(), grp["sim"].to_list(), strict=True):
                if k_str in excl or k_str not in key_to_idx:
                    continue
                fk_list.append(k_str)
                fs_list.append(float(s_val))
                if len(fk_list) >= fl_top:
                    break
            if fk_list:
                fl_by_qid[qid_i] = (fk_list, fs_list)
                fl_mapped_rows += len(fk_list)

    # Merge SpecEmbed top-se_top + FlashHybrid top-fl_top via RRF into top-out_top unique keys per query
    out_qids: list[int] = []
    out_mol_ids: list[int] = []
    out_lib_rows: list[int] = []
    out_sims: list[float] = []
    out_keys: list[str] = []

    n_se_only = 0
    n_fl_only = 0
    n_both = 0
    for i in range(len(qids)):
        qid_i = int(qids[i])
        neg_only = bool(q_is_neg_only[i])

        se_k: list[str] = []
        se_s: list[float] = []
        for idx_l, s_val in zip(se_idx[i].tolist(), se_sims[i].tolist(), strict=True):
            lk = lib_keys[idx_l]
            if lk in excl:
                continue
            se_k.append(lk)
            se_s.append(float(s_val))
            if len(se_k) >= se_top:
                break

        fl_k, fl_s = fl_by_qid.get(qid_i, ([], []))
        se_set = set(se_k)
        fl_set = set(fl_k)

        scores: dict[str, float] = {}
        for r, (k, s) in enumerate(zip(se_k, se_s, strict=True)):
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + r + 1.0) + 0.15 * max(0.0, s)
        for r, (k, s) in enumerate(zip(fl_k, fl_s, strict=True)):
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + r + 1.0) + 0.15 * max(0.0, s)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:out_top]
        seen_mols: set[int] = set()
        for k, sc in ranked:
            li = key_to_idx[k]
            mid = int(lib_mol_ids[li])
            if mid in seen_mols:
                continue
            seen_mols.add(mid)
            if neg_only and lib_neg_rows[li] >= 0:
                lrow = int(lib_neg_rows[li])
            elif (not neg_only) and lib_pos_rows[li] >= 0:
                lrow = int(lib_pos_rows[li])
            else:
                lrow = int(lib_rep_rows[li])
            # Strictly positive finite score in (0, 0.999] preserving exact RRF rank order
            sim_val = float(min(0.999, max(1e-4, sc * 2.0)))
            out_qids.append(qid_i)
            out_mol_ids.append(mid)
            out_lib_rows.append(lrow)
            out_sims.append(sim_val)
            out_keys.append(k)
            in_se = k in se_set
            in_fl = k in fl_set
            if in_se and in_fl:
                n_both += 1
            elif in_se:
                n_se_only += 1
            else:
                n_fl_only += 1

    # Hard V4 embargo invariant check
    n_leak = sum(1 for k in out_keys if k in excl)
    if n_leak > 0:
        raise RuntimeError(f"Union RAG embargo violation: {n_leak} excluded keys leaked")

    hits_df = pl.DataFrame(
        {
            "qid": pl.Series(out_qids, dtype=pl.Int64),
            "mol_id": pl.Series(out_mol_ids, dtype=pl.Int64),
            "lib_row": pl.Series(out_lib_rows, dtype=pl.Int64),
            "sim": pl.Series(out_sims, dtype=pl.Float64),
        }
    )
    out_hits_path.parent.mkdir(parents=True, exist_ok=True)
    hits_df.write_parquet(out_hits_path)

    stats = {
        "model": model_meta,
        "lib_keys": len(lib_keys),
        "queries": len(qids),
        "se_top": int(se_top),
        "fl_top": int(fl_top),
        "out_top": int(out_top),
        "flash_raw_rows": int(fl_raw_rows),
        "flash_mapped_rows": int(fl_mapped_rows),
        "hits_written": int(hits_df.height),
        "n_se_only": int(n_se_only),
        "n_fl_only": int(n_fl_only),
        "n_both": int(n_both),
        "v4_leak_check": int(n_leak),
        "peak_vram_gib": peak_vram_gib,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    return out_hits_path, stats
