"""SpecEmbed-ANN v1: Tanimoto-Supervised Multi-Scan / Single-Scan Spectral Analog Encoder.

Replaces `FlashEntropySearch` (`_clean` 82.7% peak loss, fixed 0.02 Da tolerance, 0% cross-polarity)
with a lightweight (~4M param), `torch.compile`-friendly 4L Transformer + 2-slot PMA encoder reading
`SpecDenoise ABC` peaks (`m/z`, `neutral_loss = pmz - mz`, `log_int`, `rel_int`, `is_precursor`,
`adduct_emb`, `polarity_emb`, `neutral_mass`) and producing L2-normalized `256-d` embeddings `z`
whose cosine similarity directly approximates Morgan2-2048 Tanimoto similarity.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.chem import parse_adduct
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
