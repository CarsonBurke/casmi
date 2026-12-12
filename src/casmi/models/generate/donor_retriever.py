"""Self-supervised Conjugate-MS2 -> Free-Donor Cross-Modal Dual-Encoder Retriever.

Maps a conjugate molecule's multi-scan MS/MS spectrum ``S`` directly into the chemical
structure space of its free hydrolyzed / de-tailored donor halves:

  - ``z_whole``: whole-molecule structure embedding (auxiliary dense grounding across all molecules)
  - ``z_elec``:  electrophile / acyl / glycosyl donor structure ``E`` in ``M = E + N - H2O``
  - ``z_nuc``:   nucleophile / aglycone / core / amine / alcohol structure ``N`` (and L1 cores)

Because the right tower ``DonorMolEncoder`` encodes donor *structure* (cached Morgan2-2048
fingerprints + exact formula counts + exact mass + reactive role bitmask) rather than donor
MS/MS spectra, it retrieves and reranks ALL 1.94M donors in ``ModularNPIndex`` — including
the ~80% of valid free NP cores & building blocks that have NO reference MS/MS spectrum.

Zero NIST, zero third-party weights, zero ``pc_sids``, strictly V4-clean training.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.generate.modular_np import (
    PROTON,
    QueryScan,
    _merge_query_scans,
)

# 7 reactive role bits from casmi.generate.modular_np (bits 0..6)
N_ROLE_BITS = 7
N_ELEMENTS = 16
FP_N_BYTES = 256  # 2048 Morgan2 bits packed into 256 uint8 bytes


@dataclass(frozen=True)
class DonorRetrieverConfig:
    """Architecture configuration for ``ConjugateDonorRetriever`` (~5.0M params)."""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ffn_mult: int = 4
    max_peaks: int = 128
    n_freq_peak: int = 32
    n_freq_mol: int = 16
    mol_hidden: int = 512
    mol_blocks: int = 3
    fp_bits: int = 2048
    n_elem: int = N_ELEMENTS
    n_roles: int = N_ROLE_BITS
    dropout: float = 0.05
    init_temp: float = 0.07

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> DonorRetrieverConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def pack_query_scans_for_retriever(
    scans: Sequence[QueryScan],
    neutral_mass: float,
    *,
    max_peaks: int = 128,
) -> dict[str, np.ndarray]:
    """Convert a query's ``QueryScan`` bag into fixed-length arrays for ``ConjugateSpecEncoder``.

    Merges scans per polarity (positive ``+1`` and negative ``-1``) and balances peak budget
    across both polarities when dual-polarity data are present.
    """
    p_mz = np.zeros(max_peaks, dtype=np.float32)
    p_nl = np.zeros(max_peaks, dtype=np.float32)
    p_int = np.zeros(max_peaks, dtype=np.float32)
    p_pol = np.zeros(max_peaks, dtype=np.int64)
    p_mask = np.zeros(max_peaks, dtype=np.bool_)

    pol_entries: list[tuple[int, np.ndarray, np.ndarray, float]] = []
    for pol in (1, -1):
        mz, rel, _ = _merge_query_scans(scans, pol)
        if len(mz) == 0:
            continue
        if neutral_mass > 0.0:
            ref_pmz = float(neutral_mass) + (PROTON if pol > 0 else -PROTON)
        else:
            pmzs = [float(s.precursor_mz) for s in scans if s.polarity == pol and s.precursor_mz > 0.0]
            ref_pmz = float(np.median(pmzs)) if pmzs else float(mz.max())
        pol_entries.append((pol, mz, rel, ref_pmz))

    if not pol_entries:
        return {
            "p_mz": p_mz,
            "p_nl": p_nl,
            "p_int": p_int,
            "p_pol": p_pol,
            "p_mask": p_mask,
            "neutral_mass": np.float32(max(0.0, float(neutral_mass))),
        }

    # Estimate neutral mass if not provided
    est_mass = float(neutral_mass)
    if est_mass <= 0.0:
        pol0, _, _, rpmz0 = pol_entries[0]
        est_mass = max(0.0, rpmz0 - (PROTON if pol0 > 0 else -PROTON))

    # Allocate peak slots fairly across polarities (with spillover if one side has fewer peaks)
    if len(pol_entries) == 1:
        caps = [max_peaks]
    else:
        n0, n1 = len(pol_entries[0][1]), len(pol_entries[1][1])
        half = max_peaks // 2
        if n0 < half:
            caps = [n0, max_peaks - n0]
        elif n1 < half:
            caps = [max_peaks - n1, n1]
        else:
            caps = [half, max_peaks - half]

    pos = 0
    for (pol, mz, rel, ref_pmz), cap in zip(pol_entries, caps, strict=True):
        if len(mz) > cap:
            top = np.argpartition(rel, -cap)[-cap:]
            top = top[np.argsort(-rel[top])]
            mz_k = mz[top].astype(np.float32, copy=False)
            rel_k = rel[top].astype(np.float32, copy=False)
        else:
            order = np.argsort(-rel)
            mz_k = mz[order].astype(np.float32, copy=False)
            rel_k = rel[order].astype(np.float32, copy=False)
        k = len(mz_k)
        p_mz[pos : pos + k] = mz_k
        p_nl[pos : pos + k] = np.clip(ref_pmz - mz_k, -1.0, 2000.0)
        p_int[pos : pos + k] = np.clip(rel_k, 0.0, 1.0)
        p_pol[pos : pos + k] = 1 if pol > 0 else 2
        p_mask[pos : pos + k] = True
        pos += k

    return {
        "p_mz": p_mz,
        "p_nl": p_nl,
        "p_int": p_int,
        "p_pol": p_pol,
        "p_mask": p_mask,
        "neutral_mass": np.float32(est_mass),
    }


class SinusoidalMassEncoder(nn.Module):
    """Multi-scale sinusoidal encoder spanning 0.02 Da (mass defect) to 1000 Da."""

    def __init__(self, n_freq: int = 32, min_period: float = 0.02, max_period: float = 1000.0) -> None:
        super().__init__()
        freqs = torch.exp(
            torch.linspace(math.log(2.0 * math.pi / max_period), math.log(2.0 * math.pi / min_period), n_freq)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = x.unsqueeze(-1).float() * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(x.dtype)


class _TransformerBlock(nn.Module):
    """Pre-Norm Transformer block using fused SDPA (``bf16`` + ``torch.compile`` friendly)."""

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

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + F.dropout(self.proj(y), p=dp, training=self.training)
        h2 = self.fc2(F.gelu(self.fc1(self.norm2(x))))
        x = x + F.dropout(h2, p=dp, training=self.training)
        return x


class _MultiRolePMA(nn.Module):
    """3-query Multi-Head Attention Pooling producing ``(whole, elec, nuc)`` embeddings."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.queries = nn.Parameter(torch.randn(1, 3, d_model) * (d_model**-0.5))
        self.norm_kv = nn.LayerNorm(d_model)
        self.kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(3)
            ]
        )
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, T, D), valid_mask: (B, T) bool (True = keep)
        b, t, d = x.shape
        q = self.queries.expand(b, -1, -1).view(b, 3, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(self.norm_kv(x)).view(b, t, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        # attn_mask: (B, 1, 3, T) bool True = attend
        am = valid_mask[:, None, None, :].expand(b, 1, 3, t)
        dp = self.dropout if self.training else 0.0
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=dp)
        pooled = pooled.transpose(1, 2).contiguous().view(b, 3, d)
        pooled = self.norm_out(self.proj(pooled))
        z_whole = F.normalize(self.heads[0](pooled[:, 0]).float(), dim=-1)
        z_elec = F.normalize(self.heads[1](pooled[:, 1]).float(), dim=-1)
        z_nuc = F.normalize(self.heads[2](pooled[:, 2]).float(), dim=-1)
        return z_whole, z_elec, z_nuc


class ConjugateSpecEncoder(nn.Module):
    """Multi-scan PeakTransformer mapping conjugate MS/MS -> ``(z_whole, z_elec, z_nuc)``."""

    def __init__(self, cfg: DonorRetrieverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mz_enc = SinusoidalMassEncoder(cfg.n_freq_peak)
        self.nl_enc = SinusoidalMassEncoder(cfg.n_freq_peak)
        self.mass_enc = SinusoidalMassEncoder(cfg.n_freq_peak)
        self.pol_emb = nn.Embedding(3, 16, padding_idx=0)
        peak_in = 4 * cfg.n_freq_peak + 5 + 16
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        cls_in = 2 * cfg.n_freq_peak + 4
        self.cls_proj = nn.Sequential(
            nn.Linear(cls_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.pma = _MultiRolePMA(cfg.d_model, cfg.n_heads, cfg.dropout)

    def forward(
        self,
        p_mz: torch.Tensor,
        p_nl: torch.Tensor,
        p_int: torch.Tensor,
        p_pol: torch.Tensor,
        p_mask: torch.Tensor,
        neutral_mass: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, p_len = p_mz.shape
        nm = neutral_mass.clamp(min=0.0)
        nm_denom = nm.clamp(min=50.0).unsqueeze(-1)
        is_prec = (p_nl.abs() <= 1.5).to(p_mz.dtype)
        p_int_c = p_int.clamp(min=0.0)
        scalar = torch.stack(
            [
                torch.log1p(100.0 * p_int_c),
                torch.sqrt(p_int_c + 1e-8),
                p_int_c,
                (p_mz / nm_denom).clamp(0.0, 2.0),
                is_prec,
            ],
            dim=-1,
        )
        peak_feat = torch.cat(
            [
                self.mz_enc(p_mz),
                self.nl_enc(p_nl.clamp(-1.0, 2000.0)),
                scalar,
                self.pol_emb(p_pol.clamp(0, 2)),
            ],
            dim=-1,
        )
        peak_tok = self.peak_proj(peak_feat)

        has_pos = ((p_pol == 1) & p_mask).any(dim=-1).to(p_mz.dtype)
        has_neg = ((p_pol == 2) & p_mask).any(dim=-1).to(p_mz.dtype)
        n_valid = p_mask.sum(dim=-1).to(p_mz.dtype)
        cls_feat = torch.cat(
            [
                self.mass_enc(nm),
                torch.stack([has_pos, has_neg, torch.log1p(n_valid) / 5.0, (nm / 500.0).clamp(0.0, 4.0)], dim=-1),
            ],
            dim=-1,
        )
        cls_tok = self.cls_proj(cls_feat).unsqueeze(1)  # (B, 1, D)

        x = torch.cat([cls_tok, peak_tok], dim=1)  # (B, 1+P, D)
        cls_mask = torch.ones((b, 1), dtype=torch.bool, device=p_mask.device)
        valid = torch.cat([cls_mask, p_mask], dim=1)  # (B, 1+P)
        # Key-padding attention mask: (B, 1, 1, 1+P) broadcast over query tokens
        attn_mask = valid[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, attn_mask)
        return self.pma(x, valid)


class _ResMLPBlock(nn.Module):
    """Pre-Norm Residual MLP block for the donor structure tower."""

    def __init__(self, d_hid: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_hid)
        self.fc1 = nn.Linear(d_hid, d_hid * 2)
        self.fc2 = nn.Linear(d_hid * 2, d_hid)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dp = self.dropout if self.training else 0.0
        h = self.fc2(F.dropout(F.silu(self.fc1(self.norm(x))), p=dp, training=self.training))
        return x + F.dropout(h, p=dp, training=self.training)


class DonorMolEncoder(nn.Module):
    """Fast structure encoder mapping packed Morgan2-2048 + formula + mass + roles -> ``R^d_model``."""

    def __init__(self, cfg: DonorRetrieverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mass_enc = SinusoidalMassEncoder(cfg.n_freq_mol)
        self.register_buffer("_bit_shifts", torch.arange(7, -1, -1, dtype=torch.uint8), persistent=False)
        self.register_buffer("_role_shifts", torch.arange(cfg.n_roles, dtype=torch.int32), persistent=False)
        mol_in = cfg.fp_bits + 2 * cfg.n_elem + 2 * cfg.n_freq_mol + 1 + cfg.n_roles
        self.in_proj = nn.Sequential(
            nn.Linear(mol_in, cfg.mol_hidden),
            nn.LayerNorm(cfg.mol_hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_ResMLPBlock(cfg.mol_hidden, cfg.dropout) for _ in range(cfg.mol_blocks)])
        self.out_norm = nn.LayerNorm(cfg.mol_hidden)
        self.out_proj = nn.Linear(cfg.mol_hidden, cfg.d_model)

    def unpack_fp(self, fp_u8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # fp_u8: (..., 256) uint8 -> (..., 2048) float/bf16
        bits = (fp_u8.unsqueeze(-1) >> self._bit_shifts) & 1
        return bits.reshape(*fp_u8.shape[:-1], -1).to(dtype)

    def forward(
        self,
        fp_u8: torch.Tensor,
        formula_vec: torch.Tensor,
        mass: torch.Tensor,
        role_mask: torch.Tensor,
    ) -> torch.Tensor:
        target_dtype = self.out_proj.weight.dtype
        fp = self.unpack_fp(fp_u8, target_dtype)
        fv = formula_vec.to(target_dtype)
        fv_log = torch.log1p(fv.clamp(min=0.0))
        fv_frac = fv / fv.sum(dim=-1, keepdim=True).clamp(min=1.0)
        m_enc = self.mass_enc(mass.to(target_dtype))
        m_lin = (mass.to(target_dtype) / 500.0).clamp(0.0, 4.0).unsqueeze(-1)
        rb = ((role_mask.to(torch.int32).unsqueeze(-1) >> self._role_shifts) & 1).to(target_dtype)
        feat = torch.cat([fp, fv_log, fv_frac, m_enc, m_lin, rb], dim=-1)
        h = self.in_proj(feat)
        for blk in self.blocks:
            h = blk(h)
        return F.normalize(self.out_proj(self.out_norm(h)).float(), dim=-1)


class ConjugateDonorRetriever(nn.Module):
    """Dual-encoder retrieving free hydrolyzed cores/electrophiles/nucleophiles from conjugate MS2."""

    def __init__(self, cfg: DonorRetrieverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec_enc = ConjugateSpecEncoder(cfg)
        self.mol_enc = DonorMolEncoder(cfg)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg.init_temp), dtype=torch.float32))

    def temperature_scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(math.log(2.0), math.log(100.0)).exp()

    @torch.inference_mode()
    def encode_query_scans(
        self,
        scans: Sequence[QueryScan],
        neutral_mass: float,
        *,
        device: torch.device | str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode one query's scans -> ``(z_whole, z_elec, z_nuc)`` float32 unit vectors ``(d_model,)``."""
        packed = pack_query_scans_for_retriever(scans, neutral_mass, max_peaks=self.cfg.max_peaks)
        dev = torch.device(device)
        z_w, z_e, z_n = self.spec_enc(
            torch.from_numpy(packed["p_mz"]).unsqueeze(0).to(dev),
            torch.from_numpy(packed["p_nl"]).unsqueeze(0).to(dev),
            torch.from_numpy(packed["p_int"]).unsqueeze(0).to(dev),
            torch.from_numpy(packed["p_pol"]).unsqueeze(0).to(dev),
            torch.from_numpy(packed["p_mask"]).unsqueeze(0).to(dev),
            torch.tensor([float(packed["neutral_mass"])], dtype=torch.float32, device=dev),
        )
        return (
            z_w[0].detach().cpu().numpy().astype(np.float32),
            z_e[0].detach().cpu().numpy().astype(np.float32),
            z_n[0].detach().cpu().numpy().astype(np.float32),
        )


def multi_positive_infonce(
    query_z: torch.Tensor,
    target_ids: torch.Tensor,
    pool_m: torch.Tensor,
    pool_ids: torch.Tensor,
    scale: torch.Tensor,
    *,
    valid_query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact multi-positive InfoNCE over a shared candidate pool ``pool_m`` (no false negatives!).

    Any candidate ``j`` in ``pool_ids`` equal to ``target_ids[i]`` is treated as a true positive,
    while all distinct valid structures (``pool_ids >= 0``) serve as negatives. Padded pool
    entries (``pool_ids < 0``) are masked out so static-shape ``torch.compile`` batches are exact.
    """
    logits = (query_z.float() @ pool_m.float().T) * scale.float()  # (B, P)
    valid_pool = pool_ids >= 0  # (P,)
    logits = logits.masked_fill(~valid_pool[None, :], -1e9)
    pos_mask = (target_ids[:, None] == pool_ids[None, :]) & valid_pool[None, :]  # (B, P)
    has_pos = pos_mask.any(dim=-1)
    if valid_query_mask is not None:
        has_pos = has_pos & valid_query_mask
    if not bool(has_pos.any()):
        return query_z.sum() * 0.0

    # log(sum_{j in pos} exp(s_ij)) - log(sum_{j in valid_pool} exp(s_ij))
    log_denom = torch.logsumexp(logits, dim=-1)
    pos_logits = logits.masked_fill(~pos_mask, -1e9)
    log_num = torch.logsumexp(pos_logits, dim=-1)
    per_q = -(log_num - log_denom)
    return per_q[has_pos].mean()


def load_donor_retriever(
    ckpt_path: Path | str,
    *,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> ConjugateDonorRetriever:
    """Load a trained ``ConjugateDonorRetriever`` checkpoint."""
    dev = torch.device(device)
    state = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    cfg = DonorRetrieverConfig.from_dict(state["config"])
    model = ConjugateDonorRetriever(cfg).to(dev).eval()
    weights = state.get("ema_model") if (use_ema and "ema_model" in state) else state["model"]
    # Strip optional torch.compile `_orig_mod.` prefix
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
    model.load_state_dict(cleaned, strict=True)
    return model


class DonorEmbeddingBank:
    """Mass-sorted FP16 structure embedding bank aligned to ``ModularNPIndex`` donors.

    Supports both:
      1. ``retrieve_top_k(z, max_mass, ...)`` — exact contiguous slice matvec ``emb[:hi] @ z``
         over all donors with ``mass <= max_mass`` (fast on both CPU and GPU).
      2. ``score_key(z, key)`` / ``score_keys(z, keys)`` — O(1) / O(k) reranking of formula-exact
         candidates in Lane 1 Path 1B and Lane 2 Partner Completion.
    """

    def __init__(
        self,
        keys: Sequence[str],
        masses: np.ndarray,
        embeddings_fp16: np.ndarray,
        role_masks: np.ndarray | None = None,
    ) -> None:
        n = len(keys)
        masses_arr = np.asarray(masses, dtype=np.float64)
        emb_arr = np.asarray(embeddings_fp16, dtype=np.float16)
        if emb_arr.shape[0] != n or masses_arr.shape[0] != n:
            raise ValueError("keys, masses, and embeddings must have identical row counts")
        # Ensure mass-sorted order for O(log N) contiguous prefix slicing
        if n > 1 and np.any(masses_arr[1:] < masses_arr[:-1]):
            order = np.argsort(masses_arr, kind="mergesort")
            self.keys = [str(keys[i]) for i in order.tolist()]
            self.masses = masses_arr[order]
            self.emb = np.ascontiguousarray(emb_arr[order])
            self.role_masks = (
                np.asarray(role_masks, dtype=np.int32)[order] if role_masks is not None else None
            )
        else:
            self.keys = [str(k) for k in keys]
            self.masses = masses_arr
            self.emb = emb_arr
            self.role_masks = np.asarray(role_masks, dtype=np.int32) if role_masks is not None else None

        self.key_to_row: dict[str, int] = {}
        self._extra_key_rows: dict[str, list[int]] = {}
        self._global_excl_cache: tuple[frozenset[str], np.ndarray] | None = None
        for i, k in enumerate(self.keys):
            if not k:
                continue
            if k not in self.key_to_row:
                self.key_to_row[k] = i
            else:
                self._extra_key_rows.setdefault(k, []).append(i)
        self.d_model = int(self.emb.shape[1]) if n > 0 else 256

    def excluded_row_indices(self, keys: set[str] | frozenset[str] | Sequence[str]) -> np.ndarray:
        """Return sorted unique bank row indices whose key is in ``keys`` (handles duplicate keys cleanly)."""
        if not keys or not self.keys:
            return np.empty(0, dtype=np.int64)
        if isinstance(keys, frozenset) and self._global_excl_cache is not None and self._global_excl_cache[0] == keys:
            return self._global_excl_cache[1]
        k2r = self.key_to_row
        extra = self._extra_key_rows
        rows: list[int] = []
        for k in keys:
            ks = str(k)
            r = k2r.get(ks)
            if r is None and len(ks) > 14:
                r = k2r.get(ks[:14])
                ks = ks[:14]
            if r is not None:
                rows.append(r)
                if extra and ks in extra:
                    rows.extend(extra[ks])
        arr = np.unique(np.asarray(rows, dtype=np.int64)) if rows else np.empty(0, dtype=np.int64)
        if isinstance(keys, frozenset):
            self._global_excl_cache = (keys, arr)
        return arr

    @classmethod
    def load(cls, bank_dir: Path | str) -> DonorEmbeddingBank:
        """Load memory-mapped FP16 donor embedding bank from ``bank_dir``."""
        d = Path(bank_dir)
        keys = np.load(d / "keys.npy", allow_pickle=False).astype(str).tolist()
        masses = np.load(d / "masses.npy")
        emb = np.load(d / "embeddings_fp16.npy", mmap_mode="r")
        rm_path = d / "role_masks.npy"
        rm = np.load(rm_path) if rm_path.is_file() else None
        return cls(keys=keys, masses=masses, embeddings_fp16=emb, role_masks=rm)

    def save(self, bank_dir: Path | str) -> None:
        d = Path(bank_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "keys.npy", np.asarray(self.keys, dtype="U14"))
        np.save(d / "masses.npy", self.masses.astype(np.float64))
        np.save(d / "embeddings_fp16.npy", np.asarray(self.emb, dtype=np.float16))
        if self.role_masks is not None:
            np.save(d / "role_masks.npy", self.role_masks.astype(np.int32))

    def score_key(self, z_vec: np.ndarray, key: str) -> float:
        """Cosine similarity between query vector ``z_vec`` and donor ``key`` (0.0 if absent)."""
        row = self.key_to_row.get(key)
        if row is None:
            return 0.0
        return float(np.dot(self.emb[row].astype(np.float32, copy=False), z_vec))

    def score_keys(self, z_vec: np.ndarray, keys: Sequence[str]) -> np.ndarray:
        """Vectorized cosine similarity for a small list of candidate keys."""
        out = np.zeros(len(keys), dtype=np.float32)
        rows: list[int] = []
        pos: list[int] = []
        for i, k in enumerate(keys):
            r = self.key_to_row.get(k)
            if r is not None:
                rows.append(r)
                pos.append(i)
        if rows:
            sub = self.emb[rows].astype(np.float32, copy=False)
            out[pos] = sub @ z_vec.astype(np.float32, copy=False)
        return out

    def retrieve_top_k(
        self,
        z_vec: np.ndarray,
        *,
        max_mass: float,
        min_mass: float = 32.0,
        exclude_keys: set[str] | frozenset[str] = frozenset(),
        global_exclude_keys: frozenset[str] = frozenset(),
        top_k: int = 64,
        role_any_mask: int = 0,
        chunk_rows: int = 131072,
    ) -> list[tuple[str, float]]:
        """Retrieve top-K donors with ``min_mass <= mass <= max_mass`` by exact cosine similarity.

        Uses chunked float32 dot products over the contiguous mass slice ``[lo:hi]`` to keep
        peak temporary RAM under ~128 MB even for a 2M-row bank on CPU.
        """
        if len(self.keys) == 0 or max_mass <= min_mass or int(top_k) <= 0:
            return []
        lo = int(np.searchsorted(self.masses, min_mass, side="left"))
        hi = int(np.searchsorted(self.masses, max_mass, side="right"))
        if hi <= lo:
            return []

        g_excl_rows = self.excluded_row_indices(global_exclude_keys) if global_exclude_keys else np.empty(0, dtype=np.int64)
        q_excl_rows = self.excluded_row_indices(exclude_keys) if exclude_keys else np.empty(0, dtype=np.int64)
        if len(g_excl_rows) > 0:
            g_lo = int(np.searchsorted(g_excl_rows, lo, side="left"))
            g_hi = int(np.searchsorted(g_excl_rows, hi, side="left"))
            g_excl_slice = g_excl_rows[g_lo:g_hi]
        else:
            g_excl_slice = g_excl_rows
        if len(q_excl_rows) > 0:
            q_lo = int(np.searchsorted(q_excl_rows, lo, side="left"))
            q_hi = int(np.searchsorted(q_excl_rows, hi, side="left"))
            q_excl_slice = q_excl_rows[q_lo:q_hi]
        else:
            q_excl_slice = q_excl_rows

        z32 = np.asarray(z_vec, dtype=np.float32)
        k_buf = min(hi - lo, int(top_k))
        best_rows: np.ndarray = np.empty(0, dtype=np.int64)
        best_scs: np.ndarray = np.empty(0, dtype=np.float32)

        for start in range(lo, hi, chunk_rows):
            end = min(start + chunk_rows, hi)
            sub_e = np.asarray(self.emb[start:end], dtype=np.float32)
            sc = sub_e @ z32
            if role_any_mask and self.role_masks is not None:
                ok_role = (self.role_masks[start:end] & role_any_mask) != 0
                sc = np.where(ok_role, sc, -2.0)
            # Filter excluded donors BEFORE bounded Top-K so excluded donors can NEVER crowd out eligible donors!
            if len(g_excl_slice) > 0:
                c_lo = int(np.searchsorted(g_excl_slice, start, side="left"))
                c_hi = int(np.searchsorted(g_excl_slice, end, side="left"))
                if c_hi > c_lo:
                    sc[g_excl_slice[c_lo:c_hi] - start] = -2.0
            if len(q_excl_slice) > 0:
                c_lo = int(np.searchsorted(q_excl_slice, start, side="left"))
                c_hi = int(np.searchsorted(q_excl_slice, end, side="left"))
                if c_hi > c_lo:
                    sc[q_excl_slice[c_lo:c_hi] - start] = -2.0
            n_c = end - start
            take = min(n_c, k_buf)
            if n_c > take:
                idx = np.argpartition(sc, -take)[-take:]
                c_rows = start + idx.astype(np.int64)
                c_scs = sc[idx]
            else:
                c_rows = np.arange(start, end, dtype=np.int64)
                c_scs = sc
            if len(best_rows) == 0:
                best_rows, best_scs = c_rows, c_scs
            else:
                comb_rows = np.concatenate([best_rows, c_rows])
                comb_scs = np.concatenate([best_scs, c_scs])
                if len(comb_scs) > k_buf:
                    idx2 = np.argpartition(comb_scs, -k_buf)[-k_buf:]
                    best_rows = comb_rows[idx2]
                    best_scs = comb_scs[idx2]
                else:
                    best_rows, best_scs = comb_rows, comb_scs

        if len(best_rows) == 0:
            return []
        order = np.argsort(-best_scs, kind="mergesort")
        out: list[tuple[str, float]] = []
        for oi in order.tolist():
            sc_val = float(best_scs[oi])
            if sc_val <= -1.5:
                continue
            k = self.keys[int(best_rows[oi])]
            if (exclude_keys and k in exclude_keys) or (global_exclude_keys and k in global_exclude_keys):
                continue
            out.append((k, sc_val))
            if len(out) >= top_k:
                break
        return out
