"""Fast contiguous-mmap Spec2FP-v4 window scorer and Hybrid Union k=256 selector.

Provides:
  - Weight-exact ``Spec2FPv4Retriever`` + ``load_spec2fp_v4_checkpoint(..., strict=True)``
  - ``Spec2FPv4WindowScorer``:
      * Batch-encodes ``CleanQueryBag`` scans into ``QuerySpec2FPEncoding(z_spec, z_rank)``
      * Scores an entire contiguous ±20 ppm slice of ``casmi-isomers-morgan2/fp.npy``
        (``[M, 32] uint64``, big-endian 2048-bit Morgan2) with ZERO 4096 pre-cap via a
        sparse active-bit Numba kernel on CPU (0 extra temp RAM, ~3-5 ms/q across 8 workers)
        or chunked GPU matmul on CUDA (< 1 ms/q on T4/5090).
      * Scores any C3 candidate list from RDKit Morgan2 FPs for 100.0% ``s_ret`` coverage.
  - ``hybrid_union_select``:
      * Forms ``Top-128 Curated-First ∪ Top-128 Spec2FP-v4 (s_ret + 0.5*a1_prior_norm)``,
        deduplicated and padded up to ``max_db_candidates`` (256), with explicit fail-closed
        C3 truth exclusion BEFORE Top-128 selection.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit as _numba_njit
except Exception:  # pragma: no cover - optional fallback when numba is absent
    _numba_njit = None

DEFAULT_SPEC2FP_V4_CKPT = Path("runs/spec2fp_v4_jointcov/spec2fp_v4_final.pt")

_SPEC2FP_V4_ADDUCTS: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)
_SPEC2FP_V4_ADDUCT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(_SPEC2FP_V4_ADDUCTS)}
_SPEC2FP_V4_UNK_ADDUCT_ID: int = len(_SPEC2FP_V4_ADDUCTS)  # 22: dedicated UNK slot in 32-entry adduct_emb (never 0=[M+2Na-H]+)
_SPEC2FP_V4_DOMAIN_TO_ID: dict[str, int] = {
    "timstof": 0,
    "qtof": 1,
    "orbitrap": 2,
    "itft": 3,
    "iontrap": 4,
    "qqq": 5,
    "unknown": 6,
}

_C13_DM = 1.003354835
_C13_2_DM = 2.006709670
_CL37_S34_DM = 1.99704991
_SPEC2FP_V4_NB_LOGIT_CLAMP = 9.21
_SPEC2FP_V4_TAU_MIN = 1.0
_SPEC2FP_V4_TAU_MAX = 50.0
_SPEC2FP_V4_ALPHA_NB_MAX = 10.0
_BIG_ENDIAN_SHIFTS = (7, 6, 5, 4, 3, 2, 1, 0)
_LOG_SIGMA_MIN = -3.0
_LOG_SIGMA_MAX = 3.0


def map_spec2fp_v4_adduct_id(adduct: str) -> int:
    """Map normalized adduct string to ``Spec2FP-v4`` ``adduct_id`` (unknown -> dedicated UNK id 22)."""
    return _SPEC2FP_V4_ADDUCT_TO_ID.get(str(adduct or "").strip(), _SPEC2FP_V4_UNK_ADDUCT_ID)


def map_spec2fp_v4_domain_id(instrument_type: str) -> int:
    """Map instrument/domain string to ``Spec2FP-v4`` ``domain_id`` (``timstof=0 .. unknown=6``)."""
    s = str(instrument_type or "").strip().lower()
    if s in _SPEC2FP_V4_DOMAIN_TO_ID:
        return _SPEC2FP_V4_DOMAIN_TO_ID[s]
    if "tims" in s:
        return 0
    if "qtof" in s or "tof" in s:
        return 1
    if "orbitrap" in s or "orbi" in s:
        return 2
    if "itft" in s or "ft-icr" in s or "fticr" in s:
        return 3
    if "iontrap" in s or "ion trap" in s or s == "it":
        return 4
    if "qqq" in s or "triple" in s:
        return 5
    return 6


def _extract_spec2fp_v4_isotope_features(
    peak_mz: np.ndarray,
    peak_rel_int: np.ndarray,
    precursor_mz: float,
    *,
    n_scans: int = 1,
    n_peaks_total: int = 0,
    tol_da: float = 0.015,
) -> np.ndarray:
    """Exact parity with ``Spec2FP-v4`` ``extract_isotope_features`` (``(8,) float32``)."""
    out = np.zeros(8, dtype=np.float32)
    pmz = float(precursor_mz) if math.isfinite(float(precursor_mz)) else 0.0
    out[5] = np.float32(np.clip(pmz / 1000.0, 0.0, 5.0))
    out[6] = np.float32(min(max(int(n_scans), 1), 8) / 8.0)
    out[7] = np.float32(math.log1p(max(int(n_peaks_total), len(peak_mz))) / 5.0)
    if pmz <= 10.0 or len(peak_mz) == 0:
        return out

    mz = np.asarray(peak_mz, dtype=np.float64)
    w = np.asarray(peak_rel_int, dtype=np.float64)
    dm = mz - pmz

    m0_mask = np.abs(dm) <= tol_da
    m1_mask = np.abs(dm - _C13_DM) <= tol_da
    m2c_mask = np.abs(dm - _C13_2_DM) <= tol_da
    m2h_mask = np.abs(dm - _CL37_S34_DM) <= 0.008

    m0_int = float(w[m0_mask].max()) if np.any(m0_mask) else 0.0
    m1_int = float(w[m1_mask].max()) if np.any(m1_mask) else 0.0
    m2c_int = float(w[m2c_mask].max()) if np.any(m2c_mask) else 0.0
    m2h_int = float(w[m2h_mask].max()) if np.any(m2h_mask) else 0.0

    denom = m0_int if m0_int > 1e-6 else max(float(w.max()), 1e-6)
    if m0_int > 1e-6:
        out[3] = 1.0
    if m1_int > 0.0 or m2c_int > 0.0 or m2h_int > 0.0:
        out[4] = 1.0
    out[0] = np.float32(min(m1_int / denom, 2.0))
    out[1] = np.float32(min(m2c_int / denom, 2.0))
    out[2] = np.float32(min(m2h_int / denom, 2.0))
    return out


class _Spec2FPv4SinusoidalMassEncoder(nn.Module):
    def __init__(self, n_freqs: int, min_period: float, max_period: float) -> None:
        super().__init__()
        self.n_freqs = int(n_freqs)
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), self.n_freqs))
        self.register_buffer("omega", ((2.0 * math.pi) / periods).float(), persistent=True)

    @property
    def out_dim(self) -> int:
        return self.n_freqs * 2 + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        ang = xf.unsqueeze(-1) * self.omega
        scaled = (xf / 1000.0).clamp(-5.0, 5.0).unsqueeze(-1)
        return torch.cat([torch.sin(ang), torch.cos(ang), scaled], dim=-1)


class _Spec2FPv4PreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(self.dropout)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(d_ff))
        self.ff2 = nn.Linear(int(d_ff), self.d_model)
        self.ff_drop = nn.Dropout(self.dropout)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_valid_mask[:, None, None, :], dropout_p=0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, seq_len, d)
        x = x + self.resid_drop(self.out_proj(attn_out))
        return x + self.ff_drop(self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh")))


class _Spec2FPv4MultiQueryPool(nn.Module):
    def __init__(self, d_model: int, n_queries: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_queries = int(n_queries)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.ln = nn.LayerNorm(self.d_model)
        self.queries = nn.Parameter(torch.randn(1, self.n_queries, self.d_model) * (self.d_model**-0.5))
        self.kv = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        h = self.ln(x)
        q = self.queries.expand(b, -1, -1).view(b, self.n_queries, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.kv(h).view(b, seq_len, 2, self.n_heads, self.d_head)
        k, v = kv.unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        pooled = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_valid_mask[:, None, None, :], is_causal=False
        )
        return self.out_proj(pooled.transpose(1, 2).contiguous().view(b, self.n_queries, d))


@dataclass(frozen=True)
class Spec2FPv4RetOut:
    fp_logits: torch.Tensor
    z_spec: torch.Tensor
    hetero_logits: torch.Tensor | None = None
    elem_mu: torch.Tensor | None = None
    elem_log_sigma: torch.Tensor | None = None


class Spec2FPv4Retriever(nn.Module):
    """Weight-exact ``Spec2FPv4JointCovModel`` (``strict=True`` parity with ``spec2fp_v4_final.pt``)."""

    def __init__(self, cfg_dict: dict[str, Any] | None = None) -> None:
        super().__init__()
        c = dict(cfg_dict or {})
        self.cfg = c
        d_model = int(c.get("d_model", 512))
        n_layers = int(c.get("n_layers", 8))
        n_heads = int(c.get("n_heads", 8))
        d_ff = int(c.get("d_ff", 2048))
        dropout = float(c.get("dropout", 0.1))
        s_max = int(c.get("s_max", 8))
        n_adducts = int(c.get("n_adducts", 32))
        n_instruments = int(c.get("n_instruments", 32))
        n_polarities = int(c.get("n_polarities", 4))
        n_mz_freqs = int(c.get("n_mz_freqs", 32))
        n_pool_queries = int(c.get("n_pool_queries", 4))
        d_head_hidden = int(c.get("d_head_hidden", 1024))
        d_aux_hidden = int(c.get("d_aux_hidden", 512))
        fp_bits = int(c.get("fp_bits", 2048))
        maccs_bits = int(c.get("maccs_bits", 167))
        n_hetero = int(c.get("n_hetero", 7))
        n_elem11 = int(c.get("n_elem11", 11))
        n_iso_feats = int(c.get("n_iso_feats", 8))
        d_joint = int(c.get("d_joint", 256))
        d_joint_hidden = int(c.get("d_joint_hidden", 1024))

        self.d_joint = d_joint
        self.fp_bits = fp_bits

        self.mz_enc = _Spec2FPv4SinusoidalMassEncoder(n_mz_freqs, 0.005, 2000.0)
        self.nl_enc = _Spec2FPv4SinusoidalMassEncoder(n_mz_freqs, 0.005, 2000.0)
        self.pmz_enc = _Spec2FPv4SinusoidalMassEncoder(n_mz_freqs // 2, 0.01, 2000.0)

        peak_cont_dim = self.mz_enc.out_dim + self.nl_enc.out_dim + self.pmz_enc.out_dim + 4
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_cont_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.adduct_emb = nn.Embedding(n_adducts, d_model)
        self.inst_emb = nn.Embedding(n_instruments, d_model)
        self.pol_emb = nn.Embedding(n_polarities, d_model)
        self.scan_emb = nn.Embedding(s_max, d_model)

        cls_in_dim = self.pmz_enc.out_dim + n_iso_feats
        self.cls_proj = nn.Sequential(
            nn.Linear(cls_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList(
            [_Spec2FPv4PreLNBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.pool = _Spec2FPv4MultiQueryPool(d_model, n_queries=n_pool_queries, n_heads=n_heads)

        head_in = (1 + n_pool_queries) * d_model
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_head_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_head_hidden, fp_bits),
        )
        self.elem_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_aux_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_aux_hidden, n_hetero + 2 * n_elem11),
        )
        self.maccs_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_aux_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_aux_hidden, maccs_bits),
        )
        self.log_rank_scale = nn.Parameter(torch.tensor(math.log(1.0 / 8.0), dtype=torch.float32))
        self.spec_proj = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_joint_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(d_joint_hidden, d_joint),
        )
        self.mol_m2_weight = nn.Parameter(torch.zeros(d_joint, fp_bits, dtype=torch.float32))
        self.mol_mc_weight = nn.Parameter(torch.zeros(d_joint, maccs_bits, dtype=torch.float32))
        self.mol_bias = nn.Parameter(torch.zeros(d_joint, dtype=torch.float32))
        self.log_tau_joint = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.raw_alpha_nb = nn.Parameter(torch.tensor(0.54132485, dtype=torch.float32))

    def tau_joint(self) -> torch.Tensor:
        return self.log_tau_joint.float().clamp(math.log(_SPEC2FP_V4_TAU_MIN), math.log(_SPEC2FP_V4_TAU_MAX)).exp()

    def alpha_nb(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_nb.float()).clamp(0.0, _SPEC2FP_V4_ALPHA_NB_MAX)

    def nb_scale(self) -> torch.Tensor:
        return self.log_rank_scale.float().clamp(math.log(0.02), math.log(1.0)).exp()

    def encode_mol_fp(self, cand_bits: torch.Tensor) -> torch.Tensor:
        u = F.linear(cand_bits.float(), self.mol_m2_weight.float(), self.mol_bias.float())
        return F.normalize(u, p=2, dim=-1, eps=1e-6)

    def forward_retrieval(self, batch: dict[str, torch.Tensor]) -> Spec2FPv4RetOut:
        peak_mz = batch["peak_mz"]
        precursor_mz = batch["precursor_mz"]
        rel_int = batch["rel_int"]
        log_int = batch["log_int"]
        peak_valid = batch["peak_valid"]
        scan_idx = batch["scan_idx"]
        adduct_id = batch["adduct_id"]
        ce_norm = batch["ce_norm"]
        has_ce = batch["has_ce"]
        instrument_id = batch["instrument_id"]
        polarity = batch["polarity"]
        bag_iso_feats = batch["bag_iso_feats"]

        b = peak_mz.shape[0]
        with torch.autocast(peak_mz.device.type, enabled=False):
            pmz_f = precursor_mz.float()
            mz_f = peak_mz.float()
            nl_f = (pmz_f - mz_f).clamp(-50.0, 2500.0)
            f_mz = self.mz_enc(mz_f)
            f_nl = self.nl_enc(nl_f)
            f_pmz = self.pmz_enc(pmz_f)
            scalars = torch.stack(
                [
                    rel_int.float().clamp(0.0, 1.0),
                    log_int.float().clamp(0.0, 2.0),
                    ce_norm.float().clamp(0.0, 3.0),
                    has_ce.float().clamp(0.0, 1.0),
                ],
                dim=-1,
            )
            peak_feat = torch.cat([f_mz, f_nl, f_pmz, scalars], dim=-1)
            v_f = peak_valid.float()
            v_sum = v_f.sum(dim=1).clamp(min=1.0)
            bag_pmz = (pmz_f * v_f).sum(dim=1) / v_sum
            bag_pmz = torch.where(v_f.sum(dim=1) > 0, bag_pmz, bag_iso_feats[:, 5].float() * 1000.0)
            cls_feat = torch.cat([self.pmz_enc(bag_pmz), bag_iso_feats.float()], dim=-1)

        n_add = int(self.cfg.get("n_adducts", 32))
        n_inst = int(self.cfg.get("n_instruments", 32))
        n_pol = int(self.cfg.get("n_polarities", 4))
        s_max = int(self.cfg.get("s_max", 8))

        x_peak = self.peak_proj(peak_feat)
        x_peak = (
            x_peak
            + self.adduct_emb(adduct_id.clamp(0, n_add - 1))
            + self.inst_emb(instrument_id.clamp(0, n_inst - 1))
            + self.pol_emb(polarity.clamp(0, n_pol - 1))
            + self.scan_emb(scan_idx.clamp(0, s_max - 1))
        )
        x_peak = x_peak * peak_valid.unsqueeze(-1).to(x_peak.dtype)
        x_cls = self.cls_proj(cls_feat).unsqueeze(1) + self.cls_token.to(x_peak.dtype)
        x = torch.cat([x_cls, x_peak], dim=1)

        cls_valid = torch.ones((b, 1), device=peak_valid.device, dtype=torch.bool)
        key_valid = torch.cat([cls_valid, peak_valid.bool()], dim=1)
        for blk in self.blocks:
            x = blk(x, key_valid)
        x = self.final_ln(x)
        pooled = self.pool(x, key_valid)
        rep = torch.cat([x[:, :1, :], pooled], dim=1).reshape(b, -1)

        with torch.autocast(x.device.type, enabled=False):
            rep_f = rep.float()
            fp_logits = self.head(rep_f).float()
            z_spec = F.normalize(self.spec_proj(rep_f).float(), p=2, dim=-1, eps=1e-6)
            elem_raw = self.elem_head(rep_f).float()
            nh = int(self.cfg.get("n_hetero", 7))
            ne = int(self.cfg.get("n_elem11", 11))
            hetero_logits = elem_raw[:, :nh]
            elem_mu = F.softplus(elem_raw[:, nh : nh + ne])
            elem_log_sigma = elem_raw[:, nh + ne :].clamp(_LOG_SIGMA_MIN, _LOG_SIGMA_MAX)
        return Spec2FPv4RetOut(
            fp_logits=fp_logits,
            z_spec=z_spec,
            hetero_logits=hetero_logits,
            elem_mu=elem_mu,
            elem_log_sigma=elem_log_sigma,
        )

    def score_candidates_fp_u8_components(
        self,
        ret_out: Spec2FPv4RetOut,
        cand_fp_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact ``Spec2FP-v4`` Stage-A scoring over big-endian ``(B, K, 256) uint8`` FPs."""
        dev = ret_out.fp_logits.device
        shifts = torch.tensor(_BIG_ENDIAN_SHIFTS, device=cand_fp_u8.device, dtype=torch.uint8)
        with torch.autocast(dev.type, enabled=False):
            bits_m2 = ((cand_fp_u8.unsqueeze(-1) >> shifts) & 1).reshape(*cand_fp_u8.shape[:-1], self.fp_bits).float()
            z_mol = self.encode_mol_fp(bits_m2)
            ret_cos = torch.einsum("bd,bkd->bk", ret_out.z_spec.float(), z_mol)
            z_rank = ret_out.fp_logits.float().clamp(-_SPEC2FP_V4_NB_LOGIT_CLAMP, _SPEC2FP_V4_NB_LOGIT_CLAMP)
            ret_nb = self.nb_scale() * torch.einsum("bkf,bf->bk", bits_m2, z_rank)
            ret_joint = self.tau_joint() * ret_cos + self.alpha_nb() * ret_nb
        return ret_cos, ret_nb, ret_joint


def load_spec2fp_v4_checkpoint(ckpt_path: Path, device: torch.device) -> Spec2FPv4Retriever:
    """Load ``Spec2FP-v4-JointCov`` checkpoint with ``strict=True``."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Spec2FP-v4 checkpoint not found: {ckpt_path}")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("model_config") or {}
    raw_sd = ck.get("model") or ck.get("model_state_dict") or ck.get("state_dict") or ck
    clean_sd = {k.removeprefix("_orig_mod."): v for k, v in raw_sd.items()}
    model = Spec2FPv4Retriever(cfg)
    model.load_state_dict(clean_sd, strict=True)
    return model.to(device).eval()


def pack_clean_bags_for_spec2fp_v4(
    bags: Sequence[Any],
    *,
    p_max: int = 128,
    s_max: int = 8,
) -> dict[str, np.ndarray]:
    """Pack a batch of ``CleanQueryBag`` objects into exact ``Spec2FP-v4`` input arrays."""
    b = len(bags)
    log101 = math.log(101.0)
    peak_mz = np.zeros((b, p_max), dtype=np.float32)
    prec_mz = np.zeros((b, p_max), dtype=np.float32)
    rel_int = np.zeros((b, p_max), dtype=np.float32)
    log_int = np.zeros((b, p_max), dtype=np.float32)
    valid = np.zeros((b, p_max), dtype=np.bool_)
    sidx = np.zeros((b, p_max), dtype=np.int64)
    add = np.zeros((b, p_max), dtype=np.int64)
    ce_norm = np.zeros((b, p_max), dtype=np.float32)
    has_ce = np.zeros((b, p_max), dtype=np.float32)
    inst = np.zeros((b, p_max), dtype=np.int64)
    pol = np.ones((b, p_max), dtype=np.int64)
    iso = np.zeros((b, 8), dtype=np.float32)

    for bi, bag in enumerate(bags):
        raw_scans = list(getattr(bag, "scans", ()) or ())
        if len(raw_scans) > s_max:
            pick = np.linspace(0, len(raw_scans) - 1, s_max).round().astype(np.int64)
            scans = [raw_scans[int(k)] for k in pick]
        else:
            scans = raw_scans
        n_sc = len(scans)
        p_cur = 0
        bag_pmz = float(getattr(bag, "precursor_mz", 0.0) or 0.0)
        if not math.isfinite(bag_pmz) or bag_pmz < 0.0:
            bag_pmz = 0.0

        for s_i, sc in enumerate(scans):
            pmz_arr = np.asarray(getattr(sc, "raw_mzs", getattr(sc, "mz", ())), dtype=np.float32)
            pw_arr = np.maximum(
                np.asarray(getattr(sc, "raw_ints", getattr(sc, "intensity", ())), dtype=np.float32),
                0.0,
            )
            if pmz_arr.size == 0 or pw_arr.size == 0 or float(pw_arr.sum()) <= 0.0:
                continue
            rem_sc = max(1, n_sc - s_i)
            quota = (p_max - p_cur) // rem_sc if s_i < n_sc - 1 else (p_max - p_cur)
            take = min(int(pw_arr.size), quota)
            if take <= 0:
                break
            if pw_arr.size > take:
                sel = np.argpartition(pw_arr, -take)[-take:]
                sel.sort()
                pmz_arr, pw_arr = pmz_arr[sel], pw_arr[sel]
            pw_arr = pw_arr / max(float(pw_arr.sum()), 1e-8)

            pmz_s_raw = getattr(sc, "precursor_mz", None)
            pmz_s = float(pmz_s_raw) if (pmz_s_raw is not None and math.isfinite(float(pmz_s_raw))) else bag_pmz
            if bag_pmz <= 0.0 and pmz_s > 0.0:
                bag_pmz = pmz_s

            add_str = str(getattr(sc, "adduct", "") or "").strip()
            add_s = map_spec2fp_v4_adduct_id(add_str)
            inst_str = str(getattr(sc, "instrument", getattr(sc, "instrument_type", "unknown")) or "unknown")
            dom_s = map_spec2fp_v4_domain_id(inst_str)
            pol_s = 0 if add_str.endswith("-") else 1

            ce_v = 0.0
            hce_v = 0.0
            ce_raw = getattr(sc, "ce_ev", None)
            if ce_raw is not None:
                if isinstance(ce_raw, (tuple, list, np.ndarray)):
                    ce_vals = [float(x) for x in ce_raw if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
                    if ce_vals:
                        ce_v = float(np.mean(ce_vals)) / 100.0
                        hce_v = 1.0
                elif math.isfinite(float(ce_raw)) and float(ce_raw) > 0.0:
                    ce_v = float(ce_raw) / 100.0
                    hce_v = 1.0

            sl = slice(p_cur, p_cur + take)
            peak_mz[bi, sl] = pmz_arr
            prec_mz[bi, sl] = pmz_s
            rel_int[bi, sl] = pw_arr
            log_int[bi, sl] = np.log1p(pw_arr * 100.0) / log101
            valid[bi, sl] = True
            sidx[bi, sl] = s_i
            add[bi, sl] = add_s
            ce_norm[bi, sl] = ce_v
            has_ce[bi, sl] = hce_v
            inst[bi, sl] = dom_s
            pol[bi, sl] = pol_s
            p_cur += take

        iso[bi] = _extract_spec2fp_v4_isotope_features(
            peak_mz[bi, :p_cur], rel_int[bi, :p_cur], bag_pmz, n_scans=max(n_sc, 1)
        )

    return {
        "peak_mz": peak_mz,
        "precursor_mz": prec_mz,
        "rel_int": rel_int,
        "log_int": log_int,
        "peak_valid": valid,
        "scan_idx": sidx,
        "adduct_id": add,
        "ce_norm": ce_norm,
        "has_ce": has_ce,
        "instrument_id": inst,
        "polarity": pol,
        "bag_iso_feats": iso,
    }


if _numba_njit is not None:

    @_numba_njit(fastmath=True, cache=True)
    def _score_fp_u8_numba(
        fp_u8: np.ndarray,
        w_2048x256: np.ndarray,
        bias_256: np.ndarray,
        z_spec_256: np.ndarray,
        z_rank_2048: np.ndarray,
        tau: np.float32,
        nb_c: np.float32,
    ) -> np.ndarray:
        m = fp_u8.shape[0]
        d_dim = w_2048x256.shape[1]
        out = np.empty(m, dtype=np.float32)
        u = np.empty(d_dim, dtype=np.float32)
        eps2 = np.float32(1e-12)
        for i in range(m):
            for d in range(d_dim):
                u[d] = bias_256[d]
            nb = np.float32(0.0)
            for byte_i in range(256):
                v = fp_u8[i, byte_i]
                if v == 0:
                    continue
                base = byte_i << 3
                for bit_j in range(8):
                    if v & (1 << (7 - bit_j)):
                        idx = base + bit_j
                        nb += z_rank_2048[idx]
                        for d in range(d_dim):
                            u[d] += w_2048x256[idx, d]
            norm2 = np.float32(0.0)
            dot = np.float32(0.0)
            for d in range(d_dim):
                val = u[d]
                norm2 += val * val
                dot += val * z_spec_256[d]
            inv_n = np.float32(1.0) / np.sqrt(norm2 if norm2 > eps2 else eps2)
            out[i] = tau * (dot * inv_n) + nb_c * nb
        return out

    @_numba_njit(fastmath=True, cache=True)
    def _compute_z_mol_u8_numba(
        fp_u8: np.ndarray,
        w_2048x256: np.ndarray,
        bias_256: np.ndarray,
    ) -> np.ndarray:
        m = fp_u8.shape[0]
        d_dim = w_2048x256.shape[1]
        out = np.empty((m, d_dim), dtype=np.float32)
        eps2 = np.float32(1e-12)
        for i in range(m):
            for d in range(d_dim):
                out[i, d] = bias_256[d]
            for byte_i in range(256):
                v = fp_u8[i, byte_i]
                if v == 0:
                    continue
                base = byte_i << 3
                for bit_j in range(8):
                    if v & (1 << (7 - bit_j)):
                        idx = base + bit_j
                        for d in range(d_dim):
                            out[i, d] += w_2048x256[idx, d]
            norm2 = np.float32(0.0)
            for d in range(d_dim):
                val = out[i, d]
                norm2 += val * val
            inv_n = np.float32(1.0) / np.sqrt(norm2 if norm2 > eps2 else eps2)
            for d in range(d_dim):
                out[i, d] *= inv_n
        return out

    @_numba_njit(fastmath=True, cache=True)
    def _score_nb_u8_lut_numba(
        fp_u8: np.ndarray,
        z_rank_2048: np.ndarray,
    ) -> np.ndarray:
        lut = np.zeros((256, 256), dtype=np.float32)
        for b in range(256):
            base = b << 3
            w0 = z_rank_2048[base]
            w1 = z_rank_2048[base + 1]
            w2 = z_rank_2048[base + 2]
            w3 = z_rank_2048[base + 3]
            w4 = z_rank_2048[base + 4]
            w5 = z_rank_2048[base + 5]
            w6 = z_rank_2048[base + 6]
            w7 = z_rank_2048[base + 7]
            for v in range(1, 256):
                s = np.float32(0.0)
                if v & 128:
                    s += w0
                if v & 64:
                    s += w1
                if v & 32:
                    s += w2
                if v & 16:
                    s += w3
                if v & 8:
                    s += w4
                if v & 4:
                    s += w5
                if v & 2:
                    s += w6
                if v & 1:
                    s += w7
                lut[b, v] = s
        m = fp_u8.shape[0]
        out = np.empty(m, dtype=np.float32)
        for i in range(m):
            nb = np.float32(0.0)
            for b in range(256):
                v = fp_u8[i, b]
                if v != 0:
                    nb += lut[b, v]
            out[i] = nb
        return out

else:  # pragma: no cover
    _score_fp_u8_numba = None
    _compute_z_mol_u8_numba = None
    _score_nb_u8_lut_numba = None


@dataclass(frozen=True)
class QuerySpec2FPEncoding:
    """Cached per-query ``Spec2FP-v4`` vectors (256 + 2048 float32 = 9 KB/query)."""

    z_spec: np.ndarray  # (256,) float32 L2-normalized
    z_rank: np.ndarray  # (2048,) float32 clamped fp_logits


class Spec2FPv4WindowScorer:
    """Fast contiguous-mmap ``Spec2FP-v4`` scorer for both CPU (Numba) and CUDA (chunked matmul)."""

    def __init__(
        self,
        *,
        mol_m2_weight_t: np.ndarray,  # (2048, 256) float32 contiguous
        mol_bias: np.ndarray,  # (256,) float32 contiguous
        tau_joint: float,
        nb_coeff: float,  # alpha_nb * nb_scale
        model: Spec2FPv4Retriever | None = None,
        device: torch.device | None = None,
        p_max: int = 128,
        s_max: int = 8,
    ) -> None:
        self.mol_m2_weight_t = np.ascontiguousarray(mol_m2_weight_t, dtype=np.float32)
        self.mol_bias = np.ascontiguousarray(mol_bias, dtype=np.float32)
        self.tau_joint = float(tau_joint)
        self.nb_coeff = float(nb_coeff)
        self.model = model
        self.device = device or torch.device("cpu")
        self.p_max = int(p_max)
        self.s_max = int(s_max)

        self._w_gpu: torch.Tensor | None = None
        self._b_gpu: torch.Tensor | None = None
        self._shifts_gpu: torch.Tensor | None = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            self._w_gpu = torch.from_numpy(self.mol_m2_weight_t).to(self.device)
            self._b_gpu = torch.from_numpy(self.mol_bias).to(self.device)
            self._shifts_gpu = torch.tensor(_BIG_ENDIAN_SHIFTS, device=self.device, dtype=torch.uint8)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        device: torch.device | str = "auto",
    ) -> Spec2FPv4WindowScorer:
        if isinstance(device, str):
            dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        else:
            dev = device
        model = load_spec2fp_v4_checkpoint(ckpt_path, device=dev)
        with torch.no_grad():
            w_t = model.mol_m2_weight.detach().float().cpu().t().contiguous().numpy()
            b = model.mol_bias.detach().float().cpu().contiguous().numpy()
            tau = float(model.tau_joint().item())
            nb_c = float((model.alpha_nb() * model.nb_scale()).item())
        return cls(
            mol_m2_weight_t=w_t,
            mol_bias=b,
            tau_joint=tau,
            nb_coeff=nb_c,
            model=model,
            device=dev,
            p_max=int(model.cfg.get("p_max", 128)),
            s_max=int(model.cfg.get("s_max", 8)),
        )

    def lightweight_cpu_copy(self) -> Spec2FPv4WindowScorer:
        """Return a 2 MB weights-only CPU scorer safe to share across forked CPU workers."""
        return Spec2FPv4WindowScorer(
            mol_m2_weight_t=self.mol_m2_weight_t,
            mol_bias=self.mol_bias,
            tau_joint=self.tau_joint,
            nb_coeff=self.nb_coeff,
            model=None,
            device=torch.device("cpu"),
            p_max=self.p_max,
            s_max=self.s_max,
        )

    def warmup_numba(self) -> None:
        """Pre-compile the Numba kernels once in parent process before fork()."""
        if _score_fp_u8_numba is not None:
            dummy_u8 = np.zeros((2, 256), dtype=np.uint8)
            dummy_z = np.zeros(self.mol_bias.shape[0], dtype=np.float32)
            dummy_r = np.zeros(self.mol_m2_weight_t.shape[0], dtype=np.float32)
            _ = _score_fp_u8_numba(
                dummy_u8,
                self.mol_m2_weight_t,
                self.mol_bias,
                dummy_z,
                dummy_r,
                np.float32(self.tau_joint),
                np.float32(self.nb_coeff),
            )
            if _compute_z_mol_u8_numba is not None:
                _ = _compute_z_mol_u8_numba(dummy_u8, self.mol_m2_weight_t, self.mol_bias)
            if _score_nb_u8_lut_numba is not None:
                _ = _score_nb_u8_lut_numba(dummy_u8, dummy_r)

    @torch.no_grad()
    def encode_clean_bags(
        self,
        bags: Sequence[Any],
        *,
        batch_size: int = 64,
    ) -> list[QuerySpec2FPEncoding]:
        """Batch-encode ``CleanQueryBag`` objects into ``QuerySpec2FPEncoding``."""
        if self.model is None:
            raise RuntimeError("Spec2FPv4WindowScorer has model=None; cannot encode bags without loaded checkpoint.")
        n = len(bags)
        if n == 0:
            return []
        out: list[QuerySpec2FPEncoding] = []
        bs = max(1, int(batch_size))
        for start in range(0, n, bs):
            sub = bags[start : start + bs]
            packed = pack_clean_bags_for_spec2fp_v4(sub, p_max=self.p_max, s_max=self.s_max)
            batch_t = {k: torch.from_numpy(v).to(self.device, non_blocking=(self.device.type == "cuda")) for k, v in packed.items()}
            ret_out = self.model.forward_retrieval(batch_t)
            z_spec_np = ret_out.z_spec.detach().float().cpu().numpy()
            z_rank_np = (
                ret_out.fp_logits.detach()
                .float()
                .clamp(-_SPEC2FP_V4_NB_LOGIT_CLAMP, _SPEC2FP_V4_NB_LOGIT_CLAMP)
                .cpu()
                .numpy()
            )
            for i in range(len(sub)):
                out.append(
                    QuerySpec2FPEncoding(
                        z_spec=np.ascontiguousarray(z_spec_np[i], dtype=np.float32),
                        z_rank=np.ascontiguousarray(z_rank_np[i], dtype=np.float32),
                    )
                )
        return out

    def encode_single_bag(self, bag: Any) -> QuerySpec2FPEncoding:
        return self.encode_clean_bags([bag], batch_size=1)[0]

    def score_fp_u64(
        self,
        enc: QuerySpec2FPEncoding,
        fp_u64: np.ndarray,
        *,
        gpu_chunk_size: int = 32768,
    ) -> np.ndarray:
        """Score ``(M, 32) uint64`` big-endian Morgan2 fingerprints -> ``(M,) float32`` ``s_ret``."""
        m = int(fp_u64.shape[0])
        if m == 0:
            return np.zeros(0, dtype=np.float32)
        fp_u8 = np.ascontiguousarray(fp_u64, dtype=np.uint64).view(np.uint8).reshape(m, 256)
        return self.score_fp_u8(enc, fp_u8, gpu_chunk_size=gpu_chunk_size)

    def score_fp_u8(
        self,
        enc: QuerySpec2FPEncoding,
        fp_u8: np.ndarray,
        *,
        gpu_chunk_size: int = 32768,
    ) -> np.ndarray:
        """Score ``(M, 256) uint8`` big-endian Morgan2 fingerprints -> ``(M,) float32`` ``s_ret``."""
        m = int(fp_u8.shape[0])
        if m == 0:
            return np.zeros(0, dtype=np.float32)
        fp_u8_c = np.ascontiguousarray(fp_u8, dtype=np.uint8)

        # Fast GPU path (for Kaggle T4 / 5090 serving when M >= 256)
        if self._w_gpu is not None and self._b_gpu is not None and self._shifts_gpu is not None and m >= 256:
            with torch.no_grad():
                z_spec_g = torch.from_numpy(enc.z_spec).to(self.device)
                z_rank_g = torch.from_numpy(enc.z_rank).to(self.device)
                out = np.empty(m, dtype=np.float32)
                step = max(1024, int(gpu_chunk_size))
                for s in range(0, m, step):
                    e = min(m, s + step)
                    chunk_u8 = torch.from_numpy(fp_u8_c[s:e]).to(self.device, non_blocking=True)
                    bits_f = ((chunk_u8.unsqueeze(-1) >> self._shifts_gpu) & 1).reshape(e - s, 2048).float()
                    u = bits_f @ self._w_gpu + self._b_gpu
                    z_mol = F.normalize(u, p=2, dim=-1, eps=1e-6)
                    ret_cos = z_mol @ z_spec_g
                    ret_nb = bits_f @ z_rank_g
                    scores = self.tau_joint * ret_cos + self.nb_coeff * ret_nb
                    out[s:e] = scores.cpu().numpy()
                return out

        # Fast CPU sparse active-bit Numba path (zero temp buffer, ~3-5 ms/q across 8 workers)
        if _score_fp_u8_numba is not None:
            return _score_fp_u8_numba(
                fp_u8_c,
                self.mol_m2_weight_t,
                self.mol_bias,
                enc.z_spec,
                enc.z_rank,
                np.float32(self.tau_joint),
                np.float32(self.nb_coeff),
            )

        # Fallback: PyTorch EmbeddingBag on CPU
        bits_u8 = np.unpackbits(fp_u8_c, axis=1, bitorder="big")
        rows_idx, cols_idx = np.nonzero(bits_u8)
        counts = np.bincount(rows_idx, minlength=m)
        offs = np.zeros(m, dtype=np.int64)
        if m > 1:
            np.cumsum(counts[:-1], out=offs[1:])
        w_all = np.concatenate([self.mol_m2_weight_t, enc.z_rank[:, None]], axis=1)
        out_eb = F.embedding_bag(
            torch.from_numpy(cols_idx.astype(np.int64)),
            torch.from_numpy(w_all),
            torch.from_numpy(offs),
            mode="sum",
        ).numpy()
        u = out_eb[:, :-1] + self.mol_bias
        norms = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
        ret_cos = (u / norms) @ enc.z_spec
        ret_nb = out_eb[:, -1]
        return (self.tau_joint * ret_cos + self.nb_coeff * ret_nb).astype(np.float32)

    def compute_z_mol_u8(
        self,
        fp_u8: np.ndarray,
        *,
        gpu_chunk_size: int = 32768,
    ) -> np.ndarray:
        """Precompute L2-normalized ``(M, d)`` molecule embeddings once for fast repeated queries."""
        m = int(fp_u8.shape[0])
        d_dim = int(self.mol_bias.shape[0])
        if m == 0:
            return np.zeros((0, d_dim), dtype=np.float32)
        fp_u8_c = np.ascontiguousarray(fp_u8, dtype=np.uint8)

        if self._w_gpu is not None and self._b_gpu is not None and self._shifts_gpu is not None and m >= 256:
            with torch.no_grad():
                out = np.empty((m, d_dim), dtype=np.float32)
                step = max(1024, int(gpu_chunk_size))
                for s in range(0, m, step):
                    e = min(m, s + step)
                    chunk_u8 = torch.from_numpy(fp_u8_c[s:e]).to(self.device, non_blocking=True)
                    bits_f = ((chunk_u8.unsqueeze(-1) >> self._shifts_gpu) & 1).reshape(e - s, 2048).float()
                    u = bits_f @ self._w_gpu + self._b_gpu
                    out[s:e] = F.normalize(u, p=2, dim=-1, eps=1e-6).cpu().numpy()
                return out

        if _compute_z_mol_u8_numba is not None:
            return _compute_z_mol_u8_numba(fp_u8_c, self.mol_m2_weight_t, self.mol_bias)

        bits_f = np.unpackbits(fp_u8_c, axis=1, bitorder="big").astype(np.float32)
        u = bits_f @ self.mol_m2_weight_t + self.mol_bias
        norms = np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
        return (u / norms).astype(np.float32)

    def score_with_precomputed_z_mol(
        self,
        enc: QuerySpec2FPEncoding,
        z_mol: np.ndarray,
        fp_u8: np.ndarray,
    ) -> np.ndarray:
        """Exact ``s_ret`` using precomputed ``z_mol`` + byte-LUT NB (~10 ms per 200k refs on 1 CPU)."""
        m = int(fp_u8.shape[0])
        if m == 0:
            return np.zeros(0, dtype=np.float32)
        t_cos = np.float32(self.tau_joint) * (z_mol @ enc.z_spec)
        fp_u8_c = np.ascontiguousarray(fp_u8, dtype=np.uint8)
        if _score_nb_u8_lut_numba is not None:
            t_nb = np.float32(self.nb_coeff) * _score_nb_u8_lut_numba(fp_u8_c, enc.z_rank)
        else:
            bits_f = np.unpackbits(fp_u8_c, axis=1, bitorder="big").astype(np.float32)
            t_nb = np.float32(self.nb_coeff) * (bits_f @ enc.z_rank)
        return (t_cos + t_nb).astype(np.float32)

    def save_query_cache(
        self,
        path: Path,
        mol_ids: Sequence[int],
        encodings: Sequence[QuerySpec2FPEncoding],
    ) -> None:
        """Persist lightweight query encodings + head weights for Pass-2 BRICS scoring."""
        path.parent.mkdir(parents=True, exist_ok=True)
        z_specs = np.stack([e.z_spec for e in encodings], axis=0).astype(np.float32) if encodings else np.zeros((0, self.mol_bias.shape[0]), dtype=np.float32)
        z_ranks = np.stack([e.z_rank for e in encodings], axis=0).astype(np.float32) if encodings else np.zeros((0, self.mol_m2_weight_t.shape[0]), dtype=np.float32)
        np.savez(
            path,
            mol_ids=np.asarray(mol_ids, dtype=np.int64),
            z_spec=z_specs,
            z_rank=z_ranks,
            mol_m2_weight_t=self.mol_m2_weight_t,
            mol_bias=self.mol_bias,
            tau_joint=np.array([self.tau_joint], dtype=np.float64),
            nb_coeff=np.array([self.nb_coeff], dtype=np.float64),
        )

    @classmethod
    def load_query_cache(
        cls,
        path: Path,
    ) -> tuple[Spec2FPv4WindowScorer, dict[int, QuerySpec2FPEncoding]]:
        """Reload lightweight CPU scorer + ``mol_id -> QuerySpec2FPEncoding`` map."""
        z = np.load(path)
        scorer = cls(
            mol_m2_weight_t=np.ascontiguousarray(z["mol_m2_weight_t"], dtype=np.float32),
            mol_bias=np.ascontiguousarray(z["mol_bias"], dtype=np.float32),
            tau_joint=float(z["tau_joint"][0]),
            nb_coeff=float(z["nb_coeff"][0]),
            model=None,
            device=torch.device("cpu"),
        )
        mids = z["mol_ids"].tolist()
        z_specs = z["z_spec"]
        z_ranks = z["z_rank"]
        enc_map = {
            int(m): QuerySpec2FPEncoding(
                z_spec=np.ascontiguousarray(z_specs[i], dtype=np.float32),
                z_rank=np.ascontiguousarray(z_ranks[i], dtype=np.float32),
            )
            for i, m in enumerate(mids)
        }
        return scorer, enc_map


def hybrid_union_select(
    *,
    r_start: int,
    r_end: int,
    group_off_window: np.ndarray,  # (n_groups + 1,) absolute row offsets for g_lo..g_hi
    curated_items: Sequence[tuple[int, int, bool, float]],  # (r_abs, g_local, is_np, n_cur)
    noncur_ranked_items: Sequence[tuple[int, int]],  # (r_abs, g_local) sorted desc by a1_prior + 15*s_analog
    s_ret_window: np.ndarray,  # (r_end - r_start,) float32 Spec2FP-v4 scores over ENTIRE contiguous slice
    a1_prior_window: np.ndarray,  # (r_end - r_start,) float64 raw a1_prior over ENTIRE contiguous slice
    curated_meta_by_row: dict[int, tuple[bool, float]],
    excluded_row_set: set[int] | None = None,
    max_db_candidates: int = 256,
    prior_weight: float = 0.5,
) -> list[tuple[int, int, bool, float, float]]:
    """Form the ``Top-128 Curated-First ∪ Top-128 Spec2FP-v4`` Hybrid Union pool (``<= max_db_candidates``).

    Guarantees:
      1. ZERO 4096 pre-cap on the Spec2FP-v4 half: ``s_ret_window`` covers the entire contiguous
         ``±20 ppm`` slice ``[r_start, r_end)``.
      2. Explicit C3 truth exclusion: every row in ``excluded_row_set`` is masked to ``-inf`` BEFORE
         Top-128 / padding selection.
      3. Both halves' Top-``k_half`` (128) are guaranteed inclusion, deduplicated by ``r_abs``, and
         any overlap-freed slots up to ``max_db_candidates`` (256) are padded from curated overflow,
         then next-best Spec2FP-v4 ranks, then next-best Half-A non-curated ranks.
      4. Returns ``(r_abs, g_local, is_np, n_cur, s_ret)`` with 100% finite ``s_ret``.
    """
    m = int(r_end - r_start)
    if m <= 0 or max_db_candidates <= 0:
        return []
    excl = excluded_row_set or set()

    # Half A ranked stream: curated rows first (ordered by a1_prior_window desc), then non-curated
    cur_filtered = [item for item in curated_items if item[0] not in excl]
    if len(cur_filtered) > 1:
        cur_filtered.sort(
            key=lambda it: (
                float(it[3]),
                float(a1_prior_window[it[0] - r_start]) if r_start <= it[0] < r_end else 0.0,
            ),
            reverse=True,
        )
    noncur_filtered = [item for item in noncur_ranked_items if item[0] not in excl]

    k_max = int(max_db_candidates)
    k_half = max(1, k_max // 2)

    # Half A Top-128 (curated-first, filled with non-curated up to k_half)
    half_a_top: list[tuple[int, int, bool, float]] = []
    half_a_cur_overflow: list[tuple[int, int, bool, float]] = []
    half_a_noncur_overflow: list[tuple[int, int, bool, float]] = []

    for it in cur_filtered:
        if len(half_a_top) < k_half:
            half_a_top.append(it)
        else:
            half_a_cur_overflow.append(it)
    for r_abs, gl in noncur_filtered:
        item = (r_abs, gl, False, 0.0)
        if len(half_a_top) < k_half:
            half_a_top.append(item)
        else:
            half_a_noncur_overflow.append(item)

    # Half B: Spec2FP-v4 evidence + 0.5 * a1_prior_norm over ENTIRE contiguous ±20 ppm slice
    a1_prior_norm = np.clip(np.asarray(a1_prior_window, dtype=np.float64) / 5.0, 0.0, 1.0)
    ev_score = np.asarray(s_ret_window, dtype=np.float64) + float(prior_weight) * a1_prior_norm
    if excl:
        for r_ex in excl:
            if r_start <= r_ex < r_end:
                ev_score[r_ex - r_start] = -np.inf

    # Extract top min(m, k_max * 2) candidates from Half B (enough for Top-128 + overlap padding)
    k_b_fetch = min(m, max(k_max * 2, k_half + 64))
    if m > k_b_fetch:
        top_b_loc = np.argpartition(ev_score, -k_b_fetch)[-k_b_fetch:]
        top_b_loc = top_b_loc[np.argsort(-ev_score[top_b_loc])]
    else:
        top_b_loc = np.argsort(-ev_score)

    # Map local offset -> g_local via searchsorted on group_off_window (O(log n_groups) vectorized)
    valid_b_mask = np.isfinite(ev_score[top_b_loc])
    top_b_loc = top_b_loc[valid_b_mask]
    top_b_abs = top_b_loc.astype(np.int64) + int(r_start)
    top_b_gl = (np.searchsorted(group_off_window, top_b_abs, side="right") - 1).astype(np.int64)

    half_b_top: list[tuple[int, int, bool, float]] = []
    half_b_overflow: list[tuple[int, int, bool, float]] = []
    for idx_i in range(top_b_abs.size):
        r_abs = int(top_b_abs[idx_i])
        gl = int(top_b_gl[idx_i])
        cm = curated_meta_by_row.get(r_abs)
        is_np_v, nc_v = cm if cm is not None else (False, 0.0)
        item = (r_abs, gl, is_np_v, nc_v)
        if idx_i < k_half:
            half_b_top.append(item)
        else:
            half_b_overflow.append(item)

    # Union + deduplicate by r_abs:
    # 1. All Half A Top-128
    # 2. All Half B Top-128 (guaranteed in pool since k_half + k_half <= k_max!)
    # 3. Pad overlap-freed slots up to k_max: curated overflow -> Half B overflow -> Half A non-curated overflow
    selected: list[tuple[int, int, bool, float, float]] = []
    seen_rows: set[int] = set()

    def _try_add(item: tuple[int, int, bool, float]) -> bool:
        r_abs, gl, is_np_v, nc_v = item
        if r_abs in seen_rows or r_abs in excl:
            return False
        if len(selected) >= k_max:
            return False
        seen_rows.add(r_abs)
        sr = float(s_ret_window[r_abs - r_start]) if r_start <= r_abs < r_end else 0.0
        selected.append((r_abs, gl, is_np_v, nc_v, sr))
        return True

    for it in half_a_top:
        _try_add(it)
    for it in half_b_top:
        _try_add(it)
    if len(selected) < k_max:
        for it in half_a_cur_overflow:
            _try_add(it)
            if len(selected) >= k_max:
                break
    if len(selected) < k_max:
        for it in half_b_overflow:
            _try_add(it)
            if len(selected) >= k_max:
                break
    if len(selected) < k_max:
        for it in half_a_noncur_overflow:
            _try_add(it)
            if len(selected) >= k_max:
                break

    return selected


def compute_dynamic_stage1_k(
    window_size: int,
    *,
    base_k: int = 256,
    max_k: int = 384,
    dynamic_k: bool = True,
) -> int:
    """Grow Stage-1 DB slot budget smoothly from ``base_k`` up to ``max_k`` with window size."""
    k_base = max(0, int(base_k))
    if not dynamic_k or k_base < 256 or int(window_size) <= 512:
        return k_base
    k_cap = max(k_base, int(max_k))
    extra = int(round(32.0 * math.log2(float(window_size) / 512.0)))
    return min(k_cap, max(k_base, k_base + max(0, extra)))


# Sign-constrained monotone logistic weights fitted via 5-fold G1-family-disjoint OOF
# listwise softmax (L2=1e-3) over the 774 DB-eligible queries in the 1,012q clean-gate panel
# (Mode-B: 745/745 = 100.0% of ±20 ppm window ceiling across pub/low_lit/np250/heavy550/e180).
STAGE1_MONOTONE_WEIGHTS: dict[str, float] = {
    "s_ret": 0.0039,
    "s_ret_z": 1.3739,
    "s_ret_gap": 0.1480,
    "log_p_dp": 0.1008,
    "log_p_ppm": 0.7014,
    "a1_norm": 6.8154,
    "in_curated": 1.3429,
    "in_np_db": 3.3711,
    "log1p_n_curated": 0.4456,
    "s_analog": 7.0789,
}


def stage1_window_select(
    *,
    r_start: int,
    r_end: int,
    group_off_window: np.ndarray,
    a1_prior_window: np.ndarray,
    curated_meta_by_row: dict[int, tuple[bool, float]],
    s_ret_window: np.ndarray | None = None,
    log_p_dp_group: np.ndarray | None = None,
    log_p_ppm_group: np.ndarray | None = None,
    s_ana_window: np.ndarray | None = None,
    ik14_window: np.ndarray | None = None,
    ik14_to_mk: dict[str, str] | None = None,
    read_smiles_fn: Any = None,
    mk_fn: Any = None,
    excluded_row_set: set[int] | None = None,
    max_db_candidates: int = 256,
    dynamic_k: bool = True,
    dynamic_k_max: int = 384,
) -> list[tuple[int, int, bool, float, float | None]]:
    """Calibrated Stage-1 full-window selector over the entire ``±20 ppm`` offset-recalibrated window.

    Uses the 5-fold G1-family-OOF sign-constrained monotone logistic scorer
    (``STAGE1_MONOTONE_WEIGHTS``) over Spec2FP-v4 (raw, window z-score, gap-to-max),
    SIRIUS DP formula log-posterior, Student-t ``log_p_ppm``, ``a1_norm``, curated/NP
    priors, and analog similarity over EVERY row in ``[r_start, r_end)``, deduplicates
    by canonical ``metric_key`` BEFORE counting slots, and grows ``K`` smoothly with
    window size (capped at ``dynamic_k_max``).
    """
    m = int(r_end - r_start)
    if m <= 0 or max_db_candidates <= 0:
        return []
    excl = excluded_row_set or set()
    k_eff = compute_dynamic_stage1_k(
        m,
        base_k=int(max_db_candidates),
        max_k=int(dynamic_k_max),
        dynamic_k=dynamic_k,
    )

    w = STAGE1_MONOTONE_WEIGHTS
    g_off = np.asarray(group_off_window, dtype=np.int64)
    g_lens = np.maximum(0, np.diff(g_off))

    score = np.zeros(m, dtype=np.float64)
    has_sret = s_ret_window is not None and len(s_ret_window) == m
    if has_sret:
        s_ret_f64 = np.where(np.isfinite(s_ret_window), np.asarray(s_ret_window, dtype=np.float64), 0.0)
        sr_mu = float(np.mean(s_ret_f64))
        sr_sd = max(float(np.std(s_ret_f64)), 0.5)
        sr_mx = float(np.max(s_ret_f64))
        score += (
            w["s_ret"] * s_ret_f64
            + w["s_ret_z"] * ((s_ret_f64 - sr_mu) / sr_sd)
            + w["s_ret_gap"] * np.clip(s_ret_f64 - sr_mx, -12.0, 0.0)
        )
    else:
        s_ret_f64 = None

    if log_p_dp_group is not None and len(log_p_dp_group) == len(g_lens):
        dp_g = np.clip(np.asarray(log_p_dp_group, dtype=np.float64), -10.0, 0.0)
        dp_row = np.repeat(dp_g, g_lens)
        if dp_row.size == m:
            score += w["log_p_dp"] * np.where(np.isfinite(dp_row), dp_row, -10.0)

    if log_p_ppm_group is not None and len(log_p_ppm_group) == len(g_lens):
        ppm_raw = np.asarray(log_p_ppm_group, dtype=np.float64)
        fin_ppm = ppm_raw[np.isfinite(ppm_raw)]
        ppm_max = float(np.max(fin_ppm)) if fin_ppm.size > 0 else 0.0
        ppm_g = np.clip(ppm_raw - ppm_max, -10.0, 0.0)
        ppm_row = np.repeat(ppm_g, g_lens)
        if ppm_row.size == m:
            score += w["log_p_ppm"] * np.where(np.isfinite(ppm_row), ppm_row, -10.0)

    a1_norm = np.clip(np.asarray(a1_prior_window, dtype=np.float64) / 5.0, 0.0, 1.0)
    score += w["a1_norm"] * a1_norm

    if curated_meta_by_row:
        w_cur = w["in_curated"]
        w_np = w["in_np_db"]
        w_nc = w["log1p_n_curated"]
        for r_abs, (is_np_v, nc_v) in curated_meta_by_row.items():
            loc = int(r_abs) - int(r_start)
            if 0 <= loc < m:
                score[loc] += w_cur + (w_np if is_np_v else 0.0) + w_nc * math.log1p(max(0.0, float(nc_v)))

    if s_ana_window is not None and len(s_ana_window) == m:
        ana_f64 = np.asarray(s_ana_window, dtype=np.float64)
        score += w["s_analog"] * np.where(np.isfinite(ana_f64), ana_f64, 0.0)

    if excl:
        for r_ex in excl:
            loc = int(r_ex) - int(r_start)
            if 0 <= loc < m:
                score[loc] = -np.inf

    k_fetch = min(m, max(k_eff * 3, k_eff + 256))
    if m > k_fetch:
        top_loc = np.argpartition(score, -k_fetch)[-k_fetch:]
        top_loc = top_loc[np.argsort(-score[top_loc], kind="mergesort")]
    else:
        top_loc = np.argsort(-score, kind="mergesort")

    valid_mask = np.isfinite(score[top_loc])
    top_loc = top_loc[valid_mask]
    if top_loc.size == 0:
        return []

    top_abs = top_loc.astype(np.int64) + int(r_start)
    top_gl = (np.searchsorted(g_off, top_abs, side="right") - 1).astype(np.int64)

    selected: list[tuple[int, int, bool, float, float | None]] = []
    seen_mk: set[str] = set()
    seen_rows: set[int] = set()
    ik_to_mk = ik14_to_mk or {}

    for idx_i in range(top_abs.size):
        if len(selected) >= k_eff:
            break
        r_abs = int(top_abs[idx_i])
        if r_abs in seen_rows or r_abs in excl:
            continue
        loc = int(top_loc[idx_i])
        mk_key = ""
        if ik14_window is not None and loc < len(ik14_window):
            ik_str = bytes(ik14_window[loc]).decode("ascii", errors="ignore").strip()
            mk_key = ik_to_mk.get(ik_str, "") or ik_str
        elif read_smiles_fn is not None and mk_fn is not None:
            smi = read_smiles_fn(r_abs)
            if smi:
                mk_key = (mk_fn(smi) or "")[:14]

        if mk_key:
            if mk_key in seen_mk:
                continue
            seen_mk.add(mk_key)

        seen_rows.add(r_abs)
        gl = int(top_gl[idx_i])
        cm = curated_meta_by_row.get(r_abs)
        is_np_v, nc_v = cm if cm is not None else (False, 0.0)
        sr_val = float(s_ret_f64[loc]) if s_ret_f64 is not None else None
        selected.append((r_abs, gl, is_np_v, nc_v, sr_val))

    return selected
