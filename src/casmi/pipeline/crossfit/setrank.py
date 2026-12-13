from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_TAIL_QUANTILES = np.array(
    [0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 1.0],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SetRankConfig:
    d_model: int = 128
    d_embed: int = 8
    n_bins: int = 20
    n_heads: int = 4
    n_formula_layers: int = 1
    n_isomer_layers: int = 2
    n_slots: int = 8
    top_k: int = 128
    k_ens: int = 8
    d_prior: int = 64
    d_prior_embed: int = 4
    dropout: float = 0.15
    prior_dropout: float = 0.20
    prior_col_dropout: float = 0.08
    engine_dropout: float = 0.15
    rival_keep_min: float = 0.60
    withhold_prob: float = 0.10
    non_np_share: float = 0.22
    zp_loss_weight: float = 0.50
    prior_loss_weight: float = 0.15
    mono_penalty: float = 0.15
    label_smoothing: float = 0.02
    use_tanimoto: bool = True
    use_substructure_consensus: bool = True
    use_prior_set_context: bool = True
    use_bayesian_fusion: bool = True
    n_fusion_basis: int = 8
    d_fusion_spec: int = 16
    fusion_dropout: float = 0.20
    c3_prior_col_idx: int = -1
    spec_asinh_clip: float = 8.0
    residual_prior: bool = True
    use_peaks: bool = False
    n_peak_channels: int = 4
    n_ref_peak_channels: int = 0
    n_bag_peak_feats: int = 12
    d_peak: int = 48
    n_peak_heads: int = 4
    use_query_bits: bool = False
    d_qbit: int = 48
    spec_att_lo: float = 0.55
    spec_att_hi: float = 0.85
    spec_noise_std: float = 0.30
    loss_mode: str = "hybrid_mrr"
    mrr_loss_weight: float = 1.0
    ce_present_weight: float = 0.50
    ce_absent_weight: float = 1.0
    mrr_tau: float = 1.0
    lr: float = 1e-3
    weight_decay: float = 0.05
    prior_weight_decay: float = 0.03
    ema_decay: float = 0.995
    epochs: int = 30
    batch_size: int = 32
    grad_clip: float = 1.0
    seed: int = 20261212

    def __post_init__(self) -> None:
        if self.d_model < 1 or self.d_embed < 1 or self.n_bins < 2 or self.n_heads < 1:
            raise ValueError("model dimension, embedding, bin, and head counts must be valid")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_formula_layers < 0 or self.n_isomer_layers < 0:
            raise ValueError("layer counts must be non-negative")
        if self.n_slots < 1 or self.top_k < 1 or self.k_ens < 1 or self.d_prior < 1 or self.d_prior_embed < 1:
            raise ValueError("n_slots, top_k, k_ens, d_prior, and d_prior_embed must be positive")
        if not (
            0.0 <= self.dropout < 1.0
            and 0.0 <= self.prior_dropout < 1.0
            and 0.0 <= self.prior_col_dropout < 1.0
            and 0.0 <= self.engine_dropout < 1.0
        ):
            raise ValueError("dropout rates must be in [0, 1)")
        if not (0.0 < self.rival_keep_min <= 1.0):
            raise ValueError("rival_keep_min must be in (0, 1]")
        if not (0.0 <= self.withhold_prob < 1.0 and 0.0 <= self.non_np_share < 1.0):
            raise ValueError("withhold_prob and non_np_share must be in [0, 1)")
        if (
            self.zp_loss_weight < 0.0
            or self.prior_loss_weight < 0.0
            or not (0.0 <= self.mono_penalty < float("inf"))
            or not (0.0 <= self.label_smoothing < 1.0)
        ):
            raise ValueError("loss weights must be >= 0 and label_smoothing in [0, 1)")
        if self.lr <= 0.0 or self.weight_decay < 0.0 or self.prior_weight_decay < 0.0:
            raise ValueError("lr must be positive and weight decays non-negative")
        if not (0.0 <= self.ema_decay < 1.0) or self.epochs < 1 or self.batch_size < 1 or self.grad_clip <= 0.0:
            raise ValueError("optimization schedule parameters out of range")
        if self.n_peak_channels < 4 or self.n_ref_peak_channels < 0 or self.n_bag_peak_feats < 2:
            raise ValueError("peak channel and bag peak feature counts out of range")
        if self.d_peak < 1 or self.n_peak_heads < 1:
            raise ValueError("d_peak and n_peak_heads must be positive")
        if self.loss_mode not in ("ce", "hybrid_mrr"):
            raise ValueError(f"loss_mode must be 'ce' or 'hybrid_mrr', got {self.loss_mode!r}")
        if (
            self.mrr_loss_weight < 0.0
            or self.ce_present_weight < 0.0
            or self.ce_absent_weight < 0.0
            or self.mrr_tau <= 0.0
        ):
            raise ValueError("hybrid MRR loss parameters out of range")
        if self.spec_asinh_clip <= 0.0:
            raise ValueError("spec_asinh_clip must be positive")
        if self.c3_prior_col_idx < -1:
            raise ValueError("c3_prior_col_idx must be >= -1")
        if self.n_fusion_basis < 0 or self.d_fusion_spec < 0:
            raise ValueError("n_fusion_basis and d_fusion_spec must be non-negative")
        if not (0.0 <= self.fusion_dropout < 1.0):
            raise ValueError("fusion_dropout must be in [0, 1)")
        if self.d_qbit < 1:
            raise ValueError("d_qbit must be positive")
        if not (0.0 <= self.spec_att_lo <= self.spec_att_hi <= 1.0):
            raise ValueError("spec_att_lo and spec_att_hi must satisfy 0 <= lo <= hi <= 1")
        if self.spec_noise_std < 0.0:
            raise ValueError("spec_noise_std must be non-negative")


def _quantile_grid(n_bins: int) -> np.ndarray:
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    n_tail = min(len(_TAIL_QUANTILES) - 1, n_bins // 2)
    n_low = n_bins - n_tail
    low = np.linspace(0.0, 0.85, n_low + 1, dtype=np.float64)[:-1]
    if n_tail == len(_TAIL_QUANTILES) - 1:
        tail = _TAIL_QUANTILES
    else:
        tail = np.interp(
            np.linspace(0.0, 1.0, n_tail + 1, dtype=np.float64),
            np.linspace(0.0, 1.0, len(_TAIL_QUANTILES), dtype=np.float64),
            _TAIL_QUANTILES,
        )
    return np.concatenate([low, tail])


def _balanced_ple_edges(fin: np.ndarray, n_bins: int, power: float = 0.35) -> np.ndarray:
    q_grid = _quantile_grid(n_bins)
    raw = np.quantile(fin, q_grid).astype(np.float64)
    if int(np.sum(np.diff(raw) > 1e-4)) >= n_bins - 2:
        return raw.astype(np.float32)
    uniq, counts = np.unique(fin, return_counts=True)
    if uniq.size <= n_bins + 1:
        return np.pad(uniq, (0, n_bins + 1 - uniq.size), mode="edge").astype(np.float32)
    w = np.power(counts.astype(np.float64), power)
    cdf = np.cumsum(w)
    span = float(cdf[-1] - cdf[0])
    if span <= 1e-12:
        return raw.astype(np.float32)
    cdf = (cdf - cdf[0]) / span
    idx = np.clip(np.searchsorted(cdf, q_grid, side="left"), 0, uniq.size - 1)
    edges = uniq[idx].astype(np.float64, copy=True)
    edges[0] = uniq[0]
    edges[-1] = uniq[-1]
    return edges.astype(np.float32)


class FeaturePreprocessor:
    def __init__(self, n_bins: int = 20) -> None:
        if n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}")
        self.n_bins = int(n_bins)
        self.n_features: int = 0
        self.med: np.ndarray | None = None
        self.iqr: np.ndarray | None = None
        self.edges: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.med is not None and self.iqr is not None and self.edges is not None

    def fit(self, x_train: np.ndarray) -> FeaturePreprocessor:
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"x_train must be 2D, got shape {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("x_train must have at least one row")
        n_feat = arr.shape[1]
        med = np.zeros(n_feat, dtype=np.float32)
        iqr = np.ones(n_feat, dtype=np.float32)
        edges = np.zeros((n_feat, self.n_bins + 1), dtype=np.float32)
        for j in range(n_feat):
            col = arr[:, j]
            fin = col[np.isfinite(col)]
            if fin.size == 0:
                med[j] = 0.0
                iqr[j] = 1.0
                edges[j] = 0.0
                continue
            q25, q50, q75 = np.quantile(fin, [0.25, 0.50, 0.75])
            med[j] = np.float32(q50)
            span = float(q75 - q25)
            sd = float(np.std(fin))
            raw_scale = max(span, sd)
            iqr[j] = np.float32(max(raw_scale, 1e-3) if raw_scale > 1e-8 else 1.0)
            edges[j] = _balanced_ple_edges(fin, self.n_bins)
        self.n_features = n_feat
        self.med = med
        self.iqr = iqr
        self.edges = edges
        return self

    def state_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("FeaturePreprocessor must be fitted before calling state_dict()")
        assert self.med is not None and self.iqr is not None and self.edges is not None
        return {
            "n_bins": self.n_bins,
            "n_features": self.n_features,
            "med": self.med.tolist(),
            "iqr": self.iqr.tolist(),
            "edges": self.edges.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> FeaturePreprocessor:
        pp = cls(n_bins=int(state["n_bins"]))
        med = np.asarray(state["med"], dtype=np.float32)
        iqr = np.asarray(state["iqr"], dtype=np.float32)
        edges = np.asarray(state["edges"], dtype=np.float32)
        if med.ndim != 1 or iqr.shape != med.shape or edges.shape != (med.shape[0], pp.n_bins + 1):
            raise ValueError("inconsistent FeaturePreprocessor state_dict shapes")
        pp.n_features = int(med.shape[0])
        pp.med = med
        pp.iqr = iqr
        pp.edges = edges
        return pp


def _ple_buffers(
    n_features: int,
    n_bins: int,
    preprocessor: FeaturePreprocessor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if preprocessor is not None:
        if not preprocessor.is_fitted:
            raise RuntimeError("preprocessor must be fitted")
        assert preprocessor.med is not None and preprocessor.iqr is not None and preprocessor.edges is not None
        if preprocessor.n_features != n_features or preprocessor.n_bins != n_bins:
            raise ValueError(
                f"preprocessor ({preprocessor.n_features}, {preprocessor.n_bins}) != ({n_features}, {n_bins})"
            )
        med = torch.from_numpy(preprocessor.med.copy()).float()
        iqr = torch.from_numpy(preprocessor.iqr.copy()).float().clamp_min(1e-8)
        edges = torch.from_numpy(preprocessor.edges.copy()).float()
    else:
        med = torch.zeros(n_features, dtype=torch.float32)
        iqr = torch.ones(n_features, dtype=torch.float32)
        edges = torch.linspace(-2.0, 2.0, n_bins + 1, dtype=torch.float32).unsqueeze(0).expand(n_features, -1).clone()
    bin_lo = edges[:, :-1].contiguous()
    bin_hi = edges[:, 1:].contiguous()
    widths = bin_hi - bin_lo
    bin_active = widths > 1e-6
    bin_inv_w = torch.where(bin_active, 1.0 / widths.clamp_min(1e-4), torch.zeros_like(widths))
    bin_hi_max = edges[:, -1].contiguous()
    return med, iqr, bin_lo, bin_inv_w, bin_active, bin_hi_max


def _encode_asinh_ple(
    x: torch.Tensor,
    is_missing: torch.Tensor,
    med: torch.Tensor,
    iqr: torch.Tensor,
    bin_lo: torch.Tensor,
    bin_inv_w: torch.Tensor,
    bin_active: torch.Tensor,
    asinh_clip: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        miss = is_missing.bool() | ~torch.isfinite(xf)
        x_safe = torch.where(miss, med, xf)
        asinh_s = torch.asinh((x_safe - med) / iqr).clamp(-asinh_clip, asinh_clip)
        raw_ple = ((x_safe.unsqueeze(-1) - bin_lo) * bin_inv_w).clamp(0.0, 1.0)
        ple = torch.where(bin_active, raw_ple, torch.zeros_like(raw_ple))
    return asinh_s, ple, miss


class HybridPLEEncoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int,
        d_embed: int = 8,
        n_bins: int = 20,
        preprocessor: FeaturePreprocessor | None = None,
        asinh_clip: float = 6.0,
    ) -> None:
        super().__init__()
        if n_features < 1:
            raise ValueError("n_features must be >= 1")
        self.n_features = n_features
        self.d_model = d_model
        self.d_embed = d_embed
        self.n_bins = n_bins
        self.asinh_clip = asinh_clip
        med, iqr, bin_lo, bin_inv_w, bin_active, _ = _ple_buffers(n_features, n_bins, preprocessor)
        self.register_buffer("med", med)
        self.register_buffer("iqr", iqr)
        self.register_buffer("bin_lo", bin_lo)
        self.register_buffer("bin_inv_w", bin_inv_w)
        self.register_buffer("bin_active", bin_active)

        self.weight = nn.Parameter(torch.empty(n_features, n_bins + 1, d_embed))
        self.bias = nn.Parameter(torch.zeros(n_features, d_embed))
        self.miss_emb = nn.Parameter(torch.zeros(n_features, d_embed))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(n_bins + 1))

        self.proj = nn.Linear(n_features * d_embed, d_model)
        d_film = max(32, min(d_model, n_features * 2))
        self.film = nn.Sequential(
            nn.Linear(n_features, d_film),
            nn.SiLU(),
            nn.Linear(d_film, 2 * d_model),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def set_preprocessor(self, preprocessor: FeaturePreprocessor) -> None:
        med, iqr, bin_lo, bin_inv_w, bin_active, _ = _ple_buffers(self.n_features, self.n_bins, preprocessor)
        self.med.copy_(med.to(self.med.device))
        self.iqr.copy_(iqr.to(self.iqr.device))
        self.bin_lo.copy_(bin_lo.to(self.bin_lo.device))
        self.bin_inv_w.copy_(bin_inv_w.to(self.bin_inv_w.device))
        self.bin_active.copy_(bin_active.to(self.bin_active.device))

    def forward(self, x: torch.Tensor, is_missing: torch.Tensor) -> torch.Tensor:
        asinh_s, ple, miss = _encode_asinh_ple(
            x,
            is_missing,
            self.med,
            self.iqr,
            self.bin_lo,
            self.bin_inv_w,
            self.bin_active,
            asinh_clip=self.asinh_clip,
        )
        feat = torch.cat([asinh_s.unsqueeze(-1), ple], dim=-1)
        emb = torch.einsum("bnfk,fkd->bnfd", feat.to(self.weight.dtype), self.weight) + self.bias
        emb = torch.where(miss.unsqueeze(-1), self.miss_emb, emb)
        b, n = x.shape[:2]
        h = self.proj(emb.reshape(b, n, self.n_features * self.d_embed))
        gamma, beta = self.film(miss.to(h.dtype)).chunk(2, dim=-1)
        return (1.0 + gamma) * h + beta


def _unpack_fp_bits(fp_bits: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    if fp_bits.ndim != 3:
        raise ValueError(f"fp_bits must be 3D (B, K, W), got shape {tuple(fp_bits.shape)}")
    b, k = fp_bits.shape[:2]
    if fp_bits.dtype in (torch.int64, torch.uint64):
        u8 = fp_bits.contiguous().view(torch.uint8)
    elif fp_bits.dtype == torch.uint8:
        u8 = fp_bits
    else:
        raise TypeError(f"fp_bits dtype must be int64, uint64, or uint8, got {fp_bits.dtype}")
    mat_dtype = (torch.float16 if fp_bits.is_cuda else torch.float32) if dtype is None else dtype
    if k == 0:
        return torch.zeros((b, 0, u8.shape[-1] * 8), device=fp_bits.device, dtype=mat_dtype)
    shifts = 7 - torch.arange(8, device=u8.device, dtype=torch.uint8)
    bits_u8 = ((u8.unsqueeze(-1) >> shifts) & 1).reshape(b, k, -1)
    return bits_u8.to(mat_dtype)


def _pairwise_structural_from_bits(
    bits: torch.Tensor,
    fp_pop: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, k = bits.shape[:2]
    if k == 0:
        z = torch.zeros((b, 0, 0), device=bits.device, dtype=torch.float32)
        p = torch.zeros((b, 0), device=bits.device, dtype=torch.float32)
        return z, z, z, p, z
    with torch.autocast(device_type=bits.device.type, enabled=False):
        inter = torch.bmm(bits, bits.transpose(1, 2)).float()
        pop_raw = bits.float().sum(dim=-1) if fp_pop is None else fp_pop.float()
        pop = pop_raw.clamp_min(1.0)
        pop_i = pop.unsqueeze(2)
        pop_j = pop.unsqueeze(1)
        union = (pop_i + pop_j - inter).clamp_min(1.0)
        tan = (inter / union).clamp(0.0, 1.0)
        cov_ij = (inter / pop_i).clamp(0.0, 1.0)
        cov_ji = (inter / pop_j).clamp(0.0, 1.0)
        cov_min = torch.minimum(cov_ij, cov_ji)
        cov_max = torch.maximum(cov_ij, cov_ji)
        eye = torch.eye(k, device=tan.device, dtype=torch.bool).unsqueeze(0)
        tan = tan.masked_fill(eye, 0.0)
        cov_min = cov_min.masked_fill(eye, 0.0)
        cov_max = cov_max.masked_fill(eye, 0.0)
        return tan, cov_min, cov_max, pop, inter


def pairwise_structural_gpu(
    fp_bits: torch.Tensor,
    fp_pop: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bits = _unpack_fp_bits(fp_bits)
    tan, cov_min, cov_max, _, _ = _pairwise_structural_from_bits(bits, fp_pop)
    return tan, cov_min, cov_max


class CenteredSubstructureConsensus(nn.Module):
    def __init__(self, init_tau: float = 1.0) -> None:
        super().__init__()
        if init_tau <= 0.0:
            raise ValueError(f"init_tau must be positive, got {init_tau}")
        self.log_tau_bag = nn.Parameter(torch.tensor(math.log(init_tau)))
        self.log_tau_wf = nn.Parameter(torch.tensor(math.log(init_tau)))

    def forward(
        self,
        bits_f: torch.Tensor,
        pop: torch.Tensor,
        u_f_k: torch.Tensor,
        valid_k: torch.Tensor,
        same_formula_k: torch.Tensor,
    ) -> torch.Tensor:
        b, k, _ = bits_f.shape
        if k <= 1:
            return torch.zeros((b, k, 6), device=bits_f.device, dtype=torch.float32)
        with torch.autocast(device_type=bits_f.device.type, enabled=False):
            val_b = valid_k.bool()
            eye = torch.eye(k, device=bits_f.device, dtype=torch.bool).unsqueeze(0)
            bag_loo_m = (~eye) & val_b.unsqueeze(1) & val_b.unsqueeze(2)
            wf_loo_m = same_formula_k.bool() & bag_loo_m

            bag_cnt = bag_loo_m.sum(dim=-1)
            wf_cnt = wf_loo_m.sum(dim=-1)
            has_bag = val_b & (bag_cnt > 0)
            has_wf = val_b & (wf_cnt > 0)

            u_det = torch.nan_to_num(u_f_k.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            u_max = u_det.masked_fill(~val_b, float("-inf")).max(dim=-1, keepdim=True).values
            u_shift = torch.where(val_b & torch.isfinite(u_max), u_det - u_max, torch.zeros_like(u_det))
            tau_bag = torch.exp(self.log_tau_bag.float().clamp(-3.0, 3.0))
            tau_wf = torch.exp(self.log_tau_wf.float().clamp(-3.0, 3.0))

            bag_logits = (u_shift / tau_bag).clamp(min=-80.0, max=0.0).unsqueeze(1).expand(b, k, k).masked_fill(~bag_loo_m, float("-inf"))
            w_bag = torch.softmax(torch.where(has_bag.unsqueeze(-1), bag_logits, torch.zeros_like(bag_logits)), dim=-1)
            w_bag = torch.where(bag_loo_m, w_bag, torch.zeros_like(w_bag))
            u_bag = bag_loo_m.float() / bag_cnt.clamp_min(1).unsqueeze(-1).float()

            wf_logits = (u_shift / tau_wf).clamp(min=-80.0, max=0.0).unsqueeze(1).expand(b, k, k).masked_fill(~wf_loo_m, float("-inf"))
            w_wf = torch.softmax(torch.where(has_wf.unsqueeze(-1), wf_logits, torch.zeros_like(wf_logits)), dim=-1)
            w_wf = torch.where(wf_loo_m, w_wf, torch.zeros_like(w_wf))
            u_wf = wf_loo_m.float() / wf_cnt.clamp_min(1).unsqueeze(-1).float()

            bmm_dtype = torch.bfloat16 if (bits_f.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
            w_all = torch.cat([w_bag, u_bag, w_wf, u_wf], dim=1).to(bmm_dtype)
            prof_all = torch.bmm(w_all, bits_f.to(bmm_dtype)).float()
            q_spec, q_unif, wf_spec, wf_unif = prof_all.split(k, dim=1)

            bits32 = bits_f.float()
            pop_s = pop.float().clamp_min(1.0)

            d_bag_prec = (bits32 * (q_spec - q_unif)).sum(dim=-1) / pop_s
            d_bag_rec = (
                (bits32 * q_spec).sum(dim=-1) / q_spec.sum(dim=-1).clamp_min(1.0)
                - (bits32 * q_unif).sum(dim=-1) / q_unif.sum(dim=-1).clamp_min(1.0)
            )
            d_bag_miss = ((1.0 - bits32) * (q_spec - q_unif) * q_unif).sum(dim=-1) / pop_s
            d_wf_prec = (bits32 * (wf_spec - wf_unif)).sum(dim=-1) / pop_s
            d_wf_rec = (
                (bits32 * wf_spec).sum(dim=-1) / wf_spec.sum(dim=-1).clamp_min(1.0)
                - (bits32 * wf_unif).sum(dim=-1) / wf_unif.sum(dim=-1).clamp_min(1.0)
            )
            d_wf_diff_sup = ((bits32 - wf_unif) * (q_spec - q_unif)).sum(dim=-1) / pop_s

            bag_ok = has_bag.float()
            wf_ok = has_wf.float()
            return torch.stack(
                [
                    d_bag_prec * bag_ok,
                    d_bag_rec * bag_ok,
                    d_bag_miss * bag_ok,
                    d_wf_prec * wf_ok,
                    d_wf_rec * wf_ok,
                    d_wf_diff_sup * wf_ok,
                ],
                dim=-1,
            )


def pairwise_tanimoto_gpu(
    fp_bits: torch.Tensor,
    fp_pop: torch.Tensor | None = None,
) -> torch.Tensor:
    return pairwise_structural_gpu(fp_bits, fp_pop)[0]


def _centered_loo_consensus(
    scores: torch.Tensor,
    eng_ok: torch.Tensor,
    tan: torch.Tensor,
    pair_mask: torch.Tensor,
    tau: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    b, k, e = scores.shape
    m = pair_mask.unsqueeze(1) & eng_ok.transpose(1, 2).unsqueeze(2)
    cnt = m.sum(dim=-1)
    has_nb = cnt > 0
    s_scaled = (scores / tau.view(1, 1, e)).transpose(1, 2).unsqueeze(2).expand(b, e, k, k)
    logits = s_scaled.masked_fill(~m, float("-inf"))
    safe_logits = torch.where(has_nb.unsqueeze(-1), logits, torch.zeros_like(logits))
    w = torch.softmax(safe_logits, dim=-1)
    w = torch.where(m, w, torch.zeros_like(w))
    u = m.float() / cnt.clamp_min(1).unsqueeze(-1).float()
    delta = torch.einsum("bekj,bkj->bke", w - u, tan)
    return delta * valid.unsqueeze(-1).float()


class CenteredTanimotoConsensus(nn.Module):
    def __init__(self, n_engines: int, use_tanimoto: bool = True, init_tau: float = 1.0) -> None:
        super().__init__()
        if n_engines < 1:
            raise ValueError("n_engines must be >= 1")
        self.n_engines = n_engines
        self.use_tanimoto = use_tanimoto
        self.log_tau_global = nn.Parameter(torch.full((n_engines,), math.log(init_tau)))
        self.log_tau_wf = nn.Parameter(torch.full((n_engines,), math.log(init_tau)))

    def forward(
        self,
        raw_eng: torch.Tensor,
        eng_valid: torch.Tensor,
        tan: torch.Tensor | None,
        valid: torch.Tensor,
        same_formula: torch.Tensor,
    ) -> torch.Tensor:
        b, k, e = raw_eng.shape
        if not self.use_tanimoto or tan is None or k <= 1:
            return torch.zeros((b, k, 2 * e), device=raw_eng.device, dtype=torch.float32)
        with torch.autocast(device_type=raw_eng.device.type, enabled=False):
            scores_f = raw_eng.float()
            eng_ok = valid.bool().unsqueeze(-1) & eng_valid.bool() & torch.isfinite(scores_f)
            scores_safe = torch.where(eng_ok, scores_f, torch.zeros_like(scores_f))
            tan_f = tan.float()
            eye = torch.eye(k, device=raw_eng.device, dtype=torch.bool).unsqueeze(0)
            tan_clean = tan_f.masked_fill(eye, 0.0)
            val_b = valid.bool()
            base_pair = (~eye) & val_b.unsqueeze(2) & val_b.unsqueeze(1)
            wf_pair = base_pair & same_formula.bool()
            tau_g = torch.exp(self.log_tau_global.float().clamp(-4.0, 4.0))
            tau_w = torch.exp(self.log_tau_wf.float().clamp(-4.0, 4.0))
            d_global = _centered_loo_consensus(scores_safe, eng_ok, tan_clean, base_pair, tau_g, val_b)
            d_wf = _centered_loo_consensus(scores_safe, eng_ok, tan_clean, wf_pair, tau_w, val_b)
            return torch.cat([d_global, d_wf], dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (d,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class TabMLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        k_ens: int,
        bias: bool = True,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_ens = k_ens
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.r = nn.Parameter(torch.empty(k_ens, in_features))
        self.s = nn.Parameter(torch.empty(k_ens, out_features))
        if zero_init:
            nn.init.zeros_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)
        else:
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            if self.bias is not None:
                bound = 1.0 / math.sqrt(in_features)
                nn.init.uniform_(self.bias, -bound, bound)
        nn.init.normal_(self.r, mean=1.0, std=0.1)
        nn.init.normal_(self.s, mean=1.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        extra = x.ndim - 3
        r = self.r.to(x.dtype).view(1, self.k_ens, *([1] * extra), self.in_features)
        y = F.linear(x * r, self.weight)
        s = self.s.to(y.dtype).view(1, self.k_ens, *([1] * extra), self.out_features)
        y = y * s
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y


class _TabMSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, k_ens: int, dropout: float, mult: int = 2) -> None:
        super().__init__()
        self.norm = _RMSNorm(d_model)
        self.w_gv = TabMLinear(d_model, 2 * mult * d_model, k_ens)
        self.w_out = TabMLinear(mult * d_model, d_model, k_ens)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, apply_dropout: bool = True) -> torch.Tensor:
        gate, val = self.w_gv(self.norm(x)).chunk(2, dim=-1)
        h = self.w_out(F.silu(gate) * val)
        if apply_dropout and self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout)
        return x + h


class _InducedSetSummary(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_slots: int, k_ens: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_slots = n_slots
        self.dropout = dropout

        self.slots = nn.Parameter(torch.empty(1, k_ens, n_slots, d_model))
        nn.init.normal_(self.slots, mean=0.0, std=1.0 / math.sqrt(d_model))

        self.norm_in = _RMSNorm(d_model)
        self.slot_q = TabMLinear(d_model, d_model, k_ens, bias=False)
        self.cand_kv = TabMLinear(d_model, 2 * d_model, k_ens, bias=False)
        self.slot_out = TabMLinear(d_model, d_model, k_ens, bias=False)

        self.norm_slot = _RMSNorm(d_model)
        self.cand_q = TabMLinear(d_model, d_model, k_ens, bias=False)
        self.slot_kv = TabMLinear(d_model, 2 * d_model, k_ens, bias=False)
        self.cand_out = TabMLinear(d_model, d_model, k_ens, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, k_ens, n, d = x.shape
        bk = b * k_ens
        p = self.dropout if self.training else 0.0
        h = self.norm_in(x)

        slots = self.slots.expand(b, -1, -1, -1)
        q1 = self.slot_q(slots).reshape(bk, self.n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        k1, v1 = (
            self.cand_kv(h)
            .reshape(bk, n, 2, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q1 = F.rms_norm(q1, (self.head_dim,))
        k1 = F.rms_norm(k1, (self.head_dim,))

        val_b = valid.bool()
        has_any = val_b.any(dim=1, keepdim=True)
        k_mask = (val_b | ~has_any).unsqueeze(1).expand(b, k_ens, n).reshape(bk, 1, 1, n)
        slot_ctx = F.scaled_dot_product_attention(q1, k1, v1, attn_mask=k_mask, dropout_p=p)
        slot_ctx = slot_ctx.transpose(1, 2).reshape(b, k_ens, self.n_slots, d)
        slot_ctx = slots + self.slot_out(slot_ctx) * has_any[:, None, :, None].to(slot_ctx.dtype)

        s_norm = self.norm_slot(slot_ctx)
        q2 = self.cand_q(h).reshape(bk, n, self.n_heads, self.head_dim).transpose(1, 2)
        k2, v2 = (
            self.slot_kv(s_norm)
            .reshape(bk, self.n_slots, 2, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q2 = F.rms_norm(q2, (self.head_dim,))
        k2 = F.rms_norm(k2, (self.head_dim,))
        cand_ctx = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=p)
        cand_ctx = cand_ctx.transpose(1, 2).reshape(b, k_ens, n, d)
        out = self.cand_out(cand_ctx)
        if p > 0.0:
            out = F.dropout(out, p=p)
        return (x + out) * val_b[:, None, :, None].to(x.dtype)


class _RMSNormTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, ffn_mult: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = _RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = _RMSNorm(d_model)
        self.w_gv = nn.Linear(d_model, 2 * ffn_mult * d_model, bias=False)
        self.w_out = nn.Linear(ffn_mult * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq, d = x.shape
        p = self.dropout if self.training else 0.0
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(bsz, seq, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = F.rms_norm(q, (self.head_dim,))
        k = F.rms_norm(k, (self.head_dim,))
        mask = attn_mask.to(q.dtype) if (attn_mask is not None and attn_mask.is_floating_point()) else attn_mask
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        h = self.out(a.transpose(1, 2).reshape(bsz, seq, d))
        if p > 0.0:
            h = F.dropout(h, p=p)
        x = x + h
        gate, val = self.w_gv(self.norm2(x)).chunk(2, dim=-1)
        f = self.w_out(F.silu(gate) * val)
        if p > 0.0:
            f = F.dropout(f, p=p)
        return x + f


def _group_logsumexp(
    x: torch.Tensor,
    gid: torch.Tensor,
    valid: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    xf = x.float()
    neg_inf = torch.full((xf.shape[0], n_groups), float("-inf"), device=xf.device, dtype=torch.float32)
    xm = torch.where(valid, xf, torch.tensor(float("-inf"), device=xf.device, dtype=torch.float32))
    g_max = neg_inf.scatter_reduce(1, gid, xm, reduce="amax", include_self=True)
    g_has = torch.isfinite(g_max)
    g_max_safe = torch.where(g_has, g_max, torch.zeros_like(g_max)).detach()
    shifted = (xf - g_max_safe.gather(1, gid)).clamp(max=0.0)
    exp_x = torch.where(valid, torch.exp(shifted), torch.zeros_like(xf))
    g_sum = torch.zeros((xf.shape[0], n_groups), device=xf.device, dtype=torch.float32).scatter_add_(1, gid, exp_x)
    return torch.where(g_has, g_max_safe + torch.log(g_sum.clamp_min(1e-30)), torch.zeros_like(g_max_safe))


def within_group(
    base: torch.Tensor,
    delta: torch.Tensor,
    group_id: torch.Tensor,
    valid: torch.Tensor,
    n_groups: int | None = None,
) -> torch.Tensor:
    with torch.autocast(device_type=base.device.type, enabled=False):
        base_f = base.float()
        delta_f = delta.float()
        val_b = valid.bool()
        if base_f.ndim == 3:
            b, k_ens, k = base_f.shape
            bk = b * k_ens
            base_2d = base_f.reshape(bk, k)
            delta_2d = delta_f.reshape(bk, k)
            gid_in = group_id.unsqueeze(1).expand(b, k_ens, k).reshape(bk, k)
            val_2d = val_b.unsqueeze(1).expand(b, k_ens, k).reshape(bk, k)
        elif base_f.ndim == 2:
            base_2d = base_f
            delta_2d = delta_f
            gid_in = group_id
            val_2d = val_b
        else:
            raise ValueError(f"base must be 2D or 3D, got shape {tuple(base_f.shape)}")

        if n_groups is None:
            if not val_2d.any():
                return base_f
            n_groups = int(gid_in.masked_fill(~val_2d, 0).max().item()) + 1
        gid = gid_in.clamp(0, n_groups - 1)
        z_before = _group_logsumexp(base_2d, gid, val_2d, n_groups)
        z_after = _group_logsumexp(base_2d + delta_2d, gid, val_2d, n_groups)
        shift = (z_after - z_before).gather(1, gid)
        out_2d = torch.where(val_2d, base_2d + delta_2d - shift, base_2d)
        return out_2d.reshape(base_f.shape)


class PriorTower(nn.Module):
    def __init__(
        self,
        n_prior: int,
        n_bins: int,
        d_prior: int,
        dropout: float,
        monotone_prior_idx: Sequence[int] = (),
        monotone_all_idx: Sequence[int] | None = None,
        k_ens: int = 8,
        d_embed: int = 4,
        col_dropout: float = 0.15,
        preprocessor: FeaturePreprocessor | None = None,
        use_set_context: bool = True,
        n_fusion_basis: int = 0,
    ) -> None:
        super().__init__()
        if n_prior < 1:
            raise ValueError("n_prior must be >= 1")
        if k_ens < 1 or d_embed < 1 or d_prior < 1:
            raise ValueError("k_ens, d_embed, and d_prior must be positive")
        if not (0.0 <= col_dropout < 1.0):
            raise ValueError("col_dropout must be in [0, 1)")
        if n_fusion_basis < 0:
            raise ValueError("n_fusion_basis must be >= 0")
        mono = tuple(dict.fromkeys(int(i) for i in monotone_prior_idx))
        for idx in mono:
            if not (0 <= idx < n_prior):
                raise ValueError(f"monotone_prior_idx {idx} out of range [0, {n_prior})")
        mono_all = mono if monotone_all_idx is None else tuple(dict.fromkeys(int(i) for i in monotone_all_idx))
        for idx in mono_all:
            if not (0 <= idx < n_prior):
                raise ValueError(f"monotone_all_idx {idx} out of range [0, {n_prior})")

        self.n_prior = n_prior
        self.n_bins = n_bins
        self.d_prior = d_prior
        self.dropout = dropout
        self.k_ens = k_ens
        self.d_embed = d_embed
        self.col_dropout = col_dropout
        self.monotone_prior_idx = mono
        self.monotone_all_idx = mono_all
        self.use_set_context = use_set_context
        self.n_fusion_basis = n_fusion_basis

        med, iqr, bin_lo, bin_inv_w, bin_active, bin_hi_max = _ple_buffers(n_prior, n_bins, preprocessor)
        self.register_buffer("med", med)
        self.register_buffer("iqr", iqr)
        self.register_buffer("bin_lo", bin_lo)
        self.register_buffer("bin_inv_w", bin_inv_w)
        self.register_buffer("bin_active", bin_active)
        self.register_buffer("bin_hi_max", bin_hi_max)
        self.register_buffer("mono_idx", torch.tensor(mono, dtype=torch.long))
        self.register_buffer("mono_all_idx", torch.tensor(mono_all, dtype=torch.long))

        n_mono = len(mono)
        if n_mono > 0:
            self.w_mono = nn.Parameter(torch.full((n_mono, n_bins), -2.0))
            self.w_mono_tail = nn.Parameter(torch.full((n_mono,), -2.5))
            self.miss_gam = nn.Parameter(torch.zeros(n_mono))
        else:
            self.register_parameter("w_mono", None)
            self.register_parameter("w_mono_tail", None)
            self.register_parameter("miss_gam", None)
        self.gam_bias = nn.Parameter(torch.zeros(()))

        self.ple_weight = nn.Parameter(torch.empty(n_prior, n_bins + 1, d_embed))
        self.ple_bias = nn.Parameter(torch.zeros(n_prior, d_embed))
        self.ple_miss_emb = nn.Parameter(torch.zeros(n_prior, d_embed))
        nn.init.normal_(self.ple_weight, 0.0, 1.0 / math.sqrt(n_bins + 1))

        self.in_proj = nn.Linear(n_prior * d_embed, d_prior)
        d_film = max(32, min(d_prior, n_prior * 2))
        self.film = nn.Sequential(
            nn.Linear(n_prior, d_film),
            nn.SiLU(),
            nn.Linear(d_film, 2 * d_prior),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.block1 = _TabMSwiGLUBlock(d_prior, k_ens, dropout, mult=2)
        self.block2 = _TabMSwiGLUBlock(d_prior, k_ens, dropout, mult=2)
        self.out_norm = _RMSNorm(d_prior)
        self.out_head = TabMLinear(d_prior, 1, k_ens, zero_init=True)
        if n_fusion_basis > 0:
            self.basis_head: TabMLinear | None = TabMLinear(d_prior, n_fusion_basis, k_ens)
            nn.init.normal_(self.basis_head.weight, mean=0.0, std=0.02)
            assert self.basis_head.bias is not None
            nn.init.zeros_(self.basis_head.bias)
        else:
            self.basis_head = None

        if use_set_context:
            self.ctx_norm: _RMSNorm | None = _RMSNorm(3 * d_prior)
            self.ctx_proj: nn.Linear | None = nn.Linear(3 * d_prior, d_prior)
            nn.init.zeros_(self.ctx_proj.weight)
            nn.init.zeros_(self.ctx_proj.bias)
        else:
            self.ctx_norm = None
            self.ctx_proj = None

    def set_preprocessor(self, preprocessor: FeaturePreprocessor) -> None:
        med, iqr, bin_lo, bin_inv_w, bin_active, bin_hi_max = _ple_buffers(self.n_prior, self.n_bins, preprocessor)
        self.med.copy_(med.to(self.med.device))
        self.iqr.copy_(iqr.to(self.iqr.device))
        self.bin_lo.copy_(bin_lo.to(self.bin_lo.device))
        self.bin_inv_w.copy_(bin_inv_w.to(self.bin_inv_w.device))
        self.bin_active.copy_(bin_active.to(self.bin_active.device))
        self.bin_hi_max.copy_(bin_hi_max.to(self.bin_hi_max.device))

    def _gam_from_encoded(
        self,
        asinh_s: torch.Tensor,
        ple: torch.Tensor,
        miss: torch.Tensor,
    ) -> torch.Tensor:
        if len(self.monotone_prior_idx) == 0:
            return self.gam_bias.expand(asinh_s.shape[0], asinh_s.shape[1])
        assert self.w_mono is not None and self.w_mono_tail is not None and self.miss_gam is not None
        m_ple = ple.index_select(2, self.mono_idx)
        m_asinh = asinh_s.index_select(2, self.mono_idx).clamp(-4.0, 4.0)
        m_miss = miss.index_select(2, self.mono_idx)
        slopes = F.softplus(self.w_mono) / float(self.n_bins)
        tail_w = F.softplus(self.w_mono_tail) * 0.1
        term = (m_ple * slopes).sum(dim=-1) + m_asinh * tail_w
        term = torch.where(m_miss, self.miss_gam, term)
        return term.sum(dim=-1) + self.gam_bias

    def gam_forward(self, x_prior: torch.Tensor, m_prior: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x_prior.device.type, enabled=False):
            asinh_s, ple, miss = _encode_asinh_ple(
                x_prior, m_prior, self.med, self.iqr, self.bin_lo, self.bin_inv_w, self.bin_active, asinh_clip=4.0
            )
            return self._gam_from_encoded(asinh_s, ple, miss).unsqueeze(1)

    def _encode_stem(
        self,
        x_prior: torch.Tensor,
        m_prior: torch.Tensor,
        apply_col_drop: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=x_prior.device.type, enabled=False):
            asinh_s, ple, miss = _encode_asinh_ple(
                x_prior, m_prior, self.med, self.iqr, self.bin_lo, self.bin_inv_w, self.bin_active, asinh_clip=4.0
            )
            gam = self._gam_from_encoded(asinh_s, ple, miss)
            asinh_c = asinh_s.clamp(-4.0, 4.0)
            feat = torch.cat([asinh_c.unsqueeze(-1), ple], dim=-1)
        b, n = x_prior.shape[:2]
        if apply_col_drop and self.training and self.col_dropout > 0.0:
            col_drop = torch.rand((b, 1, self.n_prior), device=x_prior.device) < self.col_dropout
            if self.n_prior > 1:
                all_drop = col_drop.all(dim=-1, keepdim=True)
                keep_idx = torch.randint(0, self.n_prior, (b, 1), device=x_prior.device)
                col_drop = col_drop & ~(all_drop & F.one_hot(keep_idx, self.n_prior).bool())
            miss_eff = miss | col_drop
        else:
            miss_eff = miss
        emb = torch.einsum("bnfk,fkd->bnfd", feat.to(self.ple_weight.dtype), self.ple_weight)
        emb = emb + self.ple_bias.to(emb.dtype)
        emb = torch.where(miss_eff.unsqueeze(-1), self.ple_miss_emb.to(emb.dtype), emb)
        h = self.in_proj(emb.reshape(b, n, self.n_prior * self.d_embed))
        gamma, beta = self.film(miss_eff.to(h.dtype)).chunk(2, dim=-1)
        h = (1.0 + gamma) * h + beta
        return gam, h

    def _compute_set_means(
        self,
        h: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor | None,
        f_max: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = h.shape
        with torch.autocast(device_type=h.device.type, enabled=False):
            val_b = valid.bool()
            val_f = val_b.float().unsqueeze(-1)
            hf = h.float()
            bag_cnt = val_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            bag_mean_h = (hf * val_f).sum(dim=1, keepdim=True) / bag_cnt
            if formula_id is not None:
                if f_max is None:
                    f_max_eff = int(formula_id.masked_fill(~val_b, 0).max().item()) + 1 if val_b.any() else 1
                else:
                    f_max_eff = f_max
                fid = formula_id.clamp(0, f_max_eff - 1)
                f_cnt = torch.zeros((b, f_max_eff), device=h.device, dtype=torch.float32)
                f_cnt.scatter_add_(1, fid, val_b.float())
                fid_d = fid.unsqueeze(-1).expand(b, n, self.d_prior)
                f_sum = torch.zeros((b, f_max_eff, self.d_prior), device=h.device, dtype=torch.float32)
                f_sum.scatter_add_(1, fid_d, hf * val_f)
                wf_mean_f = f_sum / f_cnt.clamp_min(1.0).unsqueeze(-1)
                wf_mean_h = wf_mean_f.gather(1, fid_d)
            else:
                wf_mean_h = bag_mean_h
            return bag_mean_h, wf_mean_h

    def _forward_body(
        self,
        x_prior: torch.Tensor,
        m_prior: torch.Tensor,
        apply_col_drop: bool = True,
        apply_dropout: bool = True,
        valid: torch.Tensor | None = None,
        formula_id: torch.Tensor | None = None,
        f_max: int | None = None,
        frozen_means: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gam, h = self._encode_stem(x_prior, m_prior, apply_col_drop=apply_col_drop)
        b, n = x_prior.shape[:2]
        if self.use_set_context and self.ctx_norm is not None and self.ctx_proj is not None:
            if valid is not None:
                val_b = valid.bool()
                if frozen_means is not None:
                    bag_mean_h, wf_mean_h = frozen_means
                else:
                    bag_mean_h, wf_mean_h = self._compute_set_means(h, val_b, formula_id, f_max)
                with torch.autocast(device_type=x_prior.device.type, enabled=False):
                    hf = h.float()
                    ctx = torch.cat([hf, hf - bag_mean_h, hf - wf_mean_h], dim=-1).to(h.dtype)
                h = h + self.ctx_proj(self.ctx_norm(ctx)) * val_b.unsqueeze(-1).to(h.dtype)
            else:
                z_ctx = torch.zeros((b, n, 3 * self.d_prior), device=h.device, dtype=h.dtype)
                h = h + self.ctx_proj(self.ctx_norm(z_ctx)) * 0.0
        h = h.unsqueeze(1).expand(b, self.k_ens, n, self.d_prior)
        h = self.block1(h, apply_dropout=apply_dropout)
        h = self.block2(h, apply_dropout=apply_dropout)
        return gam, self.out_norm(h)

    def forward_with_basis(
        self,
        x_prior: torch.Tensor,
        m_prior: torch.Tensor,
        valid: torch.Tensor | None = None,
        formula_id: torch.Tensor | None = None,
        f_max: int | None = None,
        frozen_means: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        apply_col_drop: bool = True,
        apply_dropout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        gam, h_out = self._forward_body(
            x_prior,
            m_prior,
            apply_col_drop=apply_col_drop,
            apply_dropout=apply_dropout,
            valid=valid,
            formula_id=formula_id,
            f_max=f_max,
            frozen_means=frozen_means,
        )
        res = self.out_head(h_out).squeeze(-1).float()
        prior_logits = gam.unsqueeze(1) + res
        if self.basis_head is None:
            return prior_logits, None
        raw_b = self.basis_head(h_out)
        with torch.autocast(device_type=x_prior.device.type, enabled=False):
            basis = 10.0 * torch.tanh(raw_b.float() / 10.0)
            obs_any = (~m_prior.bool()).any(dim=-1)
            has_prior = (valid.bool() & obs_any) if valid is not None else obs_any
            basis = torch.where(has_prior[:, None, :, None], basis, torch.zeros_like(basis))
        return prior_logits, basis

    def forward(
        self,
        x_prior: torch.Tensor,
        m_prior: torch.Tensor,
        apply_col_drop: bool = True,
        apply_dropout: bool = True,
        valid: torch.Tensor | None = None,
        formula_id: torch.Tensor | None = None,
        f_max: int | None = None,
        frozen_means: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        gam, h_out = self._forward_body(
            x_prior,
            m_prior,
            apply_col_drop=apply_col_drop,
            apply_dropout=apply_dropout,
            valid=valid,
            formula_id=formula_id,
            f_max=f_max,
            frozen_means=frozen_means,
        )
        res = self.out_head(h_out).squeeze(-1).float()
        return gam.unsqueeze(1) + res

    def monotonicity_penalty(
        self,
        x_prior: torch.Tensor,
        m_prior: torch.Tensor,
        valid: torch.Tensor,
        base_logits: torch.Tensor | None,
        col_local_idx: int,
        delta: torch.Tensor,
        x_max: torch.Tensor | None = None,
        formula_id: torch.Tensor | None = None,
        f_max: int | None = None,
    ) -> torch.Tensor:
        if not (0 <= col_local_idx < self.n_prior):
            raise ValueError(f"col_local_idx {col_local_idx} out of range [0, {self.n_prior})")
        del base_logits
        with torch.autocast(device_type=x_prior.device.type, enabled=False):
            col_x = x_prior[:, :, col_local_idx].float()
            obs = valid.bool() & ~m_prior[:, :, col_local_idx].bool() & torch.isfinite(col_x)
            col_iqr = self.iqr[col_local_idx].float()
            step = delta.to(device=x_prior.device, dtype=torch.float32).clamp_min(0.0) * col_iqr
            if x_max is not None:
                xm = x_max.to(device=x_prior.device, dtype=torch.float32)
                upper = xm[col_local_idx] if (xm.ndim == 1 and xm.shape[0] == self.n_prior) else xm
            else:
                upper = self.bin_hi_max[col_local_idx].float()
            eff_step = torch.minimum(step, (upper - col_x).clamp_min(0.0))
            x_hi = x_prior.float().clone()
            x_hi[:, :, col_local_idx] = torch.where(obs, col_x + eff_step, col_x)
            active = obs & (eff_step > 0.0)
        x_both = torch.cat([x_prior.float(), x_hi], dim=0)
        m_both = torch.cat([m_prior, m_prior], dim=0)
        v_both = torch.cat([valid, valid], dim=0)
        f_both = torch.cat([formula_id, formula_id], dim=0) if formula_id is not None else None
        frozen_both: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.use_set_context and self.ctx_norm is not None and self.ctx_proj is not None:
            _, h_lo = self._encode_stem(x_prior.float(), m_prior, apply_col_drop=False)
            bm_lo, wm_lo = self._compute_set_means(h_lo, valid, formula_id, f_max)
            bm_f = bm_lo.detach()
            wm_f = wm_lo.detach()
            frozen_both = (torch.cat([bm_f, bm_f], dim=0), torch.cat([wm_f, wm_f], dim=0))
        both_logits, both_basis = self.forward_with_basis(
            x_both,
            m_both,
            valid=v_both,
            formula_id=f_both,
            f_max=f_max,
            frozen_means=frozen_both,
            apply_col_drop=False,
            apply_dropout=False,
        )
        lo_logits, hi_logits = both_logits.chunk(2, dim=0)
        with torch.autocast(device_type=x_prior.device.type, enabled=False):
            pen = F.relu(lo_logits.float() - hi_logits.float())
            mask = active.unsqueeze(1).expand_as(pen)
            mask_f = mask.float()
            denom = mask_f.sum().clamp_min(1.0)
            loss = (pen * mask_f).sum() / denom
            if both_basis is not None:
                basis_lo, basis_hi = both_basis.chunk(2, dim=0)
                pen_b = F.relu(basis_lo.float() - basis_hi.float()).pow(2).mean(dim=-1)
                loss = loss + (pen_b * mask_f).sum() / denom
            return loss


def _query_summary(
    scores: torch.Tensor,
    valid: torch.Tensor,
    n_formulas: torch.Tensor,
) -> torch.Tensor:
    b, k_ens, n = scores.shape
    val_b = valid.bool()
    val_3d = val_b.unsqueeze(1).expand(b, k_ens, n)
    n_val = val_b.sum(dim=1)
    has_any = n_val > 0
    s_m = torch.where(val_3d, scores, torch.tensor(float("-inf"), device=scores.device, dtype=torch.float32))
    s_max_raw = s_m.max(dim=-1).values
    s_max = torch.where(has_any.unsqueeze(1), s_max_raw, torch.zeros_like(s_max_raw))
    shifted = (scores - s_max.detach().unsqueeze(-1)).clamp(max=0.0)
    exp_s = torch.where(val_3d, torch.exp(shifted), torch.zeros_like(scores))
    sum_exp = exp_s.sum(dim=-1)
    lse = torch.where(has_any.unsqueeze(1), s_max + torch.log(sum_exp.clamp_min(1e-30)), torch.zeros_like(s_max))

    probs = exp_s / sum_exp.clamp_min(1e-30).unsqueeze(-1)
    expected_s = (probs * torch.where(val_3d, scores, torch.zeros_like(scores))).sum(dim=-1)
    ent = torch.where(has_any.unsqueeze(1), (lse - expected_s).clamp_min(0.0), torch.zeros_like(lse))

    if n >= 2:
        top2 = torch.topk(s_m, k=2, dim=-1).values
        top2_safe = torch.where(torch.isfinite(top2), top2, torch.zeros_like(top2))
        gap = torch.where((n_val >= 2).unsqueeze(1), (top2_safe[..., 0] - top2_safe[..., 1]).clamp_min(0.0), torch.zeros_like(lse))
    else:
        gap = torch.zeros_like(lse)

    log_nv = torch.log1p(n_val.float()).unsqueeze(1).expand(b, k_ens)
    log_nf = torch.log1p(n_formulas.float()).unsqueeze(1).expand(b, k_ens)
    return torch.stack([lse, s_max, gap, ent, log_nv, log_nf], dim=-1)


def _within_formula_eng_contrast(
    raw_eng_k: torch.Tensor,
    eng_valid_k: torch.Tensor,
    fid_k: torch.Tensor,
    valid_k: torch.Tensor,
    f_max: int,
) -> torch.Tensor:
    with torch.autocast(device_type=raw_eng_k.device.type, enabled=False):
        b, k_sel, e = raw_eng_k.shape
        raw_f = raw_eng_k.float()
        eng_ok = valid_k.bool().unsqueeze(-1) & eng_valid_k.bool() & torch.isfinite(raw_f)
        raw_safe = torch.where(eng_ok, raw_f, torch.zeros_like(raw_f))
        fid_e = fid_k.clamp(0, f_max - 1).unsqueeze(-1).expand(b, k_sel, e)
        wf_cnt_f = torch.zeros((b, f_max, e), device=raw_f.device, dtype=torch.float32)
        wf_cnt_f.scatter_add_(1, fid_e, eng_ok.float())
        wf_sum_f = torch.zeros((b, f_max, e), device=raw_f.device, dtype=torch.float32)
        wf_sum_f.scatter_add_(1, fid_e, raw_safe)
        wf_mean_f = wf_sum_f / wf_cnt_f.clamp_min(1.0)
        neg_inf = torch.full((b, f_max, e), float("-inf"), device=raw_f.device, dtype=torch.float32)
        raw_m = torch.where(eng_ok, raw_f, torch.tensor(float("-inf"), device=raw_f.device, dtype=torch.float32))
        wf_max_f = neg_inf.scatter_reduce(1, fid_e, raw_m, reduce="amax", include_self=True)
        wf_cnt = wf_cnt_f.gather(1, fid_e)
        wf_mean = wf_mean_f.gather(1, fid_e)
        wf_max = wf_max_f.gather(1, fid_e)
        active = eng_ok & (wf_cnt > 1.5)
        wf_gap = torch.where(active, raw_safe - wf_max, torch.zeros_like(raw_safe))
        wf_diff = torch.where(active, raw_safe - wf_mean, torch.zeros_like(raw_safe))
        return torch.cat([wf_gap, wf_diff], dim=-1)


class PeakCompetitionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_peak_channels: int = 4,
        n_ref_peak_channels: int = 0,
        n_bag_peak_feats: int = 12,
        d_peak: int = 48,
        n_peak_heads: int = 4,
    ) -> None:
        super().__init__()
        if (
            d_model < 1
            or n_peak_channels < 4
            or n_ref_peak_channels < 0
            or n_bag_peak_feats < 2
            or d_peak < 1
            or n_peak_heads < 1
        ):
            raise ValueError("invalid PeakCompetitionBlock dimensions")
        self.d_model = d_model
        self.n_peak_channels = n_peak_channels
        self.n_ref_peak_channels = n_ref_peak_channels
        self.n_bag_peak_feats = n_bag_peak_feats
        self.d_peak = d_peak
        self.n_peak_heads = n_peak_heads

        q_dim = (n_bag_peak_feats - 1) + 3
        c_dim = (6 + n_peak_channels) + 4 + (n_ref_peak_channels + 1 if n_ref_peak_channels > 0 else 0)
        f_in = c_dim + q_dim

        self.log_rival_tau = nn.Parameter(torch.tensor(0.0))
        self.peak_mlp = nn.Sequential(
            nn.Linear(f_in, d_peak),
            nn.SiLU(),
            nn.Linear(d_peak, d_peak),
        )
        self.peak_attn_head = nn.Linear(q_dim, n_peak_heads)
        self.out_norm = _RMSNorm((n_peak_heads + 2) * d_peak)
        self.out_proj = nn.Linear((n_peak_heads + 2) * d_peak, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        peak_cand: torch.Tensor,
        peak_cand_valid: torch.Tensor,
        bag_peak_feat: torch.Tensor,
        valid: torch.Tensor,
        same_formula: torch.Tensor,
        ref_peak_cand: torch.Tensor | None = None,
        u_f_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, k, p, _ = peak_cand.shape
        if k == 0 or p == 0:
            return torch.zeros((b, k, self.d_model), device=peak_cand.device, dtype=self.out_proj.weight.dtype)

        with torch.autocast(device_type=peak_cand.device.type, enabled=False):
            cand_ok = valid.bool() & peak_cand_valid.bool()
            pk_ok = bag_peak_feat[..., -1].float() > 0.5
            cell_ok = cand_ok.unsqueeze(2) & pk_ok.unsqueeze(1)

            pc = torch.nan_to_num(peak_cand.float(), nan=0.0, posinf=0.0, neginf=0.0)
            ll = torch.where(cell_ok, pc[..., 0].clamp(-25.0, 10.0), torch.zeros_like(pc[..., 0]))
            exp = torch.where(cell_ok, pc[..., 1], torch.zeros_like(pc[..., 1]))
            llr = torch.where(cell_ok, pc[..., 2].clamp(-25.0, 25.0), torch.zeros_like(pc[..., 2]))
            matched = torch.where(cell_ok, pc[..., 3], torch.zeros_like(pc[..., 3]))

            bpf = torch.nan_to_num(bag_peak_feat.float(), nan=0.0, posinf=0.0, neginf=0.0)
            bpf_ctx = torch.where(pk_ok.unsqueeze(-1), bpf[..., :-1], torch.zeros_like(bpf[..., :-1]))

            eye = torch.eye(k, device=peak_cand.device, dtype=torch.bool).unsqueeze(0)
            wf_m = (same_formula.bool() | eye) & cand_ok.unsqueeze(1) & cand_ok.unsqueeze(2)
            wf_cnt = wf_m.sum(dim=-1)
            has_wf = cand_ok & (wf_cnt > 1)
            wf_cell_ok = has_wf.unsqueeze(-1) & pk_ok.unsqueeze(1)
            wf_f = wf_m.float() / wf_cnt.clamp_min(1).unsqueeze(-1).float()

            wf_means = torch.bmm(wf_f, torch.cat([ll, exp, ll * ll], dim=-1))
            wf_mean_ll, wf_mean_exp, wf_mean_ll2 = wf_means.split(p, dim=-1)
            wf_var_ll = (wf_mean_ll2 - wf_mean_ll * wf_mean_ll).clamp_min(0.0)
            wf_std_ll = (wf_var_ll + 1e-6).sqrt()

            idx = torch.arange(k, device=peak_cand.device, dtype=torch.int64).view(1, 1, k)
            canon_gid = torch.where(wf_m, idx, k).amin(dim=-1).clamp(max=k - 1)

            max_in_list = [ll, llr]
            ref_clean: torch.Tensor | None = None
            has_ref_in = self.n_ref_peak_channels > 0 and ref_peak_cand is not None
            if has_ref_in:
                assert ref_peak_cand is not None
                rc = torch.nan_to_num(ref_peak_cand.float(), nan=0.0, posinf=0.0, neginf=0.0)
                ref_clean = torch.where(cell_ok.unsqueeze(-1), rc, torch.zeros_like(rc))
                max_in_list.append(ref_clean[..., 0])

            max_in = torch.cat(max_in_list, dim=-1)
            max_m = torch.where(cand_ok.unsqueeze(-1), max_in, torch.tensor(float("-inf"), device=peak_cand.device, dtype=torch.float32))
            neg_inf = torch.full_like(max_in, float("-inf"))
            gid_exp = canon_gid.unsqueeze(-1).expand_as(max_in)
            wf_max_all = neg_inf.scatter_reduce(1, gid_exp, max_m, reduce="amax", include_self=True).gather(1, gid_exp)
            if has_ref_in:
                wf_max_ll, wf_max_llr, wf_max_ref0 = wf_max_all.split(p, dim=-1)
            else:
                wf_max_ll, wf_max_llr = wf_max_all.split(p, dim=-1)
                wf_max_ref0 = None

            wf_gap_ll = torch.where(wf_cell_ok, ll - wf_max_ll, torch.zeros_like(ll))
            wf_z_ll = torch.where(wf_cell_ok, ((ll - wf_mean_ll) / (wf_std_ll + 0.25)).clamp(-6.0, 6.0), torch.zeros_like(ll))
            wf_uniq_exp = torch.where(wf_cell_ok, exp - wf_mean_exp, torch.zeros_like(exp))
            wf_gap_llr = torch.where(wf_cell_ok, llr - wf_max_llr, torch.zeros_like(llr))

            cand_ok_f = cand_ok.float().unsqueeze(-1)
            bag_cnt = cand_ok.float().sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
            bag_mean_ll = (ll * cand_ok_f).sum(dim=1, keepdim=True) / bag_cnt
            bag_std_ll = (((ll - bag_mean_ll).pow(2) * cand_ok_f).sum(dim=1, keepdim=True) / bag_cnt).clamp_min(0.0).sqrt()
            bag_std_ll = torch.where(pk_ok.unsqueeze(1), bag_std_ll, torch.zeros_like(bag_std_ll))
            has_any_cand = cand_ok.any(dim=1, keepdim=True).unsqueeze(-1)
            bag_max_ll = ll.masked_fill(~cand_ok.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
            bag_max_ll = torch.where(has_any_cand, bag_max_ll, torch.zeros_like(bag_max_ll))
            bag_gap_ll = torch.where(cell_ok, ll - bag_max_ll, torch.zeros_like(ll))
            bag_mean_exp = (exp * cand_ok_f).sum(dim=1, keepdim=True) / bag_cnt
            bag_uniq_exp = torch.where(cell_ok, exp - bag_mean_exp, torch.zeros_like(exp))
            peak_rarity = 1.0 - ((matched * cand_ok_f).sum(dim=1, keepdim=True) / bag_cnt)
            peak_rarity = torch.where(pk_ok.unsqueeze(1), peak_rarity, torch.zeros_like(peak_rarity))

            if u_f_k is not None:
                u_det = torch.nan_to_num(u_f_k.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                u_max = u_det.masked_fill(~cand_ok, float("-inf")).max(dim=-1, keepdim=True).values
                u_shift = torch.where(cand_ok & torch.isfinite(u_max), u_det - u_max, torch.zeros_like(u_det))
                tau_r = torch.exp(self.log_rival_tau.float().clamp(-2.0, 3.0))
                scaled = (u_shift / tau_r).clamp(min=-80.0, max=0.0)

                wf_loo_m = same_formula.bool() & (~eye) & cand_ok.unsqueeze(1) & cand_ok.unsqueeze(2)
                wf_loo_cnt = wf_loo_m.sum(dim=-1)
                has_wf_rival = cand_ok & (wf_loo_cnt > 0)
                wf_r_logits = scaled.unsqueeze(1).expand(b, k, k).masked_fill(~wf_loo_m, float("-inf"))
                w_wf_r = torch.softmax(
                    torch.where(has_wf_rival.unsqueeze(-1), wf_r_logits, torch.zeros_like(wf_r_logits)),
                    dim=-1,
                )
                w_wf_r = torch.where(wf_loo_m, w_wf_r, torch.zeros_like(w_wf_r))

                bag_loo_m = (~eye) & cand_ok.unsqueeze(1) & cand_ok.unsqueeze(2)
                bag_loo_cnt = bag_loo_m.sum(dim=-1)
                has_bag_rival = cand_ok & (bag_loo_cnt > 0)
                bag_r_logits = scaled.unsqueeze(1).expand(b, k, k).masked_fill(~bag_loo_m, float("-inf"))
                w_bag_r = torch.softmax(
                    torch.where(has_bag_rival.unsqueeze(-1), bag_r_logits, torch.zeros_like(bag_r_logits)),
                    dim=-1,
                )
                w_bag_r = torch.where(bag_loo_m, w_bag_r, torch.zeros_like(w_bag_r))

                wf_r_means = torch.bmm(w_wf_r, torch.cat([ll, exp, llr], dim=-1))
                wf_r_ll, wf_r_exp, wf_r_llr = wf_r_means.split(p, dim=-1)
                wf_r_cell = has_wf_rival.unsqueeze(-1) & pk_ok.unsqueeze(1)
                wf_rival_gap_ll = torch.where(wf_r_cell, ll - wf_r_ll, torch.zeros_like(ll))
                wf_rival_uniq_exp = torch.where(wf_r_cell, exp - wf_r_exp, torch.zeros_like(exp))
                wf_rival_gap_llr = torch.where(wf_r_cell, llr - wf_r_llr, torch.zeros_like(llr))

                bag_r_ll = torch.bmm(w_bag_r, ll)
                bag_r_cell = has_bag_rival.unsqueeze(-1) & pk_ok.unsqueeze(1)
                bag_rival_gap_ll = torch.where(bag_r_cell, ll - bag_r_ll, torch.zeros_like(ll))

                has_any_c = cand_ok.any(dim=1, keepdim=True)
                top_logits = scaled.masked_fill(~cand_ok, float("-inf"))
                w_top = torch.softmax(torch.where(has_any_c, top_logits, torch.zeros_like(top_logits)), dim=-1)
                w_top = torch.where(cand_ok, w_top, torch.zeros_like(w_top))
                top_mean_ll = (w_top.unsqueeze(-1) * ll).sum(dim=1, keepdim=True)
                top_var_ll = (w_top.unsqueeze(-1) * (ll - top_mean_ll).pow(2)).sum(dim=1, keepdim=True)
                top_std_ll = torch.where(
                    pk_ok.unsqueeze(1) & (top_var_ll > 1e-12),
                    top_var_ll.clamp_min(1e-12).sqrt(),
                    torch.zeros_like(top_var_ll),
                )
            else:
                z_rival = torch.zeros_like(ll)
                wf_rival_gap_ll = z_rival
                wf_rival_uniq_exp = z_rival
                wf_rival_gap_llr = z_rival
                bag_rival_gap_ll = z_rival
                top_std_ll = torch.zeros((b, 1, p), device=peak_cand.device, dtype=torch.float32) + (
                    0.0 * self.log_rival_tau.float()
                )

            cand_feats = torch.stack(
                [
                    ll / 10.0,
                    exp,
                    llr / 10.0,
                    matched,
                    wf_gap_ll / 5.0,
                    wf_z_ll / 3.0,
                    wf_uniq_exp,
                    wf_gap_llr / 10.0,
                    bag_gap_ll / 5.0,
                    bag_uniq_exp,
                    wf_rival_gap_ll / 5.0,
                    wf_rival_uniq_exp,
                    wf_rival_gap_llr / 10.0,
                    bag_rival_gap_ll / 5.0,
                ],
                dim=-1,
            )
            if self.n_peak_channels > 4:
                extra_pc = torch.where(
                    cell_ok.unsqueeze(-1),
                    pc[..., 4 : self.n_peak_channels],
                    torch.zeros_like(pc[..., 4 : self.n_peak_channels]),
                )
                cand_feats = torch.cat([cand_feats, extra_pc], dim=-1)
            if self.n_ref_peak_channels > 0:
                if ref_clean is not None and wf_max_ref0 is not None:
                    ref_wf_gap = torch.where(wf_cell_ok, ref_clean[..., 0] - wf_max_ref0, torch.zeros_like(ll))
                else:
                    ref_clean = torch.zeros((b, k, p, self.n_ref_peak_channels), device=peak_cand.device, dtype=torch.float32)
                    ref_wf_gap = torch.zeros((b, k, p), device=peak_cand.device, dtype=torch.float32)
                cand_feats = torch.cat([cand_feats, ref_clean, ref_wf_gap.unsqueeze(-1)], dim=-1)

            q_ctx = torch.cat(
                [
                    bpf_ctx,
                    (bag_std_ll / 5.0).transpose(1, 2),
                    peak_rarity.transpose(1, 2),
                    (top_std_ll / 5.0).transpose(1, 2),
                ],
                dim=-1,
            )
            w_int_raw = torch.expm1(bpf[..., -2].clamp(min=0.0, max=20.0)).clamp_min(0.0) * pk_ok.float()
            w_int = w_int_raw / w_int_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)

        in_dtype = self.peak_mlp[0].weight.dtype
        q_ctx_in = q_ctx.to(in_dtype)
        feat_kp = torch.cat([cand_feats.to(in_dtype), q_ctx_in.unsqueeze(1).expand(b, k, p, -1)], dim=-1)
        h_kp = self.peak_mlp(feat_kp)
        h_kp = h_kp * cell_ok.unsqueeze(-1).to(h_kp.dtype)

        attn_logits = self.peak_attn_head(q_ctx_in).transpose(1, 2).float()
        has_any_pk = pk_ok.any(dim=1, keepdim=True)
        pk_mask = pk_ok.unsqueeze(1)
        attn_logits_m = attn_logits.masked_fill(~pk_mask, float("-inf"))
        attn_logits_safe = torch.where(has_any_pk.unsqueeze(1), attn_logits_m, torch.zeros_like(attn_logits_m))
        w_attn = torch.softmax(attn_logits_safe, dim=-1)
        w_attn = torch.where(pk_mask, w_attn, torch.zeros_like(w_attn)).to(h_kp.dtype)
        attn_pool = torch.einsum("bhp,bkpd->bkhd", w_attn, h_kp).reshape(b, k, self.n_peak_heads * self.d_peak)

        int_pool = torch.einsum("bp,bkpd->bkd", w_int.to(h_kp.dtype), h_kp)

        cand_has_pk = cand_ok & has_any_pk
        max_pool = h_kp.masked_fill(~cell_ok.unsqueeze(-1), -1e4).max(dim=2).values
        max_pool = max_pool * cand_has_pk.unsqueeze(-1).to(max_pool.dtype)

        pooled = torch.cat([attn_pool, int_pool, max_pool], dim=-1)
        out = self.out_proj(self.out_norm(pooled))
        return out * cand_ok.unsqueeze(-1).to(out.dtype)


class QueryBitUnaryBlock(nn.Module):
    def __init__(self, d_model: int, d_qbit: int = 48) -> None:
        super().__init__()
        if d_model < 1 or d_qbit < 1:
            raise ValueError("d_model and d_qbit must be positive")
        self.d_model = d_model
        self.d_qbit = d_qbit
        self.net = nn.Sequential(
            nn.LayerNorm(14),
            nn.Linear(14, d_qbit),
            nn.SiLU(),
            nn.Linear(d_qbit, d_model),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        fp_bits_eff: torch.Tensor,
        query_z_rank: torch.Tensor,
        query_z_rank_valid: torch.Tensor,
        valid: torch.Tensor,
        in_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, n = fp_bits_eff.shape[:2]
        target_dtype = self.net[-1].weight.dtype if in_dtype is None else in_dtype
        if n == 0:
            z_out = torch.zeros((b, 0, self.d_model), device=fp_bits_eff.device, dtype=target_dtype)
            z_stat = torch.zeros((b, 0), device=fp_bits_eff.device, dtype=torch.float32)
            return z_out, (z_stat, z_stat, z_stat, z_stat, z_stat)

        with torch.autocast(device_type=fp_bits_eff.device.type, enabled=False):
            z_ok = query_z_rank_valid.bool().unsqueeze(1)
            valid_z = valid.bool() & z_ok
            with torch.no_grad():
                z_clean = torch.where(
                    z_ok,
                    torch.nan_to_num(query_z_rank.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0),
                    torch.zeros_like(query_z_rank, dtype=torch.float32),
                )
                bits32 = _unpack_fp_bits(fp_bits_eff, dtype=torch.float32)
                pop = bits32.sum(dim=-1).clamp_min(1.0)
                p_q = torch.sigmoid(z_clean)
                w_pos = F.relu(z_clean)
                w_neg = F.relu(-z_clean)
                z_q = torch.stack([z_clean, w_pos, w_neg, p_q], dim=-1)
                m_full, m_pos, abs_m_neg, m_prob = torch.bmm(bits32, z_q).unbind(dim=-1)

                s_pos = w_pos.sum(dim=-1, keepdim=True)
                sum_p = p_q.sum(dim=-1, keepdim=True)
                p_sq = (p_q * p_q).sum(dim=-1, keepdim=True)

                soft_tani = (m_prob / (pop + sum_p - m_prob).clamp_min(1.0)).clamp(0.0, 1.0)
                prob_cos = (m_prob / (pop.sqrt() * p_sq.sqrt().clamp_min(1e-3))).clamp(0.0, 1.0)

                vz_f = valid_z.float()
                has_any = valid_z.any(dim=1, keepdim=True)
                cnt = vz_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                neg_inf = torch.tensor(float("-inf"), device=fp_bits_eff.device, dtype=torch.float32)

                bag_max_full_raw = torch.where(valid_z, m_full, neg_inf).max(dim=1, keepdim=True).values
                bag_max_full = torch.where(has_any, bag_max_full_raw, torch.zeros_like(bag_max_full_raw))
                bag_mean_full = (m_full * vz_f).sum(dim=1, keepdim=True) / cnt
                bag_var_full = ((m_full - bag_mean_full).pow(2) * vz_f).sum(dim=1, keepdim=True) / cnt
                bag_std_full = torch.where(has_any, bag_var_full.clamp_min(0.0).sqrt(), torch.zeros_like(bag_var_full))

                bag_max_tani_raw = torch.where(valid_z, soft_tani, neg_inf).max(dim=1, keepdim=True).values
                bag_max_tani = torch.where(has_any, bag_max_tani_raw, torch.zeros_like(bag_max_tani_raw))

                bag_max_cos_raw = torch.where(valid_z, prob_cos, neg_inf).max(dim=1, keepdim=True).values
                bag_max_cos = torch.where(has_any, bag_max_cos_raw, torch.zeros_like(bag_max_cos_raw))

                nb_bag_gap = (m_full - bag_max_full).clamp(-200.0, 0.0) / 25.0
                nb_bag_z = ((m_full - bag_mean_full) / (bag_std_full + 5.0)).clamp(-6.0, 6.0)
                nb_per_bit = (m_full / pop).clamp(-10.0, 10.0) / 5.0
                pos_per_bit = (m_pos / pop).clamp(0.0, 10.0) / 5.0
                neg_per_bit = (abs_m_neg / pop).clamp(0.0, 10.0) / 5.0
                pos_recall = (m_pos / (s_pos + 1.0)).clamp(0.0, 1.0)
                soft_tani_bag_gap = (soft_tani - bag_max_tani).clamp(-1.0, 0.0) * 5.0
                prob_cos_bag_gap = (prob_cos - bag_max_cos).clamp(-1.0, 0.0) * 5.0
                pop_ratio = torch.log((pop + 1.0) / (sum_p + 1.0)).clamp(-3.0, 3.0) / 3.0
                q_sum_p = (torch.log1p(sum_p) / 5.0).expand(b, n)
                q_s_pos = (torch.log1p(s_pos) / 5.0).expand(b, n)
                q_nb_std = (bag_std_full.clamp(0.0, 100.0) / 25.0).expand(b, n)

                raw_feats = torch.stack(
                    [
                        nb_bag_gap,
                        nb_bag_z,
                        nb_per_bit,
                        pos_per_bit,
                        neg_per_bit,
                        pos_recall,
                        soft_tani,
                        soft_tani_bag_gap,
                        prob_cos,
                        prob_cos_bag_gap,
                        pop_ratio,
                        q_sum_p,
                        q_s_pos,
                        q_nb_std,
                    ],
                    dim=-1,
                )
                raw_feats = torch.where(valid_z.unsqueeze(-1), raw_feats, torch.zeros_like(raw_feats))

                m_full = torch.where(valid_z, m_full, torch.zeros_like(m_full))
                m_pos = torch.where(valid_z, m_pos, torch.zeros_like(m_pos))
                abs_m_neg = torch.where(valid_z, abs_m_neg, torch.zeros_like(abs_m_neg))
                soft_tani = torch.where(valid_z, soft_tani, torch.zeros_like(soft_tani))

        out = self.net(raw_feats.to(target_dtype)).to(target_dtype)
        out = torch.where(valid_z.unsqueeze(-1), out, torch.zeros_like(out))
        return out, (m_full, m_pos, abs_m_neg, soft_tani, pop)


class QueryBitRivalBlock(nn.Module):
    def __init__(self, d_model: int, d_qbit: int = 48) -> None:
        super().__init__()
        if d_model < 1 or d_qbit < 1:
            raise ValueError("d_model and d_qbit must be positive")
        self.d_model = d_model
        self.d_qbit = d_qbit
        self.log_rival_tau = nn.Parameter(torch.tensor(0.0))
        self.net = nn.Sequential(
            nn.LayerNorm(9),
            nn.Linear(9, d_qbit),
            nn.SiLU(),
            nn.Linear(d_qbit, d_model),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        bits_k_spec: torch.Tensor,
        inter_k_spec: torch.Tensor,
        m_full_k: torch.Tensor,
        m_pos_k: torch.Tensor,
        abs_m_neg_k: torch.Tensor,
        soft_tani_k: torch.Tensor,
        pop_k: torch.Tensor,
        query_z_rank: torch.Tensor,
        query_z_rank_valid: torch.Tensor,
        u_f_k: torch.Tensor,
        valid_k: torch.Tensor,
        same_formula_k: torch.Tensor,
        same_key_k: torch.Tensor,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        b, k = bits_k_spec.shape[:2]
        target_dtype = self.net[-1].weight.dtype if in_dtype is None else in_dtype
        if k == 0:
            return torch.zeros((b, 0, self.d_model), device=bits_k_spec.device, dtype=target_dtype)

        with torch.autocast(device_type=bits_k_spec.device.type, enabled=False):
            val_b = valid_k.bool()
            z_ok = query_z_rank_valid.bool().unsqueeze(1)
            eye_k = torch.eye(k, device=bits_k_spec.device, dtype=torch.bool).unsqueeze(0)
            wf_loo_m = same_formula_k.bool() & (~same_key_k.bool()) & (~eye_k) & val_b.unsqueeze(1) & val_b.unsqueeze(2)
            has_wf_rival = wf_loo_m.any(dim=-1)
            active = val_b & has_wf_rival & z_ok

            u_det = torch.nan_to_num(u_f_k.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            u_row = u_det.unsqueeze(1).expand(b, k, k)
            u_wf_max = u_row.masked_fill(~wf_loo_m, float("-inf")).max(dim=-1, keepdim=True).values
            u_wf_shift = torch.where(wf_loo_m & torch.isfinite(u_wf_max), u_row - u_wf_max, torch.zeros_like(u_row))
            tau_r = torch.exp(self.log_rival_tau.float().clamp(-2.0, 3.0))
            wf_r_logits = (u_wf_shift / tau_r).clamp(min=-80.0, max=0.0).masked_fill(~wf_loo_m, float("-inf"))
            w_wf_r = torch.softmax(
                torch.where(has_wf_rival.unsqueeze(-1), wf_r_logits, torch.zeros_like(wf_r_logits)),
                dim=-1,
            )
            w_wf_r = torch.where(wf_loo_m, w_wf_r, torch.zeros_like(w_wf_r))

            with torch.no_grad():
                mf = m_full_k.float()
                mp = m_pos_k.float()
                mn = abs_m_neg_k.float()
                st = soft_tani_k.float()
                pk = pop_k.float().clamp_min(1.0)

                wf_all_m = (same_formula_k.bool() | eye_k) & val_b.unsqueeze(1) & val_b.unsqueeze(2)
                wf_all_f = wf_all_m.float()
                wf_cnt = wf_all_f.sum(dim=-1).clamp_min(1.0)
                has_wf_all = wf_all_m.any(dim=-1)
                neg_inf = torch.tensor(float("-inf"), device=bits_k_spec.device, dtype=torch.float32)

                mf_row = mf.unsqueeze(1).expand(b, k, k)
                nb_wf_max_raw = torch.where(wf_all_m, mf_row, neg_inf).max(dim=-1).values
                nb_wf_max = torch.where(has_wf_all, nb_wf_max_raw, torch.zeros_like(nb_wf_max_raw))
                nb_wf_mean = (wf_all_f * mf_row).sum(dim=-1) / wf_cnt
                nb_wf_var = (wf_all_f * (mf_row - nb_wf_mean.unsqueeze(-1)).pow(2)).sum(dim=-1) / wf_cnt
                nb_wf_std = torch.where(has_wf_all, nb_wf_var.clamp_min(0.0).sqrt(), torch.zeros_like(nb_wf_var))

                st_row = st.unsqueeze(1).expand(b, k, k)
                soft_tani_wf_max_raw = torch.where(wf_all_m, st_row, neg_inf).max(dim=-1).values
                soft_tani_wf_max = torch.where(has_wf_all, soft_tani_wf_max_raw, torch.zeros_like(soft_tani_wf_max_raw))

                z_clean = torch.where(
                    z_ok,
                    torch.nan_to_num(query_z_rank.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0),
                    torch.zeros_like(query_z_rank, dtype=torch.float32),
                )
                w_pos = F.relu(z_clean)
                w_neg = F.relu(-z_clean)

                bits32 = bits_k_spec.float()
                inter32 = inter_k_spec.float()
                d_diff = (pk.unsqueeze(2) + pk.unsqueeze(1) - 2.0 * inter32).clamp_min(0.0)
                shared_pos = torch.bmm(bits32 * w_pos.unsqueeze(1), bits32.transpose(1, 2))
                shared_neg = torch.bmm(bits32 * w_neg.unsqueeze(1), bits32.transpose(1, 2))
                gain_pos_kj = (mp.unsqueeze(2) - shared_pos).clamp_min(0.0)
                gain_pos_jk = gain_pos_kj.transpose(1, 2)
                pen_neg_kj = (mn.unsqueeze(2) - shared_neg).clamp_min(0.0)
                pen_neg_jk = pen_neg_kj.transpose(1, 2)

                pair_gap_nb = mf.unsqueeze(2) - mf.unsqueeze(1)
                pair_gap_tani = st.unsqueeze(2) - st.unsqueeze(1)
                pair_per_diff_nb = pair_gap_nb / (d_diff + 1.0)
                pair_win_pos = (gain_pos_kj - gain_pos_jk) / (gain_pos_kj + gain_pos_jk + 1.0)
                pair_win_neg = (pen_neg_jk - pen_neg_kj) / (pen_neg_kj + pen_neg_jk + 1.0)
                pair_diff_frac = d_diff / (pk.unsqueeze(2) + pk.unsqueeze(1) + 1.0)

                nb_wf_gap = (mf - nb_wf_max).clamp(-200.0, 0.0) / 25.0
                nb_wf_z = ((mf - nb_wf_mean) / (nb_wf_std + 5.0)).clamp(-6.0, 6.0) / 3.0
                tani_wf_gap = (st - soft_tani_wf_max).clamp(-1.0, 0.0) * 5.0

            wf_rival_gap_nb = (w_wf_r * pair_gap_nb).sum(dim=-1).clamp(-150.0, 150.0) / 25.0
            wf_rival_gap_tani = (w_wf_r * pair_gap_tani).sum(dim=-1).clamp(-1.0, 1.0) * 5.0
            wf_rival_per_diff_nb = (w_wf_r * pair_per_diff_nb).sum(dim=-1).clamp(-6.0, 6.0) / 3.0
            wf_rival_win_pos = (w_wf_r * pair_win_pos).sum(dim=-1).clamp(-1.0, 1.0)
            wf_rival_win_neg = (w_wf_r * pair_win_neg).sum(dim=-1).clamp(-1.0, 1.0)
            wf_rival_diff_frac = (w_wf_r * pair_diff_frac).sum(dim=-1).clamp(0.0, 1.0)

            raw_feats = torch.stack(
                [
                    nb_wf_gap,
                    nb_wf_z,
                    tani_wf_gap,
                    wf_rival_gap_nb,
                    wf_rival_gap_tani,
                    wf_rival_per_diff_nb,
                    wf_rival_win_pos,
                    wf_rival_win_neg,
                    wf_rival_diff_frac,
                ],
                dim=-1,
            )
            raw_feats = torch.where(active.unsqueeze(-1), raw_feats, torch.zeros_like(raw_feats))

        out = self.net(raw_feats.to(target_dtype)).to(target_dtype)
        return torch.where(active.unsqueeze(-1), out, torch.zeros_like(out))


class BayesianFusionHead(nn.Module):
    def __init__(
        self,
        *,
        d_spec: int = 0,
        n_fusion_basis: int = 0,
        d_fusion_spec: int = 16,
        fusion_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if d_spec < 0 or n_fusion_basis < 0 or d_fusion_spec < 0:
            raise ValueError("d_spec, n_fusion_basis, and d_fusion_spec must be non-negative")
        if not (0.0 <= fusion_dropout < 1.0):
            raise ValueError("fusion_dropout must be in [0, 1)")
        self.d_spec = d_spec
        self.n_fusion_basis = n_fusion_basis
        self.d_fusion_spec = d_fusion_spec
        self.fusion_dropout = fusion_dropout
        self._softplus_inv_1 = float(math.log(math.expm1(1.0)))
        self.log_tau_s = nn.Parameter(torch.tensor(0.0))

        if n_fusion_basis == 0:
            self.cand_spec_proj: nn.Sequential | None = None
            self.bag_spec_proj: nn.Sequential | None = None
            self.gate_mlp = nn.Sequential(
                nn.Linear(8, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.c3_mlp = nn.Sequential(
                nn.Linear(3, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.c3_mlp[-1].weight)
            nn.init.zeros_(self.c3_mlp[-1].bias)
        else:
            if d_spec > 0 and d_fusion_spec > 0:
                self.cand_spec_proj = nn.Sequential(
                    _RMSNorm(d_spec),
                    nn.Dropout(fusion_dropout),
                    nn.Linear(d_spec, d_fusion_spec),
                )
                self.bag_spec_proj = nn.Sequential(
                    _RMSNorm(d_spec),
                    nn.Dropout(fusion_dropout),
                    nn.Linear(d_spec, d_fusion_spec),
                )
                in_dim = 11 + 2 * d_fusion_spec
            else:
                self.cand_spec_proj = None
                self.bag_spec_proj = None
                in_dim = 11
            self.gate_mlp = nn.Sequential(
                nn.Linear(in_dim, 48),
                nn.SiLU(),
                nn.Dropout(fusion_dropout),
                nn.Linear(48, 1 + n_fusion_basis),
            )
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.c3_mlp = nn.Sequential(
                nn.Linear(5, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.c3_mlp[-1].weight)
            nn.init.zeros_(self.c3_mlp[-1].bias)

    def compute_features(
        self,
        spec_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        f_max: int | None = None,
        is_c3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.autocast(device_type=spec_logits.device.type, enabled=False):
            b, _, n = spec_logits.shape
            val_b = valid.bool()
            val_f = val_b.float()
            n_valid = val_f.sum(dim=1, keepdim=True)
            has_any = val_b.any(dim=1, keepdim=True)

            s = torch.nan_to_num(spec_logits.mean(dim=1).detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            p = torch.nan_to_num(prior_logits.mean(dim=1).detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            neg_inf = torch.tensor(float("-inf"), device=s.device, dtype=torch.float32)
            s_m = torch.where(val_b, s, neg_inf)

            s_max_raw = s_m.max(dim=1, keepdim=True).values
            s_max = torch.where(has_any, s_max_raw, torch.zeros_like(s_max_raw))
            s_gap = torch.where(val_b, (s - s_max).clamp(-20.0, 0.0) / 5.0, torch.zeros_like(s))

            if f_max is None:
                f_max_eff = int(formula_id.masked_fill(~val_b, 0).max().item()) + 1 if val_b.any() else 1
            else:
                f_max_eff = f_max
            fid = formula_id.clamp(0, f_max_eff - 1)
            wf_buf = torch.full((b, f_max_eff), float("-inf"), device=s.device, dtype=torch.float32)
            wf_max_f = wf_buf.scatter_reduce(1, fid, s_m, reduce="amax", include_self=True)
            s_wf_max = wf_max_f.gather(1, fid)
            s_wf_ok = val_b & torch.isfinite(s_wf_max)
            s_wf_gap = torch.where(s_wf_ok, (s - s_wf_max).clamp(-20.0, 0.0) / 5.0, torch.zeros_like(s))

            tau_s = torch.exp(self.log_tau_s.float().clamp(-2.0, 3.0))
            s_shift = torch.where(val_b, (s - s_max).clamp(min=-1e4, max=0.0), torch.zeros_like(s))
            s_scaled = (s_shift / tau_s).clamp(min=-80.0, max=0.0).masked_fill(~val_b, float("-inf"))
            s_prob = torch.softmax(torch.where(has_any, s_scaled, torch.zeros_like(s_scaled)), dim=-1)
            s_prob = torch.where(val_b, s_prob, torch.zeros_like(s_prob))

            if n >= 2:
                top2 = torch.topk(s_m, k=2, dim=-1).values
                top2_safe = torch.where(torch.isfinite(top2), top2, torch.zeros_like(top2))
                margin12 = torch.where(
                    n_valid >= 2.0,
                    (top2_safe[:, 0:1] - top2_safe[:, 1:2]).clamp(0.0, 15.0) / 5.0,
                    torch.zeros_like(n_valid),
                )
            else:
                margin12 = torch.zeros_like(n_valid)
            s_margin12 = margin12.expand(b, n) * val_f

            ent = -(s_prob * torch.log(s_prob + 1e-8)).sum(dim=1, keepdim=True)
            denom_ent = torch.log(n_valid.clamp_min(2.0))
            s_ent_norm = (
                torch.where(n_valid >= 2.0, (ent / denom_ent).clamp(0.0, 1.0), torch.zeros_like(ent)).expand(b, n)
                * val_f
            )

            p_safe = torch.where(val_b, p.clamp(-20.0, 20.0), torch.zeros_like(p))
            p64 = p_safe.double()
            s64 = s.double()
            tau64 = tau_s.double()
            has_two = val_b & (n_valid >= 2.0)
            top1_idx = s_m.argmax(dim=1)
            is_top1 = F.one_hot(top1_idx, n).bool()
            e1 = torch.where(
                val_b,
                torch.exp(((s64 - s_max.double()) / tau64).clamp(min=-700.0, max=0.0)),
                torch.zeros_like(s64),
            )
            sum_e1 = e1.sum(dim=1, keepdim=True)
            tot_wp1 = (e1 * p64).sum(dim=1, keepdim=True)
            loo_p_non1 = (tot_wp1 - e1 * p64) / (sum_e1 - e1).clamp_min(1e-30)
            s_no1 = torch.where(val_b & ~is_top1, s64, torch.tensor(float("-inf"), device=s.device, dtype=torch.float64))
            s_max2_raw = s_no1.max(dim=1, keepdim=True).values
            s_max2 = torch.where(n_valid >= 2.0, s_max2_raw, torch.zeros_like(s_max2_raw))
            e2 = torch.where(
                val_b & ~is_top1,
                torch.exp(((s64 - s_max2) / tau64).clamp(min=-700.0, max=0.0)),
                torch.zeros_like(s64),
            )
            loo_p_top1 = (e2 * p64).sum(dim=1, keepdim=True) / e2.sum(dim=1, keepdim=True).clamp_min(1e-30)
            loo_spec_p = torch.where(is_top1, loo_p_top1, loo_p_non1)
            tot_p = p64.sum(dim=1, keepdim=True)
            loo_unif_p = (tot_p - p64) / (n_valid.double() - 1.0).clamp_min(1.0)
            loo_spec_prior = torch.where(
                has_two,
                (loo_spec_p - loo_unif_p).float().clamp(-8.0, 8.0) / 3.0,
                torch.zeros_like(p),
            )

            if is_c3 is not None:
                c3_f = torch.nan_to_num(is_c3.float(), nan=0.0, posinf=0.0, neginf=0.0)
                is_c3_b = val_b & (c3_f >= 0.5)
                is_db_b = val_b & (c3_f < 0.5)
                is_c3_f = is_c3_b.float()
                has_both = is_db_b.any(dim=1, keepdim=True) & is_c3_b.any(dim=1, keepdim=True)
                max_db_s = torch.where(is_db_b, s, neg_inf).max(dim=1, keepdim=True).values
                max_c3_s = torch.where(is_c3_b, s, neg_inf).max(dim=1, keepdim=True).values
                db_c3_raw = torch.where(
                    has_both,
                    (max_db_s - max_c3_s).clamp(-15.0, 15.0) / 5.0,
                    torch.zeros_like(max_db_s),
                )
                db_c3_gap = db_c3_raw.expand(b, n) * val_f
            else:
                is_c3_f = torch.zeros_like(s)
                db_c3_gap = torch.zeros_like(s)

            if self.n_fusion_basis == 0:
                return torch.stack(
                    [s_gap, s_wf_gap, s_prob, s_margin12, s_ent_norm, loo_spec_prior, db_c3_gap, is_c3_f],
                    dim=-1,
                )

            s_wf_shift = torch.where(
                s_wf_ok,
                ((s - s_wf_max).clamp(min=-1e4, max=0.0) / tau_s).clamp(min=-80.0, max=0.0),
                torch.zeros_like(s),
            )
            wf_exp = torch.where(s_wf_ok, torch.exp(s_wf_shift), torch.zeros_like(s))
            wf_z = torch.zeros((b, f_max_eff), device=s.device, dtype=torch.float32).scatter_add_(1, fid, wf_exp)
            s_wf_prob = torch.where(s_wf_ok, wf_exp / wf_z.gather(1, fid).clamp_min(1e-12), torch.zeros_like(s))

            wf_cnt = torch.zeros((b, f_max_eff), device=s.device, dtype=torch.float32).scatter_add_(1, fid, val_f)
            wf_cnt_row = wf_cnt.gather(1, fid)
            has_wf2 = val_b & (wf_cnt_row >= 2.0)

            idx = torch.arange(n, device=s.device, dtype=torch.int64).unsqueeze(0).expand(b, n)
            neg_one_scalar = torch.tensor(-1, device=s.device, dtype=torch.int64)
            at_wf_max = s_wf_ok & (s == s_wf_max)
            top1_pos = torch.full((b, f_max_eff), -1, device=s.device, dtype=torch.int64).scatter_reduce(
                1, fid, torch.where(at_wf_max, idx, neg_one_scalar), reduce="amax", include_self=True
            )
            is_wf_top1 = val_b & (idx == top1_pos.gather(1, fid))
            s_no_wf1 = torch.where(val_b & ~is_wf_top1, s_m, neg_inf)
            wf_max2_f = torch.full((b, f_max_eff), float("-inf"), device=s.device, dtype=torch.float32).scatter_reduce(
                1, fid, s_no_wf1, reduce="amax", include_self=True
            )
            wf_max2 = wf_max2_f.gather(1, fid)
            wf_max2_ok = has_wf2 & torch.isfinite(wf_max2)
            wf_max2_safe = torch.where(wf_max2_ok, wf_max2, s_wf_max)
            s_wf_margin12 = torch.where(
                wf_max2_ok,
                (s_wf_max - wf_max2_safe).clamp(0.0, 15.0) / 5.0,
                torch.zeros_like(s),
            )

            neg_p_log_p = torch.where(s_wf_ok, -s_wf_prob * torch.log(s_wf_prob + 1e-8), torch.zeros_like(s))
            h_wf = torch.zeros((b, f_max_eff), device=s.device, dtype=torch.float32).scatter_add_(1, fid, neg_p_log_p)
            s_wf_ent_norm = torch.where(
                has_wf2,
                (h_wf.gather(1, fid) / torch.log(wf_cnt_row.clamp_min(2.0))).clamp(0.0, 1.0),
                torch.zeros_like(s),
            )

            return torch.stack(
                [
                    s_gap,
                    s_wf_gap,
                    s_prob,
                    s_margin12,
                    s_ent_norm,
                    loo_spec_prior,
                    db_c3_gap,
                    is_c3_f,
                    s_wf_prob,
                    s_wf_margin12,
                    s_wf_ent_norm,
                ],
                dim=-1,
            )

    def forward_with_gate(
        self,
        spec_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        f_max: int | None = None,
        is_c3: torch.Tensor | None = None,
        *,
        prior_basis: torch.Tensor | None = None,
        h_spec: torch.Tensor | None = None,
        has_prior: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=spec_logits.device.type, enabled=False):
            feats = self.compute_features(
                spec_logits,
                prior_logits,
                valid,
                formula_id,
                f_max=f_max,
                is_c3=is_c3,
            )
            gate_dtype = self.gate_mlp[0].weight.dtype
            c3_dtype = self.c3_mlp[0].weight.dtype

            if self.n_fusion_basis == 0:
                gate_raw = self.gate_mlp(feats.to(gate_dtype)).squeeze(-1).float()
                gate = F.softplus(self._softplus_inv_1 + gate_raw.clamp(-4.0, 4.0))
                c3_in = torch.stack([feats[..., 0], feats[..., 1], feats[..., 6]], dim=-1)
                c3_adj = self.c3_mlp(c3_in.to(c3_dtype)).squeeze(-1).float() * feats[..., 7]
                fused = spec_logits.float() + gate.unsqueeze(1) * prior_logits.float() + c3_adj.unsqueeze(1)
                return fused, gate

            b, _, n = spec_logits.shape
            val_b = valid.bool()
            val_f = val_b.float()
            if self.cand_spec_proj is not None and self.bag_spec_proj is not None:
                if h_spec is not None:
                    hs_det = torch.nan_to_num(h_spec.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                    hs_valid = hs_det * val_f.unsqueeze(-1)
                    proj_dtype = self.cand_spec_proj[2].weight.dtype
                    cand_ctx = self.cand_spec_proj(hs_valid.to(proj_dtype)).float() * val_f.unsqueeze(-1)
                    n_valid = val_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                    bag_mean = hs_valid.sum(dim=1, keepdim=True) / n_valid.unsqueeze(-1)
                    bag_ctx = (
                        self.bag_spec_proj(bag_mean.to(proj_dtype)).float().expand(b, n, self.d_fusion_spec)
                        * val_f.unsqueeze(-1)
                    )
                else:
                    cand_ctx = torch.zeros((b, n, self.d_fusion_spec), device=spec_logits.device, dtype=torch.float32)
                    bag_ctx = torch.zeros((b, n, self.d_fusion_spec), device=spec_logits.device, dtype=torch.float32)
                gate_in = torch.cat([feats, cand_ctx, bag_ctx], dim=-1)
            else:
                gate_in = feats

            raw_g = self.gate_mlp(gate_in.to(gate_dtype)).float()
            g_0 = F.softplus(self._softplus_inv_1 + raw_g[..., 0].clamp(-4.0, 4.0))
            g_basis = F.softplus(raw_g[..., 1:].clamp(-4.0, 4.0) - 2.0)

            c3_in = torch.stack(
                [feats[..., 0], feats[..., 1], feats[..., 6], feats[..., 9], feats[..., 10]],
                dim=-1,
            )
            c3_adj = self.c3_mlp(c3_in.to(c3_dtype)).squeeze(-1).float() * feats[..., 7]

            spec_f = spec_logits.float()
            delta = g_0.unsqueeze(1) * prior_logits.float() + c3_adj.unsqueeze(1)
            if prior_basis is not None:
                delta = delta + (g_basis.unsqueeze(1) * prior_basis.float()).sum(dim=-1)
            hp_b = (val_b if has_prior is None else has_prior.bool()).unsqueeze(1)
            fused = torch.where(hp_b, spec_f + delta, spec_f)
            gates = torch.cat([g_0.unsqueeze(-1), g_basis], dim=-1)
            return fused, gates

    def forward(
        self,
        spec_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        f_max: int | None = None,
        is_c3: torch.Tensor | None = None,
        *,
        prior_basis: torch.Tensor | None = None,
        h_spec: torch.Tensor | None = None,
        has_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_gate(
            spec_logits,
            prior_logits,
            valid,
            formula_id,
            f_max=f_max,
            is_c3=is_c3,
            prior_basis=prior_basis,
            h_spec=h_spec,
            has_prior=has_prior,
        )[0]

    def fuse_detached(
        self,
        spec_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        f_max: int | None = None,
        is_c3: torch.Tensor | None = None,
        *,
        prior_basis: torch.Tensor | None = None,
        h_spec: torch.Tensor | None = None,
        has_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward(
            spec_logits.detach(),
            prior_logits,
            valid,
            formula_id,
            f_max=f_max,
            is_c3=is_c3,
            prior_basis=prior_basis,
            h_spec=None if h_spec is None else h_spec.detach(),
            has_prior=has_prior,
        )


class FactorizedTabMSetRanker(nn.Module):
    def __init__(
        self,
        n_spec: int,
        n_prior: int,
        n_engines: int = 0,
        monotone_prior_idx: Sequence[int] = (),
        cfg: SetRankConfig | None = None,
        spec_preprocessor: FeaturePreprocessor | None = None,
        prior_preprocessor: FeaturePreprocessor | None = None,
        monotone_all_idx: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = SetRankConfig() if cfg is None else cfg
        self.n_spec = n_spec
        self.n_prior = n_prior
        self.n_engines = n_engines
        d = self.cfg.d_model
        k_ens = self.cfg.k_ens

        self.spec_encoder = HybridPLEEncoder(
            n_features=n_spec,
            d_model=d,
            d_embed=self.cfg.d_embed,
            n_bins=self.cfg.n_bins,
            preprocessor=spec_preprocessor,
            asinh_clip=self.cfg.spec_asinh_clip,
        )
        self.tier0_ffn1 = _TabMSwiGLUBlock(d, k_ens, self.cfg.dropout)
        self.tier0_isab = _InducedSetSummary(d, self.cfg.n_heads, self.cfg.n_slots, k_ens, self.cfg.dropout)
        self.tier0_ffn2 = _TabMSwiGLUBlock(d, k_ens, self.cfg.dropout)
        self.unary_norm = _RMSNorm(d)
        self.unary_head = TabMLinear(d, 1, k_ens)

        self.formula_stat_proj = nn.Linear(1, d)
        self.formula_blocks = nn.ModuleList(
            [_RMSNormTransformerBlock(d, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_formula_layers)]
        )
        self.formula_out_norm = _RMSNorm(d)
        self.formula_head = TabMLinear(d, 1, k_ens, zero_init=True)

        if n_engines > 0:
            self.tanimoto_consensus: CenteredTanimotoConsensus | None = CenteredTanimotoConsensus(
                n_engines=n_engines,
                use_tanimoto=self.cfg.use_tanimoto,
            )
            self.consensus_proj: nn.Linear | None = nn.Linear(2 * n_engines, d)
            self.wf_eng_norm: nn.LayerNorm | None = nn.LayerNorm(2 * n_engines)
            self.wf_eng_proj: nn.Linear | None = nn.Linear(2 * n_engines, d)
            nn.init.zeros_(self.wf_eng_proj.weight)
            nn.init.zeros_(self.wf_eng_proj.bias)
        else:
            self.tanimoto_consensus = None
            self.consensus_proj = None
            self.wf_eng_norm = None
            self.wf_eng_proj = None

        if self.cfg.use_tanimoto and self.cfg.use_substructure_consensus:
            self.substruct_consensus: CenteredSubstructureConsensus | None = CenteredSubstructureConsensus()
            self.substruct_norm: nn.LayerNorm | None = nn.LayerNorm(6)
            self.substruct_proj: nn.Linear | None = nn.Linear(6, d)
            nn.init.zeros_(self.substruct_proj.weight)
            nn.init.zeros_(self.substruct_proj.bias)
        else:
            self.substruct_consensus = None
            self.substruct_norm = None
            self.substruct_proj = None

        if self.cfg.use_peaks:
            self.peak_block: PeakCompetitionBlock | None = PeakCompetitionBlock(
                d_model=d,
                n_peak_channels=self.cfg.n_peak_channels,
                n_ref_peak_channels=self.cfg.n_ref_peak_channels,
                n_bag_peak_feats=self.cfg.n_bag_peak_feats,
                d_peak=self.cfg.d_peak,
                n_peak_heads=self.cfg.n_peak_heads,
            )
        else:
            self.peak_block = None

        if self.cfg.use_query_bits:
            self.query_bit_unary: QueryBitUnaryBlock | None = QueryBitUnaryBlock(
                d_model=d,
                d_qbit=self.cfg.d_qbit,
            )
            self.query_bit_rival: QueryBitRivalBlock | None = QueryBitRivalBlock(
                d_model=d,
                d_qbit=self.cfg.d_qbit,
            )
        else:
            self.query_bit_unary = None
            self.query_bit_rival = None

        self.pair_w_formula = nn.Parameter(torch.zeros(self.cfg.n_heads))
        self.pair_w_key = nn.Parameter(torch.zeros(self.cfg.n_heads))
        self.pair_tan_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(),
            nn.Linear(16, self.cfg.n_heads, bias=False),
        )
        nn.init.zeros_(self.pair_tan_mlp[-1].weight)

        self.isomer_blocks = nn.ModuleList(
            [_RMSNormTransformerBlock(d, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_isomer_layers)]
        )
        self.iso_out_norm = _RMSNorm(d)
        self.iso_head = TabMLinear(d, 1, k_ens, zero_init=True)

        eff_fusion_basis = self.cfg.n_fusion_basis if self.cfg.use_bayesian_fusion else 0
        self.prior_tower = PriorTower(
            n_prior=n_prior,
            n_bins=self.cfg.n_bins,
            d_prior=self.cfg.d_prior,
            dropout=self.cfg.prior_dropout,
            monotone_prior_idx=monotone_prior_idx,
            monotone_all_idx=monotone_all_idx,
            preprocessor=prior_preprocessor,
            k_ens=k_ens,
            d_embed=self.cfg.d_prior_embed,
            col_dropout=self.cfg.prior_col_dropout,
            use_set_context=self.cfg.use_prior_set_context,
            n_fusion_basis=eff_fusion_basis,
        )
        self.fusion_head: BayesianFusionHead | None = (
            BayesianFusionHead(
                d_spec=d,
                n_fusion_basis=self.cfg.n_fusion_basis,
                d_fusion_spec=self.cfg.d_fusion_spec,
                fusion_dropout=self.cfg.fusion_dropout,
            )
            if self.cfg.use_bayesian_fusion
            else None
        )
        self.log_prior_aux_scale = nn.Parameter(torch.tensor(1.5))

        self.null_mlp = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))
        self.null_mlp_spec = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))

    def set_preprocessors(
        self,
        spec_preprocessor: FeaturePreprocessor,
        prior_preprocessor: FeaturePreprocessor,
    ) -> None:
        self.spec_encoder.set_preprocessor(spec_preprocessor)
        self.prior_tower.set_preprocessor(prior_preprocessor)

    def parameter_groups(self) -> list[dict[str, Any]]:
        prior_ids = {id(p) for p in self.prior_tower.parameters()}
        prior_ids.add(id(self.log_prior_aux_scale))
        if self.fusion_head is not None:
            prior_ids.update(id(p) for p in self.fusion_head.parameters())
        no_decay_ids: set[int] = set()
        for p_opt in (
            self.prior_tower.w_mono,
            self.prior_tower.w_mono_tail,
            self.log_prior_aux_scale,
            self.fusion_head.log_tau_s if self.fusion_head is not None else None,
        ):
            if p_opt is not None:
                no_decay_ids.add(id(p_opt))
        spec_decay, spec_no_decay, prior_decay, prior_no_decay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_dec = p.ndim <= 1 or name.endswith(".bias") or id(p) in no_decay_ids
            if id(p) in prior_ids:
                (prior_no_decay if no_dec else prior_decay).append(p)
            else:
                (spec_no_decay if no_dec else spec_decay).append(p)
        groups: list[dict[str, Any]] = []
        for params, wd in (
            (spec_decay, self.cfg.weight_decay),
            (spec_no_decay, 0.0),
            (prior_decay, self.cfg.prior_weight_decay),
            (prior_no_decay, 0.0),
        ):
            if params:
                groups.append({"params": params, "weight_decay": wd})
        return groups

    def _structural_pair_bias(
        self,
        tan_k: torch.Tensor,
        same_formula_k: torch.Tensor,
        valid_k: torch.Tensor,
        cov_min_k: torch.Tensor | None = None,
        cov_max_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cov_min = tan_k if cov_min_k is None else cov_min_k
        cov_max = tan_k if cov_max_k is None else cov_max_k
        pair_feat = torch.stack([tan_k, cov_min, cov_max, same_formula_k.float()], dim=-1)
        raw_b = self.pair_tan_mlp(pair_feat.to(self.pair_tan_mlp[0].weight.dtype)).permute(0, 3, 1, 2).float()
        k_sel = tan_k.shape[1]
        eye = torch.eye(k_sel, device=raw_b.device, dtype=torch.bool).unsqueeze(0)
        valid_off = valid_k.bool().unsqueeze(1) & ~eye
        off_mask = valid_off.unsqueeze(1)
        off_cnt = off_mask.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
        off_mean = (raw_b * off_mask.float()).sum(dim=-1, keepdim=True) / off_cnt
        centered = torch.where(off_mask, raw_b - off_mean, torch.zeros_like(raw_b))
        return centered * valid_k.bool()[:, None, :, None].float()

    def forward_spectral_with_repr(
        self,
        x_spec: torch.Tensor,
        m_spec: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        raw_eng: torch.Tensor | None = None,
        eng_valid: torch.Tensor | None = None,
        key_id: torch.Tensor | None = None,
        fp_bits: torch.Tensor | None = None,
        fp_pop: torch.Tensor | None = None,
        f_max: int | None = None,
        peak_cand: torch.Tensor | None = None,
        peak_cand_valid: torch.Tensor | None = None,
        bag_peak_feat: torch.Tensor | None = None,
        ref_peak_cand: torch.Tensor | None = None,
        query_z_rank: torch.Tensor | None = None,
        query_z_rank_valid: torch.Tensor | None = None,
        fp_bits_spec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = x_spec.shape
        k_ens = self.cfg.k_ens
        d = self.cfg.d_model
        bk = b * k_ens
        val_b = valid.bool()

        h_enc = self.spec_encoder(x_spec, m_spec)
        fp_bits_eff = fp_bits_spec if fp_bits_spec is not None else fp_bits
        qbit_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        qz_valid_eff: torch.Tensor | None = None
        if self.query_bit_unary is not None and query_z_rank is not None and fp_bits_eff is not None:
            qz_valid_eff = (
                torch.ones((b,), device=x_spec.device, dtype=torch.bool)
                if query_z_rank_valid is None
                else query_z_rank_valid
            )
            qbit_h, qbit_stats = self.query_bit_unary(
                fp_bits_eff,
                query_z_rank,
                qz_valid_eff,
                val_b,
                in_dtype=h_enc.dtype,
            )
            h_enc = h_enc + qbit_h
        h = h_enc.unsqueeze(1).expand(b, k_ens, n, d)
        h = self.tier0_ffn1(h)
        h = self.tier0_isab(h, val_b)
        h0 = self.tier0_ffn2(h) * val_b[:, None, :, None].to(h.dtype)
        u = self.unary_head(self.unary_norm(h0)).squeeze(-1).float()

        if f_max is None:
            f_max = int(formula_id.masked_fill(~val_b, 0).max().item()) + 1 if val_b.any() else 1
        fid = formula_id.clamp(0, f_max - 1)
        f_cnt = torch.zeros((b, f_max), device=x_spec.device, dtype=torch.int64)
        f_cnt.scatter_add_(1, fid, val_b.long())
        f_valid = f_cnt > 0
        n_formulas = f_valid.sum(dim=1)

        with torch.autocast(device_type=x_spec.device.type, enabled=False):
            u_det = u.detach().reshape(bk, n)
            fid_bk = fid.unsqueeze(1).expand(b, k_ens, n).reshape(bk, n)
            val_bk = val_b.unsqueeze(1).expand(b, k_ens, n).reshape(bk, n)
            f_valid_bk = f_valid.unsqueeze(1).expand(b, k_ens, f_max).reshape(bk, f_max)
            f_cnt_bk = f_cnt.unsqueeze(1).expand(b, k_ens, f_max).reshape(bk, f_max).float()

            u_zero = torch.where(val_bk, u_det, torch.zeros_like(u_det))
            f_sum_u = torch.zeros((bk, f_max), device=x_spec.device, dtype=torch.float32)
            f_sum_u.scatter_add_(1, fid_bk, u_zero)
            f_mean_u = f_sum_u / f_cnt_bk.clamp_min(1.0)

            bag_cnt_bk = val_bk.sum(dim=1, keepdim=True).float().clamp_min(1.0)
            bag_mean_u = u_zero.sum(dim=1, keepdim=True) / bag_cnt_bk
            f_stats = ((f_mean_u - bag_mean_u) * f_valid_bk.float()).unsqueeze(-1)

        h0_bk = h0.reshape(bk, n, d)
        f_h = torch.zeros((bk, f_max, d), device=x_spec.device, dtype=torch.float32)
        f_h.scatter_add_(1, fid_bk.unsqueeze(-1).expand(-1, -1, d), h0_bk.float())
        f_h = (f_h / f_cnt_bk.clamp_min(1.0).unsqueeze(-1)).to(h0.dtype)
        f_tok = f_h + self.formula_stat_proj(f_stats.to(self.formula_stat_proj.weight.dtype))

        f_has_any = f_valid_bk.any(dim=1, keepdim=True)
        f_attn_mask = (f_valid_bk | ~f_has_any)[:, None, None, :]
        for blk in self.formula_blocks:
            f_tok = blk(f_tok, attn_mask=f_attn_mask)
        f_tok = f_tok.reshape(b, k_ens, f_max, d)
        delta_formula = self.formula_head(self.formula_out_norm(f_tok)).squeeze(-1).float()
        delta_formula = delta_formula * f_valid[:, None, :].float()
        u_f = u + delta_formula.gather(2, fid.unsqueeze(1).expand(b, k_ens, n))
        h_f = (h0.mean(dim=1) + f_tok.mean(dim=1).gather(1, fid.unsqueeze(-1).expand(b, n, d))) * val_b.unsqueeze(-1).to(
            h0.dtype
        )

        k_sel = self.cfg.top_k if n >= self.cfg.top_k else n
        if k_sel == 0:
            return u_f, u_f, n_formulas, h_f

        u_rank = u_f.detach().mean(dim=1).masked_fill(~val_b, float("-inf"))
        _, topk_idx = torch.topk(u_rank, k=k_sel, dim=1, sorted=True)

        valid_k = val_b.gather(1, topk_idx)
        fid_k = fid.gather(1, topk_idx)
        h_k = h0.gather(2, topk_idx[:, None, :, None].expand(b, k_ens, k_sel, d))
        u_f_k = u_f.gather(2, topk_idx[:, None, :].expand(b, k_ens, k_sel))

        same_formula_k = (fid_k.unsqueeze(2) == fid_k.unsqueeze(1)) & valid_k.unsqueeze(2) & valid_k.unsqueeze(1)
        if key_id is not None:
            key_k = key_id.gather(1, topk_idx)
            same_key_k = (key_k.unsqueeze(2) == key_k.unsqueeze(1)) & valid_k.unsqueeze(2) & valid_k.unsqueeze(1)
        else:
            same_key_k = torch.zeros_like(same_formula_k)

        tan_k: torch.Tensor | None = None
        cov_min_k: torch.Tensor | None = None
        cov_max_k: torch.Tensor | None = None
        bits_k: torch.Tensor | None = None
        pop_k_eff: torch.Tensor | None = None
        inter_k: torch.Tensor | None = None
        if self.cfg.use_tanimoto and fp_bits is not None:
            fp_k = fp_bits.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, fp_bits.shape[-1]))
            pop_k = fp_pop.gather(1, topk_idx) if fp_pop is not None else None
            bits_k = _unpack_fp_bits(fp_k)
            tan_k, cov_min_k, cov_max_k, pop_k_eff, inter_k = _pairwise_structural_from_bits(bits_k, pop_k)
            pair_valid_k = (valid_k.unsqueeze(2) & valid_k.unsqueeze(1)).float()
            tan_k = tan_k * pair_valid_k
            cov_min_k = cov_min_k * pair_valid_k
            cov_max_k = cov_max_k * pair_valid_k

        if (
            self.substruct_consensus is not None
            and self.substruct_norm is not None
            and self.substruct_proj is not None
            and bits_k is not None
            and pop_k_eff is not None
        ):
            sub_feat = self.substruct_consensus(bits_k, pop_k_eff, u_f_k.mean(dim=1), valid_k, same_formula_k)
            sub_h = self.substruct_proj(self.substruct_norm(sub_feat.to(self.substruct_proj.weight.dtype)))
            h_k = h_k + (sub_h * valid_k.unsqueeze(-1).to(sub_h.dtype)).unsqueeze(1)

        if self.tanimoto_consensus is not None and self.consensus_proj is not None and raw_eng is not None:
            raw_eng_k = raw_eng.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, raw_eng.shape[-1]))
            if eng_valid is None:
                eng_valid_k = torch.isfinite(raw_eng_k)
            else:
                eng_valid_k = eng_valid.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, eng_valid.shape[-1]))
            cons = self.tanimoto_consensus(raw_eng_k, eng_valid_k, tan_k, valid_k, same_formula_k)
            h_k = h_k + self.consensus_proj(cons.to(self.consensus_proj.weight.dtype)).unsqueeze(1)
            if self.wf_eng_norm is not None and self.wf_eng_proj is not None:
                wf_feat = _within_formula_eng_contrast(raw_eng_k, eng_valid_k, fid_k, valid_k, f_max)
                wf_h = self.wf_eng_proj(self.wf_eng_norm(wf_feat.to(self.wf_eng_proj.weight.dtype)))
                h_k = h_k + (wf_h * valid_k.unsqueeze(-1).to(wf_h.dtype)).unsqueeze(1)

        if self.peak_block is not None and peak_cand is not None and bag_peak_feat is not None:
            p_len = peak_cand.shape[2]
            c_pk = peak_cand.shape[3]
            pk_idx = topk_idx[:, :, None, None].expand(b, k_sel, p_len, c_pk)
            peak_cand_k = peak_cand.gather(1, pk_idx)
            peak_cand_valid_k = valid_k if peak_cand_valid is None else peak_cand_valid.gather(1, topk_idx)
            if ref_peak_cand is not None:
                c_ref = ref_peak_cand.shape[3]
                ref_idx = topk_idx[:, :, None, None].expand(b, k_sel, p_len, c_ref)
                ref_peak_cand_k: torch.Tensor | None = ref_peak_cand.gather(1, ref_idx)
            else:
                ref_peak_cand_k = None
            h_pk = self.peak_block(
                peak_cand_k,
                peak_cand_valid_k,
                bag_peak_feat,
                valid_k,
                same_formula_k,
                ref_peak_cand=ref_peak_cand_k,
                u_f_k=u_f_k.mean(dim=1),
            )
            h_k = h_k + h_pk.to(h_k.dtype).unsqueeze(1)

        if (
            self.query_bit_rival is not None
            and qbit_stats is not None
            and query_z_rank is not None
            and qz_valid_eff is not None
            and fp_bits_eff is not None
        ):
            m_full_all, m_pos_all, abs_m_neg_all, soft_tani_all, pop_all = qbit_stats
            m_full_k = m_full_all.gather(1, topk_idx)
            m_pos_k = m_pos_all.gather(1, topk_idx)
            abs_m_neg_k = abs_m_neg_all.gather(1, topk_idx)
            soft_tani_k = soft_tani_all.gather(1, topk_idx)
            pop_k_q = pop_all.gather(1, topk_idx)
            if fp_bits_spec is None and bits_k is not None and inter_k is not None:
                bits_k_spec = bits_k.float()
                inter_k_spec = inter_k
            else:
                with torch.no_grad(), torch.autocast(device_type=x_spec.device.type, enabled=False):
                    fp_k_spec = fp_bits_eff.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, fp_bits_eff.shape[-1]))
                    bits_k_spec_raw = _unpack_fp_bits(fp_k_spec)
                    inter_k_spec = torch.bmm(bits_k_spec_raw, bits_k_spec_raw.transpose(1, 2)).float()
                    bits_k_spec = bits_k_spec_raw.float()
            h_qbr = self.query_bit_rival(
                bits_k_spec,
                inter_k_spec,
                m_full_k,
                m_pos_k,
                abs_m_neg_k,
                soft_tani_k,
                pop_k_q,
                query_z_rank,
                qz_valid_eff,
                u_f_k.mean(dim=1),
                valid_k,
                same_formula_k,
                same_key_k,
                in_dtype=h_k.dtype,
            )
            h_k = h_k + h_qbr.to(h_k.dtype).unsqueeze(1)

        attn_bias = (
            self.pair_w_formula.view(1, self.cfg.n_heads, 1, 1) * same_formula_k.unsqueeze(1).float()
            + self.pair_w_key.view(1, self.cfg.n_heads, 1, 1) * same_key_k.unsqueeze(1).float()
        )
        if tan_k is not None:
            attn_bias = attn_bias + self._structural_pair_bias(
                tan_k, same_formula_k, valid_k, cov_min_k=cov_min_k, cov_max_k=cov_max_k
            )
        k_has_any = valid_k.any(dim=1, keepdim=True)
        key_ok = valid_k | ~k_has_any
        attn_bias = attn_bias.masked_fill(~key_ok[:, None, None, :], float("-inf"))
        attn_bias_bk = attn_bias.unsqueeze(1).expand(b, k_ens, self.cfg.n_heads, k_sel, k_sel).reshape(
            bk, self.cfg.n_heads, k_sel, k_sel
        )

        h_k_bk = h_k.reshape(bk, k_sel, d)
        for blk in self.isomer_blocks:
            h_k_bk = blk(h_k_bk, attn_mask=attn_bias_bk)
        h_k = h_k_bk.reshape(b, k_ens, k_sel, d)
        delta_iso = self.iso_head(self.iso_out_norm(h_k)).squeeze(-1).float()
        u_iso_k = within_group(u_f_k, delta_iso, fid_k, valid_k, n_groups=f_max)
        spec_logits = u_f.scatter(2, topk_idx.unsqueeze(1).expand(b, k_ens, k_sel), u_iso_k)
        h_spec_full = h_f.scatter(
            1,
            topk_idx.unsqueeze(-1).expand(b, k_sel, d),
            h_k.mean(dim=1).to(h_f.dtype),
        ) * val_b.unsqueeze(-1).to(h_f.dtype)
        return spec_logits, u_f, n_formulas, h_spec_full

    def forward_spectral(
        self,
        x_spec: torch.Tensor,
        m_spec: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        raw_eng: torch.Tensor | None = None,
        eng_valid: torch.Tensor | None = None,
        key_id: torch.Tensor | None = None,
        fp_bits: torch.Tensor | None = None,
        fp_pop: torch.Tensor | None = None,
        f_max: int | None = None,
        peak_cand: torch.Tensor | None = None,
        peak_cand_valid: torch.Tensor | None = None,
        bag_peak_feat: torch.Tensor | None = None,
        ref_peak_cand: torch.Tensor | None = None,
        query_z_rank: torch.Tensor | None = None,
        query_z_rank_valid: torch.Tensor | None = None,
        fp_bits_spec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spec_logits, u_f, n_formulas, _ = self.forward_spectral_with_repr(
            x_spec=x_spec,
            m_spec=m_spec,
            valid=valid,
            formula_id=formula_id,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            key_id=key_id,
            fp_bits=fp_bits,
            fp_pop=fp_pop,
            f_max=f_max,
            peak_cand=peak_cand,
            peak_cand_valid=peak_cand_valid,
            bag_peak_feat=bag_peak_feat,
            ref_peak_cand=ref_peak_cand,
            query_z_rank=query_z_rank,
            query_z_rank_valid=query_z_rank_valid,
            fp_bits_spec=fp_bits_spec,
        )
        return spec_logits, u_f, n_formulas

    def fuse_detached(
        self,
        spec_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        f_max: int | None = None,
        is_c3: torch.Tensor | None = None,
        *,
        prior_basis: torch.Tensor | None = None,
        h_spec: torch.Tensor | None = None,
        has_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.fusion_head is not None:
            return self.fusion_head.fuse_detached(
                spec_logits,
                prior_logits,
                valid,
                formula_id,
                f_max=f_max,
                is_c3=is_c3,
                prior_basis=prior_basis,
                h_spec=h_spec,
                has_prior=has_prior,
            )
        return spec_logits.detach().float() + prior_logits.float()

    def forward(
        self,
        x_spec: torch.Tensor,
        m_spec: torch.Tensor,
        x_prior: torch.Tensor,
        m_prior: torch.Tensor,
        valid: torch.Tensor,
        formula_id: torch.Tensor,
        raw_eng: torch.Tensor | None = None,
        eng_valid: torch.Tensor | None = None,
        key_id: torch.Tensor | None = None,
        fp_bits: torch.Tensor | None = None,
        fp_pop: torch.Tensor | None = None,
        f_max: int | None = None,
        peak_cand: torch.Tensor | None = None,
        peak_cand_valid: torch.Tensor | None = None,
        bag_peak_feat: torch.Tensor | None = None,
        ref_peak_cand: torch.Tensor | None = None,
        query_z_rank: torch.Tensor | None = None,
        query_z_rank_valid: torch.Tensor | None = None,
        fp_bits_spec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        val_b = valid.bool()
        f_max_eff = (
            f_max
            if f_max is not None
            else (int(formula_id.masked_fill(~val_b, 0).max().item()) + 1 if val_b.any() else 1)
        )
        spec_logits, _, n_formulas, h_spec_full = self.forward_spectral_with_repr(
            x_spec=x_spec,
            m_spec=m_spec,
            valid=valid,
            formula_id=formula_id,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            key_id=key_id,
            fp_bits=fp_bits,
            fp_pop=fp_pop,
            f_max=f_max_eff,
            peak_cand=peak_cand,
            peak_cand_valid=peak_cand_valid,
            bag_peak_feat=bag_peak_feat,
            ref_peak_cand=ref_peak_cand,
            query_z_rank=query_z_rank,
            query_z_rank_valid=query_z_rank_valid,
            fp_bits_spec=fp_bits_spec,
        )
        prior_logits_raw, prior_basis = self.prior_tower.forward_with_basis(
            x_prior,
            m_prior,
            valid=valid,
            formula_id=formula_id,
            f_max=f_max_eff,
        )
        prior_logits = prior_logits_raw.float()
        has_prior = val_b & (~m_prior.bool()).any(dim=-1)
        if self.cfg.c3_prior_col_idx >= 0:
            c3_col = x_prior[..., self.cfg.c3_prior_col_idx].float()
            c3_ok = ~m_prior[..., self.cfg.c3_prior_col_idx].bool() & torch.isfinite(c3_col)
            is_c3: torch.Tensor | None = ((c3_col > 0.5) & c3_ok).float()
        else:
            is_c3 = None
        with torch.autocast(device_type=x_spec.device.type, enabled=False):
            spec_f = spec_logits.float()
            prior_f = prior_logits.float()
            if self.fusion_head is not None:
                logits, fusion_gate = self.fusion_head.forward_with_gate(
                    spec_f,
                    prior_f,
                    valid,
                    formula_id,
                    f_max_eff,
                    is_c3=is_c3,
                    prior_basis=prior_basis,
                    h_spec=h_spec_full,
                    has_prior=has_prior,
                )
            else:
                logits = spec_f + prior_f
                fusion_gate = None
            prior_aux_logits = F.softplus(self.log_prior_aux_scale.float()) * prior_f
            sum_joint = _query_summary(logits, valid, n_formulas)
            sum_spec = _query_summary(spec_f, valid, n_formulas)
            null_logit = self.null_mlp(sum_joint).squeeze(-1).float()
            null_logit_spec = self.null_mlp_spec(sum_spec).squeeze(-1).float()
        out = {
            "logits": logits,
            "spec_logits": spec_f,
            "prior_logits": prior_f,
            "null_logit": null_logit,
            "null_logit_spec": null_logit_spec,
            "prior_aux_logits": prior_aux_logits,
        }
        if fusion_gate is not None:
            out["fusion_gate"] = fusion_gate
        if prior_basis is not None:
            out["prior_basis"] = prior_basis.float()
            out["h_spec"] = h_spec_full.detach().float()
        return out


def _dedup_keys(
    logits: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    k_max: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    b, k_ens, n = logits.shape
    bk = b * k_ens
    logits_f = logits.float()
    val_b = valid.bool()
    true_b = is_true.bool()

    if k_max is None:
        k_max = int(key_id.masked_fill(~val_b, 0).max().item()) + 1 if val_b.any() else 1
    kid = key_id.clamp(0, k_max - 1)

    key_cnt = torch.zeros((b, k_max), device=logits.device, dtype=torch.int64)
    key_cnt.scatter_add_(1, kid, val_b.long())
    key_valid = key_cnt > 0

    key_true_cnt = torch.zeros((b, k_max), device=logits.device, dtype=torch.int64)
    key_true_cnt.scatter_add_(1, kid, (val_b & true_b).long())
    key_true = key_true_cnt > 0

    logits_bk = logits_f.reshape(bk, n)
    kid_bk = kid.unsqueeze(1).expand(b, k_ens, n).reshape(bk, n)
    val_bk = val_b.unsqueeze(1).expand(b, k_ens, n).reshape(bk, n)
    neg_inf = torch.full((bk, k_max), float("-inf"), device=logits.device, dtype=torch.float32)
    logits_m = torch.where(val_bk, logits_bk, torch.tensor(float("-inf"), device=logits.device, dtype=torch.float32))
    key_logits = neg_inf.scatter_reduce(1, kid_bk, logits_m, reduce="amax", include_self=True)
    return key_logits, key_valid, key_true, k_max


def key_listwise_loss(
    logits: torch.Tensor,
    null_logit: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    k_max: int | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if logits.ndim == 2:
        logits = logits.unsqueeze(1)
    if null_logit.ndim == 1:
        null_logit = null_logit.unsqueeze(1)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        b, k_ens, _ = logits.shape
        bk = b * k_ens
        null_f = null_logit.float()
        key_logits, key_valid, key_true, k_max_eff = _dedup_keys(logits, valid, key_id, is_true, k_max=k_max)

        all_logits = torch.cat([key_logits, null_f.reshape(bk, 1)], dim=1)
        all_valid = torch.cat([key_valid, torch.ones((b, 1), device=logits.device, dtype=torch.bool)], dim=1)
        all_valid_bk = all_valid.unsqueeze(1).expand(b, k_ens, k_max_eff + 1).reshape(bk, k_max_eff + 1)
        all_logits_m = all_logits.masked_fill(~all_valid_bk, float("-inf"))
        log_probs = F.log_softmax(all_logits_m, dim=-1)
        safe_log_probs = torch.where(all_valid_bk, log_probs, torch.zeros_like(log_probs))

        has_true = key_true.any(dim=1)
        raw_target = torch.cat([key_true, (~has_true).unsqueeze(1)], dim=1).float()
        hard_target = raw_target / raw_target.sum(dim=1, keepdim=True).clamp_min(1.0)
        if label_smoothing > 0.0:
            n_cls = all_valid.sum(dim=1, keepdim=True).float().clamp_min(1.0)
            unif = all_valid.float() / n_cls
            target = (1.0 - label_smoothing) * hard_target + label_smoothing * unif
        else:
            target = hard_target

        target_bk = target.unsqueeze(1).expand(b, k_ens, k_max_eff + 1).reshape(bk, k_max_eff + 1)
        per_member_loss = -(target_bk * safe_log_probs).sum(dim=-1).reshape(b, k_ens)
        per_bag_loss = per_member_loss.mean(dim=1)
        if reduction == "none":
            return per_bag_loss
        if sample_weight is not None:
            w = sample_weight.float().clamp_min(0.0)
            return (per_bag_loss * w).sum() / w.sum().clamp_min(1e-12)
        return per_bag_loss.mean()


listwise_key_ce_loss = key_listwise_loss


def key_candidate_loss(
    logits: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    label_smoothing: float = 0.0,
    k_max: int | None = None,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if logits.ndim == 2:
        logits = logits.unsqueeze(1)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        b, k_ens, _ = logits.shape
        bk = b * k_ens
        key_logits, key_valid, key_true, k_max_eff = _dedup_keys(logits, valid, key_id, is_true, k_max=k_max)

        has_any_key = key_valid.any(dim=1)
        key_valid_bk = key_valid.unsqueeze(1).expand(b, k_ens, k_max_eff).reshape(bk, k_max_eff)
        has_any_bk = has_any_key.unsqueeze(1).expand(b, k_ens).reshape(bk, 1)
        key_logits_m = key_logits.masked_fill(~key_valid_bk, float("-inf"))
        key_logits_safe = torch.where(has_any_bk, key_logits_m, torch.zeros_like(key_logits_m))
        log_probs = F.log_softmax(key_logits_safe, dim=-1)
        safe_log_probs = torch.where(key_valid_bk, log_probs, torch.zeros_like(log_probs))

        has_true = key_true.any(dim=1)
        raw_target = key_true.float()
        hard_target = raw_target / raw_target.sum(dim=1, keepdim=True).clamp_min(1.0)
        if label_smoothing > 0.0:
            n_cls = key_valid.sum(dim=1, keepdim=True).float().clamp_min(1.0)
            unif = key_valid.float() / n_cls
            target = (1.0 - label_smoothing) * hard_target + label_smoothing * unif
        else:
            target = hard_target

        target_bk = target.unsqueeze(1).expand(b, k_ens, k_max_eff).reshape(bk, k_max_eff)
        per_member_loss = -(target_bk * safe_log_probs).sum(dim=-1).reshape(b, k_ens)
        per_bag_loss = per_member_loss.mean(dim=1)
        w = has_true.float()
        if sample_weight is not None:
            w = w * sample_weight.float().clamp_min(0.0)
            return (per_bag_loss * w).sum() / w.sum().clamp_min(1e-12)
        return (per_bag_loss * w).sum() / w.sum().clamp_min(1.0)


def _rr_gain(r: torch.Tensor, max_rank: int) -> torch.Tensor:
    rf = r.float().clamp_min(1.0)
    return torch.where(r <= max_rank, 1.0 / rf, 0.02 / rf)


def truncated_lambdarank_mrr_loss(
    logits: torch.Tensor,
    is_true: torch.Tensor,
    key_id: torch.Tensor,
    valid: torch.Tensor,
    *,
    max_rank: int = 25,
    tau: float = 1.0,
    sample_weight: torch.Tensor | None = None,
    k_max: int | None = None,
) -> torch.Tensor:
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if logits.ndim == 2:
        logits = logits.unsqueeze(1)
    elif logits.ndim != 3:
        raise ValueError(f"logits must be 2D or 3D, got shape {tuple(logits.shape)}")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        b, k_ens, _ = logits.shape
        bk = b * k_ens
        key_logits, key_valid, key_true, k_max_eff = _dedup_keys(logits, valid, key_id, is_true, k_max=k_max)

        key_valid_bk = key_valid.unsqueeze(1).expand(b, k_ens, k_max_eff).reshape(bk, k_max_eff)
        key_true_bk = key_true.unsqueeze(1).expand(b, k_ens, k_max_eff).reshape(bk, k_max_eff)
        key_logits_safe = torch.where(key_valid_bk, key_logits, torch.zeros_like(key_logits))
        sort_scores = key_logits.detach().masked_fill(~key_valid_bk, float("-inf"))
        order = torch.argsort(sort_scores, dim=-1, descending=True, stable=True)
        rank_vals = torch.arange(1, k_max_eff + 1, device=logits.device, dtype=torch.long).unsqueeze(0).expand(bk, k_max_eff)
        ranks = torch.empty_like(order)
        ranks.scatter_(dim=-1, index=order, src=rank_vals)

        pos_scores = key_logits.detach().masked_fill(~key_true_bk, float("-inf"))
        pos_idx = pos_scores.argmax(dim=-1, keepdim=True)
        s_pos = key_logits_safe.gather(1, pos_idx)
        r_pos = ranks.gather(1, pos_idx)

        neg = key_valid_bk & ~key_true_bk & ((ranks <= max_rank) | (ranks < r_pos))
        r_lo = torch.minimum(r_pos, ranks)
        r_hi = torch.maximum(r_pos, ranks)
        delta_mrr = (_rr_gain(r_lo, max_rank) - _rr_gain(r_hi, max_rank)).abs()
        neg_w = delta_mrr * neg.float()

        diff = (s_pos - key_logits_safe) / float(tau)
        pair_loss = F.softplus(-diff) * neg_w
        per_member = (pair_loss.sum(dim=-1) / 4.0).reshape(b, k_ens)
        per_bag = per_member.mean(dim=1)

        has_true = key_true.any(dim=1)
        w = has_true.float()
        if sample_weight is not None:
            w = w * sample_weight.float().clamp_min(0.0)
            return (per_bag * w).sum() / w.sum().clamp_min(1e-12)
        return (per_bag * w).sum() / w.sum().clamp_min(1.0)


def hybrid_mrr_ce_loss(
    logits: torch.Tensor,
    null_logit: torch.Tensor,
    is_true: torch.Tensor,
    key_id: torch.Tensor,
    valid: torch.Tensor,
    *,
    mrr_weight: float = 1.0,
    ce_weight_present: float = 0.35,
    ce_weight_absent: float = 1.0,
    max_rank: int = 25,
    tau: float = 1.0,
    sample_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    k_max: int | None = None,
) -> torch.Tensor:
    if logits.ndim == 2:
        logits = logits.unsqueeze(1)
    if null_logit.ndim == 1:
        null_logit = null_logit.unsqueeze(1)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        ce_per_bag = key_listwise_loss(
            logits,
            null_logit,
            valid,
            key_id,
            is_true,
            label_smoothing=label_smoothing,
            k_max=k_max,
            reduction="none",
        )
        has_true = (valid.bool() & is_true.bool()).any(dim=1)
        ce_w = torch.where(has_true, float(ce_weight_present), float(ce_weight_absent))
        if sample_weight is not None:
            sw = sample_weight.float().clamp_min(0.0)
            ce_loss = (ce_per_bag * ce_w * sw).sum() / sw.sum().clamp_min(1e-12)
        else:
            ce_loss = (ce_per_bag * ce_w).mean()
        if mrr_weight > 0.0:
            mrr_loss = truncated_lambdarank_mrr_loss(
                logits,
                is_true,
                key_id,
                valid,
                max_rank=max_rank,
                tau=tau,
                sample_weight=sample_weight,
                k_max=k_max,
            )
            return ce_loss + float(mrr_weight) * mrr_loss
        return ce_loss
