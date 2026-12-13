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
    d_prior: int = 48
    d_prior_embed: int = 2
    dropout: float = 0.15
    prior_dropout: float = 0.25
    prior_col_dropout: float = 0.15
    engine_dropout: float = 0.15
    rival_keep_min: float = 0.60
    withhold_prob: float = 0.10
    non_np_share: float = 0.22
    zp_loss_weight: float = 0.50
    prior_loss_weight: float = 0.10
    label_smoothing: float = 0.02
    use_tanimoto: bool = True
    lr: float = 1e-3
    weight_decay: float = 0.05
    prior_weight_decay: float = 0.05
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
            or not (0.0 <= self.label_smoothing < 1.0)
        ):
            raise ValueError("loss weights must be >= 0 and label_smoothing in [0, 1)")
        if self.lr <= 0.0 or self.weight_decay < 0.0 or self.prior_weight_decay < 0.0:
            raise ValueError("lr must be positive and weight decays non-negative")
        if not (0.0 <= self.ema_decay < 1.0) or self.epochs < 1 or self.batch_size < 1 or self.grad_clip <= 0.0:
            raise ValueError("optimization schedule parameters out of range")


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
        q_grid = _quantile_grid(self.n_bins)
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
            edges[j] = np.quantile(fin, q_grid).astype(np.float32)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    widths = edges[:, 1:] - edges[:, :-1]
    bin_active = widths > 1e-12
    bin_inv_w = torch.where(bin_active, 1.0 / widths.clamp_min(1e-12), torch.zeros_like(widths))
    return med, iqr, bin_lo, bin_inv_w, bin_active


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
        med, iqr, bin_lo, bin_inv_w, bin_active = _ple_buffers(n_features, n_bins, preprocessor)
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
        med, iqr, bin_lo, bin_inv_w, bin_active = _ple_buffers(self.n_features, self.n_bins, preprocessor)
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


def pairwise_tanimoto_gpu(
    fp_bits: torch.Tensor,
    fp_pop: torch.Tensor | None = None,
) -> torch.Tensor:
    if fp_bits.ndim != 3:
        raise ValueError(f"fp_bits must be 3D (B, K, W), got shape {tuple(fp_bits.shape)}")
    b, k = fp_bits.shape[:2]
    if k == 0:
        return torch.zeros((b, 0, 0), device=fp_bits.device, dtype=torch.float32)
    if fp_bits.dtype in (torch.int64, torch.uint64):
        u8 = fp_bits.contiguous().view(torch.uint8)
    elif fp_bits.dtype == torch.uint8:
        u8 = fp_bits
    else:
        raise TypeError(f"fp_bits dtype must be int64, uint64, or uint8, got {fp_bits.dtype}")
    shifts = torch.arange(8, device=u8.device, dtype=torch.uint8)
    bits_u8 = ((u8.unsqueeze(-1) >> shifts) & 1).reshape(b, k, -1)
    mat_dtype = torch.float16 if fp_bits.is_cuda else torch.float32
    with torch.autocast(device_type=fp_bits.device.type, enabled=False):
        bits = bits_u8.to(mat_dtype)
        inter = torch.bmm(bits, bits.transpose(1, 2)).float()
        pop = bits.float().sum(dim=-1) if fp_pop is None else fp_pop.float()
        union = (pop.unsqueeze(2) + pop.unsqueeze(1) - inter).clamp_min(1.0)
        tan = (inter / union).clamp(0.0, 1.0)
        eye = torch.eye(k, device=tan.device, dtype=torch.bool).unsqueeze(0)
        return tan.masked_fill(eye, 0.0)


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


class _PosTabMLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        k_ens: int,
        init_raw: float = -3.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_ens = k_ens
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.empty(k_ens, in_features))
        self.s = nn.Parameter(torch.empty(k_ens, out_features))
        self.bias = nn.Parameter(torch.zeros(k_ens, out_features)) if bias else None
        nn.init.normal_(self.weight, mean=float(init_raw), std=0.1)
        inv_sp_one = math.log(math.expm1(1.0))
        nn.init.normal_(self.r, mean=inv_sp_one, std=0.1)
        nn.init.normal_(self.s, mean=inv_sp_one, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        extra = x.ndim - 3
        r_pos = F.softplus(self.r).to(x.dtype).view(1, self.k_ens, *([1] * extra), self.in_features)
        w_pos = (F.softplus(self.weight) / math.sqrt(self.in_features)).to(x.dtype)
        y = F.linear(x * r_pos, w_pos)
        s_pos = F.softplus(self.s).to(y.dtype).view(1, self.k_ens, *([1] * extra), self.out_features)
        y = y * s_pos
        if self.bias is not None:
            y = y + self.bias.to(y.dtype).view(1, self.k_ens, *([1] * extra), self.out_features)
        return y


class _TabMSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, k_ens: int, dropout: float, mult: int = 2) -> None:
        super().__init__()
        self.norm = _RMSNorm(d_model)
        self.w_gv = TabMLinear(d_model, 2 * mult * d_model, k_ens)
        self.w_out = TabMLinear(mult * d_model, d_model, k_ens)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w_gv(self.norm(x)).chunk(2, dim=-1)
        h = self.w_out(F.silu(gate) * val)
        if self.dropout > 0.0 and self.training:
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
        preprocessor: FeaturePreprocessor | None = None,
        k_ens: int = 8,
        d_embed: int = 2,
        col_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if n_prior < 1:
            raise ValueError("n_prior must be >= 1")
        if k_ens < 1 or d_embed < 1 or d_prior < 1:
            raise ValueError("k_ens, d_embed, and d_prior must be positive")
        if not (0.0 <= col_dropout < 1.0):
            raise ValueError("col_dropout must be in [0, 1)")
        mono = tuple(dict.fromkeys(int(i) for i in monotone_prior_idx))
        for idx in mono:
            if not (0 <= idx < n_prior):
                raise ValueError(f"monotone_prior_idx {idx} out of range [0, {n_prior})")
        mono_all = mono if monotone_all_idx is None else tuple(dict.fromkeys(int(i) for i in monotone_all_idx))
        for idx in mono_all:
            if not (0 <= idx < n_prior):
                raise ValueError(f"monotone_all_idx {idx} out of range [0, {n_prior})")
        mono_all_set = set(mono_all)
        free = tuple(i for i in range(n_prior) if i not in mono_all_set)

        self.n_prior = n_prior
        self.n_bins = n_bins
        self.d_prior = d_prior
        self.dropout = dropout
        self.k_ens = k_ens
        self.d_embed = d_embed
        self.col_dropout = col_dropout
        self.monotone_prior_idx = mono
        self.monotone_all_idx = mono_all
        self.free_prior_idx = free

        med, iqr, bin_lo, bin_inv_w, bin_active = _ple_buffers(n_prior, n_bins, preprocessor)
        self.register_buffer("med", med)
        self.register_buffer("iqr", iqr)
        self.register_buffer("bin_lo", bin_lo)
        self.register_buffer("bin_inv_w", bin_inv_w)
        self.register_buffer("bin_active", bin_active)
        self.register_buffer("mono_idx", torch.tensor(mono, dtype=torch.long))
        self.register_buffer("mono_all_idx", torch.tensor(mono_all, dtype=torch.long))
        self.register_buffer("free_idx", torch.tensor(free, dtype=torch.long))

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

        n_m = len(mono_all)
        if n_m > 0:
            self.mono_ple_w = nn.Parameter(torch.empty(n_m, n_bins, d_embed))
            nn.init.normal_(self.mono_ple_w, mean=-2.0, std=0.1)
            self.mono_proj1: _PosTabMLinear | None = _PosTabMLinear(
                n_m * d_embed, d_prior, k_ens, init_raw=-2.0, bias=True
            )
        else:
            self.register_parameter("mono_ple_w", None)
            self.mono_proj1 = None

        n_f = len(free)
        if n_f > 0:
            self.free_ple_w = nn.Parameter(torch.empty(n_f, n_bins, d_embed))
            self.free_ple_b = nn.Parameter(torch.zeros(n_f, d_embed))
            self.free_miss_emb = nn.Parameter(torch.zeros(n_f, d_embed))
            nn.init.normal_(self.free_ple_w, mean=0.0, std=1.0 / math.sqrt(n_bins))
            self.free_in_proj: nn.Linear | None = nn.Linear(n_f * d_embed, d_prior)
            d_film = max(32, min(d_prior, n_f * 2))
            self.free_film: nn.Sequential | None = nn.Sequential(
                nn.Linear(n_f, d_film),
                nn.SiLU(),
                nn.Linear(d_film, 2 * d_prior),
            )
            nn.init.zeros_(self.free_film[-1].weight)
            nn.init.zeros_(self.free_film[-1].bias)
            self.free_proj1: TabMLinear | None = TabMLinear(d_prior, d_prior, k_ens, bias=(n_m == 0))
            self.free_proj2: TabMLinear | None = TabMLinear(d_prior, d_prior, k_ens, bias=False)
        else:
            self.register_parameter("free_ple_w", None)
            self.register_parameter("free_ple_b", None)
            self.register_parameter("free_miss_emb", None)
            self.free_in_proj = None
            self.free_film = None
            self.free_proj1 = None
            self.free_proj2 = None

        self.mono_proj2 = _PosTabMLinear(d_prior, d_prior, k_ens, init_raw=-2.5, bias=True)
        self.out_head = _PosTabMLinear(d_prior, 1, k_ens, init_raw=-4.5, bias=True)

    def set_preprocessor(self, preprocessor: FeaturePreprocessor) -> None:
        med, iqr, bin_lo, bin_inv_w, bin_active = _ple_buffers(self.n_prior, self.n_bins, preprocessor)
        self.med.copy_(med.to(self.med.device))
        self.iqr.copy_(iqr.to(self.iqr.device))
        self.bin_lo.copy_(bin_lo.to(self.bin_lo.device))
        self.bin_inv_w.copy_(bin_inv_w.to(self.bin_inv_w.device))
        self.bin_active.copy_(bin_active.to(self.bin_active.device))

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
                x_prior, m_prior, self.med, self.iqr, self.bin_lo, self.bin_inv_w, self.bin_active
            )
            return self._gam_from_encoded(asinh_s, ple, miss).unsqueeze(1)

    def forward(self, x_prior: torch.Tensor, m_prior: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x_prior.device.type, enabled=False):
            asinh_s, ple, miss = _encode_asinh_ple(
                x_prior, m_prior, self.med, self.iqr, self.bin_lo, self.bin_inv_w, self.bin_active
            )
            gam = self._gam_from_encoded(asinh_s, ple, miss)
            b, n = x_prior.shape[:2]
            n_m = len(self.monotone_all_idx)
            n_f = len(self.free_prior_idx)

            mono_part1: torch.Tensor | None = None
            if n_m > 0:
                assert self.mono_ple_w is not None and self.mono_proj1 is not None
                ple_m = ple.index_select(2, self.mono_all_idx)
                miss_m = miss.index_select(2, self.mono_all_idx)
                ple_m = torch.where(miss_m.unsqueeze(-1), torch.zeros_like(ple_m), ple_m)
                w_m_enc = F.softplus(self.mono_ple_w) / float(self.n_bins)
                h_m = torch.einsum("bnfk,fkd->bnfd", ple_m, w_m_enc).reshape(b, n, n_m * self.d_embed)
                mono_part1 = self.mono_proj1(h_m.unsqueeze(1).expand(b, self.k_ens, n, n_m * self.d_embed))

            free_part1: torch.Tensor | None = None
            free_part2: torch.Tensor | None = None
            if n_f > 0:
                assert (
                    self.free_ple_w is not None
                    and self.free_ple_b is not None
                    and self.free_miss_emb is not None
                    and self.free_in_proj is not None
                    and self.free_film is not None
                    and self.free_proj1 is not None
                    and self.free_proj2 is not None
                )
                ple_f = ple.index_select(2, self.free_idx)
                miss_f = miss.index_select(2, self.free_idx)
                if self.training and self.col_dropout > 0.0:
                    drop_f = torch.rand((b, 1, n_f), device=x_prior.device) < self.col_dropout
                    if n_f > 1:
                        all_drop = drop_f.all(dim=-1, keepdim=True)
                        keep_idx = torch.randint(0, n_f, (b, 1), device=x_prior.device)
                        drop_f = drop_f & ~(all_drop & F.one_hot(keep_idx, n_f).bool())
                    miss_f_eff = miss_f | drop_f
                else:
                    miss_f_eff = miss_f
                emb_f = torch.einsum("bnfk,fkd->bnfd", ple_f, self.free_ple_w) + self.free_ple_b
                emb_f = torch.where(miss_f_eff.unsqueeze(-1), self.free_miss_emb, emb_f)
                h_f_flat = emb_f.reshape(b, n, n_f * self.d_embed)
                h_f_base = self.free_in_proj(h_f_flat)
                gamma, beta = self.free_film(miss_f_eff.to(h_f_base.dtype)).chunk(2, dim=-1)
                h_f_in = (1.0 + gamma) * h_f_base + beta
                h_f_exp = h_f_in.unsqueeze(1).expand(b, self.k_ens, n, self.d_prior)
                free_part1 = self.free_proj1(h_f_exp)
                free_part2 = self.free_proj2(h_f_exp)

            if mono_part1 is not None and free_part1 is not None:
                pre1 = mono_part1 + free_part1
            elif mono_part1 is not None:
                pre1 = mono_part1
            else:
                assert free_part1 is not None
                pre1 = free_part1

            h1 = F.elu(pre1)
            h1_d = F.dropout(h1, p=self.dropout, training=self.training)
            pre2 = self.mono_proj2(h1_d)
            if free_part2 is not None:
                pre2 = pre2 + free_part2
            h2 = h1 + F.elu(pre2)
            h2_d = F.dropout(h2, p=self.dropout, training=self.training)
            res = self.out_head(h2_d).squeeze(-1).float()
            return gam.unsqueeze(1) + res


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
        else:
            self.tanimoto_consensus = None
            self.consensus_proj = None

        self.pair_w_formula = nn.Parameter(torch.zeros(self.cfg.n_heads))
        self.pair_w_key = nn.Parameter(torch.zeros(self.cfg.n_heads))
        self.pair_tan_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.SiLU(),
            nn.Linear(16, self.cfg.n_heads),
        )
        nn.init.zeros_(self.pair_tan_mlp[-1].weight)
        nn.init.zeros_(self.pair_tan_mlp[-1].bias)

        self.isomer_blocks = nn.ModuleList(
            [_RMSNormTransformerBlock(d, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_isomer_layers)]
        )
        self.iso_out_norm = _RMSNorm(d)
        self.iso_head = TabMLinear(d, 1, k_ens, zero_init=True)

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
        pos_param_ids: set[int] = set()
        for mod in self.modules():
            if isinstance(mod, _PosTabMLinear):
                for p in mod.parameters(recurse=False):
                    pos_param_ids.add(id(p))
        for p_opt in (
            self.prior_tower.w_mono,
            self.prior_tower.w_mono_tail,
            self.prior_tower.mono_ple_w,
            self.log_prior_aux_scale,
        ):
            if p_opt is not None:
                pos_param_ids.add(id(p_opt))
        spec_decay, spec_no_decay, prior_decay, prior_no_decay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_dec = p.ndim <= 1 or name.endswith(".bias") or id(p) in pos_param_ids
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = x_spec.shape
        k_ens = self.cfg.k_ens
        d = self.cfg.d_model
        bk = b * k_ens
        val_b = valid.bool()

        h_enc = self.spec_encoder(x_spec, m_spec)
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

        k_sel = min(self.cfg.top_k, n)
        if k_sel == 0:
            return u_f, u_f, n_formulas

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
        if self.cfg.use_tanimoto and fp_bits is not None:
            fp_k = fp_bits.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, fp_bits.shape[-1]))
            pop_k = fp_pop.gather(1, topk_idx) if fp_pop is not None else None
            tan_k = pairwise_tanimoto_gpu(fp_k, pop_k)
            tan_k = tan_k * (valid_k.unsqueeze(2) & valid_k.unsqueeze(1)).float()

        if self.tanimoto_consensus is not None and self.consensus_proj is not None and raw_eng is not None:
            raw_eng_k = raw_eng.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, raw_eng.shape[-1]))
            if eng_valid is None:
                eng_valid_k = torch.isfinite(raw_eng_k)
            else:
                eng_valid_k = eng_valid.gather(1, topk_idx.unsqueeze(-1).expand(b, k_sel, eng_valid.shape[-1]))
            cons = self.tanimoto_consensus(raw_eng_k, eng_valid_k, tan_k, valid_k, same_formula_k)
            h_k = h_k + self.consensus_proj(cons.to(self.consensus_proj.weight.dtype)).unsqueeze(1)

        attn_bias = (
            self.pair_w_formula.view(1, self.cfg.n_heads, 1, 1) * same_formula_k.unsqueeze(1).float()
            + self.pair_w_key.view(1, self.cfg.n_heads, 1, 1) * same_key_k.unsqueeze(1).float()
        )
        if tan_k is not None:
            tan_b = self.pair_tan_mlp(tan_k.unsqueeze(-1).to(self.pair_tan_mlp[0].weight.dtype))
            attn_bias = attn_bias + tan_b.permute(0, 3, 1, 2).float()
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
        return spec_logits, u_f, n_formulas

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
    ) -> dict[str, torch.Tensor]:
        spec_logits, _, n_formulas = self.forward_spectral(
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
        )
        prior_logits = self.prior_tower(x_prior, m_prior).float()
        with torch.autocast(device_type=x_spec.device.type, enabled=False):
            spec_f = spec_logits.float()
            prior_f = prior_logits.float()
            logits = spec_f + prior_f
            prior_aux_logits = F.softplus(self.log_prior_aux_scale.float()) * prior_f
            sum_joint = _query_summary(logits, valid, n_formulas)
            sum_spec = _query_summary(spec_f, valid, n_formulas)
            null_logit = self.null_mlp(sum_joint).squeeze(-1).float()
            null_logit_spec = self.null_mlp_spec(sum_spec).squeeze(-1).float()
        return {
            "logits": logits,
            "spec_logits": spec_f,
            "prior_logits": prior_f,
            "null_logit": null_logit,
            "null_logit_spec": null_logit_spec,
            "prior_aux_logits": prior_aux_logits,
        }


def key_listwise_loss(
    logits: torch.Tensor,
    null_logit: torch.Tensor,
    valid: torch.Tensor,
    key_id: torch.Tensor,
    is_true: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    k_max: int | None = None,
) -> torch.Tensor:
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        b, k_ens, n = logits.shape
        bk = b * k_ens
        logits_f = logits.float()
        null_f = null_logit.float()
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

        all_logits = torch.cat([key_logits, null_f.reshape(bk, 1)], dim=1)
        all_valid = torch.cat([key_valid, torch.ones((b, 1), device=logits.device, dtype=torch.bool)], dim=1)
        all_valid_bk = all_valid.unsqueeze(1).expand(b, k_ens, k_max + 1).reshape(bk, k_max + 1)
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

        target_bk = target.unsqueeze(1).expand(b, k_ens, k_max + 1).reshape(bk, k_max + 1)
        per_member_loss = -(target_bk * safe_log_probs).sum(dim=-1).reshape(b, k_ens)
        per_bag_loss = per_member_loss.mean(dim=1)
        if sample_weight is not None:
            w = sample_weight.float().clamp_min(0.0)
            return (per_bag_loss * w).sum() / w.sum().clamp_min(1e-12)
        return per_bag_loss.mean()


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
    with torch.autocast(device_type=logits.device.type, enabled=False):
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

        has_any_key = key_valid.any(dim=1)
        key_valid_bk = key_valid.unsqueeze(1).expand(b, k_ens, k_max).reshape(bk, k_max)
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

        target_bk = target.unsqueeze(1).expand(b, k_ens, k_max).reshape(bk, k_max)
        per_member_loss = -(target_bk * safe_log_probs).sum(dim=-1).reshape(b, k_ens)
        per_bag_loss = per_member_loss.mean(dim=1)
        w = has_true.float()
        if sample_weight is not None:
            w = w * sample_weight.float().clamp_min(0.0)
            return (per_bag_loss * w).sum() / w.sum().clamp_min(1e-12)
        return (per_bag_loss * w).sum() / w.sum().clamp_min(1.0)
