"""SpecMaster-Physics v1: Unified ~44M Full-Corpus Pure-Physics Same-Formula Listwise Master Scorer.

Subsumes Forward-v6b + E2E-v10.2 spectrum-to-atom cross-attention + E2E-v2 stepped/latent CE +
peak-differential cross-candidate slate attention in ONE T4-fast model (<= 5.5 GiB FP16 VRAM,
<= 10 min/400q on 2xT4).

Hard algebraic invariants:
1. Exact `S=null => 0.0` vanishing: when a query has zero valid peaks, `ll_fwd == 0`,
   `r_cross == 0`, `s_slate == 0`, and `s_total == 0.0` (zero additive un-gated molecular bias).
2. Exact `0.0 ULP` Zero-CE parity (`CE=0.0 == CE=NaN`) and `0.0 ULP` invariance of `q(e | S)`
   to candidate slate composition.
3. Reciprocal flip loss detaches `ll_fwd` before `beta_fwd` weighting so `r_cross` and `s_slate`
   cannot game Head-1.
4. Zero `.item()` inner-loop GPU syncs; `bf16` training & `fp16` chunked T4 inference.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.e2s.gpumatch import expand, segments
from casmi.forward.data import ITEMS
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.model import INDEX_FIELDS, multi_hot
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    PhysicsV5Config,
    grass_safe_weights,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather
from casmi.kernels.match_lik import compact_match_exact, match_likelihood
from casmi.specuni.model import LatentCEEstimator, compute_mass_self_cal

DEFAULT_ADDUCTS: tuple[str, ...] = (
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


@dataclass
class SpecMasterPhysicsConfig:
    """Configuration for SpecMaster-Physics v1 (~44M params)."""

    # Warm-started Forward-v6b Hybrid-DAG trunk (9.61M params, exact v6b parity)
    d_mol: int = 256
    mol_layers: int = 6
    mol_heads: int = 8
    mol_ffn_mult: int = 4
    d_pair: int = 256
    frag_layers: int = 2
    frag_heads: int = 8
    n_adducts: int = 22
    n_energies: int = 3
    noise_dim: int = 128
    noise_layers: int = 2
    noise_ffn: int = 4
    absence_weight: float = 0.20
    absence_floor_nats: float = -6.0
    ce_param_temp: float = 4.0
    grass_tau: float = 0.0005
    denoise_mode: str = "ABC"
    use_latent_ce: bool = True

    # Candidate-Independent Multi-Scan Spectrum Encoder (~15M params)
    d_spec: int = 384
    spec_layers: int = 8
    spec_heads: int = 8
    spec_ffn_mult: int = 4
    n_fourier: int = 64
    s_max: int = 12
    p_max: int = 160
    a_max: int = 80
    ce_drop_prob: float = 0.50

    # Deep Multi-Scan Spectrum-to-Atom/Fragment Cross-Attention Tower (~13M params)
    d_cross: int = 448
    cross_layers: int = 5
    cross_heads: int = 8
    cross_ffn_mult: int = 4
    d_frag_peak: int = 64

    # Peak-Differential Cross-Candidate Slate Transformer (~6.5M params)
    d_peak_duel: int = 128
    peak_duel_heads: int = 4
    d_slate: int = 320
    slate_layers: int = 4
    slate_heads: int = 8
    slate_ffn_mult: int = 4

    dropout: float = 0.05
    grad_checkpoint: bool = True
    adducts: list[str] = field(default_factory=lambda: list(DEFAULT_ADDUCTS))

    def to_physics_v5_config(self) -> PhysicsV5Config:
        return PhysicsV5Config(
            d_model=self.d_mol,
            n_layers=self.mol_layers,
            n_heads=self.mol_heads,
            ffn_mult=self.mol_ffn_mult,
            dropout=0.0,
            n_adducts=self.n_adducts,
            attn_pool_heads=4,
            d_pair=self.d_pair,
            qk_norm=True,
            zero_init=True,
            relu2=True,
            frag_layers=self.frag_layers,
            frag_heads=self.frag_heads,
            frag_cascade=True,
            frag_cascade_dag="hybrid",
            noise_gate="peak",
            noise_dim=self.noise_dim,
            noise_layers=self.noise_layers,
            noise_ffn=self.noise_ffn,
            n_energies=self.n_energies,
            grass_tau=self.grass_tau,
            censored_floor=False,
            absence_weight=self.absence_weight,
            absence_floor_nats=self.absence_floor_nats,
            checkpoint_energies=True,
            checkpoint_cascade=True,
            energy_before_hidden=True,
            ce_noise_summary=True,
            ce_param_temp=self.ce_param_temp,
            no_ce_quadrature=True,
            learned_stepped_weights=True,
            denoise_mode=self.denoise_mode,
            use_latent_ce=self.use_latent_ce,
            ce_aux_weight=0.10,
        )


class SpecEncOut(NamedTuple):
    """Candidate-independent spectrum encoding (0.0 ULP invariant to candidate slate)."""

    h_peak: torch.Tensor  # (B, P, d_spec)
    peak_valid: torch.Tensor  # (B, P) bool
    peak_w: torch.Tensor  # (B, P) float32
    has_peaks: torch.Tensor  # (B,) bool
    ce_latent: torch.Tensor  # (B, S, K_E) float32
    log_pi_latent: torch.Tensor  # (B, S, K_E) float32
    ce_hat: torch.Tensor  # (B, S) float32


class SpecMasterOut(NamedTuple):
    """Outputs of SpecMasterPhysicsV1."""

    s_total: torch.Tensor  # (B, K) final listwise score (0.0 when S=null)
    s_flip: torch.Tensor  # (B, K) score with detached ll_fwd for reciprocal flip loss
    ll_fwd: torch.Tensor  # (B, K) Head-1 generative forward likelihood (0.0 when S=null)
    r_cross: torch.Tensor  # (B, K) SpecAtomFragTower score (0.0 when S=null)
    s_slate: torch.Tensor  # (B, K) SlatePeakDuel score (0.0 when S=null)
    ce_hat: torch.Tensor  # (B, S) candidate-independent latent CE estimate
    ce_latent: torch.Tensor  # (B, S, K_E)
    log_pi_latent: torch.Tensor  # (B, S, K_E)


def _clean_ce_tensor(ce: torch.Tensor) -> torch.Tensor:
    """Canonicalize CE so CE <= 0.0 is strictly identical to CE = NaN (exact 0.0 ULP Zero-CE parity)."""
    finite_pos = torch.isfinite(ce) & (ce > 0.0)
    return torch.where(finite_pos, ce, torch.full_like(ce, float("nan")))


def _leave_one_out_stats(x: torch.Tensor, cand_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(B * K * P) leave-one-out max and mean across valid candidates along dim=1."""
    B, K, P = x.shape
    if K <= 1:
        z = torch.zeros_like(x)
        return z, z
    cv = cand_valid[:, :, None]  # (B, K, 1)
    x_m = x.masked_fill(~cv, -1e9)
    top2_v, top2_i = torch.topk(x_m, k=2, dim=1)
    k_ar = torch.arange(K, device=x.device)[None, :, None]
    is_top1 = k_ar == top2_i[:, 0:1, :]
    loo_max = torch.where(is_top1, top2_v[:, 1:2, :], top2_v[:, 0:1, :])

    x_z = torch.where(cv, x, torch.zeros_like(x))
    cnt = cv.float().sum(dim=1, keepdim=True)  # (B, 1, 1)
    tot = x_z.sum(dim=1, keepdim=True)
    loo_mean = (tot - x_z) / (cnt - 1.0).clamp(min=1.0)

    has_rival = (cnt > 1.0) & cv
    return (
        torch.where(has_rival, x - loo_max, torch.zeros_like(x)),
        torch.where(has_rival, x - loo_mean, torch.zeros_like(x)),
    )


class PreNormSelfAttnBlock(nn.Module):
    """Pre-Norm Transformer self-attention block using PyTorch SDPA FlashAttention."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,  # (N, L, D)
        key_mask: torch.Tensor,  # (N, L) bool True=valid
        attn_bias: torch.Tensor | None = None,  # (N, H, L, L) or broadcastable
    ) -> torch.Tensor:
        N, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(N, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (N, H, L, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Build additive mask (safe when all keys are masked: attend to slot 0, then zero output!)
        any_valid = key_mask.any(dim=-1, keepdim=True)  # (N, 1)
        safe_mask = key_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~any_valid[:, 0])
        mask_bias = torch.where(
            safe_mask[:, None, None, :],
            torch.zeros(1, device=x.device, dtype=q.dtype),
            torch.full((1,), -1e4, device=x.device, dtype=q.dtype),
        )
        if attn_bias is not None:
            mask_bias = mask_bias + attn_bias.to(q.dtype)

        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_bias, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(N, L, D)
        x = x + self.out(y)
        x = x + self.ffn(self.ln2(x))
        return x * key_mask[..., None].to(x.dtype)


class MultiScanSpectrumEncoder(nn.Module):
    """Candidate-independent multi-scan spectrum encoder + LatentCEEstimator `q(e | S)`.

    Runs ONCE per query (`O(B)`) — strictly `0.0 ULP` invariant to candidate slate composition
    and `0.0 ULP` invariant between `CE=0.0` and `CE=NaN`.
    """

    def __init__(self, cfg: SpecMasterPhysicsConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_spec
        self.n_fourier = cfg.n_fourier
        # Log-spaced Fourier frequencies covering 0.005 Da .. 500 Da
        freqs = torch.exp(torch.linspace(math.log(0.02), math.log(400.0), cfg.n_fourier))
        self.register_buffer("fourier_freqs", freqs, persistent=True)

        # Peak scalar features: [mz_fourier (2F), nl_fourier (2F), mz/1000, nl/1000, w, log1p(100*w),
        #                        ce_mean/100, has_ce, is_stepped, pmz/1000]
        in_dim = 4 * cfg.n_fourier + 8
        self.peak_in = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(cfg.n_adducts + 2, d)
        self.pol_emb = nn.Embedding(4, d)
        self.scan_pos_emb = nn.Embedding(cfg.s_max + 1, d)

        # Pairwise same-scan / cross-scan + mass-difference attention bias
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(4, cfg.spec_heads * 2),
            nn.GELU(),
            nn.Linear(cfg.spec_heads * 2, cfg.spec_heads),
        )
        self.blocks = nn.ModuleList(
            PreNormSelfAttnBlock(d, cfg.spec_heads, cfg.spec_ffn_mult, cfg.dropout)
            for _ in range(cfg.spec_layers)
        )
        self.out_ln = nn.LayerNorm(d)

        # Candidate-independent LatentCE estimator q(e | S)
        self.latent_ce = LatentCEEstimator(n_energies=cfg.n_energies, hidden=64)
        base_ce = torch.tensor([15.0, 35.0, 60.0][: cfg.n_energies], dtype=torch.float32)
        base_log_pi = torch.full((cfg.n_energies,), -math.log(cfg.n_energies), dtype=torch.float32)
        self.register_buffer("base_ce_quad", base_ce, persistent=True)
        self.register_buffer("base_log_pi", base_log_pi, persistent=True)

    def _encode_ce_features(self, ce_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(ce_mean_norm, has_ce, is_stepped)` with exact `0.0 ULP` `CE=0.0 == CE=NaN` parity."""
        ce = _clean_ce_tensor(ce_raw.float())
        valid = torch.isfinite(ce)
        cnt = valid.sum(dim=-1)
        has_ce = cnt > 0
        is_stepped = cnt > 1
        ce_z = torch.where(valid, ce, torch.zeros_like(ce))
        ce_mean = ce_z.sum(dim=-1) / cnt.clamp(min=1).float()
        ce_mean_norm = torch.where(has_ce, (ce_mean / 100.0).clamp(0.0, 2.0), torch.zeros_like(ce_mean))
        return ce_mean_norm, has_ce.float(), is_stepped.float()

    def forward(
        self,
        spec_bag: dict[str, torch.Tensor],
        *,
        apply_ce_dropout: bool = False,
        drop_bag: torch.Tensor | None = None,
    ) -> SpecEncOut:
        mz = spec_bag["mz"].float()  # (B, P)
        pmz = spec_bag["pmz"].float()  # (B, P)
        w = spec_bag["w"].float()  # (B, P)
        peak_valid = spec_bag["peak_valid"].bool()  # (B, P)
        scan_idx = spec_bag["scan_idx"].long().clamp(0, self.cfg.s_max)  # (B, P)
        adduct = spec_bag["adduct"].long().clamp(0, self.cfg.n_adducts + 1)  # (B, P)
        pol = spec_bag["polarity"].long().clamp(0, 3)  # (B, P)
        ce_p = spec_bag["ce"].float()  # (B, P, MAX_CE)
        s_valid = spec_bag["s_valid"].bool()  # (B, S)
        s_pmz = spec_bag["s_pmz"].float()  # (B, S)

        B, P = mz.shape
        S = s_valid.shape[1]
        has_peaks = peak_valid.any(dim=-1)  # (B,)

        # 50% bag-level CE dropout during training (shared mask with Head-1!)
        if drop_bag is not None:
            ce_p = torch.where(drop_bag.view(B, 1, 1), torch.full_like(ce_p, float("nan")), ce_p)
        elif apply_ce_dropout and self.training and self.cfg.ce_drop_prob > 0.0:
            db = torch.rand((B, 1, 1), device=mz.device) < self.cfg.ce_drop_prob
            ce_p = torch.where(db, torch.full_like(ce_p, float("nan")), ce_p)

        nl = (pmz - mz).clamp(min=-50.0, max=2000.0)
        mz_ang = mz[..., None] * self.fourier_freqs[None, None, :] * (2.0 * math.pi / 1000.0)
        nl_ang = nl[..., None] * self.fourier_freqs[None, None, :] * (2.0 * math.pi / 1000.0)
        ce_mean_n, has_ce_f, is_step_f = self._encode_ce_features(ce_p)

        feat = torch.cat(
            [
                torch.sin(mz_ang),
                torch.cos(mz_ang),
                torch.sin(nl_ang),
                torch.cos(nl_ang),
                (mz / 1000.0).clamp(0.0, 3.0)[..., None],
                (nl / 1000.0).clamp(-0.1, 3.0)[..., None],
                w[..., None],
                torch.log1p(100.0 * w.clamp(min=0.0))[..., None],
                ce_mean_n[..., None],
                has_ce_f[..., None],
                is_step_f[..., None],
                (pmz / 1000.0).clamp(0.0, 3.0)[..., None],
            ],
            dim=-1,
        )
        h = self.peak_in(feat) + self.adduct_emb(adduct) + self.pol_emb(pol) + self.scan_pos_emb(scan_idx)
        h = h * peak_valid[..., None].to(h.dtype)

        # Pairwise same-scan & mass-difference attention bias (B, H, P, P)
        same_scan = (scan_idx[:, :, None] == scan_idx[:, None, :]).float()
        dmz = (mz[:, :, None] - mz[:, None, :]) / 100.0
        abs_dmz = dmz.abs().clamp(max=10.0)
        pair_f = torch.stack(
            [same_scan, dmz.clamp(-10.0, 10.0), torch.log1p(abs_dmz), (abs_dmz < 0.2).float()],
            dim=-1,
        )
        attn_bias = self.pair_bias_mlp(pair_f).permute(0, 3, 1, 2)  # (B, H, P, P)

        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
                h = rematerialize(
                    lambda t, _b=blk: _b(t, peak_valid, attn_bias),
                    h,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                h = blk(h, peak_valid, attn_bias)

        h = self.out_ln(h) * peak_valid[..., None].to(h.dtype)

        # Candidate-independent per-scan LatentCE q(e | S) from observable breakdown statistics
        with torch.autocast(mz.device.type, enabled=False):
            # Aggregate simple 9-dim observable breakdown stats per (b, s) strictly from peaks (ZERO mol info!)
            s_bd = torch.zeros((B, S, 9), dtype=torch.float32, device=mz.device)
            p_flat_w = torch.where(peak_valid, w.float(), torch.zeros_like(w))
            p_flat_mz = torch.where(peak_valid, mz.float(), torch.zeros_like(mz))
            p_flat_pmz = torch.where(peak_valid, pmz.float().clamp(min=50.0), torch.ones_like(pmz))
            p_ratio = (p_flat_mz / p_flat_pmz).clamp(0.0, 1.5)
            is_prec = peak_valid & ((p_flat_mz - p_flat_pmz).abs() < 0.05)

            s_idx_clamped = scan_idx.clamp(0, max(0, S - 1))
            w_sum_s = torch.zeros((B, S), dtype=torch.float32, device=mz.device).scatter_add_(1, s_idx_clamped, p_flat_w)
            w_denom = w_sum_s.clamp(min=1e-6)
            prec_w_s = torch.zeros((B, S), dtype=torch.float32, device=mz.device).scatter_add_(
                1, s_idx_clamped, torch.where(is_prec, p_flat_w, torch.zeros_like(p_flat_w))
            )
            mean_rat_s = (
                torch.zeros((B, S), dtype=torch.float32, device=mz.device).scatter_add_(
                    1, s_idx_clamped, p_flat_w * p_ratio
                )
                / w_denom
            )
            n_pk_s = torch.zeros((B, S), dtype=torch.float32, device=mz.device).scatter_add_(
                1, s_idx_clamped, peak_valid.float()
            )
            p_norm = p_flat_w / w_denom.gather(1, s_idx_clamped)
            ent_s = -torch.zeros((B, S), dtype=torch.float32, device=mz.device).scatter_add_(
                1, s_idx_clamped, torch.where(p_norm > 1e-8, p_norm * torch.log(p_norm.clamp(min=1e-8)), torch.zeros_like(p_norm))
            )
            s_bd[..., 0] = (prec_w_s / w_denom).clamp(0.0, 1.0)
            s_bd[..., 1] = mean_rat_s.clamp(0.0, 1.5)
            s_bd[..., 2] = torch.log1p(n_pk_s) / 5.0
            s_bd[..., 3] = ent_s / 5.0
            s_bd[..., 4] = (s_pmz / 500.0).clamp(0.0, 4.0)
            s_bd[..., 5] = torch.log(s_pmz.clamp(min=50.0) / 300.0)
            s_bd = s_bd * s_valid[..., None].float()

            base_ce = self.base_ce_quad.view(1, 1, -1).expand(B, S, -1)
            base_lpi = self.base_log_pi.view(1, 1, -1).expand(B, S, -1)
            ce_lat, lpi_lat, ce_hat = self.latent_ce(
                s_bd.reshape(B * S, 9),
                base_ce.reshape(B * S, -1),
                base_lpi.reshape(B * S, -1),
            )
            ce_lat = ce_lat.view(B, S, -1)
            lpi_lat = lpi_lat.view(B, S, -1)
            ce_hat = ce_hat.view(B, S) * s_valid.float()

        return SpecEncOut(
            h_peak=h,
            peak_valid=peak_valid,
            peak_w=w,
            has_peaks=has_peaks,
            ce_latent=ce_lat,
            log_pi_latent=lpi_lat,
            ce_hat=ce_hat,
        )


class SpecAtomCrossLayer(nn.Module):
    """One deep Peak -> Candidate Atom cross-attention + FFN layer (exact `S=null => 0.0` preserving)."""

    def __init__(self, d_cross: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.d_cross = d_cross
        self.n_heads = n_heads
        self.head_dim = d_cross // n_heads
        self.ln_q = nn.LayerNorm(d_cross)
        self.ln_kv = nn.LayerNorm(d_cross)
        self.q_proj = nn.Linear(d_cross, d_cross)
        self.kv_proj = nn.Linear(d_cross, 2 * d_cross)
        self.out_proj = nn.Linear(d_cross, d_cross)
        self.ln_ffn = nn.LayerNorm(d_cross)
        self.ffn = nn.Sequential(
            nn.Linear(d_cross, d_cross * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_cross * ffn_mult, d_cross),
        )
        self.dropout = float(dropout)

    def forward(
        self,
        h_cp: torch.Tensor,  # (BK, P, D)
        a_mol: torch.Tensor,  # (BK, A, D)
        peak_valid: torch.Tensor,  # (BK, P) bool
        atom_valid: torch.Tensor,  # (BK, A) bool
    ) -> torch.Tensor:
        BK, P, D = h_cp.shape
        A = a_mol.shape[1]
        q = self.q_proj(self.ln_q(h_cp)).view(BK, P, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.ln_kv(a_mol)).view(BK, A, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        any_a = atom_valid.any(dim=-1, keepdim=True)
        safe_a = atom_valid.clone()
        safe_a[:, 0] = safe_a[:, 0] | (~any_a[:, 0])
        a_mask = torch.where(
            safe_a[:, None, None, :],
            torch.zeros(1, device=h_cp.device, dtype=q.dtype),
            torch.full((1,), -1e4, device=h_cp.device, dtype=q.dtype),
        )
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=a_mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(BK, P, D)
        h_cp = h_cp + self.out_proj(y)
        h_cp = h_cp + self.ffn(self.ln_ffn(h_cp))
        return h_cp * peak_valid[..., None].to(h_cp.dtype)


class SpecAtomFragTower(nn.Module):
    """Deep 4L Multi-Scan Spectrum-to-Atom/Fragment Cross-Attention Tower (`~15.5M` params).

    Subsumes E2E-v10.2 cross-attention + SpecUni `r_cross` + `AtomPeak` with exact `S=null => 0.0` gating.
    """

    def __init__(self, cfg: SpecMasterPhysicsConfig):
        super().__init__()
        self.cfg = cfg
        dc = cfg.d_cross
        # Fuse H_peak (d_spec) + per-(cand, peak) physics [E_peak, gain_peak, dmz_cal, supported, F_peak]
        self.peak_phys_in = nn.Linear(cfg.d_spec + 4 + cfg.d_frag_peak, dc)
        self.atom_in = nn.Linear(cfg.d_mol, dc)
        self.layers = nn.ModuleList(
            SpecAtomCrossLayer(dc, cfg.cross_heads, cfg.cross_ffn_mult, cfg.dropout)
            for _ in range(cfg.cross_layers)
        )
        self.out_ln = nn.LayerNorm(dc)
        self.to_peak_duel = nn.Linear(dc, cfg.d_peak_duel, bias=False)
        # Spectrum-gated per-peak score readout (no un-gated bias -> exact S=null => 0.0!)
        self.peak_score_head = nn.Sequential(
            nn.Linear(dc, dc // 2, bias=False),
            nn.GELU(),
            nn.Linear(dc // 2, 1, bias=False),
        )

    def forward(
        self,
        h_peak: torch.Tensor,  # (B, P, d_spec)
        peak_valid: torch.Tensor,  # (B, P) bool
        peak_w: torch.Tensor,  # (B, P) float32
        atom_states: torch.Tensor,  # (B, K, A, d_mol)
        atom_valid: torch.Tensor,  # (B, K, A) bool
        cand_valid: torch.Tensor,  # (B, K) bool
        peak_phys: torch.Tensor,  # (B, K, P, 4 + d_frag_peak) float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(z_cp: (B, K, P, d_peak_duel), r_cross: (B, K))`, both strictly `0.0` when `S=null`."""
        B, K, A, _ = atom_states.shape
        P = h_peak.shape[1]
        BK = B * K

        # Split peak_phys_in.weight at d_spec so spectrum half applies ONCE to (B, P, d_spec)
        # and broadcasts over K candidates (exact state_dict parity, ~80% fewer MACs!).
        w_spec = self.peak_phys_in.weight[:, : self.cfg.d_spec]
        w_phys = self.peak_phys_in.weight[:, self.cfg.d_spec :]
        x_spec = F.linear(h_peak, w_spec, self.peak_phys_in.bias)  # (B, P, d_cross)
        x_phys = F.linear(peak_phys.to(h_peak.dtype), w_phys)  # (B, K, P, d_cross)
        x = x_spec[:, None, :, :] + x_phys
        pv_bk = (peak_valid[:, None, :] & cand_valid[:, :, None]).reshape(BK, P)
        av_bk = (atom_valid & cand_valid[:, :, None]).reshape(BK, A)
        x = x.reshape(BK, P, self.cfg.d_cross) * pv_bk[..., None].to(x.dtype)
        a = self.atom_in(atom_states.reshape(BK, A, self.cfg.d_mol)) * av_bk[..., None].to(x.dtype)

        for layer in self.layers:
            if self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = rematerialize(
                    lambda t, _l=layer: _l(t, a, pv_bk, av_bk),
                    x,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                x = layer(x, a, pv_bk, av_bk)

        x = self.out_ln(x) * pv_bk[..., None].to(x.dtype)
        z_cp = self.to_peak_duel(x).view(B, K, P, self.cfg.d_peak_duel) * pv_bk.view(B, K, P, 1).to(x.dtype)

        # Intensity-weighted sum over valid peaks -> strictly 0.0 when peak_valid is all False!
        p_score = self.peak_score_head(x).view(B, K, P).float()
        w_eff = torch.where(pv_bk.view(B, K, P), peak_w[:, None, :].float(), torch.zeros_like(p_score))
        w_sum = w_eff.sum(dim=-1).clamp(min=1e-6)
        has_p = pv_bk.view(B, K, P).any(dim=-1)
        r_cross = torch.where(has_p, (p_score * w_eff).sum(dim=-1) / w_sum, torch.zeros((B, K), device=x.device))
        return z_cp, r_cross


class SlatePeakDuel(nn.Module):
    """Peak-Differential Cross-Candidate Slate Transformer (`~7.5M` params).

    1. At every observed peak `p`, combines `z_cp` with exact leave-one-out competitive explanation
       differentials (`delta_E_max`, `delta_E_mean`, `delta_gain_max`, `delta_gain_mean`) and runs
       cross-candidate self-attention across the `K` candidates at peak `p` (`(B*P, K, d_peak_duel)`).
    2. Intensity-pools peak-differential states into `(B, K, d_slate)`, concatenates centered
       spectrum-gated physics summaries, and runs a 3-layer Cross-Candidate Slate Transformer.
    3. Exact algebraic `S=null => 0.0` vanishing: zero additive un-gated bias on molecular features!
    """

    def __init__(self, cfg: SpecMasterPhysicsConfig):
        super().__init__()
        self.cfg = cfg
        dp = cfg.d_peak_duel
        ds = cfg.d_slate
        # Inject 4 leave-one-out peak differentials into z_cp (bias=False for S=null => 0.0)
        self.diff_in = nn.Linear(4, dp, bias=False)
        self.peak_cand_attn = PreNormSelfAttnBlock(dp, cfg.peak_duel_heads, ffn_mult=2, dropout=cfg.dropout)

        # Pool peak-level competitive states (intensity-weighted mean + max) + 5 physics summaries -> d_slate
        self.slate_in = nn.Linear(2 * dp + 5, ds, bias=False)
        self.slate_blocks = nn.ModuleList(
            PreNormSelfAttnBlock(ds, cfg.slate_heads, cfg.slate_ffn_mult, cfg.dropout)
            for _ in range(cfg.slate_layers)
        )
        self.slate_ln = nn.LayerNorm(ds)
        self.score_out = nn.Linear(ds, 1, bias=False)
        nn.init.zeros_(self.score_out.weight)  # Step-0 stability

    def forward(
        self,
        z_cp: torch.Tensor,  # (B, K, P, d_peak_duel)
        e_peak: torch.Tensor,  # (B, K, P) float32
        gain_peak: torch.Tensor,  # (B, K, P) float32
        peak_valid: torch.Tensor,  # (B, P) bool
        peak_w: torch.Tensor,  # (B, P) float32
        cand_valid: torch.Tensor,  # (B, K) bool
        phys_summary: torch.Tensor,  # (B, K, 5) float32 (already 0.0 when S=null)
    ) -> torch.Tensor:
        """Returns `s_slate: (B, K)` strictly `0.0` when `S=null`."""
        B, K, P, dp = z_cp.shape
        has_peaks = peak_valid.any(dim=-1)  # (B,)
        g_spec = (has_peaks[:, None] & cand_valid).float()  # (B, K)

        # 1. Exact leave-one-out per-peak competitive differentials
        d_e_max, d_e_mean = _leave_one_out_stats(e_peak, cand_valid)
        d_g_max, d_g_mean = _leave_one_out_stats(gain_peak, cand_valid)
        diff_f = torch.stack([d_e_max, d_e_mean, d_g_max, d_g_mean], dim=-1).clamp(-10.0, 10.0)
        z = z_cp + self.diff_in(diff_f.to(z_cp.dtype))
        pv_bkp = peak_valid[:, None, :] & cand_valid[:, :, None]
        z = z * pv_bkp[..., None].to(z.dtype)

        # 2. Per-peak cross-candidate attention: (B*P, K, dp)
        z_bp = z.permute(0, 2, 1, 3).contiguous().view(B * P, K, dp)
        cv_bp = (cand_valid[:, None, :] & peak_valid[:, :, None]).reshape(B * P, K)
        z_bp = self.peak_cand_attn(z_bp, cv_bp)
        z_out = z_bp.view(B, P, K, dp).permute(0, 2, 1, 3).contiguous()  # (B, K, P, dp)

        # 3. Intensity-weighted mean + max pooling over peaks (strictly 0.0 when S=null)
        w_eff = torch.where(pv_bkp, peak_w[:, None, :].float(), torch.zeros((B, K, P), device=z.device))
        w_sum = w_eff.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        z_mean = (z_out.float() * w_eff[..., None]).sum(dim=2) / w_sum  # (B, K, dp)
        z_max = z_out.float().masked_fill(~pv_bkp[..., None], -1e4).max(dim=2).values
        z_max = torch.where(has_peaks[:, None, None] & cand_valid[:, :, None], z_max, torch.zeros_like(z_max))

        # 4. Slate Transformer across K candidates
        h = self.slate_in(torch.cat([z_mean, z_max, phys_summary.float()], dim=-1).to(z.dtype))
        h = h * g_spec[..., None].to(h.dtype)
        for blk in self.slate_blocks:
            h = blk(h, cand_valid & has_peaks[:, None])
        h = self.slate_ln(h)
        s_slate = self.score_out(h).squeeze(-1).float() * g_spec
        return s_slate


class SpecMasterPhysicsV1(nn.Module):
    """Unified ~44M Full-Corpus Pure-Physics Same-Formula Listwise Master Scorer."""

    def __init__(self, cfg: SpecMasterPhysicsConfig):
        super().__init__()
        self.cfg = cfg
        self.forward_v5 = ForwardPhysicsV5(cfg.to_physics_v5_config())
        self.spec_enc = MultiScanSpectrumEncoder(cfg)
        self.frag_to_peak = nn.Linear(cfg.d_pair, cfg.d_frag_peak, bias=False)
        self.atom_ln = nn.LayerNorm(cfg.d_mol)
        self.cross_tower = SpecAtomFragTower(cfg)
        self.slate_duel = SlatePeakDuel(cfg)

        # Learnable positive fusion scales + listwise temperature
        self.beta_fwd_raw = nn.Parameter(torch.tensor(0.54132485))  # softplus -> 1.0
        self.beta_cross_raw = nn.Parameter(torch.tensor(-0.4327521))  # softplus -> 0.5
        self.log_temp = nn.Parameter(torch.tensor(0.0))  # temp = exp(log_temp) clamped [0.2, 5.0]
        self._head1_frozen = False

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load_forward_v6b_warm_start(self, ckpt_path: Path) -> None:
        """Warm-start Head-1 (`forward_v5`) strictly from clean `Forward-v6b` checkpoint."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["weights"] if isinstance(ck, dict) and "weights" in ck else (
            ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        )
        missing, unexpected = self.forward_v5.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Forward-v6b warm-start mismatch: missing={missing}, unexpected={unexpected}")

    def freeze_head1(self) -> None:
        self._head1_frozen = True
        for p in self.forward_v5.parameters():
            p.requires_grad_(False)
        self.forward_v5.eval()

    def unfreeze_head1(self) -> None:
        self._head1_frozen = False
        for p in self.forward_v5.parameters():
            p.requires_grad_(True)
        self.forward_v5.train(self.training)

    def head1_snapshot(self) -> dict[str, torch.Tensor]:
        """Clone Head-1 weights on CPU/GPU for L2-SP anchoring during Stage-2 gentle unfreeze."""
        return {k: v.detach().clone() for k, v in self.forward_v5.state_dict().items() if v.is_floating_point()}

    def l2_sp_loss(self, ref_sd: dict[str, torch.Tensor]) -> torch.Tensor:
        """L2-SP penalty anchoring unfrozen `Forward-v6b` weights to their clean warm-start."""
        total = torch.zeros((), device=self.beta_fwd_raw.device, dtype=torch.float32)
        n = 0
        for name, p in self.forward_v5.named_parameters():
            if p.requires_grad and name in ref_sd:
                ref = ref_sd[name].to(device=p.device, dtype=torch.float32)
                total = total + (p.float() - ref).pow(2).mean()
                n += 1
        return total / max(1, n)

    def _encode_mols_and_frags(
        self,
        mol_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run `Forward-v6b` MoleculeEncoder + FragmentCascade ONCE per unique molecule."""
        fwd = self.forward_v5
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in mol_batch.items()}
        atom_mask = indexed["tok_kind"] == 2
        ctx = torch.no_grad() if self._head1_frozen else contextlib.nullcontext()
        with ctx:
            atom_h, glob = fwd.mol(
                indexed["tok_feat"],
                indexed["tok_kind"],
                indexed["pair_code"],
                indexed["mol_tok"],
            )
            atom_h = atom_h * atom_mask[:, None].to(atom_h.dtype)

            d = fwd.cfg.d_model
            rows, L = indexed["pair_code"].shape[:2]
            lo, hi = indexed["frag_lo"], indexed["frag_hi"]
            fm = indexed["frag_mol"]
            chunk_row = indexed["chunk_row"]
            mol_atoms = indexed["mol_atoms"]
            T = atom_h.shape[0]
            dev = atom_h.device
            act = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else atom_h.dtype

            with torch.autocast(dev.type, enabled=False):
                h32 = atom_h.float()
                base = 10.0 * torch.tanh(fwd.pool_q(h32) / 10.0)
                P_heads = base.shape[-1]
                value = fwd.pool_v(h32).view(T, P_heads, d // P_heads)
                w_p = torch.exp(base) * atom_mask[:, None]
                wv = (w_p[..., None] * value).view(T, d)
                pooled = fragment_pool(
                    h32.view(rows, L, d),
                    w_p.view(rows, L, P_heads),
                    wv.view(rows, L, d),
                    lo,
                    hi,
                    indexed["frag_base"],
                    chunk_row,
                    fm,
                    indexed["tok_mol"],
                    mol_atoms,
                    output_dtype=act,
                )

            first, second = fwd.cut_mlp[0], fwd.cut_mlp[2]
            w_in, w_out, w_bond = first.weight.split(d, 1)
            bond_tok = indexed["bond_tok"]
            B_bnd = bond_tok.shape[0]
            a_in, a_out = bond_tok.flatten(), bond_tok.flip(1).flatten()
            bond_table = torch.cat([e.weight for e in fwd.bond_feat_emb]) @ w_bond.T
            bond_emb = multi_hot(indexed["bond_feat"], [e.num_embeddings for e in fwd.bond_feat_emb]).to(act) @ bond_table.to(act)
            ends = F.linear(gather(atom_h.to(act), a_in), w_in.to(act)) + F.linear(gather(atom_h.to(act), a_out), w_out.to(act))
            g_cut = fwd.cut_mlp[1](ends + bond_emb.repeat_interleave(2, 0) + first.bias.to(act))
            with torch.autocast(dev.type, enabled=False):
                cut_db = F.linear(g_cut.float(), second.weight, second.bias)
            cb = indexed["frag_cut_bonds"]
            cb_valid = cb >= 0
            cbs = cb.clamp(min=0)
            bu = indexed["bond_u"][cbs]
            u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
            directed = torch.where(cb_valid, 2 * cbs + (~u_in).long(), 2 * B_bnd)

            with torch.autocast(dev.type, enabled=False):
                fv = indexed["formula_vec"].float()
                form_feat = fwd.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], dim=-1))
            cuts_feat = fwd.cuts_emb(indexed["frag_cuts"].clamp(0, 3))
            cut_pad = torch.cat([cut_db, cut_db.new_zeros(1, d)], dim=0)
            cut_sum = gather(cut_pad, directed.flatten()).view(lo.shape[0], directed.shape[1], d).sum(dim=1)
            form_slot = gather(form_feat, indexed["frag_formula"])
            frag_in = torch.cat(
                [pooled.to(act), cut_sum.to(act), form_slot.to(act), cuts_feat.to(act), gather(glob, fm).to(act)],
                dim=-1,
            )
            frag = fwd.frag_mlp(frag_in)
            projected = fwd.frag_proj(frag)
            if fwd.cfg.frag_layers:
                projected = fwd.fragment_context(projected, indexed, glob)

        # Gather dense heavy-atom states (N_mol, A_max, d_mol)
        A_max = self.cfg.a_max
        mol_tok = indexed["mol_tok"]
        a_ar = torch.arange(A_max, device=atom_h.device)[None, :]
        atom_valid = a_ar < mol_atoms[:, None].clamp(max=A_max)
        tok_idx = (mol_tok[:, None] + 1 + a_ar).clamp(0, T - 1)
        atom_states = self.atom_ln(atom_h[tok_idx]) * atom_valid[..., None].to(atom_h.dtype)
        return atom_states, atom_valid, projected, glob

    def _score_head1_and_extract_peak_phys(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        spec_out: SpecEncOut,
        meta: dict[str, torch.Tensor],
        *,
        drop_bag: torch.Tensor | None = None,
        n_real_pairs: int = 0,
    ) -> tuple[
        torch.Tensor,  # atom_states_bk (B, K, A_max, d_mol)
        torch.Tensor,  # atom_valid_bk (B, K, A_max)
        torch.Tensor,  # ll_fwd (B, K)
        torch.Tensor,  # e_peak (B, K, P)
        torch.Tensor,  # gain_peak (B, K, P)
        torch.Tensor,  # peak_phys (B, K, P, 4 + d_frag_peak)
        torch.Tensor,  # phys_summary_raw (B, K, 4) [smooth_log_m, expl_frac, ppm_cal_gain, ll_fwd]
    ]:
        """Run native `Forward-v6b` Head-1 (`match_likelihood` + `censored_absence_score`) & extract `(B, K, P)` physics.

        Matches native `ForwardPhysicsV5.forward_matched` to <= 1e-4 on BOTH CPU and CUDA, skips
        padded pairs in energy MLPs, and strictly masks real edges (`e_idx < n_edges`) so padded
        dummy edges never touch forward or backward.
        """
        dev = raw["n"].device
        B, K = meta["bag_mols"].shape
        P = spec_out.h_peak.shape[1]
        S_max = meta["bag_s_valid"].shape[1]
        bag_mols = meta["bag_mols"].long()
        cand_valid = meta["bag_c_valid"].bool()
        bag_pair_idx = meta["bag_pair_idx"].long()  # (B, K, S_max)
        has_peaks = spec_out.has_peaks

        # Expand ragged batch on GPU/CPU
        batch_d, match_d = expand(raw, shape)
        if "peak_feat" not in batch_d:
            s_peaks = raw["s_peaks"].long()
            up_spec, _, up_valid, _ = segments(s_peaks, int(shape.upeaks))
            up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
            up_feat = gpu_peak_features(
                raw["p_mz"].double(),
                raw["p_w"].float(),
                up_spec_pad,
                raw["s_pmz"].double(),
                s_peaks,
            )
            up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
            batch_d["peak_feat"] = up_feat[match_d["peak_u"].long()]

        atom_states_u, atom_valid_u, projected, glob = self._encode_mols_and_frags(batch_d)

        # Gather per-(B, K) atom states
        nm = atom_states_u.shape[0]
        bm_safe = bag_mols.clamp(0, max(0, nm - 1))
        atom_states_bk = atom_states_u[bm_safe] * cand_valid[:, :, None, None].to(atom_states_u.dtype)
        atom_valid_bk = atom_valid_u[bm_safe] & cand_valid[:, :, None]

        # Run native Forward-v6b physics likelihood
        fwd = self.forward_v5
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch_d.items()}
        ce_inst = _clean_ce_tensor(indexed["ce"].float())
        # Apply shared bag-level 50% CE dropout to Head-1 as well!
        if drop_bag is not None:
            S_inst_all = ce_inst.shape[0]
            drop_inst = torch.zeros(S_inst_all, dtype=torch.bool, device=dev)
            b_drop = drop_bag.view(B, 1, 1).expand(B, K, S_max)
            p_ok = (bag_pair_idx >= 0) & (bag_pair_idx < S_inst_all) & cand_valid[:, :, None] & meta["bag_s_valid"][:, None, :]
            drop_inst.scatter_(0, bag_pair_idx.clamp(0, S_inst_all - 1).reshape(-1), (b_drop & p_ok).reshape(-1))
            ce_inst = torch.where(drop_inst[:, None], torch.full_like(ce_inst, float("nan")), ce_inst)
        indexed["ce"] = ce_inst
        full = batch_d | match_d
        S_inst = int(batch_d["spec_valid"].shape[0])
        Q_tot = int(batch_d["peak_spec"].shape[0])
        peak_spec = batch_d["peak_spec"].long().clamp(0, S_inst - 1)
        spec_valid = batch_d["spec_valid"].bool()

        ctx = torch.no_grad() if self._head1_frozen else contextlib.nullcontext()
        with ctx:
            with torch.autocast(dev.type, enabled=False):
                denoise_on = fwd.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")
                peak_keep = spec_denoise_keep_mask(
                    full["peak_mz"],
                    batch_d["peak_w"],
                    batch_d["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch_d["spec_valid"],
                    fwd.cfg.denoise_mode,
                    presorted=True,
                )
                w_safe, f_obs = grass_safe_weights(
                    batch_d["peak_w"],
                    batch_d["peak_spec"],
                    batch_d["spec_valid"],
                    fwd.cfg.grass_tau,
                    presorted=True,
                    peak_keep=peak_keep if denoise_on else None,
                )
                ce_eff, live, log_pi, has_ce = fwd.obs.calibrate_ce(
                    indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
                )
                ce_eff, log_pi, _ = fwd.apply_latent_ce(
                    ce_eff,
                    log_pi,
                    has_ce,
                    indexed["domain_id"],
                    full["peak_mz"],
                    w_safe,
                    peak_keep,
                    batch_d["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch_d["spec_valid"],
                    ce_true=None,
                    presorted=True,
                )

            # Reuse ALREADY-computed `projected` & `glob`, skip padded pairs (`:n_rp`),
            # and precompute FiLM scales on the small scan table BEFORE gathering!
            with torch.autocast(dev.type, enabled=False):
                cond_base = fwd.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
                gamma_base, beta_base = fwd.film(cond_base).chunk(2, dim=-1)
                scale_base = 1.0 + torch.tanh(gamma_base)  # (S, dp)
                gamma_e, beta_e = fwd.energy_cond(ce_eff, has_ce)  # (S, K_E, dp)
                scale_e = 1.0 + torch.tanh(gamma_e)  # (S, K_E, dp)

            row_spec = indexed["row_spec"]
            pair_row_all = indexed["pair_row"]
            pair_frag_all = indexed["pair_frag"]
            R_rows = int(row_spec.shape[0])
            P_total = int(pair_frag_all.shape[0])
            n_rp = min(P_total, int(n_real_pairs)) if n_real_pairs > 0 else P_total
            pair_row = pair_row_all[:n_rp]
            pair_frag = pair_frag_all[:n_rp]
            pair_spec = row_spec[pair_row]
            K_e = int(ce_eff.shape[1])
            use_ckpt = fwd.cfg.checkpoint_energies and self.training and torch.is_grad_enabled()

            def _pair_energy_chunk(pf_c: torch.Tensor, ps_c: torch.Tensor) -> torch.Tensor:
                px_c = projected[pf_c]
                sb_c = gather(scale_base.to(px_c.dtype), ps_c, presorted=True)
                bb_c = gather(beta_base.to(px_c.dtype), ps_c, presorted=True)
                hp_c = px_c * sb_c + bb_c
                hin_c = hp_c if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_c)
                pk_list = []
                for ke in range(K_e):
                    sk, bk = scale_e[:, ke], beta_e[:, ke]
                    if use_ckpt:
                        ck = rematerialize(
                            lambda h_, s_, b_, p_: fwd._energy_capped(
                                h_, s_, b_, p_, scale_precomputed=True, presorted=True
                            ),
                            hin_c,
                            sk,
                            bk,
                            ps_c,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    else:
                        ck = fwd._energy_capped(hin_c, sk, bk, ps_c, scale_precomputed=True, presorted=True)
                    pk_list.append(ck)
                return pk_list[0] if K_e == 1 else torch.cat(pk_list, dim=-1)

            pair_chunk = 262_144
            if n_rp <= pair_chunk:
                capped_all = _pair_energy_chunk(pair_frag, pair_spec)
            else:
                capped_parts = []
                for p0 in range(0, n_rp, pair_chunk):
                    p1 = min(n_rp, p0 + pair_chunk)
                    capped_parts.append(_pair_energy_chunk(pair_frag[p0:p1], pair_spec[p0:p1]))
                capped_all = torch.cat(capped_parts, dim=0)

            with torch.autocast(dev.type, enabled=False):
                pooled = segment_lse_2d(capped_all.float(), pair_row, R_rows, presorted=True, all_finite=True)
                row_logits_k = pooled.view(R_rows, K_e, ITEMS).permute(1, 0, 2)

            t_noise = fwd.noise_logits(
                indexed,
                cond_base,
                ce_eff=ce_eff,
                live=live,
                has_ce=has_ce,
                peak_valid=peak_keep if denoise_on else None,
            )

            # Native Forward-v6b matching, exact likelihood (signal=logsigmoid(-t)), and bilateral absence!
            with torch.autocast(dev.type, enabled=False):
                full_w = full | {"peak_w": w_safe.contiguous()}
                match_tup, eff_edges, eff_hits, _mstats = compact_match_exact(
                    full_w, edges=shape.edges, hits=8
                )
                # Trim edge arrays to exact accepted `n_e` before match_likelihood (shrinks native backward sort!)
                n_e_trim = max(1, min(eff_edges, int(_mstats.get("edges", eff_edges))))
                if n_e_trim < eff_edges:
                    if len(match_tup) == 2:
                        f_cpu, i_cpu = match_tup
                        match_tup = (
                            {
                                **f_cpu,
                                "e_peak": f_cpu["e_peak"][:n_e_trim].contiguous(),
                                "e_item": f_cpu["e_item"][:n_e_trim].contiguous(),
                                "e_dmz": f_cpu["e_dmz"][:n_e_trim].contiguous(),
                                "e_mz": f_cpu["e_mz"][:n_e_trim].contiguous(),
                            },
                            i_cpu,
                        )
                    else:
                        iv_c, ep_c, ei_c, dm_c, emz_c, inf_c = match_tup
                        match_tup = (
                            iv_c,
                            ep_c[:n_e_trim].contiguous(),
                            ei_c[:n_e_trim].contiguous(),
                            dm_c[:n_e_trim].contiguous(),
                            emz_c[:n_e_trim].contiguous(),
                            inf_c,
                        )
                    eff_edges = n_e_trim
                iv_match = match_tup[0]["item_valid"] if dev.type == "cpu" else match_tup[0]
                log_p_det, item_valid = fwd.combine_energies_and_observe(
                    row_logits_k,
                    iv_match,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=True,
                )
                measured = match_likelihood(
                    full_w,
                    log_p_det.contiguous(),
                    t_noise.contiguous(),
                    fwd.obs.offset_ppm,
                    fwd.obs.log_sigma_ppm,
                    fwd.obs.log_sigma_abs,
                    edges=eff_edges,
                    hits=eff_hits,
                    per_peak=True,
                    peak_signal=True,
                    edge_table=True,
                    precomputed_match=match_tup,
                )
                spec_ll = measured["spec_ll"]
                expl_inst = measured["explained"]
                u_peak = measured["peak_signal"]  # (Q,) -inf where unmatched
                ep = measured["e_peak"].long()
                ei = measured["e_item"].long()
                dm = measured["e_dmz"].float()
                emz = measured["e_mz"].float()
                n_edges = measured["edges"]

                smooth_log_m, _unmatched_mass = fwd.censored_absence_score(
                    log_p_det,
                    item_valid,
                    ei,
                    n_edges,
                    full["row_spec"],
                    full["spec_valid"],
                    presorted=True,
                    e_peak=ep if denoise_on else None,
                    peak_keep=peak_keep if denoise_on else None,
                )
                ll_inst = (spec_ll + fwd.cfg.absence_weight * smooth_log_m) * spec_valid.float()

                # Native Forward-v6b per-peak signal responsibility & gain (exact sign: signal = u + logsigmoid(-t))
                has_edge = torch.isfinite(u_peak)
                t_p = t_noise.float().reshape(-1)[:Q_tot]
                log_bg_p = F.logsigmoid(t_p) - full["log_range"][peak_spec].float()
                u_safe = torch.where(has_edge, u_peak, torch.zeros_like(u_peak))
                sig_p = u_safe + F.logsigmoid(-t_p)
                e_peak_q = torch.where(has_edge, torch.sigmoid((sig_p - log_bg_p).clamp(-15.0, 15.0)), torch.zeros_like(u_peak))
                ll_peak_p = torch.where(has_edge, torch.logaddexp(sig_p, log_bg_p), log_bg_p)
                gain_q = (ll_peak_p - log_bg_p).clamp(-8.0, 12.0)
                supp_q = has_edge.float()

                # Strictly real edges ONLY (`e_ar < n_edges` and `ep < Q_tot - 1`) — ZERO dummy-edge pollution!
                e_ar = torch.arange(ep.shape[0], device=dev, dtype=torch.int64)
                real_e = (e_ar < n_edges.to(torch.int64)) & (ep >= 0) & (ep < Q_tot - 1) & (ei >= 0)
                ep_s = ep.clamp(0, max(0, Q_tot - 1))
                ei_s = ei.clamp(0, max(0, log_p_det.numel() - 1))

                # Detached edge weights over real edges ONLY for mass self-cal & matched-fragment pooling
                e_spec = peak_spec[ep_s]
                dom_e = full["domain_id"][e_spec].long()
                pol_e = (full["spec_charge"][e_spec] > 0).long()
                off_ppm = fwd.obs.offset_ppm[dom_e, pol_e].detach()
                sig_ppm = torch.exp(fwd.obs.log_sigma_ppm[dom_e].detach()).clamp(min=1.0, max=50.0)
                sig_abs = torch.exp(fwd.obs.log_sigma_abs[dom_e].detach()).clamp(min=1e-4, max=0.05)
                sig_da = torch.sqrt((sig_ppm * 1e-6 * emz.clamp(min=1.0)) ** 2 + sig_abs**2)
                err_da = dm - off_ppm * 1e-6 * emz
                log_m = -0.5 * (err_da / sig_da).pow(2) - torch.log(sig_da)
                lp_flat = log_p_det.detach().reshape(-1)
                log_e_score = torch.where(real_e, lp_flat[ei_s] + log_m, torch.full_like(log_m, -1e4))
                pk_max = torch.full((Q_tot,), -1e4, device=dev, dtype=torch.float32)
                pk_max.scatter_reduce_(0, ep_s, log_e_score, reduce="amax", include_self=True)
                ew_un = torch.where(real_e, torch.exp((log_e_score - pk_max[ep_s]).clamp(-30.0, 0.0)), torch.zeros_like(log_e_score))
                ew_sum = torch.zeros(Q_tot, device=dev, dtype=torch.float32).scatter_add_(0, ep_s, ew_un)
                ew = torch.where(real_e, ew_un / ew_sum[ep_s].clamp(min=1e-12), torch.zeros_like(ew_un))

                dmz_cal_q, _, _, ppm_gain_s = compute_mass_self_cal(
                    dm, emz, ep_s, real_e, ew, peak_spec, w_safe.float(), has_edge, spec_valid
                )

        # OUTSIDE `torch.no_grad()` so `self.frag_to_peak` ALWAYS trains in Stage 1!
        proj_for_peak = projected.detach() if self._head1_frozen else projected
        frag_proj_all = self.frag_to_peak(proj_for_peak.to(self.frag_to_peak.weight.dtype)).float()
        frag_f = batch_d["frag_formula"].long()
        n_u = int(batch_d["formula_vec"].shape[0])
        frag_f_s = frag_f.clamp(0, max(0, n_u - 1))
        frag_ok = (frag_f >= 0) & (frag_f < n_u)
        form_emb = torch.zeros((n_u, self.cfg.d_frag_peak), device=dev, dtype=torch.float32)
        form_cnt = torch.zeros(n_u, device=dev, dtype=torch.float32)
        form_emb.index_add_(0, frag_f_s, frag_proj_all * frag_ok[:, None].float())
        form_cnt.index_add_(0, frag_f_s, frag_ok.float())
        form_emb = form_emb / form_cnt.clamp(min=1.0)[:, None]

        row_formula = full["row_formula"].long()
        n_r = max(1, row_formula.shape[0])
        row_idx = (ei_s // ITEMS).clamp(0, n_r - 1)
        f_idx = row_formula[row_idx].clamp(0, max(0, n_u - 1))
        e_frag = form_emb[f_idx] * (ew * real_e.float())[:, None]
        frag_q = torch.zeros((Q_tot, self.cfg.d_frag_peak), device=dev, dtype=torch.float32)
        frag_q.index_add_(0, ep_s, e_frag)

        # Aggregate per-(B, K) scan-averaged Head-1 scalars
        pidx_safe = bag_pair_idx.clamp(0, max(0, S_inst - 1))
        p_valid = (bag_pair_idx >= 0) & cand_valid[:, :, None] & meta["bag_s_valid"][:, None, :]
        p_cnt = p_valid.float().sum(dim=-1).clamp(min=1.0)
        g_spec = (has_peaks[:, None] & cand_valid).float()

        ll_fwd = ((ll_inst[pidx_safe] * p_valid.float()).sum(dim=-1) / p_cnt) * g_spec
        expl_frac = ((expl_inst[pidx_safe] * p_valid.float()).sum(dim=-1) / p_cnt) * g_spec
        absent_pen = ((smooth_log_m[pidx_safe] * p_valid.float()).sum(dim=-1) / p_cnt) * g_spec
        ppm_gain = ((ppm_gain_s[pidx_safe] * p_valid.float()).sum(dim=-1) / p_cnt) * g_spec

        # Map per-instance peak tensors `(Q,)` into dense `(B, K, P)` via `peak_scan_local`
        psl = meta["peak_scan_local"].long()  # (B, P, 2): (scan_pos_in_bag, local_peak_idx)
        s_pos = psl[:, :, 0].clamp(0, max(0, S_max - 1))  # (B, P)
        loc_p = psl[:, :, 1].clamp(min=0)  # (B, P)

        inst_n_pk = torch.zeros(S_inst, dtype=torch.long, device=dev)
        inst_n_pk.scatter_add_(0, peak_spec, torch.ones_like(peak_spec))
        inst_p_start = torch.cumsum(inst_n_pk, dim=0) - inst_n_pk

        s_pos_bk = s_pos[:, None, :].expand(B, K, P)
        inst_bkp = torch.gather(bag_pair_idx, 2, s_pos_bk)  # (B, K, P)
        valid_bkp = (inst_bkp >= 0) & spec_out.peak_valid[:, None, :] & cand_valid[:, :, None]
        inst_safe = inst_bkp.clamp(0, max(0, S_inst - 1))
        q_idx = (inst_p_start[inst_safe] + loc_p[:, None, :]).clamp(0, max(0, Q_tot - 1))

        e_peak = torch.where(valid_bkp, e_peak_q[q_idx], torch.zeros((B, K, P), device=dev))
        gain_peak = torch.where(valid_bkp, gain_q[q_idx], torch.zeros((B, K, P), device=dev))
        supp_peak = torch.where(valid_bkp, supp_q[q_idx], torch.zeros((B, K, P), device=dev))
        dmz_peak = torch.where(valid_bkp, dmz_cal_q[q_idx], torch.zeros((B, K, P), device=dev))
        f_peak = frag_q[q_idx] * valid_bkp[..., None].float()

        peak_phys = torch.cat(
            [
                e_peak[..., None],
                gain_peak[..., None],
                dmz_peak[..., None],
                supp_peak[..., None],
                f_peak,
            ],
            dim=-1,
        )
        phys_summary_raw = torch.stack([absent_pen, expl_frac, ppm_gain, ll_fwd], dim=-1)
        return atom_states_bk, atom_valid_bk, ll_fwd, e_peak, gain_peak, peak_phys, phys_summary_raw

    def forward(
        self,
        raw: dict[str, torch.Tensor],
        shape,
        spec_bag: dict[str, torch.Tensor],
        meta: dict[str, torch.Tensor],
        *,
        apply_ce_dropout: bool = False,
        n_real_pairs: int = 0,
    ) -> SpecMasterOut:
        """Full end-to-end forward pass for training or single-chunk evaluation."""
        B = spec_bag["mz"].shape[0]
        drop_bag = None
        if apply_ce_dropout and self.training and self.cfg.ce_drop_prob > 0.0:
            drop_bag = torch.rand((B,), device=spec_bag["mz"].device) < self.cfg.ce_drop_prob

        # 1. Candidate-Independent Multi-Scan Spectrum Encoder (O(B), 0.0 ULP slate invariance!)
        spec_out = self.spec_enc(spec_bag, apply_ce_dropout=apply_ce_dropout, drop_bag=drop_bag)
        meta_ext = dict(meta)
        meta_ext["peak_scan_local"] = spec_bag["peak_scan_local"]

        # 2. Native Forward-v6b Head-1 + per-(cand, peak) physics extraction
        atom_states_bk, atom_valid_bk, ll_fwd, e_peak, gain_peak, peak_phys, phys_sum_raw = (
            self._score_head1_and_extract_peak_phys(
                raw, shape, spec_out, meta_ext, drop_bag=drop_bag, n_real_pairs=n_real_pairs
            )
        )

        # 3. Deep 4L Spectrum-to-Atom/Fragment Cross-Attention Tower
        cand_valid = meta["bag_c_valid"].bool()
        z_cp, r_cross = self.cross_tower(
            spec_out.h_peak,
            spec_out.peak_valid,
            spec_out.peak_w,
            atom_states_bk,
            atom_valid_bk,
            cand_valid,
            peak_phys,
        )

        # 4. Peak-Differential Cross-Candidate Slate Transformer
        # Center physics summaries within each valid slate (strictly 0.0 when S=null)
        g_spec = (spec_out.has_peaks[:, None] & cand_valid).float()
        cnt = g_spec.sum(dim=1, keepdim=True).clamp(min=1.0)
        r_cross_c = (r_cross - (r_cross * g_spec).sum(dim=1, keepdim=True) / cnt) * g_spec
        phys_5 = torch.cat([phys_sum_raw, r_cross_c[..., None]], dim=-1)
        phys_5_mean = (phys_5 * g_spec[..., None]).sum(dim=1, keepdim=True) / cnt[..., None]
        phys_5_c = (phys_5 - phys_5_mean) * g_spec[..., None]

        s_slate = self.slate_duel(
            z_cp,
            e_peak,
            gain_peak,
            spec_out.peak_valid,
            spec_out.peak_w,
            cand_valid,
            phys_5_c,
        )

        beta_fwd = F.softplus(self.beta_fwd_raw)
        beta_cross = F.softplus(self.beta_cross_raw)
        s_total = (beta_fwd * ll_fwd + beta_cross * r_cross + s_slate) * g_spec
        # Detach ll_fwd before beta_fwd weighting for reciprocal flip supervision!
        s_flip = (beta_fwd * ll_fwd.detach() + beta_cross * r_cross + s_slate) * g_spec

        return SpecMasterOut(
            s_total=s_total,
            s_flip=s_flip,
            ll_fwd=ll_fwd,
            r_cross=r_cross,
            s_slate=s_slate,
            ce_hat=spec_out.ce_hat,
            ce_latent=spec_out.ce_latent,
            log_pi_latent=spec_out.log_pi_latent,
        )

    def forward_from_precomputed_physics(
        self,
        spec_bag: dict[str, torch.Tensor],
        atom_states_bk: torch.Tensor,
        atom_valid_bk: torch.Tensor,
        cand_valid: torch.Tensor,
        ll_fwd: torch.Tensor,
        e_peak: torch.Tensor,
        gain_peak: torch.Tensor,
        peak_phys: torch.Tensor,
        phys_sum_raw: torch.Tensor,
        *,
        chunk_k: int = 32,
        apply_ce_dropout: bool = False,
    ) -> SpecMasterOut:
        """Chunked-K inference path (T4 FP16 <= 5.5 GiB VRAM for K <= 128!):
        encodes spectrum ONCE, chunks `SpecAtomFragTower` over `chunk_k`, then runs full-K `SlatePeakDuel`.
        """
        spec_out = self.spec_enc(spec_bag, apply_ce_dropout=apply_ce_dropout)
        B, K = cand_valid.shape
        g_spec = (spec_out.has_peaks[:, None] & cand_valid).float()
        ll_fwd = ll_fwd * g_spec

        z_chunks: list[torch.Tensor] = []
        r_chunks: list[torch.Tensor] = []
        for k0 in range(0, K, chunk_k):
            k1 = min(K, k0 + chunk_k)
            zc, rc = self.cross_tower(
                spec_out.h_peak,
                spec_out.peak_valid,
                spec_out.peak_w,
                atom_states_bk[:, k0:k1],
                atom_valid_bk[:, k0:k1],
                cand_valid[:, k0:k1],
                peak_phys[:, k0:k1],
            )
            z_chunks.append(zc)
            r_chunks.append(rc)
        z_cp = torch.cat(z_chunks, dim=1)
        r_cross = torch.cat(r_chunks, dim=1) * g_spec

        cnt = g_spec.sum(dim=1, keepdim=True).clamp(min=1.0)
        r_cross_c = (r_cross - (r_cross * g_spec).sum(dim=1, keepdim=True) / cnt) * g_spec
        phys_5 = torch.cat([phys_sum_raw * g_spec[..., None], r_cross_c[..., None]], dim=-1)
        phys_5_mean = (phys_5 * g_spec[..., None]).sum(dim=1, keepdim=True) / cnt[..., None]
        phys_5_c = (phys_5 - phys_5_mean) * g_spec[..., None]

        s_slate = self.slate_duel(
            z_cp,
            e_peak * g_spec[:, :, None],
            gain_peak * g_spec[:, :, None],
            spec_out.peak_valid,
            spec_out.peak_w,
            cand_valid,
            phys_5_c,
        )
        beta_fwd = F.softplus(self.beta_fwd_raw)
        beta_cross = F.softplus(self.beta_cross_raw)
        s_total = (beta_fwd * ll_fwd + beta_cross * r_cross + s_slate) * g_spec
        s_flip = (beta_fwd * ll_fwd.detach() + beta_cross * r_cross + s_slate) * g_spec
        return SpecMasterOut(
            s_total=s_total,
            s_flip=s_flip,
            ll_fwd=ll_fwd,
            r_cross=r_cross,
            s_slate=s_slate,
            ce_hat=spec_out.ce_hat,
            ce_latent=spec_out.ce_latent,
            log_pi_latent=spec_out.log_pi_latent,
        )


def compute_specmaster_loss(
    out: SpecMasterOut,
    meta: dict[str, torch.Tensor],
    spec_bag: dict[str, torch.Tensor],
    log_temp: torch.Tensor,
    *,
    w_cross_aux: float = 0.25,
    w_recip: float = 0.50,
    w_swap: float = 0.30,
    w_nll_anchor: float = 0.25,
    w_ce_aux: float = 0.10,
    anchor_nll_active: bool = False,
) -> dict[str, torch.Tensor]:
    """100% branchless / zero-sync composite pure-physics loss (ZERO `.any()`, ZERO `nonzero`, ZERO `.item()`!)."""
    dev = out.s_total.device
    B, K = out.s_total.shape
    cand_valid = meta["bag_c_valid"].bool()
    is_perm = meta["bag_is_perm"].bool()
    is_swapped = meta["bag_is_swapped"].bool()
    truth_idx = meta["bag_truth"].long()
    orig_target = meta["bag_orig_target"].long()
    recip_pid = meta["bag_recip_pid"].long()
    recip_partner = meta["bag_recip_partner"].long()

    temp = torch.exp(log_temp).clamp(0.2, 5.0)
    right_mask = (~is_perm) & (truth_idx >= 0) & (truth_idx < K)
    right_f = right_mask.float()
    right_cnt = right_f.sum().clamp(min=1.0)
    tgt_safe = truth_idx.clamp(0, max(0, K - 1))
    b_ar = torch.arange(B, device=dev)

    # 1. Branchless Listwise Cross-Entropy on hard same-formula slates
    def _listwise_ce(scores: torch.Tensor) -> torch.Tensor:
        sc = scores * temp
        sc_m = sc.masked_fill(~cand_valid, -1e4)
        log_probs = F.log_softmax(sc_m, dim=-1)
        nll = -log_probs[b_ar, tgt_safe]
        return (nll * right_f).sum() / right_cnt

    loss_list = _listwise_ce(out.s_total)
    loss_cross = _listwise_ce(out.r_cross)

    # 2. Branchless Bidirectional Reciprocal Isomer Flip Loss (on s_flip with detached ll_fwd!)
    valid_rec = right_mask & (recip_pid >= 0) & (recip_partner >= 0) & (recip_partner < K)
    rec_f = valid_rec.float()
    rec_cnt = rec_f.sum().clamp(min=1.0)
    part_safe = recip_partner.clamp(0, max(0, K - 1))
    margin = out.s_flip[b_ar, tgt_safe] - out.s_flip[b_ar, part_safe]
    loss_recip = (F.softplus(-margin) * rec_f).sum() / rec_cnt

    # 3. Branchless SwapGuard Permuted-Spectrum Null & Margin Regularization
    # Strictly only on genuinely swapped bags (`is_perm & is_swapped`), carrying exact `orig_target`!
    swap_mask = is_perm & is_swapped & (orig_target >= 0) & (orig_target < K)
    swap_f = swap_mask.float()
    swap_cnt = swap_f.sum().clamp(min=1.0)
    ot_safe = orig_target.clamp(0, max(0, K - 1))
    cnt_k = cand_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean_k = torch.where(cand_valid, out.s_total, torch.zeros_like(out.s_total)).sum(dim=-1, keepdim=True) / cnt_k
    var_k = torch.where(cand_valid, (out.s_total - mean_k).pow(2), torch.zeros_like(out.s_total)).sum(dim=-1) / cnt_k.squeeze(-1)
    s_orig = out.s_total[b_ar, ot_safe]
    margin_pen = F.relu(s_orig - mean_k.squeeze(-1)).pow(2)
    loss_swap = ((var_k + 2.0 * margin_pen) * swap_f).sum() / swap_cnt

    # 4. Branchless Anchored True-Spectrum Generative NLL (Stage 2)
    ll_true = out.ll_fwd[b_ar, tgt_safe]
    loss_nll = ((-ll_true) * right_f).sum() / right_cnt if anchor_nll_active else torch.zeros((), device=dev)

    # 5. Branchless LatentCE Huber Aux on known single-CE scans (before CE dropout!)
    loss_ce_aux = torch.zeros((), device=dev, dtype=torch.float32)
    if "s_ce" in spec_bag and "s_valid" in spec_bag:
        s_ce = _clean_ce_tensor(spec_bag["s_ce"].float())
        s_valid = spec_bag["s_valid"].bool()
        valid_c = torch.isfinite(s_ce)
        cnt_c = valid_c.sum(dim=-1)
        known_s = s_valid & (cnt_c == 1)
        known_f = known_s.float()
        known_cnt = known_f.sum().clamp(min=1.0)
        ce_true_s = torch.where(valid_c, s_ce, torch.zeros_like(s_ce)).sum(dim=-1)
        hub = F.huber_loss(out.ce_hat, ce_true_s, reduction="none", delta=10.0) / 25.0
        loss_ce_aux = (hub * known_f).sum() / known_cnt

    total = (
        loss_list
        + w_cross_aux * loss_cross
        + w_recip * loss_recip
        + w_swap * loss_swap
        + (w_nll_anchor * loss_nll if anchor_nll_active else 0.0)
        + w_ce_aux * loss_ce_aux
    )
    return {
        "loss": total,
        "loss_list": loss_list.detach(),
        "loss_cross": loss_cross.detach(),
        "loss_recip": loss_recip.detach(),
        "loss_swap": loss_swap.detach(),
        "loss_nll": loss_nll.detach(),
        "loss_ce_aux": loss_ce_aux.detach(),
        "temp": temp.detach(),
    }
