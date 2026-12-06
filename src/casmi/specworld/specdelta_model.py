"""SpecDeltaNet v1 — Compact, T4-Friendly Cross-Analog Neural Scorer.

Takes `(B, K, M, 26)` fragment-aligned delta-spectrum physics tensors and `(B, K, M)`
validity masks (strictly zeroing `metric_key(A) == metric_key(C)`), and outputs:
  - `sdelta_score` (`(B, K)`): full cross-analog compatibility score (trained with
    explicit SwapGuard permutation-neutrality & decorrelation losses).
  - `sdelta_shift_align` (`(B, K)`): strictly `mu_cons`-free pure peak-shift /
    conserved / vanished fragment-atom localization score (index 3 `mu_cons` is
    hard-zeroed at the input of this branch!).

Zero candidate-only metadata, zero `pc_sids`, zero `in_library`, <= 0.2 GiB FP16 VRAM
on T4, < 1 min / 2,000q serving budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.specworld.specdelta import N_PAIR_FEATURES, N_PAIR_FEATURES_V2

# Indices strictly independent of `mu_cons` (index 3) and ALL `mu_cons`-derived centered/contradiction
# coordinates (indices 11..15, 18..19, 24..25): pure shift/conserved/novel/vanish ion & raw alignment only!
SHIFT_ONLY_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 16, 17, 20, 21, 22, 23)
SHIFT_ONLY_INDICES_V2: tuple[int, ...] = SHIFT_ONLY_INDICES + (26, 27, 28, 29, 36, 40)


@dataclass
class SpecDeltaConfig:
    n_features: int = N_PAIR_FEATURES
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_shift: int = 64
    dropout: float = 0.10
    temp: float = 1.0


def _compress_features(x: torch.Tensor) -> torch.Tensor:
    """Smooth bounded compression of raw 26-dim physics features (counts & ratios)."""
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    # Signed log1p keeps exact sign and zero at 0 while compressing tail outliers
    return torch.sign(x) * torch.log1p(torch.abs(x))


class CrossAnalogBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # h: (N, M, D), valid_mask: (N, M) bool (True = valid)
        # Guard against all-masked rows (prevent NaN in softmax)
        any_valid = valid_mask.any(dim=-1, keepdim=True)
        safe_valid = torch.where(any_valid, valid_mask, torch.ones_like(valid_mask))
        key_pad = ~safe_valid
        q = self.ln1(h)
        attn_out, _ = self.attn(q, q, q, key_padding_mask=key_pad, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.ln2(h))
        return h * valid_mask.unsqueeze(-1).to(h.dtype)


class SpecDeltaNetV1(nn.Module):
    def __init__(self, cfg: SpecDeltaConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpecDeltaConfig()
        d = self.cfg.d_model
        ds = self.cfg.d_shift
        drop = self.cfg.dropout

        # Full cross-analog branch (all 26 physics features)
        self.in_norm = nn.LayerNorm(self.cfg.n_features)
        self.in_proj = nn.Sequential(
            nn.Linear(self.cfg.n_features, d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
        )
        self.blocks = nn.ModuleList(
            [CrossAnalogBlock(d, self.cfg.n_heads, drop) for _ in range(self.cfg.n_layers)]
        )
        self.pool_gate = nn.Linear(d, 1)
        self.out_norm = nn.LayerNorm(d)
        self.full_head = nn.Sequential(
            nn.Linear(d + 1, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Strictly `mu_cons`-free pure peak-shift / conserved / vanish localization branch
        n_shift = len(SHIFT_ONLY_INDICES)
        self.register_buffer("shift_idx", torch.tensor(SHIFT_ONLY_INDICES, dtype=torch.long), persistent=False)
        self.shift_norm = nn.LayerNorm(n_shift)
        self.shift_proj = nn.Sequential(
            nn.Linear(n_shift, ds),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(ds, ds),
        )
        self.shift_block = CrossAnalogBlock(ds, max(2, self.cfg.n_heads // 2), drop)
        self.shift_gate = nn.Linear(ds, 1)
        self.shift_head = nn.Sequential(
            nn.LayerNorm(ds),
            nn.Linear(ds, ds // 2),
            nn.GELU(),
            nn.Linear(ds // 2, 1),
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: `(..., M, 26)` raw physics features
            valid_mask: `(..., M)` bool (`True` = valid non-exact analog)

        Returns:
            `(sdelta_score, sdelta_shift_align)` each of shape `(...)`.
        """
        lead_shape = x.shape[:-2]
        m = x.shape[-2]
        n = int(torch.tensor(lead_shape).prod().item()) if lead_shape else 1
        x_flat = _compress_features(x.reshape(n, m, self.cfg.n_features))
        v_flat = valid_mask.reshape(n, m).bool()
        has_any = v_flat.any(dim=-1).to(x_flat.dtype)  # (N,)

        # 1. Pure shift-alignment branch (strictly zero `mu_cons`)
        xs = x_flat.index_select(-1, self.shift_idx)
        hs = self.shift_proj(self.shift_norm(xs)) * v_flat.unsqueeze(-1).to(x_flat.dtype)
        hs = self.shift_block(hs, v_flat)
        gs = self.shift_gate(hs).squeeze(-1).masked_fill(~v_flat, -1e4)
        ws = torch.softmax(gs, dim=-1) * v_flat.to(x_flat.dtype)
        ws = ws / (ws.sum(dim=-1, keepdim=True) + 1e-6)
        ps = (hs * ws.unsqueeze(-1)).sum(dim=-2)
        s_shift = self.shift_head(ps).squeeze(-1) * has_any

        # 2. Full cross-analog branch
        hf = self.in_proj(self.in_norm(x_flat)) * v_flat.unsqueeze(-1).to(x_flat.dtype)
        for blk in self.blocks:
            hf = blk(hf, v_flat)
        gf = self.pool_gate(hf).squeeze(-1).masked_fill(~v_flat, -1e4)
        wf = torch.softmax(gf, dim=-1) * v_flat.to(x_flat.dtype)
        wf = wf / (wf.sum(dim=-1, keepdim=True) + 1e-6)
        pf = self.out_norm((hf * wf.unsqueeze(-1)).sum(dim=-2))
        s_full = self.full_head(torch.cat([pf, s_shift.unsqueeze(-1)], dim=-1)).squeeze(-1) * has_any

        return s_full.reshape(lead_shape), s_shift.reshape(lead_shape)


def specdelta_loss(
    s_real_full: torch.Tensor,
    s_real_shift: torch.Tensor,
    cand_valid: torch.Tensor,
    s_perm_full: torch.Tensor | None = None,
    s_perm_shift: torch.Tensor | None = None,
    *,
    temp: float = 1.0,
    w_shift: float = 0.40,
    w_perm_z: float = 1.50,
    w_perm_var: float = 0.10,
    w_corr: float = 0.50,
    w_perm_floor: float = 0.0,
    perm_std_floor: float = 0.10,
    w_perm_unif: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Listwise CE on real bags (index 0 = truth) + explicit SwapGuard anti-shortcut loss."""
    # Real listwise cross-entropy (truth is always candidate index 0)
    mask_neg = ~cand_valid
    logits_f = (s_real_full / temp).masked_fill(mask_neg, -1e4)
    logits_s = (s_real_shift / temp).masked_fill(mask_neg, -1e4)
    targets = torch.zeros(logits_f.shape[0], dtype=torch.long, device=logits_f.device)
    loss_ce_f = F.cross_entropy(logits_f, targets)
    loss_ce_s = F.cross_entropy(logits_s, targets)
    total = loss_ce_f + w_shift * loss_ce_s

    metrics = {
        "ce_full": float(loss_ce_f.detach().item()),
        "ce_shift": float(loss_ce_s.detach().item()),
    }

    if s_perm_full is not None and s_perm_shift is not None:
        vf = cand_valid.to(s_perm_full.dtype)
        cnt = vf.sum(dim=-1, keepdim=True).clamp(min=1.0)
        for tag, sr, sp, mult in (
            ("full", s_real_full, s_perm_full, 1.0),
            ("shift", s_real_shift, s_perm_shift, 1.0),
        ):
            mu_p = (sp * vf).sum(dim=-1, keepdim=True) / cnt
            diff_p = (sp - mu_p) * vf
            std_p = torch.sqrt((diff_p * diff_p).sum(dim=-1, keepdim=True) / cnt + 1e-4)
            z_true_p = (sp[:, 0] - mu_p[:, 0]) / std_p[:, 0]
            l_pz = (z_true_p.mean()) ** 2 + 0.10 * (z_true_p ** 2).mean()
            l_pv = ((sp * vf) ** 2).sum() / vf.sum().clamp(min=1.0)
            l_floor = F.relu(perm_std_floor - std_p.squeeze(-1)).mean() if w_perm_floor > 0.0 else 0.0
            if w_perm_unif > 0.0:
                logits_p = (sp / temp).masked_fill(mask_neg, -1e4)
                log_probs_p = F.log_softmax(logits_p, dim=-1)
                unif_t = vf / cnt
                # KL(Uniform || softmax(sp/temp)) = -sum(unif * log_p) - log(K_valid) >= 0
                l_unif = (-(unif_t * log_probs_p).sum(dim=-1) - torch.log(cnt.squeeze(-1))).mean()
            else:
                l_unif = 0.0

            # Decorrelate permuted bag scores from real bag scores (drives med_rho -> 0)
            mu_r = (sr * vf).sum(dim=-1, keepdim=True) / cnt
            diff_r = (sr - mu_r) * vf
            num = (diff_r * diff_p).sum(dim=-1)
            den = torch.sqrt((diff_r * diff_r).sum(dim=-1) * (diff_p * diff_p).sum(dim=-1) + 1e-6)
            corr = num / den
            l_corr = (corr ** 2).mean()

            total = total + mult * (
                w_perm_z * l_pz
                + w_perm_var * l_pv
                + w_corr * l_corr
                + w_perm_floor * l_floor
                + w_perm_unif * l_unif
            )
            if tag == "full":
                metrics["perm_z"] = float(z_true_p.detach().mean().item())
                metrics["perm_corr"] = float(corr.detach().mean().item())

    return total, metrics


# ---------------------------------------------------------------------------
# SpecDeltaNetV2 — 4L Cross-Analog + 2L Sibling-Contrast Transformer (~2.5M params)
# ---------------------------------------------------------------------------


@dataclass
class SpecDeltaV2Config:
    n_features: int = N_PAIR_FEATURES_V2
    d_model: int = 256
    n_heads: int = 8
    n_analog_layers: int = 4
    n_sibling_layers: int = 2
    ffn_dim: int = 256
    d_shift: int = 64
    n_shift_heads: int = 4
    n_shift_analog_layers: int = 2
    n_shift_sibling_layers: int = 1
    dropout: float = 0.10
    temp: float = 1.0


class MaskedSelfAttnBlock(nn.Module):
    """Pre-LN SDPA Transformer block (used for both Cross-Analog and Sibling-Contrast layers)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = float(dropout)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # h: (N, L, D), valid_mask: (N, L) bool (True = valid)
        n, seq_len, d = h.shape
        any_valid = valid_mask.any(dim=-1, keepdim=True)
        safe_valid = torch.where(any_valid, valid_mask, torch.ones_like(valid_mask))
        # (N, 1, 1, L) bool mask: True = attend
        attn_mask = safe_valid.unsqueeze(1).unsqueeze(2)

        qkv = self.qkv(self.ln1(h)).reshape(n, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (N, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dp = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).reshape(n, seq_len, d)
        h = h + self.drop(self.proj(out))
        h = h + self.ffn(self.ln2(h))
        return h * valid_mask.unsqueeze(-1).to(h.dtype)


def _per_analog_relative_contrast(
    x_comp: torch.Tensor,
    valid_mask: torch.Tensor,
    cand_valid: torch.Tensor,
) -> torch.Tensor:
    """Center each candidate's feature vector against competing same-formula siblings sharing analog `m`.

    100% permutation-equivariant over candidates `K`. Zeroes out slots with `< 2` valid siblings
    or invalid `(k, m)` entries.
    """
    vm = valid_mask & cand_valid.unsqueeze(-1)  # (B, K, M)
    vm_f = vm.unsqueeze(-1).to(x_comp.dtype)  # (B, K, M, 1)
    cnt_m = vm_f.sum(dim=1, keepdim=True)  # (B, 1, M, 1)
    mean_m = (x_comp * vm_f).sum(dim=1, keepdim=True) / cnt_m.clamp(min=1.0)
    has_pair = (cnt_m >= 2.0).to(x_comp.dtype)
    return (x_comp - mean_m) * vm_f * has_pair


class SpecDeltaNetV2(nn.Module):
    """Cross-Analog (4L) + Sibling-Contrast (2L) Transformer over `(B, K, M, 44)` physics tensors."""

    def __init__(self, cfg: SpecDeltaV2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpecDeltaV2Config()
        d = self.cfg.d_model
        ds = self.cfg.d_shift
        drop = self.cfg.dropout

        # Full branch: [x_comp, x_rel] -> 2 * F
        in_full = self.cfg.n_features * 2
        self.in_norm = nn.LayerNorm(in_full)
        self.in_proj = nn.Sequential(
            nn.Linear(in_full, d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
        )
        self.analog_blocks = nn.ModuleList(
            [
                MaskedSelfAttnBlock(d, self.cfg.n_heads, self.cfg.ffn_dim, drop)
                for _ in range(self.cfg.n_analog_layers)
            ]
        )
        self.pool_gate = nn.Linear(d, 1)
        self.cand_norm = nn.LayerNorm(d)
        self.sibling_blocks = nn.ModuleList(
            [
                MaskedSelfAttnBlock(d, self.cfg.n_heads, self.cfg.ffn_dim, drop)
                for _ in range(self.cfg.n_sibling_layers)
            ]
        )
        self.sib_norm = nn.LayerNorm(d)
        self.full_head = nn.Sequential(
            nn.Linear(d * 2 + 1, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Strictly `mu_cons`-free auxiliary shift-alignment branch
        n_shift = len(SHIFT_ONLY_INDICES_V2)
        self.register_buffer("shift_idx", torch.tensor(SHIFT_ONLY_INDICES_V2, dtype=torch.long), persistent=False)
        in_shift = n_shift * 2
        self.shift_norm = nn.LayerNorm(in_shift)
        self.shift_proj = nn.Sequential(
            nn.Linear(in_shift, ds),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(ds, ds),
        )
        self.shift_analog_blocks = nn.ModuleList(
            [
                MaskedSelfAttnBlock(ds, self.cfg.n_shift_heads, ds * 2, drop)
                for _ in range(self.cfg.n_shift_analog_layers)
            ]
        )
        self.shift_gate = nn.Linear(ds, 1)
        self.shift_cand_norm = nn.LayerNorm(ds)
        self.shift_sibling_blocks = nn.ModuleList(
            [
                MaskedSelfAttnBlock(ds, self.cfg.n_shift_heads, ds * 2, drop)
                for _ in range(self.cfg.n_shift_sibling_layers)
            ]
        )
        self.shift_head = nn.Sequential(
            nn.LayerNorm(ds * 2),
            nn.Linear(ds * 2, ds // 2),
            nn.GELU(),
            nn.Linear(ds // 2, 1),
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        cand_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass over `(B, K, M, F)` same-formula isomer slates.

        Args:
            x: `(B, K, M, 44)` (or `(K, M, 44)`) raw physics features.
            valid_mask: `(B, K, M)` bool (`True` = valid non-exact analog).
            cand_valid: optional `(B, K)` bool (`True` = active candidate slot).

        Returns:
            `(sdelta_score, sdelta_shift_align)` each of shape `(B, K)` (or `(K,)`).
        """
        squeeze_b = x.ndim == 3
        if squeeze_b:
            x = x.unsqueeze(0)
            valid_mask = valid_mask.unsqueeze(0)
            if cand_valid is not None:
                cand_valid = cand_valid.unsqueeze(0)

        b, k, m, f = x.shape
        v_mask = valid_mask.bool()
        c_mask = v_mask.any(dim=-1) if cand_valid is None else cand_valid.bool()
        v_eff = v_mask & c_mask.unsqueeze(-1)  # (B, K, M)
        active_cand = c_mask & v_eff.any(dim=-1)  # (B, K)
        active_f = active_cand.to(x.dtype)

        x_comp = _compress_features(x)  # (B, K, M, F)
        x_rel = _per_analog_relative_contrast(x_comp, v_eff, c_mask)  # (B, K, M, F)

        bk = b * k
        v_flat = v_eff.reshape(bk, m)
        v_flat_f = v_flat.unsqueeze(-1).to(x_comp.dtype)

        # 1. Pure shift-alignment branch (strictly 0.0 ULP invariant to `mu_cons`)
        xs_abs = x_comp.index_select(-1, self.shift_idx)
        xs_rel = x_rel.index_select(-1, self.shift_idx)
        xs_in = torch.cat([xs_abs, xs_rel], dim=-1).reshape(bk, m, -1)
        hs = self.shift_proj(self.shift_norm(xs_in)) * v_flat_f
        for blk in self.shift_analog_blocks:
            hs = blk(hs, v_flat)
        gs = self.shift_gate(hs).squeeze(-1).masked_fill(~v_flat, -1e4)
        ws = torch.softmax(gs, dim=-1) * v_flat.to(hs.dtype)
        ws = ws / (ws.sum(dim=-1, keepdim=True) + 1e-6)
        hs_cand = self.shift_cand_norm((hs * ws.unsqueeze(-1)).sum(dim=-2)).reshape(b, k, -1)
        hs_cand = hs_cand * active_f.unsqueeze(-1)

        hs_sib = hs_cand
        for blk in self.shift_sibling_blocks:
            hs_sib = blk(hs_sib, active_cand)
        s_shift = self.shift_head(torch.cat([hs_sib, hs_cand], dim=-1)).squeeze(-1) * active_f

        # 2. Full Cross-Analog (4L) + Sibling-Contrast (2L) branch
        xf_in = torch.cat([x_comp, x_rel], dim=-1).reshape(bk, m, f * 2)
        hf = self.in_proj(self.in_norm(xf_in)) * v_flat_f
        for blk in self.analog_blocks:
            hf = blk(hf, v_flat)
        gf = self.pool_gate(hf).squeeze(-1).masked_fill(~v_flat, -1e4)
        wf = torch.softmax(gf, dim=-1) * v_flat.to(hf.dtype)
        wf = wf / (wf.sum(dim=-1, keepdim=True) + 1e-6)
        hf_cand = self.cand_norm((hf * wf.unsqueeze(-1)).sum(dim=-2)).reshape(b, k, -1)
        hf_cand = hf_cand * active_f.unsqueeze(-1)

        hf_sib = hf_cand
        for blk in self.sibling_blocks:
            hf_sib = blk(hf_sib, active_cand)
        hf_sib = self.sib_norm(hf_sib) * active_f.unsqueeze(-1)
        s_full = self.full_head(torch.cat([hf_sib, hf_cand, s_shift.unsqueeze(-1)], dim=-1)).squeeze(-1) * active_f

        if squeeze_b:
            return s_full.squeeze(0), s_shift.squeeze(0)
        return s_full, s_shift
