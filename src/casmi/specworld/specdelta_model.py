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

from casmi.specworld.specdelta import N_PAIR_FEATURES

# Indices strictly independent of `mu_cons` (index 3) and ALL `mu_cons`-derived centered/contradiction
# coordinates (indices 11..15, 18..19, 24..25): pure shift/conserved/novel/vanish ion & raw alignment only!
SHIFT_ONLY_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 16, 17, 20, 21, 22, 23)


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

            # Decorrelate permuted bag scores from real bag scores (drives med_rho -> 0)
            mu_r = (sr * vf).sum(dim=-1, keepdim=True) / cnt
            diff_r = (sr - mu_r) * vf
            num = (diff_r * diff_p).sum(dim=-1)
            den = torch.sqrt((diff_r * diff_r).sum(dim=-1) * (diff_p * diff_p).sum(dim=-1) + 1e-6)
            corr = num / den
            l_corr = (corr ** 2).mean()

            total = total + mult * (w_perm_z * l_pz + w_perm_var * l_pv + w_corr * l_corr)
            if tag == "full":
                metrics["perm_z"] = float(z_true_p.detach().mean().item())
                metrics["perm_corr"] = float(corr.detach().mean().item())

    return total, metrics
