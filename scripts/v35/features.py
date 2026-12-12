"""Fixed physical scales for the 16 observed and four global FoldA channels."""

from __future__ import annotations

import torch
from torch import Tensor

X_CHANNELS = (
    "matched",
    "posterior",
    "llr_over_6",
    "peak_ll_over_10",
    "sqrt_p",
    "log_p_over_10",
    "support",
    "sqrt_weight",
    "ll_norm",
    "residual_over_3",
    "water",
    "nl64",
    "cut_depth",
    "edge_entropy_over_2",
    "absolute_residual_over_3",
    "relative_intensity_error",
)
G_CHANNELS = ("ll_fwd", "ll_obs_over_10", "unmatched_mass", "smooth_log_m_over_5")


@torch.no_grad()
def normalize(
    obs: Tensor, global_scores: Tensor, valid: Tensor, peaks: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Prepare a padded batch once, with True for real slots and real peaks.

    Returns float32 x[B,K,P,16], g[B,K,4] and w[B,P]. The reference score
    g[...,0] stays in nats. Positive residuals mean more observed intensity
    than predicted. Zero-peak scans keep their four global observations.
    """
    if (
        obs.ndim != 4
        or obs.shape[-1] != 16
        or global_scores.shape != (*obs.shape[:2], 4)
        or valid.shape != obs.shape[:2]
        or peaks.shape != obs.shape[:3]
        or valid.dtype != torch.bool
        or peaks.dtype != torch.bool
    ):
        raise ValueError("Expected aligned FoldA observations, global scores and boolean validity masks")
    live = peaks & valid.unsqueeze(-1)

    # Work on private, contiguous storage. Views into the source tape can overlap.
    x = obs.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    g = global_scores.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    x.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    g.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0).masked_fill_(~valid.unsqueeze(-1), 0.0)

    # The same measured ion has near-identical, independently rounded copies
    # across graphs. Accumulate those fp32 copies in fp64 before rounding once.
    wt = x[..., 7].clamp_(0, 1).masked_fill_(~live, 0.0)
    w = (wt.sum(1, dtype=torch.float64) / live.sum(1).clamp_min_(1)).float()
    observed = w.unsqueeze(1)
    wt.copy_(observed.sqrt())

    x[..., :2].clamp_(0, 1)
    x[..., 2].div_(6).clamp_(-4, 4)
    x[..., 3].div_(10).clamp_(-4, 4)
    pred = x[..., 4].clamp_(0, 1)
    support = (x[..., 0] > 0) & (x[..., 6] == 0) & (pred > 0) & (observed > 0)
    x[..., 6].copy_(support)
    x[..., 5].div_(10).clamp_(-4, 0)
    x[..., 8].clamp_(0, 4)
    residual = x[..., 9].masked_fill_(~support, 0.0).clamp_(-10, 10).div_(3)
    x[..., 10:13].clamp_(0, 1)
    x[..., 13].div_(2).clamp_(0, 4)

    # Replace repeated globals with unsigned log error and a bounded, signed
    # comparison in the original probability scale. Missing p has no residual.
    x[..., 14].copy_(residual.abs())
    error = (observed - pred) / (observed + pred + 1e-8)
    x[..., 15].copy_(error.masked_fill_(~support, 0.0))
    pred.sqrt_()
    x.masked_fill_(~live.unsqueeze(-1), 0.0)

    g[..., 1].div_(10).clamp_(-4, 4)
    g[..., 2].clamp_(0, 1)
    g[..., 3].div_(5).clamp_(-4, 0)
    return x, g, w
