from __future__ import annotations

import torch
from torch.nn import functional as F


def bit_loss(prior: torch.Tensor, residual: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    target = target.float()
    prior, residual = prior.float(), residual.float()
    return (
        F.binary_cross_entropy_with_logits(prior, target),
        F.binary_cross_entropy_with_logits(prior.detach() + residual, target),
    )


def linear_terms(prior: torch.Tensor, residual: torch.Tensor,
                 bit_weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    prior, residual = prior.float(), residual.float()
    intercept = F.softplus(prior) - F.softplus(prior + residual)
    if bit_weights is not None:
        residual = residual * bit_weights
        intercept = intercept * bit_weights
    return residual, intercept.sum(-1)


def log_ratio(bits: torch.Tensor, slope: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    return (bits.to(slope.dtype) @ slope.unsqueeze(-1)).squeeze(-1) + offset.unsqueeze(-1)


def list_logits(bits: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
    difference = (bits.float() - bits[:, :1].float()) * valid[..., None]
    active = (difference != 0).any(1)
    scale = (1 + (active * weights.square()).sum(-1)).rsqrt()
    projection = torch.bmm(difference, (residual * weights).unsqueeze(-1)).squeeze(-1)
    return projection * scale[:, None]


def null_moments(prior: torch.Tensor, slope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = prior.float().sigmoid()
    mean = (q * slope).sum(-1)
    variance = (q * (1 - q) * slope.square()).sum(-1)
    return mean, (1 + variance).rsqrt()
