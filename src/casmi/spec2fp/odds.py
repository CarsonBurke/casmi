"""A weighted Bernoulli log-likelihood ratio over formula-matched bit laws."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def bit_loss(prior: torch.Tensor, residual: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Proper bitwise losses for independent formula-only and spectral predictions."""
    target = target.float()
    prior, residual = prior.float(), residual.float()
    return (
        F.binary_cross_entropy_with_logits(prior, target),
        F.binary_cross_entropy_with_logits(prior.detach() + residual, target),
    )


def linear_terms(prior: torch.Tensor, residual: torch.Tensor,
                 bit_weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight for each present bit and the offset from scoring an all-zero fingerprint.

    The offset is constant among candidates under one formula hypothesis. It
    must be carried when comparing candidates under different hypotheses.
    """
    prior, residual = prior.float(), residual.float()
    intercept = F.softplus(prior) - F.softplus(prior + residual)
    if bit_weights is not None:
        residual = residual * bit_weights
        intercept = intercept * bit_weights
    return residual, intercept.sum(-1)


def log_ratio(bits: torch.Tensor, slope: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Score an entire (..., candidates, bits) roster against (..., bits) slopes."""
    return (bits.to(slope.dtype) @ slope.unsqueeze(-1)).squeeze(-1) + offset.unsqueeze(-1)
