"""Require standalone spectral evidence for each measured structural change."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective, refit


@torch.no_grad()
def _weights(bits: Tensor, composition: Tensor, live: Tensor) -> Tensor:
    """Marginalize all reciprocal pairs without making a pair × feature tensor.

    Each variable bit gets equal weight within a formula. Its positive and
    negative endpoints receive half each, split among measured examples on
    that side. A formula with at least one variable bit carries one unit of
    total weight per live spectrum. A singleton has zero weight.
    """
    members = (composition[:, None] == composition[None, :]) & live[:, None] & live[None, :]
    # Counts in the 1,024-owner batch are exact in FP16. BF16 can collapse
    # 256 and 257 and silently erase a rare contrast. Keep weighting in FP32.
    count_dtype = torch.float16 if bits.is_cuda and len(bits) <= 2048 else torch.float32
    dtype = torch.float64 if bits.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=bits.device.type, enabled=False):
        positive = (members.to(count_dtype) @ bits.to(count_dtype)).to(dtype)
    size = members.sum(1, keepdim=True, dtype=dtype)
    support = torch.where(bits.bool(), positive, size - positive)
    fixed = support == size
    varied = (~fixed).sum(1, keepdim=True, dtype=dtype)
    # All denominators below are positive on contributing entries. Remove
    # empty groups before the division so no zero or infinite weight leaks.
    mass = (0.5 * size) / varied.masked_fill(varied == 0, 1)
    return support.masked_fill_(fixed, 1).reciprocal_().masked_fill_(fixed, 0).mul_(mass)


def penalty(logits: Tensor, bits: Tensor, composition: Tensor, live: Tensor, prior: Tensor) -> Tensor:
    """Balanced evidence for every bit which separates measured formula mates.

    For a reciprocal pair differing in a bit, orient a and b as the positive
    and negative evidence logits. Their loss is (softplus(-a)+softplus(b))/2.
    Holding a-b fixed, its unique minimum has a+b=0. Subtract the training
    log odds to supervise the coordinates used by the actual retrieval score.
    """
    weights = _weights(bits, composition, live)
    evidence = logits.to(weights.dtype) - prior.to(weights.dtype)
    return F.binary_cross_entropy_with_logits(
        evidence, bits.to(weights.dtype), weight=weights, reduction="sum"
    )


def objective(
    model: isomer.Isomer,
    indices: Tensor,
    weights: Tensor,
    bits: Tensor,
    composition: Tensor,
    live: Tensor,
    negative: Tensor,
    negative_group: Tensor,
    log_weight: Tensor,
    *,
    kernel: str = "dense",
) -> Tensor:
    """Keep the paired control and its four diagnostics, adding one scalar."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(dim=1)
    bce = (per_owner * live).sum()
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    expanded = isomer._expanded(scores, other, composition, live, negative_group, log_weight)
    paired = pair_objective.paired_loss(scores, composition, live)
    extra = penalty(logits, bits, composition, live, model.prior)
    loss = 64 * bce + retrieval.sum() + expanded.sum() + paired.sum() + extra
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), expanded.sum()))
