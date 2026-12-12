"""Train the catalogue inverse on the weaker decision in each measured pair."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import isomer, refit


def paired_loss(scores: Tensor, composition: Tensor, live: Tensor) -> Tensor:
    """Return the local loss per endpoint using only measured formula mates.

    For two correct-direction margins u and v, the rival logit is
    max(-u, -v). The diagonal contributes exp(0) to each denominator.
    Thus a singleton or inactive row has exactly zero loss and gradient.
    All live diagonal entries must be distinct keys.
    """
    error = scores - scores.diagonal()[:, None]
    # torch.maximum splits the subgradient at a tie across both endpoints.
    worst = torch.maximum(error, error.T)
    same = (composition[:, None] == composition[None, :]) & live[:, None] & live[None, :]
    same.fill_diagonal_(True)
    return worst.masked_fill(~same, -torch.inf).logsumexp(1)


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
    """Keep the catalogue diagnostics unchanged and reuse the measured score matrix."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(dim=1)
    bce = (per_owner * live).sum()
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    expanded = isomer._expanded(scores, other, composition, live, negative_group, log_weight)
    paired = paired_loss(scores, composition, live)
    loss = 64 * bce + retrieval.sum() + expanded.sum() + paired.sum()
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), expanded.sum()))
