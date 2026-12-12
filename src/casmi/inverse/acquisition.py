"""Teach the pooled query which measured rivals a partial acquisition can exclude."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective, refit

View = tuple[Tensor, Tensor]


def coverage(full: Tensor, a: Tensor, b: Tensor, live: Tensor) -> tuple[Tensor, Tensor]:
    """Return complementary minus full row NLL and one-sided evidence regret.

    The diagonal fixes a separate log-odds origin per query and view. One
    half can exclude a rival even if the other half supports that rival.
    Only the supervised row term trains the halves. For the regret term,
    both the binary target and current rival sampling weights are frozen.
    """
    union = full - full.diagonal()[:, None]
    best = torch.minimum(a - a.diagonal()[:, None], b - b.diagonal()[:, None])
    support = live[:, None] & live[None, :]
    # Include each row's self-comparison even for padding. Its error is
    # exactly zero, so logsumexp and softmax have finite normalizers.
    support.fill_diagonal_(True)
    target = best.detach()
    above = (union - target).relu()
    # Bernoulli KL in natural parameters, with zero value and derivative
    # wherever the full observation is already at least as discriminative.
    divergence = F.softplus(target + above) - F.softplus(target) - target.sigmoid() * above
    full_row = union.masked_fill(~support, -torch.inf)
    cover_row = best.masked_fill(~support, -torch.inf)
    regret = (full_row.detach().softmax(1) * divergence).sum(1)
    return cover_row.logsumexp(1) - full_row.logsumexp(1), regret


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
    views: tuple[View, View],
    kernel: str = "dense",
    expanded: Callable[..., Tensor] = isomer._expanded,
    extra: Callable[..., Tensor] | None = None,
) -> Tensor:
    """Single full-query catalogue pass, plus two cheap in-batch comparisons."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(dim=1)
    bce = (per_owner * live).sum()
    (ia, wa), (ib, wb) = views
    partial, _ = model.spectrum(torch.cat((ia, ib)), torch.cat((wa, wb)), kernel=kernel)
    candidates = model.candidate(bits)
    scores = (query @ candidates.T).float()
    a, b = (partial @ candidates.T).float().chunk(2)
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    catalogue = expanded(scores, other, composition, live, negative_group, log_weight)
    paired = pair_objective.paired_loss(scores, composition, live)
    correction, regret = coverage(scores, a, b, live)
    loss = 64 * bce + retrieval.sum() + catalogue.sum() + paired.sum()
    loss = loss + 0.25 * correction.sum() + 0.5 * regret.sum()
    if extra is not None:
        loss = loss + extra(logits, bits, composition, live, model.prior)
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), catalogue.sum()))
