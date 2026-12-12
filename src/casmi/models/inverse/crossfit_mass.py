"""Condition a sampled catalogue normalizer on distinct, independent rival identities."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective, refit

ARMS = ("uniform", "leaders", "uncertainty", "stratified")


class _PrivateScore(torch.autograd.Function):
    """Score owner-specific rivals without instantiating all cross-owner products."""

    @staticmethod
    def forward(ctx, query, fixed, learned):
        code = torch.cat((fixed, learned), dim=1).view(len(query), -1, query.shape[1])
        ctx.save_for_backward(query, code)
        ctx.start = fixed.shape[1]
        return torch.bmm(code, query.unsqueeze(2)).squeeze(2)

    @staticmethod
    def backward(ctx, gradient):
        query, code = ctx.saved_tensors
        grad_query = torch.bmm(gradient.unsqueeze(1), code).squeeze(1)
        # The fixed coordinates are unlearned normalized catalogue bits.
        tail = query[:, ctx.start :]
        grad_learned = (gradient.unsqueeze(2) * tail.unsqueeze(1)).reshape(-1, tail.shape[1])
        return grad_query, None, grad_learned


def scores(model, query, negative, shared, local):
    """Encode all rows once. Gather only the in-formula scores for the log partition."""
    fixed, learned = model._structure_parts(negative)
    device = query.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else query.dtype
    q, fixed, learned = query.to(dtype), fixed.to(dtype), learned.to(dtype)
    ordinary = isomer._FrozenBitsScore.apply(q, fixed[:shared], learned[:shared])
    own = None
    if len(negative) > shared:
        own = _PrivateScore.apply(q, fixed[shared:], learned[shared:]).float()
    return ordinary.gather(1, local).float(), own


def residual_mask(selected: Tensor, live: Tensor, prefix: Tensor, active: Tensor) -> Tensor:
    """Discard overlap with the entire represented prefix, including unsampled stratum members."""
    overlap = (selected.unsqueeze(-1) == prefix.unsqueeze(1)).any(dim=-1)
    return live & ~(overlap & active[:, None])


def expanded(
    measured: Tensor,
    composition: Tensor,
    live: Tensor,
    random: Tensor,
    mask: Tensor,
    residual: Tensor,
    private: Tensor | None,
    *,
    uncertainty: bool,
) -> Tensor:
    """Full measured denominator plus exact or stratified rivals and a conditional uniform tail.

    Conditional on k residual draws the Horvitz-Thompson multiplier is M/k.
    For M=k=0 the sum is empty. When k=M no uncertainty adjustment applies.
    """
    member = (composition[:, None] == composition[None, :]) & live[None, :]
    member.fill_diagonal_(True)
    within = measured.masked_fill(~member, -torch.inf)
    k = mask.sum(dim=1).to(random.dtype)
    total = residual.to(random.dtype).clamp_min(1)
    scale = (total / k.clamp_min(1)).log()
    sampled = (random + scale[:, None]).masked_fill(~mask, -torch.inf)
    terms = (within, sampled) if private is None else (within, sampled, private)
    z = torch.logsumexp(torch.cat(terms, dim=1), dim=1)
    if uncertainty:
        # Normalized tail contributions avoid overflow in squared mass moments.
        # V/Z² = (1-k/M) (k sum(p²) - sum(p)²)/(k-1).
        p = torch.exp(sampled - z[:, None])
        centered = (k * p.square().sum(1) - p.sum(1).square()).clamp_min(0)
        relative = (1 - k / total) * centered / (k - 1).clamp_min(1)
        z = z + 0.5 * torch.log1p(relative)
    return (z - measured.diagonal()) * live


def objective(
    model,
    indices,
    weights,
    bits,
    composition,
    live,
    negative,
    *,
    shared,
    local,
    mask,
    residual,
    private_adjustment,
    uncertainty,
    kernel,
):
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    bce = (F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1) * live).sum()
    measured = (query @ model.candidate(bits).T).float()
    random, private = scores(model, query, negative, shared, local)
    if private is not None:
        private = private + private_adjustment
    catalogue = expanded(
        measured,
        composition,
        live,
        random,
        mask,
        residual,
        private,
        uncertainty=uncertainty,
    )
    retrieval, conditional = refit.ranking_loss(measured, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    paired = pair_objective.paired_loss(measured, composition, live)
    loss = 64 * bce + retrieval.sum() + catalogue.sum() + paired.sum()
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), catalogue.sum()))
