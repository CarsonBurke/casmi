"""Predict the spectrum's log-odds increments for variable structural features."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice

from casmi.inverse import isomer, pair_objective, refit

ARMS = ("conditional", "balanced")


def weights(counts: Tensor, sizes: Tensor, prior: Tensor, channels=isomer.CHANNELS) -> Tensor:
    """Match expected squared gradient at zero evidence, regularizing small sets."""
    p = counts.float() / sizes[:, None]
    variance = torch.stack([v.sum(1) for v in (p * (1 - p)).split(channels, dim=1)], dim=1)
    q = prior.sigmoid()
    budget = (q * (1 - q)).sum() / len(channels)
    return (budget / (1 + variance)).sqrt() * (1 - 1 / sizes[:, None])


def reference(logits, y, prior, counts, sizes, valid, *, balanced, channels=isomer.CHANNELS):
    """Dense definition for CPU tests and a physical GPU check before graph capture."""
    n = sizes[:, None].to(logits.dtype)
    k = counts.to(logits.dtype)
    variable = (k > 0) & (k < n)
    shift = k.clamp_min(1).log() - (n - k).clamp_min(1).log()
    ce = F.binary_cross_entropy_with_logits(logits - prior + shift, y, reduction="none") * variable
    if balanced:
        scale = weights(counts, sizes, prior, channels)
        weighted = torch.cat(
            [part * scale[:, i, None] for i, part in enumerate(ce.split(channels, dim=1))], dim=1
        )
        ce = (weighted + F.binary_cross_entropy_with_logits(logits, y, reduction="none")) * 0.5
    return (ce.mean(1) * valid).sum()


@triton.jit
def _terms(z, y):
    e = tl.exp(-tl.abs(z))
    loss = tl.maximum(z, 0.0) - z * y + libdevice.log1p(e)
    gradient = tl.where(z >= 0.0, 1.0, e) / (1.0 + e) - y
    return loss, gradient


@triton.jit
def _evaluate(
    logits,
    answer,
    prior,
    counts,
    sizes,
    groups,
    weight,
    live,
    values,
    grad,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    BALANCED: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    offset = block * TILE + tl.arange(0, TILE)
    i = row * DIM + offset
    group = tl.load(groups + row)
    n = tl.load(sizes + group).to(tl.float32)
    k = tl.load(counts + group * DIM + offset).to(tl.float32)
    z = tl.load(logits + i)
    y = tl.load(answer + i)
    x = z - tl.load(prior + offset)
    valid = (k > 0) & (k < n)
    shifted = x + tl.log(tl.maximum(1.0, k)) - tl.log(tl.maximum(1.0, n - k))
    conditional, delta = _terms(shifted, y)
    conditional = tl.where(valid, conditional, 0.0)
    delta = tl.where(valid, delta, 0.0)
    if BALANCED:
        channel = (block >= 2).to(tl.int32) + (block >= 6).to(tl.int32) + (block >= 8).to(tl.int32)
        w = tl.load(weight + group * 4 + channel)
        base, g = _terms(z, y)
        conditional = 0.5 * (base + w * conditional)
        delta = 0.5 * (g + w * delta)
    scale = tl.load(live + row).to(tl.float32) / DIM
    tl.store(grad + i, delta * scale)
    tl.store(values + row * (DIM // TILE) + block, tl.sum(conditional, axis=0) * scale)


class _Fused(torch.autograd.Function):
    """Store the derivative only, avoiding dense gathered priors and posterior arrays."""

    @staticmethod
    def forward(ctx, logits, y, prior, counts, sizes, groups, weight, live, balanced):
        n, d = logits.shape
        if (
            d != 9216
            or isomer.CHANNELS != (2048, 4096, 2048, 1024)
            or y.shape != logits.shape
            or groups.shape != live.shape
            or len(live) != n
            or weight.shape != (len(sizes), 4)
            or counts.shape != (len(sizes), d)
            or prior.shape != (d,)
            or not all(
                t.is_contiguous() and t.device == logits.device
                for t in (logits, y, prior, counts, sizes, groups, weight, live)
            )
            or any(t.dtype != torch.float32 for t in (logits, y, prior, weight))
        ):
            raise ValueError("unsupported motif kernel inputs")
        grad = torch.empty_like(logits)
        partial = logits.new_empty((n, 9))
        _evaluate[(n, 9)](
            logits,
            y,
            prior,
            counts,
            sizes,
            groups,
            weight,
            live,
            partial,
            grad,
            DIM=d,
            TILE=1024,
            BALANCED=balanced,
        )
        ctx.save_for_backward(grad)
        return partial.sum()

    @staticmethod
    def backward(ctx, top):
        (grad,) = ctx.saved_tensors
        return (top * grad,) + (None,) * 8


@dataclass
class Support:
    counts: Tensor
    sizes: Tensor
    groups: Tensor
    weight: Tensor

    @classmethod
    def create(cls, counts, sizes, groups, prior):
        weight = torch.cat(
            [weights(c, n, prior) for c, n in zip(counts.split(1024), sizes.split(1024), strict=True)]
        )
        return cls(counts, sizes, groups, weight)

    def loss(self, logits, y, prior, ids, live, arm):
        if arm not in ARMS:
            raise ValueError("unregistered motif supervision")
        return _Fused.apply(
            logits, y, prior, self.counts, self.sizes, self.groups[ids], self.weight, live, arm == "balanced"
        )


def objective(
    model,
    indices,
    observation,
    bits,
    composition,
    live,
    negative,
    negative_group,
    log_weight,
    *,
    support,
    ids,
    arm,
    kernel,
):
    """Preserve exactly the three retrieval objectives and their original coefficients."""
    query, logits = model.spectrum(indices, observation, kernel=kernel)
    bce = support.loss(logits, bits, model.prior, ids, live, arm)
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    expanded = isomer._expanded(scores, other, composition, live, negative_group, log_weight)
    paired = pair_objective.paired_loss(scores, composition, live)
    loss = 64 * bce + retrieval.sum() + expanded.sum() + paired.sum()
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), expanded.sum()))
