"""Catalogue scores with a finite-population conditional gradient.

The forward statistic is ordinary sampled cross entropy. Its custom
backward estimates the exhaustive gradient using each rival's inclusion.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective, refit

# The signed uniform schedule admits a complete census or 32 distinct
# draws per formula. Check overflow before gathering into this static shape.
DRAWS = 32


def _terms(other, composition, negative_group, log_weight):
    """Gather each formula's small sample before normalizing or saving gradients."""
    if not len(negative_group):
        return other, other.new_ones(other.shape)
    groups, order = torch.sort(negative_group)
    first = torch.searchsorted(groups, composition)
    size = torch.searchsorted(groups, composition, right=True) - first
    # Negative group IDs denote padding, including when the recipient is padded.
    size = size.masked_fill(composition < 0, 0)
    if len(groups) > DRAWS:
        torch._assert_async((size <= DRAWS).all(), "more than 32 catalogue draws per formula")
    column = torch.arange(min(DRAWS, len(groups)), device=other.device)
    valid = column[None] < size[:, None]
    indices = order[(first[:, None] + column[None]).masked_fill(~valid, 0)]
    correction = log_weight[indices].to(other.dtype).masked_fill(~valid, 0)
    sampled = (other.gather(1, indices) + correction).masked_fill(~valid, -torch.inf)
    return sampled, (-correction).exp()


class _Conditional(torch.autograd.Function):
    """Stochastic first derivative with sampled NLL retained as a diagnostic."""

    @staticmethod
    def forward(ctx, logits, inclusion):
        n = len(logits)
        target = logits[:, :n].diagonal()
        log_z = logits.logsumexp(1)
        grad = (logits - log_z[:, None]).exp()
        sampled = grad[:, n:]
        # A + x_i + (N-1)/(m-1) sum_{j != i} x_j relative to Z.
        # The positive sums avoid cancellation of the one included copy
        # when a single candidate exhausts the sampled softmax in FP32.
        m = torch.isfinite(logits[:, n:]).sum(1, keepdim=True)
        others = sampled.sum(1, keepdim=True) - sampled
        redistribution = (1 - inclusion) / torch.where(m > 1, m - 1, 1)
        ratio = grad[:, :n].sum(1, keepdim=True) + inclusion * sampled + (1 + redistribution) * others
        sampled.mul_(torch.where(inclusion == 1, 1.0, ratio.rsqrt()))
        diagonal = grad[:, :n].diagonal()
        diagonal.zero_()
        diagonal.copy_(-grad.sum(1))
        ctx.save_for_backward(grad)
        return log_z - target

    @staticmethod
    def backward(ctx, upstream):
        (grad,) = ctx.saved_tensors
        return grad * upstream[:, None], None


def expanded(scores, other, composition, live, negative_group, log_weight):
    """One within-formula diagnostic per owner, including zero for each padded row."""
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    sampled, inclusion = _terms(other.to(scores.dtype), composition, negative_group, log_weight)
    member = (composition[:, None] == composition[None, :]) & live[None, :]
    member.fill_diagonal_(True)
    exact = scores.masked_fill(~member, -torch.inf)
    logits = torch.cat((exact, sampled), dim=1)
    return _Conditional.apply(logits, inclusion) * live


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
    """Keep the paired-rotation objective except for its stochastic catalogue gradient."""
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(dim=1)
    bce = (per_owner * live).sum()
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    catalogue = expanded(scores, other, composition, live, negative_group, log_weight)
    paired = pair_objective.paired_loss(scores, composition, live)
    loss = 64 * bce + retrieval.sum() + catalogue.sum() + paired.sum()
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), catalogue.sum()))
