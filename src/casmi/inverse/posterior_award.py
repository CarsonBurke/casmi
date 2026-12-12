"""A proper posterior score for reciprocal-rank decisions on a complete menu.

For each capacity k let a(p) maximize p·a - tau/2 ||a||² subject to
0 <= a <= 1 and sum(a) = k over available candidates. Its realized loss
is tau/2 ||a||² - a[y]. Under truth distribution q the expectation is
minimized by a(q). The weights u[k]-u[k+1] recover the rank utility u as
tau tends to zero on strictly ordered probabilities. Likelihood remains essential for saturated decisions.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


@torch.no_grad()
def _segments(p: Tensor, k: Tensor, tau: float) -> tuple[Tensor, Tensor, Tensor]:
    """Counts of saturated and fractional slots for every capacity.

    As the threshold descends, each item starts at p and saturates at
    p - tau. Between consecutive events the allocated total changes
    linearly. Only the segment indices are detached. Recompute the actual
    actions differentiably from the selected slots below.
    """
    n = p.size(1)
    values, indices = torch.cat((p, p - tau), 1).sort(descending=True)
    enters = indices < n
    sign = torch.where(enters, 1, -1)
    active = sign.cumsum(1)
    full = (~enters).cumsum(1)
    # Stable partition of sorted events into entries then exits. The first
    # n entries give the ordering of the *masked* scores. Sorting the
    # zero-filled probabilities again would interleave padding with valid
    # exact zeros and send part of the local gradient to padding instead.
    slots = torch.where(enters, active + full, full + n) - 1
    order = torch.empty_like(indices).scatter_(1, slots, indices)[:, :n]
    # Allocated mass times tau equals the sum of all signed distances
    # to events already crossed.
    intercept = (values * sign).cumsum(1)
    allocated = (intercept - values * active).cummax(1).values
    j = torch.searchsorted(allocated, k * tau).sub(1).clamp_min(0)
    return full.gather(1, j), active.gather(1, j), order


def _fractional_sums(x: Tensor, start: Tensor, size: Tensor) -> Tensor:
    # Sum from the smallest terms to avoid cancellation against saturated
    # high-probability items. x is descending.
    suffix = F.pad(x.flip(1).cumsum(1).flip(1), (0, 1))
    return suffix.gather(1, start) - suffix.gather(1, start + size)


def award_loss(
    probabilities: Tensor,
    target: Tensor,
    *,
    tau: float = 0.02,
    cutoff: int = 25,
    available: Tensor | None = None,
) -> Tensor:
    """Return per-query award loss, without CE, on known posterior probabilities.

    Shape [batch, candidates]. Rows sum to one or to one minus miss
    probability. Set unavailable positions to zero. A target equal to
    candidates denotes a miss. The null slot can never receive rank credit.
    The sort and two prefix moments avoid a [batch, cutoff, candidates] tensor.
    """
    if not (math.isfinite(tau) and 0.0 < tau <= 1.0 and cutoff > 0):
        raise ValueError("expected 0 < tau <= 1 and positive cutoff")
    batch, n = probabilities.shape
    if target.shape != (batch,) or n == 0:
        raise ValueError("expected a nonempty candidate axis and one target per query")
    p = probabilities if probabilities.dtype == torch.float64 else probabilities.float()
    if available is None:
        available = torch.ones_like(p, dtype=torch.bool)
    if available.shape != p.shape or available.dtype != torch.bool:
        raise ValueError("availability must be a boolean candidate mask")
    p = p.masked_fill(~available, 0.0)
    # Padded probabilities sort after every valid item. Their events start
    # after all valid slots saturate, including a zero-probability slot.
    marked = p.masked_fill(~available, -2.0)
    length = available.sum(1, keepdim=True)
    ranks = torch.arange(1, min(cutoff, n) + 1, device=p.device, dtype=p.dtype)
    k = ranks.repeat(batch, 1)
    full, count, order = _segments(marked, k, tau)
    # At a complete menu or a plateau, all selected items have unit mass.
    fixed = (k >= length) | (k <= full) | (k >= full + count)
    ranked = p.gather(1, order)
    total = _fractional_sums(ranked, full, count)
    total_sq = _fractional_sums(ranked.square(), full, count)
    m = count.clamp_min(1).to(p.dtype)
    residual = k - full
    mean = total / m
    # Accumulate the already-scaled penalty. Avoid a division by tau²
    # followed by a multiplication by tau when the active set nearly ties.
    penalty = 0.5 * (tau * (full + residual.square() / m) + (total_sq - total * mean) / tau)
    truth = F.pad(marked, (0, 1), value=-2.0).gather(1, target[:, None])
    action = ((truth - mean) / tau + residual / m).clamp(0.0, 1.0)
    capacity = torch.minimum(k, length)
    hard = ((marked > truth).sum(1, keepdim=True) < capacity) & (truth >= 0)
    value = torch.where(fixed, (tau * 0.5) * capacity, penalty) - torch.where(fixed, hard, action)
    # If cutoff exceeds n, subsequent actions are identical to capacity n.
    utility = ranks.reciprocal()
    gaps = utility - F.pad(utility[1:], (0, 1))
    return 1.0 + (value * gaps).sum(1)


def posterior_loss(
    logits: Tensor,
    target: Tensor,
    *,
    miss_logit: Tensor | None = None,
    available: Tensor | None = None,
    tau: float = 0.02,
    cutoff: int = 25,
) -> Tensor:
    """Negative log likelihood plus the posterior award, with no reduction.

    logits has shape [B, N] with N >= 1. Require one finite score per valid
    distinct answer key, a boolean availability mask if padded, and one
    valid int64 target per row. Include all returned rivals before looking
    at the answer. For a missing truth, pass a finite [B] miss_logit and
    set target to N. A row with no valid candidates also requires this.

    Use positive tau in posterior units. As tau approaches arithmetic
    precision, use higher precision for the projection. At a projection
    kink the implementation uses the selected face's derivative. The
    score assumes normalized probabilities over this very menu. Applying
    it to a sampled denominator changes the objective.
    """
    scores = logits if logits.dtype == torch.float64 else logits.float()
    if available is not None:
        if available.shape != scores.shape or available.dtype != torch.bool:
            raise ValueError("availability must be a boolean candidate mask")
        scores = scores.masked_fill(~available, -torch.inf)
    if miss_logit is not None:
        if miss_logit.shape != (len(logits),):
            raise ValueError("expected one miss score per query")
        scores = torch.cat((scores, miss_logit[:, None].to(scores.dtype)), 1)
    logp = scores.log_softmax(1)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    risk = award_loss(logp[:, : logits.size(1)].exp(), target, tau=tau, cutoff=cutoff, available=available)
    return nll + risk
