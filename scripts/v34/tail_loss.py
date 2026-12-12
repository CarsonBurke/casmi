"""Complete-slate Plackett–Luce training surrogate for RR@25.

In an exponential race with rates exp(score), condition on the truth's
arrival time t in units of its own mean. Each rival independently arrives
first with probability 1 - exp(-t * exp(rival - truth)). Delete that rival
to obtain the value V(r) starting at rank r. Reinserting it adds its win
probability times the adjacent swap V(r+1) - V(r), including 25 -> 26.
This integrates over permutations without replacing E[1/r] by 1/E[r].
"""

import torch
from torch import Tensor
from torch.nn import functional as F


def expected_rr25(scores: Tensor, target: Tensor) -> Tensor:
    """Per-owner expected RR under noisy ranking, via deterministic quadrature.

    scores [batch, keys] contains one logit per distinct metric key, padded
    with -inf. target [batch] is a long slot index or -1 for an explicit miss.
    Supply temperature-scaled logits. This is a training expectation, not
    the tie-only evaluation metric. Cost is linear in width for fixed cutoff.
    """
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("expected floating [batch, keys] scores")
    if target.shape != scores.shape[:1] or target.dtype != torch.long:
        raise ValueError("expected one long target per slate")
    if scores.element_size() < 4:
        scores = scores.float()
    # Slot zero is a safe gather for misses, even on a zero-width slate.
    truth = F.pad(scores, (1, 0)).gather(1, target[:, None] + 1)
    if not torch.isfinite(truth).all() or not (torch.isfinite(scores) | scores.isneginf()).all():
        raise ValueError("expected finite truth and finite or -inf rival scores")
    width = scores.size(1)
    if not width:
        return scores.sum(1)
    slots = torch.arange(width, device=scores.device)
    delta = (scores - truth).masked_fill(slots == target[:, None], -torch.inf)

    # Integrate in log t so even large rate ratios have resolved transitions.
    # Bound omitted Exp(1) mass below 1.3e-14 (double) or 1.8e-8 (float).
    # The shorter float grid also reduces saved states for backpropagation.
    lo, hi, steps = (-32, 4, 8) if scores.dtype == torch.double else (-18, 3, 5)
    log_t = torch.arange(lo * steps, hi * steps + 1, device=scores.device, dtype=scores.dtype) / steps
    weights = (log_t - log_t.exp()).softmax(0)
    # Beyond exp(5) the survival probability is below 4e-65. Cap before
    # exp to avoid inf * 0 in backward for widely separated logits.
    ahead = -torch.expm1(-(delta.unsqueeze(-1) + log_t).clamp_max(5).exp())
    ranks = torch.arange(1, min(width, 25) + 1, device=scores.device, dtype=scores.dtype)
    value = ranks.reciprocal().expand(len(scores), len(log_t), -1)
    for p in ahead.unbind(1):
        below = F.pad(value[..., 1:], (0, 1))
        value = torch.lerp(value, below, p.unsqueeze(-1))
    return (value[..., 0] * weights).sum(1).masked_fill(target == -1, 0)


def tail_loss(scores: Tensor, target: Tensor, miss_logit: Tensor) -> Tensor:
    """Unreduced 1 - expected RR@25 plus Bernoulli NLL for absent truth.

    miss_logit [batch] predicts log odds of absence, outside the race.
    Misses retain unit ranking loss and train only the absence head.
    Apply population weights to the returned owner losses.
    """
    rr = expected_rr25(scores, target)
    miss = F.binary_cross_entropy_with_logits(miss_logit, (target == -1).to(rr.dtype), reduction="none")
    return 1 - rr + miss
