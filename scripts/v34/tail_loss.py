import torch
from torch import Tensor
from torch.nn import functional as F


def expected_rr25(scores: Tensor, target: Tensor) -> Tensor:
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("expected floating [batch, keys] scores")
    if target.shape != scores.shape[:1] or target.dtype != torch.long:
        raise ValueError("expected one long target per slate")
    if scores.element_size() < 4:
        scores = scores.float()
    truth = F.pad(scores, (1, 0)).gather(1, target[:, None] + 1)
    if not torch.isfinite(truth).all() or not (torch.isfinite(scores) | scores.isneginf()).all():
        raise ValueError("expected finite truth and finite or -inf rival scores")
    width = scores.size(1)
    if not width:
        return scores.sum(1)
    slots = torch.arange(width, device=scores.device)
    delta = (scores - truth).masked_fill(slots == target[:, None], -torch.inf)

    lo, hi, steps = (-32, 4, 8) if scores.dtype == torch.double else (-18, 3, 5)
    log_t = torch.arange(lo * steps, hi * steps + 1, device=scores.device, dtype=scores.dtype) / steps
    weights = (log_t - log_t.exp()).softmax(0)
    ahead = -torch.expm1(-(delta.unsqueeze(-1) + log_t).clamp_max(5).exp())
    ranks = torch.arange(1, min(width, 25) + 1, device=scores.device, dtype=scores.dtype)
    value = ranks.reciprocal().expand(len(scores), len(log_t), -1)
    for p in ahead.unbind(1):
        below = F.pad(value[..., 1:], (0, 1))
        value = torch.lerp(value, below, p.unsqueeze(-1))
    return (value[..., 0] * weights).sum(1).masked_fill(target == -1, 0)


def tail_loss(scores: Tensor, target: Tensor, miss_logit: Tensor) -> Tensor:
    rr = expected_rr25(scores, target)
    miss = F.binary_cross_entropy_with_logits(miss_logit, (target == -1).to(rr.dtype), reduction="none")
    return 1 - rr + miss
