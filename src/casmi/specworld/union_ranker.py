"""Permutation-equivariant ranker for unioned, metric-key-deduplicated slates."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.specworld.retrieve import null_covariance_penalty, relative_null_penalty


def center_features(features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Center observed channels within their query and encode missingness separately.

    NaN marks a missing scorer output. Every channel is centered using only
    candidates where that scorer ran. Source membership is an explicit 0/1
    feature, separate from the rank channel that is missing outside that source.
    """
    values = features.float()
    observed = values.isfinite() & valid[..., None]
    count = observed.sum(dim=1, keepdim=True).clamp_min(1)
    values = values.masked_fill(~observed, 0)
    mean = values.sum(dim=1, keepdim=True) / count
    missing = (valid[..., None] & ~observed).float()
    missing = (missing - missing.sum(dim=1, keepdim=True)
               / valid.sum(dim=1, keepdim=True).clamp_min(1)[..., None])
    missing = missing.masked_fill(~valid[..., None], 0)
    return torch.cat(((values - mean).masked_fill(~observed, 0), missing), dim=-1)


class UnionRanker(nn.Module):
    """Candidates exchange evidence through learned attention slots.

    Both passes use candidate content and have no position embeddings. The
    shared slots route evidence from any candidate to any other in O(KS), where
    S is the slot count. The residual preserves the individual candidate evidence.
    """

    def __init__(self, features: int, width: int = 64, heads: int = 4, slots: int = 16):
        super().__init__()
        if min(features, width, heads, slots) < 1 or width % heads:
            raise ValueError("positive dimensions and a width divisible by heads are required")
        self.heads = heads
        self.input = nn.Linear(2 * features, width)
        self.local = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.slots = nn.Parameter(torch.randn(heads, slots, width // heads) * .25)
        self.pack = nn.Linear(width, 3 * width, bias=False)
        self.context = nn.Linear(width, 2 * width, bias=False)
        self.output = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width),
                                    nn.GELU(), nn.Linear(width, 1))

    def _heads(self, value: torch.Tensor) -> torch.Tensor:
        return value.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = self.input(center_features(features, valid))
        x = x + self.local(x)
        query, key, value = (self._heads(part) for part in self.pack(x).chunk(3, dim=-1))
        slots = self.slots.to(query.dtype).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        # Keep empty padded queries defined on every CUDA backend.
        readable = valid | ~valid.any(-1, keepdim=True)
        context = F.scaled_dot_product_attention(slots, key, value, attn_mask=readable[:, None, None, :])
        context = context.transpose(1, 2).flatten(-2)
        key, value = (self._heads(part) for part in self.context(context).chunk(2, dim=-1))
        rivals = F.scaled_dot_product_attention(query, key, value).transpose(1, 2).flatten(-2)
        score = self.output(torch.cat((x, rivals), dim=-1)).squeeze(-1).float()
        return score.masked_fill(~valid, 0)


def union_objective(
    right: torch.Tensor,
    wrong: torch.Tensor,
    valid: torch.Tensor,
    target: torch.Tensor,
    *,
    has_swap: torch.Tensor | None = None,
    swap_weight: float = 2.,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit the exact target index, plus fixed-slate wrong-spectrum supervision.

    The signed tape uses -1 for absent targets. Such queries still contribute
    null dispersion and covariance on competitive slates. A uniform
    wrong-spectrum list incurs zero excess log loss for any target.
    """
    present = target >= 0
    slot = target.clamp(0, right.shape[-1] - 1)[:, None]
    admitted = valid.gather(-1, slot).squeeze(-1)
    torch._assert_async(((target == -1) | (present & (target < right.shape[-1]) & admitted)).all(),
                        "union target must index a valid candidate or be -1")
    count = valid.sum(-1).clamp_min(1)
    competitive = present & (count > 1)
    mask = valid | ~valid.any(-1, keepdim=True)
    right = right.float()
    wrong = wrong.float()
    right_nll = right.masked_fill(~mask, -torch.inf).logsumexp(-1) - right.gather(-1, slot).squeeze(-1)
    wrong_nll = wrong.masked_fill(~mask, -torch.inf).logsumexp(-1) - wrong.gather(-1, slot).squeeze(-1)
    nll = torch.where(competitive, right_nll, 0).sum() / competitive.sum().clamp_min(1)
    above_chance = F.relu(count.float().log() - wrong_nll)
    swap_target = competitive if has_swap is None else competitive & has_swap
    swap_mask = valid if has_swap is None else valid & has_swap[:, None]
    wrong_target = torch.where(swap_target, above_chance, 0).sum() / swap_target.sum().clamp_min(1)
    spread, _, _ = relative_null_penalty(right, wrong, swap_mask)
    covariance_mask = swap_mask & (count[:, None] >= 3)
    covariance, _, _ = null_covariance_penalty(right, wrong, covariance_mask)
    loss = nll + swap_weight * (spread + covariance + wrong_target)
    return loss, torch.stack((nll, spread, covariance, wrong_target))
