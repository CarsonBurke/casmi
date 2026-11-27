"""Truth-supervised preference learning for the canonical writer."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def losses(
    logp: torch.Tensor,
    null: torch.Tensor,
    target_count: torch.Tensor,
    valid: torch.Tensor,
    partner: torch.Tensor,
    inverse_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return query-balanced listwise PMI, acquisition contrast, and truth CE.

    Column zero is the truth. For paired queries, column one is the other
    query's truth under the same formula. Unpaired queries address themselves.
    The acquisition contrast compares the *same drawing* under two queries,
    so any drawing-only term cancels exactly. The listwise term is needed to
    include unmeasured same-formula rivals.
    """
    logp = logp.float()
    scores = (logp - null.float()) * inverse_temperature
    scores = scores.masked_fill(~valid, -torch.inf)
    ranking = (torch.logsumexp(scores, dim=1) - scores[:, 0]).mean()

    paired = partner != torch.arange(len(partner), device=partner.device)
    gap = logp[:, 0] - logp[partner, 1]
    contrast = F.softplus(-inverse_temperature * gap).masked_fill(~paired, 0)
    acquisition = contrast.sum() / paired.sum().clamp_min(1)

    anchor = (-logp[:, 0] / target_count[:, 0].float()).mean()
    return ranking, acquisition, anchor
