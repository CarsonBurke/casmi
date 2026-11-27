"""A score from peak-level interactions between analog spectra and graph edits."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DifferentialAligner(nn.Module):
    """Score a list of differential peak interactions with a shared gated head.

    The last two axes are reference peaks and prejoined spectral × graph
    channels. Nothing enters the head through an independent graph or spectrum
    branch. Zero interaction rows contribute exactly zero to the score.
    """

    def __init__(self, channels: int, width: int = 32):
        super().__init__()
        if min(channels, width) < 1:
            raise ValueError("positive interaction and hidden widths are required")
        self.project = nn.Linear(channels, 2 * width, bias=False)
        self.readout = nn.Linear(width, 1, bias=False)

    def forward(self, interactions: torch.Tensor) -> torch.Tensor:
        content, gate = self.project(interactions).chunk(2, dim=-1)
        per_peak = self.readout(content.tanh() * gate.sigmoid()).squeeze(-1)
        return per_peak.float().sum(dim=-1)


def contrast(right: torch.Tensor, swapped: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Train truth slot zero against same-formula rivals and wrong spectra.

    Subtract the matched wrong spectrum's score on every candidate and center
    that difference over the valid candidate list. The resulting interaction
    is invariant to both candidate-only and spectrum-only additive scores.
    Track the right-spectrum listwise read for diagnosis. The swap margin
    compares the two spectra using the same drawing, donor,
    formula and carrier.
    """
    right = right.float()
    delta = right - swapped.float()
    centered = delta - delta.masked_fill(~valid, 0.).sum(dim=-1, keepdim=True) / valid.sum(dim=-1, keepdim=True)
    right_list = right.masked_fill(~valid, -torch.inf)
    interaction = centered.masked_fill(~valid, -torch.inf)
    column = -F.log_softmax(right_list, dim=-1)[:, 0].mean()
    interaction_loss = -F.log_softmax(interaction, dim=-1)[:, 0].mean()
    swap_margin = centered[:, 0]
    row = F.softplus(1. - swap_margin).mean()
    loss = interaction_loss + row
    with torch.no_grad():
        rival_gap = right_list[:, 0] - right_list[:, 1:].amax(dim=-1)
        metrics = torch.stack((loss, column, interaction_loss, row, rival_gap.mean(),
                               swap_margin.mean(), (rival_gap > 0.).float().mean()))
    return loss, metrics
