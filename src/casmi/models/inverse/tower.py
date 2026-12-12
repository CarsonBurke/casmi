"""A wider spectral representation with the same searchable candidate vectors."""

from __future__ import annotations

import torch
from torch import nn

from casmi.inverse import isomer, refit

SPECTRAL = 1024


class Tower(isomer.Isomer):
    """Decouple the query rank from the number of learned candidate coordinates.

    The input table, encoder and bit logits retain the full spectral width.
    Only the learned comparison projects that state to candidate width. The
    shared candidate implementation also keeps the frozen-bit backward valid.
    """

    def __init__(
        self,
        *,
        width: int = refit.WIDTH,
        spectral: int = SPECTRAL,
        hidden: int = refit.HIDDEN,
        channels: tuple[int, ...] = isomer.CHANNELS,
    ):
        if min(width, spectral, hidden) < 1:
            raise ValueError("expected positive input, spectral and candidate widths")
        # Initialize the original model first so the molecular tower starts
        # with exactly the paired control's weights under the matched recipe.
        super().__init__("catalogue", width=width, hidden=hidden, channels=channels)
        if spectral != hidden:
            self.mass = nn.Parameter(torch.empty(width, spectral).normal_(std=0.04))
            self.encoder = nn.Sequential(
                nn.LayerNorm(spectral),
                refit.Residual(spectral),
                refit.Residual(spectral),
                nn.LayerNorm(spectral),
            )
            self.log_odds = nn.Linear(spectral, sum(channels), bias=False)
            self.query = nn.Linear(spectral, hidden)


def make() -> Tower:
    return Tower()
