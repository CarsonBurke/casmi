from __future__ import annotations

import torch
from torch import nn

from casmi.models.inverse import isomer, refit

SPECTRAL = 1024


class Tower(isomer.Isomer):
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
