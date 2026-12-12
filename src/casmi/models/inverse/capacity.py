"""Vary spectral capacity and learned candidate rank independently."""

from __future__ import annotations

from torch import nn

from casmi.inverse import refit, tower

RECURRENT_WIDTH = refit.WIDTH + 4096
SPECTRAL = 2048
STRUCTURE = 1024


def _expand(model: tower.Tower, hidden: int) -> tower.Tower:
    """Widen the entire learned comparison while preserving the initialized spectral path."""
    bits, spectral = model.log_odds.weight.shape
    model.query = nn.Linear(spectral, hidden)
    model.structure = nn.Sequential(
        nn.Linear(bits, hidden),
        nn.LayerNorm(hidden),
        refit.Residual(hidden),
        nn.LayerNorm(hidden),
    )
    return model


def make(arm: str, width: int) -> tower.Tower:
    """Construct one network. The selected observation release fixes its input axis."""
    if arm not in ("recurrence", "replay", "wide", "structure", "adaptive"):
        raise ValueError(f"unknown capacity treatment {arm!r}")
    expected = RECURRENT_WIDTH if arm in ("recurrence", "adaptive") else refit.WIDTH
    if width != expected:
        raise ValueError(f"{arm} requires {expected} spectral coordinates")
    spectral = SPECTRAL if arm in ("wide", "adaptive") else tower.SPECTRAL
    model = tower.Tower(width=width, spectral=spectral)
    if arm in ("structure", "adaptive"):
        return _expand(model, STRUCTURE)
    return model
