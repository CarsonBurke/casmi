"""Estimate the probability that none of a visible set of structures is correct."""

from __future__ import annotations

import torch
from torch import Tensor, nn

ARMS = ("hard", "nested", "summary")
CHANNELS = 38


def evidence(x: Tensor, g: Tensor, w: Tensor, valid: Tensor, logits: Tensor) -> Tensor:
    """Aggregate visible ion evidence by count and intensity for each candidate.

    Inputs come from an independently normalized visible grid. The full
    competition is a training target only. Zero-ion scans retain globals.
    """
    if (
        x.ndim != 4
        or x.shape[-1] != 16
        or g.shape != (*x.shape[:2], 4)
        or w.shape != (x.shape[0], x.shape[2])
        or valid.shape != x.shape[:2]
        or valid.dtype != torch.bool
        or logits.shape != valid.shape
    ):
        raise ValueError("Inconsistent visible grid")
    live = (w > 0).to(w.dtype)
    mass = torch.stack((live, w), dim=1)
    mass = mass / mass.sum(-1, keepdim=True).clamp_min(1e-16)
    pooled = mass[:, None] @ x.masked_fill(~(w > 0)[:, None, :, None], 0.0)
    winner = logits.masked_fill(~valid, -torch.inf).amax(dim=1, keepdim=True)
    gap = torch.asinh(logits - winner)
    scores = torch.stack((torch.asinh(logits), gap), dim=-1)
    glob = torch.cat((torch.asinh(g[..., :1]), g[..., 1:]), dim=-1)
    features = torch.cat((glob, scores, pooled.flatten(2)), dim=-1)
    return features.masked_fill(~valid[..., None], 0.0)


def withheld_probability(logits: Tensor, valid: Tensor) -> Tensor:
    """Marginalize the hidden half in the complete, fixed teacher distribution."""
    if logits.ndim != 2 or valid.shape != logits.shape or valid.dtype != torch.bool:
        raise ValueError("Inconsistent full slate")
    pos = valid.long().cumsum(1)
    hidden = valid & (2 * pos > valid.sum(1, keepdim=True))
    teacher = logits.detach().masked_fill(~valid, -torch.inf).softmax(dim=1)
    return (teacher * hidden).sum(1)


class Outside(nn.Module):
    """One symmetric event model per acquisition. Inputs contain visible structures only."""

    def __init__(self, arm: str, width: int = 48):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.channels = 4 if arm == "summary" else CHANNELS
        self.encode = nn.Sequential(
            nn.Linear(self.channels, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.vote = nn.Linear(width, 1, bias=False)
        self.read = nn.Sequential(nn.Linear(3 * width + 1, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, features: Tensor, valid: Tensor) -> Tensor:
        if (
            features.ndim != 3
            or features.shape[-1] != CHANNELS
            or features.shape[:2] != valid.shape
            or valid.dtype != torch.bool
        ):
            raise ValueError("Inconsistent outside inputs")
        keep = valid[..., None]
        h = self.encode(features[..., : self.channels].masked_fill(~keep, 0.0))
        count = valid.sum(1, keepdim=True).to(h.dtype)
        mean = h.masked_fill(~keep, 0.0).sum(1) / count.clamp_min(1)
        maximum = h.masked_fill(~keep, -torch.inf).amax(1)
        vote = self.vote(h).masked_fill(~keep, -torch.inf).softmax(dim=1)
        attended = (h * vote).sum(1)
        signal = torch.cat((mean, maximum, attended, count.log1p()), dim=-1)
        return self.read(signal).squeeze(-1)
