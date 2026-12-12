"""Physical evidence from a full competition. All keys share a measured peak axis."""

from __future__ import annotations

import torch
from torch import Tensor, nn

ARMS = ("unary", "pooled", "full", "context")


class PeakCompetition(nn.Module):
    """Pool a rival explanation of each peak and compare every candidate to it.

    The scalar attention is over molecules at a fixed observed ion. Its cost
    grows linearly with the number of structures, including for training.
    """

    def __init__(self, arm: str, width: int = 32):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.encoder = nn.Sequential(nn.Linear(16, width), nn.SiLU())
        self.local = nn.Linear(width, width)
        if arm != "unary":
            self.relative = nn.Linear(width, width, bias=False)
        if arm in ("full", "context"):
            self.vote = nn.Linear(width, 1, bias=False)
        self.summary = nn.Sequential(
            nn.Linear(2 * width + 4, width), nn.SiLU(), nn.Linear(width, 1, bias=False)
        )
        # Start close to the physical scale, with a nonzero path to upstream layers.
        with torch.no_grad():
            self.summary[-1].weight.mul_(0.1)

    def forward(self, x: Tensor, g: Tensor, w: Tensor, valid: Tensor) -> Tensor:
        """x [B,K,P,16], g [B,K,4], w [B,P], valid [B,K]. Higher wins."""
        h = self.encoder(x)
        y = self.local(h)
        if self.arm != "unary":
            keep = valid[:, :, None, None]
            if self.arm == "pooled":
                weight = keep / keep.sum(1, keepdim=True)
            else:
                logit = self.vote(h).to(g.dtype)
                if self.arm == "context":
                    logit = logit + g[..., 0, None, None]
                weight = logit.masked_fill(~keep, -torch.inf).softmax(dim=1)
            reference = (h * weight.to(h.dtype)).sum(dim=1, keepdim=True)
            y = y + self.relative(h - reference)
        # Use two unit-norm channels so many small ions can contribute without
        # rewarding a candidate simply for having a long fragment list.
        live = (w > 0).to(w.dtype)
        count = live * torch.rsqrt(live.sum(-1, keepdim=True).clamp_min(1))
        intensity = w * torch.rsqrt(w.square().sum(-1, keepdim=True).clamp_min(1e-16))
        scale = torch.stack((count, intensity), dim=1)
        pooled = (scale[:, None] @ torch.nn.functional.silu(y)).flatten(2)
        residual = self.summary(torch.cat((pooled, g), dim=-1)).squeeze(-1)
        return (g[..., 0] + residual).masked_fill(~valid, -torch.inf)
