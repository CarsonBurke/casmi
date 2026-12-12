"""Conditional ion likelihood with a common opportunity denominator.

The contribution of a detected ion is the sum of its possible origins. The
normalizer includes *all* directed routes, including the ones with no marks.
The positive mark factor is learned discriminatively, so this is a score,
not a calibrated density of measured masses.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import cleavage

ARMS = ("count", "reliability", "environment", "original")


def exposure_features(peaks: Tensor) -> Tensor:
    """Measured reliability inputs, independent of the candidate and its hit set."""
    mz, loss, pmz, fraction, power, _, _, pol, nce, nscan = peaks[..., :10].unbind(2)
    ce = peaks[..., 10:].sum(-1) / nce.clamp_min(1)
    return torch.stack(
        (
            mz / 500,
            loss / 500,
            pmz / 500,
            mz / pmz.clamp_min(1),
            fraction.sqrt(),
            (fraction * 10000).log1p() / 8,
            power.log1p() / 12,
            pol,
            nce / 3,
            nscan.log1p() / 2,
            ce / 50,
            loss.abs() < 0.03,
            (mz - mz.round()).abs(),
            (loss - loss.round()).abs(),
            loss < 0,
            mz < 70,
        ),
        dim=2,
    )


class Exposure(nn.Module):
    def __init__(self):
        super().__init__()
        self.rule = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.rule[-1].weight)
        nn.init.zeros_(self.rule[-1].bias)

    def forward(self, peaks: Tensor) -> Tensor:
        x = self.rule(exposure_features(peaks)).squeeze(-1).float()
        return (2 * x.sigmoid()) * (peaks[:, :, 2] > 0)


def conditional(mass: Tensor, integral: Tensor, weight: Tensor, scans: Tensor) -> Tensor:
    """Unit background plus route intensities, conditional on observing these marks."""
    evidence = mass.view(*integral.shape, weight.size(1)).log1p()
    marked = (evidence * weight[:, None, :]).sum(2)
    expected = integral.log1p() * weight.sum(1, keepdim=True)
    return (marked - expected) * scans.clamp_min(1).rsqrt()[:, None]


class Reader(cleavage.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown physical trial")
        super().__init__(paired=True)
        self.original = arm == "original"
        self.exposure = Exposure() if arm in ("reliability", "environment") else None
        self.chemical = nn.Linear(32, 32, bias=False) if arm in ("environment", "original") else None
        if self.chemical is not None:
            nn.init.zeros_(self.chemical.weight)

    def states(self, sides, environment):
        if self.chemical is not None and environment is not None:
            sides = sides + self.chemical(environment)
        left, right = self.root(sides).chunk(2, -1)
        return F.silu(left + right.flip(1)).flatten(0, 1)

    def forward(self, inputs, peaks, environment):
        b, sides, marks, scan, width, n = inputs
        if self.original:
            if environment is not None:
                sides = sides + self.chemical(environment)
            return super().forward(b, sides, marks, scan, width, n)
        # Divide the initial per-scan rates by eight and invert that
        # change in the mark response. This leaves all foreground terms
        # at the same scale as the earlier unconditional process.
        state = self.states(sides, environment)
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        marginal = rate.view(-1, 2).sum(1) * b.cut_live
        count = len(scan) * width
        integral = cleavage.pool(b.candidate, marginal, count).view(-1, width)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate[b.edge] * n + b.hit[:, 0].int()
        path = self.observation(marks) + self.context(state)[side]
        likelihood = rate[side] * b.hit_live * 64

        def distribution(hidden):
            x = self.event(hidden).squeeze(1).float()
            mass = likelihood * (5 * (x * 0.2).tanh()).exp()
            return mass, cleavage.pool(key, mass, count * n)

        hidden = F.silu(path)
        mass, total = distribution(hidden)
        belief = mass / (1 + total[key])
        same, opposite = cleavage.neighbours(side, self.send(hidden).float() * belief[:, None], len(rate))
        feedback = self.receive(torch.cat((same, opposite), 1)).tanh()
        _, total = distribution(F.silu(path + feedback))
        weight = (peaks[:, :, 2] > 0).float() if self.exposure is None else self.exposure(peaks)
        return conditional(total, integral, weight, scan)
