"""Use internal transitions as measurements of directed bond activation.

The transition probability is estimated *before* conditioning the predicted
ion rates on that measurement. The expectation of posterior minus prior
activation vanishes under the model. In particular, a transition with LR
one changes neither the site states nor the molecular log score.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import cleavage, path_primary, scan_marks

ARMS = ("factor", "raw", "internal", "posterior", "rich")


def activation(rate: Tensor, likelihood: Tensor) -> tuple[Tensor, Tensor]:
    """Log evidence and centered posterior with an exact no-information limit."""
    # p(active) = 1 - exp(-rate). Marginal LR = 1 + p(active) (L - 1).
    # In this reader rate <= exp(-1) and L is bounded. No clipping is needed.
    prob = -torch.expm1(-rate)
    update = prob * (likelihood - 1)
    gain = torch.log1p(update)
    delta = (1 - prob) * update / (1 + update)
    return gain, delta


class Reader(scan_marks.Reader):
    """Condition the shared precursors of charged K1 and K2 routes."""

    primary = path_primary.Reader.primary

    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("unknown signal for directed cleavage")
        super().__init__("quality")
        self.internal_only = arm in ("internal", "posterior")
        self.posterior = arm in ("posterior", "rich")
        self.occurrence = nn.Linear(cleavage.HIDDEN, 1)
        self.response_strength = nn.Linear(cleavage.HIDDEN, 1)
        channels = 7 if self.internal_only else 32
        self.transition = nn.Linear(channels, cleavage.HIDDEN, bias=False)
        self.discount = nn.Parameter(torch.zeros(()))
        self.condition = None
        if arm != "factor":
            self.condition = nn.Linear(channels + int(self.posterior), 32, bias=False)
            nn.init.zeros_(self.condition.weight)

    def infer(self, primary, environment, marks, exposure, count):
        b, sides, _, scans, width, _ = primary
        if marks.dtype != torch.uint8 or marks.shape != sides.shape or count.shape != (2 * len(b.cut_live),):
            raise ValueError("misaligned transition history")
        unobserved = self.states(sides, environment)
        drive = self.occurrence(unobserved).float().flatten()
        log_rate = -3.5 + 2.5 * (drive / 2.5).tanh() - self.discount.sigmoid() * count
        opportunity = exposure[b.candidate // width] * b.cut_live
        rate = log_rate.exp() * opportunity.repeat_interleave(2)

        full = marks.flatten(0, 1).float() * (1 / 255.0)
        witness = full[:, 3:28:4]
        detail = witness.contiguous() if self.internal_only else full
        hidden = F.silu(unobserved + self.transition(detail))
        strength = self.response_strength(hidden).float().flatten()
        ratio = (3.5 + 5 * (strength / 5).tanh()).exp() * witness.sum(-1)
        evidence, change = activation(rate, ratio)
        summed = path_primary.pool(b.candidate, evidence.view(-1, 2).sum(-1), len(scans) * width)
        signal = None
        if self.condition is not None:
            if self.posterior:
                # The constant component also communicates non-observation,
                # which carries information even when all marks are zero.
                detail = torch.cat((change[:, None], change[:, None] * detail), dim=1)
            signal = self.condition(detail).view_as(sides).to(sides.dtype)
        return summed.view(-1, width), signal

    def forward(
        self,
        primary,
        peaks,
        environment,
        second,
        neighbors,
        context,
        marks,
        exposure,
        count,
        *,
        mode="aligned",
    ):
        if mode == "erased":
            return super().forward(primary, peaks, environment, second, neighbors, context)
        if mode not in ("aligned", "reverse", "static"):
            raise ValueError("unknown activation intervention")
        gain, signal = self.infer(primary, environment, marks, exposure, count)
        if signal is not None and mode != "static":
            if mode == "reverse":
                signal = signal.flip(1)
            b, sides, *tail = primary
            primary = (b, sides + signal, *tail)
        return super().forward(primary, peaks, environment, second, neighbors, context) + gain
