"""An observed ion pair may license a loss far from the original parent.

The two endpoints need only be part of the same scan. A bond can thus be
identified even if neither end is an assigned primary fragment. Raw counts
of mass coincidences include transitions directly from the precursor. Keep
an explicit contrast where only internal witnesses are available.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import cleavage, yield_reader
from casmi.inverse.path_primary import pool

ARMS = ("condition", "detection", "complete", "public")


def pair_exposure(peaks: Tensor) -> Tensor:
    """Smooth opportunity to witness at least one *internal* transition.

    A pair is ordered exactly once by measured m/z. A possible unfragmented
    molecular ion receives the same continuous suppression used by the
    moment encoder, independent of the assigned molecule.
    """
    mz, loss, parent, fraction, _, scan = peaks[..., :6].unbind(-1)
    live = (parent > 0) & (mz > 0)
    pairs = (mz[:, :, None] > mz[:, None, :]) & (scan[:, :, None] == scan[:, None, :])
    power = fraction.clamp_min(0).sqrt().sqrt() * live
    gap = (1e5 * loss).square()
    reliability = gap / (gap + 20000.0 + 0.25 * (mz.square() + parent.square()))
    weighted = (reliability * power)[:, :, None] * power[:, None, :]
    total = (weighted * pairs).sum((1, 2))
    return total / (total + 4)


def cache(peaks: Tensor, block=256):
    values = torch.empty(len(peaks), device=peaks.device)
    for start in range(0, len(peaks), block):
        values[start : start + block] = pair_exposure(peaks[start : start + block])
    return values


def presence(log_rate: Tensor, log_ratio: Tensor, witness: Tensor, exposure: Tensor) -> Tensor:
    """Likelihood ratio against pure background for a latent Bernoulli event.

    Background contributes exp(-r). When foreground is active, conditional
    marks contribute L * (1-exp(-r)). A completely unobserved feature has
    L=0, while a non-informative observation with L=1 contributes zero.
    """
    rate = log_rate.exp() * exposure
    ratio = witness * log_ratio.exp()
    return torch.log1p(torch.expm1(rate) * ratio) - rate


class Reader(yield_reader.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unregistered internal loss likelihood")
        super().__init__("repeat")
        self.condition = None
        self.occurrence = None
        if arm != "detection":
            # Preserve the unconditioned chemical features at initialization.
            self.condition = nn.Linear(32, 32, bias=False)
            nn.init.zeros_(self.condition.weight)
        if arm != "condition":
            self.occurrence = nn.Linear(cleavage.HIDDEN, 1)
            self.response = nn.Linear(cleavage.HIDDEN, 1)
            self.ladder = nn.Linear(32, cleavage.HIDDEN, bias=False)
            self.discount = nn.Parameter(torch.zeros(()))

    def evidence(self, primary, environment, marks, exposure, count):
        b, sides, _, scans, width, _ = primary
        # Rates depend on endpoint chemistry before witnessing any internal
        # transition. Keep the rates of opposite directions distinct.
        state = self.states(sides, environment)
        activation = self.occurrence(state).float().flatten()
        log_rate = -3.5 + 2.5 * (activation / 2.5).tanh() - self.discount.sigmoid() * count
        encoded = self.ladder(marks.flatten(0, 1))
        strength = self.response(F.silu(state + encoded)).float().flatten()
        log_ratio = 3.5 + 5 * (strength / 5).tanh()
        # One compact mark per allowed H transfer. All have the same
        # direction convention as the retained side of a direct cleavage.
        witness = marks[:, :, 3:28:4].float().sum(-1).flatten()
        opportunity = exposure[b.candidate // width] * b.cut_live
        data = presence(log_rate, log_ratio, witness, opportunity.repeat_interleave(2))
        summed = pool(b.candidate, data.view(-1, 2).sum(-1), len(scans) * width)
        return summed.view(-1, width)

    def forward(
        self, primary, peaks, environment, second, neighbors, marks, exposure, count, *, mode="aligned"
    ):
        b, sides, *rest = primary
        if marks.dtype != torch.uint8 or marks.shape != sides.shape or count.shape != (2 * len(b.cut_live),):
            raise ValueError("unaligned internal transition features")
        if mode == "erased":
            return super().forward(primary, peaks, environment, second, neighbors)
        if mode not in ("aligned", "reverse", "internal"):
            raise ValueError("invalid internal loss control")
        m = marks.flip(1) if mode == "reverse" else marks
        x = m.to(sides.dtype) * (1 / 255.0)
        if mode == "internal":
            # Withhold counts, raw closeness and intensity before suppressing
            # direct precursor transitions. Preserve all internal channels.
            x = x.clone()
            x[:, :, :28].unflatten(-1, (7, 4))[..., :3] = 0
        conditioned = primary
        if self.condition is not None:
            conditioned = (b, sides + self.condition(x).to(sides.dtype), *rest)
        score = super().forward(conditioned, peaks, environment, second, neighbors)
        if self.occurrence is not None:
            score = score + self.evidence(primary, environment, x, exposure, count)
        return score
