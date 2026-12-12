"""Conditional likelihood of a collection of measured bond-break events.

An observed ion can come from background or from one of several candidate
cleavages, including the two product directions and different hydrogen
transfers. Sum intensities before charging a peak, then use the posterior
assignments of *other* events as evidence for each mark. Molecular identity,
candidate position, the search logit and catalogue fields never enter here.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse.cleavage_pack import Batch

HIDDEN = 32
MESSAGE = 8


def redirect(batch: Batch, positions: int) -> Tensor:
    """Cyclically permute physical cut bindings within each drawing.

    The cut CSR is contiguous. Padding in the packed address axis belongs
    to no drawing and contributes no counts. Keep each observation's
    direction, mass likelihood, shift and carrier in the intervention.
    """
    ones = batch.cut_live.int()
    counts = ones.new_zeros(positions).scatter_add_(0, batch.candidate.long(), ones)
    local = batch.hit[:, 1].int()
    length = counts[batch.candidate[batch.edge]]
    return torch.where(batch.hit_live, batch.edge + 1 - (local + 1 == length) * length, 0)


def pool(index: Tensor, values: Tensor, size: int) -> Tensor:
    """Accumulate in FP32 even under BF16 autocast."""
    src = values.float()
    return src.new_zeros(size, *src.shape[1:]).index_add_(0, index, src)


def neighbours(address: Tensor, message: Tensor, sides: int) -> tuple[Tensor, Tensor]:
    """Sum the other messages at each endpoint and at its counterpart."""
    summed = pool(address, message, sides)
    return summed[address] - message.float(), summed[address ^ 1]


class Reader(nn.Module):
    """Directed shared weights guarantee equivariance to bond enumeration."""

    def __init__(self, paired: bool):
        super().__init__()
        self.paired = paired
        self.root = nn.Linear(32, HIDDEN * 2)
        self.context = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.rate = nn.Linear(HIDDEN, 1)
        self.observation = nn.Linear(32, HIDDEN)
        self.event = nn.Linear(HIDDEN, 1)
        if paired:
            self.send = nn.Linear(HIDDEN, MESSAGE)
            self.receive = nn.Linear(MESSAGE * 2, HIDDEN, bias=False)

    def forward(
        self,
        batch: Batch,
        sides: Tensor,
        marks: Tensor,
        exposure: Tensor,
        width: int,
        peaks: int,
        *,
        rewire: bool = False,
    ) -> Tensor:
        """Return one integrated conditional log-likelihood increment per drawing."""
        positions = len(exposure) * width
        # Learn a directed event rate for every physical cut, even when
        # neither endpoint explains any measured peak.
        left, right = self.root(sides).chunk(2, dim=-1)
        state = F.silu(left + right.flip(1)).flatten(0, 1)
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.035 * torch.exp(3.0 * torch.tanh(log_rate / 3.0))
        marginal = rate.view(-1, 2).sum(1) * batch.cut_live
        integral = pool(batch.candidate, marginal, positions).view(-1, width)

        cut = redirect(batch, positions) if rewire else batch.edge
        side = 2 * cut + batch.hit[:, 2].int()
        peak = batch.candidate[cut] * peaks + batch.hit[:, 0].int()
        path = self.observation(marks) + self.context(state)[side]
        hit_rate = rate[side] * batch.hit_live

        def strength(hidden):
            x = self.event(hidden).squeeze(1).float()
            return hit_rate * (8.0 * torch.exp(5.0 * torch.tanh(x * 0.2)))

        hidden = F.silu(path)
        mass = strength(hidden)
        count = positions * peaks
        total = pool(peak, mass, count)
        if self.paired:
            # The extra unit is the background intensity. A highly
            # degenerate peak therefore sends less evidence to each bond.
            belief = mass / (1.0 + total[peak])
            message = self.send(hidden).float() * belief[:, None]
            same, opposite = neighbours(side, message, len(rate))
            feedback = self.receive(torch.cat((same, opposite), 1))
            mass = strength(F.silu(path + torch.tanh(feedback)))
            total = pool(peak, mass, count)

        # Intensity ratio against the common background. Repeated scans
        # are correlated, so temper their joint score by sqrt(exposure).
        evidence = total.view(-1, width, peaks).log1p().sum(2)
        count = exposure.float().clamp_min(1).view(-1, 1)
        return (evidence - integral * count) * count.rsqrt()
