"""Hydrogen-resolved transitions on topologically possible neutral losses.

A same-scan ion pair can reveal a substituent even when the originating
core lies outside the spectral training vocabulary. The direct branch
retains its joint per-peak competition. A second response can support a
bridge with no observed direct event, and its rate is charged on every
available side, whether observed or not.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import cleavage
from casmi.inverse.cleavage_pack import Batch

ARMS = ("direct", "ladder")
DIM = 32


def gather(ids: Tensor, width: int, b: Batch, c_off: Tensor, alias: Tensor, table: Tensor) -> Tensor:
    """Original expanded cut CSR → owner slice → packed cut row, preserving repeats."""
    first = c_off[ids * width]
    size = c_off[(ids + 1) * width] - first
    shift = first + size - size.cumsum(0, dtype=torch.int32)
    packed = torch.arange(len(b.cut), dtype=torch.int32, device=first.device)
    src = packed + shift[b.candidate // width]
    row = alias[torch.where(b.cut_live, src, 0)]
    return table[row].masked_fill(~b.cut_live[:, None, None], 0)


class Reader(cleavage.Reader):
    """Jointly fit a direct and an internal ion-transition likelihood."""

    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("unregistered physical search")
        super().__init__(paired=True)
        self.use_path = arm == "ladder"
        if self.use_path:
            self.condition = nn.Linear(DIM, DIM, bias=False)
            self.chemical = nn.Linear(DIM, 2 * DIM)
            self.spacing = nn.Linear(DIM, DIM, bias=False)
            self.hazard = nn.Linear(DIM, 1)
            self.support = nn.Linear(DIM, 1)
            nn.init.zeros_(self.condition.weight)

    def forward(
        self,
        b: Batch,
        sides: Tensor,
        marks: Tensor,
        exposure: Tensor,
        width: int,
        peaks: int,
        moments: Tensor | None,
        *,
        reverse: bool = False,
    ) -> Tensor:
        if not self.use_path:
            return super().forward(b, sides, marks, exposure, width, peaks)
        if moments is None or moments.shape != sides.shape or moments.dtype != torch.uint8:
            raise ValueError("unbound transition moments")
        y = moments.flip(1) if reverse else moments
        x = y.to(dtype=sides.dtype) * (1.0 / 255.0)
        # Full orientation/context transfer to the direct hypothesis. The
        # initial map is zero, so all direct rates start at the control.
        direct = super().forward(b, sides + self.condition(x), marks, exposure, width, peaks)
        left, right = self.chemical(sides).chunk(2, dim=-1)
        chemistry = left + right.flip(1)
        rate_logit = self.hazard(F.silu(chemistry)).squeeze(-1).float()
        strength = self.support(F.silu(chemistry + self.spacing(x))).squeeze(-1).float()
        rate = 0.035 * torch.exp(3.0 * torch.tanh(rate_logit / 3.0))
        # A measured step directly from the parent can already be charged
        # by the primary branch. Only secondary support has its own ratio.
        witness = x[..., 3:28:4].float().sum(-1)
        ratio = witness * (8.0 * torch.exp(5.0 * torch.tanh(strength / 5.0)))
        z = torch.stack(((ratio * rate).log1p().sum(1), rate.sum(1)), -1)
        n = len(exposure)
        y = cleavage.pool(b.candidate, z * b.cut_live[:, None], n * width)
        evidence, expected = y.view(n, width, 2).unbind(-1)
        scans = exposure.float().clamp_min(1).view(-1, 1)
        return direct + (evidence - expected * scans) * scans.rsqrt()
