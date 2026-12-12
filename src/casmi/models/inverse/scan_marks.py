from __future__ import annotations

import torch
from torch import Tensor, nn

from casmi.models.inverse import cross_formula, ion_hazard, path_kernels

ARMS = ("quality", "assignments", "complete", "marginal", "joint_activity")


def reverse(peaks: Tensor, context: Tensor) -> Tensor:
    keys = peaks[..., 5]
    active = peaks[..., 2] > 0
    match = (keys[:, :, None] == keys[:, None, :]) & active[:, None, :]
    pos = torch.arange(keys.shape[1], device=peaks.device)
    rank = (match & (pos[None, :] < pos[:, None])).sum(-1)
    desired = match.sum(-1) - 1 - rank
    select = match & (desired[:, :, None] == rank[:, None, :])
    other = select.int().argmax(-1)
    address = torch.where(active, other, pos)
    return context.gather(1, address[..., None].expand_as(context))


def perturb(primary, second, shifts):
    b, sides, marks, scans, width, n = primary
    k = second.batch
    first, later = shifts.unbind(2)
    bkey = b.candidate.index_select(0, b.edge) // width * n + b.hit[:, 0].int()
    kkey = k.candidate // width * n + k.hit[:, 0].int()

    def change(values, offset, addresses):
        response = path_kernels.gather(offset.flatten(0, 1).contiguous(), addresses)
        return values + response.to(values.dtype)

    new = (b, sides, change(marks, first, bkey), scans, width, n)
    return new, second._replace(marks=change(second.marks, later, kkey))


class Reader(cross_formula.Reader):
    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("invalid scan marks objective")
        super().__init__("cross")
        self.marginalize = arm in ("marginal", "joint_activity")
        self.quality = arm in ("quality", "complete", "joint_activity")
        self.assignments = arm in ("assignments", "complete", "joint_activity")
        width = 16 * self.quality + 64 * self.assignments
        self.encode = None
        if width:
            self.encode = nn.Sequential(
                nn.Linear(48, 32, bias=False), nn.SiLU(), nn.Linear(32, width, bias=False)
            )
            nn.init.zeros_(self.encode[-1].weight)

    def reliability(self, peaks, neighbors):
        if not isinstance(neighbors, tuple):
            return super().reliability(peaks, neighbors)
        observed, shift = neighbors
        first, active, read = self.exposure.rule
        base = first(ion_hazard.exposure_features(peaks))
        hidden = base + self.repeat(observed.to(base.dtype))
        logits = read(active(hidden + shift.to(hidden.dtype))).squeeze(-1).float()
        return 2 * logits.sigmoid() * (peaks[:, :, 2] > 0)

    def forward(self, primary, peaks, environment, second, neighbors, context, *, mode="aligned"):
        if context.shape != (*peaks.shape[:2], 48) or mode not in ("aligned", "erased", "reverse"):
            raise ValueError("invalid acquisition evidence")
        if self.encode is not None and mode != "erased":
            source = reverse(peaks, context) if mode == "reverse" else context
            features = self.encode(source.to(peaks.dtype))
            if self.quality:
                neighbors = neighbors, features[:, :, :16]
            if self.assignments:
                shifts = features[:, :, -64:].unflatten(-1, (2, 32))
                primary, second = perturb(primary, second, shifts)
        if not self.marginalize:
            return super().forward(primary, peaks, environment, second, neighbors)
        nominal, change = self.response(primary, peaks, environment, second, neighbors)
        return nominal + change
