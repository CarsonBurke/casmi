"""Marginalize unresolved product ions before accumulating molecular evidence.

An Evidence row is initially one virtual carrier. Restore all offered
structures to the real acquisition before sharing any product response.
Only the observation axis may index the uncertainty estimate.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from casmi.inverse import conditional_innovation, ion_hazard

ARMS = ("formula", "owner")


class Evidence(NamedTuple):
    nominal: Tensor
    increments: Tensor

    def restore(self, address: Tensor, valid: Tensor) -> Evidence:
        """Gather by flattened virtual position. Invalid addresses map to zero."""
        if valid.shape != address.shape or self.nominal.shape != self.increments.shape[:2]:
            raise ValueError("wrong restoration geometry")
        source = address.masked_fill(~valid, 0).flatten()
        n = self.increments.shape[-1]
        z = self.nominal.flatten().index_select(0, source).reshape_as(valid)
        x = self.increments.reshape(-1, n).index_select(0, source).view(*valid.shape, n)
        return Evidence(z.masked_fill(~valid, 0), x.masked_fill(~valid[:, :, None], 0))


def signal(mass: Tensor, area: Tensor, weight: Tensor, scans: Tensor, gain: Tensor) -> Evidence:
    """Keep the exact summation order of the original scalar likelihood."""
    if area.ndim != 2 or weight.ndim != 2 or area.shape != gain.shape or scans.shape != area.shape[:1]:
        raise ValueError("wrong virtual axes")
    ions = mass.reshape(*area.shape, weight.size(1)).log1p()
    penalty = area.log1p()
    precision = scans.clamp_min(1).rsqrt()[:, None]
    positive = (ions * weight[:, None, :]).sum(2)
    nominal = (positive - penalty * weight.sum(1, keepdim=True)) * precision + gain
    v = (ions - penalty[:, :, None]) * (weight * precision)[:, None, :]
    return Evidence(nominal, v)


def average(groups: Tensor, intensity: Tensor, policy: str, mass: Tensor | None = None) -> Tensor:
    """Uniform distribution over actual alternatives, or explicit nonnegative masses.

    A group without any averaging mass retains its own response. Real padding
    takes no mass and cannot change the relative response of live hypotheses.
    """
    if groups.shape != intensity.shape[:2] or groups.ndim != 2 or intensity.ndim != 3:
        raise ValueError("expected (acquisition, drawing, product)")
    live = groups >= 0
    if mass is None:
        weights = live.to(intensity.dtype)
    else:
        if mass.shape != groups.shape:
            raise ValueError("one averaging mass per drawing")
        weights = mass.to(intensity.dtype).masked_fill(~live, 0)
    if policy == "formula":
        member = groups[:, :, None] == groups[:, None, :]
        kernel = member * weights[:, None, :]
    elif policy == "owner":
        kernel = weights[:, None, :]
    else:
        raise ValueError("unknown resolution population")
    total = kernel.sum(2, keepdim=True)
    shared = torch.bmm(kernel, intensity) / total.masked_fill(total == 0, 1)
    return torch.where(total == 0, intensity, shared)


def marginalize(
    evidence: Evidence,
    groups: Tensor,
    unresolved: Tensor,
    policy: str,
    *,
    mass: Tensor | None = None,
) -> Tensor:
    """Integrate one unassigned alternative per ion. Return physical log scores.

    For every peak V the desired change is log(1-e + e * mean(exp(V))/exp(V)).
    The original score stores its neutral-transition term and the original
    reduction order. All rows share the same peak uncertainty within an
    acquisition. The mixture changes only the contribution of its own peak.
    """
    nominal, v = evidence
    if nominal.shape != groups.shape or unresolved.shape != (len(groups), v.size(-1)):
        raise ValueError("one rate per acquisition and product")
    intensity = v.exp()
    shared = average(groups, intensity, policy, mass)
    e = unresolved[:, None, :]
    correction = ((1 - e) + e * (shared / intensity)).log().sum(2)
    return (nominal + correction).masked_fill(groups < 0, 0)


class Reader(conditional_innovation.Reader):
    """A scalar-corrected chemical reader with one peak-resolution probability."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown unresolved product experiment")
        super().__init__("scalar")
        self.policy = arm
        self.resolution = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.resolution[-1].weight)
        nn.init.constant_(self.resolution[-1].bias, -math.log(7))

    def uncertainty(self, peaks):
        # exposure_features omits the virtual carrier and local scan ordinal.
        x = ion_hazard.exposure_features(peaks.float())
        return self.resolution(x).squeeze(-1).float().sigmoid() * (peaks[:, :, 2] > 0)

    def forward(self, primary, peaks, environment, second, neighbors, context, marks, exposure, count, graph):
        primary, second = self.transform(primary, second, graph, "aligned")
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        mass, area = self.joint_rates(primary, peaks, environment, second)
        quality = self.encode(context.to(peaks.dtype))
        weight = self.reliability(peaks, (neighbors, quality))
        return signal(mass, area, weight, primary[3], gain)

    def integrate(self, events, groups, peaks, *, mass=None):
        return marginalize(events, groups, self.uncertainty(peaks), self.policy, mass=mass)
