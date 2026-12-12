"""Price recurrent ion trajectories excluded by the retained measurement axis.

Each observed or displaced location can have several admissible charge,
isotope and path assignments. They compete additively before log scoring.
Displacement enters only the randomization likelihood, never the rate map.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import path_fast, path_kernels, path_primary, path_reader, scan_marks

ARMS = ("direct", "centered", "chemical", "conditional")


def compare(events, mass: Tensor, positions: int, *, center: int = 0, normalize: bool = True) -> Tensor:
    """Return summed log likelihood against the average of the three locations."""
    if center not in (0, 1, 2):
        raise ValueError("invalid central mass window")
    intensity = mass.float() * events.live
    central = path_primary.pool(events.family, intensity * (events.phase == center), events.families)
    score = central.log1p()
    if normalize:
        combined = path_primary.pool(events.family, intensity, events.families)
        score = score - (combined / 3).log1p()
    return path_primary.pool(events.family_candidate, score, positions)


class Observation(nn.Module):
    """Distinct effects of beam settings, process context and ambiguity."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown recurrent evidence treatment")
        self.attributes = nn.Linear(32, 16)
        self.chemistry = nn.Linear(16, 16, bias=False) if arm in ("chemical", "conditional") else None
        self.intensity = nn.Sequential(nn.SiLU(), nn.Linear(16, 1))
        # Keep identical shapes and initial projection for the support control.
        # First 16 acquisition cues, 12 signed assignment descriptors,
        # two projected-observation fields, two candidate support fields.
        scale = torch.tensor(
            [
                1,
                1,
                1,
                1,
                1,
                1,
                0.2,
                0.2,
                0.2,
                0.2,
                0.2,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                0.33,
                1,
                0.5,
                1,
                1,
                1,
                1,
                1,
                0.5,
                1,
                1 / 32,
                1 / 32,
            ]
        )
        if arm != "conditional":
            scale[-2:] = 0
        self.register_buffer("scale", scale)

    def forward(self, events, hidden: Tensor) -> Tensor:
        features = events.features.to(hidden.dtype) * self.scale.to(hidden.dtype)
        code = self.attributes(features)
        if self.chemistry is not None:
            roles = self.chemistry(hidden)
            a, b = events.link.unbind(-1)
            first = path_kernels.gather(roles, a)
            other = path_kernels.gather(roles, b)
            code = code + first + other * events.second[:, None]
        raw = self.intensity(code).squeeze(1).float()
        # A weak event begins near the background, but a well explained
        # observation can receive several times the mass of the background.
        return 0.025 * (6 * (raw / 6).tanh()).exp()


class Reader(scan_marks.Reader):
    primary = path_primary.Reader.primary

    def __init__(self, arm: str):
        super().__init__("quality")
        self.omitted = Observation(arm)
        self.normalize = arm != "direct"

    def rates_and_sites(self, primary, peaks, environment, second):
        """Share the actual endpoint states across retained and omitted marks."""
        b, sides, marks, _, width, n = primary
        state = self.states(sides, environment)
        integral, total, first, _ = self.primary(b, state, width, peaks, marks)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        chain, arc = path_fast.combine_integrals(chain_rate, ring_rate, b, k, len(integral))
        hidden = torch.cat((first, ring))
        rates = torch.cat((chain_rate, ring_rate))
        total = self.secondary_events(total, k, k.link, rates, hidden, second, n)
        return (total, (integral + chain + arc).view(-1, width)), hidden

    def evaluate(self, primary, peaks, environment, second, neighbors, context, events):
        rates, hidden = self.rates_and_sites(primary, peaks, environment, second)
        shift = self.encode(context.to(peaks.dtype))
        base = self.marginal(rates, primary[3], peaks, (neighbors, shift))
        return base, self.omitted(events, hidden)

    def forward(self, primary, peaks, environment, second, neighbors, context, events, *, controls=False):
        base, mass = self.evaluate(primary, peaks, environment, second, neighbors, context, events)

        def at(center):
            delta = compare(events, mass, base.numel(), center=center, normalize=self.normalize)
            return base + delta.view_as(base) * primary[3].clamp_min(1).rsqrt()[:, None]

        if controls:
            return at(0), base, at(1), at(2)
        return at(0)
