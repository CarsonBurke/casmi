"""Allocate an acquisition's observed power once, conditional on product locations.

At each observed position, combine foreground yields using detached probabilities
of the explanatory routes, with a unit-yield background. Every candidate sees
the same set of observed products, even when none of its cuts matches. Within
each scan the power observation is a distribution over these positions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import (
    cleavage,
    ion_hazard,
    path_fast,
    path_kernels,
    path_primary,
    path_reader,
    yield_reader,
)

ARMS = ("erased", "allocated", "assisted")


def erase(primary, peaks, environment, second, neighbors):
    """Remove all explicit abundance paths before inferring routes or reliability."""

    def blank(x, i, j):
        out = x.clone()
        out[..., i:j] = 0
        return out

    primary = (*primary[:2], blank(primary[2], 10, 13), *primary[3:])
    second = second._replace(marks=blank(second.marks, 10, 13))
    empty = blank(neighbors, 4, 6)
    empty[..., 15] = 0
    return primary, blank(peaks, 3, 5), environment, second, empty


def rotate(peaks: Tensor, valid: Tensor, same_scan: Tensor, power: Tensor) -> Tensor:
    """Cycle values in mass order inside each physical scan and 100 Da interval."""
    mz = peaks[..., 0]
    same = (mz / 100).floor()
    same = same_scan & (same[:, :, None] == same[:, None, :]) & valid[:, None, :]
    order = mz.argsort(dim=1, stable=True)
    rank = order.argsort(dim=1)
    n = mz.size(1)
    step = (rank[:, None, :] - rank[:, :, None] - 1) % n
    source = step.masked_fill(~same, n).argmin(-1)
    return torch.where(valid, power.gather(1, source), 0)


class Allocation:
    """Per-acquisition sufficient statistics shared by all physical candidates."""

    def __init__(self, peaks: Tensor, scans: Tensor, *, controls=False):
        measured = (peaks[..., 2] > 0) & (peaks[..., 1] > 1)
        positions = torch.arange(peaks.size(1), device=peaks.device)
        ordinal = peaks[..., 5]
        same = ordinal[:, :, None] == ordinal[:, None, :]
        # IDs express equivalence only. Compress to the first position in a scan.
        self.key = torch.where(same, positions, peaks.size(1)).amin(-1)
        valid = measured.float()
        count = torch.zeros_like(valid).scatter_add_(1, self.key, valid)
        self.scale = torch.where(count >= 2, count, 0).sqrt() * scans.clamp_min(1).rsqrt()[:, None]
        self.measured = valid
        self.count = count.clamp_min(1)
        root = peaks[..., 3].float().clamp_min(0).sqrt() * valid
        denom = torch.zeros_like(root).scatter_add_(1, self.key, root)
        self.scale = self.scale.masked_fill(denom <= 0, 0)
        weight = (self.scale / denom.clamp_min(1e-20)).gather(1, self.key)
        self.observed = root * weight
        if controls:
            self.rotated = rotate(peaks, measured, same, root) * weight
            self.uniform = (self.scale / self.count).gather(1, self.key) * valid

    def score(self, change: Tensor, *, controls=False):
        """Score against uniform after normalizing within each measured scan.

        change is the per-peak predicted yield minus one. Use this centering
        so zero-initialized yield projections are exactly neutral.
        """
        delta = change * self.measured[:, None]
        z = torch.zeros_like(delta).scatter_add_(2, self.key[:, None].expand_as(delta), delta)
        normalizer = ((z / self.count[:, None]).log1p() * self.scale[:, None]).sum(2)
        value = delta.log1p()
        weighted = (value * self.observed[:, None]).sum(2)
        answer = weighted - normalizer
        if not controls:
            return answer
        centered = weighted - (value * self.uniform[:, None]).sum(2)
        rotated = (value * self.rotated[:, None]).sum(2) - normalizer
        return answer, centered, rotated


def yield_change(layer, context, mass, key, observations):
    """Sum over origins before scoring any peak. The posterior has no power gradient."""
    log_ratio = layer(context).squeeze(1).float()
    change = (3 * (log_ratio / 3).tanh()).expm1()
    return path_primary.pool(key, mass.detach() * change, observations)


class Reader(yield_reader.Reader):
    """The 39845 route partition plus a separate conditional power observation."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown power arm")
        super().__init__("repeat")
        self.predict = arm != "erased"
        if self.predict:
            self.single = nn.Linear(cleavage.HIDDEN, 1)
            self.pair = nn.Linear(path_reader.DIM, 1)
            for layer in (self.single, self.pair):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def first_events(self, b, state, count, n, marks):
        """Return the final marked route states alongside the original hazard."""
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        area = path_primary.pool(b.candidate, rate.view(-1, 2).sum(1) * b.cut_live, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate.index_select(0, b.edge) * n + b.hit[:, 0].int()
        path = self.observation(marks) + path_kernels.gather(self.context(state), side)
        scale = path_primary.read(rate, side) * b.hit_live * 64

        def rates(hidden):
            mass = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return mass, path_primary.pool(key, mass, count * n)

        hidden = F.silu(path)
        mass, visible = rates(hidden)
        sent = self.send(hidden).float() * (mass / (1 + path_primary.read(visible, key)))[:, None]
        pooled = path_kernels.pool(side, sent, len(rate))
        msg = torch.cat((path_kernels.gather(pooled, side) - sent, path_kernels.gather(pooled, side ^ 1)), -1)
        hidden = F.silu(path + self.receive(msg).tanh())
        mass, total = rates(hidden)
        change = yield_change(self.single, hidden, mass, key, count * n) if self.predict else None
        return area, total, change

    def fields(self, primary, peaks, environment, second, neighbors):
        """Expected foreground odds and yield changes. Inputs here are already erased."""
        b, sides, marks, scans, width, n = primary
        state = self.states(sides, environment)
        area, total, change = self.first_events(b, state, len(peaks) * width, n, marks)
        k = second.batch
        first = self.first_pair(state)
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        chain, arc = path_fast.combine_integrals(chain_rate, ring_rate, b, k, len(area))
        edge = torch.cat((chain_rate, ring_rate))
        a, c = k.link.unbind(1)
        path = path_kernels.pair_sum(torch.cat((first, ring)), k.link)
        hidden = F.silu(path + self.product(second.inventory.flatten(1)) + self.mark(second.marks))
        gain = self.secondary(hidden).squeeze(1).float()
        scale = path_primary.read(edge, a >> 1) * path_primary.read(edge, c >> 1) * k.hit_live * 64
        mass = scale * (5 * (gain * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        total = total + path_primary.pool(key, mass, len(total))
        integral = (area + chain + arc).view(-1, width)
        base = ion_hazard.conditional(total, integral, self.reliability(peaks, neighbors), scans)
        if self.predict:
            change = change + yield_change(self.pair, hidden, mass, key, len(total))
            change = (change / (1 + total.detach())).reshape(*base.shape, n)
        return base, change

    def response(self, args, allocation, *, controls=False):
        base, change = self.fields(*args)
        if change is None:
            if controls:
                raise ValueError("no conditional term to intervene on")
            return base, torch.zeros_like(base)
        if controls:
            power, centered, rotated = allocation.score(change, controls=True)
            return base + power, base, base + centered, base + rotated
        power = allocation.score(change)
        return base + power, power

    def forward(self, primary, peaks, environment, second, neighbors):
        args = erase(primary, peaks, environment, second, neighbors)
        allocation = Allocation(peaks, primary[3]) if self.predict else None
        return self.response(args, allocation)[0]
