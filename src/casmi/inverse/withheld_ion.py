"""Triangular posterior messages through the boundaries shared by two products.

For a recipient observation p, sum posterior-weighted sender messages u_j
times f(peak_j) - f(p). Every origin of p therefore contributes zero to
its own direct update, even if a single peak has hundreds of assignments.
Two moments per endpoint suffice, without explicit pairs of observations.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import cleavage, ion_hazard, path_fast, path_kernels, path_reader, yield_reader
from casmi.inverse.path_primary import pool, read

ARMS = ("global_pool", "topology", "sharp", "smooth")
WIDTH = 8


class Events(NamedTuple):
    key: Tensor
    scale: Tensor
    state: Tensor
    logit: Tensor

    def mass(self, shift=0.0):
        return self.scale * (5 * ((self.logit + shift) * 0.2).tanh()).exp()


def collect(content: Tensor, point: Tensor, weight: Tensor) -> Tensor:
    """Pack the zeroth and first moments, once for each originating assignment."""
    msg = content.float() * weight[:, None]
    return torch.cat((msg, msg * point.float()), 1)


def centered(moments: Tensor, point: Tensor) -> Tensor:
    base, mixed = moments.chunk(2, -1)
    return mixed - base * point.float()


def route(m1: Tensor, m2: Tensor, side: Tensor, link: Tensor, size: int):
    """The same K2 event touches two distinct directed cut sides."""
    left, right = link.unbind(1)
    out = path_kernels.pool(side, m1, size)
    return out + path_kernels.pool(left, m2, size) + path_kernels.pool(right, m2, size)


def interactions(sums: Tensor, index: Tensor, point: Tensor) -> Tensor:
    """Same-orientation and opposite-orientation evidence remain distinguishable."""
    op = path_kernels.gather if index.ndim == 1 else path_kernels.pair_sum
    same = centered(op(sums, index), point)
    opposite = centered(op(sums, index ^ 1), point)
    return torch.cat((same, opposite), dim=-1)


def peak_id(key, peaks, width):
    """A packed event belongs to one physical observation and one candidate."""
    return key // (peaks * width) * peaks + key % peaks


class Exchange(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.direction = nn.Linear(hidden, 3 * WIDTH)
        with torch.no_grad():
            self.direction.weight[WIDTH:].zero_()
            self.direction.bias[WIDTH:].zero_()

    def forward(self, events, value, denom, position, n, width):
        signal = self.direction(events.state).tanh()
        send, gate = signal.split((WIDTH, 2 * WIDTH), dim=1)
        point = path_kernels.gather(position, peak_id(events.key, n, width))
        probability = value / read(denom, events.key)
        return collect(send, point, probability), point, gate


class Reader(yield_reader.Reader):
    """One shared update on the hypotheses of the independently priced reader."""

    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("unknown assignment model")
        super().__init__("repeat")
        self.shared = arm == "global_pool"
        self.position = nn.Linear(32, WIDTH, bias=False)
        self.primary_exchange = Exchange(cleavage.HIDDEN)
        self.secondary_exchange = Exchange(path_reader.DIM)

    def first_events(self, b, state, width, peaks, marks):
        """Retain each baseline K1 decision until the additional exchange is complete."""
        count = len(peaks) * width
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        per_bond = rate.view(-1, 2).sum(1) * b.cut_live
        integral = pool(b.candidate, per_bond, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate.index_select(0, b.edge) * peaks.size(1) + b.hit[:, 0].int()
        path = self.observation(marks) + path_kernels.gather(self.context(state), side)
        scale = read(rate, side) * b.hit_live * 64
        hidden = F.silu(path)
        first = Events(key, scale, hidden, self.event(hidden).squeeze(1).float())
        mass = first.mass()
        visible = pool(key, mass, count * peaks.size(1))
        assigned = mass / (1 + read(visible, key))
        sent = self.send(hidden).float() * assigned[:, None]
        pooled = path_kernels.pool(side, sent, len(rate))
        same = path_kernels.gather(pooled, side) - sent
        opposite = path_kernels.gather(pooled, side ^ 1)
        hidden = F.silu(path + self.receive(torch.cat((same, opposite), dim=-1)).tanh())
        events = Events(key, scale, hidden, self.event(hidden).squeeze(1).float())
        return events, integral, side, self.first_pair(state)

    def second_events(self, b, first, second, n, rows):
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        chain, arc = path_fast.combine_integrals(chain_rate, ring_rate, b, k, rows)
        rates = torch.cat((chain_rate, ring_rate))
        hidden = torch.cat((first, ring))
        a, bond = k.link.unbind(1)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        route_state = path_kernels.pair_sum(hidden, k.link)
        state = F.silu(route_state + product + mark)
        scale = read(rates, a >> 1) * read(rates, bond >> 1) * k.hit_live * 64
        key = k.candidate * n + k.hit[:, 0].int()
        events = Events(key, scale, state, self.secondary(state).squeeze(1).float())
        return events, chain, arc, len(hidden)

    def transfer(self, owner_count, width, n, f, s, site, link, count, context):
        """Update only after resolving competition, including background, at each peak."""
        rows = owner_count * width
        vm1, vm2 = f.mass(), s.mass()
        total = pool(f.key, vm1, rows * n) + pool(s.key, vm2, rows * n)
        denom = 1 + total
        m1, p1, g1 = self.primary_exchange(f, vm1, denom, context, n, width)
        m2, p2, g2 = self.secondary_exchange(s, vm2, denom, context, n, width)
        if self.shared:
            i, j = f.key // n, s.key // n
            k1 = path_kernels.pool(i, m1, rows)
            k2 = path_kernels.pool(j, m2, rows)

            def global_message(address, point):
                a = centered(path_kernels.gather(k1, address), point)
                b = centered(path_kernels.gather(k2, address), point)
                return torch.cat((a, b), dim=1)

            fresh1, fresh2 = global_message(i, p1), global_message(j, p2)
        else:
            sums = route(m1, m2, site, link, count)
            fresh1, fresh2 = interactions(sums, site, p1), interactions(sums, link, p2)

        # asinh keeps the nearly linear response of weak support while
        # compressing the tail of repeated products at a common site.
        shift1 = (fresh1.asinh() * g1.float()).sum(1)
        shift2 = (fresh2.asinh() * g2.float()).sum(1)
        revised = pool(f.key, f.mass(shift1), rows * n) + pool(s.key, s.mass(shift2), rows * n)
        return revised, total

    def forward(self, primary, peaks, environment, second, neighbors, *, controls=False):
        b, sides, marks, scan, width, n = primary
        state = self.states(sides, environment)
        f, integral, site, first = self.first_events(b, state, width, peaks, marks)
        s, chain, arc, count = self.second_events(b, first, second, n, len(integral))
        observed = torch.cat((ion_hazard.exposure_features(peaks), neighbors.float()), dim=-1)
        context = self.position(observed).tanh().flatten(0, 1)
        mass, erased = self.transfer(len(peaks), width, n, f, s, site, second.batch.link, count, context)
        area = (integral + chain + arc).view(-1, width)
        reliability = self.reliability(peaks, neighbors)
        result = ion_hazard.conditional(mass, area, reliability, scan)
        if controls:
            return result, ion_hazard.conditional(erased, area, reliability, scan)
        return result
