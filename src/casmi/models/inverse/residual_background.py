"""Compete the measured mass of every observed ion with explicit clutter.

Physical route rates see coarse assignments and retain the precursor
deviation. The conditional product error enters once through an explicit
density. Routes producing the same measured outcome share a likelihood
ratio, so summing their physical rates commutes with scoring the ion. In
the alternative background each distinct mass enters only once.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import (
    ion_hazard,
    path_fast,
    path_kernels,
    path_primary,
    path_reader,
    yield_reader,
)
from casmi.inverse import (
    residual_density_cuda as density,
)

ARMS = ("flat", "chemistry")


def coefficients(logits: Tensor):
    """Four fitted t2 weights plus diffuse probability and a clutter fraction."""
    x = logits.float().reshape(-1, 6)
    # At least 1% diffuse response outside any resolved precision mode,
    # preserving support and a finite denominator at every accepted mass.
    p = 0.99 * x[:, :5].softmax(1)[:, :4]
    q = x[:, 5:].sigmoid()
    return torch.cat((p, p * q), 1)


class Reader(yield_reader.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown residual background")
        super().__init__("repeat")
        self.chemistry = arm == "chemistry"
        self.coverage = None
        self.precision = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 6))
        nn.init.zeros_(self.precision[-1].weight)
        nn.init.zeros_(self.precision[-1].bias)
        keep = torch.ones(32, dtype=torch.bool)
        keep[24:28] = False
        keep[30:] = False
        self.register_buffer("coarse", keep, persistent=False)

    def ratios(self, one, two, peaks, width, neighbors=None):
        if neighbors is None:
            neighbors = yield_reader.coincidences(peaks).bfloat16()
        x = torch.cat((ion_hazard.exposure_features(peaks), neighbors.float()), -1)
        prior = coefficients(self.precision(x))
        support = density.support(one, two, peaks, width)
        weights = density.relative(support, prior, self.chemistry)
        return weights.split((len(one.hit), len(two.hit)))

    def primary_rates(self, b, state, width, peaks, marks, ratio):
        """The same K1 feedback with the observed mass in both posterior passes."""
        count = len(peaks) * width
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        integral = path_primary.pool(b.candidate, rate.view(-1, 2).sum(1) * b.cut_live, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate.index_select(0, b.edge) * peaks.size(1) + b.hit[:, 0].int()
        path = self.observation(marks * self.coarse) + path_kernels.gather(self.context(state), side)
        scale = path_primary.read(rate, side) * b.hit_live * 64 * ratio

        def distribution(hidden):
            val = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return val, path_primary.pool(key, val, count * peaks.size(1))

        hidden = F.silu(path)
        mass, visible = distribution(hidden)
        belief = mass / (1 + path_primary.read(visible, key))
        sent = self.send(hidden).float() * belief[:, None]
        pooled = path_kernels.pool(side, sent, len(rate))
        same = path_kernels.gather(pooled, side) - sent
        opposite = path_kernels.gather(pooled, side ^ 1)
        feedback = self.receive(torch.cat((same, opposite), -1)).tanh()
        _, total = distribution(F.silu(path + feedback))
        return integral, total, self.first_pair(state)

    def rates(self, primary, peaks, environment, second, neighbors=None):
        b, sides, marks, _, width, n = primary
        k = second.batch
        one, two = self.ratios(b, k, peaks, width, neighbors)
        state = self.states(sides, environment)
        integral, total, first = self.primary_rates(b, state, width, peaks, marks, one)
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        chain, arc = path_fast.combine_integrals(chain_rate, ring_rate, b, k, len(integral))
        rates = torch.cat((chain_rate, ring_rate))
        link = k.link
        left, right = link.unbind(1)
        route = path_kernels.pair_sum(torch.cat((first, ring)), link)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks * self.coarse)
        signal = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = (
            path_primary.read(rates, left >> 1) * path_primary.read(rates, right >> 1) * k.hit_live * 64
        )
        mass = amplitude * two * (5 * (signal * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        return total.index_add(0, key, mass), (integral + chain + arc).view(-1, width)

    def forward(self, primary, peaks, environment, second, neighbors):
        rates = self.rates(primary, peaks, environment, second, neighbors)
        return self.marginal(rates, primary[3], peaks, neighbors)
