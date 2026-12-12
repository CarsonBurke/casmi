"""Learn the degree of independence of redundant routes to an elemental product.

Count equivalent products across first and second cuts. The same rate
correction must apply before posterior assignment and in the unobserved
integral. The mark response may additionally depend on multiplicity.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from casmi.inverse import cleavage, ion_hazard, path_kernels, path_reader, yield_reader
from casmi.inverse.path_primary import pool, read

ARMS = ("root", "exponent", "resolved", "public")


def mixed(mass, area, reliability, scans):
    """Uncertain total activity shared across products. Mark states stay fixed."""
    scale = scans.clamp_min(1).rsqrt()[:, None]
    m = mass.view(*area.shape, -1)
    count = reliability.sum(-1, keepdim=True)
    options = []
    for k, numerator in enumerate((1, 4, 6, 4, 1)):
        multiplier = 2.0 ** (k - 2)
        observations = (torch.log1p(m * multiplier) * reliability[:, None]).sum(-1)
        cost = torch.log1p(area * multiplier) * count
        options.append(observations - cost + math.log(numerator / 16.0))
    return torch.where(area > 0, torch.logsumexp(torch.stack(options), 0) * scale, 0.0)


class Reader(yield_reader.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unregistered opportunity treatment")
        super().__init__("repeat")
        if arm == "root":
            self.register_buffer("power", torch.full((2,), 0.5))
        else:
            self.power = nn.Parameter(torch.zeros(2))
        if arm in ("resolved", "public"):
            self.first_count = nn.Parameter(torch.zeros(cleavage.HIDDEN))
            self.second_count = nn.Parameter(torch.zeros(path_reader.DIM))
        else:
            self.first_count = self.second_count = None

    def exponents(self):
        if not isinstance(self.power, nn.Parameter):
            return self.power
        # Allow superlinear effective counts and complete saturation, while
        # bounding the gain at the most symmetric training molecules.
        return 1.25 * torch.tanh(self.power * 0.8)

    def first(self, b, state, width, peaks, marks, log_count, exponent):
        rows = len(peaks) * width
        logits = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (logits / 3).tanh() - exponent * log_count).exp()
        area = pool(b.candidate, rate.view(-1, 2).sum(1) * b.cut_live, rows)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate.index_select(0, b.edge) * peaks.size(1) + b.hit[:, 0].int()
        source = self.context(state)
        if self.first_count is not None:
            source = source + (log_count[:, None] * self.first_count).to(source.dtype)
        path = self.observation(marks) + path_kernels.gather(source, side)
        scale = read(rate, side) * b.hit_live * 64

        def distribution(hidden):
            values = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return values, pool(key, values, rows * peaks.size(1))

        hidden = F.silu(path)
        mass, total = distribution(hidden)
        assigned = mass / (1 + read(total, key))
        sent = self.send(hidden).float() * assigned[:, None]
        collected = path_kernels.pool(side, sent, len(rate))
        same = path_kernels.gather(collected, side) - sent
        opposite = path_kernels.gather(collected, side ^ 1)
        update = self.receive(torch.cat((same, opposite), dim=-1)).tanh()
        _, value = distribution(F.silu(path + update))
        return value, area

    def rates(self, primary, peaks, environment, second, counts):
        b, sides, marks, _, width, n = primary
        state = self.states(sides, environment)
        first, later = self.exponents().unbind(0)
        single, primary_area = self.first(b, state, width, peaks, marks, counts.primary, first)
        chain = self.first_pair(state)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        beta = path_reader.edge_rates(self.propensity(chain), b.cut_live)
        rho = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        area = primary_area + counts.integral(beta, rho, later)
        rates = torch.cat((beta, rho))
        a, other = k.link.unbind(1)
        route = path_kernels.pair_sum(torch.cat((chain, ring)), k.link)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        if self.second_count is not None:
            mark = mark + (counts.hits[:, None] * self.second_count).to(mark.dtype)
        signal = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = read(rates, a >> 1) * read(rates, other >> 1) * k.hit_live * 64
        weight = amplitude * (5 * (signal * 0.2).tanh() - later * counts.hits).exp()
        mass = pool(k.candidate * n + k.hit[:, 0].int(), weight, single.numel())
        return single + mass, area.view(-1, width)

    def forward(self, primary, peaks, environment, second, neighbors, counts, *, controls=False):
        signal, area = self.rates(primary, peaks, environment, second, counts)
        reliability = self.reliability(peaks, neighbors)
        values = ion_hazard.conditional(signal, area, reliability, primary[3])
        if controls:
            base_mass, base_area = super().rates(primary, peaks, environment, second)
            erased = ion_hazard.conditional(base_mass, base_area, reliability, primary[3])
            return values, erased, mixed(signal, area, reliability, primary[3])
        return values
