"""Weight-compatible directed path reader with row-wise adjoints.

The released path_reader module is immutable. Keep its state and nonlinear
operations verbatim. Only change differentiable indexing. The supported
parameter names and all ablation semantics are identical to that release.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from casmi.inverse import cleavage, ion_hazard, path_reader
from casmi.inverse.path_ops import gather, pair_sum, pool


def pair_integral(rate: Tensor, candidate: Tensor, group: Tensor, groups: int, positions: int) -> Tensor:
    total = pool(group, rate, groups)
    return pool(candidate, rate * (gather(total, group) - rate), positions)


def combine_integrals(first: Tensor, second: Tensor, k1, k2, positions: int):
    chain = pair_integral(first, k1.candidate, k1.candidate, positions, positions) * 0.5
    group = path_reader.group_index(k2.ring_candidate, k2.group)
    ring = pair_integral(second, k2.ring_candidate, group, len(group), positions)
    return chain, ring


class Reader(path_reader.Reader):
    def primary(self, batch, state, width, peaks, marks):
        b = batch
        count = len(peaks) * width
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        per_bond = rate.view(-1, 2).sum(1) * b.cut_live
        integral = pool(b.candidate, per_bond, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = gather(b.candidate, b.edge) * peaks.size(1) + b.hit[:, 0].int()
        path = self.observation(marks) + gather(self.context(state), side)
        scale = gather(rate, side) * b.hit_live * 64

        def weights(hidden):
            val = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return val, pool(key, val, count * peaks.size(1))

        hidden = F.silu(path)
        mass, visible = weights(hidden)
        assigned = mass / (1 + gather(visible, key))
        sent = self.send(hidden).float() * assigned[:, None]
        pooled = pool(side, sent, len(rate))
        msg = torch.cat((gather(pooled, side) - sent, gather(pooled, side ^ 1)), -1)
        _, total = weights(F.silu(path + self.receive(msg).tanh()))
        edge = self.first_pair(state)
        if self.coupled:
            inherited = torch.cat((pooled, pooled.view(-1, 2, cleavage.MESSAGE).flip(1).flatten(0, 1)), 1)
            inherited = self.inherited(inherited).tanh()
        else:
            inherited = None
        return integral, total, edge, inherited

    def forward(self, primary, peaks, environment, second, *, remove=None, flip=False):
        if remove not in (None, "chain", "ring", "all"):
            raise ValueError("unknown secondary channel")
        b, sides, marks, scan, width, n = primary
        state = self.states(sides, environment)
        integral, total, first, message = self.primary(b, state, width, peaks, marks)
        weight = self.exposure(peaks)
        if remove == "all":
            return ion_hazard.conditional(total, integral.view(-1, width), weight, scan)

        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        if remove == "chain":
            chain_rate = torch.zeros_like(chain_rate)
        if remove == "ring":
            ring_rate = torch.zeros_like(ring_rate)
        chain, arc = combine_integrals(chain_rate, ring_rate, b, k, len(integral))
        integral = integral + chain + arc
        rates = torch.cat((chain_rate, ring_rate))
        hidden = torch.cat((first if message is None else first + message, ring))
        link = k.link ^ 1 if flip else k.link
        total = self.secondary_events(total, k, link, rates, hidden, second, n)
        return ion_hazard.conditional(total, integral.view(-1, width), weight, scan)

    def secondary_events(self, total, k, link, rates, hidden, second, n):
        a, bond = link.unbind(1)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        route = pair_sum(hidden, link)
        signal = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = gather(rates, a >> 1) * gather(rates, bond >> 1) * k.hit_live * 64
        mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        return total.index_add(0, key, mass)
