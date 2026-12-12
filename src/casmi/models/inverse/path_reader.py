"""Chemical rate model on one- and two-boundary fragmentation events.

One ion can be explained by a primary product, an internal fragment after
two losses, a ring arc, or background. Only measured assignments are
expanded. The total rate of all physical two-boundary products, observed or
not, is obtained by a linear reduction over the bonds.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import cleavage, ion_hazard
from casmi.inverse.cleavage_two_pack import Batch

ARMS = ("independent", "coupled")
DIM = 16


class Second(NamedTuple):
    batch: Batch
    roots: Tensor
    environment: Tensor
    inventory: Tensor
    marks: Tensor


def group_index(candidate: Tensor, local: Tensor) -> Tensor:
    """Contiguous classes, keeping identical local IDs on different graphs apart."""
    start = (candidate[1:] != candidate[:-1]) | (local[1:] != local[:-1])
    return F.pad(start.int().cumsum(0, dtype=torch.int32), (1, 0))[: len(candidate)]


def pair_integral(rate: Tensor, candidate: Tensor, group: Tensor, groups: int, positions: int) -> Tensor:
    """Sum r_i r_j for distinct directed pairs with a shared group.

    Excluding the diagonal before the final accumulation avoids subtracting
    two large squared terms and gives exactly zero for singleton groups.
    """
    total = cleavage.pool(group, rate, groups)
    return cleavage.pool(candidate, rate * (total[group] - rate), positions)


def combine_integrals(first: Tensor, second: Tensor, k1, k2, positions: int):
    # One retained central fragment in a tree, two arcs around a cycle.
    chain = pair_integral(first, k1.candidate, k1.candidate, positions, positions) * 0.5
    group = group_index(k2.ring_candidate, k2.group)
    ring = pair_integral(second, k2.ring_candidate, group, len(group), positions)
    return chain, ring


def edge_rates(log_rate: Tensor, mask: Tensor) -> Tensor:
    # Each endpoint pair has one unordered propensity. Direction and
    # hydrogen exchange are properties of the observed product.
    return 0.020 * (1.8 * (log_rate.float().view(-1, 2).mean(1) / 1.8).tanh()).exp() * mask


class Reader(ion_hazard.Reader):
    """A common assignment partition, with optional propagation across steps."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown path model")
        super().__init__("environment")
        self.coupled = arm == "coupled"
        self.first_pair = nn.Linear(cleavage.HIDDEN, DIM)
        self.ring_root = nn.Linear(16 + 32, 2 * DIM)
        self.propensity = nn.Linear(DIM, 1)
        self.product = nn.Linear(32, DIM)
        self.mark = nn.Linear(32, DIM, bias=False)
        self.secondary = nn.Linear(DIM, 1)
        if self.coupled:
            self.inherited = nn.Linear(2 * cleavage.MESSAGE, DIM, bias=False)
            nn.init.zeros_(self.inherited.weight)

    def primary(self, batch, state, width, peaks, marks):
        b = batch
        count = len(peaks) * width
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        per_bond = rate.view(-1, 2).sum(1) * b.cut_live
        integral = cleavage.pool(b.candidate, per_bond, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate[b.edge] * peaks.size(1) + b.hit[:, 0].int()
        path = self.observation(marks) + self.context(state)[side]
        scale = rate[side] * b.hit_live * 64

        def weights(hidden):
            val = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return val, cleavage.pool(key, val, count * peaks.size(1))

        hidden = F.silu(path)
        mass, visible = weights(hidden)
        assigned = mass / (1 + visible[key])
        sent = self.send(hidden).float() * assigned[:, None]
        pooled = cleavage.pool(side, sent, len(rate))
        msg = torch.cat((pooled[side] - sent, pooled[side ^ 1]), -1)
        _, total = weights(F.silu(path + self.receive(msg).tanh()))
        edge = self.first_pair(state)
        if self.coupled:
            # Messages for the two possible retained orientations remain
            # distinct. No first cleavage exists for a connected ring.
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
        # Factor rates from chemical states before observing the primary
        # products. Posterior feedback acts on the measured marks alone.
        chain_rate = edge_rates(self.propensity(first), b.cut_live)
        ring_rate = edge_rates(self.propensity(ring), k.ring_live)
        if remove == "chain":
            chain_rate = torch.zeros_like(chain_rate)
        if remove == "ring":
            ring_rate = torch.zeros_like(ring_rate)
        chain, arc = combine_integrals(chain_rate, ring_rate, b, k, len(integral))
        integral = integral + chain + arc
        rates = torch.cat((chain_rate, ring_rate))
        hidden = torch.cat((first if message is None else first + message, ring))
        link = k.link ^ 1 if flip else k.link
        a, bond = link.unbind(1)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        route = hidden[a] + hidden[bond]
        signal = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = rates[a >> 1] * rates[bond >> 1] * k.hit_live * 64
        mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        total = total.index_add(0, key, mass)
        return ion_hazard.conditional(total, integral.view(-1, width), weight, scan)
