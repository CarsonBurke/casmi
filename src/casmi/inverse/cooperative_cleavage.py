"""Complementary roles for the two endpoints of a fragmentation path.

Only observed paths need a pairwise lookup. Every absent path is charged
by a first moment over bond roles followed by subtraction of the diagonal.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import (
    conditional_cleavage,
    path_fast,
    path_kernels,
    path_primary,
    path_reader,
    trajectory_site,
)

ARMS = ("geometry", "affinity", "like", "mark")
DIM = 8


def opportunity(
    left: Tensor, right: Tensor, group: Tensor, groups: int, candidate: Tensor, positions: int
) -> Tensor:
    """Ordered off-diagonal sum for each candidate. Roles already include r."""
    aggregate = path_kernels.pool(group, right, groups)
    other = path_kernels.gather(aggregate, group) - right
    terms = (left * other).sum(-1)
    return path_primary.pool(candidate, terms, positions)


def observed(left: Tensor, right: Tensor, link: Tensor) -> Tensor:
    """Symmetrize the two possible initiating roles, keeping one intensity."""
    both = torch.cat((left, right), dim=-1)
    a, b = (link >> 1).unbind(-1)
    x = path_kernels.gather(both, a)
    y = path_kernels.gather(both, b)
    f, g = y.chunk(2, -1)
    return 0.5 * (x * torch.cat((g, f), -1)).sum(-1)


class Roles(nn.Module):
    """Edge representation is independent of which side was serialized first."""

    def __init__(self, like=False):
        super().__init__()
        self.first = nn.Linear(2 * path_reader.DIM, DIM)
        self.next = None if like else nn.Linear(2 * path_reader.DIM, DIM)
        if self.next is not None:
            nn.init.zeros_(self.next.weight)
            nn.init.zeros_(self.next.bias)

    def forward(self, hidden: Tensor, rates: Tensor) -> tuple[Tensor, Tensor]:
        a, b = hidden.unflatten(0, (-1, 2)).unbind(1)
        features = torch.cat(((a + b) * 0.5, (a - b).abs()), -1)
        first = self.first(features).float().softmax(-1)
        last = first if self.next is None else self.next(features).float().softmax(-1)
        scale = rates.unsqueeze(-1)
        return (DIM * first) * scale, last * scale


class Reader(conditional_cleavage.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown pair propensity")
        super().__init__("factor")
        self.graph = trajectory_site.Propagation()
        self.directed = nn.Linear(trajectory_site.WIDTH, 32, bias=False)
        self.arc = nn.Linear(trajectory_site.WIDTH, 16, bias=False)
        self.segment = nn.Linear(16, 32, bias=False)
        for layer in (self.directed, self.arc, self.segment):
            nn.init.zeros_(layer.weight)
        self.roles = None if arm == "geometry" else Roles(arm == "like")
        self.charge = arm != "mark"

    def transform(self, primary, second, graph, mode):
        if mode == "local":
            return primary, second
        width = 2 * len(primary[0].cut)
        rings = 2 * len(second.batch.ring)
        state = self.graph(graph)
        direct = self.directed(state[:width]).view_as(primary[1])
        arc = self.arc(state[width : width + rings]).view_as(second.roots)
        marks = second.marks if mode == "no_span" else second.marks + self.segment(graph.span)
        return (
            (primary[0], primary[1] + direct, *primary[2:]),
            second._replace(roots=second.roots + arc, marks=marks),
        )

    def joint_rates(self, primary, peaks, environment, second):
        """All K1 and K2 routes share a single marked point process."""
        b, sides, marks, _, width, n = primary
        state = self.states(sides, environment)
        integral, total, first, _ = self.primary(b, state, width, peaks, marks)
        positions = len(integral)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        hidden = torch.cat((first, ring))
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        left, right = self.roles(hidden, torch.cat((chain_rate, ring_rate)))
        if self.charge:
            m = len(chain_rate)
            chain = 0.5 * opportunity(left[:m], right[:m], b.candidate, positions, b.candidate, positions)
            group = path_reader.group_index(k.ring_candidate, k.group)
            arc = opportunity(left[m:], right[m:], group, len(group), k.ring_candidate, positions)
        else:
            chain, arc = path_fast.combine_integrals(chain_rate, ring_rate, b, k, positions)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        route = path_kernels.pair_sum(hidden, k.link)
        signal = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = observed(left, right, k.link) * k.hit_live * 64
        mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        return total.index_add(0, key, mass), (integral + chain + arc).view(-1, width)

    def forward(
        self,
        primary,
        peaks,
        environment,
        second,
        neighbors,
        context,
        marks,
        exposure,
        count,
        graph,
        *,
        mode="aligned",
    ):
        if mode not in ("aligned", "independent", "local", "no_span"):
            raise ValueError("unregistered chemistry control")
        primary, second = self.transform(primary, second, graph, mode)
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        compute = self.rates if self.roles is None or mode == "independent" else self.joint_rates
        intensity = compute(primary, peaks, environment, second)
        quality = self.encode(context.to(peaks.dtype))
        return self.marginal(intensity, primary[3], peaks, (neighbors, quality)) + gain
