"""Joint evidence across products with all single-measurement marginals fixed."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from casmi.inverse import (
    cleavage,
    concerted_marginal,
    conditional_innovation,
    cooperative_cleavage,
    path_kernels,
    path_reader,
    withheld_ion,
)
from casmi.inverse.concerted_marginal import STATES

ARMS = ("bonds", "products")


def allocate(logits: Tensor) -> Tensor:
    """Each path retains its original mean rate across states."""
    return STATES * logits.float().softmax(-1)


def opportunity(left, right, allocation, group, groups, candidate, positions):
    """Ordered off-diagonal sum, with an equal share assigned to each endpoint.

    left and right are proportional as in the like-role chemistry. For every
    pair, averaging the two state shares is therefore equivalent to summing
    the allocation of the initiating endpoint in each of the two directions.
    """
    total = path_kernels.pool(group, right, groups)
    others = path_kernels.gather(total, group) - right
    return path_kernels.pool(candidate, allocation.contiguous(), positions, (left * others).sum(-1))


class Reader(conditional_innovation.Reader):
    """Segment candidate chemistry into co-active fragmentation programs."""

    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("unknown latent allocation")
        super().__init__("scalar")
        self.site = nn.Linear(cleavage.HIDDEN, STATES)
        self.edge = nn.Linear(2 * path_reader.DIM, STATES)
        self.primary_mark = self.secondary_mark = None
        if arm == "products":
            self.primary_mark = nn.Linear(cleavage.HIDDEN, STATES, bias=False)
            self.secondary_mark = nn.Linear(path_reader.DIM, STATES, bias=False)

    def decompose(self, primary, peaks, environment, second):
        b, sides, marks, _, width, n = primary
        count = len(peaks) * width
        state = self.states(sides, environment)
        # Keep the pre-existing post-assignment K1 response, including
        # its site feedback, before reallocating any measured mass.
        f, _, side, first = withheld_ion.Reader.first_events(self, b, state, width, peaks, marks)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        hidden = torch.cat((first, ring))
        a, z = hidden.unflatten(0, (-1, 2)).unbind(1)
        edge = allocate(self.edge(torch.cat(((a + z) * 0.5, (a - z).abs()), 1)))
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        left, right = self.roles(hidden, torch.cat((chain_rate, ring_rate)))
        m = len(chain_rate)
        chain = 0.5 * opportunity(left[:m], right[:m], edge[:m], b.candidate, count, b.candidate, count)
        group = path_reader.group_index(k.ring_candidate, k.group)
        arc = opportunity(left[m:], right[m:], edge[m:], group, len(group), k.ring_candidate, count)
        site_logits = self.site(state).float()
        rate = 0.004375 * (3 * (self.rate(state).flatten().float() / 3).tanh()).exp()
        direct = (allocate(site_logits) * rate[:, None]).view(-1, 2, STATES).sum(1)
        area = path_kernels.pool(b.candidate, direct, count, b.cut_live.float()) + chain + arc

        route = path_kernels.pair_sum(hidden, k.link)
        product = self.product(second.inventory.flatten(1))
        event = F.silu(route + product + self.mark(second.marks))
        logit = self.secondary(event).flatten().float()
        amplitude = cooperative_cleavage.observed(left, right, k.link) * k.hit_live * 64
        mass = amplitude * (5 * (logit * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        two = 0.5 * path_kernels.pair_sum(edge, k.link >> 1)
        if self.primary_mark is None:
            one = path_kernels.gather(allocate(site_logits), side)
        else:
            one = allocate(path_kernels.gather(site_logits, side) + self.primary_mark(f.state).float())
            # Work in log space for the conditional redistribution. All
            # latent shares are positive, up to floating-point underflow.
            two = allocate(two.clamp_min(1e-30).log() + self.secondary_mark(event).float())
        s1 = path_kernels.pool(f.key, one, count * n, f.mass())
        s2 = path_kernels.pool(key, two, count * n, mass)
        return (s1 + s2).view(-1, width, n, STATES), area.view(-1, width, STATES)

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
        if mode == "erased":
            return super().forward(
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
            )
        if mode != "aligned":
            raise ValueError("unknown state intervention")
        primary, second = self.transform(primary, second, graph, mode)
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        mass, area = self.decompose(primary, peaks, environment, second)
        quality = self.encode(context.to(peaks.dtype))
        weight = self.reliability(peaks, (neighbors, quality))
        score = concerted_marginal.evidence(mass, area, weight)
        return score * primary[3].clamp_min(1).rsqrt()[:, None] + gain
