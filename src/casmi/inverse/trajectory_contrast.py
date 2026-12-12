"""Site-conditioned mark likelihood inside groups sharing measured assignments.

The original chemical likelihood remains the parent measure for every class.
Only the log change conditional on an observed ion has a separate readout.
All rates and latent chemical features belong to one network.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import (
    cooperative_cleavage,
    ion_hazard,
    path_kernels,
    path_primary,
    path_reader,
    scan_marks,
    trajectory_shift,
)
from casmi.inverse.trajectory_contrast_classes import ARMS

WIDTH = path_reader.DIM


def perturbation(route: Tensor, query: Tensor) -> Tensor:
    """A bounded multiplicative shift. Return exp(r)-1 for exact zero at initialization."""
    inner = (route * query).sum(-1, dtype=torch.float32)
    return (3 * (inner * (1 / (3 * WIDTH**0.5))).tanh()).expm1()


def effect(total, correction, weight, scans):
    """Stable log[(1+shifted)/(1+base)] on each measured ion."""
    ratio = correction / (1 + total)
    return (ratio.log1p().view(len(scans), -1, weight.size(1)) * weight[:, None, :]).sum(
        -1
    ) * scans.clamp_min(1).rsqrt()[:, None]


class Reader(trajectory_shift.Reader):
    """Two nested support choices use identical architecture and initialization."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unexpected assignment group")
        super().__init__("six")
        self.key = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 2 * WIDTH, bias=False))
        nn.init.zeros_(self.key[-1].weight)

    def first(self, primary, peaks, environment):
        """Preserve the primary route amplitudes alongside their first moment."""
        b, sides, marks, _, width, n = primary
        state = self.states(sides, environment)
        count = len(peaks) * width
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        per_bond = rate.view(-1, 2).sum(1) * b.cut_live
        integral = path_primary.pool(b.candidate, per_bond, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate.index_select(0, b.edge) * n + b.hit[:, 0].int()
        path = self.observation(marks) + path_kernels.gather(self.context(state), side)
        scale = path_primary.read(rate, side) * b.hit_live * 64

        def weights(hidden):
            val = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return val, path_primary.pool(key, val, count * n)

        hidden = F.silu(path)
        first_mass, visible = weights(hidden)
        assigned = first_mass / (1 + path_primary.read(visible, key))
        sent = self.send(hidden).float() * assigned[:, None]
        pooled = path_kernels.pool(side, sent, len(rate))
        same = path_kernels.gather(pooled, side) - sent
        opposite = path_kernels.gather(pooled, side ^ 1)
        message = torch.cat((same, opposite), -1)
        mass, total = weights(F.silu(path + self.receive(message).tanh()))
        return integral, total, self.first_pair(state), (side, key, mass)

    def components(self, primary, peaks, environment, second):
        """Sum intensities for all explanations before forming any conditional contrast."""
        b, _, _, _, width, n = primary
        integral, total, first, (side, key, mass) = self.first(primary, peaks, environment)
        positions = len(integral)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        hidden = torch.cat((first, ring))
        chain_rate = path_reader.edge_rates(self.propensity(first), b.cut_live)
        ring_rate = path_reader.edge_rates(self.propensity(ring), k.ring_live)
        left, right = self.roles(hidden, torch.cat((chain_rate, ring_rate)))
        m = len(chain_rate)
        chain = 0.5 * cooperative_cleavage.opportunity(
            left[:m], right[:m], b.candidate, positions, b.candidate, positions
        )
        group = path_reader.group_index(k.ring_candidate, k.group)
        arc = cooperative_cleavage.opportunity(
            left[m:], right[m:], group, len(group), k.ring_candidate, positions
        )
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        route = path_kernels.pair_sum(hidden, k.link)
        chemistry = route + product
        signal = self.secondary(F.silu(chemistry + mark)).squeeze(1).float()
        amplitude = cooperative_cleavage.observed(left, right, k.link) * k.hit_live * 64
        second_mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
        address = k.candidate * n + k.hit[:, 0].int()
        assigned = total.index_add(0, address, second_mass)
        integral = (integral + chain + arc).view(-1, width)
        first_route = path_kernels.gather(first, side)
        return (assigned, integral), ((key, mass, first_route), (address, second_mass, chemistry))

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
        reverse=False,
    ):
        primary, second = self.transform(primary, second, graph, "aligned")
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        (total, integral), explanations = self.components(primary, peaks, environment, second)
        weight = self.reliability(peaks, (neighbors, self.encode(context.to(peaks.dtype))))
        scans, width, n = primary[3:]
        original = ion_hazard.conditional(total, integral, weight, scans) + gain
        source = torch.cat((context, neighbors, ion_hazard.exposure_features(peaks)), -1)
        query = self.key(source)

        # Site features see the proper route under every intervention.
        def shift(keys):
            adjustment = None
            for (index, mass, chemical), field in zip(explanations, keys.chunk(2, -1), strict=True):
                location = (index // (width * n)) * n + index % n
                measured = path_kernels.gather(field.flatten(0, 1).contiguous(), location)
                value = mass * perturbation(chemical, measured)
                term = path_primary.pool(index, value, len(total))
                adjustment = term if adjustment is None else adjustment + term
            return effect(total, adjustment, weight, scans)

        output = (original, shift(query))
        if reverse:
            output = (*output, shift(scan_marks.reverse(peaks, query)))
        return torch.stack(output)
