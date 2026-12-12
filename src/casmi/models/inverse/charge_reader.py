from __future__ import annotations

import torch
from torch import Tensor, nn

from casmi.models.inverse import charge_flux, conditional_innovation, path_kernels, trajectory_site

ARMS = ("endpoint", "flux")
CONTROLS = ("unbound", "uniform", "displaced")
D = charge_flux.HEADS


def transport(marks: Tensor) -> Tensor:
    return torch.cat((marks[:, :4], marks[:, 13:17], marks[:, 18:24]), 1)


def enrichment(centered: Tensor, binding: Tensor, fraction: Tensor, atoms: Tensor) -> Tensor:
    n = atoms.float().unsqueeze(-1)
    m = (fraction.float().unsqueeze(-1) * n).round()
    quantity = binding.float().sigmoid() * centered.float() * n
    ratios = torch.cat((quantity / m.clamp_min(1), -quantity / (n - m).clamp_min(1)), 1)
    return torch.log1p(ratios.clamp_min(-1 + 1e-6))


class Products(nn.Module):
    def __init__(self):
        super().__init__()
        self.binding = nn.Linear(14, D)
        self.response = nn.Linear(2 * D, 32, bias=False)
        nn.init.zeros_(self.response.weight)

    def forward(self, primal, secondary, fields):
        b, sides, first = primal[:3]
        k = secondary.batch
        side = b.edge * 2 + b.hit[:, 2].int()
        one = path_kernels.gather(fields, side)[:, :D]
        two = path_kernels.pair_sum(fields, k.link)[:, :D]
        a = sides[:, :, 20].flatten()[side]
        c = secondary.inventory[:, 0, 4]
        x = enrichment(one, self.binding(transport(first)), a, b.whole[b.edge, 5])
        y = enrichment(two, self.binding(transport(secondary.marks)), c, k.whole[k.candidate, 5])
        return self.response(x), self.response(y)


class Reader(conditional_innovation.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown charge intervention")
        super().__init__("scalar")
        self.site_logit = nn.Linear(trajectory_site.WIDTH, D, bias=False)
        self.boundary = nn.Linear(D, 32, bias=False)
        self.ring_boundary = nn.Linear(D, 16, bias=False)
        nn.init.zeros_(self.boundary.weight)
        nn.init.zeros_(self.ring_boundary.weight)
        self.occupation = Products() if arm == "flux" else None

    def transform(self, primary, second, bundle, mode):
        graph, tape, intervention = bundle
        if intervention == "uniform":
            return super().transform(primary, second, graph, mode)
        width = len(primary[0].cut) * 2
        rings = len(second.batch.ring) * 2
        state = self.graph(graph)
        scores = self.site_logit(state)
        fields = charge_flux.integrate(scores, tape, displaced=intervention == "displaced")
        local = fields[:, D:]
        direct = self.directed(state[:width]) + self.boundary(local[:width])
        arcs = slice(width, width + rings)
        ring = self.arc(state[arcs]) + self.ring_boundary(local[arcs])
        marks = primary[2]
        detail = second.marks + self.segment(graph.span)
        if self.occupation is not None and intervention != "unbound":
            first, next_mark = self.occupation(primary, second, fields)
            marks = marks + first
            detail = detail + next_mark
        return (
            (primary[0], primary[1] + direct.view_as(primary[1]), marks, *primary[3:]),
            second._replace(roots=second.roots + ring.view_as(second.roots), marks=detail),
        )

    def forward(self, *inputs, mode="aligned"):
        if mode != "aligned" and mode not in CONTROLS:
            raise ValueError("unknown charge control")
        return super().forward(*inputs[:-2], (*inputs[-2:], mode))
