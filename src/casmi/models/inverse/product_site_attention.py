"""Read learned whole-fragment atom populations through oriented cut flows."""

from __future__ import annotations

import torch
from torch import nn

from casmi.inverse import charge_flux, charge_reader, conditional_innovation, path_kernels, trajectory_site

ARMS = ("marginal", "routed")
CONTROLS = ("fixed", "unbound", "uniform")
HEADS = 16


def _integrate(logits, tree, gradient=None):
    """Use the charge-tree adjoint with all channels traversing each tree together."""
    n = len(logits)
    if gradient is None:
        out = logits.new_zeros((n, 2 * HEADS), dtype=torch.float32)
    else:
        out = torch.zeros_like(logits)
        gradient = gradient.contiguous()
    if n:
        with torch.cuda.device(logits.device):
            charge_flux._site[(len(tree.table),)](
                logits,
                tree.table,
                tree.start,
                tree.words,
                tree.whole,
                tree.incoming,
                out,
                tree.bad,
                gradient,
                len(tree.table),
                n,
                tree.cuts,
                tree.rings,
                len(tree.incoming),
                gradient is not None,
                False,
                HEADS,
                num_warps=4,
            )
    return out


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, tree):
        ctx.save_for_backward(logits)
        ctx.tree = tree
        return _integrate(logits, tree)

    @staticmethod
    def backward(ctx, grad):
        (logits,) = ctx.saved_tensors
        return _integrate(logits, ctx.tree, grad), None


def populations(logits, tree):
    if logits.shape != (tree.incoming.size(1), HEADS) or not all(
        x.device == logits.device and x.is_contiguous() for x in tree if isinstance(x, torch.Tensor)
    ):
        raise ValueError("incompatible site layout")
    if logits.is_cuda:
        return _Read.apply(logits.contiguous(), tree)
    parts = [charge_flux.reference(x, tree).chunk(2, 1) for x in logits.split(charge_flux.HEADS, 1)]
    return torch.cat([torch.cat(group, 1) for group in zip(*parts, strict=True)], 1)


class Reader(conditional_innovation.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown site attention")
        super().__init__("scalar")
        self.site_logit = nn.Linear(trajectory_site.WIDTH, HEADS, bias=False)
        self.boundary = nn.Linear(HEADS, 32, bias=False)
        self.ring_boundary = nn.Linear(HEADS, 16, bias=False)
        self.binding = nn.Linear(14, HEADS)
        self.product_response = nn.Linear(2 * HEADS, 32, bias=False)
        self.route = nn.Linear(trajectory_site.WIDTH, HEADS, bias=False) if arm == "routed" else None
        for layer in (self.boundary, self.ring_boundary, self.product_response, self.route):
            if layer is not None:
                nn.init.zeros_(layer.weight)

    def products(self, primary, second, fields, state, mode):
        b, sides, marks = primary[:3]
        k = second.batch
        side = b.edge * 2 + b.hit[:, 2].int()
        one = self.binding(charge_reader.transport(marks))
        two = self.binding(charge_reader.transport(second.marks))
        flux = fields[:, :HEADS].contiguous()
        if self.route is not None and mode != "fixed":
            query = self.route(state)
            one = one + path_kernels.gather(query, side)
            two = two + path_kernels.pair_sum(query, k.link)
        kept = charge_reader.enrichment(
            path_kernels.gather(flux, side), one, sides[:, :, 20].flatten()[side], b.whole[b.edge, 5]
        )
        # Ring flux has meaning only after both boundary contributions are summed.
        paired = charge_reader.enrichment(
            path_kernels.pair_sum(flux, k.link), two, second.inventory[:, 0, 4], k.whole[k.candidate, 5]
        )
        return self.product_response(kept), self.product_response(paired)

    def transform(self, primary, second, bundle, mode):
        graph, tree, intervention = bundle
        if intervention == "uniform":
            return super().transform(primary, second, graph, mode)
        state = self.graph(graph)
        fields = populations(self.site_logit(state), tree)
        local = fields[:, HEADS:].contiguous()
        n = 2 * len(primary[0].cut)
        ring = slice(n, n + 2 * len(second.batch.ring))
        direct = self.directed(state[:n]) + self.boundary(local[:n])
        arcs = self.arc(state[ring]) + self.ring_boundary(local[ring])
        marks = primary[2]
        detail = second.marks + self.segment(graph.span)
        if intervention != "unbound":
            x, y = self.products(primary, second, fields, state, intervention)
            marks = marks + x
            detail = detail + y
        return (
            (primary[0], primary[1] + direct.view_as(primary[1]), marks, *primary[3:]),
            second._replace(roots=second.roots + arcs.view_as(second.roots), marks=detail),
        )

    def forward(self, *inputs, mode="aligned"):
        if mode != "aligned" and mode not in CONTROLS:
            raise ValueError("unknown intervention")
        return super().forward(*inputs[:-2], (*inputs[-2:], mode))
