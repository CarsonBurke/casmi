"""A tied, directional chemistry update before observing any spectral marks."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from casmi.inverse import path_primary, yield_reader

ARMS = ("geodesic",)
WIDTH = 16
HOPS = 6


class Graph(NamedTuple):
    chemistry: Tensor
    incoming: Tensor
    span: Tensor
    error: Tensor


@triton.jit
def _reduce(X, A, OUT, N, DEGREE: tl.constexpr, TRANSPOSE: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    lane = tl.arange(0, D)
    center = (row ^ 1) if TRANSPOSE else row
    count = tl.full((B,), 0, tl.int32)
    state = tl.full((B, D), 0.0, tl.float32)
    for i in tl.static_range(DEGREE):
        idx = tl.load(A + i * N + center, row < N, -1)
        take = idx >= 0
        source = (idx ^ 1) if TRANSPOSE else idx
        val = tl.load(X + source[:, None] * D + lane[None, :], take[:, None], 0.0)
        state += val.to(tl.float32)
        count += take.to(tl.int32)
    state *= tl.rsqrt(tl.maximum(count, 1).to(tl.float32))[:, None]
    tl.store(OUT + row[:, None] * D + lane[None, :], state, row[:, None] < N)


def reduce_reference(x, incoming):
    """Reference for the star sum. Degree normalization is shared across a star."""
    live = incoming >= 0
    total = (x[incoming.clamp_min(0).long()] * live.unsqueeze(-1)).sum(0)
    norm = live.sum(0).clamp_min(1).to(total.dtype).rsqrt()
    return total * norm.unsqueeze(1)


def _cuda(x, incoming, reverse):
    h = x.contiguous()
    out = torch.empty_like(h)
    if len(h):
        with torch.cuda.device(x.device):
            _reduce[(triton.cdiv(len(x), 64),)](
                h, incoming, out, len(x), len(incoming), reverse, WIDTH, 64, num_warps=4
            )
    return out


class _Directed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, incoming):
        ctx.save_for_backward(incoming)
        return _cuda(x, incoming, False)

    @staticmethod
    def backward(ctx, grad):
        # Every w->u feeding u->v implies v->u feeds u->w. Both groups
        # have degree deg(u)-1. R reverses a bond, so A^T = R A R.
        (incoming,) = ctx.saved_tensors
        return _cuda(grad, incoming, True), None


def aggregate(x, incoming):
    if (
        x.ndim != 2
        or x.shape[1] != WIDTH
        or len(x) % 2
        or incoming.ndim != 2
        or incoming.shape[1] != len(x)
        or incoming.device != x.device
        or incoming.dtype != torch.int32
        or not incoming.is_contiguous()
    ):
        raise ValueError("invalid directed star tape")
    if not x.is_cuda:
        return reduce_reference(x, incoming)
    return _Directed.apply(x, incoming)


class Propagation(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Linear(32, WIDTH)
        self.pass_through = nn.Linear(WIDTH, WIDTH, bias=False)
        # Retain weak distant differences in the linear region of tanh.
        nn.init.orthogonal_(self.pass_through.weight)

    def forward(self, graph, depth=HOPS, *, snapshots=False):
        if not isinstance(depth, int) or not 0 <= depth <= HOPS:
            raise ValueError("unsupported physical depth")
        base = self.label(graph.chemistry)
        state = base.tanh()
        keep = [state] if snapshots else None
        for _ in range(depth):
            neighborhood = aggregate(state, graph.incoming)
            state = (base + self.pass_through(neighborhood)).tanh()
            if snapshots:
                keep.append(state)
        return keep if snapshots else state


class Reader(yield_reader.Reader):
    """Update the original opportunity and ion likelihood on both endpoint types."""

    primary = path_primary.Reader.primary

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown site-context model")
        super().__init__("repeat")
        self.graph = Propagation()
        self.directed = nn.Linear(WIDTH, 32, bias=False)
        self.arc = nn.Linear(WIDTH, 16, bias=False)
        self.segment = nn.Linear(16, 32, bias=False)
        for layer in (self.directed, self.arc, self.segment):
            nn.init.zeros_(layer.weight)

    def evaluate(self, primary, peaks, environment, second, neighbors, state, span):
        first = primary
        if state is not None:
            k = 2 * len(primary[0].cut)
            m = 2 * len(second.batch.ring)
            one = self.directed(state[:k]).view_as(primary[1])
            rings = self.arc(state[k : k + m]).view_as(second.roots)
            first = (primary[0], primary[1] + one, *primary[2:])
            second = second._replace(roots=second.roots + rings)
        if span is not None:
            second = second._replace(marks=second.marks + self.segment(span))
        return super().forward(first, peaks, environment, second, neighbors)

    def forward(self, primary, peaks, environment, second, neighbors, graph, *, depth=HOPS, segments=True):
        state = self.graph(graph, depth) if depth is not None else None
        span = graph.span if segments else None
        return self.evaluate(primary, peaks, environment, second, neighbors, state, span)
