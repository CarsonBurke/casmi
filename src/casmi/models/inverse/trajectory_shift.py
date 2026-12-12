"""Carry exact distance to changes of chemistry through oriented, broken bonds.

The fixed input is a signed difference of successive directed shells. A branch
takes a mean over its allowed continuations. Along a straight chain an isolated
change arrives with unit amplitude, one distance later for every bond.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import conditional_innovation, trajectory_site

ARMS = ("six", "twelve")
HORIZON = dict(six=6, twelve=12)
CHANNELS = 16
# Element, N, O, donor, charge, hydrogen count, degree, aromaticity, ring
# count, ring size, hybridization, valence, bond order, conjugation, ring,
# nonterminal. The last channel also records mass reaching a leaf.
FIELDS = (7, 1, 2, 9, 12, 8, 13, 16, 17, 18, 24, 25, 27, 30, 31, 13)


def start(x: Tensor):
    u = x[:, FIELDS].clone()
    u[:, 12] = (x[:, 27].float() + 2 * x[:, 28].float() + 3 * x[:, 29].float()) / 3
    u[:, 15] = (x[:, 13] > 0).to(x.dtype)
    return u


def reference(x: Tensor, links: Tensor, hops: int) -> Tensor:
    signal = start(x)
    out = torch.empty((len(x), hops, CHANNELS), dtype=x.dtype, device=x.device)
    live = links >= 0
    n = live.sum(0).clamp_min(1).float()[:, None]
    for t in range(hops):
        total = torch.zeros_like(signal, dtype=torch.float32)
        for ix, valid in zip(links, live, strict=True):
            total.add_(torch.where(valid[:, None], signal[ix], 0.0).float())
        nxt = (total / n).to(signal.dtype)
        out[:, t] = nxt - signal
        signal = nxt
    return out.flatten(1)


@triton.jit
def _begin(X, STATE, N, LO: tl.constexpr, HI: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, 16)
    # The two constants each hold eight 5-bit source column IDs.
    word = tl.where(k < 8, LO, HI)
    field = ((word >> ((k & 7) * 5)) & 31).to(tl.int32)
    valid = row < N
    y = tl.load(X + 32 * row[:, None] + field[None, :], valid[:, None], 0).to(tl.float32)
    double = tl.load(X + 32 * row + 28, valid, 0).to(tl.float32)
    triple = tl.load(X + 32 * row + 29, valid, 0).to(tl.float32)
    z = tl.where(k[None, :] == 12, (y + 2 * double[:, None] + 3 * triple[:, None]) / 3, y)
    z = tl.where(k[None, :] == 15, (z > 0).to(tl.float32), z)
    tl.store(STATE + 16 * row[:, None] + k[None, :], z, valid[:, None])


@triton.jit
def _step(A, X, Y, DELTA, N, T, D: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, 16)
    valid = row < N
    idx = row[:, None] * 16 + k[None, :]
    total = tl.full((B, 16), 0, tl.float32)
    count = tl.full((B,), 0, tl.int32)
    for i in tl.static_range(D):
        source = tl.load(A + i * N + row, valid, -1)
        take = source >= 0
        total += tl.load(X + source[:, None] * 16 + k[None, :], take[:, None], 0.0).to(tl.float32)
        count += take.to(tl.int32)
    divisor = tl.maximum(count, 1).to(tl.float32)
    # Explicitly round the carried value before computing its displacement.
    nxt = tl.div_rn(total, divisor[:, None] + tl.full((B, 16), 0.0, tl.float32)).to(tl.bfloat16)
    prev = tl.load(X + idx, valid[:, None], 0)
    tl.store(Y + idx, nxt, valid[:, None])
    address = (row[:, None] * H + T) * 16 + k[None, :]
    tl.store(DELTA + address, nxt.to(tl.float32) - prev.to(tl.float32), valid[:, None])


def _word(cols):
    return sum(x << (i * 5) for i, x in enumerate(cols))


@torch.no_grad()
def transport(graph: trajectory_site.Graph, hops: int):
    x, a = graph.chemistry, graph.incoming
    if not (
        type(hops) is int
        and hops in (6, 12)
        and x.shape == (len(x), 32)
        and a.ndim == 2
        and a.size(1) == len(x)
        and 0 < a.size(0) <= 127
        and a.device == x.device
        and a.dtype == torch.int32
        and x.is_contiguous()
        and a.is_contiguous()
        and not x.requires_grad
        and len(x) * hops * CHANNELS < 2**31
    ):
        raise ValueError("unsupported directed transport")
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return reference(x, a, hops)
    out = x.new_empty((len(x), hops * CHANNELS))
    if len(x):
        with torch.cuda.device(x.device):
            z = x.new_empty((len(x), CHANNELS))
            other = torch.empty_like(z)
            grid = (triton.cdiv(len(x), 64),)
            _begin[grid](x, z, len(x), _word(FIELDS[:8]), _word(FIELDS[8:]), 64, num_warps=4)
            for t in range(hops):
                _step[grid](a, z, other, out, len(x), t, len(a), hops, 64, num_warps=4)
                z, other = other, z
    return out


class Intervention(NamedTuple):
    state: Tensor
    span: Tensor


class Reader(conditional_innovation.Reader):
    """One scalar-calibrated physical likelihood with a tied displacement response."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unsupported shift horizon")
        super().__init__("scalar")
        self.hops = HORIZON[arm]
        self.delay = nn.Linear(self.hops * CHANNELS, trajectory_site.WIDTH, bias=False)
        nn.init.zeros_(self.delay.weight)

    def state(self, graph, *, control="aligned", values=None, hidden=None):
        if control not in ("aligned", "erase", "near", "reverse"):
            raise ValueError("unsupported distance control")
        if control in ("near", "reverse") and self.hops != 12:
            raise ValueError("long control on a local network")
        h = self.graph(graph) if hidden is None else hidden
        if control == "erase":
            return Intervention(h, graph.span)
        x = transport(graph, self.hops) if values is None else values
        w = self.delay.weight
        if control != "aligned":
            a, b = w.chunk(2, dim=1)
            tail = (
                torch.zeros_like(b) if control == "near" else b.unflatten(1, (6, CHANNELS)).flip(1).flatten(1)
            )
            w = torch.cat((a, tail), dim=1)
        delta = F.linear(x[:, : self.hops * CHANNELS].to(h.dtype), w)
        return Intervention(h + delta, graph.span)

    def transform(self, primary, second, graph, mode):
        if mode == "local":
            return primary, second
        if not isinstance(graph, Intervention):
            graph = self.state(graph)
        first = 2 * len(primary[0].cut)
        last = first + 2 * len(second.batch.ring)
        direct = self.directed(graph.state[:first]).view_as(primary[1])
        arc = self.arc(graph.state[first:last]).view_as(second.roots)
        marks = second.marks if mode == "no_span" else second.marks + self.segment(graph.span)
        one = (primary[0], primary[1] + direct, *primary[2:])
        return one, second._replace(roots=second.roots + arc, marks=marks)
