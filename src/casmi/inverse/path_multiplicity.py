"""Price joint K1+K2 composition counts at both the observed and integral terms.

Construct Store once on a physical release. Call batch(index, b, k) after
packing b (K1) and k (K2) with the same ordered menu index. Multiply
directed primary rates by exp(-a1 * ctx.primary), and K2 measured routes by
exp(-a2 * ctx.hits). Use ctx.integral(chain_rate, ring_rate, a2) for the
complete K2 term. Both arrays contain log(m), not a multiplicative factor.
Usual live masks and overflow rejection still apply. The exponents may
differ but m includes all K1 and K2 opportunities in the drawing, even
unmeasured ones. Hydrogen is counted before rearrangement.

Device storage beyond static counts is linear in packed boundaries, events
and candidates. The theoretical pair matrix is never materialized. Its
analytic adjoint reuses the rate partials from the forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable

from casmi.inverse import path_counts


@triton.jit
def _bounds(CAND, LIVE, OTHER_ERROR, SPAN, LENGTH: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr):
    i = tl.program_id(0) * STRIDE + tl.arange(0, STRIDE)
    active = tl.load(LIVE + i, i < LENGTH, False) & (tl.load(OTHER_ERROR) == 0)
    c = tl.load(CAND + i, active, 0)
    left = tl.load(CAND + i - 1, active & (i > 0), -1)
    right_live = tl.load(LIVE + i + 1, active & (i + 1 < LENGTH), False)
    right = tl.load(CAND + i + 1, right_live, -1)
    tl.store(SPAN + c, i, active & (c != left))
    tl.store(SPAN + N + c, i + 1, active & (c != right))


@triton.jit
def _max(left, right):
    return tl.maximum(left, right)


@triton.jit
def _min(left, right):
    return tl.minimum(left, right)


@triton.jit
def _labels(
    INDEX,
    SPAN,
    GROUP,
    OFFSETS,
    CODES,
    LOG,
    PRIMARY,
    BASE,
    META,
    C: tl.constexpr,
    N: tl.constexpr,
    U: tl.constexpr,
    WIDTH: tl.constexpr,
):
    # One independent series for all bridges. Rings are consecutive runs of
    # equal group with two complementary directed products per unordered pair.
    d = tl.program_id(0)
    draw = tl.load(INDEX + d)
    offset = tl.load(OFFSETS + draw, (draw > 0) & (draw < U), 0)
    start = tl.load(SPAN + d)
    nc = tl.load(SPAN + N + d) - start
    r0 = tl.load(SPAN + 2 * N + d)
    nr = tl.load(SPAN + 3 * N + d) - r0
    i = tl.arange(0, WIDTH)
    bond = start + i
    valid = i < nc
    u = tl.load(CODES + offset + 2 * i, valid, 0).to(tl.int32)
    v = tl.load(CODES + offset + 2 * i + 1, valid, 0).to(tl.int32)
    tl.store(PRIMARY + 2 * bond, tl.load(LOG + u), valid)
    tl.store(PRIMARY + 2 * bond + 1, tl.load(LOG + v), valid)
    tl.store(BASE + bond, offset + 2 * nc, valid)
    tl.store(META + bond, (nc << 8) | i, valid)
    if nr > 0:
        row = r0 + i
        active = i < nr
        group = tl.load(GROUP + row, active, 0).to(tl.int32)
        prev = tl.load(GROUP + row - 1, active & (i > 0), 0).to(tl.int32)
        nxt = tl.load(GROUP + row + 1, i + 1 < nr, 0).to(tl.int32)
        first = tl.where((i == 0) | (group != prev), i, 0)
        last = tl.where((i + 1 == nr) | (group != nxt), i + 1, WIDTH)
        start_g = tl.associative_scan(first, 0, _max)
        end_g = tl.associative_scan(last, 0, _min, reverse=True)
        local = i - start_g
        # A row with local index t contributes 2t directed products.
        group_offset = tl.cumsum(2 * local, 0) - local * (local + 1)
        cursor = offset + 2 * nc + (nc * (nc - 1)) // 2
        tl.store(BASE + C + row, cursor + group_offset, active)
        tl.store(META + C + row, ((end_g - start_g) << 8) | local, active)


@triton.jit
def _observed(
    LINK, HIT, LIVE, OTHER_ERROR, BASE, META, CODES, LOG, OUT, E: tl.constexpr, BLOCK: tl.constexpr
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = tl.load(LIVE + t, t < E, False) & (tl.load(OTHER_ERROR) == 0)
    i = tl.load(LINK + 2 * t, active, 0) >> 1
    j = tl.load(LINK + 2 * t + 1, active, 0) >> 1
    mode = tl.load(HIT + t * 8 + 1, active, 0).to(tl.int32) >> 5
    a = tl.maximum(i, j)
    local = tl.load(META + a, active, 0) & 255
    smaller = local - tl.abs(i - j)
    pair = local * (local - 1) // 2 + smaller
    pos = tl.load(BASE + a, active, 0) + tl.where(mode >= 2, 2 * pair + mode - 2, pair)
    code = tl.load(CODES + pos, active, 0).to(tl.int32)
    tl.store(OUT + t, tl.load(LOG + code), t < E)


@triton.jit
def _partials(
    RATE,
    ALPHA,
    CAND,
    BASE,
    META,
    CODES,
    LOG,
    DR,
    DA,
    SIZE: tl.constexpr,
    RING: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    # Analytic derivative of the symmetric quadratic form for one endpoint i.
    # At every partner j the two arcs of a ring have independent counts.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    good = row < SIZE
    meta = tl.load(META + row, good, 0)
    first = tl.load(BASE + row, good, 0)
    length, i = meta >> 8, meta & 255
    d = tl.load(CAND + row, good, 0)
    a = tl.load(ALPHA + d)
    dr = tl.full((ROWS, COLS), 0.0, tl.float32)
    da = tl.full((ROWS, COLS), 0.0, tl.float32)
    for t in tl.range(0, tl.max(length, 0), COLS):
        j = t + tl.arange(0, COLS)
        live = (j[None, :] < length[:, None]) & (j[None, :] != i[:, None])
        high = tl.maximum(i[:, None], j[None, :])
        low = tl.minimum(i[:, None], j[None, :])
        pair = high * (high - 1) // 2 + low
        partner = tl.load(RATE + (row - i)[:, None] + j[None, :], live, 0.0)
        for side in tl.static_range(2 if RING else 1):
            pos = first[:, None] + (2 * pair + side if RING else pair)
            code = tl.load(CODES + pos, live, 0).to(tl.int32)
            m = tl.load(LOG + code)
            adj = partner * tl.exp(-m * a[:, None])
            dr += adj
            da -= m * adj
    tl.store(DR + row, tl.sum(dr, 1), good)
    tl.store(DA + row, tl.sum(da, 1), good)


@triton.jit
def _reduce(SPAN, RATE1, RATE2, DR, DA, AREA, SLOPE, C: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr):
    d = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    total = tl.full((WIDTH,), 0.0, tl.float32)
    slope = tl.full((WIDTH,), 0.0, tl.float32)
    for ring in tl.static_range(2):
        start = tl.load(SPAN + (2 * ring) * N + d)
        end = tl.load(SPAN + (2 * ring + 1) * N + d)
        row = start + lane
        active = row < end
        rate = tl.load(RATE1 + row, active, 0.0) if ring == 0 else tl.load(RATE2 + row, active, 0.0)
        total += rate * tl.load(DR + ring * C + row, active, 0.0)
        slope += rate * tl.load(DA + ring * C + row, active, 0.0)
    # Both products of the quadratic derivative were visited.
    tl.store(AREA + d, 0.5 * tl.sum(total, 0))
    tl.store(SLOPE + d, 0.5 * tl.sum(slope, 0))


class _Integral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, chain, ring, alpha, batch):
        c, r = len(chain), len(ring)
        dr, da = chain.new_empty(c + r), chain.new_empty(c + r)
        area, slope = torch.empty_like(alpha), torch.empty_like(alpha)
        base, meta, span = batch.descriptors
        n = batch.positions
        for offset, rate, cand, is_ring in (
            (0, chain, batch.chain, False),
            (c, ring, batch.ring, True),
        ):
            if len(rate):
                _partials[(triton.cdiv(len(rate), 8),)](
                    rate,
                    alpha,
                    cand,
                    base[offset:],
                    meta[offset:],
                    batch.store.codes,
                    batch.store.log,
                    dr[offset:],
                    da[offset:],
                    len(rate),
                    is_ring,
                    8,
                    16,
                    num_warps=2,
                )
        _reduce[(n,)](span, chain, ring, dr, da, area, slope, c, n, batch.store.width, num_warps=1)
        ctx.save_for_backward(batch.chain, batch.ring, dr, slope)
        return area

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        first, second, dr, slope = ctx.saved_tensors
        x = dr[: len(first)] * gradient.index_select(0, first)
        y = dr[len(first) :] * gradient.index_select(0, second)
        return x, y, slope * gradient, None


@dataclass(slots=True, eq=False)
class Context:
    primary: Tensor
    hits: Tensor
    positions: int
    chain: Tensor
    ring: Tensor
    store: Store
    descriptors: tuple[Tensor, ...]

    def integral(self, chain_rate: Tensor, ring_rate: Tensor, alpha: Tensor) -> Tensor:
        """Return an FP32 vector per flattened candidate. Supports first derivatives."""
        if (
            chain_rate.shape != self.chain.shape
            or ring_rate.shape != self.ring.shape
            or alpha.numel() not in (1, self.positions)
            or any(
                t.device != self.primary.device or t.dtype != torch.float32
                for t in (chain_rate, ring_rate, alpha)
            )
        ):
            raise ValueError("expected two FP32 rate vectors and scalar or per-position FP32 exponent")
        exponent = alpha.reshape(-1).expand(self.positions)
        if self.primary.is_cuda:
            with torch.cuda.device(self.primary.device):
                return _Integral.apply(
                    chain_rate.contiguous(), ring_rate.contiguous(), exponent.contiguous(), self
                )
        owner, i, j, log = self.descriptors
        rate = torch.cat((chain_rate, ring_rate))
        area = rate[i] * rate[j] * torch.exp(-exponent[owner] * log)
        return rate.new_zeros(self.positions).index_add(0, owner, area)


def _fixture(store, index, b, k):
    """Explicit pair enumeration on small CPU fixture batches only."""
    c, n = len(b.cut), index.numel()
    primary = torch.zeros(c * 2)
    hits = torch.zeros(len(k.hit))
    owners, rows, cols, code = [], [], [], []
    if b.overflow or k.overflow:
        x = torch.empty(0, dtype=torch.long)
        return Context(primary, hits, n, b.candidate, k.ring_candidate, store, (x, x, x, torch.empty(0)))
    lookup = {}
    for d, draw in enumerate(index.flatten().tolist()):
        if not draw:
            continue
        start, end = store.counts.offsets[draw : draw + 2]
        values = store.log[store.codes[start:end].long()]
        bonds = torch.where((b.candidate == d) & b.cut_live)[0].tolist()
        order = torch.where((k.ring_candidate == d) & k.ring_live)[0].tolist()
        cursor = 0
        for i in bonds:
            primary[2 * i : 2 * i + 2] = values[cursor : cursor + 2]
            cursor += 2
        for ring, axis in enumerate((bonds, order)):
            for pos, i in enumerate(axis):
                for j in axis[:pos]:
                    if ring and k.group[i] != k.group[j]:
                        continue
                    for side in range(1 + ring):
                        a, z = i + ring * c, j + ring * c
                        owners.append(d)
                        rows.append(a)
                        cols.append(z)
                        lookup[a, z, side] = len(code)
                        code.append(start + cursor)
                        cursor += 1
        if cursor != len(values):
            raise ValueError("batch does not match physical release")
    logs = store.log[store.codes[torch.as_tensor(code, dtype=torch.long)].long()]
    for t in torch.where(k.hit_live)[0].tolist():
        i, j = (k.link[t] >> 1).tolist()
        side = int(k.hit[t, 1] >> 5) == 3
        hits[t] = logs[lookup[max(i, j), min(i, j), int(side)]]
    expanded = tuple(torch.as_tensor(a, dtype=torch.long) for a in (owners, rows, cols))
    return Context(primary, hits, n, b.candidate, k.ring_candidate, store, (*expanded, logs))


class Store:
    """Bind an immutable release, or calculate an on-demand raw projection once."""

    def __init__(self, bridge, two, device):
        role = getattr(bridge, "role", "")
        if role in ("fit", "receiver", "historical"):
            from scripts.discovery import path_counts_issue

            counts = path_counts_issue.load(bridge, two)
        else:
            counts = path_counts.build(bridge, two)
        self.width = triton.next_power_of_2(
            max(32, int(np.diff(bridge.cut_off).max()), int(np.diff(two.ring_off).max()))
        )
        if self.width > 256:
            raise ValueError("unexpected drawing width")
        self.device = torch.empty(0, device=device).device
        self.log = torch.from_numpy(np.log(counts.values.astype(np.float32))).to(self.device)
        self.codes = torch.tensor(np.asarray(counts.codes), device=self.device)
        self.offsets = torch.tensor(np.asarray(counts.offsets), device=self.device)
        if self.device.type == "cpu":
            self.counts = counts

    def batch(self, index: Tensor, b, k) -> Context:
        """Packed K1+K2 batches and menu indices for exactly the same candidates."""
        if (
            not index.is_contiguous()
            or index.dtype != torch.int32
            or index.ndim != 2
            or index.numel() != len(k.whole)
            or index.device != self.device
        ):
            raise ValueError("expected the packed int32 [B,K] menu")
        if self.device.type == "cpu":
            return _fixture(self, index, b, k)
        c, r, e, n = len(b.cut), len(k.ring), len(k.hit), index.numel()
        dev = self.device
        with torch.cuda.device(dev):
            span = torch.zeros((4, n), device=dev, dtype=torch.int32)
            # Either peer can independently exhaust its observed-event quota.
            # A surviving hit cannot reference the rejected peer's empty rows.
            for j, cand, live, error in (
                (0, b.candidate, b.cut_live, k.overflow),
                (2, k.ring_candidate, k.ring_live, b.overflow),
            ):
                if len(cand):
                    _bounds[(triton.cdiv(len(cand), 256),)](cand, live, error, span[j:], len(cand), n, 256)
            base = torch.empty(c + r, dtype=torch.int32, device=dev)
            meta = torch.zeros_like(base)
            primary = torch.zeros(c * 2, dtype=torch.float32, device=dev)
            hits = torch.empty(e, dtype=torch.float32, device=dev)
            _labels[(n,)](
                index,
                span,
                k.group,
                self.offsets,
                self.codes,
                self.log,
                primary,
                base,
                meta,
                c,
                n,
                len(self.offsets) - 1,
                self.width,
                num_warps=1,
            )
            if e:
                _observed[(triton.cdiv(e, 256),)](
                    k.link,
                    k.hit,
                    k.hit_live,
                    b.overflow,
                    base,
                    meta,
                    self.codes,
                    self.log,
                    hits,
                    e,
                    256,
                )
            return Context(primary, hits, n, b.candidate, k.ring_candidate, self, (base, meta, span))
