"""Scatter a compact drawing layout into existing physical packed addresses.

C and R include their captured-graph padding. Descriptors for other native
bonds follow the padded ring range, without altering any previous address.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from casmi.inverse import cleavage_features, trajectory_site


@triton.jit
def _location(j, cn, rn, left, right, extra):
    return tl.where(j < cn, left + j, tl.where(j < cn + rn, right + j - cn, extra + j - cn - rn))


@triton.jit
def _scatter(TABLE, START, WORDS, ROOT, ADJ, BAD, N, S, C, R, MAX: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    source = tl.load(TABLE + row * 6) * 2
    count = tl.load(TABLE + row * 6 + 1) * 2
    if count:
        cn = tl.load(TABLE + row * 6 + 3) * 2
        rn = tl.load(TABLE + row * 6 + 4) * 2
        left = tl.load(START + row) * 2
        right = (tl.load(START + row + S) + C) * 2
        extra = (tl.load(START + row + S * 2) + C + R) * 2
        if (left + cn > C * 2) | (right + rn > (C + R) * 2) | (extra + count - cn - rn > N):
            tl.atomic_or(BAD, 1, sem="relaxed")
        else:
            for start in tl.range(0, count, BLOCK):
                j = start + tl.arange(0, BLOCK)
                live = j < count
                val = tl.load(WORDS + source + j, live, 0)
                topo = (val >> 32).to(tl.int32)
                first = topo & 1023
                degree = (topo >> 10) & 127
                dst = _location(j, cn, rn, left, right, extra)
                tl.store(ROOT + dst, val.to(tl.int32), live)
                # Replace the self direction with the last outgoing edge.
                # If self is last, no replacement is necessary.
                last = tl.load(WORDS + source + first + degree - 1, live, 0) >> 49
                for k in tl.static_range(MAX):
                    legal = live & (k + 1 < degree)
                    other = tl.load(WORDS + source + first + k, legal, 0) >> 49
                    edge = tl.where(other == j, last, other).to(tl.int32)
                    idx = _location(edge, cn, rn, left, right, extra)
                    tl.store(ADJ + k * N + dst, idx ^ 1, legal)


@triton.jit
def _chemistry(ROOT, OUT, N, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    name = tl.load(ROOT + row, row < N, 0)
    e = name & 15
    degree = (name >> 4) & 7
    h = (name >> 7) & 7
    q = ((name >> 10) & 31) - 8
    arom = (name >> 15) & 1
    rings = (name >> 16) & 3
    radius = (name >> 18) & 15
    hybrid = (name >> 22) & 7
    valence = (name >> 25) & 7
    order = (name >> 28) & 3
    conj = (name >> 30) & 1
    ring = (name >> 31) & 1
    values = (
        e == 0,
        e == 2,
        e == 3,
        e == 4,
        e == 5,
        (e >= 6) & (e <= 9),
        (e == 1) | (e > 9),
        e / 15.0,
        h / 3.0,
        (h > 0) & ((e == 2) | (e == 3) | (e == 5)),
        q > 0,
        q < 0,
        q * 0.5,
        degree / 4.0,
        degree == 1,
        degree > 2,
        arom,
        rings / 2.0,
        radius / 6.0,
        radius == 5,
        radius == 6,
        rings > 1,
        hybrid == 1,
        hybrid == 2,
        hybrid / 4.0,
        valence / 4.0,
        order == 0,
        order == 1,
        order == 2,
        order == 3,
        conj,
        ring,
    )
    cleavage_features._write(OUT, row, N, degree != 0, values, B)


@triton.jit
def _segments(WHO, LINK, LIVE, TABLE, START, SPAN, OUT, ERROR, N, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    live = tl.load(LIVE + row, row < N, False).to(tl.int1)
    slot = tl.load(WHO + row, live, 0)
    start = tl.load(START + slot, live, 0)
    n = tl.load(TABLE + slot * 6 + 3, live, 0)
    a = (tl.load(LINK + row * 2, live, 0) >> 1) - start
    b = (tl.load(LINK + row * 2 + 1, live, 0) >> 1) - start
    i = tl.maximum(a, b)
    j = tl.minimum(a, b)
    central = live & (i < n)
    bad = (central & ((i == j) | (j < 0))) | (live & (i >= n) & (j < n))
    if tl.max(bad.to(tl.int32), 0):
        tl.atomic_or(ERROR, 1, sem="relaxed")
    offset = tl.load(TABLE + slot * 6 + 2, central, 0)
    value = tl.load(SPAN + offset + i * (i - 1) // 2 + j, central & ~bad, 0).to(tl.int32)
    d = value & 127
    items = (d / 6.0, 1.0 / (1.0 + d), d == 0, d == 1, d == 2, d == 3, d == 4)
    for k in tl.static_range(7, 16):
        items += ((value >> k) & 1,)
    a4 = cleavage_features._four(items[0], items[4], items[8], items[12])
    b4 = cleavage_features._four(items[1], items[5], items[9], items[13])
    c4 = cleavage_features._four(items[2], items[6], items[10], items[14])
    d4 = cleavage_features._four(items[3], items[7], items[11], items[15])
    e4 = tl.reshape(tl.join(tl.join(a4, c4), tl.join(b4, d4)), (B, 16))
    tl.store(
        OUT + row[:, None] * 16 + tl.arange(0, 16)[None, :],
        tl.where(central[:, None], e4, 0.0),
        row[:, None] < N,
    )


class Store:
    """One read-only context per drawing, shared by every observed excitation."""

    def __init__(self, index, words, span, degree, one, two, draws, schedule):
        device = words.device
        if not (
            degree > 0
            and degree <= 127
            and index.shape == (len(one) - 1, 3)
            and len(one) == len(two)
            and index.dtype == torch.int32
            and words.dtype == torch.int64
            and span.dtype == torch.int16
            and all(x.device == device and x.is_contiguous() for x in (index, words, span, one, two, draws))
        ):
            raise ValueError("invalid packed native layout")
        c = one.diff()
        r = two.diff()
        h = index[:, 1] - c - r
        if (
            not (
                (h >= 0)
                & (index[:, 0] >= 0)
                & (index[:, 0] + index[:, 1] <= words.numel() // 2)
                & (index[:, 2] >= 0)
                & (index[:, 2] + c * (c - 1) // 2 <= span.numel())
            )
            .all()
            .item()
        ):
            raise ValueError("invalid native layout dimensions")
        self.metadata = torch.cat((index, c[:, None], r[:, None], h[:, None]), 1)
        self.words = words
        self.span = span
        self.degree = degree
        extra = h[draws].sum(1, dtype=torch.int32)
        rows = torch.as_tensor(schedule, device=device)
        count = extra[rows].sum(-1).max().item()
        self.extra = ((count + 127) // 128) * 128

    def batch(self, draws, c, r, pair):
        device = draws.device
        table = self.metadata.index_select(0, draws.flatten())
        sizes = table[:, 3:].t().contiguous()
        start = sizes.cumsum(1, dtype=torch.int32) - sizes
        n = 2 * (c + r + self.extra)
        width = max(1, self.degree - 1)
        chemistry = torch.empty((n, 32), dtype=torch.bfloat16, device=device)
        incoming = torch.full((width, n), -1, dtype=torch.int32, device=device)
        labels = torch.zeros(n, dtype=torch.int32, device=device)
        features = torch.empty((len(pair.hit), 16), dtype=torch.bfloat16, device=device)
        error = torch.zeros((), dtype=torch.int32, device=device)
        with torch.cuda.device(device):
            _scatter[(len(table),)](
                table, start, self.words, labels, incoming, error, n, len(table), c, r, width, 64, num_warps=2
            )
            if n:
                _chemistry[(triton.cdiv(n, 128),)](labels, chemistry, n, 128)
            if len(pair.hit):
                _segments[(triton.cdiv(len(pair.hit), 128),)](
                    pair.candidate,
                    pair.link,
                    pair.hit_live,
                    table,
                    start,
                    self.span,
                    features,
                    error,
                    len(pair.hit),
                    128,
                )
        return trajectory_site.Graph(chemistry, incoming, features, error != 0)
