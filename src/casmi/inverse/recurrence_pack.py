"""Decode omitted recurrent observations into the existing directed path state.

A family is one candidate and measured component, a bucket is that family
at a particular mass window. Both are dense within this batch. The phase
field is a treatment address and must stay out of the predictor. Feature
channels 0:16 are the signed cluster context. Channels 28:32 expose counts
conditional on the current branch and window, of which 30:32 use the menu.

The links refer to concatenated [all K1, all ring] directed slots, including
the K1 static padding. The first is valid for each live event. The second
is valid exactly when second is true. Padding addresses and values are zero.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from casmi.inverse.cleavage_features import _four

ROUTE = (
    "direct_error",
    "loss_error",
    "abs_direct",
    "abs_loss",
    "hydrogen",
    "carrier",
    "isotope",
    "two",
    "ring",
    "channel_supported",
    "channel_ambiguous",
    "carrier_ambiguous",
    "projected",
    "projected_fraction",
    "same_formula_support",
    "menu_support",
)


class Batch(NamedTuple):
    candidate: Tensor  # [E], packed virtual slot
    link: Tensor  # [E,2], directed path addresses
    second: Tensor  # [E]
    phase: Tensor  # [E], 0 observed, 1 positive, 2 negative
    component: Tensor  # [E], global address, never a feature
    features: Tensor  # [E,32] bfloat16
    family: Tensor  # [E]
    family_candidate: Tensor  # [families]
    bucket: Tensor  # [E]
    live: Tensor  # [E]
    overflow: Tensor  # [] bool
    families: int
    groups: int


@triton.jit
def _prefix(IDS, CUT, RING, OFF, SPAN, PLAN, SIZE, ERROR, N, MAX_ID, C, R, E, F, G, B, BLOCK: tl.constexpr):
    q = tl.arange(0, BLOCK)
    ids = tl.load(IDS + q, q < B, 0)
    invalid = (ids < 0) | (ids > MAX_ID)
    # Training may use id N as a terminal dummy. It consumes no capacity.
    live = (q < B) & (ids < N) & (ids >= 0)
    pos = tl.where(live, ids * 128, 0)
    end = pos + 128
    c = tl.load(CUT + end)
    r = tl.load(RING + end)
    e = tl.load(OFF + end)
    f = tl.load(SPAN + 2 * end)
    g = tl.load(SPAN + 2 * end + 1)
    pc = tl.cumsum(tl.where(live, c - tl.load(CUT + pos), 0), 0)
    pr = tl.cumsum(tl.where(live, r - tl.load(RING + pos), 0), 0)
    pe = tl.cumsum(tl.where(live, e - tl.load(OFF + pos), 0), 0)
    pf = tl.cumsum(tl.where(live, f - tl.load(SPAN + 2 * pos), 0), 0)
    pg = tl.cumsum(tl.where(live, g - tl.load(SPAN + 2 * pos + 1), 0), 0)
    ne = tl.max(pe, 0)
    nf = tl.max(pf, 0)
    bad = (tl.max(invalid.to(tl.int32), 0) > 0) | (tl.max(pc, 0) > C) | (tl.max(pr, 0) > R)
    bad = bad | (ne > E) | (nf > F) | (tl.max(pg, 0) > G)
    tl.store(ERROR, bad.to(tl.int32))
    tl.store(SIZE, tl.where(bad, 0, ne))
    tl.store(SIZE + 1, tl.where(bad, 0, nf))
    tl.store(PLAN + 6 * q, tl.where(live & ~bad, pos, -1), q < B)
    tl.store(PLAN + 6 * q + 1, pc - c, q < B)
    tl.store(PLAN + 6 * q + 2, pr - r, q < B)
    tl.store(PLAN + 6 * q + 3, pe - e, q < B)
    tl.store(PLAN + 6 * q + 4, pf - f, q < B)
    tl.store(PLAN + 6 * q + 5, pg - g, q < B)


@triton.jit
def _write(OUT, row, live, x):
    # Interleave groups of four adjacent fields for aligned row stores.
    a = _four(x[0], x[4], x[8], x[12])
    b = _four(x[1], x[5], x[9], x[13])
    c = _four(x[2], x[6], x[10], x[14])
    d = _four(x[3], x[7], x[11], x[15])
    values = tl.reshape(_four(a, b, c, d), (32, 16))
    p = OUT + row[:, None] * 32 + 16 + tl.arange(0, 16)[None, :]
    tl.store(p, values, live[:, None])


@triton.jit
def _pack(
    PLAN,
    CUT,
    RING,
    OFF,
    SPAN,
    EVENTS,
    LOCAL,
    BASE,
    CONTEXT,
    STARTS,
    SUPPORT,
    CANDIDATE,
    LINK,
    SECOND,
    PHASE,
    COMPONENT,
    FEATURES,
    FAMILY,
    FAMILY_CANDIDATE,
    BUCKET,
    ERROR,
    C,
):
    slot = tl.program_id(0)
    q = slot // 128
    plan = PLAN + 6 * q
    start = tl.load(plan)
    if start >= 0:
        p = start + slot % 128
        begin = tl.load(OFF + p)
        end = tl.load(OFF + p + 1)
        if begin < end:
            c = tl.load(CUT + p)
            r = tl.load(RING + p)
            nc = tl.load(CUT + p + 1) - c
            nr = tl.load(RING + p + 1) - r
            ca = c + tl.load(plan + 1)
            ra = r + tl.load(plan + 2) + C
            dst = tl.load(plan + 3)
            fa = tl.load(SPAN + 2 * p) + tl.load(plan + 4)
            ga = tl.load(SPAN + 2 * p + 1) + tl.load(plan + 5)
            fe = tl.load(SPAN + 2 * p + 2) + tl.load(plan + 4)
            base = tl.load(BASE + start // 128)
            lane = tl.arange(0, 32)
            for t in tl.range(fa, fe, 32):
                tl.store(FAMILY_CANDIDATE + t + lane, slot, t + lane < fe)
            for z in tl.range(begin, end, 32):
                j = z + lane
                valid = j < end
                a = tl.load(EVENTS + 3 * j, valid, 0)
                b = tl.load(EVENTS + 3 * j + 1, valid, 0)
                w = tl.load(EVENTS + 3 * j + 2, valid, 0)
                group = tl.load(LOCAL + j, valid, 0)
                component = (a & 65535) + base
                phase = (b >> 8) & 3
                h1 = (a >> 16) & 127
                h2 = (a >> 24) & 255
                h3 = b & 255
                second = ((a >> 23) & 1) == 1
                mode = h1 >> 5
                i = tl.where(second, h2, h1)
                ring = second & (mode >= 2)
                length = tl.where(ring, nr, nc)
                pos = tl.where(ring, ra, ca)
                left = 2 * (pos + i) + tl.where(second, mode & 1, h2)
                right = 2 * (pos + h3) + (mode != 3).to(tl.int32)
                bad = valid & ((i >= length) | (second & ((h3 >= length) | (i == h3))) | (~second & (h2 > 1)))
                if tl.max(bad.to(tl.int32), 0) > 0:
                    tl.atomic_or(ERROR, 1, sem="relaxed")
                row = j + dst
                tl.store(CANDIDATE + row, slot, valid)
                tl.store(LINK + 2 * row, tl.where(bad, 0, left), valid)
                tl.store(LINK + 2 * row + 1, tl.where(second & ~bad, right, 0), valid)
                tl.store(SECOND + row, second, valid)
                tl.store(PHASE + row, phase, valid)
                tl.store(COMPONENT + row, component, valid)
                tl.store(FAMILY + row, fa + (group & 65535), valid)
                tl.store(BUCKET + row, ga + ((group >> 16) & 65535), valid)
                d = tl.arange(0, 16)
                data = tl.load(CONTEXT + component[:, None] * 16 + d[None, :], valid[:, None], 0)
                tl.store(FEATURES + row[:, None] * 32 + d[None, :], data.to(tl.bfloat16), valid[:, None])
                direct = ((w & 255) - 128).to(tl.float32) / 127.0
                loss = (((w >> 8) & 255) - 128).to(tl.float32) / 127.0
                h = tl.where(second, (h1 & 15) - 6, (h3 & 7) - 4)
                carrier = tl.where(second, (h1 >> 4) & 1, h3 >> 3)
                isotope = (b >> 10) & 3
                count = ((b >> 24) & 255) + ((b >> 6) & 768)
                siblings = (w >> 16) & 255
                branch = (w >> 24) & 63
                available = tl.load(STARTS + component + 1, valid, 1) - tl.load(STARTS + component, valid, 0)
                support = tl.load(SUPPORT + 3 * component + phase, valid, 0)
                _write(
                    FEATURES,
                    row,
                    valid,
                    (
                        direct,
                        loss,
                        tl.abs(direct),
                        tl.abs(loss),
                        h,
                        carrier,
                        isotope,
                        second,
                        ring,
                        (branch & 15) != 0,
                        (branch >> 4) & 1,
                        branch >> 5,
                        count,
                        count.to(tl.float32) / available,
                        siblings,
                        support,
                    ),
                )


@triton.jit
def _pad(
    SIZE,
    CANDIDATE,
    LINK,
    SECOND,
    PHASE,
    COMPONENT,
    FEATURES,
    FAMILY,
    FAMILY_CANDIDATE,
    BUCKET,
    LIVE,
    E,
    F,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(SIZE)
    f = tl.load(SIZE + 1)
    tl.store(LIVE + row, row < n, row < E)
    tl.store(FAMILY_CANDIDATE + row + f, 0, row + f < F)
    tail = row + n
    valid = tail < E
    tl.store(CANDIDATE + tail, 0, valid)
    tl.store(LINK + tail, 0, valid)
    tl.store(SECOND + tail, 0, valid)
    tl.store(PHASE + tail, 0, valid)
    tl.store(COMPONENT + tail, 0, valid)
    tl.store(FAMILY + tail, 0, valid)
    tl.store(BUCKET + tail, 0, valid)
    tl.store(FEATURES + 8 * tail[:, None] + tl.arange(0, 8)[None, :], 0, valid[:, None])


class Store:
    """Additional static device columns. All reads share the immutable path schedule."""

    def __init__(
        self, cut, ring, capacity, limits, *, off, span, events, local, base, context, starts, support
    ):
        self.cut, self.ring = cut, ring
        self.c, _, self.r, _ = map(int, capacity)
        self.e, self.f, self.g = map(int, limits)
        self.device = cut.device
        n = len(base)
        m = len(events)
        k = len(context)
        if (
            cut.shape not in ((n * 128 + 1,), ((n + 1) * 128 + 1,))
            or min(self.c, self.r, self.e, self.f, self.g, n, k, m) <= 0
        ):
            raise ValueError("invalid path or observation size")
        if max(n * 256 + 2, m * 3, self.e * 32, k * 16, 2 * (self.c + self.r)) >= 2**31:
            raise ValueError("recurrent address range overflow")
        for x, shape, dtype in (
            (cut, cut.shape, torch.int32),
            (ring, cut.shape, torch.int32),
            (off, (n * 128 + 1,), torch.int32),
            (span, (n * 128 + 1, 2), torch.int32),
            (events, (m, 3), torch.int32),
            (local, (m,), torch.int32),
            (base, (n,), torch.int32),
            (context, (k, 16), torch.float16),
            (starts, (k + 1,), torch.int32),
            (support, (k, 3), torch.uint8),
        ):
            if x.device != self.device or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
                raise ValueError("misaligned recurrent device column")
        self.max_id = (len(cut) - 1) // 128 - 1
        self.off, self.span = off, span
        self.events, self.local, self.base = events, local, base
        self.context, self.starts, self.support = context, starts, support

    def batch(self, ids) -> Batch:
        if ids.ndim != 1 or ids.device != self.device or ids.dtype != torch.int32 or not ids.is_contiguous():
            raise ValueError("expected contiguous virtual ids on the same device")
        b = len(ids)
        if not 0 < b <= 1024:
            raise ValueError("invalid recurrent batch")
        e, f, g = self.e, self.f, self.g
        with torch.cuda.device(self.device):

            def empty(*shape, dtype=torch.int32):
                return torch.empty(shape, device=self.device, dtype=dtype)

            plan, size, error = empty(b, 6), empty(2), empty()
            _prefix[(1,)](
                ids,
                self.cut,
                self.ring,
                self.off,
                self.span,
                plan,
                size,
                error,
                len(self.base),
                self.max_id,
                self.c,
                self.r,
                e,
                f,
                g,
                b,
                triton.next_power_of_2(b),
            )
            candidate, link, second = empty(e), empty(e, 2), empty(e, dtype=torch.bool)
            phase, component, features = empty(e), empty(e), empty(e, 32, dtype=torch.bfloat16)
            family, family_candidate, bucket = empty(e), empty(f), empty(e)
            live = empty(e, dtype=torch.bool)
            _pack[(b * 128,)](
                plan,
                self.cut,
                self.ring,
                self.off,
                self.span,
                self.events,
                self.local,
                self.base,
                self.context,
                self.starts,
                self.support,
                candidate,
                link,
                second,
                phase,
                component,
                features,
                family,
                family_candidate,
                bucket,
                error,
                self.c,
                num_warps=1,
            )
            _pad[(triton.cdiv(max(e, f), 256),)](
                size,
                candidate,
                link.view(torch.int64),
                second,
                phase,
                component,
                features.view(torch.int64),
                family,
                family_candidate,
                bucket,
                live,
                e,
                f,
                256,
            )
            return Batch(
                candidate,
                link,
                second,
                phase,
                component,
                features,
                family,
                family_candidate,
                bucket,
                live,
                error.bool(),
                f,
                g,
            )
