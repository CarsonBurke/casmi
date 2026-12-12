"""Graph-capturable companion to cleavage_pack.Store for two-boundary events.

Directed address 2*c+d refers to retained endpoint d of a bond in
cat([k1.cut, two.ring]), including the static padding in k1.cut. The far
endpoint is address ^ 1. For a ring, .group is local to the candidate.
Only observed pair assignments expand per event. All boundaries and both
theoretical opportunity counts survive even for candidates without a hit.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor


class Batch(NamedTuple):
    whole: Tensor  # [B*K,24] original inventory
    exposure: Tensor  # [B*K,2] chain and ring products
    ring: Tensor  # [R,24] ordered ring prefix, never a product by itself
    ring_roots: Tensor  # [R,2,4] site attributes
    ring_candidate: Tensor  # [R] q*K+column
    group: Tensor  # [R] local series class
    ring_live: Tensor  # [R]
    hit: Tensor  # [E,8] original K2 event bytes
    candidate: Tensor  # [E] q*K+column
    link: Tensor  # [E,2] directed concatenated bond addresses
    hit_live: Tensor  # [E]
    overflow: Tensor  # [] reject all model results if true


def _layout(k1, bridge, two, sites):
    for name, expected in (("bridge", getattr(bridge, "sha256", "")), ("menu", getattr(bridge, "menu", ""))):
        given = getattr(two, name, "")
        if given and given != expected:
            raise ValueError("crossed K1 and K2 identities")
    index = bridge.index
    raw = two.ring_off
    hits = two.off
    n = len(bridge.whole)
    if k1.width != index.shape[1] or len(k1.cost) != len(index):
        raise ValueError("wrong companion K1 store")
    for a, shape, dtype in (
        (sites, (n, 48, 8), np.uint8),
        (two.ring, (len(two.ring), 24), np.uint8),
        (two.group, (len(two.ring),), np.uint8),
        (two.exposure, (n, 2), np.int32),
        (two.hits, (len(two.hits), 8), np.uint8),
        (raw, (n + 1,), np.int32),
        (hits, (index.size + 1,), np.int32),
    ):
        if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
            raise ValueError(f"expected contiguous {shape} {dtype}")
    if (
        raw[0]
        or raw[1]
        or hits[0]
        or raw[-1] != len(two.ring)
        or hits[-1] != len(two.hits)
        or two.exposure[0].any()
    ):
        raise ValueError("bad ring or hit extent")
    length = np.diff(raw)
    if np.any(length < 0) or np.any(length > 256) or np.any(hits[1:] < hits[:-1]) or np.any(two.exposure < 0):
        raise ValueError("invalid K2 spans")
    expanded = np.empty(index.size + 1, np.int32)
    expanded[0] = 0
    expanded[1:] = length[index.ravel()]
    if expanded.sum(dtype=np.int64) >= 2**31:
        raise ValueError("expanded ring address overflow")
    expanded.cumsum(dtype=np.int32, out=expanded)
    cost = np.stack((np.diff(expanded[:: k1.width]), np.diff(hits[:: k1.width])), axis=1).astype(np.int64)
    return expanded, cost


def reference(bridge, two, sites, ids, max_cuts, max_ring, max_hits):
    """Independent physical gather for CPU fixtures and parity checks."""
    width = bridge.index.shape[1]
    slots = len(ids) * width
    r, e = max_ring, max_hits
    arrays = (
        np.zeros((slots, 24), np.uint8),
        np.zeros((slots, 2), np.int32),
        np.zeros((r, 24), np.uint8),
        np.zeros((r, 2, 4), np.uint8),
        np.zeros(r, np.int32),
        np.zeros(r, np.uint8),
        np.zeros(r, bool),
        np.zeros((e, 8), np.uint8),
        np.zeros(e, np.int32),
        np.zeros((e, 2), np.int32),
        np.zeros(e, bool),
        np.zeros((), bool),
    )
    out = Batch(*map(torch.from_numpy, arrays))
    whole, exp, ring, roots, rc, group, rm, hit, cand, link, hm, error = arrays
    if np.any((ids < 0) | (ids >= len(bridge.index))):
        error[...] = True
        return out
    pos = (ids[:, None] * width + np.arange(width)).ravel()
    draw = bridge.index.ravel()[pos]
    c0 = bridge.cut_off[draw]
    first = two.ring_off[draw]
    head = two.off[pos]
    nc = bridge.cut_off[draw + 1] - c0
    nr = two.ring_off[draw + 1] - first
    nh = two.off[pos + 1] - head
    if nc.sum() > max_cuts or nr.sum() > r or nh.sum() > e:
        error[...] = True
        return out
    whole[:] = bridge.whole[draw]
    exp[:] = two.exposure[draw]
    cbase = nc.cumsum() - nc
    rbase = nr.cumsum() - nr
    n = int(nr.sum())
    source = np.repeat(first - rbase, nr) + np.arange(n)
    rc[:n] = np.repeat(np.arange(slots), nr)
    ring[:n] = two.ring[source]
    group[:n] = two.group[source]
    if np.any(ring[:n, :2] >= 48):
        raise ValueError("invalid ring site")
    roots[:n] = sites[draw[rc[:n], None], ring[:n, :2], :4]
    if np.any(roots[:n, :, 0] == 0):
        raise ValueError("absent ring root")
    rm[:n] = True
    m = int(nh.sum())
    cand[:m] = np.repeat(np.arange(slots), nh)
    ordinal = cand[:m]
    addresses = np.repeat(head + nh - nh.cumsum(), nh) + np.arange(m)
    hit[:m] = two.hits[addresses]
    mode = hit[:m, 1] >> 5
    is_ring = mode >= 2
    local = hit[:m, 2:4].astype(np.int32)
    length = np.where(is_ring, nr[ordinal], nc[ordinal])
    if (
        np.any(mode > 3)
        or np.any(local >= length[:, None])
        or np.any(local[:, 0] == local[:, 1])
        or np.any((hit[:m, 1] & 15) > 12)
        or np.any(hit[:m, 0] >= 96)
    ):
        raise ValueError("invalid K2 event")
    pair = rbase[ordinal[is_ring], None] + local[is_ring]
    if np.any(group[pair[:, 0]] != group[pair[:, 1]]) or np.any(pair[:, 0] <= pair[:, 1]):
        raise ValueError("inconsistent ring pair")
    start = np.where(is_ring, max_cuts + rbase[ordinal], cbase[ordinal])
    link[:m] = 2 * (start[:, None] + local)
    link[:m, 0] += mode & 1
    link[:m, 1] += mode != 3
    hm[:m] = True
    return out


@triton.jit
def _roots(RAW, RING, SITES, UV, ERROR):
    draw = tl.program_id(0)
    start = tl.load(RAW + draw)
    end = tl.load(RAW + draw + 1)
    lane = tl.arange(0, 32)
    for base in tl.range(start, end, 32):
        row = base + lane
        live = row < end
        code = tl.load(RING + row * 3, live, 0).to(tl.int32)
        u = code & 255
        v = (code >> 8) & 255
        a = tl.load(SITES + draw * 48 + u, live & (u < 48), 0).to(tl.uint32)
        b = tl.load(SITES + draw * 48 + v, live & (v < 48), 0).to(tl.uint32)
        bad = live & (((a & 255) == 0) | ((b & 255) == 0))
        if tl.max(bad.to(tl.int32), 0) != 0:
            tl.atomic_or(ERROR, 1, sem="relaxed")
        tl.store(UV + row, a.to(tl.uint64) | (b.to(tl.uint64) << 32), live)


@triton.jit
def _prefix(
    IDS, C_OFF, R_OFF, H_OFF, PLAN, SIZES, ERROR, N, C, R, E, B, K: tl.constexpr, BLOCK: tl.constexpr
):
    q = tl.arange(0, BLOCK)
    live = q < B
    ids = tl.load(IDS + q, live, 0)
    invalid = (ids < 0) | (ids >= N)
    slot = tl.where(invalid, 0, ids) * K
    c = tl.load(C_OFF + slot + K)
    r = tl.load(R_OFF + slot + K)
    e = tl.load(H_OFF + slot + K)
    pc = tl.cumsum(tl.where(live, c - tl.load(C_OFF + slot), 0), 0)
    pr = tl.cumsum(tl.where(live, r - tl.load(R_OFF + slot), 0), 0)
    pe = tl.cumsum(tl.where(live, e - tl.load(H_OFF + slot), 0), 0)
    nc, nr, ne = tl.max(pc, 0), tl.max(pr, 0), tl.max(pe, 0)
    bad = (nc > C) | (nr > R) | (ne > E) | (tl.max(invalid.to(tl.int32), 0) != 0)
    tl.store(ERROR, bad.to(tl.int32))
    tl.store(SIZES, tl.where(bad, 0, nr))
    tl.store(SIZES + 1, tl.where(bad, 0, ne))
    tl.store(SIZES + 2, bad.to(tl.int32))
    tl.store(PLAN + q * 4, slot, live)
    tl.store(PLAN + q * 4 + 1, pc - c, live)
    tl.store(PLAN + q * 4 + 2, pr - r, live)
    tl.store(PLAN + q * 4 + 3, pe - e, live)


@triton.jit
def _pack(
    PLAN,
    SIZES,
    INDEX,
    C_OFF,
    R_OFF,
    RAW,
    H_OFF,
    RING,
    UV,
    GROUP,
    THEORY,
    MOL,
    HITS,
    WHOLE,
    EXPOSURE,
    CUT,
    ROOTS,
    RC,
    CLASS,
    HIT,
    CAND,
    LINK,
    ERROR,
    C,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    plan = PLAN + (row // K) * 4
    valid = tl.load(SIZES + 2) == 0
    slot = tl.load(plan) + row % K
    draw = tl.load(INDEX + slot, valid, 0)
    for d in tl.static_range(3):
        val = tl.load(MOL + draw * 3 + d, valid, 0)
        tl.store(WHOLE + row * 3 + d, val)
    tl.store(EXPOSURE + row, tl.load(THEORY + draw, valid, 0))
    if valid:
        c = tl.load(C_OFF + slot)
        cn = tl.load(C_OFF + slot + 1) - c
        cbase = c + tl.load(plan + 1)
        r = tl.load(R_OFF + slot)
        rn = tl.load(R_OFF + slot + 1) - r
        rbase = r + tl.load(plan + 2)
        src = tl.load(RAW + draw)
        lane = tl.arange(0, 32)
        for base in tl.range(0, rn, 32):
            t = base + lane
            live = t < rn
            out = rbase + t
            for d in tl.static_range(3):
                tl.store(CUT + out * 3 + d, tl.load(RING + (src + t) * 3 + d, live, 0), live)
            tl.store(ROOTS + out, tl.load(UV + src + t, live, 0), live)
            tl.store(CLASS + out, tl.load(GROUP + src + t, live, 0), live)
            tl.store(RC + out, row, live)
        begin = tl.load(H_OFF + slot)
        end = tl.load(H_OFF + slot + 1)
        delta = tl.load(plan + 3)
        for first in tl.range(begin, end, 32):
            pos = first + lane
            live = pos < end
            raw = tl.load(HITS + pos, live, 0)
            low = raw.to(tl.int32)
            p = low & 255
            code = (low >> 8) & 255
            mode = code >> 5
            i = (low >> 16) & 255
            j = (low >> 24) & 255
            ring = mode >= 2
            n = tl.where(ring, rn, cn)
            pair = live & ring & (i < n) & (j < n)
            gi = tl.load(GROUP + src + i, pair, 0)
            gj = tl.load(GROUP + src + j, pair, 0)
            bad = live & (
                (p >= 96)
                | ((code & 15) > 12)
                | (mode > 3)
                | (i >= n)
                | (j >= n)
                | (i == j)
                | (ring & ((i <= j) | (gi != gj)))
            )
            if tl.max(bad.to(tl.int32), 0) != 0:
                tl.atomic_or(ERROR, 1, sem="relaxed")
            address = tl.where(ring, C + rbase, cbase)
            dst = pos + delta
            left = 2 * (address + i) + (mode & 1)
            right = 2 * (address + j) + (mode != 3).to(tl.int32)
            tl.store(HIT + dst, raw, live)
            tl.store(CAND + dst, row, live)
            tl.store(LINK + 2 * dst, tl.where(bad, 0, left), live)
            tl.store(LINK + 2 * dst + 1, tl.where(bad, 0, right), live)


@triton.jit
def _pad(SIZES, RING, ROOTS, RC, GROUP, LIVE_R, HITS, CAND, LINK, LIVE_H, R, E, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nr, ne = tl.load(SIZES), tl.load(SIZES + 1)
    tl.store(LIVE_R + row, row < nr, row < R)
    tl.store(LIVE_H + row, row < ne, row < E)
    r = row + nr
    h = row + ne
    for d in tl.static_range(3):
        tl.store(RING + r * 3 + d, 0, r < R)
    tl.store(ROOTS + r, 0, r < R)
    tl.store(RC + r, 0, r < R)
    tl.store(GROUP + r, 0, r < R)
    tl.store(HITS + h, 0, h < E)
    tl.store(CAND + h, 0, h < E)
    tl.store(LINK + h, 0, h < E)


class Store:
    """Static K2 arrays sharing the uploaded K1 inventory and menu indices."""

    def __init__(self, k1_store, bridge, two, sites):
        expanded, self.cost = _layout(k1_store, bridge, two, sites)
        self.width = k1_store.width
        self.device = k1_store.device
        self.k1 = k1_store
        if self.device.type == "cpu":
            self._fixture = (bridge, two, sites)
            return

        def upload(array):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                value = torch.from_numpy(np.asarray(array))
                # A zero-length NumPy allocation can have zero byte stride.
                # Reinterpreting its empty rows as words still requires stride 1.
                if not value.numel():
                    return torch.empty(value.shape, device=self.device, dtype=value.dtype)
                return value.to(self.device)

        with torch.cuda.device(self.device):
            self.r_off = upload(expanded)
            self.raw = upload(two.ring_off)
            self.h_off = upload(two.off)
            self.ring = upload(two.ring).view(torch.int64)
            self.group = upload(two.group)
            self.exposure = upload(two.exposure).view(torch.int64)
            self.roots = torch.empty(len(two.ring), dtype=torch.int64, device=self.device)
            if len(two.ring):
                error = torch.zeros((), dtype=torch.int32, device=self.device)
                _roots[(len(bridge.whole),)](
                    self.raw, self.ring, upload(sites).view(torch.int64), self.roots, error, num_warps=1
                )
                if error.item():
                    raise ValueError("ring endpoint not present on native site axis")
            self.hits = upload(two.hits).view(torch.int64)

    def batch(self, ids: Tensor, max_cuts: int, max_ring: int, max_hits: int) -> Batch:
        """Align with k1.batch(ids,max_cuts,...). Capacity failures set overflow."""
        c, r, e = map(int, (max_cuts, max_ring, max_hits))
        if ids.ndim != 1 or not ids.is_contiguous() or ids.dtype != torch.int32 or ids.device != self.device:
            raise ValueError("expected int32 owner ids on the store device")
        b = len(ids)
        n = b * self.width
        if not b or min(c, r, e) < 0 or max(3 * (c + r), 2 * e, 3 * n) >= 2**31:
            raise ValueError("invalid two-cut capacity")
        if self.device.type == "cpu":
            return reference(*self._fixture, ids.numpy(), c, r, e)
        with torch.cuda.device(self.device):

            def empty(*shape, dtype=torch.uint8):
                return torch.empty(shape, dtype=dtype, device=self.device)

            plan = empty(b, 4, dtype=torch.int32)
            sizes = empty(3, dtype=torch.int32)
            error = empty(dtype=torch.int32)
            _prefix[(1,)](
                ids,
                self.k1.c_off,
                self.r_off,
                self.h_off,
                plan,
                sizes,
                error,
                len(self.cost),
                c,
                r,
                e,
                b,
                self.width,
                triton.next_power_of_2(b),
            )
            whole = empty(n, 24)
            exposure = empty(n, 2, dtype=torch.int32)
            ring, roots = empty(r, 24), empty(r, 2, 4)
            rc, group = empty(r, dtype=torch.int32), empty(r)
            cand, link = empty(e, dtype=torch.int32), empty(e, 2, dtype=torch.int32)
            hit = empty(e, 8)
            live_r, live_h = empty(r, dtype=torch.bool), empty(e, dtype=torch.bool)
            ring_out = (ring.view(torch.int64), roots.view(r, 8).view(torch.int64), rc, group)
            measured = hit.view(torch.int64)
            _pack[(n,)](
                plan,
                sizes,
                self.k1.index,
                self.k1.c_off,
                self.r_off,
                self.raw,
                self.h_off,
                self.ring,
                self.roots,
                self.group,
                self.exposure,
                self.k1.whole.view(torch.int64),
                self.hits,
                whole.view(torch.int64),
                exposure.view(torch.int64),
                *ring_out,
                measured,
                cand,
                link,
                error,
                c,
                self.width,
                num_warps=1,
            )
            if r or e:
                _pad[(triton.cdiv(max(r, e), 256),)](
                    sizes, *ring_out, live_r, measured, cand, link.view(torch.int64), live_h, r, e, 256
                )
            return Batch(
                whole, exposure, ring, roots, rc, group, live_r, hit, cand, link, live_h, error.bool()
            )
