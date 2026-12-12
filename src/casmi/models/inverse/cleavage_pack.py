"""Graph-capturable batches of theoretical cuts and their measured ion events.

Cuts are shared across every use of a drawing. Hits belong to one owner and
one candidate. The two CSR arrays are flattened in query, menu, then source
order. Only the chosen input rows change between CUDA graph replays.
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
    cut: Tensor  # [C,24]
    whole: Tensor  # [C,24]
    roots: Tensor  # [C,2,4]
    candidate: Tensor  # [C] local candidate, query * K + column
    cut_live: Tensor
    hit: Tensor  # [E,8]
    edge: Tensor  # [E] local cut, indexing the outputs above
    hit_live: Tensor
    overflow: Tensor  # [] reject the whole batch if true


@triton.jit
def _roots(OFF, CUT, SITES, ROOTS, ERROR):
    # Each distinct cut is projected exactly once. The signed graph axis
    # includes contractions for large molecules, so use u/v slots 0:2.
    draw = tl.program_id(0)
    start = tl.load(OFF + draw)
    end = tl.load(OFF + draw + 1)
    lane = tl.arange(0, 64)
    for i in tl.range(start, end, 32):
        cut = i + lane // 2
        live = cut < end
        site = tl.load(CUT + cut * 24 + lane % 2, live, 0).to(tl.int32)
        val = tl.load(SITES + (draw * 48 + site) * 2, live & (site < 48), 0)
        if tl.max((live & ((val & 255) == 0)).to(tl.int32), 0) != 0:
            tl.atomic_or(ERROR, 1, sem="relaxed")
        tl.store(ROOTS + cut * 2 + lane % 2, val, live)


@triton.jit
def _prefix(IDS, C_OFF, H_OFF, PLAN, SIZES, ERROR, N, C, E, B, K: tl.constexpr, BLOCK: tl.constexpr):
    q = tl.arange(0, BLOCK)
    ids = tl.load(IDS + q, q < B, 0)
    invalid = (ids < 0) | (ids >= N)
    first = tl.where(invalid, 0, ids) * K
    c0 = tl.load(C_OFF + first)
    h0 = tl.load(H_OFF + first)
    c1 = tl.load(C_OFF + first + K)
    h1 = tl.load(H_OFF + first + K)
    nc = tl.where(q < B, c1 - c0, 0)
    nh = tl.where(q < B, h1 - h0, 0)
    cuts = tl.sum(nc, 0)
    hits = tl.sum(nh, 0)
    bad = (cuts > C) | (hits > E) | (tl.max(invalid.to(tl.int32), 0) != 0)
    tl.store(ERROR, bad.to(tl.int32))
    tl.store(SIZES, tl.where(bad, 0, cuts))
    tl.store(SIZES + 1, tl.where(bad, 0, hits))
    # Add a constant shift to every source CSR position in the same query.
    tl.store(PLAN + 3 * q, first, q < B)
    tl.store(PLAN + 3 * q + 1, tl.cumsum(nc, 0) - c1, q < B)
    tl.store(PLAN + 3 * q + 2, tl.cumsum(nh, 0) - h1, q < B)


@triton.jit
def _pack(
    PLAN,
    SIZES,
    INDEX,
    C_OFF,
    RAW_OFF,
    H_OFF,
    CUTS,
    WHOLE,
    ROOTS,
    HITS,
    CUT,
    MOL,
    UV,
    CANDIDATE,
    HIT,
    EDGE,
    ERROR,
    K: tl.constexpr,
):
    # One warp handles a candidate. Copy physical rows as three 64-bit
    # words, paired roots and hit records as a single word each.
    row = tl.program_id(0)
    if tl.load(SIZES) != 0:
        owner = PLAN + row // K * 3
        slot = tl.load(owner) + row % K
        c = tl.load(C_OFF + slot)
        n = tl.load(C_OFF + slot + 1) - c
        h = tl.load(H_OFF + slot)
        end = tl.load(H_OFF + slot + 1)
        head = c + tl.load(owner + 1)
        draw = tl.load(INDEX + slot)
        src = tl.load(RAW_OFF + draw)
        lane = tl.arange(0, 32)
        for first in tl.range(0, n, 32):
            place = first + lane
            live = place < n
            out = head + place
            for d in tl.static_range(3):
                a = tl.load(CUTS + (src + place) * 3 + d, live, 0)
                w = tl.load(WHOLE + draw * 3 + d)
                tl.store(CUT + out * 3 + d, a, live)
                tl.store(MOL + out * 3 + d, w, live)
            tl.store(UV + out, tl.load(ROOTS + src + place, live, 0), live)
            tl.store(CANDIDATE + out, row, live)
        delta = tl.load(owner + 2)
        for first in tl.range(h, end, 32):
            pos = first + lane
            live = pos < end
            val = tl.load(HITS + pos, live, 0)
            local = (val.to(tl.int32) >> 8) & 255
            bad = live & (local >= n)
            if tl.max(bad.to(tl.int32), 0) != 0:
                tl.atomic_or(ERROR, 1, sem="relaxed")
            tl.store(HIT + pos + delta, val, live)
            tl.store(EDGE + pos + delta, tl.where(bad, 0, head + local), live)


@triton.jit
def _padding(SIZES, CUT, MOL, UV, CANDIDATE, LIVE_C, HIT, EDGE, LIVE_H, C, E, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    nc, nh = tl.load(SIZES), tl.load(SIZES + 1)
    tl.store(LIVE_C + row, row < nc, row < C)
    tl.store(LIVE_H + row, row < nh, row < E)
    # Shift the write stream to start at the first padded element.
    c = row + nc
    h = row + nh
    for j in tl.static_range(3):
        tl.store(CUT + c * 3 + j, 0, c < C)
        tl.store(MOL + c * 3 + j, 0, c < C)
    tl.store(UV + c, 0, c < C)
    tl.store(CANDIDATE + c, 0, c < C)
    tl.store(HIT + h, 0, h < E)
    tl.store(EDGE + h, 0, h < E)


def _layout(bridge, sites):
    index, raw, hit = bridge.index, bridge.cut_off, bridge.hit_off
    if index.ndim != 2 or not index.size or index.dtype != np.int32:
        raise ValueError("expected int32 [owner,offer] drawing index")
    size = len(bridge.whole)
    if index.min() < 0 or index.max() >= size:
        raise ValueError("drawing index outside the signed site axis")
    for array, shape, dtype in (
        (sites, (size, 48, 8), np.uint8),
        (bridge.whole, (size, 24), np.uint8),
        (bridge.cuts, (len(bridge.cuts), 24), np.uint8),
        (bridge.hits, (len(bridge.hits), 8), np.uint8),
        (raw, (size + 1,), np.int32),
        (hit, (index.size + 1,), np.int32),
    ):
        if array.shape != shape or array.dtype != dtype or not array.flags.c_contiguous:
            raise ValueError(f"expected contiguous {shape} {dtype}")
    if raw[0] or raw[1] or hit[0] or raw[-1] != len(bridge.cuts) or hit[-1] != len(bridge.hits):
        raise ValueError("incorrect bridge CSR extent")
    lengths = np.diff(raw)
    if lengths.min() < 0 or lengths.max() > 127 or (hit[1:] < hit[:-1]).any():
        raise ValueError("invalid bridge span")
    # Signed offsets into cuts belong to unique drawings. Only the active
    # menu length prefix is needed to recover the destination offsets.
    expanded = np.empty(index.size + 1, np.int32)
    expanded[0] = 0
    expanded[1:] = lengths[index.ravel()]
    if expanded.sum(dtype=np.int64) >= 2**31:
        raise ValueError("active menu exceeds int32 addressing")
    expanded.cumsum(dtype=np.int32, out=expanded)
    width = index.shape[1]
    cost = np.stack([np.diff(x[::width]) for x in (expanded, hit)], 1).astype(np.int64)
    if ((cost[:, 0] == 0) & (cost[:, 1] != 0)).any():
        raise ValueError("hits without any theoretical cuts")
    return expanded, cost


def reference(bridge, sites, ids: np.ndarray, max_cuts: int, max_hits: int) -> Batch:
    """Independent CPU fixture and fidelity oracle for the two CSR address maps."""
    nc, nh = max_cuts, max_hits
    fields = (
        np.zeros((nc, 24), np.uint8),
        np.zeros((nc, 24), np.uint8),
        np.zeros((nc, 2, 4), np.uint8),
        np.zeros(nc, np.int32),
        np.zeros(nc, bool),
        np.zeros((nh, 8), np.uint8),
        np.zeros(nh, np.int32),
        np.zeros(nh, bool),
        np.zeros((), bool),
    )
    result = Batch(*map(torch.from_numpy, fields))
    cut, whole, roots, candidate, cut_live, hit, edge, hit_live, overflow = fields
    if ((ids < 0) | (ids >= len(bridge.index))).any():
        overflow[...] = True
        return result
    width = bridge.index.shape[1]
    draw = bridge.index[ids].ravel()
    slot = (ids[:, None] * width + np.arange(width)).ravel()
    lo, hi = bridge.cut_off[draw], bridge.hit_off[slot]
    sizes = bridge.cut_off[draw + 1] - lo
    hits = bridge.hit_off[slot + 1] - hi
    n, m = int(sizes.sum()), int(hits.sum())
    if n > nc or m > nh:
        overflow[...] = True
        return result
    offsets = sizes.cumsum() - sizes
    candidate[:n] = np.repeat(np.arange(len(draw)), sizes)
    physical = np.repeat(lo - offsets, sizes) + np.arange(n)
    cut[:n] = bridge.cuts[physical]
    owners = draw[candidate[:n]]
    whole[:n] = bridge.whole[owners]
    roots[:n] = sites[owners[:, None], cut[:n, :2], :4]
    cut_live[:n] = True
    physical = np.repeat(hi + hits - hits.cumsum(), hits) + np.arange(m)
    hit[:m] = bridge.hits[physical]
    edge[:m] = np.repeat(offsets, hits) + hit[:m, 1]
    hit_live[:m] = True
    if (hit[:m, 1] >= np.repeat(sizes, hits)).any():
        raise ValueError("event points outside its candidate's cut span")
    return result


class Store:
    """Resident incidence and root data. Only the NumPy cost schedule stays on host."""

    def __init__(self, bridge, sites: np.ndarray, device):
        expanded, self.cost = _layout(bridge, sites)
        self.width = int(bridge.index.shape[1])
        self.device = torch.device(device)
        if self.device.type == "cpu":
            self._fixture = (bridge, sites)
            return
        if self.device.type != "cuda":
            raise ValueError("expected CPU fixtures or CUDA device")

        def upload(array):
            # Immutable mapped arrays are never written. A copy lives in device storage.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                return torch.from_numpy(np.asarray(array)).to(self.device)

        with torch.cuda.device(self.device):
            self.index = upload(bridge.index)
            self.device = self.index.device
            self.raw_off = upload(bridge.cut_off)
            self.c_off = upload(expanded)
            self.h_off = upload(bridge.hit_off)
            self.cuts = upload(bridge.cuts)
            n = len(bridge.cuts)
            self.roots = torch.empty((n, 2), dtype=torch.int32, device=self.device)
            error = torch.zeros((), device=self.device, dtype=torch.int32)
            if n:
                _roots[(len(bridge.whole),)](
                    self.raw_off,
                    self.cuts,
                    upload(sites).view(torch.int32),
                    self.roots,
                    error,
                    num_warps=1,
                )
            if error.item():
                raise ValueError("cut refers to an absent atom site")
            self.whole = upload(bridge.whole)
            self.hits = upload(bridge.hits)

    def batch(self, ids: Tensor, max_cuts: int, max_hits: int) -> Batch:
        """Dense zero-padded outputs. Reject over-capacity batches on the device."""
        if ids.dtype != torch.int32 or ids.ndim != 1 or ids.device != self.device or not ids.is_contiguous():
            raise ValueError("expected contiguous int32 query IDs on the store device")
        c, h = int(max_cuts), int(max_hits)
        b = len(ids)
        if min(c, h) < 0 or not b or max(c * 3, h, b * self.width) >= 2**31:
            raise ValueError("invalid static capacity or empty batch")
        if self.device.type == "cpu":
            return reference(*self._fixture, ids.numpy(), c, h)
        with torch.cuda.device(self.device):

            def empty(*shape, dtype=torch.uint8):
                return torch.empty(shape, device=self.device, dtype=dtype)

            plan = empty(b, 3, dtype=torch.int32)
            sizes = empty(2, dtype=torch.int32)
            error = empty(dtype=torch.int32)
            _prefix[(1,)](
                ids,
                self.c_off,
                self.h_off,
                plan,
                sizes,
                error,
                len(self.cost),
                c,
                h,
                b,
                self.width,
                triton.next_power_of_2(b),
            )
            cut, whole, roots = empty(c, 24), empty(c, 24), empty(c, 2, 4)
            candidate, cut_live = empty(c, dtype=torch.int32), empty(c, dtype=torch.bool)
            hit, edge, hit_live = empty(h, 8), empty(h, dtype=torch.int32), empty(h, dtype=torch.bool)
            packed = (cut.view(torch.int64), whole.view(torch.int64), roots.view(c, 8).view(torch.int64))
            measured = hit.view(torch.int64)
            _pack[(b * self.width,)](
                plan,
                sizes,
                self.index,
                self.c_off,
                self.raw_off,
                self.h_off,
                self.cuts.view(torch.int64),
                self.whole.view(torch.int64),
                self.roots.view(torch.int64),
                self.hits.view(torch.int64),
                *packed,
                candidate,
                measured,
                edge,
                error,
                self.width,
                num_warps=1,
            )
            if c or h:
                _padding[(triton.cdiv(max(c, h), 256),)](
                    sizes, *packed, candidate, cut_live, measured, edge, hit_live, c, h, 256
                )
            return Batch(cut, whole, roots, candidate, cut_live, hit, edge, hit_live, error.bool())
