from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit


class Counts(NamedTuple):
    offsets: np.ndarray
    codes: np.ndarray
    values: np.ndarray


@njit(cache=True, inline="always")
def _insert(low, high, epoch, keys, stamp, freq, mask):
    h = (low ^ (high * np.uint64(0x517CC1B727220A95))) * np.uint64(0x9E3779B97F4A7C15)
    t = int(np.int64(h >> np.uint64(32))) & mask
    while stamp[t] == epoch:
        if keys[t, 0] == low and keys[t, 1] == high:
            freq[t] += 1
            return t
        t = (t + 1) & mask
    stamp[t] = epoch
    keys[t, 0], keys[t, 1] = low, high
    freq[t] = 1
    return t


@njit(cache=True, nogil=True)
def _section(first, last, whole, off, cuts, bits, ro, ring, group, offsets, slots, capacity, overlap_draw):
    result = np.empty(offsets[last] - offsets[first], np.uint16)
    keys = np.empty((slots, 2), np.uint64)
    stamp = np.full(slots, -1, np.int32)
    freq = np.empty(slots, np.uint16)
    ids = np.empty(capacity, np.int32)
    mask = slots - 1
    primary = np.empty(512, np.uint16)
    for d in range(first, last):
        u, v = whole[d, 1], whole[d, 2]
        a, b = off[d], off[d + 1]
        start, end = ro[d], ro[d + 1]
        n = 0
        for i in range(a, b):
            x, y = cuts[i, 1], cuts[i, 2]
            ids[n] = _insert(x, y, d, keys, stamp, freq, mask)
            ids[n + 1] = _insert(u - x, v - y, d, keys, stamp, freq, mask)
            n += 2
        for k in range(n):
            primary[k] = freq[ids[k]]
        for i in range(a, b):
            x, y = cuts[i, 1], cuts[i, 2]
            for j in range(a, i):
                l, h = cuts[j, 1], cuts[j, 2]
                overlap = (bits[i, 0] & bits[j, 0]) | (bits[i, 1] & bits[j, 1])
                if overlap == 0:
                    p, q = u - x - l, v - y - h
                elif x > l or (x == l and y > h):
                    p, q = x - l, y - h
                else:
                    p, q = l - x, h - y
                ids[n] = _insert(p, q, d, keys, stamp, freq, mask)
                n += 1
        head = start
        for i in range(start, end):
            if group[head] != group[i]:
                head = i
            for j in range(head, i):
                if n + 2 > capacity:
                    raise ValueError("ring exposure exceeds scratch")
                x = ring[i, 1] - ring[j, 1]
                y = ring[i, 2] - ring[j, 2]
                ids[n] = _insert(x, y, d, keys, stamp, freq, mask)
                ids[n + 1] = _insert(u - x, v - y, d, keys, stamp, freq, mask)
                n += 2
        if n != offsets[d + 1] - offsets[d]:
            raise ValueError("wrong theoretical product count")
        if overlap_draw is not None:
            for k in range(2 * (b - a)):
                if freq[ids[k]] > primary[k]:
                    overlap_draw[d] = True
                    break
        dest = offsets[d] - offsets[first]
        for k in range(n):
            result[dest + k] = freq[ids[k]]
    return result


@njit(cache=True, nogil=True)
def _encode(m, lookup, values, size, out):
    for i in range(len(m)):
        t = m[i]
        c = lookup[t]
        if c < 0:
            if size >= len(values):
                raise ValueError("more than 256 distinct product multiplicities")
            values[size] = t
            lookup[t] = size
            c = size
            size += 1
        out[i] = c
    return size


def _layout(bridge, two):
    n = len(bridge.whole)
    for a, dtype, shape in (
        (bridge.whole, np.uint8, (n, 24)),
        (bridge.cut_off, np.int32, (n + 1,)),
        (bridge.cuts, np.uint8, (len(bridge.cuts), 24)),
        (bridge.mask, np.uint64, (len(bridge.cuts), 2)),
        (two.ring_off, np.int32, (n + 1,)),
        (two.ring, np.uint8, (len(two.ring), 24)),
        (two.group, np.uint8, (len(two.ring),)),
        (two.exposure, np.int32, (n, 2)),
    ):
        if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
            raise ValueError("invalid physical array")
    co, ro = bridge.cut_off, two.ring_off
    if not n or co[0] or ro[0] or co[-1] != len(bridge.cuts) or ro[-1] != len(two.ring):
        raise ValueError("physical offset extent")
    c, r = np.diff(co), np.diff(ro)
    if np.any(c < 0) or np.any(c > 256) or np.any(r < 0) or np.any(r > 256):
        raise ValueError("invalid physical span")
    chain, arc = two.exposure.T
    if not np.array_equal(chain, c * (c - 1) // 2) or np.any(arc < 0) or np.any(arc > r * (r - 1)):
        raise ValueError("inconsistent chain or ring exposure")
    length = 2 * c + chain + arc
    if length[0] or np.any((bridge.whole[:, 0] != 0) & (length != 0)):
        raise ValueError("path emitted for empty or disconnected drawing")
    if length.max() > 65535 or length.sum() >= 2**31:
        raise ValueError("physical address overflow")
    offsets = np.empty(n + 1, np.int32)
    offsets[0] = 0
    length.cumsum(out=offsets[1:])
    return offsets, length


def build(bridge, two, *, workers=1, destination=None, overlap_draw=None):
    pin = getattr(two, "bridge", "")
    if pin and pin != getattr(bridge, "sha256", ""):
        raise ValueError("crossed inventory releases")
    offsets, lengths = _layout(bridge, two)
    size = int(offsets[-1])
    if destination is None:
        codes = np.empty(size, np.uint8)
    else:
        codes = np.memmap(destination, mode="w+", dtype=np.uint8, shape=size)
    n = len(lengths)
    if overlap_draw is not None:
        if overlap_draw.shape != (n,) or overlap_draw.dtype != np.bool_:
            raise ValueError("wrong overlap axis")
        overlap_draw[:] = False
    lookup = np.full(65536, -1, np.int16)
    lookup[1] = 0
    values = np.ones(256, np.uint16)
    count = 1
    args = (
        bridge.whole.view(np.uint64),
        bridge.cut_off,
        bridge.cuts.view(np.uint64),
        bridge.mask,
        two.ring_off,
        two.ring.view(np.uint64),
        two.group,
        offsets,
    )

    def part(start):
        stop = min(start + 8192, n)
        capacity = int(lengths[start:stop].max())
        slots = 1 << (max(capacity * 2, 1) - 1).bit_length()
        return offsets[start], offsets[stop], _section(start, stop, *args, slots, capacity, overlap_draw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        starts = range(0, n, 8192)
        for i in range(0, len(starts), 2 * workers):
            for a, b, row in pool.map(part, starts[i : i + 2 * workers]):
                count = _encode(row, lookup, values, count, codes[a:b])
    return Counts(offsets, codes, values[:count].copy())


ROOT = Path("data/tmp/discovery_path_multiplicity_20261212")


def enumerate_products(bridge, two, draw):
    parent = bridge.whole[draw, 8:].astype(np.int16)
    a, b = bridge.cut_off[draw : draw + 2]
    c, d = two.ring_off[draw : draw + 2]
    cut = bridge.cuts[a:b, 8:].astype(np.int16)
    mask = bridge.mask[a:b]
    ring = two.ring[c:d, 8:].astype(np.int16)
    group = two.group[c:d]
    result = [v for x in cut for v in (x, parent - x)]
    for i, x in enumerate(cut):
        for j, y in enumerate(cut[:i]):
            inter = mask[i] & mask[j]
            if not inter.any():
                result.append(parent - x - y)
            elif np.array_equal(inter, mask[j]):
                result.append(x - y)
            elif np.array_equal(inter, mask[i]):
                result.append(y - x)
            else:
                raise ValueError("nonlaminar masks")
    for i, x in enumerate(ring):
        for j, y in enumerate(ring[:i]):
            if group[i] == group[j]:
                result.extend((x - y, parent + y - x))
    if result:
        matrix = np.stack(result)
        if np.any(matrix < 0) or np.any(matrix > parent):
            raise ValueError("impossible composition")
    return [v.tobytes() for v in result]


def load(bridge, two, root=ROOT):
    path = Path(root) / bridge.role
    receipt_path = path / "receipt.json"
    if not receipt_path.is_file():
        return build(bridge, two)
    doc = json.loads(receipt_path.read_text())
    if doc["physical"] != len(bridge.whole):
        raise ValueError("wrong multiplicity projection")
    n = doc["physical"]
    return Counts(
        np.memmap(path / "offsets", dtype="<i4", mode="r", shape=(n + 1,)),
        np.memmap(path / "codes", dtype="u1", mode="r", shape=(doc["products"],)),
        np.memmap(path / "values", dtype="<u2", mode="r", shape=(len(doc["histogram"]),)),
    )
