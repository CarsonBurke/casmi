"""Exact comparison of issued physical explanations without atom-index aliases."""

from __future__ import annotations

import numba as nb
import numpy as np

from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import observed_tail_contrast as tolerance
from scripts.discovery import path_isotope as physical
from scripts.discovery import rel_ions_encode as enc
from scripts.discovery.prospective_frame import require

LEVELS = ("prefix", "broad", "precise", "ticks", "formula", "joint", "multiplicity", "context", "inventory")


@nb.njit(cache=True, inline="always")
def context(first, ring, h, primary, parent):
    """Keep H and carrier state, the cut family and unordered bond types."""
    if primary:
        kind = 0
        left, right = np.int64(first[h[1], 4]), 0
        transfer = np.int64(h[3] & 7) - 4
        declared = np.int64(h[3] >> 3)
    else:
        kind = 1 + np.int64(h[1] >> 6)
        transfer = np.int64(h[1] & 15) - 6
        declared = np.int64((h[1] >> 4) & 1)
        cuts = ring if kind == 2 else first
        a, b = np.int64(cuts[h[2], 4]), np.int64(cuts[h[3], 4])
        left, right = max(a, b), min(a, b)
    return (
        kind
        | (left << 4)
        | (right << 12)
        | ((transfer + 6) << 20)
        | (declared << 24)
        | (np.int64(parent) << 25)
    )


@nb.njit(cache=True)
def record(row, slot, columns, table, full, first, ring, out, n):
    single, dual, measurements, ids, elements = columns
    for kind in range(2):
        off, hits, iso = single if kind == 0 else dual
        for i in range(off[slot], off[slot + 1]):
            h = hits[i]
            peak = h[0]
            mark = ids[row, peak]
            if mark < 0 or n >= len(out):
                raise ValueError("wrong physical event extent")
            point = measurements[row, peak]
            carrier = np.int32(point[6])
            held = np.int64(iso[i])
            atom = np.int64(elements[row, peak]) + 1 if held else 0
            if held > 2 or (held and not 0 < atom <= 16):
                raise ValueError("invalid heavy isotope")
            u, v, w, _, ticks = physical._key(kind == 0, h, held, 0, table[carrier], full, first, ring)
            # Label element follows retained count in the upper bits of the final limb.
            w |= atom << 20
            tight = int(bool(tolerance.passband(h, np.float64(point[0]), np.float64(point[2])) & 4))
            out[n, 0] = 2 * np.int64(mark) + kind
            out[n, 1] = ticks
            out[n, 2] = u
            out[n, 3] = v
            out[n, 4] = w
            out[n, 5] = context(first, ring, h, kind == 0, carrier)
            out[n, 6] = tight
            n += 1
    return n


@nb.njit(cache=True)
def collect(row, col, inventory, table, starts, base, extra, out):
    index, whole, cut_off, cuts, ring_off, rings = inventory
    draw = index[row, col]
    width = index.shape[1]
    first = cuts[cut_off[draw] : cut_off[draw + 1]]
    ring = rings[ring_off[draw] : ring_off[draw + 1]]
    full = physical.packed(whole[draw], 8)
    n = record(row, row * width + col, base, table, full, first, ring, out, 0)
    prefix = n
    for k in range(starts[row], starts[row + 1]):
        n = record(k, k * width + col, extra, table, full, first, ring, out, n)
    return prefix, n


def bundle(v, two, iso, marks, code, declared):
    offsets, table, _ = channel.channels()
    branch = np.maximum((code & 15).astype(np.int32) - 1, 0)
    number = offsets[declared] + branch
    element = table[number, 4].astype(np.int8)
    return (v.hit_off, v.hits, iso), (two.off, two.hits, two.isotope), v.values, marks, element


def inputs(v, two, inc, t, b):
    require(
        np.array_equal(inc.bridge.index, v.index[inc.origin])
        and np.all(np.diff(inc.origin) >= 0)
        and np.array_equal(inc.base_occurrences, t.retained[v.owner]),
        "unaligned increment",
    )
    # Isotope identity is indexed by the original declared adduct, before modal reassignment.
    carriers = enc._adducts(b._vocab)[b.adduct_id, 0].astype(np.int32)
    assigned = np.repeat(carriers, np.diff(b.peak_off))
    origin = bundle(v, two, v.isotope, inc.base_occurrences, v.channel, assigned[inc.base_occurrences])
    extra = bundle(inc.bridge, inc.two, inc.isotope, inc.occurrences, inc.channel, assigned[inc.occurrences])
    starts = np.searchsorted(inc.origin, np.arange(len(v.index) + 1))
    inventory = v.index, v.whole, v.cut_off, v.cuts, two.ring_off, two.ring
    demand = (np.diff(v.hit_off) + np.diff(two.off)).reshape(v.index.shape)
    amount = (np.diff(inc.bridge.hit_off) + np.diff(inc.two.off)).reshape(inc.bridge.index.shape)
    np.add.at(demand, inc.origin, amount)
    return (inventory, channel.bridge.match.carriers(), starts, origin, extra), demand


def exact(x, *, multiset=False):
    raw = np.ascontiguousarray(x)
    if not len(raw):
        return b""
    flat = raw.view(np.dtype((np.void, raw.dtype.itemsize * raw.shape[1]))).ravel()
    return (np.sort(flat) if multiset else np.unique(flat)).tobytes()


def signatures(data, prefix, counts):
    """No digests. Compare the sorted raw byte strings themselves."""
    return (
        exact(data[:prefix, :1]),
        exact(data[:, :1]),
        exact(data[data[:, 6] != 0, :1]),
        exact(data[:, :2]),
        exact(data[:, [0, 2, 3, 4]]),
        exact(data[:, :5]),
        exact(data[:, :5], multiset=True),
        exact(data[:, :6], multiset=True),
        tuple(int(x) for x in counts),
    )


def equal(a, b):
    flags = np.array([u == v for u, v in zip(a, b, strict=True)])
    require(len(flags) == len(LEVELS) and flags[0], "lost prefix alias")
    initial = flags[1]
    flags[2:5] &= initial
    flags[5] &= flags[2:5].all()
    for j in range(6, len(flags)):
        flags[j] &= flags[j - 1]
    return flags


def evidence(v, two, inc, t, b, classes, target):
    n, k = classes.shape
    seen = np.flatnonzero(target < k)
    prefix = np.zeros_like(classes, dtype=bool)
    prefix[seen] = classes[seen] == classes[seen, target[seen], None]
    out = np.repeat(prefix[None], len(LEVELS), axis=0)
    live = prefix.sum(1) > 1
    physical_axis = np.full(n * k, -1, np.int64)
    available = v.position >= 0
    physical_axis[v.position[available]] = np.flatnonzero(available)
    require(np.all(physical_axis[prefix.ravel()] >= 0), "missing issued slot")
    args, demand = inputs(v, two, inc, t, b)
    buf = np.empty((int(demand.max()), 7), np.int64)
    trace = dict(comparisons=0, candidates=0, events=0, retained_events=0, largest=int(len(buf)))

    def witness(q, j):
        row, c = divmod(int(physical_axis[q * k + j]), k)
        h, m = collect(row, c, *args, buf)
        require(m == demand[row, c], "incomplete held occurrence list")
        draw = v.index[row, c]
        counts = (2 * (v.cut_off[draw + 1] - v.cut_off[draw]), *two.exposure[draw])
        trace["candidates"] += 1
        trace["events"] += m
        trace["retained_events"] += h
        return signatures(buf[:m], h, counts)

    for q in np.flatnonzero(live):
        truth = target[q]
        original = witness(q, truth)
        for j in np.flatnonzero(prefix[q]):
            if j == truth:
                continue
            out[:, q, j] = equal(original, witness(q, j))
            trace["comparisons"] += 1
    require(
        np.array_equal(out[0], prefix) and out[:, seen, target[seen]].all(), "lost anchor after refinement"
    )
    return dict(zip(LEVELS, out, strict=True)), trace
