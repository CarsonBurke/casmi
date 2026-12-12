"""One direct mass lookup per directed branch on a virtual receptor.

Each projected measurement is indexed once across all its possible H
transfers. Its three shifted windows share one search and one physical
admissibility check. The complementary error is looked up only for direct
contacts. The original K1/K2 geometry, isotope accounting and H budgets
are immutable. There is no clipping or top-k on matched routes.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from scripts.discovery import ion_bridge_match as one
from scripts.discovery import ion_two_cut_match as two
from scripts.discovery import observed_ion_pages as pages
from scripts.discovery import recurrence_routes as cluster
from scripts.discovery.refit_model_data import require

BINS = 16384
SCALE = 16


class Profile(NamedTuple):
    owners: np.ndarray  # physical owner of each virtual row
    cells: np.ndarray  # virtual row -> alternate adduct continuations
    index: np.ndarray  # virtual row x original slot -> continuation id
    start: np.ndarray  # continuation -> scan choice
    choices: np.ndarray
    scans: np.ndarray  # physical owner -> physical scan
    scan_id: np.ndarray  # physical mark -> physical scan
    adduct: np.ndarray  # physical scan -> declared carrier id


class Chemistry(NamedTuple):
    initial: np.ndarray
    hypotheses: np.ndarray
    ids: np.ndarray
    carriers: np.ndarray


class Geometry(NamedTuple):
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    mask: np.ndarray
    ring_off: np.ndarray
    ring: np.ndarray
    group: np.ndarray


class Index(NamedTuple):
    heads: np.ndarray
    links: np.ndarray
    keys: np.ndarray
    meta: np.ndarray
    atom: np.ndarray


def profiles(virtual, batch, x, carriers):
    """Preserve the existing candidate order even when a missing scan splits it."""
    cells = np.zeros(len(virtual.index) + 1, np.int32)
    address = np.full_like(virtual.index, -1)
    choices = []
    start = [0]
    for v, profile, take in pages._profiles(virtual, batch, x):
        cell = len(choices)
        cells[v + 1] += 1
        kept = take > 0
        require(np.all(address[v, kept] == -1), "repeated continuation")
        address[v, kept] = cell
        choices.append(profile)
        start.append(start[-1] + len(profile))
    require(np.array_equal(address >= 0, virtual.index > 0), "incomplete virtual continuation")
    return Profile(
        virtual.owner,
        cells.cumsum(dtype=np.int32),
        address,
        np.asarray(start, np.int32),
        np.concatenate(choices).astype(np.uint8),
        x.scans,
        np.repeat(np.arange(len(x.peaks) - 1, dtype=np.int32), np.diff(x.peaks)),
        np.ascontiguousarray(carriers[:, 0]),
    )


def chemistry():
    return Chemistry(*pages.modal.channels(), pages.modal.bridge.carriers())


def geometry(virtual, k2):
    return Geometry(
        virtual.whole, virtual.cut_off, virtual.cuts, virtual.mask, k2.ring_off, k2.ring, k2.group
    )


@njit(cache=True, nogil=True)
def _index(q, cell, source, data, chemistry, head):
    """Keys are neutral fragment masses. Each key spans all three controls."""
    head.fill(-1)
    a, b = data.starts[data.axis[q]], data.starts[data.axis[q + 1]]
    span = (2 * two.TRANSFER + 1) * 2 * max(1, b - a)
    keys = np.empty((span, 2), np.float64)
    meta = np.empty((span, 7), np.int32)
    links = np.empty((2 * span, 2), np.int32)
    n = cursor = 0
    for p in range(a, b):
        mark = data.marks[p]
        s = source.scan_id[mark]
        selected = source.choices[source.start[cell] + s - source.scans[q]] & 15
        target = chemistry.initial[source.adduct[s]] + max(0, selected - 1)
        code = chemistry.ids[target]
        adduct = chemistry.carriers[code]
        z = adduct[16]
        change = one._mass(adduct, 0)
        shift = chemistry.hypotheses[target, 2]
        element = int(chemistry.hypotheses[target, 4])
        heavy = int(chemistry.hypotheses[target, 5])
        original = data.row.observed[mark]
        mz = np.float64(np.float32(original[0]))
        gap = np.float64(np.float32(original[1] - original[0]))
        radius = original[3] + cluster.windows.SHIFT + 0.00001
        if radius > max(0.020, original[1] * 50e-6):
            raise ValueError("shoulder exceeds ordinary assignment window")
        for isotope in range(heavy + 1):
            part = isotope * shift / heavy if heavy else 0.0
            m = np.float64(np.float32(mz - part))
            loss = np.float64(np.float32(gap - (shift - part if heavy else 0.0)))
            if m <= 0:
                continue
            for carrier in range(2):
                if carrier and change == z * one.H:
                    continue
                pure = carrier and change == adduct[1] * one.H
                delta = change if carrier else z * one.H
                for h in range(-two.TRANSFER, two.TRANSFER + 1):
                    if n == len(keys):
                        keys = cluster._grow(keys)
                        meta = cluster._grow(meta)
                        links = cluster._grow(links)
                    center = m - delta + z * one.ELECTRON - h * one.H
                    keys[n, 0] = center
                    keys[n, 1] = loss - change + delta + h * one.H
                    meta[n, 0] = mark
                    meta[n, 1] = code
                    meta[n, 2] = carrier
                    meta[n, 3] = h
                    meta[n, 4] = abs(h + adduct[1] - z) if pure else 127
                    meta[n, 5] = element
                    meta[n, 6] = isotope + 4 * heavy
                    lo = int(np.floor((center - radius) * SCALE))
                    hi = int(np.floor((center + radius) * SCALE))
                    for key in range(lo, hi + 1):
                        if cursor == len(links):
                            links = cluster._grow(links)
                        bucket = key & (BINS - 1)
                        links[cursor, 0] = head[bucket]
                        links[cursor, 1] = n
                        head[bucket] = cursor
                        cursor += 1
                    n += 1
    return Index(head, links, keys, meta, chemistry.carriers)


@njit(cache=True, inline="always")
def _isotope(total, left, right, kind, element, adduct, carrier, heavy, isotope):
    if not heavy:
        return True
    if element < 0 or element == 1 or element >= 16:
        raise ValueError("invalid isotope coordinates")
    k = element + 8
    t, a, b = np.int32(total[k]), np.int32(left[k]), np.int32(right[k])
    if kind < 0:
        inside = a if kind == -1 else t - a
    else:
        inside = t - a - b if kind == 1 else t - a + b if kind == 3 else a - b
    if carrier:
        inside += adduct[element]
    return inside >= isotope and t + adduct[element] - inside >= heavy - isotope


@njit(cache=True)
def _emit(row, search, whole, local, i, j, kind, inside, outside, events, n):
    # Negative kinds are K1 directions. Nonnegative kinds are the signed K2 modes.
    k = search.heads[int(np.floor(inside * SCALE)) & (BINS - 1)]
    if k < 0:
        return events, n
    left, right = local[i], local[j]
    order = left[4] if kind < 0 else two._valence(left[4]) + two._valence(right[4])
    while k >= 0:
        z = search.links[k, 1]
        k = search.links[k, 0]
        h = search.meta[z, 3]
        if abs(h) > order or search.meta[z, 4] <= order:
            continue
        d = search.keys[z, 0] - inside
        p = search.meta[z, 0]
        if abs(d) > row.observed[p, 3] + cluster.windows.SHIFT + 0.00001:
            continue
        c = search.keys[z, 1] - outside
        d0, c0 = one._code(d), one._code(c)
        phase = cluster._phase(d0 * 1e-5, c0 * 1e-5, row.observed[p])
        if not phase:
            continue
        code = search.meta[z, 1]
        carrier = search.meta[z, 2]
        element = search.meta[z, 5]
        heavy = search.meta[z, 6] >> 2
        isotope = search.meta[z, 6] & 3
        adduct = search.atom[code]
        if not _isotope(whole, left, right, kind, element, adduct, carrier, heavy, isotope):
            continue
        if kind < 0:
            direction = -kind - 1
            if not one._feasible(whole, left, adduct, direction, carrier, h):
                continue
            identity = cluster.route(i, direction, h + 4 + 8 * carrier, 0, isotope, code, adduct[16], element)
        else:
            if not two._feasible(whole, left, right, kind, adduct, carrier, h):
                continue
            identity = cluster.route(
                h + 6 + 16 * carrier + 32 * kind, i, j, 1, isotope, code, adduct[16], element
            )
        events, n = cluster._put(events, n, p, identity, d0, c0, phase, row.group[p])
    return events, n


@njit(cache=True)
def _search(draw, inventory, search, x, mass, events):
    n = 0
    whole = inventory.whole[draw]
    total = one._mass(whole, 8)
    begin, end = inventory.cut_off[draw], inventory.cut_off[draw + 1]
    local = inventory.cuts[begin:end]
    if len(local) > 127:
        raise ValueError("K1 address overflow")
    for a in range(len(local)):
        m = one._mass(local[a], 8)
        mass[a] = m
        events, n = _emit(x, search, whole, local, a, a, -1, m, total - m, events, n)
        events, n = _emit(x, search, whole, local, a, a, -2, total - m, m, events, n)
        for b in range(a):
            if two.graph._inside(inventory.mask[begin + a, 0], inventory.mask[begin + a, 1], local[b, 2]):
                i, j, mode = a, b, 0
            elif two.graph._inside(inventory.mask[begin + b, 0], inventory.mask[begin + b, 1], local[a, 2]):
                i, j, mode = b, a, 0
            else:
                i, j, mode = a, b, 1
            m = total - mass[i] - mass[j] if mode else mass[i] - mass[j]
            events, n = _emit(x, search, whole, local, i, j, mode, m, total - m, events, n)
    begin, end = inventory.ring_off[draw], inventory.ring_off[draw + 1]
    local = inventory.ring[begin:end]
    if len(local) > 256:
        raise ValueError("K2 address overflow")
    first = 0
    for i in range(len(local)):
        mass[i] = one._mass(local[i], 8)
        if inventory.group[begin + i] != inventory.group[begin + first]:
            first = i
        for j in range(first, i):
            m = mass[i] - mass[j]
            events, n = _emit(x, search, whole, local, i, j, 2, m, total - m, events, n)
            events, n = _emit(x, search, whole, local, i, j, 3, total - m, m, events, n)
    return events, n


@njit(cache=True, nogil=True)
def project(rows, index, source, data, inventory, table):
    """All selected slots in precisely their original signed virtual order."""
    width = index.shape[1]
    x = cluster.scratch(data.row)
    events = np.empty((256, 6), np.int64)
    head = np.empty(BINS, np.int32)
    off = np.zeros(len(rows) * width + 1, np.int32)
    out = np.empty((max(32, len(rows) * width * 32), cluster.WIDTH), np.uint8)
    mass = np.empty(256)
    cursor = 0
    for r, v in enumerate(rows):
        q = source.owners[v]
        if data.axis[q] == data.axis[q + 1] or not index[v].any():
            off[r * width + 1 : (r + 1) * width + 1] = cursor
            continue
        cell = source.cells[v]
        searches = [
            _index(q, c, source, data, table, head.copy() if c > cell else head)
            for c in range(cell, source.cells[v + 1])
        ]
        for j, draw in enumerate(index[v]):
            if draw:
                search = searches[source.index[v, j] - cell]
                events, n = _search(draw, inventory, search, data.row, mass, events)
                out, cursor = cluster._flush(x, events, n, out, cursor)
            off[r * width + j + 1] = cursor
    return off, out[:cursor]
