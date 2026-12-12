"""Compact physical recurrence, shared by archived and newly projected incidences.

Every qualifying pair is directly reciprocal on different acquisitions. A
component may contain many such pairs. Each projected event represents exactly
one (component, ordered molecular route, displacement), irrespective of how
many distinct scans corroborate it. K1/K2 atom addressing stays native.

The 10-byte profile layout is provisional until measured on FIT. Bytes 0..1
are the little-endian component within owner. Bytes 2..4 preserve physical
hit[1:4] with bit 7 of byte 2 set for K2. Byte 5 holds displacement (0,1,2
for measured, +11.2334 mDa, -11.2334 mDa), two retained isotope bits and
high two bits each of bytes 6,7 (mark ordinal within component and count of
coherent acquisitions). Bytes 8,9 are signed joint-window fractions scaled
to 127 and biased by 128, direct and complement at the strongest projected
observation. Statistical dependence between these residuals is preserved.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from scripts.discovery import observed_tail_contrast as windows
from scripts.discovery import observed_tail_contrast_audit as audit
from scripts.discovery.refit_model_data import require

WIDTH = 10
HASH = 1024
PARTITION = 42


class Measured(NamedTuple):
    group: np.ndarray  # physical mark -> component ordinal in this owner or -1
    ordinal: np.ndarray  # physical mark -> within-component ordinal
    ptr: np.ndarray  # physical mark -> other members of directly reciprocal pairs
    other: np.ndarray
    observed: np.ndarray  # physical mark -> m/z, pmz, fractional current, direct and loss widths


class Components(NamedTuple):
    axis: np.ndarray  # owner -> global component
    starts: np.ndarray  # global component -> mark
    marks: np.ndarray  # mark -> physical address
    row: Measured
    omitted: int
    excluded: int


def components(x, batch, carriers):
    """Reuse the exact 39916 rule. Apply both shoulder exclusions symmetrically."""
    from scripts.discovery import observed_tail_components as paired

    ids, axis, _, links, _ = audit.plan(x, batch, carriers)
    _, eligible = paired.markers(ids, axis[-1], batch)
    old_n = len(eligible)
    if not eligible.all():
        keep = np.r_[eligible, False]
        count = np.r_[np.cumsum(eligible, dtype=np.int32), 0] - 1
        ids = np.where(keep[ids], count[ids], -1).astype(np.int32)
        moved = np.r_[np.int32(0), count[:-1] + 1]
        axis = moved[axis]
        links = links[ids[links[:, 0]] >= 0]
    owners = np.repeat(np.arange(len(axis) - 1, dtype=np.int32), np.diff(axis))
    n = len(owners)
    require(np.diff(axis).max() < 65536, "owner needs a wider component coordinate")
    live = np.flatnonzero(ids >= 0).astype(np.int32)
    labels = ids[live]
    starts = audit._offsets(np.bincount(labels, minlength=n))
    require(np.all((np.diff(starts) >= 2) & (np.diff(starts) < 1024)), "invalid component degree")
    marks = live[np.argsort(labels, kind="stable")]
    ordinal = np.zeros(len(ids), np.int16)
    ordinal[marks] = np.arange(len(marks), dtype=np.int32) - starts[ids[marks]]
    group = np.full_like(ids, -1)
    group[marks] = ids[marks] - axis[owners[ids[marks]]]
    require((ids[links[:, 0]] == ids[links[:, 1]]).all(), "misaligned endpoints")
    pairs = np.concatenate((links, links[:, ::-1]))
    ptr = audit._offsets(np.bincount(pairs[:, 0], minlength=len(ids)))
    other = pairs[np.argsort(pairs[:, 0], kind="stable"), 1]
    pmz = batch.precursor_mz.astype(np.float64, copy=False)
    mz = batch.mz.astype(np.float64, copy=False)
    s = np.repeat(np.arange(len(pmz), dtype=np.int32), np.diff(batch.peak_off))
    obs = np.column_stack((mz, pmz[s], batch.intensity / x.total[s], mz * 5e-6, np.hypot(mz, pmz[s]) * 5e-6))
    return Components(axis, starts, marks, Measured(group, ordinal, ptr, other, obs), old_n, old_n - n)


@njit(cache=True, inline="always")
def route(h1, h2, h3, mode, isotope, adduct, sign, element):
    """Pack a directed branch, excluding chemical aliases across differently assigned scans."""
    declared = bool(h1 & 16) if mode else bool(h3 & 8)
    carrier = 2 + int(adduct) if declared else int(sign < 0)
    species = int(element) + 1 if isotope else 0
    if not (0 <= carrier < 256 and 0 <= isotope < 4 and 0 <= species <= 16 and 0 <= h1 < 128):
        raise ValueError("unsupported branch encoding")
    return np.int64(
        h1
        + 128 * mode
        + 256 * h2
        + 65536 * h3
        + 16777216 * isotope
        + 67108864 * carrier
        + 17179869184 * species
    )


@njit(cache=True)
def _grow(old):
    scratch = np.empty((2 * len(old), old.shape[1]), old.dtype)
    scratch[: len(old)] = old
    return scratch


@njit(cache=True, inline="always")
def _phase(d, c, measurement):
    """Joint tight projection. The fixed displacements conserve d+c."""
    bits = 0
    if abs(d) <= measurement[3] and abs(c) <= measurement[4]:
        bits |= 1
    if abs(d + windows.SHIFT) <= measurement[3] and abs(c - windows.SHIFT) <= measurement[4]:
        bits |= 2
    if abs(d - windows.SHIFT) <= measurement[3] and abs(c + windows.SHIFT) <= measurement[4]:
        bits |= 4
    return bits


@njit(cache=True)
def _put(records, count, mark, code, direct, loss, phase, group):
    for k in range(3):
        if phase & (1 << k):
            if count == len(records):
                records = _grow(records)
            records[count, 0] = code + (np.int64(k) << 40) + (np.int64(group) << PARTITION)
            records[count, 1] = mark
            records[count, 2] = direct
            records[count, 3] = loss
            count += 1
    return records, count


class Scratch(NamedTuple):
    heads: np.ndarray
    seen: np.ndarray
    row: Measured


@njit(cache=True)
def scratch(row):
    return Scratch(np.empty(HASH, np.int32), np.zeros(len(row.group), np.uint8), row)


@njit(cache=True)
def _flush(x, records, count, events, cursor):
    if count < 2:
        return events, cursor
    x.heads.fill(-1)
    # Every key has one first row and a linked list of possible measured partners.
    for i in range(count):
        key = records[i, 0]
        slot = (key ^ (key >> 10) ^ (key >> 20) ^ (key >> PARTITION)) & (HASH - 1)
        head = x.heads[slot]
        while head >= 0 and records[head, 0] != key:
            head = records[head, 4]
        if head < 0:
            records[i, 4] = x.heads[slot]
            x.heads[slot] = i
            records[i, 5] = -1
        else:
            records[i, 4] = -2
            records[i, 5] = records[head, 5]
            records[head, 5] = i
    row = x.row
    for first in range(count):
        if records[first, 4] == -2 or records[first, 5] < 0:
            continue
        k = first
        while k >= 0:
            p = records[k, 1]
            if x.seen[p]:
                raise ValueError("duplicated chemical route at one mark")
            x.seen[p] = 1
            k = records[k, 5]
        k, best, power, projected = first, -1, -1.0, 0
        while k >= 0:
            p = records[k, 1]
            for j in range(row.ptr[p], row.ptr[p + 1]):
                if x.seen[row.other[j]]:
                    current = row.observed[p, 2]
                    if current > power or current == power and p < records[best, 1]:
                        best, power = k, current
                    projected += 1
                    break
            k = records[k, 5]
        k = first
        while k >= 0:
            x.seen[records[k, 1]] = 0
            k = records[k, 5]
        if projected < 2:
            continue
        if cursor == len(events):
            events = _grow(events)
        event = events[cursor]
        key = records[first, 0]
        p = records[best, 1]
        index = row.ordinal[p]
        group = key >> PARTITION
        window = (key >> 40) & 3
        event[0], event[1] = group & 255, group >> 8
        event[2], event[3], event[4] = key & 255, (key >> 8) & 255, (key >> 16) & 255
        event[5] = window + ((key >> 22) & 12) + ((index >> 4) & 48) + ((projected >> 2) & 192)
        event[6], event[7] = index & 255, projected & 255
        delta = windows.SHIFT if window == 1 else -windows.SHIFT if window == 2 else 0.0
        direct = records[best, 2] * 1e-5 + delta
        loss = records[best, 3] * 1e-5 - delta
        event[8] = 128 + int(np.rint(127 * direct / row.observed[p, 3]))
        event[9] = 128 + int(np.rint(127 * loss / row.observed[p, 4]))
        cursor += 1
    return events, cursor


@njit(cache=True, nogil=True)
def reference(rows, starts, width, row, incidence):
    """Project preexisting signed measurements without a second chemical search."""
    first, second, occurrence, carrier, polarity, element = incidence
    x = scratch(row)
    records = np.empty((256, 6), np.int64)
    off = np.zeros(len(rows) * width + 1, np.int32)
    events = np.empty((max(len(rows) * width * 8, 16), WIDTH), np.uint8)
    cursor = 0
    for r, v in enumerate(rows):
        for j in range(width):
            n = 0
            for e in range(starts[v], starts[v + 1]):
                slot = e * width + j
                for mode in range(2):
                    offsets, hits, iso = first if not mode else second
                    for p in range(offsets[slot], offsets[slot + 1]):
                        hit = hits[p]
                        k = hit[0]
                        mark = occurrence[e, k]
                        group = row.group[mark]
                        if group < 0:
                            continue
                        m = row.observed[mark]
                        bits = windows.passband(hit, m[0], m[1])
                        phase = (bits >> 2) & 7
                        if phase == 0:
                            continue
                        code = route(
                            hit[1], hit[2], hit[3], mode, iso[p], carrier[e, k], polarity[e, k], element[e, k]
                        )
                        direct = int(np.rint(windows._ticks(hit, 4) * 1e5))
                        loss = int(np.rint(windows._ticks(hit, 6) * 1e5))
                        records, n = _put(records, n, mark, code, direct, loss, phase, group)
            events, cursor = _flush(x, records, n, events, cursor)
            off[r * width + j + 1] = cursor
    return off, events[:cursor]
