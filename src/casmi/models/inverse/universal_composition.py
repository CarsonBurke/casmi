"""Exact acquisition-to-composition enumeration over a catalogue-independent domain.

Sort tail count vectors by residue modulo carbon. One residue probe per H count
then yields every admissible C count. No assumptions about source molecules,
formula prevalence, hydrogen parity or valence-neutral structural parents.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi import chem
from casmi.inverse import novel_routes as law
from casmi.inverse.observed_search_lattice import VALENCE

MASS = chem.ELEMENT_MASSES
C = MASS[0]
H = MASS[1]
PERIODS = 2048
CAP = 72  # twelfths of a unit
FIRST = np.array([12, 12, 24, 24, 24, 24, 36, 36, 36, 36, 36, 36], np.int32)
NEXT = np.array([12, 12, 6, 12, 12, 12, 6, 12, 12, 12, 12, 12], np.int32)
SLACK = 4
TOL = 1e-10


class Index(NamedTuple):
    off: np.ndarray
    mass: np.ndarray
    free: np.ndarray
    tails: np.ndarray


class Bands(NamedTuple):
    center: np.ndarray
    radius: np.ndarray
    element: np.ndarray
    need: np.ndarray
    earlier: np.ndarray


def cost(v):
    """Complexity budget in twelfths. N and O may vary freely in the core."""
    a = v[:, 4:].astype(np.int32)
    major = np.maximum(v[:, 2].astype(np.int32) - 8, 0) * 3 + np.maximum(v[:, 3].astype(np.int32) - 16, 0)
    return major + np.where(a > 0, FIRST + NEXT * (a - 1), 0).sum(1)


def admissible(v):
    return (v[:, 0] > 0) & (v >= 0).all(1) & (cost(v) <= CAP) & (v.astype(np.int64) @ VALENCE >= -SLACK)


def _extras(budget=CAP):
    current = np.zeros(12, np.int16)

    def extend(j, left):
        if j == len(current):
            yield current.copy(), left
            return
        current[j] = 0
        yield from extend(j + 1, left)
        left -= FIRST[j]
        while left >= 0:
            current[j] += 1
            yield from extend(j + 1, left)
            left -= NEXT[j]

    yield from extend(0, budget)


def prepare(tails):
    if len(tails) == 0 or tails.ndim != 2 or tails.shape[1] != 14 or tails.dtype.kind not in "iu":
        raise ValueError("wrong elemental index")
    masses = np.zeros(len(tails))
    for e in range(14):
        masses += tails[:, e] * MASS[e + 2]
    bins = np.floor(masses * (PERIODS / C)).astype(np.int64) % PERIODS
    off = np.r_[0, np.cumsum(np.bincount(bins, minlength=PERIODS))]
    order = np.lexsort((masses, bins))
    tails = np.ascontiguousarray(tails[order], np.int16)
    free = (tails @ VALENCE[2:]).astype(np.int32)
    return Index(off, masses[order], free, tails)


@lru_cache(maxsize=1)
def index():
    blocks = []
    for other, left in _extras():
        nmax = 8 + left // 3
        grid = np.arange(nmax + 1)
        size = 17 + left - 3 * np.maximum(0, grid - 8)
        total = int(size.sum())
        z = np.empty((total, 14), np.int16)
        z[:, 0] = np.repeat(grid, size)
        z[:, 1] = np.arange(total) + np.repeat(size - size.cumsum(), size)
        z[:, 2:] = other
        blocks.append(z)
    result = prepare(np.vstack(blocks))
    if np.any(VALENCE[2:] * 6 > MASS[2:]):
        raise ValueError("invalid valence bound")
    for a in result:
        a.flags.writeable = False
    return result


def regions(center, radius, element, need):
    if (
        center.shape != radius.shape
        or center.shape != element.shape
        or center.shape != need.shape
        or center.ndim != 1
        or not np.isfinite(center).all()
        or not np.isfinite(radius).all()
        or np.any((radius <= 0) | (radius >= C / 2))
        or np.any((element < 0) | (element >= 16))
    ):
        raise ValueError("invalid carrier regions")
    order = np.argsort(center, kind="stable")
    center, radius = center[order], radius[order]
    earlier = np.searchsorted(np.maximum.accumulate(center + radius), center - radius - 2 * TOL)
    return Bands(center, radius, element[order], need[order], earlier)


def branches(ad, pmz, vocab, broad=True):
    if ad.ndim != 1 or ad.shape != pmz.shape or np.any((ad < 0) | (ad >= len(vocab))):
        raise ValueError("bad measurement axis")
    if not np.isfinite(pmz).all() or (pmz <= 0).any():
        raise ValueError("invalid measured masses")
    channels = [law.channels(vocab[i]) for i in ad]
    rows = np.concatenate(channels) if channels else np.empty((0, 7), np.float64)
    counts = np.array([len(c) for c in channels], np.int32)
    m, z, delta, isotope, _, element, need = rows.T
    raw = np.repeat(pmz.astype(np.float64), counts)
    center = (raw * np.abs(z) + z * chem.ELECTRON - delta - isotope) / m
    ppm = np.full(len(center), 20e-6)
    if broad:
        ppm[counts.cumsum() - counts] = 100e-6
    band = regions(center, np.maximum(center * ppm, 0.004), element.astype(np.int32), need.astype(np.int32))
    return band, np.r_[0, counts.cumsum()], rows


def compatible(v, bands):
    """Independent membership predicate for diagnostics and small fixtures."""
    if v.ndim != 2 or v.shape[1] != 16 or v.dtype.kind not in "iu":
        raise ValueError("invalid counts")
    masses = v.astype(np.float64) @ MASS
    result = np.zeros(len(v), bool)
    for c, r, e, n in zip(*bands[:4], strict=True):
        result |= (np.abs(masses - c) <= r + TOL) & (v[:, e] >= n)
    return admissible(v) & result


@njit(cache=True, inline="always")
def _active(e, need, tail, h, c):
    return (c if e == 0 else h if e == 1 else tail[e - 2]) >= need


@njit(cache=True, inline="always")
def _covered(bands, j, tail, h, c, mass):
    for i in range(bands.earlier[j], j):
        if abs(bands.center[i] - mass) <= bands.radius[i] + TOL and _active(
            bands.element[i], bands.need[i], tail, h, c
        ):
            return True
    return False


@njit(cache=True, nogil=True)
def _walk(table, bands, begin, end, offsets, out):
    """One analytic hydrogen limit and one probe per H. No carbon loop."""
    writes = 0
    probes = 0
    fill = out.shape[0] > 0
    for j in range(begin, end):
        center = bands.center[j]
        eps = bands.radius[j] + TOL
        # Every allowed heavy element supplies <= 1 free valence per 6 Da.
        max_h = math.floor((center + eps + 6 * SLACK) / (6.0 + H))
        for h in range(max_h + 1):
            x = center - h * H
            first = math.floor((x - eps) * (PERIODS / C))
            last = math.floor((x + eps) * (PERIODS / C))
            for band in range(first, last + 1):
                b = band % PERIODS
                for t in range(table.off[b], table.off[b + 1]):
                    residual = x - table.mass[t]
                    if residual < C - eps:
                        break
                    probes += 1
                    c = int(residual / C + 0.5)
                    if abs(residual - c * C) > eps or 2 * c + table.free[t] + SLACK < h:
                        continue
                    tail = table.tails[t]
                    if not _active(bands.element[j], bands.need[j], tail, h, c):
                        continue
                    mass = c * C + h * H + table.mass[t]
                    if _covered(bands, j, tail, h, c, mass):
                        continue
                    if fill:
                        if writes >= len(out):
                            raise ValueError("carrier order changed")
                        out[writes, 0] = c
                        out[writes, 1] = h
                        for e in range(14):
                            out[writes, e + 2] = tail[e]
                    writes += 1
        offsets[j - begin] = writes
    return probes


def census(bands, table=None):
    table = index() if table is None else table
    offsets = np.zeros(len(bands.center) + 1, np.int64)
    probes = _walk(table, bands, 0, len(bands.center), offsets[1:], np.empty((0, 16), np.int32))
    return offsets, probes


def candidates(bands, table=None, block=131072, offsets=None):
    """Generate complete disjoint carrier blocks, including multiply charged ions."""
    table = index() if table is None else table
    if block <= 0:
        raise ValueError("nonpositive block")
    if offsets is None:
        offsets = census(bands, table)[0]
    if offsets.shape != (1 + len(bands.center),) or offsets[0] or np.any(np.diff(offsets) < 0):
        raise ValueError("invalid offsets")
    begin = 0
    while begin < len(offsets) - 1:
        end = max(begin + 1, np.searchsorted(offsets, offsets[begin] + block, side="right") - 1)
        n = offsets[end] - offsets[begin]
        if n:
            v = np.empty((n, 16), np.int32)
            counts = np.empty(end - begin, np.int64)
            _walk(table, bands, begin, end, counts, v)
            if np.any(counts != offsets[begin + 1 : end + 1] - offsets[begin]):
                raise ValueError("carrier order changed")
            for a in range(0, n, block):
                yield v[a : a + block]
        begin = end
