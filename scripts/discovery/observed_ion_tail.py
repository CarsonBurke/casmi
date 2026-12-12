"""Lossless occurrence addresses beyond the signed 96-ion budget.

Indices refer to the original physical scan and peak order. No intensity
renormalization after selection. The recurrence flag denotes an unambiguous
reciprocal match in a separate scan, with the same adduct and a compatible
precursor. It is a measurement property, never a claim of chemical identity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from scripts.discovery import rel_ions_encode as observations
from scripts.discovery.observed_sites import require

REPEAT = 1
RETAINED_PARTNER = 2
CE_REPEAT = 4
MULTI = 8
SHIFTED = 16
FRAGMENT = 32
RETAINED = 64
CE_RETAINED_PARTNER = 128
WIDTH = observations.PEAKS
PAIR_FIELDS = (
    "scans",
    "pairs",
    "kept_pairs",
    "shifted",
    "kept_shifted",
    "ce_pairs",
    "ce_kept_pairs",
    "adjacent_scans",
    "adjacent_pairs",
    "both_missing",
)


@dataclass(frozen=True, slots=True, eq=False)
class Tail:
    scans: np.ndarray  # [N+1] owner → acquisition
    peaks: np.ndarray  # [S+1] acquisition → physical occurrence
    total: np.ndarray  # [S] original summed raw power in acquisition order
    retained: np.ndarray  # [N,96] original occurrence, -1 padding
    flags: np.ndarray  # [P] original occurrence → measured repeat and retention
    partner: np.ndarray  # [P] strongest matched counterpart in another scan, -1 absent
    offsets: np.ndarray  # [N+1] owner → additional occurrences
    extra: np.ndarray  # [P-H] all additional occurrence addresses in priority order
    pairs: np.ndarray  # [N,len(PAIR_FIELDS)] audit of physical scan pairs


@njit(cache=True)
def _locate(scans, peaks, pmz, mz, power, source):
    n = len(mz)
    flags = np.zeros(n, np.uint8)
    total = np.zeros(len(pmz), np.float64)
    fraction = np.empty(n, np.float32)
    original = np.full((len(source), WIDTH), -1, np.int32)
    for s in range(len(pmz)):
        a, b = peaks[s], peaks[s + 1]
        for p in range(a, b):
            if not mz[p] > 0 or not power[p] > 0 or (p > a and mz[p] < mz[p - 1]):
                raise ValueError("expected positive peaks in physical order")
            total[s] += power[p]
            if mz[p] <= pmz[s] - 0.55:
                flags[p] |= FRAGMENT
        if total[s] <= 0:
            raise ValueError("empty physical acquisition")
        for p in range(a, b):
            fraction[p] = power[p] / total[s]
    for owner in range(len(source)):
        for j in range(WIDTH):
            row = source[owner, j]
            if row[0] == 0:
                continue
            s = scans[owner] + int(row[5])
            if not scans[owner] <= s < scans[owner + 1] or np.float32(pmz[s]) != row[2]:
                raise ValueError("changed scan address")
            best = -1
            for p in range(peaks[s], peaks[s + 1]):
                if flags[p] & RETAINED or np.float32(mz[p]) != row[0] or np.float32(power[p]) != row[4]:
                    continue
                if np.float32(pmz[s] - mz[p]) != row[1] or fraction[p] != row[3]:
                    continue
                if best < 0 or power[p] > power[best] or power[p] == power[best] and mz[p] < mz[best]:
                    best = p
            if best < 0:
                raise ValueError("retained observation absent from acquisition")
            original[owner, j] = best
            flags[best] |= RETAINED
    return original, total, fraction, flags


@njit(cache=True, inline="always")
def _update(flags, partner, fraction, i, j, ce):
    if flags[i] & REPEAT:
        flags[i] |= MULTI
    flags[i] |= REPEAT
    if ce:
        flags[i] |= CE_REPEAT
    if flags[j] & RETAINED:
        flags[i] |= RETAINED_PARTNER
        if ce:
            flags[i] |= CE_RETAINED_PARTNER
    other = partner[i]
    if other < 0 or fraction[j] > fraction[other] or fraction[j] == fraction[other] and j < other:
        partner[i] = j


@njit(cache=True)
def _matches(peaks, mz, flags, partner, fraction, s, t, ce, delta):
    a, b = peaks[s], peaks[t]
    j = b
    count = both = miss = 0
    for i in range(a, peaks[s + 1]):
        if not flags[i] & FRAGMENT:
            break
        left = mz[i] + delta
        bound = 5e-6 * left
        while j < peaks[t + 1] and mz[j] < left - bound:
            j += 1
        if j == peaks[t + 1] or not flags[j] & FRAGMENT:
            break
        right = mz[j]
        if right > left + bound or (j + 1 < peaks[t + 1] and mz[j + 1] <= left + bound):
            continue
        bound = 5e-6 * right
        if (
            abs(left - right) > bound
            or (i > a and mz[i - 1] + delta >= right - bound)
            or (i + 1 < peaks[s + 1] and mz[i + 1] + delta <= right + bound)
        ):
            continue
        count += 1
        both += ((flags[i] & flags[j]) & RETAINED) > 0
        miss += ((flags[i] | flags[j]) & RETAINED) == 0
        if delta:
            flags[i] |= SHIFTED
            flags[j] |= SHIFTED
        else:
            _update(flags, partner, fraction, i, j, ce)
            _update(flags, partner, fraction, j, i, ce)
    return count, both, miss


@njit(cache=True)
def _link(scans, peaks, pmz, mz, adduct, ce, flags, fraction):
    partner = np.full(len(mz), -1, np.int32)
    totals = np.zeros((len(scans) - 1, len(PAIR_FIELDS)), np.int64)
    for q in range(len(totals)):
        for s in range(scans[q], scans[q + 1]):
            nearest = True
            for t in range(s - 1, scans[q] - 1, -1):
                if adduct[s] != adduct[t]:
                    continue
                adjacent = nearest
                nearest = False
                if abs(pmz[s] - pmz[t]) > 1e-5 * pmz[s]:
                    continue
                changed = False
                known_left = known_right = False
                for d in range(6):
                    x, y = ce[s, d], ce[t, d]
                    known_left |= x > 0
                    known_right |= y > 0
                    changed |= not (x == y or np.isnan(x) and np.isnan(y))
                different = changed and known_left and known_right
                n, kept, missing = _matches(peaks, mz, flags, partner, fraction, s, t, different, 0.0)
                null, surviving, _ = _matches(peaks, mz, flags, partner, fraction, s, t, different, 0.0112334)
                totals[q, 0] += 1
                totals[q, 1] += n
                totals[q, 2] += kept
                totals[q, 3] += null
                totals[q, 4] += surviving
                if different:
                    totals[q, 5] += n
                    totals[q, 6] += kept
                if adjacent:
                    totals[q, 7] += 1
                    totals[q, 8] += n
                totals[q, 9] += missing
    return partner, totals


@njit(cache=True)
def _decode(scans, peaks, pmz, mz, power, adduct, ce, total, ids, owners):
    output = np.zeros((len(ids), WIDTH, 16), np.float32)
    for r in range(len(ids)):
        q = owners[r]
        first, stop = scans[q], scans[q + 1]
        for j in range(WIDTH):
            p = ids[r, j]
            if p < 0:
                continue
            if p < peaks[first] or p >= peaks[stop]:
                raise ValueError("crossed occurrence owner")
            lo, hi = first, stop
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if peaks[mid] > p:
                    hi = mid
                else:
                    lo = mid
            s = lo
            row = output[r, j]
            row[0] = mz[p]
            row[1] = pmz[s] - mz[p]
            row[2] = pmz[s]
            row[3] = power[p] / total[s]
            row[4] = power[p]
            row[5] = s - first
            row[6], row[7] = adduct[s, 0], adduct[s, 1]
            n = 0
            for value in ce[s]:
                if np.isfinite(value):
                    row[10 + n] = value
                    n += 1
            row[8] = n
            row[9] = stop - first
    return output


def decode(batch, tail, ids, owners):
    """Restore original ion tuples for any [B,96] list of physical addresses."""
    require(
        ids.shape == (len(owners), WIDTH)
        and ids.dtype.kind == "i"
        and owners.dtype.kind in "iu"
        and np.all((owners >= 0) & (owners < len(tail.retained)))
        and np.all(ids >= -1),
        "misaligned ion selection",
    )
    return _decode(
        tail.scans,
        tail.peaks,
        batch.precursor_mz.astype(np.float64, copy=False),
        batch.mz.astype(np.float64, copy=False),
        batch.intensity,
        observations._adducts(batch._vocab)[batch.adduct_id],
        batch.ce,
        tail.total,
        ids,
        owners,
    )


@njit(cache=True)
def _priority(scans, peaks, flags, fraction, offsets):
    result = np.empty(offsets[-1], np.int32)
    for q in range(len(scans) - 1):
        a, b = offsets[q], offsets[q + 1]
        # Weak responses with a partner in an independent acquisition receive
        # priority, then multiple- and cross-energy support. Keep every tail.
        key = np.empty(b - a, np.float64)
        pos = np.empty(b - a, np.int32)
        j = 0
        for i in range(peaks[scans[q]], peaks[scans[q + 1]]):
            if flags[i] & RETAINED:
                continue
            pos[j] = i
            f = flags[i]
            key[j] = -(
                8 * int(f & REPEAT != 0) + 4 * int(f & MULTI != 0) + 2 * int(f & CE_REPEAT != 0) + fraction[i]
            )
            j += 1
        if j != b - a:
            raise ValueError("occurrence count changed")
        result[a:b] = pos[np.argsort(key, kind="mergesort")]
    return result


def measure(batch, scans, source):
    """One complete physical owner block, including possible empty owner rows."""
    scans = np.asarray(scans, np.int32)
    peaks = np.asarray(batch.peak_off, np.int32)
    mz = batch.mz.astype(np.float64, copy=False)
    pmz = batch.precursor_mz.astype(np.float64, copy=False)
    require(
        scans.shape == (len(source) + 1,)
        and scans[0] == peaks[0] == 0
        and np.all(scans[1:] >= scans[:-1])
        and scans[-1] == len(pmz)
        and peaks.shape == (len(pmz) + 1,)
        and peaks[-1] == len(mz) == len(batch.intensity)
        and np.all(peaks[1:] > peaks[:-1])
        and source.shape == (len(source), WIDTH, 16)
        and source.dtype == np.float32
        and batch.ce.shape == (len(pmz), 6)
        and batch.adduct_id.shape == (len(pmz),),
        "invalid physical acquisition",
    )
    retained, total, fraction, flags = _locate(scans, peaks, pmz, mz, batch.intensity, source)
    require(
        np.array_equal((retained >= 0).sum(1), np.minimum(WIDTH, np.diff(peaks[scans]))), "incomplete prefix"
    )
    partner, counts = _link(scans, peaks, pmz, mz, batch.adduct_id, batch.ce, flags, fraction)
    size = np.diff(peaks[scans]) - (retained >= 0).sum(1)
    off = np.r_[np.int32(0), size.cumsum(dtype=np.int32)]
    order = _priority(scans, peaks, flags, fraction, off)
    result = Tail(scans, peaks, total, retained, flags, partner, off, order, counts)
    check = decode(batch, result, retained, np.arange(len(source), dtype=np.int32))
    require(np.array_equal(check, source), "changed retained ion or scan")
    return result


def pages(tail, *, repeats=False):
    """Owner, occurrence [B,96] for every extra peak, optional repeated prefix only."""
    count = np.diff(tail.offsets)
    if repeats:
        valid = (tail.flags[tail.extra] & REPEAT) > 0
        ptr = np.r_[np.int32(0), np.cumsum(valid, dtype=np.int32)]
        count = np.diff(ptr[tail.offsets])
    lengths = (count + WIDTH - 1) // WIDTH
    owner = np.repeat(np.arange(len(count), dtype=np.int32), lengths)
    ids = np.full((len(owner), WIDTH), -1, np.int32)
    if len(owner):
        first = lengths.cumsum(dtype=np.int32) - lengths
        pos = (np.arange(len(owner), dtype=np.int32) - first[owner])[:, None] * WIDTH + np.arange(WIDTH)
        live = pos < count[owner, None]
        ids[live] = tail.extra[(tail.offsets[owner, None] + pos)[live]]
        if repeats:
            require(np.all(tail.flags[ids[live]] & REPEAT), "incorrect recurrence prefix")
    return owner, ids
