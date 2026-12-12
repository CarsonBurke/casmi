"""Conditional acquisition evidence for fixed measured events.

No candidate, library or owner identity enters this calculation. All admitted
peaks enter exposure, fractional intensity and the scan-pair calibration pass.
Each query is a physical occurrence, with -1 for missing slots. The ordering
of occurrences inside an acquisition has to be increasing in measured mass.

The compact kernel has width sqrt(2) * hypot(1 mDa, 5 ppm) at the query mass,
smoothly reaching zero at four widths. Independent scan support is a noisy OR
over *all* occurrences in the band. A broad shoulder at ±9 widths measures
clutter. These are sufficient statistics for specified kernels, not a lossless
encoding of the spectrum. Raw occurrence addresses remain the source of truth.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

H = 1.00727647
C13 = 1.00335484
FIELDS = (
    # Per scan and per owner. TIC fractions refer to original scan totals.
    "scan_peaks",
    "scan_omitted",
    "scan_tail_tic",
    "owner_peaks",
    "omitted_scans",
    "owner_tail_tic",
    "tail_pairs",
    "tail_pair_power",
    # Direct signal. Same polarity, parent-compatible subset within 10 ppm.
    "exposures",
    "same_parent",
    "other_polarity",
    "measured_ce",
    "ce_shift",
    "ce_spread",
    "raw_support",
    "corrected_support",
    "omitted_support",
    "precise_support",
    "same_parent_support",
    "new_ce_support",
    "direct_power",
    "relative_power",
    "residual",
    "absolute_residual",
    "predicted_shift",
    "offset",
    "slope",
    "reliability",
    "detected_fraction",
    "ce_preference",
    "sideband",
    "missing",
    # Other channels. Echo is a neutral complementary fragment.
    "loss",
    "omitted_loss",
    "new_parent_loss",
    "loss_power",
    "cross_mode",
    "omitted_cross_mode",
    "same_echo",
    "omitted_same_echo",
    "cross_echo",
    "omitted_cross_echo",
    "lighter",
    "heavier",
    "lighter_ratio",
    "heavier_ratio",
    "omitted_lighter",
    "omitted_heavier",
)
WIDTH = len(FIELDS)
AUDIT = (
    "physical",
    "retained",
    "hidden_scans",
    "mode_pairs",
    "tail_pairs",
    "held_pairs",
    "before_z2",
    "after_z2",
    "before_abs_z",
    "after_abs_z",
    "tail_pair_power",
)
# The remaining fields are logs of nonnegative counts or powers.
LINEAR = (2, 5, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 29, 44, 45)


class _Data(NamedTuple):
    scans: np.ndarray  # owner -> scan
    peaks: np.ndarray  # scan -> occurrence
    parent: np.ndarray
    polarity: np.ndarray
    energy: np.ndarray  # mean CE or NaN
    mz: np.ndarray
    fraction: np.ndarray
    slots: np.ndarray  # occurrence -> retained slot, -1 for omitted
    retained: np.ndarray  # owner, slot -> occurrence


@njit(cache=True, inline="always")
def _variance(m):
    return 1e-6 + (5e-6 * m) ** 2


@njit(cache=True, inline="always")
def _weight(z):
    # Compact C1 Lorentzian, unit height.
    q = z * z
    return (1.0 - q / 16.0) ** 2 / (1.0 + q) if q < 16.0 else 0.0


@njit(cache=True, inline="always")
def _lower(mz, a, b, value):
    while a < b:
        m = (a + b) // 2
        if mz[m] < value:
            a = m + 1
        else:
            b = m
    return a


@njit(cache=True)
def _evidence(d, s, m, width, exclude):
    lo, hi = d.peaks[s], d.peaks[s + 1]
    a, b = m - 4.0 * width, m + 4.0 * width
    miss, hidden, power = 1.0, 1.0, 0.0
    if b >= d.mz[lo] and a <= d.mz[hi - 1]:
        i = _lower(d.mz, lo, hi, a)
        while i < hi and d.mz[i] < b:
            if i != exclude:
                w = _weight((d.mz[i] - m) / width)
                miss *= 1.0 - w
                if d.slots[i] < 0:
                    hidden *= 1.0 - w
                power += w * d.fraction[i]
            i += 1
    return 1.0 - miss, 1.0 - hidden, power


@njit(cache=True)
def _alignment(d, a, b, remove, audit):
    """One reciprocal-nearest linear merge. Fit mDa = offset + ppm * kDa.

    In 1D a reciprocal pair can only occur at a boundary between the two
    sorted scans. Check both neighbours, with ties going to lower addresses.
    Store each retained endpoint's own normal-equation term for deletion.
    """
    start, end = d.peaks[a], d.peaks[a + 1]
    first, stop = d.peaks[b], d.peaks[b + 1]
    # Gaussian zero-centred priors 1 mDa and 5 ppm. Nonzero regularization
    # keeps a single match from identifying both offset and slope.
    xx, xy, yy, dx, dy = 1.0, 0.0, 0.04, 0.0, 0.0
    lower, upper = first, first
    n = 0
    for i in range(start, end):
        m = d.mz[i]
        if i > start and d.mz[i - 1] == m:
            continue
        while upper < stop and d.mz[upper] < m:
            if upper == first or d.mz[upper - 1] != d.mz[upper]:
                lower = upper
            upper += 1
        j = lower
        if upper < stop and abs(d.mz[upper] - m) < abs(d.mz[j] - m):
            j = upper
        other = d.mz[j]
        distance = abs(other - m)
        nxt = i + 1
        while nxt < end and d.mz[nxt] == m:
            nxt += 1
        if (i > start and abs(d.mz[i - 1] - other) <= distance) or (
            nxt < end and abs(d.mz[nxt] - other) < distance
        ):
            continue
        x = (other + m) * 0.0005
        delta = (other - m) * 1000.0
        # Robust weights in reciprocal mDa^2. No power threshold.
        v = 2.0 * (1.0 + (5.0 * x) ** 2)
        z = delta / math.sqrt(v)
        if abs(z) >= 4.0:
            continue
        w = 1.0 / (v + (delta / 2.0) ** 2)
        xx += w
        xy += w * x
        yy += w * x * x
        dx += w * delta
        dy += w * delta * x
        n += 1
        left, right = d.slots[i], d.slots[j]
        if left < 0 and right < 0:
            audit[4] += 1
            audit[10] += _weight(z) * 100.0 * math.sqrt(d.fraction[i] * d.fraction[j])
        for k in (left, right):
            if k >= 0:
                remove[k, 0] = w
                remove[k, 1] = x
                remove[k, 2] = delta
    return xx, xy, yy, dx, dy, n


@njit(cache=True, inline="always")
def _predict(fit, exclude, x, sign, audit):
    xx, xy, yy, dx, dy, n = fit
    w, t, delta = exclude[0], exclude[1], exclude[2]
    if w > 0.0:
        xx -= w
        xy -= w * t
        yy -= w * t * t
        dx -= w * delta
        dy -= w * delta * t
        n -= 1
    if not n:
        return 0.0, 0.0, 0.0
    det = xx * yy - xy * xy
    offset = (yy * dx - xy * dy) / det
    slope = (xx * dy - xy * dx) / det
    if w > 0.0:
        scale = math.sqrt(2.0 * (1.0 + (5.0 * t) ** 2))
        before = delta / scale
        after = (delta - offset - t * slope) / scale
        audit[5] += 1
        audit[6] += before * before
        audit[7] += after * after
        audit[8] += abs(before)
        audit[9] += abs(after)
    var = (yy - 2 * x * xy + x * x * xx) / det
    return sign * offset, sign * slope, max(0.0, 1.0 - var / (1.0 + 25.0 * x * x))


@njit(cache=True)
def _direct(d, b, m, f, offset, slope, reliability, same_parent, energy, row, ce):
    """One scan contributes at most one success, irrespective of peak density."""
    width = math.sqrt(2.0 * _variance(m))
    shift = (offset + slope * m * 0.001) * 0.001
    target = m + shift
    raw, miss, hidden, precise = 1.0, 1.0, 1.0, 0
    power, area, first, absolute, side = 0.0, 0.0, 0.0, 0.0, 0.0
    lo, hi = d.peaks[b], d.peaks[b + 1]
    start = min(m - 4.0 * width, target - 13.0 * width)
    end = max(m + 4.0 * width, target + 13.0 * width)
    j = _lower(d.mz, lo, hi, start)
    while j < hi and d.mz[j] < end:
        diff = d.mz[j] - target
        z = diff / width
        w = _weight(z)
        raw *= 1.0 - _weight((d.mz[j] - m) / width)
        side += 0.5 * _weight(abs(z) - 9.0)
        miss *= 1.0 - w
        if d.slots[j] < 0:
            hidden *= 1.0 - w
        if abs(diff) <= 5e-6 * m:
            precise = 1
        power += w * d.fraction[j]
        area += w
        first += w * z
        absolute += w * abs(z)
        j += 1
    support = 1.0 - miss
    row[8] += 1
    row[9] += same_parent
    if not math.isnan(energy):
        row[11] += 1
        row[12] += energy
        row[13] += abs(energy)
        if energy != 0:
            row[19] += support
        ce[0] += support
        ce[1] += energy * support
    row[14] += 1.0 - raw
    row[15] += support
    row[16] += 1.0 - hidden
    row[17] += precise
    row[18] += same_parent * support
    row[20] += 10.0 * math.sqrt(power)
    if support > 0:
        row[21] += support * _ratio(power, f)
        row[22] += support * first / area
        row[23] += support * absolute / area
    row[24] += support * shift / width
    row[25] += support * offset
    row[26] += support * slope / 5.0
    row[27] += support * reliability
    row[30] += side
    row[31] += miss


@njit(cache=True, inline="always")
def _ratio(power, f):
    return math.tanh(0.25 * math.log((power + 1e-8) / (f + 1e-8)))


@njit(cache=True)
def _witness(d, k, a, b, i, fit, sign, remove, row, ce, audit):
    m, f = d.mz[i], d.fraction[i]
    pa, pb = d.parent[a], d.parent[b]
    za, zb = d.polarity[a], d.polarity[b]
    loss = pa - m
    echo = loss + H * zb
    if echo > 0.0:
        width = math.sqrt(_variance(pa) + _variance(m) + _variance(echo))
        support, tail, _ = _evidence(d, b, echo, width, i)
        field = 38 if a == b else 40
        row[field] += support
        row[field + 1] += tail
    if a == b:
        width = math.sqrt(2.0 * _variance(m))
        for step in (0, 1):
            support, tail, power = _evidence(d, b, m + (step * 2 - 1) * C13, width, i)
            row[42 + step] += support
            row[44 + step] += support * _ratio(power, f)
            row[46 + step] += tail
        return
    same_parent = za == zb and abs(pb - pa) <= 1e-5 * max(pa, pb)
    x = pb - loss
    if x > 0:
        width = math.sqrt(_variance(pa) + _variance(pb) + _variance(x) + _variance(m))
        support, tail, power = _evidence(d, b, x, width, i)
        row[32] += support
        row[33] += tail
        row[34] += support * (not same_parent)
        row[35] += 10.0 * math.sqrt(power)
    if za != zb:
        row[10] += 1
        x = m + H * (zb - za)
        support, tail, _ = _evidence(d, b, x, math.sqrt(2.0 * _variance(m)), i)
        row[36] += support
        row[37] += tail
    elif m <= max(pb + 2.0, d.mz[d.peaks[b + 1] - 1] + 13.0 * math.sqrt(2.0 * _variance(m))):
        # A lower measured precursor cannot exclude peaks actually recorded.
        offset, slope, r = _predict(fit, remove[k], m * 0.001, sign, audit)
        energy = math.tanh((d.energy[b] - d.energy[a]) / 50.0)
        _direct(d, b, m, f, offset, slope, r, same_parent, energy, row, ce)


@njit(cache=True, nogil=True)
def _block(d, out, report, first, stop):
    n = d.retained.shape[1]
    remove = np.zeros((n, 3), np.float64)
    ordered = np.empty(n, np.int32)
    for owner in range(first, stop):
        beg, end = d.scans[owner], d.scans[owner + 1]
        if beg == end:
            continue
        work = np.zeros((n, WIDTH), np.float64)
        audit = np.zeros(len(AUDIT), np.float64)
        ce = np.zeros((n, 2), np.float64)
        starts = np.zeros(end - beg + 1, np.int32)
        total_tail = 0.0
        size = 0
        for a in range(beg, end):
            lo, hi = d.peaks[a], d.peaks[a + 1]
            unkept, tic = 0, 0.0
            for i in range(lo, hi):
                if d.slots[i] < 0:
                    tic += d.fraction[i]
                    unkept += 1
                else:
                    ordered[size] = i
                    size += 1
            total_tail += tic
            starts[a - beg + 1] = size
            if hi - lo == unkept:
                audit[2] += 1
            for o in range(starts[a - beg], size):
                row = work[d.slots[ordered[o]]]
                row[0], row[1], row[2] = hi - lo, unkept, tic
        audit[0], audit[1] = d.peaks[end] - d.peaks[beg], size
        for a in range(beg, end):
            for b in range(a, end):
                fit = (1.0, 0.0, 0.04, 0.0, 0.0, 0)
                if a != b and d.polarity[a] == d.polarity[b]:
                    audit[3] += 1
                    remove[:, 0] = 0
                    fit = _alignment(d, a, b, remove, audit)
                for o in range(starts[a - beg], starts[a - beg + 1]):
                    i = ordered[o]
                    k = d.slots[i]
                    _witness(d, k, a, b, i, fit, 1.0, remove, work[k], ce[k], audit)
                if a != b:
                    for o in range(starts[b - beg], starts[b - beg + 1]):
                        i = ordered[o]
                        k = d.slots[i]
                        _witness(d, k, b, a, i, fit, -1.0, remove, work[k], ce[k], audit)
        for k in range(n):
            if d.retained[owner, k] < 0:
                continue
            row = work[k]
            row[3], row[4], row[5] = audit[0], audit[2], total_tail / (end - beg)
            row[6], row[7] = audit[4], audit[10]
            row[12] /= max(1.0, row[11])
            row[13] /= max(1.0, row[11])
            for j in range(21, 28):
                row[j] /= 1.0 + row[15]
            row[28] = row[15] / max(1.0, row[8])
            row[29] = (ce[k, 1] - row[12] * ce[k, 0]) / (1.0 + ce[k, 0])
            for j in range(WIDTH):
                out[owner, k, j] = row[j] if j in LINEAR else math.log1p(row[j])
        report[owner, :] = audit


@njit(cache=True)
def _fractions(peaks, mz, power):
    out = np.empty(len(power), np.float64)
    for s in range(len(peaks) - 1):
        a, b = peaks[s], peaks[s + 1]
        total = 0.0
        for j in range(a, b):
            if not (mz[j] > 0 and power[j] > 0) or j > a and mz[j - 1] > mz[j]:
                raise ValueError("expected sorted, positive acquisition")
            total += power[j]
        if not (math.isfinite(total) and math.isfinite(mz[b - 1])):
            raise ValueError("nonfinite measurement")
        for j in range(a, b):
            out[j] = power[j] / total
    return out


def _readonly(x, dtype):
    a = np.ascontiguousarray(x, dtype=dtype).view()
    a.setflags(write=False)
    return a


def project(scans, peaks, parent, polarity, ce, mz, power, retained, *, pool=None):
    """Return float32 [owners, slots, 48] and diagnostics on physical occurrences.

    scans and peaks are cumulative offsets, including the last endpoint.
    ce is [scans, observed CE slots], NaN for missing values. No absolute scan
    ID is used. The caller can supply a bounded thread pool with map().
    """
    scans, peaks, retained = (np.asarray(x) for x in (scans, peaks, retained))
    n = len(parent)
    if not (
        scans.ndim == peaks.ndim == 1
        and scans.dtype.kind in "iu"
        and peaks.dtype.kind in "iu"
        and retained.dtype.kind == "i"
        and len(peaks) == n + 1
        and scans[0] == peaks[0] == 0
        and scans[-1] == n
        and np.all(scans[1:] >= scans[:-1])
        and np.all(peaks[1:] > peaks[:-1])
        and len(mz) == len(power) == peaks[-1] < 2**31
        and np.shape(mz) == np.shape(power) == (len(mz),)
        and np.shape(parent) == np.shape(polarity) == (n,)
        and (np.abs(polarity) == 1).all()
        and np.all(np.isfinite(parent))
        and np.all(np.asarray(parent) > 0)
        and ce.ndim == 2
        and len(ce) == n
        and not np.isinf(ce).any()
        and retained.ndim == 2
        and retained.shape[0] == len(scans) - 1
        and retained.shape[1] < 2**15
        and (retained >= -1).all()
    ):
        raise ValueError("invalid acquisition axes")
    ok = retained >= 0
    edges = peaks[scans]
    if not np.all(~ok | ((retained >= edges[:-1, None]) & (retained < edges[1:, None]))):
        raise ValueError("crossed occurrence owner")
    slots = np.full(len(mz), -1, np.int16)
    k = np.broadcast_to(np.arange(retained.shape[1], dtype=np.int16), retained.shape)[ok]
    ids = retained[ok]
    slots[ids] = k
    if not np.array_equal(slots[ids], k):
        raise ValueError("duplicate occurrence")
    energies = np.full(n, np.nan)
    count = np.sum(np.isfinite(ce), axis=1)
    np.divide(np.nansum(ce, axis=1, dtype=np.float64), count, out=energies, where=count > 0)
    mz, power = _readonly(mz, np.float64), _readonly(power, np.float64)
    peaks = _readonly(peaks, np.int32)
    data = _Data(
        _readonly(scans, np.int32),
        peaks,
        _readonly(parent, np.float64),
        _readonly(polarity, np.int8),
        energies,
        mz,
        _fractions(peaks, mz, power),
        slots,
        _readonly(retained, np.int32),
    )
    out = np.zeros((*retained.shape, WIDTH), np.float32)
    audit = np.zeros((len(retained), len(AUDIT)), np.float64)

    def work(a):
        _block(data, out, audit, a, min(len(retained), a + 32))

    for _ in (map if pool is None else pool.map)(work, range(0, len(retained), 32)):
        pass
    if not np.isfinite(out).all() or not np.isfinite(audit).all():
        raise ValueError("nonfinite scan statistics")
    return out, audit


def bf16(x):
    """Little-endian bfloat16 storage words, IEEE nearest with ties to even."""
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("expected finite float32 features")
    u = x.view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")
