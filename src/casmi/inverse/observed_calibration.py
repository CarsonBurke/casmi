"""Infer acquisition drift and jointly conserved recurring products and losses.

Ion masses include the signed electron correction. Each scan supplies a robust
affine error curve without consulting any candidate. Each root then constrains
both sides of every recurring assignment and the placement of any isotope.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse import observed_calibration_atlas as source
from casmi.inverse import observed_search_lattice as base

# Four 12-bit counters with an independent subtraction guard in each word.
GUARD = sum(1 << (13 * k + 12) for k in range(4))
STEP = 128
CALIBRATION = (
    "mu",
    "sigma",
    "anchors",
    "coverage",
    "chno_mu",
    "chno_sigma",
    "chno_anchors",
    "chno_coverage",
    "pmz",
    "peak",
    "intercept",
    "slope",
    "charge",
)
CHANNELS = (
    "precision",
    "theoretical",
    "peak_precision",
    "chno_mass",
    "chno_peak",
    "shift_mass",
    "shift_peak",
    "certain_mass",
    "certain_peak",
    "unbounded_direct",
    "unbounded_loss",
    "direct",
    "loss",
    "closure",
    "direct_fraction",
    "loss_fraction",
    "closure_fraction",
)
WIDTH = len(CHANNELS)


def chno():
    """Recurrence-free fixed control of low-mass, valence-admissible anchors."""
    c, h, n, o = np.indices((27, 62, 9, 11), dtype=np.int32).reshape(4, -1)
    m = c * base.MASSES[0] + h * base.MASSES[1] + n * base.MASSES[2] + o * base.MASSES[3]
    return np.unique(m[(m >= 15) & (m < 320) & (2 * c - h + n >= -3)])


@njit(cache=True)
def _words(atoms):
    packed = np.zeros((len(atoms), 4), np.int64)
    valence = np.zeros(len(atoms), np.int32)
    for i in range(len(atoms)):
        for j in range(16):
            n = int(atoms[i, j])
            if n < 0 or n >= 4096:
                raise ValueError("unsupported atom count")
            packed[i, j // 4] += n << (13 * (j % 4))
            valence[i] += n * base.VALENCE[j]
    return packed, valence


def references(atlas):
    """Indexed polarity-specific atlas, with a fifth recurrence-free anchor class."""
    control = chno()
    counts = atlas["support"]
    if counts.shape != (len(atlas["mass"]), source.FOLDS + 1) or np.any(counts[:, 0] < source.SUPPORT):
        raise ValueError("unsupported atlas")
    atoms = np.ascontiguousarray(atlas["formula"], np.uint8)
    packed, valence = _words(atoms)
    mass = np.r_[atlas["mass"], control]
    kind = np.r_[atlas["kind"], np.full(len(control), 4, np.uint8)]
    strength = 1 - 1 / np.sqrt(1 + counts / 4)
    strength[counts < source.SUPPORT] = 0
    weights = np.r_[strength, np.ones((len(control), strength.shape[1]))]
    offsets = np.r_[0, np.bincount(kind, minlength=5).cumsum()]
    if offsets.size != 6 or not np.all(kind[1:] >= kind[:-1]) or np.any(mass < 0):
        raise ValueError("invalid calibration atlas")
    limits = np.arange(int(np.ceil(mass.max() * STEP)) + 3, dtype=np.float64) / STEP
    lookup = np.empty((5, len(limits)), np.int32)
    for k in range(5):
        a, b = offsets[k : k + 2]
        if np.any(np.diff(mass[a:b]) < 0):
            raise ValueError("unsorted reference masses")
        lookup[k] = a + np.searchsorted(mass[a:b], limits)
    return mass, lookup, np.ascontiguousarray(weights, np.float32), atoms, packed, valence


@njit(cache=True, inline="always")
def _span(lookup, kind, left, right):
    last = lookup.shape[1] - 1
    lo = max(0, min(last, int(left * STEP)))
    hi = max(0, min(last, int(right * STEP) + 1))
    return lookup[kind, lo], lookup[kind, hi]


@njit(cache=True, inline="always")
def _sigma(x):
    # mDa floor for low-mass rounding, increasing proportional spread at high m/z.
    return source.SIGMA_DA + source.SIGMA_PPM * x


@njit(cache=True)
def _estimate(x, power, pmz, ref, kind, fold):
    """Robust posterior in mDa units with one candidate assignment per peak."""
    mass, lookup, reliability, _, _, _ = ref
    z = np.empty((len(x), 3))
    n = 0
    scale = max(1e-30, power.max()) if len(power) else 1.0
    for i, m in enumerate(x):
        if m < 15 or m >= pmz - source.EXCLUDE or m >= 500:
            continue
        window = 0.0009 + 15.0e-6 * m
        a, b = _span(lookup, kind, m - window, m + window)
        quality = 0.0
        error = 0.0
        alternatives = 0
        for j in range(a, b):
            if reliability[j, fold] == 0:
                continue
            difference = m - mass[j]
            if abs(difference) > window:
                continue
            alternatives += 1
            value = reliability[j, fold] * base._score(2 * difference / window)
            if value > quality:
                quality = value
                error = difference
        if quality > 0:
            z[n, 0] = m * 0.001
            z[n, 1] = error * 1000
            z[n, 2] = quality * (0.5 + 0.5 * np.sqrt(power[i] / scale)) / np.sqrt(alternatives)
            n += 1

    # Prior std 0.35 mDa and 4 ppm. An isolated peak cannot fix a slope.
    intercept = slope = 0.0
    ppm = pmz * 0.001
    uncertainty = 0.0
    certainty = 0.0
    for inflate in (3.0, 1.6, 1.0, 1.0):
        a = 1 / 0.35**2
        b = 0.0
        c = 1 / 4.0**2
        u = v = 0.0
        certainty = 0.0
        for i in range(n):
            t, y, w = z[i]
            s = 0.2 + 1.6 * t
            strength = w * base._score((y - intercept - t * slope) / (inflate * s))
            precision = strength / (s * s)
            a += precision
            b += precision * t
            c += precision * t * t
            u += precision * y
            v += precision * t * y
            certainty += strength
        d = a * c - b * b
        intercept = (u * c - b * v) / d
        slope = (a * v - b * u) / d
        uncertainty = np.sqrt((c - 2 * b * ppm + a * ppm * ppm) / d) * 0.001
    return (
        (intercept + ppm * slope) * 0.001,
        uncertainty,
        float(n),
        certainty,
        intercept * 0.001,
        slope * 1.0e-6,
    )


@njit(cache=True, inline="always")
def _fits(parent, parent_idx, event, event_idx):
    for k in range(4):
        delta = (parent[parent_idx, k] + GUARD) - event[event_idx, k]
        if (delta & GUARD) != GUARD:
            return False
    return True


@njit(cache=True, inline="always")
def _equal(parent, i, parts, d, loss):
    for k in range(4):  # noqa: SIM110 - explicit loop for Numba
        if parts[d, k] + parts[loss, k] != parent[i, k]:
            return False
    return True


@njit(cache=True, inline="always")
def _improvement(delta, shift, width):
    t = delta / width
    u = (delta - shift) / width
    return np.log1p(t * t) - np.log1p(u * u)


@njit(cache=True)
def _parent(out, delta, trust, pmz, peak, cal, plain):
    width = _sigma(pmz)
    for i in range(len(delta)):
        e = delta[i]
        h = e + (peak - pmz)
        w = trust[i]
        s = np.sqrt(width * width + cal[1] * cal[1])
        plain_width = np.sqrt(width * width + plain[1] * plain[1])
        for k in range(2):
            sign = 1 - 2 * k
            out[k, i, 0] -= w * np.log1p((e / (2 * width)) ** 2)
            out[k, i, 1] += w * base._score(e / 0.00004)
            out[k, i, 3] += w * _improvement(e, sign * plain[0], plain_width)
            out[k, i, 5] += w * _improvement(e, sign * cal[0], s)
            out[k, i, 7] += w * base._score((e - sign * cal[0]) / s) * width / s
            if peak > 0:
                out[k, i, 2] -= w * np.log1p((h / (2 * width)) ** 2)
                out[k, i, 4] += w * _improvement(h, sign * plain[0], plain_width)
                out[k, i, 6] += w * _improvement(h, sign * cal[0], s)
                out[k, i, 8] += w * base._score((h - sign * cal[0]) / s) * width / s


@njit(cache=True)
def _visit(
    ref,
    fold,
    kind,
    atom,
    words,
    surplus,
    order,
    delta,
    first,
    last,
    measured,
    x,
    mu,
    inv,
    unit,
    retained,
    required,
    element,
    best,
):
    """Resolve all isotope placements. Closure requires both observed sides to sum exactly."""
    mass, lookup, rel, atoms, parts, valence = ref
    radius = 6 / inv + abs(mu)
    d = x - unit * retained
    dl, dh = _span(lookup, kind, d - radius, d + radius)
    loss = measured - x - unit * (required - retained)
    ll, lh = _span(
        lookup, kind + 2, loss - delta[order[last - 1]] - radius, loss - delta[order[first]] + radius
    )
    if dl == dh and ll == lh:
        return

    for j in range(dl, dh):
        if rel[j, fold] == 0 or abs(d - mass[j]) > radius:
            continue
        a = rel[j, fold] * base._score((d - mass[j] - mu) * inv)
        b = rel[j, fold] * base._score((d - mass[j] + mu) * inv)
        for p in range(first, last):
            i = order[p]
            best[i, 0] = max(best[i, 0], a)
            best[i, 1] = max(best[i, 1], b)
            if surplus[i] - valence[j] < -2 or not _fits(words, i, parts, j):
                continue
            if required and (
                atoms[j, element] < retained or atom[i, element] - atoms[j, element] < required - retained
            ):
                continue
            best[i, 4] = max(best[i, 4], a)
            best[i, 5] = max(best[i, 5], b)

    # The loss is the exact theoretical ion mass minus the drift-corrected product.
    # Root errors are sorted. Sweep a moving admissible interval backwards in mass.
    low = high = first
    for j in range(lh - 1, ll - 1, -1):
        if rel[j, fold] == 0:
            continue
        center = loss - mass[j]
        while low < last and delta[order[low]] < center - radius:
            low += 1
        high = max(low, high)
        while high < last and delta[order[high]] <= center + radius:
            high += 1
        for p in range(low, high):
            i = order[p]
            a = rel[j, fold] * base._score((center - delta[i] + mu) * inv)
            b = rel[j, fold] * base._score((center - delta[i] - mu) * inv)
            best[i, 2] = max(best[i, 2], a)
            best[i, 3] = max(best[i, 3], b)
            if surplus[i] - valence[j] < -3 or not _fits(words, i, parts, j):
                continue
            if required and (
                atoms[j, element] < required - retained or atom[i, element] - atoms[j, element] < retained
            ):
                continue
            best[i, 6] = max(best[i, 6], a)
            best[i, 7] = max(best[i, 7], b)
            if not best[i, 4]:
                continue
            for t in range(dl, dh):
                if rel[t, fold] > 0 and abs(d - mass[t]) <= radius and _equal(words, i, parts, t, j):
                    scale = np.sqrt(rel[t, fold] / rel[j, fold])
                    best[i, 8] = max(best[i, 8], a * scale)
                    best[i, 9] = max(best[i, 9], b * scale)
                    break


@njit(cache=True)
def _scan(ref, fold, kind, atom, branches, channels, delta, trust, x, power, measured, cal, out):
    n = len(atom)
    if not n or not len(x):
        return
    total = power.sum()
    if total <= 0:
        return
    words, surplus = _words(atom)
    best = np.zeros((n, 10))
    for branch in range(len(channels)):
        chosen = np.flatnonzero((branches == branch) & (trust > 0.0))
        if not len(chosen):
            continue
        order = chosen[np.argsort(delta[chosen])]
        req = int(channels[branch, 5])
        element = int(channels[branch, 4])
        unit = channels[branch, 2] / max(1, req)
        first = 0
        while first < len(order):
            # Do not sweep across a different nominal carrier, even on an outlier scan.
            last = first + 1
            while last < len(order) and delta[order[last]] - delta[order[first]] < 0.04:
                last += 1
            for j, m in enumerate(x):
                mu = cal[4] + cal[5] * m
                inv = 1.0 / _sigma(m)
                for p in range(first, last):
                    i = order[p]
                    for h in range(10):
                        best[i, h] = 0.0
                for retained in range(req + 1):
                    _visit(
                        ref,
                        fold,
                        kind,
                        atom,
                        words,
                        surplus,
                        order,
                        delta,
                        first,
                        last,
                        measured,
                        m,
                        mu,
                        inv,
                        unit,
                        retained,
                        req,
                        element,
                        best,
                    )
                for p in range(first, last):
                    i = order[p]
                    w = trust[i] * power[j] / total
                    z = trust[i] / len(x)
                    for h in range(2):
                        for k in range(5):
                            out[h, i, 9 + k] += best[i, 2 * k + h] * w
                        for k in range(3):
                            out[h, i, 14 + k] += best[i, 4 + 2 * k + h] * z
            first = last


@njit(cache=True, nogil=True)
def _project(ref, fold, channels, formula, mass, off, owner, ad, pmz, po, mz, intensity):
    out = np.zeros((2, len(formula), WIDTH))
    diagnostics = np.zeros((len(pmz), len(CALIBRATION)))
    for q in range(len(owner) - 1):
        a, b = off[q], off[q + 1]
        n = b - a
        weight = 1.0 / (owner[q + 1] - owner[q])
        atom = np.empty((n, 16), np.int32)
        delta = np.empty(n)
        trust = np.empty(n)
        branch = np.empty(n, np.int32)
        scratch = np.zeros((n, base.WIDTH))
        for j in range(owner[q], owner[q + 1]):
            current = channels[1][channels[0][ad[j]] : channels[0][ad[j] + 1]]
            z = int(current[0, 1])
            if abs(z) != 1:
                raise ValueError("expected single-charge acquisition")
            lo, hi = po[j], po[j + 1]
            peaks = mz[lo:hi]
            values = intensity[lo:hi]
            env = base._envelope(peaks, values, pmz[j], z)
            _, measured = base._ions(
                current, formula[a:b], mass[a:b], pmz[j], env, atom, delta, trust, branch, scratch, weight
            )
            active = np.flatnonzero((peaks > 0) & (peaks < pmz[j] - source.EXCLUDE))
            x = peaks[active] + z * base.ELECTRON
            power = np.sqrt(values[active])
            kind = 1 if z > 0 else 0
            cal = _estimate(x, power, measured, ref, kind, fold[q])
            plain = _estimate(x, power, measured, ref, 4, fold[q])
            for k in range(4):
                diagnostics[j, k] = cal[k]
                diagnostics[j, 4 + k] = plain[k]
            diagnostics[j, 8] = pmz[j]
            diagnostics[j, 9] = env[0]
            diagnostics[j, 10] = cal[4]
            diagnostics[j, 11] = cal[5]
            diagnostics[j, 12] = z
            _parent(out[:, a:b], delta, trust, pmz[j], env[0], cal, plain)
            _scan(
                ref, fold[q], kind, atom, branch, current, delta, trust, x, power, measured, cal, out[:, a:b]
            )
    return out, diagnostics


def project(batch, grid, counts, group, ref, fold=None):
    """Return both drift signs on exactly the supplied owner-to-formula axis."""
    n = len(batch.owners)
    counts = np.asarray(counts, np.int64)
    if fold is None:
        fold = np.zeros(n, np.int32)
    fold = np.asarray(fold, np.int32)
    if (
        counts.shape != (n,)
        or np.any(counts < 0)
        or counts.sum() != len(group)
        or group.ndim != 1
        or np.any(group < 0)
        or np.any(group >= len(grid.mass))
        or fold.shape != (n,)
        or np.any(fold < 0)
        or np.any(fold > source.FOLDS)
    ):
        raise ValueError("inconsistent calibration coordinates")
    out, diag = _project(
        ref,
        fold,
        base.assignments(tuple(batch._vocab)),
        np.asarray(grid.formula[group], np.int32),
        np.asarray(grid.mass[group], np.float64),
        np.r_[0, counts.cumsum()],
        np.ascontiguousarray(batch.owner_offsets, dtype=np.int64),
        np.ascontiguousarray(batch.adduct_id, dtype=np.int32),
        np.ascontiguousarray(batch.precursor_mz, dtype=np.float64),
        np.ascontiguousarray(batch.peak_off, dtype=np.int64),
        np.ascontiguousarray(batch.mz, dtype=np.float64),
        np.ascontiguousarray(batch.intensity, dtype=np.float32),
    )
    if not np.isfinite(out).all() or not np.isfinite(diag).all():
        raise ValueError("nonfinite calibrated measurements")
    return out.astype(np.float32), diag
