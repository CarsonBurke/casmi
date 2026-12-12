"""Exact bounded subformula witnesses for every product peak and complementary loss.

The atomic formula of a product ion includes its carrier. Removing that formula
from the measured precursor ion must leave a nonnegative atom inventory. A
memoized search over every non-CH subcomposition shares the expensive spectral
lookup among roots, leaving only integer bounds and residuals per event.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem
from casmi.inverse import observed_search as search
from casmi.physics import precursor_iso_ppm as iso

MASSES = chem.ELEMENT_MASSES
ELECTRON = chem.ELECTRON
# Twice the valence surplus relative to a saturation count, excluding the
# component's two terminal valences. P and S use the broad admissible side.
VALENCE = np.array([2, -1, 1, 0, 3, 4, -1, -1, -1, -1, 2, 1, 4, -1, -1, 3], np.int32)
FEATURES = (
    "any",
    "bounded",
    "broad",
    "satellite",
    "paired",
    "neutral",
    "even_electron",
    "bounded_count",
    "paired_count",
    "bounded_tic",
    "paired_tic",
    "supported",
    "product_precision",
    "mass_shift",
    "m0",
    "m1",
    "m2",
)
WIDTH = len(FEATURES)
PERIOD = 12.0
RESOLUTION = 256
BINS = 12 * RESOLUTION
H = MASSES[1]
SIGMA_BASE = 0.00035
SIGMA_PPM = 1.8e-6
WINDOW = 10.0
TABLE = 16384


@njit(cache=True)
def _hydrogen(masses, active, hydrogen):
    """Index possible hydrogen counts by the residual modulo carbon-12.

    Let r = measured_atom_mass - h*m_H - m_heavy. For any legal carbon
    count r must equal 12*c within tolerance. Index the first two terms
    modulo 12 once and gather all possible peak/H pairs in a circular
    neighborhood of m_heavy. A final exact comparison uses float64 masses.
    """
    band = 0.0
    for i in active:
        band = max(band, WINDOW / masses[i, 1])
    if not 0.0 < band < 0.44:
        raise ValueError("product window outside unique nominal radius")
    pad = int(np.ceil(band * RESOLUTION)) + 1
    # One copy in the central period and at most one near either boundary.
    count = len(active) * (hydrogen + 1)
    keys = np.empty(2 * count, np.int32)
    entries = np.empty(2 * count, np.int32)
    offsets = np.zeros(BINS + 2 * pad + 1, np.int32)
    n = 0
    for i in active:
        m = masses[i, 0]
        for h in range(hydrogen + 1):
            y = m - H * h
            if y < -band:
                break
            residue = y - PERIOD * np.floor(y / PERIOD)
            key = min(BINS - 1, int(residue * RESOLUTION)) + pad
            entry = i * (hydrogen + 1) + h
            keys[n] = key
            entries[n] = entry
            offsets[key + 1] += 1
            n += 1
            if key < 2 * pad or key >= BINS:
                alias = key + BINS if key < 2 * pad else key - BINS
                keys[n] = alias
                entries[n] = entry
                offsets[alias + 1] += 1
                n += 1
    for j in range(1, len(offsets)):
        offsets[j] += offsets[j - 1]
    cursors = offsets.copy()
    pairs = np.empty((n, 2), np.int32)
    for j in range(n):
        key = keys[j]
        entry = entries[j]
        pairs[cursors[key], 0] = entry // (hydrogen + 1)
        pairs[cursors[key], 1] = entry % (hydrogen + 1)
        cursors[key] += 1
    return offsets, pairs, pad, band


@njit(cache=True)
def _events(index, masses, carbon, x, y, records, n):
    offsets, pairs, pad, band = index
    residue = x - PERIOD * np.floor(x / PERIOD)
    a = pad + int(np.floor((residue - band) * RESOLUTION))
    b = pad + int(np.floor((residue + band) * RESOLUTION)) + 1
    for k in range(offsets[a], offsets[b]):
        j, h = pairs[k, 0], pairs[k, 1]
        m = masses[j, 0] - x
        c = int(np.floor((m - h * H) / PERIOD + 0.5))
        if c < 0 or c > carbon:
            continue
        error = (m - (c * PERIOD + h * H)) * masses[j, 1]
        if abs(error) <= WINDOW:
            records[n, 0] = j
            records[n, 1] = c
            records[n, 2] = h
            records[n, 3] = y + 2 * c - h
            records[n, 4] = error
            n += 1
    return n


@njit(cache=True, inline="always")
def _score(u):
    return 1.0 / (1.0 + u * u)


@njit(cache=True)
def _summarize(values, matches, touched, n, masses, n_peaks, scale, total, weight):
    for index in range(n):
        j = touched[index]
        raw, direct, paired, neutral, even, null = matches[j]
        s = masses[j, 2]
        x = s / scale
        direct_sc = _score(direct)
        paired_sc = _score(paired)
        values[0] += weight * x * _score(raw)
        values[1] += weight * x * direct_sc
        values[2] += weight * x * _score(direct / 3)
        values[3] += weight * x * _score(null)
        values[4] += weight * x * paired_sc
        values[5] += weight * x * _score(neutral)
        values[6] += weight * x * _score(even)
        values[7] += weight * direct_sc / n_peaks
        values[8] += weight * paired_sc / n_peaks
        values[9] += weight * s * s * direct_sc / total
        values[10] += weight * s * s * paired_sc / total
        values[11] += weight * x * (direct <= 5)


@njit(cache=True)
def _matches(
    records,
    start,
    end,
    c,
    h,
    unsat,
    delta,
    measured,
    masses,
    marks,
    matches,
    touched,
    n,
    seq,
    required,
    element,
    number,
    available,
):
    for k in range(start, end):
        if int(records[k, 1]) > c or int(records[k, 2]) > h:
            continue
        j = int(records[k, 0])
        if required:
            retained = j // len(masses)
            j -= retained * len(masses)
            used = int(records[k, 1]) if element == 0 else available
            if used < retained or number - used < required - retained:
                continue
        u = int(records[k, 3])
        root_err = records[k, 4]
        if marks[j] != seq:
            touched[n] = j
            n += 1
            matches[j, :] = np.inf
            marks[j] = seq
        matches[j, 0] = min(matches[j, 0], abs(root_err))
        if u < -3 or unsat - u < -2:
            continue
        matches[j, 1] = min(matches[j, 1], abs(root_err))
        offset = delta * masses[j, 1]
        proportional = root_err - offset * (masses[j, 0] / measured)
        matches[j, 2] = min(matches[j, 2], abs(proportional))
        matches[j, 3] = min(matches[j, 3], abs(root_err - offset))
        if u & 1:
            matches[j, 4] = min(matches[j, 4], abs(root_err))
        matches[j, 5] = min(matches[j, 5], abs(abs(root_err) - 7.0))
    return n


@njit(cache=True)
def _scan(masses, measured, atoms, delta, trust, out, workspace, required, element, shift):
    """A single product-charge hypothesis over every competing ion composition."""
    keys, age, starts, stops, records = workspace
    carbon = int(np.max(atoms[:, 0]))
    hydrogen = int(np.max(atoms[:, 1]))
    # At <0.44 Da, H counts 1–11 apart cannot share an integral-C witness.
    n_limit = len(records) - (required + 1) * len(masses) * (1 + hydrogen // 12)
    if n_limit <= 0:
        raise ValueError("insufficient event workspace")
    age[:] = -1
    power = 0.0
    intensity = 0.0
    active = np.flatnonzero((masses[:, 0] > 0) & (masses[:, 0] < measured - 0.5))
    for j in active:
        power += masses[j, 2]
        intensity += masses[j, 2] ** 2
    if not len(active) or not intensity:
        return 0, 0, 0
    # Each isotope assignment points back to one observed peak. Hydrogen
    # lookup operates on its mass corrected to the monoisotopic equivalent.
    probes = masses
    expanded = active
    if required:
        probes = np.empty(((1 + required) * len(masses), 3), np.float64)
        expanded = np.empty((1 + required) * len(active), np.int64)
        for i in range(required + 1):
            start_row = i * len(masses)
            probes[start_row : start_row + len(masses)] = masses
            probes[start_row : start_row + len(masses), 0] -= (shift / required) * i
            expanded[i * len(active) : (i + 1) * len(active)] = active + start_row
    index = _hydrogen(probes, expanded, hydrogen)
    marks = np.full(len(masses), -1, np.int32)
    touched = np.empty(len(masses), np.int32)
    matches = np.empty((len(masses), 6), np.float64)
    # Mixed radix gives every attainable heavy-state vector its own integer.
    # Check the cardinality before multiplication to avoid key collisions.
    radix = np.empty(16, np.int64)
    stride = 1
    for j in range(2, 16):
        radix[j] = stride
        maximum = np.max(atoms[:, j]) + 1
        if maximum < 1 or stride > 9223372036854775807 // maximum:
            raise ValueError("invalid elemental inventory")
        stride *= maximum
    work = np.empty(16, np.int32)
    stack = np.empty(16, np.int32)
    n_records = epoch = used = states = calls = hits = 0
    for r in range(len(atoms)):
        if trust[r] == 0:
            continue
        formula = atoms[r]
        unsat = 2 * formula[0] - formula[1]
        m = 0
        for j in range(2, 16):
            if formula[j]:
                work[j] = 0
                stack[m] = j
                m += 1
                unsat += VALENCE[j] * formula[j]
        n = key = v = 0
        work[:] = 0
        while True:
            if used >= TABLE // 2 or n_records >= n_limit:
                n_records = used = 0
                epoch += 1
            # Fibonacci hashing avoids collisions among mixed-radix neighbors.
            slot = np.int64((np.uint64(key) * np.uint64(11400714819323198485)) >> np.uint64(50))
            while age[slot] == epoch and keys[slot] != key:
                slot = (slot + 1) & (TABLE - 1)
            states += 1
            if age[slot] != epoch:
                age[slot] = epoch
                keys[slot] = key
                starts[slot] = n_records
                mass = 0.0
                for j in range(2, 16):
                    mass += work[j] * MASSES[j]
                n_records = _events(index, probes, carbon, mass, v, records, n_records)
                stops[slot] = n_records
                used += 1
                calls += 1
            start, stop = starts[slot], stops[slot]
            hits += stop - start
            n = _matches(
                records,
                start,
                stop,
                formula[0],
                formula[1],
                unsat,
                delta[r],
                measured,
                masses,
                marks,
                matches,
                touched,
                n,
                r,
                required,
                element,
                formula[element],
                work[element],
            )
            p = 0
            while p < m:
                j = stack[p]
                if work[j] < formula[j]:
                    work[j] += 1
                    key += radix[j]
                    v += VALENCE[j]
                    break
                key -= work[j] * radix[j]
                v -= work[j] * VALENCE[j]
                work[j] = 0
                p += 1
            if p == m:
                break
        _summarize(out[r], matches, touched, n, masses, len(active), power, intensity, trust[r])
    return states, calls * len(expanded), hits


@njit(cache=True)
def _workspace(limit):
    return (
        np.empty(TABLE, np.int64),
        np.empty(TABLE, np.int32),
        np.empty(TABLE, np.int32),
        np.empty(TABLE, np.int32),
        np.empty((limit + 262144, 5), np.float64),
    )


@lru_cache(maxsize=16)
def assignments(names):
    """Alternative probabilities are defined once in the raw observation model."""
    carrier_counts = []
    encoding = []
    for name in names:
        channels = search.channels(name)
        carrier_counts.append(len(channels))
        for channel in channels:
            ion = chem.parse_adduct(channel.adduct)
            encoding.append(
                (
                    ion.n_mol,
                    ion.charge,
                    channel.shift,
                    ion.delta_mass,
                    chem.ELEMENT_INDEX.get(channel.element, 0),
                    channel.required,
                    channel.log_prior,
                    *chem.formula_vector(dict(ion.delta)),
                )
            )
    return np.r_[0, np.cumsum(carrier_counts)], np.array(encoding, np.float64)


R1 = iso._R1_ELEM10
R2 = iso._R2_ELEM10


@njit(cache=True)
def _envelope(mz, values, pmz, z):
    m0 = m1 = m2 = peak = 0.0
    tol = max(0.004, 20e-6 * pmz)
    for j in range(len(mz)):
        if abs(mz[j] - pmz) <= tol and values[j] > m0:
            m0 = values[j]
            peak = mz[j]
    if m0 > 0:
        for j in range(len(mz)):
            gap = (mz[j] - peak) * abs(z)
            if abs(gap - iso.DM_C13) < tol * abs(z):
                m1 += values[j]
            if min(abs(gap - iso.DM_C13_2), abs(gap - iso.DM_CL37), abs(gap - iso.DM_S34)) < tol * abs(z):
                m2 += values[j]
    return peak, m0, m1, m2


@njit(cache=True)
def _ions(channels, formula, mass, pmz, envelope, atoms, delta, trust, branches, out, weight):
    """The full prior stays marginalized. Use its leading carrier for product matching.

    Attenuate product evidence by carrier responsibility when poorly identified.
    Product witnesses must conserve every isotope selected in this channel.
    """
    peak, m0, m1, m2 = envelope
    z = int(channels[0, 1])
    measured = pmz * abs(z) + z * ELECTRON
    for i in range(len(formula)):
        best = -np.inf
        best_choice = 0
        best_err = 0.0
        total = 0.0
        for j in range(len(channels)):
            m, shift, carrier = channels[j, 0], channels[j, 2], channels[j, 3]
            element = int(channels[j, 4])
            if channels[j, 5] and m * formula[i, element] + channels[j, 7 + element] < channels[j, 5]:
                continue
            err = measured - (m * mass[i] + shift + carrier)
            scaled = err / max(1e-9, 4e-6 * (pmz * abs(z) - err))
            logp = channels[j, 6] - 2.5 * np.log1p(scaled * scaled)
            total += np.exp(logp)
            if logp > best:
                best_choice = j
                best = logp
                best_err = err
        leading = channels[best_choice]
        branches[i] = best_choice if leading[5] else 0
        valid = True
        one = two = 0.0
        for e in range(16):
            n = int(leading[0] * formula[i, e] + leading[7 + e])
            valid = valid and n >= 0
            atoms[i, e] = max(0, n)
            if e < 10:
                one += n * R1[e]
                two += n * (R2[e] - 0.5 * R1[e] ** 2)
        two += 0.5 * one * one
        delta[i] = best_err
        # Outlying acquisitions remain in the denominator even if no carrier fits.
        tau = max(0.008, 30e-6 * pmz * abs(z))
        trust[i] = weight * np.exp(best) / total * _score(best_err / tau) if valid else 0
        if m0 > 0 and valid and not leading[5]:
            peak_err = best_err / abs(z) + (peak - pmz)
            out[i, 12] += weight * _score(peak_err / (SIGMA_BASE + SIGMA_PPM * pmz))
            out[i, 13] += weight * _score(peak_err / (3 * (SIGMA_BASE + SIGMA_PPM * pmz)))
            out[i, 14] += weight * _score(best_err / (abs(z) * (SIGMA_BASE + SIGMA_PPM * pmz)))
            if m1 > 0:
                diff = np.log1p(10 * m1 / m0) - np.log1p(10 * max(0.0, one))
                out[i, 15] += weight * _score(diff / 0.35)
            if m2 > 0:
                diff = np.log1p(10 * m2 / m0) - np.log1p(10 * max(0.0, two))
                out[i, 16] += weight * _score(diff / 0.35)
    return z, measured


@njit(cache=True, nogil=True)
def _project(max_h, channels, formula, mass, off, owners, ad, pmz, po, mz, intensity):
    rows = np.zeros((len(formula), WIDTH), np.float64)
    counters = np.zeros(3, np.int64)
    workspace = _workspace(3 * int(np.max(np.diff(po))) * (1 + max_h // 12))
    for q in range(len(owners) - 1):
        a, b = off[q], off[q + 1]
        n = b - a
        if not n:
            continue
        atoms = np.empty((n, 16), np.int32)
        delta = np.empty(n)
        branches = np.zeros(n, np.int32)
        trust = np.empty(n)
        weight = 1.0 / (owners[q + 1] - owners[q])
        for k in range(owners[q], owners[q + 1]):
            lo, hi = po[k], po[k + 1]
            channel = channels[1][channels[0][ad[k]] : channels[0][ad[k] + 1]]
            envelope = _envelope(mz[lo:hi], intensity[lo:hi], pmz[k], int(channel[0, 1]))
            z, measured = _ions(
                channel,
                formula[a:b],
                mass[a:b],
                pmz[k],
                envelope,
                atoms,
                delta,
                trust,
                branches,
                rows[a:b],
                weight,
            )
            values = np.empty((hi - lo, 3), np.float64)
            if abs(z) > 1:
                trust /= abs(z)
            for product in range(1, abs(z) + 1):
                for i in range(lo, hi):
                    value = (mz[i] + np.sign(z) * ELECTRON) * product
                    values[i - lo, 0] = value
                    values[i - lo, 1] = 1.0 / (SIGMA_BASE + SIGMA_PPM * value)
                    values[i - lo, 2] = np.sqrt(intensity[i])
                if np.max(branches) == 0:
                    counts = _scan(values, measured, atoms, delta, trust, rows[a:b], workspace, 0, 0, 0.0)
                    for i in range(3):
                        counters[i] += counts[i]
                    continue
                for j in range(len(channel)):
                    selected = np.flatnonzero(branches == j)
                    if not len(selected):
                        continue
                    sub = rows[a:b][selected]
                    counts = _scan(
                        values,
                        measured,
                        atoms[selected],
                        delta[selected],
                        trust[selected],
                        sub,
                        workspace,
                        int(channel[j, 5]),
                        int(channel[j, 4]),
                        channel[j, 2],
                    )
                    rows[a:b][selected] = sub
                    for i in range(3):
                        counters[i] += counts[i]
    return rows, counters


def project(batch, grid, owner, group):
    """Single chemistry path for raw inference, development replay and FIT issuance."""
    owner = np.asarray(owner, dtype=np.int64)
    group = np.asarray(group, dtype=np.int64)
    if (
        group.ndim != 1
        or group.shape != owner.shape
        or np.any(group < 0)
        or np.any(group >= len(grid.mass))
        or np.any(owner < 0)
        or np.any(np.diff(owner) < 0)
        or np.any(owner >= len(batch.owner_offsets) - 1)
    ):
        raise ValueError("invalid formula or owner axis")
    if not len(owner):
        return np.empty((0, WIDTH)), np.zeros(3, np.int64)
    off = np.r_[0, np.bincount(owner, minlength=len(batch.owner_offsets) - 1).cumsum()]
    channels = assignments(tuple(batch._vocab))
    formula = np.asarray(grid.formula[group], np.int32)
    mult = int(channels[1][:, 0].max())
    h = int(formula[:, 1].max() * mult + channels[1][:, 8].max())
    out, counts = _project(
        h,
        channels,
        formula,
        np.asarray(grid.mass[group], np.float64),
        off,
        np.ascontiguousarray(batch.owner_offsets, dtype=np.int64),
        np.ascontiguousarray(batch.adduct_id, dtype=np.int32),
        np.ascontiguousarray(batch.precursor_mz, dtype=np.float64),
        np.ascontiguousarray(batch.peak_off, dtype=np.int64),
        np.ascontiguousarray(batch.mz, dtype=np.float64),
        np.ascontiguousarray(batch.intensity, dtype=np.float32),
    )
    if not np.isfinite(out).all() or np.any(out < 0) or np.any(out > 1.000001):
        raise ValueError("invalid normalized evidence")
    return out, counts
