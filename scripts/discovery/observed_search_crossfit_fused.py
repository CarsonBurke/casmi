"""Invert the elemental incidence across 64 live precursor formulas at a time.

Only the order of work changes. Products are visited in the original increasing
mixed-radix order for every parent, preserving the order of first witnesses.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse import observed_search_lattice as base
from scripts.discovery.observed_bank_codec import _trailing_zeroes


from scripts.discovery.observed_search_crossfit_mask import _masks


@njit(cache=True)
def _visit(
    eligible,
    mask,
    work,
    stack,
    index,
    probes,
    masses,
    nc,
    required,
    element,
    measured,
    delta,
    unsat,
    matches,
    touched,
    counts,
):
    weight = 0.0
    excess = 0
    for e in stack:
        n = work[e]
        weight += n * base.MASSES[e]
        excess += n * base.VALENCE[e]
    offsets, pairs, pad, band = index
    residue = weight - base.PERIOD * np.floor(weight / base.PERIOD)
    a = pad + int(np.floor((residue - band) * base.RESOLUTION))
    b = pad + int(np.floor((residue + band) * base.RESOLUTION)) + 1
    size = 0
    for i in range(offsets[a], offsets[b]):
        j = pairs[i, 0]
        hydrogen = pairs[i, 1]
        # The hydrogen index is shared by all parent blocks in this branch.
        # A later 64-root block may admit more H atoms than this one.
        if hydrogen >= mask.shape[1]:
            continue
        present = eligible & mask[1, hydrogen]
        if not present:
            continue
        m = probes[j, 0] - weight
        carbon = int(np.floor((m - hydrogen * base.H) / base.PERIOD + 0.5))
        if carbon < 0 or carbon > nc:
            continue
        present &= mask[0, carbon]
        if not present:
            continue
        discrepancy = (m - (carbon * base.PERIOD + hydrogen * base.H)) * probes[j, 1]
        raw = abs(discrepancy)
        if raw > base.WINDOW:
            continue
        size += 1
        if required:
            retained = j // len(masses)
            j -= retained * len(masses)
            used = carbon if element == 0 else work[element]
            if used < retained:
                continue
            present &= mask[element, used + required - retained]
            if not present:
                continue
        valence = excess + 2 * carbon - hydrogen
        null = abs(raw - 7.0)
        ratio = masses[j, 0] / measured
        sigma = masses[j, 1]
        while present:
            r = _trailing_zeroes(present)
            present &= present - np.uint64(1)
            if matches[r, j, 0] == np.inf:
                touched[r, counts[r]] = j
                counts[r] += 1
            matches[r, j, 0] = min(matches[r, j, 0], raw)
            if valence < -3 or unsat[r] - valence < -2:
                continue
            offset = delta[r] * sigma
            matches[r, j, 1] = min(matches[r, j, 1], raw)
            matches[r, j, 2] = min(matches[r, j, 2], abs(discrepancy - offset * ratio))
            matches[r, j, 3] = min(matches[r, j, 3], abs(discrepancy - offset))
            if valence & 1:
                matches[r, j, 4] = min(matches[r, j, 4], raw)
            matches[r, j, 5] = min(matches[r, j, 5], null)
    return size


@njit(cache=True)
def _walk(atoms, trust, delta, required, element, index, probes, masses, measured, out, npeaks, power, tic):
    mask, unsat = _masks(atoms, trust)
    stack = np.flatnonzero(mask[2:, 1]) + 2
    work = np.zeros(16, np.int32)
    live = np.empty(len(stack) + 1, np.uint64)
    live[-1] = mask[0, 0]
    nc = np.max(atoms[:, 0])
    matches = np.full((len(trust), len(masses), 6), np.inf)
    touched = np.empty((len(trust), len(masses)), np.int32)
    counts = np.zeros(len(trust), np.int32)
    level = len(stack) - 1
    states = events = 0
    while level < len(stack):
        if level >= 0:
            e = stack[level]
            active = live[level + 1] & mask[e, work[e]]
            if not active:
                work[e] = 0
                level += 1
                if level < len(stack):
                    work[stack[level]] += 1
                continue
            live[level] = active
            if level:
                level -= 1
                continue
        states += 1
        events += _visit(
            live[0],
            mask,
            work,
            stack,
            index,
            probes,
            masses,
            nc,
            required,
            element,
            measured,
            delta,
            unsat,
            matches,
            touched,
            counts,
        )
        if level < 0:
            break
        work[stack[0]] += 1
    for i in range(len(trust)):
        base._summarize(out[i], matches[i], touched[i], counts[i], masses, npeaks, power, tic, trust[i])
    return states, events


@njit(cache=True)
def _scan(masses, measured, atoms, delta, trust, out, required, element, shift):
    active = np.flatnonzero((masses[:, 0] > 0) & (masses[:, 0] < measured - 0.5))
    if not len(active):
        return 0, 0, 0
    power = tic = 0.0
    for j in active:
        power += masses[j, 2]
        tic += masses[j, 2] ** 2
    if not tic:
        return 0, 0, 0
    probes = masses
    expanded = active
    if required:
        probes = np.empty(((1 + required) * len(masses), 3), np.float64)
        expanded = np.empty((1 + required) * len(active), np.int64)
        for i in range(required + 1):
            a = i * len(masses)
            probes[a : a + len(masses)] = masses
            probes[a : a + len(masses), 0] -= (shift / required) * i
            expanded[i * len(active) : (i + 1) * len(active)] = active + a
    hydrogen = np.max(atoms[:, 1])
    index = base._hydrogen(probes, expanded, hydrogen)
    states = events = 0
    for a in range(0, len(atoms), 64):
        b = min(a + 64, len(atoms))
        n, x = _walk(
            atoms[a:b],
            trust[a:b],
            delta[a:b],
            required,
            element,
            index,
            probes,
            masses,
            measured,
            out[a:b],
            len(active),
            power,
            tic,
        )
        states += n
        events += x
    return states, states * len(expanded), events


@njit(cache=True, nogil=True)
def _project(channels, formula, mass, off, owners, ad, pmz, po, mz, intensity):
    result = np.zeros((len(formula), base.WIDTH))
    counters = np.zeros(3, np.int64)
    for q in range(len(owners) - 1):
        a, b = off[q], off[q + 1]
        n = b - a
        if not n:
            continue
        atoms = np.empty((n, 16), np.int32)
        delta = np.empty(n)
        trust = np.empty(n)
        branches = np.empty(n, np.int32)
        weight = 1.0 / (owners[q + 1] - owners[q])
        for k in range(owners[q], owners[q + 1]):
            lo, hi = po[k], po[k + 1]
            channel = channels[1][channels[0][ad[k]] : channels[0][ad[k] + 1]]
            z = int(channel[0, 1])
            if abs(z) != 1:
                raise ValueError("expected singly charged FIT")
            env = base._envelope(mz[lo:hi], intensity[lo:hi], pmz[k], z)
            _, measured = base._ions(
                channel,
                formula[a:b],
                mass[a:b],
                pmz[k],
                env,
                atoms,
                delta,
                trust,
                branches,
                result[a:b],
                weight,
            )
            values = np.empty((hi - lo, 3))
            for i in range(lo, hi):
                x = mz[i] + z * base.ELECTRON
                values[i - lo, 0] = x
                values[i - lo, 1] = 1.0 / (base.SIGMA_BASE + base.SIGMA_PPM * x)
                values[i - lo, 2] = np.sqrt(intensity[i])
            for j in range(len(channel)):
                sub = np.flatnonzero(branches == j)
                if not len(sub):
                    continue
                if len(sub) > 64:
                    # Group by rare elements before N/O to maximize prefix sharing.
                    key = np.zeros(len(sub), np.int64)
                    for k in range(len(sub)):
                        for e in range(2, 16):
                            key[k] = key[k] * 16 + min(15, atoms[sub[k], e])
                    sub = sub[np.argsort(key)]
                out = result[a:b][sub]
                stats = _scan(
                    values,
                    measured,
                    atoms[sub],
                    delta[sub],
                    trust[sub],
                    out,
                    int(channel[j, 5]),
                    int(channel[j, 4]),
                    channel[j, 2],
                )
                result[a:b][sub] = out
                for t in range(3):
                    counters[t] += stats[t]
    return result, counters


def project(batch, grid, owner, group):
    owner = np.asarray(owner, np.int64)
    group = np.asarray(group, np.int64)
    if (
        owner.shape != group.shape
        or owner.ndim != 1
        or (np.diff(owner) < 0).any()
        or (owner < 0).any()
        or (owner >= len(batch.owner_offsets) - 1).any()
        or (group < 0).any()
        or (group >= len(grid.mass)).any()
    ):
        raise ValueError("invalid incidence")
    off = np.r_[0, np.bincount(owner, minlength=len(batch.owner_offsets) - 1).cumsum()]
    out, count = _project(
        base.assignments(tuple(batch._vocab)),
        np.asarray(grid.formula[group], np.int32),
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
    return out, count
