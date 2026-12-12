"""Track the physical peaks retained, split and merged across two frozen m/z partitions."""

from __future__ import annotations

import argparse
from time import process_time

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    mass_allocation_grade,
    mass_grade,
    mass_grid,
    mass_spectra,
    panel_spectra,
    refit_spectra,
)
from scripts.discovery.energy_moments_issue import roles
from scripts.discovery.recurrence_exposure import contrasts
from scripts.discovery.refit_model_data import require
from scripts.discovery.refit_spectra_features import _adducts, _fine

SIZE, CAP = mass_grid.SIZE, mass_grid.CAP
STATES = ("neither", "old_only", "new_only", "both", "split", "merged", "same_scan_split", "same_scan_merged")
GROUPS = ("lost", "split", "merged")


@njit(inline="always")
def _index(lookup, columns, begin, end):
    size = 0
    for k in range(begin, end):
        if columns[k] >= SIZE:
            break
        lookup[columns[k]] = size
        size += 1
    if not 0 < size <= CAP:
        raise ValueError("invalid m/z count")
    return size


@njit(inline="always")
def _record(target, count, power, channel, key, dest, w):
    prior = target[channel, key]
    if prior == -1:
        target[channel, key] = dest
    elif prior != dest:
        target[channel, key] = -2
    count[channel, key] += 1
    power[channel, key] += w


@njit(inline="always")
def _reduce(counts, power, i, target, count, weights, c, n):
    for k in range(n):
        if target[c, k] == -2:
            counts[i, 4 + c] += count[c, k]
            power[i, 4 + c] += weights[c, k]


@njit(cache=True)
def _trace(take, start, scans, off, mz, intensity, pmz, z, p, ids, q, cols, edges):
    # Lookup tables reset only on the occupied slots. The first two
    # channels aggregate across scans. The last two reset every scan.
    first = np.full(SIZE, -1, np.int32)
    second = np.full(SIZE, -1, np.int32)
    target = np.empty((4, CAP), np.int32)
    count = np.empty((4, CAP), np.int64)
    weights = np.empty((4, CAP), np.float64)
    visited = np.empty((2, CAP), np.bool_)
    counts = np.zeros((len(take), 8), np.int64)
    power = np.zeros((len(take), 8), np.float64)
    for i in range(len(take)):
        row = start + i
        a = _index(first, ids, p[row], p[row + 1])
        b = _index(second, cols, q[row], q[row + 1])
        lo, hi = scans[take[i]], scans[take[i] + 1]
        target[:2].fill(-1)
        count[:2].fill(0)
        weights[:2].fill(0.0)
        visited.fill(False)
        for s in range(lo, hi):
            target[2:].fill(-1)
            count[2:].fill(0)
            weights[2:].fill(0.0)
            total = 0.0
            for t in range(off[s], off[s + 1]):
                total += intensity[t]
            scale = 1.0 / ((hi - lo) * total)
            for t in range(off[s], off[s + 1]):
                x = mz[t]
                w = intensity[t] * scale
                if abs(z[s]) == 1 and x > pmz[s] - 0.55:
                    w *= 0.04
                u = first[_fine(x, 500, 1200, SIZE)]
                v = second[np.searchsorted(edges, x, side="right")]
                state = 0
                if u >= 0:
                    visited[0, u] = True
                    state += 1
                if v >= 0:
                    visited[1, v] = True
                    state += 2
                counts[i, state] += 1
                power[i, state] += w
                if state == 3:
                    _record(target, count, weights, 0, u, v, w)
                    _record(target, count, weights, 1, v, u, w)
                    _record(target, count, weights, 2, u, v, w)
                    _record(target, count, weights, 3, v, u, w)
            _reduce(counts, power, i, target, count, weights, 2, a)
            _reduce(counts, power, i, target, count, weights, 3, b)
        _reduce(counts, power, i, target, count, weights, 0, a)
        _reduce(counts, power, i, target, count, weights, 1, b)
        for k in range(a):
            if not visited[0, k]:
                raise ValueError("missing original peak")
            first[ids[p[row] + k]] = -1
        for k in range(b):
            if not visited[1, k]:
                raise ValueError("missing adaptive peak")
            second[cols[q[row] + k]] = -1
    return counts, power


def validate(counts, power):
    for a in (counts, power):
        require(
            a.ndim == 2
            and a.shape[1] == len(STATES)
            and np.isfinite(a).all()
            and (a >= 0).all()
            and (a[:, 1] + a[:, 3] > 0).all()
            and (a[:, 2] + a[:, 3] > 0).all()
            and (a[:, 4:6] <= a[:, 3:4] + 1e-12).all()
            and (a[:, 6:8] <= a[:, 4:6] + 1e-12).all(),
            "wrong displacement partition",
        )
    total = power[:, :4].sum(axis=1)
    require(
        counts.shape == power.shape and (total >= 0.04 - 1e-10).all() and (total <= 1 + 1e-10).all(),
        "invalid owner power",
    )
    return power / total[:, None]


def measure(physical, old, new, edges):
    require(
        all(np.array_equal(getattr(old, k), getattr(new, k)) for k in ("owners", "owner_offsets", "scan")),
        "receiver axes changed",
    )
    counts = np.empty((len(old), len(STATES)), np.int64)
    weights = np.empty_like(counts, dtype=np.float64)
    start = 0
    t = process_time()
    for k, batch in enumerate(physical):
        keep = np.isin(batch.owners, old.owners, assume_unique=True, kind="sort")
        take = np.flatnonzero(keep)
        if len(take) == 0:
            continue
        stop = start + len(take)
        scans = np.repeat(keep, np.diff(batch.owner_offsets))
        require(
            np.array_equal(old.owners[start:stop], batch.owners[take])
            and np.array_equal(
                np.diff(old.owner_offsets[start : stop + 1]), np.diff(batch.owner_offsets)[take]
            )
            and np.array_equal(
                old.scan[old.owner_offsets[start] : old.owner_offsets[stop]], batch.scan[scans]
            ),
            "physical binding drift",
        )
        charge = _adducts(batch._vocab)[batch.adduct_id, 0]
        c, w = _trace(
            take,
            start,
            batch.owner_offsets,
            batch.peak_off,
            batch.mz,
            batch.intensity,
            batch.precursor_mz,
            charge,
            old.indptr,
            old.indices,
            new.indptr,
            new.indices,
            edges,
        )
        require(c[:, :4].sum() == np.diff(batch.peak_off)[scans].sum(), "physical count drift")
        counts[start:stop] = c
        weights[start:stop] = w
        start = stop
        if k in (0, 8):
            print(
                "profile", dict(owners=start, cpu_s=process_time() - t, process=usage.process()), flush=True
            )
    require(start == len(old), "incomplete receiver")
    return counts, validate(counts, weights)


def paired_grade(pin, owners):
    require(mass_grade.ARMS == ("structure", "mass", "anchor", "joint"), "wrong contrast order")
    rr, family = mass_allocation_grade.grade(pin, owners)
    require(rr.shape == (len(family), 4) and np.isfinite(rr).all(), "invalid factorial alignment")
    return family, 0.5 * ((rr[:, 1] - rr[:, 0]) + (rr[:, 3] - rr[:, 2]))


def exposures(w):
    lost = w[:, 1] / (w[:, 1] + w[:, 3])
    gained = w[:, 2] / (w[:, 2] + w[:, 3])
    x = np.column_stack((lost, w[:, 4:6]))
    q = np.quantile(x, 0.75, axis=0)
    return x > q, q, lost, gained


def run(pin):
    old = refit_spectra.load().for_fit(roles()["receiver"])
    new = mass_spectra.load_receiver()
    counts, w = measure(panel_spectra.TrainingSpectra(), old, new, mass_grid.load())
    flags, q, lost, gained = exposures(w)
    for i, name in enumerate(STATES):
        print(name, counts[:, i].sum(), w[:, i].mean(), int((w[:, i] > 0).sum()))
    print(
        "conditional loss and gain",
        lost.mean(),
        gained.mean(),
        "between-only split fraction",
        1 - w[:, 6].sum() / w[:, 4].sum(),
    )
    family, delta = paired_grade(pin, new.owners)
    print("mean change", delta.mean())
    result = contrasts(family, flags, delta).reshape(3, len(GROUPS), 3)
    for i, name in enumerate(GROUPS):
        print(name, q[i], int(flags[:, i].sum()), result[:, i].round(7).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grade", required=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(p.parse_args().grade)
    print(usage.process(), scope.report())
