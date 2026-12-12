"""Measured, chemically constrained calibration references from FIT spectra.

The emitting polarity and atom counts identify an ion or an atom-conserving
loss. Only presence is counted. Multiple scans, repeated weak peaks and
multiple members of a chemical family cannot promote a unique transformation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi import chem
from casmi.inverse import observed_search_lattice as lattice

SUPPORT = 4
SIGMA_DA = 0.00020
SIGMA_PPM = 1.6e-6
ACCEPT = 4.5
EXCLUDE = 1.5
RF = 4
FOLDS = 4
# kind = (product-negative, product-positive, loss-negative, loss-positive)


@dataclass(frozen=True, slots=True)
class Block:
    formula: np.ndarray
    owner: np.ndarray
    key: np.ndarray
    hits: int


@njit(cache=True)
def _assign(masses, active, parent, best, counts):
    """Closest physically allowed composition per observed monoisotopic peak."""
    c, h = parent[0], parent[1]
    index = lattice._hydrogen(masses, active, h)
    records = np.empty((len(active) * (1 + h // 12), 5), np.float64)
    heavy = np.zeros(16, np.int32)
    stack = np.empty(16, np.int32)
    total = 2 * c - h
    m = 0
    for j in range(2, 16):
        if parent[j]:
            total += parent[j] * lattice.VALENCE[j]
            stack[m] = j
            m += 1
    valence = 0
    while True:
        mass = 0.0
        for a in range(m):
            j = stack[a]
            mass += heavy[j] * lattice.MASSES[j]
        size = lattice._events(index, masses, c, mass, valence, records, 0)
        for b in range(size):
            i = int(records[b, 0])
            error = abs(records[b, 4])
            if error <= ACCEPT and error < best[i] and records[b, 3] >= -3 and total - records[b, 3] >= -2:
                best[i] = error
                counts[i, 0] = int(records[b, 1])
                counts[i, 1] = int(records[b, 2])
                for j in range(2, 16):
                    counts[i, j] = heavy[j]
        a = 0
        while a < m:
            j = stack[a]
            if heavy[j] < parent[j]:
                heavy[j] += 1
                valence += lattice.VALENCE[j]
                break
            valence -= heavy[j] * lattice.VALENCE[j]
            heavy[j] = 0
            a += 1
        if a == m:
            break


@njit(cache=True, nogil=True)
def _collect(owners, po, pmz, ad, ions, mz, truth):
    source = np.empty(2 * len(mz), np.int32)
    counts = np.empty((2 * len(mz), 16), np.uint8)
    size = 0
    for owner in range(len(owners) - 1):
        for scan in range(owners[owner], owners[owner + 1]):
            charge = ions[ad[scan], 0]
            parent = truth[owner] + ions[ad[scan], 1:]
            if np.min(parent) < 0:
                continue
            if np.max(parent) > 255 or abs(charge) != 1:
                raise ValueError("unsupported calibration parent")
            lo, hi = po[scan], po[scan + 1]
            peaks = mz[lo:hi]
            active = np.flatnonzero((peaks > 0) & (peaks < pmz[scan] - EXCLUDE))
            if not len(active):
                continue
            mass = np.empty((len(peaks), 2), np.float64)
            best = np.full(len(peaks), np.inf)
            product = np.empty((len(peaks), 16), np.int32)
            for p in active:
                mass[p, 0] = peaks[p] + charge * lattice.ELECTRON
                mass[p, 1] = 1.0 / (SIGMA_DA + SIGMA_PPM * peaks[p])
            _assign(mass, active, parent, best, product)
            for p in active:
                if np.isfinite(best[p]):
                    source[size] = owner * RF + (1 if charge > 0 else 0)
                    source[size + 1] = source[size] + 2
                    for j in range(16):
                        counts[size, j] = product[p, j]
                        counts[size + 1, j] = parent[j] - product[p, j]
                    size += 2
    return counts[:size], source[:size]


def values(atoms):
    if atoms.ndim != 2 or atoms.shape[1] != 16 or atoms.dtype != np.uint8:
        raise ValueError("invalid atom representation")
    return np.ascontiguousarray(atoms).view("V16").ravel()


def collect(batch, truth):
    if (
        truth.shape != (len(batch.owners), 16)
        or truth.dtype.kind not in "iu"
        or truth.min() < 0
        or truth.max() > 255
    ):
        raise ValueError("unsupported FIT composition")
    ions = []
    for name in batch._vocab:
        ion = chem.parse_adduct(name)
        if ion is None or ion.n_mol != 1 or abs(ion.charge) != 1:
            raise ValueError("needs declared monomer acquisition")
        ions.append([ion.charge, *chem.formula_vector(dict(ion.delta))])
    atom, source = _collect(
        batch.owner_offsets,
        batch.peak_off,
        batch.precursor_mz,
        batch.adduct_id,
        np.array(ions, np.int32),
        batch.mz,
        truth.astype(np.int32),
    )
    ids, inv = np.unique(values(atom), return_inverse=True)
    if not len(ids):
        return Block(np.empty((0, 16), np.uint8), np.empty(0, np.int32), np.empty(0, np.int32), 0)
    distinct = np.unique(source.astype(np.int64) * len(ids) + inv.ravel())
    field, code = np.divmod(distinct, len(ids))
    return Block(
        ids.view(np.uint8).reshape(-1, 16),
        (field // RF).astype(np.int32),
        (code * RF + field % RF).astype(np.int32),
        len(atom) // 2,
    )


def _depth(event, donor, forbidden, size):
    """Count distinct donors of each event in full and excluded-fold views."""
    width = int(donor.max()) + 1
    pair = event.astype(np.int64) * width + donor
    order = np.argsort(pair, kind="stable")
    ordered = pair[order]
    first = np.flatnonzero(np.r_[True, np.diff(ordered) != 0])
    # A donor remains admissible when any contributing occurrence is admissible.
    excluded = np.bitwise_and.reduceat(forbidden[order], first)
    key = ordered[first] // width
    result = np.empty((size, FOLDS + 1), np.int32)
    result[:, 0] = np.bincount(key, minlength=size)
    for i in range(1, FOLDS + 1):
        vetoed = excluded & (1 << i) != 0
        result[:, i] = result[:, 0] - np.bincount(key[vetoed], minlength=size)
    return result


def support(event, owner, identity, family, fold, size):
    """For each held fold deny the entire family and any same-formula donor."""
    if (
        not len(event)
        or owner.shape != event.shape
        or not (identity.shape == family.shape == fold.shape)
        or owner.min() < 0
        or owner.max() >= len(fold)
        or event.min() < 0
        or event.max() >= size
        or fold.min() < 1
        or fold.max() > FOLDS
    ):
        raise ValueError("misaligned donor axes")
    _, formula = np.unique(identity, return_inverse=True)
    _, group = np.unique(family, return_inverse=True)
    encoded = np.left_shift(np.uint8(1), fold.astype(np.uint8))
    mask = np.zeros(formula.max() + 1, np.uint8)
    other = np.zeros(group.max() + 1, np.uint8)
    np.bitwise_or.at(mask, formula, encoded)
    np.bitwise_or.at(other, group, encoded)
    if np.any(other[group] != encoded):
        raise ValueError("family crossed a held fold")
    # Every same-formula occurrence shares the same exclusion signature.
    excluded = mask[formula[owner]]
    a = _depth(event, formula[owner], excluded, size)
    b = _depth(event, group[owner], excluded, size)
    return np.minimum(a, b)


def combine(blocks, identity, family, fold):
    """Combine deduplicated owner events into a sparse repeated-formula index."""
    keys, inverse = np.unique(np.concatenate([values(b.formula) for _, b in blocks]), return_inverse=True)
    mapping = inverse.ravel().astype(np.int32)
    ids, source = [], []
    j = 0
    for start, b in blocks:
        ids.append(mapping[j + b.key // RF] * RF + b.key % RF)
        source.append(b.owner + start)
        j += len(b.formula)
    if j != len(mapping):
        raise ValueError("wrong compact index")
    event = np.concatenate(ids)
    owner = np.concatenate(source)
    count = support(event, owner, identity, family, fold, len(keys) * RF)
    retain = np.flatnonzero(count[:, 0] >= SUPPORT)
    atoms = keys.view(np.uint8).reshape(-1, 16)[retain // RF]
    kind = (retain % RF).astype(np.uint8)
    mass = atoms.astype(np.float64) @ lattice.MASSES
    order = np.lexsort((mass, kind))
    return dict(formula=atoms[order], kind=kind[order], mass=mass[order], support=count[retain[order]])
