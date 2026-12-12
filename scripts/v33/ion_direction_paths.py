"""Retained-side cleavage pathways and co-support from other observed ions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi.cache import random_access
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import (
    ELECTRON,
    I_C,
    I_H,
    I_N,
    I_O,
    ITEMS_V8,
    ITEMS_V10,
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    M_H,
    M_H2O,
    MATCH_ABS,
    MATCH_PPM,
)
from casmi.molstore import MolStore
from scripts.v33.ion_teacher_features import COLUMNS, Observations

PATH = (
    "count",
    "fit",
    "no_loss",
    "hydrogen",
    "parity",
    "water",
    "other",
    "carrier",
    "in_n",
    "in_o",
    "out_n",
    "out_o",
    "in_aromatic",
    "out_aromatic",
    "in_adjacent_hetero",
    "out_adjacent_hetero",
    "ring",
    "conjugated",
    "in_branch",
    "out_branch",
)
WIDTH = len(PATH)
LOCAL = WIDTH * 3
TOTAL = LOCAL + 3 * 3 * 2


def columns(depths=(0, 1, 2), linked=True):
    """Depth 0 includes no-cut losses and one-cut fragments. Keep only allowed witnesses."""
    out = [d * WIDTH + f for d in depths for f in range(WIDTH)]
    if linked:
        out.extend(LOCAL + d * 6 + k * 2 + s for d in depths for k in depths for s in (0, 1))
    return np.array(out)


@njit(cache=True, nogil=True)
def _boundaries(atoms, bonds, types, cuts, indices, lo, hi):
    """Encode the directed boundary of a fragment. The low bit says which end remains."""
    neighbors = np.zeros(len(atoms), np.int32)
    for a, b in bonds:
        neighbors[a] += atoms[b, 0] != I_C
        neighbors[b] += atoms[a, 0] != I_C
    directed = np.zeros((len(cuts), 3), np.int32)
    stats = np.zeros((len(cuts), WIDTH - 8), np.float32)
    for f, k in enumerate(cuts):
        for t in range(k):
            bond = indices[f, t]
            a, b = bonds[bond, 0], bonds[bond, 1]
            mask = lo[f] if a < 64 else hi[f]
            swap = int(((mask >> np.uint64(a % 64)) & np.uint64(1)) == 0)
            directed[f, t] = 2 * bond + swap
            if swap:
                a, b = b, a
            row = stats[f]
            row[0] += (atoms[a, 0] == I_N) / k
            row[1] += (atoms[a, 0] == I_O) / k
            row[2] += (atoms[b, 0] == I_N) / k
            row[3] += (atoms[b, 0] == I_O) / k
            row[4] += atoms[a, 4] / k
            row[5] += atoms[b, 4] / k
            row[6] += (neighbors[a] > int(atoms[b, 0] != I_C)) / k
            row[7] += (neighbors[b] > int(atoms[a, 0] != I_C)) / k
            row[8] += types[bond, 2] / k
            row[9] += types[bond, 1] / k
            row[10] += (atoms[a, 1] > 2) / k
            row[11] += (atoms[b, 1] > 2) / k
    return directed, stats


@njit(cache=True, nogil=True)
def _links(loading, weight, out):
    """Per ion and depth, normalize allocations to oriented bonds. Exclude self exactly.

    Sum over other ions through a per-bond total. Each source depth has its
    own denominator, so dropping a depth removes all its influence.
    """
    n, _, nb = loading.shape
    totals = np.zeros((3, nb), np.float64)
    for i in range(n):
        for d in range(3):
            mass = loading[i, d].sum()
            if mass > 0:
                for c in range(nb):
                    loading[i, d, c] /= mass
                    totals[d, c] += weight[i] * loading[i, d, c]
    for j in range(n):
        for d in range(3):
            for c in range(nb):
                amount = loading[j, d, c]
                if amount == 0:
                    continue
                for h in range(3):
                    for side in range(2):
                        v = c ^ side
                        other = totals[h, v] - weight[j] * loading[j, h, v]
                        out[j, LOCAL + 6 * d + 2 * h + side] += amount * max(0.0, other)
        for z in range(LOCAL, TOTAL):
            out[j, z] = np.log1p(out[j, z] * 48)


@njit(cache=True, nogil=True)
def _join(mz, weight, charge, carrier, carrier_h, molecule, out):
    """Channel-specific path statistics, grouped by cut depth, on one observation."""
    mass, fm, order, first, following, cuts, directed, stats, nb = molecule
    loading = np.zeros((len(mz), 3, 2 * nb), np.float32)
    sign = 1 if charge > 0 else -1
    for lane in range(ITEMS_V10):
        primary = lane < ITEMS_V8
        k = LANE64_CARRIER[lane]
        if k and not np.isfinite(carrier):
            continue
        h = carrier_h if k else sign
        delta = (carrier if k else sign * M_H) - charge * ELECTRON
        shift = lane // 6 - 3
        loss = LANE64_DO[lane]
        delta += shift * M_H - loss * M_H2O if primary else LANE64_NL_MASS_DELTA[lane]
        p = 0
        for u in order:
            m = mass[u] + delta
            while p < len(mz) and mz[p] + max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6) < m:
                p += 1
            if p == len(mz):
                break
            if m < mz[p] - max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6):
                continue
            if (
                m <= 1
                or fm[u, I_C] < LANE64_DC[lane]
                or fm[u, I_N] < LANE64_DN[lane]
                or fm[u, I_O] < loss
                or fm[u, I_H] + h < LANE64_DH_LOSS[lane]
            ):
                continue
            j = p
            while j < len(mz):
                tol = max(MATCH_ABS, mz[j] * MATCH_PPM * 1e-6)
                if mz[j] - tol > m:
                    break
                accuracy = max(0.0, 1 - abs(mz[j] - m) / tol)
                f = first[u]
                while f >= 0:
                    n = int(cuts[f])
                    d = max(0, n - 1)
                    offset = WIDTH * d
                    out[j, offset] += 1
                    out[j, offset + 1] = max(out[j, offset + 1], accuracy)
                    out[j, offset + 2] += primary and loss == 0
                    out[j, offset + 3] += primary and shift == 0
                    out[j, offset + 4] += primary and (n - shift) % 2 == 0
                    out[j, offset + 5] += primary and loss > 0
                    out[j, offset + 6] += not primary
                    out[j, offset + 7] += k
                    for feature in range(WIDTH - 8):
                        out[j, offset + 8 + feature] += stats[f, feature]
                    for t in range(n):
                        loading[j, d, directed[f, t]] += 1
                    f = following[f]
                j += 1
    for i in range(len(mz)):
        for d in range(3):
            for z in range(WIDTH):
                if z != 1:
                    out[i, d * WIDTH + z] = np.log1p(out[i, d * WIDTH + z])
    _links(loading, weight, out)


@njit(cache=True, nogil=True)
def _block(indices, rows, data, obs, out):
    a, b, u, f, atoms, bonds, types, cuts, cut_bonds, frag_formula, mass, formulas, lo, hi = data
    off, mz, weight, charge, carrier, carrier_h = obs
    for i in indices:
        m = rows[i]
        slb = slice(b[m], b[m + 1])
        slf = slice(f[m], f[m + 1])
        slu = slice(u[m], u[m + 1])
        directed, stats = _boundaries(
            atoms[a[m] : a[m + 1]], bonds[slb], types[slb], cuts[slf], cut_bonds[slf], lo[slf], hi[slf]
        )
        first = np.full(len(mass[slu]), -1, np.int32)
        following = np.empty(len(cuts[slf]), np.int32)
        for t, formula in enumerate(frag_formula[slf]):
            following[t], first[formula] = first[formula], t
        molecule = (
            mass[slu],
            formulas[slu],
            np.argsort(mass[slu]),
            first,
            following,
            cuts[slf],
            directed,
            stats,
            len(bonds[slb]),
        )
        for j in range(i - i % 2, i - i % 2 + 2):
            sl = slice(off[j], off[j + 1])
            _join(mz[sl], weight[sl], charge[j], carrier[j], carrier_h[j], molecule, out[sl, i % 2])


def pathways(store: MolStore, rows, sp: PackedSpectra, ids, peaks: Observations):
    if len(rows) != len(ids) or len(ids) % 2 or len(peaks.off) != len(ids) + 1:
        raise ValueError("Expected paired scans and graphs")
    if store.computed or store.has_overlay or np.any((rows < 0) | (rows >= len(store))):
        raise ValueError("Require valid stored graph rows")
    names = (*COLUMNS, "frag_lo", "frag_hi")
    for col in names:
        random_access(store._mapped[col])
    data = tuple(getattr(store, col) for col in names)
    obs = peaks.off, peaks.mz, peaks.weight, sp.charge[ids], sp.carrier_mass[ids], sp.carrier_h[ids]
    out = np.zeros((len(peaks.mz), 2, TOTAL), np.float32)
    indices = np.argsort(rows)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        jobs = [
            pool.submit(_block, indices[i : i + 512], rows, data, obs, out) for i in range(0, len(rows), 512)
        ]
        for job in jobs:
            job.result()
    return out
