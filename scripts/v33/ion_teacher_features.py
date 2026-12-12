"""Observed ions under two candidate graphs. Only `presence_labels` sees a second spectrum.

All graph inputs come from the existing molstore. Positions in a pair are never
features. Each graph can be scored on an arbitrary single observation.
"""

from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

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

MAX_IONS = 48
CONTEXT = ("ratio", "log_mz", "defect_sin", "defect_cos", "weight", "count", "polarity", "energy")
EVIDENCE = (
    "support",
    "matches",
    "paths",
    "accuracy",
    "opportunity",
    "precursor",
    "single",
    "double",
    "triple",
    "labile",
    "acyclic",
    "hetero",
    "ring",
    "conjugated",
    "parity",
    "plain",
    "water",
    "other_loss",
    "carrier",
    "no_shift",
)


@dataclass
class Observations:
    """A ragged query-only peak list. The offset array includes the final length."""

    off: np.ndarray
    mz: np.ndarray
    weight: np.ndarray
    context: np.ndarray

    @property
    def query(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.off) - 1), np.diff(self.off))


@njit(cache=True)
def _peaks(ids, off, mz, w, pmz, charge, ce):
    capacity = MAX_IONS * len(ids)
    offsets = np.zeros(len(ids) + 1, np.int64)
    peaks = np.empty(capacity)
    weight = np.empty(capacity, np.float32)
    context = np.empty((capacity, len(CONTEXT)), np.float32)
    at = 0
    for j, s in enumerate(ids):
        idx = np.arange(off[s], off[s + 1])
        keep = idx[(mz[idx] > 1) & (mz[idx] < pmz[s] - 1.5) & (w[idx] > 0)]
        n = len(keep)
        if n > MAX_IONS:
            # Cached Numba sort and argsort can share a quicksort symbol for
            # int64 arrays. Never reorder the m/z stream. A bounded min-heap
            # determines the weight threshold and how many ties to keep.
            top = [w[keep[i]] for i in range(MAX_IONS)]
            heapq.heapify(top)
            for i in range(MAX_IONS, n):
                value = w[keep[i]]
                if value > top[0]:
                    heapq.heapreplace(top, value)
            threshold = top[0]
            ties = 0
            for value in top:
                ties += value == threshold
            used = 0
            for p in keep:
                if w[p] > threshold or (w[p] == threshold and ties > 0):
                    keep[used] = p
                    used += 1
                    ties -= w[p] == threshold
            if used != MAX_IONS:
                raise ValueError("invalid observed-ion count")
            keep = keep[:used]
        total = w[keep].sum()
        energy = 0.0
        energies = 0
        for value in ce[s]:
            if np.isfinite(value) and value > 0:
                energy += value
                energies += 1
        for p in keep:
            m = mz[p]
            peaks[at] = m
            weight[at] = w[p] / total
            context[at, 0] = m / pmz[s]
            context[at, 1] = np.log(m / 100.0)
            context[at, 2] = np.sin(2 * np.pi * m)
            context[at, 3] = np.cos(2 * np.pi * m)
            context[at, 4] = np.log(max(weight[at], 1e-9)) / 4.0
            context[at, 5] = np.log1p(n) / 4.0
            context[at, 6] = np.sign(charge[s])
            context[at, 7] = np.log1p(energy / max(1, energies)) / 4.0
            at += 1
        offsets[j + 1] = at
    return offsets, peaks[:at], weight[:at], context[:at]


def observations(sp: PackedSpectra, ids: np.ndarray) -> Observations:
    sp.check(ids)
    return Observations(*_peaks(ids, sp.off, sp.mz, sp.w, sp.precursor_mz, sp.charge, sp.ce))


@njit(cache=True)
def presence_labels(ids, offsets, peaks, off, mz, w):
    """Alternate scans of known owners X and Y. The other packed scan supplies only co-detection."""
    target = np.empty(len(peaks), np.int64)
    for j in range(len(ids)):
        rival = ids[j ^ 1]
        lo, hi = off[rival], off[rival + 1]
        for i in range(offsets[j], offsets[j + 1]):
            p = peaks[i]
            tol = max(MATCH_ABS, p * MATCH_PPM * 1e-6)
            while lo < hi and mz[lo] < p - tol:
                lo += 1
            target[i] = j % 2
            k = lo
            while k < hi and mz[k] <= p + tol:
                if w[k] > 0:
                    target[i] = 2
                    break
                k += 1
    return target


@njit(cache=True, nogil=True)
def _paths(n_formulas, atoms, bonds, types, cuts, cut_bonds, frag_formula):
    """Compress equivalent cuts once per graph, before seeing any measured peaks."""
    # Columns: total multiplicity, 0..3 cuts, most labile path, acyclic,
    # heteroatom cut, ring cut, conjugated cut. Keep alternatives, not just a winner.
    paths = np.zeros((n_formulas, 10), np.float32)
    for f, u in enumerate(frag_formula):
        k = int(cuts[f])
        ring = multiple = hetero = conjugated = 0
        for t in range(k):
            b = cut_bonds[f, t]
            a, c = bonds[b, 0], bonds[b, 1]
            ring += types[b, 2]
            multiple += types[b, 0] != 1
            hetero += atoms[a, 0] != I_C or atoms[c, 0] != I_C
            conjugated += types[b, 1]
        paths[u, 0] += 1
        paths[u, 1 + k] += 1
        paths[u, 5] = max(paths[u, 5], 1.0 / (1 + k + ring + multiple + (k - hetero)))
        paths[u, 6] += ring == 0
        paths[u, 7] += hetero > 0
        paths[u, 8] += ring > 0
        paths[u, 9] += conjugated > 0
    return paths


@njit(cache=True, nogil=True)
def _match(mz, charge, carrier, carrier_h, mass, formulas, order, paths, out):
    """Merge sorted formulas and a single sorted observation under each v10 emission channel.

    Reuse Forward's elemental validity and offsets. The selected peaks are already
    below the precursor. There is no candidate-independent dense [formula, ion] grid.
    """
    if len(mz) == 0:
        return
    sign = 1 if charge > 0 else -1
    for lane in range(ITEMS_V10):
        k = LANE64_CARRIER[lane]
        if k and not np.isfinite(carrier):
            continue
        h = carrier_h if k else sign
        d_mass = (carrier if k else sign * M_H) - charge * ELECTRON
        shift = lane // 6 - 3
        loss = LANE64_DO[lane]
        if lane < ITEMS_V8:
            d_mass += shift * M_H - loss * M_H2O
        else:
            d_mass += LANE64_NL_MASS_DELTA[lane]
        p = 0
        for u in order:
            m = mass[u] + d_mass
            while p < len(mz) and mz[p] + max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6) < m:
                p += 1
            if p == len(mz):
                break
            if m < mz[p] - max(MATCH_ABS, mz[p] * MATCH_PPM * 1e-6):
                continue
            if (
                m <= 1
                or formulas[u, I_C] < LANE64_DC[lane]
                or formulas[u, I_N] < LANE64_DN[lane]
                or formulas[u, I_O] < loss
                or formulas[u, I_H] + h < LANE64_DH_LOSS[lane]
            ):
                continue
            j = p
            while j < len(mz):
                tol = max(MATCH_ABS, mz[j] * MATCH_PPM * 1e-6)
                if mz[j] - tol > m:
                    break
                v = out[j]
                v[0] = 1
                v[1] += 1
                v[2] += paths[u, 0]
                v[3] = max(v[3], 1 - abs(mz[j] - m) / tol)
                v[4] = np.log1p(len(mass)) / 6
                for c in range(4):
                    v[5 + c] += paths[u, 1 + c]
                    if lane < ITEMS_V8 and (c - shift) % 2 == 0:
                        v[14] += paths[u, 1 + c]
                v[9] = max(v[9], paths[u, 5])
                for c in range(4):
                    v[10 + c] += paths[u, 6 + c]
                if lane < ITEMS_V8:
                    v[15 + int(loss > 0)] += paths[u, 0]
                    v[19] += (shift == 0) * paths[u, 0]
                else:
                    v[17] += paths[u, 0]
                v[18] += k * paths[u, 0]
                j += 1
    for i in range(len(out)):
        for c in range(1, len(EVIDENCE)):
            if c < 3 or (c >= 5 and c != 9):
                out[i, c] = np.log1p(out[i, c])


COLUMNS = (
    "atom_off",
    "bond_off",
    "formula_off",
    "frag_off",
    "atom_feat",
    "bonds",
    "bond_feat",
    "frag_cuts",
    "frag_cut_bonds",
    "frag_formula",
    "formula_mass",
    "formulas",
)


@njit(cache=True, nogil=True)
def _block(indices, rows, data, obs, out):
    a, b, u, f, atoms, bonds, types, cuts, cut_bonds, frag_formula, mass, formulas = data
    off, mz, charge, carrier, carrier_h = obs
    for i in indices:
        m = rows[i]
        slb = slice(b[m], b[m + 1])
        slf = slice(f[m], f[m + 1])
        slu = slice(u[m], u[m + 1])
        paths = _paths(
            len(mass[slu]),
            atoms[a[m] : a[m + 1]],
            bonds[slb],
            types[slb],
            cuts[slf],
            cut_bonds[slf],
            frag_formula[slf],
        )
        order = np.argsort(mass[slu])
        # Shared graph computation, separate observation and condition for each scan.
        for j in range(i - i % 2, i - i % 2 + 2):
            sl = slice(off[j], off[j + 1])
            _match(
                mz[sl],
                charge[j],
                carrier[j],
                carrier_h[j],
                mass[slu],
                formulas[slu],
                order,
                paths,
                out[sl, i % 2],
            )


def graph_evidence(
    store: MolStore, rows: np.ndarray, sp: PackedSpectra, ids: np.ndarray, peaks: Observations
) -> np.ndarray:
    if len(rows) != len(ids) or len(ids) % 2 or len(peaks.off) != len(ids) + 1:
        raise ValueError("Expected two scans and two molecules per pair")
    if store.computed or store.has_overlay:
        raise ValueError("Study requires the registered stored fragment columns")
    if not ((rows >= 0) & (rows < len(store))).all():
        raise ValueError("Bad molstore index")
    for column in COLUMNS:
        random_access(store._mapped[column])
    data = tuple(getattr(store, col) for col in COLUMNS)
    obs = peaks.off, peaks.mz, sp.charge[ids], sp.carrier_mass[ids], sp.carrier_h[ids]
    out = np.zeros((len(peaks.mz), 2, len(EVIDENCE)), np.float32)
    # Read nearby rows together. Only one thread writes each (query, graph) slice.
    indices = np.argsort(rows)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        jobs = [
            pool.submit(_block, indices[i : i + 512], rows, data, obs, out) for i in range(0, len(rows), 512)
        ]
        for job in jobs:
            job.result()
    return out
