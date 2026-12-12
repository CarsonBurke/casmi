"""Sparse exact matching on the precursor subformula count box.

The residue index enumerates only heavy combinations. A mass window solves the
integer hydrogen interval for each compatible residue, including isotope-only
matches. Nodes are unique (neutral composition, carrier) paths. The likelihood
may sum distinct paths reaching the same ion. Neither the observed peaks nor
this sparse view define the full support of the count distribution.

Isotope masses and relative weights follow the native M, M+1 and M+2
centroid convention. Full carrier-specific centroids are used independently.
Weights are natural-order probabilities conditional on the three represented
orders, without instrument-specific precursor isolation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod

import numpy as np
from numba import njit

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, adduct_carrier, parse_adduct
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.forward.isotopes import ISOTOPES, NUCLIDES

H = ELEMENT_INDEX["H"]
H_MASS = float(ELEMENT_MASSES[H])
N_ELEM = len(ELEMENTS)
_SEARCH_SLACK = 1e-7


def _order_limits():
    shifts = {1: [], 2: []}
    for ((mass, _), *species) in NUCLIDES.values():
        for isotope, _ in species:
            shift = isotope - mass
            shifts[round(shift)].append(shift)
    low = (0., min(shifts[1]), min(min(shifts[2]), 2 * min(shifts[1])))
    high = (0., max(shifts[1]), max(max(shifts[2]), 2 * max(shifts[1])))
    return np.array(low), np.array(high)


ORDER_LOW, ORDER_HIGH = _order_limits()


def _adduct(name):
    a = parse_adduct(name)
    if a is None or not a.charge or a.n_mol < 1:
        raise ValueError(f"invalid charged adduct {name!r}")
    return a


@lru_cache(maxsize=4096)
def ion_carriers(adduct: str, *, include_partial_carriers: bool = True) -> tuple[np.ndarray, int]:
    """Signed offsets in default, intact retained, bare, then partial order.

    The default carrier has one proton or deprotonation per charge. The
    bare state preserves the observed sign without any elemental addition.
    Retained
    states remove any explicit precursor water-loss term because that loss is
    already a neutral subformula. Optional partial states independently
    retain each of the positive additions, with subtractive deltas fixed.
    The returned carrier table is read-only and has a stable order.
    """
    a = _adduct(adduct)
    full = np.zeros(N_ELEM, np.int64)
    _, retained = adduct_carrier(adduct)
    if retained is None:
        # adduct_carrier omits plain +/-H. A doubly charged [+H] ion can retain
        # one H even though its default carrier is two protons.
        full[H] = 1 if a.charge > 0 else -1
    else:
        for e, n in retained.items():
            if e not in ELEMENT_INDEX:
                raise ValueError(f"carrier element {e} is outside the native formula vocabulary")
            full[ELEMENT_INDEX[e]] = n
    default = np.zeros_like(full)
    default[H] = a.charge
    rows = dict.fromkeys((tuple(default), tuple(full), (0,) * N_ELEM))
    if include_partial_carriers:
        added = np.flatnonzero(full > 0)
        for held in product(*(range(int(full[e]) + 1) for e in added)):
            part = full.copy()
            part[added] = held
            rows.setdefault(tuple(part))
    values = np.array(list(rows), dtype=np.int64)
    if np.abs(values).max() > np.iinfo(np.int16).max:
        raise ValueError("carrier counts exceed the supported signed composition dtype")
    values = values.astype(np.int16)
    values.flags.writeable = False
    return values, a.charge


def neutral_precursor_counts(formula, adduct: str) -> np.ndarray:
    """Neutral precursor reservoir, including the multiplicity of a multimer."""
    counts = np.asarray(formula)
    if counts.shape != (N_ELEM,) or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any():
        raise ValueError("expected one nonnegative integral precursor composition")
    n = _adduct(adduct).n_mol
    if int(counts.max()) * n > np.iinfo(np.int16).max:
        raise ValueError("neutral precursor composition exceeds the supported count dtype")
    return (counts.astype(np.int64) * n).astype(np.int16)


def ion_count_bounds(
    formula, adduct: str, *, include_partial_carriers: bool = True,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Return carrier offsets, charge, and inclusive lower/upper neutral counts.

    A carrier is invalid if any lower bound exceeds the upper bound. Joint
    normalization can condition each carrier's count distribution on these
    bounds before matching.
    """
    carriers, q = ion_carriers(adduct, include_partial_carriers=include_partial_carriers)
    upper = np.broadcast_to(neutral_precursor_counts(formula, adduct), carriers.shape)
    return carriers, q, np.maximum(-carriers, 0), upper


@dataclass(frozen=True)
class LatticeEdges:
    """Unique matching nodes and COO edges to the original peak ordinals."""

    counts: np.ndarray  # (nodes, elements), int16
    carrier: np.ndarray  # (nodes,), int32
    node: np.ndarray  # (edges,), int32
    peak: np.ndarray  # (edges,), int32
    mz: np.ndarray  # (edges,), float64
    log_isotope: np.ndarray  # (edges,), float32
    order: np.ndarray  # (edges,), uint8


@dataclass(frozen=True)
class _HeavyIndex:
    mass: np.ndarray
    buckets: np.ndarray
    residue: np.ndarray
    radix: np.ndarray
    elements: np.ndarray

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.mass, self.buckets, self.residue, self.radix, self.elements))


@njit(cache=True, nogil=True)
def _heavy_table(counts, heavy, combinations):
    """Count-sort heavy masses into circular residue buckets, as in omni.lattice."""
    mass = np.empty(combinations, np.float64)
    residue = np.empty(combinations, np.float64)
    slot = np.empty(combinations, np.int64)
    digits = np.zeros(len(heavy), np.int64)
    offsets = np.zeros(combinations + 1, np.int64)
    for index in range(combinations):
        value = 0.
        for j in range(len(heavy)):
            value += digits[j] * ELEMENT_MASSES[heavy[j]]
        mass[index] = value
        phase = value / H_MASS
        phase -= np.floor(phase)
        residue[index] = phase
        bucket = min(int(phase * combinations), combinations - 1)
        slot[index] = bucket
        offsets[bucket + 1] += 1
        for j in range(len(heavy) - 1, -1, -1):
            digits[j] += 1
            if digits[j] <= counts[heavy[j]]:
                break
            digits[j] = 0
    for j in range(combinations):
        offsets[j + 1] += offsets[j]
    write = offsets[:-1].copy()
    order = np.empty(combinations, np.int64)
    for j in range(combinations):
        p = slot[j]
        order[write[p]] = j
        write[p] += 1
    return mass[order], offsets, residue[order], order


@njit(cache=True, inline="always")
def _weights_shifts(r1, s1, r1sq, s1r1, r2, s2, order):
    """Native isotope order weight and centroid above the monoisotope."""
    pairs = .5 * (r1 * r1 - r1sq)
    if abs(pairs) <= 1e-12 * (r1 * r1 + r1sq):
        pairs = 0.
    w2 = r2 + pairs
    total = 1. + r1 + w2
    if order == 0:
        return 1. / total, 0.
    if order == 1:
        return (r1 / total, s1 / r1) if r1 > 0. else (0., 0.)
    return (w2 / total, (s2 + s1 * r1 - s1r1) / w2) if w2 > 0. else (0., 0.)


@njit(cache=True, inline="always")
def _expand(a, size):
    if len(a) >= size:
        return a
    grown = np.empty(max(size, len(a) * 2), a.dtype)
    grown[:len(a)] = a
    return grown


@njit(cache=True, nogil=True)
def _match(upper, carriers, charge, peaks, cap, ppm, absolute, mass, offsets, residues, radix, heavy):
    capacity = max(1, len(peaks) * 3)
    path = np.empty(capacity, np.int64)
    peak = np.empty(capacity, np.int32)
    mz = np.empty(capacity, np.float64)
    log_isotope = np.empty(capacity, np.float32)
    isotope_order = np.empty(capacity, np.uint8)
    found = 0
    nb = len(mass)
    nh = int(upper[H]) + 1
    qabs = abs(charge)
    stats = np.empty(ISOTOPES.shape[1], np.float64)
    for c in range(len(carriers)):
        delta = carriers[c]
        carrier_mass = 0.
        carrier_stats = np.zeros(ISOTOPES.shape[1], np.float64)
        valid = True
        for e in range(N_ELEM):
            if upper[e] + delta[e] < 0:
                valid = False
                break
            carrier_mass += delta[e] * ELEMENT_MASSES[e]
            if e != H and upper[e] == 0:
                for k in range(len(carrier_stats)):
                    carrier_stats[k] += delta[e] * ISOTOPES[e, k]
        if not valid:
            continue
        signed = carrier_mass - charge * ELECTRON
        min_h = max(0, -int(delta[H]))
        for p in range(len(peaks)):
            x = peaks[p]
            width = max(ppm * x * 1e-6, absolute)
            for o in range(3):
                lo = (x - width) * qabs - signed - ORDER_HIGH[o] - _SEARCH_SLACK
                hi = (x + width) * qabs - signed - ORDER_LOW[o] + _SEARCH_SLACK
                if hi < 0.:
                    continue
                middle = .5 * (lo + hi) / H_MASS
                middle -= np.floor(middle)
                radius = .5 * (hi - lo) / H_MASS
                for wrap in range(-1, 2):
                    if radius >= .5:
                        if wrap != 0:
                            continue
                        left, right = 0., 1.
                    else:
                        left, right = middle - radius + wrap, middle + radius + wrap
                    if right < 0. or left >= 1.:
                        continue
                    b0 = int(left * nb) if left > 0. else 0
                    b1 = min(int(right * nb), nb - 1)
                    for j in range(offsets[b0], offsets[b1 + 1]):
                        if residues[j] < left or residues[j] > right:
                            continue
                        low_h = max(min_h, int(np.ceil((lo - mass[j]) / H_MASS)))
                        high_h = min(nh - 1, int(np.floor((hi - mass[j]) / H_MASS)))
                        if low_h > high_h:
                            continue
                        rest = radix[j]
                        stats[:] = carrier_stats
                        valid = True
                        for k in range(len(heavy) - 1, -1, -1):
                            e = heavy[k]
                            n = rest % (int(upper[e]) + 1)
                            rest //= int(upper[e]) + 1
                            count = n + delta[e]
                            if count < 0:
                                valid = False
                                break
                            for s in range(len(stats)):
                                stats[s] += count * ISOTOPES[e, s]
                        if not valid:
                            continue
                        for h in range(low_h, high_h + 1):
                            mono = (mass[j] + h * H_MASS + signed) / qabs
                            if not (1. < mono <= cap):
                                continue
                            n_h = h + int(delta[H])
                            w, shift = _weights_shifts(
                                stats[0] + n_h * ISOTOPES[H, 0], stats[1] + n_h * ISOTOPES[H, 1],
                                stats[2] + n_h * ISOTOPES[H, 2], stats[3] + n_h * ISOTOPES[H, 3],
                                stats[4] + n_h * ISOTOPES[H, 4], stats[5] + n_h * ISOTOPES[H, 5], o,
                            )
                            value = mono + shift / qabs
                            if w <= 0. or not (x - width <= value <= x + width):
                                continue
                            path = _expand(path, found + 1)
                            peak = _expand(peak, found + 1)
                            mz = _expand(mz, found + 1)
                            log_isotope = _expand(log_isotope, found + 1)
                            isotope_order = _expand(isotope_order, found + 1)
                            path[found] = (c * nb + radix[j]) * nh + h
                            peak[found] = p
                            mz[found] = value
                            log_isotope[found] = np.log(w)
                            isotope_order[found] = o
                            found += 1
    return path[:found], peak[:found], mz[:found], log_isotope[:found], isotope_order[:found]


class LatticeGeometry:
    """Per-worker mass matcher with a bounded, formula-local heavy-index cache.

    Cache admission does not affect matches. A formula whose index exceeds the
    cache budget is indexed transiently without truncating its support.
    """

    def __init__(self, tol_ppm=MATCH_PPM, tol_abs=MATCH_ABS, *, include_partial_carriers=True,
                 cache_bytes=32 << 20):
        if not np.isfinite((tol_ppm, tol_abs)).all() or min(tol_ppm, tol_abs, cache_bytes) < 0:
            raise ValueError("expected finite nonnegative matching tolerances and a nonnegative cache budget")
        self.tol_ppm = float(tol_ppm)
        self.tol_abs = float(tol_abs)
        self.include_partial_carriers = include_partial_carriers
        self.cache_bytes = cache_bytes
        self._cache: OrderedDict[tuple[int, ...], _HeavyIndex] = OrderedDict()
        self._used = 0

    def _index(self, upper):
        # The same heavy index works across charges, carriers, scans and H counts.
        key = tuple(int(n) if e != H else 0 for e, n in enumerate(upper))
        old = self._cache.get(key)
        if old is not None:
            self._cache.move_to_end(key)
            return old
        heavy = np.flatnonzero(key)
        combinations = prod(int(upper[e]) + 1 for e in heavy)
        if combinations > np.iinfo(np.int64).max:
            raise OverflowError("heavy lattice index exceeds signed 64-bit addressing")
        table = _HeavyIndex(*_heavy_table(upper, heavy, combinations), heavy)
        if table.nbytes <= self.cache_bytes:
            while self._used + table.nbytes > self.cache_bytes:
                _, expired = self._cache.popitem(last=False)
                self._used -= expired.nbytes
            self._cache[key] = table
            self._used += table.nbytes
        return table

    def match(self, formula, adduct: str, peaks, precursor_mz: float | None = None) -> LatticeEdges:
        """Find every supported carrier/order in the native peak windows.

        When supplied, the precursor bound applies to monoisotope m/z, so
        an in-range precursor isotope may lie above the bound. Peaks retain
        their original scan-local ordinals and need not be sorted.
        """
        carriers, q = ion_carriers(adduct, include_partial_carriers=self.include_partial_carriers)
        upper = neutral_precursor_counts(formula, adduct)
        peaks = np.asarray(peaks, dtype=np.float64)
        if peaks.ndim != 1 or not np.isfinite(peaks).all() or (peaks <= 0).any():
            raise ValueError("expected a finite positive m/z vector")
        cap = float("inf")
        if precursor_mz is not None:
            if not np.isfinite(precursor_mz) or precursor_mz <= 0:
                raise ValueError("expected a finite positive precursor m/z")
            cap = precursor_mz + max(self.tol_ppm * precursor_mz * 1e-6, self.tol_abs)
        if not len(peaks):
            empty = np.empty(0, np.int32)
            return LatticeEdges(np.empty((0, N_ELEM), np.int16), empty, empty, empty, np.empty(0),
                                np.empty(0, np.float32), np.empty(0, np.uint8))
        n_h = int(upper[H]) + 1
        paths = len(carriers) * prod(int(n) + 1 for n in upper)
        if paths > np.iinfo(np.int64).max:
            raise OverflowError("ion lattice index exceeds signed 64-bit addressing")
        table = self._index(upper)
        path, peak, mz, log_iso, order = _match(
            upper, carriers, q, peaks, cap, self.tol_ppm, self.tol_abs, table.mass,
            table.buckets, table.residue, table.radix, table.elements,
        )
        unique, nodes = np.unique(path, return_inverse=True)
        count = np.zeros((len(unique), N_ELEM), np.int16)
        count[:, H] = unique % n_h
        mixed, carrier = unique // n_h, unique // (n_h * len(table.mass))
        for e in table.elements[::-1]:
            digit = int(upper[e]) + 1
            count[:, e] = mixed % digit
            mixed //= digit
        if len(nodes) > np.iinfo(np.int32).max or len(peaks) > np.iinfo(np.int32).max:
            raise OverflowError("matching outputs exceed signed 32-bit addressing")
        return LatticeEdges(count, carrier.astype(np.int32), nodes.astype(np.int32), peak, mz, log_iso, order)
