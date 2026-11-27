"""Mass feasibility of resolved M+1 and M+2 isotopologues."""

from __future__ import annotations

from itertools import combinations_with_replacement
from math import prod

import numpy as np

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.forward.data import I_H, M_H
from casmi.forward.isotopes import NUCLIDES
from casmi.omni.lattice import SLACK, _column
from scripts.multistep_tic.formula import _cached_index, _index


def _substitutions():
    """Store the elemental requirements for one or two heavy atoms."""
    order_one, order_two = [], []
    for element, isotopes in NUCLIDES.items():
        e = ELEMENT_INDEX[element]
        mono = isotopes[0][0]
        for mass, _ in isotopes[1:]:
            shift = mass - mono
            (order_one if round(shift) == 1 else order_two).append((shift, e, -1))
    order_two.extend(
        (a + b, first, second)
        for (a, first, _), (b, second, _) in combinations_with_replacement(order_one, 2)
    )
    for entries in (order_one, order_two):
        masses, first, second = zip(*entries, strict=True)
        yield np.asarray(masses), np.asarray(first), np.asarray(second)


SUBSTITUTIONS = tuple(_substitutions())


def _available(composition, first, second):
    """Check that the ion contains the atoms to make each substitution."""
    return (
        (composition[..., first] >= 1 + (first == second))
        & ((second == -1) | (composition[..., np.maximum(second, 0)] >= 1))
    )


def _column_isotopes(
    parent: np.ndarray, index, peaks: np.ndarray, tolerance: np.ndarray, charge: int,
    delta_mass: float, delta: np.ndarray, cap: float,
) -> np.ndarray:
    heavy, digits, tables = index
    n_h = int(parent[I_H]) + 1
    upper_counts = parent + delta
    hit = np.zeros(len(peaks), dtype=bool)
    if np.any(upper_counts < 0):
        return hit
    for shifts, first, second in SUBSTITUTIONS:
        possible = _available(upper_counts, first, second)
        if not possible.any():
            continue
        shifts, first, second = shifts[possible], first[possible], second[possible]
        lo, hi = shifts.min(), shifts.max()
        # A lookup widened by the extreme shift offsets gives an exact
        # candidate superset. The real windows and atom counts decide below.
        half_width = tolerance.max() + .5 * (hi - lo) + SLACK
        if half_width >= .5 * M_H:
            raise ValueError("isotope residue index requires a sub-hydrogen lookup window")
        neutral, ids, n = _column(
            n_h, *tables, peaks - .5 * (lo + hi), charge, delta_mass, int(delta[I_H]),
            cap - lo + SLACK, M_H, M_H, 0., half_width,
            np.empty(32, dtype=np.float64), np.empty(32, dtype=np.int64),
        )
        if not n:
            continue
        counts = np.broadcast_to(delta, (n, len(ELEMENTS))).copy()
        counts[:, heavy] += digits[ids[:n] // n_h]
        counts[:, I_H] += ids[:n] % n_h
        allowed = _available(counts, first, second) & np.all(counts >= 0, axis=1)[:, None]
        mono = neutral[:n] + delta_mass - charge * ELECTRON
        masses = np.sort((mono[:, None] + shifts)[allowed])
        left = np.searchsorted(masses, peaks - tolerance)
        right = np.searchsorted(masses, np.minimum(peaks + tolerance, cap), side="right")
        hit |= left < right
    return hit


def isotope_box_support(
    parent_counts: np.ndarray, peak_mz: np.ndarray, precursor: float, charge: int,
    carrier_mass: float, carrier_h: int, ppm: float, abs_da: float, *,
    carrier_delta: np.ndarray | None = None,
) -> np.ndarray:
    """Find isotope-compatible peaks in the parent box after signed ionization.

    Include single natural M+1 or M+2 substitutions and two M+1 substitutions
    on distinct atoms. No centroid, intensity, transmission, or observed mono
    companion is required. This is a mass-feasibility bound for the native
    isotope vocabulary, independent of monoisotopic support.
    """
    parent = np.asarray(parent_counts, dtype=np.int64)
    peaks = np.asarray(peak_mz, dtype=np.float64)
    if parent.shape != (len(ELEMENTS),) or np.any(parent < 0) or peaks.ndim != 1:
        raise ValueError("expected one parent formula and a vector of peaks")
    if charge not in (-1, 1):
        raise ValueError("isotope formula-box projection requires charge +1 or -1")
    if not (np.isfinite(ppm) and np.isfinite(abs_da) and ppm >= 0. and abs_da >= 0.):
        raise ValueError("invalid mass tolerance")
    proton = np.zeros(len(ELEMENTS), dtype=np.int64)
    proton[I_H] = charge
    columns = [(charge * M_H, proton)]
    if np.isfinite(carrier_mass):
        if carrier_delta is None:
            raise ValueError("isotope projection requires the signed carrier composition")
        carrier = np.asarray(carrier_delta, dtype=np.int64)
        if carrier.shape != proton.shape or carrier[I_H] != carrier_h or not np.isclose(
            carrier @ ELEMENT_MASSES, carrier_mass, atol=1e-7, rtol=0.
        ):
            raise ValueError("carrier composition does not agree with the native mass and H count")
        columns.append((carrier_mass, carrier))
    result = np.zeros(len(peaks), dtype=bool)
    eligible = np.isfinite(peaks) & (peaks > 1.)
    if not eligible.any() or not np.isfinite(precursor):
        return result
    select = peaks[eligible]
    tolerance = np.maximum(ppm * 1e-6 * select, abs_da)
    cap = precursor + max(ppm * 1e-6 * precursor, abs_da)
    combinations = prod(int(count) + 1 for e, count in enumerate(parent) if e != I_H)
    index = (_cached_index if combinations <= 8192 else _index)(tuple(parent.tolist()))
    hit = np.zeros(len(select), dtype=bool)
    for offset, composition in columns:
        hit |= _column_isotopes(parent, index, select, tolerance, charge, offset, composition, cap)
    result[eligible] = hit
    return result
