"""Composition-only loss trials and exact formula-box feasibility."""

from __future__ import annotations

from functools import lru_cache
from math import prod

import numpy as np

from casmi.chem import ELECTRON, ELEMENT_MASSES, ELEMENTS, formula_vector, parse_formula
from casmi.forward.data import I_H, M_H
from casmi.inverse.annotate import RDBE_WEIGHT
from casmi.omni.lattice import _column, _heavy, _tables

LOSS_FORMULAS = {
    "h2o": "H2O",
    "co": "CO",
    "co2": "CO2",
    "nh3": "NH3",
    "ch2o": "CH2O",
    "c2h4": "C2H4",
    "h2_loss": "H2",
    "h2_gain": "H2",
    "hexose_residue": "C6H10O5",
    "deoxyhexose_residue": "C6H10O4",
    "pentose_residue": "C5H8O4",
    "acetyl_residue": "C2H2O",
}
LOSS_COUNTS = {
    name: formula_vector(parse_formula(formula)) * (-1 if name == "h2_gain" else 1)
    for name, formula in LOSS_FORMULAS.items()
}


def neutral_products(formulas: np.ndarray) -> dict[str, np.ndarray]:
    """Apply each exact composition change independently to native fragment rows.

    The inputs are unique neutral fragment compositions, so subtraction of a
    fixed vector preserves distinctness. Residue and small-loss rows require
    available atoms and a nonempty product. They are mass hypotheses and do
    not establish a local motif, valid reaction path, or ion yield.
    """
    rows = np.asarray(formulas, dtype=np.int16)
    if rows.ndim != 2 or rows.shape[1] != len(ELEMENTS):
        raise ValueError("expected native fragment element counts")
    products = {}
    for name, delta in LOSS_COUNTS.items():
        valid = np.all(rows >= delta, axis=1) & np.any(rows != delta, axis=1)
        products[name] = rows[valid] - delta
    return products


def _index(parent: tuple[int, ...]):
    counts = np.asarray(parent, dtype=np.int64)
    heavy, _, combinations = _heavy(counts)
    digits, offsets, residues, order, heavy_mass, before_h, after_h, _, _, _ = _tables(
        counts, heavy, combinations, ELEMENT_MASSES, M_H
    )
    return heavy, digits, (offsets, residues, order, heavy_mass, before_h, after_h)


_cached_index = lru_cache(maxsize=32)(_index)


def _matching_masses(
    index, n_h: int, peaks: np.ndarray, charge: int, delta_mass: float, delta: np.ndarray,
    cap: float, ppm: float, abs_da: float, rdbe_min: float | None,
) -> np.ndarray:
    heavy, digits, tables = index
    masses, ids, n = _column(
        n_h, *tables, peaks, charge, delta_mass, int(delta[I_H]), cap, M_H, M_H,
        ppm, abs_da, np.empty(32, dtype=np.float64), np.empty(32, dtype=np.int64),
    )
    masses, ids = masses[:n], ids[:n]
    minimum = np.maximum(0, -delta)
    # _heavy omits zero-count elements. Check carrier requirements in those
    # columns even when none of the indexed heavy elements needs removal.
    if minimum.sum() != minimum[heavy].sum() + minimum[I_H]:
        return np.empty(0, dtype=np.float64)
    if len(ids) and (rdbe_min is not None or np.any(minimum[heavy])):
        present = digits[ids // n_h]
        valid = np.all(present >= minimum[heavy], axis=1)
        if rdbe_min is not None:
            rdbe = 1 + present @ RDBE_WEIGHT[heavy] + (ids % n_h) * RDBE_WEIGHT[I_H]
            valid &= rdbe >= rdbe_min
        masses = masses[valid]
    return (masses + delta_mass) - charge * ELECTRON


def subformula_support(
    parent_counts: np.ndarray, peak_mz: np.ndarray, precursor: float, charge: int,
    carrier_mass: float, carrier_h: int, ppm: float, abs_da: float, *,
    rdbe_min: float | None = None, carrier_delta: np.ndarray | None = None,
) -> np.ndarray:
    """Test each peak against the exact monoisotopic parent formula box.

    Uses the native proton/observed-carrier columns, including the precursor
    cap and nonnegative ion H. Supplying the signed carrier composition also
    prevents removal of any missing non-H element. The default unrestricted
    atom box is a generous upper bound on chemically reachable mono ions.
    """
    parent = np.asarray(parent_counts, dtype=np.int64)
    peaks = np.asarray(peak_mz, dtype=np.float64)
    if parent.shape != (len(ELEMENTS),) or np.any(parent < 0) or peaks.ndim != 1:
        raise ValueError("expected one parent formula and a vector of peaks")
    if charge not in (-1, 1):
        raise ValueError("native formula-box projection requires charge +1 or -1")
    if not (np.isfinite(ppm) and np.isfinite(abs_da) and ppm >= 0 and abs_da >= 0):
        raise ValueError("invalid mass tolerance")
    result = np.zeros(len(peaks), dtype=np.bool_)
    eligible = np.isfinite(peaks) & (peaks > 1.0)
    if not np.any(eligible) or not np.isfinite(precursor):
        return result
    select = peaks[eligible]
    tolerance = np.maximum(ppm * 1e-6 * select, abs_da)
    if tolerance.max() >= 0.5 * M_H:
        raise ValueError("formula residue index requires a window narrower than one hydrogen")
    cap = precursor + max(ppm * 1e-6 * precursor, abs_da)
    min_mz = select - tolerance
    max_mz = np.minimum(select + tolerance, cap)
    proton = np.zeros(len(ELEMENTS), dtype=np.int64)
    proton[I_H] = charge
    columns = [(charge * M_H, proton)]
    if np.isfinite(carrier_mass):
        if carrier_delta is None:
            delta = np.zeros_like(proton)
            delta[I_H] = carrier_h
        else:
            delta = np.asarray(carrier_delta, dtype=np.int64)
            if delta.shape != proton.shape or delta[I_H] != carrier_h:
                raise ValueError("carrier delta does not agree with the native H count")
        columns.append((carrier_mass, delta))
    n_h = int(parent[I_H]) + 1
    elements = np.delete(parent, I_H).tolist()
    # Leave exceptional high-cardinality formulas out of the cross-scan cache.
    combinations = prod(n + 1 for n in elements)
    key = tuple(parent.tolist())
    index = (_cached_index if combinations <= 8192 else _index)(key)
    hit = np.zeros(len(select), dtype=bool)
    for offset, delta in columns:
        masses = _matching_masses(index, n_h, select, charge, offset, delta, cap, ppm, abs_da, rdbe_min)
        hit |= np.searchsorted(masses, min_mz) < np.searchsorted(masses, max_mz, side="right")
    result[eligible] = hit
    return result
