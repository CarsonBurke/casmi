"""Continuous two-cut mass evidence on native retained product peaks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM, N_CARRIER, N_LOSS, item_table
from scripts.multistep_tic.support import Ion, Scan

ANCHOR_PPM = 15.
_MISSING = -128


@lru_cache(maxsize=4096)
def neutral_formula_mass(formula: str | None) -> float | None:
    """Neutral formula hypothesis from the observed candidate menu."""
    if not formula:
        return None
    try:
        return float(formula_mass(parse_formula(formula)))
    except (KeyError, ValueError):
        return None


def precursor_residual(scan: Scan, neutral_mass: float | None) -> float | None:
    """Signed precursor ppm for a plausible formula/adduct hypothesis.

    The precursor is a same-formula reference, with no independently
    observed lock-mass standard. A missing or incompatible ion supplies
    no correction.
    """
    if neutral_mass is None or not np.isfinite(neutral_mass) or neutral_mass <= 0.:
        return None
    adduct = parse_adduct(scan.ion.name)
    if adduct is None or adduct.n_mol != 1 or adduct.charge != scan.ion.charge or abs(adduct.charge) != 1:
        return None
    theoretical = adduct.ion_mz(neutral_mass)
    if theoretical <= 1. or not np.isfinite(scan.precursor):
        return None
    residual = (scan.precursor / theoretical - 1.) * 1.e6
    return float(residual) if abs(residual) <= ANCHOR_PPM else None


@njit(cache=True)
def _minimum_depth(n: int, depth: np.ndarray, ids: np.ndarray) -> np.ndarray:
    minimum = np.full(n, 3, np.int8)
    for i, row in enumerate(ids):
        if depth[i] < minimum[row]:
            minimum[row] = depth[i]
    return minimum


@dataclass(frozen=True)
class IonLattice:
    mz: np.ndarray
    depth: np.ndarray | None = None
    h_shift: np.ndarray | None = None
    water_loss: np.ndarray | None = None
    carrier: np.ndarray | None = None


@dataclass(frozen=True)
class TwoCut:
    mass: np.ndarray
    hydrogen: np.ndarray
    oxygen: np.ndarray
    depth: np.ndarray

    @classmethod
    def _from_columns(cls, formulas: np.ndarray, mass: np.ndarray, cut_depth: np.ndarray,
                      formula_rows: np.ndarray) -> TwoCut:
        minimum = _minimum_depth(len(mass), cut_depth, formula_rows)
        select = minimum <= 2
        return cls(mass[select], formulas[select, I_H], formulas[select, I_O], minimum[select])

    @classmethod
    def from_record(cls, record) -> TwoCut:
        return cls._from_columns(record.formulas, record.formula_mass, record.frag_cuts, record.frag_formula)

    @classmethod
    def from_store(cls, pack, row: int) -> TwoCut:
        """Read two-cut geometry through the pack's full/compact compatible accessors."""
        formula, mass = pack.formula_table(row)
        _, _, cut_depth, _, formula_rows = pack.fragments(row)
        return cls._from_columns(formula, mass, cut_depth, formula_rows)

    def ions(self, ion: Ion, *, metadata: bool = False) -> IonLattice:
        """Reuse the native monoisotopic product grammar and acquisition carrier."""
        if abs(ion.charge) != 1:
            raise ValueError("two-cut product geometry needs singly charged ions")
        mass, valid = item_table(self.mass, self.hydrogen, self.oxygen, ion.charge,
                                 ion.native_mass, ion.carrier_h, N_LOSS - 1)
        if not metadata:
            return IonLattice(np.unique(mass[valid]))
        rows, cols = np.nonzero(valid)
        mz = mass[rows, cols]
        h_shift = cols // (N_LOSS * N_CARRIER) - 3
        water_loss = (cols // N_CARRIER) % N_LOSS
        carrier = cols % N_CARRIER
        depth = self.depth[rows]
        # Equal-mass alternatives choose the shallowest and least rearranged
        # native route. This is an annotation of a compatible ion only.
        order = np.lexsort((carrier, water_loss, np.abs(h_shift), depth, mz))
        mz = mz[order]
        first = np.r_[True, np.diff(mz) != 0.] if len(mz) else np.empty(0, bool)
        order = order[first]
        return IonLattice(mz[first], depth[order], h_shift[order].astype(np.int8),
                          water_loss[order].astype(np.int8), carrier[order].astype(np.int8))


@njit(cache=True)
def _nearest(products: np.ndarray, mz: np.ndarray, precursor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate a nearest exact-mass item only inside the native width and cap."""
    n = len(mz)
    ppm = np.full(n, np.nan)
    da = np.full(n, np.nan)
    item = np.full(n, -1, np.int64)
    cap = precursor + max(precursor * MATCH_PPM * 1.e-6, MATCH_ABS)
    keep = np.searchsorted(products, cap, side="right")
    if keep == 0:
        return ppm, da, item
    for i in range(n):
        m = mz[i]
        if not np.isfinite(m) or m <= 1.:
            continue
        width = max(m * MATCH_PPM * 1.e-6, MATCH_ABS)
        pivot = np.searchsorted(products[:keep], m)
        lower = max(pivot - 1, 0)
        upper = min(pivot, keep - 1)
        lo_error = m - products[lower]
        hi_error = m - products[upper]
        winner = lower if abs(lo_error) <= abs(hi_error) else upper
        residual = m - products[winner]
        if abs(residual) <= width:
            item[i] = winner
            ppm[i] = residual / products[winner] * 1.e6
            da[i] = residual
    return ppm, da, item


def _translate(values: np.ndarray | None, items: np.ndarray) -> np.ndarray | None:
    if values is None:
        return None
    selected = items >= 0
    answer = np.full(len(items), _MISSING, np.int8)
    answer[selected] = values[items[selected]]
    return answer


@dataclass(frozen=True)
class PeakGeometry:
    raw_ppm: np.ndarray
    corrected_ppm: np.ndarray
    raw_da: np.ndarray
    corrected_da: np.ndarray
    precursor_ppm: float | None
    raw_depth: np.ndarray | None = None
    corrected_depth: np.ndarray | None = None
    raw_h_shift: np.ndarray | None = None
    corrected_h_shift: np.ndarray | None = None

    @property
    def raw_match(self) -> np.ndarray:
        return np.isfinite(self.raw_ppm)

    @property
    def corrected_match(self) -> np.ndarray:
        return np.isfinite(self.corrected_ppm)


@dataclass(frozen=True)
class PeakAxis:
    """Physical scan and group-level hypothesis correction, reusable across candidates."""

    mz: np.ndarray
    precursor: float
    precursor_ppm: float | None
    calibrated_mz: np.ndarray
    calibrated_precursor: float

    @classmethod
    def from_scan(cls, scan: Scan, neutral_mass: float | None = None) -> PeakAxis:
        mz = scan.mz[scan.keep]
        residual = precursor_residual(scan, neutral_mass)
        if residual is None or residual == 0.:
            return cls(mz, scan.precursor, residual, mz, scan.precursor)
        scale = 1. / (1. + residual * 1.e-6)
        return cls(mz, scan.precursor, residual, mz * scale, scan.precursor * scale)

    def measure(self, lattice: IonLattice) -> PeakGeometry:
        ppm, da, item = _nearest(lattice.mz, self.mz, self.precursor)
        if self.calibrated_mz is self.mz:
            corrected_ppm, corrected_da, corrected_item = ppm, da, item
        else:
            corrected_ppm, corrected_da, corrected_item = _nearest(
                lattice.mz, self.calibrated_mz, self.calibrated_precursor,
            )
        return PeakGeometry(ppm, corrected_ppm, da, corrected_da, self.precursor_ppm,
                            _translate(lattice.depth, item), _translate(lattice.depth, corrected_item),
                            _translate(lattice.h_shift, item), _translate(lattice.h_shift, corrected_item))


def measure(scan: Scan, lattice: IonLattice, *, neutral_mass: float | None = None) -> PeakGeometry:
    return PeakAxis.from_scan(scan, neutral_mass).measure(lattice)
