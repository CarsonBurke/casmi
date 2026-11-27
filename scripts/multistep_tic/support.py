"""Physical peak support for one drawing and one signed acquisition."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from casmi.chem import (
    ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, adduct_carrier, formula_vector, parse_formula,
)
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM, M_H, M_H2O
from casmi.forward.isotopes import NUCLIDES
from scripts.frontier_autopsy.physics import TIGHT_ABS, TIGHT_PPM, _read_spectrum
from scripts.multistep_tic.formula import LOSS_FORMULAS, neutral_products, subformula_support
from scripts.multistep_tic.topology import ARMS, native_two_cut, topology

WINDOWS = ((MATCH_PPM, MATCH_ABS), (TIGHT_PPM, TIGHT_ABS))
PARITY = {"h2o", "h2_loss", "h2_gain"}
STRUCTURAL = (*ARMS, *(f"loss_{name}" for name in LOSS_FORMULAS))
PROPOSED = ("three_cut", "ring_cleavage", "rda_6ring", "glycosidic_cleavage", "ester_cleavage",
            "small_loss_union", "residue_union")
SMALL_LOSSES = ("co", "co2", "nh3", "ch2o", "c2h4")
RESIDUES = ("hexose_residue", "deoxyhexose_residue", "pentose_residue", "acetyl_residue")
CARRIER_NAMES = {
    "[M+Na]+": "Na", "[M+K]+": "K", "[M+NH4]+": "NH4", "[M+Cl]-": "Cl",
    "[M+CH2O2-H]-": "formate", "[M+HCOO]-": "formate",
}

@lru_cache(maxsize=4096)
def counts(formula: str) -> np.ndarray:
    return formula_vector(parse_formula(formula))


@dataclass(frozen=True)
class Ion:
    charge: int
    carrier_mass: float | None
    carrier_h: int
    name: str
    composition: tuple[int, ...] | None

    @property
    def native_mass(self) -> float:
        return float("nan") if self.carrier_mass is None else self.carrier_mass

    @classmethod
    def from_lane(cls, lane, scan: int) -> Ion:
        packed = lane.packed
        name = lane.raw.adducts.names[int(packed.adduct_id[scan])] if packed.adduct_id[scan] >= 0 else ""
        charge = int(packed.charge[scan])
        mass = float(packed.carrier_mass[scan])
        delta = None
        if name and np.isfinite(mass):
            delta = tuple(map(int, formula_vector(adduct_carrier(name)[1] or {})))
            if not np.isclose(np.dot(delta, ELEMENT_MASSES), mass, atol=1.e-7, rtol=0.):
                raise ValueError("native carrier contents do not match its exact mass")
        return cls(charge, mass if np.isfinite(mass) else None, int(packed.carrier_h[scan]), name, delta)


@dataclass(frozen=True)
class Scan:
    index: int
    mz: np.ndarray
    intensity: np.ndarray
    keep: np.ndarray
    precursor: float
    ion: Ion
    lower: np.ndarray
    upper: np.ndarray
    near_precursor_tic: float
    above_precursor_tic: float

    @classmethod
    def from_lane(cls, lane, scan: int) -> Scan | None:
        product = _read_spectrum(lane.raw, lane.packed, scan)
        if product is None:
            return None
        mz, intensity, keep = product
        precursor = float(lane.packed.precursor_mz[scan])
        raw_mz, raw_i = lane.raw.peaks(scan)
        good = np.isfinite(raw_mz) & np.isfinite(raw_i) & (raw_mz > 1.) & (raw_i > 0.)
        total = raw_i[good].astype(np.float64).sum()
        precursor_tol = max(MATCH_PPM * 1.e-6 * precursor, MATCH_ABS)
        near = raw_i[good & (np.abs(raw_mz - precursor) <= precursor_tol)].astype(np.float64).sum()
        above = raw_i[good & (raw_mz > precursor + precursor_tol)].astype(np.float64).sum()
        tolerances = np.maximum(np.array([p for p, _ in WINDOWS])[:, None] * 1.e-6 * mz,
                                np.array([a for _, a in WINDOWS])[:, None])
        cap = precursor + precursor_tol
        return cls(scan, mz, intensity, keep, precursor, Ion.from_lane(lane, scan), mz - tolerances,
                   np.minimum(mz + tolerances, cap), near / total, above / total)

    def match(self, sorted_mz: np.ndarray) -> np.ndarray:
        return np.searchsorted(sorted_mz, self.lower) < np.searchsorted(sorted_mz, self.upper, side="right")


def ion_masses(formulas: np.ndarray, masses: np.ndarray, ion: Ion, *, h_span: int = 3,
               water_max: int = 2, retention: bool = False) -> np.ndarray:
    """Replicate the native item grammar or make one declared restriction."""
    offset = ion.carrier_mass if retention else ion.charge * M_H
    if offset is None or not len(formulas):
        return np.empty(0)
    carrier_h = ion.carrier_h if retention else ion.charge
    h = np.arange(-h_span, h_span + 1)
    water = np.arange(water_max + 1)
    valid = ((formulas[:, I_H, None, None] + h[:, None] + carrier_h - 2 * water >= 0)
             & (formulas[:, I_O, None, None] >= water))
    ions = masses[:, None, None] + h[:, None] * M_H - water * M_H2O + offset - ion.charge * ELECTRON
    return np.sort(ions[valid & (ions > 1.0)])


@dataclass(frozen=True)
class Products:
    parent: np.ndarray
    native: tuple[np.ndarray, np.ndarray]
    two_cut: tuple[np.ndarray, np.ndarray]
    operators: dict[str, tuple[np.ndarray, np.ndarray]]
    origin: str

    @classmethod
    def build(cls, record, formula: str, registered=None, *, complete_three_cut: bool = True) -> Products:
        two = native_two_cut(record)
        parent = counts(formula)
        bounds = parent.copy()
        bounds[I_H] += 3
        routes = topology(record, overflow=registered, include_fallback=complete_three_cut)
        losses = {f"loss_{name}": f for name, f in neutral_products(two).items()}
        values = {}
        for name, f in (routes | losses).items():
            # Scope new loss proposals to the parent composition. Native routes
            # retain their archived grammar even if a corpus formula differs.
            if name.startswith("loss_"):
                f = f[(f <= bounds).all(axis=1)]
            values[name] = f, f @ ELEMENT_MASSES
        origin = "native" if record.status == 0 else (
            "stored_exact" if registered is not None else "enumerated_exact" if complete_three_cut else "unrestored"
        )
        return cls(parent, (record.formulas, record.formula_mass), (two, two @ ELEMENT_MASSES), values, origin)

    def conditions(self, ion: Ion) -> dict[str, np.ndarray]:
        result = {}
        for name, (f, m) in ({"native": self.native, "two_cut": self.two_cut} | self.operators).items():
            operator = name.removeprefix("loss_")
            loss = name.startswith("loss_")
            config = {"h_span": 0 if loss and operator in PARITY else 3, "water_max": 0 if loss else 2}
            lost = ion_masses(f, m, ion, **config)
            kept = ion_masses(f, m, ion, retention=True, **config)
            if name == "native":
                result["carrier_lost"] = lost
                result["carrier_retained"] = kept
            result[name] = np.sort(np.concatenate((lost, kept))) if len(kept) else lost
        return result


def _union(values: dict[str, np.ndarray], names) -> np.ndarray:
    return np.logical_or.reduce([values[name] for name in names])


def _isotope_shifts(parent: np.ndarray, ion: Ion) -> list[float]:
    composition = parent.astype(int) + (0 if ion.composition is None else np.array(ion.composition))
    elements = ("C", "N", "O", "S", "Cl", "Br", "Si", "Se", "K")
    shifts = [
        heavy[0] - NUCLIDES[e][0][0]
        for e in elements if composition[ELEMENT_INDEX[e]] > 0
        for heavy in NUCLIDES[e][1:]
    ]
    if composition[ELEMENT_INDEX["C"]] >= 2:
        shifts.append(2 * (NUCLIDES["C"][1][0] - NUCLIDES["C"][0][0]))
    return shifts


def isotope_companions(scan: Scan, native: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Witness a weaker isotope-spaced peak adjacent to a supported mono anchor."""
    output = np.zeros_like(native)
    # Scans are small. An intensity constraint and two exact mass windows are
    # applied to the same pairs of observed peaks without searching the graph.
    anchors = np.flatnonzero(native[0])
    if not len(anchors):
        return output
    weaker = scan.intensity[:, None] < scan.intensity[anchors]
    good = scan.mz[anchors]
    for delta in _isotope_shifts(parent, scan.ion):
        mass = good + delta
        close = ((scan.lower[:, :, None] <= mass) & (scan.upper[:, :, None] >= mass))
        output |= np.any(close & weaker & native[:, None, anchors], axis=2)
    return output


def measure(scan: Scan, recipes: dict[str, np.ndarray], parent: np.ndarray, *, diagnose: bool) -> dict[str, np.ndarray]:
    result = {name: scan.match(masses) for name, masses in recipes.items()}
    result["small_loss_union"] = _union(result, (f"loss_{x}" for x in SMALL_LOSSES))
    result["residue_union"] = _union(result, (f"loss_{x}" for x in RESIDUES))
    result["structural_union"] = _union(result, PROPOSED)
    if diagnose:
        baseline = result["native"]
        result["isotope_native"] = isotope_companions(scan, baseline, parent)
        result["isotope_extended"] = isotope_companions(scan, baseline | result["structural_union"], parent)
        bare = scan.ion.carrier_mass
        result["bare_carrier"] = scan.match(np.array([] if bare is None else [bare - scan.ion.charge * ELECTRON]))
        result["formula_box"] = np.stack([
            subformula_support(parent, scan.mz, scan.precursor, scan.ion.charge, scan.ion.native_mass,
                               scan.ion.carrier_h, ppm, abs_da, carrier_delta=scan.ion.composition)
            for ppm, abs_da in WINDOWS
        ])
    return result
