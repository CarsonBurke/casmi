"""Exclusive peak-shift matches and candidate-independent evidence over donor atoms."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

from casmi.analog_ctx.alignment import FragmentIndex, exclusive_pairs
from casmi.analogs import TOL_DA, _clean
from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.spectra import SpectrumStore
from casmi.studies.netseed import modified_cosine, weights

CARRIERS = frozenset(("[M+H]+", "[M-H]-"))
PEAK_TOLERANCE = .015
WORD = 1 << 64


@lru_cache(maxsize=32768)
def exact_mass(formula: str | None) -> float:
    if not formula:
        return float("nan")
    try:
        return formula_mass(parse_formula(formula))
    except (ValueError, KeyError):
        return float("nan")


def mass_tolerance(precursor: float) -> float:
    return max(.012, 20.e-6 * precursor)


@dataclass(frozen=True, slots=True)
class PeakVotes:
    """Two normalized groups of fragment alternatives in native donor coordinates."""

    fragments: tuple[tuple[int, ...], ...]
    shifted: np.ndarray
    weight: np.ndarray
    natoms: int
    matched: tuple[int, int]

    @property
    def counts(self) -> tuple[int, int]:
        nshift = int(self.shifted.sum())
        return nshift, len(self.shifted) - nshift

    def score(self, alternatives: tuple[int, ...]) -> float:
        """Balanced excess evidence relative to a site-size-matched chance model."""
        signed = np.where(self.shifted, 1., -1.)
        weights_ = signed * self.weight
        scores = []
        for site in alternatives:
            size = site.bit_count()
            if not 0 < site.bit_length() <= self.natoms:
                raise ValueError("edited region lies outside the donor atom coordinates")
            evidence = []
            for frags in self.fragments:
                actual = sum(bool(fragment & site) for fragment in frags)
                chance = sum(touch_chance(self.natoms, size, fragment.bit_count()) for fragment in frags)
                evidence.append((actual - chance) / len(frags))
            scores.append(float(weights_ @ evidence))
        return float(np.mean(scores))


@lru_cache(maxsize=8192)
def touch_chance(natoms: int, site_atoms: int, fragment_atoms: int) -> float:
    """Probability of at least one intersection under uniform host atom placement."""
    if fragment_atoms + site_atoms > natoms:
        return 1.
    no_touch = 1.
    for j in range(site_atoms):
        no_touch *= (natoms - fragment_atoms - j) / (natoms - j)
    return 1. - no_touch


def native_masks(index: FragmentIndex, mass: float, natoms: int) -> tuple[int, ...]:
    masks: set[int] = set()
    for formula in index.formulas_near(mass):
        for fragment in index.fragments(formula):
            bits = int(index.low[fragment]) % WORD | ((int(index.high[fragment]) % WORD) << 64)
            if 0 < bits.bit_count() < natoms and bits.bit_length() <= natoms:
                masks.add(bits)
    return tuple(sorted(masks))


def peak_votes(query: np.ndarray, reference: np.ndarray, delta: float, carrier: str,
               index: FragmentIndex, natoms: int) -> PeakVotes:
    q, d, shifted = exclusive_pairs(query[:, 0], reference[:, 0], delta, PEAK_TOLERANCE)
    ion = parse_adduct(carrier)
    fragments, direction, intensity = [], [], []
    for qi, di, is_shift in zip(q, d, shifted, strict=True):
        masks = native_masks(index, ion.neutral_mass(float(reference[di, 0])), natoms)
        if masks:
            fragments.append(masks)
            direction.append(is_shift)
            intensity.append(np.sqrt(float(query[qi, 1]) * float(reference[di, 1]) / len(masks)))
    matched_shifted = int(shifted.sum())
    matched = matched_shifted, len(shifted) - matched_shifted
    shifted = np.asarray(direction, dtype=bool)
    strength = np.asarray(intensity, dtype=np.float64)
    for channel in (shifted, ~shifted):
        norm = strength[channel].sum()
        if norm:
            strength[channel] /= 2. * norm
    return PeakVotes(tuple(fragments), shifted, strength, natoms, matched)


def clean_index(store: SpectrumStore) -> Callable:
    """Share cleaning and square-root normalization across repeated physical scans."""
    @lru_cache(maxsize=8192)
    def get(row: int):
        peaks = _clean(*store.peaks(row), float(store.precursor_mz[row]))
        return peaks, weights(peaks[:, 1])

    return get


def compare_spectra(query: SpectrumStore, reference: SpectrumStore, qr: int, dr: int,
                    lookup_query: Callable, lookup_ref: Callable) -> tuple[float, float, float, float, str, np.ndarray, np.ndarray]:
    qm = float(query.precursor_mz[qr])
    rm = float(reference.precursor_mz[dr])
    q, qw = lookup_query(qr)
    r, rw = lookup_ref(dr)
    cosine, _ = modified_cosine(q[:, 0], qw, r[:, 0], rw, qm - rm, TOL_DA)
    carrier = ""
    if query.adduct_id[qr] >= 0 and reference.adduct_id[dr] >= 0:
        qa = query.adducts.names[query.adduct_id[qr]]
        ra = reference.adducts.names[reference.adduct_id[dr]]
        if qa == ra and qa in CARRIERS:
            carrier = qa
    return cosine, qm - rm, qm, rm, carrier, q, r
