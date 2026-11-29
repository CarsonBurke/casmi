"""Stage donor-peak fragment alternatives and observed differential spectral interactions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from casmi.analog_ctx.alignment import H_MASS, FragmentIndex
from casmi.analogs import _clean
from casmi.chem import ELECTRON, parse_adduct
from casmi.fingerprint_bits import _popcount
from scripts.modifinder_align.peaks import exact_mass

PEAKS = 24
ALTERNATIVES = 8
FEATURE_NAMES = ("direct_away_from_change", "whole_shift_at_change", "local_shift_at_change",
                 "direct_stable_excess", "whole_shift_away_from_stable", "local_shift_at_mapped")
CHANNELS = len(FEATURE_NAMES)
PENALTY_H = .003
FRAGMENT_WINDOW = .015
PEAK_SIGMA = .016
PEAK_WINDOW = .045


@dataclass(frozen=True, slots=True)
class Acquisition:
    mz: np.ndarray
    weight: np.ndarray
    precursor: float
    adduct: str

    @property
    def polarity(self) -> int:
        ion = parse_adduct(self.adduct)
        return ion.charge if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1 else 0


@dataclass(frozen=True, slots=True)
class DonorPeaks:
    mz: np.ndarray
    weight: np.ndarray
    low: np.ndarray
    high: np.ndarray
    supported: int


class PeakStore:
    """Reuse the registered m/z cleaning and normalized square-root peak weight."""

    def __init__(self, store):
        self.store = store
        self.read = lru_cache(maxsize=4096)(self._read)

    def _read(self, row: int) -> Acquisition:
        source = self.store
        precursor = float(source.precursor_mz[row])
        raw = _clean(*source.peaks(row), precursor)
        ion = int(source.adduct_id[row])
        adduct = source.adducts.names[ion] if ion >= 0 else ""
        return Acquisition(raw[:, 0].astype(np.float64), np.sqrt(raw[:, 1].astype(np.float32)), precursor, adduct)


def fragments_for_peak(index: FragmentIndex, neutral_mass: float, natoms: int) -> list[tuple[float, int, int]]:
    hypotheses = {}
    for hshift in (0, -1, 1, -2, 2):
        expected = neutral_mass + hshift * H_MASS
        start = index.by_mass.searchsorted(expected - FRAGMENT_WINDOW)
        end = index.by_mass.searchsorted(expected + FRAGMENT_WINDOW, side="right")
        for f in index.order[start:end]:
            error = abs(float(index.masses[f]) - expected) + PENALTY_H * abs(hshift)
            for row in index.fragments(int(f)):
                low, high = int(index.low[row]), int(index.high[row])
                count = low.bit_count() + high.bit_count()
                if 0 < count < natoms and (low | high << 64).bit_length() <= natoms:
                    key = low, high
                    hypotheses[key] = min(error, hypotheses.get(key, error))
    return sorted((error, *key) for key, error in hypotheses.items())


def reference_peaks(ref: Acquisition, index: FragmentIndex, natoms: int) -> DonorPeaks:
    """Bind observed high-energy donor ions to the best native two-cut alternatives."""
    ion = parse_adduct(ref.adduct)
    if not ref.polarity:
        raise ValueError("fragment alternatives require a measured single-carrier reference")
    same_polarity_proton = parse_adduct("[M+H]+" if ref.polarity > 0 else "[M-H]-")
    carriers = (ion,) if ion == same_polarity_proton else (ion, same_polarity_proton)
    return DonorPeaks(*_reference_peaks(ref.mz, ref.weight, ion.charge, np.array([c.delta_mass for c in carriers]),
                                       natoms, index.masses, index.order, index.by_mass, index.offsets,
                                       index.frag_order, index.low, index.high))


@njit(cache=True, nogil=True)
def _reference_peaks(observed, intensities, charge, carriers, natoms, masses, order, by_mass, offsets, fragments,
                     low_words, high_words):
    """Scan the signed mass windows and keep eight distinct native masks per peak."""
    mz = np.zeros(PEAKS, np.float64)
    weight = np.zeros(PEAKS, np.float32)
    low = np.zeros((PEAKS, ALTERNATIVES), np.uint64)
    high = np.zeros_like(low)
    error = np.empty(ALTERNATIVES, np.float64)
    length = 0
    for p in np.argsort(-intensities, kind="mergesort"):
        mass = observed[p]
        if mass < 45.:
            continue
        size = 0
        for i, carrier_mass in enumerate(carriers):
            neutral = mass + charge * ELECTRON - carrier_mass
            for hshift in (0, -1, 1, -2, 2):
                expected = neutral + hshift * H_MASS
                first = np.searchsorted(by_mass, expected - FRAGMENT_WINDOW)
                stop = np.searchsorted(by_mass, expected + FRAGMENT_WINDOW, side="right")
                for position in range(first, stop):
                    formula = order[position]
                    distance = abs(masses[formula] - expected) + PENALTY_H * abs(hshift) + .003 * i
                    if size == ALTERNATIVES and distance > error[size - 1]:
                        continue
                    for offset in range(offsets[formula], offsets[formula + 1]):
                        fragment = fragments[offset]
                        lo, hi = low_words[fragment], high_words[fragment]
                        count = _popcount(lo) + _popcount(hi)
                        if not 0 < count < natoms:
                            continue
                        if natoms < 64 and (hi or lo >> np.uint64(natoms)):
                            continue
                        if 64 <= natoms < 128 and hi >> np.uint64(natoms - 64):
                            continue
                        duplicate = -1
                        for k in range(size):
                            if lo == low[length, k] and hi == high[length, k]:
                                duplicate = k
                                break
                        if duplicate >= 0 and distance >= error[duplicate]:
                            continue
                        end = duplicate if duplicate >= 0 else min(size, ALTERNATIVES - 1)
                        if (duplicate < 0 and size == ALTERNATIVES
                                and (distance, lo, hi) >= (error[end], low[length, end], high[length, end])):
                            continue
                        while end > 0 and ((distance, lo, hi) < (error[end - 1], low[length, end - 1], high[length, end - 1])):
                            error[end] = error[end - 1]
                            low[length, end], high[length, end] = low[length, end - 1], high[length, end - 1]
                            end -= 1
                        error[end], low[length, end], high[length, end] = distance, lo, hi
                        if duplicate < 0:
                            size = min(size + 1, ALTERNATIVES)
        if not size:
            continue
        mz[length], weight[length] = mass, intensities[p]
        length += 1
        if length == PEAKS:
            break
    return mz, weight, low, high, length


def soft_observed(query: Acquisition, mz: np.ndarray) -> np.ndarray:
    """Continuous nearest weighted response, zero outside the registered mass window."""
    if not len(query.mz):
        return np.zeros_like(mz, dtype=np.float32)
    right = np.searchsorted(query.mz, mz)
    left = np.maximum(right - 1, 0)
    right = np.minimum(right, len(query.mz) - 1)
    err_l = np.abs(mz - query.mz[left])
    err_r = np.abs(mz - query.mz[right])
    al = np.where(err_l <= PEAK_WINDOW, query.weight[left] * np.exp(-.5 * (err_l / PEAK_SIGMA) ** 2), 0.)
    ar = np.where(err_r <= PEAK_WINDOW, query.weight[right] * np.exp(-.5 * (err_r / PEAK_SIGMA) ** 2), 0.)
    return np.maximum(al, ar).astype(np.float32)


def interaction(query: Acquisition, ref: Acquisition, peaks: DonorPeaks, geometry: np.ndarray,
                formulas: list[str], donor_formula: str, *, measured_shift: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Join observed peaks and structural change in each of six channels."""
    if geometry.shape != (len(formulas), PEAKS, 5):
        raise ValueError("geometry must preserve candidate and reference peak coordinates")
    if measured_shift:
        full_delta = np.full(len(formulas), query.precursor - ref.precursor)
    else:
        full_delta = np.asarray([exact_mass(formula) - exact_mass(donor_formula) for formula in formulas])
    change, stable, local_delta, mapped, support = geometry.transpose(2, 0, 1)
    near_direct = soft_observed(query, peaks.mz)
    near_full = soft_observed(query, peaks.mz[None, :] + full_delta[:, None])
    near_full[np.abs(full_delta) <= .2] = 0.
    near_local = soft_observed(query, peaks.mz[None] + local_delta)
    if query.adduct != ref.adduct:
        qa, ra = parse_adduct(query.adduct), parse_adduct(ref.adduct)
        carrier = qa.delta_mass - ra.delta_mass
        near_direct = np.maximum(near_direct, .75 * soft_observed(query, peaks.mz + carrier))
        if not measured_shift:
            shifted = soft_observed(query, peaks.mz[None, :] + full_delta[:, None] + carrier)
            shifted[np.abs(full_delta) <= .2] = 0.
            near_full = np.maximum(near_full, .75 * shifted)
        near_local = np.maximum(near_local, .75 * soft_observed(query, peaks.mz[None] + local_delta + carrier))
    local = np.where(np.abs(local_delta) > .2, near_local - near_direct, 0.)
    values = np.stack((-near_direct * change, near_full * change, local * change,
                       near_direct * stable, -near_full * stable, local * mapped), axis=-1)
    deck = values * peaks.weight[None, :, None] * support[:, :, None]
    valid = np.isfinite(full_delta) & (support > 0.).any(axis=1)
    deck[~valid] = 0.
    return deck.astype(np.float16), valid
