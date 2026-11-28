"""Blind precursor formula features from native isotope and fragment geometry."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX, ELEMENTS, formula_vector, parse_adduct
from casmi.forward.isotopes import ISOTOPES
from casmi.specworld.lattice_geometry import LatticeGeometry

H = ELEMENT_INDEX["H"]
FEATURE_NAMES = (
    "abs_ppm", "mean_abs_ppm", "adduct_scan_support", "fragment_tic", "fragment_tic_best",
    "fragment_mono_tic", "fragment_peak_share", "isotope1_abs_log_error", "isotope2_abs_log_error",
    "isotope1_observations", "isotope2_observations", "log_fragment_box",
)
COMMON_IONS = {1: ("[M+H]+", "[M+Na]+", "[M+NH4]+"), -1: ("[M-H]-", "[M+Cl]-", "[M+CHO2]-")}


@dataclass(frozen=True)
class Scan:
    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float
    adduct: str | None
    polarity: int = 0
    high_res: bool = False


@lru_cache(maxsize=256)
def ions(reported: str | None, polarity: int):
    ion = parse_adduct(reported) if reported else None
    if ion is not None and ion.charge and ion.n_mol > 0 and (not polarity or np.sign(ion.charge) == polarity):
        return ((reported, ion, formula_vector(dict(ion.delta)).astype(np.int64)),)
    names = COMMON_IONS.get(polarity, ())
    parsed = [(name, parse_adduct(name)) for name in names]
    return tuple((name, spec, formula_vector(dict(spec.delta)).astype(np.int64)) for name, spec in parsed if spec)


def isotope_ratios(mz, signal, precursor, charge):
    """Read visible M+1/M+2 ratios in charge-scaled windows with sidebands."""
    observed = np.full(2, np.nan)
    if not len(mz):
        return observed
    radius = max(30e-6 * precursor, .003)
    left, right = mz.searchsorted([precursor - radius, precursor + radius])
    if left == right:
        return observed
    anchor = left + np.argmax(signal[left:right])
    mono = signal[anchor]
    if mono < .02 * signal.max():
        return observed
    offsets = mz[anchor] + np.array([[.9938, 1.0094], [1.9906, 2.0158]]) / abs(charge)
    side = .030 / abs(charge)
    for i, (a, b) in enumerate(offsets):
        windows = np.array([[a, b], [a-side, b-side], [a+side, b+side]])
        bands = mz.searchsorted(windows)
        real, lo, hi = (signal[x:y].sum() for x, y in bands)
        ratio = (real - max(lo, hi)) / mono
        if .005 <= ratio <= 4.:
            observed[i] = ratio
    return observed


def isotope_residual(counts, observed):
    sums = counts @ ISOTOPES
    one = sums[:, 0]
    two = np.maximum(sums[:, 4] + .5 * (one**2 - sums[:, 2]), 0.)
    return np.abs(np.log(.025 + observed) - np.log(.025 + np.column_stack((one, two))))


def _envelopes(counts, multiplicity):
    """Keep shared exact search boxes near the sum of their constituent costs."""
    patterns = np.packbits(counts > 0, axis=1)
    _, labels = np.unique(patterns, axis=0, return_inverse=True)
    heavy = np.arange(len(ELEMENTS)) != H
    work = np.prod(multiplicity * counts[:, heavy].astype(np.float64) + 1, axis=1)
    pending = [np.flatnonzero(labels == group) for group in range(int(labels.max()) + 1)]
    while pending:
        subset = pending.pop()
        values = counts[subset]
        cap = values.max(axis=0)
        if len(subset) == 1 or prod(multiplicity * int(n) + 1 for n in cap[heavy]) <= 1.5 * work[subset].sum():
            yield subset, cap
            continue
        variability = np.ptp(values, axis=0) / (cap + 1)
        variability[H] = 0
        split = subset[np.argsort(values[:, np.argmax(variability)], kind="stable")]
        middle = len(split) // 2
        pending.extend((split[:middle], split[middle:]))


@njit(cache=True, nogil=True)
def _supported(counts, paths, peak, order, intensity):
    result = np.zeros((len(counts), 3), np.float64)
    for k, cap in enumerate(counts):
        match = np.zeros(len(intensity), np.uint8)
        for edge, path in enumerate(paths):
            p = peak[edge]
            kind = 2 if order[edge] == 0 else 1
            if match[p] >= kind:
                continue
            valid = True
            for i in range(len(cap)):
                if path[i] > cap[i]:
                    valid = False
                    break
            if valid:
                match[p] = kind
        for p in range(len(match)):
            if match[p]:
                result[k, 0] += intensity[p]
                result[k, 1] += intensity[p] * (match[p] == 2)
                result[k, 2] += 1.
    return result


def fragment_support(geometry, counts, adduct, multiplicity, peaks, intensity, precursor):
    """Return linear TIC and peak fractions with exact v6 membership per hypothesis."""
    if not len(peaks):
        return np.full((len(counts), 3), np.nan)
    if not len(counts):
        return np.empty((0, 3))
    result = np.zeros((len(counts), 3))
    for subset, cap in _envelopes(counts, multiplicity):
        edges = geometry.match(cap, adduct, peaks, precursor_mz=precursor)
        if len(edges.peak):
            result[subset] = _supported(counts[subset] * multiplicity, edges.counts[edges.node], edges.peak,
                                        edges.order, intensity)
    result /= (intensity.sum(), intensity.sum(), len(peaks))
    return result


class QueryScorer:
    """Use the measured precursor window and physical fragment evidence per query."""

    def __init__(self, masses, formulas, *, ppm=20.):
        self.masses = np.asarray(masses)
        self.formulas = np.asarray(formulas)
        if (self.masses.ndim != 1 or self.formulas.shape != (len(self.masses), len(ELEMENTS))
                or self.formulas.dtype.kind not in "iu" or not np.isfinite(ppm) or ppm <= 0):
            raise ValueError("expected a native composition index and positive ppm window")
        self.ppm = ppm
        self.geometry = LatticeGeometry()

    def _interval(self, mass):
        if not np.isfinite(mass) or mass <= 0:
            return np.empty(0, dtype=np.int64)
        x = self.ppm * 1e-6
        lo = self.masses.searchsorted(mass * (1 - x))
        hi = self.masses.searchsorted(mass * (1 + x))
        return np.arange(lo, hi, dtype=np.int64)

    def score(self, scans, *, neutral_mass=None):
        override = self._interval(neutral_mass) if neutral_mass is not None else None
        cases = []
        for index, scan in enumerate(scans):
            if not np.isfinite(scan.precursor_mz) or scan.precursor_mz <= 0:
                continue
            for name, ion, delta in ions(scan.adduct, scan.polarity):
                center = ion.neutral_mass(scan.precursor_mz) if override is None else neutral_mass
                ids = self._interval(center) if override is None else override
                if len(ids):
                    cases.append((index, scan, name, ion, delta, center, ids))
        if not cases:
            return np.empty(0, np.int64), np.empty((0, len(FEATURE_NAMES)), np.float32)
        groups = np.unique(np.concatenate([block[-1] for block in cases]))
        result = np.full((len(groups), len(FEATURE_NAMES)), np.nan)
        result[:, 0] = np.inf
        result[:, 4] = -np.inf
        accumulated = np.zeros((len(groups), 6))
        observations = np.zeros_like(accumulated, dtype=np.int32)
        scan_support = np.zeros(len(groups), np.int32)
        last_scan = np.full(len(groups), -1, np.int32)
        isotope_scans = np.zeros((len(groups), 2), np.int32)
        last_isotope = np.full((len(groups), 2), -1, np.int32)
        processed = -1
        for index, scan, name, ion, delta, center, ids in cases:
            at = np.searchsorted(groups, ids)
            comp = self.formulas[ids].astype(np.int64)
            ion_counts = comp * ion.n_mol + delta
            valid = (ion_counts >= 0).all(axis=1)
            if not valid.any():
                continue
            at, comp, ion_counts, ids = at[valid], comp[valid], ion_counts[valid], ids[valid]
            if index != processed:
                allowed = np.isfinite(scan.mz) & (scan.mz > 1.) & np.isfinite(scan.intensity) & (scan.intensity > 0.)
                mz, signal = scan.mz[allowed], scan.intensity[allowed].astype(np.float64)
                if (mz[1:] < mz[:-1]).any():
                    ordered = np.argsort(mz, kind="stable")
                    mz, signal = mz[ordered], signal[ordered]
                product = mz < scan.precursor_mz - max(30e-6 * scan.precursor_mz, .003)
                products, intensities = mz[product], signal[product]
                measured = {}
                processed = index
            tic = fragment_support(self.geometry, comp, name, ion.n_mol, products, intensities, scan.precursor_mz)
            charge = abs(ion.charge)
            if charge not in measured:
                measured[charge] = (isotope_ratios(mz, signal, scan.precursor_mz, charge)
                                    if scan.high_res else np.full(2, np.nan))
            observed = measured[charge]
            iso = (isotope_residual(ion_counts, observed) if np.isfinite(observed).any()
                   else np.full((len(at), 2), np.nan))
            ppm = np.abs(self.masses[ids] / center - 1.) * 1e6
            evidence = np.column_stack((ppm, tic, iso))
            present = np.isfinite(evidence)
            accumulated[at] += np.where(present, evidence, 0.)
            observations[at] += present
            scan_support[at] += last_scan[at] != index
            last_scan[at] = index
            isotope_present = present[:, 4:6]
            isotope_scans[at] += isotope_present & (last_isotope[at] != index)
            last_isotope[at] = np.where(isotope_present, index, last_isotope[at])
            result[at, 0] = np.minimum(result[at, 0], ppm)
            result[at, 4] = np.maximum(result[at, 4], np.where(np.isfinite(tic[:, 0]), tic[:, 0], -np.inf))
        keep = np.isfinite(result[:, 0])
        average = np.divide(accumulated, observations, out=np.full_like(accumulated, np.nan), where=observations > 0)
        result[:, [1, 3, 5, 6, 7, 8]] = average
        result[:, 2] = scan_support / len(scans)
        result[:, 9:11] = isotope_scans
        result[:, 11] = np.log1p(self.formulas[groups]).sum(axis=1)
        result[~np.isfinite(result)] = np.nan
        return groups[keep], result[keep].astype(np.float32)
