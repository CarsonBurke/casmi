"""Precursor-formula evidence from fragment ion compositions and their complements."""

from __future__ import annotations

from functools import cache

import numpy as np
from numba import njit, prange

from casmi.chem import (
    ELECTRON,
    ELEMENT_INDEX,
    ELEMENT_MASSES,
    adduct_carrier,
    formula_vector,
    parse_adduct,
)
from casmi.generate.formula_loss import loss_evidence
from casmi.inverse.annotate import I_H, M_H, RDBE_WEIGHT
from casmi.omni.lattice import _heavy, _tables

# Admit radicals in fragments and losses (RDBE >= -1). Common higher
# valences prevent P/S-containing precursors from being excluded by fiat.
VALENCE = (2 * RDBE_WEIGHT).astype(np.int64)
VALENCE[ELEMENT_INDEX["P"]] = 3
VALENCE[ELEMENT_INDEX["S"]] = 4
NOMINAL = np.rint(ELEMENT_MASSES).astype(np.int64)
SQRT_2PI = np.sqrt(2 * np.pi)
SIGNAL = .75
SIGMA_PPM = 6.
SIGMA_ABS = .0005
BELOW_PRECURSOR = 1.6
PEAK_CAP = 40


@cache
def ion_channels(name: str) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Recorded precursor atoms and distinct fragment carrier deltas."""
    adduct = parse_adduct(name) if name else None
    if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
        return None
    _, carrier = adduct_carrier(name.strip())
    proton = {"H": adduct.charge}
    cases = [proton] if carrier is None or carrier == proton else [proton, carrier]
    return (adduct.charge, formula_vector(dict(adduct.delta)).astype(np.int64),
            np.stack([formula_vector(case) for case in cases]).astype(np.int64))


def select_peaks(mz: np.ndarray, intensity: np.ndarray, precursor: float) -> tuple[np.ndarray, np.ndarray]:
    """Select a small fixed fragment set and normalize square-root intensity."""
    available = np.flatnonzero(np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
                               & (mz >= 30) & (mz < precursor - BELOW_PRECURSOR))
    order = np.lexsort((mz[available], -intensity[available]))
    chosen = available[order[:PEAK_CAP]]
    values = np.asarray(mz[chosen], dtype=np.float64)
    weight = np.sqrt(np.asarray(intensity[chosen], dtype=np.float64))
    if len(weight):
        weight /= weight.sum()
    return values, weight


@njit(cache=True)
def _ion_geometry(formula, heavy, digits, precursor, fragment):
    """Hydrogen intervals and nominal-mass density for both composition tests."""
    difference = precursor - fragment
    parent = formula + difference
    nr = digits.shape[0]
    raw = np.empty((nr, 2), np.int64)
    paired = np.empty((nr, 2), np.int64)
    nominal = np.empty(nr, np.int64)
    full_ion = formula + fragment
    mass_max = max(0, int(np.sum(full_ion * NOMINAL))) + 2
    density = np.zeros((2, mass_max), np.int64)
    parent_valid = np.all(formula + precursor >= 0)
    raw_h_min = max(0, -fragment[I_H])
    heavy_mass_delta = int(np.sum(fragment * NOMINAL))
    for i in range(nr):
        mass = heavy_mass_delta
        composition = 0
        paired_valid = parent_valid
        raw_valid = True
        complement_valence = 0
        j = 0
        for e in range(len(formula)):
            if e == I_H:
                continue
            count = 0
            if j < len(heavy) and e == heavy[j]:
                count = digits[i, j]
                j += 1
            if count + fragment[e] < 0:
                raw_valid = False
            loss = parent[e] - count
            if loss < 0:
                paired_valid = False
            complement_valence += VALENCE[e] * loss
            composition += VALENCE[e] * count
            mass += count * NOMINAL[e]
        nominal[i] = mass
        top = min(formula[I_H], 4 + composition)
        raw[i, 0] = raw_h_min
        raw[i, 1] = top if raw_valid else raw_h_min - 1
        # The precursor ion minus the observed fragment ion gives the
        # neutral complement, including atoms exchanged with the carrier.
        paired[i, 0] = max(raw_h_min, parent[I_H] - 4 - complement_valence)
        paired[i, 1] = min(top, parent[I_H]) if raw_valid and paired_valid else paired[i, 0] - 1
        for lane in range(2):
            interval = raw if lane == 0 else paired
            lo, hi = interval[i, 0], interval[i, 1]
            if lo <= hi:
                density[lane, mass + lo] += 1
                density[lane, mass + hi + 1] -= 1
    for lane in range(2):
        density[lane] = np.cumsum(density[lane])
    return raw, paired, nominal, density


@njit(cache=True)
def _peak_support(mz, shift, raw, paired, nominal, density, b_off, residue, index, heavy_mass):
    """Raw support and density-normalized fragment and complementary-ion likelihoods."""
    n_bucket = len(b_off) - 1
    width = max(SIGMA_ABS, SIGMA_PPM * 1e-6 * mz)
    tolerance = 3 * width
    neutral = mz - shift
    center = neutral / M_H
    phase = center - np.floor(center)
    delta = tolerance / M_H + 1e-9
    spec = 0.
    complement = 0.
    best_index = -1
    best_h = 0
    best_mz = 0.
    best_evidence = 0.
    matched = False
    for wrap in range(-1, 2):
        lo, hi = phase - delta + wrap, phase + delta + wrap
        if lo >= 1 or hi < 0:
            continue
        begin = max(0, int(lo * n_bucket))
        end = min(n_bucket - 1, int(hi * n_bucket))
        for slot in range(b_off[begin], b_off[end + 1]):
            if residue[slot] < lo or residue[slot] > hi:
                continue
            row = index[slot]
            h = int(np.rint((neutral - heavy_mass[slot]) / M_H))
            if h < raw[row, 0] or h > raw[row, 1]:
                continue
            error = neutral - (heavy_mass[slot] + h * M_H)
            if abs(error) > tolerance:
                continue
            matched = True
            m = nominal[row] + h
            kernel = np.exp(-.5 * (error / width) ** 2) / (SQRT_2PI * width)
            spec += kernel / density[0, m]
            if paired[row, 0] <= h <= paired[row, 1]:
                mass_evidence = kernel / density[1, m]
                complement += mass_evidence
                if mass_evidence > best_evidence:
                    best_index, best_h, best_mz, best_evidence = row, h, mz - error, mass_evidence
    return matched, spec, complement, best_index, best_h, best_mz, best_evidence


@njit(cache=True, parallel=True)
def spectral_scores(formulas, query, order, view_off, view_arm,
                    groups_off, charge, precursor, channels, n_channels, mz, intensity, n_peaks,
                    parent_ids=None, loss_ids=None):
    """Return raw, density, complement and matched right/foreign scores per hypothesis.

    The same carrier, likelihood and recipient window are used for each
    paired view. A ranker mode uses the mean across its physical scans.
    """
    with_losses = parent_ids is not None and loss_ids is not None
    n_scores = 8 if with_losses else 5
    result = np.zeros((len(formulas), n_scores), np.float64)
    for work in prange(len(order)):
        row = order[work]
        qid = query[row]
        formula = formulas[row]
        atoms, _, size = _heavy(formula)
        digits, b_off, residue, index, heavy_mass, _, _, _, _, _ = _tables(
            formula, atoms, size, ELEMENT_MASSES, M_H)
        scores = np.zeros(n_scores, np.float64)
        counts = np.zeros(3, np.int64)
        for group in range(groups_off[qid], groups_off[qid + 1]):
            spec_mz = np.zeros((view_off[group + 1] - view_off[group], mz.shape[1], 4), np.float64)
            for channel in range(n_channels[group]):
                delta = channels[group, channel]
                shift = np.dot(delta.astype(np.float64), ELEMENT_MASSES) - charge[group] * ELECTRON
                raw, compatible, nominal, density = _ion_geometry(formula, atoms, digits, precursor[group], delta)
                for vi in range(view_off[group], view_off[group + 1]):
                    local = vi - view_off[group]
                    n = n_peaks[vi]
                    best_rows = np.empty(n, np.int64)
                    best_h = np.empty(n, np.int64)
                    best_mz = np.empty(n, np.float64)
                    best_evidence = np.empty(n, np.float64)
                    prior = np.empty(n, np.float64)
                    for i in range(n):
                        found, evidence, paired, ca, h, peak, amount = _peak_support(
                            mz[vi, i], shift, raw, compatible, nominal, density, b_off, residue, index, heavy_mass)
                        if found:
                            spec_mz[local, i, 0] = 1.
                        spec_mz[local, i, 1] += evidence / n_channels[group]
                        spec_mz[local, i, 2] += paired / n_channels[group]
                        if with_losses:
                            best_rows[i], best_h[i], best_mz[i], best_evidence[i], prior[i] = ca, h, peak, amount, paired
                    if with_losses:
                        conditional = loss_evidence(mz[vi, :n], parent_ids[vi, :n], loss_ids[vi, :n], best_rows,
                                                    best_h, best_mz, best_evidence, atoms, digits, formula,
                                                    precursor[group], delta, VALENCE, SIGMA_PPM, SIGMA_ABS,
                                                    SIGNAL, prior)
                        spec_mz[local, :n, 3] += conditional / n_channels[group]
            for vi in range(view_off[group], view_off[group + 1]):
                if n_peaks[vi] == 0:
                    continue
                lane = view_arm[vi]
                local = vi - view_off[group]
                for i in range(n_peaks[vi]):
                    weight = intensity[vi, i]
                    values = spec_mz[local, i]
                    paired = np.log1p(SIGNAL * (values[2] - 1))
                    if lane == 0:
                        scores[0] += weight * values[0]
                        scores[1] += weight * np.log1p(SIGNAL * (values[1] - 1))
                        scores[2] += weight * paired
                    else:
                        scores[lane + 2] += weight * paired
                    if with_losses:
                        scores[5 + lane] += weight * np.log1p(SIGNAL * (values[3] - 1))
                counts[lane] += 1
        if counts[0]:
            result[row, :3] = scores[:3] / counts[0]
        for lane in range(1, 3):
            if counts[lane]:
                result[row, lane + 2] = scores[lane + 2] / counts[lane]
        if with_losses:
            for lane in range(3):
                if counts[lane]:
                    result[row, 5 + lane] = scores[5 + lane] / counts[lane]
    return result
