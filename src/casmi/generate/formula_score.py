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
from casmi.generate.formula_loss import LOSS_COUNTS, LOSS_MASS, loss_evidence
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
FEATURES = ("share", "density", "complement", "graph", "graph_uniform", "graph_linear", "dominant",
            "veto_top2", "root_share", "root_signal", "ppm_mean", "ppm_spread", "support_linear",
            "graph_low", "graph_high")
N_FEATURES = len(FEATURES)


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


@njit(cache=True)
def _root_products(formula, precursor, carrier, charge):
    """Exact masses after common neutral products leave the recorded precursor ion."""
    ion = formula + precursor
    result = np.empty(len(LOSS_MASS), dtype=np.float64)
    count = 0
    if np.any(ion < 0):
        return result[:count]
    root = np.sum(ion * ELEMENT_MASSES) - charge * ELECTRON
    for i in range(len(LOSS_MASS)):
        ion_fragment = ion - LOSS_COUNTS[i]
        neutral = ion_fragment - carrier
        if (np.all(ion_fragment >= 0) and np.all(neutral >= 0) and np.all(neutral <= formula)
                and np.sum(neutral * VALENCE) >= -4):
            result[count] = root - LOSS_MASS[i]
            count += 1
    return result[:count]


@njit(cache=True)
def _root_ratio(mz, products):
    width = max(SIGMA_ABS, SIGMA_PPM * 1e-6 * mz)
    density = 0.
    for p in products:
        residual = abs(mz - p)
        if residual <= 3 * width:
            density += np.exp(-.5 * (residual / width) ** 2)
    if density > 0:
        return density / (len(products) * SQRT_2PI * width)
    return 0.


@njit(cache=True)
def _view_features(values, mz, weights):
    """Fixed scan features, with the log-likelihood separated from its intensity powers."""
    terms = np.zeros(N_FEATURES, np.float64)
    linear = np.sum(weights ** 2)
    center, square, supported = 0., 0., 0.
    for i in range(len(mz)):
        w = weights[i]
        w1 = w * w / linear
        graph = np.log1p(SIGNAL * (values[i, 3] - 1))
        terms[0] += w * values[i, 0]
        terms[1] += w * np.log1p(SIGNAL * (values[i, 1] - 1))
        terms[2] += w * np.log1p(SIGNAL * (values[i, 2] - 1))
        terms[3] += w * graph
        terms[4] += graph / len(mz)
        terms[5] += w1 * graph
        if i == 0:
            terms[6] = graph
        if i < 2 and values[i, 2] == 0.:
            terms[7] += 1.
        if values[i, 6] > 0.:
            terms[8] += w
            terms[9] += w * np.log1p(values[i, 6])
        if values[i, 4] > 0.:
            ppm = (mz[i] - values[i, 5]) / mz[i] * 1e6
            center += w * ppm
            square += w * ppm * ppm
            supported += w
            terms[12] += w1
    if supported:
        terms[10] = center / supported
        terms[11] = np.sqrt(max(0., square / supported - terms[10] * terms[10]))
    return terms


@njit(cache=True, parallel=True)
def spectral_scores(formulas, query, order, view_off, view_arm,
                    groups_off, charge, precursor, channels, n_channels, mz, intensity, n_peaks,
                    parent_ids=None, loss_ids=None, details=False, calibration=None,
                    peak_out=None, peak_off=None):
    """Return raw, density, complement and matched right/foreign scores per hypothesis.

    The same carrier, likelihood and recipient window are used for each
    paired view. A ranker mode uses the mean across its physical scans.
    """
    with_losses = parent_ids is not None and loss_ids is not None
    n_scores = (8 if with_losses else 5) + (3 * N_FEATURES if details else 0)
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
        detail = np.zeros((3, N_FEATURES), np.float64)
        detail[:, -2] = np.inf
        detail[:, -1] = -np.inf
        for group in range(groups_off[qid], groups_off[qid + 1]):
            begin, end = view_off[group], view_off[group + 1]
            views = mz[begin:end]
            if calibration is not None:
                observed, delta_mass = calibration[row]
                observed_ion = observed + np.sum(precursor[group] * ELEMENT_MASSES) - charge[group] * ELECTRON
                views = views * (1 + delta_mass / observed_ion)
            spec_mz = np.zeros((end - begin, mz.shape[1], 7 if details else 4), np.float64)
            for channel in range(n_channels[group]):
                delta = channels[group, channel]
                shift = np.dot(delta.astype(np.float64), ELEMENT_MASSES) - charge[group] * ELECTRON
                raw, compatible, nominal, density = _ion_geometry(formula, atoms, digits, precursor[group], delta)
                products = (_root_products(formula, precursor[group], delta, charge[group]) if details
                            else np.empty(0, np.float64))
                for vi in range(begin, end):
                    local = vi - begin
                    n = n_peaks[vi]
                    best_rows = np.empty(n, np.int64)
                    best_h = np.empty(n, np.int64)
                    best_mz = np.empty(n, np.float64)
                    best_evidence = np.empty(n, np.float64)
                    prior = np.empty(n, np.float64)
                    for i in range(n):
                        found, evidence, paired, ca, h, peak, amount = _peak_support(
                            views[local, i], shift, raw, compatible, nominal, density, b_off, residue, index, heavy_mass)
                        if found:
                            spec_mz[local, i, 0] = 1.
                        spec_mz[local, i, 1] += evidence / n_channels[group]
                        spec_mz[local, i, 2] += paired / n_channels[group]
                        if with_losses:
                            best_rows[i], best_h[i], best_mz[i], best_evidence[i], prior[i] = ca, h, peak, amount, paired
                        if details:
                            if amount > spec_mz[local, i, 4]:
                                spec_mz[local, i, 4], spec_mz[local, i, 5] = amount, peak
                            spec_mz[local, i, 6] += _root_ratio(views[local, i], products) / n_channels[group]
                    if with_losses:
                        conditional = loss_evidence(views[local, :n], parent_ids[vi, :n], loss_ids[vi, :n], best_rows,
                                                    best_h, best_mz, best_evidence, atoms, digits, formula,
                                                    precursor[group], delta, VALENCE, SIGMA_PPM, SIGMA_ABS,
                                                    SIGNAL, prior)
                        spec_mz[local, :n, 3] += conditional / n_channels[group]
            for vi in range(begin, end):
                if n_peaks[vi] == 0:
                    continue
                lane = view_arm[vi]
                local = vi - begin
                if details:
                    n = n_peaks[vi]
                    local_features = _view_features(spec_mz[local, :n], views[local, :n], intensity[vi, :n])
                    detail[lane, :-2] += local_features[:-2]
                    detail[lane, -2] = min(detail[lane, -2], local_features[3])
                    detail[lane, -1] = max(detail[lane, -1], local_features[3])
                for i in range(n_peaks[vi]):
                    weight = intensity[vi, i]
                    values = spec_mz[local, i]
                    if peak_out is not None:
                        peak_out[peak_off[row] + vi - view_off[groups_off[qid]], i] = values[3]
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
        if details:
            for lane in range(3):
                if counts[lane]:
                    start = n_scores - (3 - lane) * N_FEATURES
                    result[row, start : start + N_FEATURES - 2] = detail[lane, :-2] / counts[lane]
                    result[row, start + N_FEATURES - 2 : start + N_FEATURES] = detail[lane, -2:]
    return result
