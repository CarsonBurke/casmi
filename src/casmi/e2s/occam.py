"""Exact subformula explanation alternatives and penalties for peak evidence."""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import brentq

from casmi.inverse.annotate import I_H

MAX_EXTRA_CUTS = 2
MAX_H_SHIFT = 3
N_H_COST = MAX_H_SHIFT + 1
N_COSTS = (MAX_EXTRA_CUTS + 1) * N_H_COST


@njit(cache=True, nogil=True)
def heavy_keys(formulas):
    """Hash only to locate candidates; explanation_states verifies each match."""
    keys = np.zeros(len(formulas), np.uint64)
    for i in range(len(keys)):
        key = np.uint64(0)
        for j in range(formulas.shape[1]):
            if j != I_H:
                key = key * np.uint64(131) + np.uint64(formulas[i, j])
        keys[i] = key
    return keys


@njit(cache=True, nogil=True)
def explanation_states(formulas, fragment_formulas, fragment_cuts, whole, peaks, peak_keys):
    """Each peak's 12-bit set of feasible (cuts beyond one, |hydrogen shift|).

    Higher-cut routes to the same fragment formula are dominated. The intact
    formula is a zero-cut explanation, with the same H-shift allowance.
    """
    min_cuts = np.full(len(formulas), 4, np.uint8)
    for i in range(len(fragment_cuts)):
        j = fragment_formulas[i]
        min_cuts[j] = min(min_cuts[j], fragment_cuts[i])
    keys = heavy_keys(formulas)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    states = np.zeros(len(peaks), np.uint16)
    for i in range(len(peaks)):
        for e in range(formulas.shape[1]):
            if e != I_H and peaks[i, e] != whole[e]:
                break
        else:
            shift = abs(int(peaks[i, I_H]) - int(whole[I_H]))
            if shift <= MAX_H_SHIFT:
                states[i] = np.uint16(1 << shift)
                if shift == 0:
                    continue
        key = peak_keys[i]
        for at in range(np.searchsorted(sorted_keys, key), len(order)):
            if sorted_keys[at] != key:
                break
            j = order[at]
            if min_cuts[j] > 3:
                continue
            shift = abs(int(peaks[i, I_H]) - int(formulas[j, I_H]))
            if shift > MAX_H_SHIFT:
                continue
            for e in range(formulas.shape[1]):
                if e != I_H and peaks[i, e] != formulas[j, e]:
                    break
            else:
                extra = max(0, int(min_cuts[j]) - 1)
                states[i] |= np.uint16(1 << (extra * N_H_COST + shift))
    return states


@njit(cache=True, nogil=True)
def unit_cost_counts(states, weights):
    """Weighted histogram of canonical least-unit-cost truth assignments.

    Split a peak equally across the distinct tied (cut, shift) states. This
    prevents enumeration multiplicity from setting the fitted prior.
    """
    counts = np.zeros(N_COSTS, np.float64)
    for i in range(len(states)):
        mask = states[i]
        minimum = N_COSTS
        n_best = 0
        for j in range(N_COSTS):
            if mask & (1 << j):
                cut, shift = divmod(j, N_H_COST)
                cost = cut + shift
                if cost < minimum:
                    minimum, n_best = cost, 1
                elif cost == minimum:
                    n_best += 1
        if n_best:
            for j in range(N_COSTS):
                cut, shift = divmod(j, N_H_COST)
                if cut + shift == minimum and mask & (1 << j):
                    counts[j] += weights[i] / n_best
    return counts


def fit_costs(counts):
    """Estimate each log penalty by a finite-support geometric likelihood."""
    grid = np.asarray(counts, dtype=np.float64).reshape(MAX_EXTRA_CUTS + 1, N_H_COST)
    if not np.isfinite(grid).all() or np.any(grid < 0) or grid.sum() <= 0:
        raise ValueError("positive finite truth explanation evidence required")

    def fit(hist):
        steps = np.arange(len(hist))
        # Half a bag spread uniformly over the finite support avoids a singular
        # solution if observations give zero weighted mass to a nonzero state.
        mean = float((hist + 0.5 / len(hist)) @ steps / (hist.sum() + 0.5))
        if mean >= steps.mean():
            return 0.0

        def residual(cost):
            prior = np.exp(-cost * steps)
            return float(prior @ steps / prior.sum() - mean)

        return float(brentq(residual, 0., 700.))

    return fit(grid.sum(axis=1)), fit(grid.sum(axis=0))


def attenuation_table(cut_cost, h_cost):
    costs = np.array([i * cut_cost + j * h_cost
                      for i in range(MAX_EXTRA_CUTS + 1) for j in range(N_H_COST)])
    z = np.exp(-costs)
    masks = np.arange(1 << N_COSTS)
    return np.max(np.where((masks[:, None] & (1 << np.arange(N_COSTS))) != 0, z, 0.), axis=1)


@njit(cache=True, nogil=True)
def support_features(states, weights, retention):
    """Unpenalised, Occam-weighted, and one-cut exact-H intensity shares."""
    any_support = penalized = strict = 0.
    for i in range(len(states)):
        state = states[i]
        if state:
            w = weights[i]
            any_support += w
            penalized += w * retention[state]
            if state & 1:
                strict += w
    return any_support, penalized, strict
