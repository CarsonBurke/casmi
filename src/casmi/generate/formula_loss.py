"""Conditional fragment emission along common neutral-loss edges."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_MASSES, formula_vector, parse_formula
from casmi.inverse.annotate import I_H

# A fixed set of neutral products shared by small-molecule fragmentation
# studies. No frequencies or weights are estimated on an evaluation panel.
_COMMON_LOSSES = ("NH3", "H2O", "CO", "CH2O", "CH4O", "CO2", "CH2O2", "C2H4O2",
                  "HPO3", "SO3", "H3PO4", "C5H8O4", "C6H10O5")
_loss_counts = np.stack([formula_vector(parse_formula(formula)) for formula in _COMMON_LOSSES])
_loss_mass = _loss_counts @ ELEMENT_MASSES
_loss_order = np.argsort(_loss_mass)
LOSS_COUNTS = _loss_counts[_loss_order]
LOSS_MASS = _loss_mass[_loss_order]

MAX_EDGES = 2
LOSS_BRANCH = .35
SQRT_2PI = np.sqrt(2 * np.pi)


@njit(cache=True)
def loss_edges(mz: np.ndarray, sigma_ppm: float, sigma_abs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate parent peak and loss IDs as two (peaks, 2) int16 arrays.

    Each child keeps the closest common-loss differences in propagated error
    units. Edges run from larger to smaller measured m/z regardless of input
    order. A negative ID indicates an unused slot.
    """
    n = len(mz)
    parents = np.full((n, MAX_EDGES), -1, np.int16)
    losses = np.full_like(parents, -1)
    widths = np.maximum(sigma_abs, sigma_ppm * 1e-6 * mz)
    scores = np.full((n, MAX_EDGES), np.inf)
    for child in range(n):
        for parent in range(n):
            delta = mz[parent] - mz[child]
            if delta <= 0:
                continue
            error_scale = np.sqrt(widths[parent] ** 2 + widths[child] ** 2)
            radius = 3 * error_scale
            lo = np.searchsorted(LOSS_MASS, delta - radius)
            hi = np.searchsorted(LOSS_MASS, delta + radius, side="right")
            for loss in range(lo, hi):
                score = abs(delta - LOSS_MASS[loss]) / error_scale
                for j in range(MAX_EDGES):
                    if score >= scores[child, j]:
                        continue
                    for k in range(MAX_EDGES - 1, j, -1):
                        scores[child, k] = scores[child, k - 1]
                        parents[child, k] = parents[child, k - 1]
                        losses[child, k] = losses[child, k - 1]
                    scores[child, j] = score
                    parents[child, j] = parent
                    losses[child, j] = loss
                    break
    return parents, losses


@njit(cache=True)
def _valid_child(heavy, digits, row, parent_h, loss, formula, precursor, fragment, valence):
    """Require a feasible neutral fragment, ion and remaining precursor complement."""
    fragment_valence = 0
    complement_valence = 0
    j = 0
    for e in range(len(formula)):
        count = 0
        if e == I_H:
            count = parent_h
        elif j < len(heavy) and e == heavy[j]:
            count = digits[row, j]
            j += 1
        child = count - LOSS_COUNTS[loss, e]
        child_ion = child + fragment[e]
        complement = formula[e] + precursor[e] - child_ion
        if child < 0 or child_ion < 0 or complement < 0:
            return False
        fragment_valence += valence[e] * child
        complement_valence += valence[e] * complement
    return fragment_valence >= -4 and complement_valence >= -4


@njit(cache=True)
def loss_evidence(mz, parent_ids, loss_ids, best_rows, best_h, best_mz, best_evidence, heavy, digits,
                  formula, precursor, fragment, valence, sigma_ppm, sigma_abs, signal, unconditional):
    """Mix common-loss predictions into one same-carrier signal ratio per child.

    A parent assignment's posterior weight includes the noise channel and
    competing assignments in its unconditional signal. Predicted children
    retain the carrier and subtract exact neutral products. Independent
    parent likelihood is already in the ordinary peak score.
    """
    output = unconditional.copy()
    for child in range(len(mz)):
        count = 0
        for j in range(parent_ids.shape[1]):
            if parent_ids[child, j] >= 0:
                count += 1
        if count == 0:
            continue
        width = max(sigma_abs, sigma_ppm * 1e-6 * mz[child])
        budget = LOSS_BRANCH / count
        for j in range(parent_ids.shape[1]):
            parent = parent_ids[child, j]
            if parent < 0 or best_rows[parent] < 0:
                continue
            weight = budget * min(1., signal * best_evidence[parent]
                                   / (1 - signal + signal * unconditional[parent]))
            if weight <= 0:
                continue
            loss = loss_ids[child, j]
            ratio = 0.
            if _valid_child(heavy, digits, best_rows[parent], best_h[parent], loss, formula, precursor,
                            fragment, valence):
                error = (mz[child] - (best_mz[parent] - LOSS_MASS[loss])) / width
                if abs(error) <= 3:
                    ratio = np.exp(-.5 * error ** 2) / (SQRT_2PI * width)
            output[child] += weight * (ratio - unconditional[child])
    return output
