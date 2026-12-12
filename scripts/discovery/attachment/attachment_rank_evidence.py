"""Measured and placebo evidence for every position from the same fragment masks."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_MASSES, PROTON
from scripts.discovery.far_proposer import observations

WIDTH = 8
ONE = 2 * WIDTH
OFF_MASS = 0.371


def observed(real, shuffled):
    """Mass columns in the neutral fragment convention, then matched neutral losses."""
    masses, values, channels = [], [], []
    for (precursor, sign, mz, y), (_, _, same, control) in zip(
        observations(real), observations(shuffled), strict=True
    ):
        # Repeated or zero intensities do not carry a support decision.
        if not np.array_equal(mz, same):
            raise ValueError("placebo changed positive peak support")
        if not len(mz):
            continue
        scale = np.maximum(1e-12, np.array([y.max(), control.max()]))
        data = np.column_stack([y, control]) / scale
        for k, x in enumerate((mz - sign * PROTON, precursor - mz)):
            masses.append(x)
            values.append(data)
            channels.append(np.full(len(x), k, np.int64))
    if not masses:
        return np.array([]), np.empty((0, 2)), np.array([], np.int64), np.zeros(2, np.int64)
    mass = np.concatenate(masses)
    idx = np.argsort(mass, kind="stable")
    mass = mass[idx]
    # A coarse index only bounds exact m/z interval lookups.
    off = np.searchsorted(mass, np.arange(int(20 * mass[-1]) + 3) / 20.0)
    return mass, np.concatenate(values)[idx], np.concatenate(channels)[idx], off


@njit(cache=True, nogil=True)
def evidence(n, masses, mask, observations):
    """Union equivalent peak explanations before voting. One scan peak is one witness per channel."""
    mz, weights, kind, off = observations
    marks = np.zeros((2, 2, len(mz), 4), np.int64)
    for i in range(len(masses)):
        allowed, depth, attached, easy = mask[i]
        for h in range(-1, 2):
            expected = masses[i] + h * (1 + depth) * ELEMENT_MASSES[1]
            for placebo in range(2):
                point = expected + placebo * OFF_MASS
                tolerance = max(0.005, point * 15e-6)
                first = max(0, int((point - tolerance) * 20))
                stop = min(len(off) - 1, int((point + tolerance) * 20) + 1)
                if first >= stop:
                    continue
                for peak in range(off[first], off[stop]):
                    if abs(mz[peak] - point) > tolerance:
                        continue
                    marks[placebo, depth, peak, 0] |= allowed
                    if attached:
                        marks[placebo, depth, peak, 1] |= allowed
                    if easy:
                        marks[placebo, depth, peak, 2] |= allowed
                    if h == 0:
                        marks[placebo, depth, peak, 3] |= allowed
    out = np.zeros((n, 3, 2 * ONE), np.float32)
    # The per-peak specificity discounts choices shared with many alternative sites.
    for offmass in range(2):
        for depth in range(2):
            for p in range(len(mz)):
                valid, retained, easy, h0 = marks[offmass, depth, p]
                if not valid:
                    continue
                k = depth * ONE + kind[p] * WIDTH
                den = 0
                for j in range(n):
                    den += (valid >> j) & 1
                for j in range(n):
                    site = 1 << j
                    if not (valid & site):
                        continue
                    for view in range(2 * offmass, 2 + offmass):
                        w = weights[p, view % 2]
                        out[j, view, k] += 1.0
                        out[j, view, k + 1] += w
                        out[j, view, k + 2] += w / den
                        out[j, view, k + 3] = max(out[j, view, k + 3], w)
                        if retained & site:
                            out[j, view, k + 4] += w
                        if easy & site:
                            out[j, view, k + 5] += w
                        if h0 & site:
                            out[j, view, k + 6] += w
                        if den == 1:
                            out[j, view, k + 7] += w
    return np.arcsinh(out)
