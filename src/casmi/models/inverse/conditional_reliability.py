"""Monotone conditional likelihoods over candidates of one offered formula.

A coordinate is evidence for a single drawing before conditioning. For a
fixed support, r_i = z_i - logsumexp(z) increases with z_i and decreases
with every other z_j. A preference increasing in each of its coordinates
can never lose ground against a rival when its own evidence increases.
Context gates depend only on acquisition, inventory and admitted counts.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

MODES = ("acquisition", "context", "response", "joint")
BREAKS = np.log([2.0, 10.0, 100.0])
FLOOR = 0.03
ACQUISITION = 6
CONTEXT = ACQUISITION + 5


class Evidence(NamedTuple):
    shape: tuple[int, int]
    row: np.ndarray
    col: np.ndarray
    start: np.ndarray
    segment: np.ndarray
    context: np.ndarray
    original: np.ndarray
    logs: np.ndarray


def observations(ions):
    """One descriptor per query. The 96 slots use the rel_ions order."""
    if ions.ndim != 3 or ions.shape[1:] != (96, 16) or not np.isfinite(ions).all():
        raise ValueError("expected physical 96-ion tuples")
    valid = ions[:, :, 0] > 0
    scans = ions[:, 0, 9].astype(float)
    fraction = ions[:, :, 3].astype(float)
    if (
        np.any((fraction < 0) | (fraction > 1))
        or np.any(fraction[~valid])
        or not np.array_equal(valid.any(1), scans > 0)
    ):
        raise ValueError("invalid acquisition")
    retained = fraction.sum(1)
    power = fraction / np.maximum(retained[:, None], 1e-30)
    entropy = -(power * np.log(np.maximum(power, 1e-30))).sum(1)
    return np.clip(
        np.column_stack(
            [
                valid.mean(1),
                np.log2(1 + scans) / 4,
                retained / np.maximum(1, scans),
                np.sum(power * (np.abs(ions[:, :, 1]) < 0.55), axis=1),
                np.sum(power * (ions[:, :, 7] < 0), axis=1),
                entropy / np.log(96),
            ]
        ),
        0,
        1,
    )


def prepare(groups, native, base, physical, ions, grid):
    """Use weighted native. Base includes native and all nonphysical terms."""
    source = tuple(np.asarray(x, dtype=float) for x in (native, base, physical))
    if (
        groups.ndim != 2
        or groups.dtype.kind != "i"
        or np.any(groups < -1)
        or len(ions) != len(groups)
        or any(x.shape != groups.shape or not np.isfinite(x).all() or x[groups < 0].any() for x in source)
    ):
        raise ValueError("invalid conditional support")
    native, base, physical = source
    r, c = np.nonzero(groups >= 0)
    perm = np.lexsort((groups[r, c], r))
    r, c = r[perm], c[perm]
    g = groups[r, c]
    start = np.flatnonzero(np.r_[True, (r[1:] != r[:-1]) | (g[1:] != g[:-1])]) if len(r) else r
    length = np.diff(np.r_[start, len(r)])
    segment = np.repeat(np.arange(len(start)), length)
    row = r[start]
    key = g[start]
    sensor = observations(ions)
    if np.any(key >= len(grid.mass)) or np.any(ions[row, 0, 9] <= 0):
        raise ValueError("unknown formula or missing observation")
    # The signed inventory axis begins C,H,N,O.
    composition = grid.formula[key]
    burden = np.column_stack(
        [
            grid.mass[key] / 800,
            composition[:, 2] == 0,
            composition[:, 3] / 8,
            np.log2(1 + grid.reps[key].astype(float)) / 18,
            np.log2(length) / 7,
        ]
    )
    context = np.column_stack((sensor[row], np.clip(burden, 0, 1)))
    raw = np.column_stack((native[r, c], base[r, c] - native[r, c], physical[r, c]))
    original = base[r, c] + physical[r, c]
    if len(raw):
        raw -= np.logaddexp.reduceat(raw, start, axis=0)[segment]
    if not np.isfinite(raw).all() or not np.isfinite(context).all() or not np.isfinite(original).all():
        raise ValueError("nonfinite evidence")
    return Evidence(groups.shape, r, c, start, segment, context, original, raw)


def layout(mode):
    if mode not in MODES:
        raise ValueError("unknown response")
    curved = mode in ("response", "joint")
    context = {"acquisition": ACQUISITION, "response": 0, "joint": CONTEXT, "context": CONTEXT}[mode]
    linear = 3 * (len(BREAKS) + 1 if curved else 1)
    width = linear + 3 * int(curved) + 6 * context
    return linear, context, width


def design(logs, gates, index, mode):
    """Rows for calibration only. Serve via direct sums to avoid materializing a design."""
    linear, context, width = layout(mode)
    out = np.empty((len(logs), width), dtype=float, order="F")
    i = 0
    left = 0.0
    for stop in (*BREAKS, np.inf) if linear > 3 else (np.inf,):
        out[:, i : i + 3] = np.clip(logs + left, left - stop, 0)
        left = stop
        i += 3
    if linear > 3:
        for a, b in ((0, 1), (0, 2), (1, 2)):
            out[:, i] = np.logaddexp(logs[:, a], logs[:, b]) - np.log(2.0)
            i += 1
    for j in range(context):
        v = gates[index, j, None]
        out[:, i : i + 3] = logs * v
        out[:, i + 3 : i + 6] = logs * (1 - v)
        i += 6
    return out


def transformed(frame, mode, weights, *, shift=0.0):
    linear, context, width = layout(mode)
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (width,)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(w[:linear] < FLOOR)
        or shift < 0
        or not np.isfinite(shift)
    ):
        raise ValueError("nonmonotone coefficients")
    z = frame.logs if shift == 0 else frame.logs - shift
    result = np.zeros(len(z))
    if linear > 3:
        left = 0.0
        for i, stop in enumerate((*BREAKS, np.inf)):
            result += np.clip(z + left, left - stop, 0) @ w[3 * i : 3 * i + 3]
            left = stop
        for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            result += w[linear + j] * (np.logaddexp(z[:, a], z[:, b]) - np.log(2.0))
    if context:
        coeff = w[-6 * context :].reshape(context, 2, 3)
        gate = frame.context[:, :context]
        slopes = gate @ coeff[:, 0] + (1.0 - gate) @ coeff[:, 1]
        if linear == 3:
            slopes += w[:3]
        result += np.einsum("ij,ij->i", z, slopes[frame.segment])
    return result


def price(frame, mode, weights):
    """Retain the original formula evidence, changing only conditional odds."""
    score = transformed(frame, mode, weights)
    result = np.zeros(frame.shape, dtype=float)
    if len(score) == 0:
        return result
    original = frame.original
    mass = np.logaddexp.reduceat(original, frame.start)
    shift = mass - np.logaddexp.reduceat(score, frame.start)
    score += shift[frame.segment]
    one = frame.start[np.diff(np.r_[frame.start, len(score)]) == 1]
    score[one] = original[one]
    if not np.allclose(np.logaddexp.reduceat(score, frame.start), mass, atol=1e-10, rtol=0):
        raise ValueError("monotone pricing lost formula mass")
    result[frame.row, frame.col] = score
    return result
