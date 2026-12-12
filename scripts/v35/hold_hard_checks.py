"""Arm-independent anonymous score checks for the hard-nominee calibration study."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require
from scripts.v35 import hold


def validate(scores, arms, n):
    require(set(scores) == set(arms), "arm drift")
    for k, v in scores.items():
        require(
            isinstance(v, np.ndarray) and v.shape == (n,) and v.dtype == np.float64 and np.isfinite(v).all(),
            f"invalid scores {k}",
        )


def compare(start, a, b):
    """All tied blocks as well as every strict pair relation must remain unchanged."""
    worst = 0.0
    for name, x in a.items():
        y = b[name]
        delta = float(np.max(abs(x - y)))
        require(delta <= 1e-11, f"nonlocal score for {name}")
        worst = max(worst, delta)
        width = np.diff(start)
        for w in np.unique(width):
            ix = start[:-1][width == w, None] + np.arange(w)
            ordered = np.take_along_axis(ix, np.argsort(x[ix], axis=1), axis=1)
            require(
                np.array_equal(np.sign(np.diff(x[ordered], axis=1)), np.sign(np.diff(y[ordered], axis=1))),
                f"changed comparison for {name}",
            )
    return worst


def isolate(start, off, obs, g, predict, scores, arms):
    widths, ix = np.unique(np.diff(start), return_index=True)
    worst = 0.0
    for q in ix:
        i, j = start[q : q + 2]
        bounds = start[q : q + 2] - i
        sub = predict(bounds, off[i : j + 1] - off[i], obs[off[i] : off[j]], g[i:j])
        validate(sub, arms, j - i)
        worst = max(worst, compare(bounds, {k: v[i:j] for k, v in scores.items()}, sub))
    return dict(widths=widths.tolist(), max_isolation=worst)


def apply(predict, arms, grid_sha):
    """Repeat independently randomized views and restore canonical positions."""
    first = None
    for second in (False, True):
        data = hold.held(second=second, uniform=True, grid_sha=grid_sha)
        inputs = tuple(data[k] for k in ("start", "ion_off", "obs", "global"))
        for a in inputs:
            a.flags.writeable = False
        scores = predict(*inputs)
        validate(scores, arms, len(inputs[-1]))
        canonical = {k: hold.restore(v, second) for k, v in scores.items()}
        if not second:
            checks = isolate(*inputs, predict, scores, arms)
            first = canonical
        else:
            checks["max_permutation"] = compare(hold._start(), first, canonical)
        del data, inputs, scores, a
    return first, checks


def gap(start, raw):
    """Use the same raw-score resolution and observable top gap as the 37221 study."""
    values = np.rint(1000 * raw).astype(np.int64)
    q = np.repeat(np.arange(len(start) - 1), np.diff(start))
    order = np.lexsort((-values, q))
    high = values[order]
    return (high[start[:-1]] - high[start[:-1] + 1]) / 1000
