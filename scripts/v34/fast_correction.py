"""Opt-in exact scores for selected slots under the full V34 comparison graph.

Supply the same distinct (scan, graph) array and slot mapping used by
RawReader.score_packed. The callback sees a vector of centered raw scores and
returns a boolean per original slot. Unrequested corrections are unavailable.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from scripts.v34 import slate_model as model


def select_top(raw, owner, k):
    """Select at most k per owner, breaking ties in supplied roster order."""
    owner = np.asarray(owner)
    if (
        owner.shape != raw.shape
        or raw.ndim != 1
        or owner.dtype.kind not in "iu"
        or np.any(owner < 0)
        or not isinstance(k, (int, np.integer))
        or k < 0
    ):
        raise ValueError("Invalid nomination axes or count")
    order = np.lexsort((-raw, owner))
    _, length = np.unique(owner[order], return_counts=True)
    rank = np.arange(len(raw)) - np.repeat(length.cumsum() - length, length)
    out = np.zeros(len(raw), dtype=bool)
    chosen = order[rank < k]
    out[chosen] = np.isfinite(raw[chosen])
    return out


def _center(global_scores, order, bounds):
    """The original float64 mean is taken in row order, separately for every scan."""
    g = global_scores[order].astype(np.float64)
    raw = np.empty(len(g))
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        if hi > lo:
            raw[order[lo:hi]] = g[lo:hi, 0] - g[lo:hi, 0].mean()
    return raw, g


@njit(cache=True, nogil=True)
def _validate_scan(a, g, n, width):
    for k in range(width):
        low, high = np.inf, -np.inf
        for i in range(n):
            row = i * width + k
            weight = a[row, 7]
            if (
                (a[row, 0] != 0 and a[row, 0] != 1)
                or a[row, 6] != (a[row, 4] == 0)
                or a[row, 4] < 0
                or weight < 0
                or a[row, 14] != g[i, 1]
                or a[row, 15] != g[i, 0]
            ):
                raise ValueError("Invalid physical support or global score alignment")
            low = min(low, weight)
            high = max(high, weight)
        if high - low > 1e-6 + 1e-5 * abs(low):
            raise ValueError("Different measured weights on one acquisition")


@njit(cache=True, nogil=True, error_model="numpy")
def _project(g, x, valid, p, w, selected, scale, out):
    """Visit the lexicographic subsequence touching a requested endpoint, exactly once."""
    n = len(g)
    wanted = np.flatnonzero(selected)
    edge, cos = np.empty_like(scale), np.empty((2, 2, 4))
    first = 0
    for i in range(n):
        if selected[i]:
            first += 1
            count = n - i - 1
        else:
            count = len(wanted) - first
        for rel in range(count):
            j = i + rel + 1 if selected[i] else wanted[first + rel]
            model._edge(i, j, g, x, valid, p, w, cos, edge)
            if not selected[i]:
                for t in range(len(scale)):
                    out[j, t] -= max(-8.0, min(8.0, edge[t] / scale[t]))
            elif not selected[j]:
                for t in range(len(scale)):
                    out[i, t] += max(-8.0, min(8.0, edge[t] / scale[t]))
            else:
                for t in range(len(scale)):
                    v = max(-8.0, min(8.0, edge[t] / scale[t]))
                    out[i, t] += v
                    out[j, t] -= v
    for i in wanted:
        out[i] /= n


@njit(cache=True, nogil=True)
def _project_tile(bounds, offsets, g, obs, x, valid, p, w, selected, scale):
    out = np.zeros((len(g), len(scale)))
    for r in range(len(bounds) - 1):
        a, b = bounds[r], bounds[r + 1]
        i, j = offsets[a], offsets[b]
        n, width = b - a, offsets[a + 1] - i
        _validate_scan(obs[i:j], g[a:b], n, width)
        if selected[a:b].any():
            _project(
                g[a:b],
                x[i:j].reshape(n, width, x.shape[1]),
                valid[i:j].reshape(n, width),
                p[i:j].reshape(n, width),
                w[i:j].reshape(n, width),
                selected[a:b],
                scale,
                out[a:b],
            )
    return out


def _basis(issuer, order, bounds, off, obs, g, nodes):
    if (
        len(issuer.names) != len(model._LAYOUT)
        or issuer.names[0] != "raw"
        or set(issuer.names) != set(model._LAYOUT)
    ):
        raise ValueError("Wrong physical calibration")
    columns = np.array([issuer.names.index(name) for name in model._LAYOUT])
    scale = issuer.scale[columns]
    # Keep the dense shape and column order for the final BLAS call. Only
    # selected rows are read out. Omitting rows can alter BLAS tail rounding.
    z = np.zeros((len(g), len(scale)))
    if not len(order):
        return z
    lengths = np.diff(off)[order]
    offsets = np.r_[0, lengths.cumsum()]
    first = 0
    while first < len(bounds) - 1:
        lo = bounds[first]
        # Bound peak and node scratch, always keeping a scan together.
        stop = min(lo + 4096, offsets.searchsorted(offsets[lo] + 16_384, side="right") - 1)
        last = max(first + 1, bounds.searchsorted(stop, side="right") - 1)
        hi = bounds[last]
        take = order[lo:hi]
        at = offsets[lo : hi + 1] - offsets[lo]
        if (np.diff(take) == 1).all():
            a = np.asarray(obs[off[take[0]] : off[take[-1] + 1]], dtype=float)
        else:
            index = np.arange(at[-1]) + np.repeat(off[take] - at[:-1], lengths[lo:hi])
            a = obs[index].astype(float)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite physical observations")
        if nodes[take].any():
            x, valid, p, w = model._prepare(a)
            part = _project_tile(
                bounds[first : last + 1] - lo,
                at,
                g[lo:hi],
                a,
                x,
                valid,
                np.ascontiguousarray(p),
                np.ascontiguousarray(w),
                nodes[take],
                scale,
            )
            z[take[:, None], columns] = part
        else:
            for start, end in zip(bounds[first:last], bounds[first + 1 : last + 1], strict=True):
                left, right = at[start - lo], at[end - lo]
                _validate_scan(a[left:right], g[start:end], end - start, lengths[start])
        first = last
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite projected evidence")
    return z


def score(issuer, ids, rows, off, obs, global_scores, slot_off, slot_instance, nominate):
    """Read exact selected corrections while retaining every original rival.

    nominate is either a boolean vector or a callback from raw scores to a
    boolean vector. Unsupported and unrequested corrections are NaN. Every
    supported slot gets its original raw score. Duplicate slots can request
    a correction independently, sharing every common graph calculation.
    """
    order, bounds = model._check_grid(ids, rows, off, obs, global_scores)
    raw, g = _center(global_scores, order, bounds)
    full = model.aggregate(raw, slot_off, slot_instance)
    mask = np.asarray(nominate(full.copy()) if callable(nominate) else nominate)
    if mask.dtype != bool or mask.shape != full.shape:
        raise ValueError("Expected one boolean per supplied slot")
    nodes = np.zeros(len(raw), dtype=bool)
    nodes[slot_instance[np.repeat(mask, np.diff(slot_off))]] = True
    n = np.diff(bounds)
    m = np.diff(np.r_[0, nodes[order].cumsum()][bounds])
    result = {"raw": full}
    if nodes.any():
        if ((n - m) < 2).all():
            # No pair can be skipped when each scan omits at most one row.
            potential = model.potentials(issuer, ids, rows, off, obs, global_scores)
        else:
            z = _basis(issuer, order, bounds, off, obs, g, nodes)
            potential = model.readout(issuer, raw, z)
        for name in ("conditional", "shared"):
            values = model.aggregate(potential[name], slot_off, slot_instance)
            values[~mask] = np.nan
            result[name] = values
    else:
        for name in ("conditional", "shared"):
            result[name] = np.full_like(full, np.nan)
    return result, dict(
        selected=int(mask.sum()),
        nodes=int(m.sum()),
        edges=int((m * (2 * n - m - 1) // 2).sum()),
        possible=int((n * (n - 1) // 2).sum()),
    )
