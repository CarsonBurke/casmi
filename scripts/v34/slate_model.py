"""Whole-slate potentials from the frozen physical pair correction.

For an antisymmetric complete graph d, x_i = sum_j d_ij / n is the
zero-mean least-squares fit to d_ij = x_i - x_j. Scaling and clipping
act on *edges*. Projection commutes with the subsequent linear readout.
Construct a node basis with one scan's scratch so several frozen readers
can share the physical reduction. The optional stability audit retains
one conditional scalar per unordered pair.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# Working order keeps adjacent peak features contiguous in the inner loop.
# The public basis is always in the signed package order.
_EVIDENCE = (
    "matched",
    "posterior",
    "llr",
    "gain",
    "ll",
    "entropy",
    "cuts",
    "water",
    "nl64",
    "certain",
    "weak",
    "posterior_entropy",
    "posterior_water",
)
_INTENSITY = (
    "res",
    "absolute",
    "under",
    "over",
    "robust",
    "posterior_error",
    "positive_p",
    "imbalance",
    "centered_abs",
    "centered_shape",
)
_LAYOUT = (
    "raw",
    "obs",
    "unmatched",
    "smooth",
    *(
        f"{prefix}.{group}.{name}{suffix}"
        for group in ("unique", "shared")
        for suffix in ("", "_w")
        for prefix, keys in (("evidence", _EVIDENCE), ("conditional", _INTENSITY))
        for name in keys
    ),
    "conditional.cos",
    "conditional.shared.cos",
    "conditional.cos_sqrt",
    "conditional.shared.cos_sqrt",
)
_WIDTH = len(_EVIDENCE) + len(_INTENSITY)
_RES = len(_EVIDENCE)
_ROOT = _RES + _INTENSITY.index("positive_p")


def _prepare(a):
    """Evaluate single-candidate nonlinearities once, even in a wide slate."""
    m, post, llr, ll, p, _, missing, w, gain, res, water, nl, cuts, entropy = np.moveaxis(a[..., :14], -1, 0)
    valid = (m > 0) & (missing == 0)
    evidence = (
        m,
        post,
        np.clip(llr, -5, 12),
        gain,
        ll,
        entropy,
        cuts,
        water,
        nl,
        np.maximum(llr - 6, 0),
        np.minimum(llr, 1),
        post * entropy,
        post * water,
    )
    intensity = (
        res,
        abs(res),
        np.maximum(res - np.log(8), 0),
        np.maximum(-res - np.log(8), 0),
        np.tanh(res / 2),
        post * abs(res),
        np.sqrt(p),
    )
    v = np.stack((*evidence, *(v * valid for v in intensity)), axis=-1)
    return np.ascontiguousarray(v), valid, p, w


@njit(cache=True)
def _add_cos(acc, pred, root, w):
    acc[0] += pred * w
    acc[1] += pred * pred
    acc[2] += root * w
    acc[3] += root * root


@njit(cache=True)
def _edge(i, j, g, x, valid, p, w, cos, edge):
    """One X−Y edge, in the exact feature semantics of issue_physical._reduce."""
    norm = count = common = center = 0.0
    cos.fill(0.0)
    for k in range(x.shape[1]):
        weight = 0.5 * (w[i, k] + w[j, k])
        if weight == 0:
            continue
        norm += weight * weight
        count += 1
        left, right = valid[i, k], valid[j, k]
        if left:
            _add_cos(cos[0, 0], p[i, k], x[i, k, _ROOT], weight)
        if right:
            _add_cos(cos[0, 1], p[j, k], x[j, k, _ROOT], weight)
        if left and right:
            _add_cos(cos[1, 0], p[i, k], x[i, k, _ROOT], weight)
            _add_cos(cos[1, 1], p[j, k], x[j, k, _ROOT], weight)
            a = min(x[i, k, 1], x[j, k, 1]) * math.sqrt(weight)
            mean = 0.5 * (x[i, k, _RES] + x[j, k, _RES])
            common += a
            center += a * min(5.0, max(-5.0, mean))
    shift = center / (0.25 + common)
    uniform = 1.0 / math.sqrt(max(1.0, count))
    denominator = math.sqrt(max(1e-16, norm))

    edge.fill(0.0)
    for t in range(4):
        edge[t] = g[i, t] - g[j, t]
    for t in range(2):
        for both in range(2):
            a, b = cos[both, 0], cos[both, 1]
            x_cos = a[2 * t] / math.sqrt(max(1e-18, a[2 * t + 1] * norm))
            y_cos = b[2 * t] / math.sqrt(max(1e-18, b[2 * t + 1] * norm))
            edge[96 + 2 * t + both] = x_cos - y_cos
    for k in range(x.shape[1]):
        left, right = valid[i, k], valid[j, k]
        weight = 0.5 * (w[i, k] + w[j, k])
        if not (left or right) or weight == 0:
            continue
        pos = 4 + (2 * _WIDTH if left and right else 0)
        wt = weight / denominator
        for t in range(_ROOT + 1):
            delta = x[i, k, t] - x[j, k, t]
            edge[pos + t] += delta * uniform
            edge[pos + _WIDTH + t] += delta * wt

        # These three features depend on the pair's common observed weight or shift.
        imbalance = absolute = shape = 0.0
        if left:
            imbalance = (weight - p[i, k]) / (weight + p[i, k] + 1e-8)
            z = x[i, k, _RES] - shift
            absolute = abs(z)
            shape = math.tanh(z / 2)
        if right:
            imbalance -= (weight - p[j, k]) / (weight + p[j, k] + 1e-8)
            z = x[j, k, _RES] - shift
            absolute -= abs(z)
            shape -= math.tanh(z / 2)
        for t, delta in enumerate((imbalance, absolute, shape)):
            edge[pos + _ROOT + 1 + t] += delta * uniform
            edge[pos + _WIDTH + _ROOT + 1 + t] += delta * wt


@njit(cache=True, nogil=True)
def _project(g, x, valid, p, w, scale, beta, margins):
    n = len(g)
    out = np.zeros((n, len(scale)))
    edge = np.empty_like(scale)
    cos = np.empty((2, 2, 4))
    pair = 0
    for i in range(n):
        for j in range(i + 1, n):
            _edge(i, j, g, x, valid, p, w, cos, edge)
            raw = edge[0]
            for t in range(len(scale)):
                v = max(-8.0, min(8.0, edge[t] / scale[t]))
                out[i, t] += v
                out[j, t] -= v
                edge[t] = v
            if len(margins):
                correction = 0.0
                for t in range(len(scale)):
                    correction += edge[t] * beta[t]
                margins[pair] = raw + correction
                pair += 1
    return out / n


def _check_grid(ids, rows, off, obs, g):
    n = len(ids)
    if (
        ids.shape != (n,)
        or rows.shape != (n,)
        or off.shape != (n + 1,)
        or not ids.dtype == rows.dtype == off.dtype == np.int64
        or np.any(ids < 0)
        or np.any(rows < 0)
        or off[0] != 0
        or off[-1] != len(obs)
        or g.shape != (n, 4)
        or obs.shape != (len(obs), 16)
        or not obs.dtype == g.dtype == np.float32
        or not np.isfinite(g).all()
    ):
        raise ValueError("Invalid physical grid")
    size = np.diff(off)
    order = np.lexsort((rows, ids))
    left, right = order[:-1], order[1:]
    if np.any((size < 0) | (size > 48)) or np.any(
        (ids[left] == ids[right]) & ((rows[left] == rows[right]) | (size[left] != size[right]))
    ):
        raise ValueError("Require distinct scan and graph keys with aligned top-48 measurements")
    return order, np.r_[0, 1 + np.flatnonzero(ids[left] != ids[right]), n]


def basis(issuer, ids, rows, off, obs, global_scores, *, margins=None):
    """Project clipped coordinates, restoring input order for the node values.

    If supplied, fill margins in ascending (scan, left row, right row) order,
    one conditional edge per unordered pair, positive favoring the left row.
    """
    order, boundaries = _check_grid(ids, rows, off, obs, global_scores)
    if len(issuer.names) != len(_LAYOUT) or issuer.names[0] != "raw" or set(issuer.names) != set(_LAYOUT):
        raise ValueError("Wrong physical basis")
    if margins is None:
        margins = np.empty(0)
    else:
        n = np.diff(boundaries)
        if margins.dtype != np.float64 or margins.shape != ((n * (n - 1) // 2).sum(),):
            raise ValueError("Invalid edge storage")
    indices = np.asarray([issuer.names.index(name) for name in _LAYOUT])
    scale = issuer.scale[indices]
    beta = issuer.beta[indices]
    raw = np.empty(len(order))
    z = np.empty((len(order), len(indices)))
    first = 0
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        if start == end:
            continue
        take = order[start:end]
        length = off[take[0] + 1] - off[take[0]]
        g = global_scores[take].astype(float)
        a = obs[off[take, None] + np.arange(length)].astype(float)
        if (
            not np.isfinite(a).all()
            or np.any((a[..., 0] != 0) & (a[..., 0] != 1))
            or not np.array_equal(a[..., 6], a[..., 4] == 0)
            or np.any(a[..., 4] < 0)
            or np.any(a[..., 7] < 0)
            or not np.allclose(a[..., 7].max(axis=0), a[..., 7].min(axis=0), atol=1e-6, rtol=1e-5)
            or not np.all(a[..., 14:] == g[:, None, 1::-1])
        ):
            raise ValueError("Invalid physical observations or mixed scan axes")
        raw[take] = g[:, 0] - g[:, 0].mean()
        stop = first + len(take) * (len(take) - 1) // 2
        z[take[:, None], indices] = _project(g, *_prepare(a), scale, beta, margins[first:stop])
        first = stop
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite projection")
    return raw, z


def readout(issuer, raw, z):
    """Read the three signed physical arms in the same gauge."""
    return {
        "raw": raw,
        "conditional": raw + z @ issuer.beta,
        "shared": raw + z @ (issuer.beta * issuer.shared),
    }


def potentials(issuer, ids, rows, off, obs, global_scores):
    """Return float64 per-instance values, independently centered on each scan."""
    return readout(issuer, *basis(issuer, ids, rows, off, obs, global_scores))


def aggregate(v, slot_off, slot_instance):
    """Mean over measured acquisitions, NaN only for slots without evidence."""
    if (
        v.ndim != 1
        or not np.isfinite(v).all()
        or slot_off.ndim != 1
        or len(slot_off) == 0
        or slot_off[0] != 0
        or slot_off[-1] != len(slot_instance)
        or slot_instance.ndim != 1
        or not slot_off.dtype == slot_instance.dtype == np.int64
        or np.any(slot_instance < 0)
        or np.any(slot_instance >= len(v))
        or np.any(np.diff(slot_off) < 0)
    ):
        raise ValueError("Invalid slot assignment or nonfinite scores")
    size = np.diff(slot_off)
    keep = size > 0
    result = np.full(len(size), np.nan)
    if keep.any():
        result[keep] = np.add.reduceat(v[slot_instance], slot_off[:-1][keep]) / size[keep]
    return result
