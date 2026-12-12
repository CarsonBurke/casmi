"""Conditional ordering of generated alternatives by evidence shared on each edge.

The policy reads the frozen transformed Direct observations, never fitted
Direct prices or a target rank. Build all edges before binding training labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from scripts.discovery.direct_issue import DIRECT

CANONICAL = ("native", "free", "prior")
LIKELIHOOD = tuple(s + tail for s in CANONICAL for tail in ("", "_token"))
SHARED = (*DIRECT[6:10], "search_rank", "search_gap", *DIRECT[10:13], "nomination_rank")
COLUMNS = (*DIRECT, *LIKELIHOOD, *SHARED)
MODELS = {
    "raw": slice(0, 16),
    "raw_plus": slice(0, 22),
    "shared": slice(22, None),
    "rival": slice(16, None),
}


@dataclass(frozen=True)
class Edges:
    start: np.ndarray
    owner: np.ndarray
    generated: np.ndarray
    left: np.ndarray
    right: np.ndarray
    x: np.ndarray


def design(start, generated, direct, tape):
    """Upper triangle of each actual generated slate, with no padding or guessed scores."""
    start, generated, direct = map(np.asarray, (start, generated, direct))
    n = len(generated)
    require(
        generated.shape == (n,)
        and generated.dtype == bool
        and start.dtype.kind in "iu"
        and start.ndim == 1
        and len(start)
        and start[0] == 0
        and start[-1] < n
        and (start[1:] > start[:-1]).all()
        and direct.shape == (n, 16)
        and direct.dtype.kind == "f"
        and np.isfinite(direct).all(),
        "invalid Direct observations",
    )
    start = start.astype(np.int64, copy=False)
    owner = np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))
    writer_only, shared = direct[:, 2], direct[:, 4]
    require(
        np.isin(writer_only, [0, 1]).all()
        and np.isin(shared, [0, 1]).all()
        and (writer_only + shared <= 1).all()
        and generated[writer_only == 1].all(),
        "invalid nomination",
    )
    length = np.asarray(tape["length"])
    require(length.shape == (n,) and length.dtype.kind in "iu" and (length >= 0).all(), "invalid lengths")
    live = length > 0

    # For each generated slot, enumerate only later rivals of this owner.
    idx = np.flatnonzero(generated)
    count = np.bincount(owner[idx], minlength=len(start))
    degree = count.cumsum()[owner[idx]] - np.arange(1, len(idx) + 1)
    total = degree.cumsum()
    left = np.repeat(idx, degree)
    pos = np.repeat(np.arange(len(idx)) + 1 - (total - degree), degree) + np.arange(len(left))
    right = idx[pos]
    require((left < right).all() and np.array_equal(owner[left], owner[right]), "crossed owners")

    x = np.empty((len(left), len(COLUMNS)))
    np.subtract(direct[left], direct[right], out=x[:, :16])
    jointly = live[left] & live[right]
    for j, name in enumerate(CANONICAL):
        v = np.asarray(tape[name], dtype=float)
        require(
            v.shape == (n,)
            and np.isfinite(v[live]).all()
            and (v[live] <= 0).all()
            and np.isnan(v[~live]).all(),
            "invalid canonical likelihood",
        )
        token = v / np.maximum(length, 1)
        for col, score, scale in ((16 + 2 * j, v, 1.0), (17 + 2 * j, token, 0.05)):
            delta = np.where(jointly, score[left] - score[right], 0.0)
            x[:, col] = 0.5 * np.arcsinh(delta / scale)

    searched = (writer_only[left] == 0) & (writer_only[right] == 0)
    written = writer_only + shared == 1
    x[:, 22:26] = x[:, 6:10]
    x[:, 26:31] = x[:, [0, 1, 10, 11, 12]] * searched[:, None]
    x[:, 31] = (x[:, 3] + x[:, 5]) * (written[left] & written[right])
    require(np.isfinite(x).all(), "nonfinite comparison")
    return Edges(start, owner, generated, left, right, x)


def log_strength(n, left, right, margin):
    """Log of 1/sum_j exp(-m_ij). Self contributes one and has no parameters."""
    den = np.zeros(n)
    np.logaddexp.at(den, left, -margin)
    np.logaddexp.at(den, right, margin)
    return -den


def objective(beta, oriented, first, index):
    """Convex list loss. The self edge is implicit and contributes zero gradient."""
    s = -(oriented @ beta)
    peak = np.maximum(0, np.maximum.reduceat(s, first))
    z = np.exp(s - peak[index])
    denom = np.add.reduceat(z, first) + np.exp(-peak)
    loss = (peak + np.log(denom)).sum() + 0.5 * (beta @ beta)
    grad = beta - oriented.T @ (z / denom[index])
    return loss, grad


def fit(x, first, name):
    """x contains truth-oriented comparisons on training owners only."""
    from scipy.optimize import minimize

    arm = MODELS[name]
    labels = COLUMNS[arm]
    if name in ("raw", "raw_plus"):
        lower = {0: 0.001, 1: 0.0, 3: 0.0, 5: 0.0}
    else:
        lower = {i: 0.0 for i, k in enumerate(labels) if k not in DIRECT[10:13]}
    oriented = np.ascontiguousarray(x[:, arm])
    index = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(x)]))
    bounds = [(None if k.startswith("prior") else lower.get(i), None) for i, k in enumerate(labels)]
    for i, key in enumerate(labels):
        if key in LIKELIHOOD[:4]:
            bounds[i] = (0.0, None)
    result = minimize(
        objective,
        np.zeros(len(labels)),
        args=(oriented, first, index),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"ftol": 1e-12},
    )
    require(result.success and np.isfinite(result.x).all(), f"failed conditional fit: {result.message}")
    return result.x


def crossfit(edges, truth, family, axis, active, fallback):
    """Project each outer fit onto the held comparisons once.

    D supplies a deterministic backup in folds with no supervised contests.
    It never enters a fit. Owner and family labels are only used for splitting.
    """
    start, owner = edges.start, edges.owner
    require(
        axis.shape == family.shape == active.shape == start.shape
        and active.dtype == bool
        and active.any()
        and truth.dtype == bool
        and truth.shape == owner.shape == fallback.shape
        and np.isfinite(fallback).all()
        and (np.add.reduceat(truth.astype(int), start) <= 1).all(),
        "invalid receiving population",
    )
    left, right = edges.left, edges.right
    queries = owner[left]
    count = np.add.reduceat(edges.generated.astype(int), start)
    output = {k: fallback.astype(float, copy=True) for k in MODELS}
    report = {}
    for label in np.unique(axis[active]):
        held = active & (axis == label)
        train = active & ~np.isin(family, family[held])
        require(not (held & train).any(), "held intersection")
        observed = np.flatnonzero(train[queries] & (truth[left] | truth[right]))
        # A pair with truth on its right contributes the reverse comparison.
        x = edges.x[observed]
        x[truth[right[observed]]] *= -1
        first = np.flatnonzero(np.r_[True, np.diff(queries[observed]) != 0]) if len(x) else np.empty(0, int)
        fit_rows = queries[observed[first]]
        selected = np.flatnonzero(held[queries])
        weights, drift = {}, {}
        if len(first):
            require(np.array_equal(np.diff(np.r_[first, len(x)]), count[fit_rows] - 1), "missing rival")
            full = np.zeros((len(COLUMNS), len(MODELS)))
            for j, (name, arm) in enumerate(MODELS.items()):
                beta = fit(x, first, name)
                weights[name] = dict(zip(COLUMNS[arm], beta.tolist(), strict=True))
                full[arm, j] = beta
            margins = edges.x[selected] @ full
            evaluate = held & (count >= 2)
            for j, name in enumerate(MODELS):
                z = log_strength(len(owner), left[selected], right[selected], margins[:, j])
                residual = 1.0 - np.add.reduceat(np.exp(z) * edges.generated, start)[evaluate]
                require(np.isfinite(z).all() and (residual >= -1.0e-11).all(), "inconsistent strengths")
                if name == "raw":
                    require((abs(residual) < 1.0e-11).all(), "integrable odds lost mass")
                drift[name] = dict(
                    choices=len(residual),
                    mean=float(residual.mean()) if len(residual) else None,
                    max=float(residual.max()) if len(residual) else None,
                )
                rows = held[owner] & edges.generated
                output[name][rows] = z[rows]
        report[str(label)] = dict(
            train=int(train.sum()),
            test=int(held.sum()),
            purged=int((active & ~held & ~train).sum()),
            fitted=len(first),
            fitted_families=len(np.unique(family[fit_rows])),
            comparisons=len(observed),
            evaluated=len(selected),
            weights=weights,
            residual=drift,
        )
    return output, report
