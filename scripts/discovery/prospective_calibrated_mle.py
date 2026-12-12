"""Nonnegative conditional evidence scales with analytic calibration diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from scripts.discovery.prospective_frame import require

TERMS = ("native", "attributes", "physical")


def prepare(groups, target, terms):
    """Target-centered within-formula alternatives, using one contiguous segment per owner."""
    n, k = groups.shape
    require(
        target.shape == (n,)
        and target.dtype.kind in "iu"
        and np.all((target >= 0) & (target <= k))
        and len(terms) == 3
        and all(x.shape == groups.shape and np.isfinite(x).all() for x in terms),
        "invalid calibration inputs",
    )
    kept = np.flatnonzero(target < k)
    key = groups[kept, target[kept]]
    require(len(kept) > 0 and np.all(key >= 0), "missing positive")
    row, col = np.nonzero(groups[kept] == key[:, None])
    lengths = np.bincount(row)
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    owners = kept[row]
    matrix = np.column_stack(
        [x[owners, col].astype(float) - x[owners, target[owners]].astype(float) for x in terms]
    )
    require((lengths >= 1).all() and np.isfinite(matrix).all(), "bad conditional alternatives")
    return matrix, offsets, row, kept


def cost(matrix, offsets, index, beta):
    logits = matrix @ beta
    mass = np.logaddexp.reduceat(logits, offsets)
    probability = np.exp(logits - mass[index])
    grad = (probability @ matrix) / len(mass)
    return mass.mean(), grad, probability


def estimate(family, prepared, dim):
    """Return fitted scales, clustered errors, training diagnostic and projected gradient."""
    x, offsets, row, kept = prepared
    require(dim in (1, 3), "expected a single or triple correction")

    def full(beta):
        return np.r_[beta, np.ones(3 - dim)]

    def fun(beta):
        value, grad, _ = cost(x, offsets, row, full(beta))
        return value, grad[:dim]

    fit = minimize(
        fun,
        np.ones(dim),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * dim,
        options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 150},
    )
    beta = full(fit.x)
    value, gradient, p = cost(x, offsets, row, beta)
    residual = np.where(fit.x > 0, gradient[:dim], np.minimum(0, gradient[:dim]))
    require(
        fit.success and np.max(np.abs(residual)) < 1e-6 and np.isfinite(beta).all(), "unstable calibration"
    )
    features = x[:, :dim]
    expected = features * p[:, None]
    score = np.add.reduceat(expected, offsets, axis=0)
    information = expected.T @ features - score.T @ score
    require(np.linalg.eigvalsh(information).min() > 1e-6, "unidentified calibration")
    groups = np.unique(family[kept], return_inverse=True)[1]
    cluster = np.column_stack([np.bincount(groups, v) for v in score.T])
    influence = np.linalg.solve(information, cluster.T)
    se = np.linalg.norm(influence, axis=1)
    return dict(
        settings=dict(zip(TERMS, beta.tolist(), strict=True)),
        se=dict(zip(TERMS[:dim], se.tolist(), strict=True)),
        gradient=residual.tolist(),
        nll=float(value),
        families=len(cluster),
        iterations=int(fit.nit),
    )
