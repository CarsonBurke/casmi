"""Case-control likelihood ratios from an omission experiment on measured competitors."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp


def permitted(source_family, source_groups, target_family, target_groups):
    if len(source_family) != len(source_groups) or len(target_family) != len(target_groups):
        raise ValueError("invalid roster")
    active = np.unique(target_groups[target_groups >= 0])
    shared = np.isin(source_groups, active).any(1)
    return ~np.isin(source_family, target_family) & ~shared


def normalized(z):
    if z.ndim != 2 or np.isnan(z).any() or np.isposinf(z).any():
        raise ValueError("inadmissible scores")
    offsets = logsumexp(z, axis=1, keepdims=True)
    return z - np.where(np.isfinite(offsets), offsets, 0.0)


@dataclass(frozen=True)
class Model:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    adjustment: float
    coverage: float
    effective: float

    def ratio(self, x):
        return self.weight[0] - self.adjustment + ((x - self.center) / self.scale) @ self.weight[1:]


def fit(pos, neg, p, q, owners):
    """Estimate log p(x | recoverable omission) / p(x | ordinary issued H rival).

    Posterior weights p sum to at most one per acquisition. Missing omission
    weight stays in the null event. Negative mass q is normalized separately.
    """
    if (
        len(p) != len(pos)
        or len(q) != len(neg)
        or len(pos) == 0
        or len(neg) == 0
        or not 0 < p.sum() <= owners + 1e-7
        or not 0 < q.sum() <= owners + 1e-7
        or np.any(p < 0)
        or np.any(q < 0)
    ):
        raise ValueError("invalid omissions")
    coverage = p.sum() / owners
    x = np.concatenate((pos, neg)).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite training feature")
    p, q = p / p.sum(), q / q.sum()
    n = min(float(owners), 1 / (p @ p), 1 / (q @ q))
    weights = np.r_[p, q]
    center = (weights @ x) * 0.5
    x -= center
    scale = np.sqrt((weights @ (x * x)) * 0.5)
    scale[scale < 1e-6] = 1.0
    x /= scale
    design = np.column_stack([np.ones(len(x)), x])
    target = np.arange(len(x)) < len(p)
    weights *= n

    def objective(b):
        z = design @ b
        loss = weights @ (np.logaddexp(0.0, z) - target * z)
        grad = design.T @ (weights * (expit(z) - target))
        return loss + 0.5 * (b @ b), grad + b

    solution = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=220, ftol=1e-11, gtol=1e-7),
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    # Normalize on the fitted null. A stronger generic proposal bias should
    # alter neither the prior probability of novelty nor the available mass.
    correction = logsumexp(design[len(p) :] @ solution.x, b=q)
    return Model(center, scale, solution.x, float(correction), float(coverage), n)


def price(model, inputs, db, h):
    """Return prices relative to even prior odds, source-only shift, and critical prevalence."""
    live = np.isfinite(h)
    if inputs.shape[:2] != h.shape or len(db) != len(h) or np.any(live.any(1) & ~np.isfinite(db).any(1)):
        raise ValueError("unanchored new structure")
    q = normalized(h)
    delta = np.zeros_like(q)
    delta[live] = model.ratio(inputs[live])
    available = np.log(model.coverage) + logsumexp(db, axis=1)
    z = q + delta + available[:, None]
    source = q + logsumexp(z, axis=1, keepdims=True)
    rows = live.any(1)
    threshold = np.ones(len(db))
    threshold[rows] = expit(db[rows].max(1) - z[rows].max(1))
    return z, source, threshold


def survival(threshold, low, high):
    """Fraction of a uniform log-odds prior yielding a first-place H decision."""
    if np.any((threshold < 0) | (threshold > 1)) or not 0 < low < high < 1:
        raise ValueError("invalid competition threshold")
    a, b = logit([low, high])
    return (b - logit(np.clip(threshold, low, high))) / (b - a)
