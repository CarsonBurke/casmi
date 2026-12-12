"""Marginal value of letting an opposing structure pass a retained competing truth."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi import metric


def steps(own, correct, rivals):
    """Thresholds on an additive price shift and exact RR@25 / first losses."""
    if not np.isfinite(own).all() or not np.isfinite(rivals).all() or not 0 <= correct < len(own):
        raise ValueError("unpriced crossing")
    y = own[correct]
    above, tie = metric.place(own, y)
    order = np.sort(rivals)[::-1][: metric.MAX_RANK]
    higher = above.sum() + np.arange(len(order) + 1)
    equal = tie.sum() - 1
    rr = metric.expected_rr(higher, equal)
    first = (higher == 0) / (1 + equal)
    return order - y, rr[:-1] - rr[1:], first[:-1] - first[1:]


def events(db, h, dt, ht):
    if db.shape != dt.shape or h.shape != ht.shape or len(h) != len(db):
        raise ValueError("misaligned menus")
    rows = []
    for i in range(len(db)):
        a, b = np.isfinite(db[i]), np.isfinite(h[i])
        left = np.flatnonzero(dt[i, a])
        right = np.flatnonzero(ht[i, b])
        if len(left) + len(right) > 1:
            raise ValueError("unresolved aliases")
        if len(right):
            threshold, rr, first = steps(h[i, b], right[0], db[i, a])
        elif len(left):
            threshold, rr, first = steps(db[i, a], left[0], h[i, b])
            threshold = -threshold
        else:
            continue
        for y, u, v in zip(threshold, rr, first, strict=True):
            if u > 0 or v > 0:
                rows.append((i, bool(len(right)), y, u, v))
    return np.array(
        rows, dtype=[("owner", "i4"), ("h", "?"), ("threshold", "f8"), ("rr", "f8"), ("first", "f8")]
    )


def evaluate(features, rows, fit, test, c3, prevalence, reward="rr"):
    """Return held shifts only. No parameters from this exposed diagnostic are exported."""
    if (
        not 0 < prevalence < 1
        or np.any(fit & test)
        or not np.isfinite(features).all()
        or reward not in ("rr", "first")
    ):
        raise ValueError("invalid development contrast")
    n = len(features)
    pos = int((fit & c3).sum())
    neg = int((fit & ~c3).sum())
    if not pos or not neg:
        raise ValueError("missing population")
    prior = np.where(c3, prevalence / pos, (1 - prevalence) / neg)
    events = rows[fit[rows["owner"]] & (rows[reward] > 0)]
    key = events["owner"]
    weight = events[reward] * prior[key]
    totals = np.bincount(key, weight, minlength=n)
    n_eff = totals.sum() ** 2 / (totals @ totals)
    weight *= n_eff / weight.sum()
    x = features.astype(float)
    if x.shape[1]:
        center = x[fit].mean(0)
        scale = x[fit].std(0)
        x = (x - center) / np.where(scale > 1e-6, scale, 1.0)
    design = np.column_stack([np.ones(n), x])
    target = events["h"]
    if not (target.any() and (~target).any()):
        raise ValueError("only one outcome source")

    def objective(b):
        z = (design @ b)[key] - events["threshold"]
        v = weight @ (np.logaddexp(0.0, z) - target * z)
        d = design.T @ np.bincount(key, weight * (expit(z) - target), minlength=n)
        d[1:] += 4 * b[1:]
        return v + 2 * (b[1:] @ b[1:]), d

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=200, gtol=1e-7, ftol=1e-11),
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return design[test] @ result.x
