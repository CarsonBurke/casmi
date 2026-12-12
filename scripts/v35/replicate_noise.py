"""Train ion error scales on recurring peaks, score only a single observation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from casmi.eval.replay import require

ARMS = ("flat", "within", "total")


def observed(obs):
    """Candidate-symmetric reliability evidence on measured, bilaterally supported ions."""
    require(obs.ndim == 3 and obs.shape[1:] == (2, 16), "bad physical channel axes")
    valid = ((obs[:, :, 0] == 1) & (obs[:, :, 4] > 0) & (obs[:, :, 6] == 0) & (obs[:, :, 7] > 0)).all(1)
    return valid


def moments(obs):
    """Log-intensity residual under each hypothesis and symmetric variance features."""
    require(observed(obs).all(), "unmatched peak passed as a detected ion")
    v = obs.astype(float, copy=False)
    w = np.log(v[:, :, 7].mean(1))
    p = v[:, :, 5]
    phi = np.column_stack(
        (w, p.mean(1), abs(p[:, 0] - p[:, 1]), v[:, :, 1].min(1), v[:, :, 12].mean(1), v[:, :, 13].mean(1))
    )
    require(np.isfinite(phi).all(), "nonfinite ion features")
    return w[:, None] - p, phi


def recurrence(obs, scan, side, links):
    """Centered residuals on matched ions, each owner carrying one unit of weight."""
    owner, left, right = links.T
    valid = observed(obs)
    keep = valid[left] & valid[right]
    rows = np.flatnonzero(keep)
    left, right, owner = left[rows], right[rows], owner[rows]
    require(
        np.array_equal(side[owner], side[owner].astype(int))
        and np.isin(side[owner], (0, 1)).all()
        and (scan[left] < scan[right]).all(),
        "invalid owner direction or acquisition order",
    )
    # Scan IDs are local to this call. The matching routine never crosses series.
    _, edge, count = np.unique(
        scan[left] * (len(scan) + 1) + scan[right], return_inverse=True, return_counts=True
    )
    enough = count[edge] >= 2
    owner, left, right, edge = (a[enough] for a in (owner, left, right, edge))
    exposure = np.bincount(owner)
    weights = 1.0 / exposure[owner]
    z = []
    for picks in (left, right):
        residual, phi = moments(obs[picks])
        r = residual[np.arange(len(picks)), side[owner]]
        mean = np.bincount(edge, weights=r, minlength=len(count)) / count
        v = (r - mean[edge]) * np.sqrt(count[edge] / (count[edge] - 1))
        z.append((phi, v))
    (x1, u), (x2, v) = z
    within = 0.5 * (u - v) ** 2
    return np.vstack((x1, x2)), np.column_stack(
        (np.tile(within, 2), np.r_[u * u, v * v], np.tile(weights * 0.5, 2))
    )


def objective(beta, design, target, weights):
    eta = design @ beta
    scaled = target * np.exp(-eta)
    penalty = beta.copy()
    penalty[0] = 0.0
    return (
        float(0.5 * (weights @ (eta + scaled) + penalty @ penalty)),
        0.5 * (design.T @ (weights * (1 - scaled))) + penalty,
    )


def fit(phi, outcomes):
    """Weighted Gaussian scale risk. W uses the linked pair, T the endpoint itself."""
    require(
        len(phi) > 0
        and outcomes.shape == (len(phi), 3)
        and np.isfinite(outcomes).all()
        and (outcomes[:, :2] >= 0).all()
        and (outcomes[:, 2] > 0).all(),
        "invalid linked observations",
    )
    w = outcomes[:, 2]
    center = np.average(phi, weights=w, axis=0)
    scale = np.sqrt(np.average((phi - center) ** 2, weights=w, axis=0))
    scale[scale < 1e-10] = 1
    x = np.column_stack((np.ones(len(phi)), (phi - center) / scale))
    result = {}
    for key, y in zip(("within", "total"), outcomes[:, :2].T, strict=True):
        baseline = float(np.average(y, weights=w))
        require(baseline > 0, "no residual variation")
        opt = minimize(
            objective,
            np.r_[np.log(baseline), np.zeros(phi.shape[1])],
            args=(x, y, w),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-6},
        )
        require(opt.success and np.isfinite(opt.x).all(), f"{key} variance optimization failed")
        coef = opt.x[1:] / scale
        result[key] = dict(
            constant=baseline,
            coefficients=coef.tolist(),
            intercept=float(opt.x[0] - center @ coef),
            iterations=int(opt.nit),
        )
    return result


def variances(phi, model):
    out = {}
    for name in ("within", "total"):
        part = model[name]
        out[name] = np.exp(part["intercept"] + phi @ part["coefficients"])
        require((out[name] > 0).all() and np.isfinite(out[name]).all(), "invalid ion variance")
    return out


def report(phi, outcomes, model):
    """W+P=T under identical endpoint weighting, inclusive of model misspecification."""
    w = outcomes[:, 2]
    require(len(w) > 0, "no recurring support")
    predictions = variances(phi, model)
    result = dict(links=len(w) // 2, owners=round(float(w.sum())))
    for name, y in zip(("within", "total"), outcomes[:, :2].T, strict=True):
        baseline = model[name]["constant"]
        v = predictions[name]

        def avg(x):
            return float(np.average(x, weights=w))

        result[name] = dict(
            observed=avg(y),
            predicted=avg(v),
            observed_over_predicted=avg(y / v),
            risk_gain=0.5 * avg(np.log(baseline / v) + y / baseline - y / v),
        )
    result["persistent"] = result["total"]["observed"] - result["within"]["observed"]
    return result


def shape(index, residual, variance, n):
    """Profile one unpenalized location per hypothesis, retaining relative intensity only."""
    require(
        variance.shape == index.shape
        and residual.shape == (len(index), 2)
        and (variance > 0).all()
        and np.isfinite(variance).all()
        and (index >= 0).all()
        and (index < n).all(),
        "invalid bilateral evidence",
    )

    def total(a):
        return np.bincount(index, weights=a, minlength=n).astype(float, copy=False)

    h = 1.0 / variance
    norm = total(h)

    def center(v):
        mu = np.divide(total(h * v), norm, out=np.zeros(n), where=norm > 0)
        return v - mu[index]

    d = center(residual[:, 1] - residual[:, 0])
    m = center(residual.mean(1))
    info = total(h * d * d)
    signed = total(h * d * m)
    # A solitary peak or constant shape has no information after profiling.
    valid = (np.bincount(index, minlength=n) >= 2) & (info > 1e-20)
    info = np.where(valid, info, 0)
    signed = np.where(valid, signed, 0)
    sd = np.sqrt(info)
    z = np.divide(signed, sd, out=np.zeros(n), where=valid)
    confidence = 2 * ndtr(sd / 2) - 1
    return signed, z, confidence


def scores(obs, off, model):
    live = observed(obs)
    residual, phi = moments(obs[live])
    index = np.repeat(np.arange(len(off) - 1), np.diff(off))[live]
    v = variances(phi, model)
    v["flat"] = np.full(len(phi), model["total"]["constant"])
    v["total"] = np.maximum(v["total"], v["within"])
    return {k: shape(index, residual, v[k], len(off) - 1) for k in ARMS}


def design(frozen, shape_stats=None):
    if shape_stats is None:
        return ("raw",), frozen[:, None]
    _, z, c = shape_stats
    return ("raw", "shape", "resolved_anchor", "resolved_shape"), np.column_stack(
        (frozen, z, c * frozen, c * z)
    )
