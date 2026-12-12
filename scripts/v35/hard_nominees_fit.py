"""Fit complete-choice assessment under independently measured ambiguity shifts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import hadamard
from scipy.optimize import minimize

from casmi.usage import process
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_fit as fit
from scripts.v34.nomination_model import sha as digest
from scripts.v34.slate_physics import require
from scripts.v35 import choices
from scripts.v35 import hard_nominees as issuer

TARGET_MIX = 0.80
# Every nonconstant column is balanced and distinct columns are orthogonal.
CONTRASTS = hadamard(64, dtype=float)[:, 1:49]


def probabilities(start, scores):
    """Exact chance of a rounded gap <=1 with the raw winner and up to three uniform rivals."""
    require(
        scores.ndim in (1, 2)
        and np.isfinite(scores).all()
        and start[0] == 0
        and start[-1] == len(scores)
        and np.diff(start).min() >= 2,
        "invalid probability axis",
    )
    width = np.diff(start)
    milli = np.rint(scores.astype(float, copy=False) * 1000)
    top = np.maximum.reduceat(milli, start[:-1], axis=0)
    weak = milli < np.repeat(top - 1000, width, axis=0)
    n = np.add.reduceat(weak, start[:-1], axis=0)
    k = width.reshape((len(width),) + (1,) * (n.ndim - 1))
    clear = np.divide(
        n * (n - 1) * (n - 2),
        (k - 1) * (k - 2) * (k - 3),
        out=(n == k - 1).astype(float),
        where=k >= 4,
    )
    return 1 - clear


def perturbations(start, off, obs):
    """Convolve measured intensity ranks with orthogonal sign patterns in one bounded block."""
    weight = issuer.shared_weights(start, off, obs).astype(float)
    if not len(weight):
        return np.zeros((start[-1], len(CONTRASTS)))
    slot = np.repeat(np.arange(start[-1]), np.diff(off))
    scan = np.repeat(np.arange(len(start) - 1), np.diff(start))[slot]
    rounded = np.rint(weight * 1e6)
    order = np.lexsort((-rounded, scan))
    new_scan = np.r_[True, np.diff(scan[order]) != 0]
    rank = np.cumsum(new_scan | np.r_[True, np.diff(rounded[order]) != 0])
    by_weight = np.empty_like(rank)
    by_weight[order] = rank - np.maximum.accumulate(rank * new_scan)
    # Identical rank vectors across the slate guarantee that rival scores see
    # the same signs for every measured peak. Keep unreported peaks fixed.
    dots = np.bincount(slot * 48 + by_weight, weights=weight * obs[:, 3], minlength=start[-1] * 48)
    return 0.5 * (dots.reshape(-1, 48) @ CONTRASTS.T)


def ambiguity(start, off, obs, raw):
    """Compute all treatment covariates before targets are supplied to the loss."""
    width = np.diff(start)
    p = probabilities(start, raw)
    stable = np.empty_like(p)
    for i in range(0, len(width), 512):
        j = min(i + 512, len(width))
        a, b = start[i], start[j]
        local = start[i : j + 1] - a
        shifts = perturbations(local, off[a : b + 1] - off[a], obs[off[a] : off[b]])
        stable[i:j] = probabilities(local, raw[a:b, None] + shifts).mean(1)
    milli = np.rint(raw * 1000)
    owner = np.repeat(np.arange(len(width)), width)
    order = np.lexsort((-milli, owner))
    leaders = milli[order[start[:-1]]]
    runner = milli[order[start[:-1] + 1]]
    return p, stable, leaders - runner <= 1000, milli < runner[owner]


def weights(width, p, stable):
    """Preserve total probability and the binary/multiway mix for every objective."""
    require(
        width.shape == p.shape == stable.shape and ((width == 2) | (width >= 4)).all(),
        "invalid tilt strata",
    )
    arms = {k: np.ones_like(p, dtype=float) for k in issuer.ARMS}
    rng = np.random.default_rng(3718)
    for mask in (width == 2, width >= 4):
        if not mask.any():
            continue
        for key, event in (("gap", p), ("stable", stable)):
            x = event[mask]
            require(
                ((x >= 0) & (x <= 1)).all() and 0 < x.mean() < 1,
                "no overlap for ambiguity tilt",
            )
            arms[key][mask] = TARGET_MIX * x / x.mean() + (1 - TARGET_MIX) * (1 - x) / (1 - x.mean())
        arms["placebo"][mask] = rng.permutation(arms["stable"][mask])
    arms["censored"] = arms["stable"]
    return arms


@dataclass(frozen=True)
class Tail:
    rows: np.ndarray
    slots: np.ndarray
    groups: fit.Choice

    @classmethod
    def make(cls, slate, tail):
        """Only rows whose answer is outside the observed set need the marginal loss."""
        missing = tail[slate.target] & (slate.total(tail) > 1)
        if not missing.any():
            return None
        rows = np.flatnonzero(missing)
        slots = np.flatnonzero(tail & missing[slate.owner])
        counts = slate.total(tail)[rows]
        groups = fit.Choice.make(np.r_[0, counts.cumsum()], np.searchsorted(slots, slate.target[rows]))
        return cls(rows, slots, groups)


def objective(beta, raw, matrix, slate, weight, tail):
    """A tail answer reveals the tail event only. Subtract its conditional NLL exactly."""
    values = raw + matrix @ beta
    grad, cost = slate.softmax(values)
    grad[slate.target] -= 1
    if tail is not None:
        conditional, tail_cost = tail.groups.softmax(values[tail.slots])
        conditional[tail.groups.target] -= 1
        grad[tail.slots] -= conditional
        cost[tail.rows] -= tail_cost
    grad *= weight[slate.owner]
    return (
        float(weight @ cost + 0.5 * fit.RIDGE * (beta @ beta)),
        matrix.T @ grad + fit.RIDGE * beta,
    )


def summary(weight, p, stable, hard, tail_answer):
    w = weight / weight.sum()
    return dict(
        n=len(w),
        ess=float(1 / (w @ w)),
        gap=float(w @ p),
        stable=float(w @ stable),
        hard=float(w @ hard),
        tail=float(w @ tail_answer),
        mean=float(weight.mean()),
        max=float(weight.max()),
    )


def run():
    if issuer.FIT.exists():
        raise FileExistsError(issuer.FIT)
    grid = issuer.provenance.FIT
    d = choices.fit(uniform=True, grid_sha=grid)
    start, off, obs, g = (d[k] for k in ("start", "ion_off", "obs", "global"))
    raw = g[:, 0].astype(float)
    width = np.diff(start)
    p, stable, hard, tail = ambiguity(start, off, obs, raw)
    treatments = weights(width, p, stable)
    matrix, scale = fit.training_design(issuer.features(start, off, obs, g), start)
    slate = fit.Choice.make(start, start[:-1] + d["target"])
    tail_answer = tail[slate.target]
    tail_loss = Tail.make(slate, tail)
    del d, obs
    print("built measurements", process(), flush=True)
    stats = {}
    coefficients = {}
    for key, w in treatments.items():
        result = minimize(
            objective,
            np.zeros(matrix.shape[1]),
            args=(raw, matrix, slate, w, tail_loss if key == "censored" else None),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-10, "maxiter": 500, "maxcor": 20},
        )
        require(result.success and np.isfinite(result.x).all(), f"failed {key} fit {result.message}")
        coefficients[key] = result.x.tolist()
        stats[key] = dict(
            cost=float(result.fun),
            max_gradient=float(abs(result.jac).max()),
            iterations=int(result.nit),
            by_width={
                name: summary(w[m], p[m], stable[m], hard[m], tail_answer[m])
                for name, m in (("binary", width == 2), ("multi", width >= 4))
            },
        )
        print(key, result.nit, round(result.fun, 4), process(), flush=True)
    issuer.ROOT.mkdir(exist_ok=True)
    sha = publish(
        issuer.FIT,
        dict(
            schema=issuer.SCHEMA,
            grid_sha=grid,
            fit_role="fit",
            model=issuer.slates.MODEL,
            allow_promotion=False,
            issuer=digest(issuer.__file__),
            features=digest(issuer.base.__file__),
            code=digest(__file__),
            objective=digest(fit.__file__),
            input=digest(choices.__file__),
            arms=list(issuer.ARMS),
            target_mix=TARGET_MIX,
            scale=scale.tolist(),
            weights=coefficients,
            diagnostics=stats,
        ),
    )
    issuer.load(issuer.FIT, sha)
    print(issuer.FIT, sha)


if __name__ == "__main__":
    run()
