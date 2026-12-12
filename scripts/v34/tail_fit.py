"""Paired CE vs expected RR@25 on the signed nomination training role only."""

import hashlib
import json
import math

import numpy as np
import polars as pl
from numba import njit
from scipy.optimize import minimize

from casmi.metric import expected_rr, place
from casmi.usage import Scope, process
from scripts.v34 import nomination_grid as grid
from scripts.v34.nomination_fit import RIDGE, Choice, choice_loss, training_design
from scripts.v34.slate_physics import require

RECEIPT = "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c"
TIME = np.exp(np.arange(-90, 16) / 5)
MASS = TIME * np.exp(-TIME)
MASS /= MASS.sum()


@njit
def rr_cost(z, start, target):
    """Sum of 1 - expected_rr25 and gradient, absolute truth indices, CSR with sentinel."""
    width = np.diff(start).max()
    value = np.zeros((width, 26))
    behind = np.empty(width)
    rate = np.empty(width)
    adj = np.empty(26)
    grad = np.zeros_like(z)
    cost = 0.0
    for q, y in enumerate(target):
        a, b = start[q], start[q + 1]
        n = b - a - 1
        if n == 1:
            other = a + b - 1 - y
            p = 1 / (1 + math.exp(z[y] - z[other]))
            cost += 0.5 * p
            grad[other] = 0.5 * p * (1 - p)
            grad[y] = -grad[other]
            continue

        # Row i is remaining reward after processing i rivals. Rank 26 stays zero.
        for r in range(25):
            value[0, r] = 1 / (r + 1)
        for i in range(n):
            j = a + i + (a + i >= y)
            rate[i] = math.exp(min(23.0, z[j] - z[y]))
        for t, weight in zip(TIME, MASS):  # noqa: B905 - Numba lacks strict zip
            for i in range(n):
                p = math.exp(-t * rate[i])
                behind[i] = p
                for r in range(min(25, n - i)):
                    value[i + 1, r] = p * value[i, r] + (1 - p) * value[i, r + 1]
            cost += weight * (1 - value[n, 0])

            # Reverse each insertion. A rival increases cost in proportion
            # to the expected adjacent-rank drop with that rival deleted.
            adj[:] = 0
            adj[0] = weight
            for i in range(n - 1, -1, -1):
                p = behind[i]
                drop = 0.0
                for r in range(min(25, n - i) - 1, -1, -1):
                    drop += adj[r] * (value[i, r] - value[i, r + 1])
                    adj[r + 1] += adj[r] * (1 - p)
                    adj[r] *= p
                j = a + i + (a + i >= y)
                g = drop * t * rate[i] * p
                grad[j] += g
                grad[y] -= g
    return cost, grad


def training():
    """Authenticate fit geometry, reading only the two global score matrices and slot map."""
    meta = grid.receipt(grid.ROOT, RECEIPT)
    require(
        meta["schema"] == grid.SCHEMA
        and meta["training"] == grid.TRAINING
        and meta["role"] == "fit"
        and meta["allow_promotion"] is False
        and tuple(meta["global_channels"]) == grid.GLOBAL
        and meta["forward"] == grid.FORWARD,
        "wrong fit grid",
    )
    pairs, d = grid.training()
    for key in ("start", "candidate", "original", "scans", "rows"):
        require(hashlib.sha256(d[key].tobytes()).hexdigest() == meta["arrays"][key], "changed " + key)
    parent = grid.receipt(grid.PAIRED, grid.TRAINING)
    old = grid.tape._arrays(grid.PAIRED, parent, ("global",))["global"]
    extra = grid.tape._arrays(grid.ROOT, meta, ("position", "global"))
    pos, _ = grid.additional(d, meta["graph_first"])
    require(np.array_equal(pos, extra["position"]), "incorrect incremental slots")
    owner, candidate = d["owner"], d["candidate"]
    original = owner // 2 == candidate // 2
    x = np.empty((len(owner), len(grid.GLOBAL)))
    x[pos] = extra["global"]
    x[original] = old[d["original"][owner[original]], candidate[original] % 2]
    require(np.isfinite(x).all(), "invalid global features")
    fold = np.repeat(pairs["fold"].to_numpy(), 2)
    require(set(fold) == {1, 2, 3, 4}, "wrong folds")
    for key in ("component", "formula", "cell"):
        require(pairs.group_by(key).agg(pl.col("fold").n_unique())["fold"].max() == 1, key + " leakage")
    return d["start"], candidate == owner, x, fold, np.repeat(pairs["component"].to_numpy(), 2)


def fit(start, slate, raw, matrix, rr):
    def objective(beta):
        z = raw + matrix @ beta
        if rr:
            cost, grad = rr_cost(z, start, slate.target)
            cost *= 4
            grad *= 4
        else:
            cost, grad = choice_loss(z, slate, None)
        return cost + 0.5 * RIDGE * (beta @ beta), matrix.T @ grad + RIDGE * beta

    result = minimize(
        objective,
        np.zeros(matrix.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "maxfun": 60},
    )
    require(result.success and np.isfinite(result.x).all(), str(result.message))
    return result.x, dict(
        evals=result.nfev, max_gradient=float(abs(result.jac).max()), beta=result.x.tolist()
    )


def grade(slate, z):
    better, tied = place(z, z[slate.target][slate.owner])
    above, ties = slate.total(better), slate.total(tied)
    rr = expected_rr(above, ties - 1)
    return rr, dict(mrr=rr.mean(), top1=((above == 0) / ties).mean(), nll=slate.softmax(z)[1].mean())


def compare(ce, rr, components):
    diff = rr - ce
    _, groups = np.unique(components, return_inverse=True)
    totals = np.bincount(groups, weights=diff - diff.mean())
    k = len(totals)
    half = 1.96 * np.linalg.norm(totals) * np.sqrt(k / (k - 1)) / len(diff)
    return dict(
        n=len(diff),
        components=k,
        ce=ce.mean(),
        rr=rr.mean(),
        delta=diff.mean(),
        ci=[diff.mean() - half, diff.mean() + half],
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        gain=diff.clip(min=0).mean(),
        damage=(-diff).clip(min=0).mean(),
    )


def run():
    start, correct, x, fold, component = training()
    width = np.diff(start)
    owner = np.repeat(np.arange(len(width)), width)
    train = fold != 4
    slots = train[owner]
    centered = x - (np.add.reduceat(x, start[:-1], axis=0) / width[:, None])[owner]
    matrix, _ = training_design(centered, start, train)
    offsets = np.r_[0, width[train].cumsum()]
    fit_slate = Choice.make(offsets, np.flatnonzero(correct[slots]))
    fit_args = offsets, fit_slate, x[slots, 0], matrix[slots]
    models = {name: fit(*fit_args, rr) for name, rr in (("ce", False), ("rr", True))}
    size = width[~train]
    held = Choice.make(np.r_[0, size.cumsum()], np.flatnonzero(correct[~slots]))
    report = dict(train=int(train.sum()), held=len(size), beyond25=int((size > 25).sum()))
    scores = {}
    for name, (beta, info) in models.items():
        scores[name], metrics = grade(held, x[~slots, 0] + matrix[~slots] @ beta)
        report[name] = {**info, **metrics}
    for label, mask in (("all", size > 0), ("pairs", size == 2), ("multi", size > 2)):
        report[label] = compare(scores["ce"][mask], scores["rr"][mask], component[~train][mask])
    return report


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    print(json.dumps(dict(result, usage=process(), scope=scope.report()), allow_nan=False))
