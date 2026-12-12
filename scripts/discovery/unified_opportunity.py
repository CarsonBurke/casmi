"""Train one source-odds residual using status or utility-weighted interleavings."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from casmi import metric
from scripts.discovery import unified_conditional as base
from scripts.discovery.frontier_real import require

K = metric.MAX_RANK
DROP = -np.diff(np.r_[1 / np.arange(1, K + 1), 0.0])
FEATURES = ("peak", "conditional_peak", "gap", "entropy", "log_count")
NAMES = tuple(f"{side}_{field}" for side in ("db", "new") for field in FEATURES) + ("repeat_fraction",)
ARMS = ("status", "regret")


def describe(scores):
    """Candidate evidence from one exclusive route. No status or outcome."""
    log_q, _ = base.normalize(scores)
    if not len(log_q):
        return log_q, np.zeros(len(FEATURES))
    peak = float(scores.max())
    gap = peak - float(np.partition(scores, -2)[-2]) if len(scores) > 1 else 0.0
    return log_q, np.array([peak, log_q.max(), gap, -np.exp(log_q) @ log_q, np.log1p(len(scores))])


def features(db, generated, repeated):
    require(repeated.dtype == bool and len(db) > 0 and generated.shape == repeated.shape, "invalid inputs")
    a, x = describe(db)
    b, y = describe(generated[~repeated])
    return a, b, np.r_[x, y, repeated.mean() if len(repeated) else 0.0]


def cells(a, b, truth):
    """Decisive adjacent exchanges for two fixed source orders.

    A cell (i,j) can change RR only if there is no truth in either earlier
    prefix. Only the row and column of the first truths can have nonzero mass.
    """
    require(truth.dtype == bool and len(truth) == len(a) + len(b), "wrong answer shape")

    def prefix(score, hit):
        order = np.argsort(-score, kind="stable")[:K]
        where = np.flatnonzero(hit[order])
        return score[order], int(where[0]) if len(where) else len(order)

    db, i = prefix(a, truth[: len(a)])
    new, j = prefix(b, truth[len(a) :])
    n = min(j, K - i) if i < len(db) else 0
    m = min(i, K - j) if j < len(new) else 0
    offsets = np.r_[new[:n] - db[i] if n else [], new[j] - db[:m] if m else []]
    return offsets, np.r_[np.zeros(n), np.ones(m)], np.r_[DROP[i : i + n], DROP[j : j + m]]


@dataclass(frozen=True)
class Training:
    x: np.ndarray
    missing: np.ndarray
    owner: np.ndarray
    offset: np.ndarray
    target: np.ndarray
    cost: np.ndarray

    @classmethod
    def from_rows(cls, x, missing, decisive):
        require(len(x) == len(missing) == len(decisive) and np.isfinite(x).all(), "bad axes")
        counts = [len(row[0]) for row in decisive]
        return cls(
            np.asarray(x),
            missing,
            np.repeat(np.arange(len(x)), counts),
            *(np.concatenate(arrays) for arrays in zip(*decisive, strict=True)),
        )


def family_folds(families):
    """Hash the family, so appending a receiver never changes a previous assignment."""
    return np.array(
        [
            int.from_bytes(
                hashlib.blake2b(int(g).to_bytes(8, "little"), digest_size=8, person=b"casmi-win").digest(),
                "little",
            )
            % 5
            for g in families
        ]
    )


def splits(families, libraries):
    groups = family_folds(families)
    for fold in np.unique(groups):
        test = groups == fold
        yield "family", str(fold), ~test, test
    for signature in sorted(set(libraries)):
        union = frozenset(signature)
        test = np.array([s == signature for s in libraries])
        eligible = np.array([union.isdisjoint(s) for s in libraries])
        fit = eligible & ~np.isin(families, families[test])
        yield "library", "+".join(signature), fit, test


def estimate(x, owner, offset, target, mass):
    """Unit Gaussian regularization. Collapse all exchange gradients by their owner."""

    def objective(beta):
        score = offset + (x @ beta)[owner]
        loss = mass @ np.logaddexp(0.0, np.where(target.astype(bool), -score, score)) + 0.5 * beta @ beta
        grad = np.bincount(owner, weights=mass * (expit(score) - target), minlength=len(x))
        return loss, x.T @ grad + beta

    out = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(gtol=1e-8, ftol=1e-13, maxiter=250),
    )
    require(out.success and np.isfinite(out.x).all(), f"incomplete choice fit {out.message}")
    return out.x


def fit_predict(data, fit, test, p):
    require(
        fit.dtype == test.dtype == bool and test.any() and not (fit & test).any() and 0 < p < 1,
        "bad receiving partition",
    )
    mask = data.missing[fit]
    n = len(mask)
    source = np.bincount(mask.astype(int), minlength=2)
    report = dict(train=n, receive=int(test.sum()), sources=source.tolist(), fallback=not source.all())
    if not source.all():
        return np.full((test.sum(), 2), logit(p)), report
    x = data.x[fit]
    mu = x.mean(0)
    scale = x.std(0)
    active = scale > 0

    def design(a):
        return np.column_stack((np.ones(len(a)), (a[:, active] - mu[active]) / scale[active]))

    train = design(x)
    receive = design(data.x[test])
    weight = n * np.array([1 - p, p]) / source
    weights = weight[mask.astype(int)]
    status = estimate(train, np.arange(n), logit(p), mask, weights)
    # Select head-training owners before looking up their costs or outcomes.
    use = fit[data.owner]
    ids = (np.cumsum(fit) - 1)[data.owner[use]]
    cost = data.cost[use] * weights[ids]
    regret = estimate(train, ids, logit(p) + data.offset[use], data.target[use], cost)
    beta = np.stack((status, regret), 1)
    report.update(
        center=mu.tolist(), scale=scale.tolist(), beta=beta.tolist(), cells=len(ids), weight=float(cost.sum())
    )
    return logit(p) + receive @ beta, report


def crossfit(data, family, libraries):
    n = len(family)
    require(n == len(libraries) == len(data.x) and all(libraries), "wrong library roles")
    predictions = {s: np.full((n, len(base.PRIORS), len(ARMS)), np.nan) for s in ("family", "library")}
    roles = []
    for split, key, fit, test in splits(family, libraries):
        require(
            not np.intersect1d(family[fit], family[test]).size and np.isnan(predictions[split][test]).all(),
            "contaminated family or duplicate prediction",
        )
        training = {}
        for k, (name, p) in enumerate(base.PRIORS.items()):
            pred, details = fit_predict(data, fit, test, p)
            predictions[split][test, k] = pred
            training[name] = details
        roles.append(
            dict(
                split=split,
                key=key,
                fit=np.flatnonzero(fit).tolist(),
                test=np.flatnonzero(test).tolist(),
                training=training,
            )
        )
    require(all(np.isfinite(z).all() for z in predictions.values()), "missing receiver")
    return predictions, roles


def merge(a, b, odds):
    """Use log probabilities directly so extreme estimates retain finite scores."""
    if not len(b):
        return a
    return np.r_[a - np.logaddexp(0.0, odds), b - np.logaddexp(0.0, -odds)]
