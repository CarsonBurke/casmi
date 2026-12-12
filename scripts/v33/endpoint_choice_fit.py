"""Origin-free one-scan fits. Pair margin is an optional training term only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require
from scripts.v33.endpoint_choice_ions import L, S, W

ARMS = ("full", "unlocalized", "shift", "no_counterpart", "no_intensity", "one_cut")


def design(values, contexts, arm):
    """Input axes pair, scan, hypothesis, pooling, depth, feature."""
    require(arm in ARMS and values.shape[1:] == (2, 2, 2, 3, W), "bad endpoint feature shape")
    require(contexts.shape[:2] == (len(values), 2), "bad site context")
    x = values
    if arm == "no_intensity":
        x = x[:, :, :, :1]
    if arm == "one_cut":
        x = x[:, :, :, :, :1]
    keep = np.arange(W)
    if arm == "unlocalized":
        keep = keep[:L]
    if arm == "shift":
        keep = keep[S:]
    if arm == "no_counterpart":
        keep = keep[:S]
    if arm == "no_intensity":
        keep = np.delete(keep, [S + 3, S + 9])
    columns = [x[..., keep].reshape(*x.shape[:3], -1)]
    if arm not in ("unlocalized", "shift"):
        site = contexts[:, None, :, None, :]
        activity = x[..., [L, L + 11, L + 9]].sum(axis=4)
        interactions = activity[..., None] * site[..., None, :]
        columns.append(interactions.reshape(*x.shape[:3], -1))
    data = np.concatenate(columns, axis=-1)
    return np.ascontiguousarray(data[:, :, 0] - data[:, :, 1])


@dataclass(frozen=True)
class Fit:
    scale: np.ndarray
    weight: np.ndarray

    def margin(self, x):
        return np.clip(x / self.scale, -6, 6) @ self.weight


def objective(weight, data, penalty, aux):
    """Mirror copies give an identical logistic loss and are folded analytically."""
    margin = data @ weight
    x, y = margin[:, 0], margin[:, 1]
    value = np.logaddexp(0, -x) + np.logaddexp(0, y)
    grad = np.column_stack((-expit(-x), expit(y)))
    if aux:
        value += aux * np.logaddexp(0, y - x)
        d = aux * expit(y - x)
        grad[:, 0] -= d
        grad[:, 1] += d
    n = (2 + aux) * len(data)
    grad = data.reshape(-1, len(weight)).T @ grad.ravel() / n
    return value.sum() / n + 0.5 * penalty * (weight @ weight), grad + penalty * weight


def fit(x, penalty, aux):
    require(np.isfinite(x).all() and len(x) > 0, "invalid training data")
    scale = np.sqrt(0.01**2 + (x * x).mean((0, 1)))
    train = np.ascontiguousarray(np.clip(x / scale, -6, 6))
    result = minimize(
        objective,
        np.zeros(x.shape[-1]),
        args=(train, penalty, aux),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "gtol": 1e-6},
    )
    require(result.success and np.isfinite(result.x).all(), f"failed fit {result.message}")
    return Fit(scale, result.x)


def measures(m):
    left, right = m.T
    tie = 0.5 * ((left == 0).astype(float) + (right == 0))
    single = 0.5 * ((left > 0).astype(float) + (right < 0)) + 0.5 * tie
    return np.column_stack((single, (left > 0) & (right < 0), left > right, tie))


def select(train, folds, near):
    require(set(np.unique(folds)) == {1, 2, 3, 4}, "training must use folds 1–4 only")
    options = []
    for penalty in (0.05, 0.5, 5.0):
        for aux in (0.0, 0.5):
            pred = np.empty((len(train), 2))
            for f in range(1, 5):
                mask = folds == f
                pred[mask] = fit(train[~mask], penalty, aux).margin(train[mask])
            m = pred[near]
            loss = np.logaddexp(0, m * np.array([-1.0, 1.0])).mean()
            acc = measures(m)[:, 0].mean()
            print("training cv", penalty, aux, round(float(acc), 5), round(float(loss), 5))
            options.append((-acc, loss, penalty, aux))
    return min(options)[2:]
