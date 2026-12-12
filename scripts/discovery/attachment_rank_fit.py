"""Regularized conditional site likelihood and owner-balanced ranking reads."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from casmi.metric import expected_rr, place
from scripts.discovery.far_proposer_grammar import require


def starts(counts):
    return counts.cumsum() - counts


def owner_weights(owner):
    return 1.0 / np.bincount(owner)[owner]


def train(x, counts, owner, target):
    """Each training owner contributes one unit, divided over measured choices."""
    off = starts(counts)
    groups = np.repeat(np.arange(len(counts)), counts)
    require(
        len(x) == counts.sum() and (counts >= 2).all() and ((target >= 0) & (target < counts)).all(),
        "invalid site labels",
    )
    weights = owner_weights(owner)
    observed = off + target
    x = np.array(x, dtype=np.float64, order="C", copy=True)
    x -= (np.add.reduceat(x, off, axis=0) / counts[:, None])[groups]
    rms = np.sqrt(np.einsum("ij,ij->j", x, x) / len(x))
    scale = np.maximum(rms, 0.025)
    x /= scale

    # At zero logits centered columns give the exact listwise Hessian
    # from a single weighted Gram matrix. Whiten the optimizer coordinates,
    # keeping the original penalty and empirical odds unchanged.
    eye = np.eye(x.shape[1])
    gram = x.T @ (x * (weights / counts)[groups, None]) + eye
    change = solve_triangular(np.linalg.cholesky(gram).T, eye)

    def loss(theta):
        beta = change @ theta
        score = x @ beta
        peak = np.maximum.reduceat(score, off)
        mass = np.exp(score - peak[groups])
        z = np.add.reduceat(mass, off)
        obj = weights @ (np.log(z) + peak - score[observed]) + 0.5 * beta @ beta
        diff = mass * (weights / z)[groups]
        diff[observed] -= weights
        return obj, change.T @ (x.T @ diff + beta)

    result = minimize(
        loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1.0e-10, "maxiter": 300}
    )
    require(result.success and np.isfinite(result.x).all(), f"failed site fit {result.message}")
    return (change @ result.x) / scale, int(result.nit)


def score(x, counts, beta):
    """Blind grouped odds. Centering changes neither conditional probabilities nor order."""
    raw = x @ beta
    return raw - np.repeat(np.add.reduceat(raw, starts(counts)) / counts, counts)


def labels(scores, counts, target):
    off = starts(counts)
    best = np.maximum.reduceat(scores, off)
    mass = np.exp(scores - np.repeat(best, counts))
    total = np.add.reduceat(mass, off)
    true = scores[off + target]
    above, tied = place(scores, np.repeat(true, counts))
    better = np.add.reduceat(above.astype(int), off)
    n = np.add.reduceat(tied.astype(int), off)
    return dict(
        rr=expected_rr(better, n - 1),
        top1=(better == 0) / n,
        nll=(np.log(total) + best - true),
        confidence=1.0 / total,
    )


def owners(mask, owner, x):
    ids, order = np.unique(owner[mask], return_inverse=True)
    total = np.zeros((len(ids), x.shape[1]))
    np.add.at(total, order, x[mask])
    return ids, total / np.bincount(order)[:, None]


def summary(grades, counts, owner, family, mask):
    """Resample entire components and normalize by owners per draw."""
    if not mask.any():
        return None
    names = list(grades)
    metrics = ("rr", "top1", "nll")
    x = np.column_stack([grades[name][k] for name in names for k in metrics])
    ids, means = owners(mask, owner, x)
    unique, group = np.unique(family[ids], return_inverse=True)
    rows = np.zeros((len(unique), means.shape[1] + 1))
    np.add.at(rows, group, np.c_[means, np.ones(len(means))])
    rng = np.random.default_rng(20261211)
    draw = rng.multinomial(len(rows), np.full(len(rows), 1.0 / len(rows)), size=4096)
    raw = np.vstack([rows.sum(axis=0), draw @ rows])
    samples = (raw[:, :-1] / raw[:, [-1]]).reshape(len(raw), len(names), len(metrics))
    results = {n: dict(zip(metrics, samples[0, i].tolist(), strict=True)) for i, n in enumerate(names)}
    contrasts = {}
    for control in ("chem", "one", "shuffled", "offset"):
        if control not in names:
            continue
        diff = samples[:, names.index("full")] - samples[:, names.index(control)]
        contrasts["full-" + control] = {
            k: {"delta": float(diff[0, i]), "ci95": np.quantile(diff[1:, i], [0.025, 0.975]).tolist()}
            for i, k in enumerate(metrics)
        }
    movement = grades["full"]["top1"] - grades["chem"]["top1"]
    return {
        "owners": len(ids),
        "families": len(unique),
        "questions": int(mask.sum()),
        "positions": int(counts[mask].sum()),
        "scores": results,
        "contrasts": contrasts,
        "top1_better": int((movement[mask] > 1e-9).sum()),
        "top1_worse": int((movement[mask] < -1e-9).sum()),
    }
