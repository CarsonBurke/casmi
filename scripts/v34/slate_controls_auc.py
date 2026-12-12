"""Family bootstrap for AUC between owners scored by the same fitted model."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require


def family_draws(family, draws):
    """Column zero is the observed population. Reuse multiplicities across all arms."""
    groups, owner = np.unique(family, return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(20261211)
    count = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return np.column_stack((np.ones(n), count.T))[owner]


def concordance(positive, negative, score, weights):
    """Count winning pairs and half of ties without a quadratic owner join."""
    order = negative[np.argsort(score[negative])]
    lower = np.searchsorted(score[order], score[positive], side="left")
    upper = np.searchsorted(score[order], score[positive], side="right")
    prefix = np.empty((len(order) + 1, weights.shape[1]))
    prefix[0] = 0
    np.cumsum(weights[order], axis=0, out=prefix[1:])
    return 0.5 * np.einsum("ij,ij->j", weights[positive], prefix[lower] + prefix[upper])


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    require(len(valid) > 0, "empty bootstrap")
    return dict(value=float(values[0]), ci95=np.quantile(valid, [0.025, 0.975]).tolist(), draws=len(valid))


def compare(target, strata, scores, weights, *, contrast=("joint", "placebo")):
    """Pool within-fit pair counts. Unsupported strata add no wins and no pairs."""
    require(
        target.dtype == bool
        and target.shape == strata.shape == (len(weights),)
        and all(s.shape == target.shape and np.isfinite(s).all() for s in scores.values()),
        "invalid mask probe population",
    )
    total = np.zeros(weights.shape[1])
    wins = {name: np.zeros_like(total) for name in scores}
    unsupported = 0
    for label in np.unique(strata):
        positive = np.flatnonzero((strata == label) & target)
        negative = np.flatnonzero((strata == label) & ~target)
        if not len(positive) or not len(negative):
            unsupported += len(positive) + len(negative)
            continue
        total += weights[positive].sum(0) * weights[negative].sum(0)
        for name, score in scores.items():
            wins[name] += concordance(positive, negative, score, weights)
    require(total[0] > 0, "no within-fit mask contrast")
    valid = total > 0
    auc = {name: value[valid] / total[valid] for name, value in wins.items()}
    result = dict(
        owners=len(target),
        masked=int(target.sum()),
        unsupported_owners=unsupported,
        pairs=int(total[0]),
        auc={name: interval(value) for name, value in auc.items()},
    )
    if contrast is not None:
        a, b = contrast
        result[f"{a}_minus_{b}"] = interval(auc[a] - auc[b])
    return result
