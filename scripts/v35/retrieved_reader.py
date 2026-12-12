"""Cross-fitted probability of failure and conditional key choice on verified TRAIN slates.

Only the four released columns below enter the reader. Prepare the same
permutation-invariant features before accessing labels on either split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require

SCORES = ("s_ret", "log_p_ppm", "log_p_iso")
KEY = ("is_c3", *SCORES)
OUTSIDE = ("log_width", "c3_fraction", *(f"{s}_{gap}" for s in SCORES for gap in ("mean_gap", "runner_gap")))
# Indices into KEY and OUTSIDE, with an extra intercept always fitted for outside.
ARMS = {
    "uniform": ((), ()),
    "source": ((0,), (0, 1)),
    "retrieval": ((1, 2, 3), (0, 2, 3, 4, 5, 6, 7)),
    "full": (tuple(range(len(KEY))), tuple(range(len(OUTSIDE)))),
}
RIDGE = 1e-3


def _width(start, slots):
    require(
        isinstance(start, np.ndarray)
        and start.dtype == np.int64
        and start.ndim == 1
        and len(start) >= 2
        and start[0] == 0
        and start[-1] == slots
        and (start[1:] >= start[:-1]).all(),
        "invalid slate offsets",
    )
    return np.diff(start)


def _targets(target, width):
    require(
        isinstance(target, np.ndarray)
        and target.dtype == np.int64
        and target.shape == width.shape
        and ((target >= -1) & (target < width)).all(),
        "invalid local target",
    )


@dataclass(frozen=True)
class Features:
    key: np.ndarray
    outside: np.ndarray
    generated: np.ndarray


def features(start, x, names) -> Features:
    """Peak-relative gaps, independent of ordering, labels and per-slate score shifts."""
    names = tuple(names)
    require(len(set(names)) == len(names) and set(KEY) <= set(names), "invalid released columns")
    require(
        x.ndim == 2 and x.shape[1] == len(names) and x.dtype in (np.float32, np.float64),
        "invalid measurements",
    )
    # Keep unavailable fields entirely outside numeric transformations.
    key = np.ascontiguousarray(x[:, [names.index(k) for k in KEY]], dtype=np.float64)
    require(np.isfinite(key).all() and np.isin(key[:, 0], (0, 1)).all(), "invalid released values")
    generated = key[:, 0].astype(bool)
    width = _width(start, len(x))
    active = width > 0
    pos = start[:-1][active]
    owner = np.repeat(np.arange(len(width)), width)
    outside = np.zeros((len(width), len(OUTSIDE)))
    outside[:, 0] = np.log1p(width)
    for col, values in enumerate(key.T):
        if col:
            best = np.maximum.reduceat(values, pos)
            values -= np.repeat(best, width[active])
            np.arcsinh(values, out=values)
        mean = np.zeros(len(width))
        mean[active] = np.add.reduceat(values, pos) / width[active]
        if col:
            # Remove one maximum only. A tie at the top must have zero gap.
            runner = values.copy()
            best_ix = np.minimum.reduceat(np.where(values == 0, np.arange(len(x)), len(x)), pos)
            runner[best_ix] = -np.inf
            second = np.maximum.reduceat(runner, pos)
            outside[:, 2 * col] = -mean
            outside[active, 2 * col + 1] = np.where(width[active] > 1, -second, 0.0)
        else:
            outside[:, 1] = mean
        values -= mean[owner]
    require(np.isfinite(key).all() and np.isfinite(outside).all(), "feature overflow")
    return Features(key, outside, generated)


def _choice_objective(x, start, target):
    """Precompute within-list differences once per fit. Misses contribute outside loss only."""
    width = _width(start, len(x))
    _targets(target, width)
    n = int(np.count_nonzero(width))
    require(n > 0, "no nonempty slates")
    hits = target >= 0
    if not hits.any():
        return lambda w: (0.0, np.zeros_like(w))
    sizes = width[hits]
    pos = sizes.cumsum() - sizes
    truth = start[:-1][hits] + target[hits]
    owner = np.repeat(np.arange(len(pos)), sizes)
    diff = x[np.repeat(hits, width)]
    # This cancels even very large common offsets from both value and gradient.
    diff -= x[truth][owner]

    def objective(w):
        scores = diff @ w
        peak = np.maximum.reduceat(scores, pos)
        scores -= peak[owner]
        np.exp(scores, out=scores)
        total = np.add.reduceat(scores, pos)
        scores /= total[owner]
        return float((peak + np.log(total)).sum() / n), (diff.T @ scores) / n

    return objective


def choice_loss(w, x, start, target):
    """Unpenalized listwise term of joint NLL per nonempty owner."""
    return _choice_objective(np.asarray(x, dtype=np.float64), start, target)(w)


def missing_loss(w, x, miss):
    """Mean unpenalized NLL for log(P(missing)/P(present)) on nonempty slates."""
    require(len(x) and miss.shape == (len(x),) and np.isin(miss, (0, 1)).all(), "invalid missing event")
    score = x @ w
    signed = np.where(miss, -score, score)
    grad = np.where(miss, -expit(signed), expit(signed))
    return float(np.logaddexp(0.0, signed).mean()), (x.T @ grad) / len(x)


def _fit(loss, dim, n, *, intercept=False):
    """Same fixed penalty for every standardized slope and every arm."""

    def regularized(w):
        cost, grad = loss(w)
        slopes = w[int(intercept) :]
        cost += 0.5 * RIDGE * (slopes @ slopes)
        grad[int(intercept) :] += RIDGE * slopes
        if intercept:
            # One pseudo-owner at the training mean, half present and half missing.
            cost += (np.logaddexp(0.0, w[0]) - 0.5 * w[0]) / n
            grad[0] += (expit(w[0]) - 0.5) / n
        return cost, grad

    opt = minimize(
        regularized,
        np.zeros(dim),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200},
    )
    require(opt.success and np.isfinite(opt.x).all(), f"reader failed to converge: {opt.message}")
    return opt.x


def _fold(features, width, row_in_fit, train, target):
    """Fit coefficients in original feature units using only eligible training observations."""
    sizes = width[train]
    n = len(sizes)
    require(n and (sizes > 0).all() and (target >= 0).any(), "no positive training choice")
    start = np.r_[0, sizes.cumsum()]
    x = features.key[row_in_fit]
    outside = features.outside[train]
    scale = np.sqrt((np.add.reduceat(x * x, start[:-1]) / sizes[:, None]).mean(axis=0))
    x /= np.maximum(scale, 1e-6)
    mean = outside.mean(axis=0)
    sd = np.maximum(outside.std(axis=0), 1e-6)
    outside = (outside - mean) / sd
    fitted = {}
    event = target == -1
    for arm, (key, miss) in ARMS.items():
        beta = np.zeros(len(KEY))
        if key:
            loss = _choice_objective(x[:, key], start, target)
            beta[list(key)] = _fit(loss, len(key), n) / np.maximum(scale[list(key)], 1e-6)
        design = np.column_stack([np.ones(n), outside[:, miss]])
        coeff = _fit(
            lambda w, design=design: missing_loss(w, design, event), design.shape[1], n, intercept=True
        )
        gamma = np.zeros(len(OUTSIDE))
        gamma[list(miss)] = coeff[1:] / sd[list(miss)]
        fitted[arm] = dict(
            key=beta.tolist(), outside=gamma.tolist(), intercept=float(coeff[0] - gamma @ mean)
        )
    return fitted


def tie_within(start, generated, scores):
    """Return one score per slot with each owner × source's sum of exp(scores) preserved."""
    width = _width(start, len(scores))
    group = 2 * np.repeat(np.arange(len(width)), width) + generated
    peak = np.full(2 * len(width), -np.inf)
    np.maximum.at(peak, group, scores)
    mass = np.bincount(group, weights=np.exp(scores - peak[group]))
    count = np.bincount(group)
    return peak[group] + np.log(mass[group] / count[group])


def predict(fitted, design: Features, start):
    """Issue logits on an anonymous batch. Empty slates have outside probability one."""
    empty = np.diff(start) == 0
    result = {}
    for name, params in fitted.items():
        logits = design.key @ params["key"]
        outside = design.outside @ params["outside"] + params["intercept"]
        outside[empty] = np.inf
        result[name] = logits, outside
    scores, outside = result["full"]
    result["tied_within"] = tie_within(start, design.generated, scores), outside
    return result


def crossfit(start, target, x, names, folds, train_masks):
    """Predict each held family once, excluding embargoed questions before any normalization."""
    design = features(start, x, names)
    width = np.diff(start)
    _targets(target, width)
    n = len(width)
    k = len(train_masks)
    require(
        folds.dtype == np.int64
        and folds.shape == (n,)
        and k >= 2
        and np.array_equal(np.unique(folds), np.arange(k))
        and train_masks.dtype == bool
        and train_masks.shape == (k, n)
        and not train_masks[folds, np.arange(n)].any(),
        "invalid training split",
    )
    arms = {name: (np.full(len(x), np.nan), np.full(n, np.nan)) for name in (*ARMS, "tied_within")}
    details = []
    for held, allowed in enumerate(train_masks):
        test = folds == held
        train = allowed & (width > 0)
        fitted = _fold(design, width, np.repeat(train, width), train, target[train])
        slots = np.repeat(test, width)
        batch = Features(design.key[slots], design.outside[test], design.generated[slots])
        issued = predict(fitted, batch, np.r_[0, width[test].cumsum()])
        for name, (scores, outside) in issued.items():
            arms[name][0][slots] = scores
            arms[name][1][test] = outside
        details.append(
            dict(
                fold=held,
                held=int(test.sum()),
                retained=int(allowed.sum()),
                embargoed=int((~allowed & ~test).sum()),
                nonempty=int(train.sum()),
                present=int((target[train] >= 0).sum()),
                parameters=fitted,
            )
        )
    return arms, details
