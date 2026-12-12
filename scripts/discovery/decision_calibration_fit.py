"""Convex nested choice fitting and family-purged prediction for full Direct menus.

No archive reader. All arrays and fold assignments belong to the caller.
Every head receives one loss term per applicable owner, including a genuine
absence from the complete candidate universe. No answer insertion.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

from scripts.discovery import direct_issue as direct
from scripts.discovery.decision_calibration import (
    ABSENT,
    LOCAL,
    PRUNED,
    ROUTES,
    Calibrator,
    Forecast,
    batch,
    ragged_logsoftmax,
)


def _bound(records, values):
    if not isinstance(values, Mapping) or values.keys() != records.keys():
        raise ValueError("Owner mapping differs from supplied menus")


def _label(menu, key):
    direct._key(key)
    try:
        index = menu.keys.index(key)
    except ValueError:
        return ABSENT, -1
    return int(np.searchsorted(np.cumsum(menu.widths), index, side="right")), index


def _objective(beta, design, sizes, chosen, weight, ridge):
    """Weighted sum of conditional negative log likelihoods and its exact derivative."""
    logp = ragged_logsoftmax(design @ beta, sizes)
    loss = -weight @ logp[chosen] + 0.5 * ridge * (beta @ beta)
    residual = np.exp(logp)
    residual[chosen] -= 1
    return loss, design.T @ (residual * np.repeat(weight, sizes)) + ridge * beta


def _fit(design, sizes, chosen, weight, ridge):
    # A never-observed head has the explicit ridge optimum zero. Singletons
    # supply constant likelihood, so they need no model work either.
    if not len(sizes) or sizes.max() == 1:
        return np.zeros(design.shape[1])
    res = minimize(
        _objective,
        np.zeros(design.shape[1]),
        args=(design, sizes, chosen, weight, ridge),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500},
    )
    if not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise RuntimeError(f"Choice optimization failed: {res.message}")
    return res.x


def _gate(context, available, outcome, weight, ridge):
    """Separate slopes versus the last (always possible) option."""
    competitive = available[:, :-1].any(1)
    context, available = context[competitive], available[competitive]
    outcome, weight = outcome[competitive], weight[competitive]
    n, p = context.shape
    k = available.shape[1]
    if n == 0:
        return np.zeros((k - 1, p))
    # Training-local centering avoids multiple implicit intercepts in small,
    # one-source domains. Store coefficients back in original context units.
    center = np.average(context, axis=0, weights=weight)
    center[0] = 0.0
    z = context - center
    row, col = np.nonzero(available)
    design = np.zeros((len(row), k - 1, p))
    use = col < k - 1
    design[np.flatnonzero(use), col[use]] = z[row[use]]
    chosen = np.flatnonzero(col == outcome[row])
    sizes = available.sum(axis=1)
    beta = _fit(design.reshape(len(row), -1), sizes, chosen, weight, ridge).reshape(-1, p)
    beta[:, 0] -= beta @ center
    return beta


def _weights(menus, weight):
    if weight is None:
        return np.ones(len(menus))
    _bound(menus, weight)
    values = np.array([direct._number(weight[q]) for q in menus])
    if not np.all(values > 0):
        raise ValueError("Owner weights must be positive")
    return values / values.mean()


class Fit(NamedTuple):
    model: Calibrator
    events: dict[str, int]
    competing: dict[str, int]


def fit(menus, truth, *, ridge=1.0, weight=None, tail_context=True) -> Fit:
    """Fit directly on *training* owners. Missing answers require a known off-menu key."""
    if direct._number(ridge) <= 0 or type(tail_context) is not bool:
        raise ValueError("Expected a positive penalty and a boolean context setting")
    data = batch(menus, tail_context=tail_context)
    _bound(menus, truth)
    weights = _weights(menus, weight)
    y, pos = np.asarray([_label(menus[uid], truth[uid]) for uid in menus], dtype=np.int64).T
    allowed = np.column_stack((data.widths[:, :2] > 0, np.ones(len(menus), bool)))
    source = _gate(data.context, allowed, np.minimum(y, PRUNED), weights, ridge)
    use = (y >= PRUNED) & (data.widths[:, PRUNED] > 0)
    tail = _gate(data.context[use], np.ones((use.sum(), 2), bool), y[use] - PRUNED, weights[use], ridge)
    identity = np.zeros((3, len(LOCAL)))
    competing = {"source": int(allowed[:, :2].any(1).sum()), "outside": int(use.sum())}
    for c, name in enumerate(ROUTES[:3]):
        # Only answers from this source train its conditional distribution.
        # A large set contributes one normalized choice, not one loss per rival.
        eligible = (y == c) & (data.widths[:, c] > 1)
        competing[name] = int(eligible.sum())
        if not eligible.any():
            continue
        sizes = data.widths[eligible, c]
        first = data.widths[eligible, :c].sum(1)
        packed = sizes.cumsum() - sizes
        index = np.arange(sizes.sum()) + np.repeat(data.offsets[:-1][eligible] + first - packed, sizes)
        chosen = pos[eligible] - first + packed
        identity[c] = _fit(data.local[index], sizes, chosen, weights[eligible], ridge)
    return Fit(
        Calibrator(source, tail[0], identity, tail_context),
        dict(zip(ROUTES, np.bincount(y, minlength=4).tolist(), strict=True)),
        competing,
    )


def _tags(mapping):
    if (
        not isinstance(mapping, Mapping)
        or not mapping
        or not all(
            (isinstance(v, str) and v.strip() == v and bool(v))
            or (isinstance(v, (int, np.integer)) and not isinstance(v, bool))
            for v in mapping.values()
        )
    ):
        raise ValueError("Invalid family or receiving partition")
    if len({isinstance(v, str) for v in mapping.values()}) != 1:
        raise ValueError("Mixed partition identifiers")


def family_split(family, n_folds=5):
    """Deterministic greedy balance by owner counts, never by outcomes or observed features."""
    _tags(family)
    counts = Counter(family.values())
    if type(n_folds) is not int or not 2 <= n_folds <= len(counts):
        raise ValueError("Need at least one family per fold and two folds")
    size = np.zeros(n_folds, np.int64)
    assignment = {}
    for label in sorted(counts, key=lambda k: (-counts[k], k)):
        fold = int(size.argmin())
        assignment[label] = fold
        size[fold] += counts[label]
    return {q: assignment[k] for q, k in family.items()}


class Crossfit(NamedTuple):
    predictions: dict[str, Forecast]
    fold: dict
    fits: dict
    purge_counts: dict


def crossfit(menus, truth, family, *, fold=None, weight=None, ridge=1.0, tail_context=True) -> Crossfit:
    """Evaluate supplied acquisition partitions or a deterministic family split.

    Drop train siblings of *any* held owner, even across acquisition domains.
    Restrict responses and weights to training IDs before constructing a fit.
    """
    _bound(menus, truth)
    _bound(menus, family)
    _tags(family)
    if weight is not None:
        _bound(menus, weight)
    fold = family_split(family) if fold is None else dict(fold)
    _bound(menus, fold)
    _tags(fold)
    out, fits, excluded = {}, {}, {}
    for f in sorted(set(fold.values())):
        receive = {q: menus[q] for q in menus if fold[q] == f}
        forbidden = {family[q] for q in receive}
        train = {q: menus[q] for q in menus if family[q] not in forbidden}
        if not train:
            raise ValueError("No family-disjoint training owners")
        excluded[f] = len(menus) - len(train) - len(receive)
        fitted = fit(
            train,
            {q: truth[q] for q in train},
            weight=None if weight is None else {q: weight[q] for q in train},
            ridge=ridge,
            tail_context=tail_context,
        )
        fits[f] = fitted
        out.update(fitted.model.predict(receive))
    _bound(menus, out)
    return Crossfit({q: out[q] for q in menus}, fold, fits, excluded)


def grade(predictions: Mapping[str, Forecast], truth, *, weight=None):
    """Proper scores over explicit support and literal ranked output at both budgets."""
    _bound(predictions, truth)
    if not predictions:
        raise ValueError("Missing predictions")
    records = []
    for uid, pred in predictions.items():
        y, i = _label(pred, truth[uid])
        event = np.exp(pred.log_event)
        source = np.exp(pred.log_source)
        source_nll = -pred.log_source[min(y, PRUNED)]
        tail_nll = -pred.log_event[y] - source_nll if y >= PRUNED else 0.0
        key_nll = -pred.log_given[i] if i >= 0 else 0.0
        if not np.isclose(np.exp(pred.log_key).sum() + event[ABSENT], 1.0, atol=1e-12, rtol=0):
            raise ValueError("Incomplete probability mass")
        row = dict(
            source_nll=source_nll,
            outside_split_nll=tail_nll,
            identity_nll=key_nll,
            retained_nll=source_nll + (key_nll if y < PRUNED else 0.0),
            full_nll=source_nll + tail_nll + key_nll,
            source_brier=float(source @ source + 1 - 2 * source[min(y, PRUNED)]),
            outside_brier=(source[2] - int(y >= PRUNED)) ** 2,
            absent_brier=(event[ABSENT] - int(y == ABSENT)) ** 2,
        )
        for c, name in enumerate(ROUTES):
            row["observed_" + name] = float(c == y)
            row["predicted_" + name] = event[c]
        for wide, label in ((False, "retained"), (True, "wide")):
            order = pred.rank(wide=wide)
            row[label + "_rr25"] = 1 / (order.index(truth[uid]) + 1) if truth[uid] in order else 0.0
        records.append(row)
    w = _weights(predictions, weight)
    return {k: float(np.average([r[k] for r in records], weights=w)) for k in records[0]}
