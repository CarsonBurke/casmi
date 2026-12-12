"""Value of revealing the remaining candidates under a fixed scan budget."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require
from casmi.metric import grouped_rr

RISK = ("hard", "summary", "nested")
FRACTION = 0.25


def rr25(start, truth, scores):
    """One distinct key per slot. Hidden scores are -inf and absent truth indices are -1."""
    start, truth = np.asarray(start), np.asarray(truth)
    scores = np.asarray(scores, dtype=float)
    require(
        start.ndim == 1
        and start.size >= 2
        and start.dtype.kind in "iu"
        and start[0] == 0
        and (start[1:] >= start[:-1]).all()
        and scores.shape == (start[-1],)
        and (np.isfinite(scores) | np.isneginf(scores)).all(),
        "invalid scan boundaries or scores",
    )
    require(
        truth.shape == start[:-1].shape
        and truth.dtype.kind in "iu"
        and ((truth == -1) | ((start[:-1] <= truth) & (truth < start[1:]))).all(),
        "truth outside its scan",
    )
    correct = np.zeros(len(scores), bool)
    correct[truth[truth >= 0]] = True
    nonempty = start[1:] != start[:-1]
    result = np.zeros(len(truth))
    if scores.size:
        observed = np.where(np.isneginf(scores), np.nan, scores)
        rr = grouped_rr(start[:-1][nonempty], correct, observed)
        result[nonempty] = np.nan_to_num(rr, nan=0.0)
    return result


def _weights(priority):
    """Allocate exactly a quarter of the scans, sharing a boundary tie uniformly."""
    n = len(priority)
    index = n - int(np.ceil(FRACTION * n))
    cutoff = np.partition(priority, index)[index]
    weight = (priority > cutoff).astype(float)
    tied = priority == cutoff
    weight[tied] = (FRACTION * n - weight.sum()) / tied.sum()
    return weight


def _inputs(seen_rr, full_rr, risk):
    seen = np.asarray(seen_rr, dtype=float)
    full = np.asarray(full_rr, dtype=float)
    require(
        seen.ndim == 1
        and seen.size > 0
        and seen.shape == full.shape
        and all(((a >= 0) & (a <= 1)).all() for a in (seen, full)),
        "invalid scan reciprocal ranks",
    )
    require(set(risk) == set(RISK), "incomplete routing policies")
    priorities = {k: np.asarray(risk[k], dtype=float) for k in RISK}
    require(
        all(v.shape == seen.shape and np.isfinite(v).all() for v in priorities.values()),
        "invalid outside risk",
    )
    priorities["oracle"] = full - seen
    return seen, full, priorities


def _allocations(priorities):
    n = len(priorities["oracle"])
    return {
        "none": np.zeros(n),
        "uniform": np.full(n, FRACTION),
        **{name: _weights(x) for name, x in priorities.items()},
        "full": np.ones(n),
    }


def contributions(seen_rr, full_rr, risk):
    """Expected RR per scan on the observed cohort, paired across risk policies."""
    seen, full, priorities = _inputs(seen_rr, full_rr, risk)
    return {name: (1 - w) * seen + w * full for name, w in _allocations(priorities).items()}


def _order(priority, component, change):
    # Bootstrap replicas repeat scans. Only the multiplicity of each score group
    # changes, so sorting once is equivalent to sorting every repeated roster.
    idx = np.argsort(-priority, kind="stable")
    sorted_values = priority[idx]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_values[1:] != sorted_values[:-1])]
    return component[idx], change[idx], starts


def _routed_gain(count, budget, order):
    component, change, starts = order
    weight = np.take(count, component, axis=1)
    gain = weight * change
    if len(starts) < len(change):
        weight = np.add.reduceat(weight, starts, axis=1)
        gain = np.add.reduceat(gain, starts, axis=1)
    prefix = np.cumsum(weight, axis=1)
    # At the first prefix reaching the budget, the last group has positive mass.
    boundary = (np.arange(len(count)), np.argmax(prefix >= budget[:, None], axis=1))
    unused = (prefix[boundary] - budget) / weight[boundary]
    partial = unused * gain[boundary]
    np.cumsum(gain, axis=1, out=gain)
    return gain[boundary] - partial


def _bootstrap(seen, full, priorities, component, draws):
    k = int(component.max()) + 1
    sums = np.column_stack([np.bincount(component, weights=v) for v in (None, seen, full)])
    order = {key: _order(x, component, priorities["oracle"]) for key, x in priorities.items()}
    names = ("none", "uniform", *priorities, "full")
    estimates = {name: np.empty(draws) for name in names}
    rng = np.random.default_rng(412)
    # Keep the temporary count and gain matrices bounded for the full scan roster.
    for lo in range(0, draws, 64):
        size = min(64, draws - lo)
        block = slice(lo, lo + size)
        ids = rng.integers(0, k, size=(size, k)) + np.arange(size)[:, None] * k
        count = np.bincount(ids.ravel(), minlength=size * k).reshape(size, k)
        n, base, total = (count @ sums).T
        estimates["none"][block] = base / n
        estimates["full"][block] = total / n
        estimates["uniform"][block] = ((1 - FRACTION) * base + FRACTION * total) / n
        for name, policy in order.items():
            if len(policy[2]) == 1:
                estimates[name][block] = estimates["uniform"][block]
            else:
                gain = _routed_gain(count, FRACTION * n, policy)
                estimates[name][block] = (base + gain) / n
    return estimates


def report(seen_rr, full_rr, risk, components, *, draws=4096):
    """Use the same two rankings for all policies. Reallocate the budget in every draw."""
    seen, full, priorities = _inputs(seen_rr, full_rr, risk)
    components = np.asarray(components)
    require(
        components.shape == seen.shape
        and components.dtype.kind in "iu"
        and isinstance(draws, (int, np.integer))
        and draws > 0,
        "invalid component bootstrap",
    )
    labels, component = np.unique(components, return_inverse=True)
    boot = _bootstrap(seen, full, priorities, component, draws)
    change = priorities["oracle"]
    policies = {}
    for name, w in _allocations(priorities).items():
        policies[name] = dict(
            rr=float(np.mean((1 - w) * seen + w * full)),
            ci95=np.quantile(boot[name], [0.025, 0.975]).tolist(),
            volume=float(w.sum()),
            rescued=float(w[change > 0].sum()),
            harmed=float(w[change < 0].sum()),
            gross_gain=float(np.mean(w * change.clip(min=0))),
            gross_loss=float(np.mean(w * (-change).clip(min=0))),
        )
    contrasts = {
        name: dict(
            delta=policies["nested"]["rr"] - row["rr"],
            ci95=np.quantile(boot["nested"] - boot[name], [0.025, 0.975]).tolist(),
        )
        for name, row in policies.items()
        if name != "nested"
    }
    return dict(
        n=len(seen),
        components=len(labels),
        draws=int(draws),
        budget=FRACTION * len(seen),
        policies=policies,
        nested_minus=contrasts,
    )
