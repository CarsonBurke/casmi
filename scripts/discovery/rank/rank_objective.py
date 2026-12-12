"""Separately test search trust, observation compression and ranking utility.

The judge binds the proposal list, physical arrays and fitting masks. Fitting
receives numerical arrays only. This module never opens an outcome ledger.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize

from casmi.eval.replay import require
from scripts.discovery import common_choice as base
from scripts.discovery.arbitrate import fit

NEUTRAL = "d9d17c7d89505cf912487ce211badafde5405688871c698fc07dbf62194c6335"
PRIMARY = "full"
ARMS = (
    "conditional",
    "retained",
    "rr",
    "context",
    "ions",
    PRIMARY,
    "full_rr",
    "without_origin",
    "neutral_e",
    "full_retained",
    "unranked",
    "unpriced",
)
PAIRS = tuple((a, ARMS[0]) for a in ARMS[1:]) + (
    ("rr", "retained"),
    ("full_rr", PRIMARY),
    ("full_rr", "full_retained"),
    *((PRIMARY, k) for k in ("context", "ions", "without_origin", "neutral_e", "unranked", "unpriced")),
)
CONTEXT = (
    "novel_at_strong_search",
    "rank_given_conflict",
    "gap_given_conflict",
    "novel_given_conflict",
    "shared_given_conflict",
    "rank_given_disagreement",
    "novel_given_agreement",
    "novel_against_search",
)


def _context(d, x):
    """Trust search less or more depending on agreement with independent readings.

    No look at the true key. The search nominee is defined by rank. Average
    tied nominations. The contest uses the same measured columns on both sides.
    """
    start, owner = d.start, d.owner
    rank, gap, novel, shared = x[:, 0], x[:, 1], x[:, 2], x[:, 4]
    top = np.maximum.reduceat(np.where(novel == 0, rank, -np.inf), start)
    leader = (novel == 0) & (rank == top[owner])
    count = np.add.reduceat(leader.astype(np.float64), start)
    require((count > 0).all(), "missing search nominee")
    # Inverse, conditional canonical response and comparative likelihood.
    inverse = x[:, 6:10].mean(axis=1)
    valid = x[:, 16] == 0
    sentence = x[:, [17, 19]].mean(axis=1)
    scores = np.column_stack((inverse, sentence, x[:, 22]))
    seen = np.ones_like(scores)
    seen[:, 1] = valid
    denom = np.add.reduceat(seen * leader[:, None], start)
    at = np.add.reduceat(scores * seen * leader[:, None], start) / np.maximum(denom, 1)
    support = (denom[owner] > 0) & (seen > 0)
    scale = support.sum(axis=1)
    comparison = np.where(support, np.tanh(2 * (scores - at[owner])), 0)
    vote = comparison.sum(axis=1) / scale
    strongest = np.maximum.reduceat(vote, start)[owner]
    against = np.maximum.reduceat(np.where(novel == 1, vote, -1.0), start)[owner]
    disagreement = np.sqrt(np.maximum(0, (comparison**2).sum(axis=1) / scale - vote**2))
    dispersion = np.maximum.reduceat(disagreement, start)[owner]
    # Soft number of plausible existing answers measured without new ones.
    density = np.log(np.add.reduceat(np.where(novel == 0, np.exp(2 * gap), 0), start))
    return np.column_stack(
        (
            -0.5 * novel * density[owner],
            rank * strongest,
            gap * strongest,
            novel * strongest,
            shared * strongest,
            rank * dispersion,
            novel * against,
            novel * vote,
        )
    )


def build(menu, tape, common_e, neutral, ions, ion_names):
    reference = base.design(menu, tape, common_e)
    alternative = base.design(menu, tape, neutral)
    require(
        np.array_equal(common_e["ll_fwd"], neutral["ll_fwd"])
        and ions.shape == (len(menu.owner), len(ion_names))
        and len(ion_names) > 0
        and np.isfinite(ions).all(),
        "unaligned observations",
    )
    x, names, outside = {}, {}, {}
    for arm in ARMS:
        if arm in ("retained", "rr", "full_rr", "full_retained", "unranked", "unpriced"):
            source = "conditional" if arm in ("retained", "rr") else PRIMARY
            z = x[source]
            if arm in ("unranked", "unpriced"):
                # Keep column positions fixed, including all slope constraints.
                z = z.copy()
                drop = (
                    (*base.ORIGIN[:2], base.ORIGIN[3], base.ORIGIN[5], *CONTEXT)
                    if arm == "unranked"
                    else ("new", "shared")
                )
                z[:, [names[source].index(k) for k in drop]] = 0
            x[arm], names[arm], outside[arm] = z, names[source], outside[source]
            continue
        spec = alternative if arm == "neutral_e" else reference
        plain = arm == "without_origin"
        key = "neutral" if plain else "conditional"
        z = spec.x[key]
        chunks, labels = [z], spec.names[key]
        if arm in ("context", PRIMARY, "neutral_e"):
            chunks.append(_context(spec, z))
            labels += CONTEXT
        if arm in ("ions", PRIMARY, "without_origin", "neutral_e"):
            chunks.append(ions)
            labels += tuple(ion_names)
        # The no-origin treatment also removes old search-only scores,
        # including the artificial zero regret of an unmeasured writer key.
        if plain:
            chunks.append(spec.x["conditional"][:, 23:27])
            labels += base.BATTLES[:4]
        a = np.column_stack(chunks) if len(chunks) > 1 else z
        require(len(set(labels)) == a.shape[1] and np.isfinite(a).all(), "invalid columns")
        x[arm], names[arm], outside[arm] = a, labels, spec.outside[key]
    return base.Design(menu.owner, menu.start, menu.fallback, x, outside, names)


def design(menu, tape, common_e):
    from scripts.discovery import common_e_neutral, rival_ions

    ions, ion_names = rival_ions.features(menu, tape, common_e)
    return build(menu, tape, common_e, common_e_neutral.load(NEUTRAL), ions, ion_names)


@njit(cache=True)
def _discount(scores, offsets, target):
    """Expected RR@25 and its exact logit gradient in O(25 * slots).

    Independently sample each rival's victory against the answer. Keep only
    0..24 losses, since additional losses can never restore credit. Reverse
    differentiation propagates the utility of the last row back to each duel.
    """
    size = np.max(np.diff(offsets))
    prob = np.empty(size)
    f = np.empty((size + 1, 25))
    adj = np.empty(26)
    adj[25] = 0.0
    grad = np.zeros_like(scores)
    total = 0.0
    for b, t in enumerate(target):
        begin, end = offsets[b], offsets[b + 1]
        n = end - begin
        f[0, :] = 0.0
        f[0, 0] = 1.0
        for j in range(n):
            diff = scores[begin + j] - scores[t]
            tail = np.exp(-abs(diff))
            p = (1.0 if diff >= 0.0 else tail) / (1.0 + tail)
            if begin + j == t:
                p = 0.0
            prob[j] = p
            f[j + 1, 0] = f[j, 0] * (1.0 - p)
            for k in range(1, 25):
                f[j + 1, k] = f[j, k] * (1.0 - p) + f[j, k - 1] * p
        for k in range(25):
            adj[k] = 1.0 / (k + 1)
            total += f[n, k] * adj[k]
        for j in range(n - 1, -1, -1):
            p = prob[j]
            slope = 0.0
            for k in range(25):
                difference = adj[k + 1] - adj[k]
                slope += f[j, k] * difference
                adj[k] += p * difference
            effect = slope * p * (1.0 - p)
            grad[begin + j] += effect
            grad[t] -= effect
    return total, grad


def _focused(x, start, y, *, utility):
    """Conditional log loss fit, and optionally a warm-started paid utility fit."""
    group = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(x)]))
    target = np.flatnonzero(y)
    edges = np.r_[start, len(x)]
    require(
        len(target) == len(start) and np.array_equal(group[target], np.arange(len(start))),
        "expected one retained answer per group",
    )
    x_truth = x[target].sum(axis=0)

    def log_loss(beta):
        z = x @ beta
        peak = np.maximum.reduceat(z, start)
        w = np.exp(z - peak[group])
        denom = np.add.reduceat(w, start)
        value = np.sum(peak + np.log(denom) - z[target])
        return value + 0.5 * (beta @ beta), x.T @ (w / denom[group]) - x_truth + beta

    def regret(beta):
        reward, derivative = _discount(x @ beta, edges, target)
        return 4 * (len(target) - reward) + 0.5 * (beta @ beta), beta - 4 * (x.T @ derivative)

    lower = {0: 1.0e-3, 1: 0.0, 3: 0.0, 5: 0.0}
    bounds = [(lower.get(i), None) for i in range(x.shape[1])]

    def solve(fn, beta):
        result = minimize(
            fn, beta, jac=True, method="L-BFGS-B", bounds=bounds, options={"ftol": 1.0e-12, "maxls": 40}
        )
        require(result.success and np.isfinite(result.x).all(), f"rank fit failed: {result.message}")
        return result.x

    ce = solve(log_loss, np.zeros(x.shape[1]))
    return ce, solve(regret, ce) if utility else None


def fit_partition(data, train, truth):
    require(
        train.dtype == truth.dtype == bool
        and train.shape == data.start.shape
        and train.any()
        and truth.shape == data.owner.shape,
        "invalid training masks",
    )
    keep = train[data.owner]
    hit = np.add.reduceat(truth.astype(int), data.start)
    require(not truth[~keep].any() and hit.max() == 1, "outcome not in fitting support")
    sizes = np.diff(np.r_[data.start, len(keep)])
    hit_keep = keep & (hit[data.owner] == 1)
    offsets = np.r_[0, sizes[train].cumsum()[:-1]]
    starts = np.r_[0, sizes[train & (hit > 0)].cumsum()[:-1]]
    predictions, info = {}, {}

    def record(arm, beta):
        x = data.x[arm]
        k = x.shape[1]
        require(np.isfinite(beta).all(), "invalid fit")
        z = x @ beta[:k]
        predictions[arm] = np.where(np.isfinite(data.fallback), data.fallback, z)
        info[arm] = {
            "slopes": dict(zip(data.names[arm], beta[:k].tolist(), strict=True)),
            "outside": beta[k:].tolist(),
        }

    for arm in (
        "conditional",
        "context",
        "ions",
        PRIMARY,
        "without_origin",
        "neutral_e",
        "unranked",
        "unpriced",
    ):
        record(arm, fit(data.x[arm][keep], data.outside[arm][train], offsets, truth[keep]))
    for arm, rr in (("conditional", "rr"), (PRIMARY, "full_rr")):
        ce, benefit = _focused(data.x[arm][hit_keep], starts, truth[hit_keep], utility=True)
        record("retained" if arm == "conditional" else "full_retained", ce)
        record(rr, benefit)
    return predictions, info
