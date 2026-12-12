"""Conditional insertion into an immutable global search order."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require


@dataclass
class Proposals:
    new: np.ndarray
    owner: np.ndarray
    start: np.ndarray
    within: np.ndarray
    source: np.ndarray

    @classmethod
    def build(cls, menu, physical):
        """Features anchored at the strongest existing structure for each head."""
        x = menu.x["global"]
        new = x[:, 2] == 1
        owner = menu.owner
        start = menu.start
        require(len(physical) == len(x) and np.isfinite(physical).all(), "unbound physical rows")
        require(np.logical_or.reduceat(~new, start).all(), "requires an existing search")

        def relative(col):
            v = physical[:, col].astype(float)
            maximum = np.maximum.reduceat(np.where(new, -np.inf, v), start)
            return v - maximum[owner]

        relative_ret = np.arcsinh(relative(0) / 4)
        relative_tani = 4 * relative(3)
        relative_bits = np.arcsinh(relative(2) / 55)
        within = np.column_stack((relative_ret, relative_tani, relative_bits))
        rank = np.where(new, x[:, 3], -np.inf)

        def top(values):
            best = np.maximum.reduceat(np.where(new, values, -np.inf), start)
            return np.where(np.isfinite(best), best, 0.0)

        source = np.column_stack(
            (
                np.ones(len(start)),
                top(relative_ret + rank) - top(rank),
                top(relative_tani),
                menu.outside["global"][:, 1],
            )
        )
        return cls(new, owner, start, within, source)


def _learn(fun, width, bounds):
    result = minimize(
        fun, np.zeros(width), method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-12}
    )
    require(result.success and np.isfinite(result.x).all(), f"fit failed {result.message}")
    return result.x


def conditional(x, g, owner, y):
    """Learn identity only on train owners where a new structure is the answer."""
    _, start, n = np.unique(owner, return_index=True, return_counts=True)
    require(
        len(start) > 0 and (np.diff(owner) >= 0).all() and (np.add.reduceat(y.astype(int), start) == 1).all(),
        "bad conditional outcomes",
    )
    target = x.T @ y

    def objective(b):
        scores = g + x @ b
        peak = np.maximum.reduceat(scores, start)
        e = np.exp(scores - np.repeat(peak, n))
        sums = np.add.reduceat(e, start)
        loss = (peak + np.log(sums)).sum() - scores[y].sum() + 0.5 * b @ b
        return loss, x.T @ (e / np.repeat(sums, n)) - target + b

    return _learn(objective, x.shape[1], [(0, None)] * x.shape[1])


def binary(x, offset, y):
    """A source offset on queries offering any new keys, with a free intercept."""
    require(y.any() and (~y).any() and np.isfinite(offset).all(), "inestimable binary target")

    def objective(b):
        z = offset + x @ b
        penalty = b.copy()
        penalty[0] = 0
        loss = np.logaddexp(0, np.where(y, -z, z)).sum() + 0.5 * penalty @ penalty
        return loss, x.T @ (expit(z) - y) + penalty

    return _learn(objective, 4, [(None, None), (0, None), (0, None), (None, 0)])


def source_terms(p, g, outside):
    """Preserve the outside logit as part of the competition for new keys."""
    old = np.logaddexp(outside, np.logaddexp.reduceat(np.where(p.new, -np.inf, g), p.start))
    new = np.where(p.new, g, -np.inf)
    return old, np.maximum.reduceat(new, p.start), np.logaddexp.reduceat(new, p.start)


def fit(p, g, outside, train, truth):
    old, best, _ = source_terms(p, g, outside)
    event = np.logical_or.reduceat(truth & p.new, p.start)
    take = train & np.isfinite(best)
    key = p.new & (train & event)[p.owner]
    beta = conditional(p.within[key], g[key], p.owner[key], truth[key])
    odds = binary(p.source[take], (best - old)[take], event[take])
    return beta, odds


def issue(p, g, outside, beta, odds):
    """The conditional distribution sums to exactly the specified source mass."""
    old, best, original = source_terms(p, g, outside)
    discovery = best + p.source @ odds
    h = g + p.within @ beta
    norm = np.logaddexp.reduceat(np.where(p.new, h, -np.inf), p.start)
    result = {}
    parent = p.owner[p.new]
    for arm, total in (("anchor", discovery), ("redistribute", original)):
        values = g.copy()
        values[p.new] = h[p.new] + (total[parent] - norm[parent])
        require(np.allclose(source_terms(p, values, outside)[2], total, atol=1e-11, rtol=0), "changed mass")
        require(np.array_equal(values[~p.new], g[~p.new]), "search evidence changed")
        result[arm] = values
    result["tail"] = np.where(p.new, np.nan, g)
    return result, {"global": expit(original - old), "anchor": expit(discovery - old)}
