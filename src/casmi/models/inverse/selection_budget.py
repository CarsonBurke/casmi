"""Allocate physical-reader positions by their expected contribution to RR@25.

The initial paid prefix is measured. Remaining candidates keep product order
and have exchangeable, independent background log-likelihood increments.
Only the pilot and product scores enter the policy.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

PAID = 25
BASE = 128
MODES = ("fixed", "confidence", "coverage", "static", "value")


def confidence(width, log_peak):
    """Inverse-root confidence under the same depth limits as 39953."""
    if width.shape != log_peak.shape or (width < 0).any() or not np.isfinite(log_peak).all():
        raise ValueError("invalid confidence observations")
    priority = np.exp(-0.5 * log_peak)
    lower, upper = np.minimum(width, 32), np.minimum(width, 1024)
    budget = np.minimum(width, BASE).sum()
    low, high = 0.0, 1024 / priority.min()
    for _ in range(48):
        scale = 0.5 * (low + high)
        if np.clip(scale * priority, lower, upper).sum() <= budget:
            low = scale
        else:
            high = scale
    solution = np.clip(low * priority, lower, upper)
    counts = np.floor(solution).astype(np.int64)
    remaining = budget - counts.sum()
    order = np.argsort(-np.where(counts < upper, solution - counts, -1), kind="stable")
    counts[order[:remaining]] += 1
    if counts.sum() != budget or (counts > upper).any() or (counts < lower).any():
        raise ValueError("confidence apportionment failed")
    return counts


def moments(prior, evidence, tail):
    """Background mean log likelihood and variance from two moment constraints."""
    if not (
        prior.shape == evidence.shape == (PAID,)
        and np.isfinite(prior).all()
        and np.isfinite(evidence).all()
        and np.isfinite(tail)
    ):
        raise ValueError("invalid physical pilot")
    response = evidence.astype(np.float64)
    actual = prior + response
    prefix = np.logaddexp.reduce(actual)
    weight = -np.expm1(np.minimum(actual - prefix, 0))
    weight /= weight.sum()
    center = weight @ response
    use = weight > 0
    log_mean = np.logaddexp.reduce(response[use] + np.log(weight[use]))
    sigma = np.sqrt(2 * max(log_mean - center, 0.0))
    partition = np.logaddexp(prefix, tail + log_mean)
    return np.sort(actual)[::-1] - partition, log_mean - partition, sigma


@njit(cache=True)
def _option(price, threshold, sigma):
    """Mean normalized mass above strike and the probability of crossing it."""
    if threshold == -np.inf:
        return math.exp(price), 1.0
    if threshold == np.inf:
        return 0.0, 0.0
    if sigma == 0.0:
        return max(math.exp(price) - math.exp(threshold), 0.0), (1.0 if price > threshold else 0.0)
    z = (threshold - price) / sigma + 0.5 * sigma
    s = 0.5 * math.erfc(z / math.sqrt(2.0))
    weight = 0.5 * math.erfc((z - sigma) / math.sqrt(2.0))
    if z < 32:
        # threshold = price + sigma*z - .5*sigma² <= price + 512.
        offset = math.exp(threshold) * s
    else:
        # For extreme tails avoid evaluating exp(threshold) independently.
        y = 1 / (z * z)
        mills = (1 + y * (-1 + y * (3 + y * (-15 + y * (105 - y * 945))))) / z
        offset = math.exp(price - 0.5 * (z - sigma) ** 2) * mills / math.sqrt(2 * math.pi)
    return max(math.exp(price) * weight - offset, 0.0), s


@njit(cache=True)
def _integrate(grid, paid, mean, sigma):
    """Upper and lower monotone quadrature for the incremental decision utility.

    At threshold t, H[k] is E[1/(1+k+N)] with the reciprocal truncated at
    rank 25 and N the number of earlier extra candidates exceeding t. A new
    Bernoulli exceedance yields a two-term recursion. Between two knots the
    known count k is constant and H is monotone in t. Integrate the candidate
    tail on each interval exactly by differencing call values at its ends.
    """
    m = len(grid)
    pressure = np.empty((m, PAID + 1))
    rank = np.empty(m - 1, np.int64)
    for b in range(m):
        for k in range(PAID):
            pressure[b, k] = 1.0 / (k + 1)
        pressure[b, PAID] = 0.0
        if b < m - 1:
            rank[b] = np.count_nonzero(paid > grid[b])
    survival = np.empty(m)
    option = np.empty(m)
    labels = np.zeros((len(mean), 3))
    for i, x in enumerate(mean):
        for b in range(m):
            option[b], survival[b] = _option(x, grid[b], sigma)
        direct = lo = hi = 0.0
        for b in range(m - 1):
            area = max(option[b] - option[b + 1], 0.0)
            r = rank[b]
            direct += area / (1 + r)
            lo += area * pressure[b, r]
            hi += area * pressure[b + 1, r]
            p = survival[b]
            if p > 0.0:
                for k in range(PAID):
                    pressure[b, k] += p * (pressure[b, k + 1] - pressure[b, k])
        labels[i, 0] = direct
        labels[i, 1] = lo
        labels[i, 2] = hi
    return labels


def values(prior, evidence, tail, *, subdivisions=2):
    """Marginal value along a decreasing product prefix extending beyond rank 25.

    tail is logsumexp over all raw offers outside the physical pilot. Return
    static, lower and upper dynamic values at each additional candidate.
    """
    if (
        prior.ndim != 1
        or len(prior) <= PAID
        or not np.isfinite(prior).all()
        or (np.diff(prior) > 0).any()
        or tail < prior[PAID] - 1e-10
        or subdivisions < 1
    ):
        raise ValueError("invalid additional candidates")
    pilot, shift, sigma = moments(prior[:PAID], evidence, tail)
    mean = prior[PAID:] + shift
    # Include all pilot discontinuities. Additional knots span both tails of
    # the next candidate's likelihood-weighted and unweighted response.
    steps = np.arange(-8 * subdivisions, 8 * subdivisions + 1) / subdivisions
    grid = np.unique(
        np.r_[pilot, mean[0] + sigma * (steps + sigma / 2), mean[0] + sigma * (steps - sigma / 2), np.inf]
    )
    result = _integrate(grid[grid >= pilot[-1]], pilot, mean, sigma)
    if (
        not np.isfinite(result).all()
        or (result < 0).any()
        or (result[:, 2] > result[:, 0] + 1e-12).any()
        or (result[:, 1] > result[:, 2] + 1e-12).any()
        or np.max(np.diff(result[:, 0]), initial=0) > 1e-12
    ):
        raise ValueError("invalid marginal utility")
    # A costlier unseen competitor with lower prior can never contribute
    # more. Tighten bounds using monotonicity before apportionment.
    result[:, 0] = np.minimum.accumulate(result[:, 0])
    result[:, 1] = np.maximum.accumulate(result[::-1, 1])[::-1]
    result[:, 2] = np.minimum.accumulate(result[:, 2])
    return result


def allocate(offset, merit, mass, budget):
    """Globally optimal unit-cost allocation for sorted nonincreasing increments.

    offset indexes only the optional suffix. Product mass breaks ties, then
    physical owner order and candidate rank. Covers exactly the requested
    number of new slots.
    """
    n = np.diff(offset)
    if not (
        offset.ndim == 1
        and len(offset) > 0
        and offset[0] == 0
        and (n >= 0).all()
        and merit.shape == mass.shape == (offset[-1],)
        and 0 <= budget <= len(merit)
        and np.isfinite(merit).all()
        and np.isfinite(mass).all()
    ):
        raise ValueError("bad allocation geometry")
    if budget == 0:
        return np.zeros_like(n)
    if budget == len(merit):
        return n
    cut = np.partition(merit, -budget)[-budget]
    take = merit > cut
    missing = budget - int(take.sum())
    ties = np.flatnonzero(merit == cut)
    if len(ties) > missing:
        ties = ties[np.argsort(-mass[ties], kind="stable")[:missing]]
    take[ties] = True
    prefix = np.r_[0, take.cumsum()][offset]
    sizes = np.diff(prefix)
    rows = np.flatnonzero(sizes > 0)
    last = np.flatnonzero(take)[prefix[rows + 1] - 1]
    if sizes.sum() != budget or not np.array_equal(last, offset[rows] + sizes[rows] - 1):
        raise ValueError("nonprefix allocation")
    return sizes
