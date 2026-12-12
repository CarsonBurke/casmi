"""Exact finite-population stress tests for three sampled catalogue normalizers.

Only synthetic logits enter. Rows are distinct count states, columns are
groups of exchangeable logits. The first column is always the exact mass.
"""

from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from casmi import usage

RULES = ("ordinary", "delta", "moment")


class Population(NamedTuple):
    tail: int
    strong: int
    strong_total: float
    weak_total: float


@lru_cache(maxsize=64)
def distribution(tail, strong, head=8, draws=32):
    """Enumerate the joint law of exact-head overlap and tail strata."""
    if not 0 <= strong <= tail or head < 0 or draws < 0:
        raise ValueError("invalid finite population")
    n = min(draws, tail + head)
    total = math.comb(tail + head, n)
    counts, probability = [], []
    for k in range(max(0, n - head), min(tail, n) + 1):
        multiplicity = math.comb(head, n - k)
        for i in range(max(0, k - (tail - strong)), min(strong, k) + 1):
            ways = multiplicity * math.comb(strong, i) * math.comb(tail - strong, k - i)
            counts.append((i, k - i))
            probability.append(ways / total)
    if not math.isclose(math.fsum(probability), 1.0, abs_tol=2e-15):
        raise ValueError("incomplete subset accounting")
    return np.array(counts), np.array(probability)


def normalizers(exact, weights, size, counts):
    """Return each normalizer and derivatives per observed logit in each count state.

    Shapes are (states, rules) and (states, rules, 1 + tail strata).
    An empty sampled stratum has zero gradient. An exhaustive singleton
    incurs zero uncertainty. A non-exhaustive singleton cannot estimate it.
    """
    counts = np.asarray(counts)
    weights = np.asarray(weights, dtype=float)
    if (
        exact <= 0
        or not np.isfinite(exact)
        or size < 0
        or counts.ndim != 2
        or counts.dtype.kind not in "iu"
        or weights.shape != (counts.shape[1],)
        or not np.all(np.isfinite(weights) & (weights > 0))
        or np.any(counts < 0)
    ):
        raise ValueError("invalid sample")
    k = counts.sum(axis=1)
    if np.any((k > size) | ((k < 2) & (k != size))):
        raise ValueError("unsupported sample size")
    # An empty population gives exactly the ordinary normalizer.
    expansion = size / np.maximum(k, 1)
    sampled = np.where(counts > 0, weights * expansion[:, None], 0.0)
    z = exact + (counts * sampled).sum(axis=1)
    p = sampled / z[:, None]
    tail_mass = (counts * p).sum(axis=1)
    b = (size - k) / max(size, 1)
    centered = p - (tail_mass / np.maximum(k, 1))[:, None]
    slope = (b * k / np.maximum(k - 1, 1))[:, None] * centered
    relative = (counts * centered * slope).sum(axis=1)
    ordinary = np.column_stack((exact / z, p))
    direction = np.column_stack((np.zeros_like(z), slope))
    delta = ordinary * (1.0 + direction - relative[:, None])
    moment = ordinary * (1.0 + direction) / (1.0 + relative[:, None])
    loss = np.log(z)[:, None] + 0.5 * np.column_stack((np.zeros_like(z), relative, np.log1p(relative)))
    return loss, np.stack((ordinary, delta, moment), axis=1)


def summarize(case, *, head=8, draws=32):
    """Average over subsets, retaining individual gradient error including omissions."""
    m, h, strong_total, weak_total = case
    if not 0 < h < m:
        raise ValueError("both strata required")
    counts, prob = distribution(m, h, head, draws)
    sizes = np.array([1, h, m - h])
    weights = np.array([1.0, strong_total / h, weak_total / (m - h)])
    desired = weights / (1 + strong_total + weak_total)
    loss, deriv = normalizers(1.0, weights[1:], m, counts)
    counts = np.column_stack((np.ones(len(prob), dtype=int), counts))
    aggregate = deriv * counts[:, None, :]
    if not np.allclose(aggregate.sum(axis=2), 1.0, atol=2e-14, rtol=0):
        raise ValueError("lost translation equivariance")
    exp = np.einsum("i,ijk->jk", prob, aggregate)
    # A group with count c and population n contributes c observed errors
    # plus n-c individual omitted logit errors. Squaring a group total would
    # incorrectly cancel the negative correlation from fixed-size sampling.
    residual = (deriv - desired) ** 2 * counts[:, None, :]
    residual += ((sizes - counts) * desired**2)[:, None, :]
    return dict(
        log_error=prob @ loss - math.log(1 + strong_total + weak_total),
        bias_l1=np.abs(exp - desired * sizes).sum(axis=1),
        mse=prob @ residual.sum(axis=2),
        strongest_fraction=exp[:, 1] / (h * desired[1]),
        negative_probability=prob @ (deriv < 0).any(axis=2),
        minimum_gradient=deriv.min(axis=(0, 2)),
    )


def cases():
    amounts = (0.01, 0.1, 1.0, 10.0, 100.0)
    for m in (25, 48, 128, 256, 1024, 10_000):
        sizes = sorted({1, 2, 4, 8, 16, max(m // 100, 1), m // 20, m // 10, m // 4, m // 2})
        for h in sizes:
            for high, low in itertools.product(amounts, repeat=2):
                if high * (m - h) > low * h:
                    yield Population(m, h, high, low)


def sweep():
    grid = list(cases())
    metrics = [summarize(case) for case in grid]
    result = dict(rules=RULES, count=len(grid))

    def value(key):
        return np.stack([row[key] for row in metrics])

    def example(i):
        return dict(case=grid[i]._asdict(), **{k: v.tolist() for k, v in metrics[i].items()})

    for key in ("log_error", "bias_l1", "mse"):
        values = abs(value(key))
        paired = values[:, 0, None] - values
        result[key] = dict(
            improved=(paired > 1e-13).sum(axis=0).tolist(),
            worsened=(paired < -1e-13).sum(axis=0).tolist(),
            mean=values.mean(axis=0).tolist(),
            median=np.median(values, axis=0).tolist(),
        )
    g = value("bias_l1")
    result.update(
        max_gain=example(np.argmax(g[:, 0] - g[:, 2])),
        max_loss=example(np.argmax(g[:, 2] - g[:, 0])),
        highest_reversal=example(np.argmax(value("negative_probability")[:, 1])),
        lowest_derivative=example(np.argmin(value("minimum_gradient")[:, 1])),
        reversal_cells=(value("negative_probability") > 0).sum(axis=0).tolist(),
    )
    for key, case in (
        ("tied", Population(10000, 1, 1, 0.009999)),
        ("diffuse", Population(10000, 1000, 0.9, 0.9)),
        ("dominant", Population(10000, 1, 4, 0.009999)),
    ):
        result[key] = dict(case=case._asdict(), **{k: v.tolist() for k, v in summarize(case).items()})
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        print(json.dumps(sweep(), allow_nan=False, indent=2))
    print(usage.process(), scope.report())
