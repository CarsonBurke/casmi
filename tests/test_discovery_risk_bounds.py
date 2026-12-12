import itertools
import math

import numpy as np
import pytest

from scripts.discovery.risk_bounds import audit, bounds


def test_bounds_bracket_enumeration_including_the_event_of_nondraw():
    rivals = [5.0, 0.7, 1.5, 2.5, 3.1, 0.1]
    t, n, m = 3.5, len(rivals), 3
    full, lower, upper, corrected, limit, w = bounds(t, rivals[0], sum(rivals[1:]), n, draws=m)
    samples = []
    for subset in itertools.combinations(range(n), m):
        if 0 not in subset:
            samples.append((0, 0))
            continue
        x = rivals[0]
        rest = sum(rivals[j] for j in subset if j != 0)
        s = t + w * (x + rest)
        d = t + x + (n - 1) / (m - 1) * rest
        samples.append((w * x / s, w * x / math.sqrt(s * d)))
    ordinary, conditional = np.mean(samples, axis=0)
    assert full == pytest.approx(rivals[0] / (t + sum(rivals)))
    assert lower <= ordinary <= upper
    assert corrected <= conditional <= limit


def test_census_and_single_extreme_opponent():
    assert audit(np.log(np.array([3, 7, 11, 1])), 2) == pytest.approx([7 / 22] * 5 + [1])
    assert audit(np.array([1.0]), 0) == (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    full, lo, hi, a, b, _ = bounds(1.0, 1.0, 0.0, 10000)
    assert full == 0.5 and lo == hi and a == b
    assert a == pytest.approx(math.sqrt(full * hi))
