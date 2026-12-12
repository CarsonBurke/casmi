from itertools import product

import numpy as np
import pytest

from scripts.discovery import prefix_bound as bound


def test_upper_sets_equal_brute_force_and_preserve_ties():
    x = np.array([[1, 1], [1, 1], [0, 0], [0, 2], [2, 1], [1, 3]])
    v = np.array([1, -0.8, 0.6, -1.0, -0.2, -0.1])
    allowed = [
        np.array(r)
        for r in product(range(2), repeat=len(v))
        if all(r[i] <= r[j] for i in range(len(r)) for j in range(len(r)) if (x[j] >= x[i]).all())
    ]
    assert bound.monotone(x, v) == pytest.approx(max(r @ v for r in allowed))
    z = np.zeros((len(x), 6))
    z[:, 1] = 0.5
    z[:, 2] = 0.5 + 0.5 * v
    assert bound.upper(z, x, np.ones(len(v)), 1) == pytest.approx(0.5 * max(r @ v for r in allowed))
    z[:, 3:] = [
        [0.5, 0.25, 0.1],
        [0.1, 0.25, 0.5],
        [0.1, 0.2, 0.15],
        [0.3, 0.1, 0.7],
        [0.1, 0.6, 0.8],
        [0.4, 0.4, 0.45],
    ]
    relaxed = bound.upper(z, x, np.ones(len(v)), 2)
    for a, b in product(allowed, repeat=2):
        if (a >= b).all():
            assert relaxed >= (z[np.arange(len(x)), 3 + a + b] - z[:, 3]).sum() - 1e-12
