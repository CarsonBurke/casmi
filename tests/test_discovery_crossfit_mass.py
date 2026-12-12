from itertools import combinations

import numpy as np
import pytest

from scripts.discovery import crossfit_mass as mass


@pytest.mark.parametrize("n,m,h", [(1, 2, 1), (4, 4, 2), (5, 4, 3), (7, 3, 0), (10, 4, 2), (10, 3, 3)])
def test_expected_variance_matches_literal_conditional_draws(n, m, h):
    prices = np.linspace(-2, 3, n + 1)
    eligible = np.ones(n + 1, dtype=bool)
    eligible[-1] = False
    _, _, _, _, variation = mass.row_stats(prices, n, eligible, (h,))
    expected = variation[0] * mass.variance_factor([n], h, m)[0]
    terms = np.exp(prices) / np.exp(prices).sum()
    errors = []
    for trial in combinations(range(n), min(n, m)):
        tail = [i for i in trial if i < n - h]
        if not tail and n > h:
            residual = np.array([(n - h) * terms[j] for j in range(n - h)])
        else:
            residual = terms[tail].sum() * (n - h) / max(1, len(tail))
        errors.append(np.mean((residual - terms[: n - h].sum()) ** 2))
    assert expected == pytest.approx(np.mean(errors))


def test_zero_inventory_singleton_and_other_measured_alternatives():
    for levels in ([0], [0, 0.1]):
        x = np.array(levels)
        n, rank, top, fraction, variation = mass.row_stats(x, 0, np.zeros(len(x), dtype=bool))
        assert n == top == 0 and rank == len(x) and not variation.any() and not fraction.any()
    z = np.array([1.0, 0.0, 0.0, 1.0, 50.0])
    for shift in [-5000.0, 0.0, 2000.0]:
        n, rank, top, f, v = mass.row_stats(z + shift, 1, np.array([1, 0, 1, 1, 0], dtype=bool))
        assert n == 3 and rank == 4 and top == pytest.approx(np.e / (2 * np.e + 2))
        assert f[1] == pytest.approx(0.5) and f[3] == 0 and not v[2:].any()
    with pytest.raises(ValueError):
        mass.row_stats(z, 0, np.ones(5, dtype=bool))
