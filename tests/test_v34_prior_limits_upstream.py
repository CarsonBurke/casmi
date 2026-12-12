from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.stats import rankdata

from scripts.v34.prior_limits_upstream import Search, optimize, rr_bounds


def sample():
    # Slot 0 has two aliased drawings. An unretained fourth search key sets
    # some ranks. Slot 2 is writer exclusive. The second owner is fallback.
    return Search(
        start=np.array([0, 3, 5]),
        key=np.array([0, 1, -1, 4, 5]),
        owner_start=np.array([0, 4, 6]),
        raw_start=np.array([0, 2, 3, 4, 5, 6, 7]),
        score=np.array([1.0, -2.0, 1.0, 0.5, 2.0, 1.0, 3.0]),
        catalogue=np.array([0.0, 4.0, -3.0, 0.5, -1.0, 0.0, -4.0]),
        likelihood=np.array([0.0, -2.0, -1.0, 1.0, 2.0, 2.0, 1.0]),
        constant=np.array([[0.0, -0.1, -0.7, 0.0, 0.0], [0.2, 0.0, -0.8, 0.0, 0.0]]),
        coeff=np.array(
            [
                [[1.0, 1.0, 0.0, 0.0, 0.0], [0.3, 0.3, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]],
                [[0.1, 0.1, 0.0, 0.0, 0.0], [0.8, 0.8, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]],
            ]
        ),
    )


def expected(s, x, y):
    m = np.maximum.reduceat(s.score + x * s.catalogue + y * s.likelihood, s.raw_start[:-1])
    first = m[:4]
    result = s.constant.copy()
    result[:, :2] -= s.coeff[:, 0, :2] * np.log(rankdata(-first, method="average")[:2])
    result[:, :2] -= s.coeff[:, 1, :2] * np.log1p(first.max() - first[:2])
    result[:, 3:] = m[4:]
    return result


@pytest.mark.slow(reason="First use compiles the Numba comparison kernel")
def test_unretained_rank_aliases_writer_fallback_and_intervals():
    s = sample()
    s.validate()
    truth = np.array([True, False, False, False, True])
    active = np.array([0, 1])
    slots, offsets, bounds = s.issue(active, radius=(1.0, 1.0))
    assert slots.tolist() == list(range(5))
    np.testing.assert_allclose(bounds[0], expected(s, 0.0, 0.0))
    mid, low, high = rr_bounds(truth, offsets, bounds)
    assert (low <= mid).all() and (mid <= high).all()
    for x, y in product(np.linspace(-1, 1, 7), repeat=2):
        point = s.issue(active, center=(x, y))[2][0]
        np.testing.assert_allclose(point, expected(s, x, y))
        assert (point >= bounds[1]).all() and (point <= bounds[2]).all()
        exact = rr_bounds(truth, offsets, np.repeat(point[None], 3, axis=0))[0]
        assert (exact >= low).all() and (exact <= high).all()
    assert s.issue(np.array([1]))[0].tolist() == [3, 4]
    w = np.array([0.6, 0.4])
    cert = optimize(s, truth, w, (1, 1), mid @ w, budget=60)
    np.testing.assert_allclose(cert["lower"], [1.0, 1.0])
    np.testing.assert_allclose(cert["upper"], cert["lower"])


def test_invalid_search_offsets_and_negative_coefficients_rejected():
    s = sample()
    with pytest.raises(ValueError, match="owner"):
        replace(s, key=np.array([4, 1, -1, 4, 5])).validate()
    with pytest.raises(ValueError, match="coefficient"):
        replace(s, coeff=-s.coeff).validate()
    with pytest.raises(ValueError, match="offset"):
        replace(s, raw_start=np.array([0, 0, 3, 4, 5, 6, 7])).validate()


def test_symmetric_average_over_all_coalitions_and_hybrid_interactions():
    from scripts.v34.prior_limits_decompose import contrast_matrix

    labels, m = contrast_matrix()
    c, g, h, likelihood = ((np.arange(16) >> j) & 1 for j in range(4))
    value = 12 + 3 * c + 2 * g - 4 * h + 10 * likelihood + 6 * c * g - 9 * g * h * likelihood
    marginal = m @ value
    np.testing.assert_allclose(marginal[:4], [6, 2, -7, 7], atol=1e-12)
    np.testing.assert_allclose(marginal[labels.index("CG")], 6.0, atol=1e-12)
    np.testing.assert_allclose(marginal[labels.index("GH")], -4.5, atol=1e-12)
    np.testing.assert_allclose(marginal[labels.index("CH")], 0.0, atol=1e-12)


def test_one_offset_per_owner_without_count_bias_and_fail_closed_on_heterogeneity():
    from scripts.v34.prior_limits_channels import constant_law, offsets

    owner = np.array([0, 0, 0, 0, 1, 1, 2])
    generated = np.array([False, True, True, True, False, True, False])
    hybrid = np.array([0.25, -2.75, -2.75, -2.75, 0.0, -1.0, 0.1])
    anchor, delta, stats = offsets(owner, generated, hybrid)
    np.testing.assert_allclose(anchor + delta, hybrid)
    assert stats["mean"] == -2.0 and stats["range"] == [-3.0, 0.0]
    assert stats["both_owners"] == 2
    hybrid[1] = -2.5
    constant, keys, stats = constant_law(sample(), dict(H=hybrid, generated=generated))
    assert constant is None and keys == {} and stats["max_spread"] == 0.25
