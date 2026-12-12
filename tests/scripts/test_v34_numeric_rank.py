from itertools import product

import numpy as np
import pytest

from casmi.metric import grouped_rr
from scripts.v34.numeric_rank import Bounds, rank_bounds


def test_random_boxes_against_all_corners_and_centres():
    rng = np.random.default_rng(341)
    for _ in range(80):
        n = rng.integers(1, 7)
        truth = rng.integers(n)
        # Binary fractions give exactly representable endpoints. Exercise
        # tolerance transitions at both signs and on either side of |x|=1.
        unit = rng.choice([1.0, 2.0**-17, 2.0**-15])
        logits = rng.choice([-3, -1, 0, 1, 3]) + unit * rng.integers(-4, 5, n)
        error = unit * rng.integers(0, 4, n)
        got = rank_bounds(logits, error, truth)
        cases = logits + error * np.array(list(product((0, -1, 1), repeat=n)))
        order = np.argsort(-cases, axis=1, kind="stable")
        ranks = (order == truth).argmax(axis=1) + 1
        grades = grouped_rr(
            np.arange(len(cases)) * n, np.tile(np.arange(n) == truth, len(cases)), cases.ravel()
        )
        for actual, values in [(got.rank, ranks), (got.rr25, 1 / ranks), (got.expected_rr25, grades)]:
            assert actual == Bounds(values[0], values.min(), values.max())


def test_contact_uses_input_priority_and_stable_rr_differs_from_expected():
    first = rank_bounds([1, 2], 0.5, 0)
    last = rank_bounds([2, 1], 0.5, 1)
    assert first.rank.delta == (-1, 0)
    assert first.rr25.delta == (0, 0.5)
    assert last.rank.delta == last.rr25.delta == (0, 0)
    assert last.expected_rr25.delta == first.expected_rr25.delta == (0, 0.25)


def test_cutoff_and_tie_across_last_paid_rank():
    result = rank_bounds([2] * 24 + [1, 1], [0] * 25 + [0.25], 24)
    assert result.rank == Bounds(25, 25, 26)
    assert result.rr25.delta == (-1 / 25, 0)
    assert result.expected_rr25.reference == pytest.approx(1 / 50)
    assert result.expected_rr25.delta == pytest.approx((-1 / 50, 1 / 50))


def test_sub_ulp_radius_cannot_round_outward_into_a_tie():
    high = np.nextafter(1.0, 2.0)
    gap = high - 1.0
    for truth in (0, 1):
        got = rank_bounds([1, high], 0.75 * gap, truth)
        assert got.rank.delta == (0, 0)
        assert got.expected_rr25 == Bounds(0.75, 0.75, 0.75)
    assert rank_bounds([1, high], gap, 0).rank.delta == (-1, 0)


@pytest.mark.parametrize(("scores", "truth"), [([], None), ([2], None), ([np.nan, 2], 0)])
def test_miss(scores, truth):
    result = rank_bounds(scores, 1, truth)
    assert result.rank is None
    assert result.rr25 == result.expected_rr25 == Bounds(0, 0, 0)


def test_unscored_rival_never_counts():
    result = rank_bounds([np.nan, -5], 10, 1)
    assert result.rank == result.rr25 == result.expected_rr25 == Bounds(1, 1, 1)


@pytest.mark.parametrize(
    ("scores", "error", "truth"),
    [
        ([1], -1, 0),
        ([1], np.inf, 0),
        ([1], np.nan, None),
        ([1, 2], [0], 1),
        ([[1]], 0, 0),
        ([np.inf], 1, 0),
        ([1e308], 1e308, 0),
        ([1], 0, -1),
        ([1], 0, 1),
        ([1], 0, False),
        ([1], 0, 0.5),
    ],
)
def test_reject_invalid_envelopes(scores, error, truth):
    with pytest.raises(ValueError):
        rank_bounds(scores, error, truth)
