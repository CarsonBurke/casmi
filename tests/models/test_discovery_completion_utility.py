import numpy as np
import pytest

from casmi.models.inverse import completion_utility as utility


def test_one_more_rival_at_boundary_costs_the_entire_last_prize():
    values = np.arange(25)[::-1].astype(float)
    threshold, rr, first = utility.steps(values, 24, np.array([0.0, 1.0]))
    np.testing.assert_array_equal(threshold, [1.0, 0.0])
    np.testing.assert_allclose(rr, [1 / 25, 0.0])
    np.testing.assert_array_equal(first, [0.0, 0.0])


def test_ties_and_crossings_conserve_available_utility():
    _, rr, first = utility.steps(np.array([0.0, 0.0, 0.0]), 1, np.arange(100).astype(float))
    assert rr.sum() == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert first.sum() == pytest.approx(1 / 3)


def test_held_outcomes_cannot_change_fitted_shifts():
    z = np.zeros((8, 1))
    a = np.arange(8) % 2 == 0
    train = np.arange(8) < 6
    table = utility.events(z, z, a[:, None], ~a[:, None])
    expected = utility.evaluate(z, table, train, ~train, ~a, 0.2)
    table["h"][~train] = False
    np.testing.assert_array_equal(expected, utility.evaluate(z, table, train, ~train, ~a, 0.2))
    with pytest.raises(ValueError):
        utility.evaluate(z, table, train, train, a, 0.5)
