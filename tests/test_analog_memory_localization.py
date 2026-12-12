"""Conditional site accuracy and conserved opportunity bookkeeping."""

import numpy as np

from scripts.discovery import analog_memory_localization as inspect


def test_repeated_parent_channels_and_sibling_weights():
    part, rank, donor = inspect.ingredients(
        np.array([0, 1, 0, 1, 0]),
        np.array([0, 0, 1, 1, 2]),
        np.array([2, 2, 3]),
        np.array([4, -1, 0]),
        np.array([2.0, 1.0]),
    )
    np.testing.assert_allclose(np.exp(part), [[2, 1.5, 2 / 3], [1, 2, 0.5]])
    np.testing.assert_array_equal(rank, (0, 4))
    assert donor.all()


def test_attribution_symmetry_and_top25_boundary():
    value = np.array([[0, 0, 0, 1, 0, 0, 0, 1]], np.float64)
    np.testing.assert_allclose(inspect.attribution(value), [[0.5, 0.5, 0]])
    scores = np.zeros((26, 1))
    scores[:24] = 1.0
    np.testing.assert_allclose(inspect.drawing_rr(scores, np.arange(26) == 25), [0.5 / 25])
    scores[-2:] = -np.inf
    scores[-1] = 2
    np.testing.assert_allclose(inspect.drawing_rr(scores, np.arange(26) >= 24), [1.0])


def test_tied_positions_zero_gradient():
    stats = inspect.credit(np.ones((3, len(inspect.NAMES))), 1)
    np.testing.assert_allclose(stats[0], [0.5, (1 + 0.5 + 1 / 3) / 3, 1 / 3, 1, 0], atol=1e-10)
