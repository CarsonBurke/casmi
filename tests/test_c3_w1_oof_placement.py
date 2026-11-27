import numpy as np

from casmi.metric import expected_rr
from scripts.editsearch.c3_w1_oof_placement import ACTIONS, expected_cost, placements, posterior


def test_multiple_keys_at_a_tie_boundary_keep_incumbent_ties():
    # Three incumbent keys tie at the top. Slots two and three both resolve to gap four.
    gaps = np.array([[1, 4, 4, 5]])
    base = expected_rr(np.array([0]), np.array([2]))
    ranks, damage = placements(gaps, np.array([1]), np.array([3]), base)

    late = ACTIONS.index((2, 3, 5))
    first = ACTIONS.index((1, 2, 3))
    assert ranks[0, late].tolist() == [4, 5, 7]
    assert damage[0, late] == 0
    assert ranks[0, first].tolist() == [1, 5, 6]
    assert np.isclose(base[0] - damage[0, first], expected_rr(np.array([1]), np.array([2]))[0])


def test_fit_ignores_held_exact_keys_and_held_displacement_costs():
    owners = np.repeat(np.arange(6), 2)
    features = np.arange(12, dtype=float)[:, None]
    fit = np.array([True, True, True, True, False, False])
    truth = np.array([True, False, False, True, False, False] * 2)
    shifted = truth.copy()
    shifted[~fit[owners]] = ~shifted[~fit[owners]]
    a, _ = posterior(features, owners, truth, fit)
    b, _ = posterior(features, owners, shifted, fit)
    assert np.array_equal(a, b)
    assert np.all(a.reshape(6, 2).sum(1) < 1)

    query = features[::2]
    losses = np.arange(12, dtype=float).reshape(6, 2)
    changed = losses.copy()
    changed[~fit] = 100
    assert np.array_equal(expected_cost(query, losses, fit), expected_cost(query, changed, fit))
