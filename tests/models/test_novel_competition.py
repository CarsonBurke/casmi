from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp

from casmi.inverse import completion_hazard as baseline
from casmi.inverse.novel_competition import compete


def test_all_three_slot_aliases_match_reference():
    identity = np.array(list(product(range(-1, 3), repeat=3)))
    n = len(identity)
    offers = np.broadcast_to(
        np.array([[1.0, 3.0, -1.0], [1.0, -np.inf, 1.0], [-np.inf] * 3])[:, None], (3, n, 3)
    )
    delta = np.broadcast_to(np.array([3.0, -3.0, 0.0]), (n, 3))
    db = np.broadcast_to(np.array([0.2, 1.1, -np.inf]), (n, 3))
    prior = db - 0.2
    old, free, preserve = compete(prior, db, offers, delta, identity)
    for i, keys in enumerate(identity):
        for a, offer in enumerate(offers[:, i]):
            expected = baseline.compete(db[i, :2], prior[i, :2], offer, delta[i], keys)
            np.testing.assert_allclose(preserve[a, i], expected[0], atol=1e-14)
            np.testing.assert_allclose(free[a, i], expected[1], atol=1e-14)
            np.testing.assert_allclose(old[a, i], baseline.distinct(offer, keys) + logsumexp(prior[i, :2]))


def test_absent_catalogue_keeps_best_correction():
    before = np.array([[[1.0, 3.0, 5.0]]])
    db = np.array([[-np.inf]])
    old, free, preserve = compete(db, db, before, np.array([[3.0, -1.0, 0.0]]), np.array([[2, 2, -1]]))
    np.testing.assert_array_equal(old, [[[-np.inf, 3.0, -np.inf]]])
    np.testing.assert_array_equal(free, [[[4.0, -np.inf, -np.inf]]])
    np.testing.assert_array_equal(preserve, [[[3.0, -np.inf, -np.inf]]])


@pytest.mark.parametrize("bad", [np.inf, np.nan, -np.inf])
def test_invalid_corrections(bad):
    with pytest.raises(ValueError):
        compete(
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 1, 2)),
            np.array([[bad, 1.0]]),
            np.array([[1, 2]]),
        )
