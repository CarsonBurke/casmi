import numpy as np
import pytest

from scripts.v34.rank_limits import limits, value


def test_disjoint_swaps_charge_the_truth_once():
    f = dict(
        truth=np.array([0, 1, 0, 0, 1, 0], bool),
        start=np.array([0, 4]),
        score=np.array([2.0, 1.0, 0.0, -1.0, 2.0, 0.0]),
        weight=np.array([0.4, 0.6]),
        prior_rr=np.array([0.5, 1.0]),
    )
    p = np.array([[0, 0, 1], [0, 2, 3], [1, 4, 5]])
    np.testing.assert_allclose(value(f, p), [0.2, 0.0, -0.3])
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        value(f, p[[0, 0]])


def test_ties_require_same_decision_except_if_separated_by_channel():
    r = limits(
        np.ones(3), np.array([-1.0, -1.0, 1.0]), np.array([0.1, -0.2, 0.1]), np.array([True, False, False])
    )
    assert r["linear"]["max_gain"] == r["monotone"] == 0
    assert r["by_source"] == r["signed_perfect"] == 0.1
    assert r["all_perfect"] == 0.2


def test_invalid_owner_or_source_flags_cannot_be_indices():
    with pytest.raises(ValueError, match="invalid owner"):
        value(dict(start=np.array([0])), np.array([[-1, 0, 1]]))
    for flags in (np.array([0, 1]), np.array([True])):
        with pytest.raises(ValueError, match="source flags"):
            limits(np.ones(2), -np.ones(2), np.ones(2), flags)
