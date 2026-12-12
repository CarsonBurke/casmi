"""Physical population and counterfactual price identities."""

import numpy as np
import pytest

from casmi.inverse import selection as sel


def inventory():
    # First formula has three representatives, one held, plus an alias.
    off = np.array([0, 4, 6, 8])
    reps = np.array([3, 2, 2])
    flags = np.array([sel.NP, 0, sel.LITERATURE, sel.NP, 0, sel.NP, sel.NP, 0], np.uint8)
    denied = np.array([1, 6, 7])
    prices = np.log(np.array([2.0, 1000.0, 3.0, 10.0, 11.0, 4.0, 1000.0, 1000.0]))
    selected = np.ones(3, bool)
    return off, reps, flags, denied, prices, selected


def test_blocked_rows_and_aliases_never_contribute():
    args = inventory()
    t, c = sel.census(*args)
    np.testing.assert_array_equal(t, [4, 1, 2])
    np.testing.assert_allclose(c, [[2, 1, 1, 5], [2, 0, 1, 15], [0, 0, 0, 0]])
    args[4][[1, 3, 6, 7]] = np.nan
    args[2][[1, 3, 6, 7]] = 255
    t2, c2 = sel.census(*args)
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(c, c2)
    args[-1][1] = False
    t2, c2 = sel.census(*args)
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(c[[0, 2]], c2)


def test_matched_formula_mass_and_replacement():
    args = inventory()
    totals, count = sel.census(*args)
    table = sel.population(totals, count)
    assert all(v[-1] == 0.0 for v in table.values())
    eligible = [0, 2, 4, 5]
    group = np.array([0, 0, 1, 1, 0, -1])
    direct = np.arange(6) < 4
    scores = np.r_[args[4][eligible] - np.log(2), -2.0, -np.inf]
    individual = sel.replacement(totals, count[group[direct], 0], args[2][eligible], args[4][eligible])
    out = sel.apply(scores, group, direct, table, individual)
    for policy in ("formula", "replace"):
        new = np.exp(out[policy][direct]).reshape(2, 2)
        np.testing.assert_allclose(new.sum(axis=1), [8, 4])
        assert np.isneginf(out[policy][-1])
    np.testing.assert_allclose(np.exp(out["replace"][direct]), [3, 5, 1, 3])
    assert out["replace"][4] == out["formula"][4]
    for name, value in out.items():
        if name != "replace":
            np.testing.assert_allclose(np.diff(value[:4].reshape(2, 2)), np.diff(scores[:4].reshape(2, 2)))


def test_corruption_detected():
    args = inventory()
    with pytest.raises(ValueError):
        sel.census(*args[:3], args[3][::-1], *args[4:])
    args[1][1] = 3
    with pytest.raises(ValueError):
        sel.census(*args)
    with pytest.raises(ValueError):
        sel.population(np.array([100, 0, 1]), np.ones((2, 4)))
