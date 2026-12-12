"""Small exact permutation and decomposition checks for the exposed diagnostic."""

import numpy as np

from scripts.discovery.atom_unprior import arms, prefix


def test_nested_terms():
    g, dot, local = np.arange(12.0).reshape(3, 4)
    z = arms((g, g + dot, g + dot + local))
    np.testing.assert_array_equal(z["JG"], dot + local)
    np.testing.assert_array_equal(z["JI"], local)
    np.testing.assert_array_equal(z["IG"], dot)


def test_permutation_preserves_outside_slots_and_counts_ties():
    base = np.tile([3.0, 2.0, 1.0, 0.0], (4, 1))
    valid = np.ones_like(base, dtype=bool)
    valid[:, 3] = False
    group = np.tile([1, 2, 1, 1], (4, 1))
    target = np.array([2, 2, 1, -1])
    before = np.array([1 / 3, 1 / 3, 1 / 2, 1 / 24])
    price = np.tile([1.0, 3.0, 2.0, 10.0], (4, 1))
    price[1, 0] = price[1, 2]
    rr, wins, idx, count = prefix((price,) * 3, valid, group, target, before, base)
    np.testing.assert_array_equal(rr["J"], [1 / 2, 1 / 3, 1.0, 1 / 24])
    np.testing.assert_array_equal(rr["J_matched"], [1.0, 1 / 3, 1 / 2, 1 / 24])
    np.testing.assert_array_equal(rr["JG_matched"], before)
    np.testing.assert_array_equal(idx, [0, 1])
    np.testing.assert_array_equal(wins["J"], [1.0, 0.5])
    assert count == 2
