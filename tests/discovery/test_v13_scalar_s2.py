"""Physical grouping and partial-coverage joins on a tiny counterexample."""

import numpy as np

from scripts.discovery.v13_scalar_s2 import orders


def test_ties_groups_and_absent_slots():
    keys = np.array([list("abcdef"), list("UVWXYZ")])
    i = np.array([1, 0, 0, 1, 0, 0])
    j = np.array([4, 3, 5, 1, 2, 0])
    score = np.array([2, 4, 6, 1, 3, 3])
    group = np.array([0, 1, 0, 0, 0, 0])
    assert orders(keys, i, j, score, group).tolist() == [list("fbadec"), list("UYWXVZ")]
    assert orders(keys, i, j, score).tolist() == [list("fbdaec"), list("UYWXVZ")]
