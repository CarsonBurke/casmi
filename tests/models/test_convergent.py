import numpy as np
import pytest

from casmi.models.inverse import convergent as c


def test_distinct_parent_selection_includes_ties_ignores_unknown():
    score = np.array([9.0, 8.0, 8.0, 7.0, 7.0, 5.0, 4.0, 4.0, 3.0])
    skel = np.array([0, 1, 1, 2, 3, 4, 5, 6, 7], np.uint64)
    natural = np.array([1, 0, 1, 1, 0, 0, 1, 1, 1], bool)
    selected, split = c.choose(score, skel, natural, 2, 1)
    assert np.array_equal(selected, [1, 2, 3, 4, 6, 7])
    assert split == 4


def test_repeated_aliases_do_not_shrink_primary_or_supplement():
    skeleton = np.array([1] * 9 + [2, 3, 4, 5, 5], np.uint64)
    score = -np.arange(len(skeleton), dtype=float)
    candidates = np.ones(len(score), bool)
    chosen, primary = c.choose(score, skeleton, candidates, 2, 2)
    assert set(skeleton[chosen[:primary]]) == {1, 2}
    assert set(skeleton[chosen[primary:]]) == {3, 4}
    assert not len(c.choose(score, skeleton, candidates, 0, 0)[0])


def test_old_equation_lookup():
    keys = c.physical(np.array([4, 40, 40, 111111111]), np.array([5, 0, 1, 20]), 110)
    assert np.array_equal(c.reuse(keys, keys[[0, 2]]), [0, -1, 1, -1])
    with pytest.raises(ValueError, match="unique"):
        c.reuse(keys, keys[[1, 1]])
