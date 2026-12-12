import numpy as np
import pytest

from scripts.discovery import prospective_calibrated_split as s


def test_family_bound_split_does_not_consume_the_excluded_answers():
    keys = np.repeat(np.arange(300), 2)
    folds = np.ones(len(keys), np.uint8)
    folds[:100] = 2
    role = s.split(folds, keys)
    assert set(role) == set(range(4))
    assert np.array_equal(role[::2], role[1::2])
    assert np.array_equal(role == 0, folds != 1)
    order = np.arange(len(keys))[::-1]
    assert np.array_equal(s.split(folds[order], keys[order]), role[order])
    t = (keys % 128).astype(np.uint8)
    censored = s.project(t, role, 128)
    t[role >= 2] = 0
    assert np.array_equal(censored, s.project(t, role, 128))
    assert np.all(censored[role >= 2] == 128)


def test_cross_fold_family_rejected():
    with pytest.raises(ValueError, match="spans"):
        s.split(np.array([1, 2]), np.array([2, 2]))
