import numpy as np
import pytest

from scripts.discovery import selection_sample as sample


def axis():
    mass = np.array([99.45, 99.55, 100.1, 101.2, 102.4, 105.0])
    off = np.array([0, 2, 5, 9, 11, 13, 15])
    reps = np.array([1, 3, 2, 2, 1, 2], np.int64)
    flags = np.array([2, 0, 2, 4, 0, 0, 0, 4, 0, 2, 0, 0, 2, 4, 0], np.uint8)
    flags[13] |= sample.RADICAL
    blocked = np.array([5, 9])
    return mass, off, reps, flags, blocked


def test_visibility_and_mass_matching():
    m, o, r, f, b = axis()
    pairs, groups, c = sample.sample(m, o, r, f, b, 15)
    assert c == dict(positive=3, controls=5, feasible=2, sampled=2)
    assert sorted(pairs[:, 0]) == [2, 3]
    assert sorted(pairs[:, 1]) == [4, 6]
    assert groups[:, 0].tolist() == [1, 1]
    assert np.array_equal(sample.sample(m, o, r, f, b, 15)[0], pairs)
    allow = sample.eligible(o, r, b, f)
    for invalid in (np.array([[2, 5]]), np.array([[0, 6]]), np.array([[2, 4], [3, 4]]), np.array([[2, 7]])):
        with pytest.raises(ValueError):
            sample.audit(m, o, f, allow, invalid.astype(np.int32))


def test_malformed_axis():
    m, o, r, f, b = axis()
    with pytest.raises(ValueError):
        sample.sample(m[::-1], o, r, f, b, 1)
    with pytest.raises(ValueError):
        sample.sample(m, o, r * 4, f, b, 1)
    with pytest.raises(ValueError):
        sample.sample(m, o, r, f, np.array([-1]), 1)
