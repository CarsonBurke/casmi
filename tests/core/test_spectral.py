import numpy as np
import pytest

from casmi.core.spectral import entropy_similarity


def test_identical_and_disjoint():
    mz = np.array([100.0, 150.0, 200.0])
    it = np.array([1.0, 0.5, 0.2], np.float32)
    assert entropy_similarity(mz, it, mz, it) == pytest.approx(1.0)
    assert entropy_similarity(mz, it, mz + 5, it) == 0.0


def test_partial_and_symmetric():
    a = (np.array([100.0, 150.0]), np.array([1.0, 1.0], np.float32))
    b = (np.array([100.004, 300.0]), np.array([1.0, 1.0], np.float32))
    s1 = entropy_similarity(*a, *b)
    s2 = entropy_similarity(*b, *a)
    assert 0 < s1 < 1 and s1 == pytest.approx(s2)
    assert s1 == pytest.approx(0.5)
