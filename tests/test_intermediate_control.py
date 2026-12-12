import numpy as np

from scripts.discovery import intermediate_control as test


def test_alternate():
    ce = np.array([[10, 20], [15, np.nan], [10, 20], [10, 20], [10, 20]])
    raw = (
        np.array([6, 6, 6, 6, 19]),
        np.full(5, 163.0),
        np.arange(0, 11, 2),
        np.tile([80.0, 100.0], 5),
        np.array([1.0, 1, 0.5, 0.009, 1, 0.3, 1, 0, 1, 0]),
        ce,
        np.full(5, 15.0),
    )
    assert test.alternate(0, 100.0, 0, 5, raw) == (1, 3)
    assert test.alternate(0, 100.0, 0, 3, raw) == (1, -1)
    assert test.alternate(0, 100.0, 2, 3, raw) == (-1, -1)


def test_restricted_controls():
    off = np.arange(0, 11, 2)
    raw = (
        np.full(5, 6),
        np.array([150.0, 240, 240, 250, 250]),
        off,
        np.tile([80.0, 100.0], 5),
        np.array([1.0, 1, 1, 1, 1, 0, 1, 1, 1, 0]),
        np.ones((5, 1)),
        np.ones(5),
    )
    v = test.paired(
        np.array([[0, 1]]),
        np.array([[0, 1]]),
        np.array([2, 3]),
        np.array([0, 1, 2]),
        np.array([1, 2, 2]),
        np.array([0, 0, 1, 2]),
        np.array([0, 0, 1, 3]),
        np.full(4, 100.0),
        np.arange(3),
        np.array([0, 1, 3, 5]),
        np.array([0, 1, 2]),
        np.array([0, 0, 1]),
        raw,
        np.zeros(10, bool),
    )
    assert v[0, :, 6].tolist() == [1, 1, 0, 0, 1, 0, 1, 0]
    assert (v[0, :, 7] == 1).all()
