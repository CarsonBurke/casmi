import numpy as np

from scripts.discovery import recurrence_censor as r


def test_orthogonal_eligibility_axes():
    scan = np.zeros((4, 16))
    scan[:, :3] = [[500, 1, 1], [500, 1, 1], [500, 1, 2], [500, -1, 1]]
    retained = np.zeros((1, 4, 16))
    retained[0, :, 2] = 500
    retained[0, :, 0] = [100 + r.SHIFT, 200 - r.SHIFT, 300 + 0.0028, 400]
    retained[0, :, 5:8] = [[1, 1, 1], [0, 1, 1], [2, 2, 1], [3, 1, -1]]
    mark = np.zeros((4, 2))
    mark[:, 0] = [100, 200, 300, 400]
    flags = r.collisions.py_func(
        np.array([0, 4]), np.arange(5), np.zeros(4, int), mark, np.array([0, 4]), scan, retained
    )
    np.testing.assert_array_equal(flags, [[0, 15, 0], [0, 0, 14], [8, 0, 0], [0, 0, 0]])


def test_remove_whole_component():
    flags = np.array([[0, 15, 0], [0, 0, 0]], np.uint8)
    supports = np.array([[100, 11, 13], [3, 2, 1]], np.uint8)
    for name in r.RULES:
        row = r.census(supports, flags)[name]
        assert row["conflict"] == [0, 11, 0]
        assert row["retained"] == [3, 2, 1]
