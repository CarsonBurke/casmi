import numpy as np
import pytest

from scripts.discovery import recurrence_link as r


def test_orientation_boundaries():
    assert r.endpoints.py_func(1, 1, 4, 0)[:2] == (3, 3)
    assert r.endpoints.py_func(6, 3, 1, 1)[:2] == (6, 3)
    assert r.endpoints.py_func(38, 3, 1, 1)[:2] == (7, 3)
    assert r.endpoints.py_func(70, 3, 1, 1)[:2] == (518, 515)
    assert r.endpoints.py_func(102, 3, 1, 1)[:2] == (519, 514)


def test_pairs():
    order = np.arange(5)
    label = np.array([0, 0, 0, 1, 1])
    groups = np.array([0, 0, 0, 0, 1])
    signature = np.array([1, 1, 2, 1, 1])
    flag = np.array([1, 2, 1, 1, 2])
    loose = r.pairs.py_func(order, label, groups, signature, flag, False)
    tied = r.pairs.py_func(order, label, groups, signature, flag, True)
    np.testing.assert_array_equal(loose[0], [3, 0, 0])
    np.testing.assert_array_equal(loose[1][0, :2], [2, 2])
    np.testing.assert_array_equal(tied[0], [1, 0, 0])
    np.testing.assert_array_equal(tied[1][0, :2], [1, 1])


@pytest.mark.slow(reason="compile paired direct and ring census")
def test_contacts():
    def off(n):
        return np.array([0] + [n] * 128, np.int32)

    def retained(entry):
        hits = np.zeros((1, 8), np.uint8)
        hits[0, :4] = entry
        return off(1), hits, np.zeros(1, np.uint8)

    values = np.ones((1, 96, 16), np.float32)
    values[:, :, 0] = 50
    values[:, :, 2] = 200
    head = r.Retained(
        values,
        np.zeros((1, 96), np.int32),
        np.ones((1, 96), np.uint8),
        retained([0, 0, 0, 4]),
        retained([65, 70, 3, 1]),
    )
    events = np.zeros((5, 12), np.uint8)
    events[:, 0] = [0, 0, 1, 2, 3]
    events[:, 2:5] = [[0, 0, 4], [198, 3, 1], [0, 1, 4], [230, 3, 1], [199, 3, 1]]
    events[3, 5] = 1
    events[:, 11] = 1
    extra = r.Extra(
        np.zeros(1, np.int32),
        np.array([0, 4], np.int32),
        off(5),
        events,
        np.arange(5, dtype=np.int32) * 2,
        np.arange(8, dtype=np.int32),
        np.zeros((8, 16), np.float32),
        np.column_stack((off(4), off(4))),
        np.array([0, 0, 1, 2, 3], np.int32) * 65537,
    )
    chemistry = r.recurrence_routes_match.Chemistry(
        np.array([0, 1], np.int32),
        np.zeros((1, 8)),
        np.zeros(1, np.int16),
        np.ones((1, 17), np.int32),
    )
    labels, flags, mask = r.contacts(head, extra, chemistry)
    np.testing.assert_array_equal(labels, [0, 3, 7, 9])
    np.testing.assert_array_equal(mask[0], [1, 0, 0, 2])
    np.testing.assert_array_equal(flags & 63, [53, 2, 8, 20])
    np.testing.assert_array_equal((flags >> 10) & 1, [0, 0, 1, 1])
