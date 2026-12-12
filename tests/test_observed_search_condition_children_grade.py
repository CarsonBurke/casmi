from types import SimpleNamespace

import numpy as np

from scripts.discovery import observed_search_condition_children_grade as grade


def test_first_padding_and_repeated_parent_hits():
    slots = np.array([[[-1, -1], [1, 0]], [[0, -1], [2, 1]]])
    keys = np.array([77, 78, 89], np.uint64)
    a = grade.first(slots, keys, np.array([77, 78], np.uint64))
    np.testing.assert_array_equal(a, [[0, 2], [0, 2]])
    b = grade.first(slots, np.array([True, False, True]))
    np.testing.assert_array_equal(b, [[0, 2], [1, 1]])


def test_physical_shared_lists_are_matched_to_the_receiver():
    table = SimpleNamespace(
        row=np.array([0, 1, 1, 2, 3]),
        owner=np.array([0, 1, 1, 2, 3]),
        start=np.array([0, 0, 2, 0, 0]),
        length=np.array([2, 2, 1, 0, 2]),
        digest=np.array([77, 78, 89], np.uint64),
    )
    for step in (1, 2, 10):
        hit = grade.physical(table, np.array([78, 89, 77, 89], np.uint64), 4, block=step)
        np.testing.assert_array_equal(hit, [True, True, False, False])


def test_unconditional_rr25_ignores_valid_lower_slots():
    x = grade.outcomes(np.array([0, 1, 25, 26, 128]))
    np.testing.assert_allclose(x[:, 4], [0, 1, 0.04, 0, 0])
    np.testing.assert_array_equal(x.sum(0)[:4], [1, 1, 2, 4])
