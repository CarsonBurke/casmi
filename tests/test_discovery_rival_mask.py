import numpy as np
import pytest

from scripts.discovery import rival_mask as blind
from scripts.discovery import rival_mask_grade as grade


def test_no_deleted_rank_survives_refill():
    x = np.array([[10, 11, 12, 13], [23, 24, -1, -1]])
    order = blind.plan(3)
    np.testing.assert_array_equal(blind.view(x, order, 0), x[:, :3])
    for j in range(1, len(order)):
        np.testing.assert_array_equal(blind.view(x, order, j), np.delete(x, j - 1, axis=1))
    np.testing.assert_array_equal(np.bincount(order.ravel()), [3] * 4)


def test_all_deletions_match_brute_force_including_outside_and_short_lists():
    choices = np.arange(16)[:, None] >> np.arange(4) & 1
    target = np.array([0, 1, 2, 128] * 4, np.uint8)
    order = blind.plan(3)
    for depth in range(1, 4):
        got, hit = grade.opportunities(choices.astype(bool), target, order, depth)
        expected = np.column_stack([choices[:, row[:depth]].sum(1) for row in order])
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(
            hit, expected[np.arange(len(target)), np.where(target < 3, target + 1, 0)]
        )


def test_contact_join_needs_both_owner_and_drawing():
    x = np.array([[14, 19, 24, -1], [13, 14, 19, -1]])
    p = np.array([[0, 19], [1, 14], [1, 24]])
    np.testing.assert_array_equal(grade.locate(x, p), [[0, 1, 0, 0], [0, 1, 0, 0]])
    with pytest.raises(ValueError):
        grade.locate(x, np.vstack((p, p[0])))
