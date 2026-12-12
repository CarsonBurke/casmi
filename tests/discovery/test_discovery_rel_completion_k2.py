import numpy as np
import pytest

from scripts.discovery import rel_completion_raw_k2_grade as grade
from scripts.discovery import rel_completion_raw_k2_rank as assignment


def test_within_cross_and_missing_credits_exhaust_one():
    scores = np.asarray([[3, 2, 1], [2, 2, 1], [3, 2, 1], [3, 2, 1], [2, 2, -np.inf]])
    groups = np.asarray([[0, 1, 1]] * 5)
    truth = np.asarray([[0, 0, 1], [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1]], bool)
    known = np.asarray([1, 7, 2, 1, 1])
    y, loss = grade.decompose(scores, truth, groups, known)
    np.testing.assert_allclose(y[:, 0], [1 / 3, 0.75, 0, 0, 0])
    np.testing.assert_allclose(
        loss[:, :4], [[0, 0, 0.5, 1 / 6], [0, 0, 0, 0.25], [1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]]
    )
    np.testing.assert_array_equal(loss[:, 4], [0, 1, 0, 0, 0])
    with pytest.raises(ValueError, match="ambiguous"):
        grade.decompose(scores, np.ones_like(truth), groups, known)


def test_group_routing_skips_unissued_positions():
    menu = dict(owner=np.array([2, 2, 3, 3]), group=np.array([12, 13, 14, 15]), ptr=np.array([0, 2, 2, 2, 4]))
    slots = np.array([[1, -1], [2, 3]])
    np.testing.assert_array_equal(assignment.groups(menu, slots, np.array([2, 3])), [[12, -1], [15, 15]])
    with pytest.raises(ValueError, match="misrouted"):
        assignment.groups(menu, slots, np.array([3, 2]))
