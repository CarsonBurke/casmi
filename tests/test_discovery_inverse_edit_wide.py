import numpy as np
import pytest

from scripts.discovery import inverse_edit_expand as expand


def test_reuse_transported_and_new_coordinates():
    d = expand.s.D
    existing = np.array([0, 1, d, d * 2, d * 2 + 2, d * 3 + 3])
    keys = np.array([0, d + 1, d * 2 + 2, d * 3 + 1, d * 3 + 3])
    first = expand.stimulus(1, 4, keys, existing)
    second = expand.stimulus(1, 4, keys, np.setdiff1d(keys, existing))
    np.testing.assert_array_equal(first, [0, -1, 6, 15, 17, -1, 21])
    np.testing.assert_array_equal(second, [0, 4, 6, -1, 7, 11, -1])
    o = np.arange(24)
    p = np.arange(14)
    offsets, packed = expand.compact(o, o[:-1], p, p[:-1] + 100, first, second)
    np.testing.assert_array_equal(offsets, np.arange(8))
    np.testing.assert_array_equal(packed, [0, 104, 6, 15, 17, 111, 21])


def test_identity_shift_address_must_match_earlier():
    x = dict(who=np.array([7, 5]), fold=np.array([1, 2]), side=np.array([0, 1]))
    h = dict(
        **x,
        owner=np.array([7, 5]),
        rank=np.array([[0, 0], [1, 0]]),
        sid=np.array([0, 2]),
        shift=np.array([0, 2]),
        native=np.array([1.0, 2.0]),
        evidence=np.ones((2, 2)),
        eligible=np.ones((2, 2), bool),
    )
    x.update(
        ordinal=np.array([0, 0, 1]),
        rank=np.array([0, 515, 0]),
        sid=np.array([0, 1, 2]),
        shift=np.array([0, 2, 2]),
        native=np.array([1.0, 4.0, 2.0]),
        evidence=np.ones(3),
    )
    np.testing.assert_array_equal(expand.wide.joins(x, h), [0, -1, 1])
    x["native"][0] = 2.0
    with pytest.raises(ValueError, match="drift"):
        expand.wide.joins(x, h)


def test_parent_rank_stable_and_correct_shift_must_pay_current_threshold():
    from scripts.discovery import inverse_edit_wide_grade as grade

    owner = np.array([0, 0, 0, 0, 1])
    sid = np.array([2, 2, 4, 6, 1])
    score = np.array([5.0, 1.0, 5.0, 4.0, 3.0])
    labels = np.array([False, True, False, False, True])
    rank, cut = grade.order(owner, sid, score, 2)
    np.testing.assert_array_equal(rank, [1, 1, 2, 3, 1])
    hit = grade.first(dict(who=[5, 2], ordinal=owner), rank, cut, score, labels)
    np.testing.assert_array_equal(hit[:, :3], [[9999, 9999, 1], [1, 1, 1]])
