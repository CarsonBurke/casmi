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


def test_rank_tie_stable_and_parent_bounded():
    from scripts.discovery import rival_mask_rank as rank

    order = rank.ranked(
        np.array([1, 0, 1]),
        np.array([0, 0, 3]),
        np.array([0, 3, 3, 6]),
        np.array([1.0, 2.0, 2.0, 0.0, 1.0, 2.0], np.float32),
        4,
    )
    np.testing.assert_array_equal(order, [[1, 2, 0, -1], [-1] * 4, [2, 1, 0, -1]])


def test_visible_alias_priority_and_hidden_recovery():
    from scripts.discovery import rival_mask_alias as alias
    from scripts.discovery import rival_mask_store as store

    db = np.zeros((2, 16), "S14")
    db[:, 0] = b"one"
    h = np.zeros((2, 12), "S14")
    h[:, [0, 4, 8]] = b"one"
    h[:, [5, 9]] = b"synonym"
    idx = np.tile(np.arange(1, 13), (2, 1))
    idx[:, 2] = idx[:, 6]
    idx[:, 3] = 0
    tokens = alias.classes(idx, db, h)
    native = np.tile(np.arange(28, dtype=np.float32), (2, 1))
    native[:, 25] = native[:, 21]
    truth = tokens == 1
    y = np.zeros(2, int)
    groups = native.astype(np.int32)
    groups[:, 16:] = np.repeat(groups[:, :3], 4, axis=1)
    bank = store.Bank(y, tokens, native, groups, np.zeros((2, 16)), truth, y, y, y, y, y, y, y)
    baseline = bank.view(0)
    assert not baseline.valid[:, [15, 17, 18, 19]].any()
    np.testing.assert_array_equal(bank.target(), [0, 0])
    view = bank.view(np.array([1, 2]))
    np.testing.assert_array_equal(bank.target([1, 2]), [19, 0])
    assert view.valid[0, 16] and not view.valid[0, 20]
    assert view.valid[0, 19] and not view.valid[0, 15]
    assert view.position[0, 19] == 136 and view.position[1, 14] == 144 + 15
    assert view.groups[0, 19] == 2 and view.parent[0, 19] == 1
    assert not view.position[~view.valid].any()
    with pytest.raises(ValueError):
        bank.target(16)


def test_crossings_equal_literal_rerank_including_ties():
    from scripts.discovery import rival_mask_frontier as curve

    x = curve.Table(
        np.ones(4, bool),
        np.array([True, False, True, False]),
        np.array([1, 2, 3, 1]),
        np.array([[0.0, 0.0, 2.0], [-1.0, 1.0, 2.0], [0.0, 2.0, 2.0], [-1.0, 1.0, 1.0]]),
        np.ones((4, 3), bool),
    )
    i, value, delta = x.events()
    literal = np.array([curve.rr(x.rank(c)).sum() for c in (-1e6, -1.0, 0.0, 1.0, 2.0)])
    proposed = curve.optimal(value, delta)
    assert curve.rr(x.rank(proposed)).sum() == literal.max()
    for c in np.unique(value):
        include = value <= c
        np.testing.assert_allclose(
            curve.rr(x.rank(c)), curve.rr(x.rank(-1e6)) + np.bincount(i[include], delta[include], minlength=4)
        )
