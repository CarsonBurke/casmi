"""Collision certificates, padded menus, independent marginals and information bounds."""

import numpy as np
import pytest
import torch

from casmi.inverse import relational
from scripts.discovery import rel_collision as audit


def methyl(branch):
    x = np.zeros((20, 8), np.uint8)
    x[:19, 0] = 2
    for s, t in [*((i, i + 1) for i in range(17)), (branch - 1, 18)]:
        for a, b in ((s, t), (t, s)):
            x[a, 4 + x[a, 2]] = b + 1
            x[a, 2] += 1
    x[:19, 1] = 68 - x[:19, 2]
    return x


def test_first_screen_matches_reader_even_with_signed_high_word():
    x = torch.from_numpy(np.stack([methyl(3), methyl(8), methyl(9)]))
    x[0, :17, :4] = torch.arange(68).reshape(17, 4) + 176
    codes = relational.rooted(x)
    assert torch.equal(audit.screen(x), codes[:, :, 0].int().square().sum(1))


def test_methyl_shift_is_indistinguishable_until_radius_four():
    graphs = np.stack([methyl(8), methyl(9), methyl(7)])
    c = relational.rooted(torch.from_numpy(graphs)).numpy()
    assert audit.compare(c[:1], c[1:2]).all()
    assert audit.compare(c[:1], c[2:]).tolist() == [[True, True, True, False, False]]
    assert audit.separate(*graphs[:2]) == 4
    assert audit.separate(graphs[0], graphs[2]) == 3
    assert audit.separate(graphs[1], graphs[1]) is None
    modified = graphs[0].copy()
    modified[0, 4] += 64
    modified[1, 4] += 64
    assert audit.separate(graphs[0], modified) == 1


def test_independent_histograms_can_lose_site_information():
    x = np.array([[[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0]]], dtype=np.int16)
    y = x.copy()
    y[0, :2, 2] = [7, 3]
    assert audit.compare(x, y).tolist() == [[True, True, False, False, True]]
    assert audit.compare(x, x[:, ::-1]).all()


def test_misses_padding_and_no_collision_pool():
    graphs = np.stack([methyl(7), methyl(7), methyl(8), methyl(9)])
    graphs[0] = 0
    index = np.array([[0, 2, 1, 3], [2, 3, 0, 0], [1, 0, 0, 0]], np.int32)
    target = np.array([1, 4, 0])
    rows, slots, matches, stats = audit.census(graphs, index, target)
    assert stats["rivals"] == 2
    mask = matches[:, 3]
    assert list(zip(rows[mask], slots[mask], strict=True)) == [(0, 3)]
    bounds = audit.ceiling(target < 4, rows[mask])
    assert bounds["rr"] == pytest.approx(1.75 / 3)
    assert bounds["cost"] == pytest.approx(0.25 / 3)
    assert bounds["first"] == pytest.approx(0.5)
    assert audit.census(graphs, index, np.array([4, 4, 0]))[2].shape == (0, 5)
    with pytest.raises(ValueError, match="padding"):
        audit.census(graphs, index, np.array([0, 4, 0]))


def test_tuple_replacements_count_multiplicity_padding_and_incidence():
    from scripts.discovery import rel_collision_near as near

    x = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [5, 6, 7, 8], [0, 0, 0, 0]], np.int16)
    codes = np.stack([x, x[::-1], x, x, x])
    codes[2, :2, 2] = [7, 3]
    codes[3, 2] = 0
    codes[4, 2] = x[0]
    d, m, sizes = near.distance(codes, np.zeros(4, np.int64), np.arange(1, 5))
    assert d.tolist() == [0, 2, 1, 1]
    assert m.tolist() == [0, 0, 1, 1]
    assert sizes.tolist() == [3] * 4


def test_blocker_oracle_keeps_tied_and_missing_outcomes():
    from scripts.discovery import rel_collision_near as near

    z = np.array([[2, 3, 2], [2, 1, 0], [3, 2, 1]], np.float32)
    target = np.array([0, 3, 1])
    a, b = near.blockers(z, target)
    # Include a rival from a different ordering, behind the answer in this one.
    union = a | b
    union[2, 2] = True
    i, j = np.nonzero(union)
    d = np.array([3, 8, 12, 2])
    row = near.summarize(z, target, i, j, d, d, np.full(4, 20), a, b)
    assert row["lost_first"]["n"] == 1 and row["wrong_first"]["n"] == 2
    base = ((1 / 2 + 1 / 3) / 2 + 1 / 2) / 3
    assert row["rr"] == pytest.approx(base)
    assert row["four"]["gain"] == pytest.approx((0.75 + 0.5) / 3 - base)
    assert row["eight"]["gain"] == pytest.approx(1.5 / 3 - base)
