from itertools import combinations_with_replacement
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import ion_residual_fit as trained
from scripts.discovery import ion_residual_oracle as oracle


def test_breakpoint_groups_share_decision_and_keep_nonopposing_incumbents():
    g = np.array([1.0, 2.0, 3.0, 0.1, 5.0])
    z = np.array([-1.0, -2.0, -1.0, 0.0, 3.0])
    value = np.array([0.7, -0.9, 0.3, 0.6, 0.9])
    result = oracle.linear(g, z, value)
    assert result["boundaries"] == 2
    assert result["max_gain"] == pytest.approx(0.1)
    assert result["lower_exclusive"] == 3.0 and result["upper_inclusive"] is None
    assert result["recover"] == 2 and result["harm"] == 1
    assert oracle.linear(g, np.abs(z), value)["flips"] == 0


def test_monotone_matches_exhaustive_search_with_ties_and_empty_cases():
    g = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    z = np.array([-1.0, -1.0, -2.0, -1.0, -3.0, -5.0, 0.0, 1.0])
    value = np.array([0.2, -0.7, 0.4, -0.9, 0.8, -0.2, 0.7, 0.6])
    thresholds = np.r_[np.unique(-z[z < 0]), np.inf]
    best = 0.0
    for curve in combinations_with_replacement(thresholds, 3):
        swap = np.array([(-a >= curve[int(x) - 1]) if a < 0 else False for x, a in zip(g, z, strict=True)])
        best = max(best, value[swap].sum())
    assert oracle.monotone(g, z, value) == pytest.approx(best)
    assert oracle.monotone(g, -np.minimum(0, z), value) == 0


def test_opposing_control_caps_negative_direction():
    g = np.ones(8)
    z = np.r_[np.ones(4), -np.ones(4)]
    y = z > 0
    pos, neg, base = [trained.fit(g, z, y, 1.0, k) for k in (1, -1, 0)]
    assert pos.c > 0
    assert neg.c == base.c == 0
    np.testing.assert_allclose(neg.predict(g, z), base.predict(g, z))
    assert np.array_equal(pos.predict(g, z) > 0, y)


def test_reorientation_keeps_ion_direction_and_excludes_ties():
    pairs = np.arange(6).reshape(2, 3)
    scores = np.array([0.0, 1.0, 2.0, 0.0, 3.0, 3.0])
    g, z, active, sign = trained.orient(scores, pairs, np.array([0.25, 0.5]))
    assert g.tolist() == [1.0, 0.0]
    assert z.tolist() == [-0.25, 0.5]
    assert active.tolist() == [True, False]
    assert sign.tolist() == [-1, 1]


def test_recipient_and_every_relative_cannot_affect_their_own_calibration():
    families = np.array([10, 11, 10, 12, 13, 14])
    axis = np.array(["a", "b", "b", "b", "a", "b"])
    train, held = trained.partition(families, axis, "a")
    assert np.flatnonzero(train).tolist() == [1, 3, 5]
    n = len(axis)
    menu = SimpleNamespace(
        x={"direct": np.tile([1.0, 0.0], n)[:, None]},
        fallback=np.full(n * 2, np.nan),
        owner=np.repeat(np.arange(n), 2),
    )
    fits = {
        "a": {"weights": {"direct": [1.0]}, "train": 3, "test": 2},
        "b": {"weights": {"direct": [-1.0]}, "train": 1, "test": 4},
    }
    pairs = np.column_stack([np.arange(n), np.arange(n) * 2, np.arange(n) * 2 + 1])
    vote = np.array([-1.0, 0.3, -0.2, -0.6, 0.7, 0.4])
    truth = np.tile([True, False], n)
    truth[6:8] = [False, True]
    changed = np.where(np.repeat(~train, 2), ~truth, truth)
    base, altered = [trained.crossfit(menu, pairs, vote, y, families, axis, fits) for y in [truth, changed]]
    assert base[2]["a"] == altered[2]["a"]
    for name in trained.DIRECTIONS:
        np.testing.assert_array_equal(base[1][name][held], altered[1][name][held])
