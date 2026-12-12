from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_internal_loss_grade as grade


def test_policies_and_preregistered_interventions():
    trial = grade.event.trial(grade.TRIAL)
    keys = ("paired", "hazard", *grade.event.arms(trial))
    pairs = grade.comparisons(keys)
    assert len(pairs) == len(set(pairs)) == 52
    for p in grade.direct.POLICIES:
        for arm in ("repeat", "condition", "detection", "internal", "reverse", "erased", "public"):
            assert (f"{p}.complete", f"{p}.{arm}") in pairs
        assert (f"{p}.internal", f"{p}.erased") in pairs
    with pytest.raises(ValueError, match="arm order"):
        grade.comparisons(keys[:-1])


def test_cannot_attach_without_verified_replay(monkeypatch):
    trial = grade.event.trial(grade.TRIAL)
    monkeypatch.setattr(grade.judge, "closure", lambda: pytest.fail("requested answers"))

    def changed(*args):
        raise ValueError("inconsistent repeat")

    monkeypatch.setattr(grade.previous, "replay", changed)
    with pytest.raises(ValueError, match="development"):
        grade.assess(trial, grade.FIT, grade.PIN, "test")
    with pytest.raises(ValueError, match="development"):
        grade.assess(trial, grade.FIT, "changed", "history")
    with pytest.raises(ValueError, match="repeat"):
        grade.assess(trial, grade.FIT, grade.PIN, "prospective")


def test_peak_mask_handles_repeated_and_high_positions():
    hits = np.array([[0, 32, 31, 31, 95, 63]], np.uint8).T.copy()
    off = np.array([0, 5, 5, 6], np.int32)
    words = grade.peak_words(off, hits)
    assert words.dtype == np.uint32
    assert words.tolist() == [[1 + 2**31, 0, 0], [1, 0, 2**31], [2**31, 0, 0]]
    v = SimpleNamespace(index=np.array([[1, 0, 2]]), restore=lambda x: x[..., ::-1])
    np.testing.assert_array_equal(grade.restore_words(v, off, hits), words[:, None, ::-1])
    hits[0, 0] = 96
    with pytest.raises(ValueError, match="peak index"):
        grade.peak_words(off, hits)


def test_oriented_side_count_avoids_double_payment_for_h_shifts():
    marks = np.zeros((3, 2, 32), np.uint8)
    marks[1, 0, [3, 27]] = 255
    marks[1, 1, 28:] = 255
    marks[0, :, 2] = 1
    marks[2, :, 7] = 1
    active = grade.occupied(marks)
    assert active.tolist() == [0, 1, 2]
    v = SimpleNamespace(
        index=np.array([[1, 2, 0, 3]]), cut_off=np.array([0, 0, 2, 2, 5]), restore=lambda x: x[:, ::-1]
    )
    alias = np.array([1, 0, 2, 0, 2])
    assert grade.witness_counts(v, alias, active).tolist() == [[4, 0, 0, 1]]
    alias[1] = -1
    with pytest.raises(ValueError, match="misaligned"):
        grade.witness_counts(v, alias, active)


def test_equal_support_separates_two_cut_competitors_and_formula_with_owner_weighting():
    menu = SimpleNamespace(
        sid=np.array([[3, 5, 7, 9], [3, 7, -1, -1], [3, 7, -1, -1]]),
        groups=np.array([[2, 2, 2, 4], [2, 2, -1, -1], [2, 2, -1, -1]]),
    )
    k1 = np.zeros((3, 3, 4), np.uint32)
    k2 = k1.copy()
    k2[0, 0, 2] = 1
    count = np.zeros((3, 4), np.int32)
    count[0, 0] = 2
    support = grade.Support(k1, k2, count)
    z = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    out, cells = grade.mechanism(menu, {"reader": z}, np.array([0, 0, 4]), support)
    assert out["same_direct"]["pairs"] == 4
    assert out["same_direct"]["preference"]["reader"] == pytest.approx((2.5 / 3 + 0) / 2)
    assert out["same_both"]["pairs"] == 3
    assert out["same_both_formula"]["pairs"] == 2
    assert out["same_both_formula"]["preference"]["reader"] == 0.25
    assert out["different_direct"]["preference"]["reader"] is None
    assert cells["sparse_direct_multiple_sides"].tolist() == [True, False, False]
    assert cells["no_witness"].tolist() == [False, True, False]


def test_rank_changes_count_only_available_answers():
    menu = SimpleNamespace(sid=np.array([[1, 2, 3]] * 3), groups=np.array([[2, 3, 2]] * 3))
    erased = np.array([[0.0, 10.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 0.0]])
    complete = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    prices = dict(
        paired=erased, repeat=erased, complete=complete, erased=erased, internal=complete, reverse=erased
    )
    slots = np.array([0, 0, 3])
    rows = grade.common.outcomes(prices, menu, slots)
    losses = grade.audit.costs(menu, prices, slots, rows)
    result = grade.describe(np.ones(3, bool), rows, losses)
    assert result["retained"] == 2
    assert result["scores"]["complete"]["vs_reverse"] == dict(
        first_rescues=1, first_losses=1, cross_rescues=1, cross_losses=0, changed=3
    )
    assert result["scores"]["complete"]["vs_internal"]["changed"] == 0
