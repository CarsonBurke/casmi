"""FIT-only adversarial examples for shared negative exclusion and partial wraps."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import fit_prior_exposure as audit
from scripts.discovery import isomer_support_issue as first
from scripts.discovery import rotation_plan, rotation_support


def bank(width, group):
    off = np.r_[0, np.cumsum(width)]
    formula = np.zeros((len(width), 16), np.int16)
    formula[:, 0] = np.arange(len(width), 0, -1)
    return SimpleNamespace(group=np.array(group), rep_start=10 + off[:-1] * 2, off=off, formula=formula)


def test_epoch_counts_match_literal_schedule_after_reordering():
    b = bank([1, 4, 35, 70, 805], range(5))
    slots = b.off[:-1].copy()
    excluded = np.ones(len(slots), bool)
    actual = audit.draw(b, slots, excluded, np.arange(5)[::-1])
    x = SimpleNamespace(formula=b.formula, **first.sample(b.formula, b.rep_start, np.diff(b.off), slots))
    order, extra = rotation_plan.sample(x, slots)
    idx, _ = rotation_support.address_maps(x, order)
    physical = np.r_[x.address, extra][idx[:, :-1]]
    g = np.searchsorted(b.rep_start, physical, side="right") - 1
    compressed = physical - b.rep_start[g] + b.off[g]
    expected = np.bincount(compressed.ravel(), minlength=b.off[-1] + 1)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="different exclusion"):
        audit.draw(b, slots, excluded, np.arange(5), verify=True)


def example():
    # Formula zero has one direct answer, one scoring answer, a missing scoring
    # answer and two other candidates. Formula one lacks training support.
    # Formula two has no sampled negative under the global rule.
    b = bank([4, 3, 2], [0, 0, 0, 1, 2, 2])
    slots = np.array([0, 1, -1, 5, 7, 8])
    train = np.array([True, False, False, False, True, False])
    return b, slots, train


def test_uniform_mass_counts_unsupported_absent_and_exhausted_groups():
    b, slots, train = example()
    summary, supported, affected, p = audit.population(b, slots, train)
    assert supported.tolist() == affected.tolist() == [True, False, True]
    assert p.tolist() == [2, 2, 0]
    assert summary["affected_fits"] == 2
    assert summary["empty_fits"] == 1
    assert summary["changed_weight_fits"] == 0
    assert summary["sum_omitted_mass"] == pytest.approx(1 + 1 / 3)
    assert summary["expected_comparisons"] == 48
    assert summary["expected_rotated_contacts"] == 2
    assert summary["all_negatives"] == 9 + 1
    assert summary["actual_eligible_negatives"] == 4
    assert summary["strict_eligible_negatives"] == 5
    assert summary["actual_budget"] == 48
    assert summary["strict_budget"] == 96


def test_decision_uses_own_training_schedule_and_keeps_missing_zero():
    b, slots, train = example()
    actual = audit.draw(b, slots, np.ones(6, bool), np.arange(3))
    local = np.array(
        [[0, 1, 2, 3], [2, 1, 3, 0], [2, 1, 0, 3], [2, 1, 0, -1], [0, 1, -1, -1], [1, 0, -1, -1]]
    )
    sid = np.where(local >= 0, local + b.rep_start[b.group, None], -1)
    price = np.broadcast_to(np.arange(4)[::-1], sid.shape)
    report, rows, t, rr, _, _ = audit.compare(b, slots, train.astype(np.uint8), 0, actual, sid, price)
    assert rows.tolist() == [1, 2, 3, 5]
    assert t.tolist() == [24, 0, 0, 24]
    assert report["drawn_answers"] == report["contacts_retained"] == 2
    assert report["contacts_leader"] == 1
    assert report["all_positions"] == report["all_negatives"] == 10
    assert report["actual_sampled_negatives"] == report["all_actual"] == 4
    assert report["strict_sampled_negatives"] == report["all_strict"] == 5
    assert report["wrong_leader_actual"] == 2
    np.testing.assert_allclose(rr, [[0.5, 1, 0], [0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 0]])


def test_omitting_a_contact_breaks_ties_but_missing_truth_or_empty_never_pays():
    scores = np.array([[1, 1, 1], [0, 0, 0], [4, 3, 2]])
    truth = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], bool)
    keep = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 0]], bool)
    np.testing.assert_allclose(audit.filtered_rr(scores, truth, keep), [0.75, 0, 0])


def test_formula_control_excludes_saturated_groups_and_uses_all_eligible_positions():
    result = audit.suppression(np.array([[2000, 10, 40], [2000, 5, 10]]), np.array([768, 1536, 3072]))
    assert result["formulas"] == 2
    assert result["expected"] == result["actual"] == 15
    assert result["ratio"] == 1
    assert result["cluster_se"] == 0
