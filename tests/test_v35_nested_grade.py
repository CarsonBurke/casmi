"""Tiny numerical oracles for the sealed nested-view judge."""

import math

import numpy as np
import pytest

from scripts.v35 import nested_grade as judge


def test_joint_loss_counts_withheld_once_and_normalizes_only_visible_keys():
    start = np.array([0, 4, 8])
    mask = np.tile([False, True, False, True], 2)
    full = np.log([1, 2, 3, 4, 5, 6, 7, 8])
    seen = np.where(mask, full, -np.inf)
    outside = np.repeat(np.log([3, 1 / 3]), 4)
    values = judge.measure(start, np.array([2, 5]), mask, full, seen, outside)
    np.testing.assert_allclose(values["joint_nll"], -np.log([0.75, 0.75 * 6 / 14]))
    np.testing.assert_allclose(values["outside_nll"], -np.log([0.75, 0.75]))
    np.testing.assert_allclose(values["conditional_nll"], -np.log([1, 6 / 14]))
    np.testing.assert_allclose(values["full_nll"], -np.log([3 / 10, 6 / 26]))
    np.testing.assert_allclose(values["seen_rr"], [0.0, 0.5])
    np.testing.assert_allclose(values["full_rr"], [0.5, 1 / 3])
    np.testing.assert_allclose(values["brier"], [0.25**2] * 2)


def test_tie_at_large_offset_and_confidently_inverted_outside():
    start = np.array([0, 4, 8])
    visible = np.tile([True, False], 4)
    full = np.full(8, 2.0**58)
    seen = np.where(visible, full, -np.inf)
    outside = np.repeat([1000.0, -1000.0], 4)
    result = judge.measure(start, np.array([2, 7]), visible, full, seen, outside)
    np.testing.assert_allclose(result["joint_nll"], [1000.0 + math.log(2), 1000.0])
    np.testing.assert_allclose(result["seen_rr"], [0.75, 0.0])
    np.testing.assert_allclose(result["full_rr"], [25 / 48] * 2)
    np.testing.assert_array_equal(result["escape_correct"], [0, 0])


def test_balanced_probability_and_exact_pair_credit():
    hidden = np.array([1, 0, 0, 0], dtype=bool)
    risk = np.log(np.array([3, 1, 3, 9], dtype=float))
    values = judge.event(hidden, risk, dict(conditional_nll=np.zeros(4)))
    stats = judge.describe(hidden, risk, values)
    assert stats["auroc"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert stats["escape_probability"] == pytest.approx((0.75 + 0.5 + 0.75 + 0.9) / 4)
    assert stats["balanced_escape_probability"] == pytest.approx((0.75 + (0.5 + 0.75 + 0.9) / 3) / 2)
    assert stats["balanced_escape_correct"] == pytest.approx((1 + 0.5 / 3) / 2)
    assert judge.auc(np.zeros(4, bool), risk) is None


def test_primary_interval_matches_explicit_cluster_replication():
    component = np.array([3, 4, 4, 3, 8])
    cols = dict(a=np.array([1.0, -2.0, 3.0, 0.0, 0.2]), b=np.ones(5))
    result = judge.estimates(cols, component, 193)
    groups = np.unique(component)
    draws = np.random.default_rng(412).integers(len(groups), size=(193, len(groups)))
    sample = [np.concatenate([cols["a"][component == groups[i]] for i in draw]).mean() for draw in draws]
    np.testing.assert_allclose(result["a"]["ci95"], np.quantile(sample, [0.025, 0.975]))
    np.testing.assert_allclose(result["b"]["ci95"], [1, 1])


def test_common_ranks_and_fractional_routing_with_and_without_hidden_truth():
    width = np.array([2, 2, 4, 4, 4, 4])
    start = np.r_[0, width.cumsum()]
    visible = judge.visible(start)
    hidden = np.array([True, True, False, True, False, True])
    owner = np.repeat(np.arange(len(width)), width)
    truth = np.array([np.flatnonzero((owner == i) & (visible != m))[0] for i, m in enumerate(hidden)])
    full = np.zeros(len(visible))
    full[truth] = 1
    scores = dict(visible=visible)
    logits = np.where(hidden, np.log(3.0), -np.log(3.0))
    for arm, odds in (("nested", logits), ("hard", -logits), ("summary", np.zeros_like(logits))):
        scores[arm + "_full"] = full.copy()
        scores[arm + "_seen"] = np.where(visible, full, -np.inf)
        scores[arm + "_outside"] = odds[owner]
    cells = judge.cohorts(start, truth, scores, np.array([0, 1, 2, 2, 3, 3]), draws=61)
    assert cells["binary"]["visible_only"] is None
    assert cells["binary"]["scores"]["nested"]["seen_rr"] == 0
    assert cells["all"]["scores"]["nested"]["seen_rr"] == pytest.approx(2 / 6)
    assert cells["multi"]["visible_only"]["seen_rr"]["mean"] == 1
    primary = cells["multi"]["nested_minus"]["hard"]["outside_nll"]
    np.testing.assert_allclose([primary["mean"], *primary["ci95"]], [-np.log(3.0)] * 3)
    policies = cells["multi"]["routing"]["policies"]
    assert policies["nested"]["rr"] == pytest.approx(0.75)
    assert policies["hard"]["rr"] == pytest.approx(0.5)
    for name in ("summary", "uniform"):
        assert policies[name]["rr"] == pytest.approx(0.625)


def test_width_control_matches_slots_without_replacing_the_scan_budget():
    width = np.array([2, 2, 8, 8])
    risk = {arm: np.array([0.0, -1.0, 1.0, 1.0]) for arm in judge.ARMS}
    costs = judge.slot_cost(width, np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0]), risk)
    assert costs["uniform"]["added_slots"] == 2.5
    assert costs["nested"]["added_slots"] == 4.0
    assert all(row["width_matched_slots"] == 2.5 for row in costs.values())
    assert costs["nested"]["width_matched_rr"] == 0.125
    assert costs["uniform"]["width_matched_rr"] == 0.0625
