import numpy as np
import polars as pl
import pytest

from scripts.editsearch.c3_w1_gate_replay import (
    BUDGET_PERCENT,
    THRESHOLDS,
    baseline_predictions,
    policies,
    policy_stats,
)


def test_baseline_gate_has_one_probability_per_live_control_bag():
    control = pl.DataFrame({"bag_id": [5, 5, 7], "qid": [11, 11, 16], "ik14": ["a", "b", "c"]})
    bags = pl.DataFrame({"bag_id": [5, 7, 9], "spectra": [[1], [], [2]]})
    score = control.with_columns(score=pl.Series([1., 0., None]), p_absent=pl.Series([.7, .7, None]))
    got = baseline_predictions(score, control, bags).sort("bag_id")
    assert got.rows() == [(5, .7), (7, None), (9, None)]
    with pytest.raises(ValueError, match="conflicting absence"):
        baseline_predictions(score.with_columns(p_absent=pl.Series([.7, .6, None])), control, bags)
    with pytest.raises(ValueError, match="readable rows"):
        baseline_predictions(score.with_columns(p_absent=pl.Series([.7, .7, .8])), control, bags)
    with pytest.raises(ValueError, match="original W1 candidate order"):
        baseline_predictions(score.reverse(), control, bags)


def test_budget_ties_follow_numeric_qid_and_unavailable_gate_only_requests_at_all_control():
    per = pl.DataFrame({"qid": [10, 3, 1, 12, 17, 20, 4, 23, 8, 2],
                        "p_absent": [.9, .8, .8, None, .01, .02, .03, .04, .05, .06]})
    routed = policies(per)
    at_20 = len(THRESHOLDS) + BUDGET_PERCENT.index(20)
    assert per.filter(pl.Series(routed[:, at_20]))["qid"].to_list() == [10, 1]
    assert routed[3].sum() == 1 and routed[3, -1]


def test_replay_bounds_keep_unknown_requests_and_uncounted_bags_in_denominator():
    q = pl.DataFrame({"in_470": [True, True, False, False, False], "control_hit": [False, False, True, False, True],
                      "gained": [True, False, False, False, False], "rr_delta": [.6, 0., 0., 0., 0.],
                      "stage3_rr": [0., 0., .25, 0., .9]})
    route = np.array([True, True, True, True, False])
    replay = policy_stats(q, route)
    assert replay["queries"] == 5
    assert replay["triggered"] == 4
    assert replay["offscreen_unknown"] == 2 and replay["offscreen_control_absent"] == 1
    assert replay["false_requests_control_truth_present"] == 1
    assert replay["known_new_support"] == replay["known_top25_gains"] == replay["known_no_top25_gain"] == 1
    assert replay["observed_replay_lift"] == pytest.approx(.6 / 5)
    assert replay["partial_extension_lift_bounds"] == pytest.approx([.35 / 5, 2.35 / 5])
    scoped = policy_stats(q.head(2), route[:2])
    assert scoped["partial_extension_lift_bounds"] == [.3, .3]
