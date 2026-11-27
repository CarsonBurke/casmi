import numpy as np
import polars as pl

from scripts.v7_c3_portfolio.db import Layout, add_residual, selection


def test_db_overlay_changes_only_finite_native_evidence():
    parent = np.array([10., 12., 11., 9., np.nan])
    idx = np.array([2, 1, 4])
    result = add_residual(parent, idx, np.array([2., 2., 2.]), np.array([3., np.nan, 3.]), .5)
    np.testing.assert_array_equal(result, [10., 12., 14., 9., np.nan])
    np.testing.assert_array_equal(parent, [10., 12., 11., 9., np.nan])


def test_db_selection_needs_both_training_guard_metrics():
    rr = np.array([[.85, .90], [.75, .90], [.65, .90]])
    guard = selection(rr, np.array([True, False]), np.array([[.099, 0.], [.095, 0.], [.096, 0.]]),
                      np.array([[.14, 0.], [.24, 0.], [.20, 0.]]))
    assert guard[0] == 2
    assert guard[1]["feasible_grid"] == 1


def test_db_rank_maxes_metric_key_before_counting_competitors():
    rows = pl.DataFrame({"qid": [1, 1, 1], "ik14": ["a", "b", "c"], "key": ["T", "R", "R"],
                         "is_true": [True, False, False]})
    layout = Layout.from_rows(rows, pl.DataFrame({"qid": [1, 2]}))
    np.testing.assert_array_equal(layout.rr(np.array([.5, .8, .7])), [.5, 0.])
