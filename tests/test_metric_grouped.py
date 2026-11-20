import numpy as np

from casmi.metric import expected_rr, grouped_rr


def test_unscored_negatives_rank_below_finite_truth():
    # query 0: truth .5, one better (.9), two unscored -> rank 2
    # query 1: truth 1.0, one tie (1.0), one unscored -> expected over ranks 1..2
    starts = np.array([0, 4])
    is_true = np.array([True, False, False, False, True, False, False])
    s = np.array([.5, .9, np.nan, np.nan, 1.0, 1.0, np.nan])
    rr = grouped_rr(starts, is_true, s)
    assert rr[0] == 0.5
    assert rr[1] == expected_rr(np.array([0]), np.array([1]))[0] == 0.75


def test_unscored_truth_is_a_miss_and_absent_truth_is_nan():
    starts = np.array([0, 2])
    is_true = np.array([True, False, False, False])
    s = np.array([np.nan, np.nan, .3, .2])
    rr = grouped_rr(starts, is_true, s)
    assert rr[0] == 0.0
    assert np.isnan(rr[1])


def test_best_true_row_stands_for_the_truth():
    starts = np.array([0])
    is_true = np.array([True, True, False])
    s = np.array([.1, .8, .5])
    assert grouped_rr(starts, is_true, s)[0] == 1.0
