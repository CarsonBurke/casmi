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


def test_keys_count_a_rival_once_at_its_best_drawing():
    # rival key "a" drawn twice above the truth: one slot, not two
    starts = np.array([0])
    is_true = np.array([True, False, False, False])
    s = np.array([.5, .9, .8, .1])
    keys = ["t", "a", "a", "b"]
    assert np.isclose(grouped_rr(starts, is_true, s)[0], 1 / 3)
    assert grouped_rr(starts, is_true, s, keys)[0] == 0.5


def test_keys_merge_truth_drawings_and_keep_null_keys_apart():
    # row 1 shares the truth's key but is not flagged: it is the truth; two keyless rows count separately
    starts = np.array([0, 3])
    is_true = np.array([True, False, False, False, True, False])
    s = np.array([.2, .9, .1, .7, .4, .7])
    keys = ["t", "t", "x", None, "u", None]
    rr = grouped_rr(starts, is_true, s, keys)
    assert rr[0] == 1.0
    assert np.isclose(rr[1], 1 / 3)  # both keyless rivals count
    # an unscored drawing never stands for a key that has a scored one
    assert grouped_rr(np.array([0]), np.array([True, False, False]), np.array([.5, np.nan, .9]), ["t", "a", "a"])[0] == 0.5
    assert grouped_rr(np.array([0]), np.array([True, False, False]), np.array([.5, np.nan, .1]), ["t", "a", "a"])[0] == 1.0


def test_keys_match_issued_list_dedup():
    # random lists: RR with keys equals the RR of the deduplicated issued order
    from casmi.metric import dedupe_by_key
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 12))
        keys = [str(k) for k in rng.integers(0, 5, n)]
        s = rng.permutation(n).astype(np.float64)
        truth = keys[int(rng.integers(n))]
        is_true = np.array([k == truth for k in keys])
        order = np.argsort(-s)
        issued = dedupe_by_key([""] * n, [keys[i] for i in order], limit=n)
        rank = [keys[order[i]] for i in issued].index(truth) + 1
        assert np.isclose(grouped_rr(np.array([0]), is_true, s, keys)[0], 1 / rank)
