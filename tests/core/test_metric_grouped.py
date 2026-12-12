import numpy as np
import polars as pl

from casmi.metric import expected_rr, grouped_rr, place, place_expr


def test_unscored_negatives_rank_below_finite_truth():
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
    starts = np.array([0])
    is_true = np.array([True, False, False, False])
    s = np.array([.5, .9, .8, .1])
    keys = ["t", "a", "a", "b"]
    assert np.isclose(grouped_rr(starts, is_true, s)[0], 1 / 3)
    assert grouped_rr(starts, is_true, s, keys)[0] == 0.5


def test_keys_merge_truth_drawings_and_keep_null_keys_apart():
    starts = np.array([0, 3])
    is_true = np.array([True, False, False, False, True, False])
    s = np.array([.2, .9, .1, .7, .4, .7])
    keys = ["t", "t", "x", None, "u", None]
    rr = grouped_rr(starts, is_true, s, keys)
    assert rr[0] == 1.0
    assert np.isclose(rr[1], 1 / 3)
    assert grouped_rr(np.array([0]), np.array([True, False, False]), np.array([.5, np.nan, .9]), ["t", "a", "a"])[0] == 0.5
    assert grouped_rr(np.array([0]), np.array([True, False, False]), np.array([.5, np.nan, .1]), ["t", "a", "a"])[0] == 1.0


def test_keys_match_issued_list_dedup():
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


def test_scores_within_the_tolerance_tie_and_beyond_it_order():
    starts = np.array([0])
    near = grouped_rr(starts, np.array([True, False]), np.array([1000.0, 1000.005]))
    far = grouped_rr(starts, np.array([True, False]), np.array([1000.0, 1000.02]))
    np.testing.assert_allclose(near, expected_rr(np.array([0]), np.array([1])))
    np.testing.assert_allclose(far, [0.5])


def test_the_tolerance_floor_is_absolute_near_zero():
    t = np.array([True, False])
    np.testing.assert_allclose(grouped_rr(np.array([0]), t, np.array([0.0, 5e-6])), [0.75])
    np.testing.assert_allclose(grouped_rr(np.array([0]), t, np.array([0.0, -5e-5])), [1.0])


def test_reduction_noise_cannot_order_a_no_evidence_tie():
    st = np.float32(-37.21875)
    rival = np.nextafter(st, np.float32(0), dtype=np.float32)
    for scores in ([st, rival], [rival, st]):
        rr = grouped_rr(np.array([0]), np.array([True, False]), np.array(scores, np.float64))
        np.testing.assert_allclose(rr, [0.75])


def test_place_leaves_an_infinite_truth_without_tolerance():
    above, level = place(np.array([-np.inf, -1e300, 0.0]), np.array(-np.inf))
    assert above.tolist() == [False, True, True] and level.tolist() == [True, False, False]


def test_place_expr_reads_shifted_scores_at_the_raw_truth_tolerance():
    d = pl.DataFrame({"raw": [1000.0, 1000.005, 999.0], "is_true": [True, False, False]})
    x = pl.col("raw") - pl.col("raw").mean()
    best = x.filter(pl.col("is_true")).max()
    def counts(*scale):
        above, level = place_expr(x, best, *scale)
        return d.select(above.sum().alias("above"), level.sum().alias("level")).row(0)

    shifted, raw = counts(), counts(pl.col("raw").filter(pl.col("is_true")).max())
    assert shifted == (1, 1) and raw == (0, 2)
    np.testing.assert_array_equal(np.array(place(d["raw"].to_numpy(), 1000.0)).sum(1), raw)


def test_a_truth_drawing_tied_just_below_joins_the_truth_by_key():
    s = np.array([0.0, -5e-6, 3e-6, 4e-6, -1.0])
    keys = ["T", "T", "R", "R", "Q"]
    np.testing.assert_allclose(grouped_rr(np.array([0]), np.array([True, False, False, False, False]), s, keys), [0.75])


def test_fgate_reads_an_unscored_truth_at_the_scale_of_the_mean_it_stands_at():
    from casmi.studies.fgate_standalone import per_query

    t = pl.DataFrame({"qid": [0] * 3, "formula": ["A"] * 3, "is_true": [True, False, False], "s": [None, 1000.005, 999.995]})
    np.testing.assert_allclose(per_query(t, "s")["rr"], expected_rr(np.array([0]), np.array([2])))
