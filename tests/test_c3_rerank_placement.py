import polars as pl

from scripts.c3_rerank.placement import WIDTH, features


def test_verifier_features_use_complete_slates_only():
    rows = pl.DataFrame({
        "qid": [1, 1, 2] + [3] * (WIDTH + 1),
        "key": ["a", "b", "a"] + [str(x) for x in range(WIDTH + 1)],
        "omni": [2., 3., 4.] + [None] * (WIDTH + 1),
        "e2e": [5., 10., 15.] + [None] * (WIDTH + 1),
    })
    cand, query = features(rows)
    assert cand["qid"].to_list() == [1, 1, 2]
    assert cand["omni_percentile"].to_list() == [0., 1., 0.]
    assert query.sort("qid").select("e2e_top", "e2e_gap").rows() == [(10., 5.), (15., None)]
