import numpy as np
import polars as pl

from scripts.c3_rerank.placement import WIDTH, features
from scripts.c3_rerank.widen_report import calibration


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


def test_widened_calibration_keeps_none_for_queries_without_proposals():
    owners = np.asarray([0, 1])
    train = np.asarray([True, False, False])
    rows = np.ones((2, 1))
    observed = calibration(rows, owners, np.asarray([False, True]), train, [0., 0., 0.],
                           np.asarray([.5, .5]))
    np.testing.assert_allclose(observed[1], [.5, np.log(2), .5, .25, 0.])
    np.testing.assert_allclose(observed[2], [1., 0., 0., 0., 1.])
