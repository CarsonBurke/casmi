"""Metric contracts for the frozen ranking callback; no model CPU inference."""
import numpy as np
import polars as pl
import pytest

from casmi.forward.ranking import CELLS, query_ranks, ranking_metrics


def fixture():
    queries = pl.DataFrame({"qid": range(4), "cell": CELLS, "metric_key": ["truth"] * 4})
    candidates = pl.DataFrame({"qid": [0, 0, 0, 1, 2, 3],
                               "metric_key": ["decoy", "decoy", "truth", "other", "truth", "truth"]})
    scores = np.array([3., 2., 1., 1., np.nan, 1.])
    return queries, candidates, scores


def test_missing_invalid_and_duplicate_candidates():
    queries, candidates, scores = fixture()
    result = ranking_metrics(queries, candidates, scores)
    assert result["ranking/npC2/mrr25"] == .5  # duplicate decoy occupies one rank
    assert result["ranking/npC3/missing_truth"] == 1
    assert result["ranking/pubC2/unusable_truth"] == 1
    assert result["ranking/pubC3/top1"] == 1
    assert result["ranking_macro_mrr25"] == .375
    assert result["ranking_macro_top1"] == .25
    assert result["ranking/nonfinite_candidates"] == 1
    assert query_ranks(queries, candidates, scores)["rr25"].to_list() == [.5, 0., 0., 1.]


def test_ties_use_fixed_candidate_order_and_cutoff_25():
    queries, candidates, scores = fixture()
    scores[0] = scores[2]  # decoy precedes truth
    assert ranking_metrics(queries, candidates, scores)["ranking/npC2/mrr25"] == .5
    extra = pl.DataFrame({"qid": [0] * 25, "metric_key": [f"d{i}" for i in range(25)]})
    candidates = pl.concat([extra, candidates])
    scores = np.r_[np.full(25, 10.), scores]
    assert ranking_metrics(queries, candidates, scores)["ranking/npC2/mrr25"] == 0


def test_empty_cell_and_misaligned_scores_fail():
    queries, candidates, scores = fixture()
    with pytest.raises(ValueError, match="length mismatch"):
        ranking_metrics(queries, candidates, scores[:-1])
    with pytest.raises(ValueError, match="cell pubC3 is empty"):
        ranking_metrics(queries.head(3), candidates, scores)

