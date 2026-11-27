import numpy as np
import polars as pl
import pytest

from scripts.c3_rerank.report import rr, slot_scores
from scripts.c3_rerank.score import bind_scores


def test_metric_key_rr_keeps_missing_queries_and_exact_ties():
    meta = pl.DataFrame({"qid": [0, 1, 2], "truth_key": ["a", "a", "a"]})
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 1, 1], "key": ["a", "b", "b", "a", "b"],
        "score": [1., 1., 1., None, .5],
    })
    np.testing.assert_allclose(rr(rows, meta, "score"), [.75, 0, 0])


def test_slot_scores_reorders_finite_reader_positions_and_preserves_gauge():
    candidates = pl.DataFrame({"writer": [-1., -2., -3., -4.], "reader": [0., None, 9., 5.]})
    np.testing.assert_allclose(slot_scores(candidates, "reader"), [-4., -2., -1., -3.])


def test_score_binding_rejects_unknown_and_repeated_draws():
    table = pl.DataFrame({"qid": [0, 0], "ik14": ["a", "b"], "row": [7, 3]})
    raw = pl.DataFrame({"qid": [0], "ik14": ["b"], "score": [.5]})
    result = bind_scores(raw, table, ("score",))
    assert result["row"].to_list() == [7, 3]
    assert result["score"].to_list() == [None, .5]
    with pytest.raises(ValueError, match="new or repeated"):
        bind_scores(pl.concat([raw, raw]), table, ("score",))
    with pytest.raises(ValueError, match="new or repeated"):
        bind_scores(raw.with_columns(ik14=pl.lit("c")), table, ("score",))
