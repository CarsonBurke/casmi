import numpy as np
import polars as pl
import pytest

from scripts.specworld.assemble_union_native_features import conditioned_v7_ranks, formula_scores
from scripts.specworld.prepare_union_native_shard import native_shards


def test_native_term_budget_splits_between_owners():
    owners = pl.DataFrame({"qid": [2, 5, 8, 10, 15, 30]})
    count = np.array([0, 3, 4, 0, 1, 0])
    chunks = [(group["qid"].to_list(), terms) for group, terms in native_shards(owners, count, 4)]
    assert chunks == [([2, 5], 3), ([8, 10], 4), ([15, 30], 1)]
    with pytest.raises(ValueError, match="bounded physical terms"):
        list(native_shards(owners, count, 3))


def test_formula_projection_keeps_the_fixed_drawing_and_full_window():
    drawing = {"qid": [2, 2, 3], "metric_key": ["A", "B", "C"], "isomer_row": [7, 9, 10]}
    nomination = pl.DataFrame(drawing | {"formula": ["C", "C", "H"], "formula_rank": [1, 1, 2],
                                        "formula_posterior": [.6, .6, .2]})
    scores = pl.DataFrame({"qid": [2, 3], "formula": ["C", "H"], "right_rank": [1, 2],
                           "right_posterior": [.6, .2], "wrong_rank": [13, None], "wrong_posterior": [.09, None]})
    expected = formula_scores(nomination, scores)
    assert expected.select(drawing.keys()).equals(pl.DataFrame(drawing))
    assert expected["wrong_formula_rank"].to_list() == [13, 13, None]
    np.testing.assert_allclose(expected["right_formula_logp"], np.log([.6, .6, .2]))
    with pytest.raises(ValueError, match="full-window hypotheses"):
        formula_scores(nomination, scores.with_columns(pl.col("right_posterior") / 2))


def test_wrong_v7_order_uses_wrong_formula_probabilities_on_fixed_candidates():
    nomination = pl.DataFrame({
        "panel": ["v4", "v4"], "qid": [3, 3], "bag_id": [3, 3], "swap_qid": [4, 4],
        "formula": ["C", "H"], "metric_key": ["A", "B"], "isomer_row": [1, 2],
        "source_rank": [1, 89], "formula_rank": [1, 2], "formula_posterior": [.6, .2],
        "wrong_substructure_score": [1., 1.],
    })
    wrong = pl.DataFrame({"qid": [3, 3], "formula": ["C", "H"], "wrong_rank": [2, 1],
                          "wrong_posterior": [.2, .7]})
    result = conditioned_v7_ranks(nomination, wrong)
    assert result.select(nomination.columns).equals(nomination)
    assert result["wrong_source_rank"].to_list() == [89, 1]
