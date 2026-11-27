import numpy as np
import polars as pl

from scripts.c3_rerank.w1 import rerank_prefix
from scripts.c3_rerank.widen import nominate


def test_rerank_prefix_preserves_unscored_positions_and_outside_nominations():
    keys = np.array(["a", "b", "c", "d", "e"], dtype=object)
    scores = np.array([0., np.nan, 3., 4., 500.])
    assert rerank_prefix(keys, scores, 4).tolist() == ["d", "b", "c", "a", "e"]
    assert keys.tolist() == ["a", "b", "c", "d", "e"]


def test_rerank_prefix_keeps_writer_order_for_ties_and_missing_scores():
    keys = np.array(["a", "b", "c", "d"], dtype=object)
    assert rerank_prefix(keys, np.array([0., np.inf, 3., 3.]), 4).tolist() == ["c", "b", "d", "a"]
    assert np.array_equal(rerank_prefix(keys, np.full(4, np.nan), 4), keys)

def test_widened_nomination_removes_parent_keys_and_wrong_formulas_before_ranking():
    keys = [letter * 14 for letter in "ABCDE"]
    rows = pl.DataFrame({"qid": [1, 1, 1, 1, 2], "key": keys,
                         "formula": ["CH4", "C2H6", "CH4", "CH4", "CH4"],
                         "writer": [5., 4., 3., 3., 9.]})
    requested = pl.DataFrame({"qid": [1], "formula": ["CH4"]})
    incumbent = pl.DataFrame({"qid": [1], "key": [keys[0]]})
    actual = nominate(rows.reverse(), requested, incumbent)
    assert actual.select("key", "writer_rank").rows() == [(keys[2], 1), (keys[3], 2)]
