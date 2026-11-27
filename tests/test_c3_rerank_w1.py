import numpy as np

from scripts.c3_rerank.w1 import rerank_prefix


def test_rerank_prefix_preserves_unscored_positions_and_outside_nominations():
    keys = np.array(["a", "b", "c", "d", "e"], dtype=object)
    scores = np.array([0., np.nan, 3., 4., 500.])
    assert rerank_prefix(keys, scores, 4).tolist() == ["d", "b", "c", "a", "e"]
    assert keys.tolist() == ["a", "b", "c", "d", "e"]


def test_rerank_prefix_keeps_writer_order_for_ties_and_missing_scores():
    keys = np.array(["a", "b", "c", "d"], dtype=object)
    assert rerank_prefix(keys, np.array([0., np.inf, 3., 3.]), 4).tolist() == ["c", "b", "d", "a"]
    assert np.array_equal(rerank_prefix(keys, np.full(4, np.nan), 4), keys)
