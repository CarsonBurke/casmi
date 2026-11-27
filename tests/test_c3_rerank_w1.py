import numpy as np
import polars as pl

from casmi.chem import metric_key
from scripts.c3_rerank.w1 import rerank_prefix
from scripts.c3_rerank.widen import exact_prefix


def test_rerank_prefix_preserves_unscored_positions_and_outside_nominations():
    keys = np.array(["a", "b", "c", "d", "e"], dtype=object)
    scores = np.array([0., np.nan, 3., 4., 500.])
    assert rerank_prefix(keys, scores, 4).tolist() == ["d", "b", "c", "a", "e"]
    assert keys.tolist() == ["a", "b", "c", "d", "e"]


def test_rerank_prefix_keeps_writer_order_for_ties_and_missing_scores():
    keys = np.array(["a", "b", "c", "d"], dtype=object)
    assert rerank_prefix(keys, np.array([0., np.inf, 3., 3.]), 4).tolist() == ["c", "b", "d", "a"]
    assert np.array_equal(rerank_prefix(keys, np.full(4, np.nan), 4), keys)

def test_widened_nomination_removes_parent_and_wrong_formula_and_merges_spelling_counts():
    rows = pl.DataFrame({"qid": [1, 1, 1, 1, 2], "smiles": ["CCCO", "CC", "CC(O)C", "OC(C)C", "CCC"],
                         "writer": [5., 4., 3., 2., 9.], "draw_count": [1, 1, 1, 2, 1]})
    requested = pl.DataFrame({"qid": [1, 2], "formula": ["C3H8O", "C3H8O"]})
    incumbent = pl.DataFrame({"qid": [1], "key": [metric_key("CCCO")]})
    actual, _ = exact_prefix(rows, requested, incumbent, workers=1)
    assert actual.select("smiles", "writer_rank", "draw_count").rows() == [("CC(O)C", 1, 3)]
