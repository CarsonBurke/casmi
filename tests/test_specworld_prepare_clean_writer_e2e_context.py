import polars as pl
import pytest

from scripts.specworld.prepare_clean_writer_e2e_context import _merge_contexts


def test_stable_historical_order_and_unsupported_literal_appends():
    old = pl.DataFrame({
        "qid": [1, 1], "ik14": ["literalB", "literalA"], "metric_key": ["a", "a"],
        "formula": ["C", "C"], "smiles": ["B", "A"], "rank": [1, 0], "row": [9, 5],
    })
    fresh = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1], "metric_key": ["b", "c", "d", "e", "f"], "formula": ["C"] * 5,
        "smiles": ["B2", "C", "D", "E", "F"], "source_rank": [2, 3, 1, 5, 4],
    })
    literal = pl.DataFrame({
        "smiles": ["B2", "C", "D", "E", "F"],
        "ik14": ["literalB", "literalD", "literalD", "literalE", None],
    })
    pool, ledger = _merge_contexts(old, fresh, literal)
    assert pool.select("ik14", "metric_key", "writer_rank", "historical_graph_row").rows() == [
        ("literalA", "a", 1, 5), ("literalB", "a", 2, 9),
        ("literalD", "d", 3, None), ("literalE", "e", 4, None),
    ]
    assert ledger.select("metric_key", "unsupported_reason").rows() == [
        ("d", None), ("b", "historical_literal_collision"), ("c", "append_literal_collision"),
        ("f", "unreadable_literal_key"), ("e", None),
    ]
    with pytest.raises(ValueError, match="must be distinct"):
        _merge_contexts(old, fresh.with_columns(pl.lit("a").alias("metric_key")), literal)
