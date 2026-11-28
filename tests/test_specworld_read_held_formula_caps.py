import polars as pl
import pytest

from scripts.specworld.read_held_formula_caps import _caps


def test_reports_proposal_depth_on_full_query_denominator():
    queries = pl.DataFrame({"qid": [4, 9, 11], "truth_key": ["A", "B", "C"],
                            "cls": ["C1", "C2", "C3"], "pool": ["np", "pub", "pub"]})
    rows = pl.DataFrame({"qid": [4, 9, *([9] * 16)], "metric_key": ["A", "B", *map(str, range(16))],
                         "source_rank": [1, 17, *range(1, 17)]})
    result = _caps(queries, rows, 32).filter(pl.col("cls") == "all")
    assert result.select("cap", "queries", "reached").rows() == [(16, 3, 1), (32, 3, 2)]
    assert result["mrr25"].to_list() == pytest.approx([1 / 3, (1 + 1 / 17) / 3])
    with pytest.raises(ValueError, match="contiguous"):
        _caps(queries, rows.filter(pl.col("metric_key") != "0"), 32)
