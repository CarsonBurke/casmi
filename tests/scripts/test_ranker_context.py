"""lab.context: stage 2's six relativisations of a component score, and a query-level column read raw alone."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
lab = pytest.importorskip("lab")


def test_a_query_level_column_is_read_raw_alone():
    block = pl.DataFrame({"qid": [0, 0, 0, 1, 1], "formula": ["A", "A", "B", "C", "C"],
                          "s": [1.0, 3.0, 2.0, None, 5.0], "q": [0.7, 0.7, 0.7, None, None]})
    assert lab.per_query_constant(block, "q") and not lab.per_query_constant(block, "s")
    x = lab.context(block, ["s", "q"], frozenset({"q"}))
    assert x.shape == (5, 7)
    np.testing.assert_allclose(x[:, 0], [1, 3, 2, np.nan, 5])
    np.testing.assert_allclose(x[:, 1], [-2, 0, -1, np.nan, 0])  # gap to the query's best
    np.testing.assert_allclose(x[:, 6], [0.7, 0.7, 0.7, np.nan, np.nan], rtol=1e-6)
    np.testing.assert_array_equal(lab.context(block, ["s", "q"])[:, :6], x[:, :6])  # s's six as before


def test_a_copy_value_is_joined_beside_its_score_and_is_no_feature(tmp_path):
    cands = pl.DataFrame({"qid": pl.Series([0, 0, 1], dtype=pl.UInt32), "ik14": ["a", "b", "c"]})
    pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"], "s1": [3.0, 1.0, 2.0],
                  "s1@non_np": [0.5, 1.0, 2.0]}).write_parquet(tmp_path / "x.parquet")
    out, cols = lab.with_extra(cands, tmp_path / "x.parquet", "v")
    assert cols == ["v.s1"]
    assert out["v.s1@non_np"].to_list() == [0.5, 1.0, 2.0]
