import numpy as np
import polars as pl
import pytest

from scripts.omni_np.evaluate import exact_frontier, hit64, join_score, query_rr, spearman, summaries


def test_duplicate_drawing_ties_and_missing_queries():
    q = pl.DataFrame({"qid": [1, 2, 3]})
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 1, 2, 2],
        "mkey": ["truth", "duplicate", "duplicate", "unscored", "truth", "rival"],
        "is_true": [True, False, False, False, True, False],
        "score": [2., 2., 2., None, None, 3.],
    })
    per = query_rr(q, rows, ("score",))
    assert per["score"].to_list() == [.75, 0., 0.]
    assert per["truth_present"].to_list() == [True, True, False]
    assert per["score_scored"].to_list() == [True, False, False]
    assert summaries(per, {"all": pl.lit(True)}, ("score",))["all"]["mrr_at_25"] == {"score": .25}


def test_exact_frontier_only_resolves_score_relevant_drawings(monkeypatch):
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 1, 1],
        "is_true": [True, False, False, False, True, False, False],
        "isomer_row": [-1, 7, 8, 9, -1, 7, 10],
        "mkey": ["A" * 14, None, None, None, "B" * 14, None, None],
        "omni_np": [2., 2., 1., None, None, 4., None],
    })
    monkeypatch.setattr("scripts.omni_np.evaluate.grant", lambda: 1)

    class Keys:
        def metric_keys(self, ids, workers):
            np.testing.assert_array_equal(ids, [7])
            assert workers == 1
            return np.array(["C" * 14])

    assert exact_frontier(rows, Keys())["mkey"].to_list() == [
        "A" * 14, "C" * 14, None, None, "B" * 14, "C" * 14, None,
    ]


def test_nomination_and_spearman_use_distinct_metric_identities():
    n = 66
    rows = pl.DataFrame({
        "qid": [0] * n,
        "ik14": [str(i).zfill(2) for i in range(n)],
        "mkey": [str(0), *map(str, range(n - 1))],
        "is_true": [i == 64 for i in range(n)],
        "right": np.arange(n, 0, -1).astype(float),
        "perm": np.arange(n, 0, -1).astype(float),
    })
    assert hit64(rows, "right")["right_top64"].item() is True
    assert spearman(rows, ("right", "perm")) == {"queries": 1, "median": 1.0, "iqr": [1.0, 1.0]}


def test_read_requires_physical_row_even_when_score_is_null(tmp_path):
    roster = pl.DataFrame({"qid": [0, 0], "ik14": ["a", "b"]})
    path = tmp_path / "score.parquet"
    source = roster.with_columns(score=pl.Series([1., None]))
    source.head(1).write_parquet(path)
    with pytest.raises(ValueError, match="omits a frozen"):
        join_score(roster, path, "read")
    source.write_parquet(path)
    assert join_score(roster, path, "read").sort("ik14")["read"].to_list() == [1., None]
