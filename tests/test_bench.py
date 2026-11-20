from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.bench.__main__ import paired_intervals, query_rr
from casmi.bench.build import take_rows


def test_project_raw_rows_in_source_order(tmp_path: Path):
    path = tmp_path / "raw.parquet"
    frame = pl.DataFrame({"mz": [[float(i)] * i for i in range(9)], "id": range(9)})
    frame.write_parquet(path, row_group_size=3)
    ids = np.array([0, 2, 4, 8])
    assert pl.from_arrow(take_rows(path, ["id", "mz"], ids, batch_size=2)).equals(frame[ids].select("id", "mz"))


def test_rr_preserves_empty_rosters_and_metric_key_ties():
    rows = {
        "key": np.array(["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC",
                         "DDDDDDDDDDDDDD"], dtype="S14"),
        "predicted_formula": np.array([1, 1, 1, 1, 0], dtype=bool),
    }
    bench = SimpleNamespace(
        queries=pl.DataFrame({
            "query_id": ["ties", "empty", "unscored", "other_formula"],
            "panel": ["panel"] * 4, "stratum": ["source"] * 4,
            "truth_key": ["AAAAAAAAAAAAAA", "EEEEEEEEEEEEEE", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
        }),
        query_off=np.array([0, 3, 3, 4, 5]),
        rows=rows,
        row_mask=lambda _: rows["predicted_formula"],
    )
    rr = query_rr(bench, {"scorer": np.array([0., 0., 0., np.nan, 1.])}, "predicted")
    np.testing.assert_allclose(rr["scorer"], [.75, 0, 0, 0])
    assert rr["truth_retrieved"].to_list() == [True, False, True, False]
    assert rr["scorer_truth_scored"].to_list() == [True, False, False, False]


def test_bootstrap_preserves_all_stratum_sizes_and_pairing():
    pairs = paired_intervals(
        np.array([[1, -1], [1, -1], [0, 0], [0, 0]]), np.array(["a", "a", "b", "b"]), 129
    )
    np.testing.assert_array_equal(pairs, [[.5, .5], [-.5, -.5]])


def test_projected_rr_preserves_ties_empty_queries_and_unscored_truth():
    from casmi.bench.__main__ import projected_rr

    rr, scored = projected_rr(
        np.array([0, 1, 1, 2, 3]), np.array([0, 2, 2, 4]),
        np.array([True, False, True, False]), np.array([0., 0., -1., np.nan, 0.]),
    )
    np.testing.assert_allclose(rr, [.75, 0, 0])
    np.testing.assert_array_equal(scored, [True, False, False])
