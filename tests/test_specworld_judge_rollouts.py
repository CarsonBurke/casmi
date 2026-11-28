from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.specworld.judge_rollouts import project_issued, training_queries


def test_rollout_projection_keeps_exact_training_hit_and_drops_shared_native_keys():
    queries = pl.DataFrame({"qid": [10, 11], "truth_key": ["true", "else"]})
    native = pl.DataFrame({"qid": [10, 10, 10], "key": ["true", "wrong", "perm-db"]})
    draws = pl.DataFrame({
        "qid": [10, 10, 10, 10, 12], "key": ["true", "wrong", "perm-db", "novel", "out-of-scope"],
        "gen_rank": [0, 1, 2, 3, 0],
    })
    assert project_issued(draws, queries, native, training=True)["key"].to_list() == ["true", "novel"]
    assert project_issued(draws, queries, native, training=False)["key"].to_list() == ["novel"]


def test_fit_acquisitions_use_distinct_width_matched_controls():
    data = SimpleNamespace(
        owners=np.array([1, 2, 3, 4]),
        groups=np.array([100, 100, 200, 300]),
        formulas=np.array(["C2H6"] * 4),
        keys=np.array(["a", "b", "c", "d"]),
        wrong_scan=np.array([-1, 4, 4, 5, -1, -1, -1, -1]),
        scan_member=np.array([-1, 0, 0, 0, 1, 1, 2, 3]),
    )
    roster = pl.DataFrame({
        "split": ["fit", "source-calibration", "source-calibration", "fit"],
        "qid": [1, 2, 3, 4], "owner": [1, 2, 3, 4],
        "scans": [[1, 2, 3], [4], [6], [7]], "truth_key": ["a", "b", "c", "d"],
        "formula": ["C2H6"] * 4,
    })
    projected = training_queries(roster, data)
    fit = projected["fit"]
    assert fit["qid"].to_list() == [1]
    assert fit["generator_scans"].to_list() == [[1, 2, 3]]
    assert fit["scans"].to_list() == [[1, 3]]
    assert fit["wrong_scans"].to_list() == [[4, 5]]
    assert fit["wrong_keys"].to_list() == [["b"]]
    assert projected["source-calibration"]["qid"].to_list() == [3]
