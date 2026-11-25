import numpy as np
import polars as pl

from scripts.w1_autopsy.inputs import _exact_coverage


def test_same_key_truth_and_candidate_exposure_are_independent():
    queries = pl.DataFrame({
        "bag_id": [1, 2, 3, 4, 5],
        "qid": [11, 12, 13, 14, 15],
        "truth_key": ["A", "B", "C", "D", "E"],
        "cls": ["C1", "C2", "C2", "C3", "C3"],
    })
    candidates = pl.DataFrame({
        "bag_id": [1, 2, 2, 3, 4],
        "qid": [11, 12, 12, 13, 14],
        "key": ["A", "B", "Z", "C", "D"],
        "ok": [True, True, True, False, True],
    })
    data = _exact_coverage(queries, candidates, np.array([
        [True, False],
        [False, False],
        [False, True],
        [True, False],
        [True, True],
    ]))
    assert data["truth_same_key"].to_list() == [True, False, False, True, False]
    assert data["any_candidate_exact"].to_list() == [True, True, False, True, False]
    assert data["rag_eligible"].to_list() == [True, False, True, False, True]
