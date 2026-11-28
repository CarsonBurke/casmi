import numpy as np
import polars as pl
import pytest

from scripts.specworld.score_clean_writer_reference import COUNTS, FIELDS, checked_slots, panel_scores


def test_measured_slots_keep_allowed_owner_and_unique_copy_component():
    hits = pl.DataFrame({"qid": [2, 2, 2, 2], "query_row": [8, 8, 9, 8], "lib_row": [1, 2, 3, 4],
                        "mol_id": [0, 0, 1, 2], "metric_key": ["X", "X", "Y", "Z"],
                        "sim": [0.5, 0.8, 0.3, 0.4]})
    queries = pl.DataFrame({"qid": [2], "spectra": [[8, 9]]})
    members = pl.DataFrame({"lib_row": [1, 2, 4], "mol_id": [0, 0, 2], "copy_root": [7, 7, 4]})
    physical = pl.DataFrame({"lib_row": [1, 2, 3, 4], "mol_id": [0, 0, 1, 2],
                             "measured": [True, True, True, False]})
    blocked_keys = pl.Series("metric_key", ["Y"])
    actual = checked_slots(hits, queries, members, physical, blocked_keys)
    assert actual["lib_row"].to_list() == [2]

    with pytest.raises(ValueError, match="physical query bags"):
        checked_slots(hits.with_columns(query_row=pl.lit(5)), queries, members, physical, blocked_keys)
    with pytest.raises(ValueError, match="structural embargo"):
        checked_slots(hits, queries, members, physical, pl.Series("metric_key", ["X"]))


def test_candidate_relative_reference_scores_distinguish_exact_from_analog():
    rows = pl.DataFrame({"qid": [5, 5, 6], "metric_key": ["X", "Y", "Y"], "smiles": ["C", "CC", "CC"]})
    donors = pl.DataFrame({"qid": [5, 5], "metric_key": ["X", "Z"], "smiles": ["C", "CCC"], "sim": [0.8, 0.5]})
    fps = np.array([[1], [3], [7]], dtype=np.uint64)
    output = panel_scores(rows, donors, fps, {"C": 0, "CC": 1, "CCC": 2})
    assert output.select(COUNTS).rows() == [(1, 1), (0, 2), (0, 0)]
    assert output[FIELDS[0]].to_list() == pytest.approx([0.8, None, None])
    assert output[FIELDS[1]][0] == pytest.approx(1 / 3)
    assert output[FIELDS[1]][1] == pytest.approx((0.8**4 / 2 + 0.5**4 * 2 / 3) / (0.8**4 + 0.5**4))
    assert output[FIELDS[2]][0] == pytest.approx(0.5 / 3)
    assert output[FIELDS[2]][1] == pytest.approx(0.8 / 2)
    assert output[FIELDS[1]][2] is None
