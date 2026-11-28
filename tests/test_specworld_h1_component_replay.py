import numpy as np
import polars as pl
import pytest

from scripts.specworld.h1_component_replay import donor_pair_arrays, legacy_matches


def test_legacy_overlap_requires_same_query_key_and_exact_drawing():
    slate = pl.DataFrame({"qid": [10, 10, 11], "metric_key": ["A", "B", "A"],
                          "smiles": ["CC", "O", "CC"], "isomer_row": [7, 4, 7]})
    archive = pl.DataFrame({"qid": [10, 10, 11, 12], "ik14": ["A", "B", "B", "A"],
                            "smiles": ["CC", "[OH2]", "CC", "CC"], "stage2_score": [.5, .2, .1, .7]})
    matches = legacy_matches(slate, archive)
    assert matches.rows() == [(10, "A", 7, .5)]
    duplicated = pl.concat([archive, archive.head(1)])
    with pytest.raises(pl.exceptions.ComputeError, match="did not fulfill 1:1 validation"):
        legacy_matches(slate, duplicated)


def test_donor_projection_keeps_archived_slots_and_exact_permissions():
    cells = pl.DataFrame({"bag_id": [1, 2], "ik14": ["A", "A"], "smiles": ["C", "C"], "formula": ["CH4", "CH4"]})
    donors = pl.DataFrame({"bag_id": [1, 1], "key": ["A", "A"], "smiles": ["C", "C"],
                          "formula": ["CH4", "CH4"], "rank": [2, 0], "exact_eligible": [False, True]})
    fp = np.zeros(32, np.uint64)
    fp[0] = 1
    pair, exact, same = donor_pair_arrays(cells, donors, 3, {"C": fp})
    np.testing.assert_array_equal(pair[:, :, 0], [[1, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(exact, [[True, False, False], [False, False, False]])
    np.testing.assert_array_equal(same, [[True, False, True], [False, False, False]])
