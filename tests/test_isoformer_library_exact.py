import polars as pl
import pytest

from casmi.isoformer.library_exact import pool_exact_scans


def test_complete_query_denominator_and_best_independent_reference():
    bags = pl.DataFrame({"bag_id": [1, 2], "spectra": [[10, 11], [20]]})
    matches = pl.DataFrame({"bag_id": [1, 1, 1, 1, 2], "row": [7, 7, 7, 8, 7],
                            "key": ["a", "a", "a", "b", "a"], "query_row": [10, 10, 10, 11, 20],
                            "cosine": [.6, .8, .8, None, .3]})
    assert pool_exact_scans(matches, bags).rows() == [(1, 7, "a", .4), (2, 7, "a", .3)]


def test_exact_comparison_rejects_other_bag_acquisition():
    bags = pl.DataFrame({"bag_id": [1, 2], "spectra": [[10], [20]]})
    matches = pl.DataFrame({"bag_id": [1], "row": [7], "key": ["a"], "query_row": [20], "cosine": [.5]})
    with pytest.raises(ValueError, match="foreign acquisition"):
        pool_exact_scans(matches, bags)
