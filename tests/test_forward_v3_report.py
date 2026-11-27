"""The independent permutation gate uses common drawing rows and tie-correct ranks."""

import numpy as np
import polars as pl
import pytest

from scripts.forward_v3.report import LL, within_query_spearman
from scripts.forward_v3.score import physical_slots


def test_permutation_ranks_only_common_finite_rows_with_average_ties():
    right = pl.DataFrame({
        "qid": [1] * 5 + [2, 2, 3, 4],
        "ik14": ["a", "b", "c", "d", "left_only", "a", "b", "a", "a"],
        LL: [1., 2., 2., 4., 99., 1., 1., 1., float("inf")],
    })
    perm = pl.DataFrame({
        "qid": [1] * 5 + [2, 2, 3, 4],
        "ik14": ["a", "b", "c", "d", "right_only", "a", "b", "a", "a"],
        LL: [-1., -1., 1., 3., -99., 1., 2., 2., 3.],
    })
    result = within_query_spearman(right, perm)
    expected = np.corrcoef([1, 2.5, 2.5, 4], [1.5, 1.5, 3, 4])[0, 1]
    assert result["common_finite_rows"] == 7
    assert result["queries_with_common_rows"] == 3
    assert result["usable_queries"] == 1
    assert result["median_rho"] == pytest.approx(expected)


def test_permutation_rejects_duplicate_drawing_scores():
    dup = pl.DataFrame({"qid": [1, 1], "ik14": ["a", "a"], LL: [1., 2.]})
    with pytest.raises(ValueError, match="repeated identity"):
        within_query_spearman(dup, dup)


def test_held_slots_preserve_query_order_and_repeated_physical_scans():
    local = np.array([1, 0, 2, 0])
    physical = np.array([3, 8, 8, 8])
    np.testing.assert_array_equal(physical_slots(local, physical), [8, 3, 8])
    with pytest.raises(ValueError, match="two physical acquisitions"):
        physical_slots(local, np.array([3, 8, 8, 9]))
