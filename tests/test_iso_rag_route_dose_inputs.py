import numpy as np
import polars as pl
import pytest

from scripts.iso_rag.route_dose_inputs import _query_cells, select_signed_site_cohort


def test_sample_uses_lowest_site_bearing_variant_and_all_scans():
    bags = pl.DataFrame({
        "bag_id": [15, 8, 2, 9, 6, 11],
        "spectra": [[26], [12, 10], [10, 12], [5], [7, 4], [4, 7]],
        "is_true": [True, True, False, True, False, True],
    })
    candidates = np.array([[2, 1], [6, 2], [6, 3], [8, 4], [9, 5], [11, 6], [15, 7]])
    sites = np.array([[1, 2], [1, 4], [2, 0], [3, 1], [4, 8], [5, 6], [6, 5]])

    rep, kept, acquisitions, eligible = select_signed_site_cohort(bags, candidates, sites, 16)
    assert rep.tolist() == [6, 8, 9, 15]
    assert kept.tolist() == [[0, 2], [0, 3], [1, 4], [2, 5], [3, 7]]
    assert acquisitions == [[4, 7], [10, 12], [5], [26]]
    assert eligible == 4
    cells = _query_cells(kept, acquisitions)
    assert cells.spec_off.tolist() == [0, 2, 4, 5, 6]
    assert cells.spec.tolist() == [4, 7, 10, 12, 5, 26]

    rep, _, _, _ = select_signed_site_cohort(bags, candidates, sites, 2)
    assert rep.tolist() == [8, 15]


def test_sample_rejects_repeated_scan_for_measured_site():
    bags = pl.DataFrame({"bag_id": [3], "spectra": [[19, 19]]})
    with pytest.raises(ValueError, match="repeats a scan"):
        select_signed_site_cohort(bags, np.array([[3, 0]]), np.array([[0, 4]]), 1)
