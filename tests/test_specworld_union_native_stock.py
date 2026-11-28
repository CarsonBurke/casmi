import numpy as np
import polars as pl
import pytest

from scripts.specworld import union_native_stock as stock


def test_only_exact_archived_bags_qualify_for_stock_external_read():
    archived = pl.DataFrame({"qid": [1, 2, 3], "bag_id": [11, 22, 33], "spectra": [[2, 4], [7], [10]]})
    subset = archived.filter(pl.col("qid") != 2).reverse()
    assert stock._exact_external_bags(subset, archived, 2).rows() == [(1, [2, 4]), (3, [10])]
    with pytest.raises(ValueError, match="differ from the signed archive"):
        stock._exact_external_bags(subset.with_columns(spectra=pl.lit([7])), archived, 2)
    with pytest.raises(ValueError, match="differ from the signed archive"):
        stock._exact_external_bags(subset, archived, 3)
    with pytest.raises(ValueError, match="unsupported stock"):
        stock.open_stock(None, None, None, "physics-v5", "unknown")


def test_plateau_stock_veto_requires_excluded_physical_copies_and_disjoint_families():
    fit = pl.DataFrame({"qid": [1], "metric_key": ["AAA"], "group": ["a"], "family": ["f1"]})
    safe = pl.DataFrame({"qid": [2], "metric_key": ["BBB"], "group": ["b"], "family": ["f2"]})
    scans, copy, fit_scans = np.array([3, 4]), np.array([3, 4, 5]), np.array([1, 2])
    stock._plateau_veto(fit, safe, scans, copy, fit_scans)
    for role in fit.columns:
        with pytest.raises(ValueError, match="overlaps stock fit"):
            stock._plateau_veto(fit, safe.with_columns(fit[role]), scans, copy, fit_scans)
    with pytest.raises(ValueError, match="overlaps stock fit"):
        stock._plateau_veto(fit, safe, scans, copy, np.array([1, 3]))
    with pytest.raises(ValueError, match="overlaps stock fit"):
        stock._plateau_veto(fit, safe, scans, np.array([3, 5]), fit_scans)
