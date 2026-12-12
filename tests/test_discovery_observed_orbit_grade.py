from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_orbit_grade as grade


def test_literal_product_inventory_keeps_unobserved_rows_distinct():
    offsets = np.array([0, 0, 3, 3, 8, 8])
    codes = np.array([0, 1, 1, 2, 2, 2, 0, 0])
    levels = np.array([1, 2, 3])
    actual = grade.redundancy(offsets, codes, levels)
    np.testing.assert_allclose(actual, [np.nan, 1 / 3, np.nan, 2 / 5, np.nan])
    codes[0] = 1
    with pytest.raises(ValueError, match="nonintegral"):
        grade.redundancy(offsets, codes, levels)


def test_redundancy_handles_a_zero_path_interval_across_block_boundaries():
    widths = np.zeros(16391, dtype=np.int32)
    widths[[7, -1]] = 2
    got = grade.redundancy(np.r_[0, widths.cumsum()], np.array([0, 0, 1, 1]), np.array([2, 1]))
    assert got[7] == 0.5 and got[-1] == 0
    assert np.isnan(got).sum() == len(widths) - 2


def test_same_formula_and_other_formula_rivals_need_not_agree():
    menu = SimpleNamespace(sid=np.array([[1, 2, 3, -1]] * 3), groups=np.array([[1, 1, 2, -1]] * 3))
    target = np.array([0, 1, 4])
    prices = np.array([[5.0, 4.0, 3.0, 9.0]] * 3)
    fractions = np.array([[0.4, 0.1, 0.8, np.nan], [np.nan, 0.1, 0.15, np.nan], [0.4, 0.1, 0.8, np.nan]])
    cells = grade.rivals(menu, target, prices, fractions)
    assert cells["rival_more"].tolist() == [True, False, False]
    assert cells["cross_less"].tolist() == [True, False, False]
    assert cells["cross_similar"].tolist() == [False, True, False]


def test_compared_arms_and_no_test_labels():
    trial = grade.event.trial("path_orbit_issue")
    keys = ("paired", "hazard", *grade.event.arms(trial))
    pairs = grade.comparisons(keys)
    assert len(pairs) == len(set(pairs)) == 47
    for k in ("public", "mixed", "exponent", "resolved", "root"):
        assert ("products." + k, "products.repeat") in pairs
    with pytest.raises(ValueError):
        grade.assess(trial, None, None, "test")
