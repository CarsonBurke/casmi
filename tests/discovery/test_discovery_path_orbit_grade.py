"""Multiplicity diagnostics use real drawing opportunities and fixed, eligible offers."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import path_orbit_grade as grade


def test_codes_credit_a_product_once_and_exclude_padding():
    offsets = np.array([0, 0, 6, 6, 8], np.int32)
    codes = np.array([0, 2, 1, 2, 2, 1, 0, 0], np.uint8)
    levels = np.array([1, 2, 3], np.uint16)
    assert grade.opportunities(np.array([1, 2, 3]), offsets, codes, levels).tolist() == [
        [6, 3],
        [0, 0],
        [2, 2],
    ]
    with pytest.raises(ValueError, match="invalid physical drawing"):
        grade.opportunities(np.array([0]), offsets, codes, levels)
    codes[1] = 1
    with pytest.raises(ValueError, match="nonintegral"):
        grade.opportunities(np.array([1]), offsets, codes, levels)


def test_ratio_is_independent_of_excess_and_missing_when_no_paths():
    a = np.array([[20, 10], [10, 5], [4, 2], [1, 1], [0, 0]])
    b = np.array([[10, 2], [6, 3], [6, 4], [0, 0], [0, 0]])
    signs = grade.contrasts(a, b)
    np.testing.assert_array_equal(signs["ratio"], [-1, 0, 1, np.nan, np.nan])
    np.testing.assert_array_equal(signs["excess"], [1, 1, 0, 0, 0])
    a[3, 1] = 0
    with pytest.raises(ValueError, match="impossible"):
        grade.contrasts(a, b)


def test_frozen_rivals_ignore_misses_ties_and_padding():
    z = np.array([[4, 3, 3], [3, -np.inf, -np.inf], [8, 7, 6], [9, 8, 7]])
    valid = np.isfinite(z)
    target = np.array([0, 0, 3, 1])
    lexical = np.array([["b", "c", "a"]] * 4)
    assert grade.strongest(z, valid, target).tolist() == [1, 9]
    assert grade.strongest(z, valid, target, lexical).tolist() == [2, 9]
    target[1] = 2
    with pytest.raises(ValueError, match="changed rival set"):
        grade.strongest(z, valid, target)


def test_fresh_rivals_outside_sparse_projection_stay_in_main_analysis():
    z = np.array([[4, 3, 0], [2, 3, 1]])
    p = SimpleNamespace(native=z, target=np.array([0, 2]))
    tape = SimpleNamespace(logits=np.stack([z, z[:, ::-1]]), arms=("repeat", "repeat_joint"))
    index = np.array([[1, 2, 3], [3, 2, 1]])
    counts = SimpleNamespace(
        offsets=np.array([0, 0, 1, 3, 6], np.int32),
        codes=np.array([0, 1, 1, 0, 1, 1], np.uint8),
        values=np.array([1, 2], np.uint16),
    )
    sparse = SimpleNamespace(
        slots=np.array([0, 1, 5]),
        width=3,
        peers={"same": np.array([False, True, False])},
        truth=np.array([0, 0, 5]),
        actual={"products": np.array([1, 2, 1]), "distinct": np.array([1, 1, 1])},
        delta={"redundant": np.array([0, -1, 0])},
    )
    panel = grade.roster(p, tape, None, sparse, index, counts)
    assert panel.right.tolist() == [1, 2, 4]
    assert panel.groups["strong"].tolist() == [True, False, True]
    assert panel.groups["public"].tolist() == [False, True, True]
    assert panel.groups["same"].tolist() == [True, False, False]
    np.testing.assert_array_equal(panel.signs["k2"], [-1, np.nan, np.nan])
    np.testing.assert_array_equal(panel.signs["excess"], [-1, -1, -1])
    assert panel.paths == 6
    assert panel.drawings == 3
    assert panel.distinct == 4
