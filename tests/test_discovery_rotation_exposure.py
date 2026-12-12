from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rotation_exposure as measure


def test_zero_and_wrong_addresses_are_rejected_without_dense_axis():
    rows = np.array([0, 5, 10000001])
    targets = np.array([-1, 0, 3, 5, 10000000, 10000001, 10000002])
    np.testing.assert_array_equal(measure.lookup(rows, targets), [-1, 0, -1, 1, -1, 2, -1])
    np.testing.assert_array_equal(measure.lookup(rows[:0], targets), np.full(len(targets), -1))


def test_address_does_not_follow_query_order_or_compact_formula_position():
    bank = SimpleNamespace(
        rep_start=np.array([5000, 0, 73]),
        native=np.array([900, 0, 22]),
        population=np.array([897, 0, 21]),
        group=np.array([0, 0, 0, 1, 2]),
        address=np.array([5005, 73]),
        formula=np.array([[3], [1], [2]]),
    )
    receptor = SimpleNamespace(
        rep_start=np.array([73, 105, 5000]),
        off=np.array([0, 22, 28, 928]),
        formula=np.array([[2], [4], [3]]),
        group=np.array([0, 1, 0, 2, 2, 2]),
    )
    answers = np.array([0, 24, -1, 33, 34, 35])
    maps = np.tile(np.array([[0, 1, 3]]), (24, 1))
    maps[1:, 0] = 2
    pop, owners, fixed, times = measure.exposure(bank, np.array([5006]), maps, receptor, answers)
    np.testing.assert_array_equal(pop, [21, 0, 0, 897, 897, 897])
    np.testing.assert_array_equal(owners, [1, 0, 0, 3, 3, 3])
    np.testing.assert_array_equal(fixed, [True, False, False, True, False, False])
    np.testing.assert_array_equal(times, [24, 0, 0, 1, 23, 0])
    receptor.formula[0, 0] = 13
    with pytest.raises(ValueError, match="misaligned"):
        measure.exposure(bank, np.array([5006]), maps, receptor, answers)


def test_overlap_weights_exclude_certain_draws_and_bootstrap_exact_constant():
    n = np.array([0, 0, 15, 100, 100, 1504, 1504, 1504])
    old = np.array([0, 0, 1, 1, 0, 1, 0, 0], bool)
    cover = np.array([0, 1, 1, 1, 1, 1, 1, 1], bool)
    times = np.array([0, 0, 24, 8, 8, 1, 1, 0])
    columns, contrasts = measure.cohorts(n, old, times, cover)
    np.testing.assert_allclose(columns["new_in"], [0, 0, 0, 0, 0, 0, 0.5, 0])
    np.testing.assert_allclose(columns["new_out"], [0, 0, 0, 0, 0, 0, 0, 0.5])
    assert not columns["fixed_in"][2]
    values = np.zeros((len(n), 4))
    values[:, 2:] = 0.25
    result = measure.estimates(values, np.zeros(len(n), int), columns, contrasts, draws=101)
    np.testing.assert_allclose(result["new_balanced"], 0)
    np.testing.assert_allclose(result["fixed_balanced"], 0)
    np.testing.assert_allclose(result["all"], 0.25)
