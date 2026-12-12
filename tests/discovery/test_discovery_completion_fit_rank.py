import numpy as np
import pytest

from scripts.discovery.rel_completion_fit_rank import rank_measured, rank_supplied


def test_exact_price_tie_alias_and_hidden_rank():
    group = np.array([0, 0])
    start = np.array([5])
    offset = np.array([0, 5, 10])
    values = np.array([3, 8, 1, 2, 1, 3, 8, 1, 2, 1], np.float32)
    pairs = np.array([[0, 9, 0], [0, 8, 0], [1, 9, 0]], np.int32)
    truth = np.array([7, -1])
    duplicate = np.array([6], np.int64)
    assert rank_supplied(group, start, offset, values, pairs, truth, duplicate).tolist() == [3, 2, 4]
    with pytest.raises(ValueError):
        rank_supplied(group, start, offset, values, np.array([[0, 7, 0]], np.int32), truth, duplicate)


def test_measured_menu_refill_only_after_deletion():
    prefix = np.array([[2, 3], [2, 3]], np.int32)
    tail = np.array([[4], [4]], np.int32)
    pairs = np.array([[0, 3, 0], [0, 4, 0], [1, 4, 0]], np.int32)
    hidden = np.array([2, -1])
    assert rank_measured(prefix, tail, pairs, hidden).tolist() == [1, 2, 0]
