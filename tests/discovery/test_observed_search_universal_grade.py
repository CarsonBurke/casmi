import numpy as np
import pytest

from scripts.discovery import observed_search_universal_grade as module


def test_zero_targets_and_zero_positions():
    truth = np.zeros((3, 16), np.int32)
    truth[:, 0] = [0, 1, 2]
    rows = np.array([1, 2, 2])
    order = np.array([[[-1, -1]], [[0, -1]], [[1, 2]]])
    atoms = truth[[1, 1, 2]]
    x = dict(owner=rows, order=order, atoms=atoms)
    rank, selected = module.order_ranks(x, truth)
    assert rank[:, 0].tolist() == [0, 1, 2]
    assert selected.tolist() == [False, True, True]
    x["order"][0, 0, 1] = 1
    with pytest.raises(ValueError, match="crosses"):
        module.order_ranks(x, truth)
    x["atoms"][1, 0] = 2
    with pytest.raises(ValueError, match="duplicate"):
        module.order_ranks(x, truth)
