from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_search_calibration_rank as model


def test_branch_alignment_keeps_empty_owners_and_repeated_structures():
    layout = SimpleNamespace(slot=np.array([0, 3, 4, 9]), routes=np.array([1, 2, 3]))
    routes = SimpleNamespace(owner=np.array([0, 0, 0, 2]), group=np.array([5, 6, 7, 6]))
    valid = np.array([[1, 2, 3], [-1, -1, -1], [8, 6, 5]])
    menu = SimpleNamespace(sid=valid, positions=valid, groups=np.array([[6, 6, 7], [-1, -1, -1], [6, 6, 6]]))
    increments = {name: np.array([2.0, 3.0, 5.0, 7.0]) for name in model.ARMS[1:]}
    prior = (valid >= 0).astype(float)
    out = model.adjust(layout, routes, menu, prior, increments)
    assert np.array_equal(out[0], prior)
    np.testing.assert_array_equal(out[1], [[4.0, 4.0, 6.0], [0.0, 0.0, 0.0], [8.0, 8.0, 8.0]])
    menu.positions[0, 0] = 5
    with pytest.raises(ValueError, match="different formula"):
        model.adjust(layout, routes, menu, prior, increments)


def test_owner_formula_movements():
    sid = np.array([[0, -1, 2], [3, -1, 2]])
    groups = np.array([[4, -1, 6], [4, -1, 6]])
    n = len(model.ARMS)
    result = model.movement(sid[np.arange(n) % 2], groups[np.arange(n) % 2])
    assert result["products"]["changed"] == 0 and result["closure"]["changed_formula"] == 0
