from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_search_regime_rank as rank


def test_ragged_scores_and_sparse_witnesses():
    routes = SimpleNamespace(owner=np.array([0, 0, 0, 1]), group=np.array([11, 19, 7, 4]))
    layout = SimpleNamespace(routes=np.array([0, 2, 3]), slot=np.array([0, 2, 5, 6]))
    menu = SimpleNamespace(
        positions=np.array([[2, 0, 4], [5, -1, -1]]),
        groups=np.array([[7, 11, 7], [4, -1, -1]]),
        sid=np.array([[101, 103, 105], [100, -1, -1]]),
    )
    prices = np.array([[0.1, 0.2, 0.3], [0.4, 0, 0]])
    inc = {arm: np.array([2, 999, 1, -1]) * i for i, arm in enumerate(rank.ARMS[1:], 1)}
    out = rank.rescore(layout, routes, menu, prices, inc)
    for i, arm in enumerate(rank.ARMS):
        np.testing.assert_allclose(out[i], prices + i * np.array([[1, 2, 1], [-1, 0, 0]]), err_msg=arm)
    menu.groups[1, 0] = 7
    with pytest.raises(ValueError, match="different formula"):
        rank.rescore(layout, routes, menu, prices, inc)


def test_motion_separates_structure_and_formula():
    x = np.zeros((len(rank.ARMS), 3), np.int64)
    x[1, 1] = 1
    result = rank.motion(x, np.zeros_like(x))
    assert result[rank.ARMS[1]] == dict(structure=1, formula=0)
