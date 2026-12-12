"""Exercise exact composition sharing, repeated groups, singleton counts and padding."""

import numpy as np
import pytest

from scripts.discovery import rival_gradient_train as train


def test_duplicate_chunks_share_physical_addresses():
    group = np.array([0, 1, 0, 2, 0])
    population = np.array([998, 16, 0])
    rows = np.array([[[0, 1, 2], [3, 4, 3]], [[4, 0, 2], [1, 3, 3]]])
    live = np.array([[1, 1, 1], [1, 1, 0]], dtype=bool)
    offset = np.array([[[1, 0, 1], [1, 0, 3]], [[1, 1, 1], [0, 1, 3]]])
    assert train.census(group, population, rows, live, offset) == dict(
        singleton=5,
        complete=4,
        informative=5,
        histogram={"1": [5, 1], "2": [2, 2], "3": [3, 3]},
    )
    offset[0, 0, 2] = 2
    with pytest.raises(ValueError, match="peer address"):
        train.census(group, population, rows, live, offset)
    with pytest.raises(ValueError, match="peer assignment"):
        train.census(group, population, rows, live[:, :2], offset)
