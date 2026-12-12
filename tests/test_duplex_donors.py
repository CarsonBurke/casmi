"""Duplex compares the actual first private graphs irrespective of local storage order."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery.duplex_donors_acquire import changes


def test_first_movement_uses_graph_bytes_and_empty_positions():
    prior = dict(
        index=np.array([[1], [2], [1], [0], [0]]),
        raw=np.array([2, 5, 2, 5, 3], np.int32),
        off=np.array([0, 2, 5]),
    )
    menu = SimpleNamespace(
        index=np.array([[2], [1], [0], [0], [1]]),
        raw=np.array([2, 5, 3, 2, 5], np.int32),
        off=np.array([0, 3, 5]),
    )
    assert changes(prior, menu) == 2
    menu.raw[-1] += 1
    assert changes(prior, menu) == 3
    menu.index = menu.index[:3]
    with pytest.raises(ValueError, match="different private width"):
        changes(prior, menu)
