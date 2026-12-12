"""A repeated score may change a rival pair without changing paid rank."""

import numpy as np
import pytest

from scripts.discovery.yield_reissue import positions


def test_displaced_boundary_leader_and_unpaid():
    a = np.tile(np.arange(30, 0, -1, dtype=float), (3, 1))
    b = a.copy()
    b[0, 24:26] = [5, 6]
    b[1, :2] = [29, 30]
    b[2, 26:28] = [3, 4]
    result = positions(a, b, np.array([0, 30, 26]))
    assert result["ordered_changes"] == 3
    assert result["changed_positions"] == 6
    assert result["top25_orders"] == 2
    assert result["top25_positions"] == 3
    assert result["top25_sets"] == result["first_changes"] == 1
    assert result["changed_truth_rank"] == 1
    assert result["changed_truth_pairs"] == 1


def test_lexical_tie_changes_pair_but_preserves_order():
    a = np.array([[5.0, 5.0, -np.inf]])
    b = np.array([[5.0, 6.0, -np.inf]])
    lex = np.array([["B", "A", "A"]])
    result = positions(a, b, np.array([0]), lex)
    assert result["changed_truth_rank"] == 0
    assert result["changed_truth_pairs"] == 1
    assert positions(a, b, np.array([0]))["changed_truth_rank"] == 1
    with pytest.raises(ValueError, match="padding"):
        positions(a, b, np.array([2]))
