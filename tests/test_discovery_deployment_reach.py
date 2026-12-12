import numpy as np
import pytest

from scripts.discovery import deployment_reach as audit


def test_native_ties_unserved_and_missing_answer():
    sid = np.arange(7)
    starts = np.array([3, 0, 0, 0, 3])
    off = np.array([0, 4, 7, 7, 10, 14])
    target = np.array([6, 0, -1, -1, 4])
    x = np.array([1, 5, 4, 5, 0, -2, 2, 9, 8, 3, 1, 0, 0, 1], np.float32)
    rank, ratio = audit.rank_native(x, sid, starts, off, target)
    assert rank.tolist() == [2, 2, 0, 0, 3]
    assert ratio[2] == 1
    for i in [0, 1, 3, 4]:
        z = x[off[i] : off[i + 1]].astype(np.float64)
        assert ratio[i] == pytest.approx(np.exp(z).sum() / np.exp(z.max()))
    target[0] = 0
    with pytest.raises(ValueError, match="representative"):
        audit.rank_native(x, sid, starts, off, target)


def test_exact_budget_includes_positions_of_queries_without_answers():
    width = np.array([0, 1024, 6000, 4, 200, 5000])
    priority = np.array([1, 16, 1, 8, 1, 1])
    paid = audit.allocate(width, priority)
    assert paid[1] > 128
    assert paid.sum() == 4 * 128 + 4
    assert np.array_equal(paid[[0, 3]], [0, 4])
    assert abs(paid[2] - paid[4]) <= 1
    assert np.array_equal(audit.allocate(width, np.ones(6)), np.minimum(width, 128))
    with pytest.raises(ValueError, match="budget"):
        audit.allocate(width, -priority)


def test_standardize_only_common_cells_without_formula_overlap():
    width = np.array([1, 1, 1, 2, 2, 2, 3])
    free = np.array([1, 1, 0, 1, 0, 0, 1], bool)
    outcome = np.array([0, 0, 1, 1, 0, 0, 1])
    result = audit.strata([width], free, {"prune": outcome}, np.arange(len(width)))
    assert result["cells"] == 2
    assert result["n_free"]["owners"] == 3
    assert result["n_free"]["prune"] == pytest.approx(1 / 3)
    assert result["n_bearing"]["prune"] == pytest.approx(2 / 3)
    assert result["n_bearing"]["effective_owners"] == pytest.approx(2)
