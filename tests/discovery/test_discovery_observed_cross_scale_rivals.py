from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_cross_scale_rivals as check


def test_selection_swap_and_owner_weights():
    groups = np.array([[0, 1, 0, 2, 2, 3], [13, 11, 13, -1, -1, -1], [-1] * 6])
    sid = np.where(groups < 0, -1, np.arange(6))
    base = np.array([[1, 4, 1, 0, 0, 0], [1, 0, 2, 0, 0, 0], [0] * 6], float)
    old = base + np.array([[0, 0, 2, 18, 1, 0], [2, -1, 0, 0, 0, 0], [0] * 6])
    new = base + np.array([[3, -1, -5, 1, 0, 7.5], [0, 0, -3, 0, 0, 0], [0] * 6])
    m = SimpleNamespace(groups=groups, sid=sid, scores=base)
    targets = np.array([0, 2, 6])
    before = check.pairings(m, old, new, targets)
    after = check.pairings(m, new, old, targets)
    for key in before:
        q, values = before[key]
        assert np.array_equal(q.owner, [0, 1])
        for (signal, policy), z in values.items():
            swapped = {"original": "reverse", "reverse": "original"}.get(policy, policy)
            other = after[key][1][signal, swapped]
            np.testing.assert_allclose(z, other[:, [1, 0, 3, 2]])
    q, z = before["formula"]
    np.testing.assert_array_equal(q.index.length, [3, 1])
    assert z["physical", "all"][0, 0] == pytest.approx(2 / 3)
    assert z["physical", "all"][1, 0] == 1.0
    assert z["physical", "prior"][0, 0] == 1.0
    assert z["physical", "original"][0, 0] == 0.0


def test_tie_guard_and_wrong_role():
    np.testing.assert_array_equal(check.preference(np.array([-1, -1e-6, 0, 1e-5, 2])), [0, 0.5, 0.5, 0.5, 1])
    with pytest.raises(ValueError, match="unsupported"):
        check.assess("test")
