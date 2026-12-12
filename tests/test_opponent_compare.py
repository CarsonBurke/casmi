import numpy as np

from scripts.discovery import opponent_compare as c


def test_partial_ties_and_pair_orientation():
    pos = np.array([[0, 1, -1], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    target = np.array([1, 0, -1, 2])
    before = np.array([0.6, 1.0, 0.05, 1 / 3])
    z = np.array([[1.0, 1.0, 9.0], [2.0, 1.0, 0.0], [1.0, 0.0, 0.0], [3.0, 2.0, 1.0]])
    update = np.array([[0, 0, 100], [0, 8, 0], [0, 0, 100], [0, 0, 6]])
    np.testing.assert_array_equal(c.outcomes(pos, target, before, z, update), [0.6, 0.5, 0.05, 0.5])
    result = c.margins(target, z, np.ones(4, bool), dict(a=np.stack([update] * 7)))
    assert result["n"] == 2 and result["first"] == 1 and result["a_blind"]["win"] == 0.25
    assert result["base"] < result["a_joint"]["loss"]
