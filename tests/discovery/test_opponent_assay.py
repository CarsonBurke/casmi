import numpy as np

from scripts.discovery import opponent_assay as a


def test_candidate_pairing_excludes_truth_and_padding():
    q = np.array([[3, 2, 5, 6], [3, 1, 6, 7], [1, 255, 255, 255]], np.uint8)
    same = np.ones((3, 8), bool)
    same[2, 2:] = False
    y = np.array([2, 0, 0])
    first, second = a.opponents(q, same, y)
    assert np.flatnonzero(first[0]).tolist() == [3, 5, 6]
    assert np.flatnonzero(second[0]).tolist() == [1, 4, 7]
    assert np.flatnonzero(first[1]).tolist() == [1, 3, 6]
    assert np.flatnonzero(second[1]).tolist() == [2, 4, 5]
    assert not first[2].any() and not second[2].any()
    z = np.zeros((2, 3, 3, 8))
    z[0, 2, 0, 2] = 5
    result = a.analyze(z, y, np.arange(3), q, same, np.where(same, 0, -1))
    correct = result["wrong"]["nominee"]["metrics"]["first"]
    assert correct["full"]["mean"] == [1, 0.5]
    assert correct["weak"] == [0.5, None]
    assert result["correct"]["nominee"]["n"] == 1
