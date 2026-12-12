import numpy as np

from scripts.discovery import valence_junction_fit as fit


def test_partner():
    folds = np.array([1, 2, 3, 4])
    assert [folds[fit.partner(folds, j)].item() for j in folds] == [2, 1, 4, 3]


def test_missing_and_aliases():
    ids = np.array([[1, 2, 1, 1], [2, 3, 4, 5], [3, 4, 3, 5]])
    indexed = np.array([False, False, True])
    values, used = fit.labels(ids, indexed, np.ones((3, 2), bool), 2)
    np.testing.assert_array_equal(values, [[0.5, 0.5], [0, 0], [0, 0]])
    assert used.tolist() == [True, False, True]


def test_masks():
    v = fit.masks()
    assert v.all(0).sum() == len(fit.evidence.NATIVE) + 1
    np.testing.assert_array_equal(v[1] & v[2], v[0])
    np.testing.assert_array_equal(v[1] | v[2], v[3])
