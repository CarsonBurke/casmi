import numpy as np
import pytest

from scripts.discovery.selection_competition import increment


def test_nonuniform_rival_components_and_repeated_groups():
    group = np.array([[0, 1, 1, 0, 2, 3], [1, 1, 3, -1, -1, -1], [2, 1, -1, -1, -1, -1]])
    value = np.array([[1, 2, 3, 1, 2, 3], [1, 4, 2, 1, 1, 1], [2, 7, 1, 1, 1, 1]], float)
    overlap = np.array([[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0]], bool)
    truth = np.array([0, 1, 1])
    counts = np.array([[2, 2, 2], [10, 4, 0], [1, 1, 1], [2, 0, 1]])
    s = increment(group, np.log(value), overlap, truth, counts)
    np.testing.assert_allclose(s["loss"], np.log([6, 7 / 5, 9 / 7]))
    np.testing.assert_allclose(s["loss"], s["shared"] + s["same"] + s["rival"])
    np.testing.assert_allclose(s["same"], [np.log(2 / 3), 0, 0])
    np.testing.assert_allclose(s["rival"], np.log([3, 1, 9 / 7]))
    np.testing.assert_allclose(s["previously_absent"], [5 / 8 * np.log(3), 0, np.log(9 / 7)])
    np.testing.assert_allclose(s["unique_catalogue"], [2 / 8 * np.log(3), 0, np.log(9 / 7)])
    np.testing.assert_allclose(s["unique_retained"], s["previously_absent"])
    np.testing.assert_allclose(s["natural"], s["previously_absent"])
    np.testing.assert_allclose(s["publication"], s["previously_absent"])


def test_overlap_required_and_no_rival():
    groups = np.array([[4, 4, -1]])
    scores = np.array([[1000.0, 1002.0, 0.0]])
    counts = np.ones((5, 3))
    s = increment(groups, scores, np.array([[1, 0, 0]], bool), np.array([4]), counts)
    assert not any(x.any() for x in s.values())
    with pytest.raises(ValueError):
        increment(groups, scores, np.array([[0, 0, 0]], bool), np.array([4]), counts)
