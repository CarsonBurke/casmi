from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import crossfit_mass_reciprocal as trial


def test_formula_cartesian_crossing_and_owner_weights():
    group = np.array([2, 1, 3, 2, 1, 2, 0, 2])
    exposed = np.array([1, 1, 1, 0, 0, 1, 0, 0], bool)
    i, j = trial.pairs(group, exposed, ~exposed)
    np.testing.assert_array_equal(i, [0, 0, 1, 5, 5])
    np.testing.assert_array_equal(j, [3, 7, 4, 3, 7])
    owners, avg = trial.collapse(i, j[:, None, None])
    np.testing.assert_array_equal(owners, [0, 1, 5])
    np.testing.assert_array_equal(avg.ravel(), [5, 4, 5])
    with pytest.raises(ValueError, match="overlapping"):
        trial.pairs(group, exposed, exposed)


def test_endpoint_orientation_offset_discrimination_and_ties():
    values = trial.measures(np.array([2.0, 0.0, -3.0, 1.0]), np.array([-2.0, 0.0, -4.0, 2.0]))
    np.testing.assert_array_equal(values[:, 2], [0, 0, -3.5, 1.5])
    np.testing.assert_array_equal(values[:, 3], [2, 0, 0.5, -0.5])
    np.testing.assert_array_equal(values[:, 4:6], [[1, 0], [0.5, 0.5], [0, 0], [1, 1]])
    np.testing.assert_array_equal(values[:, 6:8], [[1, 1], [0.5, 0], [1, 0], [0, 0]])


def test_measured_annotation_free_third_context_and_family_bridge():
    # Five formulas sharing the same two answer positions. A missing third
    # answer leaves a valid context. One family connects adjacent formulas.
    group = np.repeat(np.arange(5), 3)
    family = np.arange(15)
    family[2] = family[4]
    c = SimpleNamespace(
        bank=SimpleNamespace(group=group),
        answers=np.array([v for g in range(5) for v in (2 * g, 2 * g + 1, -1)]),
        family=family,
        layout=SimpleNamespace(
            starts=2 * group,
            scores=np.arange(0, 32, 2),
            query_off=np.arange(0, 16, 3),
            order=np.arange(15),
        ),
    )
    reference = np.array([[4.0, 1.0], [1.0, 4.0], [1.0, 1.0]])
    constant = reference + np.array([-2.0, 0.0])
    discrimination = reference + np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    scores = np.tile(np.stack([reference, constant, discrimination, reference]).reshape(4, -1), (1, 5))
    i = np.arange(0, 15, 3)
    out = trial.score(c, scores, {"all": (i, i + 1)})["all"]
    assert out["components"] == 4 and out["largest"] == 0.4
    assert out["delta"][0][2:4] == [-2, 0]
    assert out["delta"][1][2:4] == [0, -1]
    assert out["third"]["delta"][0][-2:] == [-2, 0]
    assert out["third"]["delta"][1][-2:] == [0, 0]
    assert out["bands"][0][2] == [-2, -2]
