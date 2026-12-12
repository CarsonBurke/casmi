import numpy as np
import pytest

from scripts.discovery import trajectory_ladder_grade as grade


def test_late_ties_padding_and_outside_zero():
    valid = np.array([[True, True, False], [True, True, True], [True, False, False]])
    scores = np.array([[[1, 0], [1, 1], [3, 3]], [[1, 0], [0, 1], [1, 1]], [[2, 2], [1, 1], [0, 0]]])
    y = grade.late_credit(scores, np.array([0, 1, 3]), valid)
    np.testing.assert_allclose(y[0, :, 0], [0.75, 0.5])
    np.testing.assert_allclose(y[1, :, 0], [1 / 3, 0.75])
    assert not y[2].any()
    with pytest.raises(ValueError, match="late support"):
        grade.late_credit(scores, np.array([2, 1, 0]), valid)


def test_counterfactual_crossing_signs_are_paired():
    groups = np.array([1, 2, 3, 1, 2, 3])
    score = np.arange(24).reshape(6, 4)
    result = grade.contrasts(groups, score)
    assert result["families"] == 3
    assert result["paired"]["ladder - reversed"]["delta"] == -1.0
    assert result["paired"]["ladder - direct"]["improved"] == 6
    assert result["paired"]["direct - structure"]["simultaneous"] == [1.0, 1.0]


def test_late_relative_ties_agree_with_full_inventory_judge():
    valid = np.array([[True, True, True]])
    scores = np.array([[[100.0], [100.0009], [100.002]]], np.float32)
    rr = grade.late_credit(scores, np.array([0]), valid)[0, 0, 0]
    assert abs(rr - (0.5 + 1 / 3) / 2) < 1e-10
