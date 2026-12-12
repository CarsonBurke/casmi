"""CPU fixtures for mixed-list reporting and repeated-family uncertainty."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import atom_transport_assay as assay


def test_missing_padding_ties_and_rejection():
    scores = np.array([[[0, 0, 20], [20, 0, 0], [0, 0, 0]]], dtype=float)
    valid = np.array([[True, True, False], [False, True, True], [False, False, True]])
    target = np.array([1, 3, 2])
    logits = np.log(valid.sum(1))
    result = assay.measurements(scores, valid, target, logits)
    np.testing.assert_allclose(result["rr"], [[0.75, 0, 1]])
    np.testing.assert_allclose(result["first"], [[0.5, 0, 1]])
    np.testing.assert_allclose(result["reject"], 0.5)
    np.testing.assert_allclose(result["nll"], np.log([[4, 2, 2]]))
    np.testing.assert_allclose(result["binary"], np.log(2))
    np.testing.assert_allclose(result["brier"], 0.25)
    report = assay.summarize(result, ("joint",), np.arange(3), target < 3, np.ones(3, bool))
    assert report["reliability"][5] == [3, 0.5, 1 / 3]
    assert report["heads"]["joint"]["conditional"][0] == pytest.approx(np.log(2) / 2)
    assert report["heads"]["joint"]["retained_rr"][0] == 0.875
    with pytest.raises(ValueError, match="invalid slate"):
        assay.measurements(scores, valid, np.array([1, 0, 2]), logits)
    with pytest.raises(ValueError, match="unpaid"):
        assay.measurements(scores, valid, target)


def test_paired_family_and_cutoff():
    scores = np.zeros((2, 4, 26))
    scores[0, :, 1:] = 1
    scores[1, :2, 0] = 1
    scores[1, 2:, 1:] = 2
    values = assay.measurements(scores, np.ones((4, 26), bool), np.zeros(4, int))
    keep = np.ones(4, bool)
    paired = assay.summarize(values, assay.DB, np.array([5, 5, 9, 9]), keep, keep)
    assert paired["heads"]["council"]["rr"][0] == 0
    assert paired["heads"]["council"]["joint_minus_rr"] == pytest.approx([0.5, 0.5])
    assert assay.estimates(np.array([1, 1]), np.array([6, 6])) == [1, None]


def test_withdrawals_and_selected_roles():
    bank = SimpleNamespace(original=np.array([0, 1, 128, 14]), indexed=np.array([True, True, False, True]))
    role = np.array([0, 0, 0, 0, 1, 2, 3, 4])
    owner = np.array([0, 1, 2, 3, 0, 1, 1, 3])
    groups = assay.groups(role, owner, bank)
    for name, expected in dict(
        matched=[0, 1, 3],
        missing=[2],
        natural=[2],
        recovered=[4],
        withdrawals=[4, 5, 7],
        control=[6],
        sampled_unpaid=[5],
        unpaid=[5, 7],
        scheduled=list(range(7)),
    ).items():
        np.testing.assert_array_equal(np.flatnonzero(groups[name]), expected)
