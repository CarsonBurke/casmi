from itertools import permutations

import numpy as np

from scripts.discovery.rel_completion_fit_contact_grade import auc, paired, parent_credit


def test_expected_first_donor_integrates_duplicate_credit():
    z = np.array([[1, 1, 1, 1, 0, -np.inf], [2, 1, 0, -1, -2, -3]], np.float32)
    hit = np.array([[1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0]], bool)
    out = parent_credit(z, hit)
    exact = [1 / (1 + np.flatnonzero(hit[0, list(p)])[0]) for p in permutations(range(4))]
    np.testing.assert_allclose(out["rr"], [np.mean(exact), 0.5])
    np.testing.assert_allclose(out["first"], [0.5, 0])
    np.testing.assert_allclose(out["four"], 1)
    assert np.isfinite(out["cross"]).all()


def test_source_weights_preserve_joint_family():
    x = np.array([0.0, 1.0, 1.0, 0.0])
    receipt = paired(x, np.array([1, 2, 1, 2]), np.array([True, True, False, False]), 0.5)
    assert receipt["delta"] == 0.5
    assert receipt["se"] == 0
    assert auc([1, 1], [1, 0]) == 0.75
