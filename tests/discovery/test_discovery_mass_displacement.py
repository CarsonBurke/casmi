"""Occurrence-level accounting before any grade read."""

import numpy as np
import pytest

from scripts.discovery import mass_displacement as audit


def sample(cols=(0, 1, 2, 4)):
    mz = np.array([10.001, 20.001, 20.021, 30.0, 10.009, 40.0, 50.0])
    return audit._trace(
        np.array([0]),
        0,
        np.array([0, 2]),
        np.array([0, 4, 7]),
        mz,
        np.ones(7, np.float32),
        np.full(2, 50.0),
        np.ones(2),
        np.array([0, 4]),
        np.array([500, 1000, 1001, 1500], np.int32),
        np.array([0, len(cols)]),
        np.array(cols, np.int32),
        np.array([10.005, 15.0, 25.0, 35.0, 45.0, 55.0]),
    )


def test_one_cross_scan_split_and_same_scan_merge():
    count, power = sample()
    np.testing.assert_array_equal(count, [[1, 1, 1, 4, 2, 2, 0, 2]])
    expected = np.array([[0.04 / 6, 1 / 8, 1 / 6, 3 / 8 + 1 / 6, 1 / 8 + 1 / 6, 1 / 4, 0.0, 1 / 4]])
    np.testing.assert_allclose(power, expected)
    fractions = audit.validate(count, power)
    np.testing.assert_allclose(fractions, expected / 0.84)
    _, _, lost, gained = audit.exposures(fractions)
    assert lost[0] == pytest.approx((1 / 8) / (4 / 8 + 1 / 6))
    assert gained[0] == pytest.approx((1 / 6) / (3 / 8 + 2 / 6))


def test_absent_bucket_and_unretained_split():
    with pytest.raises(ValueError, match="missing adaptive"):
        sample((0, 1, 2, 4, 6))
    count, power = sample((0, 2, 4))
    np.testing.assert_array_equal(count, [[1, 2, 1, 3, 0, 2, 0, 2]])
    audit.validate(count, power)
    count[0, 6] = 1
    with pytest.raises(ValueError, match="wrong displacement"):
        audit.validate(count, power)


def test_membership_resets_between_owners_with_repeated_mass_and_nontrivial_take():
    mz = np.array([10.001, 10.009, 20.001, 10.001, 10.009])
    count, power = audit._trace(
        np.array([0, 2]),
        1,
        np.arange(4),
        np.array([0, 2, 3, 5]),
        mz,
        np.ones(5, np.float32),
        np.full(3, 100.0),
        np.ones(3),
        np.array([0, 1, 2, 3]),
        np.array([1000, 500, 500], np.int32),
        np.array([0, 1, 3, 4]),
        np.array([2, 0, 1, 0], np.int32),
        np.array([10.005, 15.0, 25.0]),
    )
    np.testing.assert_array_equal(count, [[0, 0, 0, 2, 2, 0, 2, 0], [0, 1, 0, 1, 0, 0, 0, 0]])
    np.testing.assert_allclose(audit.validate(count, power), count / 2)


def test_owner_weighting_uses_paired_arms_after_grade(monkeypatch):
    rr = np.array([[1.0, 0.5, 0.5, 0.5], [0.75, 0.5, 0.25, 1.0]])
    monkeypatch.setattr(audit.mass_allocation_grade, "grade", lambda pin, owners: (rr, np.array([17, 16])))
    family, delta = audit.paired_grade("signed", np.arange(2))
    np.testing.assert_array_equal(family, [17, 16])
    np.testing.assert_allclose(delta, [-0.25, 0.25])
    monkeypatch.setattr(audit.mass_grade, "ARMS", ("structure", "joint", "mass", "anchor"))
    with pytest.raises(ValueError, match="contrast"):
        audit.paired_grade("signed", np.arange(2))


def test_quantile_cutoffs_use_strictly_above_threshold():
    w = np.zeros((8, len(audit.STATES)))
    w[:, 3] = 0.5
    w[:, 1] = np.arange(8) / 32.0
    w[:, 4] = [0] * 7 + [0.125]
    w[:, 5] = [0.2, 0.1] + [0] * 6
    flag, thresholds, _, _ = audit.exposures(w)
    np.testing.assert_array_equal(flag.sum(axis=0), [2, 1, 2])
    assert thresholds[1] == 0
