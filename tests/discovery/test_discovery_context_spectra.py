"""Physical pairing, missing fragments, scan multiplicity and additive cancellation."""

import numpy as np
import pytest

from scripts.discovery import context_spectra as s


def test_reciprocal_ignores_one_sided_and_unsupported_choices():
    sid = np.array([[11, 12, 14], [11, 13, 12], [12, 14, 15], [12, 11, 99]])
    target = np.array([0, 2, 1, 3])
    rows, cols = s.reciprocal(sid, target)
    assert rows.tolist() == [[0, 1]]
    assert cols.tolist() == [[1, 0]]
    with pytest.raises(ValueError, match="invalid keys"):
        s.reciprocal(sid, np.array([0, 0, 1, 3]))


def test_exact_signature_requires_complete_energy_adduct_and_multiplicity():
    owner = np.repeat(np.arange(3), 3)
    args = ("enveda", "timstof", True, "positive", 1)
    meta = [args] * 9
    ce = np.array([15, 15, 25, 25, 15, 15, 15, 25, np.nan])[:, None]
    obs, p = s.groups(owner, 3, meta, ce)
    assert obs.exact[0] == obs.exact[1] and obs.exact[2] < 0
    bundle, library, cross, within = s.paired_scans(p, np.array([[0, 1], [1, 2]]))
    assert bundle.tolist() == [0, 0, 1, 1] and library.tolist() == ["enveda"] * 4
    assert len(cross) == 8 and len(within) == 3
    assert np.all(owner[cross[:, 1]] != owner[cross[:, 2]])
    assert np.all(owner[within[:, 1]] == owner[within[:, 2]])


def test_cross_average_preserves_protocol_and_missing_fragment_support():
    bundle = np.array([0, 0, 1])
    across = np.array([[0, 0, 1], [0, 0, 2], [1, 2, 3], [2, 3, 4]])
    score = np.array([0.0, 0.0, 1.0, np.nan])
    result, raw = s.paired_average(bundle, across, score, 3)
    assert result[0] == 0.5 and np.isnan(result[1:]).all()
    assert np.array_equal(raw[:2], np.array([0, 1]))


def test_tied_assignment_even_when_one_direction_unambiguous():
    effects = np.array([[1, -1], [0, 0], [50, -50]], float)
    result = s.assignment(effects, 0)
    assert result["assigned"] == result["directional"] == 0.5
    assert result["both"] == 0 and result["ties"] == 3
    result = s.assignment(effects + 0.00001, 0.0001)
    assert result["assigned"] == 0.5
    result = s.assignment(effects + 2, 0)
    assert result["assigned"] == 1 and result["both"] == pytest.approx(2 / 3)


def test_prepared_empty_fragment_stays_unavailable():
    off = np.array([0, 2, 4])
    ends = np.array([2, 4])
    stops = np.array([2, 2])
    masses = np.array([1.0, 2.0, 1.0, 2.0])
    intensity = np.full(4, 0.5)
    prepared = (off, ends, stops, masses, intensity, masses, intensity)
    out = s.compare(prepared, np.array([[0, 0, 1], [0, 0, 0]]))
    assert out[0, 0] == pytest.approx(1)
    assert out[1, 1] == pytest.approx(1) and np.isnan(out[0, 1])
    assert np.isnan(out[:, 2]).all()
