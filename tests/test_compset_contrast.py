import numpy as np
import pytest

from scripts.compset_align.contrast import ppm_evidence, score_scan


def test_tight_mass_window_is_combined_ppm_and_dalton():
    # At m/z 100, 1 mDa is 10 ppm. At m/z 400, 5 ppm is 2 mDa.
    errors = np.array([[10.0, -5.0], [10.1, 5.1], [np.nan, np.inf]])
    evidence = ppm_evidence(errors, np.array([100.0, 400.0]))
    scores = score_scan(evidence, np.array([1.0, 4.0]))
    np.testing.assert_array_equal(scores["binary_tight"], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(evidence[2], [0.0, 0.0])


def test_competition_uses_disagreement_instead_of_common_peaks():
    scores = score_scan(
        np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([64.0, 16.0, 4.0]),
    )
    log_five = np.log(5.0)
    np.testing.assert_allclose(scores["pointwise"], log_five * np.array([10.0, 8.0, 8.0]) / 14.0)
    relative = np.array([2.0, -1.0, -1.0]) * log_five / 21.0
    np.testing.assert_allclose(scores["set_spread"], relative * (2.0 * np.sqrt(2 / 9)))
    np.testing.assert_allclose(scores["set_odds"], relative * (2 / 3))
    for name in ("set_spread", "set_odds"):
        np.testing.assert_array_equal(score_scan(np.ones((3, 2)), np.ones(2))[name], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(score_scan(np.ones((1, 2)), np.ones(2))[name], [0.0])


def test_aliases_compete_once_and_unsupported_rows_are_neutral():
    unique = np.array([[0.8, 0.9], [0.2, 0.1], [0.3, 0.4]])
    repeated = np.array([[0.7, 0.9], [0.2, 0.1], [0.8, 0.0], [0.3, 0.4], [np.nan, np.nan]])
    keys = np.array(["A", "B", "A", "C", "D"])
    use = np.array([True, True, True, True, False])
    weight = np.array([1.0, 4.0])
    expected = score_scan(unique, weight)
    observed = score_scan(repeated, weight, keys, supported=use)
    order = np.array([4, 2, 1, 0, 3])
    shuffled = score_scan(repeated[order], weight, keys[order], supported=use[order])
    for name in expected:
        np.testing.assert_allclose(observed[name][:4], expected[name][[0, 1, 0, 2]])
        assert np.isnan(observed[name][4])
        np.testing.assert_allclose(shuffled[name], observed[name][order], equal_nan=True)


def test_empty_scan_and_invalid_observations():
    scores = score_scan(np.empty((2, 0)), np.empty(0))
    for row in scores.values():
        np.testing.assert_array_equal(row, [0.0, 0.0])
    with pytest.raises(ValueError, match="intensity"):
        score_scan(np.zeros((2, 1)), np.array([np.nan]))
    with pytest.raises(ValueError, match="supported peak evidence"):
        score_scan(np.array([[np.nan]]), np.ones(1))
