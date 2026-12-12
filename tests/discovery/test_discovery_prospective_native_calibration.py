import numpy as np

from scripts.discovery import prospective_native_calibration as c


def test_energy_slope_and_variance_ignore_padding_under_extreme_shift():
    valid = np.array([[True, True, False], [True, False, False]])
    x = np.array([[3.0, 1, 2], [10, 0, 0]])
    z = np.array([[0.0, -1, 20000], [0.0, 10000, 20000]])
    y = np.array([1, 0])
    u, grad, variance, _ = c.moments(z, x, valid, y)
    step = 1e-5
    a = c.moments(z, x, valid, y, step)
    b = c.moments(z, x, valid, y, -step)
    np.testing.assert_allclose((a[0] - b[0]) / (2 * step), grad, atol=1e-8)
    np.testing.assert_allclose((b[1] - a[1]) / (2 * step), variance, atol=1e-8)
    assert u[1] == grad[1] == variance[1] == 0


def test_native_odds_control_matches_closed_form_and_retained_pair_only():
    z = np.array([[2.0, 1.0]] * 4 + [[4.0, 0.0], [0.0, 0.0]])
    truth = np.array([0, 0, 0, 1, 0, 2])
    width = np.array([2] * 4 + [1, 4])
    report = c.standalone(z, truth, width, np.arange(6))
    np.testing.assert_allclose(report["beta"], np.log(3))
    assert report["n"] == 6 and report["kept"] == 5 and report["pair_confidence_gap"]["n"] == 4
    assert report["first_all"] == 4 / 6
    assert c.standardize(report, report)["pairs"]["moments"]["pair_first"] == [0.75, 0.75]
