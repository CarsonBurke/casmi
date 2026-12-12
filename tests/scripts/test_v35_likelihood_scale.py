"""Synthetic log-mixture accounting. No external scoring files or spectra."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.v35 import likelihood_scale as audit
from scripts.v35 import likelihood_scale_read as source


def terms(p, level, density=1.0):
    p = np.array([p], float)
    g = np.zeros((1, 2, 4))
    a = np.zeros((1, 2, 16))
    noise = 0.16
    signal = p * density
    a[:, :, 0] = p > 0
    a[:, :, 1] = signal / (noise + signal)
    a[:, :, 3] = np.log(noise + signal)
    a[:, :, 4] = p
    a[:, :, 7] = 0.4
    g[:, :, 1] = 0.4 * a[:, :, 3]
    g[:, :, 2] = 1.0 - np.asarray(level)
    g[:, :, 3] = np.log((1.0 - g[:, :, 2] + audit.FLOOR) / (1 + audit.FLOOR))
    g[:, :, 0] = g[:, :, 1] + 0.2 * g[:, :, 3]
    a[:, :, 14:] = g[:, :, 1::-1]
    return a, g, np.array([0])


@pytest.mark.parametrize(
    ("p", "level", "density", "key"),
    [
        ([0.3, 0.2], [0.6, 0.6], np.ones(2), "conditional_intensity"),
        ([0.3, 0.2], [0.6, 0.4], np.ones(2), "matched_level"),
        ([0.3, 0.3], [0.6, 0.6], np.array([2.0, 1.0]), "gaussian"),
        ([0.3, 0.0], [0.6, 0.0], np.ones(2), "one_sided"),
    ],
)
def test_only_the_varied_term_moves_the_observed_margin(p, level, density, key):
    a, g, row = terms(p, level, density)
    out = audit.components(a, g, row)
    assert out[key][0] == pytest.approx(g[0, 0, 1] - g[0, 1, 1])
    assert out[key][0] > 0
    changed = audit.components(a[:, ::-1], g[:, ::-1], row)
    for label in audit.RAW_TERMS:
        assert out[label][0] == pytest.approx(-changed[label][0])
        if label not in (key, "absence"):
            assert abs(out[label][0]) < 1e-12


def test_derivatives_are_the_log_signal_and_matched_mass_elasticities():
    x = np.array([0.3, 0.2])
    m = np.array([0.4, 0.7])
    a, g, row = terms(x, m)
    result = audit.components(a, g, row)
    eps = 1e-5
    gaussians = np.exp(np.array([eps, -eps]))
    for weights, density, field in (
        ([1.0, 1.0], gaussians, "selected_gradient"),
        (gaussians, 1.0, "absence_gradient"),
    ):
        out = []
        for step in (1, -1):
            _, altered, _ = terms(x, m * np.asarray(weights) ** step, np.asarray(density) ** step)
            out.append(altered[0, 0, 0] - altered[0, 1, 0])
        assert (out[0] - out[1]) / (4 * eps) == pytest.approx(result[field][0], abs=1e-10)


def test_empty_projected_scan_keeps_full_measured_mixture():
    _, g, _ = terms([0.2, 0.3], [0.5, 0.5])
    out = audit.components(np.empty((0, 2, 16)), g, np.empty(0, int))
    assert out["outside"][0] == pytest.approx(out["raw"][0])
    assert out["selected_gradient"][0] == 0
    assert out["raw"][0] < 0


def test_axis_and_unit_drift_rejected():
    a, g, row = terms([0.3, 0.2], [0.4, 0.5])
    assert audit.validate_global(g[0])["max_fwd"] < 1e-12
    g[:, :, 0] /= 10
    with pytest.raises(ValueError, match="scale"):
        audit.validate_global(g[0])
    with pytest.raises(ValueError, match="peaks and scans"):
        audit.components(a, g, row)


def test_order_statistics_and_cross_acquisition_guard():
    data = {"start": np.array([0, 2, 6, 11]), "ion_off": np.zeros(12, int)}
    ix, pairs = audit.opponents(data["start"], np.array([10, 8, 2, 3, 1, 4, 4, 2, 1, 6, 5]))
    np.testing.assert_array_equal(ix, [1, 2])
    np.testing.assert_array_equal(pairs["top"], [[5, 3], [9, 10]])
    np.testing.assert_array_equal(pairs["next"], [[3, 2], [10, 6]])
    np.testing.assert_array_equal(pairs["middle"], [[5, 2], [9, 6]])
    with pytest.raises(ValueError, match="cross-acquisition"):
        audit.margins(data, np.array([[2, 6]]))


def test_linear_contribution_accounts_for_centering_and_clipping():
    x = np.zeros((2, 108))
    x[0, [0, 4, 17, 27, 104]] = [1.0, 2.0, 12.0, 3.0, 1.0]
    x[1] = -x[0]
    scores = np.array([12.0, 3.0])
    values = audit.learned(x, scores, dict(scale=np.ones(108), beta=np.ones(108)))
    assert values["relative_correction"][0] == 8
    assert values["detection_correction"][0] == 2
    assert values["global_correction"][0] == 1
    assert values["rivalry_correction"][0] == 3
    np.testing.assert_array_equal(values["complete"], [27.0, -12.0])


def test_ppm_uses_the_observed_adduct_and_returns_nan_for_missing_formula():
    names = ["[M+H]+", "[M-H]-"]
    mass = source.formulas(["C6H12O6", "C6H12O6", ""])
    reference = np.array([source.parse_adduct(k).ion_mz(mass[0]) for k in names])
    cond = dict(
        adduct_id=np.array([0, 1]), charge=np.array([1, -1]), precursor_mz=reference * [1.000002, 0.999997]
    )
    error = source.ppm(mass, np.array([0, 1, 0]), cond, names)
    np.testing.assert_allclose(error, [2.0, -3.0, np.nan], atol=1e-8)
    cond["charge"][0] = -1
    with pytest.raises(ValueError, match="recorded charge"):
        source.ppm(mass, np.array([0, 1, 0]), cond, names)
