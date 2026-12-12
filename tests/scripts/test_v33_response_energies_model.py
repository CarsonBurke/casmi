"""Controlled dose sweeps exercise both the measured signal and its invariants."""

import numpy as np
import pytest

from scripts.v33 import response_energies_model as m


def example():
    off = np.array([0, 2, 4, 6, 8])
    ce = np.zeros((4, 6))
    ce[:, 0] = [10, 25, 40, 5]
    ce[1, :2] = [20, 30]
    mz = np.tile([50.0, 100.0], 4)
    obs = np.zeros((len(mz), 2, 16), np.float32)
    obs[:, :, :2] = 1
    obs[:, :, 7] = np.array([0.8, 0.2, 0.55, 0.45, 0.2, 0.8, 0.7, 0.3])[:, None]
    obs[:, 0, 4] = obs[:, 0, 7]
    obs[:, 1, 4] = obs[:, 1, 7].reshape(-1, 2)[:, ::-1].ravel()
    obs[:, :, 5] = np.log(obs[:, :, 4])
    g = np.zeros((4, 2, 4), np.float32)
    return obs, g, off, mz, ce, np.array([0, 3, 4])


def test_linked_ions_recover_error_and_swap_graphs_exactly():
    o, g, off, mz, ce, series = example()
    z = m.features(o, g, off, mz, ce, series)
    other = m.features(o[:, ::-1], g[:, ::-1], off, mz, ce, series)
    np.testing.assert_array_equal(z.grouped, -other.grouped)
    np.testing.assert_array_equal(z.scans, -other.scans)
    assert z.grouped[0, z.names.index("link.error")] < 0
    assert z.grouped[0, z.names.index("link.agreement")] > 0
    assert not z.grouped[1, z.dose_width :].any()
    narrow = ce.copy()
    narrow[1, :2] = [25, 0]
    control = m.features(o, g, off, mz, narrow, series)
    assert z.grouped[0, z.names.index("spread.conditional.shared.cos_sqrt")] > 0
    np.testing.assert_array_equal(control.grouped[:, z.dose_width :], z.grouped[:, z.dose_width :])
    assert np.isfinite(z.grouped).all()
    single = m.features(o[:6], g[:3], off[:4], mz[:6], ce[:3], np.array([0, 3]))
    np.testing.assert_array_equal(single.grouped, z.grouped[:1])
    with pytest.raises(ValueError, match="sort"):
        m.features(o, g, off, mz, ce, np.array([0, 4]))


def test_shared_prediction_missing_cannot_imply_perfect_residual():
    o, g, off, mz, ce, series = example()
    o[:, 1, 4:6] = 0
    o[:, 1, 6] = 1
    z = m.features(o, g, off, mz, ce, series)
    assert z.grouped[0, z.names.index("link.error")] == 0
    assert z.grouped[0, z.names.index("link.persistent")] > 0


def test_stable_mz_links_duplicates_endpoints_and_empty_scans():
    mz = np.array([50, 50, 100, 50.002, 50.002, 100.005, 50, 100.0002])
    links = m.links(mz, np.array([0, 3, 6, 8, 8]), np.array([0, 3, 4]), np.array([2, 3, 4, 2.0]))
    assert links.tolist() == [[0, 0, 3], [0, 0, 6], [0, 2, 7], [0, 3, 6]]
    o, g, off, mz, ce, _ = example()
    z = m.features(o, g, off, mz, ce, np.arange(5))
    assert not z.grouped[:, z.dose_width :].any()


def test_conditional_calibration_parity():
    names = ("raw", "observation", "conditional.synthetic")
    x = np.column_stack((np.arange(-5, 5), np.arange(10) ** 2, np.arange(10) % 3)).astype(float)
    y = np.tile([1.0, -1.0], 5)
    w = np.ones(len(x))
    new = m.calibrate(names, x, y, w)
    ref = m.pc.train(names, x, y, w)
    expected = m.pc.predict(ref, names, x)["conditional"]
    np.testing.assert_allclose(m.predict(new, names, x), expected, atol=1e-12)
