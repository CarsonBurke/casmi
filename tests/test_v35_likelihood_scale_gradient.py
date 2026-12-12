"""Conservation and sensitivity tests with a fully specified artificial mixture."""

import numpy as np
import pytest

from scripts.v35 import likelihood_scale_gradient as probe


def fixture():
    model = dict(scale=np.ones(108), beta=np.linspace(-1, 1, 108))
    p = np.array([[0.3, 0.1, 0.12], [0.15, 0.22, 0.08], [0.24, 0.12, 0.09], [0.12, 0.08, 0.18]])
    weight = np.array([0.4, 0.2, 0.1])
    noise = 0.008
    obs = np.zeros((4, 3, 16))
    obs[:, :, 0] = 1
    obs[:, :, 1] = p / (p + noise)
    obs[:, :, 2] = np.log(p / noise)
    obs[:, :, 3] = np.log(p + noise)
    obs[:, :, 4] = p
    obs[:, :, 5] = np.log(p)
    obs[:, :, 7] = weight
    obs[:, :, 8] = np.log1p(p / noise) / np.log(302)
    obs[:, :, 9] = np.log(weight / p)
    g = np.zeros((4, 4))
    g[:, 1] = obs[:, :, 3] @ weight
    g[:, 0] = g[:, 1] - 0.12
    obs[:, :, 14:] = g[:, None, 1::-1]
    return (
        model,
        np.array([0, 4]),
        np.arange(5) * 3,
        obs.reshape(12, 16),
        g,
        np.array([[0, 1]]),
        np.array([300.0]),
    )


def test_mass_is_conserved_and_signal_tracks_redistribution():
    _, start, off, obs, _, pairs, pmz = fixture()
    _, change = probe.direction(start, off, obs, pairs, pmz)
    ix, values, dll = change(0.001)
    p = values[4]
    assert not np.allclose(p, obs[ix, 4])
    np.testing.assert_allclose(p.sum(axis=0), obs[ix, 4].sum(axis=0), rtol=1e-14)
    np.testing.assert_allclose(values[1], p / (p + 0.008))
    np.testing.assert_allclose(values[2], np.log(p / 0.008))
    np.testing.assert_allclose(values[3], np.log(p + 0.008))
    np.testing.assert_allclose(values[8], np.log1p(p / 0.008) / np.log(302))
    np.testing.assert_allclose(values[9], np.log(obs[ix, 7] / p))
    np.testing.assert_allclose(dll[0], (obs[ix, 7] * (np.log(p + 0.008) - obs[ix, 3])).sum(axis=0))


def test_complete_derivative_converges_and_is_antisymmetric():
    data = list(fixture())
    a = probe.gradients(*data)
    b = probe.gradients(*data, eps=0.0005)
    assert a["support"][0] == 3
    assert a["error"][0] < 1e-7
    assert abs(a["complete"][0] - a["raw"][0]) > 0.001
    np.testing.assert_allclose(a["complete"], b["complete"], atol=1e-7)
    data[5] = data[5][:, ::-1]
    reverse = probe.gradients(*data)
    for k, x in a.items():
        expected = x if k in ("budget", "support", "error") else -x
        np.testing.assert_allclose(reverse[k], expected)


@pytest.mark.parametrize("n", [0, 1])
def test_no_shape_change_without_two_observed_peaks(n):
    model, start, _, obs, g, pairs, pmz = fixture()
    obs = obs.reshape(4, 3, -1)[:, :n].reshape(-1, 16)
    stats = probe.gradients(model, start, np.arange(5) * n, obs, g, pairs, pmz)
    assert all(np.array_equal(x, [0]) for x in stats.values())


def test_reject_wrong_gain_or_cross_scan():
    data = list(fixture())
    data[3][1, 8] += 0.01
    with pytest.raises(ValueError, match="gain"):
        probe.gradients(*data)
    data[5] = np.array([[0, 4]])
    with pytest.raises(ValueError, match="opponent"):
        probe.gradients(*data)


def test_exclude_binary_scan_and_keep_same_fixed_paired_summary():
    model, start, off, obs, g, _, pmz = fixture()
    single = probe.assess(model, dict(start=start, ion_off=off, obs=obs, **{"global": g}), pmz)
    mixed = {
        "start": np.array([0, 2, 6, 8]),
        "ion_off": np.arange(9) * 3,
        "obs": np.vstack([obs[:6], obs, obs[6:]]),
        "global": np.vstack([g[:2], g, g[2:]]),
    }
    assert probe.assess(model, mixed, np.repeat(pmz, 3)) == single
