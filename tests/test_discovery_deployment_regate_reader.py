from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_regate_reader as r


def test_repeated_response_parity():
    x = np.ones((len(r.CHANNELS), 5), np.float32)
    changes = x.copy()
    changes[-1, -1] += 1e-6
    proof = r.parity(x, changes)
    assert proof["n"] == 5 and proof["changed"][-1] == 1
    changes[2, 3] += 1e-4
    with pytest.raises(ValueError, match="control price drift"):
        r.parity(x, changes)


def test_overlay_only_new_and_prefer_original():
    prior = np.arange(len(r.CHANNELS) * 12, dtype=np.float32).reshape(-1, 2, 6)
    new = -np.arange(len(r.CHANNELS) * 4, dtype=np.float32).reshape(-1, 4)
    ix = np.array([[-2, -7, 0], [-5, 1, -1]], np.int32)
    valid = ix != -1
    z = r.overlay(new, prior, ix, valid)
    np.testing.assert_array_equal(z[:, 0, :2], prior[:, 0, [0, 5]])
    np.testing.assert_array_equal(z[:, 1, 0], prior[:, 1, 3])
    np.testing.assert_array_equal(z[:, 1, 1], new[:, 1])
    np.testing.assert_array_equal(z[:, 0, 2], new[:, 0])
    np.testing.assert_array_equal(z[:, 1, 2], 0)
    for changed in (-8, -1, 4):
        idx = ix.copy()
        idx[0, 1] = changed
        with pytest.raises(ValueError):
            r.overlay(new, prior, idx, valid)


def test_nominal_and_marginal_retain_conditional_structure():
    g = np.array([[4, 7, 4], [9, -1, -1], [-1, -1, -1]], np.int32)
    valid = g >= 0
    scores = (g * 0.87) * valid
    m = SimpleNamespace(sid=g, positions=g, groups=g, scores=scores, valid=valid)
    z = np.arange(len(r.CHANNELS) * 9, dtype=np.float32).reshape(-1, 3, 3) * 0.02
    z[:, ~valid] = 0
    effects, sig = r.signature(z, m)
    np.testing.assert_array_equal(r.pack(effects), z)
    values = r.prices(m, effects)
    assert sig["prices"]["like"] == r.sha(scores + effects["like"])
    for name in r.REPEAT:
        nominal = values[name][0]
        posterior = values[name + "_int"][0]
        assert np.allclose(np.diff(nominal[[0, 2]]), np.diff(posterior[[0, 2]]))
        assert not np.allclose(nominal, posterior)
        assert not values[name + "_int"][~valid].any()
    with pytest.raises(ValueError):
        r.prices(m, effects, scores + 1)
