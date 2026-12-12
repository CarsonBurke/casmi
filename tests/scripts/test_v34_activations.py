"""Small synthetic controls for interventions on a frozen single-acquisition reader."""

import numpy as np
import pytest
import torch

from casmi.v34.response import ResponseReader
from scripts.v34 import activations as probes


def inputs(n=5):
    torch.manual_seed(52)
    valid = torch.arange(8) < torch.tensor([0, 7, 5, 8, 3])[:, None]
    x = torch.randn(5, 8, 2, n)
    return ResponseReader(n, width=12).eval(), x, torch.randn(5, 8, 8), valid


def test_odd_weight_attenuation_preserves_the_mean_and_unrelated_columns():
    model, x, q, mask = inputs()
    group = [0, 3]
    before = probes.odd_weights(model.embed[0], group)
    changed = probes.ablate(model, group, 0.6)
    torch.testing.assert_close(probes.odd_weights(changed.embed[0], group), 0.4 * before)
    torch.testing.assert_close(probes.odd_weights(model.embed[0], group), before)
    averaged = x.clone()
    averaged[..., group] = 0.4 * x[..., group] + 0.6 * x[..., group].mean(2, keepdim=True)
    torch.testing.assert_close(changed(x, q, mask).margin, model(averaged, q, mask).margin)
    erased = probes.ablate(model, range(5))
    torch.testing.assert_close(erased(x, q, mask).margin, torch.zeros(len(mask)), atol=2e-6, rtol=0)


def test_hidden_readout_reconstructs_odd_independent_observations():
    model, x, q, valid = inputs()
    m, z, g, err = probes.trace(model, x, q, valid)
    assert err < 1e-6 and m[0] == g[0] == 0
    alt, rev, u, _ = probes.trace(model, x.flip(2), q, valid)
    torch.testing.assert_close(m, -alt)
    torch.testing.assert_close(z, -rev)
    torch.testing.assert_close(g, -u)
    x[1] *= 20
    torch.testing.assert_close(probes.trace(model, x, q, valid)[0][2:], m[2:])


def test_residual_hooks_preserve_reversal_and_isolate_scans():
    model, x, q, valid = inputs(126)
    for alt in probes.interventions(model).values():
        a = alt(x, q, valid).margin
        b = alt(x.flip(2), q, valid).margin
        torch.testing.assert_close(a, -b)
        torch.testing.assert_close(alt(x[2:], q[2:], valid[2:]).margin, a[2:])
    assert not any(m._forward_hooks for m in model.modules())


def test_bias_modes_have_the_correct_coordinate_system():
    rng = np.random.default_rng(37)
    z = rng.normal(size=(96, 3))
    # Independent graph bias and response subspaces mixed in a nonorthogonal basis.
    mix = np.array([[2, 4, -1], [1, 0, 1], [3, 2, 3]])
    paired = np.stack((z @ mix, (z * np.array([1, -1, -1])) @ mix), 1)
    w = np.array([1, 2, 1])
    heads, stats = probes.project(paired, w)
    assert stats["above_half"] == 1
    np.testing.assert_allclose(heads["smooth"] + heads["offset_only"], w)
    y = paired @ heads["hard"]
    np.testing.assert_allclose(y[:, 0], -y[:, 1], atol=0.01)
    np.testing.assert_allclose(y[:, 0], (paired[:, 0] - paired[:, 1]) @ w / 2, atol=0.01)
    reversed_heads, _ = probes.project(-paired[:, ::-1], w)
    np.testing.assert_allclose(reversed_heads["smooth"], heads["smooth"])
    with pytest.raises(ValueError, match="variation"):
        probes.project(np.zeros_like(paired), w)
