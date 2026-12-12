"""Check against a direct intervention on individual normalization factors."""

import numpy as np
import torch

from casmi.inverse.isomer import Isomer
from scripts.discovery import stem_scale as stem


def params():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38151)
        model = Isomer("catalogue", hidden=8, width=16, channels=(4, 8, 2, 2)).eval().requires_grad_(False)
        for layer in (model.structure[1], model.structure[3]):
            layer.weight.normal_()
            layer.bias.normal_()
        bits = torch.randint(0, 2, (6, 16)).float()
        q = stem.lab.query(model, torch.randn(6, 8), stem.lab.basis(model))
        return model, bits, q


def test_equalized_scale_with_nonzero_offsets_and_nonlinearity():
    model, bits, q = params()
    left, right = np.triu_indices(len(bits), 1)
    scores, parts = stem.decompose(model, q, bits, left, right)
    d = stem.lab.drawing(model, bits)
    _, ln, residual, last = model.structure
    before = residual(ln(d.linear))
    final = stem.inverse_sd(before, last) / last(before).norm(dim=1, keepdim=True)
    gain = final * stem.inverse_sd(d.linear, ln)
    explicit = bits @ model.log_odds.weight
    norm = bits.norm(dim=1, keepdim=True).reciprocal()
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        scale = (gain[a] + gain[b]) * 0.5
        base = (final[a] + final[b]) * 0.5
        # Apply the averaged coefficients to each molecule before subtracting.
        pre = stem.centered(d.linear) * ln.weight * scale + ln.bias * base
        hidden = stem.centered(pre) * last.weight + d.bias + d.residual
        u = q.latent[[a, b]] @ (hidden[a] - hidden[b])
        v = q.dual[[a, b]] @ (explicit[a] - explicit[b]) * norm[[a, b]].mean()
        np.testing.assert_allclose(scores["equal_both"][i], (u + v).numpy(), atol=1.5e-5)
    np.testing.assert_allclose(scores["full"], sum(parts.values()), atol=1.5e-5)


def test_shared_channels_cancel_and_swap_reverses_preference():
    model, bits, q = params()
    bits[:, :4] = 1
    a, b = np.triu_indices(len(bits), 1)
    forward, parts = stem.decompose(model, q, bits, a, b)
    reverse, _ = stem.decompose(model, q, bits, b, a)
    np.testing.assert_array_equal(parts["radius2"], 0)
    for key, x in forward.items():
        np.testing.assert_allclose(x, -reverse[key][:, ::-1], atol=1e-5)


def test_example_excludes_correct_reversal_and_unmatched():
    margins = np.array([[3, 1], [5, 4], [3, -2], [1, 2], [-1, -5], [4, 3]])
    assert stem.example_index(margins, np.array([1, 1, 1, 1, 1, 0], bool)) == 4
