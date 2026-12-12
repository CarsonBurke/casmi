"""The interaction path can split collisions without changing catalogue scoring."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import isomer, local_model, refit
from scripts.discovery import refit_spectra_features


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38161)
        m = local_model.LocalModel(spectral_channels=(3, 4, 2, 5), channels=(3, 2, 3, 4), hidden=8)
        bits = (torch.rand(7, 12) > 0.5).float()
        bits[-1].zero_()
    ids = torch.tensor([[0, 4, 8, 10, 14], [1, 3, 7, 13, 14], [2, 5, 11, 14, 14], [6, 14, 14, 14, 14]])
    weights = torch.tensor(
        [
            [0.2, 0.3, 0.2, 0.1, 0.0],
            [0.5, 0.3, 0.4, 0.6, 0.0],
            [0.9, 0.3, 0.1, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    return m.eval(), ids, weights, bits


def test_real_layout_and_checkpoint_shape():
    boundaries = refit_spectra_features.BASE[[0, 1, 2, 4, 8]]
    assert tuple(boundaries[1:] - boundaries[:-1]) == local_model.SPECTRAL_CHANNELS
    with torch.device("meta"):
        m = local_model.LocalModel()
        assert m.mass.shape == (refit.WIDTH, refit.HIDDEN)
        assert m.log_odds.weight.shape == (refit.BITS, refit.HIDDEN)
        assert all(t.dtype == torch.float32 for t in m.state_dict().values())


def test_products_distinguish_equal_additive_projections():
    cross = local_model.ChannelCross(nn.LayerNorm(4))
    with torch.no_grad():
        cross.mix.weight.zero_()
        cross.mix.weight[:, :4] = torch.eye(4)
    a = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    b = torch.tensor([[0.0, 1.0, 2.0, 0.0]])
    z = torch.zeros_like(a)
    torch.testing.assert_close(cross(a + b, z, z, z), cross.norm(a + b))
    # Two fragment and loss pairs with the same sum and different products.
    assert (cross(a, b, z, z) - cross(a + b, z, z, z)).norm() > 0.1


def test_zero_gain_recovers_catalogue_on_both_axes():
    m, ids, w, bits = fixture()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38161)
        old = isomer.Isomer("catalogue", width=14, channels=(3, 2, 3, 4), hidden=8).eval()
    with torch.no_grad():
        m.spectral_cross.gain.zero_()
        m.structure[0].cross.gain.zero_()
    torch.testing.assert_close(m.spectrum(ids, w), old.spectrum(ids, w), rtol=2e-5, atol=5e-6)
    torch.testing.assert_close(m.candidate(bits), old.candidate(bits), rtol=2e-5, atol=5e-6)


def test_sparse_reference_preserves_empty_channels_padding_and_gradients():
    m, ids, w, _ = fixture()
    x = m.project(ids, w)
    y = m.project(ids, w, kernel="bag")
    torch.testing.assert_close(x, y)
    p = (m.mass, *m.spectral_cross.parameters())
    lhs = torch.autograd.grad(x.square().sum(), p)
    rhs = torch.autograd.grad(y.square().sum(), p)
    torch.testing.assert_close(lhs, rhs, rtol=1.0e-4, atol=1.0e-4)


@pytest.mark.parametrize("amp", [False, True])
def test_catalogue_and_optimized_backward_are_equal(amp):
    m, ids, w, bits = fixture()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        q, _ = m.spectrum(ids, w)
        expected = q @ m.candidate(bits).T
        fast = m.negative_scores(q, bits)
    torch.testing.assert_close(m.candidate(bits)[:, :12], F.normalize(bits))
    torch.testing.assert_close(expected, fast, atol=0, rtol=0)
    params = (q, *m.structure.parameters())
    grad = torch.arange(expected.numel(), dtype=torch.float32).view(expected.shape) / expected.numel()
    ref = torch.autograd.grad(expected, params, grad)
    test = torch.autograd.grad(fast, params, grad)
    torch.testing.assert_close(ref[0], test[0], atol=0, rtol=0)
    if amp:
        torch.testing.assert_close(ref, test, atol=0, rtol=0)
        return
    # dCandidate is contracted either at width 20 (then sliced) or 8.
    # Check both FP32 reductions against the same FP64 dot products.
    full = (grad.T @ q)[:, 12:]
    suffix = grad.T @ q[:, 12:]
    x, y = grad.double().T, q.double()[:, 12:]
    eps = x.shape[1] * torch.finfo(torch.float32).eps
    bound = (eps / (1 - eps)) * (x.abs() @ y.abs())
    oracle = x @ y
    for upstream, actual in ((full, ref[1:]), (suffix, test[1:])):
        assert ((upstream.double() - oracle).abs() <= bound).all()
        learned = F.normalize(m.structure(bits))
        direct = torch.autograd.grad(learned, params[1:], upstream)
        torch.testing.assert_close(direct, actual, atol=0, rtol=0)


def test_catalogue_loss_backpropagates_both_interactions():
    m, ids, w, bits = fixture()
    with torch.random.fork_rng(devices=[]), torch.autocast("cpu", dtype=torch.bfloat16):
        torch.manual_seed(38165)
        loss = isomer.objective(
            m.train(),
            ids,
            w,
            bits[:4],
            torch.tensor([0, 0, 2, 2]),
            torch.tensor([True, True, True, False]),
            bits[4:],
            torch.tensor([0, 2, -1]),
            torch.tensor([0.0, 0.0, 0.0]),
        )
    assert torch.isfinite(loss).all()
    loss[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    for cross in (m.spectral_cross, m.structure[0].cross):
        assert cross.mix.weight.grad.norm() > 0
        assert cross.gain.grad.norm() > 0
