"""Analytic distribution checks; no neural model runs or GPU allocations."""
import math
import os

import pytest
import torch
from torch.nn import functional as F

from casmi.denovo.posterior import (
    DirectionalMixture,
    MolecularEmbeddingPosterior,
    PosteriorConfig,
    decoder_log_marginal,
    power_spherical_log_prob,
    sample_power_spherical,
)


@pytest.mark.parametrize('k', [0., .5, 3., 30.])
def test_surface_density_integrates_on_circle(k):
    # Uniform angular quadrature integrates surface-area density on S^1.
    angle = (torch.arange(32768, dtype=torch.float64) + .5) * (2 * math.pi / 32768)
    values = torch.stack([angle.cos(), angle.sin()], -1)
    density = power_spherical_log_prob(values, torch.tensor([1., 0.], dtype=torch.float64),
                                       torch.tensor(k, dtype=torch.float64)).exp()
    assert (density.mean() * 2 * math.pi).item() == pytest.approx(1, abs=2e-8)


def test_uniform_density_at_antipode_and_rotation_invariance():
    torch.manual_seed(41)
    mode = F.normalize(torch.randn(7, dtype=torch.float64), dim=-1)
    value = F.normalize(torch.randn(7, dtype=torch.float64), dim=-1)
    rotation, _ = torch.linalg.qr(torch.randn(7, 7, dtype=torch.float64))
    k = torch.tensor(20., dtype=torch.float64)
    actual = power_spherical_log_prob(value, mode, k)
    rotated = power_spherical_log_prob(rotation @ value, rotation @ mode, k)
    torch.testing.assert_close(actual, rotated)
    uniform = power_spherical_log_prob(-mode, mode, torch.tensor(0., dtype=torch.float64))
    expected = math.lgamma(3.5) - math.log(2) - 3.5 * math.log(math.pi)
    assert uniform.item() == pytest.approx(expected)
    assert torch.isneginf(power_spherical_log_prob(-mode, mode, k))


def test_mixture_likelihood_and_weight_gradients_follow_responsibilities():
    modes = torch.tensor([[[1., 0., 0.], [-1., 0., 0.]]], dtype=torch.float64)
    k = torch.tensor([[3., 8.]], dtype=torch.float64, requires_grad=True)
    logits = torch.tensor([[.7, -.4]], dtype=torch.float64, requires_grad=True)
    value = F.normalize(torch.tensor([[.8, .6, .1]], dtype=torch.float64), dim=-1)
    mixture = DirectionalMixture(modes, k, logits)
    components = mixture.component_log_prob(value)
    expected = (components.exp() * logits.softmax(-1)).sum(-1).log()
    torch.testing.assert_close(mixture.log_prob(value), expected)
    mixture.nll(value).sum().backward()
    expected_gradient = logits.softmax(-1) - (components + logits.log_softmax(-1)).softmax(-1)
    torch.testing.assert_close(logits.grad, expected_gradient)
    torch.testing.assert_close(mixture.responsibilities(value).sum(-1), torch.ones(1, dtype=torch.float64))
    assert torch.isfinite(k.grad).all()


def test_marginal_objective_preserves_mode_specialization():
    likelihood = torch.tensor([[-1., -20.]], dtype=torch.float64, requires_grad=True)
    loss = -decoder_log_marginal(likelihood, torch.zeros_like(likelihood)).sum()
    loss.backward()
    assert loss.item() == pytest.approx(1 + math.log(2), abs=1e-7)
    assert likelihood.grad[0, 0].item() < -.999999
    assert abs(likelihood.grad[0, 1].item()) < 1e-7
    assert loss.item() < (-likelihood.mean()).item()


@pytest.mark.parametrize('mode', [[1., 0., 0.], [-1., 0., 0.], [.6, .8, 0.]])
def test_samples_are_unit_vectors_with_analytic_directional_mean(mode):
    torch.manual_seed(19)
    mode = torch.tensor(mode, dtype=torch.float64)
    k = torch.tensor(6., dtype=torch.float64)
    samples = sample_power_spherical(mode, k, torch.Size([16000]))
    torch.testing.assert_close(samples.norm(dim=-1), torch.ones(16000, dtype=torch.float64))
    # E[t] = k / (k+d-1). Tangential expectation is zero.
    torch.testing.assert_close(samples.mean(0), mode * (6 / 8), atol=.015, rtol=0)


def test_mixture_samples_respect_component_weights_and_dtype():
    torch.manual_seed(17)
    modes = torch.tensor([[[1., 0., 0.], [-1., 0., 0.]]], dtype=torch.bfloat16)
    mixture = DirectionalMixture(modes, torch.tensor([[20., 20.]]), torch.tensor([[math.log(3), 0.]]))
    samples = mixture.sample(18000)
    assert samples.dtype == torch.float32
    torch.testing.assert_close(samples.norm(dim=-1), torch.ones(1, 18000), atol=2e-6, rtol=0)
    assert samples[0, :, 0].mean().item() == pytest.approx(.5 * 20 / 22, abs=.025)


def test_high_dimensional_density_and_gradients_are_finite():
    mode = torch.zeros(512)
    mode[0] = 1
    value = torch.zeros(512)
    value[0], value[1] = .6, .8
    k = torch.tensor(766.5, requires_grad=True)
    result = power_spherical_log_prob(value, mode, k)
    result.backward()
    assert torch.isfinite(result) and torch.isfinite(k.grad)


@pytest.mark.parametrize('kwargs', [{'embedding_dim': 1}, {'components': 0}, {'formula_features': -1},
                                   {'initial_mean_cosine': 1.}])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        PosteriorConfig(**kwargs)


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1',
                    reason='queue with mlq and CASMI_QUEUED_GPU_TESTS=1')
def test_compiled_bf16_posterior_masks_missing_acquisition_and_backpropagates():
    # Full declared prototype shape; this is a correctness proof, not training evidence.
    batch = 128
    config = PosteriorConfig(formula_features=32, acquisition_features=8)
    model = MolecularEmbeddingPosterior(config).cuda()
    measured = F.normalize(torch.randn(batch, config.embedding_dim, device='cuda'), dim=-1)
    formula = torch.randn(batch, config.formula_features, device='cuda')
    acquisition = torch.randn(batch, config.acquisition_features, device='cuda')
    mask = torch.tensor([[True, False] * 4], device='cuda').expand(batch, -1)
    alternative = acquisition.clone()
    alternative[:, 1::2] = float('nan')
    head_dtypes = []
    handles = [head.register_forward_hook(lambda module, inputs, output: head_dtypes.append(output.dtype))
               for head in (model.mode_head, model.concentration_head, model.weight_head)]
    model(measured, formula, acquisition, mask)
    for handle in handles:
        handle.remove()
    assert head_dtypes == [torch.bfloat16] * 3
    compiled = torch.compile(model, fullgraph=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        posterior = compiled(measured, formula, acquisition, mask)
        other = compiled(measured, formula, alternative, mask)
    torch.testing.assert_close(posterior.modes, other.modes, atol=0, rtol=0)
    torch.testing.assert_close(posterior.concentration, other.concentration, atol=0, rtol=0)
    torch.testing.assert_close(posterior.logits, other.logits, atol=0, rtol=0)
    assert posterior.modes.dtype == torch.float32
    torch.testing.assert_close(posterior.modes.norm(dim=-1), torch.ones(batch, config.components, device='cuda'))
    target = F.normalize(torch.randn(batch, config.embedding_dim, device='cuda'), dim=-1)
    posterior.nll(target).mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_component_sampling_broadcasts_scalar_concentration_with_independent_batches():
    torch.manual_seed(22)
    modes = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
    samples = sample_power_spherical(modes, torch.tensor(2.), (32,))
    assert samples.shape == (32, 2, 3)
    assert not torch.equal(samples[:, 0], samples[:, 1])
    torch.testing.assert_close(samples.norm(dim=-1), torch.ones(32, 2))


def test_sample_likelihood_and_responsibilities_broadcast_independent_draw_axes():
    torch.manual_seed(23)
    mixture = DirectionalMixture(F.normalize(torch.randn(2, 4, 5), dim=-1),
                                 torch.full((2, 4), 3.), torch.randn(2, 4))
    values = mixture.sample(3)
    actual = mixture.log_prob(values)
    expected = torch.stack([mixture.log_prob(values[:, i]) for i in range(3)], 1)
    torch.testing.assert_close(actual, expected)
    probabilities = mixture.responsibilities(values)
    assert probabilities.shape == (2, 3, 4)
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(2, 3))
    grid = values[:, :, None].expand(-1, -1, 7, -1)
    torch.testing.assert_close(mixture.log_prob(grid), actual[:, :, None].expand(-1, -1, 7))
