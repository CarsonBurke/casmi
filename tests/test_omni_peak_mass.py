import math
from dataclasses import replace

import pytest
import torch

from casmi.forward.model import ForwardConfig
from casmi.forward.peak_mass import retained_peak_mass
from casmi.omni.model import OmniConfig, OmniModel


def project(shares, *, first_peaks=(100., 100.001), weights=(.25, .75), close=(1., 1., 0., float("nan"))):
    return retained_peak_mass(
        torch.tensor([12, 12, 13, 12]), torch.tensor([0, 1, 1, 3]), shares, torch.tensor(close),
        torch.tensor(3), torch.tensor([*first_peaks, 0.], dtype=torch.float64),
        torch.tensor([0, 0, 1]), torch.tensor([True, False]),
        torch.tensor([math.sqrt(w) for w in weights] + [float("nan")]),
    )


def test_detected_mass_once_per_native_ion_with_unmatched_and_padding():
    shares = torch.tensor([.6, .6, .1, float("nan")]).log()
    result = project(shares)
    torch.testing.assert_close(result.predicted, torch.tensor([.3, .4, 0.]))
    torch.testing.assert_close(result.observed, torch.tensor([.25, .75, 0.]))
    torch.testing.assert_close(result.missing, torch.tensor([.3, 0.]))
    target = torch.tensor([.25, .75, 0.], dtype=torch.float64)
    predicted = torch.tensor([.3, .4, .3], dtype=torch.float64)
    middle = (predicted + target) / 2
    expected = ((predicted * (predicted / middle).log() + target * (target.clamp_min(1e-30) / middle).log()) / 2).sum()
    torch.testing.assert_close(result.divergence, torch.tensor([expected, 0.], dtype=torch.float32))


def test_duplicate_observed_mass_coalesces_before_intensity_comparison():
    shares = torch.tensor([.6, .6, .4, 0.]).log()
    result = project(shares, first_peaks=(100., 100.))
    torch.testing.assert_close(result.predicted, torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(result.observed, torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(result.missing, torch.zeros(2))
    torch.testing.assert_close(result.divergence, torch.zeros(2))


def test_explicit_absence_penalty_backpropagates_to_unmatched_ion_logit():
    logits = torch.tensor([.1, .2, .3], requires_grad=True)
    edges = logits.log_softmax(0)[torch.tensor([0, 0, 1, 2])]
    result = project(edges).divergence.sum()
    result.backward()
    assert logits.grad.isfinite().all()
    assert logits.grad[2] > 0


def test_empty_matching_has_full_missing_mass_and_finite_jsd():
    empty = torch.empty(0)
    result = retained_peak_mass(empty, empty, empty, empty, torch.tensor(0),
                                torch.tensor([100., 0.]), torch.tensor([0, 1]),
                                torch.tensor([True, False]), torch.tensor([1., 0.]))
    torch.testing.assert_close(result.missing, torch.tensor([1., 0.]))
    torch.testing.assert_close(result.divergence, torch.tensor([math.log(2), 0.]))


def test_bilateral_option_keeps_parameter_state_and_legacy_draws():
    model = ForwardConfig(d_model=64, n_layers=2, n_heads=4, n_adducts=2,
                          noise_gate="peak", noise_dim=16, noise_ffn=2)
    cfg = OmniConfig(model, emission="kinetics", query=True, readout=True, prior="none",
                     adducts=("[M+H]+", "[M-H]-"))
    torch.manual_seed(3)
    native = OmniModel(cfg)
    torch.manual_seed(3)
    marked = OmniModel(replace(cfg, bilateral_scale=.5))
    assert native.emission.bilateral is False and marked.emission.bilateral is True
    assert native.state_dict().keys() == marked.state_dict().keys()
    assert all(torch.equal(value, marked.state_dict()[key]) for key, value in native.state_dict().items())


def test_bright_veto_distinguishes_concentrated_from_diffuse_missing_mass():
    from casmi.forward.peak_mass import bright_absence

    weights = torch.tensor([[.50, .45, .05], [.50, .25, .25], [.10, .80, .10]], requires_grad=True)
    logits = weights.log()
    projected = project(torch.tensor([.50, .50, .0, .0]).log())
    observed = projected._replace(observed=torch.tensor([.5, .5, 0.]))
    z = torch.zeros(3)
    result = bright_absence(logits, torch.tensor([7, 7, 5]), torch.arange(3), z,
                            torch.tensor([0, 0, 3, 2, 4]), torch.tensor(3), observed,
                            torch.tensor([0, 1, 2]), torch.ones(3, dtype=torch.bool),
                            torch.zeros(3, dtype=torch.bool))
    expected = -torch.tensor([.61, .81, 1.]).log()
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    assert weights.grad.isfinite().all()
    assert weights.grad[0, 1] > 0
    assert weights.grad[0, 0] == weights.grad[0, 2] == 0
    censored = bright_absence(logits, torch.tensor([7, 7, 5]), torch.arange(3), z,
                              torch.tensor([0, 0, 3]), torch.tensor(3), observed,
                              torch.tensor([0, 1, 2]), torch.ones(3, dtype=torch.bool),
                              torch.tensor([True, False, True]))
    torch.testing.assert_close(censored, torch.tensor([0., expected[1], 0.]))


@pytest.mark.gpu
def test_active_item_words_ignore_aliased_padding_on_cuda():
    from casmi.kernels.item_presence import item_presence

    ids = torch.tensor([0, 41, 43, 43, 81, 42, 41], dtype=torch.int32)
    n = torch.tensor(5, dtype=torch.int32)
    cpu = item_presence(ids, n, 3, 42)
    gpu = item_presence(ids.cuda(), n.cuda(), 3, 42).cpu()
    expect = torch.tensor([(1 << 41) | 1, (1 << 39) | 2, 0])
    assert torch.equal(cpu, expect)
    assert torch.equal(gpu, expect)


def test_bright_veto_through_native_normalizer_penalizes_the_absent_ion():
    from casmi.forward.peak_mass import bright_absence

    logits = torch.tensor([[0., 1.4]], requires_grad=True)
    peaks = project(torch.tensor([.3, .3, .0, .0]).log())
    penalty = bright_absence(logits, torch.tensor([3]), torch.tensor([0]), logits.logsumexp(1),
                             torch.tensor([0]), torch.tensor(1), peaks, torch.zeros(3, dtype=torch.long),
                             torch.tensor([True]), torch.tensor([False]))
    penalty.sum().backward()
    assert logits.grad[0, 1] > 0
    assert logits.grad[0, 0] < 0
    torch.testing.assert_close(logits.grad.sum(), torch.tensor(0.))


def test_truth_peak_mass_loss_masks_rivals_and_padding_with_live_gradients():
    from casmi.forward.peak_mass import truth_peak_mass_loss

    spec_ll = torch.tensor([-1.0, -5.0, -3.0, float("nan")], requires_grad=True)
    divergence = torch.tensor([.2, .3, .4, float("nan")], requires_grad=True)
    bright_veto = torch.tensor([.1, .4, .5, float("inf")], requires_grad=True)
    truth = torch.tensor([True, False, True, False])
    loss = truth_peak_mass_loss(spec_ll, divergence, bright_veto, truth, linear_weight=.25, veto_weight=.75)
    torch.testing.assert_close(loss, torch.tensor(2.0 + .25 * .3 + .75 * .3))
    loss.backward()
    torch.testing.assert_close(spec_ll.grad, torch.tensor([-.5, 0., -.5, 0.]))
    torch.testing.assert_close(divergence.grad, torch.tensor([.125, 0., .125, 0.]))
    torch.testing.assert_close(bright_veto.grad, torch.tensor([.375, 0., .375, 0.]))


def test_compiled_truth_peak_mass_loss_is_zero_when_every_truth_is_absent():
    from casmi.forward.peak_mass import truth_peak_mass_loss

    loss_fn = torch.compile(truth_peak_mass_loss, fullgraph=True, backend="eager")
    spec_ll = torch.tensor([float("nan"), -2.0], requires_grad=True)
    divergence = torch.tensor([float("nan"), .2], requires_grad=True)
    bright_veto = torch.tensor([float("inf"), 1.0], requires_grad=True)
    loss = loss_fn(spec_ll, divergence, bright_veto, torch.tensor([False, False]))
    torch.testing.assert_close(loss, torch.zeros(()))
    loss.backward()
    for source in (spec_ll, divergence, bright_veto):
        torch.testing.assert_close(source.grad, torch.zeros_like(source))
