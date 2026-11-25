import math
from dataclasses import replace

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
