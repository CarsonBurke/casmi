import math

import pytest
import torch

from casmi.chem import PROTON
from casmi.forward.data import ITEMS, MATCH_ABS, MATCH_PPM
from casmi.forward.likelihood import measurement_log_density
from casmi.kernels.match_lik import match_likelihood
from casmi.specworld.ion_match import SIGMA_ABS, SIGMA_PPM, aggregate_ions, project_peak_credit


def _example(device):
    mass = torch.tensor(
        [[[[[100., 98.75, 100.001953125, 100.], [100., 100., 301., 300.995]],
           [[100., 100., 98.75, 98.75], [100., 100., 301., 300.995]]]]],
        dtype=torch.float64,
        device=device,
    )
    ion = torch.tensor(
        [[[[[.2, .1, .3, 0], [.6, .1, 0, .5]],
           [[.1, .4, .3, .1], [.2, .3, 0, 0]]]]],
        device=device,
        requires_grad=True,
    )
    isotope = torch.tensor(
        [[[[[[.8, .2, 0], [.1, .6, .3]], [[.5, .3, .2], [.9, .05, .05]]],
           [[[.4, .6, 0], [.5, .4, .1]], [[.8, .2, 0], [.6, 0, .4]]]]]],
        device=device,
    )
    shift = torch.tensor([[[0, 1.25, 2.5], [0, .75, 1.25]]], dtype=torch.float64, device=device)
    mz = torch.tensor([[100., 101.25, 100.00390625, 301., 100., 100., 100., math.nan]], device=device)
    scan = torch.tensor([[0, 0, 0, 0, 1, 0, 1, -1]], device=device)
    valid = scan >= 0
    return mass, ion, isotope, shift, mz, scan, valid


def _batched_example(device):
    """Two bags, three candidates, and 30 interleaved item variants."""
    gen = torch.Generator().manual_seed(731152)
    b, k, s, f, v, p, n_iso = 2, 3, 2, 3, 30, 13, 5

    def draw(shape):
        return torch.rand(shape, generator=gen, dtype=torch.float64)

    mz = 130. + draw((b, p)) * 120.
    scan = (torch.arange(p)[None] + torch.arange(b)[:, None]) % s
    valid = draw((b, p)) > .2
    shift = torch.arange(n_iso)[None, None] * (1.0007 + draw((b, s, 1)) * .003)
    shape = b, k, s, f, v
    scan_slot = torch.randint(p // s, shape, generator=gen) * s + torch.arange(s)[None, None, :, None, None]
    scan_slot = (scan_slot + torch.arange(b)[:, None, None, None, None]) % p
    isotope_id = torch.randint(n_iso, shape, generator=gen)
    delta = shift.gather(2, isotope_id.transpose(1, 2).flatten(2)).reshape(b, s, k, f, v).transpose(1, 2)
    mass = mz.gather(-1, scan_slot.flatten(1)).reshape(shape) - delta + (draw(shape) - .5) * .022
    ion = draw(shape).float() * (draw(shape) > .2)
    isotope = draw((b, k, s, f, 2, n_iso)).float().softmax(-1)
    return mass.to(device), ion.to(device).requires_grad_(), *(t.to(device) for t in (isotope, shift, mz, scan, valid))


def _dense_scalar_match(ion_mz, ion_prob, isotope, shift, peak_mz, peak_scan, peak_valid):
    """Independent exhaustive geometry and direct differentiation of admitted intensities."""
    _, k, s, _, v = ion_mz.shape
    theoretical = ion_mz[..., None, None] + shift[:, None, :, None, None, :, None]
    centroid = peak_mz[:, None, None, None, None, None]
    scan = peak_scan[:, None, None, None, None, None]
    valid = peak_valid[:, None, None, None, None, None]
    same_scan = scan == torch.arange(s)[None, None, :, None, None, None, None]
    tolerance = (centroid * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
    error = (theoretical - centroid).abs()
    eligible = same_scan & valid & (error <= tolerance)
    nearest, index = error.masked_fill(~eligible, torch.inf).min(-1, keepdim=True)
    matches = (ion_prob[..., None, None] > 0) & nearest.isfinite()
    nearest = nearest.masked_fill(~matches, 0).float()
    kernel_sigma = (centroid.expand_as(error).gather(-1, index) * SIGMA_PPM).clamp_min(SIGMA_ABS).float()
    kernel = (-.5 * (nearest / kernel_sigma).square()).exp() / (math.sqrt(2 * math.pi) * kernel_sigma)
    share = ion_prob[..., None, None] * isotope.index_select(-2, torch.arange(v) % 2)[..., None]
    share = share.masked_fill(~matches, 0)
    index, share_peak = index.flatten(2), share.flatten(2)
    peaks = ion_prob.new_zeros((ion_prob.shape[0], k, peak_mz.shape[-1]))
    return (
        peaks.scatter_add(-1, index, share_peak),
        share.sum((-2, -1)),
        peaks.scatter_add(-1, index, (share * kernel).flatten(2)),
    )


def _evaluate(inputs, match=aggregate_ions):
    outputs = match(*inputs)
    loss = sum(output.square().sum() / (1 if i < 2 else 100_000) for i, output in enumerate(outputs))
    derivative, = torch.autograd.grad(loss, inputs[1])
    return *outputs, derivative


def test_isotope_scan_matching_and_density():
    peak, item, density, grads = _evaluate(_example("cpu"))
    # The midpoint ion goes to the lower centroid (peak 0) despite both eligible
    # windows, and duplicate centroids keep stable original index precedence.
    expected_peak = torch.tensor([[[.85, .315, 0, .45, .59, 0, 0, 0]]])
    torch.testing.assert_close(peak, expected_peak)
    torch.testing.assert_close(item.sum((-1, -2, -3)), peak.sum(-1))
    sigma = .0008
    midpoint_weight = math.exp(-.5 * (.001953125 / sigma) ** 2)
    expected_density = (expected_peak[0, 0, 0] - .24 + .24 * midpoint_weight) / (math.sqrt(2 * math.pi) * sigma)
    torch.testing.assert_close(density[0, 0, 0], expected_density)
    assert (grads[_example("cpu")[1] == 0] == 0).all()


def test_batched_isotope_matching_agrees_with_exhaustive_geometry():
    for result, reference in zip(_evaluate(_batched_example("cpu")),
                                 _evaluate(_batched_example("cpu"), _dense_scalar_match), strict=True):
        torch.testing.assert_close(result, reference, rtol=3e-5, atol=3e-6)


def _check_projection(inputs, project, aggregate=aggregate_ions):
    peak, _, _ = aggregate(*inputs)
    credit = torch.linspace(.05, .95, peak.numel(), device=peak.device).reshape_as(peak)
    credited = project(*inputs, credit)
    expected = (peak * credit).sum(-1)
    torch.testing.assert_close(credited.sum((-3, -2, -1)), expected, rtol=3e-5, atol=3e-6)
    (actual_grad,) = torch.autograd.grad(credited.sum(), inputs[1])
    (expected_grad,) = torch.autograd.grad(expected.sum(), inputs[1])
    torch.testing.assert_close(actual_grad, expected_grad, rtol=3e-5, atol=3e-6)


def test_peak_credit_projects_only_to_assigned_fragment_ions():
    inputs = _example("cpu")
    credit = torch.tensor([[[.5, .25, 1., 0., .75, 1., 1., 0.]]])
    projected = project_peak_credit(*inputs, credit)
    expected = torch.tensor(
        [[[[[.09, .0375, .135, 0], [.195, .04625, 0, 0]],
           [[.03, .15, 0, .0075], [.12, .135, 0, 0]]]]],
    )
    torch.testing.assert_close(projected, expected)
    _check_projection(_batched_example("cpu"), project_peak_credit)


def _calibration(inputs):
    b, _, s, _, _ = inputs[0].shape
    ion = inputs[1]
    return tuple(
        torch.linspace(lo, hi, b * s, device=ion.device).reshape(b, s).requires_grad_()
        for lo, hi in ((-1.5, 3.0), (math.log(2.), math.log(7.)), (math.log(.0003), math.log(.001)))
    )


def _calibrated_reference(inputs, measurement):
    mass, probability, isotope, shift, mz, scan, valid = inputs
    b, _, s, _, v = mass.shape
    peak, item, _ = aggregate_ions(*inputs)
    theory = mass[..., None, None] + shift[:, None, :, None, None, :, None]
    observed = mz[:, None, None, None, None, None, :].double()
    difference = observed - theory
    same_scan = scan[:, None, None, None, None, None, :] == torch.arange(s)[None, None, :, None, None, None, None]
    tol = (observed * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
    match = same_scan & valid[:, None, None, None, None, None, :] & (difference.abs() <= tol)
    match = match & (probability[..., None, None] > 0)
    domains = torch.arange(b * s).reshape(b, 1, s, 1, 1, 1, 1)
    offset, ppm, absolute = (x.flatten() for x in measurement)
    density = measurement_log_density(
        observed.float().masked_fill(~observed.isfinite(), 100.), difference.masked_fill(~match, 0.).float(),
        domains, torch.zeros_like(domains), offset[:, None], ppm, absolute,
    ).exp()
    shares = probability[..., None] * isotope.index_select(-2, torch.arange(v) % 2)
    return peak, item, (shares[..., None] * density).masked_fill(~match, 0.).sum((2, 3, 4, 5))


def _evaluate_calibration(inputs, match=aggregate_ions, *, reference=False):
    measure = _calibration(inputs)
    out = _calibrated_reference(inputs, measure) if reference else match(*inputs, measurement=measure)
    loss = out[0].square().sum() + out[1].square().sum() + out[2].square().sum() / 100_000
    return *out, *torch.autograd.grad(loss, (inputs[1], *measure))


def test_calibrated_density_uses_v4_measurement_on_all_edges():
    for fixture in (_example, _batched_example):
        reference = _evaluate_calibration(fixture("cpu"), reference=True)
        result = _evaluate_calibration(fixture("cpu"))
        for actual, expected in zip(result, reference, strict=True):
            torch.testing.assert_close(actual, expected, rtol=4e-5, atol=4e-6)
    peak, _, density, *_ = _evaluate_calibration(_example("cpu"))
    assert peak[0, 0, 2] == 0 and density[0, 0, 2] > 0
    assert peak[0, 0, 5] == 0 and density[0, 0, 5] > 0


def _native_comparison(device, aggregate=aggregate_ions):
    def tensor(values, dtype=None):
        return torch.tensor(values, dtype=dtype, device=device)

    rows = tensor([80., 120., 0.], torch.float64)
    mz = tensor([80. + PROTON - .0002, 80. + PROTON + .0024, 120. + PROTON + .0008, 150., 0.],
                torch.float64)
    # Both matchers see an identical two-ion, unit-charge emission. V4's
    # remaining item columns have zero intensity, including their isotopes.
    probs = tensor([.4, .6])
    logits = torch.full((3, ITEMS), -torch.inf, device=device)
    logits[:2, 18] = probs.log()
    logits[2, 0] = 0.
    batch = {
        "row_mass": rows, "row_h": tensor([0, 0, 0]), "row_o": tensor([0, 0, 0]),
        "row_spec": tensor([0, 0, 1]), "peak_mz": mz, "peak_spec": tensor([0, 0, 0, 0, 1]),
        "peak_w": tensor([.25, .25, .25, .25, 0.]), "spec_charge": tensor([1, 0]),
        "spec_carrier_mass": tensor([math.nan, 0.], torch.float64), "spec_carrier_h": tensor([0, 0]),
        "spec_pmz": tensor([200., 0.], torch.float64), "spec_valid": tensor([True, False]),
        "domain_id": tensor([0, 0]), "mode": tensor([1, 0]), "log_range": tensor([202., 2.]).log(),
    }
    offset, ppm, absolute = tensor([[-2., 1.8]]), tensor([math.log(8)]), tensor([math.log(.0005)])
    native = match_likelihood(
        batch, logits, tensor([-1.] * 5), offset, ppm, absolute, edges=32, per_peak=True, peak_signal=True,
    )
    assert native["edge_overflow"].item() == native["hit_overflow"].item() == 0
    _, _, density = aggregate(
        (rows[:2] + PROTON).view(1, 1, 1, 2, 1), probs.view(1, 1, 1, 2, 1),
        torch.ones((1, 1, 1, 2, 2, 1), device=device), tensor([[[0.]]], torch.float64),
        mz[:4][None], tensor([[0, 0, 0, 0]]), tensor([[True, True, True, True]]),
        measurement=(offset[:, 1:], ppm[None], absolute[None]),
    )
    torch.testing.assert_close(density.flatten(), native["peak_signal"][:4].exp(), rtol=4e-5, atol=4e-6)


def test_calibrated_density_agrees_with_native_match_likelihood():
    _native_comparison("cpu")


@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [
    pytest.param(False, marks=pytest.mark.slow(reason="initializes CUDA and verifies two backward paths")),
    pytest.param(True, marks=pytest.mark.slow(reason="compiles both forward and backward on CUDA")),
])
def test_cuda_matches_reference(compiled):
    match = torch.compile(aggregate_ions, fullgraph=True, dynamic=True) if compiled else aggregate_ions
    project = torch.compile(project_peak_credit, fullgraph=True, dynamic=True) if compiled else project_peak_credit
    _native_comparison("cuda", match)
    for fixture in (_example, _batched_example):
        expected = _evaluate(fixture("cpu"))
        actual = _evaluate(fixture("cuda"), match)
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result.cpu(), reference, rtol=3e-5, atol=3e-6)
        _check_projection(fixture("cuda"), project, match)
        expected = _evaluate_calibration(fixture("cpu"), reference=True)
        actual = _evaluate_calibration(fixture("cuda"), match)
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result.cpu(), reference, rtol=4e-5, atol=4e-6)


def _compare_grouped_fragments(device, compile_grouped=False):
    from casmi.specworld.ion_match import grouped_ion_evidence

    inputs = _example(device)
    mass, probability, isotope, *observations = inputs
    # The representative has a zero probability for one variant while its
    # duplicate emits there. An unused formula slot is also present.
    duplicate = probability.detach().flip(-1) * .3
    probability = torch.cat((probability.detach(), duplicate, probability.detach()[..., :1, :] * 0), -2)
    probability.requires_grad_()
    mass = torch.cat((mass, mass, mass[..., :1, :]), -2)
    isotope = torch.cat((isotope, isotope, isotope[..., :1, :, :]), -3)
    inputs = (mass, probability, isotope, *observations)
    measurement = _calibration(inputs)
    peak, matched, density = aggregate_ions(*inputs, measurement=measurement)
    weight = torch.linspace(.01, .3, peak.shape[-1], device=device)[None]
    credit = (weight[:, None] / torch.where(peak > 0, peak, 1.)).clamp_max(1.).masked_fill(peak == 0, 0.)
    explained = project_peak_credit(*inputs, credit).sum(-1)

    grouped = torch.compile(grouped_ion_evidence, fullgraph=True) if compile_grouped else grouped_ion_evidence
    representatives = torch.tensor([0, 1, 0], device=device)
    actual = grouped(mass.index_select(-2, representatives), probability,
                     isotope.index_select(-3, representatives), *observations,
                     groups=torch.tensor([[[0, 1, 0, 1, -1]]], device=device),
                     measurement=measurement, peak_weight=weight)
    expected = (peak, matched, density, explained)
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, ref, rtol=4e-5, atol=5e-6)

    def differentiated(outputs):
        loss = sum(value.square().sum() * factor for value, factor in zip(
            outputs, (1., 1., .00001, 1.), strict=True,
        ))
        return torch.autograd.grad(loss, (probability, *measurement))

    for result, ref in zip(differentiated(actual), differentiated(expected), strict=True):
        torch.testing.assert_close(result, ref, rtol=6e-5, atol=1e-5)


def test_grouped_formula_items_match_fragment_reference():
    _compare_grouped_fragments("cpu")


@pytest.mark.gpu
@pytest.mark.slow(reason="compiles grouped matching and verifies calibrated gradients")
def test_grouped_formula_items_cuda():
    _compare_grouped_fragments("cuda", compile_grouped=True)
