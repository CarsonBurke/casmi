"""Check acquisition assignment, likelihood and differentiated inventory totals."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import acquisition_hazard as model
from casmi.inverse import yield_reader
from scripts.discovery import acquisition_hazard_issue, event_grade


def _observations():
    primary, peaks, environment, second, _, _ = _args()
    peaks[0, :, 5:11] = torch.tensor([[5, 2, 1, 1, 2, 10], [6, 16, -1, 1, 2, 50]])
    return primary, peaks, environment, second, yield_reader.cache(peaks), model.cache(peaks)


def test_context_is_constant_within_scan_and_has_no_ordinal_information():
    peaks = _observations()[1][:, [0, 0, 1, 1]].clone()
    peaks[0, 1, 0] = 19.0
    peaks[0, 3] = 0
    observed = model.features(peaks)
    assert torch.equal(observed[:, 0], observed[:, 1]) and not observed[0, 3].any()
    torch.testing.assert_close(model.cache(peaks, 1), observed.bfloat16())
    peaks[0, :, 5] = torch.tensor([0.0, 0.0, 580.0, 0.0])
    perm = [2, 0, 3, 1]
    torch.testing.assert_close(model.features(peaks[:, perm]), observed[:, perm])
    peaks[0, 1, 4] *= 17
    after = model.features(peaks)
    torch.testing.assert_close(after[0, 2], observed[0, 2])
    assert not torch.equal(after[0, 0], observed[0, 0])


@pytest.mark.parametrize("arm", model.ARMS)
def test_unmodulated_is_existing_response_with_learnable_deviations(arm):
    args = _observations()
    x = model.Reader(arm)
    ref = yield_reader.Reader("repeat")
    ref.load_state_dict({name: x.state_dict()[name] for name in ref.state_dict()})
    value = x(*args)
    torch.testing.assert_close(value, ref(*args[:-1]))
    assert torch.isfinite(value).all() and not value[0, 1:].any()
    value.sum().backward()
    for head in (x.primary_shift, x.secondary_shift):
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0
        torch.nn.init.normal_(head.weight)
    x.zero_grad()
    modulated = x(*args)
    modulated.sum().backward()
    assert not torch.allclose(modulated, value)
    assert x.select[0].weight.grad.abs().sum() > 0
    mixture = x.mixture(args[1], args[-1])
    torch.testing.assert_close(mixture.sum(-1), torch.ones_like(args[1][:, :, 0]))
    assert torch.allclose(mixture[0, 0], mixture[0, 1]) == (arm == "bundle")
    erased = x.mixture(args[1], args[-1], erase=True)
    assert (erased == 1 / model.CHANNELS).all()


def test_vector_integral_matches_directed_pair_enumeration_and_gradient():
    args = _observations()
    b, k = args[0][0], args[3].batch
    beta = torch.rand(len(b.cut), model.CHANNELS, requires_grad=True)
    rho = torch.rand(len(k.group), model.CHANNELS, requires_grad=True)
    actual = model.two_edge_integral(beta * b.cut_live[:, None], rho * k.ring_live[:, None], b, k, 3)
    a, c, d = beta[:3]
    x, y, z, u, v = rho[:5]
    expected = a * c + c * d + d * a + 2 * (x * y + x * z + y * z + u * v)
    torch.testing.assert_close(actual[0], expected)
    assert not actual[1:].any()
    seed = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual[0], (beta, rho), seed), torch.autograd.grad(expected, (beta, rho), seed)
    )


def test_conditional_normalizer_mixes_only_at_the_observing_scan():
    # Each of the two scans sees a disjoint regime. Total activity in a
    # completely unobserved regime cannot affect the conditional likelihood.
    mixture = torch.eye(model.CHANNELS)[None, :2]
    area = torch.tensor([[[0.1, 2.0, 1e4, 0, 0, 0, 0, 0]]], requires_grad=True)
    signals = torch.tensor([0.3, 0.1])
    reliability = torch.tensor([[0.5, 1.0]])
    value = model.conditional(signals, area, mixture, reliability, torch.tensor([2.0]))
    target = (torch.log1p(signals) - torch.log1p(area[0, 0, :2])) @ reliability[0] / 2**0.5
    torch.testing.assert_close(value[0, 0], target)
    value.backward()
    assert not area.grad[0, 0, 2:].any()
    event_grade.declaration(acquisition_hazard_issue)
