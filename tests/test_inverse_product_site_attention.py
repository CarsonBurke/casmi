"""Whole-graph population integrals and query controls."""

import pytest
import torch
from test_inverse_charge_flux import fixture
from test_inverse_charge_reader import measurement

from casmi.inverse import charge_flux, conditional_innovation
from casmi.inverse import product_site_attention as attention


def test_full_reader_controls_and_differentiation():
    args = measurement()
    routed = attention.Reader("routed")
    marginal = attention.Reader("marginal")
    scalar = conditional_innovation.Reader("scalar")
    scalar.load_state_dict({k: routed.state_dict()[k] for k in scalar.state_dict()})
    ref = scalar(*args[:-1])
    assert torch.equal(routed(*args), ref)
    with torch.no_grad():
        for layer in (routed.boundary, routed.ring_boundary, routed.product_response, routed.route):
            layer.weight.normal_(std=0.1)
    marginal.load_state_dict({k: routed.state_dict()[k] for k in marginal.state_dict()})
    assert torch.equal(routed(*args, mode="fixed"), marginal(*args))
    assert torch.equal(routed(*args, mode="uniform"), ref)
    z = routed(*args)
    assert torch.isfinite(z).all() and not z[0, 1:].any()
    for mode in attention.CONTROLS:
        assert not torch.equal(z, routed(*args, mode=mode))
    z.sum().backward()
    for layer in (routed.site_logit, routed.product_response, routed.route, routed.binding):
        dx = layer.weight.grad
        assert torch.isfinite(dx).all() and dx.count_nonzero() > 0


@pytest.mark.gpu
@pytest.mark.slow(reason="Cold CUDA compilation of joint 16-head population integrals and adjoint")
def test_cuda_value_and_derivative_agree_with_exact_four_head_blocks():
    cpu = fixture()
    dev = charge_flux.Tape(*(x.cuda() if isinstance(x, torch.Tensor) else x for x in cpu))
    z = torch.randn(len(cpu.incoming.T), attention.HEADS, dtype=torch.float64, requires_grad=True)
    x = z.float().detach().cuda().requires_grad_()
    expected = attention.populations(z, cpu)
    weight = torch.randn_like(expected)
    grad = torch.autograd.grad(expected, z, weight)[0]
    got = attention.populations(x, dev)
    actual = torch.autograd.grad(got, x, weight.float().cuda())[0]
    assert not dev.bad.item()
    torch.testing.assert_close(got.cpu(), expected.float(), rtol=1e-4, atol=4e-6)
    torch.testing.assert_close(actual.cpu(), grad.float(), rtol=2e-4, atol=1e-5)
