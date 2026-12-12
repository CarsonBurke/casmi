"""Explicit GPU fixtures, launched only inside an admitted GPU scope."""

import os

import pytest
import torch

from casmi.inverse import poly_cuda, poly_oracle

pytestmark = pytest.mark.skipif(os.getenv("CASMI_TEST_POLY_GPU") != "1", reason="requires admitted GPU")


@pytest.mark.parametrize(("length", "nf"), [(1, 1), (6, 39), (24, 128), (32, 67), (96, 65), (128, 55)])
def test_complex_forest(length, nf):
    nodes = torch.arange(length)
    tree = length - 1 - ((length - 1 - nodes) - 1) // 2
    tree[-1] = -1
    parent = torch.stack(
        [tree, torch.where(nodes + 1 < length, nodes + 1, -1), torch.full_like(tree, -1)]
    ).int()
    phase = torch.polar(torch.ones(3, length, nf), torch.randn(3, length, nf))
    charge = torch.randn(3, length).softmax(1)
    keep = torch.rand_like(charge)
    keep[:, 0] = 0.5
    phase[:, 0, 0] = -1
    phase[-1, -1] = 0
    charge[-1, -1] = 0
    grad = torch.randn(3, nf, dtype=torch.complex64)

    def read(fn, device):
        args = [x.to(device).requires_grad_() for x in (phase, charge, keep)]
        out = fn(*args, parent.to(device))
        deriv = torch.autograd.grad(out, args, grad.to(device))
        return [x.detach().cpu() for x in (out, *deriv)]

    expected = read(poly_oracle.polynomial, "cpu")
    actual = read(poly_cuda.polynomial, "cuda")
    for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
        torch.testing.assert_close(x, y, atol=5e-4 if i else 1e-4, rtol=1e-5)
    with torch.no_grad():
        only = poly_cuda.polynomial(*(x.cuda() for x in (phase, charge, keep, parent)))
        torch.testing.assert_close(only.cpu(), actual[0], atol=0, rtol=0)
