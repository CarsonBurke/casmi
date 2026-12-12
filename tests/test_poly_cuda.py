"""Explicit GPU fixtures, launched only inside an admitted GPU scope."""

import pytest
import torch
import torch.utils._triton  # noqa: F401 -- shared GPU fixture clears its probe cache

from casmi.inverse import poly_cuda, poly_oracle

pytestmark = pytest.mark.gpu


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


@pytest.mark.parametrize("length,nf", [(6, 3), (24, 128), (64, 2050), (128, 34)])
def test_register_stack(length, nf):
    from casmi.inverse import poly_stack

    # Five simultaneous leaves, then a unary chain. Another tree has nested siblings.
    parent = torch.full((3, length), -1, dtype=torch.int32)
    parent[0, :5] = 5
    parent[0, 5:-1] = torch.arange(6, length)
    parent[1, :6] = torch.tensor([2, 2, 5, 4, 5, -1])
    size = torch.tensor([length, 6, 1], dtype=torch.int32)
    count = torch.stack([p[p >= 0].bincount(minlength=length) for p in parent]).int()
    active = torch.arange(length)[None, :] < size[:, None]
    phase = torch.polar(active[:, :, None].float().expand(-1, -1, nf), torch.randn(3, length, nf))
    phase[:, 0, 0] = -1
    charge = torch.randn(3, length).masked_fill(~active, -torch.inf).softmax(1)
    keep = torch.rand_like(charge)
    keep[:, 0] = 0.5
    keep[:, 1] = 1
    keep[:, 2] = 0
    theta = [x.cuda().requires_grad_() for x in (phase, charge, keep)]
    parent = parent.cuda()
    grad = torch.randn(3, nf, dtype=torch.complex64, device="cuda")

    def read(fn, *args):
        y = fn(*theta, parent, *args)
        return y, *torch.autograd.grad(y, theta, grad)

    a = read(poly_cuda.polynomial)
    b = read(poly_stack.polynomial, count.cuda(), size.cuda())
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, atol=5e-4, rtol=1e-5)
