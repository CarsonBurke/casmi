"""Explicit GPU fixtures, launched only inside an admitted GPU scope."""

import pytest
import torch
import torch.utils._triton  # noqa: F401 -- shared GPU fixture clears its probe cache

from casmi.inverse import poly_transfer, poly_transfer_oracle

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("length,nf", [(6, 3), (24, 128), (64, 2050), (128, 34)])
def test_register_stack(length, nf):

    # Five simultaneous leaves, then a unary chain. Another tree has nested siblings.
    parent = torch.full((3, length), -1, dtype=torch.int32)
    parent[0, :5] = 5
    parent[0, 5:-1] = torch.arange(6, length)
    parent[1, :6] = torch.tensor([2, 2, 5, 4, 5, -1])
    size = torch.tensor([length, 6, 1], dtype=torch.int32)
    count = torch.stack([p[p >= 0].bincount(minlength=length) for p in parent]).int()
    active = torch.arange(length)[None, :] < size[:, None]
    phase = torch.polar(torch.ones(23, nf), torch.randn(23, nf))
    mass = torch.randint(23, (3, length), dtype=torch.int32)
    charge = torch.randn(3, length).masked_fill(~active, -torch.inf).softmax(1)
    keep = torch.rand_like(charge)
    keep[:, 1] = 1
    keep[:, 2] = 0
    exchange = torch.randn(3, length, 3).softmax(-1)[..., :2].contiguous()
    exchange[:, 0] = 0.25
    h = torch.polar(torch.ones(nf), torch.randn(nf))
    h[0] = -1
    grad = torch.randn(3, nf, dtype=torch.complex64)

    def read(device):
        q, k, e = [x.to(device).requires_grad_() for x in (charge, keep, exchange)]
        if device == "cpu":
            v = poly_transfer_oracle.polynomial(phase[mass] * active[..., None], q, k, parent, e, h)
        else:
            args = phase.cuda(), mass.cuda(), q, k, count.cuda(), size.cuda(), e, h.cuda()
            v = poly_transfer.polynomial(*args)
            with torch.no_grad():
                torch.testing.assert_close(poly_transfer.polynomial(*args), v)
        return [x.detach().cpu() for x in (v, *torch.autograd.grad(v, (q, k, e), grad.to(device)))]

    for i, (x, y) in enumerate(zip(read("cpu"), read("cuda"), strict=True)):
        torch.testing.assert_close(x, y, atol=5e-4 if i else 1e-4, rtol=1e-5)
