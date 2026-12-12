"""Compare the device kernel to a dense oracle on ragged graphs."""

import torch

from casmi import usage
from casmi.inverse import atom_assignment as a


def check():
    torch.manual_seed(221)
    for dtype in (torch.float32, torch.bfloat16):
        for k, n, p in ((8, 24, 128), (3, 96, 93), (1, 112, 128)):
            dots = torch.randn(5, 4, p, k, n, device="cuda", dtype=dtype, requires_grad=True)
            valid = torch.arange(n, device="cuda") < torch.randint(n, (5 * k, 1), device="cuda")
            valid[0] = False
            valid[-1] = True
            grad = torch.randn_like(dots)
            y = a.Assignment.apply(dots, valid, 32**-0.5)
            ref = a.reference(dots, valid, 32**-0.5)
            got = torch.autograd.grad(y, dots, grad)[0]
            want = torch.autograd.grad(ref, dots, grad)[0]
            tol = 1e-6 if dtype == torch.float32 else 0.002
            torch.testing.assert_close(y.float(), ref, atol=tol, rtol=tol)
            torch.testing.assert_close(got, want, atol=tol, rtol=tol)
            assert not y[0, :, :, 0].any() and not got[0, :, :, 0].any()


if __name__ == "__main__":
    with usage.Scope() as scope:
        check()
    print(scope.report(), usage.process())
