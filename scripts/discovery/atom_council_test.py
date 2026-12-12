"""Check normalized partitions, permutations, empty-site behavior and gradients."""

import torch

from casmi import usage
from casmi.inverse import atom_partition as kernel
from scripts.discovery.atom_council import Competition


def checks():
    torch.manual_seed(38)
    for n, k, p in ((24, 128, 128), (96, 3, 93), (112, 1, 128)):
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(3, 4, p, k, n, device="cuda", dtype=dtype, requires_grad=True)
            valid = torch.arange(n, device=x.device) < torch.randint(n, (3 * k, 1), device=x.device)
            valid[0] = False
            valid[-1] = True
            y = kernel.Partition.apply(x, valid, 32**-0.5)
            ref = kernel.reference(x, valid, 32**-0.5)
            torch.testing.assert_close(y, ref, atol=2e-6, rtol=2e-6)
            dy = torch.randn_like(y)
            a = torch.autograd.grad(y, x, dy)[0]
            b = torch.autograd.grad(ref, x, dy)[0]
            tol = 2e-6 if dtype == torch.float32 else 1e-3
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)
            assert not y[0, 0].any() and not a[0, :, :, 0].any()
    op = Competition().cuda()
    fields = torch.randn(3, 128, 128, 8, device="cuda")
    probe = torch.randn(3, 128, 4, 32, device="cuda")
    influence = torch.randn(3, 128, 4, device="cuda").softmax(1)
    scores = torch.randn(3, 128, device="cuda")
    live = scores > -0.75
    live[0] = False
    order = torch.randperm(128, device="cuda")
    plain = op(fields, probe, influence, scores, live, True)
    perm = op(fields[:, order], probe, influence, scores[:, order], live[:, order], True)
    perturbed = op(fields.masked_fill(~live[:, :, None, None], 99), probe, influence, scores, live, True)
    for a, b, c in zip(plain, perm, perturbed, strict=True):
        torch.testing.assert_close(a[:, order], b)
        torch.testing.assert_close(a[live], c[live])
        assert a.isfinite().all()


if __name__ == "__main__":
    with usage.Scope() as scope:
        checks()
    print(scope.report(), usage.process())
