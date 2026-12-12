"""Check charge, exchange and edge VJPs on heterogeneous cyclic batches."""

import numpy as np
import pytest
import torch
import torch.utils._triton  # noqa: F401

from casmi.inverse import cluster_cuda, cluster_oracle, cluster_program

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("nf", [1, 33, 128, 2050])
def test_program(nf):
    src = torch.tensor([0, 0, 0, 1, 1, 2, 0, 1, 1])
    dst = torch.tensor([1, 2, 3, 2, 3, 3, 1, 2, 0])
    a = [0, 4, 7, 8]
    e = [0, 6, 9, 9]
    off, raw = cluster_program.build(a, e, src, dst, [3, 0, 2, 1, 1, 2, 0, 0])
    words, stat = cluster_program.pack(off, raw)
    ranges = torch.from_numpy(np.stack((off[:-1], off[1:]), axis=1)).cuda()
    schedule = cluster_cuda.Schedule(
        torch.from_numpy(words.view(np.int64)).cuda(), ranges, *map(int, stat.max(0))
    )
    mass = torch.randint(12, (3, 5), dtype=torch.int32)
    phase = torch.polar(torch.ones(12, nf), torch.randn(12, nf))
    h = torch.polar(torch.ones(nf), torch.randn(nf))
    h[0] = -1
    q = torch.rand(3, 5)
    for i, n in enumerate(np.diff(a)):
        q[i, n:] = 0
        q[i] /= q[i].sum()
    k = torch.rand(3, 10)
    k[0, :2] = torch.tensor([0.0, 1.0])
    r = torch.randn(3, 10, 3).softmax(-1)[..., :2].contiguous()
    r[:, 0] = 0.25
    grad = torch.randn(3, nf, dtype=torch.complex64)

    def run(device):
        variables = [x.to(device).requires_grad_() for x in (q, k, r)]
        if device == "cpu":
            p, w, t = variables
            out = []
            for i, (n, m) in enumerate(zip(np.diff(a), np.diff(e), strict=True)):
                sl = slice(e[i], e[i + 1])
                out.append(
                    cluster_oracle.polynomial(
                        phase[mass[i, :n]], p[i, :n], w[i, :m], src[sl], dst[sl], t[i, :m], h
                    )
                )
            y = torch.stack(out)
        else:
            args = schedule, phase.cuda(), mass.cuda(), *variables, h.cuda()
            y = cluster_cuda.polynomial(*args)
            with torch.no_grad():
                torch.testing.assert_close(cluster_cuda.polynomial(*args), y)
        return [z.detach().cpu() for z in (y, *torch.autograd.grad(y, variables, grad.to(device)))]

    for i, (x, y) in enumerate(zip(run("cpu"), run("cuda"), strict=True)):
        torch.testing.assert_close(x, y, atol=5e-4 if i else 1e-4, rtol=1e-5)
