import pytest
import torch

from casmi.inverse import cluster_oracle, cluster_program


@pytest.mark.parametrize(
    "pairs",
    ["", "01", "01 12 20", "01 10 12 23 13", "01 02 12 13 23 03", "01 12 23 34 04 14 13", "01 23 45 35 34"],
)
def test_elimination(pairs):
    edges = [tuple(map(int, x)) for x in pairs.split()]
    n = 1 + max((max(e) for e in edges), default=0)
    src, dst = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T
    phase = torch.polar(torch.ones(n, 29, dtype=torch.double), torch.randn(n, 29, dtype=torch.double))
    h = torch.polar(torch.ones(29, dtype=torch.double), torch.randn(29, dtype=torch.double))
    charge = torch.randn(n, dtype=torch.double).softmax(0).requires_grad_()
    keep = torch.rand(len(edges), dtype=torch.double, requires_grad=True)
    rate = torch.randn(len(edges), 3, dtype=torch.double).softmax(-1)[:, :2].requires_grad_()
    grad = torch.randn(29, dtype=torch.complex128)

    def read(y):
        return y, *torch.autograd.grad(y, (charge, keep, rate), grad)

    expected = read(cluster_oracle.polynomial(phase, charge, keep, src, dst, rate, h))
    for order in (torch.arange(n), torch.arange(n).flip(0), torch.randperm(n)):
        _, code = cluster_program.build([0, n], [0, len(edges)], src, dst, order)
        y = cluster_program.replay(code, phase, charge, keep, rate, h)
        for a, b in zip(read(y), expected, strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_invalid_order():
    with pytest.raises(ValueError):
        cluster_program.build([0, 2], [0, 1], [0], [1], [1, 1])
