import torch

from casmi.models.inverse.atom_quadrature import Peaks
from casmi.models.inverse.ion_prism import Decoder, coordinates


def grids(precursor=5):
    mz = torch.arange(64).float()[None] / 8
    context = torch.zeros(1, 64, 16)
    context[..., 4] = precursor / 500
    return Peaks(mz, precursor - mz, torch.zeros_like(mz, dtype=torch.long), context)


def test_reflected_ticks():
    p = grids()
    c = coordinates(p, 8, 8)
    reverse = coordinates(p._replace(mz=p.loss), 8, 8)
    for x, y in zip(c[1:3], reverse[1:3], strict=True):
        torch.testing.assert_close(x, y.flip(-1))
    wrapped = coordinates(p._replace(mz=p.mz + 8), 8, 8)
    torch.testing.assert_close(wrapped, c)
    p.context[..., [2, 3, 6, 10, 11, 12, 14]] = torch.randn(1, 64, 7)
    torch.testing.assert_close(c, coordinates(p, 8, 8))


def test_normalized():
    c = coordinates(grids(5.375), 8, 8)
    model = Decoder(16, blocks=2, span=4, ticks=8)
    graph = torch.randn(1, 16, requires_grad=True)
    sites = torch.randn(1, 3, 16, requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    out = model(graph, sites, valid, torch.zeros(1, 64, 16), c.nominal, c.defect)
    torch.testing.assert_close(out.joint().exp().sum(), torch.tensor(1.0))
    torch.testing.assert_close((out.coarse + out.fine).exp().sum(1), torch.ones(1, 2))
    (-out.joint().mean()).backward()
    assert torch.isfinite(graph.grad).all() and graph.grad.abs().sum() > 0
    assert sites.grad[:, :2].abs().sum() > 0 and sites.grad[:, 2].abs().sum() == 0
