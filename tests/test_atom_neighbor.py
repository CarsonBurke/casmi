import torch

from casmi.inverse.atom_quadrature import Peaks
from scripts.discovery.atom_neighbor import translate


def test_inverse_and_domain():
    m = torch.tensor([[70.0, 31.0, 150.0, 80.0]])
    c = torch.zeros(1, 4, 16)
    c[..., 4] = 0.32
    c[..., 5] = torch.tensor([0.5, 0.5, -0.5, 1.0])
    p = Peaks(m, 160 - m, torch.ones_like(m), c)
    shift = torch.tensor([[14.0, -14.0, 14.0, 14.0]])
    pair, valid = translate(p, shift)
    assert valid.tolist() == [[True, False, False, False]]
    other = Peaks(*(x[:, 4:] for x in pair))
    assert torch.equal(other.mz + other.loss, m + p.loss)
    assert torch.equal(other.mz, torch.tensor([[84.0, 31.0, 150.0, 80.0]]))
    back, keep = translate(other, -shift)
    assert keep[0, 0] and back.mz[0, 4] == 70.0
    assert torch.equal(other.context[..., :2], c[..., :2])
