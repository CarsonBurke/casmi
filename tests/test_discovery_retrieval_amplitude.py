import torch

from scripts.discovery.retrieval_amplitude import Duplex, compress


def test_compressed_preserves_power_and_zeros():
    x = torch.tensor([[0.0, 0.04, 0.01, 1], [0, 0, 0, 0]])
    y = compress(x)
    torch.testing.assert_close(x.square().sum(1), y.square().sum(1))
    assert torch.equal(x == 0, y == 0)
    assert y[0, 2] > x[0, 2]


def test_duplex_projection_and_gradient():
    model = Duplex(width=9, spectral=6, hidden=8, channels=(4,))
    idx = torch.tensor([[0, 3, 4, 9], [1, 6, 9, 9]])
    w = torch.tensor([[0.6, 0.8, 0.2, 0], [0.3, 0.02, 0, 0]])
    projected = model.project(idx, w)

    def dense(v):
        return v.new_zeros((2, 10)).scatter_(1, idx, v)[:, :9]

    literal = torch.cat((dense(w) @ model.mass[:, :3], dense(compress(w)) @ model.mass[:, 3:]), dim=1)
    torch.testing.assert_close(projected, literal)
    gradients = [torch.autograd.grad(y.square().sum(), model.mass)[0] for y in (literal, projected)]
    torch.testing.assert_close(*gradients)
