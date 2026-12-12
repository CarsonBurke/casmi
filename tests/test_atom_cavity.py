import torch

from scripts.discovery.atom_cavity import Competition, alternatives


def test_excludes_only_addressed_bid():
    score = torch.tensor([[1.0, 2.0, 3.0]])
    live = torch.tensor([[True, True, False]])
    bids = torch.tensor([[[3.0, 1.0], [0.0, 0.0], [120.0, 3.0]]])
    x = alternatives(score, bids, live)
    torch.testing.assert_close(x[0, :, 0], torch.tensor([0.5, 0.5, 0.0]))
    assert x[0, 0, 1] > 0.7 and x[0, 2, 1] == 0


def test_slot_equivariance_and_gradients():
    m = Competition()
    field = torch.randn(2, 3, 5, 8, requires_grad=True)
    probe = torch.randn(2, 5, 4, 32)
    influence = torch.randn(2, 5, 4).softmax(1)
    score = torch.randn(2, 3)
    live = torch.tensor([[True, True, False], [True, True, True]])
    y = m(field, probe, influence, score, live, True)
    other = m(field.flip(1), probe, influence, score.flip(1), live.flip(1))
    torch.testing.assert_close(y[0], other[0].flip(1))
    y[0][live].sum().backward()
    assert torch.isfinite(field.grad).all() and not field.grad[~live].any()
