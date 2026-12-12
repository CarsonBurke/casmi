import torch

from scripts.discovery.atom_origin import source_nll


def test_local_point_likelihood():
    y = torch.tensor([0, 1])
    score = torch.tensor([[[9.0, -2.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 9.0]]], requires_grad=True)
    loss = source_nll(score, y)
    # One confident peak cannot hide a wrong decision on another one.
    assert loss > 1
    loss.backward()
    assert score.grad[0, 0, 1] < -0.2
    torch.testing.assert_close(loss, source_nll(score.detach() + torch.tensor([12.0, -5.0]), y))
