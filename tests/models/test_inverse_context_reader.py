"""Candidate-set, orientation, support and learning invariants."""

import pytest
import torch

from casmi.inverse import context_reader as model
from casmi.inverse.cleavage_pack import Batch


def example():
    cut = torch.zeros(3, 24, dtype=torch.uint8)
    hit = torch.zeros(4, 8, dtype=torch.uint8)
    hit[:, :3] = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 0, 0], [0, 0, 0]])
    cut[:, 0:2] = torch.tensor([[1, 0], [1, 2], [0, 1]])
    b = Batch(
        cut,
        cut,
        cut.new_zeros(3, 2, 4),
        torch.tensor([0, 0, 1], dtype=torch.int32),
        torch.ones(3, dtype=torch.bool),
        hit,
        torch.tensor([0, 1, 2, 0], dtype=torch.int32),
        torch.arange(4) < 3,
        torch.tensor(False),
    )
    graph = torch.arange(18).view(3, 3, 2).short()
    return b, model.endpoints(b, torch.tensor([[2, 1]]), graph)


def test_orientation_and_owner_indices():
    b, codes = example()
    assert codes[..., 0].tolist() == [[14, 12], [14, 16], [6, 8]]
    assert model.coverage(b, (1, 2), 3).tolist() == [[[False, True, False], [True, False, False]]]


def test_proper_within_class_likelihood_ignores_other_classes():
    z = torch.tensor([[1.0, -1.0, 5.0], [1.0, 4.0, 6.0], [-torch.inf, 1.0, 2.0]], requires_grad=True)
    x = torch.tensor([[[1], [1], [0]], [[1], [0], [0]], [[0], [0], [1]]], dtype=torch.bool)
    target = torch.tensor([1, 0, 3])
    loss = model.class_loss(z, x, target, torch.ones(3, dtype=torch.bool))
    torch.testing.assert_close(loss, -z[0, :2].log_softmax(0)[1])
    loss.backward()
    assert not z.grad[1:].any() and not z.grad[:, 2].any()
    assert torch.isfinite(z.grad).all()


def test_conservation_monotone_no_anti_reference():
    layer = model.Conservation()
    x = torch.rand(5, 7, model.CHANNELS, requires_grad=True)
    layer(x).sum().backward()
    assert (x.grad > 0).all()
    assert not layer(torch.zeros_like(x)).any()
    with torch.no_grad():
        layer.raw.normal_()
    assert (layer(x + 0.1) >= layer(x)).all()


@pytest.mark.parametrize("arm", model.ARMS)
def test_endpoint_hidden_and_message_gradient(arm):
    torch.manual_seed(19)
    net = model.Reader(arm)
    b, codes = example()
    features = torch.randn(3, 2, 32)
    marks = torch.randn(4, 32)
    inputs = (b, features, marks, torch.ones(1), 2, 3)
    support = torch.rand(1, 2, model.CHANNELS)
    outcome = net(inputs, codes, support)
    torch.testing.assert_close(outcome, sum(net.components(inputs, codes, support, retain=False)))
    outcome.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    if net.neighborhood is not None:
        assert net.neighborhood.codebook.grad.abs().sum() > 0
        with torch.no_grad():
            net.neighborhood.codebook.normal_()
        assert not torch.allclose(outcome, net(inputs, codes, support))
    h = b.hit.clone()
    h[:, 2] = 1 - h[:, 2]
    reversed_inputs = (b._replace(hit=h), features.flip(1), *inputs[2:])
    torch.testing.assert_close(net(inputs, codes, support), net(reversed_inputs, codes.flip(1), support))
