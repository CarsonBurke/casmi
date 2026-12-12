import torch

from casmi.inverse.ion_transport import ReactionGraph, Transport, decision, propagate


def test_translation_and_multihead():
    probe = torch.randn(2, 8, 4, 32)
    # Integer multiples keep relative mass exact at a common offset.
    mass = torch.arange(8)[None, :, None].expand(2, 8, 2).float()
    net = ReactionGraph().double()
    probe = probe.double()
    graph = net(probe, mass.double())
    torch.testing.assert_close(graph, net(probe, mass.double() + 72))
    x = torch.randn(2, 5, 8, 32)
    expected = torch.einsum("bhij,bkjhc->bkihc", graph.float(), x.unflatten(-1, (4, 8)))
    torch.testing.assert_close(propagate(graph.float(), x), expected.flatten(-2))


def test_permute_and_mask():
    net = Transport()
    field = torch.randn(2, 5, 7, 8, requires_grad=True)
    probe = torch.randn(2, 7, 4, 32)
    query = torch.randn(2, 7, 4)
    influence = torch.randn(2, 7, 4).softmax(1)
    score = torch.randn(2, 5)
    live = torch.tensor([[True, False, True, True, False], [False] * 5])
    out = torch.stack(net(field, probe, query, influence, score, live, True))
    ix = torch.tensor([2, 0, 3])
    small = torch.stack(
        net(
            field[:, ix].flip(2),
            probe.flip(1),
            query.flip(1),
            influence.flip(1),
            score[:, ix],
            live[:, ix],
            True,
        )
    )
    torch.testing.assert_close(out[:, :, ix], small)
    out[0, 0, ix].sum().backward()
    assert torch.isfinite(field.grad).all() and not field.grad[~live].any()
    assert net.graph.project.weight.grad.abs().sum() > 0


def test_outside_option():
    valid = torch.tensor([[True, True, False], [False] * 3])
    z = decision(torch.ones(2, 3), valid, torch.ones(2))
    torch.testing.assert_close(z.softmax(1)[:, -1], torch.tensor([0.5, 1.0]))
