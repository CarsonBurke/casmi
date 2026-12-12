"""Exponential-clock eligibility and training-only boundaries."""

from types import SimpleNamespace

import torch

from scripts.discovery import atom_dynamic_issue as issue
from scripts.discovery import atom_horizon as model


def test_capped_graph_batches_and_scope():
    assert issue.roster(model) == ("history", "prospective", "w1")
    assert issue.roster(model.twin) == issue.source.PANELS
    for width in model.supply.WIDTHS:
        n = model.chunks(width)
        assert n * width <= 4096 and model.base.BATCH % n == 0


def test_exchange_correction_and_padding():
    vector = torch.eye(2)
    z = SimpleNamespace(vector=vector.repeat_interleave(3, 0))
    s = SimpleNamespace(vector=vector)
    net = SimpleNamespace(d=2, decode=lambda x: x, background=torch.zeros(2))
    logits = torch.tensor([[1.0, 0.0, 7.0], [2.0, 9.0, 9.0]], requires_grad=True)
    slots = torch.tensor([[2, 0, -1], [5, -1, -1]])
    offset = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    losses = model.conditional_loss(
        net, z, s, (logits,) * 3, slots, offset, torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)
    )
    torch.testing.assert_close(losses[:3], torch.full((3,), 0.5 * torch.log(torch.tensor(2.0)).item()))
    losses[2].backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.25, 0.0], [0.0, 0.0, 0.0]]))
