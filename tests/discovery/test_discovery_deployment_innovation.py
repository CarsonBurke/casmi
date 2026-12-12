"""The mixed deployment objectives use identical proposals and differ only in their loss."""

import pytest
import torch
from torch.nn import functional as F

from scripts.discovery import deployment_innovation as train


@pytest.mark.parametrize("arm", ["dual", "scalar"])
def test_posteriors_and_gradients(arm):
    delta = torch.tensor([[0.2, 0.8, 2.5], [2.0, -1.5, 1.6], [2.5, 0.1, 0.9]], requires_grad=True)
    offset = torch.tensor([[3.1, -1.0, -torch.inf], [-0.7, 3.2, 1.0], [0.0, -1.0, -3.0]], requires_grad=True)
    targets = torch.tensor([1, 3, 2])
    totals = train.objective(arm, delta + offset, delta, targets, torch.tensor([True, True, False]))
    v = F.cross_entropy((delta + offset)[:1, :2], targets[:1])
    w = F.cross_entropy(delta[:1, :2], targets[:1])
    expected = 0.5 * (v + w) if arm == "dual" else v
    torch.testing.assert_close(totals[0], expected)
    torch.testing.assert_close(totals[1], w)
    assert totals[2:].tolist() == [0, 1]
    x = torch.autograd.grad(totals[0], (delta, offset), retain_graph=True)
    y = torch.autograd.grad(expected, (delta, offset))
    torch.testing.assert_close(x, y)
    for t in x:
        assert not t[1:].any() and not t[0, 2]


def test_signed_configuration_identity():
    # No production data. The source signature must round-trip through JSON.
    import json

    cfg = train.binding()
    assert json.loads(json.dumps(cfg)) == cfg
    assert cfg["deployment_only"] and not cfg["allow_evaluation"]
    assert cfg["affected_by_contact"] and not cfg["allow_promotion"]
    with pytest.raises(ValueError):
        train.make("test")
