import pytest
import torch

from casmi.models.inverse import ion_hazard
from casmi.models.inverse import predictive_ion as m


@pytest.mark.parametrize("sign", [-1, 1])
def test_innovation(sign):
    g = torch.tensor([[1, 1, 1, 2, 3, 3]])
    same = g[:, :, None] == g[:, None, :]
    z = torch.tensor([[2.0, -7.0, 1.0, 0.2, 1.0, 2.0]])
    h = torch.randn(1, 6, 4)
    p = z[:, None].masked_fill(~same, -torch.inf).softmax(-1)
    d, movement, discrepancy = m.innovation(p, h, sign)
    for tag in g.unique():
        keep = g[0] == tag
        old = z[0, keep, None].log_softmax(0)
        new = (z[0, keep, None] + sign * h[0, keep]).log_softmax(0)
        torch.testing.assert_close(d[0, keep], sign * (new - old))
        delta = new.exp() - old.exp()
        torch.testing.assert_close(movement[0, keep], delta)
        torch.testing.assert_close(discrepancy[0, keep], (delta * (new - old)).sum(0).expand_as(delta))


def test_factors_sum_to_old_physics():
    mass = torch.rand(4, 7, 9)
    area = torch.rand(4, 7)
    weight = torch.rand(4, 9)
    scans = torch.arange(4)
    h = m.contributions(mass, area, weight, scans)
    torch.testing.assert_close(h.sum(-1), ion_hazard.conditional(mass, area, weight, scans))


def test_separate_gradients_and_padding():
    net = m.Reader("shared")
    groups = torch.tensor([[0, 0, 1, -1]])
    parts = torch.randn(8, 1, 4, requires_grad=True)
    inputs = (
        torch.tensor([[0.0, 1.0, 2.0, -torch.inf]]),
        torch.randn(1, 4),
        parts,
        groups,
        torch.zeros(1, 4, 7, dtype=torch.uint8),
        torch.randn(1, 4, 24),
        torch.randn(1, 4),
        torch.rand(1, 5, 10),
        torch.rand(1, 5, 48),
    )
    result = net.rank_all(*inputs)
    for name in m.POLICIES:
        torch.testing.assert_close(result[name], result["scalar"])
        assert torch.isneginf(result[name][0, -1])
        result[name][0, 0].backward(retain_graph=True)
        assert net.overlap.grad is None and parts.grad is None
        assert (net.head[-1].weight.grad is not None) == (name == "list")
        for k, module in net.sensors.items():
            gradient = module[-1].weight.grad
            assert (gradient is not None and bool(gradient.any())) == (name == k)
        net.zero_grad(set_to_none=True)
