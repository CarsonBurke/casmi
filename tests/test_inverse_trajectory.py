from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from casmi.inverse import trajectory
from scripts.discovery import trajectory_fit as fit
from scripts.discovery.trajectory_weights import participation


class Example(SimpleNamespace):
    def __len__(self):
        return 50


def test_effective_support_and_zero_rows():
    x = Example(width=5, indices=np.array([0, 1, 2, 0, 1, 2, 3]), values=np.array([1, 1, 5, 1, 3, 5, 2]))
    w = trajectory.reliability(x, batch=5)
    counts = np.array([2, 100 / 82, 2, 1, 0])
    np.testing.assert_allclose(w, np.sqrt(counts / (1 + counts)))
    assert w[0] == w[2] and w[3] < w[1] < w[0] and w[-1] == 0
    with pytest.raises(ValueError):
        trajectory.reliability(x, 0)


def test_compaction_observations_and_publication():
    x = trajectory.Support.from_weights(np.array([0, 0.25, 0, 0.5, 0.8]), "cpu", alignment=4)
    indices = torch.tensor([[1, 4, 3, 5], [3, 5, 5, 5]])
    weights = torch.tensor([[0.5, 1.0, 0.3, 0], [0.4, 0, 0, 0]])
    model = nn.Module()
    model.mass = nn.Parameter(torch.arange(30, dtype=torch.float32).reshape(5, 6))
    start = model.mass.detach().clone()
    x.attach(model)
    assert tuple(model.mass.shape) == (4, 6)
    assert x.remap.tolist() == [4, 0, 4, 1, 2, 4]
    compressed, values = x.observations(indices, weights)
    lhs = torch.zeros((2, 5)).scatter_(1, compressed, values)[:, :4] @ model.mass
    lhs.sum().backward()
    assert model.mass.grad[-1].count_nonzero() == 0
    with torch.no_grad():
        model.mass.sub_(model.mass.grad * 0.3)
    state = model.state_dict()
    reset = torch.zeros((2, 5)).scatter_(1, compressed, values)[:, :4] @ model.mass
    rhs = torch.zeros((2, 6)).scatter_(1, indices, weights)[:, :5] @ state["mass"]
    torch.testing.assert_close(reset, rhs)
    assert state["mass"].shape == start.shape
    assert state["mass"][[0, 2]].count_nonzero() == 0
    assert not torch.equal(start, state["mass"])


@pytest.mark.parametrize("shape", [(5, 7), (7, 5), (6, 6)])
def test_polar_maps_tall_and_wide(shape):
    g = torch.arange(2 * shape[0] * shape[1], dtype=torch.float64).view(2, *shape).sin()
    p = trajectory.polar(g)
    assert torch.equal(trajectory.polar(torch.zeros_like(g)), torch.zeros_like(g))
    torch.testing.assert_close(p, trajectory.polar(g.mT).mT)
    assert torch.isfinite(p).all() and (p * g).sum() > 0


def test_banked_direction_and_aliased_gradients():
    ps = [nn.Parameter(torch.randn(7, 5)) for _ in range(2)]
    bank = trajectory.Bank(ps, 8)
    before = bank.weight.clone()
    grad = torch.randn_like(before)
    bank.grad.copy_(grad)
    bank.step(torch.tensor(0.0025), 0.025)
    torch.testing.assert_close(bank.fast, grad * 0.15)
    torch.testing.assert_close(bank.slow, grad / 8)
    torch.testing.assert_close(torch.stack(ps), bank.weight)
    assert (grad * (before - bank.weight)).sum() > 0
    ps[0].grad = None
    with pytest.raises(RuntimeError):
        bank.step(torch.tensor(0.005), 0.025)


def test_shared_support_and_rank_identity():
    with torch.device("meta"):
        model = fit.make("joint")
        assert sum(p.numel() for p in model.parameters()) == 99640320
        assert model.mass.shape == (65536, 1024)
    with pytest.raises(ValueError):
        fit.make("unknown")
    a = np.arange(24).reshape(8, 3)
    b = np.sin(np.arange(21)).reshape(3, 7)
    singular = np.linalg.svd(a @ b, compute_uv=False)
    assert participation(a.T @ a, b @ b.T) == pytest.approx((singular**2).sum() ** 2 / (singular**4).sum())
