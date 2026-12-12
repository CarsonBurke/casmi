import numpy as np
import pytest
import torch
from torch import nn

from casmi.inverse import refit
from casmi.inverse import trajectory_tied as model
from scripts.discovery.trajectory_tied_census import audit


def tuples():
    ions = torch.zeros(3, 5, 16)
    ions[:, :3, 0] = torch.tensor([101.012, 101.032, 100.2])
    ions[:, :3, 1] = 301.113 - ions[:, :3, 0]
    ions[:, :3, 3] = torch.tensor([0.4, 0.4, 0.2])
    ions[:, :3, 7] = 1
    ions[:, :3, 8] = 1
    ions[:, :3, 10] = torch.tensor([10.0, 50.0, 30.0])
    return ions


def test_energy_mass_joint_is_visible_even_with_matching_marginals():
    v = tuples()
    v[1, :2, 10] = v[1, :2, 10].flip(0)
    v[2, :2, 1] = v[2, :2, 1].flip(0)
    x = model.ion_moments(v)
    assert x.shape == (3, refit.WIDTH)
    assert torch.equal(x, model.ion_moments(v.flip(1)))
    torch.testing.assert_close(x.norm(dim=1), torch.ones(3))
    assert (x[0] - x[1]).norm() > 0.05
    assert (x[0] - x[2]).norm() > 0.05
    # Padded ions never contribute, whatever the other columns contain.
    v[:, -1, 1:] = 0.5
    assert torch.equal(x, model.ion_moments(v))


def test_fine_phase_survives_above_old_mass_cutoffs():
    v = tuples()
    v[:, :3, 0] += 501
    v[1, 0, 0] += 0.005
    v[2, 0, 0] += 0.010
    x = model.ion_moments(v)
    assert (x[0] - x[1]).norm() > 0.08
    assert (x[0] - x[2]).norm() > 0.08


def test_no_self_signal_bound_and_exact_public_linear_map():
    x = torch.tensor([[2.0, 0], [1, 2], [1, 1], [1, -3], [0, 2], [0, 3]])
    groups = torch.tensor([4, 4, 4, 4, 5, 5])
    fold = torch.tensor([1, 0, 1, 0, 2, 2])
    target = torch.tensor([[0.0, 1], [1, 0], [0, 2], [3, -1], [-1, 0], [1, 1]])
    rows = [torch.nonzero(fold == k).flatten() for k in range(3)]
    y = [model.centered(target[r], groups[r]) for r in rows]
    codes, public = model.crossfit(rows, y, x.__getitem__, width=2, chunk=1)
    centered = torch.empty_like(target)
    for r, z in zip(rows, y, strict=True):
        centered[r] = z
    expected = x.T @ centered / (1.0 + x.square().sum(0)[:, None])
    torch.testing.assert_close(public, expected)
    for i in range(len(x)):
        use = fold != fold[i]
        pred = x[use].T @ centered[use] / (1 + x[use].square().sum(0)[:, None])
        torch.testing.assert_close(codes[i], model.apply(x[i : i + 1], pred)[0])
    assert (codes.norm(dim=1) < 0.5).all()
    y[0].mul_(300)
    changed, other = model.crossfit(rows, y, x.__getitem__, width=2, chunk=1)
    assert torch.equal(changed[rows[0]], codes[rows[0]])
    assert not torch.equal(other, public)
    with pytest.raises(ValueError, match="overlapping"):
        model.crossfit([rows[1], rows[1]], y[:2], x.__getitem__, width=2)


def test_centering_independent_of_composition_offset():
    g = torch.tensor([3, 0, 3, 5, 7, 0])
    t = torch.arange(6 * 4).view(6, 4).float()
    y = model.centered(t, g)
    assert torch.equal(y, model.centered(t + 100 * g[:, None], g))
    assert torch.equal(y[3:5], torch.zeros_like(y[3:5]))
    assert torch.equal(y[0], -y[2])


@pytest.mark.parametrize("arm", model.ARMS)
def test_extended_zero_rows_preserve_full_signal_and_isolate_gradients(arm):
    ids = torch.tensor([[2, 2233, refit.WIDTH], [4, 7, 60]])
    weights = torch.tensor([[0.5, 0.5, 0], [0.3, 0.5, 1.0]])
    net = nn.Module()
    net.mass = nn.Parameter(torch.arange(refit.WIDTH * 3).view(refit.WIDTH, 3).float())
    old = refit.Inverse.project(net, ids, weights)
    with torch.device("meta"):
        basis = torch.empty(2, refit.WIDTH, model.RANK, dtype=torch.bfloat16)
    model.extend_model(net, basis)
    index, x = model.extend_input(ids, weights, torch.ones(2, 2, model.RANK), arm)
    assert index[0, 2] == model.WIDTH
    new = refit.Inverse.project(net, index, x)
    torch.testing.assert_close(old, new)
    new.sum().backward()
    grad = net.mass.grad[refit.WIDTH :].reshape(2, -1)
    assert tuple(grad.any(1).tolist()) == model.active(arm)


def test_census_counts_collisions_and_support():
    v = np.zeros((2, 4, 16), dtype=np.float32)
    v[0, :2, 0] = 701.01, 701.03
    v[1, 0, 0] = 701.05 - 0.001
    v[:, :, 1] = 71
    x = audit(v, np.array([0, 1, 1]), np.array([27010]), np.array([1, 0]))
    assert x[:, 0].tolist() == [2, 1]
    assert x[:, 1].tolist() == [0, 1]
    assert x[:, 4].tolist() == [1, 0]
    assert x[:, 7].tolist() == [1, 2]
