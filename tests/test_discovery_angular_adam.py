"""Preserve the 40314 update on the factor reader and support additional graph maps."""

import copy

import numpy as np
import pytest
import torch

from casmi.inverse import angular_adam as recipe
from casmi.inverse import cooperative_cleavage
from scripts.discovery import cleavage_dynamics_fit as fit


def test_reproduces_measured_trajectory():
    assert np.array_equal(recipe.learning_rates(2216), fit.rates("angular", (4, 554)).ravel())
    a = fit.make("angular")
    b = copy.deepcopy(a)
    lr = torch.tensor(0.0)
    first = recipe.AngularAdamW(a, lr)
    maps = recipe.dynamics.ChemicalMaps(b)
    ref = torch.optim.AdamW(b.parameters(), lr=lr, fused=True, betas=(0.9, 0.98), weight_decay=0.025)
    for i, rate in enumerate([0.0001, 0.0025, 0.00025]):
        lr.fill_(rate)
        first.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            p.grad = torch.randn_like(p) if i != 0 else torch.zeros_like(p)
            q.grad = p.grad.clone()
        first.step()
        maps.step(ref, lr)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(p, q)
            assert torch.equal(first.state[p]["exp_avg"], ref.state[q]["exp_avg"])
            assert torch.equal(first.state[p]["exp_avg_sq"], ref.state[q]["exp_avg_sq"])
            assert first.state[p]["step"] == i + 1


@pytest.mark.parametrize("arm", ["geometry", "like"])
def test_angular_geometry(arm):
    net = cooperative_cleavage.Reader(arm)
    rate = torch.tensor(0.0025)
    op = recipe.AngularAdamW(net, rate)
    assert len(op.maps.before) == len(recipe.GEOMETRY)
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    net.graph.label.weight.grad = None
    with pytest.raises(RuntimeError):
        op.step()
    assert not op.state
    net.graph.label.weight.grad = torch.zeros_like(net.graph.label.weight)
    op.step()
    decayed = op.maps.before * (1 - rate * 0.025)
    torch.testing.assert_close(
        (op.maps.snapshot() - decayed).norm(dim=(1, 2)),
        (op.maps.after - decayed).norm(dim=(1, 2)),
        atol=1e-6,
        rtol=1e-5,
    )
    assert op.state[net.arc.weight]["step"] == 1
    assert len(recipe.AngularAdamW(net, rate, groups=recipe.FACTOR).maps.before) == len(recipe.FACTOR)
    with pytest.raises(ValueError, match="repeated"):
        recipe.AngularAdamW(net, rate, groups=(*recipe.GEOMETRY, ("root",)))
