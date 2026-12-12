import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_inverse_path_reader import fixture

from casmi.inverse import product_power as power
from casmi.inverse import yield_reader
from scripts.discovery import product_power_fit as fit


def acquired():
    x = torch.zeros(1, 8, 16)
    x[0, :7, 0] = torch.tensor([45, 63, 47, 101, 104, 107, 399])
    x[0, :7, 2] = 400
    x[0, :, 1] = x[0, :, 2] - x[0, :, 0]
    x[0, :, 3] = torch.tensor([0.12, 0.13, 0.17, 0.22, 0.12, 0.3, 0.03, 0])
    x[0, :, 5] = torch.tensor([72, 125, 72, 72, 72, 125, 72, 0])
    return x, torch.tensor([203.0])


def test_scanwise_closed_form_and_gradients():
    x, s = acquired()
    changes = torch.tensor(
        [[[-0.1, 0.2, 0.3, -0.2, 0.04, 0.0, 9.0, 1.0], [0.0, 0.0, -0.3, 0.0, 0.0, 0.4, 1.0, 1.0]]],
        requires_grad=True,
    )
    terms = power.Allocation(x, s, controls=True)
    score, centered, rotated = terms.score(changes, controls=True)
    shifted = x[0, [2, 1, 0, 4, 3, 5, 6, 7], 3]
    expected, control, uniform = (torch.zeros_like(score) for _ in range(3))
    for members in ([0, 2, 3, 4], [1, 5]):
        p = 1 + changes[:, :, members]
        p = (len(members) * p / p.sum(2, keepdim=True)).log() * math.sqrt(len(members) / 203)
        for row, amount in ((expected, x[0, :, 3]), (control, shifted), (uniform, torch.ones(8))):
            q = amount[members].sqrt()
            row += (p * q / q.sum()).sum(2)
    torch.testing.assert_close(score, expected)
    torch.testing.assert_close(centered, expected - uniform)
    torch.testing.assert_close(rotated, control)
    torch.testing.assert_close(
        torch.autograd.grad(score.sum(), changes), torch.autograd.grad(expected.sum(), changes)
    )


def test_empty_and_singleton_scans_and_unmatched_yields():
    x, s = acquired()
    x[..., 5] = torch.arange(8)
    changes = torch.randn((1, 4, 8)).tanh().requires_grad_(True)
    z = power.Allocation(x, s).score(changes)
    assert z.count_nonzero() == 0
    z.sum().backward()
    assert changes.grad.count_nonzero() == 0
    x, s = acquired()
    assert not power.Allocation(x, s).score(torch.zeros_like(changes)).any()
    x[..., 3] = 0
    assert not power.Allocation(x, s).score(changes).any()


def test_invariance_to_observation_order_and_within_scan_scale():
    x, s = acquired()
    changes = torch.randn((1, 4, 8)).tanh()
    original = power.Allocation(x, s, controls=True).score(changes, controls=True)
    perm = torch.tensor([2, 5, 1, 0, 4, 3, 7, 6])
    x[..., 3] *= torch.where(x[..., 5] == 72, 1e-5, 12)
    x[..., 5] = 125 - x[..., 5]
    other = power.Allocation(x[:, perm], s, controls=True).score(changes[:, :, perm], controls=True)
    torch.testing.assert_close(original, other)


def test_detached_rate_posterior_sums_competing_routes():
    theta = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        theta.weight.fill_(1)
    weight = torch.tensor([0.3, 0.7, 0.5], requires_grad=True)
    source = torch.tensor([[0.3], [0.2], [-0.2]], requires_grad=True)
    out = power.yield_change(theta, source, weight, torch.tensor([1, 1, 2]), 4)
    forced = (3 * (source[:, 0] / 3).tanh()).expm1() * weight.detach()
    torch.testing.assert_close(
        out, torch.stack((out.new_zeros(()), forced[:2].sum(), forced[2], out.new_zeros(())))
    )
    out.sum().backward()
    assert weight.grad is None and theta.weight.grad is not None
    assert (source.grad > 0).all()


@pytest.mark.parametrize("arm", power.ARMS)
def test_erasure_and_old_reference_parity_and_all_gradients(arm):
    args = fixture()
    x = args[1]
    neighbors = yield_reader.cache(x)
    deleted = power.erase(*args, neighbors)
    old = yield_reader.Reader("repeat")
    net = power.Reader(arm)
    old.load_state_dict({k: v for k, v in net.state_dict().items() if k in old.state_dict()})
    expected = old(*deleted)
    actual = net(*args, neighbors)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    if arm != "erased":
        assert net.single.weight.grad.abs().max() > 0 and net.pair.weight.grad.abs().max() > 0
    before = net.fields(*deleted)
    x[..., 3:5] *= 1e5
    args[0][2][..., 10:13] *= 13
    args[3].marks[..., 10:13] *= 18
    changed = power.erase(*args, yield_reader.cache(x))
    torch.testing.assert_close(deleted, changed, rtol=0, atol=0)
    torch.testing.assert_close(before, net.fields(*changed), rtol=0, atol=0)


def test_power_assistance_only_on_reached_active_target():
    prediction = torch.zeros((3, 2), requires_grad=True)
    benefit = torch.tensor([[2.0, 3.0], [1.0, -1.0], [2.0, -1.0]], requires_grad=True)
    args = (
        prediction,
        benefit,
        torch.zeros(3, 2),
        torch.tensor([[0, 1], [0, 0], [1, 0]]),
        torch.tensor([1, 2, 0]),
        torch.tensor([True, True, False]),
    )
    plain = fit.objective("allocated", *args)
    joint = fit.objective("assisted", *args)
    torch.testing.assert_close(joint, plain - torch.tensor([1.5, 0.0, 0.0, 0.0, 0.0]))
    joint[0].backward()
    torch.testing.assert_close(benefit.grad, torch.tensor([[0.0, -0.5], [0.0, 0.0], [0.0, 0.0]]))


def test_declaration_and_frozen_offsets(monkeypatch):
    from scripts.discovery import event_grade, observed_event
    from scripts.discovery import product_power_issue as trial

    args = fixture()
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    cross = yield_reader.Reader("repeat")
    monkeypatch.setattr(trial, "reference", lambda: cross)
    table = SimpleNamespace(batch=lambda ids, cap: args, neighbors=yield_reader.cache(args[1]))
    nets = {arm: power.Reader(arm) for arm in power.ARMS}
    with torch.no_grad():
        nets["assisted"].single.weight.fill_(1)
        nets["allocated"].pair.weight.fill_(0.5)
    out, bad = trial.corrections(nets, table, torch.tensor([0]), None)
    assert not bad and out.shape == (len(trial.ARMS), 1, 2)
    assert event_grade.declaration(trial)[1] == ("assisted", "erased")
    assert observed_event.arms(trial) == trial.MODELS
    values = dict(zip(trial.ARMS, out, strict=True))
    for name in trial.MODELS:
        assert torch.equal(values[name], values[name + "_joint"])
    for name, net in dict(**nets, cross=cross).items():
        torch.testing.assert_close(values[name], net(*args, table.neighbors))
