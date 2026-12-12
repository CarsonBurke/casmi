"""Identity, functional block geometry and exact training schedule for the optimization trial."""

import numpy as np
import pytest
import torch

from casmi.inverse import cleavage_dynamics as d
from scripts.discovery import cleavage_dynamics_fit as fit
from scripts.discovery import cleavage_dynamics_issue as issue
from scripts.discovery import event_grade, observed_event, refit_model
from scripts.discovery.cleavage_dynamics_audit import directions


def test_trajectory_and_identity():
    shape = (4, 554)
    lr = refit_model.learning_rates(2216)
    for arm in ("factor", *fit.ARMS):
        torch.manual_seed(37883)
        model = fit.make(arm)
        torch.manual_seed(37883)
        initial = fit.parent.make("factor")
        assert all(torch.equal(v, initial.state_dict()[k]) for k, v in model.state_dict().items())
        assert sum(t.numel() for t in model.parameters()) == 12912
        rates = fit.rates(arm, shape)
        assert np.array_equal(rates.flat[:88], lr[:88])
        assert np.array_equal(fit.selection(rates, profile=True).ravel(), rates.ravel()[:96])
        assert fit.selection(rates, profile=False) is rates
        if arm in ("factor", "recent"):
            assert np.array_equal(rates.ravel(), lr)
        else:
            assert np.all(rates.flat[88:1662] == np.float32(0.0025))
            assert rates[-1, -1] == lr[-1]
            assert (np.diff(rates[-1]) < 0).all()
    with pytest.raises(ValueError):
        fit.rates("unknown", shape)


def test_angular_rotation_preserves_individual_lengths_and_padding():
    torch.manual_seed(195)
    delta = torch.randn(3, 32, 96)
    delta[0] = 0.0
    delta[1, 16:] = 0.0
    delta[1, :, 30:] = 0.0
    delta[2, 0] *= 8.0
    step = d.rotate(delta)
    assert torch.isfinite(step).all() and not step[0].any()
    assert not step[1, 16:].any() and not step[1, :, 30:].any()
    torch.testing.assert_close(step.norm(dim=(1, 2)), delta.norm(dim=(1, 2)), rtol=1e-5, atol=1e-6)
    assert directions(step[2])["top"] < directions(delta[2])["top"]
    assert (step[1:] * delta[1:]).sum((1, 2)).gt(0).all()


def test_chemistry_algebra():
    net = fit.make("angular")
    maps = d.ChemicalMaps(net)
    bank = maps.snapshot()
    for row, name in enumerate(("root", "ring_root")):
        layer = getattr(net, name)
        actual = torch.cat(layer.weight.chunk(2, dim=0), dim=1)
        assert torch.equal(actual, bank[row, : actual.size(0), : actual.size(1)])
    for row, names in enumerate(d.GROUPS):
        if len(names) == 2:
            a, b = (getattr(net, k).weight for k in names)
            x, y = torch.randn(2, a.size(1)), torch.randn(2, b.size(1))
            joined = bank[row, : len(a), : a.size(1) + b.size(1)]
            torch.testing.assert_close(torch.cat((x, y), 1) @ joined.T, x @ a.T + y @ b.T)
    with pytest.raises(RuntimeError):
        maps.snapshot(gradients=True)


def test_step_keeps_adam_state_separate_and_decay_exact():
    net = fit.make("angular")
    control = fit.make("factor")
    control.load_state_dict(net.state_dict())
    maps, plain = d.ChemicalMaps(net), d.ChemicalMaps(control)
    lr = torch.tensor(0.0025)
    a, b = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=d.DECAY) for m in (net, control)]
    for p, q in zip(net.parameters(), control.parameters(), strict=True):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
    old = maps.snapshot()
    maps.step(a, lr)
    b.step()
    assert torch.equal(maps.before, old)
    assert torch.equal(maps.after, plain.snapshot())
    assert torch.equal(net.rate.weight, control.rate.weight)
    assert torch.equal(net.repeat.weight, control.repeat.weight)
    assert torch.equal(net.encode[0].weight, control.encode[0].weight)
    assert torch.equal(a.state[net.root.weight]["exp_avg"], b.state[control.root.weight]["exp_avg"])
    decayed = old * (1 - d.DECAY * lr)
    new = maps.snapshot()
    torch.testing.assert_close(
        (new - decayed).norm(dim=(-2, -1)),
        (maps.after - decayed).norm(dim=(-2, -1)),
        rtol=1e-5,
        atol=1e-6,
    )
    assert not torch.equal(new, maps.after)
    diagnostic = fit.diagnostics(
        {1: (old, new, maps.snapshot(gradients=True), maps.after)}, old, lr[None].numpy()
    )
    assert diagnostic["rows"]["1"]["root"][0] > 0


def test_controls_and_reader_support():
    assert event_grade.declaration(issue)[1] == issue.PRIMARY
    assert observed_event.arms(observed_event.trial("cleavage_dynamics_issue")) == issue.MODELS
    x = np.arange(2 * 50 * 4).reshape(2, 50, 4)
    assert np.array_equal(fit.selection(x, profile=True).reshape(-1, 4), x.reshape(-1, 4)[:96])


def test_independent_control_comparison():
    from scripts.discovery import cleavage_dynamics_supplied as comparison
    from scripts.discovery.cleavage_issue import Tape

    k = len(issue.ARMS)
    z = np.arange(k * 8, dtype=np.float32).reshape(k, 2, 4)
    z[:, :, 3] = -np.inf
    current = Tape("menu", "latest", issue.ARMS, z, z[:, :, 0])
    old = z[-1:-3:-1].copy()
    old[:, :, :2] = old[:, :, :2][:, :, ::-1]
    before = Tape("menu", "before", ("factor_joint", "factor"), old, old[:, :, 0])
    joined, lineage, diagnostics = comparison.comparison(current, before, np.isfinite(z[0]))
    assert joined.sha256 not in (current.sha256, before.sha256)
    for i, arm in enumerate(joined.arms):
        chosen = before if arm.startswith("factor") else current
        assert lineage["arms"][arm] == chosen.sha256
        assert np.array_equal(joined.logits[i], chosen.logits[chosen.arms.index(arm)])
        assert np.array_equal(joined.miss[i], chosen.miss[chosen.arms.index(arm)])
    assert diagnostics["factor"]["reordered"] == 2
    wrong = Tape("other", "before", before.arms, before.logits, before.miss)
    with pytest.raises(ValueError, match="physical issue"):
        comparison.comparison(current, wrong, np.isfinite(z[0]))
