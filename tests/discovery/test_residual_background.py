"""Mass support, nuisance alternatives, learnable priors and physical parity."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_discovery_fit_routes_table import _batch, fixture

from casmi.inverse import residual_background as model
from casmi.inverse import residual_density as op
from casmi.inverse import residual_density_cuda as fast
from casmi.inverse import yield_reader


def test_window_normalization_for_all_branches():
    # Independently integrate with a dense product axis, including coincident,
    # partially overlapping, touching and disconnected accepted windows.
    for e in (0.0, -0.2, 4000.0, 5400.0, -62000.0, 25781.0):
        r = 2000.0
        left, right = min(e, 0), max(e, 0)
        integral = 0.0
        for low, high in ((left - r, left + r), (max(left + r, right - r), right + r)):
            if low == high:
                continue
            x = torch.linspace(low, high, 8193, dtype=torch.float64)
            y = op.basis(x, e - x, torch.full_like(x, 190.0), torch.full_like(x, 400.0)) + 1
            assert y.isfinite().all() and (y > 0).all()
            integral += torch.trapezoid(y, x[:, None], dim=0)
        expected = 2 * r + min(abs(e), 2 * r)
        torch.testing.assert_close(integral / expected, torch.ones(4, dtype=x.dtype), rtol=3e-6, atol=3e-6)


def _case(a, b):
    # [slot, peak, direct, complement, live]
    def pack(rows, one):
        array = np.asarray(rows, dtype=np.int32).reshape(-1, 5)
        hit = np.zeros((len(array), 8), np.uint8)
        hit[:, 0] = array[:, 1]
        hit[:, 4:] = array[:, 2:4].astype("<i2").view(np.uint8)
        return SimpleNamespace(
            candidate=torch.from_numpy(array[:, 0].copy()),
            hit=torch.from_numpy(hit),
            hit_live=torch.tensor(array[:, 4].astype(bool)),
            edge=torch.arange(len(array), dtype=torch.int32) if one else None,
        )

    peaks = torch.zeros(2, 96, 16)
    peaks[:, :, :3] = torch.tensor([180.0, 200.0, 380.0])
    return fast.support(pack(a, True), pack(b, False), peaks, 2)


def test_exact_tick_classes_and_clipped_rails():
    a = [(1, 0, -2, 2, 1), (1, 0, 2, -2, 1), (1, 1, -2, 2, 1), (0, 1, 3, 4, 0)]
    b = [(1, 0, 2, -2, 1), (1, 0, 2, 0, 1), (2, 0, -2, 2, 1), (3, 0, -32768, -2, 1), (2, 0, 0, 32767, 1)]
    s = _case(a, b)
    assert s.site.tolist() == [96, 96, 97, -1, 96, 96, 192, -1, -1]
    lead = op.leaders(s.signature)
    assert lead.sum() == 5 and lead[1] != lead[4]
    assert (s.signature[0] & 0xFFFFFFFF) == 0x0002FFFE
    expected = s.features[[0, 1, 5]].mean(0)
    torch.testing.assert_close(expected, op.null_reference(s)[96])
    prior = model.coefficients(torch.randn(2 * 96, 6))
    for chemistry in (True, False):
        w = fast.relative(s, prior, chemistry)
        assert w.isfinite().all() and (w > 0).all() and w[1] == w[4]
        assert torch.equal(w[s.site < 0], torch.ones(3))
        assert len(fast.relative(_case([], []), prior, chemistry)) == 0


def test_calibrated_competition_mass_and_gradient():
    a = [(0, 5, 27, -42, 1), (0, 5, 390, -405, 1)]
    b = [(0, 5, 27, -42, 1), (0, 5, -901, 886, 1)]
    s = _case(a, b)
    logits = torch.linspace(-0.6, 0.8, 2 * 96 * 6).reshape(-1, 6).requires_grad_()
    rates = torch.tensor([1.5, 2.1, 1.8, 3.0], requires_grad=True)
    for chem in (True, False):
        weight = fast.relative(s, model.coefficients(logits), chem)
        x = (rates * weight).sum()
        probs = logits[5, :5].softmax(0) * 0.99
        clutter = logits[5, 5].sigmoid() if chem else 0.0
        distinct = s.features[[0, 1, 3]] + 1.0
        calibrated = distinct @ probs[:4] + 0.01 + probs[4]
        null = (1 - clutter) + clutter * calibrated.mean()
        collapsed = torch.stack((rates[0] + rates[2], rates[1], rates[3]))
        y = (collapsed * calibrated).sum() / null
        torch.testing.assert_close(x, y)
        g = torch.autograd.grad(x, (logits, rates))
        h = torch.autograd.grad(y, (logits, rates))
        for u, v in zip(g, h, strict=True):
            torch.testing.assert_close(u, v)


@pytest.mark.slow(reason="compile assignment fixtures")
def test_same_weights_coarse_control_and_full_reader():
    (args, rows), _ = _batch(fixture(2))
    neighbors = yield_reader.cache(args[1])
    base = yield_reader.Reader("repeat")
    baseline = base(*args, neighbors)
    for arm in model.ARMS:
        net = model.Reader(arm)
        mismatch = net.load_state_dict(base.state_dict(), strict=False)
        assert not mismatch.unexpected_keys and all(k.startswith("precision.") for k in mismatch.missing_keys)
        effect = rows.restore(net(*args, neighbors))
        landed = effect.square().sum()
        assert landed.isfinite() and landed > 0
        landed.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert net.precision[-1].bias.grad[:4].abs().sum() > 0
        if arm == "chemistry":
            assert net.precision[-1].bias.grad[-1].abs() > 0
        with torch.no_grad():
            # Force the original mark channels and an exact unit residual prior.
            net.coarse.fill_(True)
            net.precision[-1].bias[4] = 200
            torch.testing.assert_close(net(*args, neighbors), baseline, atol=2e-6, rtol=2e-6)


@pytest.mark.slow(reason="compile assignment fixtures")
def test_route_training_active_and_missing_targets():
    from scripts.discovery import residual_background_fit as trial

    (args, rows), _ = _batch(fixture(1))
    owners = rows.valid.shape[0]
    table = SimpleNamespace(
        batch=lambda ids, cap: (args, rows),
        neighbors=yield_reader.cache(torch.zeros(len(rows.ids), 96, 16)),
        prior=torch.zeros(owners, 2),
        groups=torch.zeros(owners, 2, dtype=torch.int32),
    )
    y = torch.tensor([1, 2, 0, 0])
    active = torch.tensor([True, True, True, False])
    for arm in model.ARMS:
        net = model.Reader(arm)
        metrics, bad = trial.measure(net, arm, table, torch.arange(owners), None, y, active)
        assert not bad and metrics[-1] == 2
        assert torch.isfinite(metrics).all()
        metrics[0].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.slow(reason="compile raw event assignment for issuer control")
def test_frozen_interventions_do_not_change_weights():
    from scripts.discovery import event_grade
    from scripts.discovery import residual_background_issue as issue

    assert event_grade.declaration(issue)[1] == ("chemistry", "cross")
    (args, _), _ = _batch(fixture(1))
    neighbors = yield_reader.cache(args[1])
    net = model.Reader("chemistry").eval()
    before = net(*args, neighbors)
    without, erased = issue.interventions(net)
    assert net.chemistry and not without.chemistry
    for control in (without, erased):
        for key, value in net.state_dict().items():
            assert torch.equal(value, control.state_dict()[key])
    assert torch.equal(before, net(*args, neighbors))
    a = without(*args, neighbors)
    b = erased(*args, neighbors)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert not torch.equal(a, b) and not torch.equal(b, before)
    issue.interventions.cache_clear()
