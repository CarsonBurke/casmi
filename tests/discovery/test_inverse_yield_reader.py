import math

import pytest
import torch
from test_inverse_path_reader import fixture

from casmi.inverse import ion_hazard, path_reader, yield_reader


def measured():
    x = torch.zeros(1, 8, 16)
    for i, (mz, s, pol) in enumerate(
        ((83, 1, 1), (83.0004, 2, 1), (84.00335, 1, 1), (41.007276, 1, 1), (80.98545, 3, -1), (79, 3, -1))
    ):
        pmz = 123
        x[0, i, :11] = torch.tensor([mz, pmz - mz, pmz, 0.1, 1, s, 6, pol, 1, 3, 20 + 5 * s])
    return x


def test_repeat_geometry_uses_equality_and_rejects_padding():
    x = measured()
    f = yield_reader.coincidences(x)
    assert f.shape == (1, 8, 16)
    assert f[0, 0, 0] > 0.64 and f[0, 0, 6] > 0 > f[0, 1, 6]
    assert f[0, 0, 10] > 0.65 and f[0, 0, 11] > 0.65
    assert f[0, 2, 13] > 0.65 and f[0, 0, 14] > 0.65
    assert f[0, 6:].count_nonzero() == 0
    order = torch.tensor([1, 4, 3, 2, 7, 5, 0, 6])
    y = x[:, order].clone()
    y[..., 5] = 8 - y[..., 5]
    torch.testing.assert_close(f[:, order], yield_reader.coincidences(y))
    torch.testing.assert_close(f.bfloat16(), yield_reader.cache(x))
    z = x[:, :1]
    # An isolated ion cannot provide its own repeat or isotope evidence.
    assert yield_reader.coincidences(z)[0, 0, :11].count_nonzero() == 0


def test_integrated_one_joint_yield_not_product_of_independent_integrals():
    mass = torch.tensor([1.0, 6.0, 8.0, 0.0, 0.0, 0.0], requires_grad=True)
    area = torch.tensor([[0.6, 0.0]], requires_grad=True)
    w = torch.tensor([[1.5, 0.3, 1.0]], requires_grad=True)
    scans = torch.tensor([2.0])
    a = torch.tensor([[[0.25, 1.0, 4.0], [0.25, 1.0, 4.0]]], requires_grad=True)
    val = yield_reader.integrate(mass, area, w, scans, a)
    exact = torch.zeros_like(area)
    for k, p in enumerate((1 / 6, 2 / 3, 1 / 6)):
        r = a[:, :, k, None]
        likelihood = (1 + r * mass.view(1, 2, 3)) / (1 + r * area[..., None])
        exact = exact + p * (likelihood ** w[:, None, :]).prod(-1)
    expected = exact.log() / math.sqrt(2)
    assert val[0, 1].abs() < 1e-6
    torch.testing.assert_close(val, expected)
    unknown = (mass, area, w, a)
    torch.testing.assert_close(
        torch.autograd.grad(val.sum(), unknown), torch.autograd.grad(expected.sum(), unknown)
    )
    fixed = yield_reader.integrate(mass, area, w, scans, torch.ones_like(a))
    torch.testing.assert_close(fixed, ion_hazard.conditional(mass, area, w, scans))
    with pytest.raises(ValueError):
        yield_reader.integrate(mass, area, w, scans, a[:, :, :2])


def test_unobserved_increasing_opportunity_cannot_increase_likelihood():
    net = yield_reader.Yield()
    with torch.no_grad():
        net.read[-1].bias.copy_(torch.tensor([2.0, -1.0, 10.0]))
    peaks = measured()
    area = torch.tensor([[0.0, 0.1, 0.2, 1.0, 5.0, 50.0]])
    lr = net(peaks, area)
    val = yield_reader.integrate(torch.zeros(6 * 8), area, torch.ones(1, 8), torch.ones(1), lr)
    assert val[0, 0].abs() < 1e-6 and (val.diff() < 0).all()
    assert (lr * area[..., None]).diff(dim=1).amin() > 0


@pytest.mark.parametrize("arm", yield_reader.ARMS)
def test_fixed_reference_and_every_gradient(arm):
    args = fixture()
    primary, peaks, _, _ = args
    net = yield_reader.Reader(arm)
    reference = path_reader.Reader("independent")
    shared = {k: v for k, v in net.state_dict().items() if k in reference.state_dict()}
    reference.load_state_dict(shared)
    rates = net.rates(*args)
    fixed = net.marginal(rates, primary[3], peaks, None, fixed=True)
    torch.testing.assert_close(fixed, reference(*args), atol=0, rtol=0)
    y = net(*args, yield_reader.cache(peaks))
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_reliability_is_candidate_independent_and_repeat_sensitive():
    x = measured()
    net = yield_reader.Reader("combined")
    f = yield_reader.coincidences(x)
    with torch.no_grad():
        net.repeat.weight.fill_(0.05)
        net.exposure.rule[-1].weight.fill_(0.5)
    a = net.reliability(x, f)
    b = net.reliability(x, None)
    assert a[0, 0] != b[0, 0] and a[0, -1] == b[0, -1] == 0


def test_all_issued_models_share_one_menu(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from scripts.discovery import event_grade
    from scripts.discovery import yield_reader_issue as trial

    args = fixture()
    monkeypatch.setattr(trial, "reference", lambda: path_reader.Reader("independent"))
    nets = {arm: yield_reader.Reader(arm) for arm in yield_reader.ARMS}
    table = SimpleNamespace(batch=lambda ids, cap: args, neighbors=yield_reader.cache(args[1]))
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    out, bad = trial.corrections(nets, table, torch.tensor([0]), None)
    assert not bad and out.shape == (len(trial.ARMS), 1, 2)
    assert event_grade.declaration(trial)[1] == ("combined", "independent")
    values = dict(zip(trial.ARMS, out, strict=True))
    for name in trial.MODELS:
        assert torch.equal(values[name], values[name + "_joint"])
    for name in yield_reader.ARMS:
        torch.testing.assert_close(values[name], nets[name](*args, table.neighbors))
