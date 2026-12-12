"""Independent adduct arithmetic, sparse truth regression and detached centers."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_discovery_fit_routes_table import _batch, fixture
from test_discovery_observed_two_channel import _inputs

from casmi.inverse import physical_centers, yield_reader
from scripts.discovery import observed_bridge, physical_targets
from scripts.discovery import observed_bridge_channel as first
from scripts.discovery import observed_two_channel as later
from scripts.discovery import physical_centers_fit as trial


@pytest.mark.slow(reason="Numba charge and isotope incidence on both sides")
@pytest.mark.parametrize("heavy", [0, 1, 2])
@pytest.mark.parametrize(
    "charge,delta,carrier",
    [
        (1, 1.007276452320935, "[M+H]+"),
        (-1, -1.007276452320935, "[M-H]-"),
        (1, 22.989220702090936, "[M+Na]+"),
        (-1, 34.969401261909065, "[M+Cl]-"),
    ],
)
def test_proton_electron_and_isotope_signs(charge, delta, carrier, heavy):
    # Independent arithmetic for the C3H8 and C3H6 graph pair. Product F
    # always carries the selected adduct; loss has neither it nor electron.
    source, inv = _inputs()
    x = source.source.values.copy()
    h, c13 = 1.00782503223, 1.00335483507
    adduct = observed_bridge.ADDUCTS.index(carrier)
    for owner, hydrogen in enumerate((8, 6)):
        parent = 36 + hydrogen * h + delta + heavy * c13
        for p in range(6):
            n = 1 + p // 3
            mz = n * (12 + 2 * h) + delta + (p % 3) * c13
            x[owner, p, :3] = mz + charge * 0.00036, parent - mz - charge * 0.00023, parent + charge * 0.00013
            x[owner, p, 6:8] = adduct, charge
    k1 = first.condition(replace(source.source, values=x))
    k2 = later.assign(k1, inv)
    assert (k1.heavy[:2, :6] == heavy).all()
    assert (k1.values[:2, :6, 6] == adduct).all()
    for data in (k1, k2):
        p = data.hits[:, 0]
        keep = (p % 3) == data.isotope
        if data is k1:
            keep &= ((data.hits[:, 3] & 7) == 3) | ((data.hits[:, 3] & 7) == 5)
        if carrier not in ("[M+H]+", "[M-H]-"):
            bit = data.hits[:, 3] & 8 if data is k1 else data.hits[:, 1] & 16
            keep &= bit != 0
        # Some graph sides correspond to different H transfers. Select the
        # exact isotope channel and all observed carbon counts available.
        assert keep.any()
        ticks = data.hits[keep, 4:].copy().view("<i2").astype(np.int32)
        assert (abs(ticks[:, 0] - charge * 36) <= 1).all()
        assert (abs(ticks[:, 1] + charge * 23) <= 1).all()
        assert (abs(ticks.sum(1) - charge * 13) <= 1).all()
        assert set(data.isotope[keep]) == set(range(heavy + 1))


def test_duplicate_signatures_and_unresolved_censor():
    def pack(events):
        raw = np.zeros((len(events), 8), np.uint8)
        spec = np.array(events)
        raw[:, 0] = spec[:, 0]
        raw[:, 4:] = spec[:, 1:].astype("<i2").view(np.uint8)
        return SimpleNamespace(h_off=torch.tensor([0, len(raw)], dtype=torch.int32), hits=torch.tensor(raw))

    table = SimpleNamespace(
        store=pack([(0, 36, -23), (0, 36, -23), (1, 36, -23), (2, -32768, 12)]),
        extra=pack([(0, 36, -23), (1, 37, -23), (3, 2, -32768), (4, 15, 900)]),
    )
    interval = physical_targets.bounds(table, torch.tensor([0, -1], dtype=torch.int32))
    assert interval[0, 0].tolist() == [36, -36, -23, 23]
    assert interval[0, 1].tolist() == [36, -37, -23, 23]
    assert (interval[1] == 65536).all()
    peaks = torch.zeros(2, 96, 16)
    peaks[..., :4] = torch.tensor([105.0, 195.0, 300.0, 0.01])
    u = torch.zeros(2, 96, requires_grad=True)
    v = torch.zeros_like(u, requires_grad=True)
    loss, count, n = physical_targets.robust(peaks, interval, u, v)
    assert count == 1 and n == 1 and loss > 0
    loss.backward()
    assert u.grad.count_nonzero() == v.grad.count_nonzero() == 1
    assert u.grad[0, 0] < 0 and v.grad[0, 0] < 0
    adjusted = physical_targets.robust(peaks, interval, u + 36, v + 13)
    assert adjusted[0] == 0


def test_detached_center_response_and_reused_quality():
    peaks = torch.zeros(1, 96, 16)
    peaks[0, :3, :4] = torch.tensor([150.0, 200.0, 350.0, 0.25])
    neighbors = yield_reader.cache(peaks)
    ctx = torch.ones(1, 96, 48)
    head = physical_centers.Head()
    with torch.no_grad():
        head.response[-1].bias[6] = -0.3
        head.location[-1].bias[0] = 0.4
    measured = head.observe(peaks, neighbors, ctx)
    fixed = head.estimate(peaks, neighbors, ctx, mode="stationary")
    assert measured.product[0, 0] > 0 and measured.response[0, 4] > 0 and fixed[0, 4] == 0
    assert torch.equal(measured.response[:, 6], fixed[:, 6])
    measured.response.sum().backward()
    assert all(p.grad is None for p in head.location.parameters())
    head.zero_grad(set_to_none=True)
    measured.product.sum().backward()
    assert all(p.grad is None for p in head.response.parameters())
    assert head.location[-1].bias.grad[0] > 0


@pytest.mark.slow(reason="physical carrier fixture compilation")
def test_virtual_position_lookup_and_live_objective():
    data = fixture(0)
    (args, rows), store = _batch(data)
    n = len(rows.ids)
    y = torch.tensor([1, 2, 0, 0])
    active = torch.tensor([True, True, True, False])
    _, slot, bad = physical_targets.select(rows, y, active)
    assert not bad and slot[1] == slot[3] == -1
    assert data.bridge.position.ravel()[slot[0]] == 2 + 1
    assert data.bridge.position.ravel()[slot[2]] == 0
    store.batch = lambda ids, cap: (args, rows)
    store.neighbors = yield_reader.cache(store.peaks)
    store.scan_context = torch.randn(len(store.peaks), 96, 48)
    store.prior = torch.zeros(4, 2)
    identical = []
    for arm in trial.ARMS:
        torch.manual_seed(12)
        net = trial.make(arm)
        loss, bad = trial.measure(net, arm, store, torch.arange(4), None, y, active)
        assert torch.isfinite(loss).all() and not bad and loss[-1] == 2 and loss[4] > 0
        loss[0].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert loss[0] > loss[1] if arm == "physical" else loss[0] == loss[1]
        same = net(*args, store.neighbors[rows.ids], store.scan_context[rows.ids])
        identical.append(same.detach())
    assert torch.equal(*identical)
    assert n == len(args[1])


def test_physical_issue_arm_order(monkeypatch):
    from scripts.discovery import event_grade
    from scripts.discovery import physical_centers_issue as issue

    assert event_grade.declaration(issue)[1] == ("physical", "width")
    base = SimpleNamespace(overflow=torch.tensor(False))
    args = ((base,), None, None, SimpleNamespace(batch=base))
    table = SimpleNamespace(batch=lambda ids, cap: args, neighbors=torch.zeros(1), scan_context=torch.ones(1))

    def check(name, count):
        def measure(*inputs, mode="aligned"):
            assert len(inputs) == count
            assert mode == "aligned" or name == "physical"
            key = name if mode == "aligned" else mode
            return torch.tensor([[issue.ARMS.index(key)]])

        return measure

    monkeypatch.setattr(
        issue,
        "reference",
        lambda: tuple(check(a, 6 if a in ("conditioned", "calibrated") else 5) for a in issue.MODELS[2:]),
    )
    networks = {a: check(a, 6) for a in trial.ARMS}
    values, bad = issue.corrections(networks, table, torch.tensor([0]), None)
    assert not bad
    assert values.flatten().tolist() == [issue.ARMS.index(a.removesuffix("_joint")) for a in issue.ARMS]
