"""Small independent likelihood, intervention and differential checks."""

import pytest
import torch

from casmi.inverse import ion_hazard
from casmi.inverse import unresolved_products as u


def example():
    groups = torch.tensor([[1, 4, 1, 4, -1], [5, 3, 5, 5, 1], [-1, -1, -1, -1, -1]])
    x = torch.arange(45, dtype=torch.float64).reshape(3, 5, 3)
    v = torch.sin(x * 1.1) * 2.7
    gain = (x.sum(2) * 0.01).cos()
    e = torch.tensor([[0.11, 0.49, 0.8], [0.1, 0.5, 0.4], [0.8, 0.2, 0.3]], dtype=v.dtype)
    return groups, v, gain, e


def reference(groups, v, gain, e, policy, mass):
    out = torch.zeros_like(gain)
    for owner, i in torch.nonzero(groups >= 0):
        member = groups[owner] == groups[owner, i] if policy == "formula" else groups[owner] >= 0
        w = mass[owner, member]
        signals = v[owner, member].exp()
        value = v[owner, i].exp()
        average = (w[:, None] * signals).sum(0) / w.sum() if w.sum() > 0 else value
        mixture = (1 - e[owner]) * value + e[owner] * average
        out[owner, i] = gain[owner, i] + mixture.log().sum()
    return out


def computed(groups, v, gain, e, policy, mass=None):
    return u.marginalize(u.Evidence(v.sum(2) + gain, v), groups, e, policy, mass=mass)


@pytest.mark.parametrize("policy", u.ARMS)
def test_independent_blend_and_gradients(policy):
    groups, v, gain, e = example()
    mass = torch.arange(1, 16, dtype=v.dtype).view(3, 5)
    mass[1, 1] = 0
    pars = tuple(x.requires_grad_() for x in (v, gain, e))
    expected = reference(groups, v, gain, e, policy, mass)
    actual = computed(groups, v, gain, e, policy, mass)
    torch.testing.assert_close(actual, expected)
    coefficients = torch.linspace(-1, 1, gain.numel()).reshape_as(gain)
    da = torch.autograd.grad((actual * coefficients).sum(), pars)
    db = torch.autograd.grad((expected * coefficients).sum(), pars)
    for x, y in zip(da, db, strict=True):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize("policy", u.ARMS)
def test_replication_weight_split_erasure_and_padding(policy):
    groups, v, gain, e = example()
    base = computed(groups, v, gain, e, policy)

    def augmented(order, mass=None):
        return computed(groups[:, order], v[:, order], gain[:, order], e, policy, mass)

    order = [0, 1, 2, 3, 4]
    twice = augmented(order * 2)
    torch.testing.assert_close(twice, base.repeat(1, 2))
    copied = order + [0]
    split = torch.ones(3, 6, dtype=v.dtype)
    split[:, 0] = split[:, -1] = 0.5
    torch.testing.assert_close(augmented(copied, split), base[:, copied])
    assert not torch.allclose(augmented(copied)[:, :5], base)
    remaining = [3, 1, 2, 4]
    mask = torch.ones(3, 5, dtype=v.dtype)
    mask[:, 0] = 0
    erased = computed(groups, v, gain, e, policy, mask)
    torch.testing.assert_close(erased[:, remaining], augmented(remaining))
    moved = order[::-1]
    torch.testing.assert_close(augmented(moved), base[:, moved])
    v[groups < 0] = 7
    torch.testing.assert_close(augmented(order), base)
    assert torch.isfinite(base).all() and not base[groups < 0].any()


@pytest.mark.parametrize("policy", u.ARMS)
def test_limits_and_monotone_pair_preference(policy):
    groups, v, gain, e = example()
    zero = computed(groups, v, gain, torch.zeros_like(e), policy)
    assert torch.equal(zero, (gain + v.sum(2)).masked_fill(groups < 0, 0))
    shared = computed(groups, v, gain, torch.ones_like(e), policy) - gain
    torch.testing.assert_close(shared[:, 0][:2], shared[:, 2][:2])
    z = computed(groups, v.requires_grad_(), gain, e, policy)
    grad = torch.autograd.grad(z[0, 0] - z[0, 2], v)[0]
    assert (grad[0, 0] > 0).all() and (grad[0, 2] < 0).all()
    # A single shared peak cannot acquire unlimited isomer odds.
    markers = torch.tensor([[[-15.0], [29.0], [-22.0]]])
    mixture = computed(torch.zeros(1, 3), markers, torch.zeros(1, 3), torch.tensor([[0.2]]), policy)
    assert (mixture.max() - mixture.min()) <= torch.log(torch.tensor(13.0)) + 1e-5


def test_activity_charge_and_carrier_restoration():
    area = torch.arange(12).reshape(4, 3).float() * 0.4
    weight = torch.rand(4, 8)
    scans = torch.arange(1, 5)
    gain = torch.rand_like(area)
    raw = torch.rand(96)
    events = u.signal(raw, area, weight, scans, gain)
    assert torch.equal(events.nominal, ion_hazard.conditional(raw, area, weight, scans) + gain)
    torch.testing.assert_close(events.increments.sum(2) + gain, events.nominal)
    address = torch.tensor([[4, 0, 7], [9, 11, -1]], dtype=torch.int32)
    live = address >= 0
    view = events.restore(address, live)
    torch.testing.assert_close(view.nominal[live], events.nominal.flatten()[address[live]])
    torch.testing.assert_close(view.increments[live], events.increments.view(-1, 8)[address[live]])
    assert not view.increments[~live].any()


def test_fixed_exposure_precedes_uncertainty():
    model = u.Reader("owner")
    peaks = torch.rand(2, 4, 16)
    with torch.no_grad():
        model.resolution[-1].weight.fill_(0.08)
    peaks[1] = peaks[0]
    peaks[1, :, 5:7] = torch.rand(4, 2)
    first, second = model.uncertainty(peaks)
    assert torch.equal(first, second)
    assert not model.uncertainty(torch.zeros_like(peaks)).any()
