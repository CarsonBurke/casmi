"""Physical transitions must preserve direction, support, and missing scans."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import internal_loss as model
from casmi.inverse import yield_reader
from scripts.discovery import event_grade, internal_loss_issue


def _observations():
    primary, peaks, environment, second, neighbors, count = _args()
    ladder = torch.zeros_like(primary[1], dtype=torch.uint8)
    ladder[:3, 0, 11] = 135
    ladder[:3, 1, 19] = 63
    ladder[:3, 0, 6] = 205
    return primary, peaks, environment, second, neighbors, ladder, model.cache(peaks), count.primary


def test_exposure_needs_ordered_pair_from_same_scan_beyond_parent():
    peaks = _observations()[1]
    original = model.pair_exposure(peaks)
    assert 0 < original < 1
    torch.testing.assert_close(original, model.pair_exposure(peaks.flip(1)))
    three = peaks.expand(3, -1, -1).clone()
    three[0, 0, 5] = 1
    three[1, 0, 1] = 0
    three[2, 0] = 0
    assert not model.cache(three, block=1).any()


def test_presence_bernoulli_ratio_and_gradients():
    r = torch.linspace(-7, 2, 11, dtype=torch.float64, requires_grad=True)
    log_ratio = torch.linspace(1, 5, 11, dtype=torch.float64, requires_grad=True)
    witness = torch.linspace(0, 1, 11, dtype=torch.float64)
    exposure = torch.tensor(0.62)
    value = model.presence(r, log_ratio, witness, exposure)
    missing = (-r.exp() * exposure).exp()
    expected = (missing + log_ratio.exp() * witness * (1 - missing)).log()
    torch.testing.assert_close(value, expected)
    args = r, log_ratio
    torch.testing.assert_close(
        torch.autograd.grad(value.sum(), args), torch.autograd.grad(expected.sum(), args)
    )
    assert not model.presence(r, log_ratio, witness, torch.tensor(0.0)).any()
    torch.testing.assert_close(model.presence(r, log_ratio * 0, witness * 0 + 1, exposure), r * 0)


@pytest.mark.parametrize("arm", model.ARMS)
def test_erasure_is_parent_and_orientation_changes_do_not_mutate_input(arm):
    args = _observations()
    frozen = args[-3].clone()
    net = model.Reader(arm)
    base = yield_reader.Reader("repeat")
    base.load_state_dict({k: net.state_dict()[k] for k in base.state_dict()})
    old = base(*args[:-3])
    torch.testing.assert_close(net(*args, mode="erased"), old)
    value = net(*args)
    if arm == "condition":
        torch.testing.assert_close(value, old)
    if net.occurrence is not None:
        no_exposure = [*args]
        no_exposure[-2] = args[-2] * 0
        torch.testing.assert_close(net(*no_exposure), old)
    assert not value[0, 1:].any() and torch.isfinite(value).all()
    value.sum().backward()
    for p in (net.condition, net.occurrence):
        if p is not None:
            assert torch.isfinite(p.weight.grad).all() and p.weight.grad.abs().sum() > 0
    if net.condition is not None:
        torch.nn.init.normal_(net.condition.weight)
    assert not torch.allclose(net(*args), net(*args, mode="reverse"), rtol=1e-7, atol=1e-8)
    assert net(*args, mode="internal").isfinite().all()
    assert torch.equal(args[-3], frozen)


def test_unregistered_control_and_bad_csr_fail_closed():
    args = _observations()
    net = model.Reader("condition")
    with pytest.raises(ValueError):
        net(*args, mode="arbitrary")
    with pytest.raises(ValueError):
        net(*args[:-1], args[-1][:-1])
    event_grade.declaration(internal_loss_issue)
