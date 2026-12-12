"""Scan evidence changes observation reliability and route attribution independently."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import cross_formula, scan_marks
from scripts.discovery import event_grade, scan_marks_issue


@pytest.mark.parametrize("arm", scan_marks.ARMS)
def test_marks_start_at_physical_reader_and_can_be_erased(arm):
    args = _args()[:-1]
    context = torch.randn(1, 2, 48).bfloat16()
    net = scan_marks.Reader(arm)
    control = cross_formula.Reader("cross")
    control.load_state_dict({k: net.state_dict()[k] for k in control.state_dict()})
    baseline = control.response(*args).sum(0) if net.marginalize else control(*args)
    actual = net(*args, context)
    torch.testing.assert_close(actual, baseline)
    assert torch.isfinite(actual).all() and not actual[0, 1:].any()
    if arm == "marginal":
        assert net.encode is None
        return
    actual.sum().backward()
    if net.quality:
        # Equal reliability is the initial constraint. Only the readout
        # learns on the first step in this branch.
        readout = net.exposure.rule[-1]
        with torch.no_grad():
            assert readout.weight.grad.abs().sum() > 0
            readout.weight.add_(readout.weight.grad.sign(), alpha=-0.02)
        net.zero_grad()
        actual = net(*args, context)
        baseline = net(*args, context, mode="erased")
        torch.testing.assert_close(actual, baseline)
        actual.sum().backward()
        assert net.encode[-1].weight.grad[:16].abs().sum() > 0
    grad = net.encode[-1].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.no_grad():
        net.encode[-1].weight.normal_(std=0.8)
        updated = net(*args, context)
        erased = net(*args, context, mode="erased")
    torch.testing.assert_close(erased, baseline)
    assert not torch.allclose(updated, baseline)


def test_reverse_with_discontiguous_scans_and_padding():
    peaks = torch.zeros(2, 7, 16)
    peaks[0, :6, 2] = 1
    peaks[1, :4, 2] = 1
    peaks[0, :, 5] = torch.tensor([0, 2, 0, 2, 4, 0, 0])
    ctx = torch.arange(14).reshape(2, 7, 1)
    opposite = scan_marks.reverse(peaks, ctx)
    assert opposite.squeeze(-1).tolist() == [[5, 3, 2, 1, 4, 0, 6], [10, 9, 8, 7, 11, 12, 13]]
    assert torch.equal(scan_marks.reverse(peaks, opposite), ctx)
    event_grade.declaration(scan_marks_issue)
