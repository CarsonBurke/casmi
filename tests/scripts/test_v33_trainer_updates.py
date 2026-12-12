"""CPU invariants for accumulated and detached training updates."""

from dataclasses import replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model

from casmi.v33.joint_forward_pairformer import JointForwardPairformerV33
from scripts.v33.train_joint_v33 import _BagGradientWindow, _clip_groups


def test_gradient_weight_and_log_means_ignore_microbatch_sizes():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    window = _BagGradientWindow(nominal_bags=8)
    # The expensive singleton counts once, alongside four ordinary bags.
    # A half-weight per microbatch would give 5 instead of 2.
    for size, slope in ((4, 0.0), (1, 10.0)):
        window.backward(model.weight.sum() * slope, {"loss": slope}, size)
    assert window.micro_steps == 2
    assert window.finish(model) == {"loss": 2.0}
    torch.testing.assert_close(model.weight.grad, torch.tensor([[2.0]]))

    # A trailing partial window uses only its own count. Subsequent paired
    # losses carry an independent denominator.
    model.zero_grad(set_to_none=True)
    window.backward(model.weight.sum() * 3, {"loss": 3.0}, 2)
    assert window.micro_steps == 1
    assert window.finish(model) == {"loss": 3.0}
    (model.weight.sum() * 2).backward()
    torch.testing.assert_close(model.weight.grad, torch.tensor([[5.0]]))


@pytest.mark.parametrize("detach", [True, False])
def test_detached_heads_cannot_rescale_physical_updates_during_clipping(detach):
    base = _make_joint_model(4)
    model = JointForwardPairformerV33(
        base.forward_model, base.pairformer.cfg, replace(base.joint_cfg, w_outside=1.0, detach_outside=detach)
    )
    groups = _clip_groups(model)
    params = [p for ps in groups for p in ps]
    assert len(params) == len(set(params))
    assert set(params) == {p for p in model.parameters() if p.requires_grad}
    assert len(groups) == 2 + int(detach)
    physical = model.pairformer.head_out.bias
    context = model.pairformer.stream_b.ctx_fc2.bias
    outside = model.pairformer.outside_head.readout[-1].bias
    (0.5 * physical.sum() + 100 * context.sum() + 50 * outside.sum()).backward()
    for group in groups:
        torch.nn.utils.clip_grad_norm_(group, 1.0)
    assert context.grad.item() == pytest.approx(1.0)
    if detach:
        assert physical.grad.item() == 0.5
        assert outside.grad.item() == pytest.approx(1.0)
    else:
        assert physical.grad.item() == pytest.approx(0.5 / (50**2 + 0.5**2) ** 0.5)
