"""Exact binary conditional expectations and counterfactual controls."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import conditional_cleavage as model
from scripts.discovery import conditional_cleavage_issue, event_grade


def test_activation_is_centered_and_normalized_even_at_zero_rate():
    r = torch.tensor([0.0, 0.2, 0.3, 0.001], dtype=torch.float64, requires_grad=True)
    ratio = torch.tensor([0.0, 0.0, 1.0, 500.0], dtype=r.dtype, requires_grad=True)
    gain, change = model.activation(r, ratio)
    p = 1 - (-r).exp()
    denom = (1 - p) + p * ratio
    target = torch.log(denom), p * ratio / denom - p
    torch.testing.assert_close((gain, change), target)
    assert torch.equal(gain[[0, 2]], torch.zeros(2, dtype=r.dtype))
    assert torch.equal(change[[0, 2]], torch.zeros(2, dtype=r.dtype))
    torch.testing.assert_close(
        torch.autograd.grad((gain + change).sum(), (r, ratio), retain_graph=True),
        torch.autograd.grad(sum(target).sum(), (r, ratio)),
    )
    # Two complementary hypotheses with equal background probability.
    a, b = model.activation(r, torch.zeros_like(ratio))
    x, y = model.activation(r, 2 * torch.ones_like(ratio))
    torch.testing.assert_close(a.exp() * b + x.exp() * y, torch.zeros_like(ratio))


@pytest.mark.parametrize("arm", model.ARMS)
def test_the_update_changes_chemistry_not_marginal_and_has_gradients(arm):
    primary, peaks, environment, second, neighbors, count = _args()
    marks = torch.randint(0, 256, (7, 2, 32), dtype=torch.uint8)
    args = (
        primary,
        peaks,
        environment,
        second,
        neighbors,
        torch.randn(1, 2, 48).bfloat16(),
        marks,
        torch.tensor([0.7]),
        count.primary,
    )
    net = model.Reader(arm)
    score = net(*args)
    static = net(*args, mode="static")
    erased = net(*args, mode="erased")
    torch.testing.assert_close(score, static)
    assert torch.isfinite(score).all() and not score[0, 1:].any()
    assert (score - erased).abs().sum() > 0
    score.sum().backward()
    assert net.occurrence.weight.grad.abs().sum() > 0
    if net.condition is not None:
        assert net.condition.weight.grad.abs().sum() > 0
        with torch.no_grad():
            net.condition.weight.normal_()
            updated = net(*args)
            torch.testing.assert_close(net(*args, mode="static"), static)
            assert not torch.equal(updated, net(*args, mode="reverse"))
    if net.internal_only:
        changed = marks.clone()
        changed[..., 0:28:4] = 0
        changed[..., 28:] = 0
        original = net(*args)
        torch.testing.assert_close(net(*args[:6], changed, *args[7:]), original)
    event_grade.declaration(conditional_cleavage_issue)
