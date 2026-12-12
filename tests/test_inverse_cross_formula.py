"""Contrast the exact conditional objectives and their available derivatives."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import cross_formula as model
from casmi.inverse import path_marginal
from scripts.discovery import cross_formula_issue, event_grade, fit_routes_menu, route_training


def _example():
    base = torch.tensor(
        [[0.0, 1.0, 0.4, -torch.inf], [-0.2, -torch.inf, -torch.inf, -torch.inf], [0.6, 0.7, -0.5, 0.0]]
    )
    groups = torch.tensor([[9, 4, 9, -1], [14, -1, -1, -1], [3, 3, 3, 8]], dtype=torch.int32)
    targets = torch.tensor([2, 4, 3])
    active = torch.tensor([True, True, False])
    return base, groups, targets, active


@pytest.mark.parametrize("arm", model.ARMS)
def test_risk_support_and_gradients(arm):
    base, groups, targets, active = _example()
    delta = torch.tensor([[0.3, 0.7, -0.1, 0.0], [2.0, 0, 0, 0], [0.1, -0.2, 0.4, 0.9]])
    if arm == "separated":
        delta = torch.stack((delta, 0.7 * delta))
    delta.requires_grad_(True)
    head = model.Coverage()
    description = head.describe(base, torch.logsumexp(base, 1) + 0.35)
    report = model.objective(
        arm, delta, base, groups, targets, active, coverage=head, description=description
    )
    report[0].backward()
    assert torch.isfinite(report).all() and torch.isfinite(delta.grad).all()
    assert report[3] == 1 and report[2] == 0
    assert not delta.grad[..., 2, :].any() and not delta.grad[..., groups < 0].any()
    if arm == "outside":
        assert report[0] > report[1]
        assert delta.grad[1, 0] > 0 and head.log_sensitivity.grad is not None
    else:
        assert report[0] == report[1]
        assert not delta.grad[..., 1, :].any()
    if arm == "restricted":
        assert delta.grad[0, 1] == 0
        torch.testing.assert_close(report[1], torch.log(torch.tensor(2.0)))
    if arm in ("blind", "cross"):
        assert delta.grad[0, 1] > 0 and delta.grad[0, 2] < 0


def test_hierarchy_is_exact_sum_of_both_conditional_log_likelihoods():
    base, groups, targets, active = _example()
    delta = torch.randn(2, *base.shape, requires_grad=True)
    report = model.objective("separated", delta, base, groups, targets, active)
    order = base[0] + delta[0, 0]
    marginal = order + delta[1, 0]
    within = order[[0, 2]].logsumexp(0) - order[2]
    formula = marginal.logsumexp(0) - marginal[[0, 2]].logsumexp(0)
    expected = within + formula
    torch.testing.assert_close(report[0], expected)
    torch.testing.assert_close(torch.autograd.grad(report[0], delta), torch.autograd.grad(expected, delta))


def test_coverage_identifies_absolute_delta_but_not_arbitrary_retrieval_origin():
    base, groups, *_ = _example()
    net = model.Coverage()
    full = base.logsumexp(1) + 0.6
    shift = torch.tensor([[7], [-4], [0.33]])
    original = net(*net.describe(base, full), base)
    shifted = net(*net.describe(base + shift, full + shift[:, 0]), base + shift)
    torch.testing.assert_close(original, shifted)
    assert (net(*net.describe(base, full), base + 1.0) > original).all()
    assert not groups.requires_grad


def test_physical_readout_preserves_unconditioned_and_disjoint_slots():
    primary, peaks, environment, second, neighbors, _ = _args()
    net = model.Reader("separated")
    args = primary, peaks, environment, second, neighbors
    nominal = net(*args)
    pair = net.response(*args)
    torch.testing.assert_close(pair[0], nominal)
    assert not pair[..., 1:].any()
    groups = torch.tensor([[8, -1, -1]])
    score = path_marginal.tensor_prices(groups, torch.zeros_like(nominal), pair)
    torch.testing.assert_close(score, nominal)
    event_grade.declaration(cross_formula_issue)


def test_answers_are_post_issue_slots_and_outer_arms_cannot_be_substituted(monkeypatch):
    monkeypatch.setattr(fit_routes_menu, "N", 3)
    monkeypatch.setattr(fit_routes_menu, "K", 4)
    base, _, targets, _ = _example()

    class Table:
        proof = dict(role="fit", n=3, menu="ordered")
        offsets = SimpleNamespace(joint=base.numpy(), transfer=base.numpy(), menu="ordered")

        def __len__(self):
            return 3

    labels = SimpleNamespace(sha256="answer", menu="ordered", target=targets.numpy().astype(np.uint8))
    assert route_training.linked_targets(Table(), labels, "answer").tolist() == [2, 4, 3]
    for field, bad in (("sha256", "other"), ("menu", "other"), ("target", np.array([3, 4, 3], np.uint8))):
        tamper = SimpleNamespace(**{**vars(labels), field: bad})
        with pytest.raises(ValueError):
            route_training.linked_targets(Table(), tamper, "answer")
