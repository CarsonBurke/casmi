import math

import pytest
import torch
from torch.nn import functional as F

from casmi.models.inverse import isomer, refit


def make(arm):
    model = isomer.Isomer(arm, width=8, hidden=16, channels=(3, 5, 2, 2), heads=2)
    model.prior.copy_(torch.linspace(-4.0, 1.0, 12))
    return model.eval()


def batch():
    indices = torch.tensor([[0, 2, 8], [3, 7, 8], [0, 1, 3], [2, 1, 8]])
    weights = torch.tensor([[0.2, 0.3, 0.0], [0.1, 0.25, 0.0], [1.0, 0.1, 0.15], [0.2, 0.1, 0.0]])
    bits = torch.eye(12)[:4]
    groups = torch.tensor([0, 0, 2, 0])
    live = torch.tensor([True, True, True, False])
    return indices, weights, bits, groups, live


def test_catalogue_embedding_control_and_empty_draw():
    m = make("catalogue")
    old = refit.Inverse("joint", width=8, hidden=16, bits=12).eval()
    old.load_state_dict(m.state_dict())
    x = batch()
    a = refit.objective(old, *x, kernel="dense")
    b = isomer.objective(m, *x, torch.empty((0, 12)), torch.empty(0, dtype=torch.long), torch.empty(0))
    torch.testing.assert_close(a, b[:4])
    torch.testing.assert_close(b[3], b[4])
    assert torch.equal(m(*x[:3]), old(*x[:3]))


def test_importance_mass_with_dupes_outside_formula_and_gradients():
    scores = torch.tensor(
        [[1.0, 0.0, 0.3], [1.0, 0.2, 0.0], [0.1, -0.4, 0.8]], dtype=torch.float64, requires_grad=True
    )
    extra = torch.tensor(
        [[2.0, 45.0, 1.0], [2.0, 23.0, 3.0], [7.0, 32.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    y = torch.tensor([0, 0, 5])
    live = torch.tensor([True, True, False])
    neg = torch.tensor([0, -1, 5])
    w = torch.tensor([math.log(3.0), 0.0, math.log(7.0)], dtype=scores.dtype)
    expanded = isomer._expanded(scores, extra, y, live, neg, w)
    explicit = torch.cat((scores[:2, :2], extra[:2, :1].expand(-1, 3)), 1)
    objective = F.cross_entropy(explicit, torch.tensor([0, 1]), reduction="none")
    torch.testing.assert_close(expanded[:2], objective)
    assert expanded[2] == 0.0
    grads = torch.autograd.grad(expanded.sum(), (scores, extra), retain_graph=True)
    expected = torch.autograd.grad(objective.sum(), (scores, extra))
    for a, b in zip(grads, expected, strict=True):
        torch.testing.assert_close(a, b)


def test_explicit_shared_evidence_cancels_even_at_unequal_density():
    m = make("contrast")
    q, _ = m.spectrum(*batch()[:2])
    a = torch.eye(12)[:2].clone()
    a[0, 2:4] = 1
    b = a.clone()
    b[:, 5:10] = 1
    delta_a = m.candidate(a)[0, :12] - m.candidate(a)[1, :12]
    delta_b = m.candidate(b)[0, :12] - m.candidate(b)[1, :12]
    assert torch.equal(delta_a, delta_b)
    torch.testing.assert_close(q[:, :12] @ delta_a, q[:, :12] @ (a[0] - a[1]))


@pytest.mark.parametrize("arm", isomer.ARMS)
def test_all_finite_and_permutation(arm):
    m = make(arm)
    i, w, b, g, live = batch()
    g[-1] = -1
    rivals = torch.eye(12)[4:9]
    groups = torch.tensor([0, 2, 2, 0, -1])
    log_mass = torch.tensor([0.5, 1.0, 1.0, 0.5, 0.0])
    a = isomer.objective(m, i, w, b, g, live, rivals, groups, log_mass)
    assert torch.isfinite(a).all() and a[4] >= a[3]
    a[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    p = torch.tensor([3, 1, 4, 0, 2])
    z = isomer.objective(m, i, w, b, g, live, rivals[p], groups[p], log_mass[p], kernel="bag")
    torch.testing.assert_close(a, z, rtol=1.0e-5, atol=5.0e-5)
    if arm == "contrast":
        assert m.precision.weight.grad.norm() > 0


def test_invalid_width():
    with pytest.raises(ValueError):
        isomer.Isomer("contrast", width=5, hidden=9, heads=2)


@pytest.mark.parametrize("arm", isomer.ARMS)
@pytest.mark.parametrize("amp", (False, True))
def test_fixed_prefix_optimization_preserves_score_and_gradients(arm, amp):
    model = make(arm)
    q = torch.linspace(-2.0, 1.0, 4 * 28).view(4, 28).requires_grad_()
    bank = (torch.arange(6 * 12).view(6, 12) % 5 < 2).float()
    gradient = torch.linspace(-0.5, 2.0, 24).view(4, 6)
    params = (q, *model.structure.parameters())
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        expected = q @ model.candidate(bank).T
        optimized = model.negative_scores(q, bank)
    torch.testing.assert_close(expected, optimized, rtol=0.0, atol=0.0)
    g1 = torch.autograd.grad(expected, params, gradient)
    g2 = torch.autograd.grad(optimized, params, gradient)
    for x, y in zip(g1, g2, strict=True):
        torch.testing.assert_close(x, y, rtol=0.0, atol=0.0)
