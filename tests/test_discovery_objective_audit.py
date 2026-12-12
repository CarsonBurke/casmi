import numpy as np
import torch
from torch.nn import functional as F

from casmi.inverse import pair_objective, refit
from scripts.discovery import objective_audit as audit


def test_pair_gradient_matches_original_with_subgradient():
    scores = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 3.0, 5.0], [1.0, 3.0, 4.0]], dtype=torch.float64, requires_grad=True
    )
    loss = pair_objective.paired_loss(
        scores, torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.bool)
    )
    (g,) = torch.autograd.grad(loss.sum(), scores)
    r = scores.detach().numpy()
    i, j = np.triu_indices(3, 1)
    fwd, rev = audit.gradients(i, j, (r[i, j] - r[i, i], r[j, i] - r[j, j]), 3)
    np.testing.assert_allclose(fwd, g.numpy()[i, j])
    np.testing.assert_allclose(rev, g.numpy()[j, i])


def test_weak_measurements_prefer_tie():
    t = 0.56
    z = torch.tensor([-1e-8, 1e-8], dtype=torch.float64, requires_grad=True)
    total = torch.zeros_like(z)
    live = torch.ones(2, dtype=torch.bool)
    comp = torch.zeros(2, dtype=torch.int64)
    for a in (-1, 1):
        for b in (-1, 1):
            weight = (t if a == 1 else 1 - t) * (t if b == 1 else 1 - t)
            for k, d in enumerate(z):
                score = d * 0.5 * torch.tensor([[a, -a], [-b, b]], dtype=d.dtype)
                retrieve, expanded = refit.ranking_loss(score, comp, live)
                pair = pair_objective.paired_loss(score, comp, live)
                total[k] += weight * (retrieve + expanded + pair).mean()
    (deriv,) = torch.autograd.grad(total.sum(), z)
    np.testing.assert_allclose(deriv.numpy(), [1.5 - 4 * t + t * t, 1.5 - 2 * t - t * t], atol=2e-8)
    assert deriv[0] < 0 < deriv[1]
    assert F.softplus(z[1]) - t * z[1] < F.softplus(z[0]) - t * z[0]


def test_physical_slot_shares_and_ties():
    tape = np.array([2.0, 2.0, 0.0, 1.0, 2.0, 1.0, 2.0, 0.0, 1.0, 0.5], dtype=np.float32)
    c, m, d = audit.census(
        tape, np.array([0, 4, 8, 10]), np.array([0, 0, 4]), np.array([0, 1, -1]), np.array([3, 3, 2, 0, 0, 2])
    )
    assert c[0, 3].tolist() == [1, 0, 1]
    assert c[1, 3].tolist() == [1, 1, 0]
    assert c[1, 2].tolist() == [1, 1, 0]
    assert c[2].sum() == 0
    assert m[0, 3] == 1 / d[0]
    np.testing.assert_allclose(m.sum(1) + 1 / d, 1.0)
