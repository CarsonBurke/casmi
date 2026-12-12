"""Independent literal all-owner x all-structure prices and Jacobians."""

import pytest
import torch

from casmi.inverse import crossfit_mass, isomer
from casmi.inverse import rival_gradient as rg


def drawing():
    torch.manual_seed(32)
    # Seven live owners in four groups plus a physical tail pad.
    group = torch.tensor([0, 0, 0, 1, 1, 2, 3, 0])
    live = torch.arange(8) < 7
    local = torch.tensor([[0, 1, 2], [3, 4, 0], [5, 6, 7], [0, 0, 0]])[group]
    population = torch.tensor([9, 2, 6, 0])[group]
    mask = torch.arange(3) < population[:, None]
    head = torch.tensor([[0, 8], [8, 9], [1, 2], [3, 4], [3, 4], [6, 10], [0, 0], [0, 8]])
    includes = population > 3
    keep = mask & ~((local[:, :, None] == head[:, None, :]) & includes[:, None, None]).any(-1)
    return group, live, local, population, mask, head, includes, keep


def absolute(mat, group, live, local, population, mask, head, includes, keep, hard):
    # Derivatives on literal all-by-all scores. Inactive queries are skipped.
    terms = []
    for i in torch.where(live)[0]:
        same = (group == group[i]) & live
        all_prices = [mat[i, : len(group)][same]]
        count = int(population[i])
        offered = mask[i]
        if hard and includes[i]:
            count -= len(head[i])
            offered = keep[i]
            all_prices.append(mat[i, len(group) + head[i]])
        if count:
            size = int(offered.sum())
            scale = torch.tensor(count / size, dtype=mat.dtype).log()
            all_prices.append(mat[i, len(group) + local[i, offered]] + scale)
        terms.append(torch.cat(all_prices).logsumexp(0) - mat[i, i])
    return torch.stack(terms).sum()


@pytest.mark.parametrize("arm", rg.ARMS)
def test_against_dense_counterfactual_gradient(arm):
    case = drawing()
    group, live, local, population, mask, head, includes, keep = case
    n, fixed = len(live), 3
    q = torch.randn(n, 7, dtype=torch.float64)
    q[:, -1] = 1.0  # The final candidate coordinate is a pure identity offset.
    q.requires_grad_(True)
    c = torch.randn(n + 11, 7, dtype=q.dtype, requires_grad=True)
    direct, shared = c[:n], c[n:]
    individual = shared[head.reshape(-1)]
    p = rg.projection(group, live, q.dtype)
    only = arm == "query"
    full, base, chosen = rg._Common.apply(q, direct[:, :fixed], direct[:, fixed:], p, None, only)
    _, random, tail = rg._Common.apply(q, shared[:, :fixed], shared[:, fixed:], p, local, only)
    private = rg._Private.apply(q, individual[:, :fixed], individual[:, fixed:], p, only)
    reference = q @ c.T
    torch.testing.assert_close(full, reference[:, :n])
    torch.testing.assert_close(random, reference[:, n:].gather(1, local))
    torch.testing.assert_close(private, reference[:, n:].gather(1, head))
    adjustment = private.masked_fill(~includes[:, None], -torch.inf)
    u = crossfit_mass.expanded(base, group, live, random, mask, population, None, uncertainty=False)
    h = crossfit_mass.expanded(
        chosen, group, live, tail, keep, population - 2 * includes.long(), adjustment, uncertainty=False
    )
    independent = torch.randn_like(full) * live[:, None] * live[None, :]
    loss = (full * independent).sum() + (u + h).sum()
    observed_q, observed_c = torch.autograd.grad(loss, (q, c))
    expected_u = absolute(reference, *case, False)
    expected_h = absolute(reference, *case, True)
    torch.testing.assert_close(u.sum(), expected_u)
    torch.testing.assert_close(h.sum(), expected_h)
    gu = torch.autograd.grad(expected_u, reference, retain_graph=True)[0]
    gh = torch.autograd.grad(expected_h, reference)[0]
    correction = gh - gu
    for g in group.unique():
        selection = live & (group == g)
        correction[selection] -= correction[selection].mean(0)
    gu[:, :n] += independent
    expected_q = (gu + correction) @ c
    expected_c = (gu if only else gu + correction).T @ q
    expected_c[:, :fixed] = 0
    torch.testing.assert_close(observed_q, expected_q, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(observed_c, expected_c, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(observed_c[:, -1], gu.sum(0), rtol=1e-12, atol=1e-12)
    # Includes a private treatment for a singleton. The update must still be the uniform one.
    torch.testing.assert_close(observed_q[5], (gu @ c)[5], rtol=1e-12, atol=1e-12)
    assert (observed_q[-1] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("arm", rg.ARMS)
@pytest.mark.parametrize("exact", [True, False])
def test_forward_is_leaders_and_exhaustive_gradient_is_original(dtype, arm, exact):
    group, live, local, n, mask, head, active, keep = drawing()
    if exact:
        n = n.clamp_max(3)
        keep = mask
        active = n > 3
    data = torch.randint(0, 2, (19, 8)).float()
    model = isomer.Isomer("catalogue", width=16, hidden=8, channels=(4, 4)).eval()
    negative = torch.cat((data[8:16], data[8:][head.flatten()]))
    inputs = (model, torch.randint(0, 16, (8, 5)), torch.rand(8, 5), data[:8], group, live, negative)
    common = dict(shared=8, local=local, residual=n - 2 * active.long(), kernel="dense")
    adjustment = torch.where(active[:, None], 0.0, -torch.inf)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        projected = rg.objective(
            *inputs, arm=arm, mask=mask, population=n, remainder_mask=keep, adjustment=adjustment, **common
        )
        original = crossfit_mass.objective(
            *inputs, mask=keep, private_adjustment=adjustment, uncertainty=False, **common
        )
    assert torch.equal(projected, original)
    gradients = torch.autograd.grad(projected[0], tuple(model.parameters()))
    assert all(g.isfinite().all() for g in gradients)
    if exact:
        reference = torch.autograd.grad(original[0], tuple(model.parameters()))
        for g, target in zip(gradients, reference, strict=True):
            torch.testing.assert_close(g, target, rtol=1e-6, atol=2e-6)


def test_mean_excludes_masked_records_and_unsupported_policies():
    p = rg.projection(torch.tensor([2, 3, 2, 2]), torch.tensor([True, True, False, True]), torch.float64)
    assert torch.equal(p, p.T) and torch.equal(p @ p, p)
    assert p[0, 3] == 0.5 and p[1, 1] == 1.0 and p[2].sum() == 0
    with pytest.raises(ValueError, match="unknown gradient policy"):
        rg.prices(None, None, None, None, None, None, None, None, "other")
