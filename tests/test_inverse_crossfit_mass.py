"""Exact loss, derivative, padding and proposal checks for conditional catalogue fits."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import crossfit_mass as objective
from casmi.inverse import isomer, pair_objective
from scripts.discovery import crossfit_mass_bank as bank
from scripts.discovery import crossfit_mass_train as trainer


def test_uniform_exact_native_objective_and_gradients():
    model = isomer.Isomer("catalogue", width=16, hidden=8, channels=(4, 4), heads=2).eval()
    owners = torch.tensor([[1, 3], [5, 12], [2, 9], [4, 11], [1, 3]])
    weight = torch.ones_like(owners, dtype=torch.float32)
    bits = torch.eye(8)[:5]
    group = torch.tensor([0, 1, 0, 2, 0])
    live = torch.tensor([True, True, True, True, False])
    negatives = torch.eye(8).flip(0)[:4]
    family = torch.tensor([0, 0, 1, -1])
    adjusted = torch.tensor([2.0, 2.0, 1.0, 1.0]).log()
    args = model, owners, weight, bits, group, live, negatives
    reference = pair_objective.objective(*args, family, adjusted)
    aligned = objective.objective(
        *args,
        shared=4,
        local=torch.tensor([[0, 1], [2, 0], [0, 1], [0, 0], [0, 1]]),
        mask=torch.tensor([[1, 1], [1, 0], [1, 1], [0, 0], [1, 1]], dtype=torch.bool),
        residual=torch.tensor([4, 1, 4, 0, 4]),
        private_adjustment=None,
        uncertainty=False,
        kernel="dense",
    )
    torch.testing.assert_close(reference, aligned)
    old = torch.autograd.grad(reference[0], tuple(model.parameters()))
    new = torch.autograd.grad(aligned[0], tuple(model.parameters()))
    for a, b in zip(old, new, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_owner_products_return_dense_owner_diagonal_and_only_learned_gradients(dtype):
    q = torch.arange(28, dtype=dtype).view(4, 7).remainder(4).requires_grad_()
    z = torch.arange(12 * 7, dtype=dtype).view(12, 7).remainder(3)
    fixed = z[:, :3].detach()
    learned = z[:, 3:].detach().requires_grad_()
    dense = q @ torch.cat([fixed, learned], 1).T
    expected = dense.gather(1, torch.arange(12).view(4, 3))
    actual = objective._PrivateScore.apply(q, fixed, learned)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (q, learned)),
        torch.autograd.grad(expected.sum(), (q, learned)),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("m,k", [(0, 0), (1, 1), (2, 2), (20, 2), (10_000, 24), (10_000, 32)])
def test_log_normalizer_and_gradient_match_direct_mass(m, k):
    target = torch.tensor([[1.7]], dtype=torch.float64, requires_grad=True)
    sample = torch.linspace(-3, 6, 32, dtype=torch.float64).view(1, 32).requires_grad_()
    mask = torch.arange(32)[None] < k
    head = torch.tensor([[-0.3, 0.8]], dtype=torch.float64, requires_grad=True)
    actual = objective.expanded(
        target,
        torch.tensor([0]),
        torch.tensor([True]),
        sample,
        mask,
        torch.tensor([m]),
        head,
        uncertainty=True,
    ).sum()
    residual = sample[mask].exp()
    aggregate = target.exp().sum() + head.exp().sum() + m / max(k, 1) * residual.sum()
    variance = m * (m - k) * residual.var() / k if k > 1 else 0
    expected = 0.5 * (aggregate.square() + variance).log() - target.sum()
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, (target, sample, head))
    expected_grad = torch.autograd.grad(expected, (target, sample, head))
    torch.testing.assert_close(actual_grad, expected_grad)
    assert (actual_grad[1] >= 0).all() and (actual_grad[2] >= 0).all()
    assert not actual_grad[1][~mask].any()


def test_heavy_rival_keeps_weak_rival_derivatives_nonnegative():
    sample = torch.tensor([[45.0] + [0.0] * 31], requires_grad=True)
    loss = objective.expanded(
        torch.tensor([[0.0]]),
        torch.tensor([1]),
        torch.tensor([True]),
        sample,
        torch.ones_like(sample, dtype=torch.bool),
        torch.tensor([10000]),
        None,
        uncertainty=True,
    )
    loss.sum().backward()
    assert sample.grad[0, 0] > 0.999 and (sample.grad[0, 1:] > 0).all()


def test_batch_offsets_reject_wrong_physical_slots():
    ids = np.array([[[0, 1, 2, 3]]])
    groups = np.array([1, 4, 0, 1])
    off = np.array([0, 0, 1, 2, 4, 7])
    neg = np.array([[[0, 4, 5, 6, 7, 7]]], np.int32)
    np.testing.assert_array_equal(trainer.shared_offsets(ids, groups, off, neg), [[[0, 1, 0, 0]]])
    with pytest.raises(ValueError, match="foreign"):
        trainer.shared_offsets(ids, groups, off, neg - 1)


@pytest.mark.parametrize("arm", objective.ARMS)
def test_all_modes_on_exhaustive_rare_and_overlapping_inventories(monkeypatch, arm):
    prefix = np.tile(np.arange(31, dtype=np.int32), (4, 1))
    turn = np.zeros((4, 8), dtype=np.uint8)
    cycle = trainer.rotating_head(prefix, turn)
    assert np.array_equal(np.unique(cycle[:, 3]), np.arange(31))
    monkeypatch.setattr(trainer.isomer_fit, "project", lambda bits, x: x)
    table = SimpleNamespace(
        bits=None,
        population=torch.tensor([0, 1, 32, 33]),
        rank=torch.arange(32),
        prefix=torch.tensor(prefix),
        cycle=torch.tensor(cycle),
        strata=torch.tensor(np.diff(bank.BOUNDARIES)).float().log(),
    )
    train = SimpleNamespace(
        table=table,
        arm=arm,
        stratified=arm == "stratified",
        ids=torch.arange(4),
        local=torch.zeros(4, dtype=torch.int32),
        phase=torch.tensor(0),
        addr=torch.arange(32),
    )
    selected, local, mask, residual, adjustment = trainer.Update.gather(train, 32)
    assert local.shape == (4, 32)
    assert torch.equal(mask.sum(1)[:3], table.population[:3])
    expected = 0 if arm == "uniform" else (31 if arm == "stratified" else 8)
    assert mask.sum(1)[3] == 32 - expected and residual[3] == 33 - expected
    if expected:
        assert torch.isneginf(adjustment[:3]).all()
        assert selected.numel() == 64
        assert torch.isfinite(adjustment[3]).all()
        assert torch.allclose(adjustment[3], table.strata if arm == "stratified" else torch.zeros(1))
