"""dc2's objective and batches (`casmi.aligned.dc2`)."""

import numpy as np
import pytest
import torch

from casmi.aligned.dc2 import centred, group_ranks, objective


def _views(own, group, donors):
    return {"own": torch.tensor(own), "group": torch.tensor(group), "donors": torch.tensor(donors, dtype=torch.float32)}


def test_centred_cancels_structure_offsets():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(5, 4, generator=g, dtype=torch.float64)
    group = torch.tensor([0, 0, 0, 1, 1])
    donors = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0], dtype=torch.float64)
    offset = torch.randn(1, 4, generator=g, dtype=torch.float64) * 50
    a, b = centred(s, group, donors, 5), centred(s + offset, group, donors, 5)
    torch.testing.assert_close(a, b)
    # bag 0: minus the mean of bags 1, 2
    torch.testing.assert_close(a[0], s[0] - (s[1] + s[2]) / 2)
    torch.testing.assert_close(a[3], s[3] - s[4])


def test_objective_finite_with_padding_and_missing_candidates():
    B = 4
    nll = torch.tensor([[10.0, 12.0, 30.0], [11.0, 9.0, 31.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
    count = torch.tensor([[5.0, 5.0, 0.0], [5.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    v = _views([0, 1, 0, 0], [0, 0, B, B], [1.0, 1.0, 0.0, 0.0])
    loss, stats = objective(nll, count, v, 1.0)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(nll.grad).all()
    assert nll.grad[2:].abs().sum() == 0 and nll.grad[:, 2].abs().sum() == 0
    # MLE alone: own nlls 10 and 9 over 10 tokens
    mle, _ = objective(nll.detach(), count, v, 0.0)
    assert mle.item() == pytest.approx(1.9)
    # centred: c[0] = s0 - s1 = (1, -3), c[1] = s1 - s0 = (-1, 3); own 0 and 1
    ce = 2 * (np.logaddexp(1, -3) - 1)
    assert loss.item() == pytest.approx(1.9 + ce / 10, rel=1e-5)
    assert stats["top1_centred"].item() == 1.0


def test_raw_objective_reads_uncentred_scores():
    B, N = 2, 2
    nll = torch.tensor([[10.0, 12.0], [11.0, 9.0]], requires_grad=True)
    count = torch.full((B, N), 5.0)
    v = _views([0, 1], [0, 0], [1.0, 1.0])
    loss, _ = objective(nll, count, v, 1.0, centre=False)
    loss.backward()
    # raw: s[0] = (-10, -12), own 0; s[1] = (-11, -9), own 1
    ce = (np.logaddexp(-10, -12) + 10) + (np.logaddexp(-11, -9) + 9)
    assert loss.item() == pytest.approx(1.9 + ce / 10, rel=1e-5)
    assert torch.isfinite(nll.grad).all()


def test_group_ranks_follow_each_bags_own_column_not_its_row():
    """Bag order within a group is not candidate order: permuting the bags (rows and their own columns together)
    permutes the reads and changes no rank."""
    rng = np.random.default_rng(0)
    S = rng.normal(size=(3, 5))
    own = np.array([0, 1, 2])
    bags, pairs = group_ranks(S, own)
    perm = np.array([2, 0, 1])
    bags_p, pairs_p = group_ranks(S[perm], own[perm])
    assert sorted((perm[i], r, c) for i, r, c in bags_p) == sorted(bags)
    assert sorted((perm[i], perm[j], *x) for i, j, *x in pairs_p) == sorted(pairs)
    # bag 0's own structure tops its row: rank 1
    S2 = S.copy()
    S2[0, 0] = 10.0
    assert group_ranks(S2, own)[0][0][1] == 1


def test_group_ranks_refuse_bags_sharing_a_structure():
    with pytest.raises(ValueError, match="distinct"):
        group_ranks(np.zeros((2, 3)), np.array([1, 1]))
