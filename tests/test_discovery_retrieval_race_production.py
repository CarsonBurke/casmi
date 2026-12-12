import numpy as np
import torch
from torch.nn import functional as F

from scripts.discovery import retrieval_race_gate as gate
from scripts.discovery import retrieval_race_production as trainer
from scripts.discovery import retrieval_race_raw as raw


def test_weighted_conditional_has_no_missing_or_padding_gradient():
    z = torch.tensor(
        [[1.0, 3.0, 2.0], [0.0, 1.0, 5.0], [-1.0, 2.0, 9.0], [9.0, 4.0, 1.0]], requires_grad=True
    )
    adjust = torch.tensor([[0.2, 0.7, 0.1], [0.3, 0.2, 0.4], [0.5, 0.2, 0.1], [0.1, 0.5, 0.2]])
    weights = torch.tensor([4.0, 1.0, 0.5, 0.0])
    mask = torch.tensor([[True, True, False], [False] * 3, [True] * 3, [True] * 3])
    loss = trainer.conditional_choice(z, adjust, mask, weights)
    expected = (
        -4 * F.log_softmax((z + adjust)[0, :2], dim=0)[0] - 0.5 * F.log_softmax((z + adjust)[2], dim=0)[0]
    )
    torch.testing.assert_close(loss, expected)
    actual = torch.autograd.grad(loss, z)[0]
    torch.testing.assert_close(actual, torch.autograd.grad(expected, z)[0])
    assert not actual[~mask].count_nonzero() and not actual[-1].count_nonzero()


def test_factored_head_is_mean_of_independent_energies():
    rng = torch.Generator().manual_seed(417)
    shared = torch.randn((6, 9216), generator=rng, dtype=torch.float64)
    q = [torch.randn((3, 10240), generator=rng, dtype=torch.float64) for _ in range(3)]
    c = [torch.cat([shared, torch.randn((6, 1024), generator=rng, dtype=torch.float64)], dim=1) for _ in q]
    a = raw.compact_query(q) @ raw.compact_candidate(c).T
    torch.testing.assert_close(a, sum(x @ y.T for x, y in zip(q, c, strict=True)) / len(c))


def test_equal_means_do_not_mutate_or_rescale_earlier_arms():
    tapes = {k: np.arange(10, dtype=np.float32) + i for i, k in enumerate(raw.ARMS)}
    old = np.arange(10, dtype=np.float32) + 8
    expected = np.stack(list(tapes.values()))
    values = dict(gate.proposals(tapes, old))
    np.testing.assert_array_equal(values["three"], expected.mean(0))
    np.testing.assert_array_equal(values["four"], (expected.sum(0) + old) / 4)
    np.testing.assert_array_equal(np.stack(list(tapes.values())), expected)
