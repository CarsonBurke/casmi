import itertools

import numpy as np

from scripts.discovery import retrieval_race_bank as race


def test_race_arrivals_match_deleting_live_distribution_and_choice_law():
    rng = np.random.default_rng(221)
    for n, k in ((4, 8), (8, 8), (9, 8), (13, 5), (100, 8)):
        u = rng.random((12, k - 1))
        t = rng.exponential(size=(12, k))
        w = np.exp(rng.normal(size=n) * 2.0)
        chosen = np.full((12, k), -1, np.int32)
        offsets = np.zeros((12, k), np.float32)
        for target in (0, n // 2, n - 1):
            race.draw(w, target, u, t, chosen, offsets)
            for e, row in enumerate(chosen):
                assert row[0] == target
                if n <= k:
                    assert set(row[:n]) == set(range(n)) and np.all(row[n:] == -1) and not np.any(offsets)
                    continue
                remaining = np.arange(n)
                remaining = remaining[remaining != target]
                elapsed = 0.0
                for j in range(k):
                    elapsed += t[e, j] / w[remaining].sum()
                    if j + 1 < k:
                        i = np.searchsorted(np.cumsum(w[remaining]) / w[remaining].sum(), u[e, j])
                        assert row[j + 1] == remaining[i]
                        remaining = np.delete(remaining, i)
                seen = -np.expm1(-elapsed * w[row])
                likelihood = np.array([np.prod(np.delete(seen, i)) for i in range(k)])
                assert np.allclose(
                    np.exp(offsets[e]) / np.exp(offsets[e]).sum(), likelihood / likelihood.sum()
                )


def test_shared_rivals_full_support_and_no_inventory_answer():
    rows = np.array([0.2, 0.0, 0.1, 0.4, 0.2, 0.3, 0.9, 0.4, 0.5], np.float32)
    tape = np.tile(rows, 3)
    answers = np.array([101, -1, 107])
    first = np.full(3, 100)
    rng = np.random.default_rng(112)
    u = rng.random((3, 5, 7))
    t = rng.exponential(size=(3, 5, 8))
    chosen = np.full((2, 3, 5, 8), -1, np.int32)
    offset = np.zeros_like(chosen, dtype=np.float32)
    race.sample(tape, np.arange(4) * 9, first, answers, u, t, chosen, offset)
    assert np.all(chosen[:, 1] == -1) and np.all(offset[:, 1] == 0)
    for a, i in itertools.product(range(2), (0, 2)):
        assert np.all(chosen[a, i, :, 0] == answers[i])
        assert all(len(np.unique(c)) == 8 for c in chosen[a, i])
        assert np.all(np.isfinite(offset[a, i])) and np.all(offset[a, i] >= 0)


def test_conditional_loss_and_gradient_include_forced_slot_and_skip_unsupported():
    import torch

    from scripts.discovery.retrieval_race import choice

    z = torch.tensor(
        [[0.0, 0.3, -4.0, 1.0], [0.1, 0.2, 3.0, 0.7], [0.6, 1.0, 0.5, 1.0], [1.0, 0.1, 1.0, 0.1]],
        requires_grad=True,
    )
    w = torch.tensor([1.0, 0.5, 0.3, 0.1])
    offset = -torch.log(-torch.expm1(-0.7 * w)).expand_as(z)
    valid = torch.tensor([[True, True, False, True], [False] * 4, [True] * 4, [True, False, False, False]])
    live = torch.tensor([True, True, False, True])
    value = choice(z, offset, valid, live)
    idx = torch.tensor([0, 1, 3])
    p = torch.exp(z[0, idx]) / (-torch.expm1(-0.7 * w[idx]))
    expected = -torch.log(p[0] / p.sum())
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(torch.autograd.grad(value, z)[0], torch.autograd.grad(expected, z)[0])
