from itertools import permutations

import numpy as np
import pytest

from casmi.metric import expected_rr, place
from scripts.discovery.channel_limit import frontier, policy
from scripts.discovery.loss_atlas import account, allocate


def test_loss_split_matches_exhaustive_ordering_including_cutoff_ties():
    counts = np.array(
        [[[1, 0, 0, 0], [10, 6, 0, 7], [0, 1, 27, 9]], [[0, 0, 0, 0], [2, 1, 7, 0], [0, 4, 0, 8]]]
    )
    rr, observed, _ = allocate(counts)
    expected = np.zeros_like(observed)
    for order in permutations(range(4)):
        state = np.zeros((2, 3), int)
        for i in order:
            prev = expected_rr(*state)
            state += counts[:, :, i]
            expected[:, i] += (prev - expected_rr(*state)) / 24
    np.testing.assert_allclose(observed, expected, atol=1e-12)
    np.testing.assert_allclose(rr, expected_rr(*counts.sum(2)))
    np.testing.assert_allclose(observed[0], [0.5, 0, 0, 0])


def test_missing_owners_keep_all_their_loss_at_first_blocking_stage():
    start = np.arange(0, 10, 2)
    truth = np.isin(np.arange(10), [6, 8])
    generated = np.tile([False, True], 5)
    x = account(
        start,
        truth,
        generated,
        np.array(list("AAAAAAAABC")),
        np.array([0, 1] * 4 + [1, 1]),
        np.array([False, True, True, True, True]),
        np.array([False, False, True, True, True]),
    )
    np.testing.assert_array_equal(x["pieces"][:3, :3], np.eye(3))
    np.testing.assert_allclose(x["rr"], [0, 0, 0, 0.5, 0.75])
    np.testing.assert_allclose(x["pieces"][3:], [[0, 0, 0, 0, 0.5, 0, 0], [0, 0, 0, 0, 0, 0, 0.25]])
    np.testing.assert_allclose(x["top1"], [0, 0, 0, 0, 0.5])
    np.testing.assert_allclose(x["top25"], [0, 0, 0, 1, 1])


def test_price_transition_sweep_matches_explicit_ties_in_every_interval():
    start = np.arange(0, 240, 40)
    owner = np.repeat(np.arange(6), 40)
    truth = np.isin(np.arange(240), [0, 44, 84, 142, 169])  # last query has no target
    rng = np.random.default_rng(43)
    scores = rng.integers(-4, 5, len(owner)).astype(float)
    gen = rng.integers(0, 2, len(owner)).astype(bool)
    gen[:40] = False
    shifts, est, oracle = frontier(start, truth, gen, scores, np.eye(6))
    baseline = scores[np.maximum.reduceat(np.where(truth, np.arange(240), 0), start)][owner]
    target_gen = np.logical_or.reduceat(truth & gen, start)
    for shift, y in zip(shifts, est, strict=True):
        adjusted = scores + (gen.astype(int) - target_gen[owner].astype(int)) * shift
        above, tied = place(adjusted, baseline)
        expected = expected_rr(*(np.add.reduceat((z & ~truth).astype(int), start) for z in (above, tied)))
        expected[-1] = 0
        np.testing.assert_allclose(y, expected, atol=1e-12)
    np.testing.assert_allclose(est.max(0), oracle, atol=1e-12)
    assert policy(est[:, 0], np.zeros(len(est), bool), shifts) is None


def test_absent_and_within_channel_only_have_no_price_transition():
    y = np.array([True, False, False])
    shift, v, oracle = frontier(np.array([0, 2]), y, y & False, np.ones(3), np.eye(2))
    assert shift.tolist() == [0]
    np.testing.assert_array_equal(v[0], [0.75, 0])
    np.testing.assert_array_equal(oracle, v[0])
    with pytest.raises(ValueError, match="duplicate"):
        frontier(np.array([0]), np.ones(3, bool), y, np.ones(3), np.ones((1, 1)))
