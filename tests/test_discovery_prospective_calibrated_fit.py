import numpy as np
import pytest

from scripts.discovery import prospective_calibrated_fit as fit


def test_costs_and_partition_isolation_with_virtual_and_masked_rows():
    rng = np.random.default_rng(7)
    lengths = rng.integers(1, 4, size=23)
    starts = np.r_[0, lengths.cumsum()[:-1]]
    extra = rng.integers(0, 200, size=len(lengths))
    one, two = rng.integers(2, 80, size=(2, lengths.sum(), 2))
    cost = np.add.reduceat(one + two, starts, axis=0)
    selection = np.arange(len(lengths)) % 2 == 0
    batches = [fit.schedule(cost, selection, 2, 5), fit.schedule(cost, ~selection, 1, 5)]
    cap, k, h, useful = fit.capacities(one, two, starts, lengths, cost, extra, batches)
    assert all(0.1 < x <= 1 for x in useful)
    assert k > 5 and h >= 128 and len(cap) == 4
    for (ids, active), mask in zip(batches, (selection, ~selection), strict=True):
        assert mask[ids].all() and active[0].sum() == mask.sum()
        assert lengths[ids].sum(2).max() <= k and extra[ids].sum(2).max() <= h
        for batch in ids.reshape(-1, 5):
            virtual = np.concatenate([np.arange(starts[j], starts[j] + lengths[j]) for j in batch])
            assert np.all(np.r_[one[virtual].sum(0), two[virtual].sum(0)] <= cap)
    with pytest.raises(ValueError, match="changed virtual"):
        fit.capacities(one, two, starts, lengths, cost + 1, extra, batches)
