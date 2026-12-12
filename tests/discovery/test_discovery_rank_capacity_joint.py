"""Strict cross-library protection and inheritance fixtures."""

import numpy as np

from scripts.discovery import rank_capacity as cap
from scripts.discovery import rank_capacity_extension as ext
from scripts.discovery.rank_capacity_joint import joint


def test_joint_vs_library_protection_and_zero_price_inheritance():
    x = np.zeros((8, 29))
    # The third pair cannot be repaired together with both other libraries
    # without the interaction. The last pair needs no interaction.
    x[:, [6, 22]] = [[1, 0], [0, 0], [0, 1], [0, 0], [0, 0], [1, 1], [0, 2], [4, 0]]
    y = np.array([0, 2, 4, 6])
    q = np.arange(4)
    p = dict(
        active=np.ones(4, bool),
        lib=np.arange(4),
        member=np.array([True, True, False, False]),
        writer=np.array([False, False, False, True]),
        weight=np.full(4, 0.25),
        rr=np.array([1.0, 1.0, 0.5, 0.5]),
        held=x.sum(axis=1),
    )
    d = [cap.Differences(z, y, y + 1) for z in (x, ext.augmented(x))]
    single = ext.protect(p, d, q, deadline=float("inf"))
    assert single["cohorts"]["all"]["original"]["blocked"] == 0
    result = joint(p, d, q, deadline=float("inf"))
    all_cases = result["cohorts"]["all"]
    assert result["calls"] == [3]
    assert all_cases["resolved"] == 1
    assert all_cases["original"]["blocked"] == 1
    assert all_cases["product"]["feasible_paid"] == 2
    assert all_cases["original"]["loss_floor"] == 1 / 16
    stopped = joint(p, d, q, deadline=0)["cohorts"]["all"]
    assert stopped["original"]["unknown"] == stopped["product"]["unknown"] == 2
