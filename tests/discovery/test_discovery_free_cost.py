"""Synthetic stop and prefix accounting. No collections or acquisition inputs."""

import numpy as np
import pytest

from scripts.discovery import free_cost as cost


def test_stops_are_not_first_eos_and_missing_rows_still_charge_work():
    raw = np.array([[1, 3, 2, 2, 0], [1, 3, 4, 2, 0], [1, 3, 3, 4, 4]], np.uint8)
    done = np.array([True, True, False])
    first, issued = cost.positions(raw, done)
    assert first.tolist() == [2, 3, 4] and issued.tolist() == [3, 3, 4]
    for bad in ([1, 3, 2, 8, 0], [1, 3, 2, 0, 2], [1, 1, 2, 0, 0], [1, 3, 3, 0, 0]):
        with pytest.raises(ValueError):
            cost.positions(np.array([bad]), np.array([True]))
    with pytest.raises(ValueError, match="early PAD"):
        cost.positions(np.array([[1, 3, 3, 0]]), np.array([False]))
    # Two owners × two rounds plus 30 invisible owners. The invisible rows
    # extend the second round one extra graph beyond either surviving owner.
    live = np.full((2, 64), 15)
    live[1, 0] = 25
    live[0, -1] = 20
    observed = np.full_like(live, 46)
    work = cost.ledger(cost.rounds(live), cost.rounds(observed))
    assert work["executed"] == 2 * 46 * 1024
    assert work["active"] == live.sum()
    assert work["waiting"] == (25 + 20) * 64 - live.sum()
    assert work["rounding"] == (46 - 25 + 23 - 20) * 64
    assert work["padded_tail"] == 23 * 64
    assert work["padded_lanes"] == 30 * 32 * 2 * 46
    observed[0, 0] = 23
    with pytest.raises(ValueError, match="graph stop"):
        cost.ledger(cost.rounds(live), cost.rounds(observed))
    with pytest.raises(ValueError, match="graph stop"):
        cost.ledger(np.full((1, 32, 32), 23), np.full((1, 32, 32), 46))


def test_branch_ledger_matches_explicit_set_with_duplicates_and_incomplete_draws():
    rows = np.array(
        [
            [3, 4, 2, 2],
            [3, 4, 2, 2],
            [3, 4, 5, 2],
            [3, 4, 2, 2],
            [4, 2, 2, 2],
            [3, 4, 5, 8],
            [3, 4, 5, 7],
            [3, 4, 5, 8],
        ],
        np.uint8,
    )
    first = np.array([3, 3, 4, 3, 2, 4, 4, 4])
    done = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    groups = np.array([2, 3, 2, 2, 2, 2, 2, 2])
    paths = set()
    endpoints = set()
    for row, valid, size, group in zip(rows, done, first, groups, strict=True):
        paths.update((group, tuple(row[:i])) for i in range(size))
        if valid:
            endpoints.add((group, tuple(row[:size])))
    for order in (np.arange(len(rows)), np.arange(len(rows))[::-1]):
        found = cost.branches(rows[order], first[order], groups[order], done[order])
        assert found["unique_positions"] == len(paths)
        assert found["distinct_completed"] == len(endpoints)
        assert found["depth"][0] == [len(rows), 2]


def test_online_scheduler_cannot_know_length_until_a_check():
    # Each owner has one long draw. Dropping whole owners initially cannot
    # reduce the batch, even though 31 of 32 draws in each are finished.
    live = np.full((1, 32, 32), 1)
    live[..., 0] = 46
    live[0, 19, 0] = 47
    by_query = cost.compact(live, 23, owners=True)
    by_lane = cost.compact(live, 23, owners=False)
    assert by_query["positions"] == 46 * 1024 + 23 * 128
    assert by_lane["positions"] == 23 * 1024 + 46 * 128
    assert by_query["kv_copied_gib"] == 32 * 46 * cost.KV_BYTES / 2**30
    assert by_lane["kv_copied_gib"] == 32 * 23 * cost.KV_BYTES / 2**30
    live[0, 19, 0] = 161
    assert cost.compact(live, 8, owners=False)["positions"] == 8 * 1024 + 153 * 128
