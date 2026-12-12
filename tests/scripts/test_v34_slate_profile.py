"""Synthetic only. No latency thresholds or real tapes."""

import numpy as np
import pytest

from scripts.v34 import slate_inputs, slate_profile
from scripts.v34.slate_response import Partition


def test_aliases_follow_instance_and_shared_peak_permutations():
    # Two scans share a drawing but have distinct evidence. The middle scan is empty.
    owner = np.array([0, 0, 0, 1, 2, 2])
    rows = np.array([7, 3, 7, 9, 7, 1])
    grid = slate_inputs.schedule(owner, rows, np.arange(3), 3)
    grid["off"] = np.array([0, 3, 6, 6, 8, 10])
    peak_off = np.array([0, 3, 3, 5])
    slots = np.array([1, 2, 0, 3, 5, 4])
    peaks = np.array([2, 0, 1, 4, 3])
    _, instances, off, take = slate_profile.remap(grid, slots, peaks, peak_off)
    np.testing.assert_array_equal(instances, [0, 1, 1, 2, 3, 4])
    np.testing.assert_array_equal(off, [0, 3, 6, 9, 9, 11, 13])
    np.testing.assert_array_equal(take, [2, 0, 1, 5, 3, 4, 5, 3, 4, 7, 6, 9, 8])
    # A subsequent draw must not inherit the first draw's permutations.
    _, _, _, fresh = slate_profile.remap(grid, np.arange(6), np.arange(5), peak_off)
    np.testing.assert_array_equal(fresh, [3, 4, 5, 0, 1, 2, 3, 4, 5, 8, 9, 6, 7])


def test_remap_matches_rebuild_with_multiple_scans_and_an_absent_offer():
    owner = np.array([0, 0, 1, 0])
    rows = np.array([7, -1, 7, 3])
    scan_owner = np.array([0, 1, 0])
    slots = np.array([3, 0, 1, 2])
    grid = slate_inputs.schedule(owner, rows, scan_owner, 2)
    rebuilt = slate_inputs.schedule(owner[slots], rows[slots], scan_owner, 2)
    counts = np.array([2, 0, 1])
    grid["off"] = np.r_[0, counts[grid["scan_ids"]].cumsum()]
    slot_off, instance, off, take = slate_profile.remap(
        grid, slots, np.array([1, 0, 2]), np.r_[0, counts.cumsum()]
    )
    np.testing.assert_array_equal(slot_off, rebuilt["slot_off"])
    np.testing.assert_array_equal(instance, rebuilt["slot_instance"])
    np.testing.assert_array_equal(off, [0, 2, 3, 5, 6, 6])
    np.testing.assert_array_equal(take, [1, 0, 4, 3, 2, 5])


def test_group_mass_depends_on_membership_and_prior_even_at_same_shape():
    owner = np.zeros(3, int)
    valid = np.ones(3, bool)
    values = np.log([2, 3, 7])
    group = Partition(valid, owner, np.array([1, 1, 2]))
    moved = Partition(valid, owner, np.array([1, 2, 2]))
    np.testing.assert_allclose(group.log_mass(values), np.log([5, 7]))
    np.testing.assert_allclose(moved.log_mass(values), np.log([2, 10]))
    np.testing.assert_allclose(group.log_mass(values[::-1]), np.log([10, 2]))


@pytest.mark.parametrize(
    "slots,peaks,instances,packed,expanded,padded",
    [
        ([1], [0], 1, 0, 0, 0),
        ([3, 1, 2], [2, 0, 3], 5, 10, 12, 27),
        ([2, 2], [48, 48], 3, 144, 192, 192),
    ],
)
def test_work_counts(slots, peaks, instances, packed, expanded, padded):
    report = slate_profile.profile(slots, peaks, repeats=1)
    assert report["instances"] == instances
    assert report["obs_bytes"] == packed * 64
    assert report["output_bytes"] == expanded * 64
    assert report["padded_bytes"] == padded * 64
    assert all(t >= 0 for t in report["median_thread_ns"].values())


@pytest.mark.parametrize("slots,peaks", [([1], [49]), ([0], [1]), ([1, 2], [1]), ([1], [-1])])
def test_reject_bad_shapes_before_allocation(slots, peaks):
    with pytest.raises(ValueError, match="scans"):
        slate_profile.profile(slots, peaks)
