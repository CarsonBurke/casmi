import numpy as np
import pytest

from scripts.v35.choice_plan import WIDTHS, boundaries, plan


def offsets(width, peaks):
    return np.r_[0, np.cumsum(width)], np.r_[0, np.cumsum(np.repeat(peaks, width))]


def test_exact_global_indices_padding_and_last_short_owner():
    start, ion_off = offsets([2, 3, 1], [2, 1, 0])
    slots, peaks = boundaries(start.astype(np.int32), ion_off.astype(np.int32), [2, 0, 1])
    assert slots.dtype == peaks.dtype == np.int64
    np.testing.assert_array_equal(slots, [[5, -1, -1], [0, 1, -1], [2, 3, 4]])
    np.testing.assert_array_equal(
        peaks,
        [
            [[-1, -1], [-1, -1], [-1, -1]],
            [[0, 1], [2, 3], [-1, -1]],
            [[4, -1], [5, -1], [6, -1]],
        ],
    )
    slots, peaks = boundaries(start, ion_off, [2])
    assert slots.item() == 5 and peaks.shape == (1, 1, 1) and peaks.item() == -1
    assert plan([0], [0]) == []


def test_skewed_shapes_cover_every_global_position_once():
    rng = np.random.default_rng(37)
    width = rng.integers(1, 43, size=1271)
    counts = rng.integers(0, 49, size=len(width))
    start, ions = offsets(width, counts)
    batches = plan(start, ions)
    other = plan(start, ions)
    all_slots, all_peaks = [], []
    for owners, replay in zip(batches, other, strict=True):
        np.testing.assert_array_equal(owners, replay)
        assert owners.dtype == np.int64
        assert np.unique(np.searchsorted(WIDTHS, width[owners])).size == 1
        slots, peaks = boundaries(start, ions, owners)
        assert slots.shape == (len(owners), width[owners].max())
        assert slots.size <= 2048
        assert peaks.shape == (*slots.shape, max(1, counts[owners].max()))
        ids = np.broadcast_to(owners[:, None], slots.shape)
        valid = slots >= 0
        assert (slots[valid] >= start[ids[valid]]).all()
        assert (slots[valid] < start[ids[valid] + 1]).all()
        np.testing.assert_array_equal((peaks >= 0).sum(2), np.where(valid, counts[ids], 0))
        assert (peaks[~valid] == -1).all()
        all_slots.append(slots[valid])
        all_peaks.append(peaks[peaks >= 0])
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(len(width)))
    np.testing.assert_array_equal(np.sort(np.concatenate(all_slots)), np.arange(start[-1]))
    np.testing.assert_array_equal(np.sort(np.concatenate(all_peaks)), np.arange(ions[-1]))


def test_choose_sparse_peak_group_over_wasteful_partial_batch():
    # Width-first descending would charge four scans for the only long peak list.
    axes = offsets([2] * 5, [48, 2, 2, 2, 2])
    batches = plan(*axes, budget=8)
    assert [b.tolist() for b in batches] == [[1, 2, 3, 4], [0]]
    assert sum(boundaries(*axes, b)[1].size for b in batches) == axes[1][-1]


def test_exact_k_budget_and_stable_identical_shapes():
    axes = offsets([33] * 124, [48] * 124)
    batches = plan(*axes)
    assert [len(b) for b in batches] == [62, 62]
    np.testing.assert_array_equal(np.concatenate(batches), np.arange(124))
    # Three narrower rows in the same bucket fit whole once the wider pair is removed.
    mixed = offsets([4, 3, 3, 3, 4], [1, 48, 2, 2, 1])
    assert [len(b) for b in plan(*mixed, budget=9)] == [2, 3]


@pytest.mark.parametrize(
    "start,off",
    [
        ([0, 0], [0]),
        ([0, 43], [0] * 44),
        ([0, 2], [0, 2]),
        ([0, 2], [0, 3, 5]),
        ([0, 1], [0, 49]),
        ([0, 1], [0, -1]),
    ],
)
def test_reject_broken_shapes(start, off):
    with pytest.raises(ValueError):
        plan(start, off)
    with pytest.raises(ValueError):
        boundaries(start, off, [0])


def test_budget_and_owner_guard():
    with pytest.raises(ValueError, match="budget"):
        plan([0, 2], [0, 0, 0], 1)
    for owners in ([-1], [1], [0.5]):
        with pytest.raises(ValueError):
            boundaries([0, 1], [0, 0], owners)
