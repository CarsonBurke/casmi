import numpy as np

from scripts.discovery import inverse_live as live
from scripts.discovery import inverse_live_rotate as rotate
from scripts.discovery import inverse_live_tail as tail


def test_tail_sampling_is_ordered_balanced_and_fixed():
    owners = np.repeat(np.arange(3), [4, 1, 10])
    slots = tail.selection(owners, limit=3)
    assert np.all(np.diff(slots) > 0)
    np.testing.assert_array_equal(np.bincount(owners[slots]), [3, 1, 3])
    np.testing.assert_array_equal(slots, tail.selection(owners, limit=3))


def test_pooled_projection_preserves_exact_origin_order_and_raw_bits():
    data = np.repeat(np.array([[3], [5], [8], [3], [2]], np.uint8), 1152, axis=1)
    p = live.Projection(
        np.arange(3, dtype=np.int64),
        np.array([2, 3], np.int32),
        np.ones(2, np.float32),
        data[:2],
        np.array([1, 0, 1]),
        np.array([0, 0, 1]),
    )
    extra = dict(bits=data[2:], owner=np.array([0, 1, 1]), drawing=np.array([0, 1, 2]))
    joined, restore = rotate.merge(p, extra)
    assert len(joined.bits) == 4
    np.testing.assert_array_equal(joined.owner[restore], [0, 0, 1, 0, 1, 1])
    np.testing.assert_array_equal(joined.bits[joined.drawing[restore]], data[[1, 0, 1, 2, 3, 4]])
