from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import analog_memory_geometry as geometry


def test_shared_literal_order_rejects_orientation_changes():
    cut = np.zeros((3, 24), np.uint8)
    cut[1, 2:5] = [7, 2, 1]
    offsets = np.array([0, 0, 1, 3], np.int32)
    axis = SimpleNamespace(
        cuts=cut, cut_off=offsets, whole=np.zeros((3, 24), np.uint8), ring_off=offsets, ring=cut
    )
    other = SimpleNamespace(**vars(axis))
    a = np.array([2, 1])
    geometry.verify_overlap(axis, other, a, a)
    other.ring = cut.copy()
    other.ring[1, 2:4] = [2, 7]
    with pytest.raises(ValueError, match="orientation"):
        geometry.verify_overlap(axis, other, a, a)


def test_distinct_geometry_maps_and_no_duplicate_columns():
    w, s = BytesIO(), BytesIO()
    writer = geometry.Writer(w, s, 2)
    ids = np.array([2, 1])
    arc = geometry.op.Layout(
        np.array([0, 3, 5]),
        np.array([0, 1, 1]),
        np.arange(20, dtype=np.uint32).reshape(10, 2),
        np.array([31], np.uint16),
        3,
    )
    writer.add(ids, arc)
    np.testing.assert_array_equal(writer.index, [[0, 0, 0], [3, 2, 1], [0, 3, 0]])
    assert writer.done.all()
    with pytest.raises(ValueError, match="repeated"):
        writer.add(ids, arc)


def test_noncontiguous_primary_order_and_empty_graph():
    ids = np.array([2, 0, 1])
    q = np.array([0, 0, 2, 5])
    c = np.array([6, 4, 8, 15, 9])
    out = np.zeros_like(c)
    dst = np.array([0, 3, 3, 5])
    geometry.copy_counts(ids, q, c, np.arange(3), dst, out)
    np.testing.assert_array_equal(out, [8, 15, 9, 6, 4])
    with pytest.raises(ValueError, match="primary"):
        geometry.copy_counts(ids, q, c, np.arange(3), q, out)
