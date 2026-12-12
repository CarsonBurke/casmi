import numpy as np
import pytest

from casmi.inverse.analog_memory_closure import close, overlaps, prefix


def test_cross_route_identity_retains_query_local_ownership():
    left = np.array([[1, 2, 2, -1], [2, -1, 4, -1]])
    right = np.array([[1, 2, 3], [1, 2, 3]])
    classes = prefix(left, right, 5)
    skeleton = np.array([0, 10, 11, 12, 13, 11, 14, 13], dtype=np.uint64)
    address = overlaps(classes, skeleton, 4)
    np.testing.assert_array_equal(address, [1, 2, 4, 7, 9, 11, 13])
    out = close(classes, address, np.array(["A", "A", "A", "A", "B", "C", "B"], dtype="S14"))
    np.testing.assert_array_equal(out, [[1, 2, 2, -1, 2, 6, 7], [2, -1, 4, -1, 5, 6, 4]])


def test_reject_unknown_skeleton_and_block_invalid_identity():
    classes = prefix(np.array([[1]]), np.array([[1]]), 2)
    with pytest.raises(ValueError, match="unknown active skeleton"):
        overlaps(classes, np.array([0, 0, 0]), 1)
    np.testing.assert_array_equal(close(classes, np.arange(2), np.array([b"", b""])), [[-1, -1]])
    with pytest.raises(ValueError, match="blocked key"):
        close(np.array([[-1, 2]]), np.arange(2), np.array([b"A", b"A"]))


def test_independent_duplicate_names_do_not_cross_owners():
    classes = np.array([[4, 5], [7, 8]])
    expected = close(classes, np.arange(4), np.array([b"A", b"B", b"A", b"A"]))
    np.testing.assert_array_equal(expected, [[4, 5], [7, 7]])
    np.testing.assert_array_equal(close(classes, np.array([], int), np.array([], dtype="S14")), classes)
