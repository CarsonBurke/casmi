"""Physical drawing projections preserve local direction and assert correct intervals."""

import numpy as np
import pytest

from scripts.discovery import charge_tree_archive as publish


def test_sparse_copy_by_immutable_sid():
    sid = np.array([-1, 3, 5, 6, 8], np.int32)
    index = np.array([[0, 0, 0], [2, 2, 0], [4, 1, 0], [0, 2, 0], [5, 1, 0]], np.int32)
    lookup = np.array([-1, 3, 6, 7], np.int32)
    rows = np.array([[0, 0, 0], [0, 2, 0], [2, 2, 0], [4, 2, 0]], np.int32)
    source = np.array([0, 2, 4, 5, 7, 8], np.uint32)
    previous = [(lookup, rows, source)]
    dest = np.full(6, 9, np.uint32)
    new = publish._novel(previous, sid, index, dest)
    assert np.flatnonzero(new).tolist() == [2, 4]
    assert dest.tolist() == [4, 5, 0, 2, 9, 9]
    rows[1, 1] = 1
    with pytest.raises(ValueError, match="reuse span"):
        publish._novel(previous, sid, index, dest)


def test_no_unauthorized_drawing_role():
    with pytest.raises(ValueError, match="unsupported integration role"):
        publish.release("", "unregistered")
