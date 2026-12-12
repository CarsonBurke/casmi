import numpy as np
import pytest

from scripts.discovery import selection_physical_inputs as px


def test_chunked_extension_and_control():
    sid = np.array(
        [[1, 2, 3, 4, 5, 6], [9, 8, 7, -1, -1, -1], [4, 5, 3, -1, -1, -1], [1, -1, -1, -1, -1, -1]]
    )
    take = np.array(
        [[3, -1, -1, 1, -1, -1], [-1, 1, -1, -1, -1, -1], [1, 2, 3, -1, -1, -1], [-1, -1, -1, -1, -1, -1]]
    )
    owner, slot = px.selected(sid, take, width=2)
    assert owner.tolist() == [0, 0, 0, 1, 1, 3]
    assert slot.tolist() == [[0, 1], [2, 4], [5, -1], [0, 1], [2, -1], [0, -1]]
    old = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
    next = np.zeros((2, *slot.shape), np.float32)
    for r, c in zip(*np.nonzero(slot >= 0), strict=True):
        src = take[owner[r], slot[r, c]]
        next[:, r, c] = old[:, owner[r], src] if src >= 0 else -1.0
    result = px.assemble(old, take, owner, slot, next, sid)
    assert (result[:, sid < 0] == 0).all() and (result[:, (sid >= 0) & (take < 0)] == -1).all()
    assert np.array_equal(result[:, 2, :3], old[:, 2, 1:4])
    next[0, 0, 0] += 1e-4
    with pytest.raises(ValueError, match="control drift"):
        px.assemble(old, take, owner, slot, next, sid)


def test_selection_rejects_crossed_addresses():
    with pytest.raises(ValueError):
        px.selected(np.array([[1, -1]]), np.array([[0, 1]]))
