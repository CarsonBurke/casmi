import numpy as np
import pytest

from scripts.discovery import ion_bridge_live as live


def test_physical_and_selected_axes():
    drawing = np.array([2, 0, 1, 2])
    sites = drawing[:, None] + 9
    chosen = np.array([[2, 0, 1], [3, -1, -1]])
    sid, index, unique = live._join(drawing, sites, chosen)
    assert sid.tolist() == [-1, 0, 1, 2] and index.tolist() == [[2, 3, 1], [3, 0, 0]]
    assert unique[:, 0].tolist() == [0, 9, 10, 11]
    changed = sites.copy()
    changed[-1] = 7
    with pytest.raises(ValueError, match="ambiguous"):
        live._join(drawing, changed, chosen)
    with pytest.raises(ValueError, match="position order"):
        live._join(drawing, sites, np.array([[0, 0, 1, 2]]))


def _mock(ids, size):
    ids = np.asarray(ids)
    off = np.r_[0, np.cumsum(size)]
    inv = live.graphs.Inventory(
        (ids[:, None] + 5) * np.ones((len(ids), 24), np.uint8),
        off,
        np.repeat(ids, size)[:, None] * np.ones((off[-1], 24), np.uint8),
        np.repeat(ids, size).astype(np.uint64)[:, None] * np.ones((off[-1], 2), np.uint64),
    )
    return ids, inv


def test_reorder_variable_width_groups_including_empty():
    a, b = _mock([2, 0], [1, 3]), _mock([1, 3], [0, 2])
    out = live._reorder([a, b], 4)
    assert out.whole[:, 0].tolist() == [0, 5, 6, 7, 8]
    assert out.cut_off.tolist() == [0, 0, 3, 3, 4, 6]
    assert out.cuts[:, 0].tolist() == out.mask[:, 1].tolist() == [0, 0, 0, 2, 3, 3]
    with pytest.raises(ValueError, match="duplicated"):
        live._reorder([a, a], 4)
