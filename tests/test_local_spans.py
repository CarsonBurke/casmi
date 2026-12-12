import numpy as np
import pytest

from casmi.inverse import local_spans
from scripts.discovery.novel_parent_bits import addresses
from scripts.discovery.observed_search import search


def test_surviving_physical_rows_are_addressable():
    grid = search.Inventory(np.empty(0), np.empty(0), np.array([0, 4, 10, 20]), np.array([2, 3, 7]))
    got = addresses(grid, np.array([0, 4, 6, 16]))
    assert got.tolist() == [0, 2, 4, 11]
    with pytest.raises(ValueError, match="non-representative parent"):
        addresses(grid, np.array([1, 7]))


@pytest.mark.parametrize("tile", [1, 3, 7, 8, 13])
def test_layout_matches_exact_masked_scatter(tile):
    # History lacks rows that the second cohort can use. The same graph may
    # appear under several admissible transformations and gets one price each.
    cols = np.array([0, 1, 4, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], np.int32)
    start = np.array([0, 1, 1, 6, 8, 5])
    width = np.array([3, 4, 4, 7, 2, 7])
    q = np.array([0, 0, 1, 3, 4, 4], np.int32)
    expected = np.arange(40).reshape(5, 8)
    ptr, off, rows, src, dest = local_spans.index(cols, start, width, q, 5, 8, tile)
    result = np.full(len(src), -1)
    calls = []
    for i in range(len(ptr) - 1):
        sl = slice(ptr[i], ptr[i + 1])
        live = rows[off[i] : off[i + 1]]
        block = expected[live, i * tile : (i + 1) * tile]
        if len(block):
            result[dest[sl]] = block.ravel()[src[sl]]
        calls.extend(live)
    wanted = np.concatenate([expected[j, cols[a : a + k]] for j, a, k in zip(q, start, width, strict=True)])
    assert 2 not in calls
    assert np.array_equal(result, wanted)
    assert np.array_equal(np.sort(dest), np.arange(width.sum()))
