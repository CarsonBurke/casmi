import numpy as np
import pytest

from scripts.discovery import observed_search_consensus_centers as c


def test_empty_source_and_an_unrepresented_scan_keep_their_alignment():
    p = np.zeros((3, 3, 16), np.float32)
    p[0, :, 0] = [100, 50, 75]
    p[0, :, 5] = [2, 0, 0]
    p[2, :, 0] = [90, 80, 0]
    shift = np.array([[10, 15, 15], [30, 30, 30], [4, 4, 7]], np.float32)
    result = c.by_scan(p, np.array([3, 0, 1]), shift)
    np.testing.assert_array_equal(result, [15, np.nan, 10, 4])


def test_disagreeing_peak_offsets_are_never_averaged():
    p = np.zeros((1, 2, 16), np.float32)
    p[0, :, 0] = [50, 75]
    with pytest.raises((ValueError, RuntimeError), match="within scan"):
        c.by_scan(p, np.array([1]), np.array([[0.1, 0.2]], np.float32))
