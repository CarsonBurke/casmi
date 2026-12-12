import numpy as np
import pytest

from scripts.discovery import observed_search_absent_lookup as module


def test_unsorted_ties_on_different_owners_and_empty_rows():
    x = module.index(np.array([0, 3, 3, 4]), np.array([3, 2, 4, 4], np.uint64))
    query = np.array([3, 4, 4, 2], np.uint64)
    rows = module._locate(*x, np.array([0, 1, 2, 0]), query)
    assert rows.tolist() == [0, -1, 3, 1]
    with pytest.raises(ValueError, match="ambiguous"):
        module.index(np.array([0, 3]), np.array([7, 5, 7], np.uint64))
