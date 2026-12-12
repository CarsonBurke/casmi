"""Peak-conditioned segment comparisons independent of edge order."""

import numpy as np
import pytest

from scripts.discovery import cooperative_cleavage_grade as audit


def test_exact_span_differs_from_multiplicity_and_peak_sets():
    # Three cuts. The sorted pairs (1,0), (2,0), (2,1) carry states 0,7,9.
    # Ring events have no central segment and may refer to other addresses.
    hits = np.array(
        [
            [0, 0, 0, 1],
            [1, 0, 0, 2],
            [1, 32, 2, 0],
            [0, 0, 1, 0],
            [3, 64, 7, 8],
            [1, 0, 1, 0],
            [0, 0, 0, 2],
            [1, 0, 1, 0],
            [0, 0, 0, 2],
            [0, 0, 0, 2],
            [0, 96, 7, 8],
        ],
        np.uint8,
    )
    args = (
        hits,
        np.repeat(np.arange(6), [2, 3, 2, 3, 1, 0]),
        np.full(6, 3),
        np.zeros(6, int),
        np.array([0, 7, 9], np.uint16),
        np.array([0, 0, 0, 4]),
        np.array([1, 2, 3, 5]),
    )
    m = audit.segments(*args)
    assert [np.flatnonzero(m[k]).tolist() for k in ("identical", "separated", "count", "blank")] == [
        [0],
        [1],
        [2],
        [3],
    ]
    hits[0, 2] = 1
    with pytest.raises(ValueError, match="segment"):
        audit.segments(*args)
