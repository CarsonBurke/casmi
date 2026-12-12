"""The same scan and candidate can occur on either side of several different duels."""

import numpy as np
import pytest

from scripts.v33.response_physics_transfer import plan


def test_vote_reconstruction_preserves_order_empty_query_odd_width_and_duplicate_ions():
    ids = np.array([3, 5, 3, 4, 3, 5])
    rows = np.array([[8, 3], [1, 9], [3, 8], [7, 2], [7, 8], [9, 1]])
    p = plan(ids, rows)
    assert len(p.rows) == 4 and np.unique(p.slots).size == 7
    lengths = np.array([0, 0, 0, 3, 0, 2])
    offsets = np.r_[0, lengths[ids].cumsum()]
    packed = np.r_[0, lengths[p.ids].cumsum()]
    idx, col = p.obs_slots(offsets, packed)
    obs = np.repeat(p.rows, lengths[p.ids], axis=0)
    obs += (np.arange(len(obs)) - np.repeat(packed[:-1], lengths[p.ids]))[:, None] * 10
    expected = [pair + 10 * i for sid, pair in zip(ids, rows, strict=True) for i in range(lengths[sid])]
    np.testing.assert_array_equal(obs[idx, col], expected)
    with pytest.raises(ValueError, match="length"):
        p.obs_slots(offsets, packed + np.arange(len(packed)))
