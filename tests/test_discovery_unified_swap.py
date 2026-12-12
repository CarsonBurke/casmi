import numpy as np
import pytest
import torch

from scripts.discovery import unified_swap as swap


def test_shared_groups_match_exhaustive_physical_scoring():
    g = np.array([1, 0, 2, 2, 1])
    off = np.array([0, 1, 5, 7])
    idx, bank, ptr, slots = swap.axes(g, off)
    np.testing.assert_array_equal(idx, [0, 2, 3, 4])
    np.testing.assert_array_equal(bank, np.arange(1, 7))
    q = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    c = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    seen = []

    def embed(batch):
        seen.append(batch)
        return batch

    actual = swap.project(q[idx], c[bank], ptr, slots, embed, 2, tile=3)
    assert torch.equal(torch.cat(seen), c[bank])
    for row, i in enumerate(idx):
        x = c[off[g[i]] : off[g[i] + 1]]
        assert torch.equal(
            actual[:, ptr[row] : ptr[row + 1]], torch.stack((q[i] @ x.T, q[i, :2] @ x[:, :2].T))
        )
    menu = dict(group=g, off=off, ptr=np.array([0, 2, 3, 3, 4, 5]), slots=np.array([2, 4, 0, 5, 1]))
    dest, orig = swap.original_slots(menu, idx, ptr)
    np.testing.assert_array_equal(orig, [0, 1, 3, 4])
    np.testing.assert_array_equal(dest, [1, 3, 6, 8])


def test_reject_unsupported_groups_and_unpriced_columns():
    with pytest.raises(ValueError, match="empty"):
        swap.axes(np.array([0, 1]), np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="uncovered"):
        swap.project(torch.ones(1, 2), torch.ones(3, 2), np.array([0, 2]), np.array([0, 2]), None, 1)
