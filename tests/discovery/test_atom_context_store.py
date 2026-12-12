import numpy as np
import pytest
import torch

from scripts.discovery.atom_context_build import encode
from scripts.discovery.atom_context_store import GraphTable


def test_native_graph_order_and_mask():
    atoms = np.array(
        [
            [0, 1, 3, 0, 0, 0, 0, 3, 4],
            [2, 2, 0, 1, 1, 2, 5, 2, 4],
            [3, 1, 0, -1, 0, 0, 0, 2, 1],
            [9, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        np.int8,
    )
    bond = np.array([[1, 0], [2, 1]], np.uint8)
    feats = np.array([[1, 0, 0], [4, 1, 1]], np.int8)
    a, b, isolated, split = encode(np.array([0, 4]), atoms, np.array([0, 2]), bond, feats)
    assert (isolated, split) == (1, 1)
    table = GraphTable(
        *(torch.as_tensor(x, dtype=torch.int32) for x in ([1, 0, 1], [0, 0, 4], [0, 0, 2], a, b))
    )
    positions = torch.tensor([2, -1, 1, 0])
    assert table.lengths(positions).tolist() == [4, 0, 0, 4]
    batch = table.gather(positions, 5)
    atoms[:, 3] += 16
    assert batch.atom[0, :4].tolist() == atoms.tolist()
    assert batch.src[0, :2].tolist() == [1, 2] and batch.dst[0, :2].tolist() == [0, 1]
    assert batch.bond[0, :2].tolist() == [1, 16]
    assert not batch.atom[~batch.valid].any() and not batch.bond[:, 2:].any()
    assert not batch.mask_atoms(batch.valid).atom.any()
    with pytest.raises(RuntimeError, match="atom bucket overflow"):
        table.gather(positions, 3)
    with pytest.raises(IndexError):
        table.gather(torch.tensor([-2]), 5)
    atoms[:, 3] -= 16
    atoms[1, 1] = 0
    with pytest.raises(ValueError, match="degree mismatch"):
        encode(np.array([0, 4]), atoms, np.array([0, 2]), bond, feats)
