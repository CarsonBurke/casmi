from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from casmi import chem
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_bridge_store as store


def branch():
    # A three-membered cycle with an unflagged closing edge and one external bond.
    # The oxygen has one H and the three carbons have 1,2,2 H respectively.
    atom = np.array([1 << 7, 2 << 7, 2 << 7, (1 << 7) | 3], np.int32)

    def edge(u, v, k):
        return u + (v << 8) + (k << 16)

    bond = np.array([edge(0, 1, 9), edge(1, 2, 9), edge(2, 0, 1), edge(0, 3, 1)], np.int32)
    native = np.array([0, 0, 4], np.int32), np.array([0, 0, 4], np.int32), atom, bond
    for x in native:
        x.setflags(write=False)
    return native


def test_tree_direction_and_cycle():
    with ThreadPoolExecutor(1) as pool:
        table = build.generate(pool, branch(), build.empty(), np.array([-1, -1], np.int32))
    h = chem.MONOISOTOPIC["H"]
    oxygen = chem.MONOISOTOPIC["O"]
    assert table["offsets"].tolist() == [0, 0, 1]
    assert table["u"].tolist() == [0] and table["v"].tolist() == [3]
    assert np.array_equal(table["mass"], np.array([[36 + 5 * h, oxygen + h]], np.float32))
    assert table["total"].tolist() == [0.0, np.float32(36 + 6 * h + oxygen)]
    with pytest.raises(ValueError):
        store.load("w1", store.PINS["fit"], "cpu")


def test_reversed_inventory():
    ao, bo, atoms, bonds = branch()
    corrected = bonds.copy()
    corrected[2] += 8 << 16
    whole = np.zeros((2, 24), np.uint8)
    whole[1, 5] = 4
    whole[1, [8, 9, 11]] = [3, 6, 1]
    cuts = np.zeros((1, 24), np.uint8)
    cuts[0, [2, 3, 4, 9, 11]] = [3, 0, 1, 1, 1]
    cache = whole, cuts, np.array([0, 0, 1], np.int32)
    for a in (*cache, corrected):
        a.setflags(write=False)
    with ThreadPoolExecutor(1) as pool:
        packed = build.generate(pool, (ao, bo, atoms, corrected), cache, np.array([0, 1], np.int32))
        direct = build.generate(pool, branch(), build.empty(), np.array([-1, -1], np.int32))
    for k in direct:
        assert torch.equal(torch.from_numpy(direct[k]), torch.from_numpy(packed[k]))
