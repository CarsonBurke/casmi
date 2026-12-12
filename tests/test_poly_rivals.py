from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import poly_rivals as rivals
from scripts.discovery import poly_rivals_build as build
from scripts.discovery import poly_tree


def test_competition_stable_ties_price_padding_and_insertion():
    price = np.zeros((5, 19), np.float32)
    price[0, :4] = [2, 4, 4, 3]
    price[2] = np.arange(19)
    price[3] = np.arange(19)
    valid = np.ones_like(price, dtype=bool)
    valid[0, 4:] = False
    valid[3, 15] = False
    price[0, 4:] = 99
    menu = SimpleNamespace(role="fit", valid=valid, price=price)
    labels = SimpleNamespace(
        train=np.array([True, False, False, True, True]),
        validation=np.array([False, False, True, False, False]),
        target=np.array([3, -1, 0, 16, 18]),
    )
    pos = rivals.positions(menu, labels)
    assert pos.shape == (4, 15) and pos.dtype == np.int64
    assert pos[0].tolist() == [1, 2, 3, 0] + [-1] * 11
    assert (pos[1] - 38).tolist() == list(range(18, 4, -1)) + [0]
    assert (pos[2] - 57).tolist() == [18, 17, 16] + list(range(14, 2, -1))
    assert (pos[3] - 76).tolist() == list(range(14)) + [18]
    menu.role = "history"
    with pytest.raises(ValueError, match="FIT prices"):
        rivals.positions(menu, labels)


def test_existing_native_offsets_and_exact_typed_bond_reuse():
    # Three labels for the same ordered bond stream, plus one bond-code and
    # one numbering change. Address 6 is graph 1 via another owner.
    graph = (
        np.array([0, 0, 3, 6, 9, 12, 15], np.int32),
        np.array([0, 0, 2, 4, 6, 8, 10], np.int32),
        np.array([0x10100, 0x10201] * 3 + [0x10100, 0x20201, 0x10102, 0x10001], np.int32),
    )
    index = np.array([0, 1, 2, 3, 4, 5, 1], np.int32)
    slots = np.array([[1, 2, 3, 4, 5, 6, -1]])
    with ThreadPoolExecutor(1) as pool:
        old = SimpleNamespace(
            **build.source.schedules(pool, np.array([1]), np.array([1], np.int32), graph)[0]
        )
        axis, suffix, summary = build.extend(pool, slots, index, graph, old)
    assert summary["drawings"] == 2 and summary["topology_aliases"] == 2
    assert summary["existing_slots"] == 4
    assert len(suffix) == 6 and axis["start"].tolist() == [0, 1, 1, 1, 4, 7, 1]
    packed = np.r_[old.words, suffix]
    tree = poly_tree.Trees(**axis, words=packed, device="cpu")
    values = tree.gather(torch.tensor(slots.ravel()), 5, torch.arange(7) % 4)
    assert torch.equal(values.atom[0], values.atom[5])
    assert torch.equal(values.bond[0], values.bond[1])
    assert not torch.equal(values.bond[0], values.bond[3])
    assert torch.all(values.parent[-1] == -1)


def test_tail_bytes_do_not_change_existing_words():
    out = torch.tensor([3, 4, 0, 0, 0], dtype=torch.int32)
    writer = rivals._Writer(out[2:])
    writer.write(0, np.array([71], np.int32).view(np.uint8))
    writer.write(4, np.array([12, 89], np.int32).view(np.uint8))
    assert out.tolist() == [3, 4, 71, 12, 89]
    with pytest.raises(ValueError, match="noncontiguous"):
        writer.write(4, np.zeros(4, np.uint8))
