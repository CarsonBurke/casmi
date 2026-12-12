"""Synthetic collisions must never create catalogue support or hide a real contact."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_writer_inventory as inventory


def small(monkeypatch):
    grid = SimpleNamespace(off=np.array([0, 3, 5]), reps=np.array([2, 2]))
    table = inventory.Table(np.array([4, 4, 4, 8, 4], np.uint32), grid, np.array([1, 3]), None, None)

    def columns(ids):
        assert ids.tolist() == [0, 4]
        for i, h in enumerate([4, 2]):
            atoms = np.zeros((1, 9), np.int8)
            atoms[0, 2] = h
            yield (
                slice(i, i + 1),
                dict(
                    atom_off=np.array([0, 1]),
                    bond_off=np.array([0, 0]),
                    atom=atoms,
                    bond=np.empty((0, 2), np.uint8),
                    bond_feat=np.empty((0, 3), np.int8),
                    status=np.zeros(1, np.uint8),
                ),
            )

    monkeypatch.setattr(table, "ordered", columns)
    return table


def test_witness_covers_every_matching_candidate_and_no_false_collision(monkeypatch):
    table = small(monkeypatch)
    keys = np.array([4, (1 << 32) + 4, (17 << 32) + 4, 4, 8], np.uint64)
    sid, index = table.contacts("identity", keys)
    assert sid.tolist() == [0] * 4 + [4] * 4
    assert index.tolist() == [0, 1, 2, 3] * 2
    h = np.array([4, 2, 1, 4, 2], np.int32)
    labels = 6 + 16 * 256 + 8192 * h
    raw = np.column_stack((np.ones(len(h), np.int32), labels)).ravel()
    assert table.listed(keys, raw, np.arange(6, dtype=np.int64) * 2).tolist() == [
        True,
        True,
        False,
        True,
        False,
    ]
    cols = table.graph(np.array([0, 4]))
    assert cols["atom_off"].tolist() == [0, 1, 2]
    assert cols["bond_off"].tolist() == [0, 0, 0]
    assert cols["atom"][:, 2].tolist() == [4, 2]


def test_invalid_keys_and_short_boundaries(monkeypatch):
    table = small(monkeypatch)
    for bad in (np.array([0], np.uint64), np.array([4], np.int64), np.array([[4]], np.uint64)):
        with pytest.raises(ValueError):
            table.contacts("identity", bad)
    with pytest.raises(ValueError):
        table.listed(np.array([4], np.uint64), np.array([1, 2], np.int32), np.array([0, 1]))
    assert not len(table.listed(np.empty(0, np.uint64), np.empty(0, np.int32), np.zeros(1, np.int64)))


def test_worst_case_repeated_tags_keeps_whole_runs():
    tags = np.zeros(35, np.uint32)
    keys = np.arange(1, 19, dtype=np.uint64) << 32
    sid, index = inventory.possible(tags, keys)
    assert np.array_equal(sid, np.repeat(np.arange(35), 18))
    assert np.array_equal(index, np.tile(np.arange(18), 35))
