"""CSR reconstruction, exact source projection and role-specific tamper guards."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.discovery import ion_bridge as bridge
from scripts.discovery import ion_bridge_issue as issue
from scripts.discovery import ion_bridge_source as source


def test_prefix_order_and_atom_bound():
    mrow = np.array([1, -1, 0, 2], np.int32)
    frag = {"frag_off": np.array([0, 50, 100, 107]), "atom_off": np.array([0, 2, 72, 78])}
    local, first, off, wide = source.layout(mrow, frag)
    assert local.tolist() == [1, -1, 0, 2]
    assert first.tolist() == [0, 50, 100] and off.tolist() == [0, 3, 53, 60]
    assert wide.tolist() == [False, True, False]
    old = np.arange(107, dtype=np.uint64)
    new = np.empty(off[-1], np.uint64)
    source._copy(old, new, first, off, np.arange(3))
    assert np.array_equal(new, np.r_[old[:3], old[50:107]])


def _fixture(tmp_path):
    index = np.array([[1, 0], [0, 1]], np.int32)
    sid = np.array([-1, 14], np.int32)
    values = np.zeros((2, 96, 16), np.float32)
    whole = np.zeros((2, 24), np.uint8)
    whole[1, 5:10] = 2, 128, 0, 2, 6
    cuts = np.zeros((1, 24), np.uint8)
    cuts[0, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    mask = np.array([[2, 0]], np.uint64)
    cut_off = np.array([0, 0, 1], np.int32)
    for name in ("whole", "cuts", "mask", "cut_off"):
        locals()[name].tofile(tmp_path / name)
    # A C2H6 parent with two isobaric methyl fragments, positive mode.
    h = bridge.match.H
    values[0, 0, :3] = 12 + 4 * h - bridge.match.ELECTRON, 12 + 3 * h, 24 + 7 * h - bridge.match.ELECTRON
    values[0, 0, 6:8] = 6, 1
    inv = bridge.graphs.Inventory(whole, cut_off, cuts, mask)
    stats = issue._align(tmp_path, index, values, inv)
    assert stats["hits"] == 2
    stats["cuts"] = len(cuts)
    header = dict(role="fit", menu="fixture")
    doc = dict(
        binding=header,
        sid=issue.data.sha(sid),
        stats=stats,
        files={p.name: issue.data.digest(p) for p in tmp_path.iterdir()},
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(doc))
    for p in tmp_path.iterdir():
        p.chmod(0o444)
    return issue.data.digest(receipt), header, sid, index, values


def test_role_and_slot_guards(tmp_path):
    pin, header, sid, index, values = _fixture(tmp_path)
    loaded = issue._open(tmp_path, pin, header, sid, index, values)
    assert loaded.hit_off.tolist() == [0, 2, 2, 2, 2]
    assert sorted(loaded.hits[:, 2]) == [0, 1]
    assert not loaded.hits.flags.writeable
    with pytest.raises(ValueError, match="menu or role"):
        issue._open(tmp_path, pin, dict(header, role="receiver"), sid, index, values)
    with pytest.raises(ValueError, match="menu or role"):
        issue._open(tmp_path, pin, header, sid[::-1], index, values)
    with pytest.raises(ValueError, match="receipt"):
        issue._open(tmp_path, "0" * 64, header, sid, index, values)


def test_mutation_and_alias_fail_closed(tmp_path):
    args = _fixture(tmp_path)
    hits = tmp_path / "hits"
    alias = tmp_path / "duplicate"
    alias.hardlink_to(hits)
    with pytest.raises(ValueError, match="aliased"):
        issue._open(tmp_path, *args)
    alias.unlink()
    hits.chmod(0o644)
    hits.write_bytes(bytes(16))
    hits.chmod(0o444)
    with pytest.raises(ValueError, match="payload"):
        issue._open(tmp_path, *args)
