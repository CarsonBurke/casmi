"""The signed two-boundary release must reject substituted axes, receipts and payloads."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_cache as source
from scripts.discovery import ion_two_cut_issue as issue
from scripts.discovery import ion_two_cut_raw as raw


def test_molstore_geometry_bounds_and_order():
    # MolStore rows 1,0 and missing on the physical axis. Row 0 has a tree,
    # the other has two bridges and one ring of four bonds.
    whole = np.zeros((4, 24), np.uint8)
    whole[:, 5] = [0, 6, 3, 3]
    single = SimpleNamespace(whole=whole, cut_off=np.array([0, 0, 2, 4, 5], np.int32))
    frag = dict(atom_off=np.array([0, 3, 9]), bond_off=np.array([0, 2, 8]), frag_off=np.array([0, 6, 101]))
    rows = np.array([1, 0, -1])
    local, first, off, wide = source.layout(single, rows, frag)
    assert local.tolist() == [-1, 0, -1, -1] and first.tolist() == [11]
    assert off.tolist() == [0, 13] and not wide.any()
    whole[1, 5] = 7
    with pytest.raises(ValueError, match="geometry"):
        source.layout(single, rows, frag)


def fixture(tmp_path):
    values = np.zeros((1, 96, 16), np.float32)
    single = SimpleNamespace(
        sid=np.array([-1, 9], np.int32),
        index=np.array([[1, 0]], np.int32),
        values=values,
        role="fit",
        menu="some",
        sha256="token",
    )
    shape = issue.layout(len(single.sid), single.index.size, 3, 2)
    for name, (dtype, size) in shape.items():
        col = np.zeros(size, dtype=dtype)
        if name == "ring_off":
            col[:] = 0, 0, 3
        if name == "off":
            col[:] = 0, 2, 2
        col.tofile(tmp_path / name)
    header = dict(role="fit", bridge=single.sha256)
    doc = dict(
        binding=header,
        menu=single.menu,
        sid=issue.data.sha(single.sid),
        index=issue.data.sha(single.index),
        values=issue.data.sha(single.values),
        stats=dict(rows=3, hits=2),
        files={p.name: issue.data.digest(p) for p in tmp_path.iterdir()},
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(doc))
    for p in tmp_path.iterdir():
        p.chmod(0o444)
    return issue.data.digest(receipt), header, single


def test_immutable_axis_guards(tmp_path):
    pin, header, single = fixture(tmp_path)
    inp = issue._open(tmp_path, pin, header, single)
    assert inp.hits.shape == (2, 8) and not inp.hits.flags.writeable
    with pytest.raises(ValueError, match="receipt"):
        issue._open(tmp_path, "0" * 64, header, single)
    for field in ("values", "index", "sid"):
        altered = SimpleNamespace(**vars(single))
        setattr(altered, field, getattr(altered, field) + 1)
        with pytest.raises(ValueError, match="axes"):
            issue._open(tmp_path, pin, header, altered)
    with pytest.raises(ValueError, match="axes"):
        issue._open(tmp_path, pin, dict(header, role="historical"), single)


def test_mutated_data_refused(tmp_path):
    args = fixture(tmp_path)
    path = tmp_path / "ring"
    alias = tmp_path / "alias"
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="unsafe"):
        issue._open(tmp_path, *args)
    alias.unlink()
    path.chmod(0o644)
    path.write_bytes(b"x" * path.stat().st_size)
    path.chmod(0o444)
    with pytest.raises(ValueError, match="changed K2"):
        issue._open(tmp_path, *args)


def test_no_projection_for_padded_menu():
    single = SimpleNamespace(
        sid=np.array([-1], np.int32),
        index=np.array([[0, 0]], np.int32),
        whole=np.zeros((1, 24), np.uint8),
        cut_off=np.zeros(2, np.int32),
        cuts=np.zeros((0, 24), np.uint8),
        mask=np.zeros((0, 2), np.uint64),
        values=np.zeros((1, 96, 16), np.float32),
    )
    inv = raw.inventory(single, cached=False)
    assert isinstance(inv, k2.Inventory) and inv.exposure.sum() == 0
    assert raw.assign(single, inv).off.tolist() == [0, 0, 0]
    single.role = "historical"
    with pytest.raises(ValueError, match="catalogue"):
        raw.inventory(single, cached=False)
