"""Archive identity checks must hold independently of payload scheduling."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import path_archive as ar


class Staged:
    def __init__(self, column):
        self.buf = np.empty(column.size, np.uint8)

    def write(self, offset, buf):
        self.buf[offset : offset + len(buf)] = buf


def test_columns_checked_even_when_staged(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "CHUNK", 11)
    raw = np.arange(128, dtype=np.uint8)
    path = tmp_path / "entries"
    raw.tofile(path)
    item = ar.Column("test", path, ar.data.digest(path), "u1", (16, 8))
    with pytest.raises(ValueError, match="unsafe"):
        item.read()
    path.chmod(0o444)
    for stage in (None, Staged):
        arr, staged, _ = item.read(stage)
        np.testing.assert_array_equal(arr.ravel(), raw)
        assert not arr.flags.writeable
        if stage:
            np.testing.assert_array_equal(staged.buf, raw)
        with pytest.raises(ValueError, match="extent"):
            replace(item, shape=(120,)).read(stage)
        with pytest.raises(ValueError, match="changed"):
            replace(item, pin="0" * 64).read(stage)
    alias = tmp_path / "other"
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="unsafe"):
        item.read()
    alias.unlink()
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="extent"):
        replace(item, path=alias).read()


def test_wrong_binding_and_layout(tmp_path):
    root = tmp_path / "save"
    root.mkdir()
    expected = {"role": "receiver"}
    path = root / "receipt.json"
    path.write_text(json.dumps({"binding": expected}))
    pin = ar.data.digest(path)
    path.chmod(0o444)
    assert ar._receipt(root, pin, expected)["binding"] == expected
    with pytest.raises(ValueError, match="recipe"):
        ar._receipt(root, pin, {"role": "fit"})
    with pytest.raises(ValueError, match="changed"):
        ar._receipt(root, "b" * 64, expected)
    with pytest.raises(ValueError, match="column set"):
        ar._columns("paths", root, {"hits": ("u1", (3, 8))}, {"hits": pin})
    with pytest.raises(ValueError, match="TRAIN"):
        ar.load("historical")


def test_inconsistent_axes(monkeypatch):
    monkeypatch.setattr(
        ar.rel_reader_data, "binding", lambda role: dict(role=role, menu="m", ions="i", sites="s")
    )
    proof = dict(role="receiver", menu="m", offsets="e")
    sid = np.array([-1, 8, 12], np.int32)
    index = np.array([[2, 0], [1, 2]], np.int32)
    sites = ar.rel_site_inputs.Inputs(np.zeros((3, 48, 8), np.uint8), index, "m", "s")
    ions = SimpleNamespace(
        owners=np.array([9, 11]), sha256="i", valid=np.ones((2, 1), bool), values=np.ones((2, 1, 16))
    )
    menu = SimpleNamespace(
        role="receiver",
        owners=ions.owners,
        valid=index != 0,
        sid=sid[index],
        sha256="m",
        scores=np.ones_like(index),
    )
    offsets = SimpleNamespace(menu="m", sha256="e", transfer=np.where(menu.valid, 1.0, -np.inf))
    site = dict(ordered_ids=ar.data.sha(menu.sid), binding=dict(positions=3))
    two = dict(sid=ar.data.sha(sid), values=ar.data.sha(ions.values))
    args = proof, site, two, sites, menu, offsets, sid, ions
    ar._verify_axes(*args)
    menu.owners = ions.owners[::-1]
    with pytest.raises(ValueError, match="misaligned"):
        ar._verify_axes(*args)
    menu.owners = ions.owners
    menu.sid[0, 0] = 8
    with pytest.raises(ValueError, match="order"):
        ar._verify_axes(*args)
    menu.sid[0, 0] = 12
    index[0, 0] = 1
    with pytest.raises(ValueError, match="order"):
        ar._verify_axes(*args)
    index[0, 0] = 2
    offsets.transfer[0, 1] = 0
    with pytest.raises(ValueError, match="order"):
        ar._verify_axes(*args)
