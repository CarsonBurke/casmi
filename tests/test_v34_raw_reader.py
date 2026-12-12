"""Only fixtures. The separate parity harness runs the actual archived FoldA on CPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v34 import raw_reader as raw


def test_blocks_keep_every_scan_and_whole_owners_even_beyond_budget():
    groups = [np.array([2, 5]), np.array([3]), np.array([], dtype=int), np.array([4])]
    owners, rows = np.array([1, 2, 0, 0, 3]), np.array([7, 4, 1, 4, 9])
    blocks = list(raw._blocks(groups, owners, rows, limit=2))
    assert len(blocks) == 2
    assert [a.tolist() for a in blocks[0]] == [[2, 3], [0, 2, 4], [2, 5, 2, 5], [1, 1, 4, 4]]
    assert [a.tolist() for a in blocks[1]] == [[0, 1, 4], [0, 1, 1, 2], [3, 4], [7, 9]]


def test_restore_graph_order_and_repeated_slots():
    grid = SimpleNamespace(rows=np.array([1, 1, 4, 4]), scan_ids=np.array([0, 2, 0, 2]))
    pos = raw._restore(grid, np.array([2, 0, 2, 0, 2]), np.array([4, 4, 1, 1, 4]), 3)
    np.testing.assert_array_equal(pos, [3, 2, 1, 0, 3])
    for rows in ([1, 4, 4], [0, 1, 4], [1, 4, 5]):
        with pytest.raises(ValueError, match="match the supplied roster"):
            raw._restore(grid, np.array([0, 0, 2]), np.array(rows), 3)


def test_structural_rejections_before_forward():
    store, spectra = np.array([0, 1, 2]), SimpleNamespace(kept=np.ones(2))
    store = type("Store", (), {"status": store, "__len__": lambda self: len(self.status)})()
    reader = raw.RawReader.__new__(raw.RawReader)
    for groups, owners, rows in (
        ([[0], [0]], [0, 1], [1, 0]),
        ([[0], [1]], [0], [1]),
        ([[0, 0]], [0], [1]),
        ([[2]], [0], [1]),
        ([[0]], [0], [2]),
        ([[0]], [0], [1.5]),
        ([[0]], [1], [1]),
        ([[0]], [0], [-1]),
    ):
        with pytest.raises(ValueError):
            reader.score_packed(store, spectra, groups, owners, rows)
    result = reader.score_packed(store, spectra, [np.array([], dtype=np.int64)], [0], [1])
    assert result["n_scans"].tolist() == [0]
    assert all(np.isnan(result[name][0]) for name in raw.SCORES)


def test_reject_payload_or_manifest_drift(tmp_path, monkeypatch):
    model = tmp_path / "a.pt"
    model.write_bytes(b"fixture")
    monkeypatch.setattr(raw, "PINS", {"a.pt": raw.digest(model)})
    manifest = tmp_path / raw.MANIFEST
    data = {"schema": raw.SCHEMA, "projection_base": raw.BASE, "files": raw.inventory(tmp_path)}
    manifest.write_text(json.dumps(data))
    identity = raw.digest(manifest)
    raw.verify(tmp_path, identity)
    model.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="contents differ"):
        raw.verify(tmp_path, identity)
    data["files"] = raw.inventory(tmp_path)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed"):
        raw.verify(tmp_path, identity)
    with pytest.raises(ValueError, match="Wrong physical asset"):
        raw.verify(tmp_path, raw.digest(manifest))
