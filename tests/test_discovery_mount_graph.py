"""Tiny fixtures for restoring clipped native records from mounted inverse payloads."""

import hashlib

import numpy as np
import pytest

from scripts.discovery import mount_graph as g
from scripts.discovery import mount_graph_delta as delta


def _record(atoms, bond=None):
    m = int(bond is not None)
    data = np.array([len(atoms), m, 0] + sum(atoms, []) + (bond or []), np.uint8)
    return np.array([0, len(data)], np.int64), data


def test_cross_shard_atom_order_charge_and_directed_bond():
    # Legacy charge bytes 4 (clipped +3) and 1 (-1), order reversed.
    a = [1, 1, 0, 4, 0, 0, 0, 1, 1]
    b = [2, 1, 2, 1, 0, 0, 0, 2, 2]
    first = _record([a, b], [1, 0, 2, 1, 0])
    second = _record([b])
    rows = np.array([g.SHARD, 0], np.int32)
    edits = np.array([[101, 0, 0, 3]], np.int32)
    aa, bb = a.copy(), b.copy()
    aa[3], bb[3] = 3, 255
    raw = bytes(
        [2, 0, 0, 0]
        + bb
        + aa
        + [
            1,
            0,
            0,
            0,
            2,
            0,
            1,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            1,
            80,
        ]
    )
    actual = g._encode(100, rows, 0, *first, *second, edits, len(raw))
    assert bytes(actual) == raw


def test_large_row_three_byte_edges_and_signed_storage():
    atom = [3, 0, 0, 2, 0, 0, 0, 0, 0]
    first = _record([atom] * 65, [64, 0, 1, 0, 1])
    atom[3] = 0
    raw = bytes([1, 0, 0, 0] + atom + [65, 0, 1, 0] + [0] * 130 + [64, 0, 8])
    got = g._encode(0, np.array([0], np.int32), 0, *first, *first, np.empty((0, 4), np.int32), len(raw))
    assert bytes(got) == raw


def test_reject_missing_duplicate_and_out_of_axis_addresses():
    np.testing.assert_array_equal(g._invert.py_func([1, -1, 0], 2), [2, 0])
    for bad in ([0, -1], [0, 0], [0, 3], [-2, 0, 1]):
        with pytest.raises(ValueError):
            g._invert.py_func(bad, 2)


def test_bad_record_or_clipping_fails():
    first = _record([[1, 0, 0, 2, 0, 0, 0, 0, 0]])
    edits = np.array([[0, 0, 0, 3]], np.int32)
    with pytest.raises(ValueError, match="clipped atom"):
        g._encode(0, np.array([0], np.int32), 0, *first, *first, edits, 19)
    with pytest.raises(ValueError, match="dimensions"):
        g._encode(0, np.array([0], np.int32), 0, np.array([0, 6]), first[1], *first, edits, 19)


def test_extract_only_clipped_atoms():
    label = [1, 0, 0, 3, 0, 0, 0, 0, 0]
    blob = bytes([1, 0, 0, 0] + label + [1, 0, 0, 0, 0, 0])
    assert delta.exceptions(blob, 40, 1) == [(40, 0, 0, 3)]


def test_tampered_sidecar_and_frame_rejected(monkeypatch, tmp_path):
    (tmp_path / "identity.json").write_bytes(b"{}")
    (tmp_path / "restore.bin").write_bytes(b"bad")
    monkeypatch.setattr(g, "PIN", hashlib.sha256(b"{}").hexdigest())
    with pytest.raises(ValueError, match="projection inputs"):
        g._inputs(tmp_path)
    monkeypatch.setattr(g, "_encode", lambda *args: b"frozen")
    monkeypatch.setattr(g.mount_zstd, "compress", lambda source: source)
    with pytest.raises(ValueError, match="frame 1"):
        g._frame(1, [], 0, (), (), [], (6, 6, "bad"))


def test_mass_backstep_keeps_each_shard_through_last_use(monkeypatch):
    # Physical tiles can return to a previous shard inside a mass interval.
    dest = np.array([0, 1, 4, 5, 2, 3, 6, 7], np.int32)
    loaded = []

    def load(path, count, mode):
        loaded.append(path.name)
        return path.name

    def frame(i, rows, base, a, b, edits, proof):
        assert a == b == str(i % 2)
        assert base == int(a) * 4
        np.testing.assert_array_equal(dest[rows], [2 * i, 2 * i + 1])
        return i

    for name, value in {"SHARD": 4, "TILE": 2, "DB": 8, "PHYSICAL": 8}.items():
        monkeypatch.setattr(g, name, value)
    monkeypatch.setattr(g, "_load", load)
    monkeypatch.setattr(g, "_frame", frame)
    edits = np.empty((0, 4), np.int32)
    assert list(g._frames(["0", "1"], dest, edits, range(4), 1)) == [0, 1, 2, 3]
    assert loaded == ["0", "1"]
