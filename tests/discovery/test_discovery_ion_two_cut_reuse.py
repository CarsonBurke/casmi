"""Overlap between disjoint roles may share graph geometry only."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_reuse as reuse


def _single(ids):
    sid = np.asarray(ids, np.int32)
    counts = (sid + 1) % 4
    whole = np.zeros((len(sid), 24), np.uint8)
    whole[1:, 5] = sid[1:] + 7
    return SimpleNamespace(
        sid=sid,
        whole=whole,
        cut_off=np.r_[np.int32(0), counts.cumsum(dtype=np.int32)],
        role="observed",
    )


def _inventory(example):
    n = np.diff(example.cut_off)
    length = ((example.sid + 1) % 3) * 2
    first = np.r_[np.int32(0), length.cumsum(dtype=np.int32)]
    i = np.repeat(example.sid, length)
    ring = np.zeros((len(i), 24), np.uint8)
    ring[:, 2] = i + 4
    ring[:, 3] = np.arange(len(i)) - np.repeat(first[:-1], length)
    group = (ring[:, 3] // 2).copy()
    return k2.Inventory(first, ring, group, np.stack((n * (n - 1) // 2, length), axis=-1))


def test_overlapping_catalogues_gather_only_new_rows(monkeypatch):
    source = dict(fit=_single([-1, 0, 1, 4]), receiver=_single([-1, 0, 3, 4, 8]))
    monkeypatch.setattr(reuse, "_axis", lambda role: (source[role].sid, {}))
    monkeypatch.setattr(reuse, "_k1", lambda role, doc, n: (source[role].whole, source[role].cut_off))
    monkeypatch.setattr(reuse, "_coordinates", lambda role, doc, n: _inventory(source[role]))

    def fallback(single, *, cached, stats):
        assert cached
        assert single.sid.tolist() == [-1, 2, 7, 9]
        assert np.diff(single.cut_off).tolist() == [0, 3, 0, 2]
        assert single.whole[:, 5].tolist() == [0, 9, 14, 16]
        stats["direct"] = 3
        return _inventory(single)

    monkeypatch.setattr(reuse.ion_two_cut_raw, "inventory", fallback)
    mixed = _single([-1, 0, 1, 2, 3, 4, 7, 8, 9])
    stats = {}
    inv = reuse.inventory(mixed, stats=stats)
    assert (stats["fit"], stats["receiver"], stats["additional"]) == (3, 2, 3)
    assert stats["source"]["direct"] == 3
    expected = _inventory(mixed)
    for name in ("ring_off", "ring", "group", "exposure"):
        np.testing.assert_array_equal(getattr(inv, name), getattr(expected, name))

    # A missing first bridge cannot be detected from n*(n-1)/2 alone.
    mixed.cut_off[2:] -= 1
    with pytest.raises(ValueError, match="bridge coordinates"):
        reuse.inventory(mixed)


def test_reuse_rejects_altered_bytes(tmp_path):
    path = tmp_path / "ring"
    path.write_bytes(b"x" * 24)
    pin = reuse.data.digest(path)
    with pytest.raises(ValueError, match="unsafe"):
        reuse._column(path, pin, "u1", (1, 24))
    path.chmod(0o444)
    assert reuse._column(path, pin, "u1", (1, 24))[0, 0] == ord("x")
    with pytest.raises(ValueError, match="changed"):
        reuse._column(path, "b" * 64, "u1", (1, 24))
    with pytest.raises(ValueError, match="changed"):
        reuse._column(path, pin, "u1", (2, 24))


def test_empty_and_nonphysical_axes():
    assert reuse.inventory(_single([-1])).ring_off.tolist() == [0, 0]
    with pytest.raises(ValueError, match="sorted physical"):
        reuse.inventory(_single([-1, 3, 3]))
    old = _single([-1, 2])
    old.role = "historical"
    with pytest.raises(ValueError, match="sorted physical"):
        reuse.inventory(old)
