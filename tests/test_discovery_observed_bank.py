"""Exact packed-row projection, representative tails, masks and cropped transfers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_bank as bank
from scripts.discovery import observed_bank_codec as codec
from scripts.discovery import observed_bank_io as transfer
from scripts.discovery.observed_bank import TILE, WIDTH


def axes(banned, *, active=None, groups=(2, 0, 1, 0)):
    grid = SimpleNamespace(off=np.array([0, 4, 8, 13]), reps=np.array([3, 2, 4]))
    group = np.array(groups, np.int32)
    # Group zero is shared between two different owners.
    start = grid.off[group]
    size = grid.reps[group]
    visible = np.array(
        [sum(r not in banned for r in range(a, a + n)) for a, n in zip(start, size, strict=True)], np.int32
    )
    routes = SimpleNamespace(
        group=group,
        start=start,
        size=size,
        visible=visible,
        active=(visible > 0 if active is None else np.asarray(active)),
    )
    return SimpleNamespace(routes=routes, banned=np.array(banned, np.int64)), grid


def test_shared_groups_holes_and_duplicate_tails():
    panel, grid = axes([0, 2, 3, 4, 5, 7, 9, 10])
    x = bank.axes(panel, grid)
    np.testing.assert_array_equal(x.group, [0, 2])
    np.testing.assert_array_equal(x.off, [0, 1, 3])
    np.testing.assert_array_equal(x.sid, [1, 8, 11])
    np.testing.assert_array_equal(x.logical, [1, 5, 8])
    np.testing.assert_array_equal(x.selected, [True, True, False, True])
    assert not any(k.flags.writeable for k in (x.group, x.off, x.sid, x.logical, x.selected))


def test_empty_unsupported_or_completely_masked_owners():
    for groups in ((0, 1, 2), ()):
        panel, grid = axes(list(range(13)), groups=groups)
        out = bank.axes(panel, grid)
        assert out.off.tolist() == [0]
        assert not len(out.sid) and not len(out.logical) and not out.selected.any()


def test_active_only_policy_preserves_shared_ranges():
    panel, grid = axes([1], active=[False, True, True, False])
    np.testing.assert_array_equal(bank.axes(panel, grid).sid, [0, 2, 4, 5])
    np.testing.assert_array_equal(bank.axes(panel, grid, full=True).sid, [0, 2, 4, 5, 8, 9, 10, 11])


@pytest.mark.parametrize("field", ("size", "start", "visible", "banned"))
def test_mismatched_visibility_or_source_rejected(field):
    panel, grid = axes([1, 2])
    if field == "banned":
        panel.banned[0] = 2
    else:
        getattr(panel.routes, field)[1] += 1
    with pytest.raises(ValueError):
        bank.axes(panel, grid)


def fixture(root, monkeypatch):
    n = TILE + 17
    monkeypatch.setattr(bank, "ROWS", n)
    bits = np.zeros((n, WIDTH), np.uint8)
    bits[:, 0] = np.arange(n, dtype=np.uint8)
    bits[:, 4] = (np.arange(n) >> 8).astype(np.uint8)
    bits[:, -1] = 255
    data = []
    raw = []
    for start in range(0, n, TILE):
        z, k = codec.encode(bits[start : start + TILE])
        data.append(bytes(z))
        raw.append(k)
    file = root / "blocks.zst"
    file.write_bytes(b"".join(data))
    index = root / "index.npz"
    np.savez(
        index,
        off=np.r_[np.int64(0), np.cumsum([len(x) for x in data])],
        raw=np.array(raw, np.uint32),
        sha=np.frombuffer(b"".join(hashlib.sha256(x).digest() for x in data), np.uint8).reshape(-1, 32),
    )
    doc = dict(
        schema=codec.FORMAT,
        rows=n,
        width=WIDTH,
        tile=TILE,
        channels=bank.CHANNELS,
        bytes=file.stat().st_size,
        index=bank._sha(index.read_bytes()),
        sources=dict(
            offsets=bank.OFFSETS, sizes=bank.SIZES, codec=bank._sha(Path(codec.__file__).read_bytes())
        ),
    )
    blob = json.dumps(doc).encode()
    (root / "receipt.json").write_bytes(blob)
    return bank._sha(blob), bits


@pytest.mark.parametrize("sequential", (False, True))
def test_cropped_reader_matches_sparse_gathers(tmp_path, monkeypatch, sequential):
    pin, original = fixture(tmp_path, monkeypatch)
    row = np.array([0, 2, 9, 10, TILE - 1, TILE, TILE + 1, TILE + 2, TILE + 12, TILE + 16], np.int32)
    bits = bank.Packed(bank.index(tmp_path, pin), row, sequential)
    assert len(bits) == 10 and bits.shape == (10, WIDTH)
    np.testing.assert_array_equal(bits[:], original[row])
    np.testing.assert_array_equal(bits[3], original[row[3]])
    np.testing.assert_array_equal(bits[::-1], original[row[::-1]])
    sparse = np.array([[5, 0], [4, 4]])
    np.testing.assert_array_equal(bits[sparse], original[row[sparse]])
    assert bits[0:0].shape == (0, WIDTH)
    with pytest.raises(ValueError, match="bad selected slot"):
        bits[-1]
    plan = [(1, 3, 11), (3, 7, 7), (7, 9, 3)]
    buf = np.empty((4, WIDTH), np.uint8)
    for i, (a, b, span, values, _) in enumerate(transfer.read(bits, plan, lambda _, n: buf[:n], workers=1)):
        assert (a, b, span) == plan[i]
        np.testing.assert_array_equal(values, original[row[a:b]])


def test_corrupt_tile_never_yields_an_answer(tmp_path, monkeypatch):
    pin, _ = fixture(tmp_path, monkeypatch)
    table = bank.index(tmp_path, pin)
    with table.file.open("r+b") as f:
        f.write(b"0000")
    packed = bank.Packed(table, np.array([0, 1]), False)
    with pytest.raises(ValueError, match="changed payload"):
        packed[:]
    with pytest.raises(ValueError, match="changed payload"):
        list(transfer.blocks(packed, 0, 2, workers=1))
    with pytest.raises(ValueError, match="receipt"):
        bank.index(tmp_path, "0" * 64)


def test_malformed_intervals_rejected(tmp_path, monkeypatch):
    pin, _ = fixture(tmp_path, monkeypatch)
    bits = bank.Packed(bank.index(tmp_path, pin), np.arange(6, dtype=np.int32), True)
    with pytest.raises(ValueError, match="window"):
        list(transfer.blocks(bits, -1, 5, workers=1))
    dst = np.empty((6, WIDTH), np.uint8)
    with pytest.raises(ValueError, match="plan"):
        list(transfer.read(bits, [(1, 3, None), (4, 5, None)], lambda _, n: dst[:n], workers=1))
