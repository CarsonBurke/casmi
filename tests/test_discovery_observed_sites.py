"""Lossless portable native graph fixtures and selected-site guards."""

import hashlib
import json

import numpy as np
import pyarrow as pa
import pytest

from scripts.discovery import observed_sites as codec
from scripts.discovery import observed_sites_build as build
from scripts.discovery import rel_sites


def _chain(n):
    atoms = np.zeros((n, 9), np.int8)
    atoms[:] = (0, 2, 2, 0, 0, 0, 0, 3, 4)
    atoms[0] = (2, 1, 3, 1, 0, 0, 0, 3, 4)
    atoms[-1] = (3, 1, 0, -1, 0, 0, 0, 3, 1)
    edges = np.c_[np.arange(n - 1), np.arange(1, n)].astype(np.uint8)
    flags = np.zeros((len(edges), 3), np.int8)
    flags[:, 0] = 1
    if n > 3:
        flags[1] = (2, 1, 0)
        flags[2] = (4, 1, 1)
        edges[1] = edges[1, ::-1]
        atoms[2] = (15, 6, 7, -8, 1, 3, 9, 4, 6)
        atoms[3, 3] = 23
    return atoms, edges, flags


def _fixture():
    graphs = [_chain(n) for n in (1, 2, 6, 47, 48, 49, 64, 65, 96, 128)]
    cols, lengths = build.graph._columns(graphs)
    for k, v in lengths.items():
        cols[k] = np.r_[0, v.cumsum()]
    for v in cols.values():
        v.setflags(write=False)
    return cols


@pytest.mark.slow(reason="initial native graph codec JIT")
def test_roundtrip_native_ranges():
    cols = _fixture()
    n = len(cols["status"])
    blob = build.pack(cols, 0, n)
    copy = codec.unpack(blob, n, np.arange(n))
    for k in cols:
        np.testing.assert_array_equal(copy[k], cols[k])
    for end in (0, 2, len(blob) - 1):
        with pytest.raises(ValueError):
            codec.unpack(blob[:end], n, np.array([0]))


def _package(tmp_path, monkeypatch):
    cols = _fixture()
    n = len(cols["status"])
    monkeypatch.setattr(codec, "PHYSICAL", n)
    monkeypatch.setattr(codec, "TILE", 4)
    monkeypatch.setattr(codec, "BUFFER", 1024)
    blocks = []
    with (tmp_path / "native.zst").open("wb") as f:
        for a in range(0, n, 4):
            raw = build.pack(cols, a, min(n, a + 4))
            body = pa.Codec("zstd").compress(raw, asbytes=True)
            blocks.append((len(body), len(raw), hashlib.sha256(body).hexdigest()))
            f.write(body)
        meta = dict(schema=codec.FORMAT, tile=4, physical=n, blocks=blocks, bytes=f.tell())
    receipt = json.dumps(meta).encode()
    (tmp_path / "identity.json").write_bytes(receipt)
    return hashlib.sha256(receipt).hexdigest(), cols


def test_site_consumer_preserves_duplicates_order_and_pad(tmp_path, monkeypatch):
    pin, cols = _package(tmp_path, monkeypatch)
    sid = np.array([[9, 2, 0, -1], [1, 8, 9, 9]], np.int32)
    expected = rel_sites.encode(cols, sid)
    got = codec.read(tmp_path, sid, pin)
    np.testing.assert_array_equal(got, expected)
    assert not codec.read(tmp_path, np.array([-1]), pin).any()
    assert codec.read(tmp_path, np.array([], int), pin).shape == (0, 48, 8)
    with pytest.raises(ValueError, match="invalid catalogue"):
        codec.read(tmp_path, np.array([10]), pin)
    with pytest.raises(ValueError, match="expected sorted"):
        list(codec.ordered(tmp_path, np.array([1, 1]), pin))


def test_proof_and_native_block_tamper(tmp_path, monkeypatch):
    pin, _ = _package(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="identity"):
        codec.read(tmp_path, np.array([0]), "0" * 64)
    path = tmp_path / "native.zst"
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="block"):
        codec.read(tmp_path, np.array([9]), pin)
