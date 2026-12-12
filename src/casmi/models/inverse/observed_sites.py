from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
from numba import njit

FORMAT = "casmi.drawn.physical.v1"
PHYSICAL = 90_821_723
TILE = 65_536
BUFFER = 128 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


@njit(cache=True, inline="always")
def _label(atom):
    e, degree, h, z, ar, ring, size, hyb, val = atom
    if not (
        0 <= e < 16
        and 0 <= degree <= 6
        and 0 <= h <= 7
        and -8 <= z <= 23
        and 0 <= ar <= 1
        and 0 <= ring <= 3
        and 0 <= size <= 9
        and 0 <= hyb <= 4
        and 0 <= val <= 6
    ):
        raise ValueError("unrepresentable native label")
    return (
        e
        + (degree << 4)
        + (h << 7)
        + ((z + 8) << 10)
        + (ar << 15)
        + (ring << 16)
        + (size << 18)
        + (hyb << 22)
        + (val << 25)
    )


@njit(cache=True, nogil=True)
def _encode(status, ao, atom, bo, bond, feat):
    lookup = np.full(131072, -1, np.int32)
    symbol = np.empty(131072, np.uint16)
    labels = np.empty((65536, 9), np.int8)
    sizes = np.empty((len(status), 2), np.uint16)
    payload = np.empty(2 * (ao[-1] - ao[0]) + 3 * (bo[-1] - bo[0]), np.uint8)
    pos = count = 0
    for i in range(len(status)):
        n, m = ao[i + 1] - ao[i], bo[i + 1] - bo[i]
        if status[i] or not (1 <= n <= 128 and 0 <= m <= 3 * n):
            raise ValueError("unsupported native size")
        sizes[i, 0], sizes[i, 1] = n, m
        for j in range(ao[i], ao[i + 1]):
            key = _label(atom[j])
            slot = ((key * 2654435761) >> 15) & 131071
            while lookup[slot] >= 0 and lookup[slot] != key:
                slot = (slot + 1) & 131071
            if lookup[slot] < 0:
                if count >= len(labels):
                    raise ValueError("tile atom table overflow")
                lookup[slot] = key
                symbol[slot] = count
                for k in range(9):
                    labels[count, k] = atom[j, k]
                count += 1
            code = symbol[slot]
            payload[pos], payload[pos + 1] = code & 255, code >> 8
            pos += 2
        for j in range(bo[i], bo[i + 1]):
            u, v = bond[j]
            order, conj, ring = feat[j]
            if u >= n or v >= n or u == v or not (1 <= order <= 4 and 0 <= conj <= 1 and 0 <= ring <= 1):
                raise ValueError("invalid native bond geometry")
            flag = order - 1 + (conj << 2) + (ring << 3)
            if n <= 64:
                value = u + (v << 6) + (flag << 12)
                payload[pos], payload[pos + 1] = value & 255, value >> 8
                pos += 2
            else:
                payload[pos], payload[pos + 1], payload[pos + 2] = u, v, flag
                pos += 3
    return labels[:count], sizes, payload[:pos]


def pack(columns, a, b):
    require(0 <= a < b <= len(columns["status"]) and b - a <= TILE, "invalid tile bounds")
    ao, bo = columns["atom_off"][a : b + 1], columns["bond_off"][a : b + 1]
    require(
        0 <= ao[0] < ao[-1] <= len(columns["atom"])
        and 0 <= bo[0] <= bo[-1] <= len(columns["bond"])
        and len(columns["bond"]) == len(columns["bond_feat"])
        and np.all(ao[1:] > ao[:-1])
        and np.all(bo[1:] >= bo[:-1]),
        "invalid source offsets",
    )
    labels, sizes, payload = _encode(
        columns["status"][a:b], ao, columns["atom"], bo, columns["bond"], columns["bond_feat"]
    )
    return b"".join((len(labels).to_bytes(4, "little"), labels, sizes.astype("<u2", copy=False), payload))


@njit(cache=True, nogil=True)
def _decode(rows, offsets, labels, raw, ao, atoms, bo, bond, feat):
    for i, r in enumerate(rows):
        pos = offsets[r]
        n = ao[i + 1] - ao[i]
        for j in range(ao[i], ao[i + 1]):
            code = np.int64(raw[pos]) + np.int64(raw[pos + 1]) * 256
            if code >= len(labels):
                raise ValueError("unknown atom code")
            for k in range(9):
                atoms[j, k] = labels[code, k]
            pos += 2
        for j in range(bo[i], bo[i + 1]):
            if n <= 64:
                code = np.int64(raw[pos]) + np.int64(raw[pos + 1]) * 256
                u, v, flag = code & 63, (code >> 6) & 63, code >> 12
                pos += 2
            else:
                u, v, flag = np.int64(raw[pos]), np.int64(raw[pos + 1]), np.int64(raw[pos + 2])
                pos += 3
            if u >= n or v >= n or u == v or flag > 15:
                raise ValueError("bad native edge")
            bond[j, 0] = u
            bond[j, 1] = v
            feat[j, 0] = 1 + (flag & 3)
            feat[j, 1] = (flag >> 2) & 1
            feat[j, 2] = flag >> 3
        if pos != offsets[r + 1]:
            raise ValueError("bad graph segment")


def unpack(blob, count, rows):
    rows = np.asarray(rows)
    require(
        0 < count <= TILE
        and rows.ndim == 1
        and rows.dtype.kind in "iu"
        and np.all((rows >= 0) & (rows < count))
        and len(blob) >= 4 + count * 4,
        "bad native tile",
    )
    d = int(np.frombuffer(blob, "<u4", 1)[0])
    start = 4 + d * 9
    require(0 < d <= 65536 and len(blob) >= start + count * 4, "bad atom table")
    labels = np.frombuffer(blob, "i1", d * 9, 4).reshape(d, 9)
    sizes = np.frombuffer(blob, "<u2", count * 2, start).reshape(count, 2)
    payload = np.frombuffer(blob, "u1", offset=start + count * 4)
    require(
        np.all((sizes[:, 0] > 0) & (sizes[:, 0] <= 128)) and np.all(sizes[:, 1] <= 3 * sizes[:, 0]),
        "bad native graph size",
    )
    lengths = 2 * sizes[:, 0] + sizes[:, 1] * (2 + (sizes[:, 0] > 64))
    offsets = np.empty(count + 1, np.int64)
    offsets[0] = 0
    np.cumsum(lengths, dtype=np.int64, out=offsets[1:])
    require(offsets[-1] == len(payload), "inconsistent native tile offsets")
    ao = np.empty(len(rows) + 1, np.int64)
    bo = np.empty_like(ao)
    ao[0] = bo[0] = 0
    np.cumsum(sizes[rows, 0], dtype=np.int64, out=ao[1:])
    np.cumsum(sizes[rows, 1], dtype=np.int64, out=bo[1:])
    atom = np.empty((ao[-1], 9), np.int8)
    bond = np.empty((bo[-1], 2), np.uint8)
    feat = np.empty((bo[-1], 3), np.int8)
    _decode(rows.astype(np.int64, copy=False), offsets, labels, payload, ao, atom, bo, bond, feat)
    result = dict(
        status=np.zeros(len(rows), np.uint8), atom_off=ao, atom=atom, bond_off=bo, bond=bond, bond_feat=feat
    )
    for column in result.values():
        column.setflags(write=False)
    return result


def ordered(root, sid, pin):
    root = Path(root)
    sid = np.asarray(sid)
    require(
        sid.ndim == 1
        and sid.dtype.kind in "iu"
        and np.all(sid[1:] > sid[:-1])
        and np.all((sid >= 0) & (sid < PHYSICAL)),
        "expected sorted unique live physical ids",
    )
    with (root / "identity.json").open("rb") as f:
        raw = f.read((1 << 20) + 1)
    require(len(raw) <= 1 << 20 and hashlib.sha256(raw).hexdigest() == pin, "changed native graph identity")
    meta = json.loads(raw)
    path = root / "native.zst"
    tiles = (PHYSICAL + TILE - 1) // TILE
    require(
        meta["schema"] == FORMAT
        and meta["tile"] == TILE
        and meta["physical"] == PHYSICAL
        and len(meta["blocks"]) == tiles
        and path.stat().st_size == meta["bytes"]
        and sum(t[0] for t in meta["blocks"]) == meta["bytes"],
        "wrong physical asset",
    )
    axis = np.searchsorted(sid, np.arange(tiles + 1) * TILE)
    with path.open("rb", buffering=BUFFER) as f:
        for i, (size, decoded, sha) in enumerate(meta["blocks"]):
            a, b = axis[i : i + 2]
            if a == len(sid):
                break
            blob = f.read(size)
            if a == b:
                continue
            require(len(blob) == size and hashlib.sha256(blob).hexdigest() == sha, "changed native block")
            raw = pa.decompress(blob, decoded, codec="zstd")
            block = unpack(raw, min(TILE, PHYSICAL - i * TILE), sid[a:b] - i * TILE)
            yield slice(a, b), block
