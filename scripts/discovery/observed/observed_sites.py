"""Read selected catalogue drawings in one sequential mount pass.

Rows are in native graph order. Atom bytes, bond endpoints, order, conjugation
and ring membership all round-trip. No graph store, local caches, chemistry or
queries are needed to open the asset. The optional site view uses the same
contraction as training. Use ordered() when the raw graph is needed as well.
"""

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
    """Recover all 9 atom and 3 bond fields for selected rows of one inflated tile."""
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
    """Yield (request slice, native CSR columns) for sorted unique physical ids."""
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


def read(root, sid, pin):
    """Native physical structure ids to uint8 [...,48,8] positions. -1 is padding."""
    from scripts.discovery import rel_sites

    sid = np.asarray(sid)
    require(
        sid.dtype.kind in "iu"
        and (not sid.size or int(sid.min()) >= -1)
        and (not sid.size or int(sid.max()) < PHYSICAL),
        "invalid catalogue sid",
    )
    flat = sid.ravel().astype(np.int64, copy=False)
    keys, back = np.unique(flat, return_inverse=True)
    skip = int(len(keys) > 0 and keys[0] == -1)
    selected = keys[skip:]
    rows = np.empty((len(keys), rel_sites.SITES, rel_sites.WIDTH), np.uint8)
    if skip:
        rows[0] = 0
    for span, cols in ordered(root, selected, pin):
        rows[skip:][span] = rel_sites.encode(cols, np.arange(span.stop - span.start))
    if len(flat) == len(keys) and np.array_equal(flat, keys):
        return rows.reshape(*sid.shape, *rows.shape[1:])
    return rows[back.ravel()].reshape(*sid.shape, *rows.shape[1:])
