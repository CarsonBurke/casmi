"""Physical drawing and evidence reader. The same assets serve arbitrary raw inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

PHYSICAL = 90_821_723
TILE = 65_536
FORMAT = "casmi.smiles.public.v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unpack(kind, raw, count, rows):
    if kind == "public":
        require(len(raw) == count * 7, "malformed public block")
        return np.frombuffer(raw, np.uint8).reshape(count, 7)[rows]
    require(kind == "smiles" and len(raw) > 2 * count, "malformed drawing block")
    sizes = np.frombuffer(raw, "<u2", count)
    off = np.empty(count + 1, np.int64)
    off[0] = 2 * count
    np.cumsum(sizes, dtype=np.int64, out=off[1:])
    off[1:] += off[0]
    require(np.all(sizes > 0) and off[-1] == len(raw), "corrupt drawing offsets")
    return [raw[off[r] : off[r + 1]].decode("ascii") for r in rows]


def _read(root, kind, sid, pin):
    """Sequential mount traffic. Restore only required blocks, preserving arbitrary request order."""
    root = Path(root)
    p = root / "identity.json"
    require(p.stat().st_size < 2**20, "oversize asset proof")
    meta = p.read_bytes()
    require(hashlib.sha256(meta).hexdigest() == pin, "changed asset proof")
    doc = json.loads(meta)
    require(doc["schema"] == FORMAT and doc["tile"] == TILE and doc["physical"] == PHYSICAL, "wrong assets")
    part = doc[kind]
    sid = np.asarray(sid)
    require(sid.dtype.kind in "iu" and np.all((sid >= 0) & (sid < PHYSICAL)), "invalid physical id")
    flat = sid.ravel().astype(np.int64, copy=False)
    order = np.argsort(flat)
    ranked = flat[order]
    target = np.empty((len(flat), 7), np.uint8) if kind == "public" else np.empty(len(flat), object)
    path = root / f"{kind}.zst"
    cuts = np.searchsorted(ranked, np.arange(0, PHYSICAL + TILE, TILE))
    require(path.stat().st_size == part["bytes"] and len(part["blocks"]) == len(cuts) - 1, "asset size")
    with path.open("rb", buffering=16 * 2**20) as stream:
        for t, (size, decoded, proof) in enumerate(part["blocks"]):
            a, b = cuts[t : t + 2]
            if a == len(ranked):
                break
            blob = stream.read(size)
            if a == b:
                continue
            require(len(blob) == size and hashlib.sha256(blob).hexdigest() == proof, "changed physical block")
            raw = pa.decompress(blob, decoded, codec="zstd", asbytes=True)
            take = ranked[a:b] - t * TILE
            target[order[a:b]] = unpack(kind, raw, min(TILE, PHYSICAL - t * TILE), take)
    return target.reshape(sid.shape + target.shape[1:])


def read_smiles(root, sid, pin):
    return _read(root, "smiles", sid, pin)


def read_public(root, sid, pin):
    return _read(root, "public", sid, pin)


def verified(path, pin):
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, "changed release " + path.name)
    return data


class Certificates:
    """Compressed equality index. An unlisted row is its own class, including each first row."""

    def __init__(self, root, pin):
        import io

        self.root = Path(root)
        self.pin = pin
        certs = json.loads(verified(self.root / "identity.json", pin))["certs"]
        with np.load(
            io.BytesIO(verified(self.root / "shared.npz", certs["shared"])), allow_pickle=False
        ) as x:
            self.rows, self.first = x["rows"], x["first"]
        require(
            self.rows.shape == self.first.shape == (certs["repeats"],)
            and (self.rows[1:] > self.rows[:-1]).all()
            and (self.first < self.rows).all()
            and self.rows[-1] < PHYSICAL,
            "invalid skeleton classes",
        )
        self.key_pins = certs["keys"]
        self.known = None
        self.resolved = 0

    def __len__(self):
        return PHYSICAL

    def __getitem__(self, sid):
        sid = np.asarray(sid)
        require(sid.dtype.kind in "iu" and np.all((sid >= 0) & (sid < PHYSICAL)), "invalid physical id")
        i = np.minimum(np.searchsorted(self.rows, sid), len(self.rows) - 1)
        return np.where(self.rows[i] == sid, self.first[i], sid)

    def resolve(self, sid):
        """Only called on a shared skeleton. The key, never the class, determines equivalence."""
        import io

        if self.known is None:
            self.known = tuple(
                np.load(io.BytesIO(verified(self.root / (k + ".npy"), self.key_pins[k])), allow_pickle=False)
                for k in ("key_rows", "key")
            )
        rows, keys = self.known
        i = np.minimum(np.searchsorted(rows, sid), len(rows) - 1)
        out = keys[i]
        absent = rows[i] != sid
        if absent.any():
            from casmi.chem import MetricKeys

            names = read_smiles(self.root, sid[absent], self.pin)
            out[absent] = MetricKeys().keys(names.tolist(), workers=1)
            self.resolved += len(names)
        require((out != b"").all(), "unresolved candidate key")
        return out
