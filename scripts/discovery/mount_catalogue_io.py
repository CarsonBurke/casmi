"""Read authenticated immutable native records using only forward file streams."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from numba import njit

MANIFEST = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
INVERSE = "d8165bbde6c8e4fec3192108d0a8112d2424fe2c047dd5a7fb46dc375f61839f"
MORGAN = "6aed715071f6d530a5237b1b670bac85a8a8ac0c914845388d5b1f0572b9ad0d"
MOUNT = "6da63ddbef3c2595d79c5d13c248be44b852d62fe712e01682fcaea6544b8b26"
GROUPS = {
    "group_formula": "5c7d699c0fce59f4822199d808a610e75eac439edadd096dd9aaaf6aa87a1e9a",
    "group_mass": "57b1a95e26b7379ce9723445263d67caa7ec372e78fc775a47134f2162c3e6c8",
    "group_off": "0c2483c4cb15b61a5f3b50ba96d9138a063e10f3f657908773434f8cbef2f6b3",
    "group_rep": "3638b3e733bd6a202c7044066d5d4835911c49c6aa93085ad581be2209a431f6",
}
DB = 91_048_415
PHYSICAL = 90_821_723
COMPACT = 90_446_124
SHARD = 1_000_000
CHUNK = 64 << 20


def require(valid, message):
    if not valid:
        raise ValueError(message)


def roots(mount):
    """Handle old, dataset-qualified and archive-qualified Kaggle paths."""
    yield from mount.glob("*")
    yield from mount.glob("datasets/*")
    yield from mount.glob("datasets/*/*")


def unique(paths, purpose):
    candidates = list(dict.fromkeys(p for p in paths if p.is_file()))
    require(len(candidates) == 1, f"expected one {purpose}, found {len(candidates)}")
    return candidates[0].parent


def find(mount):
    base = tuple(roots(Path(mount)))
    raw = unique((p / "casmi-inverse-catalogue.json" for p in base), "inverse source")
    fp = unique((p / "casmi-isomers.json" for p in base), "isomer fingerprint source")
    idx = unique((p / "casmi-isomers-index.json" for p in base), "isomer index")
    small = unique((p / k / "mount.json" for p in base for k in ("", "residual")), "signed residual")
    return raw, fp, idx, small


def signed(file, digest, *, size=None):
    n = file.stat().st_size
    require(n == size if size is not None else 0 < n <= 1 << 20, f"bad length {file.name}")
    raw = file.read_bytes()
    require(len(raw) == n, "short native payload")
    if isinstance(digest, str):
        require(hashlib.sha256(raw).hexdigest() == digest, f"changed source {file.name}")
    else:
        a = 0
        for width, _, expected in digest:
            b = a + width
            require(hashlib.sha256(memoryview(raw)[a:b]).hexdigest() == expected, "changed public evidence")
            a = b
        require(a == n, "trailing public evidence")
    return raw


def array(raw, dtype):
    header = io.BytesIO(raw[:128])
    require(np.lib.format.read_magic(header) == (1, 0), "unexpected NumPy format")
    shape, fortran, dt = np.lib.format.read_array_header_1_0(header)
    require(header.tell() == 128 and not fortran and dt == np.dtype(dtype), "wrong native type")
    return np.frombuffer(raw, dt, offset=128).reshape(shape)


def shards(root):
    meta = json.loads(signed(root / "casmi-inverse-catalogue.json", MANIFEST))
    layout = meta["shards"]
    require(len(layout) == 92 and meta["rows"] == DB, "unexpected source population")
    nested = (root / "payload-000/shard-000/fp_idx.npy").is_file()
    result = []
    for i, part in enumerate(layout):
        prefix = f"payload-{i // 2:03d}" if nested else ""
        require(
            part == dict(path=f"shard-{i:03d}", rows=min(SHARD, DB - i * SHARD)),
            "changed inverse shard order",
        )
        result.append(root / prefix / part["path"])
    return result, meta["files"]


def inverse(root):
    raw = signed(root / "db_to_row.npy", INVERSE, size=128 + 4 * DB)
    values = array(raw, "<i4")
    require(values.shape == (DB,), "unexpected inverse mapping")
    return values


@njit(nogil=True)
def invert(mapping, n):
    rows = np.full(n, -1, np.int32)
    for i in range(len(mapping)):
        j = mapping[i]
        if j == -1:
            continue
        if j < 0 or j >= n or rows[j] >= 0:
            raise ValueError("not a partial permutation")
        rows[j] = i
    if rows.min() < 0:
        raise ValueError("missing physical address")
    return rows


@njit(nogil=True)
def prefixes(off, rep, count):
    result = np.empty(count, np.int32)
    pos = 0
    for g in range(len(rep)):
        start = off[g]
        if start < 0 or rep[g] < 0 or start + rep[g] > off[g + 1] or pos + rep[g] > count:
            raise ValueError("invalid physical prefix")
        for j in range(rep[g]):
            result[pos] = start + j
            pos += 1
    if pos != len(result):
        raise ValueError("missing physical representative")
    return result


def compact(root):
    off = array(signed(root / "group_off.npy", GROUPS["group_off"], size=23_406_464), "<i8")
    rep = array(signed(root / "group_rep.npy", GROUPS["group_rep"], size=23_406_456), "<i8")
    require(off[0] == 0 and off[-1] == PHYSICAL and len(off) == len(rep) + 1, "different physical mass rows")
    return prefixes(off, rep, COMPACT)


class Forward:
    """Hash through the full file as it moves in increasing 64 MiB spans."""

    def __init__(self, path, pin, size):
        require(path.stat().st_size == size, f"wrong file extent {path.name}")
        self.path, self.pin, self.size = path, pin, size
        self.digest = hashlib.sha256()
        self.used = 0

    def __enter__(self):
        self.stream = self.path.open("rb", buffering=CHUNK)
        return self

    def take(self, n):
        require(0 <= n <= self.size - self.used, "read past signed range")
        block = self.stream.read(n)
        require(len(block) == n, f"short read {self.path.name}")
        self.used += n
        self.digest.update(block)
        return block

    def __exit__(self, typ, value, tb):
        self.stream.close()
        if typ is None:
            require(self.used == self.size and self.digest.hexdigest() == self.pin, "incomplete input")
