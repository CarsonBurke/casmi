"""Bind measured precursor proposals to exact indexed molecular fingerprints.

The physical asset is query independent. It contains every representative
prefix in isomer order, omitting only the tails of non-representative drawings.
Actual menu rows are the union of allowed prefixes after identity exclusions.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from scripts.discovery import observed_bank_codec as codec
from scripts.discovery.observed_bank_codec import TILE, WIDTH, require

ROOT = Path("data/tmp/discovery_observed_bank_20261212")
ROWS = 90_446_124
OFFSETS = "0c2483c4cb15b61a5f3b50ba96d9138a063e10f3f657908773434f8cbef2f6b3"
SIZES = "3638b3e733bd6a202c7044066d5d4835911c49c6aa93085ad581be2209a431f6"
CHANNELS = ["morgan2-2048", "morgan3-4096", "atompair-2048", "torsion-1024"]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pin(path, pin, cap):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= cap, "untrusted metadata")
    raw = path.read_bytes()
    require(_sha(raw) == pin, "changed physical receipt")
    return raw


@dataclass(frozen=True, slots=True, eq=False)
class Index:
    file: Path
    off: np.ndarray
    raw: np.ndarray
    checksums: np.ndarray
    sha256: str
    rows: int

    def unpack(self, i, data):
        require(
            len(data) == self.off[i + 1] - self.off[i]
            and hashlib.sha256(data).digest() == self.checksums[i].tobytes(),
            "incomplete or changed payload",
        )
        return codec.decode(data, int(self.raw[i]), min(TILE, self.rows - i * TILE))


def index(root, pin):
    """Authenticate small metadata once. Each consumed tile authenticates on demand."""
    root = Path(root)
    doc = json.loads(_pin(root / "receipt.json", pin, 16384))
    path = root / "blocks.zst"
    require(
        doc["schema"] == codec.FORMAT
        and doc["rows"] == ROWS
        and doc["width"] == WIDTH
        and doc["tile"] == TILE
        and doc["sources"]["offsets"] == OFFSETS
        and doc["sources"]["sizes"] == SIZES
        and doc["sources"]["codec"] == _sha(Path(codec.__file__).read_bytes())
        and doc["channels"] == CHANNELS
        and path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == doc["bytes"],
        "changed physical projection",
    )
    n = (ROWS + TILE - 1) // TILE
    with np.load(io.BytesIO(_pin(root / "index.npz", doc["index"], 1024**2)), allow_pickle=False) as z:
        off, raw, checksums = z["off"], z["raw"], z["sha"]
    require(
        off.dtype == np.int64
        and raw.dtype == np.uint32
        and checksums.dtype == np.uint8
        and off.shape == (n + 1,)
        and raw.shape == (n,)
        and checksums.shape == (n, 32)
        and off[0] == 0
        and off[-1] == doc["bytes"]
        and np.all(np.diff(off) > 0)
        and np.all(raw > 0),
        "invalid physical block index",
    )
    for a in (off, raw, checksums):
        a.flags.writeable = False
    return Index(path, off, raw, checksums, pin, ROWS)


@njit(cache=True, nogil=True)
def _materialize(sid, logical, origin, first, widths, banned, skip):
    cursor = 0
    for i in range(len(origin)):
        stop = origin[i] + widths[i]
        pos = origin[i]
        j = skip[i]
        while pos < stop:
            end = min(stop, banned[j]) if j < len(banned) else stop
            for physical in range(pos, end):
                sid[cursor] = physical
                logical[cursor] = first[i] + physical - origin[i]
                cursor += 1
            pos = end + 1
            j += 1
    return cursor


@dataclass(frozen=True, slots=True, eq=False)
class Axes:
    group: np.ndarray
    off: np.ndarray
    sid: np.ndarray
    logical: np.ndarray
    selected: np.ndarray


def axes(search, grid, *, full=False):
    """Construct one sorted physical position per visible candidate, shared across all owners."""
    r, banned = search.routes, search.banned
    require(
        banned.ndim == 1
        and banned.dtype == np.int64
        and np.all(np.diff(banned) > 0)
        and np.all((banned >= 0) & (banned < grid.off[-1]))
        and grid.off.shape == (len(grid.reps) + 1,)
        and grid.off[0] == 0
        and grid.off[-1] < 2**31
        and np.all(grid.reps > 0)
        and np.all(np.diff(grid.off) >= grid.reps)
        and r.group.dtype.kind in "iu"
        and np.all((r.group >= 0) & (r.group < len(grid.reps)))
        and np.array_equal(grid.off[r.group], r.start)
        and np.array_equal(grid.reps[r.group], r.size),
        "incorrect physical representative ranges",
    )
    left = np.searchsorted(banned, r.start)
    excluded = np.searchsorted(banned, r.start + r.size) - left
    require(np.array_equal(r.visible, r.size - excluded), "unaccounted identity exclusions")
    selected = (r.visible > 0) if full else r.active & (r.visible > 0)
    g, ix = np.unique(r.group[selected], return_index=True)
    use = np.flatnonzero(selected)[ix]
    off = np.r_[np.int64(0), r.visible[use].cumsum(dtype=np.int64)]
    first = grid.reps.cumsum(dtype=np.int64)[g] - grid.reps[g]
    sid = np.empty(off[-1], np.int32)
    logical = np.empty_like(sid)
    count = _materialize(sid, logical, r.start[use], first, r.size[use], banned, left[use])
    require(count == off[-1], "candidate enumeration mismatch")
    for array in (g, off, sid, logical, selected):
        array.flags.writeable = False
    return Axes(g, off, sid, logical, selected)


@dataclass(frozen=True, slots=True, eq=False)
class Packed:
    index: Index
    row: np.ndarray
    sequential: bool
    dtype = np.dtype(np.uint8)

    def __len__(self):
        return len(self.row)

    @property
    def shape(self):
        return (len(self), WIDTH)

    def __getitem__(self, key):
        """Small lookups and parity checks. Use the stream for dense traversal."""
        if isinstance(key, slice):
            key = np.arange(*key.indices(len(self)), dtype=np.int64)
        loc = np.asarray(key)
        require(loc.dtype.kind in "iu" and np.all((loc >= 0) & (loc < len(self))), "bad selected slot")
        source = self.row[loc.reshape(-1)]
        order = np.argsort(source)
        blocks = source[order] // TILE
        result = np.empty((len(order), WIDTH), np.uint8)
        cuts = np.unique(blocks, return_index=True)[1]
        with self.index.file.open("rb", buffering=0) as f:
            for a, b in zip(cuts, np.r_[cuts[1:], len(blocks)] if len(cuts) else cuts, strict=True):
                i = int(blocks[a])
                lo, hi = self.index.off[i : i + 2]
                f.seek(lo)
                packed = self.index.unpack(i, f.read(hi - lo))
                take = order[a:b]
                result[take] = packed[source[take] - i * TILE]
        return result.reshape(*loc.shape, WIDTH)


@dataclass(frozen=True, slots=True, eq=False)
class Bank:
    search: object
    group: np.ndarray
    off: np.ndarray
    sid: np.ndarray
    selected: np.ndarray
    bits: Packed
    sha256: str

    @property
    def ids(self):
        return self.search.ids


def from_search(search, grid, *, pin, root=ROOT, full=False, sequential=True):
    """Kaggle path. Inputs are fresh observed_search.from_parquet and its verified grid."""
    table = index(root, pin)
    require(int(grid.reps.sum()) == table.rows, "different physical catalogue")
    a = axes(search, grid, full=full)
    raw = search.sha256
    if not raw:
        # Production projections are fresh and have no archived search receipt.
        arrays = {k: _sha(np.ascontiguousarray(x)) for k, x in search.arrays().items()}
        raw = _sha(json.dumps(arrays, sort_keys=True).encode())
    binding = dict(
        projection=pin,
        source=raw,
        groups=_sha(a.group),
        offsets=_sha(a.off),
        selected=_sha(a.selected),
        sid=_sha(a.sid),
        logical=_sha(a.logical),
        transport=_sha(Path(__file__).read_bytes()),
        full=full,
    )
    digest = _sha(json.dumps(binding, sort_keys=True).encode())
    return Bank(search, a.group, a.off, a.sid, a.selected, Packed(table, a.logical, sequential), digest)


def open_bank(role, pin, *, full=False):
    """Offline replay path. Resolve only a complete signed observation projection."""
    from scripts.discovery import observed_bank_release, observed_search

    panel = observed_search.load(role, pin)
    return from_search(
        panel, observed_search.catalogue(), pin=observed_bank_release.SHA, full=full, sequential=False
    )
