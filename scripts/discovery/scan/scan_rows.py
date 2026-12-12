"""One signed role of unit-length nominal fragment and loss rows, in physical order."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery.energy_moments import FIT_PAIRS, PLAN, RECEIVER_PAIRS, _require, _sha

ROOT = Path("data/tmp/discovery_scan_rows_20261211")
FIT = "21e57120f2f7f62168377e6868dde86ccb18b5d7c4ae55700fc6c074e8bf423e"
RECEIVER = "4a049a3116da025c279a278ad14e18997f9010db784140baebe2701b4e327021"
WIDTH = 2048
TYPES = dict(owners="<u4", owner_offsets="<i8", indptr="<i8", indices="<i4", values="<f4")
MEASUREMENTS = "b2397ccc64e99ae2811cda7d70a36a61c1ca3d51da3e4f2722431062cd97ebdb"


@dataclass(frozen=True, slots=True, eq=False)
class Rows:
    owners: np.ndarray
    owner_offsets: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    sha256: str
    width = WIDTH

    def __len__(self):
        return len(self.owners)


def physical(pairs):
    """Canonical order for signed acquisition pairs already sorted by scan."""
    _require(np.all(pairs[1:, 0] > pairs[:-1, 0]), "duplicate or unordered scans")
    return pairs[np.argsort(pairs[:, 1], kind="stable")]


def _validate(x, ordered):
    owners, counts = np.unique(ordered[:, 1], return_counts=True)
    p = x.indptr
    _require(
        np.array_equal(x.owners, owners)
        and x.owner_offsets.shape == (len(owners) + 1,)
        and x.owner_offsets[0] == 0
        and np.array_equal(np.diff(x.owner_offsets), counts)
        and p.shape == (len(ordered) + 1,)
        and p[0] == 0
        and p[-1] == len(x.indices) == len(x.values)
        and (np.diff(p) > 0).all()
        and (np.diff(p) <= WIDTH).all(),
        "wrong scan or token axis",
    )
    for a in range(0, len(ordered), 4096):
        ptr = p[a : min(len(ordered), a + 4096) + 1]
        cols = x.indices[ptr[0] : ptr[-1]]
        v = x.values[ptr[0] : ptr[-1]]
        starts = ptr[:-1] - ptr[0]
        increasing = cols[1:] > cols[:-1]
        increasing[starts[1:] - 1] = True
        _require(
            increasing.all()
            and cols.min() >= 0
            and cols.max() < WIDTH
            and (v > 0).all()
            and (np.abs(np.add.reduceat(v.astype(np.float64) ** 2, starts) - 1) <= 2e-7).all(),
            "invalid scan row",
        )


def _read(root, pin, role, pairs):
    _require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {*TYPES, "receipt.json"}
        and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
        "wrong scan package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, "wrong scan receipt")
    meta = json.loads(raw)
    ordered = physical(pairs)
    _require(
        meta["schema"] == "casmi.train.scan-rows.v1"
        and meta["plan"] == PLAN
        and meta["role"] == role
        and meta["pairs"] == _sha(pairs)
        and meta["physical"] == _sha(ordered)
        and meta["measurements"] == MEASUREMENTS
        and meta["width"] == WIDTH
        and meta["allow_promotion"] is False
        and meta["allow_evaluation"] is False
        and set(meta["files"]) == set(TYPES),
        "unexpected scan binding",
    )
    columns = {}
    for name, dtype in TYPES.items():
        path = root / name
        info = meta["files"][name]
        _require(0 < path.stat().st_size == info["bytes"], "wrong scan payload length")
        column = np.memmap(path, mode="r", dtype=dtype)
        _require(_sha(column) == info["sha256"], "wrong scan payload hash")
        columns[name] = column
    x = Rows(**columns, sha256=pin)
    _validate(x, ordered)
    return x


class _Release:
    def for_fit(self, pairs: np.ndarray) -> Rows:
        _require(
            type(pairs) is np.ndarray
            and pairs.dtype == np.dtype("<u4")
            and pairs.ndim == 2
            and pairs.shape[1] == 2
            and len(pairs) > 0,
            "wrong scan pairs",
        )
        sha = _sha(pairs)
        if sha == FIT_PAIRS:
            return _read(ROOT / "fit", FIT, "fit", pairs)
        if sha == RECEIVER_PAIRS:
            return _read(ROOT / "receiver", RECEIVER, "receiver", pairs)
        raise ValueError("not a complete authorized scan role")


def load() -> _Release:
    """The only files opened by for_fit are those of the requested role."""
    return _Release()
