"""Load the signed additive energy channel for one complete TRAIN role only.

The lazy loader never opens the opposite role's file. Use local column i as
65536+i. Keep the original spectral row intact. The control multiplies only
the additional values by sign[owner], both when fitting and scoring.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/discovery_energy_moments_20261211")
FIT = "9b56a36c46b09d279a9b176459991951c96de9ab4d21d0fd2c14b2966bae6802"
RECEIVER = "9ffded56a9c8a8a9d4c79779cafdb1ce8b09eb476d2edb3ef5d7b04aa68cfc67"
FIT_PAIRS = "771bec5f7adcc778e8993927d83c292f179035d3591bcb8dd3830d540313690e"
RECEIVER_PAIRS = "9e3d5abee26f9718884e89174676567d2a682b5b9adbe87f94794c3f869861d9"
BASE = "1749ccdc3289b2d3fb28036f78e7ce365a465101e45be1805e0aa1fc659ef611"
PLAN = "a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0"
WIDTH = 4096
TYPES = dict(owners="<u4", indptr="<i8", indices="<i4", values="<f4", sign="<f4")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _sign(owners):
    """A fixed independent bit per physical owner, invariant to role and packing."""
    tag = b"casmi.energy-moments.orientation.v1/"
    return np.fromiter(
        (1 if hashlib.sha256(tag + int(i).to_bytes(4, "little")).digest()[0] & 1 else -1 for i in owners),
        dtype="<f4",
        count=len(owners),
    )


@dataclass(frozen=True, slots=True, eq=False)
class Moments:
    owners: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    sign: np.ndarray
    sha256: str
    width = WIDTH

    def __len__(self):
        return len(self.owners)


def _validate(x, owners):
    ptr = x.indptr
    n = len(owners)
    _require(
        np.array_equal(x.owners, owners)
        and np.array_equal(x.sign, _sign(owners))
        and len(ptr) == n + 1
        and ptr[0] == 0
        and ptr[-1] == len(x.indices) == len(x.values)
        and np.all(np.diff(ptr) >= 0),
        "wrong moment axes",
    )
    for a in range(0, n, 4096):
        p = ptr[a : min(n, a + 4096) + 1]
        v = x.values[p[0] : p[-1]]
        if not len(v):
            continue
        i = x.indices[p[0] : p[-1]]
        starts = p[:-1][np.diff(p) > 0] - p[0]
        increasing = i[1:] > i[:-1]
        increasing[starts[1:] - 1] = True
        _require(
            increasing.all()
            and i.min() >= 0
            and i.max() < WIDTH
            and (v != 0).all()
            and np.all(np.add.reduceat(v.astype(np.float64) ** 2, starts) <= 0.2500001),
            "invalid moments",
        )


def _read(root, pin, role, rows):
    _require(
        not root.is_symlink()
        and {f.name for f in root.iterdir()} == {*TYPES, "receipt.json"}
        and all(f.is_file() and not f.is_symlink() for f in root.iterdir()),
        "changed moment package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, "changed moment receipt")
    meta = json.loads(raw)
    _require(
        meta["schema"] == "casmi.train.energy-moments.v1"
        and meta["role"] == role
        and meta["pairs"] == _sha(rows)
        and meta["base"] == BASE
        and meta["plan"] == PLAN
        and meta["width"] == WIDTH
        and meta["allow_promotion"] is False
        and meta["allow_evaluation"] is False
        and set(meta["files"]) == set(TYPES),
        "unexpected moment role",
    )
    columns = {}
    for name, dtype in TYPES.items():
        blob = (root / name).read_bytes()
        _require(
            meta["files"][name] == dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()),
            "changed moment file",
        )
        columns[name] = np.frombuffer(blob, dtype)
    x = Moments(**columns, sha256=pin)
    _validate(x, np.unique(rows[:, 1]))
    return x


class _Release:
    def for_fit(self, rows: np.ndarray) -> Moments:
        _require(
            type(rows) is np.ndarray
            and rows.dtype == np.dtype("<u4")
            and rows.ndim == 2
            and rows.shape[1] == 2
            and len(rows) > 0,
            "wrong moment pairs",
        )
        sha = _sha(rows)
        if sha == FIT_PAIRS:
            return _read(ROOT / "fit", FIT, "fit", rows)
        if sha == RECEIVER_PAIRS:
            return _read(ROOT / "receiver", RECEIVER, "receiver", rows)
        raise ValueError("not a complete authorized moment role")


def load() -> _Release:
    return _Release()
