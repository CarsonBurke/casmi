"""TRAIN teacher (0,) hard proposals and uniform tail, sharing the original 38043 bits.

Per-group candidates occupy [off[g], off[g+1]). The first hard_count[g]
have unit inclusion probability. log_weight indexes individual candidates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType

import numpy as np

from scripts.discovery import isomer_support as uniform

ROOT = Path("data/tmp/isomer_hard_support_20261211")
RELEASE = ROOT / "receipt.json"
RECEIPT_SHA = "770c0e639346b68550bbef18839061798e200dca0407b17c5af4164dd21edf94"
H = 16
K = uniform.K
WIDTH = uniform.WIDTH
TYPES = dict(address="<i8", route="<i4", hard_count="<i4", log_weight="<f4", delta="<i8")


def _require(ok: bool, why: str):
    if not ok:
        raise ValueError(why)


def _validate(base, arrays):
    address, route, h, correction, delta = (arrays[k] for k in TYPES)
    n = len(base.address)
    _require(
        address.shape == route.shape == correction.shape == (n,) and delta.ndim == 1,
        "wrong candidate dimensions",
    )
    _require(
        h.shape == base.population.shape and np.array_equal(h, np.minimum(H, base.population)),
        "changed hard budget",
    )
    count = np.diff(base.off)
    tail = count - h
    g = np.repeat(np.arange(len(count)), count)
    targeted = np.arange(n) - base.off[g] < h[g]
    expected = np.log(np.maximum(base.population - h, 1) / np.maximum(tail, 1))
    _require(
        np.array_equal(correction, np.where(targeted, 0.0, expected[g]).astype("<f4")),
        "changed inclusion probability",
    )
    _require(
        np.unique(address).size == n
        and np.all(address >= base.rep_start[g])
        and np.all(address < base.rep_start[g] + base.native[g]),
        "foreign or repeated alternative",
    )
    fresh = route < 0
    _require(
        np.all(targeted[fresh])
        and (route[~fresh] < n).all()
        and np.array_equal(base.address[route[~fresh]], address[~fresh]),
        "wrong uniform reuse",
    )
    _require(
        np.array_equal(np.sort(-1 - route[fresh]), np.arange(len(delta)))
        and (np.diff(delta) > 0).all()
        and not np.isin(delta, base.address).any()
        and np.array_equal(delta[-1 - route[fresh]], address[fresh]),
        "wrong fresh support",
    )


@dataclass(frozen=True, slots=True, eq=False)
class BitRows:
    """A packed candidate matrix with bounded gathers from two authenticated maps."""

    original: np.ndarray
    added: np.ndarray
    route: np.ndarray
    dtype = np.dtype(np.uint8)
    ndim = 2

    @property
    def shape(self):
        return len(self.route), WIDTH

    def __len__(self):
        return len(self.route)

    def __getitem__(self, index):
        code = self.route[index]
        if np.ndim(code) == 0:
            return self.original[code] if code >= 0 else self.added[-1 - code]
        rows = np.empty(code.shape + (WIDTH,), np.uint8)
        reuse = code >= 0
        rows[reuse] = self.original[code[reuse]]
        rows[~reuse] = self.added[-1 - code[~reuse]]
        rows.flags.writeable = False
        return rows


@dataclass(frozen=True, slots=True, eq=False)
class Support:
    owners: np.ndarray
    group: np.ndarray
    formula: np.ndarray
    off: np.ndarray
    population: np.ndarray
    native: np.ndarray
    address: np.ndarray
    rep_start: np.ndarray
    log_weight: np.ndarray
    hard_count: np.ndarray
    bits: BitRows
    binding: MappingProxyType
    sha256: str


def _open(root, pin, base):
    _require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"receipt.json", "layout.npz", "delta.u8"}
        and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
        "unexpected hard support package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, "changed hard receipt")
    doc = json.loads(raw)
    _require(
        doc["schema"] == "casmi.train.isomer-hard.v1"
        and doc["uniform"] == base.sha256
        and doc["hard"] == H
        and doc["alternatives"] == K
        and doc["allow_evaluation"] is False
        and doc["allow_promotion"] is False,
        "wrong hard support parent",
    )
    raw = (root / "layout.npz").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == doc["layout"], "changed hard layout")
    columns = {}
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        _require(sorted(data.files) == sorted(TYPES), "unexpected hard support columns")
        for key, dtype in TYPES.items():
            a = data[key]
            _require(a.dtype == np.dtype(dtype), "wrong hard support type")
            columns[key] = np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)
    _validate(base, columns)
    n = len(columns.pop("delta"))
    with (root / "delta.u8").open("rb") as f:
        _require(n == doc["fresh"] and f.seek(0, 2) == n * WIDTH, "changed delta shape")
        bits = np.memmap(f, mode="r", dtype=np.uint8, shape=(n, WIDTH))
        _require(hashlib.sha256(bits).hexdigest() == doc["delta"], "changed delta contents")
    matrix = BitRows(base.bits, bits, columns.pop("route"))
    return Support(
        **columns,
        owners=base.owners,
        group=base.group,
        formula=base.formula,
        off=base.off,
        population=base.population,
        native=base.native,
        rep_start=base.rep_start,
        bits=matrix,
        binding=base.binding,
        sha256=pin,
    )


def load() -> Support:
    """Confirm old and new payloads before allowing a model to gather a single row."""
    return _open(ROOT, RECEIPT_SHA, uniform.load())
