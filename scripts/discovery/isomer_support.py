"""Fixed TRAIN (0,) catalogue alternatives shared by exact composition.

Group g has packed negatives bits[off[g]:off[g+1]]. Add log_weight[g]
to their training logits only. Include the distinct fitting identities
for g exactly once as separate, unsampled terms, including the target.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType

import numpy as np

ROOT = Path("data/tmp/isomer_support_20261211")
RELEASE = ROOT / "receipt.json"
RECEIPT_SHA = "051f5810cd5e4b4c9ac1ff97534977357de1b8cbe3e67307376103fc319a1fb1"
K = 32
WIDTH = 1152
LAYOUT = dict(
    owners="<u4",
    group="<i4",
    formula="<i2",
    off="<i8",
    native="<i8",
    population="<i8",
    address="<i8",
    rep_start="<i8",
    log_weight="<f4",
)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def _validate(*, owners, group, formula, off, native, population, address, rep_start, log_weight):
    n = len(formula)
    _require(
        owners.ndim == 1 and len(owners) > 0 and np.all(owners[1:] > owners[:-1]), "wrong fit owner order"
    )
    _require(
        group.shape == owners.shape and n > 0 and np.array_equal(np.unique(group), np.arange(n)),
        "wrong composition groups",
    )
    _require(
        formula.shape == (n, 16)
        and (formula >= 0).all()
        and formula.any(1).all()
        and np.array_equal(np.unique(formula, axis=0), formula),
        "wrong formula order",
    )
    _require(
        all(a.shape == (n,) for a in (native, population, rep_start, log_weight))
        and (population >= 0).all()
        and (population <= native).all()
        and (rep_start >= 0).all()
        and np.all(native - population <= np.bincount(group)),
        "invalid catalogue sizes",
    )
    count = np.minimum(population, K)
    _require(
        off.shape == (n + 1,)
        and off[0] == 0
        and np.array_equal(np.diff(off), count)
        and address.shape == (off[-1],),
        "wrong sampling budget",
    )
    expected = np.log(np.maximum(population, 1) / np.maximum(count, 1)).astype(np.float32)
    _require(np.array_equal(log_weight, expected), "wrong sampling correction")
    slot = np.repeat(np.arange(n), count)
    _require(
        np.all(address >= rep_start[slot])
        and np.all(address < rep_start[slot] + native[slot])
        and len(np.unique(address)) == len(address)
        and np.all((slot[1:] != slot[:-1]) | (address[1:] > address[:-1])),
        "foreign or repeated physical representative",
    )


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
    bits: np.ndarray
    binding: MappingProxyType
    sha256: str


def _open(root: Path, pin: str):
    _require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"receipt.json", "layout.npz", "bits.u8"}
        and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
        "wrong catalogue package",
    )
    raw = (root / "receipt.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, "changed catalogue receipt")
    doc = json.loads(raw)
    _require(
        doc["schema"] == "casmi.train.isomer-support.v1"
        and doc["teacher"] == [0]
        and doc["packed_width"] == WIDTH
        and doc["alternatives"] == K
        and doc["allow_evaluation"] is False
        and doc["allow_promotion"] is False,
        "wrong fit contract",
    )
    raw = (root / "layout.npz").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == doc["layout"], "changed catalogue layout")
    arrays = {}
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        _require(sorted(archive.files) == sorted(LAYOUT), "changed columns")
        for name, dtype in LAYOUT.items():
            a = archive[name]
            _require(a.dtype == np.dtype(dtype), "wrong catalogue type")
            arrays[name] = np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)
    _validate(**arrays)
    binding = doc["binding"]
    _require(
        _sha(arrays["owners"]) == binding["owners"]
        and _sha(arrays["group"].astype("<i8")) == binding["groups"]
        and _sha(arrays["address"]) == doc["sample"],
        "wrong fit axes",
    )
    shape = (len(arrays["address"]), WIDTH)
    with (root / "bits.u8").open("rb") as handle:
        _require(handle.seek(0, 2) == shape[0] * WIDTH, "wrong packed size")
        bits = np.memmap(handle, mode="r", dtype=np.uint8, shape=shape)
        _require(hashlib.sha256(bits).hexdigest() == doc["bits"], "changed catalogue bits")
    return Support(**arrays, bits=bits, binding=MappingProxyType(binding), sha256=pin)


def load() -> Support:
    """Verify the declared receipt and full bit payload on the same read-only mapping."""
    return _open(ROOT, RECEIPT_SHA)
