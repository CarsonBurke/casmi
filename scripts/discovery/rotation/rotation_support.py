"""Read the sealed TRAIN-only continuation of the uniform catalogue sample."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from dataclasses import dataclass

import numpy as np

from scripts.discovery import isomer_support, rotation_plan
from scripts.discovery.rotation_plan import EPOCHS, EXTRA, ROOT, ROWS, require

RECEIPT_SHA = "cc3c28ccd11fbfa62d7b180899c056afa9873586bcffe7835d928626b1440611"
ORDER_SHA = "5bc48f157a103b3f894c4ffc09c2721768194cfd6c4b2b27b405f36b969e1a5a"
ADDRESS_SHA = "3c78837a05fb1ba3dae57103b0eb64a4aa0b759b2347dc92b8b5c33366cb5304"
EXCLUDED_SHA = "27dcf8c94088c3e9fd6535615a0c1c82164e2234705a0ee704da18fee32a861e"


@dataclass(frozen=True, slots=True, eq=False)
class Rotation:
    bits: np.memmap
    order: np.ndarray
    sha256: str


def _payload(path, proof, count, *, verify):
    with path.open("rb") as f:
        stat = os.fstat(f.fileno())
        require(
            stat.st_nlink == 1
            and not stat.st_mode & 0o222
            and not path.is_symlink()
            and path.is_file()
            and stat.st_size == proof["bytes"] == count * isomer_support.WIDTH
            and (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
            == (proof["dev"], proof["ino"], proof["mtime"], proof["ctime"]),
            "changed packed catalogue payload",
        )
        if verify:
            require(hashlib.file_digest(f, "sha256").hexdigest() == proof["sha256"], "bad catalogue SHA")
        view = np.memmap(f, mode="r", dtype=np.uint8, shape=(count, isomer_support.WIDTH))
        view._mmap.madvise(mmap.MADV_SEQUENTIAL)
        return view


def load(bank, *, verify_bits=False):
    require(
        type(bank) is isomer_support.Support
        and bank.sha256 == isomer_support.RECEIPT_SHA
        and len(bank.address) == ROWS - EXTRA,
        "wrong fixed bank",
    )
    require(
        not ROOT.is_symlink()
        and ROOT.resolve() == ROOT.absolute()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "extra.u8", "order.u16"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "untrusted rotation directory",
    )
    with (ROOT / "receipt.json").open("rb") as stream:
        raw = stream.read(16384)
    require(hashlib.sha256(raw).hexdigest() == RECEIPT_SHA, "changed rotation receipt")
    doc = json.loads(raw)
    require(
        doc["schema"] == "casmi.train.rotated-support.v1"
        and doc["teacher"] == [0]
        and doc["epochs"] == EPOCHS
        and doc["pool"] == ROWS
        and doc["added"] == EXTRA
        and doc["allow_promotion"] is doc["allow_evaluation"] is False
        and doc["support"] == bank.sha256
        and doc["interactions"] == 48_196_757
        and doc["excluded"] == EXCLUDED_SHA
        and doc["rows"] == ADDRESS_SHA
        and doc["order"] == ORDER_SHA,
        "changed rotation declaration",
    )
    with open(rotation_plan.__file__, "rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == doc["code"]["rotation_plan.py"],
            "changed schedule",
        )
    require((ROOT / "order.u16").stat().st_size == 2 * ROWS, "changed order length")
    raw = (ROOT / "order.u16").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == doc["order"], "changed rotation order")
    return Rotation(
        _payload(ROOT / "extra.u8", doc["bits"], EXTRA, verify=verify_bits),
        np.frombuffer(raw, dtype="<u2"),
        RECEIPT_SHA,
    )


def address_maps(bank, order):
    """Translate old logical slots to physical bit rows. The terminal slot pads every pass."""
    offsets, groups, base = rotation_plan.check_order(bank, order)
    lengths = np.diff(bank.off)
    tails = np.diff(offsets) - lengths
    extra_groups = np.repeat(groups.astype(np.int32), tails[groups])
    n = int(bank.off[-1])
    slots = np.arange(n, dtype=np.int32)
    group = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)

    def expand(x):
        return x.astype(np.int32)[group]

    origin = expand(bank.off)
    k = expand(lengths)
    position = slots - origin
    size = expand(np.diff(offsets))
    prefix = expand(offsets)
    suffix = expand(base) - k
    out = np.empty((EPOCHS, n + 1), dtype=np.int32)
    out[:, -1] = len(order)
    out[0, :-1] = slots
    for epoch in range(1, EPOCHS):
        index = order[prefix + (position + epoch * k) % size]
        out[epoch, :-1] = np.where(index < k, origin, suffix) + index
    return out, extra_groups
