"""Authenticated, memory-mapped graph inputs for CPU connectivity circuits.

Each .bin has a little-endian int32 header (graphs, atoms, bonds), then
position[i32; graphs], atom_off[i32; graphs+1], bond_off[i32; graphs+1],
src[u8; bonds], dst[u8; bonds], order[u8; atoms], width[u8; graphs].
Original flat positions are strictly ascending with no padding sentinel.
Order lists original local atoms from first eliminated to last.
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path("data/tmp/discovery_cluster_order_20261212")
PIN = "a2c59063b59dea6217b52bd8ce9734642bcd3cdb11048713490d30d3e1cc6c14"
ROLES = ("fit", "history", "prospective", "w1", "h1", "np500")


class Graphs(NamedTuple):
    position: np.ndarray
    atom_off: np.ndarray
    bond_off: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    order: np.ndarray
    width: np.ndarray


def decode(data):
    n, a, e = map(int, np.frombuffer(data, "<i4", 3))
    end = 12 + 4 * (3 * n + 2) + 2 * e + a + n
    if n < 1 or a < n or e < 0 or end != len(data):
        raise ValueError("bad graph input extent")
    count = 3 * n + 2
    iv = np.frombuffer(data, "<i4", count, offset=12)
    bv = np.frombuffer(data, "u1", offset=12 + 4 * count)
    result = Graphs(
        iv[:n],
        iv[n : 2 * n + 1],
        iv[2 * n + 1 :],
        bv[:e],
        bv[e : 2 * e],
        bv[2 * e : 2 * e + a],
        bv[2 * e + a :],
    )
    if result.atom_off[-1] != a or result.bond_off[-1] != e:
        raise ValueError("invalid CSR offsets")
    return result


def load(role):
    if role not in ROLES:
        raise ValueError("unsupported circuit axis")
    receipt = (ROOT / "receipt.json").read_bytes()
    if hashlib.sha256(receipt).hexdigest() != PIN:
        raise ValueError("wrong order receipt")
    doc = json.loads(receipt)
    meta = doc["roles"][role]
    path = ROOT / f"{role}.bin"
    if (
        path.resolve() != path.absolute()
        or doc["schema"] != 1
        or doc["allow_promotion"]
        or doc["allow_evaluation"]
    ):
        raise ValueError("unsupported circuit artifact")
    data = np.memmap(path, mode="r", dtype=np.uint8)
    if hashlib.sha256(data).hexdigest() != meta["file"]:
        raise ValueError("circuit payload drift")
    return decode(data)
