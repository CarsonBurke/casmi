"""Constant-memory access to a signed OOF product tape for a fixed FIT inventory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/discovery_products_crossfit_20261212/orders")
COEFFICIENTS = "61ed0367be05f2a825313d6763c30cb9dd2ee694b518fe21d994e69dd23a8d38"


def _digest(path):
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError("indirect product artifact")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_values(active_pin, route_pin, n_rows):
    """n_rows is the number of physical owner-formula edges, including empty inventories."""
    if not all(
        isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)
        for pin in (active_pin, route_pin)
    ):
        raise ValueError("wrong release digest")
    folder = ROOT / active_pin
    receipt = folder / "receipt.json"
    if _digest(receipt) != active_pin:
        raise ValueError("changed product release")
    doc = json.loads(receipt.read_bytes())
    values = folder / "products.npy"
    if not (
        doc["binding"]["schema"] == "casmi.discovery.crossfit.extended.v1"
        and doc["binding"]["fit"] == COEFFICIENTS
        and doc["binding"]["allow_promotion"] is False
        and doc["input"] == route_pin
        and doc["stats"]["total"] == n_rows
        and sum(doc["stats"][k] for k in ("previous", "declared", "projected")) == n_rows
        and _digest(values) == doc["sha256"]
    ):
        raise ValueError("wrong observed inventory, price length or tape digest")
    x = np.load(values, allow_pickle=False, mmap_mode="r")
    if x.shape != (n_rows,) or x.dtype != np.float32:
        raise ValueError("wrong price layout")
    return x
