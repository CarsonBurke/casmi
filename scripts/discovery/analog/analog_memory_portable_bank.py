"""Read the rooted fragment vocabulary without loading any development archives."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.inverse.completion_calibration import Likelihood
from scripts.discovery import observed_bank_codec as codec
from scripts.discovery.observed_bundle import require, verified

FORMAT = "casmi.completion.root.v1"
FIELDS = ("base", "rich", "broad", "detail")


def identity(root, pin):
    root = Path(root)
    path = root / "identity.json"
    require(path.stat().st_size < (1 << 20), "oversized completion manifest")
    doc = json.loads(verified(path, pin))
    n = doc["rows"]
    require(
        doc["schema"] == FORMAT
        and 0 < n < (1 << 24)
        and doc["tile"] == codec.TILE
        and doc["width"] == codec.WIDTH
        and len(doc["blocks"]) == (n + codec.TILE - 1) // codec.TILE
        and (root / "bits.zst").stat().st_size == sum(size for size, _, _ in doc["blocks"]),
        "malformed completion archive",
    )
    return doc


def fragments(root, pin):
    """Index keys by exact composition. Witness equality matters only for singletons."""
    doc = identity(root, pin)
    raw = verified(Path(root) / "fragments.npz", doc["fragments"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        x = dict(f)
    n = doc["rows"]
    data = SimpleNamespace(**{k: x[k] for k in ("code", "source", "freq", "off", "formula", "ptr", "order")})
    require(
        data.source.shape == data.freq.shape == data.order.shape == (n,)
        and data.off.shape == (n + 1,)
        and data.off[0] == 0
        and data.off[-1] == len(data.code)
        and np.all(np.diff(data.off) > 0)
        and data.code.dtype == np.int32
        and data.formula.shape == (len(data.ptr) - 1, 16)
        and data.formula.dtype == np.int16
        and np.all(np.diff(data.ptr) > 0)
        and data.ptr[0] == 0
        and data.ptr[-1] == n
        and data.order.min() == 0
        and data.order.max() == n - 1
        and np.all(data.source >= 0)
        and np.all(data.freq > 0),
        "bad completion inventory",
    )
    data.width = doc["code_width"]
    data.n_sources = int(data.source.max()) + 1
    data.tables = tuple(x[k] for k in FIELDS)
    data.models = tuple(
        Likelihood(**{k: x[f"{prefix}_{k}"] for k in Likelihood.__dataclass_fields__})
        for prefix in ("source", "retention")
    )
    return data


def bits(root, pin):
    """Yield one MSB-first tile at a time in rooted-fragment address order."""
    doc = identity(root, pin)
    n = doc["rows"]
    with (Path(root) / "bits.zst").open("rb") as f:
        for i, (length, size, proof) in enumerate(doc["blocks"]):
            payload = f.read(length)
            require(hashlib.sha256(payload).hexdigest() == proof, "corrupted completion bits")
            yield codec.decode(payload, size, min(n - i * codec.TILE, codec.TILE))
