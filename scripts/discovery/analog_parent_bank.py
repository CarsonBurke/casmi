"""Read admitted parent rows in catalogue order, one signed presence block at a time."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import observed_bank as bank
from scripts.discovery import observed_bank_io as stream
from scripts.discovery import observed_sites
from scripts.discovery.observed_bank_codec import TILE, WIDTH, require
from scripts.discovery.observed_bundle import verified

FORMAT = "casmi.parent.public.v1"


@dataclass(frozen=True, slots=True)
class Assets:
    graph: Path
    graph_pin: str
    inventory: object
    pin: str
    sid: np.ndarray
    natural: np.ndarray
    skeleton: np.ndarray
    source: bank.Index

    def rows(self, sid):
        positions = np.searchsorted(self.sid, sid)
        require(
            sid.ndim == 1 and sid.dtype.kind in "iu" and np.all(sid[1:] > sid[:-1])
            and (not len(sid) or positions[-1] < len(self.sid))
            and np.array_equal(self.sid[positions], sid),
            "foreign public parent",
        )
        return positions.astype(np.int32)

    def bits(self, sid, workers):
        if not len(sid):
            return
        selected = bank.Packed(self.source, self.rows(sid), True)
        filled = 0
        dest = np.empty((TILE, WIDTH), np.uint8)
        for block in stream.blocks(selected, 0, len(sid), workers=workers):
            _, a, b, _ = block
            while a < b:
                end = min(a + TILE - filled, b)
                stream.transfer(selected, block, dest[filled : filled + end - a], a, end)
                filled += end - a
                a = end
                if filled == TILE:
                    yield dest
                    dest = np.empty((TILE, WIDTH), np.uint8)
                    filled = 0
        if filled:
            yield dest[:filled]


def open_assets(root, pins, inventory, *, parent=None):
    root = Path(root)
    folder = root / "parent" if parent is None else Path(parent)
    proof = folder / "identity.json"
    require(proof.stat().st_size <= 1 << 20, "oversized parent manifest")
    doc = json.loads(verified(proof, pins["parent"]))
    n = doc["rows"]
    path = folder / "bits.zst"
    require(
        doc["schema"] == FORMAT and doc["width"] == WIDTH and doc["tile"] == TILE
        and doc["source"] == pins["presence"] and 0 < n <= observed_sites.PHYSICAL
        and len(doc["blocks"]) == (n + TILE - 1) // TILE
        and path.stat().st_size == doc["size"],
        "incompatible parent projection",
    )
    size, raw, checks = zip(*doc["blocks"], strict=True)
    offset = np.r_[0, np.cumsum(size, dtype=np.int64)]
    raw = np.array(raw, np.uint32)
    digests = np.frombuffer(bytes.fromhex("".join(checks)), np.uint8).reshape(len(raw), 32)
    require(
        np.all(np.diff(offset) > 0) and offset[-1] == doc["size"]
        and np.all(raw > 0) and np.all(raw <= TILE * (8 * WIDTH + 1)), "incorrect presence blocks",
    )
    table = bank.Index(path, offset, raw, digests, pins["parent"], n)
    blob = verified(folder / "admitted.npz", doc["eligible"])
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        sid = z["gaps"].cumsum(dtype=np.int32) - 1
        natural = np.unpackbits(z["natural"], count=n).astype(bool)
        shared, first, unknown = z["shared"], z["first"], z["unknown"]
    require(
        sid.shape == natural.shape == (n,) and 0 <= sid[0] and sid[-1] < observed_sites.PHYSICAL
        and np.all(sid[1:] > sid[:-1]) and shared.shape == first.shape and np.all((first >= 0) & (first < shared))
        and np.all(shared < n) and np.all((unknown >= 0) & (unknown < n)),
        "invalid parent catalogue index",
    )
    skeleton = np.arange(1, n + 1, dtype=np.int32)
    skeleton[shared] = first + 1
    skeleton[unknown] = 0
    for item in (sid, natural, skeleton, offset, raw):
        item.flags.writeable = False
    return Assets(root / "graph", pins["graph"], inventory, pins["parent"], sid, natural, skeleton, table)
