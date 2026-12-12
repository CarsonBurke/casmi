"""Recover proposed structures by lossless graph comparison after a short catalogue lookup."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit

from casmi.inverse import local_contacts
from casmi.inverse.observed_search import exclusions
from scripts.discovery import observed_sites
from scripts.discovery.observed_bundle import PHYSICAL, require, verified

FORMAT = "casmi.generated.contact.v1"


@njit(cache=True, nogil=True)
def _hits(inventory, keys, offset, order):
    # Keep every short-key collision. A single row can nominate several hypotheses.
    cap = max(256, len(keys) // 16)
    sid = np.empty(cap, np.int32)
    index = np.empty(cap, np.int32)
    size = 0
    mask = np.uint32(len(offset) - 2)
    for i, v in enumerate(inventory):
        bucket = v & mask
        for p in range(offset[bucket], offset[bucket + 1]):
            if keys[order[p]] != v:
                continue
            if size == cap:
                cap *= 2
                a = np.empty(cap, np.int32)
                b = np.empty(cap, np.int32)
                a[:size] = sid
                b[:size] = index
                sid = a
                index = b
            sid[size] = i
            index[size] = order[p]
            size += 1
    return sid[:size], index[:size]


def possible(tags, keys):
    require(
        tags.ndim == keys.ndim == 1
        and tags.dtype == np.uint32
        and keys.dtype == np.uint64
        and len(tags) < 2**31
        and len(keys) < 2**31
        and keys.all(),
        "expected nonempty full identity digests",
    )
    if not len(keys):
        return np.empty(0, np.int32), np.empty(0, np.int32)
    low = keys.astype(np.uint32)
    bins = 1 << min(22, max(12, (len(keys) * 2).bit_length()))
    bucket = (low & np.uint32(bins - 1)).astype(np.int32)
    offset = np.r_[np.int32(0), np.cumsum(np.bincount(bucket, minlength=bins), dtype=np.int32)]
    return _hits(tags, low, offset, np.argsort(bucket, kind="stable").astype(np.int32))


@njit(cache=True, nogil=True)
def _verify(raw, ptr, which, first, slots, ao, atoms, bo, bonds, features, out):
    for i in range(len(ao) - 1):
        region = slice(bo[i], bo[i + 1])
        code = local_contacts.graph_code(atoms[ao[i] : ao[i + 1]], bonds[region], features[region])
        if not len(code):
            continue
        for r in range(first[which + i], first[which + i + 1]):
            slot = slots[r]
            if len(code) == ptr[slot + 1] - ptr[slot] and np.all(code == raw[ptr[slot] : ptr[slot + 1]]):
                out[slot] = True


def join(chunks):
    offsets = {"atom_off": [np.zeros(1, np.int64)], "bond_off": [np.zeros(1, np.int64)]}
    parts = {
        "atom": [np.empty((0, 9), np.int8)],
        "bond": [np.empty((0, 2), np.uint8)],
        "bond_feat": [np.empty((0, 3), np.int8)],
        "status": [np.empty(0, np.uint8)],
    }
    for _, data in chunks:
        for k, v in offsets.items():
            v.append(data[k][1:] + v[-1][-1])
        for k, v in parts.items():
            v.append(data[k])
    return {k: np.concatenate(v) for k, v in {**parts, **offsets}.items()}


class Table:
    """One table for the two writers. Only listed() is a positive identity test."""

    def __init__(self, tags, grid, banned, graph, graph_pin):
        require(
            tags.ndim == 1
            and tags.dtype == np.uint32
            and grid.off[0] == 0
            and grid.off[-1] == len(tags)
            and len(grid.off) == len(grid.reps) + 1
            and np.all((grid.reps >= 0) & (grid.reps <= np.diff(grid.off)))
            and banned.ndim == 1
            and banned.dtype.kind in "iu"
            and np.all((banned >= 0) & (banned < len(tags)))
            and np.all(banned[1:] > banned[:-1]),
            "misaligned drawn inventory",
        )
        self.tags = tags
        self.grid = grid
        self.banned = banned
        self.path = graph
        self.pin = graph_pin

    @classmethod
    def read(cls, root, seal, grid, banned, graph, graph_pin):
        root = Path(root)
        doc = json.loads(verified(root / "inventory.json", seal))
        require(
            doc["schema"] == FORMAT
            and doc["rows"] == PHYSICAL
            and doc["graph"] == graph_pin
            and np.array_equal(exclusions([]), banned),
            "different production identity authority",
        )
        path = root / "drawn.u32"
        require(path.stat().st_size == 4 * PHYSICAL, "truncated identity table")
        with path.open("rb") as f:
            tags = np.fromfile(f, dtype="<u4", count=PHYSICAL)
        require(
            len(tags) == PHYSICAL and hashlib.sha256(tags).hexdigest() == doc["tags"],
            "altered identity table",
        )
        tags.flags.writeable = False
        return cls(tags, grid, banned, graph, graph_pin)

    def contacts(self, token, digest):
        """A filter only. Short tags can repeat across both generated and catalogue rows."""
        require(token == "identity", "only drawn identity can be screened")
        sid, key = possible(self.tags, digest)
        group = np.searchsorted(self.grid.off, sid, side="right") - 1
        keep = (sid < self.grid.off[group] + self.grid.reps[group]) & ~np.isin(sid, self.banned)
        return sid[keep], key[keep]

    def ordered(self, sid):
        return observed_sites.ordered(self.path, sid, self.pin)

    def graph(self, sid):
        """Native CSR in sorted, unique SID order. No alias resolution is implicit here."""
        return join(self.ordered(sid))

    def listed(self, digest, raw, ptr):
        """A verified physical representative must realize the complete proposal certificate."""
        require(
            raw.ndim == 1
            and raw.dtype == np.int32
            and ptr.shape == (len(digest) + 1,)
            and ptr.dtype.kind == "i"
            and ptr[0] == 0
            and ptr[-1] == len(raw)
            and np.all(ptr[1:] > ptr[:-1]),
            "invalid proposal certificates",
        )
        out = np.zeros(len(digest), bool)
        sid, key = self.contacts("identity", digest)
        if len(sid):
            ids, starts = np.unique(sid, return_index=True)
            first = np.r_[starts, len(sid)]
            for sl, cols in self.ordered(ids):
                _verify(
                    raw,
                    ptr,
                    sl.start,
                    first,
                    key,
                    cols["atom_off"],
                    cols["atom"],
                    cols["bond_off"],
                    cols["bond"],
                    cols["bond_feat"],
                    out,
                )
        return out
