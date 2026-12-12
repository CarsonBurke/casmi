"""Bind v32 literal drawings to Morgan bits before the evidence pass.

with LiveFingerprints(scratch_dir) as fps:
    search = V32Search.from_serving(fps, key_of=store.key_of, **assets)

Only generated or injected drawings lacking a retrieved row need a private
store. No read or write of the training cache or another deployment's files.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from casmi.cache import FingerprintCache
from casmi.chem import _morgan_bits_chunk, pack_morgan
from casmi.inverse.catalogue import unpack_morgan
from casmi.v32.retrieval import pack_fp2048
from scripts.discovery.live_inverse import _string


def _checked_bits(bits, n):
    a = np.asarray(bits)
    if a.dtype != np.uint64 or a.shape != (n, 32) or not a.any(axis=1).all():
        raise ValueError("Missing or malformed packed drawing fingerprints")
    return a


def _set(result, names, bits):
    for s, row in zip(names, _checked_bits(bits, len(names)), strict=True):
        packed = row.tobytes()
        if result.setdefault(s, packed) != packed:
            raise ValueError("Conflicting fingerprints for the same literal drawing")


def _indexed(db, pairs):
    """Read the exact selected rows. The heap uses physical coordinates."""
    if db.fp_u64 is None or db.fp_u64.shape != (len(db.ik14), 32):
        raise ValueError("Missing or misaligned isomer fingerprints")
    names, rows = zip(*pairs, strict=True)
    ids = np.asarray(rows, dtype=np.int64)
    # Deletions compact the fingerprint table and leave the heap untouched.
    source = db._deletion.source(ids) if db._deletion is not None else ids
    off, heap = db.smiles_off, memoryview(db.smiles_heap)
    if off.ndim != 1 or off.dtype.kind not in "iu" or np.any(source + 1 >= len(off)):
        raise ValueError("Invalid isomer offsets")
    starts, stops = off[source].tolist(), off[source + 1].tolist()
    for s, a, b in zip(names, starts, stops, strict=True):
        if not 0 <= a < b <= len(heap) or heap[a:b] != s.encode("ascii"):
            raise ValueError("Different literal drawing at the supplied isomer row")
    return names, db.fp_u64[ids]


class LiveFingerprints:
    """One sequential deployment, one retriever and a private native Morgan cache."""

    _COMMIT = 8192

    def __init__(self, scratch_dir: Path):
        self._parent = Path(scratch_dir)
        self._lock = Lock()
        self._resources = None

    def __enter__(self):
        with self._lock, ExitStack() as stack:
            if self._resources is not None:
                raise RuntimeError("Live fingerprint store already open")
            root = Path(stack.enter_context(TemporaryDirectory(dir=self._parent, prefix="live-fp-")))
            self._cache = FingerprintCache(root, _morgan_bits_chunk, val_dtype=None)
            self._writer = stack.enter_context(self._cache.appending(commit_rows=self._COMMIT, workers=1))
            self._rows, self._pending, self._catalogue = {}, {}, {}
            self._db = self._committed = None
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        with self._lock:
            stack, self._resources = self._resources, None
            self._rows = self._pending = self._catalogue = self._db = self._committed = None
            self._writer = self._cache = None
            return stack.__exit__(*exc)

    def _append(self, missing, result):
        # pack_fp2048 shares the generator's process-local drawing_morgan
        # memo. Keep results across eviction via the native sparse store.
        bits, _ = pack_fp2048(missing)
        _set(result, missing, bits)
        indices, lengths = unpack_morgan(bits)
        self._writer.write(missing, {"idx": indices}, {"off": lengths})
        self._rows.update(zip(missing, range(len(self._rows), len(self._rows) + len(missing)), strict=True))
        if self._writer.n == len(self._rows):
            self._committed = self._cache.arrays()
            if len(self._committed[2]) != len(self._rows) + 1:
                raise ValueError("Changed fingerprint store row count")
            self._pending.clear()
        else:
            self._pending.update((s, result[s]) for s in missing)

    def for_candidates(self, candidates, *, retriever):
        """Return packed bytes for a complete native v32 candidate packet."""
        with self._lock:
            if self._resources is None:
                raise RuntimeError("Use LiveFingerprints inside its context")
            if self._db is None:
                self._db = retriever
            if retriever is not self._db:
                raise ValueError("Changed isomer retriever")
            pairs, unique = {}, {}
            for c in candidates:
                s = _string(c["smiles"])
                unique[s] = None
                if "_isomer_row" in c:
                    row = c["_isomer_row"]
                    if (
                        isinstance(row, bool)
                        or not isinstance(row, (int, np.integer))
                        or not 0 <= row < len(retriever.ik14)
                    ):
                        raise ValueError("Invalid isomer row ordinal")
                    pairs[s, int(row)] = None

            # An injected spelling can also have appeared in a previous
            # retrieval. Resolve all indexed rows before considering misses.
            result, persisted = {}, []
            for s in unique:
                if s in self._catalogue:
                    pairs[s, self._catalogue[s]] = None
                if s in self._pending:
                    result[s] = self._pending[s]
                elif s in self._rows:
                    persisted.append(s)
            if pairs:
                _set(result, *_indexed(retriever, pairs))
            if persisted:
                idx, _, off = self._committed
                ids = np.array([self._rows[s] for s in persisted], dtype=np.int64)
                _set(result, persisted, pack_morgan(idx, off, ids))
            if missing := [s for s in unique if s not in result]:
                self._append(missing, result)
            self._catalogue.update(pairs.keys())
            return result
