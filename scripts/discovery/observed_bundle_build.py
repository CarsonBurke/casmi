"""Build a query-independent serving asset using the existing signed physical arrays."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage
from scripts.discovery import observed_bundle as bundle
from scripts.discovery import refit_catalogue_build as source
from scripts.discovery import transfer_prior_lookup as prior
from scripts.discovery.observed_bundle import PHYSICAL, TILE, require

ROOT = Path("data/tmp/discovery_observed_bundle_20261212")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(8 << 20):
            sha.update(block)
            os.posix_fadvise(stream.fileno(), stream.tell() - len(block), len(block), os.POSIX_FADV_DONTNEED)
    return sha.hexdigest()


@njit(cache=True)
def ambiguous(skels, off, reps, capacity):
    """Open addressing on the precomputed 64-bit certificate. Only representative rows matter."""
    slot = np.zeros(capacity, np.uint32)
    same = np.zeros(len(skels), np.bool_)
    for i in range(len(reps)):
        for j in range(off[i], off[i] + reps[i]):
            s = skels[j]
            pos = int(np.int64(s) & (capacity - 1))
            while True:
                seen = slot[pos]
                if not seen:
                    slot[pos] = j + 1
                    break
                if skels[seen - 1] == s:
                    same[j] = True
                    same[seen - 1] = True
                    break
                pos = (pos + 1) & (capacity - 1)
    return np.flatnonzero(same)


def drawing(offs, heap, a, b):
    sizes = np.diff(offs[a : b + 1])
    require(np.all((sizes > 0) & (sizes <= 65535)), "invalid physical drawing length")
    text = heap[offs[a] : offs[b]].tobytes()
    require(text.isascii() and not any(c in text for c in (b";", b"\r", b"\n", b"\0")), "unsafe drawing")
    return sizes.astype("<u2").tobytes() + text


def compress(raw):
    packed = pa.Codec("zstd", compression_level=3).compress(raw, asbytes=True)
    require(pa.decompress(packed, len(raw), codec="zstd", asbytes=True) == raw, "roundtrip mismatch")
    return packed


def profile():
    require(source.sha(source.ISO / "meta.json") == source.META, "wrong drawing generation")
    for key in ("smiles_heap", "smiles_off"):
        print(key, digest(source.ISO / (key + ".npy")), flush=True)
    skel, off, reps, known = map(source._read, ("skel", "group_off", "group_rep", "key_rows"))
    require(len(skel) == off[-1] == PHYSICAL and reps.sum() == 90446124, "physical axes")
    t = perf_counter()
    shared = ambiguous(skel, off, reps, 1 << 27)
    at = np.minimum(np.searchsorted(known, shared), len(known) - 1)
    print("collisions", len(shared), "known", int((known[at] == shared).sum()), "seconds", perf_counter() - t)
    offset, text = map(source._read, ("smiles_off", "smiles_heap"))
    lookup = prior.index()
    for k in (1, 3, 5):
        a = (PHYSICAL // TILE * k // 6) * TILE
        rows = np.arange(a, a + TILE)
        t = perf_counter()
        drawings = drawing(offset, text, a, a + TILE)
        public = lookup.packed(rows).tobytes()
        t1 = perf_counter()
        d, p = compress(drawings), compress(public)
        t2 = perf_counter()
        check = rows[::73]
        require(
            bundle.unpack("smiles", drawings, TILE, check - a)
            == [text[offset[r] : offset[r + 1]].tobytes().decode() for r in check]
            and np.array_equal(bundle.unpack("public", public, TILE, check - a), lookup.packed(check)),
            "projection differences",
        )
        print(a, len(drawings), len(d), len(p), t1 - t, t2 - t1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        profile()
    print(usage.process(), scope.report())
