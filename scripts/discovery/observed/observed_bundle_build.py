"""Build a query-independent serving asset using the existing signed physical arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import disk, usage
from casmi.compile_cache import grant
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
    same = np.zeros(len(skels), np.uint32)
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
                    same[j] = seen
                    break
                pos = (pos + 1) & (capacity - 1)
    rows = np.flatnonzero(same).astype(np.uint32)
    return rows, same[rows] - np.uint32(1)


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
    rows, first = ambiguous(skel, off, reps, 1 << 27)
    shared = np.union1d(rows, first)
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


DRAW = {
    "smiles_heap": "ef5e11685fc7608713e14aa2cb0ecb16c713567b9ace48d7fbbfc386ebbb3c09",
    "smiles_off": "bad4f91c570defb34f7ad273506552e5fc42631497521f51c36d493035b72bd1",
}
KEYS = {
    "key_rows": "cd28c334c66aaee5fda2f214fc7b3b32fee6853fecd2b747e1bf54a097952685",
    "key": "d204ca11b00ae1a9c3cc28bc83a15c5fffaa2189909c7d75df723ce31465fbab",
}


def certificates(path):
    for name, sha in KEYS.items():
        src = source.ISO / (name + ".npy")
        dst = path / src.name
        disk.clone(src, dst, keep_times=True)
        require(digest(dst) == sha, "changed key source")
    skels, off, reps = map(source._read, ("skel", "group_off", "group_rep"))
    require(len(skels) == PHYSICAL == off[-1] and reps.sum() == 90446124, "changed physical index")
    rows, first = ambiguous(skels, off, reps, 1 << 27)
    require(
        np.all(first < rows)
        and len(np.union1d(rows, first)) == 15_176_171
        and np.array_equal(skels[rows], skels[first]),
        "changed skeleton partition",
    )
    np.savez(path / "shared.npz", rows=rows, first=first)
    return dict(skel=source.PINS["skel"], shared=digest(path / "shared.npz"), keys=KEYS, repeats=len(rows))


def release(x, first, last):
    # Drop only completed page-aligned intervals. Other threads may still be reading the next tile.
    page = mmap.PAGESIZE
    base = int(x.offset + first * x.strides[0]) // page * page
    end = int(x.offset + last * x.strides[0]) // page * page
    if end > base:
        x._mmap.madvise(mmap.MADV_DONTNEED, base, end - base)


def publish(path):
    require(source.sha(source.ISO / "meta.json") == source.META, "changed generation")
    certs = certificates(path)
    print("partition", certs, flush=True)
    for name, sha in DRAW.items():
        require(digest(source.ISO / (name + ".npy")) == sha, "changed drawing source")
    offs, heap = map(source._read, ("smiles_off", "smiles_heap"))
    lookup = prior.index()
    require(offs[0] == 0 and offs[-1] == len(heap) and len(offs) == PHYSICAL + 1, "drawing index")
    proof = dict(
        schema=bundle.FORMAT,
        tile=TILE,
        physical=PHYSICAL,
        sources=DRAW,
        public_source=prior.provenance(False),
        certs=certs,
        meta=source.META,
        driver=digest(Path(__file__)),
    )

    def block(a, b):
        text = drawing(offs, heap, a, b)
        public = lookup.packed(np.arange(a, b)).tobytes()
        return [(compress(raw), len(raw)) for raw in (text, public)]

    kinds = ("smiles", "public")
    parts = [[], []]
    totals = [hashlib.sha256(), hashlib.sha256()]
    jobs = deque()
    with (
        ThreadPoolExecutor(grant()) as pool,
        (path / "smiles.zst").open("xb") as drawings,
        (path / "public.zst").open("xb") as priors,
    ):

        def flush():
            a, b, future = jobs.popleft()
            for i, (handle, (blob, size)) in enumerate(zip((drawings, priors), future.result(), strict=True)):
                handle.write(blob)
                parts[i].append((len(blob), size, hashlib.sha256(blob).hexdigest()))
                totals[i].update(blob)
            release(heap, offs[a], offs[b])
            for x in (offs, lookup.keys, lookup.flags, lookup.counts):
                release(x, a, b)

        for a in range(0, PHYSICAL, TILE):
            b = min(a + TILE, PHYSICAL)
            jobs.append((a, b, pool.submit(block, a, b)))
            if len(jobs) >= 2 * grant():
                flush()
        while jobs:
            flush()
    for i, kind in enumerate(kinds):
        payload = path / (kind + ".zst")
        require(digest(payload) == totals[i].hexdigest(), "file corruption")
        proof[kind] = dict(bytes=payload.stat().st_size, sha256=totals[i].hexdigest(), blocks=parts[i])
        print(kind, payload.stat().st_size, totals[i].hexdigest(), flush=True)
    out = path / "identity.json"
    out.write_text(json.dumps(proof, sort_keys=True, separators=(",", ":")))
    return digest(out)


def build():
    ROOT.mkdir(exist_ok=True)
    target = ROOT / "identity"
    require(not target.exists() and not target.is_symlink(), "release already present")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "identity"
        stage.mkdir()
        pin = publish(stage)
        stage.rename(target)
        print("identity", pin, sum(p.stat().st_size for p in target.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--profile", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        profile() if args.profile else build()
    print(usage.process(), scope.report())
