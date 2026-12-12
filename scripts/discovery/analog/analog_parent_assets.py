"""Build a query-independent compact projection of allowed public parent representatives."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.inverse import local_parent as law
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import observed_bank as bank
from scripts.discovery import observed_bank_release as release
from scripts.discovery import observed_search
from scripts.discovery.observed_bank_codec import TILE, WIDTH, require

ROOT = audit.ROOT
ASSET = ROOT / "parent"
FLAGS = "c73c5272175a52d0c54cd4ef1e6ff79a2b324b8e2c691e314b09fc081cebe495"
SKELETON = "286f135579d97c9acee6f7735cc25bbc9d5138616d467bd4bdb77b7bef0b9c02"
FORMAT = "casmi.parent.public.v1"


def _column(name, pin):
    file = observed_search.CATALOGUE / f"{name}.npy"
    require(audit.sha(file) == pin, "changed catalogue " + name)
    return np.load(file, mmap_mode="r", allow_pickle=False)


def admissible(folder):
    grid = observed_search.catalogue()
    flags = _column("flags", FLAGS)
    mask = (flags & (isomers.COCONUT | isomers.LOTUS | isomers.LITERATURE) != 0) & (flags & isomers.RADICAL == 0)
    parents = law.inventory(grid, np.flatnonzero(mask), law.search.exclusions([]))
    sid = parents.sid
    natural = (flags[sid] & (isomers.COCONUT | isomers.LOTUS)) != 0
    del flags, mask
    skeleton = _column("skel", SKELETON)[sid]
    _, first, cls = np.unique(skeleton, return_index=True, return_inverse=True)
    original = first[cls.ravel()].astype(np.int32)
    require(np.array_equal(skeleton[original], skeleton), "changed parent skeleton class")
    # Most skeletal equivalences are singletons. Encode only the repeated indices.
    shared = np.flatnonzero(original != np.arange(len(sid))).astype(np.int32)
    np.savez_compressed(
        folder / "admitted.npz",
        gaps=np.diff(sid, prepend=np.int32(-1)),
        natural=np.packbits(natural),
        shared=shared,
        first=original[shared],
        unknown=np.flatnonzero(~skeleton.astype(bool)).astype(np.int32),
    )
    return sid, dict(
        natural=int(natural.sum()), shared=len(shared), missing=int((skeleton == 0).sum()), groups=len(parents.groups)
    )


def logical(sid):
    grid = observed_search.catalogue()
    group = np.searchsorted(grid.off, sid, side="right") - 1
    compact = np.r_[0, np.cumsum(grid.reps)]
    require(np.all(sid < grid.off[group] + grid.reps[group]), "nonrepresentative public source")
    address = (compact[group] + sid - grid.off[group]).astype(np.int32)
    require(np.all(address[1:] > address[:-1]), "reordered source")
    return address


@njit(cache=True, nogil=True)
def _select(code, rows, n):
    """Each effective zero byte is a row terminator under the signed gap codec."""
    ends = np.empty(n + 1, np.int32)
    ends[0] = 0
    p = 0
    for j in range(len(code)):
        if code[j] == 0:
            p += 1
            if p > n:
                raise ValueError("excess parent addresses")
            ends[p] = j + 1
    if p != n or ends[n] != len(code):
        raise ValueError("invalid source gap stream")
    ptr = np.empty(len(rows) + 1, np.int32)
    ptr[0] = 0
    for k, j in enumerate(rows):
        if j < 0 or j >= n:
            raise ValueError("physical row outside signed block")
        ptr[k + 1] = ptr[k] + ends[j + 1] - ends[j]
    values = np.empty(ptr[-1], np.uint8)
    for k, j in enumerate(rows):
        values[ptr[k] : ptr[k + 1]] = code[ends[j] : ends[j + 1]]
    return ptr, values


def inflate(index, i, blob, rows):
    require(
        len(blob) == index.off[i + 1] - index.off[i]
        and hashlib.sha256(blob).digest() == index.checksums[i].tobytes(),
        "nonidentical physical block",
    )
    size = min(TILE, index.rows - i * TILE)
    payload = pa.Codec("zstd").decompress(blob, int(index.raw[i]))
    return _select(np.frombuffer(payload, np.uint8), rows, size)


def gather(index, address, workers, *, profile=False):
    axis = np.searchsorted(address, np.arange(len(index.off)) * TILE)
    pending = deque()
    with index.file.open("rb", buffering=0) as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(19 if profile else 0, len(axis) - 1, 64 if profile else 1):
            left, right = axis[i : i + 2]
            if left == right:
                continue
            rows = address[left:right] - i * TILE
            f.seek(index.off[i])
            data = f.read(index.off[i + 1] - index.off[i])
            pending.append((pool.submit(inflate, index, i, data, rows), i, data if profile else None, rows))
            if len(pending) >= workers * 2:
                yield pending.popleft()
        yield from pending


def parts(index, address, workers, *, profile=False):
    """Re-tile only the compressed row records, without an inflated copy of the parent matrix."""
    rows = 0
    buffer = bytearray()
    for item, i, original, sel in gather(index, address, workers, profile=profile):
        ptr, data = item.result()
        if original is not None:
            expected = index.unpack(i, original)[sel]
            actual = bank.codec.decode(pa.compress(data, codec="zstd"), len(data), len(sel))
            require(np.array_equal(expected, actual), "moved bit or parent address")
        start = 0
        while start < len(sel):
            take = min(TILE - rows, len(sel) - start)
            buffer.extend(data[ptr[start] : ptr[start + take]])
            rows += take
            start += take
            if rows == TILE:
                yield buffer, rows
                buffer = bytearray()
                rows = 0
    if rows:
        yield buffer, rows


def compress(data, level):
    packed = pa.Codec("zstd", compression_level=level).compress(data)
    return packed, [len(packed), len(data), hashlib.sha256(packed).hexdigest()]


def profile(folder):
    start = perf_counter()
    sid, summary = admissible(folder)
    rows = logical(sid)
    table = bank.index(bank.ROOT, release.SHA)
    ready = perf_counter()
    counts = []
    total = 0
    levels = (3, 6, 9)
    wait = perf_counter()
    for data, n in parts(table, rows, grant(), profile=True):
        sizes = {}
        for level in levels:
            t = perf_counter()
            packed, _ = compress(data, level)
            sizes[level] = len(packed), perf_counter() - t
        counts.append(sizes)
        total += n
    measured = {
        str(k): dict(
            estimated=int(sum(v[k][0] for v in counts) * len(sid) / total),
            seconds=sum(v[k][1] for v in counts),
        ) for k in levels
    }
    file = folder / "admitted.npz"
    return dict(
        source=release.SHA, flags=FLAGS, skeleton=SKELETON, rows=len(sid), selection=summary,
        eligible=audit.sha(file), size=file.stat().st_size, profile=measured, sample=total,
        prepare_s=ready - start, read_s=perf_counter() - wait,
    )


def build(folder, pin, level):
    t = perf_counter()
    require(audit.sha(ROOT / "profile.json") == pin, "changed profile")
    ref = json.loads((ROOT / "profile.json").read_bytes())
    source = ROOT / "admitted.npz"
    require(
        audit.sha(source) == ref["eligible"] and level in map(int, ref["profile"])
        and ref["source"] == release.SHA and ref["flags"] == FLAGS and ref["skeleton"] == SKELETON,
        "changed public eligibility",
    )
    with np.load(source, allow_pickle=False) as z:
        sid = z["gaps"].cumsum(dtype=np.int32) - 1
    table = bank.index(bank.ROOT, release.SHA)
    rows = logical(sid)
    ready = perf_counter()
    blocks = []
    count = 0
    pending = deque()
    workers = grant()
    with (folder / "bits.zst").open("xb") as f, ThreadPoolExecutor(max_workers=1) as pool:
        def publish():
            packed, block = pending.popleft().result()
            require(f.write(packed) == len(packed), "short parent write")
            blocks.append(block)

        for part, n in parts(table, rows, max(1, workers - 1)):
            pending.append(pool.submit(compress, part, level))
            count += n
            if len(pending) > 2:
                publish()
        while pending:
            publish()
        require(count == len(sid) == ref["rows"] and len(blocks) == (count + TILE - 1) // TILE, "incomplete projection")
        size = f.tell()
    doc = dict(
        schema=FORMAT, source=release.SHA, flags=FLAGS, skeleton=SKELETON, eligible=ref["eligible"],
        tile=TILE, width=WIDTH, rows=count, size=size, blocks=blocks,
    )
    audit.stamp(folder / "identity.json", doc)
    require(not ASSET.exists(), "parent projection already installed")
    source.rename(folder / source.name)
    folder.rename(ASSET)
    return dict(
        parent=audit.sha(ASSET / "identity.json"), profile=pin, bytes=size + ref["size"],
        prepare_s=ready - t, encode_s=perf_counter() - ready, level=level,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--level", type=int)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        if args.profile:
            result = build(Path(tmp), args.profile, args.level)
            name = "projection"
        else:
            result = profile(Path(tmp))
            require(not (ROOT / "admitted.npz").exists(), "existing eligibility profile")
            (Path(tmp) / "admitted.npz").rename(ROOT / "admitted.npz")
            name = "profile"
    result.update(process=usage.process(), scope=scope.report(), code=audit.sha(__file__))
    print(result, flush=True)
    audit.stamp(ROOT / (name + ".json"), result)
