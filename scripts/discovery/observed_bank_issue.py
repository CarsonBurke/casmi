"""Build the full portable physical matrix once, independent of all queries and labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import catalogue_replay, rel_bank
from scripts.discovery import observed_bank_codec as codec
from scripts.discovery import refit_catalogue_build as physical
from scripts.discovery.observed_bank_codec import TILE, WIDTH, require
from scripts.discovery.refit_catalogue_build import sha

ROOT = Path("data/tmp/discovery_observed_bank_20261212")
ROWS = 90_446_124
CAP = 24_900_000_000
STRIDE = 8 * TILE


def sources():
    # Input releases already bind each producer and catalogue generation.
    require(
        sha(Path(physical.__file__)) == "c4258eb170d25ac2b26818de387e8c98a8cce500dd5c5e88576f5779ff0d61bd"
        and sha(Path(rel_bank.__file__))
        == "a89fb7412a4f0ee729c2454b9dd10a40cc9205b97f7af252c4fee26ee3f52f32",
        "different projection source",
    )
    return dict(
        producer=sha(Path(__file__)),
        codec=sha(Path(codec.__file__)),
        shared=catalogue_replay.RECEIPT_SHA,
        additional=rel_bank.RECEIPT_SHA,
        manifest=physical.MANIFEST,
        isomers=physical.META,
        offsets=physical.PINS["group_off"],
        sizes=physical.PINS["group_rep"],
    )


class Projection:
    """Map whole physical representative prefixes to one of the two prior files or the CSR."""

    def __init__(self, stack, *, profile):
        self.starts = physical._read("group_off")[:-1]
        sizes = physical._read("group_rep")
        self.off = np.r_[np.int64(0), sizes.cumsum()]
        self.source = np.full(len(sizes), 2, dtype=np.uint8)
        self.address = np.zeros(len(sizes), np.int64)
        require(self.off[-1] == ROWS and np.all(np.diff(self.starts) >= sizes[:-1]), "physical prefixes")
        # Read only the physical range columns, without loading either prior's query roster.
        prior = rel_bank.issue._shared()
        proof = json.loads(rel_bank.original._small(rel_bank.ROOT, "receipt.json", rel_bank.RECEIPT_SHA))
        path = rel_bank.ROOT / "layout.npz"
        require(sha(path) == proof["assignments"], "changed prior layout")
        with np.load(path, allow_pickle=False) as f:
            keep = f["base"] < 0
            more = dict(
                rep_start=f["rep_start"][keep], off=np.r_[np.int64(0), np.diff(f["off"])[keep].cumsum()]
            )
        reuse = rel_bank.original._bits(catalogue_replay.ROOT, catalogue_replay._proof()[1], verify=False)
        extra = rel_bank._extra(rel_bank.ROOT / "bits.u8", proof["bits"])
        self.readers = []
        for index, (layout, table) in enumerate(((prior, reuse), (more, extra))):
            g = np.searchsorted(self.starts, layout["rep_start"])
            require(
                np.all(self.source[g] == 2)
                and np.all(np.diff(g) > 0)
                and np.array_equal(self.starts[g], layout["rep_start"])
                and np.array_equal(sizes[g], np.diff(layout["off"]))
                and layout["off"][-1] == len(table),
                "nonidentical or repeated prefix",
            )
            self.source[g] = index
            self.address[g] = layout["off"][:-1]
            self.readers.append(stack.enter_context(rel_bank.stream.PackedReader(table)))
        self.projector = physical.Projection(profile=profile)
        self.counts = np.zeros(3, dtype=np.int64)

    def block(self, a, b, *, verify=False):
        require(0 <= a < b <= ROWS and b - a <= STRIDE, "invalid block")
        slot = np.arange(a, b, dtype=np.int64)
        group = np.searchsorted(self.off, slot, side="right") - 1
        relative = slot - self.off[group]
        which = self.source[group]
        x = np.empty((len(which), WIDTH), dtype=np.uint8)
        for i, reader in enumerate(self.readers):
            ix = np.flatnonzero(which == i)
            if len(ix):
                loc = relative[ix] + self.address[group[ix]]
                require(np.all(np.diff(loc) == 1), "fragmented old prefix")
                buf = np.empty((len(ix), WIDTH), dtype=np.uint8)
                reader.read(int(loc[0]), buf)
                x[ix] = buf
                del buf
        fresh = which == 2
        if fresh.any():
            rows = relative[fresh] + self.starts[group[fresh]]
            x[fresh] = self.projector.project(rows, verify=verify)
            p = self.projector
            for m in (p.fp, p.db, p.ids, p.inverse):
                m._mmap.madvise(mmap.MADV_DONTNEED)
        self.counts += np.bincount(which, minlength=3)
        return x


def encode(x):
    wire, unpacked = codec.encode(x)
    require(np.array_equal(codec.decode(wire, unpacked, len(x)), x), "changed bit projection")
    return wire, unpacked, hashlib.sha256(wire).digest()


def ordered(project, spans, *, profile=False):
    workers = max(1, grant() - 1)
    # Detached slices remain valid while their strided parent is in flight. A
    # bounded queue keeps the reader one source block ahead of the encoders.
    queue = deque()
    with ThreadPoolExecutor(workers) as pool:
        for a, b in spans:
            block = project.block(a, b, verify=profile)
            for j in range(0, len(block), TILE):
                queue.append(pool.submit(encode, block[j : j + TILE]))
                if len(queue) > 2 * workers:
                    yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def profile():
    started = perf_counter()
    code = sources()
    encode(np.zeros((8, WIDTH), np.uint8))
    with ExitStack() as stack:
        p = Projection(stack, profile=True)
        starts = (ROWS // 8, ROWS // 2, 9 * ROWS // 10)
        ready = perf_counter()
        used, total = 0, 0
        for blob, size, _ in ordered(p, [(a, a + STRIDE) for a in starts], profile=True):
            used += len(blob)
            total += size
        print(
            dict(
                setup=ready - started,
                projection=perf_counter() - ready,
                raw=total,
                bytes=used,
                per_row=used / int(p.counts.sum()),
                counts=p.counts.tolist(),
                threads=grant(),
                code=code,
            )
        )


def publish():
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing release")
    started = perf_counter()
    code = sources()
    encode(np.zeros((8, WIDTH), dtype=np.uint8))
    with TemporaryDirectory(dir=ROOT.parent, prefix=".observed-bank-") as tmp:
        root = Path(tmp)
        offsets = [0]
        sizes, digests = [], []
        checksum = hashlib.sha256()
        print("Authenticating sources", flush=True)
        path = root / "blocks.zst"
        with ExitStack() as stack, path.open("xb", buffering=0) as dest:
            p = Projection(stack, profile=False)
            spans = ((a, min(ROWS, a + STRIDE)) for a in range(0, ROWS, STRIDE))
            for blob, unpacked, digest in ordered(p, spans):
                require(offsets[-1] + len(blob) <= CAP, "consult lead before exceeding storage budget")
                require(dest.write(blob) == len(blob), "short block write")
                checksum.update(blob)
                offsets.append(offsets[-1] + len(blob))
                digests.append(digest)
                sizes.append(unpacked)
                if len(sizes) % 512 == 0:
                    print(
                        "rows",
                        len(sizes) * TILE,
                        "bytes",
                        offsets[-1],
                        "elapsed",
                        perf_counter() - started,
                        flush=True,
                    )
            os.fsync(dest.fileno())
            counts = p.counts.tolist()
            columns = p.projector.checked
            checked = sum(p.projector.manifest["files"][k]["bytes"] for k in columns)
        path.chmod(0o400)
        require(
            code == sources()
            and counts == [20_785_817, 12_878_597, ROWS - 20_785_817 - 12_878_597]
            and len(sizes) == (ROWS + TILE - 1) // TILE
            and offsets[-1] == path.stat().st_size
            and sha(path) == checksum.hexdigest(),
            "physical release mismatch",
        )
        np.savez(
            root / "index.npz",
            off=np.array(offsets, "<i8"),
            raw=np.array(sizes, "<u4"),
            sha=np.frombuffer(b"".join(digests), np.uint8).reshape(-1, 32),
        )
        proof = dict(
            schema=codec.FORMAT,
            channels=list(rel_bank.original.refit_structure.CHANNELS),
            rows=ROWS,
            width=WIDTH,
            tile=TILE,
            bytes=offsets[-1],
            sha256=checksum.hexdigest(),
            index=sha(root / "index.npz"),
            sources=code,
            source_counts=counts,
            checked_csr_bytes=checked,
        )
        pin = physical._record(root / "receipt.json", proof)
        root.rename(ROOT)
        print("receipt", pin, proof, "seconds", perf_counter() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profile", "publish"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        {"profile": profile, "publish": publish}[args.action]()
    print(usage.process(), scope.report())
