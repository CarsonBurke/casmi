"""One-use contiguous GPU inputs from existing observer-side projections."""

import hashlib
import os
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import local_spans
from scripts.discovery import analog_memory_visible as source
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require

PIN = "a9bc0e6600e4f3d58d48c457383ea70cd98118f8c1c881da129b80fa94afd662"
ROOT = source.ROOT
projection = source.projection
bank, stream = projection.bank, projection.stream
TILE = 8192
TEMP = ("scatter.npz", "packed.u8")


def binding():
    return dict(
        requests=PIN,
        producer=io.digest(__file__),
        inputs=source.binding(),
        spans=io.digest(local_spans.__file__),
        loader=io.digest(stream.__file__),
        tile=TILE,
        promotion=False,
    )


def plan(rows, unique):
    pos = np.searchsorted(rows["sid"], unique)
    require(np.array_equal(rows["sid"][pos], unique), "foreign donor row")
    address = np.zeros_like(rows["sid"])
    address[pos] = np.arange(len(pos))
    start = rows["off"][rows["parent"]]
    width = rows["off"][rows["parent"] + 1] - start
    return local_spans.index(address, start, width, rows["owner"], 400, len(unique), TILE)


def issue():
    start = perf_counter()
    doc, rows, unique = source.load(PIN)
    ptr, counts, owners, src, dest = plan(rows, unique)
    require(len(dest) == doc["cost"], "lost parent position")
    path = ROOT / TEMP[0]
    with path.open("xb") as f:
        np.savez(f, ptr=ptr, counts=counts, owners=owners, src=src, dest=dest)
    del rows, src, dest
    index = projection.addresses(source.observed_search.catalogue(), unique)
    authority = bank.index(bank.ROOT, doc["binding"]["public"]["authority"])
    bits = bank.Packed(authority, index, False)
    ready = perf_counter()
    h = hashlib.sha256()
    count = blocks = begin = 0
    buffer = np.empty((bank.TILE, bank.WIDTH), np.uint8)
    with (ROOT / TEMP[1]).open("xb", buffering=0) as f, authority.file.open("rb", buffering=0) as srcfile:
        for window in stream.blocks(bits, 0, len(bits), workers=grant()):
            block, a, b, _ = window
            require(a == count, "hole in packed parent positions")
            selected = buffer[: b - a]
            stream.transfer(bits, window, selected, a, b)
            h.update(selected)
            require(f.write(selected) == selected.nbytes, "short parent feature write")
            count = b
            blocks += 1
            if blocks % 384 == 0:
                end = int(authority.off[block + 1])
                os.posix_fadvise(srcfile.fileno(), begin, end - begin, os.POSIX_FADV_DONTNEED)
                begin = end
            if blocks % 2048 == 0:
                print("packed", blocks, count, perf_counter() - ready)
        require(count == doc["unique"] and f.tell() == count * bank.WIDTH, "missing packed rows")
    return dict(
        binding=binding(),
        rows=int(count),
        blocks=blocks,
        owners=doc["owners"],
        layout=io.digest(path),
        bits=h.hexdigest(),
        load_s=ready - start,
        pack_s=perf_counter() - ready,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "packed.json", doc)
