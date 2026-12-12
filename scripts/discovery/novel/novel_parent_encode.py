"""Reuse projected earlier drawings and price only physical proposals of this policy."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from casmi.structure import certify, pickled
from scripts.discovery import inverse_writer as io
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import novel_parent_graphs as graph
from scripts.discovery import rel_completion_raw_identity as archive
from scripts.discovery import unified_graphs
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "0732d490cbbafaeb1b3098648d5d38554f2108b51b5be1f9c8e64ab92e5de45e"
ROOT = graph.ROOT
TILE = 4096


def binding():
    return dict(
        drawings=PIN,
        previous=archive.PRODUCTS,
        producer=io.digest(__file__),
        transform=io.digest(pack.__file__),
        graph=io.digest(graph.drawings.__file__),
        skeleton=io.digest(export.__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


@njit(cache=True, nogil=True)
def _digests(raw, ptr):
    out = np.empty(len(ptr) - 1, np.uint64)
    for j in range(len(out)):
        out[j] = certify.digest(raw[ptr[j] : ptr[j + 1]])
    return out


@njit(cache=True, nogil=True)
def _matches(current, ptr, archive_raw, archive_ptr, reuse):
    for j, old in enumerate(reuse):
        if old < 0:
            continue
        if ptr[j + 1] - ptr[j] != archive_ptr[old + 1] - archive_ptr[old]:
            return False
        for k in range(ptr[j + 1] - ptr[j]):
            if current[ptr[j] + k] != archive_raw[archive_ptr[old] + k]:
                return False
    return True


def reusable(raw, ptr, digest):
    """Only exact drawing bits are reusable. Owner rows and scores stay inaccessible here."""
    doc = read_receipt(archive.issue.ROOT / "receipt.json", archive.PRODUCTS)
    with np.load(checked(archive.issue.ROOT / "menu.npz", doc["menu"]), allow_pickle=False) as f:
        lengths = f["length"]
    previous, offset = archive.drawings({"length": lengths}, doc)
    old = _digests(previous, offset)
    rank = np.argsort(old)
    ix = rank[np.minimum(np.searchsorted(old[rank], digest), len(rank) - 1)]
    ix[old[ix] != digest] = -1
    require(_matches(raw, ptr, previous, offset, ix), "prior drawing collision")
    packed = np.memmap(
        checked(archive.issue.ROOT / "bits.u8", doc["bits"]),
        mode="r",
        dtype="u1",
        shape=(len(old), pack.bits.WIDTH),
    )
    return ix, packed


@njit(cache=True, nogil=True)
def project(raw, ptr, missing, target):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros(pickled.FP_DIM, np.int64)
    for i in missing:
        state = graph.drawings.graph(raw[ptr[i] : ptr[i + 1]])
        pack.projection(*state, target[i], counts, touched)


def offers(doc, rows, selection):
    q = selection["owner"][rows["request"]]
    key = q.astype(np.int64) * doc["physical"] + rows["graph"]
    unique, inverse = np.unique(key, return_inverse=True)
    owner, slots = np.divmod(unique, doc["physical"])
    ptr = np.r_[0, np.bincount(owner, minlength=doc["n"]).cumsum()]
    return ptr, slots.astype(np.int32), inverse.ravel().astype(np.int32)


def run():
    start = perf_counter()
    doc, rows, raw, ptr = graph.load(PIN)
    choice = graph.selection.load(graph.PIN)[1]
    owner, slots, inverse = offers(doc, rows, choice)
    reuse, old = reusable(raw, ptr, rows["digest"])
    ready = perf_counter()
    print("reused", int((reuse >= 0).sum()), ready - start, flush=True)
    physical = doc["physical"]

    def tile(a):
        b = min(a + TILE, physical)
        previous = reuse[a:b]
        out = np.zeros((b - a, pack.bits.WIDTH), np.uint8)
        selected = previous >= 0
        out[selected] = old[previous[selected]]
        project(raw, ptr[a : b + 1], np.flatnonzero(~selected), out)
        sk = export.skeletons(raw, ptr[a : b + 1])
        return a, b, out, sk

    skel = np.empty(physical, np.uint64)
    checksum = hashlib.sha256()
    cursor = 0
    workers = grant()
    tasks = ((j,) for j in range(0, physical, TILE))
    with ThreadPoolExecutor(max_workers=workers) as pool, (ROOT / "product.u8").open("xb", buffering=0) as f:
        for a, b, packed, skeleton in unified_graphs.bounded(pool, tasks, tile, 2 * workers):
            require(cursor == a and f.write(packed) == packed.nbytes, "sparse or damaged physical stream")
            skel[a:b] = skeleton
            checksum.update(packed)
            cursor = b
            if b % (32 * TILE) == 0:
                os.posix_fadvise(f.fileno(), 0, f.tell(), os.POSIX_FADV_DONTNEED)
                print("written", b, perf_counter() - ready, flush=True)
    require(cursor == physical and skel.all(), "incomplete physical identities")
    path = ROOT / "product.npz"
    with path.open("xb") as f:
        np.savez(f, skeleton=skel, ptr=owner, slots=slots, incidence=inverse)
    return dict(
        binding=binding(),
        physical=physical,
        n=doc["n"],
        offers=len(slots),
        reuse=int((reuse >= 0).sum()),
        roster=io.digest(path),
        bits=checksum.hexdigest(),
        load_s=ready - start,
        encode_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "product.json", pin)
    require(doc["binding"] == binding(), "different product projection")
    with np.load(checked(ROOT / "product.npz", doc["roster"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        len(rows["slots"]) == doc["offers"] == rows["ptr"][-1]
        and len(rows["skeleton"]) == doc["physical"]
        and rows["ptr"][0] == 0
        and np.all(rows["ptr"][1:] >= rows["ptr"][:-1]),
        "changed product placement",
    )
    return doc, rows


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print(result)
    io.stamp(ROOT / "product.json", result)
