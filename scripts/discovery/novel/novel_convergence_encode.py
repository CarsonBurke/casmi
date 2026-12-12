"""Resolve catalogue visibility, then project active fresh products on their exact graph stream."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_verify as verify
from scripts.discovery import novel_density as density
from scripts.discovery import rel_completion_raw_rank as historical
from scripts.discovery import unified_graphs
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "0b84eab8c9670a37c82a06ce1949d44c3a1ed836f3a01462ba698a21b9384ab4"
ROOT = verify.ROOT
encoder = verify.scan.previous
narrow = verify.narrow
support = verify.support
TILE = 8192


def binding():
    return dict(
        physical=PIN,
        previous=density.PIN,
        prior_price=historical.COSTS,
        model=narrow.PIN,
        operator=io.digest(__file__),
        mask=io.digest(narrow.__file__),
        encoder=encoder.binding(),
        oracle_inventory=False,
        allow_promotion=False,
    )


def archived(doc, links, raw, position):
    """Reuse earlier projected Structure prices only for verified matches of query and graph."""
    menu, values, record, owner = historical.prices.load(historical.COSTS)
    for role, meta in doc["roles"].items():
        reference = record["roles"][role]
        require(
            (meta["roster"], meta["raw"], meta["n"])
            == (reference["owners"], reference["raw"], reference["n"]),
            "wrong measured query",
        )
    source, ptr = encoder.archive.drawings(menu, record)
    keys = encoder._digests(source, ptr)
    order = np.argsort(keys)
    selected = links["digest"][links["slots"][position]]
    at = order[np.minimum(np.searchsorted(keys[order], selected), len(order) - 1)]
    match = np.flatnonzero(keys[at] == selected)
    q = np.searchsorted(links["ptr"][1:], position[match], side="right")
    pairs = np.repeat(np.arange(len(owner) - 1), np.diff(owner)) * len(keys) + menu["slots"]
    target = q * len(keys) + at[match]
    sort = np.argsort(pairs)
    found = sort[np.minimum(np.searchsorted(pairs[sort], target), len(sort) - 1)]
    take = pairs[found] == target
    reuse = position[match[take]]
    codes, width = verify.drawings.trim(raw, links["offset"], links["slots"][reuse])
    require(
        encoder._matches(codes, np.r_[0, width.cumsum()], source, ptr, at[match[take]]),
        "old projection identity collision",
    )
    return reuse, values[found[take]]


def issue():
    start = perf_counter()
    doc, links, raw = verify.load(PIN)
    _, joins = support.load(verify.PIN)
    _, prior, _ = narrow.model.load(narrow.PIN)
    _, old = narrow.load(density.PIN)
    index = joins["previous"]
    inherited = index >= 0
    require(
        np.array_equal(prior["slots"][index[inherited]], links["slots"][inherited]),
        "control transfer changed",
    )
    ready = perf_counter()
    duplicate, counts = narrow.masked(doc, links, links, raw, links["offset"])
    require(np.array_equal(duplicate[inherited], old["duplicate"][index[inherited]]), "changed visibility")
    active = ~inherited & ~duplicate
    gated = perf_counter()
    cached, stored = archived(doc, links, raw, np.flatnonzero(active))
    active[cached] = False
    position = np.flatnonzero(active)
    physical, slot = np.unique(links["slots"][position], return_inverse=True)
    ptr = np.searchsorted(position, links["ptr"])
    subset, width = verify.drawings.trim(raw, links["offset"], physical)
    off = np.r_[0, width.cumsum()]

    skeleton = np.zeros(doc["physical"], np.uint64)
    skeleton[: doc["base"]] = prior["skeleton"]
    loaded = perf_counter()

    def tile(a):
        b = min(a + TILE, len(physical))
        out = np.zeros((b - a, encoder.pack.bits.WIDTH), np.uint8)
        encoder.project(subset, off[a : b + 1], np.arange(b - a), out)
        return a, b, out

    def skel(a):
        b = min(a + TILE, doc["physical"])
        return a, b, export.skeletons(raw, links["offset"][a : b + 1])

    workers = grant()
    checksum = hashlib.sha256()
    cursor = 0
    with ThreadPoolExecutor(max_workers=workers) as pool, (ROOT / "product.u8").open("xb", buffering=0) as f:
        tasks = ((a,) for a in range(0, len(physical), TILE))
        for a, b, bits in unified_graphs.bounded(pool, tasks, tile, workers * 2):
            require(a == cursor and f.write(bits) == bits.nbytes, "noncontiguous projection")
            checksum.update(bits)
            cursor = b
            if b % (16 * TILE) == 0:
                os.posix_fadvise(f.fileno(), 0, f.tell(), os.POSIX_FADV_DONTNEED)
        tasks = ((a,) for a in range(doc["base"], len(skeleton), TILE))
        for a, b, sk in unified_graphs.bounded(pool, tasks, skel, workers * 2):
            skeleton[a:b] = sk
    require(cursor == len(physical), "missed fresh product")
    path = ROOT / "projection.npz"
    with path.open("xb") as f:
        np.savez(
            f,
            physical=physical,
            slot=slot.ravel().astype(np.int32),
            ptr=ptr,
            position=position,
            cached=cached,
            stored=stored,
            duplicate=duplicate,
            skeleton=skeleton,
        )
    return dict(
        binding=binding(),
        roles=doc["roles"],
        n=doc["n"],
        sha=io.digest(path),
        bits=checksum.hexdigest(),
        active=len(position),
        physical=len(physical),
        archived=len(cached),
        inherited_graphs=int((physical < doc["base"]).sum()),
        unknown_skeleton=int((skeleton == 0).sum()),
        contacts=counts,
        new_duplicates=int(duplicate[~inherited].sum()),
        load_s=ready - start,
        mask_s=gated - ready,
        cache_s=loaded - gated,
        project_s=perf_counter() - loaded,
    )


def load(pin):
    doc = read_receipt(ROOT / "projection.json", pin)
    require(doc["binding"] == binding(), "changed physical mask or projection")
    with np.load(checked(ROOT / "projection.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        len(rows["ptr"]) == doc["n"] + 1
        and rows["ptr"][-1] == len(rows["position"]) == len(rows["slot"]) == doc["active"]
        and len(rows["physical"]) == doc["physical"]
        and not rows["duplicate"][rows["position"]].any(),
        "changed private price addresses",
    )
    return doc, rows


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("roles", "binding")})
    io.stamp(ROOT / "projection.json", result)
