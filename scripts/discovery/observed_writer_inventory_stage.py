"""Project public drawn keys once, then prove that all exact contacts survive the short index."""

from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse.local_contacts import contacts
from casmi.inverse.observed_search import exclusions
from casmi.structure.digests import DigestStore
from scripts.discovery import observed_physical_delivery as delivery
from scripts.discovery import observed_product_mount as mount
from scripts.discovery import observed_product_stage as product
from scripts.discovery import observed_search
from scripts.discovery import observed_writer_inventory as inventory
from scripts.discovery.observed_bundle import PHYSICAL, require, verified
from scripts.discovery.refit_model_data import digest

ROOT = Path("data/tmp/discovery_observed_writer_20261212/inventory")
BUILD = "a8aca4d06680d263ca3a6a9a546565c1c13a194e94e50ed34eb5eb54686734a4"
GRAPH = "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b"


def build(stage, source):
    legacy = Path("data/e2s/pack")
    fixed = np.load(legacy / "identity.npy", mmap_mode="r", allow_pickle=False)
    for file in (legacy / "meta.json", observed_search.CATALOGUE / "meta.json"):
        doc = json.loads(file.read_bytes())
        require(doc["build"] == BUILD and doc["rows"] == PHYSICAL, "unmatched graph axis")
    require(
        source.dtype == fixed.dtype == np.uint64 and len(source) == len(fixed) == PHYSICAL, "invalid archive"
    )
    full = hashlib.sha256()
    low = hashlib.sha256()
    with (stage / "drawn.u32").open("xb", buffering=0) as out:
        for first in range(0, len(source), 1 << 21):
            rows = slice(first, first + (1 << 21))
            key = source[rows]
            require(np.array_equal(key, fixed[rows]), "drawn certificates disagree")
            full.update(key)
            tags = key.astype("<u4")
            low.update(tags)
            require(out.write(tags) == tags.nbytes, "incomplete short index")
            fixed._mmap.madvise(mmap.MADV_DONTNEED)
            source._mmap.madvise(mmap.MADV_DONTNEED)
    doc = dict(
        schema=inventory.FORMAT,
        graph=GRAPH,
        rows=PHYSICAL,
        build=BUILD,
        source=full.hexdigest(),
        tags=low.hexdigest(),
        reader=digest(inventory.__file__),
        producer=digest(__file__),
    )
    delivery.write(stage / "inventory.json", doc)
    return {"inventory.json": digest(stage / "inventory.json"), "drawn.u32": doc["tags"]}


def verify_contact(table, source):
    # A deterministic throwaway workload, deliberately includes exact matches and
    # additional queries with the same low word as those matches. No spectra.
    key = np.arange(1, (1 << 20) + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    key ^= key >> np.uint64(23)
    chosen = source[::4096]
    m = len(chosen)
    key[:m] = chosen
    key[m : 2 * m] = chosen ^ np.uint64(1 << 32)
    key = np.unique(key[key != 0])
    t = perf_counter()
    sid, loc = table.contacts("identity", key)
    on = perf_counter()
    exact = source[sid] == key[loc]
    elapsed = on - t
    rows, slots = contacts(source, key)
    grid = table.grid
    group = np.searchsorted(grid.off, rows, side="right") - 1
    keep = (rows < grid.off[group] + grid.reps[group]) & ~np.isin(rows, table.banned)
    require(
        np.array_equal(sid[exact], rows[keep])
        and np.array_equal(loc[exact], slots[keep])
        and exact.sum() > 0
        and not exact.all(),
        "lost or altered physical contact",
    )
    return dict(
        candidates=len(key),
        known=m,
        hits=len(sid),
        exact=int(exact.sum()),
        additional=int((~exact).sum()),
        seconds=elapsed,
        full_s=perf_counter() - on,
    )


def issue(scope):
    require(not ROOT.exists(), "duplicate identity projection")
    store = DigestStore()
    store.check()
    source = store.identity[:PHYSICAL]
    grid = observed_search.catalogue()
    require(grid.off[-1] == PHYSICAL, "inventory width")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        work = Path(tmp) / "issue"
        folder = work / "asset"
        export = work / "delivery"
        folder.mkdir(parents=True)
        export.mkdir()
        started = perf_counter()
        checks = build(folder, source)
        written = perf_counter()
        table = inventory.Table.read(
            folder, checks["inventory.json"], grid, exclusions([]), mount.CATALOGUE / "graph", GRAPH
        )
        diagnostics = verify_contact(table, source)
        checked = perf_counter()
        del table
        print(checks, diagnostics, flush=True)
        cfg = json.loads(
            verified(product.mounts.TEMPLATE / "reader/dataset-metadata.json", product.mounts.DATASET)
        )
        name = product.version(export, "drawn", cfg)
        archive = export / "drawn.tar"
        shared = delivery.archive(folder, archive, checks)
        members = delivery.verify_archive(archive, checks)
        report = dict(
            files=checks,
            members=members,
            sha256=digest(archive),
            identity=name,
            bytes=archive.stat().st_size,
            shared=shared,
            projection=written - started,
            verification=checked - written,
            audit=diagnostics,
            usage=usage.process(),
            scope=scope.report(),
        )
        delivery.write(work / "receipt.json", report)
        work.rename(ROOT)
    print(digest(ROOT / "receipt.json"), report["sha256"], report["usage"], report["scope"])


if __name__ == "__main__":
    with usage.Scope() as run:
        issue(run)
