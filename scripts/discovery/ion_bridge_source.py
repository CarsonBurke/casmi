"""Windowed MolStore gather for a large role-local incidence build.

Each source row has a K1 prefix no longer than 1+2*(n_atoms-1) words
on each axis. Read those short spans in global file order before native
graph traversal. The workspace is removed after issue.
"""

from __future__ import annotations

import argparse
import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.molstore import mol_cache
from scripts.discovery import ion_bridge_graph as graphs
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue, rel_issue_release, rel_sites
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_ion_bridge_20261212")
WINDOW = 8192
BATCH = 1 << 19


def _locations(sid, store, frag):
    row = np.full(len(sid), -1, np.int32)
    for i in range(0, len(sid), BATCH):
        batch = sid[i : i + BATCH]
        keys = graphs.catalogue(batch)
        m = graphs.addresses(store, keys)
        require(m.max() < len(frag["status"]), "MolStore changed during discovery")
        if len(frag["status"]):
            m[frag["status"][m] >= 2] = -1
        row[i : i + len(m)] = m
    return row


def layout(row, frag):
    keep = np.flatnonzero(row >= 0)
    order = keep[row[keep].argsort(kind="stable")]
    found = row[order]
    local = np.full(len(row), -1, np.int32)
    local[order] = np.arange(len(order), dtype=np.int32)
    first = frag["frag_off"][found]
    n = frag["atom_off"][found + 1] - frag["atom_off"][found]
    length = np.minimum(frag["frag_off"][found + 1] - first, 2 * n - 1)
    require((n <= 128).all() and (length > 0).all(), "invalid cached source geometry")
    off = np.r_[0, np.cumsum(length)]
    return local, first, off, n > 64


@njit(cache=True, nogil=True)
def _copy(source, dest, first, off, indices):
    for i in indices:
        start = first[i]
        for j in range(off[i + 1] - off[i]):
            dest[off[i] + j] = source[start + j]


def _fetch(source, dest, first, off, indices, *, gap):
    if not len(indices):
        return 0
    left = first[indices]
    right = left + (off[indices + 1] - off[indices])
    page = mmap.PAGESIZE
    total = 0
    starts, stops = cache.page_spans(left * 8 // page * page, right * 8, gap=gap)
    for a, b in zip(starts, stops, strict=True):
        source._mmap.madvise(mmap.MADV_WILLNEED, a, b - a)
        total += b - a
    _copy(source, dest, first, off, indices)
    rel_sites._release(source, left[0], right[-1])
    return total


def _staged(path, first, off, wide, frag):
    lo = np.memmap(path / "frag_lo", np.uint64, "w+", shape=(off[-1],))
    # The high word exists only for rows above 64. Unwritten pages remain
    # sparse and are never read for ordinary molecules.
    hi = np.memmap(path / "frag_hi", np.uint64, "w+", shape=(off[-1],))
    for name in ("frag_lo", "frag_hi"):
        cache.random_access(frag[name])

    def run(begin):
        r = np.arange(begin, min(begin + WINDOW, len(first)))
        # Coalesce close pages only. Higher gaps make the fetch approach
        # a full read of 267GB even for sparse target rows.
        low = _fetch(frag["frag_lo"], lo, first, off, r, gap=8192)
        high = _fetch(frag["frag_hi"], hi, first, off, r[wide[r]], gap=0)
        return low + high

    issued = 0
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        for j, n in enumerate(pool.map(run, range(0, len(first), WINDOW))):
            issued += n
            if j % 32 == 0:
                print(
                    "prefix",
                    min(len(first), (j + 1) * WINDOW),
                    len(first),
                    issued,
                    round(perf_counter() - start, 2),
                )
    lo.flush()
    hi.flush()
    return issued


def source_header(role):
    return dict(
        role=role,
        menu=getattr(rel_issue_release, role.upper()),
        source=data.digest(__file__),
        lookup=data.digest(graphs.__file__),
        store=mol_cache().root.name,
        generation=mol_cache().generation(),
    )


def prepare(role, scope):
    start = perf_counter()
    path = ROOT / f"{role}-gather"
    path.mkdir(parents=True, exist_ok=False)
    binding = source_header(role)
    menu = rel_issue.load_fit() if role == "fit" else rel_issue.load_receiver()
    require(menu.sha256 == binding["menu"], "different menu")
    sid = np.unique(menu.sid)
    require(sid[0] == -1, "unexpected absence of pad")
    sid = sid[1:]
    store = mol_cache()
    frag = store.columns()
    rows = _locations(sid, store, frag)
    local, first, off, wide = layout(rows, frag)
    local.tofile(path / "rows")
    off.tofile(path / "frag_off")
    located = perf_counter()
    print("joined", len(sid), len(first), int(wide.sum()), off[-1], located - start, usage.process())
    issued = _staged(path, first, off, wide, frag)
    fetched = perf_counter()
    require(source_header(role) == binding, "changed prefix source")
    receipt = dict(
        binding=binding,
        sid=data.sha(sid),
        lookup_s=located - start,
        fetch_s=fetched - located,
        found=len(first),
        wide=int(wide.sum()),
        positions=len(sid),
        issued=issued,
        words=int(off[-1]),
        files={k: data.digest(path / k) for k in ("rows", "frag_off", "frag_lo", "frag_hi")},
        usage=usage.process(),
        scope=scope.report(),
    )
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("staged", data.digest(path / "receipt.json"), json.dumps(receipt))


def open_staged(role, pin, sid):
    path = ROOT / f"{role}-gather"
    require(data.digest(path / "receipt.json") == pin, "changed temporary source")
    doc = json.loads((path / "receipt.json").read_text())
    require(
        doc["binding"] == source_header(role)
        and doc["sid"] == data.sha(sid)
        and doc["positions"] == len(sid),
        "misaligned temporary source",
    )
    cols = {}
    for name, dtype in (
        ("rows", np.int32),
        ("frag_off", np.int64),
        ("frag_lo", np.uint64),
        ("frag_hi", np.uint64),
    ):
        require(data.digest(path / name) == doc["files"][name], "changed temporary prefix")
        # This is a compact random-access table, no sparse read-ahead needed.
        cols[name] = np.asarray(np.memmap(path / name, dtype, "r"))
    require(
        len(cols["rows"]) == len(sid)
        and len(cols["frag_off"]) == doc["found"] + 1
        and cols["frag_off"][-1] == len(cols["frag_lo"]) == len(cols["frag_hi"]),
        "invalid staging dimensions",
    )
    return cols.pop("rows"), cols


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("fit", "receiver"))
    with usage.Scope() as scope:
        prepare(p.parse_args().role, scope)
