"""One authenticated drawing pass for deployment sites and both fragment orders.

Copy existing coordinates only by physical ID from the FIT inventory. Stream
novel IDs once in compressed graph order, sharing native atoms, bonds and
MolStore words between all three views. No query, measurement or outcome path.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi.compile_cache import grant
from casmi.molstore import mol_cache
from scripts.discovery import (
    ion_bridge,
    ion_bridge_graph,
    ion_bridge_source,
    ion_two_cut,
    ion_two_cut_build,
    ion_two_cut_graph,
    ion_two_cut_reuse,
    observed_sites,
    rel_issue,
    rel_site_inputs,
    rel_sites,
)
from scripts.discovery.refit_model_data import require

WINDOW = 8192


@dataclass(frozen=True, slots=True, eq=False)
class Geometry:
    sites: np.ndarray
    first: ion_bridge_graph.Inventory
    second: ion_two_cut.Inventory


def fit_geometry():
    """The signed address and geometry columns suffice. No incidence, scans, scores or labels."""
    sid, header = ion_two_cut_reuse._axis("fit")
    rows = len(sid)
    atom = rel_site_inputs.load("fit")
    root = ion_bridge.ROOT / "fit"
    bridge = json.loads(rel_issue._read(root / "receipt.json", header["binding"]["bridge"], 16384))
    require(
        bridge["binding"]["sites"] == atom.sha256
        and bridge["binding"]["menu"] == atom.menu == header["menu"]
        and len(atom.unique) == rows,
        "FIT geometry addressing mismatch",
    )
    whole, off = ion_two_cut_reuse._k1("fit", header, rows)
    cuts = int(off[-1])
    first = ion_bridge_graph.Inventory(
        whole,
        off,
        ion_two_cut_reuse._column(root / "cuts", bridge["files"]["cuts"], "u1", (cuts, 24)),
        ion_two_cut_reuse._column(root / "mask", bridge["files"]["mask"], "<u8", (cuts, 2)),
    )
    return sid, Geometry(atom.unique, first, ion_two_cut_reuse._coordinates("fit", header, rows))


@njit(cache=True, nogil=True)
def _limits(rows, bonds, features):
    # Cached mask order is parent, then 2 per bridge, 1 per bridge-pair
    # and at most 2 per ring-pair. No K2 words are needed on trees.
    lengths = np.empty(len(rows), np.int64)
    for i, row in enumerate(rows):
        a, b = bonds[row], bonds[row + 1]
        ring = 0
        for edge in range(a, b):
            ring += int(features[edge, 2] != 0)
        k = b - a - ring
        lengths[i] = 1 + 2 * k
        if ring >= 2:
            lengths[i] += k * (k - 1) // 2 + ring * (ring - 1)
    return lengths


def prefix(stage, sid, stats):
    store = mol_cache()
    frag = store.columns()
    row = ion_bridge_source._locations(sid, store, frag)
    keep = np.flatnonzero(row >= 0)
    stats["cached"] = len(keep)
    if not len(keep):
        return row, None
    order = keep[np.argsort(row[keep], kind="stable")]
    found = row[order]
    row[order] = np.arange(len(order), dtype=np.int32)
    first = frag["frag_off"][found]
    n = frag["atom_off"][found + 1] - frag["atom_off"][found]
    length = np.minimum(
        frag["frag_off"][found + 1] - first, _limits(found, frag["bond_off"], frag["bond_feat"])
    )
    require((n <= 128).all() and (length > 0).all(), "invalid prefix shape")
    off = np.r_[0, length.cumsum(dtype=np.int64)]
    stats["cached_words"] = int(off[-1])
    stats["issued_bytes"] = int(ion_bridge_source._staged(stage, first, off, n > 64, frag))
    return row, dict(
        frag_off=off, **{name: np.memmap(stage / name, np.uint64, "r") for name in ("frag_lo", "frag_hi")}
    )


def project(cols, cache_row, frag):
    """All arguments are local to the novel subset, with zero-based graph slots."""
    n = len(cache_row)
    source = np.arange(n, dtype=np.int32)
    sites = rel_sites.encode(cols, source)
    one, _ = ion_bridge_graph._part(source, cache_row, cols, frag, False)
    slots = source + 1
    whole = np.zeros((n + 1, 24), np.uint8)
    whole[1:] = one.whole
    cut_off = np.r_[np.int32(0), one.cut_off]
    lookup = np.full(n + 1, -1, np.int32)
    take = np.flatnonzero((cache_row >= 0) & (one.whole[:, 0] == 0))
    if len(take):
        bounds = np.empty(len(take) * 2, np.int64)
        found = cache_row[take]
        bounds[::2] = frag["frag_off"][found] + 1 + 2 * np.diff(one.cut_off)[take].astype(np.int64)
        bounds[1::2] = frag["frag_off"][found + 1]
        require(np.all(bounds[::2] <= bounds[1::2]), "incomplete first boundary")
        lookup[take + 1] = 2 * np.arange(len(take))
        lo, hi = frag["frag_lo"], frag["frag_hi"]
    else:
        bounds = np.zeros(1, np.int64)
        lo = hi = np.empty(0, np.uint64)
    two = ion_two_cut.Inventory(
        *ion_two_cut_graph.block(
            *(cols[key] for key in ion_two_cut_build.ARGS),
            source,
            slots,
            whole,
            cut_off,
            lookup,
            bounds,
            lo,
            hi,
        )
    )
    require(np.all(one.whole[:, 5] > 0) and np.all(sites[:, 0, 0] > 0), "unaddressed native drawing")
    return Geometry(sites, one, two)


@njit(cache=True, nogil=True)
def _move(x, off, rows, y, offset, slots):
    for i in range(len(rows)):
        start = off[rows[i]]
        end = off[rows[i] + 1]
        dst = offset[slots[i]]
        if (
            end - start != offset[slots[i] + 1] - dst
            or start < 0
            or end < start
            or end > len(x)
            or dst < 0
            or dst + end - start > len(y)
        ):
            raise ValueError("invalid CSR span")
        for a in range(end - start):
            for j in range(x.shape[1]):
                y[dst + a, j] = x[start + a, j]


def copy_spans(x, off, rows, y, offset, slots):
    """Copy whole ragged spans without materializing per-event gather vectors."""
    require(
        x.shape[1:] == y.shape[1:]
        and x.dtype == y.dtype
        and len(rows) == len(slots)
        and x.flags.c_contiguous
        and y.flags.c_contiguous,
        "incompatible ragged views",
    )
    width = int(np.prod(x.shape[1:])) * x.itemsize
    _move(x.view(np.uint8).reshape(-1, width), off, rows, y.view(np.uint8).reshape(-1, width), offset, slots)


def _scatter(parts, n, layer, offsets, fields):
    sizes = np.zeros(n, np.int32)
    for to, geom, src in parts:
        off = getattr(getattr(geom, layer), offsets)
        sizes[to] = off[src + 1] - off[src]
    result = np.r_[np.int32(0), sizes.cumsum(dtype=np.int32)]
    example = getattr(parts[0][1], layer)
    out = []
    for name in fields:
        val = getattr(example, name)
        out.append(np.empty((result[-1], *val.shape[1:]), val.dtype))
    for to, geom, src in parts:
        data = getattr(geom, layer)
        off = getattr(data, offsets)
        for name, dest in zip(fields, out, strict=True):
            copy_spans(getattr(data, name), off, src, dest, result, to)
    return result, *out


def merge(warm, rows, novel=None, start=0):
    """rows=-1 denotes a novel graph. Row zero is the genuine, all-zero pad."""
    n = len(rows)
    require(n and rows.min() >= -1 and rows.max() < len(warm.sites), "bad drawing source")
    found = np.flatnonzero(rows >= 0)
    parts = [(found, warm, rows[found])]
    if len(found) < n:
        require(novel is not None and start + n - len(found) <= len(novel.sites), "missing drawing")
        parts.append((np.flatnonzero(rows < 0), novel, np.arange(start, start + n - len(found))))
    sites = np.empty((n, *rel_site_inputs.SHAPE), np.uint8)
    whole = np.empty((n, 24), np.uint8)
    exposure = np.empty((n, 2), np.int32)
    for to, geom, src in parts:
        sites[to] = geom.sites[src]
        whole[to] = geom.first.whole[src]
        exposure[to] = geom.second.exposure[src]
    first = ion_bridge_graph.Inventory(whole, *_scatter(parts, n, "first", "cut_off", ("cuts", "mask")))
    second = ion_two_cut.Inventory(*_scatter(parts, n, "second", "ring_off", ("ring", "group")), exposure)
    return Geometry(sites, first, second)


def blocks(sid, rows, old, cache_row, frag):
    """Read each required compressed graph tile once. Keep at most 2×workers in flight."""
    workers = min(4, grant())
    cold = np.flatnonzero(rows < 0)

    def emit(left, right, novel):
        begin = 0
        for i in range(left, right, WINDOW):
            part = rows[i : min(i + WINDOW, right)]
            yield merge(old, part, novel, begin)
            begin += int(np.count_nonzero(part < 0))
        require(begin == (0 if novel is None else len(novel.sites)), "changed native drawing order")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        position = 0
        pending = []
        for span, cols in observed_sites.ordered(ion_two_cut_build.ROOT, sid[cold], ion_two_cut_build.PIN):
            stop = int(cold[span.stop - 1]) + 1
            pending.append((stop, pool.submit(project, cols, cache_row[span], frag)))
            if len(pending) >= 2 * workers:
                end, task = pending.pop(0)
                yield from emit(position, end, task.result())
                position = end
        for end, task in pending:
            yield from emit(position, end, task.result())
            position = end
        yield from emit(position, len(rows), None)


def publish(stage, sid):
    start = perf_counter()
    known, old = fit_geometry()
    rows = np.searchsorted(known, sid).clip(max=len(known) - 1).astype(np.int32)
    rows[known[rows] != sid] = -1
    stats = dict(
        distinct=len(rows) - 1,
        fit=int(np.sum(rows > 0)),
        novel=int(np.sum(rows < 0)),
        source_s=perf_counter() - start,
    )
    require(rows[0] == 0 and stats["novel"] + stats["fit"] == len(rows) - 1, "wrong drawing union")
    print("Geometry", stats, flush=True)
    cuts = np.zeros(len(sid) + 1, np.int32)
    rings = np.zeros(len(sid) + 1, np.int32)
    position = 0
    with TemporaryDirectory(dir=stage.parent) as tmp, ExitStack() as streams:
        cache_row, frag = prefix(Path(tmp), sid[rows < 0], stats)
        stats["prefix_s"] = perf_counter() - start - stats["source_s"]
        begin = perf_counter()
        names = ("sites", "whole", "cuts", "mask", "ring", "group", "exposure")
        out = {name: streams.enter_context((stage / name).open("xb")) for name in names}
        for a in blocks(sid, rows, old, cache_row, frag):
            k, r = a.first, a.second
            end = position + len(a.sites)
            for off, source in ((cuts, k.cut_off), (rings, r.ring_off)):
                require(int(off[position]) + int(source[-1]) < 2**31, "offset exceeds int32")
                off[position + 1 : end + 1] = off[position] + source[1:]
            for stream, arr in zip(
                out.values(), (a.sites, k.whole, k.cuts, k.mask, r.ring, r.group, r.exposure), strict=True
            ):
                stream.write(memoryview(arr))
            position = end
    require(position == len(sid), "missing coordinates")
    cuts.tofile(stage / "cut_off")
    rings.tofile(stage / "ring_off")
    stats.update(cuts=int(cuts[-1]), rings=int(rings[-1]), geometry_s=perf_counter() - begin)
    print("Graph", stats, flush=True)
    return stats
