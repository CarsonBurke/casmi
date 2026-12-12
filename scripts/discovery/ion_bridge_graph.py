"""Directional bridge inventory from native graph rows and cached K1 memberships.

Both caches use the same ordering of atoms and bonds for an exact spelling. A
connected graph's K3 record begins with the full molecule followed by the two
sides of each non-ring bond, in bond order. Fetch only that prefix. Flood only
a cache miss, on the native graph. Never materialize K2/K3 or call a parser.
"""

from __future__ import annotations

import mmap
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow as pa
from numba import njit

from casmi import cache, fragments
from casmi.compile_cache import grant
from casmi.fragments import DEBRUIJN, DEBRUIJN_INDEX, ONE
from casmi.molstore import mol_cache
from casmi.structure.graph import graph_cache
from scripts.discovery import rel_sites
from scripts.discovery.refit_model_data import digest, require

WIDTH = 24
BLOCK = 16384
WORDS = 2


@dataclass(slots=True, frozen=True, eq=False)
class Inventory:
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    mask: np.ndarray


@njit(cache=True, nogil=True)
def _gather_strings(sid, src, off):
    dest = np.zeros(len(sid) + 1, np.int64)
    for i, s in enumerate(sid):
        dest[i + 1] = dest[i] + (off[s + 1] - off[s])
    heap = np.empty(dest[-1], np.uint8)
    for i, s in enumerate(sid):
        for j in range(off[s + 1] - off[s]):
            heap[dest[i] + j] = src[off[s] + j]
    return heap, dest


def catalogue(sid):
    """Physical catalogue addresses only. Read the exact spellings in bulk."""
    from casmi.e2s.isomers import STORE

    fields = [np.load(STORE / f"smiles_{k}.npy", mmap_mode="r") for k in ("heap", "off")]
    require(
        sid.ndim == 1
        and sid.dtype.kind == "i"
        and (not sid.size or (sid.min() >= 0 and sid.max() + 1 < len(fields[1]))),
        "noncatalogue sid needs names",
    )
    heap, off = _gather_strings(sid, *fields)
    return pl.Series(
        "smiles", pa.LargeStringArray.from_buffers(len(sid), pa.py_buffer(off), pa.py_buffer(heap))
    )


def addresses(store, names):
    require(
        isinstance(names, pl.Series) and names.dtype == pl.String and not names.null_count(),
        "expected complete exact spellings",
    )
    left = names.to_frame("smiles")
    frame = left.join(store.found(names), on="smiles", how="left", maintain_order="left", validate="m:1")
    return frame["row"].fill_null(-1).to_numpy().astype(np.int32, copy=True)


def columns():
    store = graph_cache()
    require(
        store.root.name == rel_sites.GRAPH
        and store.generation() == rel_sites.GENERATION
        and digest(store.root / "database.json") == rel_sites.DATABASE,
        "changed drawing generation or prefix",
    )
    cols = store.columns()
    for field in cols.values():
        cache.random_access(field)
    return cols


@njit(cache=True, inline="always")
def _full(n):
    return (ONE << np.uint64(n)) - ONE if n < 64 else ~np.uint64(0)


@njit(cache=True, inline="always")
def _inside(lo, hi, atom):
    return ((lo if atom < 64 else hi) >> np.uint64(atom & 63)) & ONE


@njit(cache=True)
def _whole(atoms, row):
    if not 1 <= len(atoms) <= 128:
        raise ValueError("1..128 raw atoms required for exact bridge masks")
    row[5], row[6] = len(atoms), 128
    h = charge = 0
    for a in atoms:
        if not (0 <= a[0] < 16 and a[2] >= 0 and 0 <= a[4] <= 1):
            raise ValueError("invalid drawing chemistry")
        row[8 + a[0]] += 1
        h += a[2]
        charge += a[3]
        row[7] += a[4]
    if h + row[9] > 255 or not -128 <= charge < 128:
        raise ValueError("unrepresentable molecule formula")
    row[9] += h
    row[6] += charge


@njit(cache=True, nogil=True)
def _prepare(sid, use, status, atom_off, atom, bond_off, bond, bond_feat):
    # This scratch block never spans the whole release. Keep the first five
    # raw atom fields while sparse cache pages are in flight.
    n = 0
    for s in sid:
        if not 0 <= s < len(status) or status[s]:
            raise ValueError("unavailable raw graph")
        size = atom_off[s + 1] - atom_off[s]
        if not 1 <= size <= 128 or atom_off[s] < 0 or atom_off[s + 1] > len(atom):
            raise ValueError("1..128 raw atoms required for exact bridge masks")
        n += size
    whole = np.zeros((len(sid), WIDTH), np.uint8)
    atoms = np.empty((n, 5), np.int8)
    cuts = np.zeros((n, WIDTH), np.uint8)
    mask = np.empty((n, WORDS), np.uint64)
    off = np.zeros(len(sid) + 1, np.int32)
    pos = count = 0
    for i, s in enumerate(sid):
        raw = atom[atom_off[s] : atom_off[s + 1]]
        _whole(raw, whole[i])
        for j in range(len(raw)):
            for k in range(5):
                atoms[pos + j, k] = raw[j, k]
        pos += len(raw)
        a, b = bond_off[s], bond_off[s + 1]
        if not 0 <= a <= b <= len(bond):
            raise ValueError("bad bond offsets")
        edges = bond[a:b]
        feat = bond_feat[a:b]
        for j in range(len(edges)):
            u, v = edges[j]
            if (
                u >= len(raw)
                or v >= len(raw)
                or u == v
                or not 1 <= feat[j, 0] <= 4
                or not 0 <= feat[j, 2] <= 1
            ):
                raise ValueError("bad bond")
        adj = fragments._adjacency(len(raw), edges[:, 0], edges[:, 1])
        lo, hi = fragments._flood(adj, 0)
        # A disconnected drawing has no single precursor atom set. Do not
        # quietly append a spectator to the complement of a chosen cut.
        if lo != _full(len(raw)) or hi != _full(max(0, len(raw) - 64)):
            whole[i, 0] = 1
            off[i + 1] = count
            continue
        mapping = np.empty(0, np.int32)
        if len(raw) > rel_sites.SITES:
            _, mapping = rel_sites._quotient(raw, edges, rel_sites.SITES)
        for j in range(len(edges)):
            if feat[j, 2]:
                continue
            if count - off[i] >= len(raw) - 1:
                raise ValueError("inconsistent bridge count")
            u, v = edges[j]
            row = cuts[count]
            row[0] = mapping[u] if len(mapping) else u
            row[1] = mapping[v] if len(mapping) else v
            row[2], row[3], row[4] = u, v, feat[j, 0]
            if not use[i]:
                adj[u, v >> 6] ^= ONE << np.uint64(v & 63)
                adj[v, u >> 6] ^= ONE << np.uint64(u & 63)
                mask[count, 0], mask[count, 1] = fragments._flood(adj, u)
                adj[u, v >> 6] ^= ONE << np.uint64(v & 63)
                adj[v, u >> 6] ^= ONE << np.uint64(u & 63)
            count += 1
        off[i + 1] = count
    return whole, atoms, off, cuts[:count], mask[:count]


@njit(cache=True, nogil=True)
def _prefix(which, first, frag_lo, frag_hi, whole, off, mask):
    for j, i in enumerate(which):
        n = whole[i, 5]
        full_lo = _full(n)
        full_hi = _full(max(0, int(n) - 64))
        p = first[j]
        if frag_lo[p] != full_lo or (n > 64 and frag_hi[p] != full_hi):
            raise ValueError("MolStore atom count/order differs")
        for k in range(off[i], off[i + 1]):
            lo = frag_lo[p + 1]
            hi = frag_hi[p + 1] if n > 64 else np.uint64(0)
            if (lo ^ frag_lo[p + 2]) != full_lo or (n > 64 and (hi ^ frag_hi[p + 2]) != full_hi):
                raise ValueError("bad MolStore K1 complement pair")
            mask[k, 0], mask[k, 1] = lo, hi
            p += 2


@njit(cache=True, inline="always")
def _add_word(word, atoms, pos, row):
    charge = 0
    while word:
        low = word & (~word + ONE)
        a = atoms[pos + DEBRUIJN_INDEX[(low * DEBRUIJN) >> np.uint64(58)]]
        row[5] += 1
        charge += a[3]
        row[7] += a[4]
        row[8 + a[0]] += 1
        row[9] += a[2]
        word ^= low
    return charge


@njit(cache=True, nogil=True)
def _finish(whole, atoms, off, cuts, mask):
    pos = 0
    for i in range(len(whole)):
        n = whole[i, 5]
        for k in range(off[i], off[i + 1]):
            row = cuts[k]
            lo, hi = mask[k]
            if not _inside(lo, hi, row[2]) or _inside(lo, hi, row[3]):
                raise ValueError("K1 membership and physical endpoints disagree")
            # Put the side excluding atom zero first. This fixed rule makes
            # reversing a stored bond harmless and does not use measured ions.
            if lo & ONE:
                lo ^= _full(n)
                hi ^= _full(max(0, int(n) - 64))
                mask[k, 0], mask[k, 1] = lo, hi
                row[0], row[1] = row[1], row[0]
                row[2], row[3] = row[3], row[2]
            charge = _add_word(lo, atoms, pos, row) + _add_word(hi, atoms, pos + 64, row)
            if not -128 <= charge < 128:
                raise ValueError("unrepresentable side charge")
            row[6] = charge + 128
        pos += n


def _prefetch(column, first, stop):
    """Exact 4K requests. The usual 64KiB rounding reads most of a 267GB file."""
    mapped = getattr(column, "_mmap", None)
    if mapped is None or not len(first):
        return
    page = mmap.PAGESIZE
    for a, b in zip(*cache.page_spans(first * 8 // page * page, stop * 8, gap=0), strict=True):
        mapped.madvise(mmap.MADV_WILLNEED, a, b - a)


def _borrow(inventory, row, frag):
    whole, off, mask = inventory.whole, inventory.cut_off, inventory.mask
    which = np.flatnonzero((row >= 0) & (np.diff(off) > 0))
    if not len(which):
        return 0
    source = row[which]
    first = frag["frag_off"][source]
    end = first + 1 + 2 * (off[which + 1] - off[which])
    require(np.all((first >= 0) & (end <= frag["frag_off"][source + 1])), "short K1 prefix")
    high = whole[which, 5] > 64
    _prefetch(frag["frag_lo"], first, end)
    _prefetch(frag["frag_hi"], first[high], end[high])
    _prefix(which, first, frag["frag_lo"], frag["frag_hi"], whole, off, mask)
    return int((end - first).sum() * 8 + (end[high] - first[high]).sum() * 8)


def _part(sid, mrow, graph, frag, own):
    begin = perf_counter()
    if own:
        for name in ("status", "atom_off", "bond_off"):
            cache.read_ahead(graph[name], sid, sid + (1 if name == "status" else 2))
        for name in ("atom", "bond", "bond_feat"):
            off = graph["atom_off" if name == "atom" else "bond_off"]
            cache.read_ahead(graph[name], off[sid], off[sid + 1])
    args = ("status", "atom_off", "atom", "bond_off", "bond", "bond_feat")
    whole, atoms, off, cuts, mask = _prepare(sid, mrow >= 0, *(graph[k] for k in args))
    if own:
        lo, hi = sid[0], sid[-1] + 1
        for name in ("status", "atom_off", "bond_off"):
            rel_sites._release(graph[name], lo, hi + int(name != "status"))
        for name in ("atom", "bond", "bond_feat"):
            ix = graph["atom_off" if name == "atom" else "bond_off"]
            rel_sites._release(graph[name], ix[lo], ix[hi])
    partial = Inventory(whole, off, cuts, mask)
    prepared = perf_counter()
    prefix = _borrow(partial, mrow, frag)
    borrowed = perf_counter()
    _finish(whole, atoms, off, cuts, mask)
    return partial, np.array([prepared - begin, borrowed - prepared, perf_counter() - borrowed, prefix])


def parts(sid, *, names=None, graph=None, stats=None):
    """Stream sorted unique physical addresses in bounded blocks. No padding."""
    require(
        sid.ndim == 1 and sid.dtype == np.int32 and np.all(sid >= 0) and np.all(sid[1:] > sid[:-1]),
        "expected sorted unique physical addresses",
    )
    require(names is None or (isinstance(names, pl.Series) and len(names) == len(sid)), "misaligned names")
    own = graph is None
    if own:
        graph = columns()
    require(
        len(graph["atom_off"]) == len(graph["bond_off"]) == len(graph["status"]) + 1
        and len(graph["bond"]) == len(graph["bond_feat"]),
        "inconsistent raw graph",
    )
    store = mol_cache()
    frag = store.columns()
    if len(frag["status"]):
        for key in ("frag_lo", "frag_hi"):
            cache.random_access(frag[key])
    timings = np.zeros(4)
    locate = 0.0
    cached = 0
    with ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        for lo in range(0, len(sid), 1 << 19):
            batch = sid[lo : lo + (1 << 19)]
            begin = perf_counter()
            spelling = catalogue(batch) if names is None else names.slice(lo, len(batch))
            row = addresses(store, spelling)
            if len(frag["status"]):
                require(row.max() < len(frag["status"]), "MolStore appended during build")
                row[frag["status"][row] >= 2] = -1
            cached += int(np.count_nonzero(row >= 0))
            locate += perf_counter() - begin

            def run(span, batch=batch, row=row):
                return _part(batch[span], row[span], graph, frag, own)

            blocks = [slice(i, i + BLOCK) for i in range(0, len(batch), BLOCK)]
            for begin in range(0, len(blocks), 8):
                for data, counters in pool.map(run, blocks[begin : begin + 8]):
                    timings += counters
                    yield data
                for key in ("frag_lo", "frag_hi"):
                    if isinstance(frag[key], np.memmap):
                        frag[key]._mmap.madvise(mmap.MADV_DONTNEED)
    if stats is not None:
        stats.update(
            lookup_s=locate,
            cached=cached,
            gather_worker_s=timings[0],
            read_worker_s=timings[1],
            side_worker_s=timings[2],
            prefix_bytes=int(timings[3]),
            store=store.root.name,
            generation=store.generation(),
        )
