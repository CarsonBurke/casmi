"""Pack the pinned drawn atoms into local sites, indexed by physical structure id.

Output uint8 [..., sites, 8]. Absent sites are all zero. A live row contains

* 1 + casmi.chem.ELEMENT_INDEX
* hydrogen count + 8 * (formal charge + 8)
* degree + 8 * aromatic + 16 * ring count + 64 * adjacency overflow + 128 * merged
* minimum ring size + 16 * hybridization
* four slots, each 1-based neighbor + 64 * (bond order - 1), zero when absent.

The degree, ring count, ring size and hybridization codes are those of the
original drawing cache. No ordering of the four neighbors is implied. Each
listed edge is reciprocal. Larger graphs use a marked quotient. The quotient
keeps one original atom per cluster and its boundary edges. A marked site
never claims to give the complete atom inventory of its cluster.
"""

from __future__ import annotations

import hashlib
import mmap
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from casmi import cache
from casmi.compile_cache import grant

SITES = 48
WIDTH = 8
GRAPH = "graph_drawn_a9_b3_387346d8e26b"
DATABASE = "49ed98c19c98f6c6665a65a04e2730390c1ada5810ade766edf6683f317890c5"
GENERATION = "000000000000.7664515.1794527093371317003"
BLOCK = 16_384


@njit(cache=True)
def _quotient(atoms, edges, limit):
    """Collapse bonds of least distinct environments first, keeping informative roots."""
    n = len(atoms)
    priority = np.empty(n, np.int32)
    for i in range(n):
        a = atoms[i]
        # Keep charged, hetero, branched and ring junction atoms preferentially.
        priority[i] = 64 * (a[3] != 0) + 32 * (a[0] > 1) + 8 * (a[1] > 2) + 2 * a[5] + (a[1] != 2)
    weight = np.empty(len(edges), np.int32)
    for j in range(len(edges)):
        u, v = edges[j]
        a, b = atoms[u], atoms[v]
        diff = (a[0] != b[0]) * 16 + (a[3] != b[3]) * 8 + (a[4] != b[4]) * 4
        diff += (a[1] != b[1]) * 2 + (a[2] != b[2])
        weight[j] = min(priority[u], priority[v]) * 32 + diff
    parent = np.arange(n, dtype=np.int32)
    count = n
    for j in np.argsort(weight, kind="mergesort"):
        u, v = edges[j]
        x, y = parent[u], parent[v]
        if x == y:
            continue
        if priority[x] > priority[y]:
            x, y = y, x
        for i in range(n):
            if parent[i] == x:
                parent[i] = y
        count -= 1
        if count == limit:
            break
    # In a disconnected drawing with more components than slots, drop whole
    # components rather than inventing an edge between them.
    roots = np.flatnonzero(parent == np.arange(n))
    if count > limit:
        roots = np.sort(roots[np.argsort(priority[roots], kind="mergesort")[-limit:]])
    mapping = np.full(n, -1, np.int32)
    for i in range(len(roots)):
        mapping[roots[i]] = i
    return roots, mapping[parent]


@njit(cache=True, inline="always")
def _atom(a, row, merged):
    if not (0 <= a[0] < 16 and 0 <= a[1] <= 6 and 0 <= a[2] <= 7 and -8 <= a[3] <= 23):
        raise ValueError("unrepresentable atom")
    if not (0 <= a[4] <= 1 and 0 <= a[5] <= 3 and 0 <= a[6] <= 9 and 0 <= a[7] <= 4):
        raise ValueError("invalid aromatic, ring or hybridization code")
    row[0] = 1 + a[0]
    row[1] = a[2] + 8 * (a[3] + 8)
    row[2] = a[1] + 8 * a[4] + 16 * a[5] + 128 * merged
    row[3] = a[6] + 16 * a[7]


@njit(cache=True, inline="always")
def _edge(out, u, v, kind, compressed):
    if kind < 1 or kind > 4:
        raise ValueError("bad bond type")
    left, right = 4, 4
    while left < WIDTH and out[u, left]:
        if compressed and (out[u, left] & 63) == v + 1:
            # Two distinct edges between the same quotient sites.
            out[u, 2] |= 64
            out[v, 2] |= 64
            return 0
        left += 1
    while right < WIDTH and out[v, right]:
        right += 1
    if left == WIDTH or right == WIDTH:
        out[u, 2] |= 64
        out[v, 2] |= 64
        return 0
    code = 64 * (kind - 1)
    out[u, left] = v + 1 + code
    out[v, right] = u + 1 + code
    return 1


@njit(cache=True)
def _pack(atoms, edges, features, out):
    n = len(atoms)
    if not 1 <= n <= 128:
        raise ValueError("invalid drawn graph size")
    for j in range(len(edges)):
        u, v = edges[j]
        if u >= n or v >= n or u == v:
            raise ValueError("bad bond endpoint")
    kept = 0
    if n <= len(out):
        for i in range(n):
            _atom(atoms[i], out[i], False)
        for j in range(len(edges)):
            u, v = edges[j]
            kept += _edge(out, u, v, features[j, 0], False)
        return kept, 0
    roots, mapping = _quotient(atoms, edges, len(out))
    for i in range(len(roots)):
        _atom(atoms[roots[i]], out[i], False)
    dropped = 0
    for i in range(n):
        k = mapping[i]
        if k < 0:
            dropped += 1
        elif roots[k] != i:
            out[k, 2] |= 128
    for j in range(len(edges)):
        u, v = edges[j]
        x, y = mapping[u], mapping[v]
        if x != y and x >= 0 and y >= 0:
            kept += _edge(out, x, y, features[j, 0], True)
    return kept, dropped


@njit(cache=True, nogil=True)
def _gather(rows, slots, status, atom_off, atom, bond_off, bond, bond_feat, out):
    counts = np.zeros(9, np.int64)
    for i in range(len(rows)):
        r, s = rows[i], slots[i]
        if i and r == rows[i - 1]:
            out[s] = out[slots[i - 1]]
            continue
        if status[r]:
            raise ValueError("structure has no graph")
        a, b = atom_off[r], atom_off[r + 1]
        c, d = bond_off[r], bond_off[r + 1]
        if not (0 <= a < b <= len(atom) and 0 <= c <= d <= len(bond)):
            raise ValueError("invalid drawing offsets")
        out[s].fill(0)
        kept, dropped = _pack(atom[a:b], bond[c:d], bond_feat[c:d], out[s])
        n = b - a
        counts[0] += 1
        counts[1] += n
        counts[2] += d - c
        counts[3] += n > out.shape[1]
        counts[4] += n - min(n, out.shape[1])
        counts[5] += kept
        counts[6] += n <= out.shape[1] and kept == d - c
        counts[7] += dropped
        counts[8] += kept < d - c and n <= out.shape[1]
    return counts


def _block_ranges(rows):
    """Process duplicates together so their representation is computed only once."""
    begin = 0
    while begin < len(rows):
        end = min(begin + BLOCK, len(rows))
        if end < len(rows) and rows[end] == rows[end - 1]:
            end = np.searchsorted(rows, rows[end], side="right")
        yield slice(begin, end)
        begin = end


def _release(column, start, end):
    if not isinstance(column, np.memmap) or not column.size:
        return
    # These maps are private to read(). Drop the mapping of consumed pages
    # without touching page cache or any other user's maps in the process.
    stride = column.strides[0]
    first = int(start) * stride // mmap.PAGESIZE * mmap.PAGESIZE
    last = int(end) * stride
    if last > first:
        column._mmap.madvise(mmap.MADV_DONTNEED, first, last - first)


def _run(columns, sids, sites, stats, *, own_maps):
    sid = np.asarray(sids)
    if sid.dtype.kind not in "iu" or type(sites) is not int or not 1 <= sites <= 63:
        raise ValueError("expected integer sids and 1..63 sites")
    n = len(columns["status"])
    if sid.size and (int(sid.min()) < -1 or int(sid.max()) >= n):
        raise ValueError("sid outside graph store")
    names = ("status", "atom_off", "atom", "bond_off", "bond", "bond_feat")
    args = tuple(np.asarray(columns[k]) for k in names)
    if len(args[1]) != n + 1 or len(args[3]) != n + 1 or len(args[4]) != len(args[5]):
        raise ValueError("inconsistent drawing lengths")
    if any(x.shape[1:] != shape for x, shape in zip(args, ((), (), (9,), (), (2,), (3,)), strict=True)):
        raise ValueError("invalid drawn column layout")
    if any(x.dtype != t for x, t in zip(args, ("u1", "i8", "i1", "i8", "u1", "i1"), strict=True)):
        raise ValueError("invalid drawn column types")
    flat = np.ascontiguousarray(sid.reshape(-1), np.int64)
    out = np.empty((len(flat), sites, WIDTH), np.uint8)
    if np.all(flat[:-1] <= flat[1:]):
        slots = np.arange(len(flat))
        rows = flat
    else:
        slots = flat.argsort(kind="stable")
        rows = flat[slots]
    pad = int(np.searchsorted(rows, 0))
    out[slots[:pad]] = 0
    rows, slots = rows[pad:], slots[pad:]

    def run(span):
        r = rows[span]
        if not own_maps:
            return _gather(r, slots[span], *args, out)
        for name in ("status", "atom_off", "bond_off"):
            cache.read_ahead(columns[name], r, r + (1 if name == "status" else 2))
        for name in ("atom", "bond", "bond_feat"):
            off = args[1 if name == "atom" else 3]
            cache.read_ahead(columns[name], off[r], off[r + 1])
        counts = _gather(r, slots[span], *args, out)
        lo, hi = r[0], r[-1] + 1
        for name in ("status", "atom_off", "bond_off"):
            _release(columns[name], lo, hi + int(name != "status"))
        for name in ("atom", "bond", "bond_feat"):
            off = args[1 if name == "atom" else 3]
            _release(columns[name], off[lo], off[hi])
        return counts

    chunks = list(_block_ranges(rows))
    counts = np.zeros(9, np.int64)
    if len(chunks) <= 1:
        if chunks:
            counts += run(chunks[0])
    else:
        with ThreadPoolExecutor(max_workers=min(len(chunks), grant())) as pool:
            for part in pool.map(run, chunks):
                counts += part
    if stats is not None:
        keys = (
            "unique",
            "atoms",
            "bonds",
            "oversized",
            "excess_atoms",
            "kept_bonds",
            "exact_topology",
            "unrepresented_atoms",
            "overflow_small",
        )
        stats.update(zip(keys, map(int, counts), strict=True))
        stats.update(slots=len(rows), pad=pad, sites=sites)
    return out.reshape(*sid.shape, sites, WIDTH)


def encode(columns, sids, sites=SITES, *, stats=None):
    """Pack an already open drawing or overlay. Counts in stats refer to distinct live sids."""
    return _run(columns, sids, sites, stats, own_maps=False)


def read(sids, sites=SITES, *, stats=None):
    """Gather physical isomer-store or appended drawing sids. -1 alone denotes padding."""
    from casmi.structure.graph import graph_cache

    store = graph_cache()
    if store.root.name != GRAPH or store.generation() != GENERATION:
        raise ValueError("changed drawing generation")
    if hashlib.sha256((store.root / "database.json").read_bytes()).hexdigest() != DATABASE:
        raise ValueError("different drawing prefix")
    columns = store.columns()
    for column in columns.values():
        cache.random_access(column)
    return _run(columns, sids, sites, stats, own_maps=True)
