"""Packed inputs for the fragment-kinetics trainer, built once so that collation only copies contiguous slices
(`docs/history/fragment-kinetics-trainer-2026-11-12.md`, section 2).

`pack_store` copies molecule records (`casmi.molstore`, enumerated once per structure) into one store whose
formula tables are sorted by mass, with `frag_formula` remapped to match. Each molecule also gets its attention
pair codes, precomputed: shortest-path category x N_BOND_CODES + bond code, (n, n) uint8. A `PackedStore` reads
like a `MolStore`, so `casmi.forward.data.Collator` runs on it unchanged (the reference in tests).

`PackedSpectra` holds each spectrum's strongest `max_peaks` peaks in m/z order with their normalised weights
(intensity ** power, summing to 1) and its conditions: what `Collator` derives per call.

A batch is a list of instances, (molecule, spectrum) pairs to score. `RaggedCollator` ships each distinct
molecule and each distinct spectrum of the batch once, in compact arrays (`RaggedShape`), plus the instance
table and the token-row and fragment-slot placement of each molecule; its bulk work is one compiled memcpy per
run of adjacent records. Everything shaped by instances (item rows, pairs, peaks, edges) and the padded layout a
forward model reads (`casmi.forward.data.BatchShape`) are built on the device, inside the compiled step
(`casmi.e2s.gpumatch.expand`). `pack_instances` packs instances into batches under every capacity, edges
included (counted once per instance: `casmi.e2s.gpumatch.count_edges`), so a batch never overflows.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from numba import njit
from numba.core import cgutils, types
from numba.extending import intrinsic

from casmi import disk, fragpart
from casmi.batchbuf import layout, views
from casmi.cache import pread_into, random_access, read_ahead, release_random
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.forward.data import (
    MATCH_ABS,
    MATCH_PPM,
    N_BOND_CODES,
    N_PEAK_FEATURES,
    BatchOverflow,
    BatchShape,
    pack_rows,
    peak_features,
    shortest_paths,
)
from casmi.molstore import COLUMNS, COMPUTED, GROUPS, MAX_K, N_ATOM_FEAT, N_BOND_FEAT, MolStore
from casmi.spectra import MAX_CE_VALUES

CODE_GROUP = "code_off"


def ranges(off: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated positions of the CSR rows `idx` of offsets `off`, and each row's length."""
    starts = off[idx].astype(np.int64)
    lens = (off[idx + 1] - off[idx]).astype(np.int64)
    total = int(lens.sum())
    shift = np.repeat(starts - (np.cumsum(lens) - lens), lens)
    return shift + np.arange(total, dtype=np.int64), lens


def within(lens: np.ndarray) -> np.ndarray:
    """0..len-1 for each run of `lens`, concatenated."""
    total = int(lens.sum())
    return np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)


def runs(starts: np.ndarray, lens: np.ndarray) -> list[tuple[int, int]]:
    """The ranges [start, start + len) in order as [begin, end) runs, adjacent ranges merged: concatenating
    them is one slice copy per run."""
    if len(starts) == 0:
        return []
    starts, ends = np.asarray(starts, np.int64), np.asarray(starts, np.int64) + np.asarray(lens, np.int64)
    brk = np.flatnonzero(starts[1:] != ends[:-1]) + 1
    first, last = np.r_[0, brk], np.r_[brk, len(starts)] - 1
    return list(zip(starts[first].tolist(), ends[last].tolist(), strict=True))


def copy_runs(dst: np.ndarray, src: np.ndarray, rs: list[tuple[int, int]]) -> int:
    """dst[:n] = the concatenation of src's runs; returns n."""
    pos = 0
    for a, b in rs:
        dst[pos : pos + b - a] = src[a:b]
        pos += b - a
    return pos


@intrinsic
def _copy_nonoverlapping(typingctx, dst, src, dst0, src0, n):
    """A contiguous copy lowered to memcpy: columns and batch buffers never overlap.

    Numba slice assignment allows aliasing and can allocate a temporary per slice; scalar loops over narrow
    integer columns can miss vectorisation. This gives each run the same libc copy as numpy without Python.
    """
    if dst.ndim != 1 or src.ndim != 1 or dst.layout != "C" or src.layout != "C" or dst.dtype != src.dtype:
        raise TypeError("copy needs flat contiguous arrays of the same dtype")

    def codegen(context, builder, sig, args):
        dest = context.make_array(sig.args[0])(context, builder, args[0])
        source = context.make_array(sig.args[1])(context, builder, args[1])
        cgutils.raw_memcpy(builder, builder.gep(dest.data, [args[2]]), builder.gep(source.data, [args[3]]),
                           args[4], dest.itemsize)
        return context.get_dummy_value()

    return types.void(dst, src, dst0, src0, n), codegen


@njit(cache=True, nogil=True)
def _copy_rows(dst, src, offsets, rows, width):
    """Copy CSR rows into a flat column without Python slices or an expanded gather index.

    Adjacent source rows become one run, including empty rows. `width` is the number of scalars per CSR
    entry; source and destination have the same dtype (mask columns use a uint64 destination view).
    """
    pos, i = 0, 0
    while i < len(rows):
        a, b = offsets[rows[i]], offsets[rows[i] + 1]
        i += 1
        while i < len(rows) and offsets[rows[i]] == b:
            b = offsets[rows[i] + 1]
            i += 1
        n = (b - a) * width
        _copy_nonoverlapping(dst, src, pos, a * width, n)
        pos += n


@njit(cache=True, nogil=True)
def _copy_packed_rows(dst, src, src_off, src_rows, dst_starts, width):
    """Copy in source order into the already-sized pack, preserving the caller's destination order."""
    i = 0
    while i < len(src_rows):
        a, b = src_off[src_rows[i]], src_off[src_rows[i] + 1]
        d = dst_starts[i]
        i += 1
        while i < len(src_rows) and src_off[src_rows[i]] == b and dst_starts[i] == d + b - a:
            b = src_off[src_rows[i] + 1]
            i += 1
        _copy_nonoverlapping(dst, src, d * width, a * width, (b - a) * width)


def first_unique(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values of `x` in order of first appearance, and each element's index among them."""
    u, first, inv = np.unique(x, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return u[order], rank[inv]


@njit(cache=True, nogil=True)
def _sort_formulas(formula_off, frag_off, mass, frag_formula):
    """Each molecule's formulas by mass (stable): returns the gather order over `mass`, and remaps
    `frag_formula` (indices within the molecule) in place. Offsets are relative to the arrays given."""
    order = np.empty(len(mass), np.int64)
    for i in range(len(formula_off) - 1):
        a, b = formula_off[i], formula_off[i + 1]
        o = np.argsort(mass[a:b], kind="mergesort")
        rank = np.empty(b - a, np.int64)
        for j in range(b - a):
            order[a + j] = a + o[j]
            rank[o[j]] = j
        for f in range(frag_off[i], frag_off[i + 1]):
            frag_formula[f] = rank[frag_formula[f]]
    return order


@njit(cache=True, nogil=True)
def _pair_codes(n_atoms, bond_off, bonds, bond_type, code_off, out):
    """Each molecule's (n, n) pair-code block, flattened into `out` at `code_off`: shortest-path category
    x N_BOND_CODES + bond code (`Collator`'s per-molecule block). Offsets are relative to the arrays given."""
    for i in range(len(n_atoms)):
        n = n_atoms[i]
        b = bonds[bond_off[i] : bond_off[i + 1]].astype(np.int64)
        spd = np.empty((n, n), np.int64)
        shortest_paths(n, b, spd)
        bt = np.zeros((n, n), np.int64)
        for e in range(len(b)):
            t = bond_type[bond_off[i] + e]
            bt[b[e, 0], b[e, 1]] = t
            bt[b[e, 1], b[e, 0]] = t
        o = code_off[i]
        for u in range(n):
            for w in range(n):
                out[o + u * n + w] = np.uint8(spd[u, w] * N_BOND_CODES + bt[u, w])


@dataclass(frozen=True)
class _Layout:
    """Where `refs` go in a packed store: each ref's source (`stores[src[i]]`, row `row[i]`), its entries a group and
    its status, and every group's offsets (from 0). Sources are grouped by object, so refs from one store must share
    one instance (each instance holds its own maps)."""

    stores: list
    src: np.ndarray
    row: np.ndarray
    sizes: dict
    offs: dict
    status: np.ndarray

    @classmethod
    def of(cls, refs: list[tuple[MolStore, int]]) -> _Layout:
        n = len(refs)
        stores, index = [], {}
        src = np.empty(n, np.int64)
        row = np.empty(n, np.int64)
        for i, (st, m) in enumerate(refs):
            k = index.setdefault(id(st), len(stores))
            if k == len(stores):
                stores.append(st)
            src[i], row[i] = k, m
        return cls.over(stores, src, row)

    @classmethod
    def over(cls, stores: list, src: np.ndarray, row: np.ndarray) -> _Layout:
        """Record i is row `row[i]` of `stores[src[i]]`."""
        n = len(row)
        sizes = {g: np.zeros(n, np.int64) for g in GROUPS if g is not None}
        status = np.zeros(n, np.int8)
        for k, st in enumerate(stores):
            sel = src == k
            r = row[sel]
            for g in list(sizes):
                if hasattr(st, "group_sizes"):
                    sizes[g][sel] = st.group_sizes(g, r)
                else:
                    off = getattr(st, g)
                    sizes[g][sel] = off[r + 1] - off[r]
            status[sel] = st.status[r]
        sizes[CODE_GROUP] = sizes["atom_off"] ** 2
        offs = {g: np.r_[0, np.cumsum(s)].astype(np.int64) for g, s in sizes.items()}
        return cls(stores, src, row, sizes, offs, status)

    def columns(self) -> dict[str, tuple[np.dtype, tuple, int]]:
        """Every column's (dtype, row shape, entries)."""
        out = {name: (np.dtype(dtype), shape, int(self.offs[g][-1]))
               for g, cols in GROUPS.items() if g is not None for name, (dtype, shape) in cols.items()}
        return out | {"code": (np.dtype(np.uint8), (), int(self.offs[CODE_GROUP][-1]))}


# Threads copying a pack's records: enough reads in flight for an NVMe drive at random 4 KiB pages, few enough that
# they cost nothing waiting (each mostly blocked in a page fault).
PACK_THREADS = 32


def pack_store(refs: list[tuple[MolStore, int]], out: Path, chunk: int = 8192, threads: int = PACK_THREADS, *,
               sort_formulas: bool = True) -> None:
    """Molecule i of the store at `out` is record `refs[i]` (a store and its row), formulas sorted by mass unless
    `sort_formulas` is false (then in the source's order, as the forward model's native batches read them)
    (`_pack_into`, on `threads` threads, which compute a computed store's records too). The requested row order is preserved; refs from one store must share one
    instance (`_Layout`)."""
    out.mkdir(parents=True, exist_ok=True)
    lay = _Layout.of(refs)
    for g, o in lay.offs.items():
        np.save(out / f"{g}.npy", o)
    np.save(out / "status.npy", lay.status)
    arrays = {name: np.lib.format.open_memmap(out / f"{name}.npy", "w+", dtype, (rows, *shape))
              for name, (dtype, shape, rows) in lay.columns().items()}
    _pack_into(arrays, lay, chunk, threads, sort_formulas=sort_formulas)
    for v in arrays.values():
        v.flush()
    meta = {"molecules": len(refs), "formulas_sorted_by_mass": sort_formulas}
    stores = {id(s): s for s, _ in refs}
    (out / SOURCE_ROWS).unlink(missing_ok=True)
    if len(stores) == 1 and (root := getattr(next(iter(stores.values())), "root", None)) is not None:
        np.save(out / SOURCE_ROWS, np.array([int(i) for _, i in refs], np.int64))
        meta |= _source_meta(root)
    (out / "packed.json").write_text(json.dumps(meta) + "\n")  # last: the commit point


# Each packed row's row of the store it was copied from (`source_of`): written by `pack_store` when every ref is of one
# store with a root, extended by `append_store` from that store, permuted by `permute_store`, dropped by any other
# writer. packed.json's "source" names the store (its resolved root) and "source_generation" its row numbers
# (`cache.generation_of`), which a rebuilt cache changes.
SOURCE_ROWS = "source_rows.npy"


def _source_meta(root: Path) -> dict:
    from casmi.cache import generation_of

    return {"source": str(Path(root).resolve()), "source_generation": generation_of(root)}


def source_of(path: Path) -> tuple[Path, str | None, np.ndarray] | None:
    """(the store, its row numbers' generation, each row's row of it) the packed store at `path` was copied from
    (`SOURCE_ROWS`); None where it does not say, or says it for other rows than it holds (an append that died
    before extending it)."""
    path = Path(path)
    meta = json.loads((path / "packed.json").read_text())
    if meta.get("source") is None or not (path / SOURCE_ROWS).is_file():
        return None
    rows = np.load(path / SOURCE_ROWS)
    if len(rows) != len(np.load(path / "status.npy", mmap_mode="r")):
        return None
    return Path(meta["source"]), meta.get("source_generation"), rows


def is_source(held: tuple | None, store: MolStore) -> bool:
    """Whether `held` (`source_of`'s) names `store`'s rows as they are: the same root, the same generation."""
    from casmi.cache import generation_of

    root = getattr(store, "root", None)
    return (held is not None and root is not None and held[0] == Path(root).resolve()
            and held[1] is not None and held[1] == generation_of(root))


def name_source(out: Path, store: MolStore, rows: np.ndarray) -> None:
    """Records that the packed store at `out` was copied from `store` (a cache with a root), its row i from row
    `rows[i]` (`source_of`): for a store packed before `pack_store` recorded it. Every row's graph arrays must equal
    its named row's (`same_graphs`), or nothing is written."""
    root = getattr(store, "root", None)
    packed = PackedStore(out)
    rows = np.asarray(rows, np.int64)
    if root is None or len(rows) != len(packed):
        raise ValueError(f"{out}: name a cache with a root and one row for each of its {len(packed)} rows")
    if bad := int((~same_graphs(packed, np.arange(len(rows)), store, rows)).sum()):
        raise ValueError(f"{out}: {bad} of its {len(rows)} rows are not the named rows' molecules")
    tmp = Path(out) / f".{SOURCE_ROWS}.tmp.npy"
    np.save(tmp, rows)
    tmp.replace(Path(out) / SOURCE_ROWS)
    _write_json(Path(out) / "packed.json", json.loads((Path(out) / "packed.json").read_text()) | _source_meta(root))


def _drop_source(out: Path) -> None:
    """`out` no longer says where its rows came from (`source_of`): packed.json first, so no reader trusts a stale
    file."""
    info = json.loads((out / "packed.json").read_text())
    if "source" in info or "source_generation" in info:
        _write_json(out / "packed.json", {k: v for k, v in info.items() if k not in ("source", "source_generation")})
    (out / SOURCE_ROWS).unlink(missing_ok=True)


TRANSFORMED = ("formulas", "formula_mass", "frag_formula", "code")  # the columns `_finish_block` writes
GROUP_OF = {name: g for g, cols in GROUPS.items() if g is not None for name in cols} | {"code": CODE_GROUP}


def _pack_into(arrays: dict[str, np.ndarray], lay: _Layout, chunk: int, threads: int = PACK_THREADS, *,
               sort_formulas: bool = True) -> None:
    """Writes `lay`'s records into `arrays` (every column, entry 0 on; room for at least the layout's). Per chunk,
    prefetch the source ranges, copy each column in source order into its destination slices, then sort the formulas
    by (molecule, mass) (unless `sort_formulas` is false) and write the pair codes.

    The copies run on `threads` threads (the copy releases the GIL), each over a run of the chunk's source rows:
    records drawn from a large store (the shared molecule cache) sit on pages scattered across it, each copy
    faulting them in a page at a time, so the threads are what keeps many reads in flight. The next chunk's records
    are asked for while this one's are copied. A store that computes its records (`MolStore.computed`, the shared
    one) computes each run's fragments and formulas straight into their destination (`MolStore.fill`, on the
    same threads, at most the job's CPU grant at once)."""
    groups = [g for g in GROUPS if g is not None]
    offs, src, row, n = lay.offs, lay.src, lay.row, len(lay.src)
    for g in groups:  # the copies and fills write at the layout's offsets, checking no bounds
        for name in GROUPS[g]:
            if len(arrays[name]) < offs[g][-1]:
                raise ValueError(f"{name} has room for {len(arrays[name])} entries; the layout needs {offs[g][-1]}")
    computing = threading.BoundedSemaphore(max(1, min(threads, grant())))

    def prepare(c0: int) -> list:
        """Chunk c0's (store, source rows, destination rows) in source order, their records asked for."""
        sources = []
        for k, st in enumerate(lay.stores):
            dst_rows = np.flatnonzero(src[c0:min(n, c0 + chunk)] == k)
            if len(dst_rows):
                src_rows = row[c0 + dst_rows]
                order = np.argsort(src_rows, kind="stable")
                src_rows, dst_rows = src_rows[order], dst_rows[order]
                if getattr(st, "computed", False):
                    st.read_ahead(src_rows, compute=False)  # its graph columns: `fill` computes into place
                else:
                    st.read_ahead(src_rows)
                sources.append((st, src_rows, dst_rows))
        return sources

    def fill(st, src_rows, part, at):
        with computing:
            st.fill(src_rows, part, at)

    with ThreadPoolExecutor(threads) as pool:
        upcoming = pool.submit(prepare, 0)
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            sources = upcoming.result()
            if c1 < n:  # the next chunk's records asked for while this one's are copied
                upcoming = pool.submit(prepare, c1)

            part, dst_off = {}, {}
            for g in groups:
                a, b = offs[g][c0], offs[g][c1]
                dst_off[g] = offs[g][c0:c1 + 1] - a
                for name, (dtype, shape) in GROUPS[g].items():
                    # Stage transformed columns so the output pages receive their final contents once.
                    part[name] = np.empty((int(b - a), *shape), dtype) if name in TRANSFORMED else \
                        np.asarray(arrays[name][a:b])
            tasks = []
            for st, src_rows, dst_rows in sources:
                computed = getattr(st, "computed", False) or getattr(st, "has_overlay", False)
                for run in np.array_split(np.arange(len(src_rows)), threads):
                    if not len(run):
                        continue
                    if computed:
                        at = {g: dst_off[g][dst_rows[run]] for g in ("frag_off", "formula_off")}
                        tasks.append(partial(fill, st, src_rows[run], part, at))
                    for g in groups:
                        for name, (_, shape) in GROUPS[g].items():
                            if computed and name in COMPUTED:
                                continue
                            width = int(np.prod(shape)) if shape else 1
                            tasks.append(partial(_copy_packed_rows, part[name].reshape(-1), getattr(st, name).reshape(-1),
                                                 getattr(st, g), src_rows[run], dst_off[g][dst_rows[run]], width))
            for _ in pool.map(lambda task: task(), tasks):  # disjoint destinations
                pass
            for name, x in _finish_block(part, lay, c0, c1, sort_formulas).items():
                arrays[name][offs[GROUP_OF[name]][c0]:offs[GROUP_OF[name]][c1]] = x


def layout_of(store: MolStore, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Each group's offsets (from 0, the pair codes' too) of `store`'s records at `rows` packed in this order: the
    room `gather_into` fills. Read from the store's offsets alone."""
    rows = np.asarray(rows, np.int64)
    return _Layout.over([store], np.zeros(len(rows), np.int64), rows).offs


def gather_into(store: MolStore, rows: np.ndarray, out: dict[str, np.ndarray], offs: dict[str, np.ndarray] | None = None,
                *, sort_formulas: bool = True, threads: int = 1) -> None:
    """Writes `store`'s records at `rows` (any order, repeats allowed) into `out` (every packed column, `GROUP_OF`'s
    names, in its dtype, room for at least `offs`' entries: a caller's buffers, pinned ones), packed as `pack_store`
    packs the same refs, byte for byte: formulas by (molecule, mass) unless `sort_formulas` is false, and the pair
    codes. `offs`: `layout_of(store, rows)`, which a caller holding it passes to spare recomputing. On `threads`
    threads in the calling process (a computed store's records about 0.2 ms each on one, `MolStore.fill`), so it is
    safe from any number of threads or processes; a caller's workers are its parallelism."""
    _refuse_compact_source(store)
    rows = np.asarray(rows, np.int64)
    lay = _Layout.over([store], np.zeros(len(rows), np.int64), rows)
    if offs is not None and any(not np.array_equal(offs[g], o) for g, o in lay.offs.items()):
        raise ValueError("offs are not these rows' layout (`layout_of`)")
    if len(rows):
        _pack_into(out, lay, len(rows), threads, sort_formulas=sort_formulas)


class GatheredStore:
    """A table's molecule records read straight from the molecule cache, never copied to disk: packed row i is row
    `rows[i]` of `store`, laid out as `pack_store` would pack the same refs (each group's offsets from 0, `layout_of`,
    read from the store's offsets alone) and gathered a batch at a time into the batch's own buffer (`gather`:
    `gather_into`, byte for byte `pack_store`'s), in whichever process collates the batch. What the collators,
    `Costs` and `ktrain.CostTables` read of a `PackedStore` (offsets, status, `read_ahead`), without its columns."""

    def __init__(self, store: MolStore, rows: np.ndarray, *, sort_formulas: bool = True):
        _refuse_compact_source(store)
        self.store, self.rows, self.sort_formulas = store, np.asarray(rows, np.int64), sort_formulas
        lay = _Layout.over([store], np.zeros(len(self.rows), np.int64), self.rows)
        for g, off in lay.offs.items():
            setattr(self, g, off)
        self.status = lay.status
        if store.computed and len(self.rows):
            # A computed store checks its canary and loads its compiled pass on the first record it computes: done
            # here, once, the forked collators (BatchRing workers) inherit the verdict and the loaded pass.
            next(store.records(self.rows[[int(self.rows.argmax())]]))

    def __len__(self) -> int:
        return len(self.rows)

    def gather(self, mols: np.ndarray, out: dict[str, np.ndarray]) -> None:
        """Molecules `mols`' records (packed rows, in this order) into `out` (`gather_into`'s: every packed column)."""
        gather_into(self.store, self.rows[np.asarray(mols, np.int64)], out, sort_formulas=self.sort_formulas)

    def read_ahead(self, mols: np.ndarray) -> None:
        self.store.read_ahead(self.rows[np.asarray(mols, np.int64)])

    def copy(self, mols: np.ndarray) -> dict[str, np.ndarray]:
        """Molecules `mols`' records (packed rows, in this order) gathered into arrays of their own: every packed
        column, each in its dtype and row shape (`gather_views`'), its offsets from 0 as `layout_of` lays them."""
        mols = np.asarray(mols, np.int64)
        offs = layout_of(self.store, self.rows[mols])
        out = {}
        for name, group in GROUP_OF.items():
            dtype, shape = (np.dtype(np.uint8), ()) if name == "code" else (np.dtype(COLUMNS[name][0]), COLUMNS[name][1])
            out[name] = np.empty((int(offs[group][-1]), *shape), dtype)
        self.gather(mols, out)
        return out


def gather_views(views: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A batch's record fields (`RaggedShape.fields`' names of every packed column) as `gather_into`'s `out`: each
    viewed in its column's dtype and row shape (the batch's own dtype may be another of the same width, as the
    masks' int64 for the column's uint64)."""
    out = {}
    for name in GROUP_OF:
        dtype, shape = (np.dtype(np.uint8), ()) if name == "code" else (np.dtype(COLUMNS[name][0]), COLUMNS[name][1])
        out[name] = views[name].reshape(-1).view(dtype).reshape(-1, *shape)
    return out


def _finish_block(part: dict[str, np.ndarray], lay: _Layout, c0: int, c1: int,
                  sort_formulas: bool = True) -> dict[str, np.ndarray]:
    """Records c0:c1's packed columns that are not copies of the source's (`TRANSFORMED`), from `part`, their
    copied columns: formulas by (molecule, mass), stable, with the fragments' formula indices following (or as the
    source holds them, `sort_formulas` false), and the pair codes."""
    offs = lay.offs
    frag_formula = np.array(part["frag_formula"])
    order = (_sort_formulas(offs["formula_off"][c0 : c1 + 1] - offs["formula_off"][c0],
                            offs["frag_off"][c0 : c1 + 1] - offs["frag_off"][c0], part["formula_mass"], frag_formula)
             if sort_formulas else slice(None))
    code = np.empty(int(offs[CODE_GROUP][c1] - offs[CODE_GROUP][c0]), np.uint8)
    _pair_codes(lay.sizes["atom_off"][c0:c1], offs["bond_off"][c0 : c1 + 1] - offs["bond_off"][c0],
                part["bonds"], part["bond_feat"][:, 0].astype(np.int64), offs[CODE_GROUP][c0:c1] - offs[CODE_GROUP][c0],
                code)
    return {"formulas": part["formulas"][order], "formula_mass": part["formula_mass"][order],
            "frag_formula": frag_formula, "code": code}


def _npy_header(f, more: int) -> tuple[tuple, np.dtype, int, bytes]:
    """Of the open version 1.0 .npy `f`: its shape, dtype, data offset, and its header rewritten for `more` rows.
    numpy pads a header so the first dimension can grow without moving the data
    (`numpy.lib.format.GROWTH_AXIS_MAX_DIGITS`); a header without that room raises rather than rewrite the file."""
    from numpy.lib import format as npf

    f.seek(0)
    assert npf.read_magic(f) == (1, 0), f"{f.name}: not a version 1.0 .npy"
    shape, fortran, dtype = npf.read_array_header_1_0(f)
    start = f.tell()
    assert not fortran, f"{f.name}: Fortran order"
    header = io.BytesIO()
    npf.write_array_header_1_0(header, {"descr": npf.dtype_to_descr(dtype), "fortran_order": False,
                                        "shape": (shape[0] + more, *shape[1:])})
    if header.tell() != start:
        raise ValueError(f"{f.name}: its header has no room for {more} more rows")
    return shape, dtype, start, header.getvalue()


def _grow_npy(path: Path, extra: np.ndarray) -> None:
    """Appends `extra` along the first axis of the .npy at `path`, in place: its bytes at the end, synced, then the
    header's first dimension rewritten."""
    with open(path, "r+b") as f:
        shape, dtype, start, header = _npy_header(f, len(extra))
        assert dtype == extra.dtype and shape[1:] == extra.shape[1:], f"{path}: another layout"
        assert f.seek(0, io.SEEK_END) == start + int(np.prod(shape)) * dtype.itemsize, f"{path}: truncated"
        f.write(np.ascontiguousarray(extra).data)
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        f.write(header)  # the magic string, the header's length, the header: the commit, durable before the next
        f.flush()
        os.fsync(f.fileno())


def _open_tail(path: Path, rows: int) -> tuple[int, bytes]:
    """Room for `rows` more rows at the end of the .npy at `path`: the byte offset where they start, and the header
    that will claim them. The file grows (sparse) past its header's rows, which `roll_back` cuts while that header is
    unwritten."""
    with open(path, "r+b") as f:
        shape, dtype, start, header = _npy_header(f, rows)
        row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        end = start + shape[0] * row_bytes
        assert f.seek(0, io.SEEK_END) == end, f"{path}: not at its header's rows (roll back first)"
        f.truncate(end + rows * row_bytes)
    return end, header


# Threads appending a pack's blocks (`append_store`, `append_records`) or moving its columns (`permute_store`), and the
# largest read a thread makes of a column file (`permute_store`): large concurrent requests read compressed btrfs at
# ~3 GiB/s logical (lead's measurement, 16-24 threads, 8 MB preads; `os.preadv` and the compiled copies release the GIL).
GATHER_THREADS = 16
GATHER_REQUEST = 16 << 20
GATHER_BLOCK = 16 << 20  # record bytes a block holds, every column: memory is threads x ~6 x this


@njit(cache=True, nogil=True)
def _scatter(dst, buf, src_pos, lens, dst_pos):
    """Copies buf[src_pos[i]:src_pos[i] + lens[i]] to dst[dst_pos[i]:] for each i (bytes)."""
    for i in range(len(lens)):
        _copy_nonoverlapping(dst, buf, dst_pos[i], src_pos[i], lens[i])


def _pwrite(fd: int, buf: np.ndarray, offset: int) -> None:
    view, done = memoryview(np.ascontiguousarray(buf).reshape(-1).view(np.uint8)), 0
    while done < len(view):
        done += os.pwrite(fd, view[done:], offset + done)


@dataclass
class Records:
    """Records held in memory as a `MolStore` holds them: every column's entries back to back, each group's row
    offsets, and status. `append_records`' source; `casmi.structure.featurise.records` yields the chunks it is made of."""

    values: dict[str, np.ndarray]
    offsets: dict[str, np.ndarray]

    @classmethod
    def of(cls, chunks: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]) -> Records:
        """The records of `chunks` in order, each (columns, each group's row lengths) as `molstore._record_columns`
        returns them."""
        values = {name: np.concatenate([c[name] for c, _ in chunks]) for name in chunks[0][0]}
        offsets = {g: np.r_[0, np.cumsum(np.concatenate([n[g] for _, n in chunks]))].astype(np.int64) for g in chunks[0][1]}
        return cls(values, offsets)

    def __len__(self) -> int:
        return len(self.values["status"])

    def __getattr__(self, name: str) -> np.ndarray:  # a group's offsets, or status: what `_Layout.over` reads
        try:
            return self.offsets[name] if name in self.offsets else self.values[name]
        except KeyError:
            raise AttributeError(name) from None

    def __call__(self, c0: int, c1: int) -> dict[str, np.ndarray]:
        """Records c0:c1's copied columns: slices, as the records are already in order."""
        return {name: self.values[name][self.offsets[g][c0]:self.offsets[g][c1]]
                for g, cols in GROUPS.items() if g is not None for name in cols}

    @property
    def nbytes(self) -> int:
        return sum(v.nbytes for v in self.values.values())


def _blocks(lay: _Layout, size: int) -> list[tuple[int, int]]:
    """Consecutive record ranges each holding about `size` source bytes (one record at least)."""
    per = np.zeros(len(lay.row), np.int64)
    for g, cols in GROUPS.items():
        if g is not None:
            per += lay.sizes[g] * sum(np.dtype(d).itemsize * int(np.prod(sh, dtype=np.int64)) for d, sh in cols.values())
    edges = np.unique(np.r_[0, np.searchsorted(np.cumsum(per), np.arange(size, per.sum(), size), "right"), len(per)])
    return list(zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True))


def _fit_npy(path: Path, rows: int) -> None:
    """Cuts the .npy at `path` back to its first `rows` rows (at most its header's), bytes past them included: what
    an append that died part way left."""
    from numpy.lib import format as npf

    with open(path, "r+b") as f:
        npf.read_magic(f)
        shape, fortran, dtype = npf.read_array_header_1_0(f)
        start = f.tell()
        assert rows <= shape[0], f"{path}: {shape[0]} rows, fewer than the {rows} the store holds"
        size = start + rows * int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        if rows == shape[0] and f.seek(0, io.SEEK_END) == size:
            return
        header = io.BytesIO()
        npf.write_array_header_1_0(header, {"descr": npf.dtype_to_descr(dtype), "fortran_order": fortran,
                                            "shape": (rows, *shape[1:])})
        assert header.tell() == start
        f.seek(0)
        f.write(header.getvalue())
        f.truncate(size)
        f.flush()
        os.fsync(f.fileno())


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj) + "\n")
    tmp.replace(path)


def _refuse_compact(path: Path) -> None:
    """Raises unless the packed store at `path` holds the full columns: the writers in place (`append_store`,
    `append_records`, `roll_back`) and `permute_store` work on them file by file, and a compact store
    (`compact_store`) has others."""
    if json.loads((Path(path) / "packed.json").read_text()).get("compact"):
        raise ValueError(f"{path} is a compact store: append to, or permute, the full store it was compacted from")


def _refuse_compact_source(store: MolStore) -> None:
    """Raises for a compact packed store (`compact_store`) as a source of full records (`append_store`,
    `gather_into`): its columns are another layout's. Before anything is written."""
    if getattr(store, "part", None) is not None:
        raise ValueError(f"{store.path} is a compact store: append from, or gather from, the full store it was "
                         "compacted from")


def roll_back(out: Path) -> int:
    """Returns the packed store at `out` to the rows its status holds (`append_store` grows status last: the
    commit point), cutting every column and offset array an append that died part way grew past them; returns
    that row count. A consistent store is left as it is."""
    _refuse_compact(out)
    n = len(np.load(out / "status.npy", mmap_mode="r"))
    _fit_npy(out / "status.npy", n)
    columns = {g: list(cols) for g, cols in GROUPS.items() if g is not None} | {CODE_GROUP: ["code"]}
    for g, cols in columns.items():
        _fit_npy(out / f"{g}.npy", n + 1)
        total = int(np.load(out / f"{g}.npy", mmap_mode="r")[n])
        for name in cols:
            _fit_npy(out / f"{name}.npy", total)
    info = json.loads((out / "packed.json").read_text())
    if info.get("molecules") != n:
        _write_json(out / "packed.json", info | {"molecules": n})
    return n


def _append(out: Path, lay: _Layout, part: Callable[[int, int], dict[str, np.ndarray]], threads: int,
            block: int) -> np.ndarray:
    """Appends `lay`'s records to the packed store at `out`, in place, as rows `len(out)` on: each block's copied
    columns from `part(c0, c1)`, the transformed ones finished (`_finish_block`), every column written into room
    grown at the end of its file (`_open_tail`), on `threads` threads. Synced, the columns' headers claim it, then
    the molecule-level arrays (offsets shifted by `out`'s totals, then status) grow. Status is the commit point, and
    an append that died before it is rolled back first (`roll_back`). Returns the rows appended. A store packed
    with its formulas in the source's order (`pack_store`'s `sort_formulas`) is refused: appends sort them."""
    if not json.loads((out / "packed.json").read_text())["formulas_sorted_by_mass"]:
        raise ValueError(f"{out}: its formulas are in the source's order; appends pack them sorted by mass")
    n = roll_back(out)
    tails = {name: _open_tail(out / f"{name}.npy", r) for name, (_, _, r) in lay.columns().items()}
    files = {name: os.open(out / f"{name}.npy", os.O_RDWR) for name in tails}

    def write(c0: int, c1: int) -> None:
        cols = part(c0, c1)
        cols |= _finish_block(cols, lay, c0, c1)
        for name, x in cols.items():
            fd, base = files[name], tails[name][0]
            at = base + int(lay.offs[GROUP_OF[name]][c0]) * x.itemsize * int(np.prod(x.shape[1:], dtype=np.int64))
            _pwrite(fd, x, at)
            os.posix_fadvise(fd, at, x.nbytes, os.POSIX_FADV_DONTNEED)  # starts its writeback; clean pages go later

    try:
        with ThreadPoolExecutor(threads) as pool:
            for f in [pool.submit(write, c0, c1) for c0, c1 in _blocks(lay, block)]:
                f.result()
        for name, (_, header) in tails.items():
            os.fsync(files[name])  # the rows' bytes durable before the header claims them
            os.pwrite(files[name], header, 0)
            os.fsync(files[name])
    finally:
        for fd in files.values():
            os.close(fd)
    for g, o in lay.offs.items():
        base = np.load(out / f"{g}.npy", mmap_mode="r")[-1]
        _grow_npy(out / f"{g}.npy", o[1:] + base)
    _grow_npy(out / "status.npy", lay.status)
    _write_json(out / "packed.json", json.loads((out / "packed.json").read_text()) | {"molecules": n + len(lay.row)})
    return np.arange(n, n + len(lay.row))


def append_store(out: Path, store: MolStore, rows: np.ndarray, threads: int = GATHER_THREADS,
                 block: int = GATHER_BLOCK, log=None) -> np.ndarray:
    """Appends rows `rows` of `store` to the packed store at `out` (`_append`: in place, as rows `len(out)` on, in
    their order), and returns those rows: packed as `pack_store` packs (formulas by mass, pair codes), each block's
    records from `MolStore.records` (computed on the job's CPU grant from the shared store's graph columns, or
    copied from a store that holds them). Rows already in the store keep their ids and bytes, so every count and plan
    over them stays valid. One appender at a time (the caller locks); a reader opened before an append keeps its view
    of the rows it had. `log`: given the tallies (records, bytes, seconds)."""
    t0 = time.monotonic()
    _refuse_compact(out)
    _refuse_compact_source(store)
    rows = np.asarray(rows, np.int64)
    lay = _Layout.over([store], np.zeros(len(rows), np.int64), rows)
    made = [0]
    # Blocks run on `threads` threads at once (their reads in flight together); at most the grant's worth compute at
    # once, sharing it rather than each taking all of it.
    computing = max(1, min(threads, len(_blocks(lay, block)), grant()))
    per, gate = max(1, grant() // computing), threading.BoundedSemaphore(computing)

    def part(c0: int, c1: int) -> dict[str, np.ndarray]:
        if store.computed:  # the block's graph columns asked for before it waits its turn to compute
            store.read_ahead(rows[c0:c1], compute=False)
        with gate if store.computed else contextlib.nullcontext():
            values, _ = next(store.records(rows[c0:c1], per, chunk=c1 - c0))
        made[0] += sum(v.nbytes for v in values.values())
        return {name: values[name] for name in GROUP_OF if name != "code"}

    held = source_of(out)
    before = len(np.load(out / "status.npy", mmap_mode="r"))
    out_rows = _append(out, lay, part, threads, block)
    if is_source(held, store) and len(held[2]) == before:
        tmp = out / f".{SOURCE_ROWS}.tmp.npy"
        np.save(tmp, np.r_[held[2], rows])
        tmp.replace(out / SOURCE_ROWS)
    else:
        _drop_source(out)
    if log is not None:
        log({"records": len(rows), "bytes": made[0], "seconds": time.monotonic() - t0})
    return out_rows


APPEND_BATCH = 1 << 28  # record bytes `append_records` holds before committing them


def append_records(out: Path, chunks: Iterable[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
                   batch: int = APPEND_BATCH, threads: int = 4, block: int = GATHER_BLOCK, log=None) -> np.ndarray:
    """Appends records made in memory to the packed store at `out` (`_append`), in order, as rows `len(out)` on, and
    returns those rows: `chunks` as `casmi.structure.featurise.records` yields them, committed every `batch` bytes or so (an append
    that dies keeps the batches committed before it). Packed as `append_store` packs the same records, byte for byte.
    `log`: given the tallies (records, bytes, batches, seconds)."""
    t0 = time.monotonic()
    _refuse_compact(out)
    _drop_source(out)  # records made in memory: no store row to name
    first = len(np.load(out / "status.npy", mmap_mode="r"))
    held, size, batches, written = [], 0, 0, 0

    def commit() -> None:
        nonlocal size, batches, written
        recs = Records.of(held)
        _append(out, _Layout.over([recs], np.zeros(len(recs), np.int64), np.arange(len(recs))), recs, threads, block)
        held.clear()
        size, batches, written = 0, batches + 1, written + recs.nbytes

    for chunk in chunks:
        held.append(chunk)
        size += sum(v.nbytes for v in chunk[0].values())
        if size >= batch:
            commit()
    if held:
        commit()
    n = len(np.load(out / "status.npy", mmap_mode="r"))
    if log is not None:
        log({"records": n - first, "bytes": written, "batches": batches, "seconds": time.monotonic() - t0})
    return np.arange(first, n)


# The permutation (`permute_store`). A store's rows reordered by random reads would decompress a whole 128 KB zstd
# extent per small range (each read of compressed btrfs decompresses its whole extent), so it moves them as an external sort: one sweep of the source in row
# order, each row's bytes appended to the bucket file of the destination window it lands in, then each window read
# whole from its bucket and written in place in one piece. Every read and write is sequential and large; memory is
# about two of a column's share of a chunk or a window, plus what the page cache holds unwritten: each placed piece is
# synced before its pages are dropped (job "omniscale-reorder", 2026-11-21: at 4 and 2 GiB, 4.3 GiB anonymous under a
# 6 GiB cap, a placing pwrite failed with EIO, the store's bytes all readable after). Buckets are transient, so they
# are written uncompressed where the filesystem compresses.
PERMUTE_CHUNK = 1 << 30  # source bytes, every column, a sweep step reads
PERMUTE_WINDOW = 1 << 30  # destination bytes, every column, a bucket holds


def _columns_of() -> list[tuple[str, str, int]]:
    """Every column as (name, its offset group, bytes an entry), `code` included."""
    out = [(name, g, np.dtype(dtype).itemsize * int(np.prod(shape, dtype=np.int64)))
           for g, cols in GROUPS.items() if g is not None for name, (dtype, shape) in cols.items()]
    return [*out, ("code", CODE_GROUP, 1)]


def _data_start(path: Path) -> int:
    """The byte offset of entry 0 of the version 1.0 .npy at `path`."""
    from numpy.lib import format as npf

    with open(path, "rb") as f:
        assert npf.read_magic(f) == (1, 0), f"{path}: not a version 1.0 .npy"
        npf.read_array_header_1_0(f)
        return f.tell()


def _cuts(per: np.ndarray, size: int) -> list[tuple[int, int]]:
    """Consecutive ranges of `per`'s entries each summing to about `size` (one entry at least)."""
    edges = np.unique(np.r_[0, np.searchsorted(np.cumsum(per), np.arange(size, per.sum(), size), "right"), len(per)])
    return list(zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True))


def _read_into(pool, fd: int, buf: np.ndarray, offset: int, request: int) -> None:
    """buf = the file's bytes from `offset` on, read as concurrent requests of at most `request` bytes."""
    for f in [pool.submit(pread_into, fd, buf[a : a + request], offset + a) for a in range(0, len(buf), request)]:
        f.result()


def rows_id(path: Path) -> str | None:
    """The packed store at `path`'s rows id: set by each `permute_store` (None for a store never permuted). A table or
    count built over row ids records it, and is stale once it differs."""
    return json.loads((Path(path) / "packed.json").read_text()).get("rows_id")


def _open_each(stack: ExitStack, paths: dict, flags: int) -> dict:
    """Each of `paths` opened (os.open) with `flags`, closed when `stack` unwinds, however far the opening got."""
    fds = {}
    for name, path in paths.items():
        fds[name] = os.open(path, flags)
        stack.callback(os.close, fds[name])
    return fds


def permute_store(src: Path, out: Path, order: np.ndarray, first: int = 0, chunk: int = PERMUTE_CHUNK,
                  window: int = PERMUTE_WINDOW, threads: int = GATHER_THREADS, request: int = GATHER_REQUEST,
                  log=None) -> None:
    """The packed store at `src` with its rows reordered, at `out` (which must not exist): row j of `out` is row
    `order[j]` of `src`, byte for byte (records are row-local: formula order and pair codes move with their row).
    Rows before `first` stay where they are (`order[:first]` must be them), so the copy shares their extents with
    `src` (a reflink copy where the filesystem has one) and only the rest are rewritten, by an external sort (the
    note above): bucket files under `out`'s partial directory, removed as they are read. Built at `<out>.partial`
    and renamed into place once synced; its packed.json gets a new "rows_id", so what was built over `src`'s row
    ids can tell (`rows_id`). `log`: given each phase's tallies (bytes, seconds)."""
    import shutil
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.monotonic()
    src, out = Path(src), Path(out)
    _refuse_compact(src)
    n = len(np.load(src / "status.npy", mmap_mode="r"))
    order = np.asarray(order, np.int64)
    if len(order) != n or not (np.sort(order) == np.arange(n)).all():
        raise ValueError(f"order is not a permutation of {src}'s {n} rows")
    if not (order[:first] == np.arange(first)).all():
        raise ValueError(f"order moves rows before {first}")
    assert not out.exists(), out
    part = out.with_name(out.name + ".partial")
    shutil.rmtree(part, ignore_errors=True)
    disk.clone(src, part, fallback=True)
    buckets = part / ".buckets"
    buckets.mkdir()
    subprocess.run(["chattr", "+m", buckets], capture_output=True)  # no compression (btrfs); elsewhere a no-op
    cols = _columns_of()
    offs = {g: np.load(src / f"{g}.npy") for g in dict.fromkeys(g for _, g, _ in cols)}
    new_offs = {g: np.r_[0, np.cumsum(np.diff(o)[order])].astype(o.dtype) for g, o in offs.items()}
    tail = np.arange(first, n)
    inv = np.empty(n, np.int64)
    inv[order] = np.arange(n)
    per_dst = np.zeros(n - first, np.int64)
    per_src = np.zeros(n - first, np.int64)
    for _, g, eb in cols:
        per_dst += np.diff(new_offs[g])[first:] * eb
        per_src += np.diff(offs[g])[first:] * eb
    wins = _cuts(per_dst, window)
    win_of_dst = np.repeat(np.arange(len(wins)), [b - a for a, b in wins])
    win_of_src = win_of_dst[inv[tail] - first]  # each source tail row's window
    starts = {name: _data_start(src / f"{name}.npy") for name, _, _ in cols}
    swept = written = 0
    with ThreadPoolExecutor(threads) as pool:
        with ExitStack() as stack:
            fds = _open_each(stack, {name: src / f"{name}.npy" for name, _, _ in cols}, os.O_RDONLY)
            for c0, c1 in _cuts(per_src, chunk):
                r0, r1 = first + c0, first + c1
                w = win_of_src[c0:c1]
                by_win = np.argsort(w, kind="stable")  # the chunk's rows by window, source order within one
                ws, cut = np.unique(w[by_win], return_index=True)
                cut = np.r_[cut, len(by_win)]
                for name, g, eb in cols:
                    o = offs[g]
                    lo, hi = int(o[r0]), int(o[r1])
                    if hi == lo:
                        continue
                    buf = np.empty((hi - lo) * eb, np.uint8)
                    _read_into(pool, fds[name], buf, starts[name] + lo * eb, request)
                    os.posix_fadvise(fds[name], starts[name] + lo * eb, len(buf), os.POSIX_FADV_DONTNEED)
                    rows = r0 + by_win
                    lens = (o[rows + 1] - o[rows]) * eb
                    staged = np.empty(len(buf), np.uint8)
                    _scatter(staged, buf, (o[rows] - lo) * eb, lens, np.r_[0, np.cumsum(lens)[:-1]])
                    at = np.r_[0, np.cumsum(lens)]
                    for k, win in enumerate(ws.tolist()):
                        a, b = int(at[cut[k]]), int(at[cut[k + 1]])
                        if b > a:
                            with open(buckets / f"{win}.{name}", "ab") as f:
                                f.write(staged[a:b].data)
                    swept += len(buf)
        t1 = time.monotonic()
        with ExitStack() as stack:
            fds = _open_each(stack, {name: part / f"{name}.npy" for name, _, _ in cols}, os.O_RDWR)
            for win, (j0, j1) in enumerate(wins):
                d0, d1 = first + j0, first + j1
                srcs = np.sort(order[d0:d1])  # the bucket's rows: the window's, in source order
                for name, g, eb in cols:
                    o, no = offs[g], new_offs[g]
                    lo, hi = int(no[d0]), int(no[d1])
                    if hi == lo:
                        continue
                    path = buckets / f"{win}.{name}"
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        buf = np.empty((hi - lo) * eb, np.uint8)
                        _read_into(pool, fd, buf, 0, request)
                    finally:
                        os.close(fd)
                    lens = (o[srcs + 1] - o[srcs]) * eb
                    placed = np.empty_like(buf)
                    _scatter(placed, buf, np.r_[0, np.cumsum(lens)[:-1]], lens, (no[inv[srcs]] - lo) * eb)
                    _pwrite(fds[name], placed, starts[name] + lo * eb)
                    os.fdatasync(fds[name])  # dirty pages are not dropped: written first, they are
                    os.posix_fadvise(fds[name], starts[name] + lo * eb, len(placed), os.POSIX_FADV_DONTNEED)
                    path.unlink()
                    written += len(placed)
            for fd in fds.values():
                os.fsync(fd)
    buckets.rmdir()
    for g, o in new_offs.items():
        np.save(part / f"{g}.npy", o)
    np.save(part / "status.npy", np.load(src / "status.npy")[order])
    info = json.loads((src / "packed.json").read_text()) | {"rows_id": uuid.uuid4().hex}
    synced = [*(part / f"{g}.npy" for g in new_offs), part / "status.npy"]
    if (held := source_of(src)) is not None:
        np.save(part / SOURCE_ROWS, held[2][order])
        synced.append(part / SOURCE_ROWS)
    else:
        info.pop("source", None)
        info.pop("source_generation", None)
        (part / SOURCE_ROWS).unlink(missing_ok=True)
    _write_json(part / "packed.json", info)
    for f in [*synced, part / "packed.json"]:
        with open(f, "rb") as h:
            os.fsync(h.fileno())
    part.rename(out)
    if log is not None:
        log({"rows": n - first, "swept_bytes": swept, "written_bytes": written, "sweep_seconds": t1 - t0,
             "seconds": time.monotonic() - t0})


@njit(cache=True, nogil=True)
def _fnv(h, data, a, b):
    for k in range(a, b):
        h = (h ^ np.uint64(data[k])) * np.uint64(0x100000001B3)
    return h


@njit(cache=True, nogil=True)
def _graph_digests(atom_off, atoms, na, bond_off, bonds, nb, bond_feat, nf, rows, out):
    """FNV-1a over each row's atom count, bond count and graph bytes (columns as flat bytes, `n*` bytes an entry)."""
    for j in range(len(rows)):
        i = rows[j]
        a0, a1, b0, b1 = atom_off[i], atom_off[i + 1], bond_off[i], bond_off[i + 1]
        h = (np.uint64(0xCBF29CE484222325) ^ np.uint64(a1 - a0)) * np.uint64(0x100000001B3)
        h = (h ^ np.uint64(b1 - b0)) * np.uint64(0x100000001B3)
        h = _fnv(h, atoms, a0 * na, a1 * na)
        h = _fnv(h, bonds, b0 * nb, b1 * nb)
        out[j] = _fnv(h, bond_feat, b0 * nf, b1 * nf)


@njit(cache=True, nogil=True)
def _equal_bytes(x, x0, y, y0, n):
    for k in range(n):  # noqa: SIM110  (numba compiles the loop, not `all` of a generator)
        if x[x0 + k] != y[y0 + k]:
            return False
    return True


@njit(cache=True, nogil=True)
def _same_graphs(a_atom_off, a_atoms, na, a_bond_off, a_bonds, nb, a_feat, nf, b_atom_off, b_atoms, _na, b_bond_off,
                 b_bonds, _nb, b_feat, _nf, i, j, out):
    """Per k, whether row i[k] of a and row j[k] of b hold equal graph bytes (both stores' entry widths alike)."""
    for k in range(len(i)):
        p, q = i[k], j[k]
        n, m = a_atom_off[p + 1] - a_atom_off[p], a_bond_off[p + 1] - a_bond_off[p]
        out[k] = (n == b_atom_off[q + 1] - b_atom_off[q] and m == b_bond_off[q + 1] - b_bond_off[q]
                  and _equal_bytes(a_atoms, a_atom_off[p] * na, b_atoms, b_atom_off[q] * na, n * na)
                  and _equal_bytes(a_bonds, a_bond_off[p] * nb, b_bonds, b_bond_off[q] * nb, m * nb)
                  and _equal_bytes(a_feat, a_bond_off[p] * nf, b_feat, b_bond_off[q] * nf, m * nf))


def _graph_columns(store: MolStore) -> tuple[np.ndarray, ...]:
    """Per graph column its offsets, its entries as flat bytes (a view) and its bytes an entry."""
    def flat(x):
        x = np.asarray(x)
        return x.reshape(-1).view(np.uint8), x.itemsize * int(np.prod(x.shape[1:]))

    return store.atom_off, *flat(store.atom_feat), store.bond_off, *flat(store.bonds), *flat(store.bond_feat)


def graph_digests(store: MolStore, rows: np.ndarray) -> np.ndarray:
    """A 64-bit FNV-1a digest of each row's graph arrays as stored (atom_feat, bonds, bond_feat, in their atom and
    bond order): equal graphs, equal digests; `same_graphs` tells a collision apart."""
    out = np.empty(len(rows), np.uint64)
    _graph_digests(*_graph_columns(store), np.asarray(rows, np.int64), out)
    return out


def same_graphs(a: MolStore, i: np.ndarray, b: MolStore, j: np.ndarray) -> np.ndarray:
    """Whether row i[k] of `a` and row j[k] of `b` hold equal graph arrays, per k."""
    out = np.empty(len(i), np.bool_)
    _same_graphs(*_graph_columns(a), *_graph_columns(b), np.asarray(i, np.int64), np.asarray(j, np.int64), out)
    return out


def source_rows(packed: MolStore, source: MolStore, n_source: int, chunk: int = 1 << 20) -> tuple[np.ndarray, np.ndarray]:
    """The rows of `source` (of its first `n_source`) each molecule of a store of copied records (`pack_store`) may
    have been copied from: every source row whose graph arrays equal its own, as CSR (offsets, rows ascending).
    Packing copies a record's graph arrays verbatim, so its own source row is among them; any other is a record
    the arrays cannot tell from it (a stereoisomer drawn in the same atom order, say). One pass over the source's
    graph columns, read in order."""
    digest = np.empty(n_source, np.uint64)
    for c0 in range(0, n_source, chunk):
        digest[c0 : c0 + chunk] = graph_digests(source, np.arange(c0, min(n_source, c0 + chunk)))
    order = np.argsort(digest, kind="stable")
    digest = digest[order]
    mine = graph_digests(packed, np.arange(len(packed)))
    lo, hi = np.searchsorted(digest, mine, "left"), np.searchsorted(digest, mine, "right")
    n = hi - lo
    p = np.repeat(np.arange(len(packed)), n)
    s = order[np.repeat(lo - (np.cumsum(n) - n), n) + np.arange(int(n.sum()))]
    keep = same_graphs(packed, p, source, s)
    p, s = p[keep], s[keep]
    return np.r_[0, np.cumsum(np.bincount(p, minlength=len(packed)))].astype(np.int64), s


class PackedStore(MolStore):
    """A `pack_store` directory: a `MolStore` whose formulas are sorted by mass, plus `code` / `code_off` (which
    `read_ahead` reads too).

    Compacted (`compact_store`), the directory is also a `casmi.fragpart` part holding the fragments and formulas
    (`part`; None for a store of the full columns): no `frag_hi` but the wide molecules' high words, no `frag_cuts`
    (each fragment's cut bonds count them), and formulas, cut bonds and fragment formulas in the narrowest dtypes
    that hold them. The full columns it no longer holds (`COMPACTED`) are not attributes, so a reader that reads them
    directly fails on the name rather than reading a narrower dtype; readers go through `column_copies` (the
    collators), `fragments`, `formula_table` and `formula_counts`, byte for byte (in values) the full store's."""

    def __init__(self, path: Path, *, sort_formulas: bool = True):
        path = Path(path)
        meta = json.loads((path / "packed.json").read_text())
        if meta["formulas_sorted_by_mass"] != sort_formulas:
            raise ValueError(f"{path}: the packed store uses a different formula order")
        self.path = path
        if not meta.get("compact"):
            super().__init__(path)
            self.part = None
        else:
            part = fragpart.Part(path)
            if not part.keeps_cut_bonds or part.layout.formulas is None:
                raise ValueError(f"{path}: a packed store's fragment part keeps cut bonds and formulas ({part.layout})")
            if part.producer.max_cuts != MAX_K:
                raise ValueError(f"{path}: its fragments go to {part.producer.max_cuts} cuts, a packed store's {MAX_K}")
            self._mapped = {n: np.load(path / f"{n}.npy", mmap_mode="r") for n in COMPACT_KEPT}
            for name, array in self._mapped.items():
                setattr(self, name, np.asarray(array))
            if len(part) != len(self.status):
                raise ValueError(f"{path}: its fragment part holds {len(part)} molecules, the store {len(self.status)}")
            self.part, self.frag_off, self.formula_off = part, part.f_off, part.formula_off
            self.frag_lo, self.formula_mass = part.f_lo, part.formula_mass  # held as the full store holds them
            self._random = False
        self._mapped["code"] = np.load(path / "code.npy", mmap_mode="r")
        self.code = np.asarray(self._mapped["code"])
        self.code_off = np.load(path / f"{CODE_GROUP}.npy")

    def __getattr__(self, name):  # only for names not set: a compact store's full columns
        if name in COMPACTED and self.__dict__.get("part") is not None:  # the columns of other dtypes
            raise AttributeError(f"{self.__dict__['path']} is a compact store: it holds no {name} column; read it "
                                 "through column_copies, fragments or formula_table")
        raise AttributeError(name)

    def _record_columns(self) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.part is None:
            columns = super()._record_columns()
        else:
            p = self.part
            columns = [(self._mapped[name], getattr(self, group)) for group, names in KEPT_GROUPS.items() for name in names]
            columns += [(p.mapped[name], p.f_off) for name in ("f_lo", "f_cut_bonds", "frag_formula")]
            columns += [(p.mapped[name], p.formula_off) for name in ("formulas", "formula_mass")]
        return [*columns, (self._mapped["code"], self.code_off)]

    def read_ahead(self, mols: np.ndarray) -> None:
        super().read_ahead(mols)
        if self.part is not None:  # the high words: wide molecules' rows of f_hi
            p, mols = self.part, np.unique(mols)
            h = p.f_hi_off[mols]
            wide = h != fragpart.NARROW
            if wide.any():
                n = p.f_off[mols[wide] + 1] - p.f_off[mols[wide]]
                if not self._random_hi:
                    random_access(p.mapped["f_hi"])
                    self._random_hi = True
                read_ahead(p.mapped["f_hi"], h[wide], h[wide] + n)

    _random_hi = False

    def row_bytes(self) -> np.ndarray:
        """Each molecule's record bytes as the store holds them, every column (the pair codes and status too)."""
        out = np.full(len(self), np.asarray(self.status).itemsize, np.int64)
        for column, off in self._record_columns():
            out += np.diff(np.asarray(off, np.int64)) * (column.itemsize * int(np.prod(column.shape[1:])))
        if self.part is not None:
            out += np.where(self.part.f_hi_off != fragpart.NARROW, np.diff(self.frag_off), 0) * 8
        return out

    def fragments(self, i: int):
        """Molecule i's fragment columns, as a full store holds them (`MolStore.fragments`)."""
        if self.part is None:
            return super().fragments(i)
        n = int(self.frag_off[i + 1] - self.frag_off[i])
        d = fragpart.DENSE
        lo, hi, cuts = np.empty(n, d["lo"]), np.empty(n, d["hi"]), np.empty(n, d["cuts"])
        bonds, formula = np.empty((n, self.part.producer.max_cuts), d["cut_bonds"]), np.empty(n, d["frag_formula"])
        self.part.gather(np.array([i], np.int64), lo=lo, hi=hi, cuts=cuts, cut_bonds=bonds, frag_formula=formula)
        return lo, hi, cuts, bonds, formula

    def formula_table(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.part is None:
            return super().formula_table(i)
        s = slice(self.formula_off[i], self.formula_off[i + 1])
        return self.part.formulas[s].astype(fragpart.DENSE["formulas"]), self.part.formula_mass[s]

    def formula_counts(self) -> np.ndarray:
        """The formulas column as the store holds it (U, n_elements): its values are the full store's, its dtype the
        narrowest that holds them (int16 for a full store). For kernels that index it whole (`omni.lattice`)."""
        return self.formulas if self.part is None else self.part.formulas

    def column_copies(self, names) -> list:
        """Per column of `names` (the full store's, `casmi.molstore.GROUPS`), (name, copy): `copy(dst, mols)` writes
        molecules `mols`' entries in order into flat `dst`, a batch field of any dtype the column's bytes fill (the
        full column's, or a uint64 view for the masks). Runs of adjacent rows are one contiguous copy where the store
        holds the column as the batch does; the compact store's other columns are gathered (`casmi.fragpart`)."""
        copies = []
        for name in names:
            group, dtype, width = _FULL[name]
            if self.part is None or name in _UNCHANGED:
                src = np.asarray(getattr(self, name))
                copies.append((name, partial(_copy_same, src.reshape(-1), np.asarray(getattr(self, group)), width)))
            elif name == "frag_hi":
                copies.append((name, partial(_gather_hi, self.part.f_hi, self.part.f_hi_off, self.part.f_off)))
            elif name == "frag_cuts":
                copies.append((name, partial(_gather_cuts, self.part.f_cut_bonds, self.part.f_off)))
            else:
                src = getattr(self.part, _PART_NAMES.get(name, name))
                copies.append((name, partial(_copy_cast, src.reshape(-1), np.asarray(getattr(self, group)), width,
                                             np.dtype(dtype))))
        return copies


def _gather_hi(f_hi, hi_off, f_off, dst, mols):
    fragpart.gather_hi(dst.view(np.uint64), f_hi, hi_off, f_off, mols)


def _gather_cuts(cut_bonds, f_off, dst, mols):
    fragpart.gather_cuts(dst.view(np.int8), cut_bonds, f_off, mols)


def _copy_same(src, offsets, width, dst, mols):
    _copy_rows(dst.view(src.dtype), src, offsets, mols, width)


def _copy_cast(src, offsets, width, dtype, dst, mols):
    fragpart.copy_rows(dst.view(dtype), src, offsets, mols, width)


_FULL = {name: (group, dtype, int(np.prod(shape)) if shape else 1)
         for group, cols in GROUPS.items() if group is not None for name, (dtype, shape) in cols.items()}
# The full columns a compact store holds as they are (attributes under their own names), the part's names for the
# others, the columns it keeps outside its part (by their offsets), and the full columns it has not.
_UNCHANGED = ("atom_feat", "bonds", "bond_feat", "frag_lo", "formula_mass")
_PART_NAMES = {"frag_cut_bonds": "f_cut_bonds"}
KEPT_GROUPS = {"atom_off": ("atom_feat",), "bond_off": ("bonds", "bond_feat")}
COMPACT_KEPT = ("atom_off", "atom_feat", "bond_off", "bonds", "bond_feat", "status")
COMPACTED = ("frag_hi", "frag_cuts", "frag_cut_bonds", "frag_formula", "formulas")


def compact_store(src: Path, out: Path, producer: fragpart.Producer, chunk: int = 16384) -> dict:
    """The packed store at `src` compacted into `out` (`PackedStore`: its fragments and formulas a `casmi.fragpart`
    part), losslessly or not at all (`fragpart.write`'s checks). `producer`: what made the fragments (a packed store
    does not record it: the caller knows, or has checked, e.g. by re-enumerating a sample). The columns the
    compaction leaves as they are (atoms, bonds, the low words, masses, codes, offsets) are reflinks of `src`'s files
    where the filesystem has them (no bytes copied), else copies. Returns the sizes before and after."""
    src, out = Path(src), Path(out)
    old = PackedStore(src)
    if old.part is not None:
        raise ValueError(f"{src} is compacted already")
    meta = json.loads((src / "packed.json").read_text())
    names = ("frag_off", "frag_lo", "frag_hi", "frag_cuts", "frag_cut_bonds", "frag_formula", "formula_off",
             "formulas", "formula_mass")
    links = {"f_off": src / "frag_off.npy", "f_lo": src / "frag_lo.npy", "formula_off": src / "formula_off.npy",
             "formula_mass": src / "formula_mass.npy", "code": src / "code.npy", CODE_GROUP: src / f"{CODE_GROUP}.npy"}
    links |= {name: src / f"{name}.npy" for name in COMPACT_KEPT}
    files = {"packed.json": json.dumps(meta | {"compact": True}) + "\n"}

    def advise(c0: int, c1: int) -> None:  # the chunk's records, asked for ahead; dropped from the maps after
        release_random()
        old.read_ahead(np.arange(c0, c1))

    layout = fragpart.write(out, {n: getattr(old, n) for n in names}, np.diff(old.atom_off), producer, links=links,
                            files=files, chunk=chunk, before_chunk=advise)
    release_random()
    size = lambda d: sum(f.stat().st_size for f in d.iterdir() if f.is_file())  # noqa: E731
    return {"molecules": len(old), "bytes_before": size(src), "bytes_after": size(out), "layout": asdict(layout),
            "wide_molecules": int((np.diff(old.atom_off) > fragpart.WIDE_ATOMS).sum()),
            "high_words": int(fragpart.high_words(np.load(out / "f_hi_off.npy"), old.frag_off))}


@dataclass
class PackedSpectra:
    """Per spectrum (rows aligned to the `SpectrumStore` it was built from; `kept` those of `build`'s `ids`):
    the `max_peaks` strongest peaks in m/z order (float64), their weights and, with `features`, the per-peak
    features (`peak_features`); and the conditions a batch carries."""

    mz: np.ndarray
    w: np.ndarray
    off: np.ndarray
    feat: np.ndarray | None
    adduct_id: np.ndarray
    lib_id: np.ndarray
    domain_id: np.ndarray
    ce: np.ndarray
    precursor_mz: np.ndarray
    charge: np.ndarray
    carrier_mass: np.ndarray
    carrier_h: np.ndarray
    kept: np.ndarray  # per spectrum: whether `build` kept it (the rest have no peaks and may not be collated)

    @staticmethod
    def _peaks(spectra, s: int, max_peaks: int, power: float, features: bool, tol_ppm: float, tol_abs: float):
        """Spectrum `s`'s `max_peaks` strongest peaks in m/z order, their weights (intensity ** power, summing to 1)
        and, with `features`, their per-peak features."""
        mz, it = spectra.peaks(int(s))
        if len(mz) > max_peaks:
            k = np.sort(np.argpartition(-it, max_peaks)[:max_peaks])
            mz, it = mz[k], it[k]
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float32)
        w = it.astype(np.float64) ** power
        feat = peak_features(mz, it, float(spectra.precursor_mz[s]), tol_ppm, tol_abs) if features else None
        return mz, (w / w.sum()).astype(np.float32), feat

    @staticmethod
    def _conditions(spectra, keep: np.ndarray) -> dict[str, np.ndarray]:
        """The per-spectrum columns: conditions, and the carrier of each spectrum's adduct."""
        from casmi.chem import adduct_carrier

        ad = spectra.adducts
        carrier_h = np.zeros(len(ad.names), np.int64)
        for i, name in enumerate(ad.names):
            _, carrier = adduct_carrier(name)
            carrier_h[i] = carrier.get("H", 0) if carrier else 0
        a = np.asarray(spectra.adduct_id, np.int64)
        assert (a[keep] >= 0).all(), "a kept spectrum's adduct is outside the vocabulary"
        a = np.where(keep, a, 0)  # the rest are never collated
        return dict(adduct_id=a, lib_id=np.asarray(spectra.lib_id, np.int64), domain_id=np.asarray(spectra.domain_id, np.int64),
                    ce=np.asarray(spectra.ce, np.float32), precursor_mz=np.asarray(spectra.precursor_mz, np.float64),
                    charge=np.asarray(ad.charge, np.int64)[a], carrier_mass=np.asarray(ad.carrier_mass, np.float64)[a],
                    carrier_h=carrier_h[a], kept=keep)

    @staticmethod
    def _kept(spectra, ids: np.ndarray | None) -> np.ndarray:
        n = len(spectra.adduct_id)
        keep = np.zeros(n, bool)
        keep[np.arange(n) if ids is None else ids] = True
        return keep

    @classmethod
    def build(cls, spectra, ids: np.ndarray | None = None, max_peaks: int = 128, power: float = 0.5,
              features: bool = False, tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS) -> PackedSpectra:
        """From a `SpectrumStore` (or a stand-in with `peaks`, `adducts`, and per-spectrum arrays); spectra not
        in `ids` (default: all) keep no peaks. In memory: `write` streams a large pack to disk instead."""
        keep = cls._kept(spectra, ids)
        mzs, ws, feats, lens = [], [], [], np.zeros(len(keep), np.int64)
        for s in np.flatnonzero(keep):
            mz, w, feat = cls._peaks(spectra, s, max_peaks, power, features, tol_ppm, tol_abs)
            mzs.append(mz)
            ws.append(w)
            if features:
                feats.append(feat)
            lens[s] = len(mz)
        cat = lambda xs, dt, shape=(): np.concatenate(xs).astype(dt) if xs else np.zeros((0, *shape), dt)  # noqa: E731
        return cls(mz=cat(mzs, np.float64), w=cat(ws, np.float32), off=np.r_[0, np.cumsum(lens)].astype(np.int64),
                   feat=cat(feats, np.float32, (N_PEAK_FEATURES,)) if features else None, **cls._conditions(spectra, keep))

    @classmethod
    def write(cls, spectra, out: Path, ids: np.ndarray | None = None, max_peaks: int = 128, power: float = 0.5,
              features: bool = False, tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS) -> PackedSpectra:
        """`build`'s pack (the same bytes), streamed into `out`'s files as `save` lays them out: the per-peak columns
        are sized from the store's peak counts and filled spectrum by spectrum, so resident memory stays the
        per-spectrum columns' whatever the pack's size. Returns the pack, loaded (`load`)."""
        keep = cls._kept(spectra, ids)
        lens = np.where(keep, np.minimum(np.diff(spectra.peak_off), max_peaks), 0).astype(np.int64)
        off = np.r_[0, np.cumsum(lens)].astype(np.int64)
        out.mkdir(parents=True, exist_ok=True)
        mm = lambda name, dt, shape=(): np.lib.format.open_memmap(out / f"{name}.tmp.npy", "w+", dt, (int(off[-1]), *shape))  # noqa: E731
        mz, w = mm("mz", np.float64), mm("w", np.float32)
        feat = mm("feat", np.float32, (N_PEAK_FEATURES,)) if features else None
        for s in np.flatnonzero(keep):
            a, b = off[s], off[s + 1]
            mz[a:b], w[a:b], f = cls._peaks(spectra, s, max_peaks, power, features, tol_ppm, tol_abs)
            if features:
                feat[a:b] = f
        for name, v in (("mz", mz), ("w", w), ("feat", feat)):
            if v is not None:
                v.flush()
                (out / f"{name}.tmp.npy").replace(out / f"{name}.npy")
        np.save(out / "off.npy", off)
        for k, v in cls._conditions(spectra, keep).items():
            np.save(out / f"{k}.npy", v)
        return cls.load(out)

    def read_ahead(self, ids: np.ndarray) -> None:
        """Starts reading these spectra's peaks (every per-peak column) into the page cache, the maps advised random
        (`MolStore.read_ahead`, the same contract; the advice is idempotent, so given on every call). Nothing for a
        pack built in memory."""
        ids = np.unique(np.asarray(ids, np.int64))
        for column in (self.mz, self.w, self.feat):
            if column is not None:
                random_access(column)
                read_ahead(column, self.off[ids], self.off[ids + 1])

    def check(self, ids: np.ndarray) -> None:
        """Raises unless every spectrum of `ids` was kept: one left out would collate as a spectrum without peaks."""
        if not self.kept[np.asarray(ids, np.int64)].all():
            raise ValueError("a spectrum PackedSpectra did not keep")

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for k, v in vars(self).items():
            if v is not None:
                np.save(out / f"{k}.npy", v)

    @classmethod
    def load(cls, path: Path) -> PackedSpectra:
        def get(k):
            p = Path(path) / f"{k}.npy"
            return np.load(p, mmap_mode="r") if p.exists() else None
        return cls(**{k: get(k) for k in cls.__dataclass_fields__})




# Packing dimensions: per distinct molecule, per distinct spectrum, per instance (`pack_instances`).
MOL_COSTS = ("mols", "tokens", "frags", "bonds", "formulas", "codes")
SPEC_COSTS = ("uspectra", "upeaks")
INST_COSTS = ("spectra", "item_rows", "pairs", "peaks", "edges")
COSTS = MOL_COSTS + SPEC_COSTS + INST_COSTS


@dataclass(frozen=True)
class RaggedShape:
    """Static capacities of a ragged batch (module docstring): `mols` distinct molecules of `atoms`, `bonds`,
    `formulas`, `frags` fragments and `codes` pair codes in all; `uspectra` distinct spectra of `upeaks` peaks;
    `spectra` instances (the last an inert dummy, as in `BatchShape`), and on the device `item_rows`, `pairs`,
    `peaks` and `edges`. Molecules sit in `rows` token rows of `row_len` and their fragments in `chunks` chunks
    of `chunk_len` slots, as `BatchShape` lays them out (`batch_shape`)."""

    rows: int
    row_len: int
    chunks: int
    chunk_len: int
    mols: int
    atoms: int
    bonds: int
    formulas: int
    frags: int
    codes: int
    uspectra: int
    upeaks: int
    spectra: int
    item_rows: int
    pairs: int
    peaks: int
    edges: int
    peak_feats: int = 0

    def batch_shape(self) -> BatchShape:
        """The padded layout the device builds (`casmi.e2s.gpumatch.expand`) and a forward model reads."""
        return BatchShape(rows=self.rows, row_len=self.row_len, mols=self.mols, chunks=self.chunks,
                          chunk_len=self.chunk_len, bonds=self.bonds, formulas=self.formulas, spectra=self.spectra,
                          item_rows=self.item_rows, pairs=self.pairs, peaks=self.peaks, edges=self.edges,
                          peak_feats=self.peak_feats)

    def fields(self) -> dict[str, tuple[np.dtype, tuple[int, ...]]]:
        M, Su, Pu, S = self.mols, self.uspectra, self.upeaks, self.spectra
        i8, i16, i32, i64, f32, f64 = np.int8, np.int16, np.int32, np.int64, np.float32, np.float64
        per_mol = {f"m_{k}": (i32, (M,)) for k in ("tok0", "atoms", "bonds", "formulas", "frags", "slot0")}
        return {
            "n": (i64, (2,)),  # distinct molecules, instances
            **per_mol,
            "chunk_row": (i32, (self.chunks,)),
            "atom_feat": (i8, (self.atoms, N_ATOM_FEAT)),
            "bonds": (i16, (self.bonds, 2)),
            "bond_feat": (i8, (self.bonds, N_BOND_FEAT)),
            "formulas": (i16, (self.formulas, len(ELEMENTS))),
            "formula_mass": (f64, (self.formulas,)),
            "frag_lo": (i64, (self.frags,)),
            "frag_hi": (i64, (self.frags,)),
            "frag_cuts": (i8, (self.frags,)),
            "frag_cut_bonds": (i16, (self.frags, MAX_K)),
            "frag_formula": (i32, (self.frags,)),
            "code": (np.uint8, (self.codes,)),
            "s_adduct": (i32, (Su,)), "s_lib": (i32, (Su,)), "s_domain": (i32, (Su,)), "s_charge": (i8, (Su,)),
            "s_ce": (f32, (Su, MAX_CE_VALUES)), "s_pmz": (f64, (Su,)), "s_carrier_mass": (f64, (Su,)),
            "s_carrier_h": (i8, (Su,)), "s_peaks": (i32, (Su,)),
            "p_mz": (f64, (Pu,)), "p_w": (f32, (Pu,)),
            "i_mol": (i32, (S,)), "i_spec": (i32, (S,)),
        } | ({"p_feat": (f32, (Pu, self.peak_feats))} if self.peak_feats else {})

    def layout(self):
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])

    def limits(self) -> np.ndarray:
        """Largest totals per `COSTS` dimension guaranteed to fit: fragment slots up to the chunk padding (as
        `BatchShape.limits`); tokens bound by their rows, which `pack_instances` places."""
        return np.array([self.mols, self.rows * self.row_len, min(self.frags, (self.chunks - self.rows) * self.chunk_len),
                         self.bonds, self.formulas, self.codes, self.uspectra, self.upeaks,
                         self.spectra - 1, self.item_rows - 1, self.pairs - 1, self.peaks - 1, self.edges], np.int64)

    @classmethod
    def fit(cls, costs: Costs, pair_budget: int, quantile: float, row_len: int = 256, chunk_len: int = 256,
            peak_feats: int = 0) -> RaggedShape:
        """Capacities for batches of `pair_budget` pairs of these instances (in their order): packed by pairs
        alone, every other dimension is capped at its `quantile` over those batches and at least the largest
        single instance, so pairs nearly always bind (as `BatchShape.fit`). Edges are a dimension like any
        other: measured per instance, never estimated."""
        unlimited = np.full(len(COSTS), np.iinfo(np.int64).max // 4)
        unlimited[COSTS.index("pairs")] = pair_budget
        _, totals = costs.pack(unlimited)
        single = np.r_[costs.mol.max(0), costs.spec.max(0), costs.inst.max(0)]
        caps = fit_caps(totals, single, COSTS.index("pairs"), pair_budget, quantile)
        return cls.from_caps(dict(zip(COSTS, caps.tolist(), strict=True)), row_len, chunk_len, peak_feats)

    @classmethod
    def from_caps(cls, c: dict[str, int], row_len: int, chunk_len: int, peak_feats: int = 0, **extra) -> RaggedShape:
        """The shape holding batches whose `COSTS` totals are at most `c`: token rows and fragment chunks with a row
        of slack for first-fit placement and per-row chunk padding, every count rounded up to 64, one more
        instance, item row, pair and peak for the inert dummy. `extra`: a subclass's own fields."""
        up = lambda x: -(-int(max(x, 1)) // 64) * 64  # noqa: E731
        rows = -(-c["tokens"] // row_len) + 1
        chunks = -(-c["frags"] // chunk_len) + rows
        return cls(rows=rows, row_len=row_len, chunks=chunks, chunk_len=chunk_len, mols=up(c["mols"]),
                   atoms=rows * row_len, bonds=up(c["bonds"]), formulas=up(c["formulas"]), frags=up(c["frags"]),
                   codes=up(c["codes"]), uspectra=up(c["uspectra"]), upeaks=up(c["upeaks"]), spectra=up(c["spectra"] + 1),
                   item_rows=up(c["item_rows"] + 1), pairs=up(c["pairs"] + 1), peaks=up(c["peaks"] + 1),
                   edges=up(c["edges"]), peak_feats=peak_feats, **extra)


# What the edge count reads of a `RaggedShape` batch (`casmi.e2s.gpumatch.count_rows`): per molecule its formulas,
# per distinct spectrum its conditions and its peaks' m/z, the instances.
COUNT_COLUMNS = ("n", "m_formulas", "formulas", "formula_mass", "s_adduct", "s_charge", "s_pmz", "s_carrier_mass",
                 "s_carrier_h", "s_peaks", "p_mz", "i_mol", "i_spec")


@dataclass(frozen=True)
class CountShape:
    """The edge count's batch: of `ragged`'s columns, `COUNT_COLUMNS` alone, at its capacities and dtypes. A batch
    `pack_instances` packed for `ragged` collates here (`CountCollator`) and counts the same
    (`casmi.e2s.gpumatch.count_edges`); the fragments, bonds, atoms, pair codes and peak weights it never reads are
    neither gathered on the host nor copied to the device."""

    ragged: RaggedShape

    mols = property(lambda self: self.ragged.mols)
    formulas = property(lambda self: self.ragged.formulas)
    uspectra = property(lambda self: self.ragged.uspectra)
    upeaks = property(lambda self: self.ragged.upeaks)
    spectra = property(lambda self: self.ragged.spectra)
    item_rows = property(lambda self: self.ragged.item_rows)
    peaks = property(lambda self: self.ragged.peaks)

    def fields(self) -> dict[str, tuple[np.dtype, tuple[int, ...]]]:
        f = self.ragged.fields()
        return {k: f[k] for k in COUNT_COLUMNS}

    def layout(self):
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])


def size_class(x, bits: int):
    """`x` (an int, or an int array elementwise) rounded up to `bits` significant binary digits: the canonical
    sizes, consecutive ones 1 / 2**bits to 2 / 2**bits apart, that a static shape's capacities snap to, so plans
    whose capacities differ by a little share one shape and its compiled graphs. Exact in integers for `bits` up to
    53 (the bit length is read off a float64) and results below 2**63."""
    a = np.asarray(x, np.int64)
    step = np.left_shift(np.int64(1), np.maximum(np.frexp(a)[1] - bits, 0))  # frexp's exponent: the bit length
    out = -(-a // step) * step
    return int(out) if out.ndim == 0 else out


# Significant binary digits each fitted capacity of a static shape keeps (`size_class`, `canonical`): finer where
# padding costs a step, coarser where it is free or the fitted values scatter across datasets. Measured (job 20920,
# the omni plan's first bucket, each group grown 20%): the instance side (spectra, item rows, peaks, edges) .45 ms a
# step per 1%, token rows ~.12, chunks ~.1, the rest (molecules, bonds, formulas, the query slots and their peaks)
# within the noise (+-.1). Fragments, pair codes and pairs are a read's alone (a training plan derives the first two
# from its chunks and rows and budgets the third); `hits` is the match's window rows (`gpumatch.RaggedModel`), `lattice`
# a lattice read's cells a batch (`omni.train.OmniReader`).
SIZE_BITS = {"mols": 3, "bonds": 3, "formulas": 3, "uspectra": 2, "upeaks": 2, "queries": 2, "units": 3, "spectra": 4,
             "item_rows": 4, "peaks": 4, "edges": 4, "rows": 3, "chunks": 4, "frags": 4, "codes": 4, "pairs": 4,
             "hits": 2, "lattice": 3}
# The capacities every canonical shape snaps (`canonical`); a read's add `READ_SNAPPED`'s.
SNAPPED = ("mols", "bonds", "formulas", "uspectra", "upeaks", "spectra", "item_rows", "peaks", "edges")
READ_SNAPPED = (*SNAPPED, "frags", "codes", "pairs")


def canonical(sh, dims: tuple[str, ...] = SNAPPED):
    """`sh` (a `RaggedShape`) with capacities `dims` and, where it has any, its units rounded up to their size classes
    (`SIZE_BITS`; counts kept the multiples of 64 `RaggedShape.from_caps` makes them). Every compiled graph bakes its
    shape in, so a shape fitted to its data alone compiles anew for each dataset; snapped, the datasets whose fits
    differ by a little lay their batches out in one shape and share its graphs from the persistent caches. Pack under
    the fitted shape and lay out in this one: the batches are the fitted ones, only their padding grows (inert). Not
    the token rows and fragment chunks (the atoms they hold), which a fit sets per bucket (`size_class` of the
    batches' needs, then `ktrain.bucket_caps`)."""
    snap = lambda d: size_class(getattr(sh, d), SIZE_BITS[d])  # noqa: E731
    units = {"units": snap("units")} if getattr(sh, "units", 0) else {}
    return replace(sh, **units, **{d: -(-snap(d) // 64) * 64 for d in dims})


def fit_caps(totals: np.ndarray, single: np.ndarray, budget_dim: int, budget: int, quantile: float) -> np.ndarray:
    """Capacities from the totals of batches packed under `budget` in dimension `budget_dim` alone: each other
    dimension at its `quantile` over the full batches (the last is partial), and at least `single`, the largest
    one item; the budget dimension at the budget (or the largest item, if larger)."""
    full = totals[:-1] if len(totals) > 1 else totals
    caps = np.maximum(np.ceil(np.quantile(full, quantile, axis=0)), single).astype(np.int64)
    caps[budget_dim] = max(budget, int(single[budget_dim]))
    return caps


@njit(cache=True)
def _first_fit(free, size):
    """The first row with room for `size` tokens (-1: none)."""
    for r in range(len(free)):
        if free[r] >= size:
            return r
    return -1


@njit(cache=True)
def first_fit(sizes, row_len, rows):
    """Token blocks placed first-fit in their order into `rows` rows of `row_len`: (row, offset) per block, row
    -1 where one does not fit. `_pack` admits a molecule only where this places it, so a packed batch fits."""
    free = np.full(rows, row_len, np.int64)
    row = np.full(len(sizes), -1, np.int64)
    off = np.zeros(len(sizes), np.int64)
    for i in range(len(sizes)):
        r = _first_fit(free, sizes[i])
        if r >= 0:
            row[i], off[i] = r, row_len - free[r]
            free[r] -= sizes[i]
    return row, off


@njit(cache=True)
def _pack(mol, spec, mol_cost, spec_cost, inst_cost, limits, tok_dim, rows, row_len):
    n = len(mol)
    Dm, Ds, Di = mol_cost.shape[1], spec_cost.shape[1], inst_cost.shape[1]
    seen_m = np.full(mol_cost.shape[0], -1, np.int64)
    seen_s = np.full(spec_cost.shape[0], -1, np.int64)
    ends = np.empty(n, np.int64)
    totals = np.zeros((n + 1, Dm + Ds + Di), np.int64)
    if n == 0:
        return ends, totals[:0]
    free = np.full(rows, row_len, np.int64)  # token rows of the open batch (rows 0: not placed)
    k = 0
    for i in range(n):
        m, s = mol[i], spec[i]
        r = -1
        for attempt in range(2):
            new_m, new_s = seen_m[m] != k, seen_s[s] != k
            fits = True
            for d in range(Dm):
                if new_m and totals[k, d] + mol_cost[m, d] > limits[d]:
                    fits = False
            for d in range(Ds):
                if new_s and totals[k, Dm + d] + spec_cost[s, d] > limits[Dm + d]:
                    fits = False
            for d in range(Di):
                if totals[k, Dm + Ds + d] + inst_cost[i, d] > limits[Dm + Ds + d]:
                    fits = False
            if new_m and rows > 0:
                r = _first_fit(free, mol_cost[m, tok_dim])
                fits = fits and r >= 0
            if fits or attempt == 1 or i == 0 or (k > 0 and ends[k - 1] == i):
                break
            ends[k] = i  # close the batch; the instance opens the next
            k += 1
            free[:] = row_len
        if new_m:
            totals[k, :Dm] += mol_cost[m]
            seen_m[m] = k
            if r >= 0:
                free[r] -= mol_cost[m, tok_dim]
            elif rows > 0:  # alone in its batch and still too long for a row: `pack_instances` raises
                totals[k, tok_dim] = limits[tok_dim] + 1
        if new_s:
            totals[k, Dm : Dm + Ds] += spec_cost[s]
            seen_s[s] = k
        totals[k, Dm + Ds :] += inst_cost[i]
    ends[k] = n
    return ends[: k + 1], totals[: k + 1]


@dataclass
class Costs:
    """Packing costs of instances (`COSTS`): `mol` per distinct molecule and `spec` per distinct spectrum
    (indexed by `mol_idx` / `spec_idx`, each instance's), `inst` per instance."""

    mol_idx: np.ndarray
    spec_idx: np.ndarray
    mol: np.ndarray
    spec: np.ndarray
    inst: np.ndarray

    @classmethod
    def of(cls, store: MolStore, spectra: PackedSpectra, i_mol: np.ndarray, i_spec: np.ndarray,
           edges: np.ndarray | None = None) -> Costs:
        """Costs of instances (`i_mol` rows of `store`, `i_spec` spectra of `spectra`); `edges` per instance
        (`casmi.e2s.gpumatch.count_edges`), zero where not counted yet."""
        mols, mi = np.unique(np.asarray(i_mol, np.int64), return_inverse=True)
        specs, si = np.unique(np.asarray(i_spec, np.int64), return_inverse=True)
        spectra.check(specs)
        d = lambda off: (off[mols + 1] - off[mols]).astype(np.int64)  # noqa: E731
        atoms, frags, formulas = d(store.atom_off), d(store.frag_off), d(store.formula_off)
        mol = np.stack([np.ones_like(atoms), atoms + 1, frags, d(store.bond_off), formulas, atoms * atoms], 1)
        npk = (spectra.off[specs + 1] - spectra.off[specs]).astype(np.int64)
        spec = np.stack([np.ones_like(npk), npk], 1)
        e = np.zeros(len(mi), np.int64) if edges is None else np.asarray(edges, np.int64)
        inst = np.stack([np.ones_like(mi), formulas[mi], frags[mi], npk[si], e], 1)
        return cls(mi, si, mol, spec, inst)

    def pack(self, limits: np.ndarray, rows: int = 0, row_len: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """End index of each batch when instances are taken in order and a batch closes as soon as the next
        would exceed a limit, or (`rows` > 0) its molecule's tokens would find no room in the batch's `rows`
        token rows of `row_len`, placed `first_fit` in the order molecules arrive; and each batch's totals
        (batches, len(COSTS))."""
        return _pack(self.mol_idx, self.spec_idx, self.mol, self.spec, self.inst, np.asarray(limits, np.int64),
                     MOL_COSTS.index("tokens"), rows, row_len)


def pack_instances(costs: Costs, shape: RaggedShape) -> np.ndarray:
    """Batch ends under every capacity of `shape`, molecules placed in token rows as `RaggedCollator` places
    them; raises if a single instance does not fit."""
    ends, totals = costs.pack(shape.limits(), shape.rows, shape.row_len)
    over = totals > shape.limits()
    if over.any():
        b, d = np.argwhere(over)[0]
        raise BatchOverflow(f"an instance alone exceeds {COSTS[d]} (batch {b}: {totals[b, d]} > {shape.limits()[d]})")
    return ends


def instances(items: list[tuple[int, list[int]]]) -> tuple[np.ndarray, np.ndarray]:
    """(molecule, spectra) items as instance arrays, in order."""
    mol = np.fromiter((m for m, s in items for _ in s), np.int64)
    spec = np.fromiter((x for _, s in items for x in s), np.int64)
    return mol, spec


class RaggedCollator:
    """Instances ((molecule, spectrum) of a `PackedStore` and `PackedSpectra`) -> one `RaggedShape` buffer
    {"buf": uint8 tensor, "n_spectra": instances}. Raises `BatchOverflow` if they do not fit (never for a
    batch of `pack_instances`). Compact arrays are written only up to their counts: the device reads nothing
    beyond them."""

    SMALL = ("n", "m_tok0", "m_atoms", "m_bonds", "m_formulas", "m_frags", "m_slot0", "chunk_row", "s_peaks",
             "i_mol", "i_spec")

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: RaggedShape, *, native_placement: bool = False):
        if shape.peak_feats not in (0, N_PEAK_FEATURES):
            raise ValueError(f"batch shape has {shape.peak_feats} peak feature columns, not {N_PEAK_FEATURES}")
        if shape.peak_feats and spectra.feat is None:
            raise ValueError("the shape carries peak features; build PackedSpectra with features=True")
        self.store, self.spectra, self.shape = store, spectra, shape
        self.native_placement = native_placement
        self.layout, self.nbytes = shape.layout()
        self._fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in self.layout.items()]
        # Copies over ndarray views of the existing maps, not memmap subclasses (whose slicing runs Python hooks).
        # Only selected rows are copied; these are views, not a second store or an expanded gather index.
        if isinstance(store, GatheredStore):  # records gathered from the molecule cache into the batch itself
            self._copies = None
        else:
            self._copies = store.column_copies([name for group, names in GROUPS.items() if group is not None for name in names])
            self._copies.append(("code", partial(_copy_same, np.asarray(store.code).reshape(-1), np.asarray(store.code_off), 1)))
        self._peaks = [("p_mz", np.asarray(spectra.mz), 1), ("p_w", np.asarray(spectra.w), 1)]
        if shape.peak_feats:
            self._peaks.append(("p_feat", np.asarray(spectra.feat).reshape(-1), shape.peak_feats))

    def read_ahead(self, i_mol: np.ndarray, i_spec: np.ndarray) -> None:
        """Starts reading what collating these instances will read (their molecules' records, their spectra's
        peaks) into the page cache, without waiting (`PackedStore.read_ahead`, `PackedSpectra.read_ahead`): call it
        for the next batch while collating this one."""
        self.store.read_ahead(i_mol)
        self.spectra.read_ahead(i_spec)

    def views(self, buf: np.ndarray) -> dict[str, np.ndarray]:
        """Views of a host batch using this collator's cached layout; no per-batch shape arithmetic."""
        return {k: buf[o:e].view(d).reshape(s) for k, d, s, o, e in self._fields}

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray, out: np.ndarray | None = None, *,
                 include_mols: bool = False) -> dict:
        st, sp, shape = self.store, self.spectra, self.shape
        L, K = shape.row_len, shape.chunk_len
        buf = np.empty(self.nbytes, np.uint8) if out is None else out
        v = self.views(buf)
        for k in self.SMALL:
            v[k][...] = 0
        mols, im = first_unique(np.asarray(i_mol, np.int64))
        specs, isp = np.unique(np.asarray(i_spec, np.int64), return_inverse=True)
        sp.check(specs)
        nm, n_inst = len(mols), len(im)
        if n_inst == 0:
            raise ValueError("no instances")
        d = lambda off: (off[mols + 1] - off[mols]).astype(np.int64)  # noqa: E731
        na, nb, nu, nf = d(st.atom_off), d(st.bond_off), d(st.formula_off), d(st.frag_off)
        npk = (sp.off[specs + 1] - sp.off[specs]).astype(np.int64)
        for name, total, cap in (("molecules", nm, shape.mols), ("atoms", na.sum(), shape.atoms),
                                 ("bonds", nb.sum(), shape.bonds), ("formulas", nu.sum(), shape.formulas),
                                 ("fragments", nf.sum(), shape.frags), ("codes", (na * na).sum(), shape.codes),
                                 ("spectra", len(specs), shape.uspectra), ("peaks", npk.sum(), shape.upeaks),
                                 ("instances", n_inst, shape.spectra - 1), ("item rows", nu[im].sum(), shape.item_rows - 1),
                                 ("pairs", nf[im].sum(), shape.pairs - 1), ("instance peaks", npk[isp].sum(), shape.peaks - 1)):
            if total > cap:
                raise BatchOverflow(name)
        place = pack_rows if self.native_placement else first_fit
        row, off = place(na + 1, L, shape.rows)
        if (row < 0).any():
            raise BatchOverflow("token rows")

        # Fragment slots, row by row in offset order; each row's fragments padded to whole chunks (`Collator`).
        order = np.lexsort((off, row))
        nr = int(row.max()) + 1
        row_tot = np.bincount(row, weights=nf, minlength=nr).astype(np.int64)
        row_pad = -(-row_tot // K) * K
        row_base = np.cumsum(row_pad) - row_pad
        if row_pad.sum() > shape.chunks * K:
            raise BatchOverflow("fragment slots")
        cum = np.cumsum(nf[order]) - nf[order]
        first_of_row = np.cumsum(row_tot) - row_tot
        slot0 = np.empty(nm, np.int64)
        slot0[order] = row_base[row[order]] + cum - first_of_row[row[order]]
        chunks = row_pad // K
        v["chunk_row"][: int(chunks.sum())] = np.repeat(np.arange(nr), chunks)

        v["n"][:] = (nm, n_inst)
        for k, x in (("tok0", row * L + off), ("atoms", na), ("bonds", nb), ("formulas", nu), ("frags", nf), ("slot0", slot0)):
            v[f"m_{k}"][:nm] = x
        if self._copies is None:
            st.gather(mols, gather_views(v))
        else:
            for name, copy in self._copies:
                copy(v[name].reshape(-1), mols)

        ns = len(specs)
        for k, x in (("adduct", sp.adduct_id), ("lib", sp.lib_id), ("domain", sp.domain_id), ("charge", sp.charge),
                     ("ce", sp.ce), ("pmz", sp.precursor_mz), ("carrier_mass", sp.carrier_mass), ("carrier_h", sp.carrier_h)):
            v[f"s_{k}"][:ns] = x[specs]
        v["s_peaks"][:ns] = npk
        for name, src, width in self._peaks:
            _copy_rows(v[name].reshape(-1), src, sp.off, specs, width)
        v["i_mol"][:n_inst] = im
        v["i_spec"][:n_inst] = isp
        res = {"buf": torch.from_numpy(buf), "n_spectra": n_inst}
        if include_mols:
            res["mols"] = mols
        return res


class CountCollator:
    """Instances -> one `CountShape` buffer, as `RaggedCollator` writes the same columns (molecules in arrival order,
    spectra ascending, compact arrays written up to their counts and the small ones zeroed past them): per molecule
    its formula table, per distinct spectrum its conditions and peaks' m/z. Raises `BatchOverflow` if these columns
    do not fit (never for a batch `pack_instances` packed for the shape's `ragged`); the columns it does not carry go
    unchecked."""

    SMALL = ("n", "m_formulas", "s_peaks", "i_mol", "i_spec")

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: CountShape):
        self.store, self.spectra, self.shape = store, spectra, shape
        self.layout, self.nbytes = shape.layout()
        self._fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in self.layout.items()]
        self._formula_off = np.asarray(store.formula_off)
        # A gathered store writes every column of a record (`gather_into`): the count's two into the batch, the rest
        # into scratch room at the count's capacities, allocated on first use (in the collating process).
        self._copies = None if isinstance(store, GatheredStore) else store.column_copies(("formulas", "formula_mass"))
        self._scratch = None
        self._mz = np.asarray(spectra.mz)

    def views(self, buf: np.ndarray) -> dict[str, np.ndarray]:
        return {k: buf[o:e].view(d).reshape(s) for k, d, s, o, e in self._fields}

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray, out: np.ndarray | None = None, *,
                 include_mols: bool = False) -> dict:
        sp, shape = self.spectra, self.shape
        buf = np.empty(self.nbytes, np.uint8) if out is None else out
        v = self.views(buf)
        for k in self.SMALL:
            v[k][...] = 0
        mols, im = first_unique(np.asarray(i_mol, np.int64))
        specs, isp = np.unique(np.asarray(i_spec, np.int64), return_inverse=True)
        sp.check(specs)
        nm, n_inst = len(mols), len(im)
        if n_inst == 0:
            raise ValueError("no instances")
        nu = (self._formula_off[mols + 1] - self._formula_off[mols]).astype(np.int64)
        npk = (sp.off[specs + 1] - sp.off[specs]).astype(np.int64)
        for name, total, cap in (("molecules", nm, shape.mols), ("formulas", nu.sum(), shape.formulas),
                                 ("spectra", len(specs), shape.uspectra), ("peaks", npk.sum(), shape.upeaks),
                                 ("instances", n_inst, shape.spectra - 1), ("item rows", nu[im].sum(), shape.item_rows - 1),
                                 ("instance peaks", npk[isp].sum(), shape.peaks - 1)):
            if total > cap:
                raise BatchOverflow(name)
        v["n"][:] = (nm, n_inst)
        v["m_formulas"][:nm] = nu
        if self._copies is None:
            if self._scratch is None:
                full = shape.ragged.fields()
                self._scratch = {k: np.zeros(n, d) for k, (d, n) in
                                 ((k, (d, int(np.prod(sh)))) for k, (d, sh) in full.items() if k in GROUP_OF)}
            room = self._scratch | {k: v[k] for k in ("formulas", "formula_mass")}
            self.store.gather(mols, gather_views(room))
        else:
            for name, copy in self._copies:
                copy(v[name].reshape(-1), mols)
        ns = len(specs)
        for k, x in (("adduct", sp.adduct_id), ("charge", sp.charge), ("pmz", sp.precursor_mz),
                     ("carrier_mass", sp.carrier_mass), ("carrier_h", sp.carrier_h)):
            v[f"s_{k}"][:ns] = x[specs]
        v["s_peaks"][:ns] = npk
        _copy_rows(v["p_mz"], self._mz, sp.off, specs, 1)
        v["i_mol"][:n_inst] = im
        v["i_spec"][:n_inst] = isp
        res = {"buf": torch.from_numpy(buf), "n_spectra": n_inst}
        if include_mols:
            res["mols"] = mols
        return res
