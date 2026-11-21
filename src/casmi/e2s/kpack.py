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

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from numba import njit
from numba.core import cgutils, types
from numba.extending import intrinsic

from casmi.batchbuf import layout, views
from casmi.cache import random_access, read_ahead
from casmi.chem import ELEMENTS
from casmi.forward.data import (
    MATCH_ABS,
    MATCH_PPM,
    N_BOND_CODES,
    N_PEAK_FEATURES,
    BatchOverflow,
    BatchShape,
    peak_features,
    shortest_paths,
)
from casmi.molstore import GROUPS, MAX_K, N_ATOM_FEAT, N_BOND_FEAT, MolStore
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


@njit(cache=True)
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


@njit(cache=True)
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


# Threads copying a pack's records: enough reads in flight for an NVMe drive at random 4 KiB pages, few enough that
# they cost nothing waiting (each mostly blocked in a page fault).
PACK_THREADS = 32


def pack_store(refs: list[tuple[MolStore, int]], out: Path, chunk: int = 8192, threads: int = PACK_THREADS) -> None:
    """Molecule i of the store at `out` is record `refs[i]` (a store and its row), formulas sorted by mass.
    Per chunk, prefetch the source ranges, copy each column in source order into its destination slices, then
    sort the formulas by (molecule, mass) and write the pair codes. The requested row order is preserved.

    The copies run on `threads` threads (the copy releases the GIL), each over a run of the chunk's source rows:
    records drawn from a large store (the shared molecule cache) sit on pages scattered across it, each copy
    faulting them in a page at a time, so the threads are what keeps many reads in flight."""
    out.mkdir(parents=True, exist_ok=True)
    n = len(refs)
    stores, index = [], {}
    src = np.empty(n, np.int64)
    row = np.empty(n, np.int64)
    for i, (st, m) in enumerate(refs):
        k = index.setdefault(id(st), len(stores))
        if k == len(stores):
            stores.append(st)
        src[i], row[i] = k, m
    groups = [g for g in GROUPS if g is not None]
    sizes = {g: np.zeros(n, np.int64) for g in groups}
    status = np.zeros(n, np.int8)
    for k, st in enumerate(stores):
        sel = src == k
        r = row[sel]
        for g in groups:
            off = getattr(st, g)
            sizes[g][sel] = off[r + 1] - off[r]
        status[sel] = st.status[r]
    sizes[CODE_GROUP] = sizes["atom_off"] ** 2
    offs = {g: np.r_[0, np.cumsum(s)].astype(np.int64) for g, s in sizes.items()}
    for g, o in offs.items():
        np.save(out / f"{g}.npy", o)
    np.save(out / "status.npy", status)
    arrays = {}
    for g, cols in GROUPS.items():
        if g is not None:
            for name, (dtype, shape) in cols.items():
                arrays[name] = np.lib.format.open_memmap(out / f"{name}.npy", "w+", dtype, (int(offs[g][-1]), *shape))
    arrays["code"] = np.lib.format.open_memmap(out / "code.npy", "w+", np.uint8, (int(offs[CODE_GROUP][-1]),))
    def prepare(c0: int) -> list:
        """Chunk c0's (store, source rows, destination rows) in source order, their records asked for."""
        sources = []
        for k, st in enumerate(stores):
            dst_rows = np.flatnonzero(src[c0:min(n, c0 + chunk)] == k)
            if len(dst_rows):
                src_rows = row[c0 + dst_rows]
                order = np.argsort(src_rows, kind="stable")
                src_rows, dst_rows = src_rows[order], dst_rows[order]
                st.read_ahead(src_rows)
                sources.append((st, src_rows, dst_rows))
        return sources

    pool = ThreadPoolExecutor(threads)
    upcoming = pool.submit(prepare, 0)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        sources = upcoming.result()
        if c1 < n:  # the next chunk's records asked for while this one's are copied
            upcoming = pool.submit(prepare, c1)

        part, copies = {}, []
        for g in groups:
            a, b = offs[g][c0], offs[g][c1]
            dst_off = offs[g][c0:c1 + 1] - a
            for name, (dtype, shape) in GROUPS[g].items():
                # Stage transformed columns so the output pages receive their final contents once.
                if name in ("formulas", "formula_mass", "frag_formula"):
                    dst = np.empty((int(b - a), *shape), dtype)
                else:
                    dst = np.asarray(arrays[name][a:b])
                part[name] = dst
                width = int(np.prod(shape)) if shape else 1
                for st, src_rows, dst_rows in sources:
                    for run in np.array_split(np.arange(len(src_rows)), threads):
                        if len(run):
                            copies.append((dst.reshape(-1), getattr(st, name).reshape(-1), getattr(st, g),
                                           src_rows[run], dst_off[dst_rows[run]], width))
        for _ in pool.map(lambda c: _copy_packed_rows(*c), copies):  # disjoint destinations
            pass
        # Formulas by (molecule, mass), stable; fragments' formula indices follow.
        order = _sort_formulas(offs["formula_off"][c0 : c1 + 1] - offs["formula_off"][c0],
                               offs["frag_off"][c0 : c1 + 1] - offs["frag_off"][c0], part["formula_mass"],
                               part["frag_formula"])
        fa, fb = offs["formula_off"][c0], offs["formula_off"][c1]
        arrays["formulas"][fa:fb] = part["formulas"][order]
        arrays["formula_mass"][fa:fb] = part["formula_mass"][order]
        arrays["frag_formula"][offs["frag_off"][c0]:offs["frag_off"][c1]] = part["frag_formula"]
        _pair_codes(sizes["atom_off"][c0:c1], offs["bond_off"][c0 : c1 + 1] - offs["bond_off"][c0], part["bonds"],
                    part["bond_feat"][:, 0].astype(np.int64), offs[CODE_GROUP][c0:c1] - offs[CODE_GROUP][c0],
                    np.asarray(arrays["code"][offs[CODE_GROUP][c0]:offs[CODE_GROUP][c1]]))
    pool.shutdown()
    for v in arrays.values():
        v.flush()
    (out / "packed.json").write_text(json.dumps({"molecules": n, "formulas_sorted_by_mass": True}) + "\n")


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
    `read_ahead` reads too)."""

    def __init__(self, path: Path):
        super().__init__(path)
        assert json.loads((Path(path) / "packed.json").read_text())["formulas_sorted_by_mass"]
        self._mapped["code"] = np.load(Path(path) / "code.npy", mmap_mode="r")
        self.code = np.asarray(self._mapped["code"])
        self.code_off = np.load(Path(path) / f"{CODE_GROUP}.npy")

    def _record_columns(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [*super()._record_columns(), (self._mapped["code"], self.code_off)]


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

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: RaggedShape):
        if shape.peak_feats not in (0, N_PEAK_FEATURES):
            raise ValueError(f"batch shape has {shape.peak_feats} peak feature columns, not {N_PEAK_FEATURES}")
        if shape.peak_feats and spectra.feat is None:
            raise ValueError("the shape carries peak features; build PackedSpectra with features=True")
        self.store, self.spectra, self.shape = store, spectra, shape
        self.layout, self.nbytes = shape.layout()
        self._fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in self.layout.items()]
        # Keep ndarray views of the existing maps, not memmap subclasses (whose slicing runs Python hooks).
        # Only selected rows are copied; these are views, not a second store or an expanded gather index.
        self._columns = []
        for group, names in GROUPS.items():
            if group is not None:
                offsets = np.asarray(getattr(store, group))
                for name in names:
                    src = np.asarray(getattr(store, name))
                    self._columns.append((name, src.reshape(-1), offsets, int(np.prod(src.shape[1:]))))
        self._columns.append(("code", np.asarray(store.code).reshape(-1), np.asarray(store.code_off), 1))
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

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray, out: np.ndarray | None = None) -> dict:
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
        row, off = first_fit(na + 1, L, shape.rows)  # as `pack_instances` placed them: molecules in arrival order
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
        for name, src, offsets, width in self._columns:
            dst = v[name].view(src.dtype).reshape(-1)
            _copy_rows(dst, src, offsets, mols, width)

        ns = len(specs)
        for k, x in (("adduct", sp.adduct_id), ("lib", sp.lib_id), ("domain", sp.domain_id), ("charge", sp.charge),
                     ("ce", sp.ce), ("pmz", sp.precursor_mz), ("carrier_mass", sp.carrier_mass), ("carrier_h", sp.carrier_h)):
            v[f"s_{k}"][:ns] = x[specs]
        v["s_peaks"][:ns] = npk
        for name, src, width in self._peaks:
            _copy_rows(v[name].reshape(-1), src, sp.off, specs, width)
        v["i_mol"][:n_inst] = im
        v["i_spec"][:n_inst] = isp
        return {"buf": torch.from_numpy(buf), "n_spectra": n_inst}


class CountCollator:
    """Instances -> one `CountShape` buffer, as `RaggedCollator` writes the same columns (molecules in arrival order,
    spectra ascending, compact arrays written up to their counts and the small ones zeroed past them): per molecule
    its formula table, per distinct spectrum its conditions and peaks' m/z. Raises `BatchOverflow` if they do not
    fit (never for a batch `pack_instances` packed for the shape's `ragged`)."""

    SMALL = ("n", "m_formulas", "s_peaks", "i_mol", "i_spec")

    def __init__(self, store: PackedStore, spectra: PackedSpectra, shape: CountShape):
        self.store, self.spectra, self.shape = store, spectra, shape
        self.layout, self.nbytes = shape.layout()
        self._fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in self.layout.items()]
        self._formula_off = np.asarray(store.formula_off)
        self._columns = [(name, np.asarray(getattr(store, name)).reshape(-1), int(np.prod(getattr(store, name).shape[1:])))
                         for name in ("formulas", "formula_mass")]
        self._mz = np.asarray(spectra.mz)

    def views(self, buf: np.ndarray) -> dict[str, np.ndarray]:
        return {k: buf[o:e].view(d).reshape(s) for k, d, s, o, e in self._fields}

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray, out: np.ndarray | None = None) -> dict:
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
        for name, src, width in self._columns:
            _copy_rows(v[name].view(src.dtype).reshape(-1), src, self._formula_off, mols, width)
        ns = len(specs)
        for k, x in (("adduct", sp.adduct_id), ("charge", sp.charge), ("pmz", sp.precursor_mz),
                     ("carrier_mass", sp.carrier_mass), ("carrier_h", sp.carrier_h)):
            v[f"s_{k}"][:ns] = x[specs]
        v["s_peaks"][:ns] = npk
        _copy_rows(v["p_mz"], self._mz, sp.off, specs, 1)
        v["i_mol"][:n_inst] = im
        v["i_spec"][:n_inst] = isp
        return {"buf": torch.from_numpy(buf), "n_spectra": n_inst}
