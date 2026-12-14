"""Every structure a list or a fit can hold, by one id: catalogue store rows [0, N), extension rows [N, N + X), library
rows [N + X, N + X + L) (`casmi.pipeline.crossfit.lists`) and corpus molecules from `mol0` on (fit positives). Per id
its count fingerprint and graph record (shared caches, read at random), packed Morgan bits, formula and mass.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from numba import njit

from casmi.core.cache import random_access, release_random
from casmi.core.chem import formula_vector, parse_formula
from casmi.models.inverse.annotate import A_KIND, KIND_PRECURSOR, N_ANN, TOL_ABS, TOL_PPM, annotate
from casmi.models.inverse.fragments import M_H, MAX_DH, _popcount, fragment_code
from casmi.pipeline.crossfit import ROOT, folds
from casmi.pipeline.crossfit.catalogue import Catalogue

from .rows import DIR

FP_CACHE = ROOT / "data/cache/rdkit-2026.03.3/fp_morgan3-4096_ap2048_tt1024"
GRAPH_CACHE = ROOT / "data/cache/rdkit-2026.03.3/molgraph_a9_b3_max128"
BITS = 2048 + 7168
WORDS = BITS // 64
BITS_COUNT = 2048 + 2 * 7168
WORDS_COUNT = BITS_COUNT // 64
PREFETCH_THREADS = int(os.environ.get("CASMI_PREFETCH_THREADS", "4"))


def _corpus_formula(formulas: list[str]) -> np.ndarray:
    out = np.zeros((len(formulas), 16), np.int16)
    for i, f in enumerate(formulas):
        with contextlib.suppress(Exception):
            out[i] = formula_vector(parse_formula(f.split("+")[0].split("-")[0]))
    return out


_POSIX_FADVISE = ctypes.CDLL(None).posix_fadvise
_POSIX_FADVISE.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
_POSIX_FADVISE.restype = ctypes.c_int


@njit(nogil=True)
def _want_nogil(fd: int, start: np.ndarray, stop: np.ndarray, item: int, advice: int) -> None:
    for i in range(len(start)):
        n = (stop[i] - start[i]) * item
        if n > 0:
            _POSIX_FADVISE(fd, start[i] * item, n, advice)


class _Random:
    """A read-only cache file read at random: mapped without readahead (a row costs its own pages), and asked for
    ahead of reading (`want`) so a batch's page reads are in flight together rather than one fault at a time."""

    def __init__(self, path, dtype):
        m = np.memmap(path, dtype, "r")
        random_access(m)
        self._mm = m
        self.a = np.asarray(m)
        self.fd = os.open(path, os.O_RDONLY)
        self.item = self.a.itemsize

    def release(self) -> None:
        fd = getattr(self, "fd", -1)
        if fd >= 0:
            _POSIX_FADVISE(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        fd = getattr(self, "fd", -1)
        if fd >= 0:
            self.fd = -1
            with contextlib.suppress(OSError):
                os.close(fd)

    def __del__(self) -> None:
        self.close()

    def want(self, start: np.ndarray, stop: np.ndarray) -> None:
        _want_nogil(self.fd, np.asarray(start, np.int64), np.asarray(stop, np.int64), self.item, os.POSIX_FADV_WILLNEED)


def build_index(lib_mol: np.ndarray) -> None:
    """Writes the id -> cache row arrays (int32) for the library order of `lib_mol`."""
    out = {}
    for kind in ("fp", "graph"):
        z = np.load(DIR / f"rows_{kind}.npz")
        out[kind] = np.concatenate([z["store"], z["ext"], z["mol"][lib_mol], z["mol"]]).astype(np.int32)
        np.save(DIR / f"index_{kind}.npy", out[kind])
    np.save(DIR / "index_lib_mol.npy", lib_mol)


class Molecules:
    def __init__(self, cat: Catalogue | None = None):
        self.cat = c = cat or Catalogue()
        self.n, self.x = c.n, c.x
        assert c.fp.dtype == np.uint64 and c.fp.shape[1] == 32
        random_access(c.fp)
        self.cat_fp = _Random(c.fp.filename, np.uint8)
        self.cat_fp_offset = c.fp.offset
        self.lib_mol = np.load(DIR / "index_lib_mol.npy")
        self.mol0 = self.n + self.x + len(self.lib_mol)
        self.fp_index = np.load(DIR / "index_fp.npy", mmap_mode="r")
        self.graph_index = np.load(DIR / "index_graph.npy", mmap_mode="r")
        random_access(self.fp_index)
        random_access(self.graph_index)
        corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "formula", "mass"]).sort("mol_id")
        self.mol_formula = _corpus_formula(corpus["formula"].to_list())
        self.mol_mass = corpus["mass"].to_numpy()
        self.mol_bits = folds.relations()["bits"]
        self.fp_off = _Random(FP_CACHE / "off.bin", np.int64)
        self.fp_idx = _Random(FP_CACHE / "idx.bin", np.uint16)
        self.fp_val = _Random(FP_CACHE / "val.bin", np.uint8)
        self.g_off = _Random(GRAPH_CACHE / "off.bin", np.int64)
        self.g_data = _Random(GRAPH_CACHE / "idx.bin", np.uint8)
        self.pack = None
        self._pack_fallback = False
        self._pool = None
        self._pool_lock = threading.Lock()

    def use_pack(self, pack, *, fallback: bool = False) -> None:
        self.pack = pack
        self._pack_fallback = fallback

    def release_cache(self, *, evict: bool = False) -> None:
        release_random()
        if evict:
            self.cat_fp.release()
            self.fp_idx.release()
            self.fp_val.release()
            self.g_data.release()

    def _pack_pos(self, ids: np.ndarray) -> np.ndarray | None:
        p = self.pack
        if p is None:
            return None
        if not self._pack_fallback:
            return p.find(ids)
        if len(p.ids) == 0:
            return None
        pos = np.searchsorted(p.ids, ids)
        ok = (pos < len(p.ids)) & (p.ids[np.minimum(pos, len(p.ids) - 1)] == ids)
        return pos if ok.all() else None

    def __len__(self) -> int:
        return self.mol0 + len(self.mol_mass)

    def _split(self, ids: np.ndarray):
        ids = np.asarray(ids, np.int64)
        return ids < self.n, (ids >= self.n) & (ids < self.n + self.x), (ids >= self.n + self.x) & (ids < self.mol0), ids >= self.mol0

    def mol_ids(self, ids: np.ndarray) -> np.ndarray:
        """Corpus molecule of library and corpus ids, -1 for catalogue rows."""
        ids = np.asarray(ids, np.int64)
        out = np.full(len(ids), -1, np.int64)
        _, _, lib, mol = self._split(ids)
        out[lib] = self.lib_mol[ids[lib] - self.n - self.x]
        out[mol] = ids[mol] - self.mol0
        return out

    def formula(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        c = self.cat
        out = np.zeros((len(ids), 16), np.int16)
        store, ext, _, _ = self._split(ids)
        out[store] = c.group_formula[np.searchsorted(c.group_off, ids[store], "right") - 1]
        out[ext] = c.ext_formula[ids[ext] - self.n]
        m = self.mol_ids(ids)
        out[m >= 0] = self.mol_formula[m[m >= 0]]
        return out

    def mass(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        c = self.cat
        out = np.zeros(len(ids))
        store, ext, _, _ = self._split(ids)
        out[store] = c.group_mass[np.searchsorted(c.group_off, ids[store], "right") - 1]
        out[ext] = c.ext_mass[ids[ext] - self.n]
        m = self.mol_ids(ids)
        out[m >= 0] = self.mol_mass[m[m >= 0]]
        return out

    def prefetch(self, ids: np.ndarray, graphs: bool = True, want_val: bool = True, threaded: bool = True) -> None:
        if self.pack is not None and not self._pack_fallback:
            return
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) == 0:
            return
        if self.pack is not None and self._pack_pos(ids) is not None:
            return
        if not threaded or PREFETCH_THREADS <= 1:
            self._prefetch(ids, graphs, want_val)
            return
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(PREFETCH_THREADS)
        parts = np.array_split(ids, PREFETCH_THREADS)
        list(self._pool.map(lambda part: self._prefetch(part, graphs, want_val), parts))

    def _prefetch(self, ids: np.ndarray, graphs: bool, want_val: bool = True) -> None:
        if len(ids) == 0:
            return
        store = ids[ids < self.n]
        if len(store):
            self.cat_fp.want(self.cat_fp_offset + store * 256, self.cat_fp_offset + store * 256 + 256)
        f = np.asarray(self.fp_index[ids], np.int64)
        self.fp_off.want(f, f + 2)
        if graphs:
            g = np.asarray(self.graph_index[ids], np.int64)
            self.g_off.want(g, g + 2)
        a, b = self.fp_off.a[f], self.fp_off.a[f + 1]
        self.fp_idx.want(a, b)
        if want_val:
            self.fp_val.want(a, b)
        if graphs:
            self.g_data.want(self.g_off.a[g], self.g_off.a[g + 1])

    def morgan(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        pos = self._pack_pos(ids)
        if pos is not None:
            return np.asarray(self.pack.morgan[pos])
        out = np.zeros((len(ids), 32), np.uint64)
        store, ext, _, _ = self._split(ids)
        if store.any():
            order = np.argsort(ids[store])
            got = np.asarray(self.cat.fp[ids[store][order]])
            out[np.flatnonzero(store)[order]] = got
        out[ext] = self.cat.ext_fp[ids[ext] - self.n]
        m = self.mol_ids(ids)
        out[m >= 0] = self.mol_bits[m[m >= 0]]
        return out

    def fingerprints(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids = np.asarray(ids, np.int64)
        pos = self._pack_pos(ids)
        if pos is not None:
            p = self.pack
            return _gather_csr(p.fp_off, p.fp_idx, p.fp_val, pos)
        rows = np.asarray(self.fp_index[ids], np.int64)
        return _gather_csr(self.fp_off.a, self.fp_idx.a, self.fp_val.a, rows)

    def fingerprint_indices(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(ids, np.int64)
        pos = self._pack_pos(ids)
        if pos is not None:
            p = self.pack
            off, idx, _ = _gather_csr(p.fp_off, p.fp_idx, p.fp_idx, pos, False)
            return off, idx
        rows = np.asarray(self.fp_index[ids], np.int64)
        off, idx, _ = _gather_csr(self.fp_off.a, self.fp_idx.a, self.fp_idx.a, rows, False)
        return off, idx

    def graphs(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(ids, np.int64)
        pos = self._pack_pos(ids)
        if pos is not None:
            p = self.pack
            off, data, _ = _gather_csr(p.g_off, p.g_data, p.g_data, pos, False)
            return data, off
        rows = np.asarray(self.graph_index[ids], np.int64)
        off, data, _ = _gather_csr(self.g_off.a, self.g_data.a, self.g_data.a, rows, False)
        return data, off


@njit(cache=True, nogil=True)
def _gather_csr(off, idx, val, rows, with_val=True):
    n = len(rows)
    out_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        out_off[i + 1] = out_off[i] + off[rows[i] + 1] - off[rows[i]]
    out_idx = np.empty(out_off[-1], idx.dtype)
    out_val = np.empty(out_off[-1] if with_val else 0, val.dtype)
    for i in range(n):
        a = off[rows[i]]
        o = out_off[i]
        for k in range(out_off[i + 1] - o):
            out_idx[o + k] = idx[a + k]
            if with_val:
                out_val[o + k] = val[a + k]
    return out_off, out_idx, out_val


@njit(cache=True, nogil=True)
def bit_words(morgan, off, idx, out):
    for i in range(len(morgan)):
        for w in range(32):
            out[i, w] = morgan[i, w]
        for w in range(32, out.shape[1]):
            out[i, w] = 0
        for k in range(off[i], off[i + 1]):
            b = 2048 + np.int64(idx[k])
            out[i, b >> 6] |= np.uint64(1) << np.uint64(b & 63)


@njit(cache=True, nogil=True)
def bit_words_count(morgan, off, idx, val, out):
    for i in range(len(morgan)):
        for w in range(32):
            out[i, w] = morgan[i, w]
        for w in range(32, out.shape[1]):
            out[i, w] = 0
        for k in range(off[i], off[i + 1]):
            j = np.int64(idx[k])
            b = 2048 + j
            out[i, b >> 6] |= np.uint64(1) << np.uint64(b & 63)
            if val[k] >= 2:
                b2 = 9216 + j
                out[i, b2 >> 6] |= np.uint64(1) << np.uint64(b2 & 63)


@njit(cache=True, nogil=True)
def annotate_keys(formulas, key_unit, key_formula, x_mz, x_delta, x_len, out):
    """Annotation of unit key_unit[k]'s cross queries (`spectra.units`: query 0 the neutral query mass) against
    formulas[key_formula[k]] into out[k] (zeroed), each query with its own scan's ion deltas."""
    for k in range(len(key_unit)):
        u, f = key_unit[k], key_formula[k]
        formula = formulas[f].astype(np.int64)
        n = x_len[u]
        done = np.zeros(n, np.bool_)
        for q in range(n):
            if done[q]:
                continue
            d0, d1 = x_delta[u, q, 0], x_delta[u, q, 1]
            same = np.zeros(n, np.bool_)
            m = 0
            for r in range(q, n):
                e0, e1 = x_delta[u, r, 0], x_delta[u, r, 1]
                if (e0 == d0 or (np.isnan(e0) and np.isnan(d0))) and (e1 == d1 or (np.isnan(e1) and np.isnan(d1))):
                    same[r] = True
                    m += 1
            mz = np.empty(m)
            at = np.empty(m, np.int64)
            j = 0
            for r in range(n):
                if same[r] and not done[r]:
                    mz[j] = x_mz[u, r]
                    at[j] = r
                    j += 1
            mz, at = mz[:j], at[:j]
            part = np.zeros((j, out.shape[2]), out.dtype)
            annotate(formula, mz, x_delta[u, q], part)
            for i in range(j):
                out[k, at[i]] = part[i]
                done[at[i]] = True
        out[k, 0, A_KIND] = KIND_PRECURSOR


@njit(cache=True, nogil=True)
def match_keys(frag_off, masses, cuts, masks, pair_mol, pair_unit, x_mz, x_len, x_delta, out_code, out_mask, out_stat):
    """`casmi.models.inverse.fragments.match_fragments` with ion deltas per query (x_delta (U, Q, 2))."""
    for p in range(len(pair_mol)):
        i, s = pair_mol[p], pair_unit[p]
        lo, hi = frag_off[i], frag_off[i + 1]
        if lo == hi:
            continue
        atoms = _popcount(masks[hi - 1, 0]) + _popcount(masks[hi - 1, 1])
        for q in range(x_len[s]):
            tol = max(TOL_PPM * 1e-6 * x_mz[s, q], TOL_ABS)
            best_pen, best_err, code, n = 255, np.inf, 0, 0
            u0, u1 = np.uint64(0), np.uint64(0)
            for k in range(2):
                d = x_delta[s, q, k]
                if np.isnan(d):
                    continue
                for dh in range(-MAX_DH, MAX_DH + 1):
                    target = x_mz[s, q] - d - dh * M_H
                    j = lo + np.searchsorted(masses[lo:hi], target - tol)
                    while j < hi and masses[j] <= target + tol:
                        n += 1
                        pen = cuts[j] + abs(dh)
                        err = target - masses[j]
                        if pen < best_pen:
                            best_pen, best_err, u0, u1 = pen, np.inf, np.uint64(0), np.uint64(0)
                        if pen == best_pen:
                            u0 |= masks[j, 0]
                            u1 |= masks[j, 1]
                            if abs(err) < abs(best_err):
                                best_err, code = err, fragment_code(cuts[j], dh, k)
                        j += 1
            if n:
                out_code[p, q] = code
                out_mask[p, q, 0], out_mask[p, q, 1] = u0, u1
                out_stat[p, q, 0] = np.log1p(n)
                out_stat[p, q, 1] = (_popcount(u0) + _popcount(u1)) / atoms
                out_stat[p, q, 2] = best_err / tol


@njit(cache=True, nogil=True)
def match_keys_core(frag_off, masses, cuts, masks, pair_mol, pair_unit, x_mz, x_len, x_delta, out_code, out_mask,
                    out_core, out_stat):
    for p in range(len(pair_mol)):
        i, s = pair_mol[p], pair_unit[p]
        lo, hi = frag_off[i], frag_off[i + 1]
        if lo == hi:
            continue
        atoms = _popcount(masks[hi - 1, 0]) + _popcount(masks[hi - 1, 1])
        for q in range(x_len[s]):
            tol = max(TOL_PPM * 1e-6 * x_mz[s, q], TOL_ABS)
            best_pen, best_err, code, n = 255, np.inf, 0, 0
            u0, u1 = np.uint64(0), np.uint64(0)
            c0, c1 = np.uint64(0), np.uint64(0)
            for k in range(2):
                d = x_delta[s, q, k]
                if np.isnan(d):
                    continue
                for dh in range(-MAX_DH, MAX_DH + 1):
                    target = x_mz[s, q] - d - dh * M_H
                    j = lo + np.searchsorted(masses[lo:hi], target - tol)
                    while j < hi and masses[j] <= target + tol:
                        n += 1
                        pen = cuts[j] + abs(dh)
                        err = target - masses[j]
                        if pen < best_pen:
                            best_pen, best_err = pen, np.inf
                            u0, u1 = masks[j, 0], masks[j, 1]
                            c0, c1 = masks[j, 0], masks[j, 1]
                        elif pen == best_pen:
                            u0 |= masks[j, 0]
                            u1 |= masks[j, 1]
                            c0 &= masks[j, 0]
                            c1 &= masks[j, 1]
                        if pen == best_pen and abs(err) < abs(best_err):
                            best_err, code = err, fragment_code(cuts[j], dh, k)
                        j += 1
            if n:
                out_code[p, q] = code
                out_mask[p, q, 0], out_mask[p, q, 1] = u0, u1
                out_core[p, q, 0], out_core[p, q, 1] = c0, c1
                out_stat[p, q, 0] = np.log1p(n)
                out_stat[p, q, 1] = (_popcount(u0) + _popcount(u1)) / atoms
                out_stat[p, q, 2] = best_err / tol


__all__ = ["BITS", "BITS_COUNT", "N_ANN", "WORDS", "WORDS_COUNT", "Molecules", "annotate_keys", "bit_words",
           "bit_words_count", "build_index", "match_keys", "match_keys_core"]
