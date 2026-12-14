from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi.core import device as casmi_device
from casmi.core.cache import random_access
from casmi.core.chem import (
    ELECTRON,
    PROTON,
    normalize_adduct_alias,
    parse_adduct,
)
from casmi.core.isotopes import DEFAULT_TOL_DA, _extract_scan
from casmi.core.molgraph import encode as encode_graph
from casmi.core.runtime import deadline_exceeded, shard_workers
from casmi.core.spectra import AdductVocab
from casmi.models.inverse.fingerprint import fingerprint
from casmi.nn import batchbuf
from casmi.pipeline.crossfit import catalogue, lists, pack
from casmi.pipeline.crossfit.entropy import TOL as ENTROPY_TOL
from casmi.pipeline.crossfit.entropy import clean as clean_spectrum
from casmi.pipeline.crossfit.entropy import score_pairs as entropy_score_pairs
from casmi.pipeline.crossfit.serve import (
    _atomic_write_text,
    _dedup_top_k,
    _find_unique,
    _parse_ce,
    _resolve_ident_path,
)
from casmi.pipeline.crossfit.serve_physics import (
    is_multimer_adduct,
    reconcile_bag_neutral_mass,
)

from .batch import GRAPH_ROW, FragmentCache, Shape, fill_molecules, fill_pairs
from .model import BagConfig, BagModel
from .molecules import WORDS, WORDS_COUNT, _gather_csr, _want_nogil, bit_words, bit_words_count
from .spectra import CROSS_PEAKS, MAX_SCANS, UnitShape, units

TOPK = 64
MOL_CHUNK = 4096
EVAL_UNITS = 256
EVAL_ROWS = 144
CROSS_UNITS = 32
CROSS_GRAPH_ROWS = 2500
ROW_CHUNK = 8192
MAX_ROWS = 250_000
MAX_BAGS = 256
SHARD_SIZE = 1_000_000


def _pack_test_spectra(df: pl.DataFrame, adduct_names: list[str]) -> tuple[SimpleNamespace, np.ndarray, list[str], list[list[int]]]:
    n = df.height
    adduct_vocab = {name: i for i, name in enumerate(adduct_names)}
    mz = np.zeros((n, pack.PEAKS), np.float32)
    inten = np.zeros((n, pack.PEAKS), np.float32)
    count = np.zeros(n, np.int64)
    precursor = np.zeros(n, np.float64)
    neutral = np.full(n, np.nan, np.float64)
    adduct = np.zeros(n, np.int64)
    positive = np.ones(n, np.bool_)
    ce = np.zeros((n, 3), np.float32)
    has_ce = np.zeros(n, np.bool_)
    raw_iso_table = np.zeros((n, 6), np.float32)
    scan_iso_ok = np.ones(n, np.bool_)

    parsed_vocab = [parse_adduct(a) for a in adduct_names]
    pos_vocab = np.array([p.charge > 0 for p in parsed_vocab], np.bool_)
    charge_vocab = np.array([max(abs(p.charge), 1) for p in parsed_vocab], np.int64)
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    ion_col = df["ionization_mode"].to_list() if "ionization_mode" in df.columns else [None] * n
    ce_col = df["collision_energy_ev"].to_list() if "collision_energy_ev" in df.columns else [None] * n
    mids = df["molecule_id"].to_list()

    for i in range(n):
        m_arr64 = np.asarray(mzs_col[i] or [], dtype=np.float64)
        it_arr64 = np.asarray(its_col[i] or [], dtype=np.float64)
        pmz_raw = pmz_col[i]
        pmz = float("nan")
        z_scan = 1
        is_mult = False
        if pmz_raw is not None and np.isfinite(float(pmz_raw)):
            pmz = float(pmz_raw)
            precursor[i] = pmz
            ion_str = str(ion_col[i] or "").strip().lower()
            is_neg_ion = ion_str.startswith("neg") or ion_str == "-"
            raw_add = add_col[i]
            add_name = str(raw_add) if raw_add else ("[M-H]-" if is_neg_ion else "[M+H]+")
            add_norm = normalize_adduct_alias(add_name) or add_name
            pa = parse_adduct(add_norm)
            is_mult = is_multimer_adduct(add_norm, pa)
            in_vocab = (add_name in adduct_vocab) or (add_norm in adduct_vocab)
            scan_iso_ok[i] = (not is_mult) and in_vocab
            fallback_add = "[M-H]-" if ((pa is not None and pa.charge < 0) or add_norm.endswith("-") or is_neg_ion) else "[M+H]+"
            aid = adduct_vocab.get(
                add_name,
                adduct_vocab.get(add_norm, adduct_vocab.get(fallback_add, adduct_vocab.get("[M+H]+", 0))),
            )
            z_scan = int(charge_vocab[aid])
            adduct[i] = aid
            positive[i] = bool(pos_vocab[aid])
            neutral[i] = pa.neutral_mass(pmz) if pa is not None else pmz
        k = min(len(m_arr64), len(it_arr64))
        if k > 0:
            m_arr64, it_arr64 = m_arr64[:k], it_arr64[:k]
            valid_p = np.isfinite(m_arr64) & (m_arr64 > 0) & np.isfinite(it_arr64) & (it_arr64 > 0)
            m_arr64, it_arr64 = m_arr64[valid_p], it_arr64[valid_p]
            if len(m_arr64) > 0 and np.isfinite(pmz):
                if bool(scan_iso_ok[i]):
                    r0, r1, r2h, r2c, r3, rh = _extract_scan(
                        pmz, m_arr64, it_arr64, 0, len(m_arr64), DEFAULT_TOL_DA, z_scan
                    )
                    raw_iso_table[i, 0] = r0
                    raw_iso_table[i, 1] = r1
                    raw_iso_table[i, 2] = r2h
                    raw_iso_table[i, 3] = r2c
                    raw_iso_table[i, 4] = r3
                    raw_iso_table[i, 5] = rh
                below = m_arr64 <= pmz + 2.5
                if below.any():
                    m_arr64, it_arr64 = m_arr64[below], it_arr64[below]
            m_arr = m_arr64.astype(np.float32)
            it_arr = it_arr64.astype(np.float32)
            if len(m_arr) > 0:
                if len(m_arr) > 1 and not np.all(m_arr[:-1] <= m_arr[1:]):
                    ord_mz = np.argsort(m_arr, kind="mergesort")
                    m_arr, it_arr = m_arr[ord_mz], it_arr[ord_mz]
                if len(m_arr) > pack.PEAKS:
                    if np.isfinite(pmz):
                        iso_mask = (m_arr >= (pmz - 0.05)) & (m_arr <= (pmz + 2.5))
                        iso_idx = np.flatnonzero(iso_mask)
                        if len(iso_idx) > 0:
                            max_iso = min(12, max(1, pack.PEAKS // 4))
                            iso_keep = (
                                iso_idx
                                if len(iso_idx) <= max_iso
                                else iso_idx[np.argsort(-it_arr[iso_idx], kind="stable")[:max_iso]]
                            )
                            other_idx = np.flatnonzero(~iso_mask)
                            rem = pack.PEAKS - len(iso_keep)
                            if len(other_idx) >= rem:
                                other_keep = other_idx[np.argsort(-it_arr[other_idx], kind="stable")[:rem]]
                                keep = np.sort(np.concatenate([iso_keep, other_keep]))
                            else:
                                taken = np.zeros(len(m_arr), dtype=np.bool_)
                                taken[iso_keep] = True
                                taken[other_idx] = True
                                extra_idx = np.flatnonzero(~taken)
                                extra_rem = pack.PEAKS - len(iso_keep) - len(other_idx)
                                extra_keep = extra_idx[np.argsort(-it_arr[extra_idx], kind="stable")[:extra_rem]]
                                keep = np.sort(np.concatenate([iso_keep, other_idx, extra_keep]))
                        else:
                            keep = np.sort(np.argsort(-it_arr, kind="stable")[: pack.PEAKS])
                    else:
                        keep = np.sort(np.argsort(-it_arr, kind="stable")[: pack.PEAKS])
                else:
                    keep = np.arange(len(m_arr))
                it_keep = it_arr[keep]
                top = float(it_keep.max())
                mz[i, : len(keep)] = m_arr[keep]
                inten[i, : len(keep)] = np.clip(it_keep / top, 0.0, 1.0)
                count[i] = len(keep)
        c0, c1, c2, ok = _parse_ce(ce_col[i])
        ce[i] = (c0, c1, c2)
        has_ce[i] = ok

    vocab = AdductVocab(adduct_names)
    deltas = np.stack([
        np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
        for c, m in zip(vocab.charge.tolist(), vocab.carrier_mass.tolist(), strict=True)
    ])
    charge = np.maximum(np.abs(vocab.charge), 1).astype(np.int64)
    spectra = SimpleNamespace(
        mz=mz, inten=inten, count=count, precursor=precursor, neutral=neutral,
        adduct=adduct, positive=positive, ce=ce, has_ce=has_ce, names=adduct_names, deltas=deltas, charge=charge,
        raw_iso_table=raw_iso_table, scan_iso_ok=scan_iso_ok,
    )
    by_mol: dict[str, list[int]] = {}
    for idx, mid in enumerate(mids):
        by_mol.setdefault(str(mid), []).append(idx)
    mol_ids = list(by_mol.keys())
    scan_groups = [by_mol[m] for m in mol_ids]
    return spectra, neutral, mol_ids, scan_groups


class ShardMolecules:
    def __init__(self, cat: catalogue.Catalogue, db_row_path: Path, shard_root: Path):
        self._shards: dict[int, tuple] = {}
        self._shard_fds: dict[int, tuple[int, int, int, int, int, int]] = {}
        self._shard_lock = threading.Lock()
        self.cat = cat
        self.n, self.x = cat.n, cat.x
        self.db_row = np.load(db_row_path, mmap_mode="r")
        random_access(self.db_row)
        self.shard_root = shard_root
        self._shard_dirs: dict[int, Path] = {}
        for dirpath, dirnames, _ in os.walk(shard_root, followlinks=True):
            keep = []
            for name in dirnames:
                if name.startswith("shard-") and len(name) == 9 and name[6:].isdigit():
                    d = Path(dirpath) / name
                    if (d / "fp_off.npy").is_file():
                        self._shard_dirs[int(name[6:])] = d
                else:
                    keep.append(name)
            dirnames[:] = keep
        if not self._shard_dirs:
            raise FileNotFoundError(f"no shards found under {shard_root}")
        self._ext_smi = cat.ext["smiles"].to_list() if cat.x else []
        self._ext_fp_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._ext_g_cache: dict[int, np.ndarray] = {}
        self._ext_lock = threading.Lock()

    def close(self) -> None:
        with self._shard_lock:
            for fds in self._shard_fds.values():
                for fd in (fds[0], fds[2], fds[4]):
                    with contextlib.suppress(OSError):
                        os.close(fd)
            self._shard_fds.clear()

    def __del__(self) -> None:
        self.close()

    def _shard(self, sid: int):
        got = self._shards.get(sid)
        if got is not None:
            return got
        with self._shard_lock:
            got = self._shards.get(sid)
            if got is not None:
                return got
            d = self._shard_dirs.get(sid)
            if d is None:
                raise FileNotFoundError(f"missing shard {sid:03d} under {self.shard_root}")
            fp_off = np.load(d / "fp_off.npy", mmap_mode="r")
            fp_idx = np.load(d / "fp_idx.npy", mmap_mode="r")
            fp_val = np.load(d / "fp_val.npy", mmap_mode="r")
            g_off = np.load(d / "graph_off.npy", mmap_mode="r")
            g_idx = np.load(d / "graph_idx.npy", mmap_mode="r")
            for arr in (fp_off, fp_idx, fp_val, g_off, g_idx):
                random_access(arr)
            opened: list[int] = []
            try:
                fd_fi = os.open(d / "fp_idx.npy", os.O_RDONLY)
                opened.append(fd_fi)
                fd_fv = os.open(d / "fp_val.npy", os.O_RDONLY)
                opened.append(fd_fv)
                fd_gi = os.open(d / "graph_idx.npy", os.O_RDONLY)
                opened.append(fd_gi)
                self._shard_fds[sid] = (fd_fi, int(fp_idx.offset), fd_fv, int(fp_val.offset), fd_gi, int(g_idx.offset))
            except OSError:
                for fd in opened:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            got = (np.asarray(fp_off), np.asarray(fp_idx), np.asarray(fp_val), np.asarray(g_off), np.asarray(g_idx))
            self._shards[sid] = got
            return got

    def _ext_fp(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        got = self._ext_fp_cache.get(idx)
        if got is not None:
            return got
        with self._ext_lock:
            got = self._ext_fp_cache.get(idx)
            if got is None:
                fi, fv = fingerprint(self._ext_smi[idx])
                got = (np.asarray(fi, np.uint16), np.asarray(fv, np.uint8))
                self._ext_fp_cache[idx] = got
            return got

    def _ext_graph(self, idx: int) -> np.ndarray:
        got = self._ext_g_cache.get(idx)
        if got is not None:
            return got
        with self._ext_lock:
            got = self._ext_g_cache.get(idx)
            if got is None:
                rec = encode_graph(self._ext_smi[idx])
                got = np.asarray(rec, np.uint8).copy() if len(rec) else np.zeros(3, np.uint8)
                self._ext_g_cache[idx] = got
            return got

    def prefetch(self, ids: np.ndarray, graphs: bool = True, want_val: bool = True, threaded: bool = False) -> None:
        ids = np.asarray(ids, np.int64)
        st = ids[ids < self.n]
        if len(st) == 0:
            return
        drs = np.asarray(self.db_row[st], np.int64)
        sids = drs // SHARD_SIZE
        locs = drs % SHARD_SIZE
        advice = os.POSIX_FADV_WILLNEED
        for sid in np.unique(sids).tolist():
            fp_off, _, _, g_off, _ = self._shard(sid)
            fds = self._shard_fds.get(sid)
            if fds is None:
                continue
            fd_fi, off_fi, fd_fv, off_fv, fd_gi, off_gi = fds
            loc = locs[sids == sid]
            a = np.asarray(fp_off[loc], np.int64)
            b = np.asarray(fp_off[loc + 1], np.int64)
            _want_nogil(fd_fi, off_fi + a * 2, off_fi + b * 2, 1, advice)
            if want_val:
                _want_nogil(fd_fv, off_fv + a, off_fv + b, 1, advice)
            if graphs:
                ga = np.asarray(g_off[loc], np.int64)
                gb = np.asarray(g_off[loc + 1], np.int64)
                _want_nogil(fd_gi, off_gi + ga, off_gi + gb, 1, advice)

    def formula(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        out = np.zeros((len(ids), 16), np.int16)
        st = ids < self.n
        ex = ~st
        if st.any():
            out[st] = self.cat.group_formula[np.searchsorted(self.cat.group_off, ids[st], "right") - 1]
        if ex.any():
            out[ex] = self.cat.ext_formula[ids[ex] - self.n]
        return out

    def mass(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        out = np.zeros(len(ids), np.float64)
        st = ids < self.n
        ex = ~st
        if st.any():
            out[st] = self.cat.group_mass[np.searchsorted(self.cat.group_off, ids[st], "right") - 1]
        if ex.any():
            out[ex] = self.cat.ext_mass[ids[ex] - self.n]
        return out

    def morgan(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, np.int64)
        out = np.zeros((len(ids), 32), np.uint64)
        st = ids < self.n
        ex = ~st
        if st.any():
            order = np.argsort(ids[st])
            out[np.flatnonzero(st)[order]] = np.asarray(self.cat.fp[ids[st][order]])
        if ex.any():
            out[ex] = self.cat.ext_fp[ids[ex] - self.n]
        return out

    def fingerprints(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids = np.asarray(ids, np.int64)
        n = len(ids)
        idx_parts: list[np.ndarray | None] = [None] * n
        val_parts: list[np.ndarray | None] = [None] * n
        st_pos = np.flatnonzero(ids < self.n)
        if len(st_pos):
            drs = np.asarray(self.db_row[ids[st_pos]], np.int64)
            sids = drs // SHARD_SIZE
            locs = drs % SHARD_SIZE
            for sid in np.unique(sids).tolist():
                sel = np.flatnonzero(sids == sid)
                fp_off, fp_idx, fp_val, _, _ = self._shard(sid)
                off_s, idx_s, val_s = _gather_csr(fp_off, fp_idx, fp_val, locs[sel], True)
                for j, p in enumerate(st_pos[sel].tolist()):
                    a, b = int(off_s[j]), int(off_s[j + 1])
                    idx_parts[p] = idx_s[a:b]
                    val_parts[p] = val_s[a:b]
        for p in np.flatnonzero(ids >= self.n).tolist():
            idx_parts[p], val_parts[p] = self._ext_fp(int(ids[p] - self.n))
        lens = np.array([len(x) for x in idx_parts], np.int64)
        out_off = np.r_[0, np.cumsum(lens)]
        out_idx = np.concatenate(idx_parts) if out_off[-1] else np.zeros(0, np.uint16)
        out_val = np.concatenate(val_parts) if out_off[-1] else np.zeros(0, np.uint8)
        return out_off, out_idx, out_val

    def fingerprint_indices(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(ids, np.int64)
        n = len(ids)
        idx_parts: list[np.ndarray | None] = [None] * n
        st_pos = np.flatnonzero(ids < self.n)
        if len(st_pos):
            drs = np.asarray(self.db_row[ids[st_pos]], np.int64)
            sids = drs // SHARD_SIZE
            locs = drs % SHARD_SIZE
            for sid in np.unique(sids).tolist():
                sel = np.flatnonzero(sids == sid)
                fp_off, fp_idx, _, _, _ = self._shard(sid)
                off_s, idx_s, _ = _gather_csr(fp_off, fp_idx, fp_idx, locs[sel], False)
                for j, p in enumerate(st_pos[sel].tolist()):
                    a, b = int(off_s[j]), int(off_s[j + 1])
                    idx_parts[p] = idx_s[a:b]
        for p in np.flatnonzero(ids >= self.n).tolist():
            idx_parts[p], _ = self._ext_fp(int(ids[p] - self.n))
        lens = np.array([len(x) for x in idx_parts], np.int64)
        out_off = np.r_[0, np.cumsum(lens)]
        out_idx = np.concatenate(idx_parts) if out_off[-1] else np.zeros(0, np.uint16)
        return out_off, out_idx

    def graphs(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(ids, np.int64)
        n = len(ids)
        g_parts: list[np.ndarray | None] = [None] * n
        st_pos = np.flatnonzero(ids < self.n)
        if len(st_pos):
            drs = np.asarray(self.db_row[ids[st_pos]], np.int64)
            sids = drs // SHARD_SIZE
            locs = drs % SHARD_SIZE
            for sid in np.unique(sids).tolist():
                sel = np.flatnonzero(sids == sid)
                _, _, _, g_off, g_idx = self._shard(sid)
                off_s, data_s, _ = _gather_csr(g_off, g_idx, g_idx, locs[sel], False)
                for j, p in enumerate(st_pos[sel].tolist()):
                    a, b = int(off_s[j]), int(off_s[j + 1])
                    g_parts[p] = data_s[a:b]
        for p in np.flatnonzero(ids >= self.n).tolist():
            g_parts[p] = self._ext_graph(int(ids[p] - self.n))
        lens = np.array([len(x) for x in g_parts], np.int64)
        out_off = np.r_[0, np.cumsum(lens)]
        out_data = np.concatenate(g_parts) if out_off[-1] else np.zeros(0, np.uint8)
        return out_data, out_off


def _device(buf: np.ndarray, shape: Shape, dev: torch.device) -> dict[str, torch.Tensor]:
    return batchbuf.views(torch.from_numpy(buf).to(dev, non_blocking=False), shape.layout()[0])


class ServeEngine:
    def __init__(
        self,
        model: BagModel,
        mols,
        spectra,
        dev: torch.device,
        row_len: int = 512,
        total_peaks: int = 384,
        cuts: int | None = None,
        eval_units: int = EVAL_UNITS,
        eval_rows: int = EVAL_ROWS,
        cross_units: int = CROSS_UNITS,
        cross_mols: int | None = None,
        cross_graph_rows: int = CROSS_GRAPH_ROWS,
        frag_cache: FragmentCache | None = None,
        pool: ThreadPoolExecutor | None = None,
    ):
        self.model = model
        self.mols = mols
        self.spectra = spectra
        self.dev = dev
        self.amp_dtype = casmi_device.amp_dtype(dev) if dev.type == "cuda" else torch.float32
        self.multi = model.cfg.multi
        self.total = total_peaks
        self.cuts = model.cfg.fragment_cuts if cuts is None else cuts
        self.raw_iso = bool(getattr(model.cfg, "raw_iso", False))
        self.raw_iso_m2 = bool(getattr(model.cfg, "raw_iso_m2", False))
        self.balanced_cross_pool = bool(getattr(model.cfg, "balanced_cross_pool", False))
        self.count_bits = bool(getattr(model.cfg, "count_bits", False))
        self.cross_bit_summary = bool(getattr(model.cfg, "cross_bit_summary", False))
        self.cross_peaks = int(getattr(model.cfg, "cross_peaks", CROSS_PEAKS))
        self.words = WORDS_COUNT if self.count_bits else WORDS
        self.cross = model.cross is not None
        if self.cross and self.cuts:
            self.frag_cache = frag_cache if frag_cache is not None else FragmentCache(32768)
        else:
            self.frag_cache = None
        self.eval_units = eval_units
        self.cross_units = cross_units
        self.mol_shape = Shape(UnitShape(1, 1, 8, cross_peaks=self.cross_peaks), MOL_CHUNK + 1, MOL_CHUNK * 420,
                               1500, 0, 0, False, words=self.words, cross_peaks=self.cross_peaks)
        self.unit_shape = Shape(UnitShape(eval_units, eval_rows, row_len, cross_peaks=self.cross_peaks), 2, 64, 2,
                                0, 0, False, False, words=self.words, cross_peaks=self.cross_peaks)
        self.cross_mols = cross_units * (2 * TOPK + 1) if cross_mols is None else cross_mols
        self.cross_shape = Shape(
            UnitShape(cross_units, max(cross_units * 400 // row_len + 8, 4), row_len, cross_peaks=self.cross_peaks),
            self.cross_mols + 1, (self.cross_mols + 1) * 420, cross_graph_rows, self.cross_mols, 0, True,
            words=self.words, cross_peaks=self.cross_peaks,
        )
        self._owns_pool = pool is None
        self.pool = ThreadPoolExecutor(4) if pool is None else pool

    def close(self) -> None:
        if self._owns_pool:
            self.pool.shutdown(wait=True)

    def _mol_buffers(self, ids: np.ndarray):
        out = []
        self.mols.prefetch(ids, True)
        todo = np.arange(len(ids))
        while len(todo):
            take = todo[:MOL_CHUNK]
            buf = self.mol_shape.empty()
            v = self.mol_shape.views(buf)
            ok, graphs = fill_molecules(v, self.mols, ids[take], np.arange(len(take)), count_bits=self.count_bits)
            if ok.any():
                out.append((buf, take[ok], np.flatnonzero(ok)))
            retry = ~ok
            if graphs[0] is not None and graphs[1] is not None:
                g_data, g_off = graphs
                glens = np.diff(g_off)
                heads = (
                    np.asarray(g_data[np.minimum(g_off[:-1], max(len(g_data) - 1, 0))], np.int64)
                    if len(g_data)
                    else np.zeros(len(take), np.int64)
                )
                retry &= (glens > 0) & (heads > 0)
            assert ok.any() or not retry.any()
            todo = np.r_[take[retry], todo[MOL_CHUNK:]]
        return out

    def _words_chunk(self, ids: np.ndarray) -> np.ndarray:
        if hasattr(self.mols, "prefetch"):
            self.mols.prefetch(ids, False, want_val=self.count_bits, threaded=False)
        if self.count_bits:
            off, idx, val = self.mols.fingerprints(ids)
            words = np.zeros((len(ids), WORDS_COUNT), np.uint64)
            bit_words_count(self.mols.morgan(ids), off, idx, val, words)
        else:
            if hasattr(self.mols, "fingerprint_indices"):
                off, idx = self.mols.fingerprint_indices(ids)
            else:
                off, idx, _ = self.mols.fingerprints(ids)
            words = np.zeros((len(ids), WORDS), np.uint64)
            bit_words(self.mols.morgan(ids), off, idx, words)
        return words.view(np.int64)

    @torch.no_grad()
    def embed_rows(self, ids: np.ndarray) -> tuple[torch.Tensor | None, torch.Tensor]:
        n = len(ids)
        words = torch.zeros(n, self.words, device=self.dev, dtype=torch.int64)
        if not self.model.cfg.use_ret:
            chunk = 4 * MOL_CHUNK
            futures = [self.pool.submit(self._words_chunk, ids[a:a + chunk]) for a in range(0, n, chunk)]
            for a, f in zip(range(0, n, chunk), futures, strict=True):
                w = f.result()
                words[a:a + len(w)] = torch.from_numpy(w).to(self.dev)
            return None, words
        emb = torch.zeros(n, self.model.cfg.d_embed, device=self.dev, dtype=self.amp_dtype)
        filled = np.zeros(n, dtype=np.bool_)
        futures = [self.pool.submit(self._mol_buffers, ids[a:a + 4 * MOL_CHUNK]) for a in range(0, n, 4 * MOL_CHUNK)]
        for a, f in zip(range(0, n, 4 * MOL_CHUNK), futures, strict=True):
            for buf, at, slot in f.result():
                v = _device(buf, self.mol_shape, self.dev)
                use_amp = self.dev.type == "cuda" and self.amp_dtype in (torch.float16, torch.bfloat16)
                with torch.autocast(self.dev.type, dtype=self.amp_dtype if use_amp else torch.float32, enabled=use_amp):
                    e, _, _ = self.model.molecules(v)
                idx_np = a + at
                filled[idx_np] = True
                pos = torch.from_numpy(idx_np).to(self.dev)
                sl = torch.from_numpy(slot).to(self.dev)
                emb[pos] = e[sl].to(self.amp_dtype)
                words[pos] = v["words"][sl]
        missing = np.flatnonzero(~filled)
        if len(missing):
            chunk_w = 4 * MOL_CHUNK
            for a_m in range(0, len(missing), chunk_w):
                sl_m = missing[a_m : a_m + chunk_w]
                w_m = self._words_chunk(ids[sl_m])
                words[torch.from_numpy(sl_m).to(self.dev)] = torch.from_numpy(w_m).to(self.dev)
        return emb, words

    @torch.no_grad()
    def encode_units(self, scans: np.ndarray, mass: np.ndarray) -> dict[str, torch.Tensor]:
        n = len(scans)
        outs: dict[str, list] = {}
        order = []
        todo = np.arange(n)
        while len(todo):
            take = todo[: self.eval_units]
            buf = self.unit_shape.empty()
            v = self.unit_shape.views(buf)
            info = units(self.spectra, self.unit_shape.units, v, scans[take], mass[take], self.multi, self.total,
                         raw_iso=self.raw_iso, raw_iso_m2=self.raw_iso_m2,
                         balanced_cross_pool=self.balanced_cross_pool)
            ok = info["fit"]
            assert ok.any()
            d = _device(buf, self.unit_shape, self.dev)
            use_amp = self.dev.type == "cuda" and self.amp_dtype in (torch.float16, torch.bfloat16)
            with torch.autocast(self.dev.type, dtype=self.amp_dtype if use_amp else torch.float32, enabled=use_amp):
                u, _ = self.model.units(d)
            for k, t in u.items():
                outs.setdefault(k, []).append(t[: len(take)][torch.from_numpy(ok).to(self.dev)].float())
            order.append(take[ok])
            todo = np.r_[take[~ok], todo[self.eval_units :]]
        at = np.concatenate(order)
        inv = torch.from_numpy(np.argsort(at)).to(self.dev)
        return {k: torch.cat(v)[inv] for k, v in outs.items()}

    def _cross_buffer(self, scans, mass, cand, *, return_aux: bool = False):
        sh = self.cross_shape
        if sum(len(c) for c in cand) > self.cross_mols:
            return None
        buf = sh.empty()
        v = sh.views(buf)
        info = units(self.spectra, sh.units, v, scans, mass, self.multi, self.total,
                     raw_iso=self.raw_iso, raw_iso_m2=self.raw_iso_m2,
                     balanced_cross_pool=self.balanced_cross_pool)
        if not info["fit"].all():
            return None
        ids = np.concatenate(cand)
        bag_of = np.repeat(np.arange(len(cand)), [len(c) for c in cand])
        if hasattr(self.mols, "prefetch"):
            self.mols.prefetch(ids, True, want_val=True, threaded=False)
        ok, graphs = fill_molecules(
            v, self.mols, ids, np.arange(len(ids)),
            write_words=self.cross_bit_summary, count_bits=self.count_bits,
        )
        if not ok.all():
            return None
        g_kind_r = v["g_kind"].reshape(sh.graph_rows, GRAPH_ROW)
        used = np.flatnonzero(g_kind_r.any(axis=1))
        active_r = int(used[-1]) + 1 if len(used) else 1
        active_r = min(sh.graph_rows, ((active_r + 63) // 64) * 64)
        pair_unit = bag_of
        pair_mol = np.arange(len(ids))
        formula = self.mols.formula(ids)
        fill_pairs(v, self.mols, graphs, pair_mol, pair_unit, pair_mol, formula, info, self.cuts,
                   mol_ids=ids, frag_cache=self.frag_cache)
        splits = np.cumsum([len(c) for c in cand])[:-1]
        if return_aux:
            return buf, splits, len(ids), active_r, (scans, mass, ids, bag_of, graphs, formula)
        return buf, splits, len(ids), active_r

    def _repack_cross_units_inplace(self, buf: np.ndarray, aux: tuple) -> bool:
        scans, mass, ids, bag_of, graphs, formula = aux
        sh = self.cross_shape
        v = sh.views(buf)
        u_fields = tuple(sh.units.fields().keys())
        saved_u = {k: v[k].copy() for k in u_fields}
        for k in u_fields:
            v[k].fill(0)
        info = units(self.spectra, sh.units, v, scans, mass, self.multi, self.total,
                     raw_iso=self.raw_iso, raw_iso_m2=self.raw_iso_m2,
                     balanced_cross_pool=self.balanced_cross_pool)
        if not info["fit"].all():
            for k in u_fields:
                v[k][:] = saved_u[k]
            return False
        pair_mol = np.arange(len(ids))
        fill_pairs(v, self.mols, graphs, pair_mol, bag_of, pair_mol, formula, info, self.cuts,
                   mol_ids=ids, frag_cache=self.frag_cache)
        return True

    def _pack_cross_items(
        self,
        scans: np.ndarray,
        mass: np.ndarray,
        cand: list[np.ndarray],
        *,
        return_aux: bool = False,
    ) -> list[tuple]:
        items: list[tuple[int, int, int, np.ndarray]] = [
            (i, 0, len(c), c) for i, c in enumerate(cand) if len(c) > 0
        ]
        if not items:
            return []
        groups: list[list[tuple[int, int, int, np.ndarray]]] = []
        cur: list[tuple[int, int, int, np.ndarray]] = []
        size = 0
        for it in items:
            clen = len(it[3])
            if cur and (len(cur) == self.cross_units or size + clen > self.cross_mols):
                groups.append(cur)
                cur = []
                size = 0
            cur.append(it)
            size += clen
        if cur:
            groups.append(cur)

        def _submit(grp: list[tuple[int, int, int, np.ndarray]]):
            b_idx = np.asarray([x[0] for x in grp], dtype=np.int64)
            return grp, self.pool.submit(
                self._cross_buffer, scans[b_idx], mass[b_idx], [x[3] for x in grp], return_aux=return_aux
            )

        packed: list[tuple] = []
        todo = [_submit(g) for g in groups]
        while todo:
            grp, fut = todo.pop(0)
            got = fut.result()
            if got is None:
                if len(grp) > 1:
                    h = len(grp) // 2
                    todo = [_submit(grp[:h]), _submit(grp[h:])] + todo
                    continue
                bi, lo, hi, c0 = grp[0]
                if len(c0) <= 1:
                    continue
                half = max(1, len(c0) // 2)
                left_it = (bi, lo, lo + half, c0[:half])
                right_it = (bi, lo + half, hi, c0[half:])
                todo = [_submit([left_it]), _submit([right_it])] + todo
                continue
            meta = [(x[0], x[1], x[2]) for x in grp]
            if return_aux:
                buf, splits, P, active_r, aux = got
                packed.append((meta, buf, splits, P, active_r, aux))
            else:
                buf, splits, P, active_r = got
                packed.append((meta, buf, splits, P, active_r))
        return packed

    def _cross_pair_chunk(self) -> int:
        if os.environ.get("CASMI_SIMULATE_T4") == "1" or os.environ.get("CASMI_FORCE_STAGE_GPU") == "1":
            return 256
        if self.dev.type == "cuda" and torch.cuda.get_device_properties(self.dev).total_memory <= 18 * (1024**3):
            return 256
        return 512

    def _run_cross_microbatched(
        self,
        model: BagModel,
        v: dict[str, torch.Tensor],
        v_mol: dict[str, torch.Tensor],
        P: int,
        eff_amp: torch.dtype,
        *,
        return_physics: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        if P <= 0:
            z = np.zeros(0, dtype=np.float64)
            if return_physics:
                return z, np.zeros((0, 14), dtype=np.float32), np.zeros((0, 36), dtype=np.float32)
            return z
        use_amp = self.dev.type == "cuda" and eff_amp in (torch.float16, torch.bfloat16)
        p_chunk = self._cross_pair_chunk()
        pair_keys = tuple(k for k in ("x_ann", "x_frag", "x_fstat", "x_fmask", "x_fcore") if k in v)
        with torch.autocast(self.dev.type, dtype=eff_amp if use_amp else torch.float32, enabled=use_amp):
            u, x = model.units(v)
            _, states, valid = model.molecules(v_mol)
            if p_chunk >= P:
                v_sub = dict(v)
                for k in pair_keys:
                    v_sub[k] = v[k][:P]
                pu = v["pair_unit"][:P].long()
                pm = v["pair_mol"][:P].long()
                res = model.cross_logits(x, v_sub, states, valid, pu, pm, u=u, return_physics=return_physics)
                if return_physics:
                    out_t, phys_d = res
                    out_t = out_t.float()
                    pf_t = phys_d["pair_f"].float()
                    af_t = phys_d["atom_f_stats"].float()
                else:
                    out_t = res.float()
                    pf_t = af_t = None
            else:
                chunks: list[torch.Tensor] = []
                pf_chunks: list[torch.Tensor] = []
                af_chunks: list[torch.Tensor] = []
                for a in range(0, P, p_chunk):
                    b = min(a + p_chunk, P)
                    v_sub = dict(v)
                    for k in pair_keys:
                        v_sub[k] = v[k][a:b]
                    pu = v["pair_unit"][a:b].long()
                    pm = v["pair_mol"][a:b].long()
                    res = model.cross_logits(x, v_sub, states, valid, pu, pm, u=u, return_physics=return_physics)
                    if return_physics:
                        lt, pd = res
                        chunks.append(lt.float())
                        pf_chunks.append(pd["pair_f"].float())
                        af_chunks.append(pd["atom_f_stats"].float())
                    else:
                        chunks.append(res.float())
                out_t = torch.cat(chunks, dim=0)
                pf_t = torch.cat(pf_chunks, dim=0) if return_physics else None
                af_t = torch.cat(af_chunks, dim=0) if return_physics else None
        logits_np = out_t.cpu().numpy().astype(np.float64)
        if return_physics:
            assert pf_t is not None and af_t is not None
            return logits_np, pf_t.cpu().numpy().astype(np.float32), af_t.cpu().numpy().astype(np.float32)
        return logits_np

    @torch.no_grad()
    def score_cross_packed(
        self,
        model: BagModel,
        packed: list[tuple],
        cand_lens: list[int],
        *,
        amp_dtype: torch.dtype | None = None,
        return_physics: bool = False,
    ) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        out = [np.zeros(n, dtype=np.float64) for n in cand_lens]
        out_pf = [np.zeros((n, 14), dtype=np.float32) for n in cand_lens] if return_physics else None
        out_af = [np.zeros((n, 36), dtype=np.float32) for n in cand_lens] if return_physics else None
        eff_amp = self.amp_dtype if amp_dtype is None else amp_dtype
        for entry in packed:
            meta, buf, splits, P, active_r = entry[0], entry[1], entry[2], entry[3], entry[4]
            v = _device(buf, self.cross_shape, self.dev)
            v_mol = v
            if active_r < self.cross_shape.graph_rows:
                n_tok = active_r * GRAPH_ROW
                v_mol = dict(v)
                v_mol["g_feat"] = v["g_feat"][:n_tok]
                v_mol["g_kind"] = v["g_kind"][:n_tok]
                v_mol["g_mol"] = v["g_mol"][:n_tok]
                v_mol["g_bond"] = v["g_bond"][:active_r]
                v_mol["g_bond_pos"] = v["g_bond_pos"][:active_r]
            res = self._run_cross_microbatched(model, v, v_mol, P, eff_amp, return_physics=return_physics)
            if return_physics:
                logits, pf_np, af_np = res
                for (bi, lo, hi), part, pf_p, af_p in zip(
                    meta, np.split(logits, splits), np.split(pf_np, splits), np.split(af_np, splits), strict=True
                ):
                    out[bi][lo:hi] = part
                    assert out_pf is not None and out_af is not None
                    out_pf[bi][lo:hi] = pf_p
                    out_af[bi][lo:hi] = af_p
            else:
                parts = np.split(res, splits)
                for (bi, lo, hi), part in zip(meta, parts, strict=True):
                    out[bi][lo:hi] = part
        if return_physics:
            assert out_pf is not None and out_af is not None
            return out, out_pf, out_af
        return out

    @torch.no_grad()
    def cross_scores(
        self,
        scans: np.ndarray,
        mass: np.ndarray,
        cand: list[np.ndarray],
        *,
        return_physics: bool = False,
    ) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        groups, at, size = [], 0, 0
        for i, c in enumerate(cand):
            if i > at and (i - at == self.cross_units or size + len(c) > self.cross_mols):
                groups.append(np.arange(at, i))
                at, size = i, 0
            size += len(c)
        groups.append(np.arange(at, len(cand)))
        out: list[np.ndarray | None] = [None] * len(cand)
        out_pf: list[np.ndarray | None] = [None] * len(cand)
        out_af: list[np.ndarray | None] = [None] * len(cand)
        todo = [(g, self.pool.submit(self._cross_buffer, scans[g], mass[g], [cand[i] for i in g])) for g in groups]
        while todo:
            g, f = todo.pop(0)
            got = f.result()
            if got is None:
                if len(g) > 1:
                    h = len(g) // 2
                    todo = [(p, self.pool.submit(self._cross_buffer, scans[p], mass[p], [cand[i] for i in p]))
                            for p in (g[:h], g[h:])] + todo
                    continue
                idx0 = int(g[0])
                c0 = cand[idx0]
                if len(c0) <= 1:
                    out[idx0] = np.zeros(len(c0), dtype=np.float64)
                    if return_physics:
                        out_pf[idx0] = np.zeros((len(c0), 14), dtype=np.float32)
                        out_af[idx0] = np.zeros((len(c0), 36), dtype=np.float32)
                    continue
                half = max(1, len(c0) // 2)
                sub = self.cross_scores(
                    np.repeat(scans[idx0 : idx0 + 1], 2, axis=0),
                    np.repeat(mass[idx0 : idx0 + 1], 2, axis=0),
                    [c0[:half], c0[half:]],
                    return_physics=return_physics,
                )
                if return_physics:
                    out[idx0] = np.concatenate(sub[0])
                    out_pf[idx0] = np.concatenate(sub[1], axis=0)
                    out_af[idx0] = np.concatenate(sub[2], axis=0)
                else:
                    out[idx0] = np.concatenate(sub)
                continue
            buf, splits, P, active_r = got
            v = _device(buf, self.cross_shape, self.dev)
            v_mol = v
            if active_r < self.cross_shape.graph_rows:
                n_tok = active_r * GRAPH_ROW
                v_mol = dict(v)
                v_mol["g_feat"] = v["g_feat"][:n_tok]
                v_mol["g_kind"] = v["g_kind"][:n_tok]
                v_mol["g_mol"] = v["g_mol"][:n_tok]
                v_mol["g_bond"] = v["g_bond"][:active_r]
                v_mol["g_bond_pos"] = v["g_bond_pos"][:active_r]
            res = self._run_cross_microbatched(self.model, v, v_mol, P, self.amp_dtype, return_physics=return_physics)
            if return_physics:
                logits, pf_np, af_np = res
                for i, p, pf_p, af_p in zip(
                    g.tolist(), np.split(logits, splits), np.split(pf_np, splits), np.split(af_np, splits), strict=True
                ):
                    out[i] = p
                    out_pf[i] = pf_p
                    out_af[i] = af_p
            else:
                parts = np.split(res, splits)
                for i, p in zip(g.tolist(), parts, strict=True):
                    out[i] = p
        if return_physics:
            return out, out_pf, out_af
        return out


_UNSET = object()


def _stage1_mass_term(model: BagModel, pp: torch.Tensor, mass_soft_ppm: float = 0.0) -> torch.Tensor:
    if mass_soft_ppm > 0.0 and not getattr(model.cfg, "mass_student_t", False):
        w = model.mass_weight.exp().float()
        s2 = float(mass_soft_ppm) * float(mass_soft_ppm)
        return -w * s2 * torch.log1p(pp.float().square() / s2)
    return model.mass_term(pp)


def _stage1_chunk(
    model: BagModel, u: dict[str, torch.Tensor], emb_r: torch.Tensor | None,
    words_r: torch.Tensor, mass_t: torch.Tensor, row_mass: torch.Tensor, formula_ll: torch.Tensor | None,
    f_of: torch.Tensor, cols: torch.Tensor, bags_sl: slice | torch.Tensor, pairs: bool = False,
    amp_dtype: torch.dtype | None | object = _UNSET,
    iso_ll: torch.Tensor | None = None,
    mass_soft_ppm: float = 0.0,
) -> torch.Tensor:
    dev = words_r.device
    eff_amp = (casmi_device.amp_dtype(dev) if dev.type == "cuda" else None) if amp_dtype is _UNSET else amp_dtype
    use_amp = dev.type == "cuda" and eff_amp in (torch.float16, torch.bfloat16)
    with torch.autocast(dev.type, dtype=eff_amp if use_amp else torch.float32, enabled=use_amp):
        terms = None
        if model.cfg.use_ret:
            e = emb_r[cols].float()
            emb = u["emb"][bags_sl].float()
            terms = model.scale() * ((emb * e).sum(-1) if pairs else emb @ e.T)
        if model.cfg.bits or getattr(model.cfg, "bit_joint_d", 0):
            bj = sum(model.stage1_bits_and_jcov(u, words_r[cols], bags=bags_sl, pairs=pairs).values())
            terms = bj if terms is None else (terms + bj)
        if model.cfg.formula:
            m, rm = (mass_t[bags_sl], row_mass[cols]) if pairs else (mass_t[bags_sl][:, None], row_mass[cols][None])
            ll = formula_ll[bags_sl, f_of[cols]] if pairs else formula_ll[bags_sl][:, f_of[cols]]
            pp = (m - rm) / rm.clamp(min=1) * 1e6
            fterm = model.formula_w() * ll + _stage1_mass_term(model, pp, mass_soft_ppm=mass_soft_ppm)
            if iso_ll is not None:
                il = iso_ll[bags_sl, f_of[cols]] if pairs else iso_ll[bags_sl][:, f_of[cols]]
                fterm = fterm + model.iso_w() * il
            terms = fterm if terms is None else (terms + fterm)
        return terms.float()


@torch.no_grad()
def _stage1_rich_pairs(
    model: BagModel,
    u: dict[str, torch.Tensor],
    emb_r: torch.Tensor | None,
    words_r: torch.Tensor,
    mass_t: torch.Tensor,
    row_mass: torch.Tensor,
    formula_ll: torch.Tensor | None,
    f_of: torch.Tensor,
    cols: torch.Tensor,
    bags_sl: torch.Tensor,
    amp_dtype: torch.dtype | None | object = _UNSET,
    iso_ll: torch.Tensor | None = None,
    mass_soft_ppm: float = 0.0,
) -> dict[str, torch.Tensor]:
    dev = words_r.device
    n_p = int(cols.shape[0])
    eff_amp = (casmi_device.amp_dtype(dev) if dev.type == "cuda" else None) if amp_dtype is _UNSET else amp_dtype
    use_amp = dev.type == "cuda" and eff_amp in (torch.float16, torch.bfloat16)
    z0 = torch.zeros(n_p, device=dev, dtype=torch.float32)
    with torch.autocast(dev.type, dtype=eff_amp if use_amp else torch.float32, enabled=use_amp):
        s_ret = (
            (model.scale() * (u["emb"][bags_sl].float() * emb_r[cols].float()).sum(-1)).float()
            if (model.cfg.use_ret and emb_r is not None)
            else z0
        )
        if model.cfg.bits or getattr(model.cfg, "bit_joint_d", 0):
            bt = model.stage1_bits_and_jcov(u, words_r[cols], bags=bags_sl, pairs=True, return_banks=True)
            s_bit = (bt.get("bit", z0) + bt.get("jcov", z0)).float()
            bit_banks = bt.get("bit_banks", torch.zeros((n_p, 7), device=dev, dtype=torch.float32)).float()
        else:
            s_bit = z0
            bit_banks = torch.zeros((n_p, 7), device=dev, dtype=torch.float32)
        m = mass_t[bags_sl]
        rm = row_mass[cols]
        ppm = ((m - rm) / rm.clamp(min=1.0) * 1e6).float()
        if model.cfg.formula and formula_ll is not None:
            ll_f = formula_ll[bags_sl, f_of[cols]].float()
            s_form = (model.formula_w() * ll_f).float()
            s_mass = _stage1_mass_term(model, ppm, mass_soft_ppm=mass_soft_ppm).float()
            if iso_ll is not None:
                il = iso_ll[bags_sl, f_of[cols]].float()
                s_iso = (model.iso_w() * il).float()
            else:
                il = z0
                s_iso = z0
        else:
            s_form = z0
            s_mass = z0
            il = z0
            s_iso = z0
        s1_terms = torch.stack((s_ret, s_bit, s_form, s_mass, s_iso), dim=-1)
        s1_tot = s1_terms.sum(dim=-1)
    return {
        "s1": s1_tot,
        "s1_terms": s1_terms,
        "s_bit_bank": bit_banks,
        "ppm": ppm,
        "iso_ll": il,
    }


@contextlib.contextmanager
def _staged_bag_model(model: object | None, dev: torch.device, stage_gpu: bool):
    if model is None or not stage_gpu or dev.type != "cuda":
        yield
        return
    to_fn = getattr(model, "to", None)
    if callable(to_fn):
        to_fn(dev)
    try:
        yield
    finally:
        if callable(to_fn):
            to_fn(torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _count_unique_window(
    cat: catalogue.Catalogue,
    s_lo: int,
    s_hi: int,
    e_lo: int,
    e_hi: int,
    min_cands: int,
) -> int:
    n_ext = int(np.count_nonzero(cat.ext_ok[e_lo:e_hi])) if e_hi > e_lo else 0
    if n_ext >= min_cands:
        return n_ext
    n_store_raw = s_hi - s_lo
    if n_store_raw <= 0:
        return n_ext
    need = min_cands - n_ext
    if n_store_raw < need:
        return n_ext + n_store_raw
    step = max(64, need * 4)
    found = 0
    pos = s_lo
    while pos < s_hi:
        end = min(pos + step, s_hi)
        ids = np.arange(pos, end, dtype=np.int64)
        found += int(np.count_nonzero(np.asarray(cat.ident[pos:end]) == ids))
        if found >= need:
            return n_ext + found
        pos = end
        step = min(step * 4, 8192)
    return n_ext + found


def _adaptive_windows(
    cat: catalogue.Catalogue,
    mass: np.ndarray,
    ppm: float,
    ppm_fallback: float = 0.0,
    ppm_fallback_min_cands: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    s_lo, s_hi, e_lo, e_hi = cat.window(mass, ppm)
    if ppm_fallback <= ppm or ppm_fallback_min_cands <= 0 or len(mass) == 0:
        return s_lo, s_hi, e_lo, e_hi, False
    widen_idx: list[int] = []
    for i in range(len(mass)):
        if (
            _count_unique_window(cat, int(s_lo[i]), int(s_hi[i]), int(e_lo[i]), int(e_hi[i]), ppm_fallback_min_cands)
            < ppm_fallback_min_cands
        ):
            widen_idx.append(i)
    if not widen_idx:
        return s_lo, s_hi, e_lo, e_hi, False
    w_arr = np.asarray(widen_idx, dtype=np.int64)
    ws_lo, ws_hi, we_lo, we_hi = cat.window(mass[w_arr], ppm_fallback)
    s_lo = s_lo.copy()
    s_hi = s_hi.copy()
    e_lo = e_lo.copy()
    e_hi = e_hi.copy()
    s_lo[w_arr] = ws_lo
    s_hi[w_arr] = ws_hi
    e_lo[w_arr] = we_lo
    e_hi[w_arr] = we_hi
    return s_lo, s_hi, e_lo, e_hi, True


def _merge_intervals(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ne = hi > lo
    if not ne.any():
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    lo_ne = lo[ne]
    hi_ne = hi[ne]
    if len(lo_ne) > 1 and not bool((lo_ne[1:] >= lo_ne[:-1]).all()):
        ord_l = np.argsort(lo_ne, kind="mergesort")
        lo_ne = lo_ne[ord_l]
        hi_ne = hi_ne[ord_l]
    return lists._merge(lo_ne, hi_ne)


def _locate_intervals(
    lo: np.ndarray,
    hi: np.ndarray,
    m_lo: np.ndarray,
    m_hi: np.ndarray,
    base: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(lo)
    if len(m_lo) == 0:
        z = np.full(n, base, dtype=np.int64)
        return z, z.copy()
    loc_lo = lists._locate(lo, m_lo, m_hi, base)
    ne = hi > lo
    loc_lo = np.where(ne, loc_lo, base)
    loc_hi = np.where(ne, loc_lo + (hi - lo), base)
    return loc_lo, loc_hi


def _plan_batches(
    cat: catalogue.Catalogue,
    mass: np.ndarray,
    ppm: float,
    ppm_fallback: float = 0.0,
    ppm_fallback_min_cands: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    N = len(mass)
    order = np.argsort(mass, kind="stable")
    s_lo_all, s_hi_all, e_lo_all, e_hi_all, widened = _adaptive_windows(
        cat, mass[order], ppm, ppm_fallback=ppm_fallback, ppm_fallback_min_cands=ppm_fallback_min_cands
    )
    if widened and N > 1 and not bool((s_lo_all[1:] >= s_lo_all[:-1]).all()):
        re_ord = np.argsort(s_lo_all, kind="mergesort")
        order = order[re_ord]
        s_lo_all = s_lo_all[re_ord]
        s_hi_all = s_hi_all[re_ord]
        e_lo_all = e_lo_all[re_ord]
        e_hi_all = e_hi_all[re_ord]
    plan: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    start = 0
    while start < N:
        stop = min(start + MAX_BAGS, N)
        reach = np.maximum.accumulate(s_hi_all[start:stop])
        gap = np.r_[0, np.maximum(s_lo_all[start + 1 : stop] - reach[:-1], 0)]
        size = reach - s_lo_all[start] - np.cumsum(gap)
        stop = start + max(1, int(np.searchsorted(size, MAX_ROWS, "right")))
        plan.append(
            (
                order[start:stop],
                s_lo_all[start:stop],
                s_hi_all[start:stop],
                e_lo_all[start:stop],
                e_hi_all[start:stop],
            )
        )
        start = stop
    return plan


def _prepare_batch_rows(
    cat: catalogue.Catalogue,
    s_lo: np.ndarray,
    s_hi: np.ndarray,
    e_lo: np.ndarray,
    e_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    B = len(s_lo)
    m_slo, m_shi = _merge_intervals(s_lo, s_hi)
    m_elo, m_ehi = _merge_intervals(e_lo, e_hi)
    store = (
        np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(m_slo, m_shi, strict=True)])
        if len(m_slo)
        else np.zeros(0, np.int64)
    )
    ext = (
        np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(m_elo, m_ehi, strict=True)])
        if len(m_elo)
        else np.zeros(0, np.int64)
    )
    store_spans = list(zip(m_slo.tolist(), m_shi.tolist(), strict=True))
    ident_s = (
        np.concatenate([np.asarray(cat.ident[a:b]) for a, b in store_spans])
        if store_spans
        else np.zeros(0, np.uint32)
    )
    valid_s = ident_s == store
    valid_e = cat.ext_ok[ext] if len(ext) else np.zeros(0, np.bool_)
    rows = np.concatenate([store, cat.n + ext])
    valid = np.concatenate([valid_s, valid_e])
    lo_s, hi_s = _locate_intervals(s_lo, s_hi, m_slo, m_shi, 0)
    lo_e, hi_e = _locate_intervals(e_lo, e_hi, m_elo, m_ehi, len(store))
    lo = np.stack([lo_s, lo_e], axis=1)
    hi = np.stack([hi_s, hi_e], axis=1)
    enc = np.flatnonzero(valid)
    spans: list[tuple[int, int, int, int]] = []
    if len(enc) > 0:
        n_store_enc = int(np.searchsorted(enc, len(store)))
        is_mono = bool(B <= 1 or ((lo[1:, 0] >= lo[:-1, 0]).all() and (hi[1:, 0] >= hi[:-1, 0]).all()))
        for a in range(0, n_store_enc, ROW_CHUNK):
            z = min(a + ROW_CHUNK, n_store_enc)
            if is_mono:
                i0 = int(np.searchsorted(hi[:, 0], enc[a], "right"))
                i1 = int(np.searchsorted(lo[:, 0], enc[z - 1], "right"))
            else:
                active = np.flatnonzero((hi[:, 0] > enc[a]) & (lo[:, 0] <= enc[z - 1]))
                if len(active) == 0:
                    continue
                i0, i1 = int(active[0]), int(active[-1]) + 1
            if i0 < i1:
                spans.append((a, z, i0, i1))
        for a in range(n_store_enc, len(enc), ROW_CHUNK):
            spans.append((a, min(a + ROW_CHUNK, len(enc)), 0, B))
    return rows, enc, lo, hi, spans


def _expand_multi_hypothesis_queries(
    scans: np.ndarray,
    mass: np.ndarray,
    alt_masses: Sequence[Sequence[float]] | None,
    alt_scans: Sequence[Sequence[np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[list[int]] | None]:
    if alt_masses is None or not any(alt_masses):
        return scans, mass, None
    n = len(mass)
    if len(alt_masses) != n:
        raise ValueError(f"alt_masses length {len(alt_masses)} != mass length {n}")
    if alt_scans is not None and len(alt_scans) != n:
        raise ValueError(f"alt_scans length {len(alt_scans)} != mass length {n}")
    exp_scans: list[np.ndarray] = []
    exp_mass: list[float] = []
    groups: list[list[int]] = []
    for i in range(n):
        g: list[int] = [len(exp_mass)]
        exp_scans.append(scans[i])
        exp_mass.append(float(mass[i]))
        a_sc_i = alt_scans[i] if alt_scans is not None else None
        for j, am in enumerate(alt_masses[i]):
            am_f = float(am)
            if np.isfinite(am_f) and am_f > 0.0:
                g.append(len(exp_mass))
                sc_j = a_sc_i[j] if (a_sc_i is not None and j < len(a_sc_i)) else scans[i]
                exp_scans.append(np.asarray(sc_j, dtype=scans.dtype))
                exp_mass.append(am_f)
        groups.append(g)
    return np.stack(exp_scans, axis=0), np.asarray(exp_mass, dtype=np.float64), groups


def _merge_multi_hypothesis_results(
    groups: list[list[int]],
    rows_exp: list[np.ndarray],
    s1_exp: list[np.ndarray],
    x_exp: list[np.ndarray],
    pr_exp: list[np.ndarray],
    *,
    alpha_prior: float,
    w_cross: float = 1.0,
    both_top: bool,
    topk: int,
    rich_exp: Sequence[dict[str, np.ndarray] | None] | None = None,
) -> tuple:
    out_rows: list[np.ndarray] = []
    out_s1: list[np.ndarray] = []
    out_x: list[np.ndarray] = []
    out_pr: list[np.ndarray] = []
    out_rich: list[dict[str, np.ndarray] | None] | None = [] if rich_exp is not None else None
    for g in groups:
        if len(g) == 1:
            p0 = g[0]
            out_rows.append(rows_exp[p0])
            out_s1.append(s1_exp[p0])
            out_x.append(x_exp[p0])
            out_pr.append(pr_exp[p0])
            if out_rich is not None and rich_exp is not None:
                out_rich.append(rich_exp[p0])
            continue
        best: dict[int, tuple[float, float, float, float, float, int, int]] = {}
        for p in g:
            rr = rows_exp[p]
            ss = s1_exp[p]
            xx = x_exp[p]
            pp = pr_exp[p]
            for j_idx, (r_id, s_v, x_v, p_v) in enumerate(
                zip(rr.tolist(), ss.tolist(), xx.tolist(), pp.tolist(), strict=True)
            ):
                sf = float(s_v) if np.isfinite(s_v) else -1e9
                xf = float(x_v) if np.isfinite(x_v) else 0.0
                pf = float(p_v) if np.isfinite(p_v) else 0.0
                spec_sc = sf + float(w_cross) * xf
                comb = spec_sc + float(alpha_prior) * pf
                prev = best.get(r_id)
                if prev is None or comb > prev[0]:
                    best[r_id] = (comb, spec_sc, sf, xf, pf, p, j_idx)
        if not best:
            out_rows.append(np.zeros(0, dtype=np.int64))
            out_s1.append(np.zeros(0, dtype=np.float64))
            out_x.append(np.zeros(0, dtype=np.float64))
            out_pr.append(np.zeros(0, dtype=np.float64))
            if out_rich is not None:
                out_rich.append(None)
            continue
        r_arr = np.fromiter(best.keys(), dtype=np.int64, count=len(best))
        vals = list(best.values())
        comb_arr = np.array([v[0] for v in vals], dtype=np.float64)
        spec_arr = np.array([v[1] for v in vals], dtype=np.float64)
        s1_arr = np.array([v[2] for v in vals], dtype=np.float64)
        x_arr = np.array([v[3] for v in vals], dtype=np.float64)
        pr_arr = np.array([v[4] for v in vals], dtype=np.float64)
        if len(r_arr) > topk:
            ord_c = np.argsort(-comb_arr, kind="stable")[:topk]
            if both_top and alpha_prior != 0.0:
                ord_s = np.argsort(-spec_arr, kind="stable")[:topk]
                sel = np.unique(np.concatenate([ord_c, ord_s]))
                sel = sel[np.argsort(-comb_arr[sel], kind="stable")]
            else:
                sel = ord_c
        else:
            sel = np.argsort(-comb_arr, kind="stable")
        out_rows.append(r_arr[sel])
        out_s1.append(s1_arr[sel])
        out_x.append(x_arr[sel])
        out_pr.append(pr_arr[sel])
        if out_rich is not None and rich_exp is not None:
            ref_d = next((rich_exp[p] for p in g if rich_exp[p] is not None), None)
            if ref_d is None:
                out_rich.append(None)
            else:
                n_sel = len(sel)
                merged_r: dict[str, np.ndarray] = {
                    rk: np.zeros((n_sel, *rv.shape[1:]), dtype=rv.dtype)
                    for rk, rv in ref_d.items()
                }
                by_p: dict[int, tuple[list[int], list[int]]] = {}
                for dst_i, idx_b in enumerate(sel.tolist()):
                    wp = vals[idx_b][5]
                    wj = vals[idx_b][6]
                    pair_l = by_p.get(wp)
                    if pair_l is None:
                        by_p[wp] = ([dst_i], [wj])
                    else:
                        pair_l[0].append(dst_i)
                        pair_l[1].append(wj)
                for wp, (dst_l, src_l) in by_p.items():
                    src_d = rich_exp[wp]
                    if src_d is None:
                        continue
                    dst_a = np.asarray(dst_l, dtype=np.int64)
                    src_a = np.asarray(src_l, dtype=np.int64)
                    for rk, buf_v in merged_r.items():
                        sv = src_d.get(rk)
                        if sv is not None:
                            buf_v[dst_a] = sv[src_a]
                out_rich.append(merged_r)
    if out_rich is not None:
        return out_rows, out_s1, out_x, out_pr, out_rich
    return out_rows, out_s1, out_x, out_pr


@torch.no_grad()
def score_queries(
    engine: ServeEngine,
    cat: catalogue.Catalogue,
    scans: np.ndarray,
    mass: np.ndarray,
    *,
    ppm: float = lists.WINDOW_PPM,
    ppm_fallback: float = 0.0,
    ppm_fallback_min_cands: int = 0,
    prior_model: dict | None = None,
    alpha_prior: float = 0.0,
    both_top: bool = False,
    topk: int = TOPK,
    alt_masses: Sequence[Sequence[float]] | None = None,
    alt_scans: Sequence[Sequence[np.ndarray]] | None = None,
    w_cross: float = 1.0,
    mass_soft_ppm: float = 0.0,
    return_rich: bool = False,
) -> (
    tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]
    | tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict[str, np.ndarray] | None]]
):
    exp_scans, exp_mass, groups = _expand_multi_hypothesis_queries(scans, mass, alt_masses, alt_scans=alt_scans)
    if groups is not None:
        if return_rich:
            r_e, s_e, x_e, p_e, rich_e = score_queries(
                engine,
                cat,
                exp_scans,
                exp_mass,
                ppm=ppm,
                ppm_fallback=ppm_fallback,
                ppm_fallback_min_cands=ppm_fallback_min_cands,
                prior_model=prior_model,
                alpha_prior=alpha_prior,
                both_top=both_top,
                topk=topk,
                mass_soft_ppm=mass_soft_ppm,
                return_rich=True,
            )
        else:
            r_e, s_e, x_e, p_e = score_queries(
                engine,
                cat,
                exp_scans,
                exp_mass,
                ppm=ppm,
                ppm_fallback=ppm_fallback,
                ppm_fallback_min_cands=ppm_fallback_min_cands,
                prior_model=prior_model,
                alpha_prior=alpha_prior,
                both_top=both_top,
                topk=topk,
                mass_soft_ppm=mass_soft_ppm,
                return_rich=False,
            )
            rich_e = None
        mr = _merge_multi_hypothesis_results(
            groups,
            r_e,
            s_e,
            x_e,
            p_e,
            alpha_prior=alpha_prior,
            w_cross=w_cross,
            both_top=both_top,
            topk=topk,
            rich_exp=rich_e if return_rich else None,
        )
        return mr
    dev = engine.dev
    model = engine.model
    N = len(mass)
    plan = _plan_batches(cat, mass, ppm, ppm_fallback=ppm_fallback, ppm_fallback_min_cands=ppm_fallback_min_cands)

    p_mean = p_spread = p_weight = None
    if prior_model is not None:
        p_mean = torch.tensor(prior_model["mean"], dtype=torch.float32, device=dev)
        p_spread = torch.tensor(prior_model["spread"], dtype=torch.float32, device=dev)
        p_weight = torch.tensor(prior_model["weight"], dtype=torch.float32, device=dev)

    out_rows: list[np.ndarray | None] = [None] * N
    out_s1: list[np.ndarray | None] = [None] * N
    out_x: list[np.ndarray | None] = [None] * N
    out_pr: list[np.ndarray | None] = [None] * N
    out_rich: list[dict[str, np.ndarray] | None] | None = [None] * N if return_rich else None

    for idx, s_lo, s_hi, e_lo, e_hi in plan:
        B = len(idx)
        b_scans, b_mass = scans[idx], mass[idx]
        rows, enc, lo, hi, spans = _prepare_batch_rows(cat, s_lo, s_hi, e_lo, e_hi)

        if len(enc) == 0:
            for q_i in idx.tolist():
                out_rows[q_i] = np.zeros(0, np.int64)
                out_s1[q_i] = np.zeros(0, np.float64)
                out_x[q_i] = np.zeros(0, np.float64)
                out_pr[q_i] = np.zeros(0, np.float64)
                if out_rich is not None:
                    out_rich[q_i] = {
                        "s1_std": np.zeros(0, np.float32),
                        "x_std": np.zeros(0, np.float32),
                        "s1_terms": np.zeros((0, 5), np.float32),
                        "s_bit_bank": np.zeros((0, 7), np.float32),
                        "ppm": np.zeros(0, np.float32),
                        "iso_ll": np.zeros(0, np.float32),
                        "pair_f": np.zeros((0, 14), np.float32),
                        "atom_f_stats": np.zeros((0, 36), np.float32),
                        "words": np.zeros((0, engine.words), np.uint64),
                    }
            continue

        emb_r, words_r = engine.embed_rows(rows[enc])
        u = engine.encode_units(b_scans, b_mass)

        enc_rows = rows[enc]
        form_np = engine.mols.formula(enc_rows)
        mass_np = engine.mols.mass(enc_rows)
        uniq_f, f_of_np = np.unique(form_np, axis=0, return_inverse=True)
        f_of = torch.from_numpy(f_of_np.ravel()).to(dev)
        row_mass = torch.from_numpy(mass_np).to(dev)
        mass_t = torch.from_numpy(b_mass).to(dev)
        uniq_f_t = torch.from_numpy(uniq_f).to(dev)
        formula_ll = model.formula.loglik(u["formula"][:, None], uniq_f_t[None]).float() if model.cfg.formula else None
        iso_ll = (
            model.iso_loglik(u["obs_iso"][:, None], uniq_f_t[None]).float()
            if getattr(model.cfg, "iso_physics", False)
            else None
        )

        pr_scores_all = None
        if p_weight is not None:
            pr_np = np.empty((len(enc_rows), len(p_weight)), np.float32)
            st_m = enc_rows < cat.n
            if st_m.any():
                pr_np[st_m] = np.asarray(cat.prior[enc_rows[st_m]], np.float32)
            if (~st_m).any():
                pr_np[~st_m] = np.asarray(cat.prior[enc_rows[~st_m]], np.float32)
            pr_t = torch.from_numpy(pr_np).to(dev)
            pr_scores_all = ((pr_t - p_mean) / p_spread) @ p_weight

        lo_t = torch.from_numpy(lo).to(dev)
        hi_t = torch.from_numpy(hi).to(dev)
        enc_t = torch.from_numpy(enc).to(dev)

        neg = -torch.inf
        top_s = torch.full((B, topk), neg, device=dev)
        top_i = torch.full((B, topk), -1, dtype=torch.long, device=dev)
        ptop_s = torch.full((B, topk), neg, device=dev) if (both_top and pr_scores_all is not None) else None
        ptop_i = torch.full((B, topk), -1, dtype=torch.long, device=dev) if ptop_s is not None else None

        for a, z, i0, i1 in spans:
            bags_sl = slice(i0, i1)
            cols = torch.arange(a, z, device=dev)
            rpos = enc_t[cols]
            inside = ((rpos[None, None] >= lo_t[bags_sl, :, None]) & (rpos[None, None] < hi_t[bags_sl, :, None])).any(1)
            s = _stage1_chunk(
                model, u, emb_r, words_r, mass_t, row_mass, formula_ll, f_of, cols, bags_sl,
                amp_dtype=engine.amp_dtype, iso_ll=iso_ll, mass_soft_ppm=mass_soft_ppm,
            ).masked_fill(~inside, neg)
            cidx = cols[None].expand(i1 - i0, -1)
            if ptop_s is not None:
                k_s, k = torch.cat([top_s[bags_sl], s], 1).topk(topk, dim=1)
                top_i[bags_sl] = torch.cat([top_i[bags_sl], cidx], 1).gather(1, k)
                top_s[bags_sl] = k_s
                sp = (s + alpha_prior * pr_scores_all[cols][None]).masked_fill(~inside, neg)
                pk_s, pk = torch.cat([ptop_s[bags_sl], sp], 1).topk(topk, dim=1)
                ptop_i[bags_sl] = torch.cat([ptop_i[bags_sl], cidx], 1).gather(1, pk)
                ptop_s[bags_sl] = pk_s
            else:
                sc = (s + alpha_prior * pr_scores_all[cols][None]).masked_fill(~inside, neg) if (pr_scores_all is not None and alpha_prior != 0.0) else s
                k_s, k = torch.cat([top_s[bags_sl], sc], 1).topk(topk, dim=1)
                top_i[bags_sl] = torch.cat([top_i[bags_sl], cidx], 1).gather(1, k)
                top_s[bags_sl] = k_s

        ti_np = top_i.cpu().numpy()
        tok_np = np.isfinite(top_s.cpu().numpy())
        if ptop_i is not None:
            pti_np = ptop_i.cpu().numpy()
            ptok_np = np.isfinite(ptop_s.cpu().numpy())
            cand_pos = [np.unique(np.r_[ti_np[i][tok_np[i]], pti_np[i][ptok_np[i]]]).astype(np.int64) for i in range(B)]
        else:
            cand_pos = [ti_np[i][tok_np[i]].astype(np.int64) for i in range(B)]

        lens_c = [len(c) for c in cand_pos]
        total_c = sum(lens_c)
        rich_list: list[dict[str, np.ndarray]] | None = None
        if total_c == 0:
            s1_list = [np.zeros(0, np.float64) for _ in range(B)]
            x_list = [np.zeros(0, np.float64) for _ in range(B)]
            pr_list = [np.zeros(0, np.float64) for _ in range(B)]
            if return_rich:
                rich_list = [
                    {
                        "s1_std": np.zeros(0, np.float32),
                        "x_std": np.zeros(0, np.float32),
                        "s1_terms": np.zeros((0, 5), np.float32),
                        "s_bit_bank": np.zeros((0, 7), np.float32),
                        "ppm": np.zeros(0, np.float32),
                        "iso_ll": np.zeros(0, np.float32),
                        "pair_f": np.zeros((0, 14), np.float32),
                        "atom_f_stats": np.zeros((0, 36), np.float32),
                        "words": np.zeros((0, engine.words), np.uint64),
                    }
                    for _ in range(B)
                ]
        else:
            pu = torch.from_numpy(np.repeat(np.arange(B), lens_c)).to(dev)
            pc = torch.from_numpy(np.concatenate(cand_pos)).to(dev)
            splits = np.cumsum(lens_c)[:-1]
            if return_rich:
                s1_p, st_p, sb_p, pp_p, il_p = [], [], [], [], []
                for a in range(0, len(pc), ROW_CHUNK):
                    rd = _stage1_rich_pairs(
                        model, u, emb_r, words_r, mass_t, row_mass, formula_ll, f_of,
                        pc[a : a + ROW_CHUNK], pu[a : a + ROW_CHUNK], amp_dtype=engine.amp_dtype, iso_ll=iso_ll,
                        mass_soft_ppm=mass_soft_ppm,
                    )
                    s1_p.append(rd["s1"].cpu().numpy().astype(np.float64))
                    st_p.append(rd["s1_terms"].cpu().numpy().astype(np.float32))
                    sb_p.append(rd["s_bit_bank"].cpu().numpy().astype(np.float32))
                    pp_p.append(rd["ppm"].cpu().numpy().astype(np.float32))
                    il_p.append(rd["iso_ll"].cpu().numpy().astype(np.float32))
                s1_list = np.split(np.concatenate(s1_p), splits)
                st_list = np.split(np.concatenate(st_p, axis=0), splits)
                sb_list = np.split(np.concatenate(sb_p, axis=0), splits)
                pp_list = np.split(np.concatenate(pp_p), splits)
                il_list = np.split(np.concatenate(il_p), splits)
                w_flat = words_r[pc].cpu().numpy().view(np.uint64)
                w_list = np.split(w_flat, splits)
            else:
                s1_parts = [
                    _stage1_chunk(model, u, emb_r, words_r, mass_t, row_mass, formula_ll, f_of,
                                  pc[a : a + ROW_CHUNK], pu[a : a + ROW_CHUNK], pairs=True, amp_dtype=engine.amp_dtype,
                                  iso_ll=iso_ll, mass_soft_ppm=mass_soft_ppm).cpu().numpy().astype(np.float64)
                    for a in range(0, len(pc), ROW_CHUNK)
                ]
                s1_flat = np.concatenate(s1_parts) if s1_parts else np.zeros(0, np.float64)
                s1_list = np.split(s1_flat, splits)
            if pr_scores_all is not None:
                pr_flat = pr_scores_all[pc].cpu().numpy().astype(np.float64)
                pr_list = np.split(pr_flat, splits)
            else:
                pr_list = [np.zeros(len(c), np.float64) for c in cand_pos]
            pf_list = [np.zeros((len(c), 14), np.float32) for c in cand_pos]
            af_list = [np.zeros((len(c), 36), np.float32) for c in cand_pos]
            if engine.cross:
                non_empty = [i for i, c in enumerate(cand_pos) if len(c) > 0]
                x_list = [np.zeros(0, np.float64) for _ in range(B)]
                if non_empty:
                    ne_arr = np.asarray(non_empty, np.int64)
                    c_res = engine.cross_scores(
                        b_scans[ne_arr],
                        b_mass[ne_arr],
                        [enc_rows[cand_pos[i]] for i in non_empty],
                        return_physics=return_rich,
                    )
                    if return_rich:
                        xs, pfs, afs = c_res
                        for i, xval, pfv, afv in zip(non_empty, xs, pfs, afs, strict=True):
                            x_list[i] = xval
                            pf_list[i] = pfv
                            af_list[i] = afv
                    else:
                        for i, xval in zip(non_empty, c_res, strict=True):
                            x_list[i] = xval
            else:
                x_list = [np.zeros(len(c), np.float64) for c in cand_pos]
            if return_rich:
                rich_list = [
                    {
                        "s1_std": np.zeros(len(cand_pos[i]), np.float32),
                        "x_std": np.zeros(len(cand_pos[i]), np.float32),
                        "s1_terms": st_list[i],
                        "s_bit_bank": sb_list[i],
                        "ppm": pp_list[i],
                        "iso_ll": il_list[i],
                        "pair_f": pf_list[i],
                        "atom_f_stats": af_list[i],
                        "words": w_list[i],
                    }
                    for i in range(B)
                ]

        for i, q_i in enumerate(idx.tolist()):
            out_rows[q_i] = enc_rows[cand_pos[i]]
            out_s1[q_i] = s1_list[i]
            out_x[q_i] = x_list[i]
            out_pr[q_i] = pr_list[i]
            if out_rich is not None and rich_list is not None:
                out_rich[q_i] = rich_list[i]

    if out_rich is not None:
        return out_rows, out_s1, out_x, out_pr, out_rich
    return out_rows, out_s1, out_x, out_pr


def _cross_pack_key(model: BagModel) -> tuple:
    return (
        bool(model.cfg.multi),
        bool(getattr(model.cfg, "raw_iso", False)),
        bool(getattr(model.cfg, "raw_iso_m2", False)),
        bool(getattr(model.cfg, "peak_iso", False)),
        bool(getattr(model.cfg, "peak_physics", False)),
        bool(getattr(model.cfg, "balanced_cross_pool", False)),
        int(model.cfg.fragment_cuts),
        bool(getattr(model.cfg, "count_bits", False)),
        bool(getattr(model.cfg, "cross_bit_summary", False)),
        int(getattr(model.cfg, "cross_peaks", CROSS_PEAKS)),
    )


def _cross_mol_pack_key(model: BagModel) -> tuple:
    return (
        bool(model.cfg.multi),
        bool(getattr(model.cfg, "raw_iso", False)),
        bool(getattr(model.cfg, "raw_iso_m2", False)),
        int(model.cfg.fragment_cuts),
        bool(getattr(model.cfg, "count_bits", False)),
        bool(getattr(model.cfg, "cross_bit_summary", False)),
        int(getattr(model.cfg, "cross_peaks", CROSS_PEAKS)),
    )


_ORIG_PACK_CROSS_ITEMS = ServeEngine._pack_cross_items


@torch.no_grad()
def score_queries_ensemble(
    models: Sequence[BagModel],
    mols,
    spectra,
    cat: catalogue.Catalogue,
    scans: np.ndarray,
    mass: np.ndarray,
    dev: torch.device,
    *,
    ppm: float = lists.WINDOW_PPM,
    ppm_fallback: float = 0.0,
    ppm_fallback_min_cands: int = 0,
    prior_model: dict | None = None,
    alpha_prior: float = 0.0,
    both_top: bool = False,
    topk: int = TOPK,
    stage_gpu: bool = False,
    amp_dtype: torch.dtype | None = None,
    alt_masses: Sequence[Sequence[float]] | None = None,
    alt_scans: Sequence[Sequence[np.ndarray]] | None = None,
    w_cross: float = 1.0,
    total_peaks: int = 384,
    mass_soft_ppm: float = 0.0,
    return_rich: bool = False,
    frag_caches: dict[int, FragmentCache] | None = None,
) -> (
    tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]
    | tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict[str, np.ndarray] | None]]
):
    exp_scans, exp_mass, groups = _expand_multi_hypothesis_queries(scans, mass, alt_masses, alt_scans=alt_scans)
    if groups is not None:
        if return_rich:
            r_e, s_e, x_e, p_e, rich_e = score_queries_ensemble(
                models,
                mols,
                spectra,
                cat,
                exp_scans,
                exp_mass,
                dev,
                ppm=ppm,
                ppm_fallback=ppm_fallback,
                ppm_fallback_min_cands=ppm_fallback_min_cands,
                prior_model=prior_model,
                alpha_prior=alpha_prior,
                both_top=both_top,
                topk=topk,
                stage_gpu=stage_gpu,
                amp_dtype=amp_dtype,
                total_peaks=total_peaks,
                mass_soft_ppm=mass_soft_ppm,
                return_rich=True,
                frag_caches=frag_caches,
            )
        else:
            r_e, s_e, x_e, p_e = score_queries_ensemble(
                models,
                mols,
                spectra,
                cat,
                exp_scans,
                exp_mass,
                dev,
                ppm=ppm,
                ppm_fallback=ppm_fallback,
                ppm_fallback_min_cands=ppm_fallback_min_cands,
                prior_model=prior_model,
                alpha_prior=alpha_prior,
                both_top=both_top,
                topk=topk,
                stage_gpu=stage_gpu,
                amp_dtype=amp_dtype,
                total_peaks=total_peaks,
                mass_soft_ppm=mass_soft_ppm,
                return_rich=False,
                frag_caches=frag_caches,
            )
            rich_e = None
        mr = _merge_multi_hypothesis_results(
            groups,
            r_e,
            s_e,
            x_e,
            p_e,
            alpha_prior=alpha_prior,
            w_cross=w_cross,
            both_top=both_top,
            topk=topk,
            rich_exp=rich_e if return_rich else None,
        )
        return mr
    model_list = list(models)
    if not model_list:
        raise ValueError("models must be non-empty")
    eff_amp = (
        amp_dtype
        if amp_dtype is not None
        else (casmi_device.amp_dtype(dev) if dev.type == "cuda" else torch.float32)
    )
    shared_fc = frag_caches if frag_caches is not None else {}

    def _fc_for(m: BagModel) -> FragmentCache | None:
        if m.cross is None or not m.cfg.fragment_cuts:
            return None
        c = int(m.cfg.fragment_cuts)
        fc = shared_fc.get(c)
        if fc is None:
            fc = FragmentCache(32768)
            shared_fc[c] = fc
        return fc

    if len(model_list) == 1:
        with _staged_bag_model(model_list[0], dev, stage_gpu):
            engine = ServeEngine(
                model_list[0], mols, spectra, dev, total_peaks=total_peaks, frag_cache=_fc_for(model_list[0])
            )
            engine.amp_dtype = eff_amp
            try:
                return score_queries(
                    engine,
                    cat,
                    scans,
                    mass,
                    ppm=ppm,
                    ppm_fallback=ppm_fallback,
                    ppm_fallback_min_cands=ppm_fallback_min_cands,
                    prior_model=prior_model,
                    alpha_prior=alpha_prior,
                    both_top=both_top,
                    topk=topk,
                    mass_soft_ppm=mass_soft_ppm,
                    return_rich=return_rich,
                )
            finally:
                engine.close()

    n_add0 = int(model_list[0].cfg.n_adducts)
    for m in model_list[1:]:
        if int(m.cfg.n_adducts) != n_add0:
            raise ValueError(f"bag ensemble n_adducts mismatch: {int(m.cfg.n_adducts)} != {n_add0}")

    N = len(mass)
    n_models = len(model_list)
    plan = _plan_batches(cat, mass, ppm, ppm_fallback=ppm_fallback, ppm_fallback_min_cands=ppm_fallback_min_cands)

    p_mean = p_spread = p_weight = None
    if prior_model is not None:
        p_mean = torch.tensor(prior_model["mean"], dtype=torch.float32, device=dev)
        p_spread = torch.tensor(prior_model["spread"], dtype=torch.float32, device=dev)
        p_weight = torch.tensor(prior_model["weight"], dtype=torch.float32, device=dev)

    out_rows: list[np.ndarray | None] = [None] * N
    out_s1: list[np.ndarray | None] = [None] * N
    out_x: list[np.ndarray | None] = [None] * N
    out_pr: list[np.ndarray | None] = [None] * N
    out_rich: list[dict[str, np.ndarray] | None] | None = [None] * N if return_rich else None

    shared_pool = ThreadPoolExecutor(4)
    engines = [
        ServeEngine(m, mols, spectra, dev, total_peaks=total_peaks, frag_cache=_fc_for(m), pool=shared_pool)
        for m in model_list
    ]
    max_words = max(eng.words for eng in engines)
    for eng in engines:
        eng.amp_dtype = eff_amp

    cross_mol_groups: dict[tuple, dict[tuple, list[tuple[int, BagModel]]]] = {}
    n_cross_models = 0
    for m_i, m in enumerate(model_list):
        if m.cross is None:
            continue
        n_cross_models += 1
        cross_mol_groups.setdefault(_cross_mol_pack_key(m), {}).setdefault(_cross_pack_key(m), []).append((m_i, m))

    try:
        for idx, s_lo, s_hi, e_lo, e_hi in plan:
            B = len(idx)
            b_scans, b_mass = scans[idx], mass[idx]
            rows, enc, lo, hi, spans = _prepare_batch_rows(cat, s_lo, s_hi, e_lo, e_hi)

            if len(enc) == 0:
                for q_i in idx.tolist():
                    out_rows[q_i] = np.zeros(0, np.int64)
                    out_s1[q_i] = np.zeros(0, np.float64)
                    out_x[q_i] = np.zeros(0, np.float64)
                    out_pr[q_i] = np.zeros(0, np.float64)
                    if out_rich is not None:
                        out_rich[q_i] = {
                            "s1_std": np.zeros(0, np.float32),
                            "x_std": np.zeros(0, np.float32),
                            "s1_terms": np.zeros((0, 5), np.float32),
                            "s_bit_bank": np.zeros((0, 7), np.float32),
                            "ppm": np.zeros(0, np.float32),
                            "iso_ll": np.zeros(0, np.float32),
                            "pair_f": np.zeros((0, 14), np.float32),
                            "atom_f_stats": np.zeros((0, 36), np.float32),
                            "words": np.zeros((0, max_words), np.uint64),
                        }
                continue

            enc_rows = rows[enc]
            form_np = mols.formula(enc_rows)
            mass_np = mols.mass(enc_rows)
            uniq_f, f_of_np = np.unique(form_np, axis=0, return_inverse=True)

            span_inside_t: list[torch.Tensor] = []
            span_s1_sum: list[torch.Tensor] = []
            for a, z, i0, i1 in spans:
                rpos = enc[a:z]
                ins = ((rpos[None, None] >= lo[i0:i1, :, None]) & (rpos[None, None] < hi[i0:i1, :, None])).any(1)
                span_inside_t.append(torch.from_numpy(ins).to(dev))
                span_s1_sum.append(torch.zeros(int(np.count_nonzero(ins)), dtype=torch.float32, device=dev))

            words_dev_cache: dict[bool, torch.Tensor] = {}
            f_of = torch.from_numpy(f_of_np.ravel()).to(dev)
            row_mass = torch.from_numpy(mass_np).to(dev)
            mass_t = torch.from_numpy(b_mass).to(dev)
            uniq_f_t = torch.from_numpy(uniq_f).to(dev)[None]

            for m_i, m in enumerate(model_list):
                eng = engines[m_i]
                with _staged_bag_model(m, dev, stage_gpu):
                    if not m.cfg.use_ret:
                        cb = bool(getattr(m.cfg, "count_bits", False))
                        words_r = words_dev_cache.get(cb)
                        if words_r is None:
                            _, words_r = eng.embed_rows(enc_rows)
                            words_dev_cache[cb] = words_r
                        emb_r = None
                    else:
                        emb_r, words_r = eng.embed_rows(enc_rows)
                    u = eng.encode_units(b_scans, b_mass)
                    formula_ll = m.formula.loglik(u["formula"][:, None], uniq_f_t).float() if m.cfg.formula else None
                    iso_ll = (
                        m.iso_loglik(u["obs_iso"][:, None], uniq_f_t).float()
                        if getattr(m.cfg, "iso_physics", False)
                        else None
                    )
                    for sp_i, (a, z, i0, i1) in enumerate(spans):
                        if span_s1_sum[sp_i].numel() == 0:
                            continue
                        bags_sl = slice(i0, i1)
                        cols = torch.arange(a, z, device=dev)
                        s = _stage1_chunk(
                            m, u, emb_r, words_r, mass_t, row_mass, formula_ll, f_of, cols, bags_sl,
                            amp_dtype=eff_amp, iso_ll=iso_ll, mass_soft_ppm=mass_soft_ppm,
                        )
                        span_s1_sum[sp_i].add_(s[span_inside_t[sp_i]].float())
                        del cols, s
                    del emb_r, words_r, u, formula_ll, iso_ll
            words_dev_cache.clear()
            del f_of, row_mass, mass_t, uniq_f_t

            inv_k = 1.0 / float(n_models)
            for sp_i in range(len(span_s1_sum)):
                if span_s1_sum[sp_i].numel() > 0:
                    span_s1_sum[sp_i].mul_(inv_k)

            pr_scores_all = None
            if p_weight is not None:
                pr_np = np.empty((len(enc_rows), len(p_weight)), np.float32)
                st_m = enc_rows < cat.n
                if st_m.any():
                    pr_np[st_m] = np.asarray(cat.prior[enc_rows[st_m]], np.float32)
                if (~st_m).any():
                    pr_np[~st_m] = np.asarray(cat.prior[enc_rows[~st_m]], np.float32)
                pr_t = torch.from_numpy(pr_np).to(dev)
                pr_scores_all = ((pr_t - p_mean) / p_spread) @ p_weight
                del pr_t

            neg = -torch.inf
            top_s = torch.full((B, topk), neg, device=dev)
            top_i = torch.full((B, topk), -1, dtype=torch.long, device=dev)
            ptop_s = torch.full((B, topk), neg, device=dev) if (both_top and pr_scores_all is not None) else None
            ptop_i = torch.full((B, topk), -1, dtype=torch.long, device=dev) if ptop_s is not None else None

            for sp_i, (a, z, i0, i1) in enumerate(spans):
                if span_s1_sum[sp_i].numel() == 0:
                    continue
                bags_sl = slice(i0, i1)
                cols = torch.arange(a, z, device=dev)
                ins_t = span_inside_t[sp_i]
                s = torch.full((i1 - i0, z - a), neg, device=dev, dtype=torch.float32)
                s[ins_t] = span_s1_sum[sp_i]
                cidx = cols[None].expand(i1 - i0, -1)
                if ptop_s is not None:
                    k_s, k = torch.cat([top_s[bags_sl], s], 1).topk(topk, dim=1)
                    top_i[bags_sl] = torch.cat([top_i[bags_sl], cidx], 1).gather(1, k)
                    top_s[bags_sl] = k_s
                    sp = (s + alpha_prior * pr_scores_all[cols][None]).masked_fill(~ins_t, neg)
                    pk_s, pk = torch.cat([ptop_s[bags_sl], sp], 1).topk(topk, dim=1)
                    ptop_i[bags_sl] = torch.cat([ptop_i[bags_sl], cidx], 1).gather(1, pk)
                    ptop_s[bags_sl] = pk_s
                else:
                    sc = (
                        (s + alpha_prior * pr_scores_all[cols][None]).masked_fill(~ins_t, neg)
                        if (pr_scores_all is not None and alpha_prior != 0.0)
                        else s
                    )
                    k_s, k = torch.cat([top_s[bags_sl], sc], 1).topk(topk, dim=1)
                    top_i[bags_sl] = torch.cat([top_i[bags_sl], cidx], 1).gather(1, k)
                    top_s[bags_sl] = k_s
                del cols, s, cidx

            ti_np = top_i.cpu().numpy()
            tok_np = np.isfinite(top_s.cpu().numpy())
            if ptop_i is not None:
                pti_np = ptop_i.cpu().numpy()
                ptok_np = np.isfinite(ptop_s.cpu().numpy())
                cand_pos = [np.unique(np.r_[ti_np[i][tok_np[i]], pti_np[i][ptok_np[i]]]).astype(np.int64) for i in range(B)]
            else:
                cand_pos = [ti_np[i][tok_np[i]].astype(np.int64) for i in range(B)]
            del top_s, top_i, ptop_s, ptop_i

            lens_c = [len(c) for c in cand_pos]
            total_c = sum(lens_c)
            rich_list_e: list[dict[str, np.ndarray]] | None = None
            if total_c == 0:
                span_s1_sum.clear()
                span_inside_t.clear()
                del pr_scores_all
                s1_list = [np.zeros(0, np.float64) for _ in range(B)]
                x_list = [np.zeros(0, np.float64) for _ in range(B)]
                pr_list = [np.zeros(0, np.float64) for _ in range(B)]
                if return_rich:
                    rich_list_e = [
                        {
                            "s1_std": np.zeros(0, np.float32),
                            "x_std": np.zeros(0, np.float32),
                            "s1_terms": np.zeros((0, 5), np.float32),
                            "s_bit_bank": np.zeros((0, 7), np.float32),
                            "ppm": np.zeros(0, np.float32),
                            "iso_ll": np.zeros(0, np.float32),
                            "pair_f": np.zeros((0, 14), np.float32),
                            "atom_f_stats": np.zeros((0, 36), np.float32),
                            "words": np.zeros((0, max_words), np.uint64),
                        }
                        for _ in range(B)
                    ]
            else:
                s1_list = [np.zeros(len(c), np.float64) for c in cand_pos]
                for sp_i, (a, z, i0, i1) in enumerate(spans):
                    if span_s1_sum[sp_i].numel() == 0:
                        continue
                    need_bags = [i for i in range(i0, i1) if len(cand_pos[i]) > 0]
                    if not need_bags:
                        continue
                    bag_sel: list[int] = []
                    pos_sel: list[np.ndarray] = []
                    row_idx_parts: list[np.ndarray] = []
                    col_idx_parts: list[np.ndarray] = []
                    for i in need_bags:
                        cp = cand_pos[i]
                        m_sp = (cp >= a) & (cp < z)
                        if m_sp.any():
                            p_local = np.flatnonzero(m_sp)
                            bag_sel.append(i)
                            pos_sel.append(p_local)
                            row_idx_parts.append(np.full(len(p_local), i - i0, dtype=np.int64))
                            col_idx_parts.append(cp[p_local] - a)
                    if bag_sel:
                        sub_s = torch.full((i1 - i0, z - a), float("nan"), device=dev, dtype=torch.float32)
                        sub_s[span_inside_t[sp_i]] = span_s1_sum[sp_i]
                        r_t = torch.from_numpy(np.concatenate(row_idx_parts)).to(dev)
                        c_t = torch.from_numpy(np.concatenate(col_idx_parts)).to(dev)
                        vals_np = sub_s[r_t, c_t].cpu().numpy().astype(np.float64)
                        del sub_s, r_t, c_t
                        off = 0
                        for i, p_local in zip(bag_sel, pos_sel, strict=True):
                            n_p = len(p_local)
                            s1_list[i][p_local] = vals_np[off : off + n_p]
                            off += n_p
                span_s1_sum.clear()
                span_inside_t.clear()
                splits = np.cumsum(lens_c)[:-1]
                if pr_scores_all is not None:
                    pc = torch.from_numpy(np.concatenate(cand_pos)).to(dev)
                    pr_flat = pr_scores_all[pc].cpu().numpy().astype(np.float64)
                    pr_list = np.split(pr_flat, splits)
                    del pc
                else:
                    pr_list = [np.zeros(len(c), np.float64) for c in cand_pos]
                del pr_scores_all

                s1_std_l = [np.zeros(len(c), np.float32) for c in cand_pos]
                st_l = [np.zeros((len(c), 5), np.float32) for c in cand_pos]
                sb_l = [np.zeros((len(c), 7), np.float32) for c in cand_pos]
                pp_l = [np.zeros(len(c), np.float32) for c in cand_pos]
                il_l = [np.zeros(len(c), np.float32) for c in cand_pos]
                w_l = [np.zeros((len(c), max_words), np.uint64) for c in cand_pos]
                if return_rich:
                    cat_cp = np.concatenate(cand_pos)
                    uniq_cp, inv_cp = np.unique(cat_cp, return_inverse=True)
                    sel_rows_u = enc_rows[uniq_cp]
                    sel_form_u = form_np[uniq_cp]
                    sel_mass_u = mass_np[uniq_cp]
                    uf_s, f_of_s_np = np.unique(sel_form_u, axis=0, return_inverse=True)
                    f_of_s = torch.from_numpy(f_of_s_np.ravel()).to(dev)
                    rm_s = torch.from_numpy(sel_mass_u).to(dev)
                    mt_s = torch.from_numpy(b_mass).to(dev)
                    uf_s_t = torch.from_numpy(uf_s).to(dev)[None]
                    pu_s = torch.from_numpy(np.repeat(np.arange(B), lens_c)).to(dev)
                    pc_s = torch.from_numpy(inv_cp).to(dev)

                    s1_m_all = np.zeros((n_models, total_c), np.float32)
                    st_acc = np.zeros((total_c, 5), np.float32)
                    sb_acc = np.zeros((total_c, 7), np.float32)
                    pp_acc = np.zeros(total_c, np.float32)
                    il_acc = np.zeros(total_c, np.float32)
                    words_u_np: np.ndarray | None = None
                    for m_i, m in enumerate(model_list):
                        eng = engines[m_i]
                        with _staged_bag_model(m, dev, stage_gpu):
                            emb_u, words_u = eng.embed_rows(sel_rows_u)
                            if words_u_np is None or words_u.shape[1] > words_u_np.shape[1]:
                                words_u_np = words_u.cpu().numpy().view(np.uint64)
                            u_s = eng.encode_units(b_scans, b_mass)
                            fll_s = m.formula.loglik(u_s["formula"][:, None], uf_s_t).float() if m.cfg.formula else None
                            ill_s = (
                                m.iso_loglik(u_s["obs_iso"][:, None], uf_s_t).float()
                                if getattr(m.cfg, "iso_physics", False)
                                else None
                            )
                            for a_c in range(0, total_c, ROW_CHUNK):
                                b_c = min(a_c + ROW_CHUNK, total_c)
                                rd = _stage1_rich_pairs(
                                    m, u_s, emb_u, words_u, mt_s, rm_s, fll_s, f_of_s,
                                    pc_s[a_c:b_c], pu_s[a_c:b_c], amp_dtype=eff_amp, iso_ll=ill_s,
                                    mass_soft_ppm=mass_soft_ppm,
                                )
                                s1_m_all[m_i, a_c:b_c] = rd["s1"].cpu().numpy().astype(np.float32)
                                st_acc[a_c:b_c] += rd["s1_terms"].cpu().numpy().astype(np.float32)
                                sb_acc[a_c:b_c] += rd["s_bit_bank"].cpu().numpy().astype(np.float32)
                                pp_acc[a_c:b_c] += rd["ppm"].cpu().numpy().astype(np.float32)
                                il_acc[a_c:b_c] += rd["iso_ll"].cpu().numpy().astype(np.float32)
                                del rd
                            del emb_u, words_u, u_s, fll_s, ill_s
                    del f_of_s, rm_s, mt_s, uf_s_t, pu_s, pc_s
                    s1_std_l = np.split(np.std(s1_m_all, axis=0).astype(np.float32), splits)
                    st_l = np.split((st_acc * inv_k).astype(np.float32), splits)
                    sb_l = np.split((sb_acc * inv_k).astype(np.float32), splits)
                    pp_l = np.split((pp_acc * inv_k).astype(np.float32), splits)
                    il_l = np.split((il_acc * inv_k).astype(np.float32), splits)
                    if words_u_np is not None:
                        w_l = np.split(words_u_np[inv_cp], splits)

                non_empty = [i for i, c in enumerate(cand_pos) if len(c) > 0]
                x_list = [np.zeros(len(c), np.float64) for c in cand_pos]
                x_std_l = [np.zeros(len(c), np.float32) for c in cand_pos]
                pf_l = [np.zeros((len(c), 14), np.float32) for c in cand_pos]
                af_l = [np.zeros((len(c), 36), np.float32) for c in cand_pos]
                if n_cross_models > 0 and non_empty:
                    x_accum = [np.zeros(len(cand_pos[i]), np.float64) for i in non_empty]
                    x_per_m: list[list[np.ndarray]] | None = [[] for _ in non_empty] if return_rich else None
                    pf_acc = [np.zeros((len(cand_pos[i]), 14), np.float32) for i in non_empty] if return_rich else None
                    af_acc = [np.zeros((len(cand_pos[i]), 36), np.float32) for i in non_empty] if return_rich else None
                    ne_arr = np.asarray(non_empty, np.int64)
                    ne_cands = [enc_rows[cand_pos[i]] for i in non_empty]
                    chunk_bags = 4 * CROSS_UNITS
                    for sub_groups_dict in cross_mol_groups.values():
                        sub_groups = list(sub_groups_dict.values())
                        first_packer = engines[sub_groups[0][0][0]]
                        can_repack = (
                            len(sub_groups) > 1
                            and type(first_packer)._pack_cross_items is _ORIG_PACK_CROSS_ITEMS
                        )
                        packed_chunks: list[tuple[int, list[int], list]] = []
                        for ch_lo in range(0, len(non_empty), chunk_bags):
                            ch_hi = min(ch_lo + chunk_bags, len(non_empty))
                            ch_idx = ne_arr[ch_lo:ch_hi]
                            ch_cands = ne_cands[ch_lo:ch_hi]
                            ch_lens = [len(c) for c in ch_cands]
                            packed = (
                                first_packer._pack_cross_items(
                                    b_scans[ch_idx], b_mass[ch_idx], ch_cands, return_aux=True
                                )
                                if can_repack
                                else first_packer._pack_cross_items(b_scans[ch_idx], b_mass[ch_idx], ch_cands)
                            )
                            packed_chunks.append((ch_lo, ch_lens, packed))
                        for sg_i, grp_models in enumerate(sub_groups):
                            packer = engines[grp_models[0][0]]
                            cur_chunks = packed_chunks
                            if sg_i > 0:
                                repacked_ok = False
                                if can_repack:
                                    repacked_ok = True
                                    futs = []
                                    for _, _, packed in packed_chunks:
                                        for entry in packed:
                                            futs.append(shared_pool.submit(packer._repack_cross_units_inplace, entry[1], entry[5]))
                                    for f in futs:
                                        if not f.result():
                                            repacked_ok = False
                                if not repacked_ok:
                                    can_repack = False
                                    cur_chunks = []
                                    for ch_lo in range(0, len(non_empty), chunk_bags):
                                        ch_hi = min(ch_lo + chunk_bags, len(non_empty))
                                        ch_idx = ne_arr[ch_lo:ch_hi]
                                        ch_cands = ne_cands[ch_lo:ch_hi]
                                        ch_lens = [len(c) for c in ch_cands]
                                        cur_chunks.append((
                                            ch_lo,
                                            ch_lens,
                                            packer._pack_cross_items(b_scans[ch_idx], b_mass[ch_idx], ch_cands),
                                        ))
                            for _, cm in grp_models:
                                with _staged_bag_model(cm, dev, stage_gpu):
                                    for ch_lo, ch_lens, packed in cur_chunks:
                                        c_out = packer.score_cross_packed(
                                            cm, packed, ch_lens, amp_dtype=eff_amp, return_physics=return_rich
                                        )
                                        if return_rich:
                                            xs_ch, pfs_ch, afs_ch = c_out
                                            assert x_per_m is not None and pf_acc is not None and af_acc is not None
                                            for off_j, (xv, pfv, afv) in enumerate(zip(xs_ch, pfs_ch, afs_ch, strict=True)):
                                                x_accum[ch_lo + off_j] += xv
                                                x_per_m[ch_lo + off_j].append(xv.astype(np.float32))
                                                pf_acc[ch_lo + off_j] += pfv
                                                af_acc[ch_lo + off_j] += afv
                                        else:
                                            for off_j, xv in enumerate(c_out):
                                                x_accum[ch_lo + off_j] += xv
                        del packed_chunks
                    inv_cm = 1.0 / float(n_cross_models)
                    for pos_j, bag_i in enumerate(non_empty):
                        x_list[bag_i] = x_accum[pos_j] * inv_cm
                        if return_rich and x_per_m is not None and pf_acc is not None and af_acc is not None:
                            x_std_l[bag_i] = (
                                np.std(np.stack(x_per_m[pos_j], axis=0), axis=0).astype(np.float32)
                                if len(x_per_m[pos_j]) > 1
                                else np.zeros(len(cand_pos[bag_i]), np.float32)
                            )
                            pf_l[bag_i] = (pf_acc[pos_j] * inv_cm).astype(np.float32)
                            af_l[bag_i] = (af_acc[pos_j] * inv_cm).astype(np.float32)
                if return_rich:
                    rich_list_e = [
                        {
                            "s1_std": s1_std_l[i],
                            "x_std": x_std_l[i],
                            "s1_terms": st_l[i],
                            "s_bit_bank": sb_l[i],
                            "ppm": pp_l[i],
                            "iso_ll": il_l[i],
                            "pair_f": pf_l[i],
                            "atom_f_stats": af_l[i],
                            "words": w_l[i],
                        }
                        for i in range(B)
                    ]

            for i, q_i in enumerate(idx.tolist()):
                out_rows[q_i] = enc_rows[cand_pos[i]]
                out_s1[q_i] = s1_list[i]
                out_x[q_i] = x_list[i]
                out_pr[q_i] = pr_list[i]
                if out_rich is not None and rich_list_e is not None:
                    out_rich[q_i] = rich_list_e[i]
    finally:
        shared_pool.shutdown(wait=True)

    if out_rich is not None:
        return out_rows, out_s1, out_x, out_pr, out_rich
    return out_rows, out_s1, out_x, out_pr


@torch.no_grad()
def score_candidate_rows(
    models: Sequence[BagModel],
    mols: ShardMolecules,
    spectra,
    cat: catalogue.Catalogue,
    scans: np.ndarray,
    mass: np.ndarray,
    cand_rows_list: Sequence[np.ndarray],
    dev: torch.device,
    *,
    prior_model: dict | None = None,
    alpha_prior: float = 0.0,
    both_top: bool = True,
    topk: int = 32,
    stage_gpu: bool = False,
    amp_dtype: torch.dtype | None = None,
    total_peaks: int = 384,
    mass_soft_ppm: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    model_list = list(models)
    N = len(mass)
    if not model_list or N == 0:
        return (
            [np.zeros(0, np.int64) for _ in range(N)],
            [np.zeros(0, np.float64) for _ in range(N)],
            [np.zeros(0, np.float64) for _ in range(N)],
            [np.zeros(0, np.float64) for _ in range(N)],
        )
    eff_amp = (
        amp_dtype
        if amp_dtype is not None
        else (casmi_device.amp_dtype(dev) if dev.type == "cuda" else torch.float32)
    )
    p_mean = p_spread = p_weight = None
    if prior_model is not None:
        p_mean = torch.tensor(prior_model["mean"], dtype=torch.float32, device=dev)
        p_spread = torch.tensor(prior_model["spread"], dtype=torch.float32, device=dev)
        p_weight = torch.tensor(prior_model["weight"], dtype=torch.float32, device=dev)

    out_rows = [np.zeros(0, np.int64) for _ in range(N)]
    out_s1 = [np.zeros(0, np.float64) for _ in range(N)]
    out_x = [np.zeros(0, np.float64) for _ in range(N)]
    out_pr = [np.zeros(0, np.float64) for _ in range(N)]

    non_empty_q = [i for i in range(N) if len(cand_rows_list[i]) > 0]
    if not non_empty_q:
        return out_rows, out_s1, out_x, out_pr

    chunks: list[list[int]] = []
    cur_ch: list[int] = []
    cur_rows = 0
    for q_i in non_empty_q:
        n_r = len(cand_rows_list[q_i])
        if cur_ch and (len(cur_ch) >= 64 or cur_rows + n_r > 150_000):
            chunks.append(cur_ch)
            cur_ch = []
            cur_rows = 0
        cur_ch.append(q_i)
        cur_rows += n_r
    if cur_ch:
        chunks.append(cur_ch)

    for ch_q in chunks:
        uniq_all = np.unique(np.concatenate([np.asarray(cand_rows_list[i], np.int64) for i in ch_q]))
        form_np = mols.formula(uniq_all)
        mass_np = mols.mass(uniq_all)
        uniq_f, f_of_np = np.unique(form_np, axis=0, return_inverse=True)

        pr_all_np = np.zeros(len(uniq_all), np.float64)
        if p_weight is not None:
            pr_t = torch.from_numpy(np.asarray(cat.prior[uniq_all], np.float32)).to(dev)
            pr_all_np = (((pr_t - p_mean) / p_spread) @ p_weight).float().cpu().numpy().astype(np.float64)
            del pr_t

        q_local_idx = [np.searchsorted(uniq_all, np.asarray(cand_rows_list[i], np.int64)) for i in ch_q]
        q_lens = [len(idx_i) for idx_i in q_local_idx]
        pu_t = torch.from_numpy(np.repeat(np.arange(len(ch_q)), q_lens)).to(dev)
        pc_t = torch.from_numpy(np.concatenate(q_local_idx)).to(dev)

        ne_arr = np.asarray(ch_q, np.int64)
        b_scans = scans[ne_arr]
        b_mass = mass[ne_arr]
        f_of_t = torch.from_numpy(f_of_np.ravel()).to(dev)
        row_mass_t = torch.from_numpy(mass_np).to(dev)
        mass_t = torch.from_numpy(b_mass).to(dev)
        uniq_f_t = torch.from_numpy(uniq_f).to(dev)[None]

        s1_sum = np.zeros(len(pc_t), np.float64)
        for m in model_list:
            eng = ServeEngine(m, mols, spectra, dev, total_peaks=total_peaks)
            eng.amp_dtype = eff_amp
            try:
                with _staged_bag_model(m, dev, stage_gpu):
                    emb_r, words_r = eng.embed_rows(uniq_all)
                    u = eng.encode_units(b_scans, b_mass)
                    formula_ll = m.formula.loglik(u["formula"][:, None], uniq_f_t).float() if m.cfg.formula else None
                    iso_ll = (
                        m.iso_loglik(u["obs_iso"][:, None], uniq_f_t).float()
                        if getattr(m.cfg, "iso_physics", False)
                        else None
                    )
                    parts = [
                        _stage1_chunk(
                            m, u, emb_r, words_r, mass_t, row_mass_t, formula_ll, f_of_t,
                            pc_t[a : a + ROW_CHUNK], pu_t[a : a + ROW_CHUNK], pairs=True,
                            amp_dtype=eff_amp, iso_ll=iso_ll, mass_soft_ppm=mass_soft_ppm,
                        ).cpu().numpy().astype(np.float64)
                        for a in range(0, len(pc_t), ROW_CHUNK)
                    ]
                    s1_sum += np.concatenate(parts) if parts else 0.0
                    del emb_r, words_r, u, formula_ll, iso_ll
            finally:
                eng.pool.shutdown(wait=True)
        s1_avg = s1_sum / float(len(model_list))
        splits = np.cumsum(q_lens)[:-1]
        s1_by_q = np.split(s1_avg, splits)

        sel_rows_ne: list[np.ndarray] = []
        sel_s1_ne: list[np.ndarray] = []
        sel_pr_ne: list[np.ndarray] = []
        for pos_q, idx_loc in enumerate(q_local_idx):
            s_q = s1_by_q[pos_q]
            p_q = pr_all_np[idx_loc]
            comb_q = s_q + float(alpha_prior) * p_q
            if len(idx_loc) > topk:
                ord_c = np.argsort(-comb_q, kind="stable")[:topk]
                if both_top and alpha_prior != 0.0:
                    k_c = (topk + 1) // 2
                    ord_s = np.argsort(-s_q, kind="stable")[:topk]
                    picked = list(ord_c[:k_c].tolist())
                    seen_p = set(picked)
                    for idx_s in ord_s.tolist():
                        if len(picked) >= topk:
                            break
                        if idx_s not in seen_p:
                            picked.append(idx_s)
                            seen_p.add(idx_s)
                    for idx_c in ord_c[k_c:].tolist():
                        if len(picked) >= topk:
                            break
                        if idx_c not in seen_p:
                            picked.append(idx_c)
                            seen_p.add(idx_c)
                    take = np.asarray(picked, dtype=np.int64)
                    take = take[np.argsort(-comb_q[take], kind="stable")]
                else:
                    take = ord_c
            else:
                take = np.argsort(-comb_q, kind="stable")
            sel_rows_ne.append(uniq_all[idx_loc[take]])
            sel_s1_ne.append(s_q[take])
            sel_pr_ne.append(p_q[take])

        x_by_q = [np.zeros(len(r), np.float64) for r in sel_rows_ne]
        cross_models = [m for m in model_list if m.cross is not None]
        if cross_models:
            for m in cross_models:
                eng = ServeEngine(m, mols, spectra, dev, total_peaks=total_peaks)
                eng.amp_dtype = eff_amp
                try:
                    with _staged_bag_model(m, dev, stage_gpu):
                        xs = eng.cross_scores(b_scans, b_mass, sel_rows_ne)
                        for pos_q, xv in enumerate(xs):
                            x_by_q[pos_q] += xv
                finally:
                    eng.pool.shutdown(wait=True)
            inv_cm = 1.0 / float(len(cross_models))
            for pos_q in range(len(x_by_q)):
                x_by_q[pos_q] *= inv_cm

        for pos_q, q_i in enumerate(ch_q):
            out_rows[q_i] = sel_rows_ne[pos_q]
            out_s1[q_i] = sel_s1_ne[pos_q]
            out_x[q_i] = x_by_q[pos_q]
            out_pr[q_i] = sel_pr_ne[pos_q]
        del pu_t, pc_t, f_of_t, row_mass_t, mass_t, uniq_f_t

    return out_rows, out_s1, out_x, out_pr


def _resolve_assets(static_root: Path, bundle: Path):
    art_root = bundle / "artifacts"
    roots = [static_root, art_root]
    store_dir = _find_unique(
        roots,
        lambda p: p.is_file() and p.name == "group_mass.npy" and (p.parent / "meta.json").is_file(),
        "isomers store",
    ).parent
    def _cat_pred(p: Path) -> bool:
        return p.is_file() and p.name == "prior.npy" and (p.parent / "manifest.json").is_file()

    cat_dir: Path | None = None
    if art_root.is_dir():
        with contextlib.suppress(FileNotFoundError):
            cat_dir = _find_unique([art_root], _cat_pred, "catalogue dir").parent
    if cat_dir is None:
        cat_dir = _find_unique(roots, _cat_pred, "catalogue dir").parent
    fp_path = (
        store_dir / "fp.npy"
        if (store_dir / "fp.npy").is_file()
        else _find_unique(roots, lambda p: p.is_file() and p.name == "fp.npy", "fp.npy")
    )
    db_row_path = (
        store_dir / "db_row.npy"
        if (store_dir / "db_row.npy").is_file()
        else (
            cat_dir / "db_row.npy"
            if (cat_dir / "db_row.npy").is_file()
            else _find_unique(roots, lambda p: p.is_file() and p.name == "db_row.npy", "db_row.npy")
        )
    )
    shard_root = _find_unique(
        roots,
        lambda p: p.is_file() and p.name == "casmi-inverse-catalogue.json",
        "casmi-inverse-catalogue.json",
    ).parent
    return store_dir, cat_dir, fp_path, db_row_path, shard_root


def load_bag_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[BagModel, dict, list[str], dict | None]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    rec = ckpt["config"]
    m_rec = rec["model"]
    cfg = BagConfig(**{k: v for k, v in m_rec.items() if k in BagConfig.__dataclass_fields__})
    model = BagModel(cfg).to(device).eval()
    state = ckpt["model"]
    if "ema" in ckpt and isinstance(ckpt["ema"], dict) and "avg" in ckpt["ema"]:
        model.load_state_dict(state)
        params = [p for p in model.parameters() if p.requires_grad]
        with torch.no_grad():
            for p, a in zip(params, ckpt["ema"]["avg"], strict=True):
                p.copy_(a.to(device))
    elif "ema" in ckpt and isinstance(ckpt["ema"], dict):
        model.load_state_dict(ckpt["ema"])
    else:
        model.load_state_dict(state)
    adduct_names = ckpt.get("adduct_names")
    if adduct_names is None:
        adduct_names = pack.load(mmap=True)["manifest"]["adducts"]
    prior_model = ckpt.get("prior")
    return model, rec, list(adduct_names), prior_model


@lru_cache(maxsize=65536)
def _cached_metric_key(smi: str) -> str:
    from casmi.core.chem import metric_key

    mk = metric_key(smi)
    if isinstance(mk, bytes):
        return mk.decode()
    return mk or smi


def _smiles_of_rows(rows: np.ndarray, cat: catalogue.Catalogue, heap: np.ndarray, off: np.ndarray, ext_smi: list[str]) -> list[str]:
    out = []
    for r in rows.tolist():
        if r < cat.n:
            out.append(bytes(heap[int(off[r]) : int(off[r + 1])]).decode("utf-8"))
        else:
            out.append(ext_smi[r - cat.n])
    return out


def _libsearch_hits(test_df: pl.DataFrame, neutral: np.ndarray, train_path: Path, window_da: float = 0.01) -> dict[str, list[tuple[str, str, float]]]:
    import pyarrow.parquet as pq

    from casmi.core.chem import ELEMENT_MASSES, formula_vector, parse_formula

    meta = pl.scan_parquet(train_path).select("inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz").collect()
    formulas = meta["molecular_formula"].unique().to_list()
    f_mass = {}
    for f in formulas:
        if not f:
            continue
        try:
            v = formula_vector(parse_formula(str(f).strip().rstrip("+-")))
            f_mass[f] = float(v @ ELEMENT_MASSES)
        except Exception:
            pass
    t_mass = np.array([f_mass.get(f, np.nan) for f in meta["molecular_formula"].to_list()], np.float64)
    t_prec = meta["precursor_mz"].to_numpy().astype(np.float64)
    t_ik14 = meta["inchikey14"].fill_null("").to_list()
    t_smi = meta["normalized_smiles"].fill_null("").to_list()

    known = np.flatnonzero(np.isfinite(t_mass))
    order = known[np.argsort(t_mass[known], kind="stable")]
    ms_sorted = t_mass[order]

    need: set[int] = set()
    q_refs: list[np.ndarray] = []
    for m in neutral.tolist():
        if not np.isfinite(m):
            q_refs.append(np.zeros(0, np.int64))
            continue
        lo = int(np.searchsorted(ms_sorted, m - window_da, "left"))
        hi = int(np.searchsorted(ms_sorted, m + window_da, "right"))
        refs = order[lo:hi]
        q_refs.append(refs)
        need.update(refs.tolist())
    if not need:
        return {}

    rows = np.array(sorted(need), np.int64)
    raw = pq.ParquetFile(train_path)
    peaks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    base = 0
    for g in range(raw.num_row_groups):
        n = raw.metadata.row_group(g).num_rows
        sel = rows[(rows >= base) & (rows < base + n)]
        if len(sel):
            got = pl.from_arrow(raw.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities"]))[sel - base]
            for r, a, b in zip(sel.tolist(), got["ms2_mzs"].to_list(), got["ms2_normalized_intensities"].to_list(), strict=True):
                peaks[r] = (np.asarray(a, np.float32), np.asarray(b, np.float32))
        base += n

    mzs_l, its_l, lens_l, where = [], [], [], {}

    def slot(key, mz_a, it_a, pmz):
        if key not in where:
            a, b = clean_spectrum(mz_a, it_a, pmz)
            where[key] = len(lens_l)
            mzs_l.append(a)
            its_l.append(b)
            lens_l.append(len(a))
        return where[key]

    qs, rs, owner, ref_idx = [], [], [], []
    mids_col = test_df["molecule_id"].to_list()
    mzs_col = test_df["ms2_mzs"].to_list()
    its_col = test_df["ms2_normalized_intensities"].to_list()
    pmz_col = test_df["precursor_mz"].to_list()
    for i, refs in enumerate(q_refs):
        if not len(refs):
            continue
        q = slot(("q", i), np.asarray(mzs_col[i] or [], np.float64), np.asarray(its_col[i] or [], np.float64), float(pmz_col[i]))
        mid = str(mids_col[i])
        for r in refs.tolist():
            qs.append(q)
            rs.append(slot(("r", r), *peaks[r], float(t_prec[r])))
            owner.append(mid)
            ref_idx.append(r)
    if not qs:
        return {}
    off = np.concatenate([[0], np.cumsum(lens_l)]).astype(np.int64)
    sims = entropy_score_pairs(
        np.array(qs, np.int64), np.array(rs, np.int64),
        np.concatenate(mzs_l), np.concatenate(its_l), off, ENTROPY_TOL,
    )
    best: dict[tuple[str, str], tuple[str, float]] = {}
    for mid, r, sim in zip(owner, ref_idx, sims.tolist(), strict=True):
        smi = t_smi[r]
        ik = t_ik14[r]
        if not smi or not ik:
            continue
        cur = best.get((mid, ik))
        if cur is None or sim > cur[1]:
            best[(mid, ik)] = (smi, float(sim))
    out: dict[str, list[tuple[str, str, float]]] = {}
    for (mid, ik), (smi, sim) in best.items():
        out.setdefault(mid, []).append((ik, smi, sim))
    return out


def _raw_ce_list(val) -> list[float] | None:
    if val is None:
        return None
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return [v] if (np.isfinite(v) and v > 0.0) else None
    if isinstance(val, str):
        import re

        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", val)]
        nums = [v for v in nums if np.isfinite(v) and v > 0.0]
        return nums if nums else None
    nums = [float(x) for x in val if x is not None]
    nums = [v for v in nums if np.isfinite(v) and v > 0.0]
    return nums if nums else None


def _prefer_monomer_scans(grp: list[int], add_col: list) -> list[int]:
    mono = [r for r in grp if not is_multimer_adduct(add_col[r])]
    return mono if mono else grp


def _extract_raw_scans(df: pl.DataFrame, scan_groups: list[list[int]], indices: np.ndarray) -> list[list[dict]]:
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    ce_col = df["collision_energy_ev"].to_list() if "collision_energy_ev" in df.columns else [None] * df.height
    out: list[list[dict]] = []
    for qi in indices.tolist():
        grp = _prefer_monomer_scans(scan_groups[qi], add_col)[:MAX_SCANS]
        bag_s: list[dict] = []
        for r in grp:
            pmz = pmz_col[r]
            if pmz is None or not np.isfinite(float(pmz)):
                continue
            bag_s.append({
                "mz": np.asarray(mzs_col[r] or [], dtype=np.float64),
                "intensity": np.asarray(its_col[r] or [], dtype=np.float32),
                "precursor_mz": float(pmz),
                "adduct": normalize_adduct_alias(str(add_col[r] or "[M+H]+")),
                "ce": _raw_ce_list(ce_col[r]),
            })
        out.append(bag_s)
    return out


def serve(
    bundle: Path,
    static_root: Path,
    test_path: Path,
    out_csv: Path,
    report_path: Path,
    *,
    mode: str = "spectral",
    strict: bool = False,
    device_name: str = "auto",
    ppm: float = lists.WINDOW_PPM,
    alpha_prior: float | None = None,
    train_lib: Path | None = None,
    topk: int = 96,
    iso_topk: int = 48,
    both_top: bool = True,
    isophys_ckpt: Path | None = None,
    w_bag: float = 1.0,
    w_iso: float = 1.0,
    iso_pair_budget: int = 400_000,
    c1_gate_path: Path | None = None,
    c1_mode: str = "bayes_odds",
    c1_neural_temp: float | None = None,
    c1_eps_cat: float = 0.25,
    c1_absent_floor: float | None = 0.15,
    c1_hidden_electron_shift: bool | str = "auto",
) -> dict:
    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else ("cpu" if device_name == "auto" else device_name)
    )
    ckpt_path = bundle / "artifacts/bag_model.pt"
    model, rec, adduct_names, prior_model = load_bag_checkpoint(ckpt_path, device)
    prior_json = bundle / "artifacts/prior_f0.json"
    if prior_model is None and prior_json.is_file():
        prior_model = json.loads(prior_json.read_text())

    iso_path = isophys_ckpt
    if iso_path is not None and strict and not iso_path.is_file():
        raise FileNotFoundError(f"missing isophys checkpoint: {iso_path}")
    if iso_path is None and (bundle / "artifacts/isophys.pt").is_file():
        iso_path = bundle / "artifacts/isophys.pt"
    gate_path = c1_gate_path
    if gate_path is None and mode == "gated" and (bundle / "artifacts/c1_gate.json").is_file():
        gate_path = bundle / "artifacts/c1_gate.json"

    store_dir, cat_dir, fp_path, db_row_path, shard_root = _resolve_assets(static_root, bundle)
    ident_path = _resolve_ident_path(store_dir, cat_dir, [bundle / "artifacts", static_root])
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=fp_path, ident_path=ident_path)
    mols = ShardMolecules(cat, db_row_path, shard_root)
    heap = np.load(store_dir / "smiles_heap.npy", mmap_mode="r")
    off = np.load(store_dir / "smiles_off.npy", mmap_mode="r")
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []

    df = pl.read_parquet(test_path)
    spectra, neutral, mol_ids, scan_groups = _pack_test_spectra(df, adduct_names)
    N = len(mol_ids)
    scans = np.full((N, MAX_SCANS), -1, np.int32)
    mass = np.zeros(N, np.float64)
    alt_masses: list[list[float]] = [[] for _ in range(N)]
    valid_q = np.zeros(N, np.bool_)
    pmz_col_s = df["precursor_mz"].to_list()
    add_col_s = df["adduct"].to_list()
    mode_col_s = df["ionization_mode"].to_list() if "ionization_mode" in df.columns else [None] * df.height
    cnt_list_s = spectra.count.tolist()
    for i, grp in enumerate(scan_groups):
        use = _prefer_monomer_scans(grp, add_col_s)[:MAX_SCANS]
        scans[i, : len(use)] = use
        prim_m, alts_m, _ = reconcile_bag_neutral_mass(
            [pmz_col_s[r] for r in grp],
            [add_col_s[r] for r in grp],
            [mode_col_s[r] for r in grp],
            [cnt_list_s[r] for r in grp],
        )
        if np.isfinite(prim_m) and prim_m > 0.0:
            mass[i] = prim_m
            alt_masses[i] = alts_m
            valid_q[i] = True

    use_prior = prior_model if mode in ("prior", "full", "gated") else None
    ap = (0.0 if (use_prior is None or mode == "spectral")
          else (float(alpha_prior) if alpha_prior is not None else float(use_prior.get("alpha", 0.75))))
    w_lib = float(prior_model.get("w_lib", 12.0)) if mode == "full" and use_prior is not None else 0.0
    lib_floor = float(prior_model.get("lib_floor", 0.50)) if use_prior is not None else 0.50
    lib_absent_thr = float(prior_model.get("lib_absent_thr", 0.75)) if use_prior is not None else 0.75

    tp = train_lib
    if mode in ("full", "gated") and tp is None:
        try:
            tp = _find_unique(
                [static_root, test_path.parent],
                lambda p: p.is_file() and p.name == "train.parquet",
                "train.parquet",
            )
        except FileNotFoundError:
            tp = None

    lib_hits_map: dict[str, list[tuple[str, str, float]]] = {}
    gated_hits_map: dict[str, list[dict]] = {}
    c1_gate = None
    if mode == "full" and tp is not None and tp.is_file():
        lib_hits_map = _libsearch_hits(df, neutral, tp)
    elif mode == "gated":
        if gate_path is None or not gate_path.is_file():
            if strict:
                raise FileNotFoundError(f"missing c1_gate json for gated mode: {gate_path}")
        elif tp is None or not tp.is_file():
            if strict:
                raise FileNotFoundError(f"missing train.parquet for gated mode: {tp}")
        else:
            from dataclasses import replace

            from casmi.pipeline.crossfit.c1_gate import C1Gate, LibraryIndex, search_library

            c1_gate = C1Gate.load(gate_path)
            if c1_neural_temp is not None:
                c1_gate = replace(c1_gate, neural_temp=float(c1_neural_temp))
            if c1_absent_floor is not None:
                c1_gate = replace(c1_gate, absent_floor=float(c1_absent_floor))
            lib_idx = LibraryIndex(tp)
            gated_hits_map = search_library(df, lib_idx, top_k=10, hidden_electron_shift=c1_hidden_electron_shift)

    engine = ServeEngine(model, mols, spectra, device)
    v_idx = np.flatnonzero(valid_q)
    try:
        v_alts = [alt_masses[int(qi)] for qi in v_idx.tolist()]
        r_rows, r_s1, r_x, r_pr = score_queries(
            engine, cat, scans[v_idx], mass[v_idx], ppm=ppm, prior_model=use_prior, alpha_prior=ap,
            both_top=both_top, topk=topk, alt_masses=v_alts if any(v_alts) else None,
        )
    finally:
        engine.pool.shutdown(wait=True)
    smis_all = [_smiles_of_rows(rows, cat, heap, off, ext_smi) if len(rows) else [] for rows in r_rows]

    iso_scores: list[np.ndarray] | None = None
    iso_skipped_deadline = False
    if iso_path is not None and iso_path.is_file():
        if deadline_exceeded(margin_s=300.0):
            iso_skipped_deadline = True
        else:
            del engine, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            from casmi.models.isophys.score import load_isophys_checkpoint, score_raw_bags_candidates

            iso_model = load_isophys_checkpoint(iso_path, device, use_ema=True)
            raw_bags = _extract_raw_scans(df, scan_groups, v_idx)
            iso_sel: list[np.ndarray] = []
            iso_smis: list[list[str]] = []
            for k in range(len(v_idx)):
                n_c = len(smis_all[k])
                if iso_topk > 0 and n_c > iso_topk:
                    base_sc = w_bag * (r_s1[k] + r_x[k]) + (ap * r_pr[k] if use_prior is not None else 0.0)
                    sel = np.argsort(-base_sc, kind="stable")[:iso_topk]
                else:
                    sel = np.arange(n_c, dtype=np.int64)
                iso_sel.append(sel)
                iso_smis.append([smis_all[k][int(p)] for p in sel.tolist()])
            iso_out = score_raw_bags_candidates(
                iso_model, raw_bags, iso_smis, device,
                use_cache=False, workers=shard_workers(4), pair_budget=iso_pair_budget, use_bilateral=True,
            )
            iso_scores = []
            for k, res in enumerate(iso_out):
                n_c = len(smis_all[k])
                sel = iso_sel[k]
                arr = np.asarray(res["score"], dtype=np.float64)
                if len(sel) == n_c:
                    iso_scores.append(arr)
                else:
                    fill = float(np.min(arr)) - 2.0 if len(arr) else 0.0
                    full_arr = np.full(n_c, fill, dtype=np.float64)
                    full_arr[sel] = arr
                    iso_scores.append(full_arr)
            del iso_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    predictions: list[tuple[str, str]] = []
    n_fallbacks = 0
    errors: list[str] = []
    pos_map = {int(q): k for k, q in enumerate(v_idx.tolist())}
    for i, mid in enumerate(mol_ids):
        try:
            if i not in pos_map:
                raise ValueError("no finite precursor mass")
            k = pos_map[i]
            rows = r_rows[k]
            smis = smis_all[k]
            hits = lib_hits_map.get(mid)
            ghits = gated_hits_map.get(mid)
            if len(rows) == 0 and not hits and not ghits:
                n_fallbacks += 1
                predictions.append((mid, ";".join(_dedup_top_k(()))))
                continue
            sc = w_bag * (r_s1[k] + r_x[k])
            if iso_scores is not None and len(iso_scores[k]) == len(sc):
                sc = sc + w_iso * iso_scores[k]
            if use_prior is not None:
                sc = sc + ap * r_pr[k]
            if mode == "gated" and c1_gate is not None:
                from casmi.pipeline.crossfit.c1_gate import fuse_bayes

                cat_keys = [_cached_metric_key(s) for s in smis]
                ranked = fuse_bayes(
                    cat_keys, sc, ghits, c1_gate,
                    max_rank=25, cat_smiles=smis, mode=c1_mode, eps_cat=c1_eps_cat,
                )
                ranked_smis = [s for _k, s, _p in ranked if s]
                predictions.append((mid, ";".join(_dedup_top_k(ranked_smis))))
            elif mode == "full" and hits:
                best: dict[str, tuple[str, float]] = {}
                for smi, val in zip(smis, sc.tolist(), strict=True):
                    mk = _cached_metric_key(smi)
                    prev = best.get(mk)
                    if prev is None or val > prev[1]:
                        best[mk] = (smi, val)
                top_cat = max((v[1] for v in best.values()), default=0.0)
                seen_lib: dict[str, tuple[str, float]] = {}
                for _ik, lsmi, lscore in hits:
                    mk = _cached_metric_key(lsmi)
                    prev = seen_lib.get(mk)
                    if prev is None or lscore > prev[1]:
                        seen_lib[mk] = (lsmi, lscore)
                for mk, (lsmi, lscore) in seen_lib.items():
                    if mk in best:
                        if lscore > lib_floor:
                            best[mk] = (best[mk][0], best[mk][1] + w_lib * (lscore - lib_floor))
                    elif lscore >= lib_absent_thr:
                        best[mk] = (lsmi, top_cat - 1.0 + w_lib * (lscore - lib_absent_thr))
                ranked_smis = [v[0] for v in sorted(best.values(), key=lambda kv: -kv[1])]
                predictions.append((mid, ";".join(_dedup_top_k(ranked_smis))))
            else:
                ord_c = np.argsort(-sc, kind="stable")
                predictions.append((mid, ";".join(_dedup_top_k(smis[p] for p in ord_c.tolist()))))
        except Exception as exc:
            if strict:
                raise
            n_fallbacks += 1
            errors.append(f"{mid}: {exc}")
            predictions.append((mid, ";".join(_dedup_top_k(()))))

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["molecule_id", "smiles"])
    writer.writerows(predictions)
    _atomic_write_text(out_csv, buf.getvalue())

    report = {
        "mode": mode,
        "topk": int(topk),
        "iso_topk": int(iso_topk),
        "both_top": bool(both_top),
        "has_isophys": iso_scores is not None,
        "iso_skipped_deadline": bool(iso_skipped_deadline),
        "has_c1_gate": c1_gate is not None,
        "w_bag": float(w_bag),
        "w_iso": float(w_iso),
        "alpha_prior": float(ap),
        "n_queries": N,
        "n_fallbacks": n_fallbacks,
        "fallback_rate": n_fallbacks / max(N, 1),
        "libsearch_queries": len(gated_hits_map) if c1_gate is not None else len(lib_hits_map),
        "errors": errors[:20],
        "device": str(device),
    }
    _atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    return report


def _parse_shift_arg(raw: str) -> bool | str:
    s = raw.strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return "auto"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--static-root", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--mode", choices=("spectral", "prior", "full", "gated"), default="spectral")
    ap.add_argument("--alpha-prior", type=float, default=None)
    ap.add_argument("--train-lib", type=Path, default=None)
    ap.add_argument("--topk", type=int, default=96)
    ap.add_argument("--iso-topk", type=int, default=48)
    ap.add_argument("--no-both-top", action="store_true")
    ap.add_argument("--isophys-ckpt", type=Path, default=None)
    ap.add_argument("--w-bag", type=float, default=1.0)
    ap.add_argument("--w-iso", type=float, default=1.0)
    ap.add_argument("--iso-pair-budget", type=int, default=400_000)
    ap.add_argument("--c1-gate", type=Path, default=None)
    ap.add_argument("--c1-mode", default="bayes_odds")
    ap.add_argument("--c1-neural-temp", type=float, default=None)
    ap.add_argument("--c1-eps-cat", type=float, default=0.25)
    ap.add_argument("--c1-absent-floor", type=float, default=0.15)
    ap.add_argument("--c1-hidden-electron-shift", default="auto")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ppm", type=float, default=lists.WINDOW_PPM)
    a = ap.parse_args()
    serve(
        a.bundle, a.static_root, a.test, a.out, a.report,
        mode=a.mode, strict=a.strict, device_name=a.device, ppm=a.ppm,
        alpha_prior=a.alpha_prior, train_lib=a.train_lib, topk=a.topk,
        iso_topk=a.iso_topk, both_top=not a.no_both_top,
        isophys_ckpt=a.isophys_ckpt, w_bag=a.w_bag, w_iso=a.w_iso,
        iso_pair_budget=a.iso_pair_budget, c1_gate_path=a.c1_gate,
        c1_mode=a.c1_mode, c1_neural_temp=a.c1_neural_temp,
        c1_eps_cat=a.c1_eps_cat, c1_absent_floor=a.c1_absent_floor,
        c1_hidden_electron_shift=_parse_shift_arg(a.c1_hidden_electron_shift),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
