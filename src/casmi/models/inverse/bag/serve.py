from __future__ import annotations

import argparse
import csv
import io
import json
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.core.chem import (
    ELECTRON,
    PROTON,
    parse_adduct,
)
from casmi.core.molgraph import encode as encode_graph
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
)

from .batch import Shape, fill_molecules, fill_pairs
from .model import BagConfig, BagModel, unpack_bits
from .molecules import WORDS, _gather_csr, bit_words
from .spectra import MAX_SCANS, UnitShape, units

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

    parsed_vocab = [parse_adduct(a) for a in adduct_names]
    pos_vocab = np.array([p.charge > 0 for p in parsed_vocab], np.bool_)
    mzs_col = df["ms2_mzs"].to_list()
    its_col = df["ms2_normalized_intensities"].to_list()
    pmz_col = df["precursor_mz"].to_list()
    add_col = df["adduct"].to_list()
    ce_col = df["collision_energy_ev"].to_list() if "collision_energy_ev" in df.columns else [None] * n
    mids = df["molecule_id"].to_list()

    for i in range(n):
        m_arr = np.asarray(mzs_col[i] or [], dtype=np.float32)
        it_arr = np.asarray(its_col[i] or [], dtype=np.float32)
        k = min(len(m_arr), len(it_arr))
        if k > 0:
            m_arr, it_arr = m_arr[:k], it_arr[:k]
            valid_p = np.isfinite(m_arr) & np.isfinite(it_arr) & (it_arr > 0)
            m_arr, it_arr = m_arr[valid_p], it_arr[valid_p]
            if len(m_arr) > 0:
                keep = np.sort(np.argsort(-it_arr)[: pack.PEAKS]) if len(m_arr) > pack.PEAKS else np.arange(len(m_arr))
                top = float(it_arr.max())
                mz[i, : len(keep)] = m_arr[keep]
                inten[i, : len(keep)] = np.clip(it_arr[keep] / top, 0.0, 1.0)
                count[i] = len(keep)
        pmz_raw = pmz_col[i]
        if pmz_raw is not None and np.isfinite(float(pmz_raw)):
            pmz = float(pmz_raw)
            precursor[i] = pmz
            add_name = str(add_col[i] or "[M+H]+")
            aid = adduct_vocab.get(add_name, adduct_vocab.get("[M+H]+", 0))
            adduct[i] = aid
            positive[i] = bool(pos_vocab[aid])
            pa = parse_adduct(add_name)
            neutral[i] = pa.neutral_mass(pmz) if pa is not None else pmz
        c0, c1, c2, ok = _parse_ce(ce_col[i])
        ce[i] = (c0, c1, c2)
        has_ce[i] = ok

    vocab = AdductVocab(adduct_names)
    deltas = np.stack([
        np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
        for c, m in zip(vocab.charge.tolist(), vocab.carrier_mass.tolist(), strict=True)
    ])
    spectra = SimpleNamespace(
        mz=mz, inten=inten, count=count, precursor=precursor, neutral=neutral,
        adduct=adduct, positive=positive, ce=ce, has_ce=has_ce, names=adduct_names, deltas=deltas,
    )
    by_mol: dict[str, list[int]] = {}
    for idx, mid in enumerate(mids):
        by_mol.setdefault(str(mid), []).append(idx)
    mol_ids = list(by_mol.keys())
    scan_groups = [by_mol[m] for m in mol_ids]
    return spectra, neutral, mol_ids, scan_groups


class ShardMolecules:
    def __init__(self, cat: catalogue.Catalogue, db_row_path: Path, shard_root: Path):
        self.cat = cat
        self.n, self.x = cat.n, cat.x
        self.db_row = np.load(db_row_path, mmap_mode="r")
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
        self._shards: dict[int, tuple] = {}
        self._shard_lock = threading.Lock()
        self._ext_smi = cat.ext["smiles"].to_list() if cat.x else []
        self._ext_fp_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._ext_g_cache: dict[int, np.ndarray] = {}
        self._ext_lock = threading.Lock()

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
            for arr in (fp_idx, fp_val, g_idx):
                if hasattr(arr, "_mmap") and arr._mmap is not None:
                    arr._mmap.madvise(mmap.MADV_RANDOM)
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

    def prefetch(self, ids: np.ndarray, graphs: bool = True) -> None:
        return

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
    def __init__(self, model: BagModel, mols, spectra, dev: torch.device, row_len: int = 512, total_peaks: int = 384, cuts: int | None = None):
        self.model = model
        self.mols = mols
        self.spectra = spectra
        self.dev = dev
        self.multi = model.cfg.multi
        self.total = total_peaks
        self.cuts = model.cfg.fragment_cuts if cuts is None else cuts
        self.cross = model.cross is not None
        self.mol_shape = Shape(UnitShape(1, 1, 8), MOL_CHUNK + 1, MOL_CHUNK * 420, 1500, 0, 0, False)
        self.unit_shape = Shape(UnitShape(EVAL_UNITS, EVAL_ROWS, row_len), 2, 64, 2, 0, 0, False, False)
        self.cross_mols = CROSS_UNITS * (2 * TOPK + 1)
        self.cross_shape = Shape(
            UnitShape(CROSS_UNITS, CROSS_UNITS * 400 // row_len + 8, row_len),
            self.cross_mols + 1, (self.cross_mols + 1) * 420, CROSS_GRAPH_ROWS, self.cross_mols, 0, True,
        )
        self.pool = ThreadPoolExecutor(4)

    def _mol_buffers(self, ids: np.ndarray):
        out = []
        self.mols.prefetch(ids, True)
        todo = np.arange(len(ids))
        while len(todo):
            take = todo[:MOL_CHUNK]
            buf = self.mol_shape.empty()
            v = self.mol_shape.views(buf)
            ok, _ = fill_molecules(v, self.mols, ids[take], np.arange(len(take)))
            assert ok.any()
            out.append((buf, take[ok], np.flatnonzero(ok)))
            todo = np.r_[take[~ok], todo[MOL_CHUNK:]]
        return out

    def _words_chunk(self, ids: np.ndarray) -> np.ndarray:
        off, idx, _ = self.mols.fingerprints(ids)
        words = np.zeros((len(ids), WORDS), np.uint64)
        bit_words(self.mols.morgan(ids), off, idx, words)
        return words.view(np.int64)

    @torch.no_grad()
    def embed_rows(self, ids: np.ndarray) -> tuple[torch.Tensor | None, torch.Tensor]:
        n = len(ids)
        words = torch.zeros(n, WORDS, device=self.dev, dtype=torch.int64)
        if not self.model.cfg.use_ret:
            chunk = 4 * MOL_CHUNK
            futures = [self.pool.submit(self._words_chunk, ids[a:a + chunk]) for a in range(0, n, chunk)]
            for a, f in zip(range(0, n, chunk), futures, strict=True):
                w = f.result()
                words[a:a + len(w)] = torch.from_numpy(w).to(self.dev)
            return None, words
        emb = torch.zeros(n, self.model.cfg.d_embed, device=self.dev, dtype=torch.bfloat16)
        futures = [self.pool.submit(self._mol_buffers, ids[a:a + 4 * MOL_CHUNK]) for a in range(0, n, 4 * MOL_CHUNK)]
        for a, f in zip(range(0, n, 4 * MOL_CHUNK), futures, strict=True):
            for buf, at, slot in f.result():
                v = _device(buf, self.mol_shape, self.dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e, _, _ = self.model.molecules(v)
                pos = torch.from_numpy(a + at).to(self.dev)
                sl = torch.from_numpy(slot).to(self.dev)
                emb[pos] = e[sl].to(torch.bfloat16)
                words[pos] = v["words"][sl]
        return emb, words

    @torch.no_grad()
    def encode_units(self, scans: np.ndarray, mass: np.ndarray) -> dict[str, torch.Tensor]:
        n = len(scans)
        outs: dict[str, list] = {}
        order = []
        todo = np.arange(n)
        while len(todo):
            take = todo[:EVAL_UNITS]
            buf = self.unit_shape.empty()
            v = self.unit_shape.views(buf)
            info = units(self.spectra, self.unit_shape.units, v, scans[take], mass[take], self.multi, self.total)
            ok = info["fit"]
            assert ok.any()
            d = _device(buf, self.unit_shape, self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                u, _ = self.model.units(d)
            for k, t in u.items():
                outs.setdefault(k, []).append(t[: len(take)][torch.from_numpy(ok).to(self.dev)].float())
            order.append(take[ok])
            todo = np.r_[take[~ok], todo[EVAL_UNITS:]]
        at = np.concatenate(order)
        inv = torch.from_numpy(np.argsort(at)).to(self.dev)
        return {k: torch.cat(v)[inv] for k, v in outs.items()}

    def _cross_buffer(self, scans, mass, cand):
        sh = self.cross_shape
        if sum(len(c) for c in cand) > self.cross_mols:
            return None
        buf = sh.empty()
        v = sh.views(buf)
        info = units(self.spectra, sh.units, v, scans, mass, self.multi, self.total)
        if not info["fit"].all():
            return None
        ids = np.concatenate(cand)
        bag_of = np.repeat(np.arange(len(cand)), [len(c) for c in cand])
        ok, graphs = fill_molecules(v, self.mols, ids, np.arange(len(ids)))
        if not ok.all():
            return None
        pair_unit = bag_of
        pair_mol = np.arange(len(ids))
        formula = self.mols.formula(ids)
        fill_pairs(v, self.mols, graphs, pair_mol, pair_unit, pair_mol, formula, info, self.cuts)
        splits = np.cumsum([len(c) for c in cand])[:-1]
        return buf, splits, len(ids)

    @torch.no_grad()
    def cross_scores(self, scans: np.ndarray, mass: np.ndarray, cand: list[np.ndarray]) -> list[np.ndarray]:
        groups, at, size = [], 0, 0
        for i, c in enumerate(cand):
            if i > at and (i - at == CROSS_UNITS or size + len(c) > self.cross_mols):
                groups.append(np.arange(at, i))
                at, size = i, 0
            size += len(c)
        groups.append(np.arange(at, len(cand)))
        out: list[np.ndarray | None] = [None] * len(cand)
        todo = [(g, self.pool.submit(self._cross_buffer, scans[g], mass[g], [cand[i] for i in g])) for g in groups]
        while todo:
            g, f = todo.pop(0)
            got = f.result()
            if got is None:
                assert len(g) > 1
                h = len(g) // 2
                todo = [(p, self.pool.submit(self._cross_buffer, scans[p], mass[p], [cand[i] for i in p]))
                        for p in (g[:h], g[h:])] + todo
                continue
            buf, splits, P = got
            v = _device(buf, self.cross_shape, self.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, x = self.model.units(v)
                _, states, valid = self.model.molecules(v)
                logits = self.model.cross_logits(x, v, states, valid, v["pair_unit"].long(), v["pair_mol"].long())[:P].float().cpu().numpy().astype(np.float64)
            parts = np.split(logits, splits)
            for i, p in zip(g.tolist(), parts, strict=True):
                out[i] = p
        return out


def _stage1_chunk(
    model: BagModel, u: dict[str, torch.Tensor], emb_r: torch.Tensor | None,
    words_r: torch.Tensor, mass_t: torch.Tensor, row_mass: torch.Tensor, formula_ll: torch.Tensor | None,
    f_of: torch.Tensor, cols: torch.Tensor, bags_sl: slice | torch.Tensor, pairs: bool = False,
) -> torch.Tensor:
    dev = words_r.device
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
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
            fterm = model.formula_w() * ll + model.mass_term(pp)
            terms = fterm if terms is None else (terms + fterm)
        return terms.float()


@torch.no_grad()
def score_queries(
    engine: ServeEngine,
    cat: catalogue.Catalogue,
    scans: np.ndarray,
    mass: np.ndarray,
    *,
    ppm: float = lists.WINDOW_PPM,
    prior_model: dict | None = None,
    alpha_prior: float = 0.0,
    both_top: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    dev = engine.dev
    model = engine.model
    N = len(mass)
    order = np.argsort(mass, kind="stable")
    s_lo_all, s_hi_all, e_lo_all, e_hi_all = cat.window(mass[order], ppm)

    plan = []
    start = 0
    while start < N:
        stop = min(start + MAX_BAGS, N)
        reach = np.maximum.accumulate(s_hi_all[start:stop])
        gap = np.r_[0, np.maximum(s_lo_all[start + 1:stop] - reach[:-1], 0)]
        size = reach - s_lo_all[start] - np.cumsum(gap)
        stop = start + max(1, int(np.searchsorted(size, MAX_ROWS, "right")))
        plan.append(order[start:stop])
        start = stop

    p_mean = p_spread = p_weight = None
    if prior_model is not None:
        p_mean = torch.tensor(prior_model["mean"], dtype=torch.float32, device=dev)
        p_spread = torch.tensor(prior_model["spread"], dtype=torch.float32, device=dev)
        p_weight = torch.tensor(prior_model["weight"], dtype=torch.float32, device=dev)

    out_rows: list[np.ndarray | None] = [None] * N
    out_s1: list[np.ndarray | None] = [None] * N
    out_x: list[np.ndarray | None] = [None] * N
    out_pr: list[np.ndarray | None] = [None] * N

    for idx in plan:
        B = len(idx)
        b_scans, b_mass = scans[idx], mass[idx]
        s_lo, s_hi, e_lo, e_hi = cat.window(b_mass, ppm)
        m_slo, m_shi = lists._merge(s_lo, s_hi)
        m_elo, m_ehi = lists._merge(e_lo, e_hi)
        store = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(m_slo, m_shi, strict=True)]) if len(m_slo) else np.zeros(0, np.int64)
        ext = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(m_elo, m_ehi, strict=True)]) if len(m_elo) else np.zeros(0, np.int64)
        store_spans = list(zip(m_slo.tolist(), m_shi.tolist(), strict=True))
        ident_s = np.concatenate([np.asarray(cat.ident[a:b]) for a, b in store_spans]) if store_spans else np.zeros(0, np.uint32)
        valid_s = ident_s == store
        valid_e = cat.ext_ok[ext] if len(ext) else np.zeros(0, np.bool_)
        rows = np.concatenate([store, cat.n + ext])
        valid = np.concatenate([valid_s, valid_e])
        lo = np.stack([lists._locate(s_lo, m_slo, m_shi, 0), lists._locate(e_lo, m_elo, m_ehi, len(store))], axis=1)
        hi = lo + np.stack([s_hi - s_lo, e_hi - e_lo], axis=1)

        enc = np.flatnonzero(valid)
        if len(enc) == 0:
            for q_i in idx.tolist():
                out_rows[q_i] = np.zeros(0, np.int64)
                out_s1[q_i] = np.zeros(0, np.float64)
                out_x[q_i] = np.zeros(0, np.float64)
                out_pr[q_i] = np.zeros(0, np.float64)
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
        formula_ll = model.formula.loglik(u["formula"][:, None], torch.from_numpy(uniq_f).to(dev)[None]).float() if model.cfg.formula else None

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
        top_s = torch.full((B, TOPK), neg, device=dev)
        top_i = torch.full((B, TOPK), -1, dtype=torch.long, device=dev)
        ptop_s = torch.full((B, TOPK), neg, device=dev) if (both_top and pr_scores_all is not None) else None
        ptop_i = torch.full((B, TOPK), -1, dtype=torch.long, device=dev) if ptop_s is not None else None

        n_store_enc = int(np.searchsorted(enc, len(store)))
        spans = []
        for a in range(0, n_store_enc, ROW_CHUNK):
            z = min(a + ROW_CHUNK, n_store_enc)
            i0 = int(np.searchsorted(hi[:, 0], enc[a], "right"))
            i1 = int(np.searchsorted(lo[:, 0], enc[z - 1], "right"))
            if i0 < i1:
                spans.append((a, z, i0, i1))
        for a in range(n_store_enc, len(enc), ROW_CHUNK):
            spans.append((a, min(a + ROW_CHUNK, len(enc)), 0, B))

        for a, z, i0, i1 in spans:
            bags_sl = slice(i0, i1)
            cols = torch.arange(a, z, device=dev)
            rpos = enc_t[cols]
            inside = ((rpos[None, None] >= lo_t[bags_sl, :, None]) & (rpos[None, None] < hi_t[bags_sl, :, None])).any(1)
            s = _stage1_chunk(model, u, emb_r, words_r, mass_t, row_mass, formula_ll, f_of, cols, bags_sl).masked_fill(~inside, neg)
            cidx = cols[None].expand(i1 - i0, -1)
            if ptop_s is not None:
                k_s, k = torch.cat([top_s[bags_sl], s], 1).topk(TOPK, dim=1)
                top_i[bags_sl] = torch.cat([top_i[bags_sl], cidx], 1).gather(1, k)
                top_s[bags_sl] = k_s
                sp = (s + alpha_prior * pr_scores_all[cols][None]).masked_fill(~inside, neg)
                pk_s, pk = torch.cat([ptop_s[bags_sl], sp], 1).topk(TOPK, dim=1)
                ptop_i[bags_sl] = torch.cat([ptop_i[bags_sl], cidx], 1).gather(1, pk)
                ptop_s[bags_sl] = pk_s
            else:
                sc = (s + alpha_prior * pr_scores_all[cols][None]).masked_fill(~inside, neg) if (pr_scores_all is not None and alpha_prior != 0.0) else s
                k_s, k = torch.cat([top_s[bags_sl], sc], 1).topk(TOPK, dim=1)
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
        if total_c == 0:
            s1_list = [np.zeros(0, np.float64) for _ in range(B)]
            x_list = [np.zeros(0, np.float64) for _ in range(B)]
            pr_list = [np.zeros(0, np.float64) for _ in range(B)]
        else:
            pu = torch.from_numpy(np.repeat(np.arange(B), lens_c)).to(dev)
            pc = torch.from_numpy(np.concatenate(cand_pos)).to(dev)
            s1_parts = [
                _stage1_chunk(model, u, emb_r, words_r, mass_t, row_mass, formula_ll, f_of,
                              pc[a : a + ROW_CHUNK], pu[a : a + ROW_CHUNK], pairs=True).cpu().numpy().astype(np.float64)
                for a in range(0, len(pc), ROW_CHUNK)
            ]
            s1_flat = np.concatenate(s1_parts) if s1_parts else np.zeros(0, np.float64)
            splits = np.cumsum(lens_c)[:-1]
            s1_list = np.split(s1_flat, splits)
            if pr_scores_all is not None:
                pr_flat = pr_scores_all[pc].cpu().numpy().astype(np.float64)
                pr_list = np.split(pr_flat, splits)
            else:
                pr_list = [np.zeros(len(c), np.float64) for c in cand_pos]
            if engine.cross:
                non_empty = [i for i, c in enumerate(cand_pos) if len(c) > 0]
                x_list = [np.zeros(0, np.float64) for _ in range(B)]
                if non_empty:
                    ne_arr = np.asarray(non_empty, np.int64)
                    xs = engine.cross_scores(b_scans[ne_arr], b_mass[ne_arr], [enc_rows[cand_pos[i]] for i in non_empty])
                    for i, xval in zip(non_empty, xs, strict=True):
                        x_list[i] = xval
            else:
                x_list = [np.zeros(len(c), np.float64) for c in cand_pos]

        for i, q_i in enumerate(idx.tolist()):
            out_rows[q_i] = enc_rows[cand_pos[i]]
            out_s1[q_i] = s1_list[i]
            out_x[q_i] = x_list[i]
            out_pr[q_i] = pr_list[i]

    return out_rows, out_s1, out_x, out_pr


def _resolve_assets(static_root: Path, bundle: Path):
    roots = [static_root, bundle / "artifacts"]
    store_dir = _find_unique(
        roots,
        lambda p: p.is_file() and p.name == "group_mass.npy" and (p.parent / "meta.json").is_file(),
        "isomers store",
    ).parent
    cat_dir = _find_unique(
        roots,
        lambda p: p.is_file() and p.name == "prior.npy" and (p.parent / "manifest.json").is_file(),
        "catalogue dir",
    ).parent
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
) -> dict:
    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else ("cpu" if device_name == "auto" else device_name)
    )
    ckpt_path = bundle / "artifacts/bag_model.pt"
    model, rec, adduct_names, prior_model = load_bag_checkpoint(ckpt_path, device)
    prior_json = bundle / "artifacts/prior_f0.json"
    if prior_model is None and prior_json.is_file():
        prior_model = json.loads(prior_json.read_text())

    store_dir, cat_dir, fp_path, db_row_path, shard_root = _resolve_assets(static_root, bundle)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=fp_path)
    mols = ShardMolecules(cat, db_row_path, shard_root)
    heap = np.load(store_dir / "smiles_heap.npy", mmap_mode="r")
    off = np.load(store_dir / "smiles_off.npy", mmap_mode="r")
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []

    df = pl.read_parquet(test_path)
    spectra, neutral, mol_ids, scan_groups = _pack_test_spectra(df, adduct_names)
    N = len(mol_ids)
    scans = np.full((N, MAX_SCANS), -1, np.int32)
    mass = np.zeros(N, np.float64)
    valid_q = np.zeros(N, np.bool_)
    for i, grp in enumerate(scan_groups):
        use = grp[:MAX_SCANS]
        scans[i, : len(use)] = use
        ms = neutral[np.asarray(use, np.int64)]
        ms = ms[np.isfinite(ms)]
        if len(ms):
            mass[i] = float(np.median(ms))
            valid_q[i] = True

    use_prior = prior_model if mode in ("prior", "full") else None
    ap = (float(prior_model.get("alpha", 0.75)) if (use_prior is not None and alpha_prior is None)
          else (0.0 if mode == "spectral" else float(alpha_prior)))
    w_lib = float(prior_model.get("w_lib", 12.0)) if mode == "full" and use_prior is not None else 0.0
    lib_floor = float(prior_model.get("lib_floor", 0.50)) if use_prior is not None else 0.50
    lib_absent_thr = float(prior_model.get("lib_absent_thr", 0.75)) if use_prior is not None else 0.75

    lib_hits_map: dict[str, list[tuple[str, str, float]]] = {}
    if mode == "full":
        tp = train_lib
        if tp is None:
            try:
                tp = _find_unique(
                    [static_root, test_path.parent],
                    lambda p: p.is_file() and p.name == "train.parquet",
                    "train.parquet",
                )
            except FileNotFoundError:
                tp = None
        if tp is not None and tp.is_file():
            lib_hits_map = _libsearch_hits(df, neutral, tp)

    engine = ServeEngine(model, mols, spectra, device)
    v_idx = np.flatnonzero(valid_q)
    r_rows, r_s1, r_x, r_pr = score_queries(
        engine, cat, scans[v_idx], mass[v_idx], ppm=ppm, prior_model=use_prior, alpha_prior=ap,
    )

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
            hits = lib_hits_map.get(mid)
            if len(rows) == 0 and not hits:
                n_fallbacks += 1
                predictions.append((mid, ";".join(_dedup_top_k(()))))
                continue
            sc = r_s1[k] + r_x[k] + (ap * r_pr[k] if use_prior is not None else 0.0)
            smis = _smiles_of_rows(rows, cat, heap, off, ext_smi) if len(rows) else []
            if mode == "full" and hits:
                from casmi.core.chem import metric_key

                best: dict[str, tuple[str, float]] = {}
                for smi, val in zip(smis, sc.tolist(), strict=True):
                    mk = metric_key(smi) or smi
                    prev = best.get(mk)
                    if prev is None or val > prev[1]:
                        best[mk] = (smi, val)
                top_cat = max((v[1] for v in best.values()), default=0.0)
                seen_lib: dict[str, tuple[str, float]] = {}
                for _ik, lsmi, lscore in hits:
                    mk = metric_key(lsmi) or lsmi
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
        "n_queries": N,
        "n_fallbacks": n_fallbacks,
        "fallback_rate": n_fallbacks / max(N, 1),
        "libsearch_queries": len(lib_hits_map),
        "errors": errors[:20],
        "device": str(device),
    }
    _atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--static-root", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--mode", choices=("spectral", "prior", "full"), default="spectral")
    ap.add_argument("--alpha-prior", type=float, default=None)
    ap.add_argument("--train-lib", type=Path, default=None)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ppm", type=float, default=lists.WINDOW_PPM)
    a = ap.parse_args()
    serve(
        a.bundle, a.static_root, a.test, a.out, a.report,
        mode=a.mode, strict=a.strict, device_name=a.device, ppm=a.ppm,
        alpha_prior=a.alpha_prior, train_lib=a.train_lib,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
