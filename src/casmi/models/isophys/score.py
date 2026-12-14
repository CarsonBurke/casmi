from __future__ import annotations

import argparse
import contextlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core._rdkit_workers import metric_keys_worker_chunk
from casmi.core.device import amp_dtype as device_amp_dtype
from casmi.core.metric import expected_rr
from casmi.core.molstore import Heavy3CutMolStore, MolRecord, MolStore, mol_cache, process_smiles_3cut_deduped
from casmi.core.runtime import deadline_exceeded, mp_context_clean, shard_workers
from casmi.core.spectra import SpectrumStore
from casmi.models.e2s.gpumatch import expand
from casmi.models.e2s.isomers import IsomerStore
from casmi.models.forward.data import BatchOverflow
from casmi.models.isophys.analog import (
    AnalogIndex,
    hash_ik14_bytes,
    retrieve_analogs_for_smiles,
    select_dual_polarity_analogs,
    smiles_to_fp_u64,
)
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.isophys.data import (
    extract_and_augment_bag,
    extract_bag_from_raw_scans,
    fits_shape,
    load_s2_fold,
    make_static_shape,
    mol_record_from_store,
    pack_records_and_scans,
)
from casmi.models.isophys.model import IsoPhysModel
from casmi.pipeline.crossfit import ROOT, catalogue, roster


def load_isophys_checkpoint(path: Path | str, device: torch.device, *, use_ema: bool = True) -> IsoPhysModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = IsoPhysConfig(**ckpt["config"])
    cfg.bilat_atom_max = max(int(cfg.bilat_atom_max), 128)
    model = IsoPhysModel(cfg).to(device)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt and ckpt["ema"] is not None) else ckpt["model"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


class _LazyProcessPool:
    def __init__(self, max_workers: int):
        self.max_workers = max(1, int(max_workers))
        self._pool: ProcessPoolExecutor | None = None
        self._lock = threading.Lock()

    def get(self) -> ProcessPoolExecutor | None:
        if self.max_workers <= 1:
            return None
        with self._lock:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    self.max_workers,
                    mp_context=mp_context_clean(),
                )
            return self._pool

    def close(self) -> None:
        with self._lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=True)

    def __enter__(self) -> _LazyProcessPool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _unwrap_executor(executor: ProcessPoolExecutor | _LazyProcessPool | None) -> ProcessPoolExecutor | None:
    if isinstance(executor, _LazyProcessPool):
        return executor.get()
    return executor


def _drain_future(fut: Future | None) -> None:
    if fut is not None and not fut.cancel():
        with contextlib.suppress(Exception):
            fut.result()


def _mol_record_nbytes(rec: MolRecord) -> int:
    total = 512
    for v in vars(rec).values():
        if isinstance(v, np.ndarray):
            total += int(v.nbytes)
    return total


class SmilesRecordResolver:
    def __init__(
        self,
        *,
        heavy_3cut: bool = True,
        workers: int | None = None,
        use_cache: bool = True,
        max_mem: int = 8192,
        max_bytes: int = 256 << 20,
    ):
        self.use_cache = bool(use_cache)
        if self.use_cache:
            self.cache = mol_cache()
            self.store = (
                Heavy3CutMolStore(self.cache, persistent=True, max_cache_bytes=128 << 20)
                if heavy_3cut
                else MolStore(self.cache)
            )
        else:
            self.cache = None
            self.store = None
        self.workers = shard_workers(default=2) if workers is None else max(1, int(workers))
        self.max_mem = max(256, int(max_mem))
        self.max_bytes = max(16 << 20, int(max_bytes))
        self._mem: OrderedDict[str, tuple[MolRecord, int]] = OrderedDict()
        self._mem_bytes: int = 0
        self._mem_lock = threading.Lock()

    def clear(self) -> None:
        with self._mem_lock:
            self._mem.clear()
            self._mem_bytes = 0

    def _put(self, s: str, rec: MolRecord) -> None:
        sz = _mol_record_nbytes(rec)
        if sz > self.max_bytes:
            return
        with self._mem_lock:
            prev = self._mem.pop(s, None)
            if prev is not None:
                self._mem_bytes -= prev[1]
            self._mem[s] = (rec, sz)
            self._mem_bytes += sz
            while (len(self._mem) > self.max_mem or self._mem_bytes > self.max_bytes) and len(self._mem) > 1:
                _, (_, old_sz) = self._mem.popitem(last=False)
                self._mem_bytes -= old_sz

    def resolve(self, smiles: list[str], *, executor: ProcessPoolExecutor | _LazyProcessPool | None = None) -> list[MolRecord]:
        uniq = list(dict.fromkeys(smiles))
        local: dict[str, MolRecord] = {}
        missing = []
        with self._mem_lock:
            for s in uniq:
                hit = self._mem.get(s)
                if hit is not None:
                    self._mem.move_to_end(s)
                    local[s] = hit[0]
                else:
                    missing.append(s)
        if missing:
            uncached = []
            if self.use_cache and self.cache is not None and self.store is not None:
                found_df = self.cache.found(pl.Series("smiles", missing))
                s2r = dict(zip(found_df["smiles"].to_list(), found_df["row"].to_list(), strict=True))
                for s in missing:
                    r = s2r.get(s, -1)
                    if r >= 0:
                        rec = mol_record_from_store(self.store, int(r))
                        local[s] = rec
                        self._put(s, rec)
                    else:
                        uncached.append(s)
            else:
                uncached = list(missing)
            if uncached:
                if executor is not None and len(uncached) >= 16:
                    ex_use = _unwrap_executor(executor)
                    if ex_use is not None:
                        recs_u = list(ex_use.map(process_smiles_3cut_deduped, uncached, chunksize=4))
                        for s, rec in zip(uncached, recs_u, strict=True):
                            local[s] = rec
                            self._put(s, rec)
                    else:
                        for s in uncached:
                            rec = process_smiles_3cut_deduped(s)
                            local[s] = rec
                            self._put(s, rec)
                elif self.workers > 1 and len(uncached) >= 16:
                    with ProcessPoolExecutor(self.workers, mp_context=mp_context_clean()) as ex:
                        recs_u = list(ex.map(process_smiles_3cut_deduped, uncached, chunksize=4))
                    for s, rec in zip(uncached, recs_u, strict=True):
                        local[s] = rec
                        self._put(s, rec)
                else:
                    for s in uncached:
                        rec = process_smiles_3cut_deduped(s)
                        local[s] = rec
                        self._put(s, rec)
        return [local[s] for s in smiles]


def _empty_bag_result(k: int) -> dict[str, np.ndarray]:
    return {
        "ll_gen": np.zeros(k, dtype=np.float32),
        "ll_obs": np.zeros(k, dtype=np.float32),
        "ll_miss": np.zeros(k, dtype=np.float32),
        "r_bilat": np.zeros(k, dtype=np.float32),
        "r_slate": np.zeros(k, dtype=np.float32),
        "score": np.zeros(k, dtype=np.float32),
        "w_matched_frag": np.zeros(k, dtype=np.float32),
        "explained": np.zeros(k, dtype=np.float32),
        "valid": np.zeros(k, dtype=np.bool_),
    }


def _finalize_abstain(res: dict[str, np.ndarray]) -> None:
    v = res["valid"]
    if len(v) == 0 or bool(v.all()) or (not bool(v.any())):
        return
    inv = ~v
    for col in ("ll_gen", "ll_obs", "ll_miss", "score"):
        res[col][inv] = float(res[col][v].min())
    res["r_bilat"][inv] = 0.0
    res["r_slate"][inv] = 0.0
    res["w_matched_frag"][inv] = 0.0
    res["explained"][inv] = 0.0


_ANALOG_MK_CACHE: dict[str, str] = {}
_ANALOG_MK_CACHE_MAX = 262_144


def _resolve_analog_mks(
    uniq: list[str],
    *,
    executor: ProcessPoolExecutor | _LazyProcessPool | None = None,
) -> list[str]:
    missing = [s for s in uniq if s not in _ANALOG_MK_CACHE]
    if missing:
        eff_w = shard_workers(4)
        if len(missing) >= 64 and (executor is not None or eff_w > 1):
            ex_use = _unwrap_executor(executor) if executor is not None else None
            if ex_use is not None:
                chunk = max(8, min(32, (len(missing) + max(2, eff_w) * 8 - 1) // (max(2, eff_w) * 8)))
                chunks = [missing[i : i + chunk] for i in range(0, len(missing), chunk)]
                vals = [v for part in ex_use.map(metric_keys_worker_chunk, chunks) for v in part]
            elif eff_w > 1:
                chunk = max(8, min(32, (len(missing) + eff_w * 8 - 1) // (eff_w * 8)))
                chunks = [missing[i : i + chunk] for i in range(0, len(missing), chunk)]
                with ProcessPoolExecutor(
                    max_workers=min(eff_w, len(chunks)), mp_context=mp_context_clean()
                ) as ex:
                    vals = [v for part in ex.map(metric_keys_worker_chunk, chunks) for v in part]
            else:
                vals = metric_keys_worker_chunk(missing)
        else:
            vals = metric_keys_worker_chunk(missing)
        if len(_ANALOG_MK_CACHE) + len(missing) > _ANALOG_MK_CACHE_MAX:
            _ANALOG_MK_CACHE.clear()
        for s, v in zip(missing, vals, strict=True):
            _ANALOG_MK_CACHE[s] = v
    return [_ANALOG_MK_CACHE[s] for s in uniq]


def _prepare_eval_analog_lookup(
    analog_index: AnalogIndex | None,
    cand_smiles_list: list[list[str]] | None,
    device: torch.device,
    *,
    k_retrieve: int = 16,
    cand_keys_map: dict[str, str] | None = None,
    cand_skels_map: dict[str, int] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    analog_lookup_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] | None = None,
    workers: int | None = None,
    executor: ProcessPoolExecutor | _LazyProcessPool | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] | None, dict[str, torch.Tensor] | None]:
    if analog_index is None or cand_smiles_list is None:
        return None, None
    uniq = list(dict.fromkeys(s for sl in cand_smiles_list for s in sl if s))
    if not uniq:
        gpu_tbls = analog_gpu_tables if analog_gpu_tables is not None else analog_index.to_gpu_tables(device)
        return {}, gpu_tbls
    to_compute = [s for s in uniq if analog_lookup_cache is None or s not in analog_lookup_cache]
    if to_compute:
        ex_fp = _unwrap_executor(executor) if (executor is not None and len(to_compute) >= 512) else None
        fps, bits = smiles_to_fp_u64(to_compute, workers=workers, executor=ex_fp)
        p_idx, p_sim = retrieve_analogs_for_smiles(
            analog_index, to_compute, 1, k=k_retrieve, device=device, cand_fps=(fps, bits)
        )
        n_idx, n_sim = retrieve_analogs_for_smiles(
            analog_index, to_compute, -1, k=k_retrieve, device=device, cand_fps=(fps, bits)
        )
        idx_skels = getattr(analog_index, "skel", None)
        can_skel_filter = bool(cand_skels_map and idx_skels is not None and len(idx_skels) > 0)
        if cand_keys_map or can_skel_filter:
            kmap = cand_keys_map or {}
            smap = cand_skels_map or {}
            missing: list[str] = []
            skip_exact: set[str] = set()
            for i, s in enumerate(to_compute):
                if kmap.get(s):
                    continue
                if can_skel_filter:
                    sk_i = smap.get(s, 0)
                    if sk_i:
                        sk_u = np.uint64(int(sk_i) & ((1 << 64) - 1))
                        pi_row = p_idx[i]
                        ni_row = n_idx[i]
                        hit_sk = False
                        vp = pi_row[pi_row >= 0]
                        if len(vp) > 0 and bool(((idx_skels[vp] == sk_u) | (idx_skels[vp] == 0)).any()):
                            hit_sk = True
                        if not hit_sk:
                            vn = ni_row[ni_row >= 0]
                            if len(vn) > 0 and bool(((idx_skels[vn] == sk_u) | (idx_skels[vn] == 0)).any()):
                                hit_sk = True
                        if not hit_sk:
                            skip_exact.add(s)
                            continue
                missing.append(s)
            if missing:
                miss_vals = (
                    _resolve_analog_mks(missing, executor=executor)
                    if (executor is not None and len(missing) >= 64)
                    else _resolve_analog_mks(missing)
                )
                miss_map = dict(zip(missing, miss_vals, strict=True))
            else:
                miss_map = {}
            mks = ["" if s in skip_exact else (kmap.get(s) or miss_map[s]) for s in to_compute]
        else:
            mks = (
                _resolve_analog_mks(to_compute, executor=executor)
                if (executor is not None and len(to_compute) >= 64)
                else _resolve_analog_mks(to_compute)
            )
        fresh = {
            s: (
                p_idx[i],
                p_sim[i],
                n_idx[i],
                n_sim[i],
                int(hash_ik14_bytes(mks[i].encode("ascii", errors="ignore"))) if mks[i] else 0,
            )
            for i, s in enumerate(to_compute)
        }
        if analog_lookup_cache is not None:
            if len(analog_lookup_cache) + len(fresh) > 500_000:
                analog_lookup_cache.clear()
            analog_lookup_cache.update(fresh)
            lookup = {s: analog_lookup_cache[s] for s in uniq}
        else:
            lookup = fresh
    else:
        assert analog_lookup_cache is not None
        lookup = {s: analog_lookup_cache[s] for s in uniq}
    if device.type == "cuda" and analog_gpu_tables is None:
        torch.cuda.empty_cache()
    gpu_tbls = analog_gpu_tables if analog_gpu_tables is not None else analog_index.to_gpu_tables(device)
    return lookup, gpu_tbls


@contextlib.contextmanager
def _staged_iso_model(model: object | None, device: torch.device, stage_gpu: bool):
    if model is None or not stage_gpu or device.type != "cuda":
        yield
        return
    to_fn = getattr(model, "to", None)
    if callable(to_fn):
        to_fn(device)
    try:
        yield
    finally:
        if callable(to_fn):
            to_fn(torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _build_analog_arrays(
    pair_targets: list[tuple[int, int]],
    recs_in: list[MolRecord],
    bag_sds_list: list[dict | None],
    cand_smiles_list: list[list[str]],
    analog_index: AnalogIndex,
    analog_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    m_tmpl: int,
    *,
    excl_ik14_hashes: set[int] | None = None,
    per_bag_excl_ik14_hashes: list[set[int] | None] | None = None,
) -> dict[str, np.ndarray]:
    np_ = len(pair_targets)
    c_mass = np.zeros(np_, dtype=np.float64)
    t_ref = np.full((np_, m_tmpl), -1, dtype=np.int32)
    t_tan = np.zeros((np_, m_tmpl), dtype=np.float32)
    t_ulo = np.zeros((np_, m_tmpl), dtype=np.int64)
    t_uhi = np.zeros((np_, m_tmpl), dtype=np.int64)
    t_nun = np.zeros((np_, m_tmpl), dtype=np.int16)
    for j, (b_id, k_id) in enumerate(pair_targets):
        rec = recs_in[j]
        c_mass[j] = float(rec.formula_mass[-1]) if len(rec.formula_mass) > 0 else 0.0
        sd = bag_sds_list[b_id]
        smi = cand_smiles_list[b_id][k_id] if k_id < len(cand_smiles_list[b_id]) else ""
        nbr = analog_lookup.get(smi)
        if sd is not None and nbr is not None:
            has_pos = bool((sd["charge"] > 0).any())
            has_neg = bool((sd["charge"] < 0).any())
            p_i, p_s, n_i, n_s = nbr[0], nbr[1], nbr[2], nbr[3]
            cand_ikh = int(nbr[4]) if len(nbr) >= 5 else 0
            excl_iks: set[int] | None = {cand_ikh} if cand_ikh != 0 else None
            if excl_ik14_hashes:
                excl_iks = (excl_iks | excl_ik14_hashes) if excl_iks is not None else excl_ik14_hashes
            bag_excl = (
                per_bag_excl_ik14_hashes[b_id]
                if (per_bag_excl_ik14_hashes is not None and b_id < len(per_bag_excl_ik14_hashes))
                else None
            )
            if bag_excl:
                excl_iks = (excl_iks | bag_excl) if excl_iks is not None else bag_excl
            r_ref, r_tan, r_ulo, r_uhi, r_nun = select_dual_polarity_analogs(
                analog_index,
                p_i,
                p_s,
                n_i,
                n_s,
                rec,
                has_pos,
                has_neg,
                m_tmpl=m_tmpl,
                excl_ik14_hashes=excl_iks,
                max_tan=0.995,
            )
            t_ref[j] = r_ref
            t_tan[j] = r_tan
            t_ulo[j] = r_ulo
            t_uhi[j] = r_uhi
            t_nun[j] = r_nun
    return {
        "cand_mass": c_mass,
        "tmpl_ref_idx": t_ref,
        "tmpl_tan": t_tan,
        "tmpl_unmap_lo": t_ulo,
        "tmpl_unmap_hi": t_uhi,
        "tmpl_n_unmap": t_nun,
    }


def _pack_prepared_bags(
    bag_sds_list: list[dict | None],
    cand_records_list: list[list[MolRecord]],
    *,
    pair_budget: int = 800_000,
    edges_per_peak: float = 28.0,
    max_peaks: int = 128,
    use_static: bool = False,
) -> list[tuple[dict[str, torch.Tensor], object, list[tuple[int, int]], int, list[MolRecord]]]:
    n_bags = len(bag_sds_list)
    if n_bags == 0:
        return []
    static_shape = make_static_shape(
        phase=1, pair_budget=pair_budget, edges_per_peak=edges_per_peak, max_peaks_per_scan=max_peaks
    )
    if not use_static:
        from dataclasses import replace as _dc_replace

        n_m_cap = max(static_shape.mols, 128)
        n_r_cap = max(static_shape.rows, 24)
        n_f_cap = max(static_shape.frags, 163_840)
        static_shape = _dc_replace(
            static_shape,
            mols=n_m_cap,
            rows=n_r_cap,
            atoms=n_r_cap * static_shape.row_len,
            bonds=max(static_shape.bonds, n_m_cap * 48),
            codes=max(static_shape.codes, n_m_cap * 2048),
            formulas=max(static_shape.formulas, 65_536),
            frags=n_f_cap,
            chunks=max(static_shape.chunks, n_f_cap // static_shape.chunk_len + n_r_cap),
            spectra=max(static_shape.spectra, 384),
            peaks=max(static_shape.peaks, 24_000),
            edges=max(static_shape.edges, int(24_000 * edges_per_peak)),
        )
    packed_batches: list[tuple[dict[str, torch.Tensor], object, list[tuple[int, int]], int, list[MolRecord]]] = []

    def _emit_packed(
        recs_in: list[MolRecord],
        sds_in: list[dict],
        im_in: list[int],
        is_in: list[int],
        ib_in: list[int],
        ip_in: list[int],
        iw_in: list[float],
        pt_in: list[tuple[int, int]],
        n_b_act: int,
        static_flag: bool,
    ) -> None:
        if not pt_in:
            return
        sh_arg = static_shape if static_flag else None
        try:
            tensors, shape = pack_records_and_scans(
                recs_in,
                sds_in,
                np.asarray(im_in, np.int64),
                np.asarray(is_in, np.int64),
                np.asarray(ib_in, np.int64),
                np.asarray(ip_in, np.int64),
                np.asarray(iw_in, np.float32),
                edges_per_peak=edges_per_peak,
                shape=sh_arg,
            )
        except (ValueError, BatchOverflow):
            tensors, shape = pack_records_and_scans(
                recs_in,
                sds_in,
                np.asarray(im_in, np.int64),
                np.asarray(is_in, np.int64),
                np.asarray(ib_in, np.int64),
                np.asarray(ip_in, np.int64),
                np.asarray(iw_in, np.float32),
                edges_per_peak=edges_per_peak,
                shape=None,
            )
        packed_batches.append((tensors, shape, list(pt_in), n_b_act, list(recs_in)))

    recs: list[MolRecord] = []
    sds: list[dict] = []
    im: list[int] = []
    is_: list[int] = []
    ib: list[int] = []
    ip: list[int] = []
    iw: list[float] = []
    pair_targets: list[tuple[int, int]] = []
    tot_m = tot_a = tot_b = tot_u = tot_f = tot_c = tot_us = tot_up = tot_i = tot_r = tot_p = tot_pk = 0
    local_bag = 0

    def _flush() -> None:
        nonlocal recs, sds, im, is_, ib, ip, iw, pair_targets
        nonlocal tot_m, tot_a, tot_b, tot_u, tot_f, tot_c, tot_us, tot_up, tot_i, tot_r, tot_p, tot_pk, local_bag
        if pair_targets:
            _emit_packed(recs, sds, im, is_, ib, ip, iw, pair_targets, max(local_bag, 1), use_static)
        recs, sds, im, is_, ib, ip, iw, pair_targets = [], [], [], [], [], [], [], []
        tot_m = tot_a = tot_b = tot_u = tot_f = tot_c = tot_us = tot_up = tot_i = tot_r = tot_p = tot_pk = 0
        local_bag = 0

    for b in range(n_bags):
        sd = bag_sds_list[b]
        c_recs = cand_records_list[b]
        if sd is None or len(c_recs) == 0 or len(sd["mzs"]) == 0:
            continue
        ns = len(sd["mzs"])
        npk = sum(len(m) for m in sd["mzs"])
        valid_idx = [k for k, r in enumerate(c_recs) if len(r.atom_feat) > 0 and len(r.frag_lo) > 0]
        if not valid_idx:
            continue

        if pair_targets:
            b_m = len(valid_idx)
            b_a = sum(len(c_recs[k].atom_feat) for k in valid_idx)
            b_b = sum(len(c_recs[k].bonds) for k in valid_idx)
            b_u = sum(len(c_recs[k].formulas) for k in valid_idx)
            b_f = sum(len(c_recs[k].frag_lo) for k in valid_idx)
            b_c = sum(len(c_recs[k].atom_feat) ** 2 for k in valid_idx)
            b_i = b_m * ns
            b_r = b_u * ns
            b_p = b_f * ns
            b_pk = b_m * npk
            fits_cur = fits_shape(
                static_shape,
                tot_m + b_m,
                tot_a + b_a,
                tot_b + b_b,
                tot_u + b_u,
                tot_f + b_f,
                tot_c + b_c,
                tot_us + ns,
                tot_up + npk,
                tot_i + b_i,
                tot_r + b_r,
                tot_p + b_p,
                tot_pk + b_pk,
            )
            if not fits_cur:
                _flush()

        pos = 0
        while pos < len(valid_idx):
            sd_added = False
            b_slot = local_bag
            s_base = tot_us
            while pos < len(valid_idx):
                k = valid_idx[pos]
                rec = c_recs[k]
                na, nb_, nf, nu = len(rec.atom_feat), len(rec.bonds), len(rec.frag_lo), len(rec.formulas)
                d_us = 0 if sd_added else ns
                d_up = 0 if sd_added else npk
                if not fits_shape(
                    static_shape,
                    tot_m + 1,
                    tot_a + na,
                    tot_b + nb_,
                    tot_u + nu,
                    tot_f + nf,
                    tot_c + na * na,
                    tot_us + d_us,
                    tot_up + d_up,
                    tot_i + ns,
                    tot_r + nu * ns,
                    tot_p + nf * ns,
                    tot_pk + npk,
                ):
                    if pair_targets:
                        _flush()
                        sd_added = False
                        b_slot = local_bag
                        s_base = tot_us
                        continue
                    _emit_packed(
                        [rec],
                        [sd],
                        [0] * ns,
                        list(range(ns)),
                        [0] * ns,
                        [0] * ns,
                        [float(x) for x in sd["eff_w"]],
                        [(b, k)],
                        1,
                        static_flag=False,
                    )
                    pos += 1
                    continue
                if not sd_added:
                    sds.append(sd)
                    s_base = tot_us
                    tot_us += ns
                    tot_up += npk
                    b_slot = local_bag
                    local_bag += 1
                    sd_added = True
                m_idx = tot_m
                p_idx = len(pair_targets)
                recs.append(rec)
                pair_targets.append((b, k))
                for j in range(ns):
                    im.append(m_idx)
                    is_.append(s_base + j)
                    ib.append(b_slot)
                    ip.append(p_idx)
                    iw.append(float(sd["eff_w"][j]))
                tot_m += 1
                tot_a += na
                tot_b += nb_
                tot_u += nu
                tot_f += nf
                tot_c += na * na
                tot_i += ns
                tot_r += nu * ns
                tot_p += nf * ns
                tot_pk += npk
                pos += 1
    _flush()
    return packed_batches


def _prioritize_denoise_abc_iso(cfg_obj: object) -> bool:
    if cfg_obj is None or bool(getattr(cfg_obj, "pre_denoise_abc_iso", False)):
        return False
    return str(getattr(cfg_obj, "denoise_mode", "") or "").strip().lower() == "abc_iso"


def _dedup_bag_rich_peaks(
    mz_ref: np.ndarray,
    pmz_ref: np.ndarray,
    nl_ref: np.ndarray,
    ce_ref: np.ndarray,
    pw_ref: np.ndarray,
    prec_ref: np.ndarray,
    valid_ref: np.ndarray,
    obs_cand: np.ndarray,
    max_peaks: int = 64,
    tol_da: float = 0.01,
    *,
    charge_ref: np.ndarray | None = None,
    add_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    K = obs_cand.shape[0]
    C = obs_cand.shape[2]
    v_idx = np.flatnonzero(valid_ref)
    if len(v_idx) == 0 or K == 0:
        return np.zeros((0, 7), dtype=np.float16), np.zeros((K, 0, C), dtype=np.float16)
    mz_v = mz_ref[v_idx].astype(np.float64)
    prec_v = (prec_ref[v_idx] > 0.5).astype(np.int8)
    pol_v = (
        np.sign(charge_ref[v_idx]).astype(np.int8)
        if charge_ref is not None
        else np.zeros(len(v_idx), dtype=np.int8)
    )
    add_v = (
        add_ref[v_idx].astype(np.int32)
        if add_ref is not None
        else np.zeros(len(v_idx), dtype=np.int32)
    )
    ord_l = np.lexsort((mz_v, prec_v, add_v, pol_v))
    v_ord = v_idx[ord_l]
    mz_o = mz_v[ord_l]
    pr_o = prec_v[ord_l]
    pol_o = pol_v[ord_l]
    add_o = add_v[ord_l]
    pw_o = np.maximum(pw_ref[v_ord].astype(np.float64), 1e-8)

    clusters: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(v_ord)):
        if (
            pol_o[i] != pol_o[start]
            or add_o[i] != add_o[start]
            or pr_o[i] != pr_o[start]
            or (mz_o[i] - mz_o[i - 1]) > tol_da
        ):
            clusters.append((start, i))
            start = i
    clusters.append((start, len(v_ord)))

    c_pw = np.array([pw_o[a:b].sum() for a, b in clusters], dtype=np.float64)
    n_keep = min(len(clusters), max(1, int(max_peaks)))
    top_c = np.argsort(-c_pw, kind="stable")[:n_keep]
    L = len(v_ord)
    W = np.zeros((n_keep, L), dtype=np.float32)
    peak_bag = np.zeros((n_keep, 7), dtype=np.float32)
    pmz_o = np.maximum(pmz_ref[v_ord].astype(np.float64), 50.0)
    nl_o = nl_ref[v_ord].astype(np.float64)
    ce_o = ce_ref[v_ord].astype(np.float64)
    for out_p, ci in enumerate(top_c.tolist()):
        a, b = clusters[ci]
        w_seg = pw_o[a:b]
        w_tot = float(w_seg.sum())
        w_norm = w_seg / max(w_tot, 1e-12)
        W[out_p, a:b] = w_norm.astype(np.float32)
        rep_pmz = float(np.dot(pmz_o[a:b], w_norm))
        rep_mz = float(np.dot(mz_o[a:b], w_norm))
        rep_nl = float(np.dot(nl_o[a:b], w_norm))
        rep_ce = float(np.dot(ce_o[a:b], w_norm))
        peak_bag[out_p, 0] = np.log1p(w_tot * 100.0) / 5.0
        peak_bag[out_p, 1] = min(w_tot, 10.0)
        peak_bag[out_p, 2] = np.clip(rep_mz / rep_pmz, 0.0, 1.2)
        peak_bag[out_p, 3] = np.clip(rep_nl / rep_pmz, -0.1, 1.0)
        peak_bag[out_p, 4] = float(pr_o[a])
        peak_bag[out_p, 5] = min(b - a, 8) / 8.0
        peak_bag[out_p, 6] = np.clip(rep_ce / 100.0, 0.0, 2.0)

    obs_sel = obs_cand[:, v_ord, :].astype(np.float32, copy=False)
    peak_cand = np.matmul(W[None, :, :], obs_sel)
    return peak_bag.astype(np.float16), np.clip(peak_cand, -10.0, 10.0).astype(np.float16)


def _merge_rich_dicts(rich_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if len(rich_list) == 1:
        return rich_list[0]
    r0 = rich_list[0]
    out: dict[str, np.ndarray] = {}
    pb0 = r0.get("peak_bag")
    same_pb = pb0 is not None and all(
        "peak_bag" in r and r["peak_bag"].shape == pb0.shape and np.allclose(r["peak_bag"][:, 2].astype(np.float32), pb0[:, 2].astype(np.float32), atol=2e-3)
        for r in rich_list[1:]
    )
    for k, v0 in r0.items():
        if k in ("peak_bag", "miss", "miss_valid", "tmpl", "tmpl_valid"):
            out[k] = v0
        elif k == "peak_cand":
            if same_pb and all(k in r and r[k].shape == v0.shape for r in rich_list):
                acc = np.mean([r[k].astype(np.float32) for r in rich_list], axis=0)
                out[k] = acc.astype(v0.dtype)
            else:
                out[k] = v0
        elif k == "scan":
            if all(k in r and r[k].shape == v0.shape for r in rich_list):
                v_sum = np.zeros(v0.shape[:-1], dtype=np.float32)
                s_acc = np.zeros(v0.shape, dtype=np.float32)
                for r in rich_list:
                    ar = r[k].astype(np.float32)
                    vm = (ar[..., 7] > 0.5).astype(np.float32)
                    s_acc += ar * vm[..., None]
                    v_sum += vm
                avg_s = s_acc / np.maximum(v_sum[..., None], 1.0)
                avg_s[..., 7] = (v_sum > 0.0).astype(np.float32)
                out[k] = avg_s.astype(v0.dtype)
            else:
                out[k] = v0
        elif all(k in r and r[k].shape == v0.shape for r in rich_list):
            acc = np.mean([r[k].astype(np.float32) for r in rich_list], axis=0)
            out[k] = acc.astype(v0.dtype)
        else:
            out[k] = v0
    return out


@torch.no_grad()
def _score_packed_batches(
    model: IsoPhysModel,
    packed_batches: list[tuple[dict[str, torch.Tensor], object, list[tuple[int, int]], int, list[MolRecord]]],
    bag_sds_list: list[dict | None],
    cand_records_list: list[list[MolRecord]],
    device: torch.device,
    *,
    hits: int = 32,
    use_bilateral: bool = True,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    cand_smiles_list: list[list[str]] | None = None,
    analog_index: AnalogIndex | None = None,
    analog_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    analog_arrays_cache: dict[tuple[int, int], dict[str, np.ndarray]] | None = None,
    excl_ik14_hashes: set[int] | None = None,
    per_bag_excl_ik14_hashes: list[set[int] | None] | None = None,
    finalize_abstain: bool = True,
    cand_keys_map: dict[str, str] | None = None,
    return_rich: bool = False,
    rich_max_peaks: int = 64,
) -> list[dict[str, np.ndarray]]:
    n_bags = len(bag_sds_list)
    results: list[dict[str, np.ndarray]] = [_empty_bag_result(len(cand_records_list[b])) for b in range(n_bags)]
    if n_bags == 0:
        return results

    use_slate = bool(use_bilateral and model.slate_diff is not None and (model.bilateral is not None or model.cfg.bilat_head_disabled))
    use_analog = bool(
        use_bilateral
        and model.cfg.bilat_analog
        and (analog_index is not None or (analog_arrays_cache is not None and analog_gpu_tables is not None))
    )
    if use_analog and (analog_lookup is None or analog_gpu_tables is None) and analog_index is not None:
        has_excl = bool(excl_ik14_hashes) or bool(per_bag_excl_ik14_hashes and any(per_bag_excl_ik14_hashes))
        analog_lookup, analog_gpu_tables = _prepare_eval_analog_lookup(
            analog_index,
            cand_smiles_list,
            device,
            k_retrieve=32 if has_excl else 16,
            cand_keys_map=cand_keys_map,
            analog_gpu_tables=analog_gpu_tables,
        )
    m_tmpl = int(model.cfg.bilat_m_tmpl)
    p_obs = int(model.cfg.bilat_p_obs)
    m_miss = int(model.cfg.bilat_m_miss)
    rich_cache: list[dict[str, np.ndarray | None] | None] = [None] * n_bags
    if return_rich:
        for b in range(n_bags):
            K = len(cand_records_list[b])
            sd_b = bag_sds_list[b]
            n_sc = min(len(sd_b["mzs"]), 8) if (sd_b is not None and "mzs" in sd_b) else 1
            rich_cache[b] = {
                "scan": np.zeros((K, max(n_sc, 1), 8), dtype=np.float32),
                "summary": np.zeros((K, 8), dtype=np.float32),
                "bag_regime": np.zeros((K, 4), dtype=np.float32),
                "miss": np.zeros((K, m_miss, 4), dtype=np.float16),
                "miss_valid": np.zeros((K, m_miss), dtype=np.bool_),
                "tmpl": np.zeros((K, m_tmpl, 12), dtype=np.float16),
                "tmpl_valid": np.zeros((K, m_tmpl), dtype=np.bool_),
                "r_bilat_raw": np.zeros((K,), dtype=np.float32),
                "obs_raw": np.zeros((K, p_obs, 18), dtype=np.float16),
                "ref_set": None,
            }

    slate_cache: list[dict[str, np.ndarray] | None] = [None] * n_bags
    bag_best_t_global: dict[int, int] = {}
    is_slate_v5 = bool(use_slate and model.cfg.slate_diff_v5)
    is_slate_v4 = bool(use_slate and (model.cfg.slate_diff_v4 or model.cfg.slate_diff_v5))
    is_slate_v2 = bool(use_slate and (model.cfg.slate_diff_v2 or model.cfg.slate_diff_v3 or model.cfg.slate_diff_v4 or model.cfg.slate_diff_v5))
    if use_slate:
        for b in range(n_bags):
            K = len(cand_records_list[b])
            sc_init = {
                "u_cp": np.full((K, p_obs), -15.0, dtype=np.float32),
                "has_cp": np.zeros((K, p_obs), dtype=np.bool_),
                "an_cp": np.zeros((K, p_obs), dtype=np.float32),
                "peak_w": np.zeros((K, p_obs), dtype=np.float32),
                "peak_valid": np.zeros((K, p_obs), dtype=np.bool_),
                "is_prec": np.zeros((K, p_obs), dtype=np.float32),
            }
            if is_slate_v2:
                sc_init["cal_cp"] = np.full((K, p_obs), -5.0, dtype=np.float32)
                sc_init["bag_regime"] = np.zeros((K, 4), dtype=np.float32)
            if is_slate_v4:
                sc_init["ek_cp"] = np.zeros((K, p_obs, 4), dtype=np.float32)
                sc_init["cut_cp"] = np.ones((K, p_obs), dtype=np.float32)
                sc_init["ppm_cp"] = np.full((K, p_obs), 10.0, dtype=np.float32)
                sc_init["mz_cp"] = np.zeros((K, p_obs), dtype=np.float32)
                sc_init["scan_cp"] = np.zeros((K, p_obs), dtype=np.int64)
            if is_slate_v5:
                sc_init["miss_summary"] = np.zeros((K, 2), dtype=np.float32)
                sc_init["scan_ll_cp"] = np.zeros((K, 8), dtype=np.float32)
                sc_init["scan_w_cp"] = np.zeros((K, 8), dtype=np.float32)
            slate_cache[b] = sc_init

    amp_dtype = device_amp_dtype(device)
    eff_ppm_grid = (0.0,) if model.cfg.latent_ppm_grid else tta_ppm_grid
    tta_pairs = [(float(dp), float(dc)) for dp in eff_ppm_grid for dc in tta_ce_grid]

    for batch_idx, (tensors, shape, pair_targets, n_b_act, recs_in) in enumerate(packed_batches):
        n_p_act = len(pair_targets)
        if n_p_act == 0:
            continue
        v = {k_: t_.to(device, non_blocking=True) for k_, t_ in tensors.items()}
        an_in: dict[str, torch.Tensor] | None = None
        if use_analog and cand_smiles_list is not None:
            cache_k = (batch_idx, m_tmpl)
            an_np_dict = analog_arrays_cache.get(cache_k) if analog_arrays_cache is not None else None
            if an_np_dict is None and analog_index is not None and analog_lookup is not None:
                an_np_dict = _build_analog_arrays(
                    pair_targets,
                    recs_in,
                    bag_sds_list,
                    cand_smiles_list,
                    analog_index,
                    analog_lookup,
                    m_tmpl,
                    excl_ik14_hashes=excl_ik14_hashes,
                    per_bag_excl_ik14_hashes=per_bag_excl_ik14_hashes,
                )
                if analog_arrays_cache is not None:
                    analog_arrays_cache[cache_k] = an_np_dict
            an_in = {k_: torch.from_numpy(arr_).to(device=device, non_blocking=True) for k_, arr_ in an_np_dict.items()}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            batch, matching = expand(v, shape)
            enc = model.encode_molecules_full(batch)
            projected = enc["projected"]
            fg_slot_bias = enc["fg_slot_bias"]
            atom_h = enc["atom_h"]
            outs = []
            for dp, dc in tta_pairs:
                outs.append(
                    model.score_projected_bags(
                        projected,
                        fg_slot_bias,
                        batch,
                        matching,
                        v["i_bag"].long(),
                        v["i_pair"].long(),
                        v["i_weight"].float(),
                        n_b_act,
                        n_p_act,
                        edges=shape.edges,
                        hits=hits,
                        presorted=True,
                        use_bilateral=use_bilateral,
                        atom_h=atom_h,
                        delta_ppm=dp,
                        ce_shift=dc,
                        return_slate_inputs=use_slate,
                        return_rich=return_rich,
                        analog_inputs=an_in,
                        analog_gpu_tables=analog_gpu_tables if use_analog else None,
                    )
                )
        if len(outs) == 1:
            out = outs[0]
            lg = out["ll_gen_bag"].float().cpu().numpy()
            lo = out["ll_obs_bag"].float().cpu().numpy()
            lm = out["ll_miss_bag"].float().cpu().numpy()
            rb = out["r_bilat"].float().cpu().numpy()
            wf = out["w_matched_frag"].float().cpu().numpy()
            ex_b = out["expl_bag"].float().cpu().numpy()
            sc = out["score"].float().cpu().numpy()
            slate_out_per_pair: list[dict[str, torch.Tensor]] = [out]
            slate_idx_per_pair = [0] * n_p_act
        else:
            lg_s = torch.stack([o["ll_gen_bag"].float() for o in outs], dim=0)
            lo_s = torch.stack([o["ll_obs_bag"].float() for o in outs], dim=0)
            lm_s = torch.stack([o["ll_miss_bag"].float() for o in outs], dim=0)
            rb_s = torch.stack([o["r_bilat"].float() for o in outs], dim=0)
            wf_s = torch.stack([o["w_matched_frag"].float() for o in outs], dim=0)
            ex_s = torch.stack([o["expl_bag"].float() for o in outs], dim=0)
            w_tta = torch.softmax(lg_s, dim=0)
            lg = (torch.logsumexp(lg_s, dim=0) - float(np.log(len(outs)))).cpu().numpy()
            lo = (w_tta * lo_s).sum(dim=0).cpu().numpy()
            lm = (w_tta * lm_s).sum(dim=0).cpu().numpy()
            rb = (w_tta * rb_s).sum(dim=0).cpu().numpy()
            wf = (w_tta * wf_s).sum(dim=0).cpu().numpy()
            ex_b = (w_tta * ex_s).sum(dim=0).cpu().numpy()
            sc = lg + rb
            lg_s_np = lg_s.cpu().numpy()
            bag_to_js: dict[int, list[int]] = {}
            for j, (b_id, _) in enumerate(pair_targets):
                bag_to_js.setdefault(b_id, []).append(j)
            bag_best_t: dict[int, int] = {}
            for b_id, js in bag_to_js.items():
                if b_id in bag_best_t_global:
                    bag_best_t[b_id] = bag_best_t_global[b_id]
                else:
                    sub_lg = lg_s_np[:, js]
                    m_t = np.max(sub_lg, axis=1, keepdims=True)
                    lse_t = m_t[:, 0] + np.log(np.sum(np.exp(sub_lg - m_t), axis=1))
                    best_t_i = int(np.argmax(lse_t))
                    bag_best_t[b_id] = best_t_i
                    bag_best_t_global[b_id] = best_t_i
            slate_out_per_pair = outs
            slate_idx_per_pair = [bag_best_t[b_id] for b_id, _ in pair_targets]

        slate_arrays: dict[int, tuple] = {}
        if use_slate:
            used_ts = sorted(set(slate_idx_per_pair))
            for t_i in used_ts:
                bo = slate_out_per_pair[t_i]
                if "obs_u_cp" not in bo:
                    continue
                pw_key = "obs_pw_eff" if is_slate_v2 and "obs_pw_eff" in bo else "obs_q_w"
                slate_arrays[t_i] = (
                    bo["obs_u_cp"].float().cpu().numpy(),
                    bo["obs_q_has"].bool().cpu().numpy(),
                    bo["obs_an_cp"].float().cpu().numpy(),
                    bo[pw_key].float().cpu().numpy(),
                    bo["obs_q_valid"].bool().cpu().numpy(),
                    bo["obs_q_is_prec"].float().cpu().numpy(),
                    bo["obs_cal_cp"].float().cpu().numpy() if (is_slate_v2 and "obs_cal_cp" in bo) else None,
                    bo["bag_regime"].float().cpu().numpy() if (is_slate_v2 and "bag_regime" in bo) else None,
                    bo["obs_ek_cp"].float().cpu().numpy() if (is_slate_v4 and "obs_ek_cp" in bo) else None,
                    bo["obs_cut_cp"].float().cpu().numpy() if (is_slate_v4 and "obs_cut_cp" in bo) else None,
                    bo["obs_ppm_cp"].float().cpu().numpy() if (is_slate_v4 and "obs_ppm_cp" in bo) else None,
                    bo["obs_mz"].float().cpu().numpy() if (is_slate_v4 and "obs_mz" in bo) else None,
                    bo["obs_scan"].long().cpu().numpy() if (is_slate_v4 and "obs_scan" in bo) else None,
                    bo["miss_summary"].float().cpu().numpy() if (is_slate_v5 and "miss_summary" in bo) else None,
                    bo["scan_ll_cp"].float().cpu().numpy() if (is_slate_v5 and "scan_ll_cp" in bo) else None,
                    bo["scan_w_cp"].float().cpu().numpy() if (is_slate_v5 and "scan_w_cp" in bo) else None,
                )

        rich_arrays: dict[int, tuple] = {}
        if return_rich:
            s_pair_np = v["i_pair"].cpu().numpy()
            s_w_np = v["i_weight"].float().cpu().numpy()
            s_val_np = batch["spec_valid"].bool().cpu().numpy()
            pair_scan_slots: list[list[int]] = [[] for _ in range(n_p_act)]
            for s_i in np.flatnonzero(s_val_np).tolist():
                pj = int(s_pair_np[s_i])
                if 0 <= pj < n_p_act and len(pair_scan_slots[pj]) < 8:
                    pair_scan_slots[pj].append(s_i)
            bag_rep_pairs: dict[int, int] = {}
            for j, (b_id, _) in enumerate(pair_targets):
                if b_id not in bag_rep_pairs and rich_cache[b_id] is not None and rich_cache[b_id]["ref_set"] is None:
                    bag_rep_pairs[b_id] = j
            rep_js = list(bag_rep_pairs.values())
            rep_b_ids = list(bag_rep_pairs.keys())
            rep_idx_t = torch.tensor(rep_js, device=device, dtype=torch.long) if rep_js else None
            for t_i in sorted(set(slate_idx_per_pair)):
                bo = slate_out_per_pair[t_i]
                has_r_pk = "rich_obs" in bo
                if has_r_pk:
                    rep_meta: dict[int, tuple] = {}
                    if rep_idx_t is not None:
                        r_mz_s = bo["rich_obs_mz"].index_select(0, rep_idx_t).float().cpu().numpy()
                        r_pmz_s = bo["rich_obs_pmz"].index_select(0, rep_idx_t).float().cpu().numpy()
                        r_nl_s = bo["rich_obs_nl"].index_select(0, rep_idx_t).float().cpu().numpy()
                        r_ce_s = bo["rich_obs_ce"].index_select(0, rep_idx_t).float().cpu().numpy()
                        r_pw_s = bo["rich_obs_pw"].index_select(0, rep_idx_t).float().cpu().numpy()
                        r_pr_s = bo["rich_obs_is_prec"].index_select(0, rep_idx_t).float().cpu().numpy()
                        r_ov_s = bo["rich_obs_valid"].index_select(0, rep_idx_t).bool().cpu().numpy()
                        r_ch_s = (
                            bo["rich_obs_charge"].index_select(0, rep_idx_t).long().cpu().numpy()
                            if "rich_obs_charge" in bo
                            else None
                        )
                        r_ad_s = (
                            bo["rich_obs_add"].index_select(0, rep_idx_t).long().cpu().numpy()
                            if "rich_obs_add" in bo
                            else None
                        )
                        for r_loc, rb_id in enumerate(rep_b_ids):
                            if r_ov_s[r_loc].any():
                                rep_meta[rb_id] = (
                                    r_mz_s[r_loc],
                                    r_pmz_s[r_loc],
                                    r_nl_s[r_loc],
                                    r_ce_s[r_loc],
                                    r_pw_s[r_loc],
                                    r_pr_s[r_loc],
                                    r_ov_s[r_loc],
                                    r_ch_s[r_loc] if r_ch_s is not None else None,
                                    r_ad_s[r_loc] if r_ad_s is not None else None,
                                )
                    r_pk_t = (
                        bo["rich_summary"].float().cpu().numpy(),
                        bo["rich_bag_regime"].float().cpu().numpy(),
                        bo["rich_miss_feat"].to(torch.float16).cpu().numpy(),
                        bo["rich_miss_valid"].bool().cpu().numpy(),
                        bo["rich_obs"].cpu().numpy(),
                        rep_meta,
                        bo["rich_tmpl_feat"].to(torch.float16).cpu().numpy() if "rich_tmpl_feat" in bo else None,
                        bo["rich_tmpl_valid"].bool().cpu().numpy() if "rich_tmpl_valid" in bo else None,
                    )
                else:
                    r_pk_t = None
                rich_arrays[t_i] = (
                    bo["r_bilat_raw"].float().cpu().numpy(),
                    bo["ll_gen"].float().cpu().numpy(),
                    bo["spec_ll"].float().cpu().numpy(),
                    bo["ll_miss"].float().cpu().numpy(),
                    bo["explained"].float().cpu().numpy(),
                    bo["unmatched_mass"].float().cpu().numpy(),
                    bo["ce_hat"].float().cpu().numpy(),
                    r_pk_t,
                )
        else:
            s_w_np = None
            pair_scan_slots = []

        for j, (b_id, k_id) in enumerate(pair_targets):
            results[b_id]["ll_gen"][k_id] = lg[j]
            results[b_id]["ll_obs"][k_id] = lo[j]
            results[b_id]["ll_miss"][k_id] = lm[j]
            results[b_id]["r_bilat"][k_id] = rb[j]
            results[b_id]["w_matched_frag"][k_id] = wf[j]
            results[b_id]["explained"][k_id] = ex_b[j]
            results[b_id]["score"][k_id] = sc[j]
            results[b_id]["valid"][k_id] = True
            t_j = slate_idx_per_pair[j]
            if use_slate and t_j in slate_arrays and slate_cache[b_id] is not None:
                u_np, h_np, an_np, pw_np, pv_np, ip_np, cal_np, reg_np, ek_np, cut_np, ppm_np, mz_np, scan_np, ms_np, sll_np, sw_np = slate_arrays[t_j]
                sc_b = slate_cache[b_id]
                assert sc_b is not None
                sc_b["u_cp"][k_id] = u_np[j]
                sc_b["has_cp"][k_id] = h_np[j]
                sc_b["an_cp"][k_id] = an_np[j]
                sc_b["peak_w"][k_id] = pw_np[j]
                sc_b["peak_valid"][k_id] = pv_np[j]
                sc_b["is_prec"][k_id] = ip_np[j]
                if is_slate_v2 and cal_np is not None and reg_np is not None:
                    sc_b["cal_cp"][k_id] = cal_np[j]
                    sc_b["bag_regime"][k_id] = reg_np[j]
                if is_slate_v4 and ek_np is not None and cut_np is not None and ppm_np is not None and mz_np is not None and scan_np is not None:
                    sc_b["ek_cp"][k_id] = ek_np[j]
                    sc_b["cut_cp"][k_id] = cut_np[j]
                    sc_b["ppm_cp"][k_id] = ppm_np[j]
                    sc_b["mz_cp"][k_id] = mz_np[j]
                    sc_b["scan_cp"][k_id] = scan_np[j]
                if is_slate_v5 and ms_np is not None and sll_np is not None and sw_np is not None:
                    sc_b["miss_summary"][k_id] = ms_np[j]
                    sc_b["scan_ll_cp"][k_id] = sll_np[j]
                    sc_b["scan_w_cp"][k_id] = sw_np[j]
            if return_rich and t_j in rich_arrays and rich_cache[b_id] is not None:
                rc = rich_cache[b_id]
                assert rc is not None and s_w_np is not None
                rb_raw_np, s_lg_np, s_lo_np, s_lm_np, s_ex_np, s_um_np, s_ce_np, r_pk_t = rich_arrays[t_j]
                rc["r_bilat_raw"][k_id] = rb_raw_np[j]
                sc_slots = pair_scan_slots[j]
                n_cap = rc["scan"].shape[1]
                for loc_s, s_i in enumerate(sc_slots[:n_cap]):
                    rc["scan"][k_id, loc_s, 0] = s_lg_np[s_i]
                    rc["scan"][k_id, loc_s, 1] = s_lo_np[s_i]
                    rc["scan"][k_id, loc_s, 2] = s_lm_np[s_i]
                    rc["scan"][k_id, loc_s, 3] = s_ex_np[s_i]
                    rc["scan"][k_id, loc_s, 4] = s_um_np[s_i]
                    rc["scan"][k_id, loc_s, 5] = s_ce_np[s_i] / 100.0
                    rc["scan"][k_id, loc_s, 6] = s_w_np[s_i]
                    rc["scan"][k_id, loc_s, 7] = 1.0
                if r_pk_t is not None:
                    (
                        r_sum_np,
                        r_reg_np,
                        r_mf_np,
                        r_mv_np,
                        r_obs_np,
                        rep_meta,
                        r_tf_np,
                        r_tv_np,
                    ) = r_pk_t
                    rc["summary"][k_id] = r_sum_np[j]
                    rc["bag_regime"][k_id] = r_reg_np[j]
                    rc["miss"][k_id] = r_mf_np[j]
                    rc["miss_valid"][k_id] = r_mv_np[j]
                    rc["obs_raw"][k_id] = r_obs_np[j]
                    if r_tf_np is not None and r_tv_np is not None:
                        rc["tmpl"][k_id] = r_tf_np[j]
                        rc["tmpl_valid"][k_id] = r_tv_np[j]
                    if rc["ref_set"] is None and b_id in rep_meta:
                        rc["ref_set"] = rep_meta[b_id]
        del v, an_in, batch, matching, enc, projected, fg_slot_bias, atom_h, outs, slate_out_per_pair, slate_arrays, rich_arrays

    if use_slate:
        _run_slate_diff_batched(
            model,
            slate_cache,
            results,
            cand_records_list,
            device,
            p_obs,
            is_slate_v2,
            is_slate_v4,
            is_slate_v5,
        )
    if return_rich:
        for b in range(n_bags):
            rc = rich_cache[b]
            if rc is None:
                continue
            ref_t = rc["ref_set"]
            if ref_t is not None:
                pk_bag, pk_cand = _dedup_bag_rich_peaks(
                    *ref_t[:7],
                    rc["obs_raw"],
                    max_peaks=rich_max_peaks,
                    charge_ref=ref_t[7] if len(ref_t) > 7 else None,
                    add_ref=ref_t[8] if len(ref_t) > 8 else None,
                )
            else:
                K_b = rc["obs_raw"].shape[0]
                pk_bag = np.zeros((0, 7), dtype=np.float16)
                pk_cand = np.zeros((K_b, 0, 18), dtype=np.float16)
            results[b]["rich"] = {
                "scan": rc["scan"],
                "summary": rc["summary"],
                "bag_regime": rc["bag_regime"],
                "miss": rc["miss"],
                "miss_valid": rc["miss_valid"],
                "tmpl": rc["tmpl"],
                "tmpl_valid": rc["tmpl_valid"],
                "r_bilat_raw": rc["r_bilat_raw"],
                "peak_bag": pk_bag,
                "peak_cand": pk_cand,
            }
    if finalize_abstain:
        for b in range(n_bags):
            _finalize_abstain(results[b])
    return results


_SLATE_BATCH_ELEM_BUDGET = 16_777_216


def _run_slate_diff_batched(
    model: IsoPhysModel,
    slate_cache: list[dict[str, np.ndarray] | None],
    results: list[dict[str, np.ndarray]],
    cand_records_list: list[list[MolRecord]],
    device: torch.device,
    p_obs: int,
    is_slate_v2: bool,
    is_slate_v4: bool = False,
    is_slate_v5: bool = False,
) -> None:
    n_bags = len(slate_cache)
    valid_bags = [
        b
        for b in range(n_bags)
        if slate_cache[b] is not None and int(results[b]["valid"].sum()) >= 2
    ]
    if not valid_bags:
        return

    def _eval_group(grp_bags: list[int]) -> None:
        n_g = len(grp_bags)
        if n_g == 1:
            b = grp_bags[0]
            sc_b = slate_cache[b]
            assert sc_b is not None
            v_b = results[b]["valid"]
            ll_ref_b = results[b]["ll_obs"] if is_slate_v2 else results[b]["ll_gen"]
            r_sl = (
                model.score_slate_diff(
                    torch.from_numpy(sc_b["u_cp"]).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(sc_b["has_cp"]).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(sc_b["an_cp"]).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(sc_b["peak_w"]).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(sc_b["peak_valid"]).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(sc_b["is_prec"]).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(ll_ref_b).unsqueeze(0).to(device, non_blocking=True),
                    torch.from_numpy(v_b).unsqueeze(0).to(device, non_blocking=True),
                    cal_cp=torch.from_numpy(sc_b["cal_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v2 else None,
                    bag_regime=torch.from_numpy(sc_b["bag_regime"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v2 else None,
                    ek_cp=torch.from_numpy(sc_b["ek_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v4 else None,
                    cut_cp=torch.from_numpy(sc_b["cut_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v4 else None,
                    ppm_cp=torch.from_numpy(sc_b["ppm_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v4 else None,
                    mz_cp=torch.from_numpy(sc_b["mz_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v4 else None,
                    scan_cp=torch.from_numpy(sc_b["scan_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v4 else None,
                    ll_miss_c=torch.from_numpy(results[b]["ll_miss"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v5 else None,
                    miss_summary=torch.from_numpy(sc_b["miss_summary"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v5 else None,
                    scan_ll_cp=torch.from_numpy(sc_b["scan_ll_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v5 else None,
                    scan_w_cp=torch.from_numpy(sc_b["scan_w_cp"]).unsqueeze(0).to(device, non_blocking=True) if is_slate_v5 else None,
                )
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
            results[b]["r_slate"] = r_sl
            results[b]["score"] = results[b]["ll_gen"] + results[b]["r_bilat"] + r_sl
            return

        max_k = max(len(cand_records_list[b]) for b in grp_bags)
        u_pad = np.full((n_g, max_k, p_obs), -15.0, dtype=np.float32)
        has_pad = np.zeros((n_g, max_k, p_obs), dtype=np.bool_)
        an_pad = np.zeros((n_g, max_k, p_obs), dtype=np.float32)
        pw_pad = np.zeros((n_g, max_k, p_obs), dtype=np.float32)
        pv_pad = np.zeros((n_g, max_k, p_obs), dtype=np.bool_)
        ip_pad = np.zeros((n_g, max_k, p_obs), dtype=np.float32)
        ll_pad = np.zeros((n_g, max_k), dtype=np.float32)
        cv_pad = np.zeros((n_g, max_k), dtype=np.bool_)
        cal_pad = np.full((n_g, max_k, p_obs), -5.0, dtype=np.float32) if is_slate_v2 else None
        reg_pad = np.zeros((n_g, max_k, 4), dtype=np.float32) if is_slate_v2 else None
        ek_pad = np.zeros((n_g, max_k, p_obs, 4), dtype=np.float32) if is_slate_v4 else None
        cut_pad = np.ones((n_g, max_k, p_obs), dtype=np.float32) if is_slate_v4 else None
        ppm_pad = np.full((n_g, max_k, p_obs), 10.0, dtype=np.float32) if is_slate_v4 else None
        mz_pad = np.zeros((n_g, max_k, p_obs), dtype=np.float32) if is_slate_v4 else None
        scan_pad = np.zeros((n_g, max_k, p_obs), dtype=np.int64) if is_slate_v4 else None
        llm_pad = np.zeros((n_g, max_k), dtype=np.float32) if is_slate_v5 else None
        ms_pad = np.zeros((n_g, max_k, 2), dtype=np.float32) if is_slate_v5 else None
        sll_pad = np.zeros((n_g, max_k, 8), dtype=np.float32) if is_slate_v5 else None
        sw_pad = np.zeros((n_g, max_k, 8), dtype=np.float32) if is_slate_v5 else None
        for idx_g, b in enumerate(grp_bags):
            sc_b = slate_cache[b]
            assert sc_b is not None
            kb = len(cand_records_list[b])
            u_pad[idx_g, :kb] = sc_b["u_cp"]
            has_pad[idx_g, :kb] = sc_b["has_cp"]
            an_pad[idx_g, :kb] = sc_b["an_cp"]
            pw_pad[idx_g, :kb] = sc_b["peak_w"]
            pv_pad[idx_g, :kb] = sc_b["peak_valid"]
            ip_pad[idx_g, :kb] = sc_b["is_prec"]
            ll_pad[idx_g, :kb] = results[b]["ll_obs"] if is_slate_v2 else results[b]["ll_gen"]
            cv_pad[idx_g, :kb] = results[b]["valid"]
            if is_slate_v2 and cal_pad is not None and reg_pad is not None:
                cal_pad[idx_g, :kb] = sc_b["cal_cp"]
                reg_pad[idx_g, :kb] = sc_b["bag_regime"]
            if is_slate_v4 and ek_pad is not None and cut_pad is not None and ppm_pad is not None and mz_pad is not None and scan_pad is not None:
                ek_pad[idx_g, :kb] = sc_b["ek_cp"]
                cut_pad[idx_g, :kb] = sc_b["cut_cp"]
                ppm_pad[idx_g, :kb] = sc_b["ppm_cp"]
                mz_pad[idx_g, :kb] = sc_b["mz_cp"]
                scan_pad[idx_g, :kb] = sc_b["scan_cp"]
            if is_slate_v5 and llm_pad is not None and ms_pad is not None and sll_pad is not None and sw_pad is not None:
                llm_pad[idx_g, :kb] = results[b]["ll_miss"]
                ms_pad[idx_g, :kb] = sc_b["miss_summary"]
                sll_pad[idx_g, :kb] = sc_b["scan_ll_cp"]
                sw_pad[idx_g, :kb] = sc_b["scan_w_cp"]
        r_sl_batch = (
            model.score_slate_diff(
                torch.from_numpy(u_pad).to(device, non_blocking=True),
                torch.from_numpy(has_pad).to(device, non_blocking=True),
                torch.from_numpy(an_pad).to(device, non_blocking=True),
                torch.from_numpy(pw_pad).to(device, non_blocking=True),
                torch.from_numpy(pv_pad).to(device, non_blocking=True),
                torch.from_numpy(ip_pad).to(device, non_blocking=True),
                torch.from_numpy(ll_pad).to(device, non_blocking=True),
                torch.from_numpy(cv_pad).to(device, non_blocking=True),
                cal_cp=torch.from_numpy(cal_pad).to(device, non_blocking=True) if cal_pad is not None else None,
                bag_regime=torch.from_numpy(reg_pad).to(device, non_blocking=True) if reg_pad is not None else None,
                ek_cp=torch.from_numpy(ek_pad).to(device, non_blocking=True) if ek_pad is not None else None,
                cut_cp=torch.from_numpy(cut_pad).to(device, non_blocking=True) if cut_pad is not None else None,
                ppm_cp=torch.from_numpy(ppm_pad).to(device, non_blocking=True) if ppm_pad is not None else None,
                mz_cp=torch.from_numpy(mz_pad).to(device, non_blocking=True) if mz_pad is not None else None,
                scan_cp=torch.from_numpy(scan_pad).to(device, non_blocking=True) if scan_pad is not None else None,
                ll_miss_c=torch.from_numpy(llm_pad).to(device, non_blocking=True) if llm_pad is not None else None,
                miss_summary=torch.from_numpy(ms_pad).to(device, non_blocking=True) if ms_pad is not None else None,
                scan_ll_cp=torch.from_numpy(sll_pad).to(device, non_blocking=True) if sll_pad is not None else None,
                scan_w_cp=torch.from_numpy(sw_pad).to(device, non_blocking=True) if sw_pad is not None else None,
            )
            .float()
            .cpu()
            .numpy()
        )
        for idx_g, b in enumerate(grp_bags):
            kb = len(cand_records_list[b])
            r_sl = np.array(r_sl_batch[idx_g, :kb], dtype=np.float32, copy=True)
            results[b]["r_slate"] = r_sl
            results[b]["score"] = results[b]["ll_gen"] + results[b]["r_bilat"] + r_sl

    max_k_all = max(len(cand_records_list[b]) for b in valid_bags)
    k_chunk_all = max_k_all if max_k_all <= 256 else 128
    if len(valid_bags) * k_chunk_all * max_k_all * max(p_obs, 1) <= _SLATE_BATCH_ELEM_BUDGET:
        _eval_group(valid_bags)
        return

    ordered = sorted(valid_bags, key=lambda b: len(cand_records_list[b]))
    cur_grp: list[int] = []
    for b in ordered:
        kb = len(cand_records_list[b])
        k_ck = kb if kb <= 256 else 128
        est = (len(cur_grp) + 1) * k_ck * kb * max(p_obs, 1)
        if cur_grp and est > _SLATE_BATCH_ELEM_BUDGET:
            _eval_group(cur_grp)
            cur_grp = [b]
        else:
            cur_grp.append(b)
    if cur_grp:
        _eval_group(cur_grp)


@torch.no_grad()
def _score_prepared_bags(
    model: IsoPhysModel,
    bag_sds_list: list[dict | None],
    cand_records_list: list[list[MolRecord]],
    device: torch.device,
    *,
    pair_budget: int = 800_000,
    hits: int = 32,
    edges_per_peak: float = 28.0,
    max_peaks: int = 128,
    use_bilateral: bool = True,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    cand_smiles_list: list[list[str]] | None = None,
    analog_index: AnalogIndex | None = None,
    analog_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    excl_ik14_hashes: set[int] | None = None,
    per_bag_excl_ik14_hashes: list[set[int] | None] | None = None,
) -> list[dict[str, np.ndarray]]:
    packed_batches = _pack_prepared_bags(
        bag_sds_list,
        cand_records_list,
        pair_budget=pair_budget,
        edges_per_peak=edges_per_peak,
        max_peaks=max_peaks,
        use_static=bool(hasattr(model, "_orig_mod")),
    )
    return _score_packed_batches(
        model,
        packed_batches,
        bag_sds_list,
        cand_records_list,
        device,
        hits=hits,
        use_bilateral=use_bilateral,
        tta_ppm_grid=tta_ppm_grid,
        tta_ce_grid=tta_ce_grid,
        cand_smiles_list=cand_smiles_list,
        analog_index=analog_index,
        analog_lookup=analog_lookup,
        analog_gpu_tables=analog_gpu_tables,
        excl_ik14_hashes=excl_ik14_hashes,
        per_bag_excl_ik14_hashes=per_bag_excl_ik14_hashes,
        finalize_abstain=True,
    )


@torch.no_grad()
def score_bags_candidates(
    model: IsoPhysModel,
    spectra: SpectrumStore,
    bag_scans_list: list[np.ndarray],
    cand_records_list: list[list[MolRecord]],
    device: torch.device,
    *,
    pair_budget: int = 800_000,
    hits: int = 32,
    edges_per_peak: float = 28.0,
    max_peaks: int | None = None,
    use_bilateral: bool = True,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    cand_smiles_list: list[list[str]] | None = None,
    analog_index: AnalogIndex | None = None,
    analog_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
) -> list[dict[str, np.ndarray]]:
    mpk = int(model.cfg.eval_max_peaks) if max_peaks is None else int(max_peaks)
    rw = bool(model.cfg.richness_scan_weight)
    pre_dn = bool(model.cfg.pre_denoise_abc_iso)
    prio_dn = _prioritize_denoise_abc_iso(model.cfg)
    sds: list[dict | None] = [
        extract_and_augment_bag(
            spectra,
            sids,
            None,
            max_peaks=mpk,
            training=False,
            richness_weight=rw,
            pre_denoise_abc_iso=pre_dn,
            prioritize_denoise_abc_iso=prio_dn,
        )
        if len(sids) > 0
        else None
        for sids in bag_scans_list
    ]
    return _score_prepared_bags(
        model,
        sds,
        cand_records_list,
        device,
        pair_budget=pair_budget,
        hits=hits,
        edges_per_peak=edges_per_peak,
        max_peaks=mpk,
        use_bilateral=use_bilateral,
        tta_ppm_grid=tta_ppm_grid,
        tta_ce_grid=tta_ce_grid,
        cand_smiles_list=cand_smiles_list,
        analog_index=analog_index,
        analog_lookup=analog_lookup,
        analog_gpu_tables=analog_gpu_tables,
    )


def _packed_batches_nbytes(
    packed_batches: list[tuple[dict[str, torch.Tensor], object, list[tuple[int, int]], int, list[MolRecord]]],
) -> int:
    total = 0
    for tensors, _, _, _, _ in packed_batches:
        for t in tensors.values():
            total += int(t.numel()) * int(t.element_size())
    return total


def _resolve_bag_smiles(
    res: SmilesRecordResolver,
    sub_smis: list[list[str]],
    executor: ProcessPoolExecutor | _LazyProcessPool | None,
) -> list[list[MolRecord]]:
    flat_smis = [s for sl in sub_smis for s in sl]
    if not flat_smis:
        return [[] for _ in sub_smis]
    flat_recs = res.resolve(flat_smis, executor=executor)
    out: list[list[MolRecord]] = []
    off = 0
    for sl in sub_smis:
        ln = len(sl)
        out.append(flat_recs[off : off + ln] if ln else [])
        off += ln
    return out


def _accumulate_ensemble_sub(
    sub_m: list[dict[str, np.ndarray]],
    acc_sums: list[dict[str, np.ndarray]],
    bag_models_cnt: list[int],
    any_valid: list[np.ndarray],
    offset: int,
) -> None:
    for b, r_b in enumerate(sub_m):
        dst = offset + b
        v_b = np.asarray(r_b["valid"], dtype=np.bool_) & np.isfinite(r_b["score"])
        if not v_b.any():
            continue
        bag_models_cnt[dst] += 1
        any_valid[dst] |= v_b
        all_ok = bool(v_b.all())
        for col in _ISO_AVG_COLS:
            arr_c = np.asarray(r_b[col], dtype=np.float64)
            if all_ok and bool(np.isfinite(arr_c).all()):
                acc_sums[dst][col] += arr_c
            else:
                ok_c = v_b & np.isfinite(arr_c)
                if col in _ISO_IMPUTE_MIN_COLS:
                    fill_c = (float(arr_c[ok_c].min()) - 2.0) if ok_c.any() else 0.0
                else:
                    fill_c = 0.0
                acc_sums[dst][col] += np.where(ok_c, arr_c, fill_c)


@torch.no_grad()
def score_raw_bags_candidates(
    model: IsoPhysModel,
    bag_raw_scans_list: list[list[dict]],
    cand_smiles_list: list[list[str]],
    device: torch.device,
    *,
    resolver: SmilesRecordResolver | None = None,
    use_cache: bool = False,
    workers: int | None = None,
    pair_budget: int = 800_000,
    hits: int = 32,
    edges_per_peak: float = 28.0,
    max_peaks: int | None = None,
    use_bilateral: bool = True,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    chunk_bags: int = 16,
    deadline_margin_s: float = 120.0,
    analog_index: AnalogIndex | None = None,
    excl_ik14_hashes: set[int] | None = None,
    per_bag_excl_ik14_hashes: list[set[int] | None] | None = None,
    cand_keys_map: dict[str, str] | None = None,
    cand_skels_map: dict[str, int] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    analog_lookup_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] | None = None,
    return_rich: bool = False,
    rich_max_peaks: int = 64,
) -> list[dict[str, np.ndarray]]:
    n_bags = len(bag_raw_scans_list)
    results: list[dict[str, np.ndarray]] = [_empty_bag_result(len(cand_smiles_list[b])) for b in range(n_bags)]
    if n_bags == 0:
        return results

    mpk = int(model.cfg.eval_max_peaks) if max_peaks is None else int(max_peaks)
    rw = bool(model.cfg.richness_scan_weight)
    pre_dn = bool(model.cfg.pre_denoise_abc_iso)
    prio_dn = _prioritize_denoise_abc_iso(model.cfg)
    use_static = bool(hasattr(model, "_orig_mod"))
    eff_workers = shard_workers(default=2) if workers is None else max(1, int(workers))
    res = resolver if resolver is not None else SmilesRecordResolver(heavy_3cut=True, workers=eff_workers, use_cache=use_cache)
    step_b = max(1, int(chunk_bags))
    has_excl = bool(excl_ik14_hashes) or bool(per_bag_excl_ik14_hashes and any(per_bag_excl_ik14_hashes))
    an_lookup = None
    an_gpu_tbls = None
    owns_an_gpu_tbls = False

    try:
        with _LazyProcessPool(res.workers) as pool:
            if use_bilateral and model.cfg.bilat_analog and analog_index is not None:
                an_lookup, an_gpu_tbls = _prepare_eval_analog_lookup(
                    analog_index,
                    cand_smiles_list,
                    device,
                    k_retrieve=32 if has_excl else 16,
                    cand_keys_map=cand_keys_map,
                    cand_skels_map=cand_skels_map,
                    analog_gpu_tables=analog_gpu_tables,
                    analog_lookup_cache=analog_lookup_cache,
                    workers=res.workers,
                    executor=pool if res.workers > 1 else None,
                )
                owns_an_gpu_tbls = an_gpu_tbls is not None and analog_gpu_tables is None

            ranges = [(lo, min(lo + step_b, n_bags)) for lo in range(0, n_bags, step_b)]

            def _prepare_chunk(lo: int, hi: int):
                sub_smis = cand_smiles_list[lo:hi]
                cand_recs = _resolve_bag_smiles(res, sub_smis, pool if res.workers > 1 else None)
                sds: list[dict | None] = [
                    extract_bag_from_raw_scans(
                        raw_s,
                        model.cfg.adducts,
                        max_peaks=mpk,
                        richness_weight=rw,
                        pre_denoise_abc_iso=pre_dn,
                        prioritize_denoise_abc_iso=prio_dn,
                    )
                    if len(raw_s) > 0
                    else None
                    for raw_s in bag_raw_scans_list[lo:hi]
                ]
                packed_batches = _pack_prepared_bags(
                    sds,
                    cand_recs,
                    pair_budget=pair_budget,
                    edges_per_peak=edges_per_peak,
                    max_peaks=mpk,
                    use_static=use_static,
                )
                return lo, hi, sub_smis, cand_recs, sds, packed_batches

            def _score_prepared_chunk(lo: int, hi: int, sub_smis, cand_recs, sds, packed_batches) -> None:
                sub_per_bag = per_bag_excl_ik14_hashes[lo:hi] if per_bag_excl_ik14_hashes is not None else None
                sub_res = _score_packed_batches(
                    model,
                    packed_batches,
                    sds,
                    cand_recs,
                    device,
                    hits=hits,
                    use_bilateral=use_bilateral,
                    tta_ppm_grid=tta_ppm_grid,
                    tta_ce_grid=tta_ce_grid,
                    cand_smiles_list=sub_smis,
                    analog_index=analog_index,
                    analog_lookup=an_lookup,
                    analog_gpu_tables=an_gpu_tbls,
                    excl_ik14_hashes=excl_ik14_hashes,
                    per_bag_excl_ik14_hashes=sub_per_bag,
                    finalize_abstain=True,
                    return_rich=return_rich,
                    rich_max_peaks=rich_max_peaks,
                )
                for off_i, r_dict in enumerate(sub_res):
                    results[lo + off_i] = r_dict

            if len(ranges) == 1:
                if not deadline_exceeded(margin_s=deadline_margin_s):
                    lo0, hi0, sub_smis, cand_recs, sds, packed_batches = _prepare_chunk(ranges[0][0], ranges[0][1])
                    _score_prepared_chunk(lo0, hi0, sub_smis, cand_recs, sds, packed_batches)
                    del packed_batches, sds, cand_recs
            else:
                with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
                    next_fut: Future | None = None
                    if not deadline_exceeded(margin_s=deadline_margin_s):
                        next_fut = prefetch_ex.submit(_prepare_chunk, ranges[0][0], ranges[0][1])
                    try:
                        for idx_r in range(len(ranges)):
                            if next_fut is None or deadline_exceeded(margin_s=deadline_margin_s):
                                break
                            cur_lo, cur_hi, sub_smis, cand_recs, sds, packed_batches = next_fut.result()
                            next_fut = None
                            if idx_r + 1 < len(ranges) and not deadline_exceeded(margin_s=deadline_margin_s):
                                next_fut = prefetch_ex.submit(
                                    _prepare_chunk, ranges[idx_r + 1][0], ranges[idx_r + 1][1]
                                )
                            _score_prepared_chunk(cur_lo, cur_hi, sub_smis, cand_recs, sds, packed_batches)
                            del packed_batches, sds, cand_recs
                    finally:
                        _drain_future(next_fut)
    finally:
        if owns_an_gpu_tbls:
            an_gpu_tbls = None
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


_ISO_AVG_COLS = ("ll_gen", "ll_obs", "ll_miss", "r_bilat", "r_slate", "score", "w_matched_frag", "explained")
_ISO_IMPUTE_MIN_COLS = frozenset(("ll_gen", "ll_obs", "ll_miss", "score"))


@torch.no_grad()
def score_raw_bags_candidates_ensemble(
    models: Sequence[IsoPhysModel],
    bag_raw_scans_list: list[list[dict]],
    cand_smiles_list: list[list[str]],
    device: torch.device,
    *,
    resolver: SmilesRecordResolver | None = None,
    use_cache: bool = False,
    workers: int | None = None,
    pair_budget: int = 800_000,
    hits: int = 32,
    edges_per_peak: float = 28.0,
    max_peaks: int | None = None,
    use_bilateral: bool = True,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    chunk_bags: int = 16,
    macro_chunk_bags: int = 512,
    deadline_margin_s: float = 120.0,
    analog_index: AnalogIndex | None = None,
    excl_ik14_hashes: set[int] | None = None,
    per_bag_excl_ik14_hashes: list[set[int] | None] | None = None,
    stage_gpu: bool = False,
    cand_keys_map: dict[str, str] | None = None,
    cand_skels_map: dict[str, int] | None = None,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
    analog_lookup_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] | None = None,
    return_rich: bool = False,
    rich_max_peaks: int = 64,
) -> list[dict[str, np.ndarray]]:
    model_list = list(models)
    if not model_list:
        raise ValueError("models must be non-empty")
    if len(model_list) == 1:
        with _staged_iso_model(model_list[0], device, stage_gpu):
            return score_raw_bags_candidates(
                model_list[0],
                bag_raw_scans_list,
                cand_smiles_list,
                device,
                resolver=resolver,
                use_cache=use_cache,
                workers=workers,
                pair_budget=pair_budget,
                hits=hits,
                edges_per_peak=edges_per_peak,
                max_peaks=max_peaks,
                use_bilateral=use_bilateral,
                tta_ppm_grid=tta_ppm_grid,
                tta_ce_grid=tta_ce_grid,
                chunk_bags=chunk_bags,
                deadline_margin_s=deadline_margin_s,
                analog_index=analog_index,
                excl_ik14_hashes=excl_ik14_hashes,
                per_bag_excl_ik14_hashes=per_bag_excl_ik14_hashes,
                cand_keys_map=cand_keys_map,
                cand_skels_map=cand_skels_map,
                analog_gpu_tables=analog_gpu_tables,
                analog_lookup_cache=analog_lookup_cache,
                return_rich=return_rich,
                rich_max_peaks=rich_max_peaks,
            )

    n_bags = len(bag_raw_scans_list)
    results: list[dict[str, np.ndarray]] = [_empty_bag_result(len(cand_smiles_list[b])) for b in range(n_bags)]
    if n_bags == 0:
        return results

    eff_workers = shard_workers(default=2) if workers is None else max(1, int(workers))
    res = resolver if resolver is not None else SmilesRecordResolver(heavy_3cut=True, workers=eff_workers, use_cache=use_cache)
    step_b = max(1, int(chunk_bags))
    any_analog = bool(use_bilateral and analog_index is not None and any(m.cfg.bilat_analog for m in model_list))
    has_excl = bool(excl_ik14_hashes) or bool(per_bag_excl_ik14_hashes and any(per_bag_excl_ik14_hashes))

    cfg_groups: dict[tuple[int, bool, bool, bool, tuple[str, ...]], list[IsoPhysModel]] = {}
    for m in model_list:
        mpk_m = int(m.cfg.eval_max_peaks) if max_peaks is None else int(max_peaks)
        key_m = (
            mpk_m,
            bool(m.cfg.richness_scan_weight),
            bool(m.cfg.pre_denoise_abc_iso),
            _prioritize_denoise_abc_iso(m.cfg),
            tuple(m.cfg.adducts),
        )
        cfg_groups.setdefault(key_m, []).append(m)

    an_lookup = None
    an_gpu_tbls = None
    owns_an_gpu_tbls = False

    def _finalize_range(
        base_lo: int,
        n_sub: int,
        acc_sums: list[dict[str, np.ndarray]],
        bag_models_cnt: list[int],
        any_valid: list[np.ndarray],
        rich_acc: list[list[dict[str, np.ndarray]]] | None = None,
        score_models: list[list[np.ndarray]] | None = None,
        llgen_models: list[list[np.ndarray]] | None = None,
    ) -> None:
        for b in range(n_sub):
            out_b = _empty_bag_result(len(cand_smiles_list[base_lo + b]))
            n_m = bag_models_cnt[b]
            v_any = any_valid[b]
            if n_m > 0 and v_any.any():
                inv_m = 1.0 / float(n_m)
                for col in _ISO_AVG_COLS:
                    out_b[col] = (acc_sums[b][col] * inv_m).astype(np.float32)
                out_b["valid"] = v_any
                _finalize_abstain(out_b)
                if return_rich and rich_acc is not None and rich_acc[b]:
                    merged = _merge_rich_dicts(rich_acc[b])
                    if score_models is not None and score_models[b]:
                        merged["iso_models_score"] = np.stack(score_models[b], axis=0).astype(np.float32)
                    if llgen_models is not None and llgen_models[b]:
                        merged["iso_models_ll_gen"] = np.stack(llgen_models[b], axis=0).astype(np.float32)
                    out_b["rich"] = merged
            results[base_lo + b] = out_b

    try:
        with _LazyProcessPool(res.workers) as pool:
            ex_arg = pool if res.workers > 1 else None
            if any_analog:
                an_lookup, an_gpu_tbls = _prepare_eval_analog_lookup(
                    analog_index,
                    cand_smiles_list,
                    device,
                    k_retrieve=32 if has_excl else 16,
                    cand_keys_map=cand_keys_map,
                    cand_skels_map=cand_skels_map,
                    analog_gpu_tables=analog_gpu_tables,
                    analog_lookup_cache=analog_lookup_cache,
                    workers=res.workers,
                    executor=ex_arg,
                )
                owns_an_gpu_tbls = an_gpu_tbls is not None and analog_gpu_tables is None

            if stage_gpu:
                max_bag_cands = max((len(s) for s in cand_smiles_list), default=0)
                eff_macro_cap = min(int(macro_chunk_bags), 256) if max_bag_cands > 64 else int(macro_chunk_bags)
                macro_target = max(step_b, eff_macro_cap)
                macro_b = ((macro_target + step_b - 1) // step_b) * step_b
                packed_budget_bytes = 512 << 20
                with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
                    for m_lo in range(0, n_bags, macro_b):
                        if deadline_exceeded(margin_s=deadline_margin_s):
                            break
                        m_hi = min(m_lo + macro_b, n_bags)
                        n_macro = m_hi - m_lo
                        acc_sums: list[dict[str, np.ndarray]] = [
                            {col: np.zeros(len(cand_smiles_list[m_lo + b]), dtype=np.float64) for col in _ISO_AVG_COLS}
                            for b in range(n_macro)
                        ]
                        bag_models_cnt = [0] * n_macro
                        any_valid: list[np.ndarray] = [
                            np.zeros(len(cand_smiles_list[m_lo + b]), dtype=np.bool_) for b in range(n_macro)
                        ]
                        rich_acc_m: list[list[dict[str, np.ndarray]]] | None = (
                            [[] for _ in range(n_macro)] if return_rich else None
                        )
                        sc_mod_m: list[list[np.ndarray]] | None = [[] for _ in range(n_macro)] if return_rich else None
                        lg_mod_m: list[list[np.ndarray]] | None = [[] for _ in range(n_macro)] if return_rich else None
                        micro_ranges = [(u_lo, min(u_lo + step_b, m_hi)) for u_lo in range(m_lo, m_hi, step_b)]
                        n_micro = len(micro_ranges)
                        macro_cand_recs: list[list[list[MolRecord]] | None] = [None] * n_micro

                        deadline_hit = False
                        for (mpk_g, rw_g, pre_dn_g, prio_dn_g, add_g), grp_models in cfg_groups.items():
                            if deadline_hit:
                                break
                            use_static_g = any(hasattr(m, "_orig_mod") for m in grp_models)
                            macro_sds_g: list[list[dict | None] | None] = [None] * n_micro
                            macro_packed_g: list[
                                list[tuple[dict[str, torch.Tensor], object, list[tuple[int, int]], int, list[MolRecord]]] | None
                            ] = [None] * n_micro
                            packed_bytes_g = [0]
                            macro_an_cache_g: list[dict[tuple[int, int], dict[str, np.ndarray]]] = [{} for _ in range(n_micro)]

                            def _prep_micro(
                                j: int,
                                _mpk: int = mpk_g,
                                _rw: bool = rw_g,
                                _pre_dn: bool = pre_dn_g,
                                _prio_dn: bool = prio_dn_g,
                                _add: tuple[str, ...] = add_g,
                                _use_static: bool = use_static_g,
                                _n_micro: int = n_micro,
                                _macro_sds: list[list[dict | None] | None] = macro_sds_g,
                                _macro_packed: list[
                                    list[tuple[dict[str, torch.Tensor], object, list[tuple[int, int]], int, list[MolRecord]]] | None
                                ] = macro_packed_g,
                                _packed_bytes: list[int] = packed_bytes_g,
                                _micro_ranges: list[tuple[int, int]] = micro_ranges,
                                _macro_cand_recs: list[list[list[MolRecord]] | None] = macro_cand_recs,
                            ):
                                u_lo, u_hi = _micro_ranges[j]
                                sub_smis = cand_smiles_list[u_lo:u_hi]
                                cand_recs = _macro_cand_recs[j]
                                if cand_recs is None:
                                    cand_recs = _resolve_bag_smiles(res, sub_smis, ex_arg)
                                    _macro_cand_recs[j] = cand_recs
                                sds = _macro_sds[j]
                                if sds is None:
                                    sds = [
                                        extract_bag_from_raw_scans(
                                            raw_s,
                                            _add,
                                            max_peaks=_mpk,
                                            richness_weight=_rw,
                                            pre_denoise_abc_iso=_pre_dn,
                                            prioritize_denoise_abc_iso=_prio_dn,
                                        )
                                        if len(raw_s) > 0
                                        else None
                                        for raw_s in bag_raw_scans_list[u_lo:u_hi]
                                    ]
                                    _macro_sds[j] = sds
                                packed_batches = _macro_packed[j]
                                if packed_batches is None:
                                    packed_batches = _pack_prepared_bags(
                                        sds,
                                        cand_recs,
                                        pair_budget=pair_budget,
                                        edges_per_peak=edges_per_peak,
                                        max_peaks=_mpk,
                                        use_static=_use_static,
                                    )
                                    nb = _packed_batches_nbytes(packed_batches)
                                    if _n_micro == 1 or (_packed_bytes[0] + nb <= packed_budget_bytes):
                                        _macro_packed[j] = packed_batches
                                        _packed_bytes[0] += nb
                                return j, u_lo, u_hi, sub_smis, cand_recs, sds, packed_batches

                            for m in grp_models:
                                if deadline_exceeded(margin_s=deadline_margin_s):
                                    deadline_hit = True
                                    break
                                with _staged_iso_model(m, device, stage_gpu):
                                    if n_micro == 1:
                                        j0, u_lo, u_hi, sub_smis, cand_recs, sds, packed_batches = _prep_micro(0)
                                        sub_per_bag = (
                                            per_bag_excl_ik14_hashes[u_lo:u_hi]
                                            if per_bag_excl_ik14_hashes is not None
                                            else None
                                        )
                                        sub_m = _score_packed_batches(
                                            m,
                                            packed_batches,
                                            sds,
                                            cand_recs,
                                            device,
                                            hits=hits,
                                            use_bilateral=use_bilateral,
                                            tta_ppm_grid=tta_ppm_grid,
                                            tta_ce_grid=tta_ce_grid,
                                            cand_smiles_list=sub_smis,
                                            analog_index=analog_index,
                                            analog_lookup=an_lookup,
                                            analog_gpu_tables=an_gpu_tbls,
                                            analog_arrays_cache=macro_an_cache_g[j0],
                                            excl_ik14_hashes=excl_ik14_hashes,
                                            per_bag_excl_ik14_hashes=sub_per_bag,
                                            finalize_abstain=False,
                                            return_rich=return_rich,
                                            rich_max_peaks=rich_max_peaks,
                                        )
                                        del packed_batches
                                        _accumulate_ensemble_sub(sub_m, acc_sums, bag_models_cnt, any_valid, u_lo - m_lo)
                                        if return_rich and rich_acc_m is not None and sc_mod_m is not None and lg_mod_m is not None:
                                            for ib, rm in enumerate(sub_m):
                                                off_b = (u_lo - m_lo) + ib
                                                if "rich" in rm:
                                                    rich_acc_m[off_b].append(rm["rich"])
                                                sc_mod_m[off_b].append(rm["score"].astype(np.float32))
                                                lg_mod_m[off_b].append(rm["ll_gen"].astype(np.float32))
                                    else:
                                        next_fut: Future | None = prefetch_ex.submit(_prep_micro, 0)
                                        try:
                                            for j in range(n_micro):
                                                if next_fut is None or deadline_exceeded(margin_s=deadline_margin_s):
                                                    deadline_hit = True
                                                    break
                                                j_cur, u_lo, u_hi, sub_smis, cand_recs, sds, packed_batches = next_fut.result()
                                                next_fut = None
                                                if j + 1 < n_micro and not deadline_exceeded(margin_s=deadline_margin_s):
                                                    next_fut = prefetch_ex.submit(_prep_micro, j + 1)
                                                sub_per_bag = (
                                                    per_bag_excl_ik14_hashes[u_lo:u_hi]
                                                    if per_bag_excl_ik14_hashes is not None
                                                    else None
                                                )
                                                sub_m = _score_packed_batches(
                                                    m,
                                                    packed_batches,
                                                    sds,
                                                    cand_recs,
                                                    device,
                                                    hits=hits,
                                                    use_bilateral=use_bilateral,
                                                    tta_ppm_grid=tta_ppm_grid,
                                                    tta_ce_grid=tta_ce_grid,
                                                    cand_smiles_list=sub_smis,
                                                    analog_index=analog_index,
                                                    analog_lookup=an_lookup,
                                                    analog_gpu_tables=an_gpu_tbls,
                                                    analog_arrays_cache=macro_an_cache_g[j_cur],
                                                    excl_ik14_hashes=excl_ik14_hashes,
                                                    per_bag_excl_ik14_hashes=sub_per_bag,
                                                    finalize_abstain=False,
                                                    return_rich=return_rich,
                                                    rich_max_peaks=rich_max_peaks,
                                                )
                                                del packed_batches
                                                _accumulate_ensemble_sub(
                                                    sub_m, acc_sums, bag_models_cnt, any_valid, u_lo - m_lo
                                                )
                                                if return_rich and rich_acc_m is not None and sc_mod_m is not None and lg_mod_m is not None:
                                                    for ib, rm in enumerate(sub_m):
                                                        off_b = (u_lo - m_lo) + ib
                                                        if "rich" in rm:
                                                            rich_acc_m[off_b].append(rm["rich"])
                                                        sc_mod_m[off_b].append(rm["score"].astype(np.float32))
                                                        lg_mod_m[off_b].append(rm["ll_gen"].astype(np.float32))
                                        finally:
                                            _drain_future(next_fut)
                            del macro_packed_g, macro_sds_g, macro_an_cache_g

                        _finalize_range(m_lo, n_macro, acc_sums, bag_models_cnt, any_valid, rich_acc_m, sc_mod_m, lg_mod_m)
                        del macro_cand_recs, acc_sums, bag_models_cnt, any_valid
            else:
                ranges = [(lo, min(lo + step_b, n_bags)) for lo in range(0, n_bags, step_b)]
                grp_items = list(cfg_groups.items())

                def _prepare_micro_all(lo: int, hi: int):
                    sub_smis = cand_smiles_list[lo:hi]
                    cand_recs = _resolve_bag_smiles(res, sub_smis, ex_arg)
                    sub_raw = bag_raw_scans_list[lo:hi]
                    grp_prepped = []
                    for (mpk_g, rw_g, pre_dn_g, prio_dn_g, add_g), grp_models in grp_items:
                        sds: list[dict | None] = [
                            extract_bag_from_raw_scans(
                                raw_s,
                                add_g,
                                max_peaks=mpk_g,
                                richness_weight=rw_g,
                                pre_denoise_abc_iso=pre_dn_g,
                                prioritize_denoise_abc_iso=prio_dn_g,
                            )
                            if len(raw_s) > 0
                            else None
                            for raw_s in sub_raw
                        ]
                        use_static_g = any(hasattr(m, "_orig_mod") for m in grp_models)
                        packed_batches = _pack_prepared_bags(
                            sds,
                            cand_recs,
                            pair_budget=pair_budget,
                            edges_per_peak=edges_per_peak,
                            max_peaks=mpk_g,
                            use_static=use_static_g,
                        )
                        grp_prepped.append((grp_models, sds, packed_batches))
                    return lo, hi, sub_smis, cand_recs, grp_prepped

                def _score_micro_all(lo: int, hi: int, sub_smis, cand_recs, grp_prepped) -> None:
                    sub_per_bag = per_bag_excl_ik14_hashes[lo:hi] if per_bag_excl_ik14_hashes is not None else None
                    n_sub = hi - lo
                    acc_sums: list[dict[str, np.ndarray]] = [
                        {col: np.zeros(len(sub_smis[b]), dtype=np.float64) for col in _ISO_AVG_COLS}
                        for b in range(n_sub)
                    ]
                    bag_models_cnt = [0] * n_sub
                    any_valid: list[np.ndarray] = [np.zeros(len(sub_smis[b]), dtype=np.bool_) for b in range(n_sub)]
                    rich_acc_s: list[list[dict[str, np.ndarray]]] | None = [[] for _ in range(n_sub)] if return_rich else None
                    sc_mod_s: list[list[np.ndarray]] | None = [[] for _ in range(n_sub)] if return_rich else None
                    lg_mod_s: list[list[np.ndarray]] | None = [[] for _ in range(n_sub)] if return_rich else None
                    deadline_hit = False
                    for grp_models, sds, packed_batches in grp_prepped:
                        if deadline_hit:
                            break
                        an_cache_g: dict[tuple[int, int], dict[str, np.ndarray]] = {}
                        for m in grp_models:
                            if deadline_exceeded(margin_s=deadline_margin_s):
                                deadline_hit = True
                                break
                            sub_m = _score_packed_batches(
                                m,
                                packed_batches,
                                sds,
                                cand_recs,
                                device,
                                hits=hits,
                                use_bilateral=use_bilateral,
                                tta_ppm_grid=tta_ppm_grid,
                                tta_ce_grid=tta_ce_grid,
                                cand_smiles_list=sub_smis,
                                analog_index=analog_index,
                                analog_lookup=an_lookup,
                                analog_gpu_tables=an_gpu_tbls,
                                analog_arrays_cache=an_cache_g,
                                excl_ik14_hashes=excl_ik14_hashes,
                                per_bag_excl_ik14_hashes=sub_per_bag,
                                finalize_abstain=False,
                                return_rich=return_rich,
                                rich_max_peaks=rich_max_peaks,
                            )
                            _accumulate_ensemble_sub(sub_m, acc_sums, bag_models_cnt, any_valid, 0)
                            if return_rich and rich_acc_s is not None and sc_mod_s is not None and lg_mod_s is not None:
                                for ib, rm in enumerate(sub_m):
                                    if "rich" in rm:
                                        rich_acc_s[ib].append(rm["rich"])
                                    sc_mod_s[ib].append(rm["score"].astype(np.float32))
                                    lg_mod_s[ib].append(rm["ll_gen"].astype(np.float32))
                        del an_cache_g
                    _finalize_range(lo, n_sub, acc_sums, bag_models_cnt, any_valid, rich_acc_s, sc_mod_s, lg_mod_s)

                if len(ranges) == 1:
                    if not deadline_exceeded(margin_s=deadline_margin_s):
                        lo0, hi0, sub_smis, cand_recs, grp_prepped = _prepare_micro_all(ranges[0][0], ranges[0][1])
                        _score_micro_all(lo0, hi0, sub_smis, cand_recs, grp_prepped)
                        del grp_prepped, cand_recs
                else:
                    with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
                        next_fut = None
                        if not deadline_exceeded(margin_s=deadline_margin_s):
                            next_fut = prefetch_ex.submit(_prepare_micro_all, ranges[0][0], ranges[0][1])
                        try:
                            for idx_r in range(len(ranges)):
                                if next_fut is None or deadline_exceeded(margin_s=deadline_margin_s):
                                    break
                                cur_lo, cur_hi, sub_smis, cand_recs, grp_prepped = next_fut.result()
                                next_fut = None
                                if idx_r + 1 < len(ranges) and not deadline_exceeded(margin_s=deadline_margin_s):
                                    next_fut = prefetch_ex.submit(
                                        _prepare_micro_all, ranges[idx_r + 1][0], ranges[idx_r + 1][1]
                                    )
                                _score_micro_all(cur_lo, cur_hi, sub_smis, cand_recs, grp_prepped)
                                del grp_prepped, cand_recs
                        finally:
                            _drain_future(next_fut)
    finally:
        if owns_an_gpu_tbls:
            an_gpu_tbls = None
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


def _cluster_safe_swap_scans(
    spectra: SpectrumStore,
    bags: list[int],
    bag_scans: list[np.ndarray],
    masses: list[float],
    clusters: list[int],
    mols: list[int],
) -> list[np.ndarray]:
    n = len(bags)
    if n < 2:
        return list(bag_scans)
    modes = [1 if int(spectra.adducts.charge[int(spectra.adduct_id[int(bag_scans[i][0])])]) > 0 else 0 for i in range(n)]
    order = sorted(range(n), key=lambda i: (modes[i], masses[i]))
    out: list[np.ndarray] = [bag_scans[0]] * n
    for pos_i, i in enumerate(order):
        chosen = -1
        for step in range(1, n):
            for cand_pos in (pos_i + step, pos_i - step):
                if 0 <= cand_pos < n:
                    j = order[cand_pos]
                    if modes[j] == modes[i] and clusters[j] != clusters[i] and mols[j] != mols[i]:
                        chosen = j
                        break
            if chosen >= 0:
                break
        if chosen < 0:
            chosen = order[pos_i ^ 1 if (pos_i ^ 1) < n else pos_i - 1]
        out[i] = bag_scans[chosen]
    return out


def _cluster_bootstrap(vals: np.ndarray, clusters: np.ndarray, draws: int = 2000, seed: int = 20261212) -> list[float]:
    if len(vals) == 0:
        return [float("nan")] * 3
    ids, inv = np.unique(clusters, return_inverse=True)
    num = np.bincount(inv, weights=vals)
    den = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(draws, len(ids)))
    boot = num[pick].sum(axis=1) / den[pick].sum(axis=1)
    return [float(vals.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def evaluate_fold_neighbours_and_swapguard(
    ckpt_path: Path,
    *,
    held: int = 0,
    max_per_cell: int = 200,
    n_neighbours: int = 10,
    use_bilateral: bool = True,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_isophys_checkpoint(ckpt_path, device, use_ema=True)
    fold = load_s2_fold(held, balance="uniform")
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    if tuple(spectra.adducts.names) != model.cfg.adducts:
        raise ValueError("Checkpoint adducts do not match SpectrumStore adducts.txt")
    corpus_store = Heavy3CutMolStore(ROOT / "data/molstore/corpus", max_cache_bytes=128 << 20)
    resolver = SmilesRecordResolver(heavy_3cut=True, max_mem=200_000)
    iso = IsomerStore(unmasked=True)
    knn = np.load(ROOT / "data/e2s/isomers/anchors/knn.npy", mmap_mode="r")

    rt = roster.load().sort("bag")
    rt = rt.with_columns(roster.cell(rt))
    cells_all = rt["cell"].to_list()

    target_cells = ("present|np|timstof", "present|other|timstof", "present|np|orbitrap", "present|np|qtof")
    rng = np.random.default_rng(20261212)
    selected_bags: list[int] = []
    for cell in target_cells:
        c_bags = [int(b) for b in fold.held_bags.tolist() if cells_all[b] == cell]
        if len(c_bags) > max_per_cell:
            c_bags = rng.choice(c_bags, size=max_per_cell, replace=False).tolist()
        selected_bags.extend(c_bags)

    valid_selected: list[int] = []
    bag_scans: list[np.ndarray] = []
    cand_recs: list[list[MolRecord]] = []
    for b in selected_bags:
        mid = int(fold.bag_mol[b])
        t_rec = mol_record_from_store(corpus_store, mid)
        if len(t_rec.atom_feat) == 0 or len(t_rec.frag_lo) == 0:
            continue
        anchor_ks = fold.mol_all_ik14s[mid]
        raw_kr = np.asarray([int(r) for r in knn[mid].tolist() if r >= 0], dtype=np.int64)
        kr: list[int] = []
        if len(raw_kr):
            mks = iso.metric_keys(raw_kr, workers=1)
            for r_val, mk_b in zip(raw_kr.tolist(), mks.tolist(), strict=True):
                if bytes(mk_b) in anchor_ks or bytes(iso.ik14[r_val]) in anchor_ks:
                    continue
                kr.append(r_val)
                if len(kr) >= n_neighbours:
                    break
        n_smis = iso.smiles(np.asarray(kr, dtype=np.int64)) if kr else []
        n_recs = resolver.resolve(n_smis)
        valid_selected.append(b)
        bag_scans.append(fold.bag_scans[b])
        cand_recs.append([t_rec, *n_recs])

    selected_bags = valid_selected
    real_res = score_bags_candidates(
        model, spectra, bag_scans, cand_recs, device, use_bilateral=use_bilateral, tta_ppm_grid=tta_ppm_grid, tta_ce_grid=tta_ce_grid
    )

    if len(selected_bags) >= 2:
        swap_scans = _cluster_safe_swap_scans(
            spectra,
            selected_bags,
            bag_scans,
            [float(fold.bag_mass[b]) for b in selected_bags],
            [int(fold.bag_cluster[b]) for b in selected_bags],
            [int(fold.bag_mol[b]) for b in selected_bags],
        )
        swap_res = score_bags_candidates(
            model, spectra, swap_scans, cand_recs, device, use_bilateral=use_bilateral, tta_ppm_grid=tta_ppm_grid, tta_ce_grid=tta_ce_grid
        )
    else:
        swap_res = real_res

    report: dict = {"checkpoint": str(ckpt_path), "held": held, "use_bilateral": use_bilateral, "cells": {}}
    for key in ("ll_gen", "r_bilat", "score"):
        per_cell: dict = {}
        for cell in target_cells:
            idxs = [i for i, b in enumerate(selected_bags) if cells_all[b] == cell and len(cand_recs[i]) >= 2]
            if not idxs:
                continue
            rrs = []
            top1s = []
            perm_rrs = []
            cl = []
            for i in idxs:
                sc = real_res[i][key]
                better = int((sc[1:] > sc[0]).sum())
                tied = int((sc[1:] == sc[0]).sum())
                rrs.append(float(expected_rr(np.array([better]), np.array([tied]))[0]))
                top1s.append(1.0 if (better == 0 and tied == 0) else 0.0)

                sw = swap_res[i][key]
                sb = int((sw[1:] > sw[0]).sum())
                st_ = int((sw[1:] == sw[0]).sum())
                perm_rrs.append(float(expected_rr(np.array([sb]), np.array([st_]))[0]))
                cl.append(int(fold.bag_cluster[selected_bags[i]]))
            cl_arr = np.asarray(cl, dtype=np.int64)
            per_cell[cell] = {
                "bags": len(idxs),
                "clusters": int(len(np.unique(cl_arr))),
                "rr": _cluster_bootstrap(np.asarray(rrs), cl_arr),
                "top1": _cluster_bootstrap(np.asarray(top1s), cl_arr),
                "swap_perm_rr": _cluster_bootstrap(np.asarray(perm_rrs), cl_arr),
            }
        report["cells"][key] = per_cell
    return report


def evaluate_forward_panel_s2(
    ckpt_path: Path,
    lists_path: Path,
    *,
    held: int = 0,
    use_bilateral: bool = True,
    out_parquet: Path | None = None,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    analog_index_path: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_isophys_checkpoint(ckpt_path, device, use_ema=True)
    fold = load_s2_fold(held, balance="uniform")
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    if tuple(spectra.adducts.names) != model.cfg.adducts:
        raise ValueError("Checkpoint adducts do not match SpectrumStore adducts.txt")
    resolver = SmilesRecordResolver(heavy_3cut=True, max_mem=200_000)

    rt = roster.load().sort("bag")
    rt = rt.with_columns(roster.cell(rt))
    rt_fold = rt.filter(pl.col("fold") == int(held)).select(["bag", "cell", "cluster", "mass"])
    fold_bags_set = set(rt_fold["bag"].to_list())
    cell_by_bag = dict(zip(rt_fold["bag"].to_list(), rt_fold["cell"].to_list(), strict=True))
    cluster_by_bag = dict(zip(rt_fold["bag"].to_list(), rt_fold["cluster"].to_list(), strict=True))
    mass_by_bag = dict(zip(rt_fold["bag"].to_list(), rt_fold["mass"].to_list(), strict=True))

    df = (
        pl.scan_parquet(lists_path)
        .filter(pl.col("neighbour") & pl.col("bag").is_in(list(fold_bags_set)))
        .select(["bag", "row", "is_truth", "smiles"])
        .collect()
    )
    t_res = time.monotonic()
    uniq_smis_all = df["smiles"].unique().to_list()
    uniq_recs_all = resolver.resolve(uniq_smis_all)
    smi_to_rec = dict(zip(uniq_smis_all, uniq_recs_all, strict=True))
    print(f"resolved {len(uniq_smis_all)} unique smiles in {time.monotonic()-t_res:.1f}s", flush=True)

    bags_order: list[int] = []
    bag_scans: list[np.ndarray] = []
    cand_recs: list[list[MolRecord]] = []
    cand_smis: list[list[str]] = []
    cand_rows: list[np.ndarray] = []
    cand_truth: list[np.ndarray] = []

    for (bag_id,), part in df.group_by(["bag"], maintain_order=True):
        b = int(bag_id)
        sids = fold.bag_scans[b]
        if len(sids) == 0:
            continue
        smis = part["smiles"].to_list()
        recs = [smi_to_rec[s] for s in smis]
        bags_order.append(b)
        bag_scans.append(sids)
        cand_recs.append(recs)
        cand_smis.append(smis)
        cand_rows.append(part["row"].to_numpy())
        cand_truth.append(part["is_truth"].to_numpy().astype(bool))

    an_idx = None
    an_lookup = None
    an_gpu_tbls = None
    if use_bilateral and model.cfg.bilat_analog:
        an_path = analog_index_path if analog_index_path is not None else (ROOT / f"data/tmp/isophys_analog_idx_f{held}_s2_v1.npz")
        if an_path.is_file():
            an_idx = AnalogIndex.load(an_path)
            an_lookup, an_gpu_tbls = _prepare_eval_analog_lookup(an_idx, cand_smis, device)

    t_sc = time.monotonic()
    real_res = score_bags_candidates(
        model,
        spectra,
        bag_scans,
        cand_recs,
        device,
        use_bilateral=use_bilateral,
        tta_ppm_grid=tta_ppm_grid,
        tta_ce_grid=tta_ce_grid,
        cand_smiles_list=cand_smis,
        analog_index=an_idx,
        analog_lookup=an_lookup,
        analog_gpu_tables=an_gpu_tbls,
    )
    print(f"scored {len(bags_order)} real bags in {time.monotonic()-t_sc:.1f}s", flush=True)

    if len(bags_order) >= 2:
        swap_scans = _cluster_safe_swap_scans(
            spectra,
            bags_order,
            bag_scans,
            [float(mass_by_bag[b]) for b in bags_order],
            [int(cluster_by_bag[b]) for b in bags_order],
            [int(fold.bag_mol[b]) for b in bags_order],
        )
        t_sw = time.monotonic()
        swap_res = score_bags_candidates(
            model,
            spectra,
            swap_scans,
            cand_recs,
            device,
            use_bilateral=use_bilateral,
            tta_ppm_grid=tta_ppm_grid,
            tta_ce_grid=tta_ce_grid,
            cand_smiles_list=cand_smis,
            analog_index=an_idx,
            analog_lookup=an_lookup,
            analog_gpu_tables=an_gpu_tbls,
        )
        print(f"scored {len(bags_order)} swap bags in {time.monotonic()-t_sw:.1f}s", flush=True)
    else:
        swap_res = real_res

    if out_parquet is not None:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        out_df = pl.DataFrame(
            {
                "bag": np.concatenate([np.full(len(cand_rows[i]), bags_order[i], dtype=np.uint32) for i in range(len(bags_order))]),
                "row": np.concatenate(cand_rows),
                "is_truth": np.concatenate(cand_truth),
                "ll_gen": np.concatenate([real_res[i]["ll_gen"] for i in range(len(bags_order))]),
                "ll_obs": np.concatenate([real_res[i]["ll_obs"] for i in range(len(bags_order))]),
                "ll_miss": np.concatenate([real_res[i]["ll_miss"] for i in range(len(bags_order))]),
                "r_bilat": np.concatenate([real_res[i]["r_bilat"] for i in range(len(bags_order))]),
                "r_slate": np.concatenate([real_res[i]["r_slate"] for i in range(len(bags_order))]),
                "w_matched_frag": np.concatenate([real_res[i]["w_matched_frag"] for i in range(len(bags_order))]),
                "explained": np.concatenate([real_res[i]["explained"] for i in range(len(bags_order))]),
                "valid": np.concatenate([real_res[i]["valid"] for i in range(len(bags_order))]),
                "score": np.concatenate([real_res[i]["score"] for i in range(len(bags_order))]),
                "swap_score": np.concatenate([swap_res[i]["score"] for i in range(len(bags_order))]),
                "swap_r_bilat": np.concatenate([swap_res[i]["r_bilat"] for i in range(len(bags_order))]),
            }
        )
        out_df.write_parquet(out_parquet)

    all_cells = sorted({cell_by_bag[b] for b in bags_order})
    report: dict = {"checkpoint": str(ckpt_path), "lists": str(lists_path), "held": held, "use_bilateral": use_bilateral, "cells": {}}
    for key in ("ll_gen", "r_bilat", "score"):
        per_cell: dict = {}
        for cell in all_cells:
            idxs = [i for i, b in enumerate(bags_order) if cell_by_bag[b] == cell and bool(cand_truth[i].any()) and len(cand_truth[i]) >= 2]
            if not idxs:
                continue
            rrs, top1s, perm_rrs, cl = [], [], [], []
            for i in idxs:
                t_mask = cand_truth[i]
                sc = real_res[i][key]
                t_sc = float(sc[t_mask].max())
                other = sc[~t_mask]
                better = int((other > t_sc).sum())
                tied = int((other == t_sc).sum())
                rrs.append(float(expected_rr(np.array([better]), np.array([tied]))[0]))
                top1s.append(1.0 if (better == 0 and tied == 0) else 0.0)

                sw = swap_res[i][key]
                sw_t = float(sw[t_mask].max())
                sw_o = sw[~t_mask]
                sb = int((sw_o > sw_t).sum())
                st_ = int((sw_o == sw_t).sum())
                perm_rrs.append(float(expected_rr(np.array([sb]), np.array([st_]))[0]))
                cl.append(int(cluster_by_bag[bags_order[i]]))
            cl_arr = np.asarray(cl, dtype=np.int64)
            per_cell[cell] = {
                "bags": len(idxs),
                "clusters": int(len(np.unique(cl_arr))),
                "rr": _cluster_bootstrap(np.asarray(rrs), cl_arr),
                "top1": _cluster_bootstrap(np.asarray(top1s), cl_arr),
                "swap_perm_rr": _cluster_bootstrap(np.asarray(perm_rrs), cl_arr),
            }
        report["cells"][key] = per_cell
    return report


def evaluate_inverse_slates(
    ckpt_path: Path,
    slates_path: Path,
    *,
    held: int = 0,
    max_per_cell: int = 200,
    use_bilateral: bool = True,
    out_parquet: Path | None = None,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    analog_index_path: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_isophys_checkpoint(ckpt_path, device, use_ema=True)
    fold = load_s2_fold(held, balance="uniform")
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    if tuple(spectra.adducts.names) != model.cfg.adducts:
        raise ValueError("Checkpoint adducts do not match SpectrumStore adducts.txt")
    resolver = SmilesRecordResolver(heavy_3cut=True, max_mem=200_000)
    iso = IsomerStore(unmasked=True)
    cat = catalogue.Catalogue()
    n_iso = int(cat.n)
    ext_smis = cat.ext["smiles"].to_list()

    rt = roster.load().sort("bag")
    rt = rt.with_columns(roster.cell(rt))
    rt_fold = rt.filter(pl.col("fold") == int(held)).select(["bag", "cell", "cluster", "mass"])
    cell_by_bag = dict(zip(rt_fold["bag"].to_list(), rt_fold["cell"].to_list(), strict=True))
    cluster_by_bag = dict(zip(rt_fold["bag"].to_list(), rt_fold["cluster"].to_list(), strict=True))
    mass_by_bag = dict(zip(rt_fold["bag"].to_list(), rt_fold["mass"].to_list(), strict=True))

    target_cells = ("present|np|timstof", "present|other|timstof", "present|np|orbitrap", "present|np|qtof")
    rng = np.random.default_rng(20261212)
    selected: list[int] = []
    for cell in target_cells:
        c_bags = [int(b) for b in fold.held_bags.tolist() if cell_by_bag.get(int(b)) == cell]
        if len(c_bags) > max_per_cell:
            c_bags = rng.choice(c_bags, size=max_per_cell, replace=False).tolist()
        selected.extend(c_bags)

    df = (
        pl.scan_parquet(slates_path)
        .filter(pl.col("bag").is_in(selected))
        .select(["bag", "row", "s1", "cross", "is_truth"])
        .collect()
    )

    def _rows_to_smiles(rows: np.ndarray) -> list[str]:
        out = [""] * len(rows)
        iso_mask = rows < n_iso
        if iso_mask.any():
            iso_pos = np.flatnonzero(iso_mask)
            iso_smis = iso.smiles(rows[iso_pos])
            for p_i, s_i in zip(iso_pos.tolist(), iso_smis, strict=True):
                out[p_i] = s_i
        if (~iso_mask).any():
            for p_i in np.flatnonzero(~iso_mask).tolist():
                out[p_i] = ext_smis[int(rows[p_i]) - n_iso]
        return out

    t_res = time.monotonic()
    uniq_rows = df["row"].unique().to_numpy().astype(np.int64)
    uniq_row_smis = _rows_to_smiles(uniq_rows)
    uniq_row_recs = resolver.resolve(uniq_row_smis)
    row_to_smi = dict(zip(uniq_rows.tolist(), uniq_row_smis, strict=True))
    row_to_rec = dict(zip(uniq_rows.tolist(), uniq_row_recs, strict=True))
    print(f"resolved {len(uniq_rows)} unique slate rows in {time.monotonic()-t_res:.1f}s", flush=True)

    bags_order: list[int] = []
    bag_scans: list[np.ndarray] = []
    cand_recs: list[list[MolRecord]] = []
    cand_smis: list[list[str]] = []
    cand_rows: list[np.ndarray] = []
    cand_s1: list[np.ndarray] = []
    cand_cross: list[np.ndarray] = []
    cand_truth: list[np.ndarray] = []

    for (bag_id,), part in df.group_by(["bag"], maintain_order=True):
        b = int(bag_id)
        sids = fold.bag_scans[b]
        if len(sids) == 0:
            continue
        rows_np = part["row"].to_numpy().astype(np.int64)
        rows_l = rows_np.tolist()
        smis = [row_to_smi[r] for r in rows_l]
        recs = [row_to_rec[r] for r in rows_l]
        bags_order.append(b)
        bag_scans.append(sids)
        cand_recs.append(recs)
        cand_smis.append(smis)
        cand_rows.append(rows_np)
        cand_s1.append(part["s1"].to_numpy().astype(np.float32))
        cand_cross.append(part["cross"].to_numpy().astype(np.float32))
        cand_truth.append(part["is_truth"].to_numpy().astype(bool))

    an_idx = None
    an_lookup = None
    an_gpu_tbls = None
    if use_bilateral and model.cfg.bilat_analog:
        an_path = analog_index_path if analog_index_path is not None else (ROOT / f"data/tmp/isophys_analog_idx_f{held}_s2_v1.npz")
        if an_path.is_file():
            an_idx = AnalogIndex.load(an_path)
            an_lookup, an_gpu_tbls = _prepare_eval_analog_lookup(an_idx, cand_smis, device)

    t_sc = time.monotonic()
    real_res = score_bags_candidates(
        model,
        spectra,
        bag_scans,
        cand_recs,
        device,
        use_bilateral=use_bilateral,
        tta_ppm_grid=tta_ppm_grid,
        tta_ce_grid=tta_ce_grid,
        cand_smiles_list=cand_smis,
        analog_index=an_idx,
        analog_lookup=an_lookup,
        analog_gpu_tables=an_gpu_tbls,
    )
    print(f"scored {len(bags_order)} real slate bags in {time.monotonic()-t_sc:.1f}s", flush=True)

    if len(bags_order) >= 2:
        swap_scans = _cluster_safe_swap_scans(
            spectra,
            bags_order,
            bag_scans,
            [float(mass_by_bag[b]) for b in bags_order],
            [int(cluster_by_bag[b]) for b in bags_order],
            [int(fold.bag_mol[b]) for b in bags_order],
        )
        swap_res = score_bags_candidates(
            model,
            spectra,
            swap_scans,
            cand_recs,
            device,
            use_bilateral=use_bilateral,
            tta_ppm_grid=tta_ppm_grid,
            tta_ce_grid=tta_ce_grid,
            cand_smiles_list=cand_smis,
            analog_index=an_idx,
            analog_lookup=an_lookup,
            analog_gpu_tables=an_gpu_tbls,
        )
    else:
        swap_res = real_res

    if out_parquet is not None:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        out_df = pl.DataFrame(
            {
                "bag": np.concatenate([np.full(len(cand_rows[i]), bags_order[i], dtype=np.int32) for i in range(len(bags_order))]),
                "row": np.concatenate(cand_rows),
                "is_truth": np.concatenate(cand_truth),
                "s1": np.concatenate(cand_s1),
                "cross": np.concatenate(cand_cross),
                "ll_gen": np.concatenate([real_res[i]["ll_gen"] for i in range(len(bags_order))]),
                "ll_obs": np.concatenate([real_res[i]["ll_obs"] for i in range(len(bags_order))]),
                "ll_miss": np.concatenate([real_res[i]["ll_miss"] for i in range(len(bags_order))]),
                "r_bilat": np.concatenate([real_res[i]["r_bilat"] for i in range(len(bags_order))]),
                "r_slate": np.concatenate([real_res[i]["r_slate"] for i in range(len(bags_order))]),
                "w_matched_frag": np.concatenate([real_res[i]["w_matched_frag"] for i in range(len(bags_order))]),
                "explained": np.concatenate([real_res[i]["explained"] for i in range(len(bags_order))]),
                "valid": np.concatenate([real_res[i]["valid"] for i in range(len(bags_order))]),
                "score": np.concatenate([real_res[i]["score"] for i in range(len(bags_order))]),
                "swap_score": np.concatenate([swap_res[i]["score"] for i in range(len(bags_order))]),
            }
        )
        out_df.write_parquet(out_parquet)

    arms = {
        "inv_s1": lambda i: cand_s1[i],
        "inv_joint": lambda i: cand_s1[i] + cand_cross[i],
        "isophys_gen": lambda i: real_res[i]["ll_gen"],
        "isophys_score": lambda i: real_res[i]["score"],
        "isophys_swap": lambda i: swap_res[i]["score"],
        "fuse_0.25": lambda i: cand_s1[i] + cand_cross[i] + 0.25 * real_res[i]["score"],
        "fuse_0.50": lambda i: cand_s1[i] + cand_cross[i] + 0.50 * real_res[i]["score"],
        "fuse_1.00": lambda i: cand_s1[i] + cand_cross[i] + 1.00 * real_res[i]["score"],
        "fuse_2.00": lambda i: cand_s1[i] + cand_cross[i] + 2.00 * real_res[i]["score"],
    }

    report: dict = {"checkpoint": str(ckpt_path), "slates": str(slates_path), "held": held, "use_bilateral": use_bilateral, "cells": {}}
    for cell in target_cells:
        idxs = [i for i, b in enumerate(bags_order) if cell_by_bag[b] == cell]
        if not idxs:
            continue
        cl_arr = np.asarray([cluster_by_bag[bags_order[i]] for i in idxs], dtype=np.int64)
        recall = float(np.mean([1.0 if bool(cand_truth[i].any()) else 0.0 for i in idxs]))
        cell_rep: dict = {"bags": len(idxs), "clusters": int(len(np.unique(cl_arr))), "recall@64": recall, "arms": {}}
        for name, fn in arms.items():
            rrs, top1s = [], []
            for i in idxs:
                t_mask = cand_truth[i]
                if not bool(t_mask.any()):
                    rrs.append(0.0)
                    top1s.append(0.0)
                    continue
                sc = fn(i)
                t_sc = float(sc[t_mask].max())
                other = sc[~t_mask]
                better = int((other > t_sc).sum())
                tied = int((other == t_sc).sum())
                rrs.append(float(expected_rr(np.array([better]), np.array([tied]))[0]))
                top1s.append(1.0 if (better == 0 and tied == 0) else 0.0)
            cell_rep["arms"][name] = {
                "rr": _cluster_bootstrap(np.asarray(rrs), cl_arr),
                "top1": _cluster_bootstrap(np.asarray(top1s), cl_arr),
            }
        report["cells"][cell] = cell_rep
    return report


def evaluate_panel_raw_top(
    ckpt_path: Path,
    raw_top_path: Path,
    *,
    held: int = 0,
    panel_dir: Path | None = None,
    use_bilateral: bool = True,
    out_parquet: Path | None = None,
    tta_ppm_grid: tuple[float, ...] = (0.0,),
    tta_ce_grid: tuple[float, ...] = (0.0,),
    analog_index_path: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_isophys_checkpoint(ckpt_path, device, use_ema=True)
    fold = load_s2_fold(held, balance="uniform")
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    if tuple(spectra.adducts.names) != model.cfg.adducts:
        raise ValueError("Checkpoint adducts do not match SpectrumStore adducts.txt")
    resolver = SmilesRecordResolver(heavy_3cut=True, max_mem=200_000)
    iso = IsomerStore(unmasked=True)
    cat = catalogue.Catalogue()
    n_iso = int(cat.n)
    ext_smis = cat.ext["smiles"].to_list()

    p_dir = (ROOT / "data/tmp/crossfit_20261212/panel_s2") if panel_dir is None else panel_dir
    sb = pl.read_parquet(p_dir / "staged_bags.parquet", columns=["molecule_id", "bag", "fold", "cell", "truth_row", "cluster"])
    sb_map = sb.filter(pl.col("fold") == int(held))
    mid_to_bag = dict(zip(sb_map["molecule_id"].to_list(), sb_map["bag"].to_list(), strict=True))
    mid_to_cell = dict(zip(sb_map["molecule_id"].to_list(), sb_map["cell"].to_list(), strict=True))
    mid_to_truth = dict(zip(sb_map["molecule_id"].to_list(), sb_map["truth_row"].to_list(), strict=True))
    mid_to_cluster = dict(zip(sb_map["molecule_id"].to_list(), sb_map["cluster"].to_list(), strict=True))

    df = pl.read_parquet(raw_top_path)

    def _rows_to_smiles(rows: np.ndarray) -> list[str]:
        out = [""] * len(rows)
        iso_mask = rows < n_iso
        if iso_mask.any():
            iso_pos = np.flatnonzero(iso_mask)
            iso_smis = iso.smiles(rows[iso_pos])
            for p_i, s_i in zip(iso_pos.tolist(), iso_smis, strict=True):
                out[p_i] = s_i
        if (~iso_mask).any():
            for p_i in np.flatnonzero(~iso_mask).tolist():
                out[p_i] = ext_smis[int(rows[p_i]) - n_iso]
        return out

    t_res = time.monotonic()
    uniq_rows = df["row"].unique().to_numpy().astype(np.int64)
    uniq_row_smis = _rows_to_smiles(uniq_rows)
    uniq_row_recs = resolver.resolve(uniq_row_smis)
    row_to_smi = dict(zip(uniq_rows.tolist(), uniq_row_smis, strict=True))
    row_to_rec = dict(zip(uniq_rows.tolist(), uniq_row_recs, strict=True))
    print(f"resolved {len(uniq_rows)} unique panel rows in {time.monotonic()-t_res:.1f}s", flush=True)

    mids_order: list[str] = []
    bag_scans: list[np.ndarray] = []
    cand_recs: list[list[MolRecord]] = []
    cand_smis: list[list[str]] = []
    part_frames: list[pl.DataFrame] = []

    for (mid_str,), part in df.group_by(["molecule_id"], maintain_order=True):
        b = mid_to_bag.get(mid_str)
        if b is None:
            continue
        sids = fold.bag_scans[int(b)]
        if len(sids) == 0:
            continue
        rows_l = part["row"].to_numpy().astype(np.int64).tolist()
        smis = [row_to_smi[r] for r in rows_l]
        recs = [row_to_rec[r] for r in rows_l]
        mids_order.append(str(mid_str))
        bag_scans.append(sids)
        cand_recs.append(recs)
        cand_smis.append(smis)
        part_frames.append(part)

    an_idx = None
    an_lookup = None
    an_gpu_tbls = None
    if use_bilateral and model.cfg.bilat_analog:
        an_path = analog_index_path if analog_index_path is not None else (ROOT / f"data/tmp/isophys_analog_idx_f{held}_s2_v1.npz")
        if an_path.is_file():
            an_idx = AnalogIndex.load(an_path)
            an_lookup, an_gpu_tbls = _prepare_eval_analog_lookup(an_idx, cand_smis, device)

    t_sc = time.monotonic()
    real_res = score_bags_candidates(
        model,
        spectra,
        bag_scans,
        cand_recs,
        device,
        use_bilateral=use_bilateral,
        tta_ppm_grid=tta_ppm_grid,
        tta_ce_grid=tta_ce_grid,
        cand_smiles_list=cand_smis,
        analog_index=an_idx,
        analog_lookup=an_lookup,
        analog_gpu_tables=an_gpu_tbls,
    )
    print(f"scored {len(mids_order)} panel raw_top bags in {time.monotonic()-t_sc:.1f}s", flush=True)

    scored_df = pl.concat(part_frames).with_columns(
        pl.Series("ll_gen", np.concatenate([r["ll_gen"] for r in real_res])),
        pl.Series("ll_obs", np.concatenate([r["ll_obs"] for r in real_res])),
        pl.Series("ll_miss", np.concatenate([r["ll_miss"] for r in real_res])),
        pl.Series("r_bilat", np.concatenate([r["r_bilat"] for r in real_res])),
        pl.Series("r_slate", np.concatenate([r["r_slate"] for r in real_res])),
        pl.Series("w_matched_frag", np.concatenate([r["w_matched_frag"] for r in real_res])),
        pl.Series("explained", np.concatenate([r["explained"] for r in real_res])),
        pl.Series("valid", np.concatenate([r["valid"] for r in real_res])),
        pl.Series("isophys_score", np.concatenate([r["score"] for r in real_res])),
    )
    if out_parquet is not None:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        scored_df.write_parquet(out_parquet)

    target_cells = ("present|np|timstof", "present|other|timstof", "present|np|orbitrap", "present|np|qtof")
    report: dict = {"checkpoint": str(ckpt_path), "raw_top": str(raw_top_path), "held": held, "bags": len(mids_order), "cells": {}}
    for cell in target_cells:
        idxs = [i for i, m in enumerate(mids_order) if mid_to_cell.get(m) == cell]
        if not idxs:
            continue
        cl_arr = np.asarray([int(mid_to_cluster[mids_order[i]]) for i in idxs], dtype=np.int64)
        arms_fn = {
            "inv_s1": lambda i: part_frames[i]["s1"].to_numpy().astype(np.float32),
            "inv_joint": lambda i: (part_frames[i]["s1"].to_numpy() + part_frames[i]["cross"].to_numpy()).astype(np.float32),
            "isophys_gen": lambda i: real_res[i]["ll_gen"],
            "isophys_score": lambda i: real_res[i]["score"],
            "fuse_1.0": lambda i: (part_frames[i]["s1"].to_numpy() + part_frames[i]["cross"].to_numpy() + real_res[i]["score"]).astype(np.float32),
            "fuse_2.0": lambda i: (part_frames[i]["s1"].to_numpy() + part_frames[i]["cross"].to_numpy() + 2.0 * real_res[i]["score"]).astype(np.float32),
            "fuse_3.0": lambda i: (part_frames[i]["s1"].to_numpy() + part_frames[i]["cross"].to_numpy() + 3.0 * real_res[i]["score"]).astype(np.float32),
            "fuse_4.0": lambda i: (part_frames[i]["s1"].to_numpy() + part_frames[i]["cross"].to_numpy() + 4.0 * real_res[i]["score"]).astype(np.float32),
        }
        cell_rep: dict = {"bags": len(idxs), "clusters": int(len(np.unique(cl_arr))), "arms": {}}
        for name, fn in arms_fn.items():
            rrs = []
            for i in idxs:
                tr = mid_to_truth.get(mids_order[i])
                rows_i = part_frames[i]["row"].to_numpy()
                t_mask = (rows_i == int(tr)) if tr is not None else np.zeros(len(rows_i), dtype=bool)
                if not bool(t_mask.any()):
                    rrs.append(0.0)
                    continue
                sc = fn(i)
                t_sc = float(sc[t_mask].max())
                other = sc[~t_mask]
                better = int((other > t_sc).sum())
                tied = int((other == t_sc).sum())
                rrs.append(float(expected_rr(np.array([better]), np.array([tied]))[0]))
            cell_rep["arms"][name] = _cluster_bootstrap(np.asarray(rrs), cl_arr)
        report["cells"][cell] = cell_rep
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--held", type=int, default=0)
    p.add_argument("--max-per-cell", type=int, default=200)
    p.add_argument("--panel-lists", type=Path, default=None)
    p.add_argument("--inverse-slates", type=Path, default=None)
    p.add_argument("--panel-raw-top", type=Path, default=None)
    p.add_argument("--out-parquet", type=Path, default=None)
    p.add_argument("--no-bilateral", action="store_true")
    p.add_argument("--tta-ppm", action="store_true")
    p.add_argument("--tta-ce", action="store_true")
    p.add_argument("--analog-index", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    tta_ppm = (-3.0, -1.5, 0.0, 1.5, 3.0) if args.tta_ppm else (0.0,)
    tta_ce = (-8.0, 0.0, 8.0) if args.tta_ce else (0.0,)
    if args.panel_raw_top is not None:
        rep = evaluate_panel_raw_top(
            args.ckpt,
            args.panel_raw_top,
            held=args.held,
            use_bilateral=not args.no_bilateral,
            out_parquet=args.out_parquet,
            tta_ppm_grid=tta_ppm,
            tta_ce_grid=tta_ce,
            analog_index_path=args.analog_index,
        )
    elif args.panel_lists is not None:
        rep = evaluate_forward_panel_s2(
            args.ckpt,
            args.panel_lists,
            held=args.held,
            use_bilateral=not args.no_bilateral,
            out_parquet=args.out_parquet,
            tta_ppm_grid=tta_ppm,
            tta_ce_grid=tta_ce,
            analog_index_path=args.analog_index,
        )
    elif args.inverse_slates is not None:
        rep = evaluate_inverse_slates(
            args.ckpt,
            args.inverse_slates,
            held=args.held,
            max_per_cell=args.max_per_cell,
            use_bilateral=not args.no_bilateral,
            out_parquet=args.out_parquet,
            tta_ppm_grid=tta_ppm,
            tta_ce_grid=tta_ce,
            analog_index_path=args.analog_index,
        )
    else:
        rep = evaluate_fold_neighbours_and_swapguard(
            args.ckpt,
            held=args.held,
            max_per_cell=args.max_per_cell,
            use_bilateral=not args.no_bilateral,
            tta_ppm_grid=tta_ppm,
            tta_ce_grid=tta_ce,
        )
    text = json.dumps(rep, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
