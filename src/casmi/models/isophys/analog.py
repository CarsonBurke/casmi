from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.core.cache import random_access
from casmi.core.chem import PROTON, _morgan_bits_chunk, normalize_adduct_alias
from casmi.core.molstore import MolRecord, MolStore, atom_features, bond_features
from casmi.core.runtime import mp_context_clean, shard_workers
from casmi.core.spectra import SpectrumStore
from casmi.core.structure.skeleton import skeleton_of
from casmi.models.forward.reference import wl_hashes
from casmi.pipeline.crossfit import ROOT

ANALOG_INDEX_SCHEMA = "isophys_analog_idx_v1"
ANALOG_NBR_SCHEMA = "isophys_analog_nbrs_v1"
REF_MAX_PEAKS = 64
N_PEAK_ANALOG_FEAT = 12
N_TMPL_FEAT = 12
WL_ANALOG_RADIUS = 2

_DENOISE_RING_MIN = 0.05
_DENOISE_RING_MAX = 0.55
_DENOISE_ABOVE_PMZ = 0.45
_DENOISE_C13 = 1.0033548


def hash_ik14_bytes(ik: bytes) -> np.uint64:
    if not ik:
        return np.uint64(0)
    d = hashlib.blake2b(ik, digest_size=8).digest()
    return np.uint64(int.from_bytes(d, "little", signed=False))


def denoise_keep_mask_abc_iso_np(
    mz: np.ndarray,
    it: np.ndarray,
    pmz: float,
    charge: int,
) -> np.ndarray:
    n = len(mz)
    if n <= 2:
        return np.ones(n, dtype=np.bool_)
    has_pmz = np.isfinite(pmz) and pmz > 0.0
    if has_pmz:
        delta = np.abs(mz - pmz)
        keep = ~((delta > _DENOISE_RING_MIN) & (delta < _DENOISE_RING_MAX))
        in_m1 = np.abs(mz - (pmz + _DENOISE_C13)) <= 0.035
        in_m2 = np.abs(mz - (pmz + 2.0 * _DENOISE_C13)) <= 0.045
        keep &= (mz <= pmz + _DENOISE_ABOVE_PMZ) | in_m1 | in_m2
    else:
        keep = np.ones(n, dtype=np.bool_)
    if abs(int(charge)) == 1:
        frac = mz - np.floor(mz)
        max_pos = 0.00112 * mz + 0.04
        max_neg = 0.00105 * mz + 0.04
        keep &= (frac <= max_pos) | (frac >= (1.0 - max_neg))
    if int(keep.sum()) >= 2:
        return keep
    return np.ones(n, dtype=np.bool_)


def denoise_peaks_abc_iso_np(
    mz: np.ndarray,
    it: np.ndarray,
    pmz: float,
    charge: int,
) -> tuple[np.ndarray, np.ndarray]:
    keep = denoise_keep_mask_abc_iso_np(mz, it, pmz, charge)
    if keep.all():
        return mz, it
    return mz[keep], it[keep]


@njit(cache=True, nogil=True)
def _popcount64_nb(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, nogil=True, parallel=True)
def topk_tanimoto_cpu(
    q_fps: np.ndarray,
    q_bits: np.ndarray,
    ref_fps: np.ndarray,
    ref_bits: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    nq = q_fps.shape[0]
    nr = ref_fps.shape[0]
    out_idx = np.full((nq, k), -1, dtype=np.int32)
    out_sim = np.zeros((nq, k), dtype=np.float32)
    if nr == 0 or nq == 0 or k <= 0:
        return out_idx, out_sim
    for i in prange(nq):
        qb = int(q_bits[i])
        if qb <= 0:
            continue
        top_i = np.full(k, -1, dtype=np.int32)
        top_s = np.zeros(k, dtype=np.float32)
        min_s = np.float32(0.0)
        min_p = 0
        for j in range(nr):
            rb = int(ref_bits[j])
            if rb <= 0:
                continue
            inter = np.int32(0)
            for w in range(32):
                inter += _popcount64_nb(q_fps[i, w] & ref_fps[j, w])
            if inter == 0:
                continue
            sim = np.float32(inter) / np.float32(qb + rb - inter)
            if sim > min_s:
                top_s[min_p] = sim
                top_i[min_p] = j
                min_s = top_s[0]
                min_p = 0
                for p in range(1, k):
                    if top_s[p] < min_s:
                        min_s = top_s[p]
                        min_p = p
        for a in range(k):
            for b in range(a + 1, k):
                if top_s[b] > top_s[a]:
                    ts, ti = top_s[a], top_i[a]
                    top_s[a], top_i[a] = top_s[b], top_i[b]
                    top_s[b], top_i[b] = ts, ti
        out_idx[i] = top_i
        out_sim[i] = top_s
    return out_idx, out_sim


def unpack_fp_u64_to_f16(fp_u64: np.ndarray, device: torch.device) -> torch.Tensor:
    u8 = np.ascontiguousarray(fp_u64).view(np.uint8)
    if device.type == "cuda":
        t_u8 = torch.from_numpy(u8).to(device=device, non_blocking=True)
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        return ((t_u8.unsqueeze(-1) >> shifts) & 1).to(torch.float16).reshape(fp_u64.shape[0], -1)
    bits = np.unpackbits(u8, axis=-1, bitorder="little")
    return torch.from_numpy(bits).to(device=device, dtype=torch.float16)


@torch.no_grad()
def topk_tanimoto_gpu(
    q_fps: np.ndarray,
    q_bits: np.ndarray,
    ref_fps: np.ndarray,
    ref_bits: np.ndarray,
    k: int,
    device: torch.device,
    chunk_q: int = 512,
    chunk_r: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    nq = q_fps.shape[0]
    nr = ref_fps.shape[0]
    out_idx = np.full((nq, k), -1, dtype=np.int32)
    out_sim = np.zeros((nq, k), dtype=np.float32)
    if nr == 0 or nq == 0 or k <= 0:
        return out_idx, out_sim
    k_eff = min(k, nr)
    step_r = max(1, int(chunk_r))
    if device.type == "cuda" and step_r == 32768 and torch.cuda.is_available():
        tot_mem = int(torch.cuda.get_device_properties(device).total_memory)
        if tot_mem >= 20 * 1024**3:
            step_r = 262144
    step_q = max(1, int(chunk_q))
    if nr <= step_r:
        r_mat = unpack_fp_u64_to_f16(ref_fps, device)
        r_b = torch.from_numpy(ref_bits.astype(np.float32, copy=False)).to(device, non_blocking=True)[None, :]
        r_zero = r_b <= 0.0
        for s in range(0, nq, step_q):
            e = min(s + step_q, nq)
            q_mat = unpack_fp_u64_to_f16(q_fps[s:e], device)
            q_b = torch.from_numpy(q_bits[s:e].astype(np.float32, copy=False)).to(device, non_blocking=True)[:, None]
            sim = (q_mat @ r_mat.T).float()
            denom = q_b + r_b
            denom.sub_(sim).clamp_(min=1.0)
            sim.div_(denom)
            sim.masked_fill_((q_b <= 0.0) | r_zero, 0.0)
            vals, idxs = torch.topk(sim, k_eff, dim=1, largest=True, sorted=True)
            idxs_i32 = torch.where(vals > 0.0, idxs.to(torch.int32), torch.full_like(idxs, -1, dtype=torch.int32))
            out_sim[s:e, :k_eff] = vals.cpu().numpy()
            out_idx[s:e, :k_eff] = idxs_i32.cpu().numpy()
            del q_mat, q_b, sim, denom, vals, idxs, idxs_i32
        del r_mat, r_b, r_zero
        return out_idx, out_sim
    best_vals = torch.zeros((nq, k_eff), device=device, dtype=torch.float32)
    best_idxs = torch.full((nq, k_eff), -1, device=device, dtype=torch.int32)
    for rs in range(0, nr, step_r):
        re = min(rs + step_r, nr)
        k_c = min(k_eff, re - rs)
        r_mat = unpack_fp_u64_to_f16(ref_fps[rs:re], device)
        r_b = torch.from_numpy(ref_bits[rs:re].astype(np.float32, copy=False)).to(device, non_blocking=True)[None, :]
        r_zero = r_b <= 0.0
        for qs in range(0, nq, step_q):
            qe = min(qs + step_q, nq)
            q_mat = unpack_fp_u64_to_f16(q_fps[qs:qe], device)
            q_b = torch.from_numpy(q_bits[qs:qe].astype(np.float32, copy=False)).to(device, non_blocking=True)[:, None]
            sim = (q_mat @ r_mat.T).float()
            denom = q_b + r_b
            denom.sub_(sim).clamp_(min=1.0)
            sim.div_(denom)
            sim.masked_fill_((q_b <= 0.0) | r_zero, 0.0)
            c_vals, c_idxs = torch.topk(sim, k_c, dim=1, largest=True, sorted=True)
            c_idxs_i32 = torch.where(
                c_vals > 0.0,
                c_idxs.to(torch.int32) + rs,
                torch.full_like(c_idxs, -1, dtype=torch.int32),
            )
            if rs == 0:
                best_vals[qs:qe, :k_c] = c_vals
                best_idxs[qs:qe, :k_c] = c_idxs_i32
            else:
                m_vals = torch.cat((best_vals[qs:qe], c_vals), dim=1)
                m_idxs = torch.cat((best_idxs[qs:qe], c_idxs_i32), dim=1)
                t_vals, t_pos = torch.topk(m_vals, k_eff, dim=1, largest=True, sorted=True)
                best_vals[qs:qe] = t_vals
                best_idxs[qs:qe] = torch.gather(m_idxs, 1, t_pos)
            del q_mat, q_b, sim, denom, c_vals, c_idxs, c_idxs_i32
        del r_mat, r_b, r_zero
    out_sim[:, :k_eff] = best_vals.cpu().numpy()
    out_idx[:, :k_eff] = best_idxs.cpu().numpy()
    del best_vals, best_idxs
    return out_idx, out_sim


def _pack_morgan_bits_u64_little(idx: np.ndarray, lens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(lens)
    if n == 0:
        return np.zeros((0, 32), dtype=np.uint64), np.zeros(0, dtype=np.int16)
    bits_arr = np.zeros((n, 2048), dtype=np.uint8)
    if len(idx) > 0:
        bits_arr[np.repeat(np.arange(n, dtype=np.int64), lens), idx] = 1
    fps = np.ascontiguousarray(np.packbits(bits_arr, axis=1, bitorder="little").view(np.uint64))
    return fps, lens.astype(np.int16, copy=False)


def _smiles_to_fp_u64_serial(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_list)
    fps = np.zeros((n, 32), dtype=np.uint64)
    bits = np.zeros(n, dtype=np.int16)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        arr = gen.GetFingerprintAsNumPy(mol)
        cnt = int(arr.sum())
        if cnt:
            fps[i] = np.packbits(arr, bitorder="little").view(np.uint64)
            bits[i] = cnt
    return fps, bits


def smiles_to_fp_u64(
    smiles_list: list[str],
    *,
    workers: int | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, 32), dtype=np.uint64), np.zeros(0, dtype=np.int16)
    if n < 512:
        return _smiles_to_fp_u64_serial(smiles_list)
    eff_w = shard_workers(4) if workers is None else max(1, int(workers))
    if executor is None and eff_w <= 1:
        return _smiles_to_fp_u64_serial(smiles_list)
    n_w = max(2, eff_w)
    chunk = max(128, min(1024, (n + n_w * 4 - 1) // (n_w * 4)))
    chunks = [smiles_list[i : i + chunk] for i in range(0, n, chunk)]
    if len(chunks) <= 1:
        return _smiles_to_fp_u64_serial(smiles_list)
    if executor is not None:
        parts = list(executor.map(_morgan_bits_chunk, chunks))
    else:
        with ProcessPoolExecutor(
            max_workers=min(eff_w, len(chunks)),
            mp_context=mp_context_clean(),
        ) as ex:
            parts = list(ex.map(_morgan_bits_chunk, chunks))
    fps_parts: list[np.ndarray] = []
    bits_parts: list[np.ndarray] = []
    for idx_p, _, lens_p in parts:
        fp_p, b_p = _pack_morgan_bits_u64_little(idx_p, lens_p)
        fps_parts.append(fp_p)
        bits_parts.append(b_p)
    return np.concatenate(fps_parts, axis=0), np.concatenate(bits_parts, axis=0)


@njit(cache=True, nogil=True)
def wl2_atom_hashes_from_record(atom_feat: np.ndarray, bonds: np.ndarray, bond_type: np.ndarray) -> np.ndarray:
    if atom_feat.shape[0] == 0:
        return np.zeros(0, dtype=np.uint64)
    h = wl_hashes(atom_feat, bonds, bond_type, WL_ANALOG_RADIUS)
    return h[:, WL_ANALOG_RADIUS]


@njit(cache=True, nogil=True)
def unmapped_atom_mask_from_wl2(
    cand_wl2: np.ndarray,
    ref_wl2_sorted: np.ndarray,
) -> tuple[np.int64, np.int64, np.int16]:
    n = len(cand_wl2)
    nr = len(ref_wl2_sorted)
    if n == 0 or nr == 0:
        return np.int64(0), np.int64(0), np.int16(0)
    lo = np.uint64(0)
    hi = np.uint64(0)
    cnt = np.int16(0)
    lim = min(n, 128)
    for i in range(lim):
        v = cand_wl2[i]
        pos = np.searchsorted(ref_wl2_sorted, v)
        if pos >= nr or ref_wl2_sorted[pos] != v:
            if i < 64:
                lo |= np.uint64(1) << np.uint64(i)
            else:
                hi |= np.uint64(1) << np.uint64(i - 64)
            cnt += np.int16(1)
    return np.int64(lo), np.int64(hi), cnt


def _merge_ref_scans_raw(
    scans: list[tuple[np.ndarray, np.ndarray, float]],
    charge: int,
    max_peaks: int = REF_MAX_PEAKS,
    bin_da: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, float]:
    all_mz: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    pmzs: list[float] = []
    for mz_raw, it_raw, pmz in scans:
        mz = np.asarray(mz_raw, dtype=np.float64)
        it = np.asarray(it_raw, dtype=np.float32)
        if not (np.isfinite(pmz) and pmz > 0.0):
            continue
        pmzs.append(pmz)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0.0) & (mz > 1.0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        mz, it = denoise_peaks_abc_iso_np(mz, it, pmz, charge)
        frag = mz < (pmz - 1.6)
        mz, it = mz[frag], it[frag]
        if len(mz) == 0:
            continue
        if len(mz) > 128:
            top = np.argpartition(-it, 128)[:128]
            mz, it = mz[top], it[top]
        w = np.sqrt(it.astype(np.float64))
        s = float(w.sum())
        if s <= 1e-12:
            continue
        all_mz.append(mz)
        all_w.append(w / s)
    if not all_mz or not pmzs:
        return np.zeros(max_peaks, dtype=np.float32), np.zeros(max_peaks, dtype=np.float16), 0.0
    ref_pmz = float(np.median(pmzs))
    mz_cat = np.concatenate(all_mz)
    w_cat = np.concatenate(all_w)
    order = np.argsort(-w_cat)
    kept_mz = np.empty(max_peaks, dtype=np.float64)
    kept_w = np.empty(max_peaks, dtype=np.float64)
    nk = 0
    for idx in order:
        m = mz_cat[idx]
        w = w_cat[idx]
        merged = False
        for k in range(nk):
            if abs(m - kept_mz[k]) <= bin_da:
                kept_w[k] += w
                merged = True
                break
        if not merged and nk < max_peaks:
            kept_mz[nk] = m
            kept_w[nk] = w
            nk += 1
    if nk == 0:
        return np.zeros(max_peaks, dtype=np.float32), np.zeros(max_peaks, dtype=np.float16), ref_pmz
    kmz = kept_mz[:nk]
    kw = kept_w[:nk]
    so = np.argsort(kmz, kind="mergesort")
    kmz, kw = kmz[so], kw[so]
    norm = float(np.sqrt((kw * kw).sum()))
    if norm > 1e-12:
        kw = kw / norm
    out_mz = np.zeros(max_peaks, dtype=np.float32)
    out_w = np.zeros(max_peaks, dtype=np.float16)
    out_mz[:nk] = kmz.astype(np.float32)
    out_w[:nk] = kw.astype(np.float16)
    return out_mz, out_w, ref_pmz


def _merge_ref_scans(
    spectra: SpectrumStore,
    sids: list[int],
    charge: int,
    max_peaks: int = REF_MAX_PEAKS,
    bin_da: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, float]:
    scans = [(spectra.peaks(int(sid))[0], spectra.peaks(int(sid))[1], float(spectra.precursor_mz[int(sid)])) for sid in sids]
    return _merge_ref_scans_raw(scans, charge, max_peaks=max_peaks, bin_da=bin_da)


@dataclass
class AnalogIndex:
    schema: str
    mol_id: np.ndarray
    pol: np.ndarray
    adduct_id: np.ndarray
    pmz: np.ndarray
    mass: np.ndarray
    ik14_hash: np.ndarray
    cluster: np.ndarray
    skel: np.ndarray
    fp_u64: np.ndarray
    fp_bits: np.ndarray
    ref_mz: np.ndarray
    ref_w: np.ndarray
    wl2_hashes: np.ndarray
    wl2_off: np.ndarray
    pos_indices: np.ndarray
    neg_indices: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            schema=np.array(self.schema),
            mol_id=self.mol_id,
            pol=self.pol,
            adduct_id=self.adduct_id,
            pmz=self.pmz,
            mass=self.mass,
            ik14_hash=self.ik14_hash,
            cluster=self.cluster,
            skel=self.skel,
            fp_u64=self.fp_u64,
            fp_bits=self.fp_bits,
            ref_mz=self.ref_mz,
            ref_w=self.ref_w,
            wl2_hashes=self.wl2_hashes,
            wl2_off=self.wl2_off,
        )

    @classmethod
    def load(cls, path: Path) -> AnalogIndex:
        mm_dir = path.with_suffix(".mmap")
        if mm_dir.is_dir() and (mm_dir / "schema.txt").is_file():
            schema = (mm_dir / "schema.txt").read_text().strip()
            if schema != ANALOG_INDEX_SCHEMA:
                raise ValueError(f"AnalogIndex schema mismatch: {schema!r} != {ANALOG_INDEX_SCHEMA!r}")
            pol = np.load(mm_dir / "pol.npy", mmap_mode="r")
            idx_obj = cls(
                schema=schema,
                mol_id=np.load(mm_dir / "mol_id.npy", mmap_mode="r"),
                pol=pol,
                adduct_id=np.load(mm_dir / "adduct_id.npy", mmap_mode="r"),
                pmz=np.load(mm_dir / "pmz.npy", mmap_mode="r"),
                mass=np.load(mm_dir / "mass.npy", mmap_mode="r"),
                ik14_hash=np.load(mm_dir / "ik14_hash.npy", mmap_mode="r"),
                cluster=np.load(mm_dir / "cluster.npy", mmap_mode="r"),
                skel=np.load(mm_dir / "skel.npy", mmap_mode="r"),
                fp_u64=np.load(mm_dir / "fp_u64.npy", mmap_mode="r"),
                fp_bits=np.load(mm_dir / "fp_bits.npy", mmap_mode="r"),
                ref_mz=np.load(mm_dir / "ref_mz.npy", mmap_mode="r"),
                ref_w=np.load(mm_dir / "ref_w.npy", mmap_mode="r"),
                wl2_hashes=np.load(mm_dir / "wl2_hashes.npy", mmap_mode="r"),
                wl2_off=np.load(mm_dir / "wl2_off.npy", mmap_mode="r"),
                pos_indices=np.load(mm_dir / "pos_indices.npy", mmap_mode="r"),
                neg_indices=np.load(mm_dir / "neg_indices.npy", mmap_mode="r"),
            )
            for nm in (
                "mol_id", "pol", "adduct_id", "pmz", "mass", "ik14_hash", "cluster", "skel",
                "fp_u64", "fp_bits", "ref_mz", "ref_w", "wl2_hashes", "wl2_off", "pos_indices", "neg_indices",
            ):
                random_access(getattr(idx_obj, nm))
            return idx_obj
        d = np.load(path, allow_pickle=False)
        schema = str(d["schema"].item())
        if schema != ANALOG_INDEX_SCHEMA:
            raise ValueError(f"AnalogIndex schema mismatch: {schema!r} != {ANALOG_INDEX_SCHEMA!r}")
        pol = d["pol"].astype(np.int8)
        return cls(
            schema=schema,
            mol_id=d["mol_id"].astype(np.int64),
            pol=pol,
            adduct_id=d["adduct_id"].astype(np.int32),
            pmz=d["pmz"].astype(np.float64),
            mass=d["mass"].astype(np.float64),
            ik14_hash=d["ik14_hash"].astype(np.uint64),
            cluster=d["cluster"].astype(np.int64),
            skel=d["skel"].astype(np.uint64),
            fp_u64=d["fp_u64"].astype(np.uint64),
            fp_bits=d["fp_bits"].astype(np.int16),
            ref_mz=d["ref_mz"].astype(np.float32),
            ref_w=d["ref_w"].astype(np.float16),
            wl2_hashes=d["wl2_hashes"].astype(np.uint64),
            wl2_off=d["wl2_off"].astype(np.int64),
            pos_indices=np.flatnonzero(pol > 0).astype(np.int32),
            neg_indices=np.flatnonzero(pol < 0).astype(np.int32),
        )

    def ensure_mmap(self, path: Path, *, overwrite: bool = False) -> Path:
        mm_dir = path.with_suffix(".mmap")
        if not overwrite and mm_dir.is_dir() and (mm_dir / "schema.txt").is_file():
            return mm_dir
        tmp_dir = path.with_suffix(".mmap.tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "mol_id", "pol", "adduct_id", "pmz", "mass", "ik14_hash", "cluster", "skel",
            "fp_u64", "fp_bits", "ref_mz", "ref_w", "wl2_hashes", "wl2_off", "pos_indices", "neg_indices",
        ):
            np.save(tmp_dir / f"{name}.npy", np.asarray(getattr(self, name)))
        (tmp_dir / "schema.txt").write_text(self.schema + "\n")
        if mm_dir.exists():
            shutil.rmtree(mm_dir)
        tmp_dir.replace(mm_dir)
        return mm_dir

    def ref_wl2(self, ref_idx: int) -> np.ndarray:
        lo = int(self.wl2_off[ref_idx])
        hi = int(self.wl2_off[ref_idx + 1])
        return self.wl2_hashes[lo:hi]

    def to_gpu_tables(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "ref_mz": torch.from_numpy(self.ref_mz).to(device=device, dtype=torch.float32),
            "ref_w": torch.from_numpy(self.ref_w).to(device=device, dtype=torch.float16),
            "ref_pmz": torch.from_numpy(self.pmz).to(device=device, dtype=torch.float64),
            "ref_mass": torch.from_numpy(self.mass).to(device=device, dtype=torch.float64),
            "ref_adduct": torch.from_numpy(self.adduct_id).to(device=device, dtype=torch.int32),
            "ref_pol": torch.from_numpy(self.pol).to(device=device, dtype=torch.int8),
        }


def _featurise_ext_smiles_chunk(args: tuple[list[str], bool]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    smiles_chunk, fp_only = args
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_chunk)
    fps = np.zeros((n, 32), dtype=np.uint64)
    bits = np.zeros(n, dtype=np.int16)
    skels = np.zeros(n, dtype=np.uint64)
    wl2_list: list[np.ndarray] = []
    for i, smi in enumerate(smiles_chunk):
        if not smi:
            if not fp_only:
                wl2_list.append(np.zeros(0, dtype=np.uint64))
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            if not fp_only:
                wl2_list.append(np.zeros(0, dtype=np.uint64))
            continue
        arr = np.zeros((2048,), dtype=np.uint8)
        fp = gen.GetFingerprint(mol)
        on = list(fp.GetOnBits())
        if on:
            arr[on] = 1
            fps[i] = np.packbits(arr, bitorder="little").view(np.uint64)
            bits[i] = len(on)
        if not fp_only:
            try:
                skels[i] = np.uint64(int(skeleton_of(mol)) & ((1 << 64) - 1))
            except Exception:
                skels[i] = np.uint64(0)
            try:
                af = atom_features(mol)
                bonds, bf = bond_features(mol)
            except (KeyError, ValueError):
                wl2_list.append(np.zeros(0, dtype=np.uint64))
                continue
            if len(af) > 0:
                b_type = bf[:, 0].astype(np.int64) if len(bf) > 0 else np.zeros(0, dtype=np.int64)
                wl2_list.append(np.sort(wl2_atom_hashes_from_record(af, bonds.astype(np.int64), b_type)))
            else:
                wl2_list.append(np.zeros(0, dtype=np.uint64))
    return fps, bits, skels, wl2_list


def _featurise_ext_smiles(
    smiles_list: list[str],
    workers: int = 8,
    chunk: int = 2048,
    *,
    fp_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    if not smiles_list:
        return np.zeros((0, 32), dtype=np.uint64), np.zeros(0, dtype=np.int16), np.zeros(0, dtype=np.uint64), []
    chunks = [(smiles_list[i : i + chunk], fp_only) for i in range(0, len(smiles_list), chunk)]
    if workers < 2 or len(chunks) == 1:
        parts = [_featurise_ext_smiles_chunk(c) for c in chunks]
    else:
        with mp_context_clean().Pool(workers) as pool:
            parts = list(pool.map(_featurise_ext_smiles_chunk, chunks))
    fps = np.concatenate([p[0] for p in parts], axis=0)
    bits = np.concatenate([p[1] for p in parts], axis=0)
    skels = np.concatenate([p[2] for p in parts], axis=0)
    wl2: list[np.ndarray] = []
    if not fp_only:
        for p in parts:
            wl2.extend(p[3])
    return fps, bits, skels, wl2


def build_s2_analog_index(
    fold,
    out_path: Path,
    *,
    fit_only: bool = True,
    use_all_scans: bool = True,
    include_open_lib: bool = False,
    open_lib_dir: Path | None = None,
    extra_ms2_parquets: Sequence[Path | str] | None = None,
    workers: int = 8,
    tanimoto_cutoff: float = 0.65,
) -> AnalogIndex:
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    store = MolStore(ROOT / "data/molstore/corpus")
    ad_names = spectra.adducts.names
    ad_charge = spectra.adducts.charge
    pref_pos = {name: i for i, name in enumerate(("[M+H]+", "[M+Na]+", "[M+NH4]+"))}
    pref_neg = {name: i for i, name in enumerate(("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"))}

    by_mol_pol_ad: dict[tuple[int, int, int], list[int]] = {}
    mol_mass_map: dict[int, float] = {}
    mol_cl_map: dict[int, int] = {}

    bag_list = fold.fit_bags if fit_only else np.arange(len(fold.bag_mol), dtype=np.int64)
    for b in bag_list.tolist():
        mid = int(fold.bag_mol[b])
        if fit_only and not fold.fit_mol_mask[mid]:
            continue
        scans = fold.bag_train_scans[b] if use_all_scans else fold.bag_scans[b]
        if len(scans) == 0:
            continue
        mol_mass_map[mid] = float(fold.bag_mass[b])
        mol_cl_map[mid] = int(fold.bag_cluster[b])
        for sid in scans.tolist():
            aid = int(spectra.adduct_id[sid])
            if aid < 0:
                continue
            ch = int(ad_charge[aid])
            if ch == 0:
                continue
            pol = 1 if ch > 0 else -1
            by_mol_pol_ad.setdefault((mid, pol, aid), []).append(sid)

    best_ad: dict[tuple[int, int], tuple[int, list[int]]] = {}
    for (mid, pol, aid), sids in by_mol_pol_ad.items():
        pref = pref_pos if pol > 0 else pref_neg
        p_rank = pref.get(ad_names[aid], 99)
        key = (mid, pol)
        if key not in best_ad:
            best_ad[key] = (aid, sids)
        else:
            cur_aid, cur_sids = best_ad[key]
            cur_rank = pref.get(ad_names[cur_aid], 99)
            if (len(sids) > len(cur_sids)) or (len(sids) == len(cur_sids) and p_rank < cur_rank):
                best_ad[key] = (aid, sids)

    entries = sorted(best_ad.items())
    unique_mids = sorted({mid for (mid, _), _ in entries})
    mid_smiles = [fold.mol_smiles[m] for m in unique_mids]
    mid_fps, mid_bits = smiles_to_fp_u64(mid_smiles)
    mid_to_fp_pos = {m: i for i, m in enumerate(unique_mids)}
    mid_wl2: dict[int, np.ndarray] = {}
    for m in unique_mids:
        rec = store.record(m)
        if len(rec.atom_feat) > 0:
            w2 = wl2_atom_hashes_from_record(
                np.asarray(rec.atom_feat),
                np.asarray(rec.bonds, dtype=np.int64),
                np.asarray(rec.bond_feat[:, 0], dtype=np.int64),
            )
            mid_wl2[m] = np.sort(w2)
        else:
            mid_wl2[m] = np.zeros(0, dtype=np.uint64)

    ext_entries: list[tuple[tuple[int, int], tuple[int, list[int]]]] = []
    ext_spectra: SpectrumStore | None = None
    ext_info: dict[int, tuple[bytes, float, np.uint64, np.ndarray, int, np.ndarray]] = {}
    seen_ik_pol = {(bytes(fold.mol_ik14[mid]), pol) for (mid, pol), _ in entries}
    held_fps_cache: tuple[np.ndarray, np.ndarray] | None = None
    if include_open_lib:
        lib_root = open_lib_dir if open_lib_dir is not None else (ROOT / "data/library_open_v2")
        meta_j = json.loads((lib_root / "library.json").read_text())
        first_added_row = int(meta_j["first_added_row"])
        first_new_mol = int(meta_j["first_new_mol_id"])
        ext_spectra = SpectrumStore(lib_root / "spectra_store")
        if tuple(ext_spectra.adducts.names) != tuple(ad_names):
            raise ValueError("open_lib adducts do not match corpus adducts")
        ext_st = pl.read_parquet(lib_root / "structures.parquet", columns=["mol_id", "key", "smiles", "mass", "train_ik14s"]).sort("mol_id")
        ext_sq = pl.read_parquet(lib_root / "spectra.parquet", columns=["mol_id", "store_row", "ppm"])
        ext_sq = ext_sq.filter(
            (pl.col("store_row") >= first_added_row)
            & (pl.col("ppm").is_null() | (pl.col("ppm").abs() <= 12.0))
        )
        ext_by_mpa: dict[tuple[int, int, int], list[int]] = {}
        ext_aids = np.asarray(ext_spectra.adduct_id, dtype=np.int32)
        for mid_e, srow_e in zip(ext_sq["mol_id"].to_list(), ext_sq["store_row"].to_list(), strict=True):
            aid = int(ext_aids[int(srow_e)])
            if aid < 0:
                continue
            ch = int(ad_charge[aid])
            if ch == 0:
                continue
            pol = 1 if ch > 0 else -1
            ext_by_mpa.setdefault((int(mid_e), pol, aid), []).append(int(srow_e))

        ext_best: dict[tuple[int, int], tuple[int, list[int]]] = {}
        for (mid_e, pol, aid), sids in ext_by_mpa.items():
            pref = pref_pos if pol > 0 else pref_neg
            p_rank = pref.get(ad_names[aid], 99)
            k_mp = (mid_e, pol)
            if k_mp not in ext_best:
                ext_best[k_mp] = (aid, sids)
            else:
                cur_aid, cur_sids = ext_best[k_mp]
                cur_rank = pref.get(ad_names[cur_aid], 99)
                if (len(sids) > len(cur_sids)) or (len(sids) == len(cur_sids) and p_rank < cur_rank):
                    ext_best[k_mp] = (aid, sids)

        ext_mid_to_row = {int(m): i for i, m in enumerate(ext_st["mol_id"].to_list())}
        ext_keys_all = ext_st["key"].to_list()
        ext_smis_all = ext_st["smiles"].to_list()
        ext_mass_all = ext_st["mass"].to_numpy().astype(np.float64)
        ext_aliases_all = ext_st["train_ik14s"].to_list()
        held_ik = fold.held_ik14_set
        held_sk = fold.held_skel_set

        cand_mids_set: set[int] = set()
        kept_ext_pairs: list[tuple[tuple[int, int], tuple[int, list[int]]]] = []
        for (mid_e, pol), val in sorted(ext_best.items()):
            row_e = ext_mid_to_row.get(mid_e)
            if row_e is None:
                continue
            key_s = ext_keys_all[row_e]
            key_b = key_s.encode("ascii") if isinstance(key_s, str) else bytes(key_s or b"")
            if not key_b or (key_b, pol) in seen_ik_pol:
                continue
            if fit_only:
                if mid_e < first_new_mol and not fold.fit_mol_mask[mid_e]:
                    continue
                if key_b in held_ik:
                    continue
                als = ext_aliases_all[row_e]
                if als and any((a.encode("ascii") if isinstance(a, str) else bytes(a)) in held_ik for a in als if a):
                    continue
            kept_ext_pairs.append(((mid_e, pol), val))
            cand_mids_set.add(mid_e)

        ext_mids_uniq = sorted(cand_mids_set)
        ext_smis_uniq = [ext_smis_all[ext_mid_to_row[m]] or "" for m in ext_mids_uniq]
        ext_fps, ext_bits, ext_skels, ext_wl2 = _featurise_ext_smiles(ext_smis_uniq, workers=workers)

        ext_ok_mask = ext_bits > 0
        if fit_only and len(ext_mids_uniq) > 0:
            for idx_u, sk_val in enumerate(ext_skels.tolist()):
                if sk_val != 0 and int(sk_val) in held_sk:
                    ext_ok_mask[idx_u] = False
            held_mids = np.flatnonzero(fold.held_mol_mask)
            if len(held_mids) > 0 and ext_ok_mask.any():
                if held_fps_cache is None:
                    held_smis = [fold.mol_smiles[int(m)] for m in held_mids.tolist()]
                    held_fps_h, held_bits_h, _, _ = _featurise_ext_smiles(held_smis, workers=workers, fp_only=True)
                    held_fps_cache = (held_fps_h, held_bits_h)
                else:
                    held_fps_h, held_bits_h = held_fps_cache
                ok_idx = np.flatnonzero(ext_ok_mask)
                _, max_sim = topk_tanimoto_cpu(ext_fps[ok_idx], ext_bits[ok_idx], held_fps_h, held_bits_h, 1)
                bad_tan = max_sim[:, 0] >= float(tanimoto_cutoff)
                ext_ok_mask[ok_idx[bad_tan]] = False

        for idx_u, mid_e in enumerate(ext_mids_uniq):
            if not ext_ok_mask[idx_u]:
                continue
            row_e = ext_mid_to_row[mid_e]
            key_s = ext_keys_all[row_e]
            key_b = key_s.encode("ascii") if isinstance(key_s, str) else bytes(key_s or b"")
            ext_info[mid_e] = (
                key_b,
                float(ext_mass_all[row_e]),
                np.uint64(ext_skels[idx_u]),
                ext_fps[idx_u],
                int(ext_bits[idx_u]),
                ext_wl2[idx_u],
            )
        for (mid_e, pol), val in kept_ext_pairs:
            if mid_e in ext_info:
                key_b = ext_info[mid_e][0]
                if (key_b, pol) not in seen_ik_pol:
                    seen_ik_pol.add((key_b, pol))
                    ext_entries.append(((mid_e, pol), val))

    pq_entries: list[
        tuple[bytes, int, int, float, np.uint64, np.ndarray, int, np.ndarray, list[tuple[np.ndarray, np.ndarray, float]]]
    ] = []
    if extra_ms2_parquets:
        from casmi.pipeline.crossfit import c1_gate

        ad_name_to_id = {name: i for i, name in enumerate(ad_names)}
        held_ik_pq = fold.held_ik14_set if fit_only else set()
        held_sk_pq = fold.held_skel_set if fit_only else set()
        pq_by_kpa: dict[tuple[bytes, int, int], list[tuple[np.ndarray, np.ndarray, float]]] = {}
        pq_meta: dict[bytes, tuple[str, float]] = {}
        pq_banned: set[bytes] = set()
        for raw_pq in extra_ms2_parquets:
            pq_p = Path(raw_pq)
            if not pq_p.is_file():
                continue
            df_pq = pl.read_parquet(pq_p)
            cols_pq = set(df_pq.columns)
            if "high_res" in cols_pq:
                df_pq = df_pq.filter(pl.col("high_res").fill_null(False))
            if "admissible" in cols_pq:
                df_pq = df_pq.filter(pl.col("admissible").fill_null(False))
            if "ms_type" in cols_pq:
                df_pq = df_pq.filter(pl.col("ms_type") == "MS2")
            if df_pq.height == 0:
                continue
            mz_c = "ms2_mzs" if "ms2_mzs" in cols_pq else ("mzs" if "mzs" in cols_pq else None)
            in_c = (
                "ms2_normalized_intensities"
                if "ms2_normalized_intensities" in cols_pq
                else ("intensities" if "intensities" in cols_pq else None)
            )
            smi_c = "normalized_smiles" if "normalized_smiles" in cols_pq else ("smiles" if "smiles" in cols_pq else None)
            key_c = (
                "metric_key"
                if "metric_key" in cols_pq
                else ("inchikey14" if "inchikey14" in cols_pq else ("key" if "key" in cols_pq else ("inchikey" if "inchikey" in cols_pq else None)))
            )
            if not mz_c or not in_c or not smi_c or not key_c or "precursor_mz" not in cols_pq:
                continue
            mode_c = "ionization_mode" if "ionization_mode" in cols_pq else ("ion_mode" if "ion_mode" in cols_pq else ("mode" if "mode" in cols_pq else None))
            mass_c = "mass" if "mass" in cols_pq else ("exact_mass" if "exact_mass" in cols_pq else None)
            ik14_c = "inchikey14" if "inchikey14" in cols_pq else ("ik14" if "ik14" in cols_pq else None)
            keys_l = df_pq[key_c].cast(pl.String).fill_null("").to_list()
            ik14_l = df_pq[ik14_c].cast(pl.String).fill_null("").to_list() if ik14_c else [""] * df_pq.height
            raw_ik_l = df_pq["raw_ik14"].cast(pl.String).fill_null("").to_list() if "raw_ik14" in cols_pq else [""] * df_pq.height
            train_ik_l = df_pq["train_ik14s"].to_list() if "train_ik14s" in cols_pq else [None] * df_pq.height
            smis_l = df_pq[smi_c].cast(pl.String).fill_null("").to_list()
            adds_l = df_pq["adduct"].cast(pl.String).fill_null("").to_list() if "adduct" in cols_pq else [""] * df_pq.height
            modes_l = df_pq[mode_c].cast(pl.String).fill_null("").to_list() if mode_c else [""] * df_pq.height
            masses_l = df_pq[mass_c].cast(pl.Float64).fill_null(np.nan).to_list() if mass_c else [float("nan")] * df_pq.height
            pmzs_l = df_pq["precursor_mz"].cast(pl.Float64).fill_null(np.nan).to_list()
            mzs_l = df_pq[mz_c].to_list()
            ins_l = df_pq[in_c].to_list()
            dimer_l = (
                df_pq["is_dimer"].cast(pl.Boolean, strict=False).fill_null(False).to_list()
                if "is_dimer" in cols_pq
                else [False] * df_pq.height
            )
            for r_i in range(df_pq.height):
                smi_s = smis_l[r_i]
                if not smi_s:
                    continue
                k_raw = keys_l[r_i] or ik14_l[r_i]
                if not k_raw:
                    continue
                k_s = k_raw[:14] if len(k_raw) > 14 else k_raw
                key_b = k_s.encode("ascii", errors="ignore")
                if not key_b or key_b in pq_banned:
                    continue
                pol = int(c1_gate.polarity_code(modes_l[r_i], adds_l[r_i]))
                if pol == 0 or (key_b, pol) in seen_ik_pol:
                    continue
                if fit_only:
                    leak = key_b in held_ik_pq
                    if not leak and ik14_l[r_i]:
                        leak = ik14_l[r_i][:14].encode("ascii", errors="ignore") in held_ik_pq
                    if not leak and raw_ik_l[r_i]:
                        leak = raw_ik_l[r_i][:14].encode("ascii", errors="ignore") in held_ik_pq
                    if not leak and train_ik_l[r_i]:
                        for a_t in train_ik_l[r_i]:
                            if a_t and str(a_t).encode("ascii", errors="ignore") in held_ik_pq:
                                leak = True
                                break
                    if leak:
                        pq_banned.add(key_b)
                        continue
                mz_r = mzs_l[r_i]
                in_r = ins_l[r_i]
                if mz_r is None or in_r is None or len(mz_r) == 0 or len(mz_r) != len(in_r):
                    continue
                pmz_v = float(pmzs_l[r_i])
                if not (np.isfinite(pmz_v) and pmz_v > 0.0):
                    continue
                add_raw = adds_l[r_i]
                is_dim = bool(dimer_l[r_i]) or bool(c1_gate.is_dimer_adduct(add_raw))
                mass_v = float(masses_l[r_i])
                if not (np.isfinite(mass_v) and mass_v > 0.0):
                    mass_v = float(c1_gate.query_neutral_mass(pmz_v, add_raw, pol=pol))
                if not (np.isfinite(mass_v) and mass_v > 0.0):
                    continue
                if is_dim:
                    aid_r = -1
                    eff_pmz = mass_v + PROTON if pol > 0 else mass_v - PROTON
                else:
                    ad_norm = normalize_adduct_alias(add_raw)
                    aid_r = ad_name_to_id.get(ad_norm, -1)
                    eff_pmz = pmz_v
                pq_by_kpa.setdefault((key_b, pol, aid_r), []).append(
                    (np.asarray(mz_r, dtype=np.float64), np.asarray(in_r, dtype=np.float32), float(eff_pmz))
                )
                if key_b not in pq_meta:
                    pq_meta[key_b] = (smi_s, mass_v)

        pq_best: dict[tuple[bytes, int], tuple[int, list[tuple[np.ndarray, np.ndarray, float]]]] = {}
        for (key_b, pol, aid_r), scans_l in pq_by_kpa.items():
            if key_b in pq_banned or (key_b, pol) in seen_ik_pol:
                continue
            pref = pref_pos if pol > 0 else pref_neg
            p_rank = pref.get(ad_names[aid_r], 99) if aid_r >= 0 else 100
            k_kp = (key_b, pol)
            if k_kp not in pq_best:
                pq_best[k_kp] = (aid_r, scans_l)
            else:
                cur_aid, cur_scans = pq_best[k_kp]
                cur_rank = pref.get(ad_names[cur_aid], 99) if cur_aid >= 0 else 100
                cur_known = cur_aid >= 0
                new_known = aid_r >= 0
                if (new_known and not cur_known) or (
                    new_known == cur_known
                    and (
                        (len(scans_l) > len(cur_scans))
                        or (len(scans_l) == len(cur_scans) and p_rank < cur_rank)
                    )
                ):
                    pq_best[k_kp] = (aid_r, scans_l)

        pq_keys_uniq = sorted({k_b for (k_b, _) in pq_best})
        pq_smis_uniq = [pq_meta[k_b][0] for k_b in pq_keys_uniq]
        pq_fps, pq_bits, pq_skels, pq_wl2 = _featurise_ext_smiles(pq_smis_uniq, workers=workers)
        pq_ok_mask = pq_bits > 0
        if fit_only and len(pq_keys_uniq) > 0:
            for idx_u, sk_val in enumerate(pq_skels.tolist()):
                if sk_val != 0 and int(sk_val) in held_sk_pq:
                    pq_ok_mask[idx_u] = False
            held_mids = np.flatnonzero(fold.held_mol_mask)
            if len(held_mids) > 0 and pq_ok_mask.any():
                if held_fps_cache is None:
                    held_smis = [fold.mol_smiles[int(m)] for m in held_mids.tolist()]
                    held_fps_h, held_bits_h, _, _ = _featurise_ext_smiles(held_smis, workers=workers, fp_only=True)
                    held_fps_cache = (held_fps_h, held_bits_h)
                else:
                    held_fps_h, held_bits_h = held_fps_cache
                ok_idx = np.flatnonzero(pq_ok_mask)
                _, max_sim = topk_tanimoto_cpu(pq_fps[ok_idx], pq_bits[ok_idx], held_fps_h, held_bits_h, 1)
                bad_tan = max_sim[:, 0] >= float(tanimoto_cutoff)
                pq_ok_mask[ok_idx[bad_tan]] = False

        pq_feat_map: dict[bytes, tuple[float, np.uint64, np.ndarray, int, np.ndarray]] = {}
        for idx_u, key_b in enumerate(pq_keys_uniq):
            if not pq_ok_mask[idx_u]:
                continue
            pq_feat_map[key_b] = (
                pq_meta[key_b][1],
                np.uint64(pq_skels[idx_u]),
                pq_fps[idx_u],
                int(pq_bits[idx_u]),
                pq_wl2[idx_u],
            )
        for (key_b, pol), (aid_r, scans_l) in sorted(pq_best.items()):
            feat_t = pq_feat_map.get(key_b)
            if feat_t is None or (key_b, pol) in seen_ik_pol:
                continue
            seen_ik_pol.add((key_b, pol))
            mass_e, sk_e, fp_e, bits_e, w2_e = feat_t
            pq_entries.append((key_b, pol, aid_r, mass_e, sk_e, fp_e, bits_e, w2_e, scans_l))

    n_e = len(entries) + len(ext_entries) + len(pq_entries)
    mol_id = np.empty(n_e, dtype=np.int64)
    pol_arr = np.empty(n_e, dtype=np.int8)
    adduct_id = np.empty(n_e, dtype=np.int32)
    pmz_arr = np.empty(n_e, dtype=np.float64)
    mass_arr = np.empty(n_e, dtype=np.float64)
    ik14_arr = np.empty(n_e, dtype=np.uint64)
    cl_arr = np.empty(n_e, dtype=np.int64)
    skel_arr = np.empty(n_e, dtype=np.uint64)
    fp_u64 = np.empty((n_e, 32), dtype=np.uint64)
    fp_bits = np.empty(n_e, dtype=np.int16)
    ref_mz = np.zeros((n_e, REF_MAX_PEAKS), dtype=np.float32)
    ref_w = np.zeros((n_e, REF_MAX_PEAKS), dtype=np.float16)
    wl2_list: list[np.ndarray] = []
    wl2_off = np.zeros(n_e + 1, dtype=np.int64)

    kept = 0
    for (mid, pol), (aid, sids) in entries:
        fp_pos = mid_to_fp_pos[mid]
        if int(mid_bits[fp_pos]) <= 0:
            continue
        rmz, rw, rpmz = _merge_ref_scans(spectra, sids, pol, max_peaks=REF_MAX_PEAKS)
        if rpmz <= 0.0 or float(rw.sum()) <= 0.0:
            continue
        mol_id[kept] = mid
        pol_arr[kept] = pol
        adduct_id[kept] = aid
        pmz_arr[kept] = rpmz
        mass_arr[kept] = mol_mass_map[mid]
        ik14_arr[kept] = hash_ik14_bytes(fold.mol_ik14[mid])
        cl_arr[kept] = mol_cl_map[mid]
        skel_arr[kept] = np.uint64(int(fold.mol_skel[mid]) & ((1 << 64) - 1))
        fp_u64[kept] = mid_fps[fp_pos]
        fp_bits[kept] = mid_bits[fp_pos]
        ref_mz[kept] = rmz
        ref_w[kept] = rw
        w2 = mid_wl2[mid]
        wl2_list.append(w2)
        wl2_off[kept + 1] = wl2_off[kept] + len(w2)
        kept += 1

    if ext_entries and ext_spectra is not None:
        for (mid_e, pol), (aid, sids) in ext_entries:
            key_b, mass_e, sk_e, fp_e, bits_e, w2_e = ext_info[mid_e]
            rmz, rw, rpmz = _merge_ref_scans(ext_spectra, sids, pol, max_peaks=REF_MAX_PEAKS)
            if rpmz <= 0.0 or float(rw.sum()) <= 0.0:
                continue
            mol_id[kept] = -(1 + mid_e)
            pol_arr[kept] = pol
            adduct_id[kept] = aid
            pmz_arr[kept] = rpmz
            mass_arr[kept] = mass_e
            ik14_arr[kept] = hash_ik14_bytes(key_b)
            cl_arr[kept] = -(1 + mid_e)
            skel_arr[kept] = sk_e
            fp_u64[kept] = fp_e
            fp_bits[kept] = bits_e
            ref_mz[kept] = rmz
            ref_w[kept] = rw
            wl2_list.append(w2_e)
            wl2_off[kept + 1] = wl2_off[kept] + len(w2_e)
            kept += 1

    if pq_entries:
        pq_id_base = 10_000_000
        for seq_i, (key_b, pol, aid_r, mass_e, sk_e, fp_e, bits_e, w2_e, scans_l) in enumerate(pq_entries):
            rmz, rw, rpmz = _merge_ref_scans_raw(scans_l, pol, max_peaks=REF_MAX_PEAKS)
            if rpmz <= 0.0 or float(rw.sum()) <= 0.0:
                continue
            neg_id = -(pq_id_base + seq_i)
            mol_id[kept] = neg_id
            pol_arr[kept] = pol
            adduct_id[kept] = aid_r
            pmz_arr[kept] = rpmz
            mass_arr[kept] = mass_e
            ik14_arr[kept] = hash_ik14_bytes(key_b)
            cl_arr[kept] = neg_id
            skel_arr[kept] = sk_e
            fp_u64[kept] = fp_e
            fp_bits[kept] = bits_e
            ref_mz[kept] = rmz
            ref_w[kept] = rw
            wl2_list.append(w2_e)
            wl2_off[kept + 1] = wl2_off[kept] + len(w2_e)
            kept += 1

    wl2_cat = np.concatenate(wl2_list) if wl2_list else np.zeros(0, dtype=np.uint64)
    idx = AnalogIndex(
        schema=ANALOG_INDEX_SCHEMA,
        mol_id=mol_id[:kept],
        pol=pol_arr[:kept],
        adduct_id=adduct_id[:kept],
        pmz=pmz_arr[:kept],
        mass=mass_arr[:kept],
        ik14_hash=ik14_arr[:kept],
        cluster=cl_arr[:kept],
        skel=skel_arr[:kept],
        fp_u64=fp_u64[:kept],
        fp_bits=fp_bits[:kept],
        ref_mz=ref_mz[:kept],
        ref_w=ref_w[:kept],
        wl2_hashes=wl2_cat,
        wl2_off=wl2_off[: kept + 1],
        pos_indices=np.flatnonzero(pol_arr[:kept] > 0).astype(np.int32),
        neg_indices=np.flatnonzero(pol_arr[:kept] < 0).astype(np.int32),
    )
    if out_path.suffix == ".mmap":
        idx.ensure_mmap(out_path, overwrite=True)
    else:
        idx.save(out_path)
    return idx


def retrieve_analogs_for_smiles(
    index: AnalogIndex,
    smiles_list: list[str],
    pol: int,
    *,
    k: int = 16,
    device: torch.device | None = None,
    cand_fps: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sub = index.pos_indices if pol > 0 else index.neg_indices
    if len(sub) == 0 or len(smiles_list) == 0:
        return np.full((len(smiles_list), k), -1, dtype=np.int32), np.zeros((len(smiles_list), k), dtype=np.float32)
    q_fps, q_bits = smiles_to_fp_u64(smiles_list) if cand_fps is None else cand_fps
    r_fps = index.fp_u64[sub]
    r_bits = index.fp_bits[sub]
    if device is not None and device.type == "cuda":
        loc_idx, sim = topk_tanimoto_gpu(q_fps, q_bits, r_fps, r_bits, k, device)
    else:
        loc_idx, sim = topk_tanimoto_cpu(q_fps, q_bits, r_fps, r_bits, k)
    glob_idx = np.where(loc_idx >= 0, sub[np.maximum(loc_idx, 0)], -1).astype(np.int32)
    return glob_idx, sim


def select_clean_analogs_for_pair(
    index: AnalogIndex,
    nbr_idx: np.ndarray,
    nbr_sim: np.ndarray,
    cand_rec: MolRecord,
    *,
    m_tmpl: int = 8,
    excl_mol_id: int = -1,
    excl_ik14_hashes: set[int] | None = None,
    excl_cluster: int = -1,
    excl_skel: int = -1,
    max_tan: float = 1.0,
    cand_wl2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out_ref = np.full(m_tmpl, -1, dtype=np.int32)
    out_tan = np.zeros(m_tmpl, dtype=np.float32)
    out_ulo = np.zeros(m_tmpl, dtype=np.int64)
    out_uhi = np.zeros(m_tmpl, dtype=np.int64)
    out_nun = np.zeros(m_tmpl, dtype=np.int16)
    if max_tan <= 0.0 or len(nbr_idx) == 0:
        return out_ref, out_tan, out_ulo, out_uhi, out_nun

    if cand_wl2 is None:
        cand_wl2 = (
            wl2_atom_hashes_from_record(
                np.asarray(cand_rec.atom_feat),
                np.asarray(cand_rec.bonds, dtype=np.int64),
                np.asarray(cand_rec.bond_feat[:, 0], dtype=np.int64),
            )
            if len(cand_rec.atom_feat) > 0
            else np.zeros(0, dtype=np.uint64)
        )
    ex_sk = np.uint64(excl_skel & ((1 << 64) - 1)) if excl_skel > 0 else None
    used_mols: set[int] = set()
    pos = 0
    for j in range(len(nbr_idx)):
        r = int(nbr_idx[j])
        if r < 0:
            continue
        s = float(nbr_sim[j])
        if s <= 0.0 or s > max_tan:
            continue
        rm = int(index.mol_id[r])
        if rm in used_mols:
            continue
        if excl_mol_id >= 0 and rm == excl_mol_id:
            continue
        if excl_cluster >= 0 and int(index.cluster[r]) == excl_cluster:
            continue
        if ex_sk is not None and index.skel[r] == ex_sk:
            continue
        if excl_ik14_hashes is not None and int(index.ik14_hash[r]) in excl_ik14_hashes:
            continue
        used_mols.add(rm)
        out_ref[pos] = r
        out_tan[pos] = s
        if len(cand_wl2) > 0:
            ulo, uhi, nun = unmapped_atom_mask_from_wl2(cand_wl2, index.ref_wl2(r))
            out_ulo[pos] = ulo
            out_uhi[pos] = uhi
            out_nun[pos] = nun
        pos += 1
        if pos >= m_tmpl:
            break
    return out_ref, out_tan, out_ulo, out_uhi, out_nun


def select_dual_polarity_analogs(
    index: AnalogIndex,
    pos_idx: np.ndarray,
    pos_sim: np.ndarray,
    neg_idx: np.ndarray,
    neg_sim: np.ndarray,
    cand_rec: MolRecord,
    has_pos: bool,
    has_neg: bool,
    *,
    m_tmpl: int = 8,
    excl_mol_id: int = -1,
    excl_ik14_hashes: set[int] | None = None,
    excl_cluster: int = -1,
    excl_skel: int = -1,
    max_tan: float = 1.0,
    cand_wl2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cand_wl2 is None:
        cand_wl2 = (
            wl2_atom_hashes_from_record(
                np.asarray(cand_rec.atom_feat),
                np.asarray(cand_rec.bonds, dtype=np.int64),
                np.asarray(cand_rec.bond_feat[:, 0], dtype=np.int64),
            )
            if len(cand_rec.atom_feat) > 0
            else np.zeros(0, dtype=np.uint64)
        )
    if has_pos and has_neg:
        m_pos = m_tmpl // 2
        m_neg = m_tmpl - m_pos
        r1, t1, u1, h1, n1 = select_clean_analogs_for_pair(
            index,
            pos_idx,
            pos_sim,
            cand_rec,
            m_tmpl=m_pos,
            excl_mol_id=excl_mol_id,
            excl_ik14_hashes=excl_ik14_hashes,
            excl_cluster=excl_cluster,
            excl_skel=excl_skel,
            max_tan=max_tan,
            cand_wl2=cand_wl2,
        )
        r2, t2, u2, h2, n2 = select_clean_analogs_for_pair(
            index,
            neg_idx,
            neg_sim,
            cand_rec,
            m_tmpl=m_neg,
            excl_mol_id=excl_mol_id,
            excl_ik14_hashes=excl_ik14_hashes,
            excl_cluster=excl_cluster,
            excl_skel=excl_skel,
            max_tan=max_tan,
            cand_wl2=cand_wl2,
        )
        return (
            np.concatenate((r1, r2)),
            np.concatenate((t1, t2)),
            np.concatenate((u1, u2)),
            np.concatenate((h1, h2)),
            np.concatenate((n1, n2)),
        )
    if has_neg and not has_pos:
        return select_clean_analogs_for_pair(
            index,
            neg_idx,
            neg_sim,
            cand_rec,
            m_tmpl=m_tmpl,
            excl_mol_id=excl_mol_id,
            excl_ik14_hashes=excl_ik14_hashes,
            excl_cluster=excl_cluster,
            excl_skel=excl_skel,
            max_tan=max_tan,
            cand_wl2=cand_wl2,
        )
    return select_clean_analogs_for_pair(
        index,
        pos_idx,
        pos_sim,
        cand_rec,
        m_tmpl=m_tmpl,
        excl_mol_id=excl_mol_id,
        excl_ik14_hashes=excl_ik14_hashes,
        excl_cluster=excl_cluster,
        excl_skel=excl_skel,
        max_tan=max_tan,
        cand_wl2=cand_wl2,
    )


@dataclass
class AnalogNeighborCache:
    schema: str
    pos_idx: np.ndarray
    pos_sim: np.ndarray
    neg_idx: np.ndarray
    neg_sim: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            schema=np.array(self.schema),
            pos_idx=self.pos_idx,
            pos_sim=self.pos_sim,
            neg_idx=self.neg_idx,
            neg_sim=self.neg_sim,
        )

    @classmethod
    def load(cls, path: Path) -> AnalogNeighborCache:
        mm_dir = path.with_suffix(".mmap")
        if mm_dir.is_dir() and (mm_dir / "schema.txt").is_file():
            schema = (mm_dir / "schema.txt").read_text().strip()
            if schema != ANALOG_NBR_SCHEMA:
                raise ValueError(f"AnalogNeighborCache schema mismatch: {schema!r} != {ANALOG_NBR_SCHEMA!r}")
            nbr_obj = cls(
                schema=schema,
                pos_idx=np.load(mm_dir / "pos_idx.npy", mmap_mode="r"),
                pos_sim=np.load(mm_dir / "pos_sim.npy", mmap_mode="r"),
                neg_idx=np.load(mm_dir / "neg_idx.npy", mmap_mode="r"),
                neg_sim=np.load(mm_dir / "neg_sim.npy", mmap_mode="r"),
            )
            for nm in ("pos_idx", "pos_sim", "neg_idx", "neg_sim"):
                random_access(getattr(nbr_obj, nm))
            return nbr_obj
        d = np.load(path, allow_pickle=False)
        schema = str(d["schema"].item())
        if schema != ANALOG_NBR_SCHEMA:
            raise ValueError(f"AnalogNeighborCache schema mismatch: {schema!r} != {ANALOG_NBR_SCHEMA!r}")
        return cls(
            schema=schema,
            pos_idx=d["pos_idx"].astype(np.int32),
            pos_sim=d["pos_sim"].astype(np.float16),
            neg_idx=d["neg_idx"].astype(np.int32),
            neg_sim=d["neg_sim"].astype(np.float16),
        )

    def ensure_mmap(self, path: Path) -> Path:
        mm_dir = path.with_suffix(".mmap")
        if mm_dir.is_dir() and (mm_dir / "schema.txt").is_file():
            return mm_dir
        tmp_dir = path.with_suffix(".mmap.tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for name in ("pos_idx", "pos_sim", "neg_idx", "neg_sim"):
            np.save(tmp_dir / f"{name}.npy", np.asarray(getattr(self, name)))
        (tmp_dir / "schema.txt").write_text(self.schema + "\n")
        tmp_dir.replace(mm_dir)
        return mm_dir


_BITREV_LUT = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)


def fp_u64_from_isomer_rows(iso_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from casmi.models.e2s.isomers import IsomerStore

    n = len(iso_rows)
    if n == 0:
        return np.zeros((0, 32), dtype=np.uint64), np.zeros(0, dtype=np.int16)
    iso = IsomerStore(unmasked=True)
    raw = np.ascontiguousarray(iso.fp[iso_rows], dtype=np.uint64)
    fps = np.ascontiguousarray(_BITREV_LUT[raw.view(np.uint8)]).view(np.uint64)
    bits = np.bitwise_count(fps).sum(axis=1, dtype=np.int16)
    return fps, bits


def subset_analog_index_by_fit_mask(
    src: AnalogIndex,
    fit_mol_mask: np.ndarray,
    out_path: Path,
) -> AnalogIndex:
    mid = np.asarray(src.mol_id, dtype=np.int64)
    n_m = len(fit_mol_mask)
    keep = (mid >= 0) & (mid < n_m) & fit_mol_mask[np.clip(mid, 0, max(n_m - 1, 0))]
    k_idx = np.flatnonzero(keep)
    wl2_off_src = np.asarray(src.wl2_off, dtype=np.int64)
    wl2_src = np.asarray(src.wl2_hashes, dtype=np.uint64)
    lens = wl2_off_src[k_idx + 1] - wl2_off_src[k_idx]
    wl2_off = np.zeros(len(k_idx) + 1, dtype=np.int64)
    np.cumsum(lens, out=wl2_off[1:])
    wl2_parts = [wl2_src[int(wl2_off_src[i]) : int(wl2_off_src[i + 1])] for i in k_idx.tolist()]
    wl2_hashes = np.concatenate(wl2_parts) if wl2_parts else np.zeros(0, dtype=np.uint64)
    pol = np.asarray(src.pol[k_idx], dtype=np.int8)
    idx_obj = AnalogIndex(
        schema=ANALOG_INDEX_SCHEMA,
        mol_id=mid[k_idx],
        pol=pol,
        adduct_id=np.asarray(src.adduct_id[k_idx], dtype=np.int32),
        pmz=np.asarray(src.pmz[k_idx], dtype=np.float64),
        mass=np.asarray(src.mass[k_idx], dtype=np.float64),
        ik14_hash=np.asarray(src.ik14_hash[k_idx], dtype=np.uint64),
        cluster=np.asarray(src.cluster[k_idx], dtype=np.int64),
        skel=np.asarray(src.skel[k_idx], dtype=np.uint64),
        fp_u64=np.asarray(src.fp_u64[k_idx], dtype=np.uint64),
        fp_bits=np.asarray(src.fp_bits[k_idx], dtype=np.int16),
        ref_mz=np.asarray(src.ref_mz[k_idx], dtype=np.float32),
        ref_w=np.asarray(src.ref_w[k_idx], dtype=np.float16),
        wl2_hashes=wl2_hashes,
        wl2_off=wl2_off,
        pos_indices=np.flatnonzero(pol == 1).astype(np.int32),
        neg_indices=np.flatnonzero(pol == -1).astype(np.int32),
    )
    idx_obj.save(out_path)
    return idx_obj


def build_neighbor_cache_for_smiles(
    index: AnalogIndex,
    smiles_list: list[str],
    out_path: Path,
    *,
    k: int = 24,
    device: torch.device | None = None,
    cand_fps: tuple[np.ndarray, np.ndarray] | None = None,
) -> AnalogNeighborCache:
    fps, bits = smiles_to_fp_u64(smiles_list) if cand_fps is None else cand_fps
    p_idx, p_sim = retrieve_analogs_for_smiles(index, smiles_list, 1, k=k, device=device, cand_fps=(fps, bits))
    n_idx, n_sim = retrieve_analogs_for_smiles(index, smiles_list, -1, k=k, device=device, cand_fps=(fps, bits))
    cache = AnalogNeighborCache(
        schema=ANALOG_NBR_SCHEMA,
        pos_idx=p_idx.astype(np.int32),
        pos_sim=p_sim.astype(np.float16),
        neg_idx=n_idx.astype(np.int32),
        neg_sim=n_sim.astype(np.float16),
    )
    cache.save(out_path)
    return cache


def popcount64_torch(x: torch.Tensor) -> torch.Tensor:
    m1 = 0x5555555555555555
    m2 = 0x3333333333333333
    m4 = 0x0F0F0F0F0F0F0F0F
    c = x - ((x >> 1) & m1)
    c = (c & m2) + ((c >> 2) & m2)
    c = (c + (c >> 4)) & m4
    c = c + (c >> 8)
    c = c + (c >> 16)
    c = (c + (c >> 32)) & 0x7F
    return c


def compute_analog_alignment_gpu(
    obs_mz: torch.Tensor,
    obs_w: torch.Tensor,
    obs_valid: torch.Tensor,
    obs_is_prec: torch.Tensor,
    obs_charge: torch.Tensor,
    obs_pmz: torch.Tensor,
    obs_adduct: torch.Tensor,
    obs_frag_lo: torch.Tensor,
    obs_frag_hi: torch.Tensor,
    obs_has_frag: torch.Tensor,
    cand_mass: torch.Tensor,
    tmpl_ref_idx: torch.Tensor,
    tmpl_tan: torch.Tensor,
    tmpl_unmap_lo: torch.Tensor,
    tmpl_unmap_hi: torch.Tensor,
    tmpl_n_unmap: torch.Tensor,
    gpu_tables: dict[str, torch.Tensor],
    *,
    tol_ppm: float = 20.0,
    tol_abs: float = 0.005,
    modcos_gate: float = 0.12,
    tan_floor: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = obs_mz.device
    B, P = obs_mz.shape
    M = tmpl_ref_idx.shape[1]

    ref_mz_tbl = gpu_tables["ref_mz"]
    ref_w_tbl = gpu_tables["ref_w"]
    ref_pmz_tbl = gpu_tables["ref_pmz"]
    ref_mass_tbl = gpu_tables["ref_mass"]
    ref_adduct_tbl = gpu_tables["ref_adduct"]
    ref_pol_tbl = gpu_tables["ref_pol"]

    t_ok = tmpl_ref_idx >= 0
    t_safe = tmpl_ref_idx.clamp(min=0).long()

    q_frag_ok = obs_valid & (obs_is_prec < 0.5) & (obs_mz < (obs_pmz - 1.6))
    qw = torch.where(q_frag_ok, obs_w.float(), torch.zeros_like(obs_w, dtype=torch.float32))
    qw_pos = torch.where(obs_charge.float() > 0.0, qw, torch.zeros_like(qw))
    qw_neg = torch.where(obs_charge.float() < 0.0, qw, torch.zeros_like(qw))
    qw_pos_l2 = qw_pos / torch.sqrt((qw_pos * qw_pos).sum(dim=1, keepdim=True).clamp(min=1e-12))
    qw_neg_l2 = qw_neg / torch.sqrt((qw_neg * qw_neg).sum(dim=1, keepdim=True).clamp(min=1e-12))

    mz_f = obs_mz.float()
    tol_p = torch.clamp(mz_f * (tol_ppm * 1e-6), min=tol_abs)

    unsh_max_w = torch.zeros((B, P), device=dev, dtype=torch.float32)
    unsh_tw = torch.zeros((B, P), device=dev, dtype=torch.float32)
    unsh_err = torch.zeros((B, P), device=dev, dtype=torch.float32)
    unsh_reg_ok = torch.zeros((B, P), device=dev, dtype=torch.float32)
    unsh_reg_bad = torch.zeros((B, P), device=dev, dtype=torch.float32)

    sh_max_w = torch.zeros((B, P), device=dev, dtype=torch.float32)
    sh_tw = torch.zeros((B, P), device=dev, dtype=torch.float32)
    sh_err = torch.zeros((B, P), device=dev, dtype=torch.float32)
    sh_reg_ok = torch.zeros((B, P), device=dev, dtype=torch.float32)
    sh_reg_bad = torch.zeros((B, P), device=dev, dtype=torch.float32)

    tmpl_feats: list[torch.Tensor] = []
    tmpl_actives: list[torch.Tensor] = []

    has_frag_f = obs_has_frag.float()

    for m in range(M):
        ridx = t_safe[:, m]
        m_ok = t_ok[:, m]
        tan_m = torch.where(m_ok, tmpl_tan[:, m].float(), torch.zeros((B,), device=dev, dtype=torch.float32))
        rmz = ref_mz_tbl[ridx]
        rw = ref_w_tbl[ridx].float()
        r_ok = (rw > 0.0) & m_ok[:, None]
        rpmz = ref_pmz_tbl[ridx]
        rmass = ref_mass_tbl[ridx]
        rad = ref_adduct_tbl[ridx]
        rpol = ref_pol_tbl[ridx].float()

        pol_match = ((obs_charge.float() * rpol[:, None]) > 0.0) & q_frag_ok & m_ok[:, None]

        diff_u = (mz_f[:, :, None] - rmz[:, None, :]).abs()
        hit_u = (diff_u <= tol_p[:, :, None]) & pol_match[:, :, None] & r_ok[:, None, :]
        w_u_mat = torch.where(hit_u, rw[:, None, :], torch.zeros_like(diff_u))
        best_wu, best_ju = w_u_mat.max(dim=-1)
        has_hu = best_wu > 0.0
        best_eu = diff_u.gather(-1, best_ju.unsqueeze(-1)).squeeze(-1)
        prec_u = torch.where(has_hu, torch.exp((-best_eu / tol_abs).clamp(min=-20.0)), torch.zeros_like(best_eu))

        same_ad = (obs_adduct >= 0) & (obs_adduct == rad[:, None])
        dm_same = (obs_pmz - rpmz[:, None]).float()
        dm_diff = (cand_mass - rmass).float()[:, None].expand(B, P)
        dm_use = torch.where(same_ad, dm_same, dm_diff)
        can_sh = dm_use.abs() >= 0.05
        mz_shifted = mz_f - dm_use
        diff_s = (mz_shifted[:, :, None] - rmz[:, None, :]).abs()
        hit_s = (diff_s <= tol_p[:, :, None]) & pol_match[:, :, None] & can_sh[:, :, None] & r_ok[:, None, :]
        w_s_mat = torch.where(hit_s, rw[:, None, :], torch.zeros_like(diff_s))
        best_ws, best_js = w_s_mat.max(dim=-1)
        has_hs = best_ws > 0.0
        best_es = diff_s.gather(-1, best_js.unsqueeze(-1)).squeeze(-1)

        can_sh2 = (~same_ad) & (dm_same.abs() >= 0.05) & ((dm_same - dm_diff).abs() >= 0.05)
        mz_sh2 = mz_f - dm_same
        diff_s2 = (mz_sh2[:, :, None] - rmz[:, None, :]).abs()
        hit_s2 = (diff_s2 <= tol_p[:, :, None]) & pol_match[:, :, None] & can_sh2[:, :, None] & r_ok[:, None, :]
        w_s2_mat = torch.where(hit_s2, rw[:, None, :], torch.zeros_like(diff_s2))
        best_ws2, best_js2 = w_s2_mat.max(dim=-1)
        best_es2 = diff_s2.gather(-1, best_js2.unsqueeze(-1)).squeeze(-1)
        use_s2 = best_ws2 > best_ws
        best_ws = torch.where(use_s2, best_ws2, best_ws)
        best_es = torch.where(use_s2, best_es2, best_es)
        has_hs = best_ws > 0.0
        prec_s = torch.where(has_hs, torch.exp((-best_es / tol_abs).clamp(min=-20.0)), torch.zeros_like(best_es))

        ulo = tmpl_unmap_lo[:, m : m + 1]
        uhi = tmpl_unmap_hi[:, m : m + 1]
        nun = tmpl_n_unmap[:, m : m + 1].float()
        has_unmap = (nun > 0.5).float() * has_frag_f
        ov_cnt = (
            popcount64_torch(obs_frag_lo & ulo) + popcount64_torch(obs_frag_hi & uhi)
        ).float()
        frac_unm = (ov_cnt / nun.clamp(min=1.0)).clamp(0.0, 1.0)

        reg_u_ok_m = best_wu * (1.0 - frac_unm) * has_unmap
        reg_u_bad_m = best_wu * frac_unm * has_unmap
        reg_s_ok_m = best_ws * frac_unm * has_unmap
        reg_s_bad_m = best_ws * (1.0 - frac_unm) * has_unmap

        qw_pol = torch.where(rpol[:, None] > 0.0, qw_pos_l2, qw_neg_l2)
        q_hit_u = qw_pol * best_wu
        q_hit_s = qw_pol * torch.where(has_hu, torch.zeros_like(best_ws), best_ws)
        mc_unsh = q_hit_u.sum(dim=1)
        mc_sh = q_hit_s.sum(dim=1)
        mc_tot = (mc_unsh + mc_sh).clamp(0.0, 1.0)
        n_hit = (has_hu | has_hs).float().sum(dim=1)

        t_act = m_ok & (mc_tot >= modcos_gate) & (n_hit >= 2.0)
        gate_m = torch.where(t_act, torch.relu(mc_tot - tan_floor) * tan_m, torch.zeros_like(mc_tot))

        unsh_max_w = torch.maximum(unsh_max_w, torch.where(t_act[:, None], best_wu, torch.zeros_like(best_wu)))
        unsh_tw = unsh_tw + best_wu * gate_m[:, None]
        unsh_err = torch.maximum(unsh_err, torch.where(t_act[:, None], prec_u, torch.zeros_like(prec_u)))
        unsh_reg_ok = unsh_reg_ok + reg_u_ok_m * gate_m[:, None]
        unsh_reg_bad = unsh_reg_bad + reg_u_bad_m * gate_m[:, None]

        sh_max_w = torch.maximum(sh_max_w, torch.where(t_act[:, None], best_ws, torch.zeros_like(best_ws)))
        sh_tw = sh_tw + best_ws * gate_m[:, None]
        sh_err = torch.maximum(sh_err, torch.where(t_act[:, None], prec_s, torch.zeros_like(prec_s)))
        sh_reg_ok = sh_reg_ok + reg_s_ok_m * gate_m[:, None]
        sh_reg_bad = sh_reg_bad + reg_s_bad_m * gate_m[:, None]

        q_w_tot = torch.where((obs_charge.float() * rpol[:, None]) > 0.0, qw, torch.zeros_like(qw)).sum(dim=1).clamp(
            min=1e-6
        )
        q_expl_u = torch.where(has_hu, qw, torch.zeros_like(qw)).sum(dim=1) / q_w_tot
        q_expl_s = torch.where(has_hs & (~has_hu), qw, torch.zeros_like(qw)).sum(dim=1) / q_w_tot
        r_hit_u = hit_u.any(dim=1)
        r_hit_s = (hit_s | hit_s2).any(dim=1) & (~r_hit_u)
        r_sum = rw.sum(dim=1).clamp(min=1e-6)
        r_expl_u = torch.where(r_hit_u, rw, torch.zeros_like(rw)).sum(dim=1) / r_sum
        r_expl_s = torch.where(r_hit_s, rw, torch.zeros_like(rw)).sum(dim=1) / r_sum

        reg_tot_w = ((reg_u_ok_m + reg_u_bad_m + reg_s_ok_m + reg_s_bad_m) * qw).sum(dim=1).clamp(min=1e-6)
        reg_ok_rate = ((reg_u_ok_m + reg_s_ok_m) * qw).sum(dim=1) / reg_tot_w
        reg_bad_rate = ((reg_u_bad_m + reg_s_bad_m) * qw).sum(dim=1) / reg_tot_w

        dm_abs = (cand_mass - rmass).abs().float()
        has_sh_m = (mc_sh > 0.01).float()
        dm_feat = torch.log1p(dm_abs) / 5.0 * has_sh_m

        tf = torch.stack(
            (
                gate_m,
                mc_tot,
                mc_unsh,
                mc_sh,
                q_expl_u,
                q_expl_s,
                r_expl_u,
                r_expl_s,
                reg_ok_rate,
                reg_bad_rate,
                dm_feat,
                torch.log1p(n_hit) / 4.0,
            ),
            dim=-1,
        )
        tf = torch.where(t_act[:, None], tf, torch.zeros_like(tf))
        tmpl_feats.append(tf)
        tmpl_actives.append(t_act)

    an_any = ((unsh_max_w > 0.0) | (sh_max_w > 0.0)).float()
    an_scalar = (unsh_tw + sh_tw + 0.5 * (unsh_reg_ok + sh_reg_ok - unsh_reg_bad - sh_reg_bad)).clamp(-5.0, 5.0)
    peak_an_feat = torch.stack(
        (
            unsh_max_w,
            unsh_tw.clamp(0.0, 5.0),
            unsh_err,
            unsh_reg_ok.clamp(0.0, 5.0),
            unsh_reg_bad.clamp(0.0, 5.0),
            sh_max_w,
            sh_tw.clamp(0.0, 5.0),
            sh_err,
            sh_reg_ok.clamp(0.0, 5.0),
            sh_reg_bad.clamp(0.0, 5.0),
            an_any,
            an_scalar,
        ),
        dim=-1,
    )
    tmpl_feat = torch.stack(tmpl_feats, dim=1)
    tmpl_active = torch.stack(tmpl_actives, dim=1)
    return peak_an_feat, tmpl_feat, tmpl_active, an_scalar


def main() -> None:
    from casmi.models.isophys.data import load_s2_fold

    p = argparse.ArgumentParser()
    p.add_argument("--held", type=int, default=0)
    p.add_argument("--all", action="store_true")
    p.add_argument("--include-open-lib", action="store_true")
    p.add_argument("--include-open-ext", action="store_true")
    p.add_argument("--extra-ms2-parquet", action="append", default=[])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tanimoto-cutoff", type=float, default=0.65)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    extra_pqs: list[Path] = [Path(x) for x in args.extra_ms2_parquet]
    if args.include_open_ext:
        for cand_p in (
            ROOT / "data/tmp/crossfit_20261212/open_ext_v4_ms2_hr.parquet",
            ROOT / "data/tmp/crossfit_20261212/open_ext_wave2_ms2_hr.parquet",
            ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet",
        ):
            if cand_p.is_file() and cand_p not in extra_pqs:
                extra_pqs.append(cand_p)

    fold = load_s2_fold(args.held, "np3_v4", filter_mass_ok=True)
    out_p = Path(args.out)
    idx = build_s2_analog_index(
        fold,
        out_p,
        fit_only=not args.all,
        use_all_scans=True,
        include_open_lib=args.include_open_lib,
        extra_ms2_parquets=extra_pqs or None,
        workers=args.workers,
        tanimoto_cutoff=args.tanimoto_cutoff,
    )
    if out_p.suffix != ".mmap":
        idx.ensure_mmap(out_p, overwrite=True)
    n_ext = int((idx.mol_id < 0).sum())
    n_ext_pos = int(((idx.mol_id < 0) & (idx.pol > 0)).sum())
    n_ext_neg = int(((idx.mol_id < 0) & (idx.pol < 0)).sum())
    print(
        f"built {out_p}: entries={len(idx.mol_id)} (pos={len(idx.pos_indices)}, neg={len(idx.neg_indices)}, ext={n_ext}, ext_pos={n_ext_pos}, ext_neg={n_ext_neg})",
        flush=True,
    )


if __name__ == "__main__":
    main()
