"""Train Conjugate-MS2 -> Free-Donor Cross-Modal Dual-Encoder Retriever on RTX 5090.

Architecture:
  - Left tower: `ConjugateSpecEncoder` (4L Pre-Norm PeakTransformer, d=256, P<=128 dual-pol peaks,
    3-query PMA producing L2-normalized `(z_whole, z_elec, z_nuc)`).
  - Right tower: `DonorMolEncoder` (3-block ResMLP over packed Morgan2-2048 + formula + mass +
    reactive role bitmask -> L2-normalized `256-d`).
  - Objective: Exact multi-positive deduplicated InfoNCE over the joint deduplicated batch pool
    `M U E U N U hard_same_formula_isomers` so `z_nuc` explicitly rejects the whole conjugate `M`,
    the tail `E`, AND same-formula isomers while matching the true free core/nucleophile `N` (and
    symmetrically for `z_elec -> E` and `z_whole -> M`).
  - Training mix: 50% real `library_open_v2` + 50% simulated `timsTOF` COCONUT+LOTUS (`distill`)
    with realistic sim-to-real mass jitter (`±5 ppm`), sparsity thresholding, peak dropout, and
    multi-scan bag sampling.
  - Checkpoint selection strictly on disjoint internal V4-clean validation split (ZERO outer peeking).

Run via `mlq submit --priority 2` + `scripts/host/gpuscope --mem 6G --vram 6`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import usage  # noqa: E402
from casmi.generate.donor_retriever import (  # noqa: E402
    ConjugateDonorRetriever,
    DonorRetrieverConfig,
    multi_positive_infonce,
)
from casmi.generate.modular_np import PROTON  # noqa: E402

DISTILL_DIR = DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean"


@njit(cache=False)
def _xorshift64(state: np.uint64) -> np.uint64:
    state ^= state >> np.uint64(12)
    state ^= state << np.uint64(25)
    state ^= state >> np.uint64(27)
    return state


@njit(cache=False)
def _rand_u01(state: np.uint64) -> tuple[float, np.uint64]:
    state = _xorshift64(state)
    u = float((state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u, state


@njit(cache=False)
def _rand_int(state: np.uint64, n: np.int64) -> tuple[np.int64, np.uint64]:
    state = _xorshift64(state)
    v = np.int64((state * np.uint64(2685821657736338717)) % np.uint64(n))
    return v, state


@njit(cache=False)
def _assemble_batch_numba(
    owner_indices: np.ndarray,
    owner_mol_id: np.ndarray,
    owner_source: np.ndarray,
    owner_src_idx: np.ndarray,
    owner_pair_off: np.ndarray,
    pair_e_id: np.ndarray,
    pair_n_id: np.ndarray,
    mols_mass: np.ndarray,
    mols_fgrp: np.ndarray,
    fgrp_off: np.ndarray,
    fgrp_mols: np.ndarray,
    real_scan_off: np.ndarray,
    real_s_mz: np.ndarray,
    real_s_int: np.ndarray,
    real_s_len: np.ndarray,
    real_s_pmz: np.ndarray,
    real_s_pol: np.ndarray,
    dist_top_mz: np.ndarray,
    dist_top_prob: np.ndarray,
    max_peaks: int,
    seed: np.uint64,
    is_train: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Assemble a full batch of conjugate spectra + targets + hard same-formula negatives (< 1 ms)."""
    b = len(owner_indices)
    p_mz = np.zeros((b, max_peaks), dtype=np.float32)
    p_nl = np.zeros((b, max_peaks), dtype=np.float32)
    p_int = np.zeros((b, max_peaks), dtype=np.float32)
    p_pol = np.zeros((b, max_peaks), dtype=np.int64)
    p_mask = np.zeros((b, max_peaks), dtype=np.bool_)
    nm_arr = np.zeros(b, dtype=np.float32)

    m_ids = np.empty(b, dtype=np.int32)
    e_ids = np.full(b, -1, dtype=np.int32)
    n_ids = np.full(b, -1, dtype=np.int32)
    hn_ids = np.full(b, -1, dtype=np.int32)
    he_ids = np.full(b, -1, dtype=np.int32)

    state = seed ^ np.uint64(0x9E3779B97F4A7C15)

    for i in range(b):
        oi = int(owner_indices[i])
        mid = int(owner_mol_id[oi])
        m_ids[i] = mid
        mass = float(mols_mass[mid])
        src = int(owner_source[oi])
        sidx = int(owner_src_idx[oi])

        # Select pair (e_id, n_id) if conjugate
        p0 = np.int64(owner_pair_off[oi])
        p1 = np.int64(owner_pair_off[oi + 1])
        if p1 > p0:
            if is_train:
                pk, state = _rand_int(state, p1 - p0)
            else:
                pk = np.int64(0)
            ei = np.int64(pair_e_id[p0 + pk])
            ni = np.int64(pair_n_id[p0 + pk])
            e_ids[i] = np.int32(ei)
            n_ids[i] = np.int32(ni)

            # Sample 1 hard same-formula isomer negative for N and 1 for E
            if is_train:
                fg_n = np.int64(mols_fgrp[ni])
                if fg_n >= 0:
                    lo_f, hi_f = np.int64(fgrp_off[fg_n]), np.int64(fgrp_off[fg_n + 1])
                    if hi_f - lo_f > 1:
                        r_f, state = _rand_int(state, hi_f - lo_f)
                        cand = np.int64(fgrp_mols[lo_f + r_f])
                        if cand == ni:
                            cand = np.int64(fgrp_mols[lo_f + ((r_f + np.int64(1)) % (hi_f - lo_f))])
                        if cand != ni and cand != mid:
                            hn_ids[i] = np.int32(cand)
                fg_e = np.int64(mols_fgrp[ei])
                if fg_e >= 0:
                    lo_f, hi_f = np.int64(fgrp_off[fg_e]), np.int64(fgrp_off[fg_e + 1])
                    if hi_f - lo_f > 1:
                        r_f, state = _rand_int(state, hi_f - lo_f)
                        cand = np.int64(fgrp_mols[lo_f + r_f])
                        if cand == ei:
                            cand = np.int64(fgrp_mols[lo_f + ((r_f + np.int64(1)) % (hi_f - lo_f))])
                        if cand != ei and cand != mid:
                            he_ids[i] = np.int32(cand)

        # Mass augmentation during training (15% drop mass token, else ±0.15 Da jitter)
        if is_train:
            u_m, state = _rand_u01(state)
            if u_m < 0.15:
                nm_arr[i] = 0.0
            else:
                u_j, state = _rand_u01(state)
                nm_arr[i] = max(0.0, mass + (u_j - 0.5) * 0.30)
        else:
            nm_arr[i] = mass

        # Peak extraction & augmentation
        pos = 0
        if src == 0:
            # Real library_open_v2 scans
            sc0 = np.int64(real_scan_off[sidx])
            sc1 = np.int64(real_scan_off[sidx + 1])
            n_sc = sc1 - sc0
            if n_sc <= 0:
                continue
            if is_train:
                u_n, state = _rand_u01(state)
                n_take = 1 if (n_sc == 1 or u_n < 0.35) else (2 if (n_sc == 2 or u_n < 0.75) else min(3, int(n_sc)))
                u_pw, state = _rand_u01(state)
                pwr = 0.75 + 0.50 * u_pw
                u_pm, state = _rand_u01(state)
                drop_prec = u_pm < 0.15
                start_off, state = _rand_int(state, n_sc)
            else:
                n_take = min(3, int(n_sc))
                pwr = 1.0
                drop_prec = False
                start_off = np.int64(0)

            cap_each = max_peaks // n_take
            for t in range(n_take):
                s_row = sc0 + ((start_off + np.int64(t)) % n_sc)
                slen = int(real_s_len[s_row])
                if slen <= 0:
                    continue
                pol = int(real_s_pol[s_row])
                pol_tok = 1 if pol > 0 else 2
                ref_pmz = mass + (PROTON if pol > 0 else -PROTON)
                if ref_pmz <= 0.0:
                    ref_pmz = float(real_s_pmz[s_row])
                take_k = slen if slen < cap_each else cap_each
                for j in range(take_k):
                    if pos >= max_peaks:
                        break
                    mz_v = float(real_s_mz[s_row, j])
                    int_v = float(real_s_int[s_row, j])
                    if is_train:
                        u_d, state = _rand_u01(state)
                        if u_d < 0.08:
                            continue
                    nl_v = ref_pmz - mz_v
                    if drop_prec and abs(nl_v) <= 1.5:
                        continue
                    if is_train:
                        int_v = int_v**pwr
                    p_mz[i, pos] = mz_v
                    p_nl[i, pos] = max(-1.0, min(2000.0, nl_v))
                    p_int[i, pos] = max(0.0, min(1.0, int_v))
                    p_pol[i, pos] = pol_tok
                    p_mask[i, pos] = True
                    pos += 1
        else:
            # Simulated timsTOF distill (6 channels: 0,1,2=pos 20/40/60eV, 3,4,5=neg 20/40/60eV)
            # dist_top_mz and dist_top_prob are pre-gathered per batch row `i` as float32!
            if is_train:
                u_mode, state = _rand_u01(state)
                # 50% pos-only, 25% neg-only, 25% dual-pol (matches real test distribution!)
                if u_mode < 0.50:
                    ch_list = np.array([0, 1, 2], dtype=np.int32)
                    n_ch = 3
                elif u_mode < 0.75:
                    ch_list = np.array([3, 4, 5], dtype=np.int32)
                    n_ch = 3
                else:
                    ch_list = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
                    n_ch = 6
                # Pick 1..3 channels randomly
                u_nc, state = _rand_u01(state)
                n_take = 1 if u_nc < 0.25 else (2 if u_nc < 0.65 else min(3, n_ch))
                u_th, state = _rand_u01(state)
                prob_thr = 0.002 + 0.023 * (u_th * u_th)  # bias toward 0.002..0.015 matching timsTOF
                u_pw, state = _rand_u01(state)
                pwr = 0.75 + 0.50 * u_pw
                u_pm, state = _rand_u01(state)
                drop_prec = u_pm < 0.15
                start_c, state = _rand_int(state, np.int64(n_ch))
            else:
                # Deterministic val: pos 20/40eV + neg 40eV
                ch_list = np.array([0, 1, 4], dtype=np.int32)
                n_ch = 3
                n_take = 3
                prob_thr = 0.006
                pwr = 1.0
                drop_prec = False
                start_c = np.int64(0)

            cap_each = max_peaks // n_take
            for t in range(n_take):
                ch = int(ch_list[int((start_c + np.int64(t)) % np.int64(n_ch))])
                pol_tok = 1 if ch < 3 else 2
                ref_pmz = mass + (PROTON if ch < 3 else -PROTON)
                # Normalize channel probabilities by channel max
                mx = 0.0
                for j in range(64):
                    pv = float(dist_top_prob[i, ch, j])
                    if pv > mx:
                        mx = pv
                if mx <= 1e-6:
                    continue
                added = 0
                for j in range(64):
                    if pos >= max_peaks or added >= cap_each:
                        break
                    pv = float(dist_top_prob[i, ch, j])
                    if pv < prob_thr:
                        continue
                    mz_v = float(dist_top_mz[i, ch, j])
                    if mz_v < 35.0:
                        continue
                    if is_train:
                        u_d, state = _rand_u01(state)
                        if u_d < 0.10:
                            continue
                        # Sim-to-real ±5 ppm mass jitter
                        u_mj, state = _rand_u01(state)
                        mz_v = mz_v * (1.0 + (u_mj - 0.5) * 1.2e-5)
                    nl_v = ref_pmz - mz_v
                    if drop_prec and abs(nl_v) <= 1.5:
                        continue
                    rel_v = (pv / mx) ** pwr
                    p_mz[i, pos] = mz_v
                    p_nl[i, pos] = max(-1.0, min(2000.0, nl_v))
                    p_int[i, pos] = max(0.0, min(1.0, rel_v))
                    p_pol[i, pos] = pol_tok
                    p_mask[i, pos] = True
                    pos += 1
                    added += 1

    return p_mz, p_nl, p_int, p_pol, p_mask, nm_arr, m_ids, e_ids, n_ids, hn_ids, he_ids


class RetrieverDataset:
    """In-memory / mmap dataset with O(1) formula-isomer hard-negative CSR and Numba batching."""

    def __init__(self, data_dir: Path, distill_dir: Path = DISTILL_DIR) -> None:
        d = Path(data_dir)
        self.mols_fp = np.load(d / "mols_fp.npy")
        self.mols_formula = np.load(d / "mols_formula.npy")
        self.mols_mass = np.load(d / "mols_mass.npy")
        self.mols_role = np.load(d / "mols_role.npy")
        self.mols_fgrp = np.load(d / "mols_fgrp.npy")

        self.real_scan_off = np.load(d / "real_owner_scan_off.npy")
        self.real_s_mz = np.load(d / "real_s_mz.npy")
        self.real_s_int = np.load(d / "real_s_int.npy").astype(np.float32)
        self.real_s_len = np.load(d / "real_s_len.npy")
        self.real_s_pmz = np.load(d / "real_s_pmz.npy")
        self.real_s_pol = np.load(d / "real_s_pol.npy")

        self.owner_mol_id = np.load(d / "owner_mol_id.npy")
        self.owner_source = np.load(d / "owner_source.npy")
        self.owner_src_idx = np.load(d / "owner_src_idx.npy")
        self.owner_weight = np.load(d / "owner_weight.npy")
        self.owner_is_conj = np.load(d / "owner_is_conj.npy")
        self.owner_is_val = np.load(d / "owner_is_val.npy")
        self.owner_pair_off = np.load(d / "owner_pair_off.npy")
        self.pair_e_id = np.load(d / "pair_e_id.npy")
        self.pair_n_id = np.load(d / "pair_n_id.npy")

        dist_mz_mmap = np.load(distill_dir / "top_mz.npy", mmap_mode="r")
        dist_pr_mmap = np.load(distill_dir / "top_prob.npy", mmap_mode="r")
        # Compactly preload ONLY the active distill owners into contiguous RAM (~520 MB)
        # to eliminate random mmap page faults (~80x faster batch assembly: 117ms -> ~1.5ms!).
        is_dist_owner = self.owner_source == 1
        active_d_rows = self.owner_src_idx[is_dist_owner]
        self.dist_top_mz = np.ascontiguousarray(dist_mz_mmap[active_d_rows])
        self.dist_top_prob_f16 = np.ascontiguousarray(dist_pr_mmap[active_d_rows])
        # Remap distill owners' `owner_src_idx` to dense 0..len(active_d_rows)-1
        self.owner_src_idx = self.owner_src_idx.copy()
        self.owner_src_idx[is_dist_owner] = np.arange(len(active_d_rows), dtype=np.int32)
        del dist_mz_mmap, dist_pr_mmap

        # Build CSR for formula groups (for O(1) hard same-formula isomer negative sampling)
        valid_fg = np.flatnonzero(self.mols_fgrp >= 0)
        fg_vals = self.mols_fgrp[valid_fg]
        order = np.argsort(fg_vals, kind="mergesort")
        self.fgrp_mols = valid_fg[order].astype(np.int32)
        n_fg = int(fg_vals.max()) + 1 if len(fg_vals) > 0 else 1
        counts = np.bincount(fg_vals, minlength=n_fg)
        self.fgrp_off = np.zeros(n_fg + 1, dtype=np.int64)
        np.cumsum(counts, out=self.fgrp_off[1:])

        # Separate real & distill training owner indices + sampling CDFs (50/50 real/distill mix!)
        train_mask = ~self.owner_is_val
        self.tr_real_idx = np.flatnonzero(train_mask & (self.owner_source == 0))
        self.tr_dist_idx = np.flatnonzero(train_mask & (self.owner_source == 1))
        w_r = self.owner_weight[self.tr_real_idx].astype(np.float64)
        w_d = self.owner_weight[self.tr_dist_idx].astype(np.float64)
        self.cdf_real = np.cumsum(w_r / w_r.sum())
        self.cdf_real[-1] = 1.0
        self.cdf_dist = np.cumsum(w_d / w_d.sum())
        self.cdf_dist[-1] = 1.0

        self.val_real_idx = np.flatnonzero(self.owner_is_val & (self.owner_source == 0) & self.owner_is_conj)
        self.val_dist_idx = np.flatnonzero(self.owner_is_val & (self.owner_source == 1) & self.owner_is_conj)

        # Validation donor candidate gallery: union of all unique E and N across dataset (~100k donors)
        all_donors = np.unique(np.concatenate([self.pair_e_id, self.pair_n_id]))
        self.val_gallery_mids = all_donors.astype(np.int32)

    def sample_train_batch(self, batch_size: int, max_peaks: int, step_seed: int, real_frac: float = 0.50) -> dict:
        rng = np.random.default_rng(step_seed)
        n_r = int(round(batch_size * real_frac))
        n_d = batch_size - n_r
        pick_r = self.tr_real_idx[np.searchsorted(self.cdf_real, rng.random(n_r), side="right").clip(0, len(self.tr_real_idx) - 1)]
        pick_d = self.tr_dist_idx[np.searchsorted(self.cdf_dist, rng.random(n_d), side="right").clip(0, len(self.tr_dist_idx) - 1)]
        owners = np.concatenate([pick_r, pick_d])
        return self._pack_owners(owners, max_peaks=max_peaks, seed=step_seed, is_train=True)

    def _pack_owners(self, owners: np.ndarray, *, max_peaks: int, seed: int, is_train: bool) -> dict:
        # Gather float32 distill spectra ONLY for distill owners in this batch (~400 KB)
        b_len = len(owners)
        d_mz_sub = np.zeros((b_len, 6, 64), dtype=np.float32)
        d_pr_sub = np.zeros((b_len, 6, 64), dtype=np.float32)
        is_d = self.owner_source[owners] == 1
        if np.any(is_d):
            d_pos = np.flatnonzero(is_d)
            d_mids = self.owner_src_idx[owners[d_pos]]
            d_mz_sub[d_pos] = self.dist_top_mz[d_mids]
            d_pr_sub[d_pos] = self.dist_top_prob_f16[d_mids].astype(np.float32)

        p_mz, p_nl, p_int, p_pol, p_mask, nm, m_ids, e_ids, n_ids, hn_ids, he_ids = _assemble_batch_numba(
            owners,
            self.owner_mol_id,
            self.owner_source,
            self.owner_src_idx,
            self.owner_pair_off,
            self.pair_e_id,
            self.pair_n_id,
            self.mols_mass,
            self.mols_fgrp,
            self.fgrp_off,
            self.fgrp_mols,
            self.real_scan_off,
            self.real_s_mz,
            self.real_s_int,
            self.real_s_len,
            self.real_s_pmz,
            self.real_s_pol,
            d_mz_sub,
            d_pr_sub,
            max_peaks,
            np.uint64(seed),
            is_train,
        )
        # Deduplicate all unique molecule IDs in this batch and pad to static `max_pool`
        # so `torch.compile` compiles ONCE with zero dynamic-shape recompiles!
        raw_pool = np.concatenate([m_ids, e_ids[e_ids >= 0], n_ids[n_ids >= 0], hn_ids[hn_ids >= 0], he_ids[he_ids >= 0]])
        uniq_ids = np.unique(raw_pool).astype(np.int32)
        max_pool = len(owners) * 5
        n_u = min(len(uniq_ids), max_pool)
        pool_ids = np.full(max_pool, -1, dtype=np.int32)
        pool_fp = np.zeros((max_pool, 256), dtype=np.uint8)
        pool_fv = np.zeros((max_pool, self.mols_formula.shape[1]), dtype=np.int16)
        pool_mass = np.zeros(max_pool, dtype=np.float32)
        pool_role = np.zeros(max_pool, dtype=np.int32)
        if n_u > 0:
            u_sel = uniq_ids[:n_u]
            pool_ids[:n_u] = u_sel
            pool_fp[:n_u] = self.mols_fp[u_sel]
            pool_fv[:n_u] = self.mols_formula[u_sel]
            pool_mass[:n_u] = self.mols_mass[u_sel]
            pool_role[:n_u] = self.mols_role[u_sel]
        return {
            "p_mz": p_mz,
            "p_nl": p_nl,
            "p_int": p_int,
            "p_pol": p_pol,
            "p_mask": p_mask,
            "nm": nm,
            "m_ids": m_ids,
            "e_ids": e_ids,
            "n_ids": n_ids,
            "pool_ids": pool_ids,
            "pool_fp": pool_fp,
            "pool_fv": pool_fv,
            "pool_mass": pool_mass,
            "pool_role": pool_role,
        }


@torch.inference_mode()
def evaluate_internal_val(
    model: ConjugateDonorRetriever,
    ds: RetrieverDataset,
    device: torch.device,
    *,
    max_peaks: int,
    max_val_per_src: int = 2000,
) -> dict[str, float]:
    """Evaluate exact free-donor Recall@1/@16/@32/@64 against the full ~100k+ donor gallery."""
    model.eval()
    gal_mids = ds.val_gallery_mids
    n_gal = len(gal_mids)
    mid_to_gpos = {int(m): i for i, m in enumerate(gal_mids.tolist())}

    # Encode entire validation donor gallery on GPU in FP16
    gal_emb = torch.empty((n_gal, model.cfg.d_model), dtype=torch.float16, device=device)
    bs_m = 4096
    for s in range(0, n_gal, bs_m):
        e = min(s + bs_m, n_gal)
        mids = gal_mids[s:e]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.mol_enc(
                torch.from_numpy(ds.mols_fp[mids]).to(device, non_blocking=True),
                torch.from_numpy(ds.mols_formula[mids]).to(device, non_blocking=True),
                torch.from_numpy(ds.mols_mass[mids]).to(device, non_blocking=True),
                torch.from_numpy(ds.mols_role[mids]).to(device, non_blocking=True),
            )
        gal_emb[s:e] = emb.to(torch.float16)

    metrics: dict[str, float] = {"n_gallery": float(n_gal)}
    for sname, o_idx in (("real", ds.val_real_idx[:max_val_per_src]), ("distill", ds.val_dist_idx[:max_val_per_src])):
        if len(o_idx) == 0:
            continue
        batch = ds._pack_owners(o_idx, max_peaks=max_peaks, seed=12345, is_train=False)
        n_q = len(o_idx)
        ze_all = torch.empty((n_q, model.cfg.d_model), dtype=torch.float16, device=device)
        zn_all = torch.empty((n_q, model.cfg.d_model), dtype=torch.float16, device=device)
        for s in range(0, n_q, 256):
            e = min(s + 256, n_q)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, ze, zn = model.spec_enc(
                    torch.from_numpy(batch["p_mz"][s:e]).to(device),
                    torch.from_numpy(batch["p_nl"][s:e]).to(device),
                    torch.from_numpy(batch["p_int"][s:e]).to(device),
                    torch.from_numpy(batch["p_pol"][s:e]).to(device),
                    torch.from_numpy(batch["p_mask"][s:e]).to(device),
                    torch.from_numpy(batch["nm"][s:e]).to(device),
                )
            ze_all[s:e] = ze.to(torch.float16)
            zn_all[s:e] = zn.to(torch.float16)

        for role_name, z_q, t_ids in (("nuc", zn_all, batch["n_ids"]), ("elec", ze_all, batch["e_ids"])):
            r1 = r16 = r32 = r64 = n_ok = 0
            for s in range(0, n_q, 256):
                e = min(s + 256, n_q)
                sims = (z_q[s:e] @ gal_emb.T).float()  # (b, n_gal)
                top64 = torch.topk(sims, k=min(64, n_gal), dim=-1).indices.cpu().numpy()
                for i in range(e - s):
                    tid = int(t_ids[s + i])
                    gpos = mid_to_gpos.get(tid, -1)
                    if gpos < 0:
                        continue
                    n_ok += 1
                    row_top = top64[i]
                    if row_top[0] == gpos:
                        r1 += 1
                    if gpos in row_top[:16]:
                        r16 += 1
                    if gpos in row_top[:32]:
                        r32 += 1
                    if gpos in row_top[:64]:
                        r64 += 1
            denom = max(n_ok, 1)
            metrics[f"{sname}_{role_name}_r1"] = round(r1 / denom, 4)
            metrics[f"{sname}_{role_name}_r16"] = round(r16 / denom, 4)
            metrics[f"{sname}_{role_name}_r32"] = round(r32 / denom, 4)
            metrics[f"{sname}_{role_name}_r64"] = round(r64 / denom, 4)

    metrics["select_score"] = round(
        0.45 * metrics.get("real_nuc_r32", 0.0)
        + 0.25 * metrics.get("distill_nuc_r32", 0.0)
        + 0.20 * metrics.get("real_elec_r32", 0.0)
        + 0.10 * metrics.get("distill_elec_r32", 0.0),
        5,
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_ROOT / "data/tmp/modular_np_v2_20261204/retriever_data")
    ap.add_argument("--out-dir", type=Path, default=DATA_ROOT / "runs/modular_np/donor_retriever_v1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--real-frac", type=float, default=0.50)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "DonorRetriever training must run on GPU!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(20261204)

    with usage.Scope() as scope:
        t0 = time.perf_counter()
        ds = RetrieverDataset(args.data_dir)
        print(
            f"[Data] loaded in {time.perf_counter() - t0:.1f}s | mols={len(ds.mols_mass):,} | "
            f"train real={len(ds.tr_real_idx):,} dist={len(ds.tr_dist_idx):,} | "
            f"val real={len(ds.val_real_idx):,} dist={len(ds.val_dist_idx):,} | "
            f"val_gallery={len(ds.val_gallery_mids):,}",
            flush=True,
        )

        cfg = DonorRetrieverConfig()
        model = ConjugateDonorRetriever(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[Model] ConjugateDonorRetriever params={n_params:,} ({n_params/1e6:.2f}M)", flush=True)

        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        train_model = torch.compile(model) if args.compile else model
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

        def _lr_at(step: int) -> float:
            if step < args.warmup_steps:
                return args.lr * float(step + 1) / float(max(args.warmup_steps, 1))
            prog = float(step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
            return args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

        # Prefetch thread running Numba batch assembler overlapped with GPU training
        q_batches: queue.Queue[dict | BaseException | None] = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _producer() -> None:
            try:
                for st in range(1, args.steps + 1):
                    if stop_ev.is_set():
                        break
                    b = ds.sample_train_batch(
                        args.batch_size, cfg.max_peaks, step_seed=20261204 + st, real_frac=args.real_frac
                    )
                    q_batches.put(b)
                q_batches.put(None)
            except BaseException as exc:  # pragma: no cover - fail fast instead of deadlocking
                q_batches.put(exc)

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()

        best_sel = -1.0
        history: list[dict] = []
        t_train = time.perf_counter()
        loss_ema = 0.0
        l_nuc_ema = 0.0
        l_elec_ema = 0.0
        l_whole_ema = 0.0

        try:
            for step in range(1, args.steps + 1):
                batch = q_batches.get()
                if isinstance(batch, BaseException):
                    raise batch
                if batch is None:
                    break
                lr = _lr_at(step - 1)
                for pg in opt.param_groups:
                    pg["lr"] = lr

                p_mz = torch.from_numpy(batch["p_mz"]).to(device, non_blocking=True)
                p_nl = torch.from_numpy(batch["p_nl"]).to(device, non_blocking=True)
                p_int = torch.from_numpy(batch["p_int"]).to(device, non_blocking=True)
                p_pol = torch.from_numpy(batch["p_pol"]).to(device, non_blocking=True)
                p_mask = torch.from_numpy(batch["p_mask"]).to(device, non_blocking=True)
                nm = torch.from_numpy(batch["nm"]).to(device, non_blocking=True)

                m_ids = torch.from_numpy(batch["m_ids"]).to(device, non_blocking=True)
                e_ids = torch.from_numpy(batch["e_ids"]).to(device, non_blocking=True)
                n_ids = torch.from_numpy(batch["n_ids"]).to(device, non_blocking=True)
                pool_ids = torch.from_numpy(batch["pool_ids"]).to(device, non_blocking=True)
                pool_fp = torch.from_numpy(batch["pool_fp"]).to(device, non_blocking=True)
                pool_fv = torch.from_numpy(batch["pool_fv"]).to(device, non_blocking=True)
                pool_mass = torch.from_numpy(batch["pool_mass"]).to(device, non_blocking=True)
                pool_role = torch.from_numpy(batch["pool_role"]).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                train_model.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_w, z_e, z_n = train_model.spec_enc(p_mz, p_nl, p_int, p_pol, p_mask, nm)
                    pool_m = train_model.mol_enc(pool_fp, pool_fv, pool_mass, pool_role)
                    scale = train_model.temperature_scale()

                    l_whole = multi_positive_infonce(z_w, m_ids, pool_m, pool_ids, scale)
                    l_elec = multi_positive_infonce(z_e, e_ids, pool_m, pool_ids, scale, valid_query_mask=(e_ids >= 0))
                    l_nuc = multi_positive_infonce(z_n, n_ids, pool_m, pool_ids, scale, valid_query_mask=(n_ids >= 0))
                    loss = l_nuc + l_elec + 0.35 * l_whole

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

                # EMA update
                decay = min(args.ema_decay, 1.0 - 1.0 / (step + 10.0))
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters(), strict=True):
                        p_ema.mul_(decay).add_(p_cur, alpha=1.0 - decay)

                lv = float(loss.detach())
                lnv = float(l_nuc.detach())
                lev = float(l_elec.detach())
                lwv = float(l_whole.detach())
                if step == 1:
                    loss_ema, l_nuc_ema, l_elec_ema, l_whole_ema = lv, lnv, lev, lwv
                else:
                    loss_ema = 0.95 * loss_ema + 0.05 * lv
                    l_nuc_ema = 0.95 * l_nuc_ema + 0.05 * lnv
                    l_elec_ema = 0.95 * l_elec_ema + 0.05 * lev
                    l_whole_ema = 0.95 * l_whole_ema + 0.05 * lwv

                if step % 500 == 0 or step == 1:
                    sps = step / max(time.perf_counter() - t_train, 1e-3)
                    temp = float(1.0 / model.temperature_scale().detach())
                    print(
                        f"  step {step:5d}/{args.steps} | lr={lr:.2e} temp={temp:.4f} | "
                        f"loss={loss_ema:.4f} (nuc={l_nuc_ema:.4f} elec={l_elec_ema:.4f} whole={l_whole_ema:.4f}) | "
                        f"{sps:.1f} step/s",
                        flush=True,
                    )

                if step % args.eval_every == 0 or step == args.steps:
                    val_m = evaluate_internal_val(ema_model, ds, device, max_peaks=cfg.max_peaks)
                    val_m["step"] = step
                    val_m["train_loss_ema"] = round(loss_ema, 4)
                    history.append(val_m)
                    print(
                        f"  [VAL step {step:5d}] sel={val_m['select_score']:.4f} | "
                        f"real_nuc R@1/16/32/64={val_m['real_nuc_r1']:.3f}/{val_m['real_nuc_r16']:.3f}/"
                        f"{val_m['real_nuc_r32']:.3f}/{val_m['real_nuc_r64']:.3f} | "
                        f"real_elec R@32={val_m['real_elec_r32']:.3f} | "
                        f"dist_nuc R@32={val_m['distill_nuc_r32']:.3f} dist_elec R@32={val_m['distill_elec_r32']:.3f}",
                        flush=True,
                    )
                    if val_m["select_score"] > best_sel:
                        best_sel = val_m["select_score"]
                        torch.save(
                            {
                                "config": cfg.to_dict(),
                                "model": model.state_dict(),
                                "ema_model": ema_model.state_dict(),
                                "step": step,
                                "val_metrics": val_m,
                                "data_dir": str(args.data_dir),
                            },
                            args.out_dir / "best.pt",
                        )
        finally:
            stop_ev.set()

        peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
        summary = {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "n_params": n_params,
            "best_select_score": best_sel,
            "train_wall_s": round(time.perf_counter() - t_train, 2),
            "peak_vram_gib": round(peak_vram_gib, 3),
            "history": history,
            "scope": scope.report(),
        }
        (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[DONE] best_sel={best_sel:.4f} | wall={summary['train_wall_s']:.1f}s | "
            f"peak_vram={peak_vram_gib:.2f} GiB | saved {args.out_dir / 'best.pt'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
