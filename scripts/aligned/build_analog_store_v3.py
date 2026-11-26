"""Build `analog_store_v3`: 100% formula-free two-stage carrier-matched Stein-Scott + Exact Bipartite
Modified Cosine & Modified Spectral Entropy + OOF FP hybrid analog store (CPU only, via `cpujob`).

Stage 1 (candidate generation over all 248,812 `clean_lib` molecules):
  - Carrier-specific (`pos_H`, `pos_Na`, `pos_K`, `neg_H`) `0.01 Da` exact-match inverted index on
    Stein-Scott weighted (`mz^0.5 * I^0.5`) fragments (`>= 35 Da`) and neutral losses (`>= 18 Da`),
    returning top-`K_S1` candidates per query, unioned with `v1` and 2-fold OOF `v2` (`LosslessFPRetriever`)
    top-32 candidates.
Stage 2 (exact 1-to-1 bipartite physics rescoring):
  - Exact greedy 1-to-1 bipartite GNPS Modified Cosine (`mz^0.5 * I^0.5`, tol `max(15 ppm, 5 mDa)`) AND
    Modified Spectral Entropy Similarity (Li et al. 2021) across all shared charge carriers, damped by
    matched-peak count `nm / (nm + 2.0)`, fused with OOF FP similarity and gentle neutral-mass proximity:
      score = (0.5 * mod_cos + 0.5 * mod_ent) * (nm / (nm + 2.0)) + 0.25 * v2_fp - 0.0005 * min(|dm|, 200)
  - 100% formula-free on BOTH training (`train_nb`) and ALL eval panels (`s1`, `eval`, `clean_z`, `np500`, `h1`),
    eliminating train/eval distribution shift and avoiding any test-time formula requirement.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi import usage
from casmi.aligned.analog_store import AnalogStore, N_CARRIERS, TOL_DA_MIN, TOL_PPM
from casmi.aligned.holdout import NOVEL_Z, queries as holdout_queries
from casmi.aligned.pack import STRUCTURES, WriterPack, key_ids
from casmi.disk import clone
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
NP500_DIR = ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = ROOT / "data/bench/np-series/input-v1/input/spectra_store"
H1_DIR = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"

BIN_DA = 0.01
N_BINS = 200000
MZ_POW = 0.5
ADDUCT_SHIFTS = np.array([1.007276, 22.989218, 38.963158, -1.007276], dtype=np.float64)


@njit(cache=True, nogil=True)
def _merge_cc_peaks(mzs: np.ndarray, ws: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge peaks within `max(15 ppm, 5 mDa)`, keep top `cap` by max weight, sorted by m/z."""
    n = len(mzs)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    order = np.argsort(mzs)
    cl_mz = np.empty(n, np.float32)
    cl_w = np.empty(n, np.float32)
    n_cl = 0
    anchor = -1.0
    for idx in range(n):
        j = order[idx]
        mz = float(mzs[j])
        w = float(ws[j])
        tol = max(TOL_PPM * 1e-6 * anchor, TOL_DA_MIN) if anchor > 0.0 else 0.0
        if n_cl == 0 or (mz - anchor) > tol:
            cl_mz[n_cl] = mz
            cl_w[n_cl] = w
            anchor = mz
            n_cl += 1
        elif w > cl_w[n_cl - 1]:
            cl_mz[n_cl - 1] = mz
            cl_w[n_cl - 1] = w
    if n_cl > cap:
        top = np.argsort(-cl_w[:n_cl])[:cap]
        top = np.sort(top)
        return cl_mz[top].copy(), cl_w[top].copy()
    return cl_mz[:n_cl].copy(), cl_w[:n_cl].copy()


@njit(cache=True, nogil=True)
def _precompute_lib_norm_peaks(
    clean_lib: np.ndarray,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
    m_mass: np.ndarray,
):
    """Pre-filter and normalize every `(mol, cc)` spectrum ONCE for fast exact bipartite rescoring."""
    n_mols = len(clean_lib)
    counts = np.zeros(n_mols * N_CARRIERS, np.int32)
    for m in range(n_mols):
        if not clean_lib[m]:
            continue
        mass = m_mass[m]
        for cc in range(N_CARRIERS):
            a = cc_off[m * N_CARRIERS + cc]
            b = cc_off[m * N_CARRIERS + cc + 1]
            if b <= a:
                continue
            pmz = mass + ADDUCT_SHIFTS[cc]
            cnt = 0
            for p in range(a, b):
                mz = float(cc_mz[p])
                if 30.0 <= mz < pmz - 1.6 and cc_w[p] > 0.0:
                    cnt += 1
            counts[m * N_CARRIERS + cc] = cnt
    out_off = np.zeros(n_mols * N_CARRIERS + 1, np.int64)
    for i in range(n_mols * N_CARRIERS):
        out_off[i + 1] = out_off[i] + counts[i]
    tot = int(out_off[-1])
    out_mz = np.empty(tot, np.float32)
    out_qw = np.empty(tot, np.float32)
    out_ent = np.empty(tot, np.float32)
    for m in range(n_mols):
        if not clean_lib[m]:
            continue
        mass = m_mass[m]
        for cc in range(N_CARRIERS):
            oa = out_off[m * N_CARRIERS + cc]
            ob = out_off[m * N_CARRIERS + cc + 1]
            if ob <= oa:
                continue
            a = cc_off[m * N_CARRIERS + cc]
            b = cc_off[m * N_CARRIERS + cc + 1]
            pmz = mass + ADDUCT_SHIFTS[cc]
            k = oa
            q2 = 0.0
            es = 0.0
            for p in range(a, b):
                mz = float(cc_mz[p])
                w = float(cc_w[p])
                if 30.0 <= mz < pmz - 1.6 and w > 0.0:
                    sw = np.sqrt(w)
                    qw = sw * (mz ** MZ_POW)
                    out_mz[k] = mz
                    out_qw[k] = qw
                    out_ent[k] = sw
                    q2 += qw * qw
                    es += sw
                    k += 1
            qn = np.sqrt(q2)
            if qn > 0.0 and es > 0.0:
                inv_q = 1.0 / qn
                inv_e = 1.0 / es
                for p in range(oa, ob):
                    out_qw[p] *= inv_q
                    out_ent[p] *= inv_e
            else:
                for p in range(oa, ob):
                    out_qw[p] = 0.0
                    out_ent[p] = 0.0
    return out_off, out_mz, out_qw, out_ent


@njit(cache=True, nogil=True)
def _build_ss_index(
    clean_lib: np.ndarray,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
    m_mass: np.ndarray,
    max_peaks_per_cc: int,
):
    """Build carrier-specific `0.01 Da` Stein-Scott (`mz^0.5 * I^0.5`) fragment & neutral-loss inverted index."""
    n_mols = len(clean_lib)
    # Select top `max_peaks_per_cc` by `sqrt(w) * mz^0.5` for fast, clean Stage-1 postings
    f_cnt = np.zeros(N_CARRIERS * N_BINS, np.int32)
    l_cnt = np.zeros(N_CARRIERS * N_BINS, np.int32)
    # First store selected peaks compactly
    sel_off = np.zeros(n_mols * N_CARRIERS + 1, np.int64)
    sel_mz = np.empty(len(cc_mz), np.float32)
    sel_w = np.empty(len(cc_mz), np.float32)
    pos = 0
    for m in range(n_mols):
        if not clean_lib[m]:
            for cc in range(N_CARRIERS):
                sel_off[m * N_CARRIERS + cc + 1] = pos
            continue
        mass = m_mass[m]
        for cc in range(N_CARRIERS):
            a = cc_off[m * N_CARRIERS + cc]
            b = cc_off[m * N_CARRIERS + cc + 1]
            pmz = mass + ADDUCT_SHIFTS[cc]
            # Collect valid peaks
            n_val = 0
            for p in range(a, b):
                mz = float(cc_mz[p])
                if 35.0 <= mz < pmz - 1.6 and cc_w[p] > 0.0:
                    n_val += 1
            if n_val == 0:
                sel_off[m * N_CARRIERS + cc + 1] = pos
                continue
            tmp_mz = np.empty(n_val, np.float32)
            tmp_w = np.empty(n_val, np.float32)
            tmp_sc = np.empty(n_val, np.float32)
            k = 0
            for p in range(a, b):
                mz = float(cc_mz[p])
                w = float(cc_w[p])
                if 35.0 <= mz < pmz - 1.6 and w > 0.0:
                    tmp_mz[k] = mz
                    tmp_w[k] = w
                    tmp_sc[k] = np.sqrt(w) * (mz ** MZ_POW)
                    k += 1
            keep = min(n_val, max_peaks_per_cc)
            if keep < n_val:
                ord_p = np.argsort(-tmp_sc)[:keep]
            else:
                ord_p = np.arange(n_val)
            base = cc * N_BINS
            for ii in range(keep):
                j = ord_p[ii]
                mz = float(tmp_mz[j])
                w = float(tmp_w[j])
                sel_mz[pos] = mz
                sel_w[pos] = w
                pos += 1
                bi = int(mz / BIN_DA + 0.5)
                if 0 <= bi < N_BINS:
                    f_cnt[base + bi] += 1
                nl = pmz - mz
                if nl >= 18.0:
                    li = int(nl / BIN_DA + 0.5)
                    if 0 <= li < N_BINS:
                        l_cnt[base + li] += 1
            sel_off[m * N_CARRIERS + cc + 1] = pos

    f_off = np.zeros(N_CARRIERS * N_BINS + 1, np.int64)
    l_off = np.zeros(N_CARRIERS * N_BINS + 1, np.int64)
    for i in range(N_CARRIERS * N_BINS):
        f_off[i + 1] = f_off[i] + f_cnt[i]
        l_off[i + 1] = l_off[i] + l_cnt[i]
    f_mol = np.empty(f_off[-1], np.int32)
    f_mz = np.empty(f_off[-1], np.float32)
    f_val = np.empty(f_off[-1], np.float32)
    l_mol = np.empty(l_off[-1], np.int32)
    l_mz = np.empty(l_off[-1], np.float32)
    l_val = np.empty(l_off[-1], np.float32)
    f_cur = f_off[:-1].copy()
    l_cur = l_off[:-1].copy()
    f_norm = np.zeros(n_mols * N_CARRIERS, np.float32)
    l_norm = np.zeros(n_mols * N_CARRIERS, np.float32)

    for m in range(n_mols):
        if not clean_lib[m]:
            continue
        mass = m_mass[m]
        for cc in range(N_CARRIERS):
            a = sel_off[m * N_CARRIERS + cc]
            b = sel_off[m * N_CARRIERS + cc + 1]
            if b <= a:
                continue
            base = cc * N_BINS
            pmz = mass + ADDUCT_SHIFTS[cc]
            fn2 = 0.0
            ln2 = 0.0
            for p in range(a, b):
                mz = float(sel_mz[p])
                w = float(sel_w[p])
                wv = np.sqrt(w) * (mz ** MZ_POW)
                bi = int(mz / BIN_DA + 0.5)
                if 0 <= bi < N_BINS:
                    idx = f_cur[base + bi]
                    f_mol[idx] = m
                    f_mz[idx] = mz
                    f_val[idx] = wv
                    f_cur[base + bi] = idx + 1
                    fn2 += wv * wv
                nl = pmz - mz
                if nl >= 18.0:
                    li = int(nl / BIN_DA + 0.5)
                    if 0 <= li < N_BINS:
                        wvl = np.sqrt(w) * (nl ** MZ_POW)
                        idx = l_cur[base + li]
                        l_mol[idx] = m
                        l_mz[idx] = nl
                        l_val[idx] = wvl
                        l_cur[base + li] = idx + 1
                        ln2 += wvl * wvl
            f_norm[m * N_CARRIERS + cc] = np.sqrt(fn2)
            l_norm[m * N_CARRIERS + cc] = np.sqrt(ln2)
    return f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm, sel_off, sel_mz[:pos].copy(), sel_w[:pos].copy()


@njit(cache=True, nogil=True)
def _bipartite_prenorm(
    q_mz: np.ndarray,
    q_qw: np.ndarray,
    q_ent: np.ndarray,
    q_pmz: float,
    l_mz: np.ndarray,
    l_qw: np.ndarray,
    l_ent: np.ndarray,
    l_pmz: float,
) -> tuple[float, float, int]:
    """Exact 1-to-1 greedy bipartite GNPS Modified Cosine & Modified Spectral Entropy on pre-normalized peaks."""
    nq = len(q_mz)
    nl = len(l_mz)
    if nq == 0 or nl == 0:
        return 0.0, 0.0, 0
    dm = q_pmz - l_pmz
    max_p = min(nq * 4, 512)
    p_qi = np.empty(max_p, np.int32)
    p_li = np.empty(max_p, np.int32)
    p_sc = np.empty(max_p, np.float32)
    npairs = 0
    for i in range(nq):
        mz = float(q_mz[i])
        tol = max(TOL_PPM * 1e-6 * mz, TOL_DA_MIN)
        lo, hi = 0, nl
        t = mz - tol
        while lo < hi:
            mid = (lo + hi) >> 1
            if l_mz[mid] < t:
                lo = mid + 1
            else:
                hi = mid
        j = lo
        upper = mz + tol
        while j < nl and l_mz[j] <= upper:
            if npairs < max_p:
                p_qi[npairs] = i
                p_li[npairs] = j
                p_sc[npairs] = q_qw[i] * l_qw[j]
                npairs += 1
            j += 1
        if abs(dm) > 2.0 * tol:
            smz = mz - dm
            if smz >= 30.0:
                lo, hi = 0, nl
                t = smz - tol
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if l_mz[mid] < t:
                        lo = mid + 1
                    else:
                        hi = mid
                j = lo
                upper = smz + tol
                while j < nl and l_mz[j] <= upper:
                    if npairs < max_p:
                        p_qi[npairs] = i
                        p_li[npairs] = j
                        p_sc[npairs] = q_qw[i] * l_qw[j]
                        npairs += 1
                    j += 1
    if npairs == 0:
        return 0.0, 0.0, 0
    order = np.argsort(-p_sc[:npairs])
    used_q = np.zeros(nq, np.uint8)
    used_l = np.zeros(nl, np.uint8)
    cos_sum = 0.0
    ent_gain = 0.0
    n_match = 0
    inv_ln4 = 1.0 / np.log(4.0)
    for k in range(npairs):
        idx = order[k]
        i = p_qi[idx]
        j = p_li[idx]
        if used_q[i] == 0 and used_l[j] == 0:
            used_q[i] = 1
            used_l[j] = 1
            cos_sum += float(p_sc[idx])
            a = float(q_ent[i])
            b = float(l_ent[j])
            if a > 0.0 and b > 0.0:
                ab = a + b
                ent_gain += (ab * np.log(ab) - a * np.log(a) - b * np.log(b)) * inv_ln4
            n_match += 1
    return cos_sum, ent_gain, n_match


@njit(parallel=True, cache=True, nogil=True)
def _query_batch_v3(
    # Query Stage-1 raw peaks (merged per carrier, top-`max_peaks` already or filtered)
    q_s1_off: np.ndarray,
    q_s1_mz: np.ndarray,
    q_s1_w: np.ndarray,
    # Query Stage-2 pre-normalized peaks (all merged peaks per carrier)
    q_s2_off: np.ndarray,
    q_s2_mz: np.ndarray,
    q_s2_qw: np.ndarray,
    q_s2_ent: np.ndarray,
    q_cc_pmz: np.ndarray,  # (nq, 4)
    q_neutral: np.ndarray,  # (nq,)
    q_excl_key: np.ndarray,  # (nq,) uint64 (0 = none)
    # Extra candidate pools (v1, v2) + v2 FP similarities
    v1_nb: np.ndarray,  # (nq, K1)
    v2_nb: np.ndarray,  # (nq, K2)
    v2_fp: np.ndarray,  # (nq, K2)
    # Inverted index
    f_off: np.ndarray, f_mol: np.ndarray, f_mz: np.ndarray, f_val: np.ndarray, f_norm: np.ndarray,
    l_off: np.ndarray, l_mol: np.ndarray, l_mz: np.ndarray, l_val: np.ndarray, l_norm: np.ndarray,
    # Library Stage-2 pre-normalized peaks & metadata
    lib_off: np.ndarray, lib_mz: np.ndarray, lib_qw: np.ndarray, lib_ent: np.ndarray,
    m_mass: np.ndarray,
    m_key: np.ndarray,
    m_e180: np.ndarray,
    clean_lib: np.ndarray,
    drop_e180: bool,
    k_s1: int,
    k_out: int,
    n_threads: int,
):
    """Thread-local zero-alloc two-stage Stage-1 SS-0.01 + Stage-2 Exact Bipartite ModCos/ModEnt+FP retrieval."""
    nq = len(q_neutral)
    n_mols = len(m_key)
    out_mol = np.full((nq, k_out), -1, np.int32)
    out_sim = np.zeros((nq, k_out, 2), np.float32)

    chunk = (nq + n_threads - 1) // n_threads
    for tid in prange(n_threads):
        q_start = tid * chunk
        q_end = min(nq, q_start + chunk)
        if q_start >= q_end:
            continue
        # Allocate scratch arrays ONCE per thread (never zeroed per query!)
        best_sc = np.zeros(n_mols, np.float32)
        touched = np.empty(n_mols, np.int32)
        seen = np.zeros(n_mols, np.uint8)
        f_acc = np.zeros(n_mols, np.float32)
        l_acc = np.zeros(n_mols, np.float32)
        c_touch = np.empty(n_mols, np.int32)
        c_seen = np.zeros(n_mols, np.uint8)
        hi_m = np.empty(n_mols, np.int32)
        hi_s = np.empty(n_mols, np.float32)
        cand_buf = np.empty(k_s1 + v1_nb.shape[1] + v2_nb.shape[1] + 4, np.int32)
        cand_fp = np.empty(len(cand_buf), np.float32)
        cand_sc = np.empty(len(cand_buf), np.float32)
        cand_c = np.empty(len(cand_buf), np.float32)
        cand_e = np.empty(len(cand_buf), np.float32)

        for qi in range(q_start, q_end):
            ek = q_excl_key[qi]
            n_t = 0
            # --- Stage 1: carrier-specific 0.01 Da Stein-Scott Frag + NL inverted index ---
            for cc in range(N_CARRIERS):
                qa = int(q_s1_off[qi * N_CARRIERS + cc])
                qb = int(q_s1_off[qi * N_CARRIERS + cc + 1])
                if qb <= qa:
                    continue
                pmz = float(q_cc_pmz[qi, cc])
                base = cc * N_BINS
                nc = 0
                fn2 = 0.0
                ln2 = 0.0
                for p in range(qa, qb):
                    mz = float(q_s1_mz[p])
                    w = float(q_s1_w[p])
                    if mz < 35.0 or mz >= pmz - 1.6 or w <= 0.0:
                        continue
                    wv = np.sqrt(w) * (mz ** MZ_POW)
                    fn2 += wv * wv
                    b0 = int(mz / BIN_DA + 0.5)
                    for bi in range(max(0, b0 - 1), min(N_BINS, b0 + 2)):
                        pa = int(f_off[base + bi])
                        pb = int(f_off[base + bi + 1])
                        for idx in range(pa, pb):
                            if abs(float(f_mz[idx]) - mz) <= BIN_DA:
                                m = int(f_mol[idx])
                                f_acc[m] += wv * float(f_val[idx])
                                if c_seen[m] == 0:
                                    c_seen[m] = 1
                                    c_touch[nc] = m
                                    nc += 1
                    nl = pmz - mz
                    if nl >= 18.0:
                        wvl = np.sqrt(w) * (nl ** MZ_POW)
                        ln2 += wvl * wvl
                        l0 = int(nl / BIN_DA + 0.5)
                        for li in range(max(0, l0 - 1), min(N_BINS, l0 + 2)):
                            pa = int(l_off[base + li])
                            pb = int(l_off[base + li + 1])
                            for idx in range(pa, pb):
                                if abs(float(l_mz[idx]) - nl) <= BIN_DA:
                                    m = int(l_mol[idx])
                                    l_acc[m] += wvl * float(l_val[idx])
                                    if c_seen[m] == 0:
                                        c_seen[m] = 1
                                        c_touch[nc] = m
                                        nc += 1
                fn = np.sqrt(fn2)
                ln = np.sqrt(ln2)
                for ti in range(nc):
                    m = c_touch[ti]
                    f_n = float(f_norm[m * N_CARRIERS + cc])
                    l_n = float(l_norm[m * N_CARRIERS + cc])
                    sf = f_acc[m] / (fn * f_n) if (fn > 0.0 and f_n > 0.0) else 0.0
                    sl = l_acc[m] / (ln * l_n) if (ln > 0.0 and l_n > 0.0) else 0.0
                    if sf > 1.0:
                        sf = 1.0
                    if sl > 1.0:
                        sl = 1.0
                    sc = sf + sl
                    if sc > best_sc[m]:
                        best_sc[m] = sc
                    if seen[m] == 0:
                        seen[m] = 1
                        touched[n_t] = m
                        n_t += 1
                    # Sparse reset for this carrier!
                    f_acc[m] = 0.0
                    l_acc[m] = 0.0
                    c_seen[m] = 0

            # Select top `k_s1` from touched (filtering ek / drop_e180)
            n_cand = 0
            if n_t > 0:
                if n_t <= k_s1:
                    for ti in range(n_t):
                        m = touched[ti]
                        if (ek != 0 and m_key[m] == ek) or (drop_e180 and m_e180[m]):
                            continue
                        cand_buf[n_cand] = m
                        cand_fp[n_cand] = 0.0
                        n_cand += 1
                else:
                    # Fast filtered sort: most touched molecules have tiny 1-peak score < 0.05
                    n_hi = 0
                    for ti in range(n_t):
                        m = touched[ti]
                        if (ek != 0 and m_key[m] == ek) or (drop_e180 and m_e180[m]):
                            continue
                        sc = best_sc[m]
                        if sc >= 0.05:
                            hi_m[n_hi] = m
                            hi_s[n_hi] = sc
                            n_hi += 1
                    if n_hi >= k_s1:
                        ord_hi = np.argsort(-hi_s[:n_hi])[:k_s1]
                        for j in range(k_s1):
                            cand_buf[n_cand] = hi_m[ord_hi[j]]
                            cand_fp[n_cand] = 0.0
                            n_cand += 1
                    else:
                        for ti in range(n_t):
                            m = touched[ti]
                            if (ek != 0 and m_key[m] == ek) or (drop_e180 and m_e180[m]):
                                hi_s[ti] = -1.0
                            else:
                                hi_s[ti] = best_sc[m]
                        kk = min(k_s1, n_t)
                        ord_all = np.argsort(-hi_s[:n_t])[:kk]
                        for j in range(kk):
                            ti = ord_all[j]
                            if hi_s[ti] > 0.0:
                                cand_buf[n_cand] = touched[ti]
                                cand_fp[n_cand] = 0.0
                                n_cand += 1
                # Sparse reset of global touched
                for ti in range(n_t):
                    m = touched[ti]
                    best_sc[m] = 0.0
                    seen[m] = 0

            # Mark Stage-1 candidates in `c_seen` for fast O(1) dedup of v1 & v2
            for ci in range(n_cand):
                c_seen[cand_buf[ci]] = 1

            # Union v1 candidates
            for j in range(v1_nb.shape[1]):
                m = int(v1_nb[qi, j])
                if m >= 0 and clean_lib[m] and c_seen[m] == 0:
                    if (ek == 0 or m_key[m] != ek) and (not drop_e180 or not m_e180[m]):
                        c_seen[m] = 1
                        cand_buf[n_cand] = m
                        cand_fp[n_cand] = 0.0
                        n_cand += 1

            # Union v2 candidates AND attach v2_fp bonus to existing candidates
            for j in range(v2_nb.shape[1]):
                m = int(v2_nb[qi, j])
                if m < 0 or not clean_lib[m]:
                    continue
                if (ek != 0 and m_key[m] == ek) or (drop_e180 and m_e180[m]):
                    continue
                fpv = float(v2_fp[qi, j])
                if c_seen[m] == 0:
                    c_seen[m] = 1
                    cand_buf[n_cand] = m
                    cand_fp[n_cand] = fpv
                    n_cand += 1
                else:
                    for ci in range(n_cand):
                        if cand_buf[ci] == m:
                            cand_fp[ci] = fpv
                            break

            # Clear `c_seen`
            for ci in range(n_cand):
                c_seen[cand_buf[ci]] = 0

            if n_cand == 0:
                continue

            # --- Stage 2: Exact 1-to-1 bipartite ModCos + ModEnt + damp + FP - dm ---
            qn = float(q_neutral[qi])
            for ci in range(n_cand):
                m = cand_buf[ci]
                best_comb = 0.0
                bc_d = 0.0
                be_d = 0.0
                for cc in range(N_CARRIERS):
                    qa = int(q_s2_off[qi * N_CARRIERS + cc])
                    qb = int(q_s2_off[qi * N_CARRIERS + cc + 1])
                    if qb <= qa:
                        continue
                    la = int(lib_off[m * N_CARRIERS + cc])
                    lb = int(lib_off[m * N_CARRIERS + cc + 1])
                    if lb <= la:
                        continue
                    c, e, nm = _bipartite_prenorm(
                        q_s2_mz[qa:qb], q_s2_qw[qa:qb], q_s2_ent[qa:qb], float(q_cc_pmz[qi, cc]),
                        lib_mz[la:lb], lib_qw[la:lb], lib_ent[la:lb], float(m_mass[m]) + ADDUCT_SHIFTS[cc],
                    )
                    damp = float(nm) / (float(nm) + 2.0)
                    cd = c * damp
                    ed = e * damp
                    comb = 0.5 * cd + 0.5 * ed
                    if comb > best_comb:
                        best_comb = comb
                        bc_d = cd
                        be_d = ed
                dm = abs(qn - float(m_mass[m]))
                if dm > 200.0:
                    dm = 200.0
                cand_sc[ci] = best_comb + 0.25 * float(cand_fp[ci]) - 0.0005 * dm
                cand_c[ci] = bc_d
                cand_e[ci] = be_d

            kk = min(k_out, n_cand)
            ord_c = np.argsort(-cand_sc[:n_cand])[:kk]
            for j in range(kk):
                oi = ord_c[j]
                out_mol[qi, j] = cand_buf[oi]
                out_sim[qi, j, 0] = cand_c[oi]
                out_sim[qi, j, 1] = cand_e[oi]

    return out_mol, out_sim


def _pack_eval_queries(scans_per_q: list[list[tuple[int, np.ndarray, np.ndarray, float]]], max_s1: int = 32):
    """Pack query spectra into Stage-1 (top `max_s1`) and Stage-2 (pre-normalized top 96) CSR arrays."""
    nq = len(scans_per_q)
    s1_off = np.zeros(nq * N_CARRIERS + 1, np.int64)
    s2_off = np.zeros(nq * N_CARRIERS + 1, np.int64)
    q_cc_pmz = np.zeros((nq, N_CARRIERS), np.float64)
    q_neutral = np.zeros(nq, np.float64)
    s1_mzs, s1_ws = [], []
    s2_mzs, s2_qws, s2_ents = [], [], []
    p1 = p2 = 0
    for qi, scans in enumerate(scans_per_q):
        by_cc: list[list[tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in range(N_CARRIERS)]
        for cc, mz, w, pmz in scans:
            if 0 <= cc < N_CARRIERS and len(mz) > 0:
                by_cc[cc].append((mz, w, pmz))
        neutrals = []
        for cc in range(N_CARRIERS):
            if by_cc[cc]:
                pmz = float(np.median([x[2] for x in by_cc[cc]]))
                q_cc_pmz[qi, cc] = pmz
                neutrals.append(pmz - float(ADDUCT_SHIFTS[cc]))
                mm, mw = _merge_cc_peaks(
                    np.concatenate([x[0] for x in by_cc[cc]]),
                    np.concatenate([x[1] for x in by_cc[cc]]),
                    96,
                )
                # Stage-2 pre-normalized peaks
                ok2 = (mm >= 30.0) & (mm < pmz - 1.6) & (mw > 0.0)
                if ok2.any():
                    m2 = mm[ok2].astype(np.float32)
                    w2 = mw[ok2].astype(np.float32)
                    sw = np.sqrt(w2)
                    qw = sw * (m2 ** MZ_POW)
                    qn = float(np.linalg.norm(qw))
                    es = float(sw.sum())
                    if qn > 0.0 and es > 0.0:
                        s2_mzs.append(m2)
                        s2_qws.append((qw / qn).astype(np.float32))
                        s2_ents.append((sw / es).astype(np.float32))
                        p2 += len(m2)
                # Stage-1 top `max_s1` peaks by Stein-Scott weight
                ok1 = (mm >= 35.0) & (mm < pmz - 1.6) & (mw > 0.0)
                if ok1.any():
                    m1 = mm[ok1].astype(np.float32)
                    w1 = mw[ok1].astype(np.float32)
                    if len(m1) > max_s1:
                        sc = np.sqrt(w1) * (m1 ** MZ_POW)
                        top = np.argsort(-sc)[:max_s1]
                        m1, w1 = m1[top], w1[top]
                    s1_mzs.append(m1)
                    s1_ws.append(w1)
                    p1 += len(m1)
            s1_off[qi * N_CARRIERS + cc + 1] = p1
            s2_off[qi * N_CARRIERS + cc + 1] = p2
        q_neutral[qi] = float(np.median(neutrals)) if neutrals else 0.0
    empty = np.empty(0, np.float32)
    return (
        s1_off, np.concatenate(s1_mzs) if s1_mzs else empty, np.concatenate(s1_ws) if s1_ws else empty,
        s2_off, np.concatenate(s2_mzs) if s2_mzs else empty, np.concatenate(s2_qws) if s2_qws else empty,
        np.concatenate(s2_ents) if s2_ents else empty,
        q_cc_pmz, q_neutral,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/wpack2_p128")
    ap.add_argument("--holdout", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/holdout_z_np500.parquet")
    ap.add_argument("--v1-store", type=Path, default=ROOT / "data/tmp/writer_analog_20261124/analog_store")
    ap.add_argument("--v2-store", type=Path, default=ROOT / "data/tmp/writer_analog_20261124/analog_store_v2")
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/writer_analog_20261124/analog_store_v3")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--train-k-s1", type=int, default=96)
    ap.add_argument("--eval-k-s1", type=int, default=256)
    ap.add_argument("--max-s1-peaks", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    eval_dir = args.out / "eval_analogs"
    eval_dir.mkdir(exist_ok=True)

    with usage.Scope() as scope:
        pack = WriterPack(args.pack, args.holdout)
        st1 = AnalogStore(args.v1_store)
        st2 = AnalogStore(args.v2_store)
        n_mols = len(st1.clean_lib)
        clean_lib = np.asarray(st1.clean_lib, np.bool_)
        m_key = np.load(args.pack / "m_key.npy")
        m_mass = np.asarray(st1.m_mass, np.float64)
        m_e180 = np.asarray(st1.m_e180, np.bool_)
        cc_off = np.asarray(st1.cc_off, np.int64)
        cc_mz = np.asarray(st1.cc_mz, np.float32)
        cc_w = np.asarray(st1.cc_w, np.float32)
        fp_bits = np.load(args.v1_store / "m_fp2048_bits.npy", mmap_mode="r")
        fp_pop = np.load(args.v1_store / "m_fp2048_pop.npy", mmap_mode="r")

        # Zero-copy clone all static arrays from v1_store
        for fn in (
            "adduct_carrier.npy", "cc_off.npy", "cc_mz.npy", "cc_w.npy", "clean_lib.npy",
            "forbidden_keys.npy", "m_mass.npy", "m_e180.npy", "m_canon_len.npy",
            "m_fp2048_bits.npy", "m_fp2048_pop.npy",
        ):
            src = args.v1_store / fn
            dst = args.out / fn
            if src.exists() and not dst.exists():
                clone(src, dst, keep_times=True)

        # 1. Pre-normalize library peaks + build Stage-1 Stein-Scott inverted index
        t1 = time.monotonic()
        lib_off, lib_mz, lib_qw, lib_ent = _precompute_lib_norm_peaks(clean_lib, cc_off, cc_mz, cc_w, m_mass)
        idx_tup = _build_ss_index(clean_lib, cc_off, cc_mz, cc_w, m_mass, args.max_s1_peaks)
        f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm, sel_off, sel_mz, sel_w = idx_tup
        print(f"[index] prenorm ({len(lib_mz):,} peaks) + SS-0.01 index (f={len(f_mol):,}, l={len(l_mol):,}) in {time.monotonic()-t1:.1f}s", flush=True)

        # 2. Build all 5 eval panels (mixed + _noe180) first so we immediately verify Tanimoto lift!
        K_EVAL = 16
        ad_cc_corpus = st1.adduct_carrier

        def _pack_scans(sp_rows_list):
            out = []
            for rows in sp_rows_list:
                sc = []
                for r in rows[:9]:
                    cc = int(ad_cc_corpus[int(pack.s_adduct[int(r)])])
                    a, b = int(pack.peak_off[int(r)]), int(pack.peak_off[int(r) + 1])
                    if b <= a:
                        continue
                    sc.append((cc, pack.p_mz[a:b].astype(np.float32), pack.p_w[a:b].astype(np.float32), float(pack.s_pmz[int(r)])))
                out.append(sc)
            return out

        def _ext_scans(store: SpectrumStore, sp_rows_list):
            ad_cc = np.array(
                [0 if not n.endswith("-") and "+Na" not in n and "+K" not in n else (3 if n.endswith("-") else (1 if "+Na" in n else 2))
                 for n in store.adducts.names],
                np.int8,
            )
            out = []
            for rows in sp_rows_list:
                sc = []
                for r in rows[:9]:
                    cc = int(ad_cc[int(store.adduct_id[int(r)])])
                    mz, inten = store.peaks(int(r))
                    if len(mz) == 0:
                        continue
                    w = inten.astype(np.float32)
                    mx = float(w.max())
                    if mx > 0.0:
                        w = w / mx
                    sc.append((cc, mz.astype(np.float32), w, float(store.precursor_mz[int(r)])))
                out.append(sc)
            return out

        def _load_nb_aligned(store_dir: Path, panel_name: str, qids: np.ndarray):
            df = pl.read_parquet(store_dir / "eval_analogs" / f"{panel_name}.parquet")
            order_df = pl.DataFrame({"qid": qids.astype(np.int64)}).join(df, on="qid", how="left")
            nbs = np.array(order_df["nb_mol"].to_list(), np.int32)
            sf = np.array(order_df["sim_frag"].to_list(), np.float32)
            return nbs, sf

        def run_eval_panel(name: str, qids: np.ndarray, scans_list: list, excl_keys: np.ndarray, drop_e180: bool = False):
            tp = time.monotonic()
            base_name = name[:-7] if name.endswith("_noe180") else name
            v1_nb, _ = _load_nb_aligned(args.v1_store, name if (args.v1_store / "eval_analogs" / f"{name}.parquet").exists() else base_name, qids)
            v2_nb, v2_sf = _load_nb_aligned(args.v2_store, name if (args.v2_store / "eval_analogs" / f"{name}.parquet").exists() else base_name, qids)
            q_s1_off, q_s1_mz, q_s1_w, q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent, q_cc_pmz, q_neutral = _pack_eval_queries(scans_list, max_s1=32)
            mols_out, sims_out = _query_batch_v3(
                q_s1_off, q_s1_mz, q_s1_w, q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent, q_cc_pmz, q_neutral, excl_keys,
                v1_nb, v2_nb, v2_sf,
                f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm,
                lib_off, lib_mz, lib_qw, lib_ent, m_mass, m_key, m_e180, clean_lib,
                drop_e180, args.eval_k_s1, K_EVAL, args.threads,
            )
            found = mols_out[mols_out >= 0]
            assert clean_lib[found].all(), f"leak in {name}!"
            if drop_e180:
                assert not m_e180[found].any(), f"e180 leaked in {name}!"
            pl.DataFrame({
                "qid": qids.astype(np.int64),
                "nb_mol": mols_out.tolist(),
                "sim_frag": sims_out[:, :, 0].tolist(),
                "sim_loss": sims_out[:, :, 1].tolist(),
            }).write_parquet(eval_dir / f"{name}.parquet")
            top4 = mols_out[:, :4]
            top4_v = top4[top4 >= 0]
            e180_t4 = float(m_e180[top4_v].mean()) if len(top4_v) else 0.0
            ge4 = float((mols_out[:, 3] >= 0).mean()) if len(qids) else 0.0
            med_s1 = float(np.median(0.5 * (sims_out[:, 0, 0] + sims_out[:, 0, 1]))) if len(qids) else 0.0
            print(f"[panel {name:16s}] n={len(qids):4d} ge4={ge4:.3f} med_s1={med_s1:.3f} e180_top4={e180_t4:.3f} ({time.monotonic()-tp:.1f}s)", flush=True)
            return mols_out

        # Panel 1: s1
        s1_q = pack.queries.filter(set="s1").sort("qid")
        s1_mol = np.searchsorted(pack.molecules["mol_id"].to_numpy(), s1_q["mol_id"].to_numpy())
        run_eval_panel("s1", s1_q["qid"].to_numpy(), _pack_scans([np.asarray(x, np.int64) for x in s1_q["spectra"].to_list()]), m_key[s1_mol], False)

        # Panel 2: eval
        ev_q = pack.queries.filter(set="eval").sort("qid")
        ev_mol = np.searchsorted(pack.molecules["mol_id"].to_numpy(), ev_q["mol_id"].to_numpy())
        ev_scans = _pack_scans([np.asarray(x, np.int64) for x in ev_q["spectra"].to_list()])
        ev_nb = run_eval_panel("eval", ev_q["qid"].to_numpy(), ev_scans, m_key[ev_mol], False)
        run_eval_panel("eval_noe180", ev_q["qid"].to_numpy(), ev_scans, m_key[ev_mol], True)

        # Panel 3: clean_z
        hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"])).sort("qid")
        cz_scans = _pack_scans([np.asarray(x, np.int64) for x in hq["spectra"].to_list()])
        cz_ek = m_key[hq["mol"].to_numpy()]
        cz_nb = run_eval_panel("clean_z", hq["qid"].to_numpy(), cz_scans, cz_ek, False)
        cz_no180 = run_eval_panel("clean_z_noe180", hq["qid"].to_numpy(), cz_scans, cz_ek, True)

        # Panel 4: np500
        np_q = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
        np_t = (
            pl.read_parquet(NP500_DIR / "rows.parquet", columns=["qid", "ik14", "key_truth", "smiles", "is_true"])
            .filter("is_true").unique("qid")
            .with_columns(key=pl.coalesce("key_truth", "ik14"))
            .select("qid", "key", "smiles")
        )
        np_q = np_q.join(np_t, on="qid", how="inner").sort("qid")
        np_store = SpectrumStore(NP500_SPECTRA)
        np_scans = _ext_scans(np_store, [np.asarray(x, np.int64) for x in np_q["spectra"].to_list()])
        np_ek = key_ids(np_q["key"])
        np_nb = run_eval_panel("np500", np_q["qid"].to_numpy(), np_scans, np_ek, False)
        np_no180 = run_eval_panel("np500_noe180", np_q["qid"].to_numpy(), np_scans, np_ek, True)

        # Panel 5: H1
        h1_q = read_queries(H1_DIR / "input/test/queries.parquet").sort("qid")
        h1_store = SpectrumStore(H1_DIR / "input/test/spectra_store")
        h1_scans = _ext_scans(h1_store, [np.asarray(x, np.int64) for x in h1_q["spectra"].to_list()])
        h1_ek = np.zeros(h1_q.height, np.uint64)
        run_eval_panel("h1", h1_q["qid"].to_numpy(), h1_scans, h1_ek, False)
        run_eval_panel("h1_noe180", h1_q["qid"].to_numpy(), h1_scans, h1_ek, True)

        # 3. Build train_nb.npy / train_sim.npy for ALL clean_lib molecules using the EXACT SAME retriever!
        t_tr = time.monotonic()
        lib_mols = np.flatnonzero(clean_lib).astype(np.int32)
        K_TR = 32
        train_nb = np.full((n_mols, K_TR), -1, np.int32)
        train_sim = np.zeros((n_mols, K_TR, 2), np.float32)

        v1_tr_nb = np.asarray(st1.train_nb, np.int32)
        v2_tr_nb = np.asarray(st2.train_nb, np.int32)
        v2_tr_fp = np.asarray(st2.train_sim[:, :, 0], np.float32)

        # Process clean_lib in chunks of 32,768 so peak RAM stays tiny and we log progress!
        CHUNK = 32768
        for a in range(0, len(lib_mols), CHUNK):
            tc = time.monotonic()
            ms = lib_mols[a : a + CHUNK]
            nm = len(ms)
            # Slice precomputed Stage-1 (sel_*) and Stage-2 (lib_*) peaks for `ms`
            q_s1_off = np.zeros(nm * N_CARRIERS + 1, np.int64)
            q_s2_off = np.zeros(nm * N_CARRIERS + 1, np.int64)
            q_cc_pmz = m_mass[ms, None] + ADDUCT_SHIFTS[None, :]
            # Gather lengths
            c1_len = np.empty(nm * N_CARRIERS, np.int64)
            c2_len = np.empty(nm * N_CARRIERS, np.int64)
            for i, m in enumerate(ms):
                base = int(m) * N_CARRIERS
                for cc in range(N_CARRIERS):
                    c1_len[i * N_CARRIERS + cc] = sel_off[base + cc + 1] - sel_off[base + cc]
                    c2_len[i * N_CARRIERS + cc] = lib_off[base + cc + 1] - lib_off[base + cc]
            np.cumsum(c1_len, out=q_s1_off[1:])
            np.cumsum(c2_len, out=q_s2_off[1:])
            q_s1_mz = np.empty(int(q_s1_off[-1]), np.float32)
            q_s1_w = np.empty(int(q_s1_off[-1]), np.float32)
            q_s2_mz = np.empty(int(q_s2_off[-1]), np.float32)
            q_s2_qw = np.empty(int(q_s2_off[-1]), np.float32)
            q_s2_ent = np.empty(int(q_s2_off[-1]), np.float32)
            p1 = p2 = 0
            for m in ms:
                base = int(m) * N_CARRIERS
                a1, b1 = int(sel_off[base]), int(sel_off[base + N_CARRIERS])
                n1 = b1 - a1
                if n1:
                    q_s1_mz[p1 : p1 + n1] = sel_mz[a1:b1]
                    q_s1_w[p1 : p1 + n1] = sel_w[a1:b1]
                    p1 += n1
                a2, b2 = int(lib_off[base]), int(lib_off[base + N_CARRIERS])
                n2 = b2 - a2
                if n2:
                    q_s2_mz[p2 : p2 + n2] = lib_mz[a2:b2]
                    q_s2_qw[p2 : p2 + n2] = lib_qw[a2:b2]
                    q_s2_ent[p2 : p2 + n2] = lib_ent[a2:b2]
                    p2 += n2

            nb_c, sim_c = _query_batch_v3(
                q_s1_off, q_s1_mz, q_s1_w, q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent, q_cc_pmz, m_mass[ms], m_key[ms],
                v1_tr_nb[ms], v2_tr_nb[ms], v2_tr_fp[ms],
                f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm,
                lib_off, lib_mz, lib_qw, lib_ent, m_mass, m_key, m_e180, clean_lib,
                False, args.train_k_s1, K_TR, args.threads,
            )
            train_nb[ms] = nb_c
            train_sim[ms] = sim_c
            print(f"[train_nb] {a + nm:6d}/{len(lib_mols)} ({time.monotonic()-tc:.1f}s)", flush=True)

        # Strict verification: zero self-key leakage & all neighbors in clean_lib
        valid_tr = train_nb[lib_mols]
        found_tr = valid_tr[valid_tr >= 0]
        assert clean_lib[found_tr].all(), "non-clean_lib neighbor in train_nb!"
        # Check m_key[r] != m_key[m]
        for j in range(K_TR):
            col = train_nb[lib_mols, j]
            ok = col >= 0
            assert not (m_key[col[ok]] == m_key[lib_mols[ok]]).any(), f"self-key leak in train_nb col {j}!"
        np.save(args.out / "train_nb.npy", train_nb)
        np.save(args.out / "train_sim.npy", train_sim)
        print(f"[train_nb] done in {time.monotonic()-t_tr:.1f}s; ge4={(train_nb[lib_mols, 3] >= 0).mean():.4f}", flush=True)

        # 4. Exact Morgan2-2048 Tanimoto diagnostics across np500, clean_z (z_np & z_other), eval, and train sample!
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

        def _tani_from_smiles(smiles_list: list[str], nb_mat: np.ndarray) -> dict:
            t4 = np.zeros(len(smiles_list), np.float32)
            for i, s in enumerate(smiles_list):
                mol = Chem.MolFromSmiles(s) if s else None
                if mol is None:
                    continue
                qf = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
                qp = float(qf.sum())
                nbs = nb_mat[i, :4]
                nbs = nbs[nbs >= 0]
                if not len(nbs):
                    continue
                lf = np.unpackbits(fp_bits[nbs], axis=1).astype(np.float32)
                inter = lf @ qf
                denom = qp + fp_pop[nbs].astype(np.float32) - inter
                sims = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
                t4[i] = float(sims.max())
            return {
                "n": len(t4),
                "ge_0.5": float((t4 >= 0.5).mean()),
                "ge_0.6": float((t4 >= 0.6).mean()),
                "ge_0.7": float((t4 >= 0.7).mean()),
                "mean": float(t4.mean()),
            }

        m_smi = dict(pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).iter_rows())
        cz_smi = [m_smi.get(int(mid), "") for mid in hq["mol_id"].to_list()]
        cz_pool = hq["pool"].to_numpy()
        ev_smi = [m_smi.get(int(mid), "") for mid in ev_q["mol_id"].to_list()]
        # 1000-mol train sample Tanimoto
        rng_d = np.random.default_rng(0)
        tr_samp = rng_d.choice(lib_mols, size=1000, replace=False)
        tr_t4 = np.zeros(len(tr_samp), np.float32)
        for i, m in enumerate(tr_samp):
            nbs = train_nb[m, :4]
            nbs = nbs[nbs >= 0]
            if not len(nbs):
                continue
            qf = np.unpackbits(fp_bits[m]).astype(np.float32)
            qp = float(fp_pop[m])
            lf = np.unpackbits(fp_bits[nbs], axis=1).astype(np.float32)
            inter = lf @ qf
            denom = qp + fp_pop[nbs].astype(np.float32) - inter
            sims = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
            tr_t4[i] = float(sims.max())

        diag = {
            "np500_mixed": _tani_from_smiles(np_q["smiles"].to_list(), np_nb),
            "np500_noe180": _tani_from_smiles(np_q["smiles"].to_list(), np_no180),
            "clean_z_all": _tani_from_smiles(cz_smi, cz_nb),
            "z_np_mixed": _tani_from_smiles([s for s, ok in zip(cz_smi, cz_pool == "z_np") if ok], cz_nb[cz_pool == "z_np"]),
            "z_other_mixed": _tani_from_smiles([s for s, ok in zip(cz_smi, cz_pool == "z_other") if ok], cz_nb[cz_pool == "z_other"]),
            "z_np_noe180": _tani_from_smiles([s for s, ok in zip(cz_smi, cz_pool == "z_np") if ok], cz_no180[cz_pool == "z_np"]),
            "eval_mixed": _tani_from_smiles(ev_smi[:1000], ev_nb[:1000]),
            "train_sample_1000": {
                "n": len(tr_t4),
                "ge_0.5": float((tr_t4 >= 0.5).mean()),
                "ge_0.6": float((tr_t4 >= 0.6).mean()),
                "ge_0.7": float((tr_t4 >= 0.7).mean()),
                "mean": float(tr_t4.mean()),
            },
        }
        print("[v3 Tanimoto diagnostics]", json.dumps(diag, indent=1), flush=True)

        meta = {
            "version": "v3_modcos_modent_ff",
            "pack": str(args.pack),
            "holdout": str(args.holdout),
            "n_mols": n_mols,
            "clean_lib": int(clean_lib.sum()),
            "train_k_s1": args.train_k_s1,
            "eval_k_s1": args.eval_k_s1,
            "max_s1_peaks": args.max_s1_peaks,
            "tanimoto_diag": diag,
            "seconds": time.monotonic() - t0,
            "scope": scope.report(),
        }
        (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"[done] analog_store_v3 written to {args.out} in {meta['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
