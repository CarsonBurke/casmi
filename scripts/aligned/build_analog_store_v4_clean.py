"""Build `analog_store_v4_clean`: 100% self-contained, zero-taint carrier-matched Stein-Scott + Exact Bipartite
Modified Cosine & Modified Spectral Entropy analog store strictly from `wpack2_p128_guarded` (CPU only, via `cpujob`).

Zero legacy taint & strict C3/series/processed-copy embargo:
  - Reads ONLY the cryptographically signed `wpack2_p128_guarded` view (`fit_guard.json` enforcing `holdout_z_np500`
    U `guard_rows.npy` U `guard_keys.parquet`).
  - Rebuilds `cc_off`, `cc_mz`, `cc_w` from scratch strictly using unguarded `ROLE_TRAIN` scans of `clean_lib`
    molecules (ZERO cloning of v1 carrier arrays!).
  - Excludes ALL `holdout_z_np500.prior U eval U s1 U H1 U guard_keys.parquet` keys AND all molecules that owned
    any `guard_rows.npy` scan (`mols["train"] == False` in `wpack2_p128_guarded`).
  - ZERO dependency on legacy `nb.npy` (`v1`) or `fp_retriever.pt` (`v2`): Stage 1 uses pure carrier-specific 0.01 Da
    Stein-Scott (`mz^0.5 * I^0.5`) fragment + neutral-loss (`>= 18 Da`) inverted index (`k_s1 = 256` eval, `128` train),
    Stage 2 rescores with exact 1-to-1 greedy bipartite `(0.5 * ModCos + 0.5 * ModEnt) * (nm / (nm + 2)) - 0.0005 * min(|dm|, 200)`
    (100% formula-free across both `train_nb` and all 9 eval panels).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi import receipt, usage
from casmi.aligned.analog_store import N_CARRIERS, TOL_DA_MIN, TOL_PPM, adduct_carrier_table
from casmi.aligned.holdout import NOVEL_Z, Holdout
from casmi.aligned.holdout import queries as holdout_queries
from casmi.aligned.pack import ROLE_TRAIN, STRUCTURES, WriterPack, key_ids
from casmi.chem import ELEMENT_MASSES
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CORPUS_SPECTRA = ROOT / "data/corpus/spectra_store"
NP500_DIR = ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = ROOT / "data/bench/np-series/input-v1/input/spectra_store"
H1_DIR = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"
DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_HOLDOUT = ROOT / "data/tmp/writer_lossless_20261123/holdout_z_np500.parquet"
DEFAULT_GUARD_ROWS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_rows.npy"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_C3_PANELS = ROOT / "data/tmp/c3_search_20261124/inputs/panels.json"
DEFAULT_FP_DIR = ROOT / "data/tmp/writer_analog_20261124/analog_store"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"

MAX_CC_PEAKS = 64
BIN_DA = 0.01
N_BINS = 200000
MZ_POW = 0.5
ADDUCT_SHIFTS = np.array([1.007276, 22.989218, 38.963158, -1.007276], dtype=np.float64)


@njit(cache=True, nogil=True)
def _merge_cc_peaks(mzs: np.ndarray, ws: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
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
def _build_cc_chunk(
    mols: np.ndarray,
    mol_sp_off: np.ndarray,
    mol_sp_rows: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    peak_off: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    cap: int,
):
    n_mols = len(mols)
    counts = np.zeros(n_mols * N_CARRIERS, np.int64)
    max_total = n_mols * N_CARRIERS * cap
    out_mz = np.empty(max_total, np.float32)
    out_w = np.empty(max_total, np.float32)
    pos = 0
    for ii in range(n_mols):
        m = int(mols[ii])
        sa, sb = int(mol_sp_off[m]), int(mol_sp_off[m + 1])
        for cc in range(N_CARRIERS):
            cnt = 0
            for si in range(sa, sb):
                r = int(mol_sp_rows[si])
                ad = int(s_adduct[r])
                if ad >= 0 and int(adduct_carrier[ad]) == cc:
                    cnt += int(peak_off[r + 1] - peak_off[r])
            if cnt == 0:
                continue
            buf_mz = np.empty(cnt, np.float32)
            buf_w = np.empty(cnt, np.float32)
            k = 0
            for si in range(sa, sb):
                r = int(mol_sp_rows[si])
                ad = int(s_adduct[r])
                if ad >= 0 and int(adduct_carrier[ad]) == cc:
                    pa, pb = int(peak_off[r]), int(peak_off[r + 1])
                    for p in range(pa, pb):
                        buf_mz[k] = p_mz[p]
                        buf_w[k] = p_w[p]
                        k += 1
            mm, mw = _merge_cc_peaks(buf_mz, buf_w, cap)
            n_keep = len(mm)
            counts[ii * N_CARRIERS + cc] = n_keep
            out_mz[pos : pos + n_keep] = mm
            out_w[pos : pos + n_keep] = mw
            pos += n_keep
    return counts, out_mz[:pos].copy(), out_w[:pos].copy()


@njit(cache=True, nogil=True)
def _precompute_lib_norm_peaks(clean_lib, cc_off, cc_mz, cc_w, m_mass):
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
def _build_ss_index(clean_lib, cc_off, cc_mz, cc_w, m_mass, max_peaks_per_cc):
    n_mols = len(clean_lib)
    f_cnt = np.zeros(N_CARRIERS * N_BINS, np.int32)
    l_cnt = np.zeros(N_CARRIERS * N_BINS, np.int32)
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
            ord_p = np.argsort(-tmp_sc)[:keep] if keep < n_val else np.arange(n_val)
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
def _bipartite_prenorm(q_mz, q_qw, q_ent, q_pmz, l_mz, l_qw, l_ent, l_pmz):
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
def _query_batch_clean(
    q_s1_off, q_s1_mz, q_s1_w,
    q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent,
    q_cc_pmz, q_neutral, q_excl_key,
    f_off, f_mol, f_mz, f_val, f_norm,
    l_off, l_mol, l_mz, l_val, l_norm,
    lib_off, lib_mz, lib_qw, lib_ent,
    m_mass, m_key, m_e180, drop_e180,
    k_s1, k_out, n_threads,
):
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
        best_sc = np.zeros(n_mols, np.float32)
        touched = np.empty(n_mols, np.int32)
        seen = np.zeros(n_mols, np.uint8)
        f_acc = np.zeros(n_mols, np.float32)
        l_acc = np.zeros(n_mols, np.float32)
        c_touch = np.empty(n_mols, np.int32)
        c_seen = np.zeros(n_mols, np.uint8)
        hi_m = np.empty(n_mols, np.int32)
        hi_s = np.empty(n_mols, np.float32)
        cand_buf = np.empty(k_s1 + 4, np.int32)
        cand_sc = np.empty(k_s1 + 4, np.float32)
        cand_c = np.empty(k_s1 + 4, np.float32)
        cand_e = np.empty(k_s1 + 4, np.float32)

        for qi in range(q_start, q_end):
            ek = q_excl_key[qi]
            n_t = 0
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
                    f_acc[m] = 0.0
                    l_acc[m] = 0.0
                    c_seen[m] = 0

            n_cand = 0
            if n_t > 0:
                if n_t <= k_s1:
                    for ti in range(n_t):
                        m = touched[ti]
                        if (ek != 0 and m_key[m] == ek) or (drop_e180 and m_e180[m]):
                            continue
                        cand_buf[n_cand] = m
                        n_cand += 1
                else:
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
                                n_cand += 1
                for ti in range(n_t):
                    m = touched[ti]
                    best_sc[m] = 0.0
                    seen[m] = 0

            if n_cand == 0:
                continue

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
                cand_sc[ci] = best_comb - 0.0005 * dm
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


def _pack_eval_queries(scans_per_q, max_s1: int = 32):
    nq = len(scans_per_q)
    s1_off = np.zeros(nq * N_CARRIERS + 1, np.int64)
    s2_off = np.zeros(nq * N_CARRIERS + 1, np.int64)
    q_cc_pmz = np.zeros((nq, N_CARRIERS), np.float64)
    q_neutral = np.zeros(nq, np.float64)
    s1_mzs, s1_ws = [], []
    s2_mzs, s2_qws, s2_ents = [], [], []
    p1 = p2 = 0
    for qi, scans in enumerate(scans_per_q):
        by_cc = [[] for _ in range(N_CARRIERS)]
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
    from scripts.editsearch.c3_mixed_pack import copy_guard

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--c3-panels", type=Path, default=DEFAULT_C3_PANELS)
    ap.add_argument("--fp-dir", type=Path, default=DEFAULT_FP_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--train-k-s1", type=int, default=128)
    ap.add_argument("--eval-k-s1", type=int, default=256)
    ap.add_argument("--max-s1-peaks", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    eval_dir = args.out / "eval_analogs"
    eval_dir.mkdir(exist_ok=True)

    with usage.Scope() as scope:
        # Load cryptographically guarded pack (fit_guard.json verified inside WriterPack!)
        pack = WriterPack(args.pack)
        assert pack.guard is not None, f"{args.pack} must be a signed fit_guard.json pack view!"
        n_mols = len(pack.molecules)
        m_key = np.load(args.pack / "m_key.npy")
        m_e180 = pack.molecules["e180"].to_numpy().astype(bool)
        m_train = pack.molecules["train"].to_numpy().astype(bool)
        m_mass = (pack.m_formula.astype(np.float64) @ np.asarray(ELEMENT_MASSES, np.float64)).astype(np.float64)

        has_sp = pack.molecules["spellings"].to_numpy() > 0
        m_canon_len = np.zeros(n_mols, np.int16)
        m_idx = np.flatnonzero(has_sp)
        sp0 = pack.m_sp[m_idx]
        m_canon_len[m_idx] = (pack.sp_off[sp0 + 1] - pack.sp_off[sp0]).astype(np.int16)

        st_corpus = SpectrumStore(CORPUS_SPECTRA)
        adduct_carrier = adduct_carrier_table(st_corpus.adducts.names)

        # Strict forbidden keys: holdout.prior U guard_keys U eval U s1 U H1
        h = Holdout.read(args.holdout)
        guard_rows = np.load(args.guard_rows)
        g_keys = key_ids(pl.read_parquet(args.guard_keys)["mkey"].drop_nulls().unique())
        components, blocked_roots, copy_info = copy_guard(ROOT / "data", args.c3_panels)
        if pack.guard["inputs"].get("v3_copy_closure", {}).get("v3_proof") != copy_info["v3_proof"]:
            raise ValueError("Pack fit_guard.json does not bind the current Omni V3 copy_closure proof!")
        ev_keys = key_ids(pack.molecules.filter(pl.col("mol_id").is_in(pack.queries["mol_id"].to_list()))["key"])
        h1_tbl = pl.read_parquet(ROOT / "data/tmp/writer_lossless_20261123/cands/h1/table.parquet")
        h1_keys = key_ids(h1_tbl.filter("positive")["ik14"].unique())
        forbidden = np.union1d(np.union1d(np.union1d(h.prior, g_keys), ev_keys), h1_keys)

        # Verify scan-level zero overlap with BOTH guard_rows AND V3 copy_guard on guarded ROLE_TRAIN!
        sp_ids = pl.read_parquet(args.pack / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        tr_mask_all = (np.asarray(pack.s_role) & ROLE_TRAIN) > 0
        assert not np.isin(sp_ids[tr_mask_all], guard_rows).any(), "LEAK: guard_rows in guarded pack ROLE_TRAIN!"
        assert not np.isin(components[sp_ids[tr_mask_all]], blocked_roots).any(), "LEAK: V3 copy_guard root in guarded pack ROLE_TRAIN!"
        copy_closed_owners = np.unique(pack.s_mol[np.isin(components[sp_ids], blocked_roots)])
        flagged_ids = np.array([1177898, 1867068, 981324, 1574339, 1574341, 1574345, 1858784], dtype=np.int64)
        assert not np.isin(flagged_ids, sp_ids[tr_mask_all]).any(), "LEAK: flagged copy-graph scan in guarded pack ROLE_TRAIN!"

        # clean_lib: strictly surviving training molecules in guarded pack, outside forbidden keys, with valid spelling
        clean_lib = m_train & (~np.isin(m_key, forbidden)) & has_sp & (m_canon_len > 0)
        assert not np.isin(m_key[clean_lib], forbidden).any(), "LEAK: forbidden key in clean_lib!"
        assert not clean_lib[copy_closed_owners].any(), "LEAK: V3 copy-closed scan owner in clean_lib!"
        print(f"[lib] total={n_mols} m_train={m_train.sum()} forbidden_keys={len(forbidden)} clean_lib={clean_lib.sum()}", flush=True)

        # 1. Build carrier-class merged peak bank FROM SCRATCH strictly on unguarded ROLE_TRAIN scans!
        t1 = time.monotonic()
        train_sp = np.flatnonzero(tr_mask_all & clean_lib[pack.s_mol])
        assert not np.isin(sp_ids[train_sp], guard_rows).any(), "LEAK: guard_rows in train_sp for cc bank!"
        assert not np.isin(components[sp_ids[train_sp]], blocked_roots).any(), "LEAK: V3 copy_guard scan in train_sp for cc bank!"
        order_m = np.argsort(pack.s_mol[train_sp], kind="mergesort")
        mol_sp_rows = train_sp[order_m].astype(np.int64)
        mol_counts = np.bincount(pack.s_mol[mol_sp_rows], minlength=n_mols)
        mol_sp_off = np.zeros(n_mols + 1, np.int64)
        np.cumsum(mol_counts, out=mol_sp_off[1:])

        cc_counts = np.zeros(n_mols * N_CARRIERS, np.int64)
        mz_parts, w_parts = [], []
        for a in range(0, n_mols, 16384):
            b = min(a + 16384, n_mols)
            cnt_c, mz_c, w_c = _build_cc_chunk(
                np.arange(a, b, dtype=np.int64), mol_sp_off, mol_sp_rows, pack.s_adduct, adduct_carrier,
                pack.peak_off, pack.p_mz, pack.p_w, MAX_CC_PEAKS,
            )
            cc_counts[a * N_CARRIERS : b * N_CARRIERS] = cnt_c
            mz_parts.append(mz_c)
            w_parts.append(w_c)
        cc_off = np.zeros(n_mols * N_CARRIERS + 1, np.int64)
        np.cumsum(cc_counts, out=cc_off[1:])
        cc_mz = np.concatenate(mz_parts)
        cc_w = np.concatenate(w_parts)
        # Drop any clean_lib molecule that has 0 merged peaks across all 4 carriers
        has_peaks = (cc_off[N_CARRIERS::N_CARRIERS] - cc_off[:-1:N_CARRIERS]) > 0
        clean_lib = clean_lib & has_peaks
        print(f"[cc_peaks] built from scratch: {len(cc_mz):,} peaks across {clean_lib.sum():,} clean_lib mols in {time.monotonic()-t1:.1f}s", flush=True)

        # Save core arrays
        np.save(args.out / "adduct_carrier.npy", adduct_carrier)
        np.save(args.out / "clean_lib.npy", clean_lib)
        np.save(args.out / "forbidden_keys.npy", forbidden)
        np.save(args.out / "cc_off.npy", cc_off)
        np.save(args.out / "cc_mz.npy", cc_mz)
        np.save(args.out / "cc_w.npy", cc_w)
        np.save(args.out / "m_mass.npy", m_mass)
        np.save(args.out / "m_e180.npy", m_e180)
        np.save(args.out / "m_canon_len.npy", m_canon_len)

        # 2. Pre-normalize library peaks & build Stage-1 Stein-Scott inverted index
        t2 = time.monotonic()
        lib_off, lib_mz, lib_qw, lib_ent = _precompute_lib_norm_peaks(clean_lib, cc_off, cc_mz, cc_w, m_mass)
        idx_tup = _build_ss_index(clean_lib, cc_off, cc_mz, cc_w, m_mass, args.max_s1_peaks)
        f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm, sel_off, sel_mz, sel_w = idx_tup
        print(f"[index] prenorm ({len(lib_mz):,}) + SS-0.01 (f={len(f_mol):,}, l={len(l_mol):,}) in {time.monotonic()-t2:.1f}s", flush=True)

        # 3. Build all 9 eval panels
        K_EVAL = 16

        def _pack_scans(sp_rows_list):
            out = []
            for rows in sp_rows_list:
                sc = []
                for r in rows[:9]:
                    cc = int(adduct_carrier[int(pack.s_adduct[int(r)])])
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

        def run_eval_panel(name: str, qids: np.ndarray, scans_list: list, excl_keys: np.ndarray, drop_e180: bool = False):
            tp = time.monotonic()
            q_s1_off, q_s1_mz, q_s1_w, q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent, q_cc_pmz, q_neutral = _pack_eval_queries(scans_list, max_s1=32)
            mols_out, sims_out = _query_batch_clean(
                q_s1_off, q_s1_mz, q_s1_w, q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent, q_cc_pmz, q_neutral, excl_keys,
                f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm,
                lib_off, lib_mz, lib_qw, lib_ent, m_mass, m_key, m_e180, drop_e180,
                args.eval_k_s1, K_EVAL, args.threads,
            )
            found = mols_out[mols_out >= 0]
            assert clean_lib[found].all(), f"LEAK: non-clean_lib mol in {name}!"
            assert not np.isin(m_key[found], forbidden).any(), f"LEAK: forbidden key in {name}!"
            if drop_e180:
                assert not m_e180[found].any(), f"LEAK: e180 in {name}!"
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
        run_eval_panel("h1", h1_q["qid"].to_numpy(), h1_scans, np.zeros(h1_q.height, np.uint64), False)
        run_eval_panel("h1_noe180", h1_q["qid"].to_numpy(), h1_scans, np.zeros(h1_q.height, np.uint64), True)

        # 4. Build train_nb / train_sim for ALL clean_lib molecules using the EXACT SAME self-contained engine!
        t_tr = time.monotonic()
        lib_mols = np.flatnonzero(clean_lib).astype(np.int32)
        K_TR = 32
        train_nb = np.full((n_mols, K_TR), -1, np.int32)
        train_sim = np.zeros((n_mols, K_TR, 2), np.float32)

        CHUNK = 32768
        for a in range(0, len(lib_mols), CHUNK):
            tc = time.monotonic()
            ms = lib_mols[a : a + CHUNK]
            nm = len(ms)
            q_s1_off = np.zeros(nm * N_CARRIERS + 1, np.int64)
            q_s2_off = np.zeros(nm * N_CARRIERS + 1, np.int64)
            q_cc_pmz = m_mass[ms, None] + ADDUCT_SHIFTS[None, :]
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

            nb_c, sim_c = _query_batch_clean(
                q_s1_off, q_s1_mz, q_s1_w, q_s2_off, q_s2_mz, q_s2_qw, q_s2_ent, q_cc_pmz, m_mass[ms], m_key[ms],
                f_off, f_mol, f_mz, f_val, f_norm, l_off, l_mol, l_mz, l_val, l_norm,
                lib_off, lib_mz, lib_qw, lib_ent, m_mass, m_key, m_e180, False,
                args.train_k_s1, K_TR, args.threads,
            )
            train_nb[ms] = nb_c
            train_sim[ms] = sim_c
            print(f"[train_nb] {a + nm:6d}/{len(lib_mols)} ({time.monotonic()-tc:.1f}s)", flush=True)

        # Strict audit assertions
        valid_tr = train_nb[lib_mols]
        found_tr = valid_tr[valid_tr >= 0]
        assert clean_lib[found_tr].all(), "LEAK: non-clean_lib neighbor in train_nb!"
        assert not np.isin(m_key[found_tr], forbidden).any(), "LEAK: forbidden key in train_nb!"
        for j in range(K_TR):
            col = train_nb[lib_mols, j]
            ok = col >= 0
            assert not (m_key[col[ok]] == m_key[lib_mols[ok]]).any(), f"LEAK: self-key in train_nb col {j}!"
        np.save(args.out / "train_nb.npy", train_nb)
        np.save(args.out / "train_sim.npy", train_sim)
        print(f"[train_nb] done in {time.monotonic()-t_tr:.1f}s; ge4={(train_nb[lib_mols, 3] >= 0).mean():.4f}", flush=True)

        # 5. Exact Morgan2-2048 Tanimoto diagnostics
        fp_bits = np.load(args.fp_dir / "m_fp2048_bits.npy", mmap_mode="r")
        fp_pop = np.load(args.fp_dir / "m_fp2048_pop.npy", mmap_mode="r")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

        def _tani_from_smiles(smiles_list: list[str], nb_mat: np.ndarray) -> dict:
            t1 = np.zeros(len(smiles_list), np.float32)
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
                t1[i] = float(sims[0])
                t4[i] = float(sims.max())
            return {
                "n": len(t4),
                "top1_ge_0.5": float((t1 >= 0.5).mean()),
                "top4_ge_0.5": float((t4 >= 0.5).mean()),
                "top4_ge_0.6": float((t4 >= 0.6).mean()),
                "top4_ge_0.7": float((t4 >= 0.7).mean()),
                "top4_mean": float(t4.mean()),
            }

        m_smi = dict(pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).iter_rows())
        cz_smi = [m_smi.get(int(mid), "") for mid in hq["mol_id"].to_list()]
        cz_pool = hq["pool"].to_numpy()
        ev_smi = [m_smi.get(int(mid), "") for mid in ev_q["mol_id"].to_list()]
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
            tr_t4[i] = float(np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0).max())

        diag = {
            "np500_mixed": _tani_from_smiles(np_q["smiles"].to_list(), np_nb),
            "np500_noe180": _tani_from_smiles(np_q["smiles"].to_list(), np_no180),
            "clean_z_all": _tani_from_smiles(cz_smi, cz_nb),
            "z_np_mixed": _tani_from_smiles([s for s, ok in zip(cz_smi, cz_pool == "z_np") if ok], cz_nb[cz_pool == "z_np"]),
            "z_other_mixed": _tani_from_smiles([s for s, ok in zip(cz_smi, cz_pool == "z_other") if ok], cz_nb[cz_pool == "z_other"]),
            "z_np_noe180": _tani_from_smiles([s for s, ok in zip(cz_smi, cz_pool == "z_np") if ok], cz_no180[cz_pool == "z_np"]),
            "eval_first1000": _tani_from_smiles(ev_smi[:1000], ev_nb[:1000]),
            "train_sample_1000": {
                "n": len(tr_t4),
                "top4_ge_0.5": float((tr_t4 >= 0.5).mean()),
                "top4_ge_0.6": float((tr_t4 >= 0.6).mean()),
                "top4_ge_0.7": float((tr_t4 >= 0.7).mean()),
                "top4_mean": float(tr_t4.mean()),
            },
        }
        print("[v4_clean Tanimoto diagnostics]", json.dumps(diag, indent=1), flush=True)

        meta = {
            "version": "v4_clean_self_contained_modcos_modent",
            "pack": str(args.pack),
            "pack_cohort_sha256": pack.guard["cohort_sha256"],
            "guard_rows_sha256": receipt.file_digest(args.guard_rows)["sha256"],
            "guard_keys_sha256": receipt.file_digest(args.guard_keys)["sha256"],
            "v3_copy_closure_sha256": copy_info["v3_proof"]["sha256"],
            "holdout_sha256": h.digest,
            "n_mols": n_mols,
            "clean_lib": int(clean_lib.sum()),
            "forbidden_keys": len(forbidden),
            "cc_peaks": int(len(cc_mz)),
            "audit": {
                "guarded_train_scans_in_cc": 0,
                "v3_copy_closed_scans_in_cc": 0,
                "v3_copy_closed_owners_in_clean_lib": 0,
                "forbidden_keys_in_clean_lib": 0,
                "legacy_v1_v2_used": False,
                "train_nb_embargo_hits": 0,
                "eval_analogs_embargo_hits": 0,
            },
            "tanimoto_diag": diag,
            "seconds": time.monotonic() - t0,
            "scope": scope.report(),
        }
        (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"[done] analog_store_v4_clean written to {args.out} in {meta['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
