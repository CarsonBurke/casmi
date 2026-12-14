from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from numba import njit, prange
from rdkit import Chem

from casmi.core._rdkit_workers import canon_ik_worker_chunk
from casmi.core.cache import random_access
from casmi.core.chem import ELECTRON, PROTON, normalize_adduct_alias, parse_adduct, tautomer_enumerator
from casmi.core.runtime import mp_context_clean, shard_workers
from casmi.models.generate import edits as gen_edits
from casmi.pipeline.crossfit import ROOT, analog_edits, c1_gate, panel

SCHEMA_VERSION = "analog_s2_v4"
ANALOG_INDEX_MMAP_SCHEMA = "analog_index_mmap_v5"
_ANALOG_CACHE_MIN_TRAIN_ROWS = 50_000
EXTLIB_CANON_CACHE = ROOT / "data/tmp/crossfit_20261212/extlib_canon_keys_v1.parquet"
LN4 = np.log(4.0)
FLOOR = 0.002
TOP_PEAKS = 128
TOL = 0.005
PPM_TOL = 15e-6
PK_SHRINK_K = 2.5
BIN_WIDTH = 0.02
N_BINS = 75000
MAX_MZ_BIN = BIN_WIDTH * (N_BINS - 1)


def _is_multimer_adduct(adduct: str | None) -> bool:
    if not adduct:
        return False
    s = normalize_adduct_alias(adduct) or adduct.strip()
    if len(s) >= 3 and s[0] == "[" and s[1].isdigit():
        i = 1
        while i < len(s) and s[i].isdigit():
            i += 1
        if i < len(s) and s[i] == "M" and int(s[1:i]) > 1:
            return True
    pa = parse_adduct(s)
    return pa is not None and pa.n_mol > 1


def _rep_quality_key(n_pk: int, adduct: str) -> tuple[int, int, int]:
    if 12 <= n_pk <= 80:
        band = 0
        dist = abs(n_pk - 40)
    elif 5 <= n_pk < 12:
        band = 1
        dist = 12 - n_pk
    elif 80 < n_pk <= 96:
        band = 1
        dist = n_pk - 80
    elif n_pk > 96:
        band = 2
        dist = n_pk - 96
    else:
        band = 3
        dist = 5 - n_pk
    canon_pen = 0 if adduct in ("[M+H]+", "[M-H]-") else 1
    return (band, canon_pen, dist)


def _is_gnps_sqrt_scaled(gnps_dir: Path, gmz: np.ndarray, gin: np.ndarray) -> bool:
    build_p = gnps_dir / "BUILD.json"
    if build_p.is_file():
        try:
            info = json.loads(build_p.read_text(encoding="utf-8"))
            fmt = str(info.get("format", "")).lower()
            if fmt:
                return "sqrt" in fmt
        except (OSError, ValueError, TypeError):
            pass
    n_sample = min(len(gin), 4096)
    if n_sample <= 0:
        return False
    sm = np.asarray(gmz[:n_sample], dtype=np.float32)
    si = np.asarray(gin[:n_sample], dtype=np.float32)
    pos = si[(sm > 0.0) & (si > 0.0)]
    if len(pos) == 0:
        return False
    return bool(float(pos.max()) <= 1.001 and float(np.median(pos)) > 0.08 and float(np.percentile(pos, 10)) > 0.02)


def build_edit_table() -> tuple[np.ndarray, list[str]]:
    masses: list[float] = []
    names: list[str] = []
    seen: set[tuple[str, int]] = set()
    for e in gen_edits.EDITS:
        dm = float(e.mass)
        if not np.isfinite(dm) or abs(dm) < 0.5:
            continue
        key_pos = (e.target, round(abs(dm) * 1000))
        if key_pos not in seen:
            seen.add(key_pos)
            masses.append(abs(dm))
            names.append(f"+{e.target}")
            masses.append(-abs(dm))
            names.append(f"-{e.target}")
    for ae_item in analog_edits.ALL_EDITS:
        dm = float(ae_item.mass)
        if not np.isfinite(dm) or abs(dm) < 0.5:
            continue
        if all(abs(abs(m) - abs(dm)) > 0.005 for m in masses):
            masses.append(abs(dm))
            names.append(f"+{ae_item.name}")
            masses.append(-abs(dm))
            names.append(f"-{ae_item.name}")
    extra = [
        ("H2", 2.01565),
        ("O", 15.99491),
        ("H2O", 18.01056),
        ("CO", 27.99491),
        ("C2H4", 28.03130),
        ("O2", 31.98983),
        ("CO2", 43.98983),
        ("SO3", 79.95681),
        ("HPO3", 79.96633),
        ("Cl_H", 33.96103),
        ("F_H", 17.99058),
    ]
    for ename, dm in extra:
        if all(abs(abs(m) - dm) > 0.005 for m in masses):
            masses.append(dm)
            names.append(f"+{ename}")
            masses.append(-dm)
            names.append(f"-{ename}")
    return np.asarray(masses, dtype=np.float64), names


EDIT_MASSES, EDIT_NAMES = build_edit_table()


def match_edit(delta_mass: float, ref_mass: float) -> tuple[bool, str]:
    tol = max(0.01, 10e-6 * max(abs(ref_mass), 200.0))
    if abs(delta_mass) <= tol:
        return True, "isomer"
    diffs = np.abs(EDIT_MASSES - delta_mass)
    idx = int(np.argmin(diffs))
    if diffs[idx] <= tol:
        return True, EDIT_NAMES[idx]
    return False, ""


@njit(cache=True)
def clean_weighted(mz: np.ndarray, intensity: np.ndarray, precursor: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    cut = precursor - 0.5 if np.isfinite(precursor) else 1e9
    mx = 0.0
    for i in range(n):
        if mz[i] < cut and intensity[i] > mx:
            mx = intensity[i]
    if mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = FLOOR * mx
    c = 0
    for i in range(n):
        if mz[i] < cut and intensity[i] >= thr:
            c += 1
    if c == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if mz[i] < cut and intensity[i] >= thr:
            idx[j] = i
            j += 1
    if c > TOP_PEAKS:
        vals = np.empty(c, np.float32)
        for i in range(c):
            vals[i] = intensity[idx[i]]
        ord_i = np.argsort(vals)[c - TOP_PEAKS :]
        sel = np.empty(TOP_PEAKS, np.int64)
        for i in range(TOP_PEAKS):
            sel[i] = idx[ord_i[i]]
        idx = sel
        c = TOP_PEAKS
    om = np.empty(c, np.float32)
    oi = np.empty(c, np.float32)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = intensity[idx[i]]
    ord_m = np.argsort(om)
    sm = np.empty(c, np.float32)
    si = np.empty(c, np.float32)
    s = 0.0
    for i in range(c):
        sm[i] = om[ord_m[i]]
        v = oi[ord_m[i]]
        si[i] = v
        s += v
    if s > 0.0:
        for i in range(c):
            si[i] /= s
    h = 0.0
    for i in range(c):
        if si[i] > 0.0:
            h -= si[i] * np.log(si[i])
    if h < 3.0:
        w = 0.25 + 0.25 * h
        s2 = 0.0
        for i in range(c):
            si[i] = si[i] ** w
            s2 += si[i]
        if s2 > 0.0:
            for i in range(c):
                si[i] /= s2
    return sm, si


@njit(cache=True)
def preclean_batch(
    all_mz: np.ndarray,
    all_in: np.ndarray,
    off: np.ndarray,
    precursors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(off) - 1
    out_mz = np.empty(len(all_mz), np.float32)
    out_in = np.empty(len(all_mz), np.float32)
    out_off = np.zeros(n + 1, np.int64)
    w = 0
    for i in range(n):
        a, b = off[i], off[i + 1]
        out_off[i] = w
        if b <= a:
            continue
        sm, si = clean_weighted(all_mz[a:b], all_in[a:b], precursors[i])
        k = len(sm)
        for t in range(k):
            out_mz[w + t] = sm[t]
            out_in[w + t] = si[t]
        w += k
    out_off[n] = w
    return out_mz[:w], out_in[:w], out_off


@njit(cache=True)
def _preclean_indexed(
    raw_mz: np.ndarray,
    m_off: np.ndarray,
    raw_in: np.ndarray,
    i_off: np.ndarray,
    local_idx: np.ndarray,
    precursors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(local_idx)
    cap = 0
    max_k = 0
    for i in range(n):
        r = local_idx[i]
        km = m_off[r + 1] - m_off[r]
        ki = i_off[r + 1] - i_off[r]
        kr = km if km < ki else ki
        if kr > max_k:
            max_k = kr
        cap += TOP_PEAKS if kr > TOP_PEAKS else kr
    out_mz = np.empty(cap, np.float32)
    out_in = np.empty(cap, np.float32)
    out_len = np.zeros(n, np.int32)
    if cap == 0:
        return out_mz, out_in, out_len
    buf_m = np.empty(max_k, np.float32)
    buf_i = np.empty(max_k, np.float32)
    w = 0
    for i in range(n):
        r = local_idx[i]
        ma = m_off[r]
        ia = i_off[r]
        km = m_off[r + 1] - ma
        ki = i_off[r + 1] - ia
        kr = km if km < ki else ki
        if kr <= 0:
            continue
        for t in range(kr):
            buf_m[t] = np.float32(raw_mz[ma + t])
            buf_i[t] = np.float32(raw_in[ia + t])
        sm, si = clean_weighted(buf_m[:kr], buf_i[:kr], precursors[i])
        k = len(sm)
        for t in range(k):
            out_mz[w + t] = sm[t]
            out_in[w + t] = si[t]
        out_len[i] = k
        w += k
    return out_mz[:w].copy(), out_in[:w].copy(), out_len


@njit(cache=True)
def modified_entropy_pair(
    m1: np.ndarray,
    a: np.ndarray,
    m2: np.ndarray,
    b: np.ndarray,
    shift: float,
    tol: float,
) -> tuple[float, float, float, int, int]:
    n1 = len(m1)
    n2 = len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0, 0.0, 0.0, 0, 0

    cap = n1 * n2 * 2
    if cap > 65536:
        cap = 65536
    ps = np.empty(cap, np.float64)
    pi = np.empty(cap, np.int32)
    pj = np.empty(cap, np.int32)
    pk = np.empty(cap, np.int8)

    k = 0
    start0 = 0
    for x in range(n1):
        mx = float(m1[x])
        tx = tol if tol > PPM_TOL * mx else PPM_TOL * mx
        while start0 < n2 and m2[start0] < mx - tx:
            start0 += 1
        y = start0
        while y < n2 and m2[y] <= mx + tx:
            if k < cap:
                ax = float(a[x])
                by = float(b[y])
                s = ax + by
                ps[k] = (s * np.log(s) - ax * np.log(ax) - by * np.log(by)) / LN4
                pi[k] = x
                pj[k] = y
                pk[k] = 0
                k += 1
            y += 1

    k_unsh = k
    do_shift = abs(shift) > tol
    if do_shift:
        start1 = 0
        for x in range(n1):
            mx = float(m1[x])
            target = mx - shift
            if target < -tol:
                continue
            ref_m = mx if mx > target else target
            tx = tol if tol > PPM_TOL * ref_m else PPM_TOL * ref_m
            while start1 < n2 and m2[start1] < target - tx:
                start1 += 1
            y = start1
            while y < n2 and m2[y] <= target + tx:
                if k < cap:
                    ax = float(a[x])
                    by = float(b[y])
                    s = ax + by
                    ps[k] = (s * np.log(s) - ax * np.log(ax) - by * np.log(by)) / LN4
                    pi[k] = x
                    pj[k] = y
                    pk[k] = 1
                    k += 1
                y += 1

    if k == 0:
        return 0.0, 0.0, 0.0, 0, 0

    ord_all = np.argsort(-ps[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    sim_joint = 0.0
    n_unsh = 0
    n_sh = 0
    for t in range(k):
        o = ord_all[t]
        ix = pi[o]
        iy = pj[o]
        if not u1[ix] and not u2[iy]:
            sim_joint += ps[o]
            u1[ix] = True
            u2[iy] = True
            if pk[o] == 0:
                n_unsh += 1
            else:
                n_sh += 1

    sim_unsh = 0.0
    if k_unsh > 0:
        ord0 = np.argsort(-ps[:k_unsh])
        u1[:] = False
        u2[:] = False
        for t in range(k_unsh):
            o = ord0[t]
            ix = pi[o]
            iy = pj[o]
            if not u1[ix] and not u2[iy]:
                sim_unsh += ps[o]
                u1[ix] = True
                u2[iy] = True

    sim_sh = sim_unsh
    if do_shift:
        sim_sh = 0.0
        k_sh = k - k_unsh
        if k_sh > 0:
            ord1 = np.argsort(-ps[k_unsh:k])
            u1[:] = False
            u2[:] = False
            for t in range(k_sh):
                o = k_unsh + ord1[t]
                ix = pi[o]
                iy = pj[o]
                if not u1[ix] and not u2[iy]:
                    sim_sh += ps[o]
                    u1[ix] = True
                    u2[iy] = True

    return sim_joint, sim_unsh, sim_sh, n_unsh, n_sh


@njit(parallel=True, cache=True)
def score_candidates_batch(
    q_mz: np.ndarray,
    q_in: np.ndarray,
    q_off: np.ndarray,
    q_pmz: np.ndarray,
    q_nm: np.ndarray,
    r_mz: np.ndarray,
    r_in: np.ndarray,
    r_off: np.ndarray,
    r_pmz: np.ndarray,
    r_nm: np.ndarray,
    pair_q: np.ndarray,
    pair_r: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = len(pair_q)
    s_joint = np.zeros(m, np.float32)
    s_unsh = np.zeros(m, np.float32)
    s_sh = np.zeros(m, np.float32)
    n_unsh = np.zeros(m, np.int16)
    n_sh = np.zeros(m, np.int16)
    for t in prange(m):
        qi = pair_q[t]
        ri = pair_r[t]
        qa, qb = q_off[qi], q_off[qi + 1]
        ra, rb = r_off[ri], r_off[ri + 1]
        if qb <= qa or rb <= ra:
            continue
        shift = float(q_pmz[qi] - r_pmz[ri])
        sj, su, ss, nu, ns = modified_entropy_pair(
            q_mz[qa:qb], q_in[qa:qb], r_mz[ra:rb], r_in[ra:rb], shift, tol
        )
        shift_nm = float(q_nm[qi] - r_nm[ri])
        if abs(shift_nm - shift) > 0.02:
            sj2, su2, ss2, nu2, ns2 = modified_entropy_pair(
                q_mz[qa:qb], q_in[qa:qb], r_mz[ra:rb], r_in[ra:rb], shift_nm, tol
            )
            if sj2 > sj:
                sj, su, ss, nu, ns = sj2, su2, ss2, nu2, ns2
        s_joint[t] = sj
        s_unsh[t] = su
        s_sh[t] = ss
        n_unsh[t] = nu
        n_sh[t] = ns
    return s_joint, s_unsh, s_sh, n_unsh, n_sh


@njit(cache=True)
def _gather_ragged_f32(vals: np.ndarray, off: np.ndarray, order: np.ndarray) -> np.ndarray:
    n = len(order)
    total = 0
    for j in range(n):
        idx = order[j]
        total += off[idx + 1] - off[idx]
    out = np.empty(total, np.float32)
    w = 0
    for j in range(n):
        idx = order[j]
        a = off[idx]
        b = off[idx + 1]
        for p in range(a, b):
            out[w] = vals[p]
            w += 1
    return out


@njit(cache=True)
def _pack_coalesced_coo(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    neutral_loss: bool,
    nm: np.ndarray | None = None,
    pol_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_spec = len(off) - 1
    max_len = 0
    for i in range(n_spec):
        d = off[i + 1] - off[i]
        if d > max_len:
            max_len = d
    if n_spec == 0 or max_len == 0:
        return np.zeros((2, 0), np.int64), np.zeros(0, np.float32)

    has_nm = nm is not None and len(nm) == n_spec
    bin_w = np.float64(BIN_WIDTH)
    max_mz = np.float64(MAX_MZ_BIN)
    buf_len = max_len * 2 if (neutral_loss and has_nm) else max_len
    tmp_b = np.empty(buf_len, np.int64)
    tmp_w = np.empty(buf_len, np.float32)

    total_nnz = 0
    for i in range(n_spec):
        a = off[i]
        b = off[i + 1]
        if b <= a:
            continue
        p_f64 = np.float64(pmz[i])
        use_dual_nl = False
        nm_shift = 0.0
        if neutral_loss and has_nm:
            nm_val = np.float64(nm[i])
            if np.isfinite(nm_val) and abs(p_f64 - nm_val) > 2.5:
                use_dual_nl = True
                nm_shift = nm_val + pol_sign * 1.007276466812
        k = 0
        is_sorted = True
        prev_b = -1
        if neutral_loss:
            for p in range(b - 1, a - 1, -1):
                if inten[p] <= np.float32(0.0):
                    continue
                mp = np.float64(mz[p])
                vx = p_f64 - mp
                if vx >= 0.0 and vx < max_mz:
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    tmp_b[k] = bi
                    k += 1
                if use_dual_nl:
                    vx2 = nm_shift - mp
                    if vx2 >= 0.0 and vx2 < max_mz:
                        bi2 = np.int64(np.floor(vx2 / bin_w + 0.5))
                        if bi2 < 0:
                            bi2 = 0
                        elif bi2 >= N_BINS:
                            bi2 = N_BINS - 1
                        if k > 0 and bi2 < prev_b:
                            is_sorted = False
                        prev_b = bi2
                        tmp_b[k] = bi2
                        k += 1
        else:
            for p in range(a, b):
                vx = np.float64(mz[p])
                if vx >= 0.0 and vx < max_mz and inten[p] > np.float32(0.0):
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    tmp_b[k] = bi
                    k += 1
        if k == 0:
            continue
        if not is_sorted:
            tmp_b[:k].sort()
        uniq = 1
        for j in range(1, k):
            if tmp_b[j] != tmp_b[j - 1]:
                uniq += 1
        total_nnz += uniq

    idx = np.empty((2, total_nnz), np.int64)
    wts = np.empty(total_nnz, np.float32)
    out_pos = 0
    for i in range(n_spec):
        a = off[i]
        b = off[i + 1]
        if b <= a:
            continue
        p_f64 = np.float64(pmz[i])
        use_dual_nl = False
        nm_shift = 0.0
        if neutral_loss and has_nm:
            nm_val = np.float64(nm[i])
            if np.isfinite(nm_val) and abs(p_f64 - nm_val) > 2.5:
                use_dual_nl = True
                nm_shift = nm_val + pol_sign * 1.007276466812
        k = 0
        is_sorted = True
        prev_b = -1
        norm_sq = 0.0
        if neutral_loss:
            for p in range(b - 1, a - 1, -1):
                if inten[p] <= np.float32(0.0):
                    continue
                mp = np.float64(mz[p])
                wi = np.sqrt(np.float32(inten[p]))
                vx = p_f64 - mp
                if vx >= 0.0 and vx < max_mz:
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    norm_sq += np.float64(wi) * np.float64(wi)
                    tmp_b[k] = bi
                    tmp_w[k] = wi
                    k += 1
                if use_dual_nl:
                    vx2 = nm_shift - mp
                    if vx2 >= 0.0 and vx2 < max_mz:
                        bi2 = np.int64(np.floor(vx2 / bin_w + 0.5))
                        if bi2 < 0:
                            bi2 = 0
                        elif bi2 >= N_BINS:
                            bi2 = N_BINS - 1
                        if k > 0 and bi2 < prev_b:
                            is_sorted = False
                        prev_b = bi2
                        w2 = np.float32(0.85 * wi)
                        norm_sq += np.float64(w2) * np.float64(w2)
                        tmp_b[k] = bi2
                        tmp_w[k] = w2
                        k += 1
        else:
            for p in range(a, b):
                vx = np.float64(mz[p])
                if vx >= 0.0 and vx < max_mz and inten[p] > np.float32(0.0):
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    wi = np.sqrt(np.float32(inten[p]))
                    norm_sq += np.float64(wi) * np.float64(wi)
                    tmp_b[k] = bi
                    tmp_w[k] = wi
                    k += 1
        if k == 0:
            continue
        inv_n = np.float32(1.0 / np.sqrt(norm_sq)) if norm_sq > 1e-12 else np.float32(0.0)
        if is_sorted:
            cur_b = tmp_b[0]
            cur_w = np.float32(tmp_w[0] * inv_n)
            for j in range(1, k):
                bj = tmp_b[j]
                wj = np.float32(tmp_w[j] * inv_n)
                if bj == cur_b:
                    cur_w = np.float32(cur_w + wj)
                else:
                    idx[0, out_pos] = i
                    idx[1, out_pos] = cur_b
                    wts[out_pos] = cur_w
                    out_pos += 1
                    cur_b = bj
                    cur_w = wj
            idx[0, out_pos] = i
            idx[1, out_pos] = cur_b
            wts[out_pos] = cur_w
            out_pos += 1
        else:
            ord_k = np.argsort(tmp_b[:k])
            cur_b = tmp_b[ord_k[0]]
            cur_w = np.float32(tmp_w[ord_k[0]] * inv_n)
            for j in range(1, k):
                oj = ord_k[j]
                bj = tmp_b[oj]
                wj = np.float32(tmp_w[oj] * inv_n)
                if bj == cur_b:
                    cur_w = np.float32(cur_w + wj)
                else:
                    idx[0, out_pos] = i
                    idx[1, out_pos] = cur_b
                    wts[out_pos] = cur_w
                    out_pos += 1
                    cur_b = bj
                    cur_w = wj
            idx[0, out_pos] = i
            idx[1, out_pos] = cur_b
            wts[out_pos] = cur_w
            out_pos += 1

    return idx, wts


@njit(cache=True)
def _pack_coalesced_csr(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    neutral_loss: bool,
    nm: np.ndarray | None = None,
    pol_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_spec = len(off) - 1
    crow = np.zeros(n_spec + 1, np.int64)
    max_len = 0
    for i in range(n_spec):
        d = off[i + 1] - off[i]
        if d > max_len:
            max_len = d
    if n_spec == 0 or max_len == 0:
        return crow, np.zeros(0, np.int32), np.zeros(0, np.float32)

    has_nm = nm is not None and len(nm) == n_spec
    bin_w = np.float64(BIN_WIDTH)
    max_mz = np.float64(MAX_MZ_BIN)
    buf_len = max_len * 2 if (neutral_loss and has_nm) else max_len
    tmp_b = np.empty(buf_len, np.int64)
    tmp_w = np.empty(buf_len, np.float32)

    total_nnz = 0
    for i in range(n_spec):
        a = off[i]
        b = off[i + 1]
        if b <= a:
            crow[i + 1] = total_nnz
            continue
        p_f64 = np.float64(pmz[i])
        use_dual_nl = False
        nm_shift = 0.0
        if neutral_loss and has_nm:
            nm_val = np.float64(nm[i])
            if np.isfinite(nm_val) and abs(p_f64 - nm_val) > 2.5:
                use_dual_nl = True
                nm_shift = nm_val + pol_sign * 1.007276466812
        k = 0
        is_sorted = True
        prev_b = -1
        if neutral_loss:
            for p in range(b - 1, a - 1, -1):
                if inten[p] <= np.float32(0.0):
                    continue
                mp = np.float64(mz[p])
                vx = p_f64 - mp
                if vx >= 0.0 and vx < max_mz:
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    tmp_b[k] = bi
                    k += 1
                if use_dual_nl:
                    vx2 = nm_shift - mp
                    if vx2 >= 0.0 and vx2 < max_mz:
                        bi2 = np.int64(np.floor(vx2 / bin_w + 0.5))
                        if bi2 < 0:
                            bi2 = 0
                        elif bi2 >= N_BINS:
                            bi2 = N_BINS - 1
                        if k > 0 and bi2 < prev_b:
                            is_sorted = False
                        prev_b = bi2
                        tmp_b[k] = bi2
                        k += 1
        else:
            for p in range(a, b):
                vx = np.float64(mz[p])
                if vx >= 0.0 and vx < max_mz and inten[p] > np.float32(0.0):
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    tmp_b[k] = bi
                    k += 1
        if k == 0:
            crow[i + 1] = total_nnz
            continue
        if not is_sorted:
            tmp_b[:k].sort()
        uniq = 1
        for j in range(1, k):
            if tmp_b[j] != tmp_b[j - 1]:
                uniq += 1
        total_nnz += uniq
        crow[i + 1] = total_nnz

    cols = np.empty(total_nnz, np.int32)
    wts = np.empty(total_nnz, np.float32)
    out_pos = 0
    for i in range(n_spec):
        a = off[i]
        b = off[i + 1]
        if b <= a:
            continue
        p_f64 = np.float64(pmz[i])
        use_dual_nl = False
        nm_shift = 0.0
        if neutral_loss and has_nm:
            nm_val = np.float64(nm[i])
            if np.isfinite(nm_val) and abs(p_f64 - nm_val) > 2.5:
                use_dual_nl = True
                nm_shift = nm_val + pol_sign * 1.007276466812
        k = 0
        is_sorted = True
        prev_b = -1
        norm_sq = 0.0
        if neutral_loss:
            for p in range(b - 1, a - 1, -1):
                if inten[p] <= np.float32(0.0):
                    continue
                mp = np.float64(mz[p])
                wi = np.sqrt(np.float32(inten[p]))
                vx = p_f64 - mp
                if vx >= 0.0 and vx < max_mz:
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    norm_sq += np.float64(wi) * np.float64(wi)
                    tmp_b[k] = bi
                    tmp_w[k] = wi
                    k += 1
                if use_dual_nl:
                    vx2 = nm_shift - mp
                    if vx2 >= 0.0 and vx2 < max_mz:
                        bi2 = np.int64(np.floor(vx2 / bin_w + 0.5))
                        if bi2 < 0:
                            bi2 = 0
                        elif bi2 >= N_BINS:
                            bi2 = N_BINS - 1
                        if k > 0 and bi2 < prev_b:
                            is_sorted = False
                        prev_b = bi2
                        wi2 = np.float32(0.85 * wi)
                        norm_sq += np.float64(wi2) * np.float64(wi2)
                        tmp_b[k] = bi2
                        tmp_w[k] = wi2
                        k += 1
        else:
            for p in range(a, b):
                vx = np.float64(mz[p])
                if vx >= 0.0 and vx < max_mz and inten[p] > np.float32(0.0):
                    bi = np.int64(np.floor(vx / bin_w + 0.5))
                    if bi < 0:
                        bi = 0
                    elif bi >= N_BINS:
                        bi = N_BINS - 1
                    if k > 0 and bi < prev_b:
                        is_sorted = False
                    prev_b = bi
                    wi = np.sqrt(np.float32(inten[p]))
                    norm_sq += np.float64(wi) * np.float64(wi)
                    tmp_b[k] = bi
                    tmp_w[k] = wi
                    k += 1
        if k == 0:
            continue
        inv_n = np.float32(1.0 / np.sqrt(norm_sq)) if norm_sq > 1e-12 else np.float32(0.0)
        if is_sorted:
            cur_b = tmp_b[0]
            cur_w = np.float32(tmp_w[0] * inv_n)
            for j in range(1, k):
                bj = tmp_b[j]
                wj = np.float32(tmp_w[j] * inv_n)
                if bj == cur_b:
                    cur_w = np.float32(cur_w + wj)
                else:
                    cols[out_pos] = np.int32(cur_b)
                    wts[out_pos] = cur_w
                    out_pos += 1
                    cur_b = bj
                    cur_w = wj
            cols[out_pos] = np.int32(cur_b)
            wts[out_pos] = cur_w
            out_pos += 1
        else:
            ord_k = np.argsort(tmp_b[:k])
            cur_b = tmp_b[ord_k[0]]
            cur_w = np.float32(tmp_w[ord_k[0]] * inv_n)
            for j in range(1, k):
                oj = ord_k[j]
                bj = tmp_b[oj]
                wj = np.float32(tmp_w[oj] * inv_n)
                if bj == cur_b:
                    cur_w = np.float32(cur_w + wj)
                else:
                    cols[out_pos] = np.int32(cur_b)
                    wts[out_pos] = cur_w
                    out_pos += 1
                    cur_b = bj
                    cur_w = wj
            cols[out_pos] = np.int32(cur_b)
            wts[out_pos] = cur_w
            out_pos += 1

    return crow, cols, wts


def _build_sparse_csr(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    *,
    neutral_loss: bool,
    device: torch.device,
    nm: np.ndarray | None = None,
    pol_sign: float = 1.0,
) -> torch.Tensor:
    n_spec = len(off) - 1
    if n_spec == 0 or len(mz) == 0:
        crow_t = torch.zeros(n_spec + 1, dtype=torch.int32, device=device)
        col_t = torch.zeros(0, dtype=torch.int32, device=device)
        val_t = torch.zeros(0, dtype=torch.float32, device=device)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*", category=UserWarning)
            return torch.sparse_csr_tensor(
                crow_t, col_t, val_t, size=(n_spec, N_BINS), device=device, check_invariants=False
            )
    crow_np, col_np, wts_np = _pack_coalesced_csr(
        np.ascontiguousarray(mz, dtype=np.float32),
        np.ascontiguousarray(inten, dtype=np.float32),
        np.ascontiguousarray(off, dtype=np.int64),
        np.ascontiguousarray(pmz, dtype=np.float64),
        bool(neutral_loss),
        np.ascontiguousarray(nm, dtype=np.float64) if nm is not None else None,
        float(pol_sign),
    )
    use_i32 = int(crow_np[-1]) < 2_000_000_000
    crow_t = torch.from_numpy(crow_np.astype(np.int32, copy=False) if use_i32 else crow_np).to(device)
    col_t = torch.from_numpy(col_np if use_i32 else col_np.astype(np.int64, copy=False)).to(device)
    val_t = torch.from_numpy(wts_np).to(device)
    del crow_np, col_np, wts_np
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*", category=UserWarning)
        return torch.sparse_csr_tensor(
            crow_t, col_t, val_t, size=(n_spec, N_BINS), device=device, check_invariants=False
        )


def _apply_bin_smooth(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x.clone()
    out = x.clone()
    out[:-1] += 0.25 * x[1:]
    out[1:] += 0.25 * x[:-1]
    return out


def _build_sparse_coo(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    *,
    neutral_loss: bool,
    device: torch.device,
    nm: np.ndarray | None = None,
    pol_sign: float = 1.0,
) -> torch.Tensor:
    n_spec = len(off) - 1
    if n_spec == 0 or len(mz) == 0:
        idx_t = torch.zeros((2, 0), dtype=torch.int64, device=device)
        val_t = torch.zeros(0, dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(
            idx_t, val_t, size=(n_spec, N_BINS), device=device, check_invariants=False, is_coalesced=True
        )
    idx_np, wts_np = _pack_coalesced_coo(
        np.ascontiguousarray(mz, dtype=np.float32),
        np.ascontiguousarray(inten, dtype=np.float32),
        np.ascontiguousarray(off, dtype=np.int64),
        np.ascontiguousarray(pmz, dtype=np.float64),
        bool(neutral_loss),
        np.ascontiguousarray(nm, dtype=np.float64) if nm is not None else None,
        float(pol_sign),
    )
    idx_t = torch.from_numpy(idx_np).to(device)
    val_t = torch.from_numpy(wts_np).to(device)
    del idx_np, wts_np
    return torch.sparse_coo_tensor(
        idx_t, val_t, size=(n_spec, N_BINS), device=device, check_invariants=False, is_coalesced=True
    )


def _build_dense_queries(
    mz: np.ndarray,
    inten: np.ndarray,
    off: np.ndarray,
    pmz: np.ndarray,
    *,
    neutral_loss: bool,
    device: torch.device,
    nm: np.ndarray | None = None,
    pol_sign: float = 1.0,
) -> torch.Tensor:
    n_spec = len(off) - 1
    out = torch.zeros((N_BINS, n_spec), dtype=torch.float32, device=device)
    if n_spec == 0 or len(mz) == 0:
        return out
    counts = np.diff(off)
    col_idx = np.repeat(np.arange(n_spec, dtype=np.int64), counts)
    mz_f64 = np.asarray(mz, dtype=np.float64)
    in_f32 = np.asarray(inten, dtype=np.float32)
    pmz_f64 = np.asarray(pmz, dtype=np.float64)
    vals_x = np.repeat(pmz_f64, counts) - mz_f64 if neutral_loss else mz_f64
    ok = (vals_x >= 0.0) & (vals_x < MAX_MZ_BIN) & (in_f32 > np.float32(0.0))
    c_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    if ok.any():
        c_parts.append(col_idx[ok])
        b_parts.append(np.clip(np.floor(vals_x[ok] / BIN_WIDTH + 0.5).astype(np.int64), 0, N_BINS - 1))
        w_parts.append(np.sqrt(in_f32[ok]))
    if neutral_loss and nm is not None:
        nm_f64 = np.asarray(nm, dtype=np.float64)
        dual_spec = np.isfinite(nm_f64) & (np.abs(pmz_f64 - nm_f64) > 2.5)
        if dual_spec.any():
            nm_shift = nm_f64 + float(pol_sign) * 1.007276466812
            dual_pk = np.repeat(dual_spec, counts)
            vals_x2 = np.repeat(nm_shift, counts) - mz_f64
            ok2 = dual_pk & (vals_x2 >= 0.0) & (vals_x2 < MAX_MZ_BIN) & (in_f32 > np.float32(0.0))
            if ok2.any():
                c_parts.append(col_idx[ok2])
                b_parts.append(np.clip(np.floor(vals_x2[ok2] / BIN_WIDTH + 0.5).astype(np.int64), 0, N_BINS - 1))
                w_parts.append((np.float32(0.85) * np.sqrt(in_f32[ok2])).astype(np.float32))
    if not c_parts:
        return out
    c0 = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts)
    b0 = b_parts[0] if len(b_parts) == 1 else np.concatenate(b_parts)
    w0 = w_parts[0] if len(w_parts) == 1 else np.concatenate(w_parts)

    norms = np.zeros(n_spec, dtype=np.float64)
    np.add.at(norms, c0, (w0.astype(np.float64)) ** 2)
    inv_norm = np.divide(1.0, np.sqrt(norms), out=np.zeros_like(norms), where=norms > 1e-12).astype(np.float32)
    w0 = w0 * inv_norm[c0]

    flat_idx = torch.from_numpy(b0 * n_spec + c0).to(device)
    wts_t = torch.from_numpy(w0).to(device)
    out.view(-1).scatter_add_(0, flat_idx, wts_t)
    return _apply_bin_smooth(out)


def _load_own_map() -> dict[str, str]:
    p = ROOT / "data/corpus/structures.parquet"
    if not p.is_file():
        return {}
    struct = pl.read_parquet(p, columns=["key", "train_ik14s"])
    own = (
        struct.select(pl.concat_list("key", "train_ik14s").alias("ik14"), "key")
        .explode("ik14", empty_as_null=True)
        .drop_nulls("ik14")
        .filter(pl.col("ik14") != "")
        .unique(["ik14", "key"])
    )
    return dict(zip(own["ik14"].to_list(), own["key"].to_list(), strict=True))


@dataclass
class PolarityIndex:
    pol: int
    row_ids: np.ndarray
    keys: np.ndarray
    ik14s: np.ndarray
    adducts: np.ndarray
    pmz: np.ndarray
    nm: np.ndarray
    mz: np.ndarray
    inten: np.ndarray
    off: np.ndarray
    coo_frag: torch.Tensor | None
    coo_nl: torch.Tensor | None
    adducts_norm: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.adducts_norm is None:
            cache: dict[str, str] = {}
            out = np.empty(len(self.adducts), dtype=object)
            for i, a in enumerate(self.adducts):
                s = str(a)
                v = cache.get(s)
                if v is None:
                    v = sys.intern(normalize_adduct_alias(s))
                    cache[s] = v
                out[i] = v
            self.adducts_norm = out


def _canon_ik_chunk(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    taut = tautomer_enumerator(max_tautomers=16)
    out: list[tuple[str, str]] = []
    for ik, smi in pairs:
        if not smi:
            out.append((ik, ik))
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out.append((ik, ik))
            continue
        Chem.RemoveStereochemistry(m)
        try:
            ck = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or ik
        except (ValueError, RuntimeError):
            ck = ik
        out.append((ik, ck))
    return out


def _resolve_extlib_canon_map(
    ik_to_smi: dict[str, str],
    own_map: dict[str, str],
    cache_path: Path | None = EXTLIB_CANON_CACHE,
    workers: int | None = None,
    *,
    write_cache: bool = True,
    shared_cache: dict[str, str] | None = None,
    fallback_map: dict[str, str] | None = None,
) -> dict[str, str]:
    cached: dict[str, str] = dict(shared_cache) if shared_cache is not None else {}
    if cache_path is not None and cache_path.is_file():
        df = pl.read_parquet(cache_path)
        for raw_ik, ck in zip(df["raw_ik14"].to_list(), df["canon_key"].to_list(), strict=True):
            cached.setdefault(raw_ik, ck)
    missing = [
        (ik, smi)
        for ik, smi in ik_to_smi.items()
        if ik not in own_map and ik not in cached and (fallback_map is None or ik not in fallback_map)
    ]
    if missing:
        n_workers = shard_workers(8) if workers is None else int(workers)
        if len(missing) < 512 or n_workers <= 1:
            resolved = _canon_ik_chunk(missing)
        else:
            step = max(256, (len(missing) + n_workers * 4 - 1) // (n_workers * 4))
            chunks = [missing[i : i + step] for i in range(0, len(missing), step)]
            ctx = mp_context_clean()
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                parts = list(ex.map(canon_ik_worker_chunk, chunks))
            resolved = [x for p in parts for x in p]
        for ik, ck in resolved:
            cached[ik] = ck
        if write_cache and cache_path is not None:
            tmp_path: str | None = None
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(dir=cache_path.parent, prefix=f".{cache_path.name}.", suffix=".tmp")
                os.close(fd)
                pl.DataFrame({"raw_ik14": list(cached.keys()), "canon_key": list(cached.values())}).write_parquet(
                    tmp_path
                )
                os.replace(tmp_path, cache_path)
                tmp_path = None
            except OSError:
                pass
            finally:
                if tmp_path is not None and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    if shared_cache is not None:
        shared_cache.update(cached)
    out = dict(own_map)
    for ik in ik_to_smi:
        if ik not in out:
            if ik in cached:
                out[ik] = cached[ik]
            elif fallback_map is not None and ik in fallback_map:
                out[ik] = fallback_map[ik]
            else:
                out[ik] = ik
    return out


def _load_gnps_extlib(
    gnps_dir: Path,
    own_map: dict[str, str],
    ext_max_reps: int,
    ext_smiles: dict[str, str],
    *,
    cache_path: Path | None = EXTLIB_CANON_CACHE,
    write_cache: bool = True,
    shared_cache: dict[str, str] | None = None,
    fallback_map: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    meta = pl.read_parquet(
        gnps_dir / "ext_meta.parquet",
        columns=["inchikey14", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz"],
    )
    gmz = np.load(gnps_dir / "ext_mz.npy", mmap_mode="r")
    gin = np.load(gnps_dir / "ext_in.npy", mmap_mode="r")
    sqrt_scaled = _is_gnps_sqrt_scaled(gnps_dir, gmz, gin)
    iks = meta["inchikey14"].fill_null("").to_list()
    smis = meta["normalized_smiles"].fill_null("").to_list()
    ik_to_smi = {ik: s for ik, s in zip(iks, smis, strict=True) if ik and s}
    canon_map = _resolve_extlib_canon_map(
        ik_to_smi,
        own_map,
        cache_path=cache_path,
        write_cache=write_cache,
        shared_cache=shared_cache,
        fallback_map=fallback_map,
    )
    adds = meta["adduct"].fill_null("").to_list()
    modes = meta["ionization_mode"].fill_null("").to_list()
    pmzs = meta["precursor_mz"].to_numpy().astype(np.float64)
    pols = np.array([c1_gate.polarity_code(m, a) for m, a in zip(modes, adds, strict=True)], dtype=np.int8)
    mult_cache: dict[str, bool] = {}
    nms = np.array(
        [c1_gate.query_neutral_mass(p, a, hidden_electron_shift=False, pol=int(pc)) for p, a, pc in zip(pmzs, adds, pols, strict=True)],
        dtype=np.float64,
    )
    npk = np.sum((gmz > 0.0) & (gin > 0.0), axis=1).astype(np.int32)
    by_group: dict[tuple[str, int], list[int]] = {}
    for r in range(meta.height):
        ik = iks[r]
        s = smis[r]
        p = int(pols[r])
        a_r = adds[r]
        is_mult = mult_cache.get(a_r)
        if is_mult is None:
            is_mult = _is_multimer_adduct(a_r)
            mult_cache[a_r] = is_mult
        if is_mult or not ik or not s or p == 0 or not np.isfinite(nms[r]) or npk[r] < 2:
            continue
        k = canon_map.get(ik, ik)
        if k not in ext_smiles:
            ext_smiles[k] = s
        by_group.setdefault((k, p), []).append(r)
    chosen: list[int] = []
    for rlist in by_group.values():
        if len(rlist) <= ext_max_reps:
            chosen.extend(rlist)
            continue
        rlist.sort(key=lambda r: _rep_quality_key(int(npk[r]), adds[r]))
        picked = [rlist[0]]
        seen_add = {adds[rlist[0]]}
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            if adds[r] not in seen_add:
                picked.append(r)
                seen_add.add(adds[r])
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            if r not in picked:
                picked.append(r)
        chosen.extend(picked)
    sel = np.array(sorted(chosen), dtype=np.int64)
    if len(sel) == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        empty_d = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int32)
        empty_p = np.zeros(0, dtype=np.int8)
        empty_o = np.zeros(0, dtype=object)
        return empty_f, empty_f, empty_i, empty_p, empty_d, empty_d, empty_o, empty_o, empty_o
    mz_parts, in_parts, len_parts = [], [], []
    step = 20_000
    for lo in range(0, len(sel), step):
        sub_idx = sel[lo : lo + step]
        sub_m = np.asarray(gmz[sub_idx], dtype=np.float32)
        sub_i = np.asarray(gin[sub_idx], dtype=np.float32)
        mask = (sub_m > 0.0) & (sub_i > 0.0)
        counts = mask.sum(axis=1).astype(np.int64)
        off_b = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
        mz_sel = sub_m[mask]
        in_sel = sub_i[mask]
        if sqrt_scaled:
            in_sel = in_sel * in_sel
        cmz_b, cin_b, coff_b = preclean_batch(mz_sel, in_sel, off_b, pmzs[sub_idx])
        mz_parts.append(cmz_b)
        in_parts.append(cin_b)
        len_parts.append(np.diff(coff_b).astype(np.int32))
    c_ik = np.asarray([sys.intern(iks[r]) for r in sel], dtype=object)
    c_key = np.asarray([sys.intern(canon_map.get(iks[r], iks[r])) for r in sel], dtype=object)
    c_add = np.asarray([sys.intern(adds[r]) for r in sel], dtype=object)
    return (
        np.concatenate(mz_parts),
        np.concatenate(in_parts),
        np.concatenate(len_parts),
        pols[sel],
        pmzs[sel],
        nms[sel],
        c_ik,
        c_key,
        c_add,
    )


def _load_massbank_extlib(
    mb_path: Path,
    own_map: dict[str, str],
    ext_max_reps: int,
    ext_smiles: dict[str, str],
    *,
    cache_path: Path | None = EXTLIB_CANON_CACHE,
    write_cache: bool = True,
    shared_cache: dict[str, str] | None = None,
    fallback_map: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mb = pl.read_parquet(
        mb_path,
        columns=[
            "inchikey",
            "smiles",
            "precursor_mz",
            "exact_mass",
            "adduct",
            "ion_mode",
            "ms_type",
            "instrument_type",
            "collision_energy",
            "num_peaks",
            "mzs",
            "intensities",
        ],
    ).filter(
        (pl.col("ms_type") == "MS2")
        & (pl.col("num_peaks") >= 2)
        & pl.col("precursor_mz").is_not_null()
        & pl.col("inchikey").is_not_null()
        & pl.col("smiles").is_not_null()
    )
    iks_full = mb["inchikey"].to_list()
    smis = mb["smiles"].to_list()
    adds = mb["adduct"].fill_null("").to_list()
    modes = mb["ion_mode"].fill_null("").to_list()
    insts = mb["instrument_type"].fill_null("").to_list()
    ces = mb["collision_energy"].fill_null("").to_list()
    pmzs = mb["precursor_mz"].to_numpy().astype(np.float64)
    emass = mb["exact_mass"].fill_null(float("nan")).to_numpy().astype(np.float64)
    npk = mb["num_peaks"].to_numpy().astype(np.int32)
    pols = np.array([c1_gate.polarity_code(m, a) for m, a in zip(modes, adds, strict=True)], dtype=np.int8)
    nms = np.empty(mb.height, dtype=np.float64)
    for r in range(mb.height):
        if adds[r]:
            nms[r] = c1_gate.query_neutral_mass(pmzs[r], adds[r], hidden_electron_shift=False, pol=int(pols[r]))
        elif np.isfinite(emass[r]):
            nms[r] = emass[r]
        else:
            nms[r] = c1_gate.query_neutral_mass(pmzs[r], "", hidden_electron_shift=False, pol=int(pols[r]))

    by_group: dict[tuple[str, int], list[int]] = {}
    iks = [s[:14] if len(s) >= 14 else "" for s in iks_full]
    ik_to_smi = {ik: s for ik, s in zip(iks, smis, strict=True) if ik and s}
    canon_map = _resolve_extlib_canon_map(
        ik_to_smi,
        own_map,
        cache_path=cache_path,
        write_cache=write_cache,
        shared_cache=shared_cache,
        fallback_map=fallback_map,
    )
    mult_cache: dict[str, bool] = {}
    for r in range(mb.height):
        ik = iks[r]
        s = smis[r]
        p = int(pols[r])
        a_r = adds[r]
        is_mult = mult_cache.get(a_r)
        if is_mult is None:
            is_mult = _is_multimer_adduct(a_r)
            mult_cache[a_r] = is_mult
        if is_mult or not ik or not s or p == 0 or not np.isfinite(nms[r]):
            continue
        k = canon_map.get(ik, ik)
        if k not in ext_smiles:
            ext_smiles[k] = s
        by_group.setdefault((k, p), []).append(r)

    chosen: list[int] = []
    for rlist in by_group.values():
        if len(rlist) <= ext_max_reps:
            chosen.extend(rlist)
            continue
        rlist.sort(key=lambda r: _rep_quality_key(int(npk[r]), adds[r]))
        picked = [rlist[0]]
        seen_ic = {(insts[rlist[0]], ces[rlist[0]])}
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            ic = (insts[r], ces[r])
            if ic not in seen_ic:
                picked.append(r)
                seen_ic.add(ic)
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            if r not in picked:
                picked.append(r)
        chosen.extend(picked)

    sel = np.array(sorted(chosen), dtype=np.int64)
    if len(sel) == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        empty_d = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int32)
        empty_p = np.zeros(0, dtype=np.int8)
        empty_o = np.zeros(0, dtype=object)
        return empty_f, empty_f, empty_i, empty_p, empty_d, empty_d, empty_o, empty_o, empty_o

    sub_df = mb[sel]
    mzs_list = sub_df["mzs"].to_list()
    ins_list = sub_df["intensities"].to_list()
    mz_flat = np.concatenate([np.asarray(x, dtype=np.float32) for x in mzs_list])
    in_flat = np.concatenate([np.asarray(x, dtype=np.float32) for x in ins_list])
    lens_raw = np.array([len(x) for x in mzs_list], dtype=np.int64)
    off_raw = np.concatenate([[0], np.cumsum(lens_raw, dtype=np.int64)])
    cmz, cin, coff = preclean_batch(mz_flat, in_flat, off_raw, pmzs[sel])
    c_ik = np.asarray([sys.intern(iks[r]) for r in sel], dtype=object)
    c_key = np.asarray([sys.intern(canon_map.get(iks[r], iks[r])) for r in sel], dtype=object)
    c_add = np.asarray([sys.intern(adds[r]) for r in sel], dtype=object)
    return (
        cmz,
        cin,
        np.diff(coff).astype(np.int32),
        pols[sel],
        pmzs[sel],
        nms[sel],
        c_ik,
        c_key,
        c_add,
    )


def _load_open_lib_v2(
    open_lib_dir: Path,
    own_map: dict[str, str],
    ext_max_reps: int,
    ext_smiles: dict[str, str],
    *,
    skip_keys: set[str] | None = None,
    skip_libs: set[str] | None = None,
    alt_keys_by_key: dict[str, set[str]] | None = None,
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
]:
    sp_path = open_lib_dir / "spectra.parquet"
    st_path = open_lib_dir / "structures.parquet"
    empty = (
        np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.int8),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.empty(0, dtype=object),
        np.empty(0, dtype=object),
        np.empty(0, dtype=object),
    )
    if not sp_path.is_file() or not st_path.is_file():
        return empty
    sp_schema = set(pq.read_schema(sp_path).names)
    st_schema = set(pq.read_schema(st_path).names)
    sp_cols = ["mol_id", "adduct", "precursor_mz", "mz", "intensity"]
    for oc in ("mode", "high_res", "lib", "instrument", "n_peaks"):
        if oc in sp_schema:
            sp_cols.append(oc)
    st_cols = ["mol_id", "key", "smiles"]
    if "mass" in st_schema:
        st_cols.append("mass")
    if "train_ik14s" in st_schema:
        st_cols.append("train_ik14s")
    sp_lf = pl.scan_parquet(sp_path).select(sp_cols)
    if "high_res" in sp_schema:
        sp_lf = sp_lf.filter(pl.col("high_res").fill_null(False))
    if skip_libs and "lib" in sp_schema:
        sp_lf = sp_lf.filter(~pl.col("lib").is_in(list(skip_libs)))
    st_df = pl.scan_parquet(st_path).select(st_cols).collect()
    if alt_keys_by_key is not None and "train_ik14s" in st_df.columns:
        for k_s, tiks in zip(st_df["key"].fill_null("").to_list(), st_df["train_ik14s"].to_list(), strict=True):
            if k_s and tiks:
                kc = own_map.get(k_s, k_s)
                aset = alt_keys_by_key.setdefault(kc, set())
                aset.add(k_s)
                for t in tiks:
                    if t:
                        aset.add(str(t))
        st_df = st_df.drop("train_ik14s")
    joined = (
        sp_lf.join(st_df.lazy(), on="mol_id", how="inner")
        .filter(
            pl.col("smiles").is_not_null()
            & (pl.col("smiles").cast(pl.String).str.len_chars() > 0)
            & pl.col("key").is_not_null()
            & (pl.col("key").cast(pl.String).str.len_chars() > 0)
            & pl.col("precursor_mz").is_not_null()
            & pl.col("precursor_mz").cast(pl.Float64).is_finite()
            & (pl.col("precursor_mz").cast(pl.Float64) > 0.0)
        )
        .collect()
    )
    if joined.height == 0:
        return empty
    keys_raw = joined["key"].cast(pl.String).to_list()
    smis_raw = joined["smiles"].cast(pl.String).to_list()
    adds_raw = joined["adduct"].cast(pl.String).fill_null("").to_list()
    modes_raw = joined["mode"].cast(pl.String).fill_null("").to_list() if "mode" in joined.columns else [""] * joined.height
    insts_raw = joined["instrument"].cast(pl.String).fill_null("").to_list() if "instrument" in joined.columns else [""] * joined.height
    pmzs = joined["precursor_mz"].cast(pl.Float64).to_numpy()
    masses = joined["mass"].cast(pl.Float64).fill_null(np.nan).to_numpy() if "mass" in joined.columns else np.full(joined.height, np.nan)
    mzs_l = joined["mz"].to_list()
    ins_l = joined["intensity"].to_list()
    pols = np.array([c1_gate.polarity_code(m, a) for m, a in zip(modes_raw, adds_raw, strict=True)], dtype=np.int8)
    nms = np.empty(joined.height, dtype=np.float64)
    by_grp: dict[tuple[str, int], list[int]] = {}
    for r in range(joined.height):
        p = int(pols[r])
        a = adds_raw[r]
        if p == 0 or _is_multimer_adduct(a):
            nms[r] = np.nan
            continue
        k = own_map.get(keys_raw[r], keys_raw[r])
        if skip_keys is not None and k in skip_keys:
            nms[r] = np.nan
            continue
        m_arr = mzs_l[r]
        if m_arr is None or len(m_arr) < 2:
            nms[r] = np.nan
            continue
        mv = float(masses[r])
        if not np.isfinite(mv) or mv <= 0.0:
            mv = c1_gate.query_neutral_mass(float(pmzs[r]), a, pol=p)
        if not np.isfinite(mv) or mv <= 0.0:
            nms[r] = np.nan
            continue
        nms[r] = mv
        ext_smiles.setdefault(k, smis_raw[r])
        by_grp.setdefault((k, p), []).append(r)
    chosen: list[int] = []
    for _, rlist in by_grp.items():
        if len(rlist) <= ext_max_reps:
            chosen.extend(rlist)
            continue
        rlist.sort(key=lambda r: _rep_quality_key(len(mzs_l[r] or ()), adds_raw[r]))
        picked = [rlist[0]]
        seen_ia = {(insts_raw[rlist[0]], adds_raw[rlist[0]])}
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            ia = (insts_raw[r], adds_raw[r])
            if ia not in seen_ia:
                picked.append(r)
                seen_ia.add(ia)
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            if r not in picked:
                picked.append(r)
        chosen.extend(picked)
    if not chosen:
        return empty
    cmz_l: list[np.ndarray] = []
    cin_l: list[np.ndarray] = []
    clen = np.empty(len(chosen), dtype=np.int32)
    sel = np.asarray(chosen, dtype=np.int64)
    for j, r in enumerate(chosen):
        ma = np.asarray(mzs_l[r] or (), dtype=np.float32)
        ia = np.asarray(ins_l[r] or (), dtype=np.float32)
        k_n = min(len(ma), len(ia))
        cm, ci = clean_weighted(ma[:k_n], ia[:k_n], float(pmzs[r]))
        cmz_l.append(cm)
        cin_l.append(ci)
        clen[j] = len(cm)
    c_ik = np.asarray([sys.intern(keys_raw[r]) for r in chosen], dtype=object)
    c_key = np.asarray([sys.intern(own_map.get(keys_raw[r], keys_raw[r])) for r in chosen], dtype=object)
    c_add = np.asarray([sys.intern(adds_raw[r]) for r in chosen], dtype=object)
    return (
        np.concatenate(cmz_l) if cmz_l else np.zeros(0, dtype=np.float32),
        np.concatenate(cin_l) if cin_l else np.zeros(0, dtype=np.float32),
        clen,
        pols[sel],
        pmzs[sel],
        nms[sel],
        c_ik,
        c_key,
        c_add,
    )


def _load_extra_ms2_parquet(
    pq_path: Path,
    own_map: dict[str, str],
    ext_max_reps: int,
    ext_smiles: dict[str, str],
    *,
    skip_sources: set[str] | None = None,
    alt_keys_by_key: dict[str, set[str]] | None = None,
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
]:
    empty = (
        np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.int8),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.empty(0, dtype=object),
        np.empty(0, dtype=object),
        np.empty(0, dtype=object),
    )
    if not pq_path.is_file():
        return empty
    schema = set(pq.read_schema(pq_path).names)
    mz_col = "ms2_mzs" if "ms2_mzs" in schema else ("mz" if "mz" in schema else None)
    in_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in schema else ("intensity" if "intensity" in schema else None)
    smi_col = "normalized_smiles" if "normalized_smiles" in schema else ("smiles" if "smiles" in schema else None)
    key_col = "metric_key" if "metric_key" in schema else ("key" if "key" in schema else ("inchikey14" if "inchikey14" in schema else None))
    if not mz_col or not in_col or not smi_col or not key_col or "precursor_mz" not in schema:
        return empty
    sel_cols = [mz_col, in_col, smi_col, key_col, "precursor_mz"]
    for oc in ("inchikey14", "ik14", "raw_ik14", "train_ik14s", "source", "adduct", "ionization_mode", "mode", "instrument_type", "instrument", "exact_mass", "mass", "high_res", "admissible", "is_dimer"):
        if oc in schema and oc not in sel_cols:
            sel_cols.append(oc)
    lf = pl.scan_parquet(pq_path).select(sel_cols)
    if "high_res" in schema:
        lf = lf.filter(pl.col("high_res").fill_null(False))
    if "admissible" in schema:
        lf = lf.filter(pl.col("admissible").fill_null(False))
    if skip_sources and "source" in schema:
        lf = lf.filter(~pl.col("source").fill_null("").is_in(list(skip_sources)))
    df = lf.filter(
        pl.col(smi_col).is_not_null()
        & (pl.col(smi_col).cast(pl.String).str.len_chars() > 0)
        & pl.col(key_col).is_not_null()
        & (pl.col(key_col).cast(pl.String).str.len_chars() > 0)
        & pl.col("precursor_mz").is_not_null()
        & pl.col("precursor_mz").cast(pl.Float64).is_finite()
        & (pl.col("precursor_mz").cast(pl.Float64) > 0.0)
    ).collect()
    if df.height == 0:
        return empty
    keys_raw = df[key_col].cast(pl.String).to_list()
    ik_c = "inchikey14" if "inchikey14" in df.columns else ("ik14" if "ik14" in df.columns else None)
    iks_raw = df[ik_c].cast(pl.String).fill_null("").to_list() if ik_c else [""] * df.height
    raw_iks = df["raw_ik14"].cast(pl.String).fill_null("").to_list() if "raw_ik14" in df.columns else [""] * df.height
    train_iks = df["train_ik14s"].to_list() if "train_ik14s" in df.columns else [None] * df.height
    smis_raw = df[smi_col].cast(pl.String).to_list()
    adds_raw = df["adduct"].cast(pl.String).fill_null("").to_list() if "adduct" in df.columns else [""] * df.height
    mode_c = "ionization_mode" if "ionization_mode" in df.columns else ("mode" if "mode" in df.columns else None)
    modes_raw = df[mode_c].cast(pl.String).fill_null("").to_list() if mode_c else [""] * df.height
    inst_c = "instrument_type" if "instrument_type" in df.columns else ("instrument" if "instrument" in df.columns else None)
    insts_raw = df[inst_c].cast(pl.String).fill_null("").to_list() if inst_c else [""] * df.height
    mass_c = "mass" if "mass" in df.columns else ("exact_mass" if "exact_mass" in df.columns else None)
    masses = df[mass_c].cast(pl.Float64).fill_null(np.nan).to_numpy() if mass_c else np.full(df.height, np.nan)
    pmzs = df["precursor_mz"].cast(pl.Float64).to_numpy()
    mzs_l = df[mz_col].to_list()
    ins_l = df[in_col].to_list()
    is_dimers = (
        df["is_dimer"].cast(pl.Boolean, strict=False).fill_null(False).to_list()
        if "is_dimer" in df.columns
        else [False] * df.height
    )
    pols = np.array([c1_gate.polarity_code(m, a) for m, a in zip(modes_raw, adds_raw, strict=True)], dtype=np.int8)
    nms = np.empty(df.height, dtype=np.float64)
    by_grp: dict[tuple[str, int], list[int]] = {}
    for r in range(df.height):
        p = int(pols[r])
        a = adds_raw[r]
        if p == 0 or is_dimers[r] or _is_multimer_adduct(a) or mzs_l[r] is None or len(mzs_l[r]) < 2:
            nms[r] = np.nan
            continue
        mv = float(masses[r])
        if not np.isfinite(mv) or mv <= 0.0:
            mv = c1_gate.query_neutral_mass(float(pmzs[r]), a, pol=p)
        if not np.isfinite(mv) or mv <= 0.0:
            nms[r] = np.nan
            continue
        nms[r] = mv
        k = own_map.get(keys_raw[r], keys_raw[r])
        ext_smiles.setdefault(k, smis_raw[r])
        if alt_keys_by_key is not None:
            aset = alt_keys_by_key.setdefault(k, set())
            aset.add(keys_raw[r])
            if iks_raw[r]:
                aset.add(iks_raw[r])
            if raw_iks[r]:
                aset.add(raw_iks[r])
            if train_iks[r]:
                for t in train_iks[r]:
                    if t:
                        aset.add(str(t))
        by_grp.setdefault((k, p), []).append(r)
    chosen: list[int] = []
    for _, rlist in by_grp.items():
        if len(rlist) <= ext_max_reps:
            chosen.extend(rlist)
            continue
        rlist.sort(key=lambda r: _rep_quality_key(len(mzs_l[r] or ()), adds_raw[r]))
        picked = [rlist[0]]
        seen_ia = {(insts_raw[rlist[0]], adds_raw[rlist[0]])}
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            ia = (insts_raw[r], adds_raw[r])
            if ia not in seen_ia:
                picked.append(r)
                seen_ia.add(ia)
        for r in rlist[1:]:
            if len(picked) >= ext_max_reps:
                break
            if r not in picked:
                picked.append(r)
        chosen.extend(picked)
    if not chosen:
        return empty
    cmz_l: list[np.ndarray] = []
    cin_l: list[np.ndarray] = []
    clen = np.empty(len(chosen), dtype=np.int32)
    sel = np.asarray(chosen, dtype=np.int64)
    for j, r in enumerate(chosen):
        ma = np.asarray(mzs_l[r] or (), dtype=np.float32)
        ia = np.asarray(ins_l[r] or (), dtype=np.float32)
        k_n = min(len(ma), len(ia))
        cm, ci = clean_weighted(ma[:k_n], ia[:k_n], float(pmzs[r]))
        cmz_l.append(cm)
        cin_l.append(ci)
        clen[j] = len(cm)
    c_ik = np.asarray([sys.intern(iks_raw[r] or keys_raw[r]) for r in chosen], dtype=object)
    c_key = np.asarray([sys.intern(own_map.get(keys_raw[r], keys_raw[r])) for r in chosen], dtype=object)
    c_add = np.asarray([sys.intern(adds_raw[r]) for r in chosen], dtype=object)
    return (
        np.concatenate(cmz_l) if cmz_l else np.zeros(0, dtype=np.float32),
        np.concatenate(cin_l) if cin_l else np.zeros(0, dtype=np.float32),
        clen,
        pols[sel],
        pmzs[sel],
        nms[sel],
        c_ik,
        c_key,
        c_add,
    )


def _stat_fp(role: str, p: Path | None) -> tuple[str, str, int, int] | None:
    if p is None:
        return None
    pp = Path(p)
    if not pp.exists():
        return None
    try:
        rp = pp.resolve()
        st = rp.stat()
    except OSError:
        return None
    return (role, str(rp), int(st.st_size), int(st.st_mtime_ns))


def _analog_cache_sigs(
    train_path: Path,
    *,
    max_reps: int,
    ext_gnps_dir: Path | None,
    ext_mb_path: Path | None,
    ext_open_lib_dir: Path | None,
    extra_ms2_parquets: list[Path] | tuple[Path, ...] | None,
    ext_max_reps: int,
    ext_canon_cache: Path | None,
    use_own_map: bool,
) -> tuple[str, str]:
    fps: list[tuple[str, str, int, int]] = []
    for item in (
        _stat_fp("train", train_path),
        _stat_fp("mb", ext_mb_path),
        _stat_fp("canon", ext_canon_cache),
    ):
        if item is not None:
            fps.append(item)
    if ext_gnps_dir is not None and Path(ext_gnps_dir).exists():
        gd = Path(ext_gnps_dir)
        for nm in ("ext_meta.parquet", "ext_mz.npy", "ext_in.npy"):
            item = _stat_fp(f"gnps:{nm}", gd / nm)
            if item is not None:
                fps.append(item)
    if ext_open_lib_dir is not None and Path(ext_open_lib_dir).exists():
        od = Path(ext_open_lib_dir)
        for nm in ("spectra.parquet", "structures.parquet"):
            item = _stat_fp(f"open:{nm}", od / nm)
            if item is not None:
                fps.append(item)
    for idx_e, ep in enumerate(extra_ms2_parquets or ()):
        item = _stat_fp(f"extra:{idx_e}", ep)
        if item is not None:
            fps.append(item)
    if use_own_map:
        item = _stat_fp("own_struct", ROOT / "data/corpus/structures.parquet")
        if item is not None:
            fps.append(item)
    base_params = f"{ANALOG_INDEX_MMAP_SCHEMA}|{SCHEMA_VERSION}|{int(max_reps)}|{int(ext_max_reps)}|{int(bool(use_own_map))}"
    exact_parts = [base_params] + [f"{r}|{rp}|{sz}|{mt}" for r, rp, sz, mt in fps]
    port_parts = [base_params] + [f"{r}|{Path(rp).name}|{sz}" for r, rp, sz, _ in fps]
    exact_sig = hashlib.sha256("\n".join(exact_parts).encode("utf-8")).hexdigest()[:24]
    port_sig = hashlib.sha256("\n".join(port_parts).encode("utf-8")).hexdigest()[:24]
    return exact_sig, port_sig


def _pack_str_array(arr: np.ndarray) -> tuple[list[str], np.ndarray]:
    vocab: list[str] = []
    vmap: dict[str, int] = {}
    idx = np.empty(len(arr), dtype=np.int32)
    for i, raw in enumerate(arr.tolist()):
        s = str(raw)
        vid = vmap.get(s)
        if vid is None:
            vid = len(vocab)
            vmap[s] = vid
            vocab.append(s)
        idx[i] = vid
    return vocab, idx


def _unpack_str_array(vocab: list[str], idx: np.ndarray) -> np.ndarray:
    interned = [sys.intern(s) for s in vocab]
    out = np.empty(len(idx), dtype=object)
    for i, vid in enumerate(idx.tolist()):
        out[i] = interned[vid]
    return out


def _save_analog_index_cache(
    idx_obj: AnalogIndex,
    cache_dir: Path,
    exact_sig: str,
    port_sig: str,
) -> None:
    tmp_dir: Path | None = None
    try:
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=cache_dir.parent, prefix=f".{cache_dir.name}.", suffix=".tmp"))
        pol_meta: dict[str, dict[str, int]] = {}
        for pol, p_tag in ((1, "pos"), (-1, "neg")):
            pidx = idx_obj.by_pol[pol]
            np.save(tmp_dir / f"{p_tag}_row_ids.npy", np.asarray(pidx.row_ids, dtype=np.int64))
            np.save(tmp_dir / f"{p_tag}_pmz.npy", np.asarray(pidx.pmz, dtype=np.float64))
            np.save(tmp_dir / f"{p_tag}_nm.npy", np.asarray(pidx.nm, dtype=np.float64))
            np.save(tmp_dir / f"{p_tag}_mz.npy", np.asarray(pidx.mz, dtype=np.float32))
            np.save(tmp_dir / f"{p_tag}_inten.npy", np.asarray(pidx.inten, dtype=np.float32))
            np.save(tmp_dir / f"{p_tag}_off.npy", np.asarray(pidx.off, dtype=np.int64))
            str_vocabs: dict[str, list[str]] = {}
            for s_name, s_arr in (("keys", pidx.keys), ("ik14s", pidx.ik14s), ("adducts", pidx.adducts)):
                voc, v_idx = _pack_str_array(s_arr)
                str_vocabs[s_name] = voc
                np.save(tmp_dir / f"{p_tag}_{s_name}_idx.npy", v_idx)
            (tmp_dir / f"{p_tag}_vocabs.json").write_text(json.dumps(str_vocabs), encoding="utf-8")
            for c_name, tensor in (("frag", pidx.coo_frag), ("nl", pidx.coo_nl)):
                assert tensor is not None
                crow_np = tensor.crow_indices().detach().cpu().numpy()
                col_np = tensor.col_indices().detach().cpu().numpy()
                val_np = tensor.values().detach().cpu().numpy()
                np.save(tmp_dir / f"{p_tag}_{c_name}_crow.npy", crow_np)
                np.save(tmp_dir / f"{p_tag}_{c_name}_col.npy", col_np)
                np.save(tmp_dir / f"{p_tag}_{c_name}_val.npy", val_np)
            pol_meta[p_tag] = {
                "n_reps": int(len(pidx.row_ids)),
                "n_peaks": int(len(pidx.mz)),
            }
        maps_payload = {
            "ext_smiles": idx_obj.ext_smiles,
            "ref_smiles": idx_obj.ref_smiles,
            "alt_keys_by_key": {k: sorted(v) for k, v in idx_obj.alt_keys_by_key.items()},
            "own_map": idx_obj.own_map if idx_obj.use_own_map else {},
        }
        (tmp_dir / "maps.json").write_text(json.dumps(maps_payload), encoding="utf-8")
        meta = {
            "schema": ANALOG_INDEX_MMAP_SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "exact_sig": exact_sig,
            "port_sig": port_sig,
            "n_ext_reps": int(idx_obj.n_ext_reps),
            "use_own_map": bool(idx_obj.use_own_map),
            "pols": pol_meta,
        }
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        try:
            os.replace(tmp_dir, cache_dir)
            tmp_dir = None
        except OSError:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir = None
    except OSError:
        pass
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _try_load_analog_index_cache(
    idx_obj: AnalogIndex,
    cand_dir: Path,
    *,
    exact_sig: str | None,
    port_sig: str,
    coo_dev: torch.device,
) -> bool:
    meta_p = cand_dir / "meta.json"
    maps_p = cand_dir / "maps.json"
    if not (meta_p.is_file() and maps_p.is_file()):
        return False
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if meta.get("schema") != ANALOG_INDEX_MMAP_SCHEMA or meta.get("schema_version") != SCHEMA_VERSION:
        return False
    if exact_sig is not None:
        if meta.get("exact_sig") != exact_sig:
            return False
    elif meta.get("port_sig") != port_sig:
        return False
    try:
        maps = json.loads(maps_p.read_text(encoding="utf-8"))
        by_pol: dict[int, PolarityIndex] = {}
        for pol, p_tag in ((1, "pos"), (-1, "neg")):
            row_p = np.load(cand_dir / f"{p_tag}_row_ids.npy", mmap_mode="r")
            pmz_p = np.load(cand_dir / f"{p_tag}_pmz.npy", mmap_mode="r")
            nm_p = np.load(cand_dir / f"{p_tag}_nm.npy", mmap_mode="r")
            mz_p = np.load(cand_dir / f"{p_tag}_mz.npy", mmap_mode="r")
            in_p = np.load(cand_dir / f"{p_tag}_inten.npy", mmap_mode="r")
            off_p = np.load(cand_dir / f"{p_tag}_off.npy", mmap_mode="r")
            for arr in (row_p, pmz_p, nm_p, mz_p, in_p, off_p):
                random_access(arr)
            vocabs = json.loads((cand_dir / f"{p_tag}_vocabs.json").read_text(encoding="utf-8"))
            key_p = _unpack_str_array(vocabs["keys"], np.load(cand_dir / f"{p_tag}_keys_idx.npy"))
            ik_p = _unpack_str_array(vocabs["ik14s"], np.load(cand_dir / f"{p_tag}_ik14s_idx.npy"))
            add_p = _unpack_str_array(vocabs["adducts"], np.load(cand_dir / f"{p_tag}_adducts_idx.npy"))
            n_spec = len(off_p) - 1
            csr_pair: list[torch.Tensor] = []
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Sparse CSR tensor support is in beta state.*",
                    category=UserWarning,
                )
                for c_name in ("frag", "nl"):
                    crow_t = torch.from_numpy(np.load(cand_dir / f"{p_tag}_{c_name}_crow.npy")).to(coo_dev)
                    col_t = torch.from_numpy(np.load(cand_dir / f"{p_tag}_{c_name}_col.npy")).to(coo_dev)
                    val_t = torch.from_numpy(np.load(cand_dir / f"{p_tag}_{c_name}_val.npy")).to(coo_dev)
                    csr_pair.append(
                        torch.sparse_csr_tensor(
                            crow_t,
                            col_t,
                            val_t,
                            size=(n_spec, N_BINS),
                            device=coo_dev,
                            check_invariants=False,
                        )
                    )
            by_pol[pol] = PolarityIndex(
                pol=pol,
                row_ids=row_p,
                keys=key_p,
                ik14s=ik_p,
                adducts=add_p,
                pmz=pmz_p,
                nm=nm_p,
                mz=mz_p,
                inten=in_p,
                off=off_p,
                coo_frag=csr_pair[0],
                coo_nl=csr_pair[1],
            )
    except Exception:
        return False
    idx_obj.own_map = dict(maps.get("own_map", {})) if idx_obj.use_own_map else {}
    idx_obj.ext_smiles = dict(maps.get("ext_smiles", {}))
    idx_obj.ref_smiles = dict(maps.get("ref_smiles", {}))
    idx_obj.alt_keys_by_key = {k: set(v) for k, v in maps.get("alt_keys_by_key", {}).items()}
    idx_obj.n_ext_reps = int(meta.get("n_ext_reps", 0))
    idx_obj.by_pol = by_pol
    return True


class AnalogIndex:
    def __init__(
        self,
        train_path: Path,
        *,
        max_reps: int = 4,
        device: str = "cuda",
        ext_gnps_dir: Path | None = None,
        ext_mb_path: Path | None = None,
        ext_open_lib_dir: Path | None = None,
        extra_ms2_parquets: list[Path] | tuple[Path, ...] | None = None,
        ext_max_reps: int = 2,
        ext_canon_cache: Path | None = EXTLIB_CANON_CACHE,
        write_ext_canon_cache: bool = True,
        offload_coo: bool = False,
        use_own_map: bool = True,
        cache_dir: Path | None = None,
        use_cache: bool = True,
    ) -> None:
        t0 = time.time()
        req_dev = torch.device(device)
        self.device = req_dev if (req_dev.type == "cuda" and torch.cuda.is_available()) else torch.device("cpu")
        self.offload_coo = bool(offload_coo) and self.device.type == "cuda"
        self.use_own_map = bool(use_own_map)
        self.own_map: dict[str, str] = {}
        self.ext_smiles: dict[str, str] = {}
        self.ref_smiles: dict[str, str] = {}
        self.alt_keys_by_key: dict[str, set[str]] = {}
        self.n_ext_reps: int = 0

        cache_enabled = bool(use_cache) and (
            os.environ.get("CASMI_ANALOG_INDEX_CACHE", "1").strip().lower() not in ("0", "false", "off")
        )
        coo_dev = torch.device("cpu") if self.offload_coo else self.device
        exact_sig = ""
        port_sig = ""
        target_cache_dir: Path | None = None
        if cache_enabled:
            exact_sig, port_sig = _analog_cache_sigs(
                train_path,
                max_reps=max_reps,
                ext_gnps_dir=ext_gnps_dir,
                ext_mb_path=ext_mb_path,
                ext_open_lib_dir=ext_open_lib_dir,
                extra_ms2_parquets=extra_ms2_parquets,
                ext_max_reps=ext_max_reps,
                ext_canon_cache=ext_canon_cache,
                use_own_map=use_own_map,
            )
            tr_p = Path(train_path)
            cand_dirs: list[tuple[Path, str | None]] = []
            if cache_dir is not None:
                cand_dirs.append((Path(cache_dir), exact_sig))
                cand_dirs.append((Path(cache_dir), None))
            for sib_base in (tr_p.parent, tr_p.parent.parent):
                sib_d = sib_base / "analog_index_v5.mmap"
                if sib_d.is_dir():
                    cand_dirs.append((sib_d, None))
            default_cache_dir = ROOT / "data/cache/analog_index_v5" / exact_sig
            cand_dirs.append((default_cache_dir, exact_sig))
            for c_dir, req_exact in cand_dirs:
                if _try_load_analog_index_cache(
                    self,
                    c_dir,
                    exact_sig=req_exact,
                    port_sig=port_sig,
                    coo_dev=coo_dev,
                ):
                    print(
                        f"[AnalogIndex] ready in {time.time() - t0:.1f}s (cached) on {self.device}: "
                        f"pos={len(self.by_pol[1].row_ids):,}, neg={len(self.by_pol[-1].row_ids):,} reps, "
                        f"ext_smiles={len(self.ext_smiles):,}",
                        flush=True,
                    )
                    return
            target_cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir

        self.own_map = _load_own_map() if use_own_map else {}

        pf = pq.ParquetFile(train_path)
        avail_cols = set(pf.schema_arrow.names)
        sel_cols = ["inchikey14", "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev"]
        has_smi = "normalized_smiles" in avail_cols
        if has_smi:
            sel_cols.append("normalized_smiles")
        has_npk = "num_peaks" in avail_cols
        if has_npk:
            sel_cols.append("num_peaks")
        meta = pl.scan_parquet(train_path).select(sel_cols).collect()
        n_total = meta.height

        if has_npk and meta["num_peaks"].null_count() == 0:
            npk = meta["num_peaks"].to_numpy().astype(np.int32, copy=False)
        else:
            npk_parts = []
            for batch in pf.iter_batches(batch_size=300_000, columns=["ms2_mzs"]):
                npk_parts.append(np.diff(batch.column("ms2_mzs").offsets.to_numpy()).astype(np.int32))
            npk = np.concatenate(npk_parts) if npk_parts else np.zeros(0, dtype=np.int32)
            del npk_parts

        mode_list = meta["ionization_mode"].to_list()
        add_list = meta["adduct"].to_list()
        pmz_arr = meta["precursor_mz"].to_numpy().astype(np.float64)
        ik_list = meta["inchikey14"].fill_null("").to_list()
        smi_list = meta["normalized_smiles"].fill_null("").to_list() if has_smi else None
        inst_list = meta["instrument_type"].fill_null("").to_list()
        ce_list = meta["collision_energy_ev"].to_list()
        del meta

        pol_cache: dict[tuple[str | None, str | None], int] = {}
        pol_arr = np.empty(n_total, dtype=np.int8)
        for r in range(n_total):
            key_mp = (mode_list[r], add_list[r])
            pv = pol_cache.get(key_mp)
            if pv is None:
                pv = c1_gate.polarity_code(key_mp[0], key_mp[1])
                pol_cache[key_mp] = pv
            pol_arr[r] = pv
        del mode_list, pol_cache

        nm_cache: dict[tuple[str | None, int], tuple[float, float, float, bool]] = {}
        nm_arr = np.full(n_total, np.nan, dtype=np.float64)
        is_mult_arr = np.zeros(n_total, dtype=np.bool_)
        for r in range(n_total):
            p_val = pmz_arr[r]
            if not np.isfinite(p_val):
                continue
            key_ap = (add_list[r], int(pol_arr[r]))
            coeff = nm_cache.get(key_ap)
            if coeff is None:
                default_add = "[M-H]-" if key_ap[1] < 0 else "[M+H]+"
                add_s = normalize_adduct_alias(str(key_ap[0] or default_add)) or default_add
                pa_obj = parse_adduct(add_s)
                mult_flag = _is_multimer_adduct(add_s)
                if pa_obj is not None:
                    coeff = (
                        float(abs(pa_obj.charge)),
                        float(pa_obj.charge * ELECTRON - pa_obj.delta_mass),
                        float(pa_obj.n_mol),
                        mult_flag,
                    )
                elif key_ap[1] < 0:
                    coeff = (1.0, PROTON, 1.0, mult_flag)
                else:
                    coeff = (1.0, -PROTON, 1.0, mult_flag)
                nm_cache[key_ap] = coeff
            nm_arr[r] = (p_val * coeff[0] + coeff[1]) / coeff[2]
            is_mult_arr[r] = coeff[3]
        del nm_cache

        chosen_rows: list[int] = []
        by_group: dict[tuple[str, int], list[int]] = {}
        train_key_map: dict[str, str] = {}
        for r in range(n_total):
            ik = ik_list[r]
            if ik and ik not in train_key_map:
                train_key_map[ik] = self.own_map.get(ik, ik)
            p = int(pol_arr[r])
            if is_mult_arr[r] or not ik or p == 0 or not np.isfinite(nm_arr[r]) or npk[r] < 2:
                continue
            if smi_list is not None and smi_list[r]:
                k = self.own_map.get(ik, ik)
                if k not in self.ref_smiles:
                    self.ref_smiles[k] = smi_list[r]
            by_group.setdefault((ik, p), []).append(r)
        del is_mult_arr

        for _, rlist in by_group.items():
            if len(rlist) <= max_reps:
                chosen_rows.extend(rlist)
                continue
            rlist.sort(key=lambda r, _npk=npk, _add=add_list: _rep_quality_key(int(_npk[r]), str(_add[r] or "")))
            picked = [rlist[0]]
            picked_set = {rlist[0]}
            seen_inst = {str(inst_list[rlist[0]])}
            seen_inst_add = {(str(inst_list[rlist[0]]), str(add_list[rlist[0]] or ""))}
            seen_ce = {str(ce_list[rlist[0]])}
            for r in rlist[1:]:
                if len(picked) >= max_reps:
                    break
                inst_r = str(inst_list[r])
                if inst_r not in seen_inst:
                    picked.append(r)
                    picked_set.add(r)
                    seen_inst.add(inst_r)
                    seen_inst_add.add((inst_r, str(add_list[r] or "")))
                    seen_ce.add(str(ce_list[r]))
            for r in rlist[1:]:
                if len(picked) >= max_reps:
                    break
                if r in picked_set:
                    continue
                ia = (str(inst_list[r]), str(add_list[r] or ""))
                if ia not in seen_inst_add:
                    picked.append(r)
                    picked_set.add(r)
                    seen_inst_add.add(ia)
                    seen_ce.add(str(ce_list[r]))
            for r in rlist[1:]:
                if len(picked) >= max_reps:
                    break
                if r in picked_set:
                    continue
                ce_r = str(ce_list[r])
                if ce_r not in seen_ce:
                    picked.append(r)
                    picked_set.add(r)
                    seen_ce.add(ce_r)
            for r in rlist[1:]:
                if len(picked) >= max_reps:
                    break
                if r not in picked_set:
                    picked.append(r)
                    picked_set.add(r)
            chosen_rows.extend(picked)

        chosen = np.array(sorted(chosen_rows), dtype=np.int64)
        del by_group, chosen_rows, inst_list, ce_list, smi_list, npk

        sel_mz_parts, sel_in_parts, sel_len_parts = [], [], []
        pmmap = c1_gate.open_peak_mmap(train_path, "ms2_mzs", "ms2_normalized_intensities", allow_build=True)
        if pmmap is not None and pmmap.n_rows == n_total:
            step_m = 100_000
            for lo_m in range(0, len(chosen), step_m):
                sub_c = chosen[lo_m : lo_m + step_m]
                cmz_b, cin_b, clen_b = _preclean_indexed(
                    pmmap.mz, pmmap.off, pmmap.inten, pmmap.off, sub_c, pmz_arr[sub_c]
                )
                sel_mz_parts.append(cmz_b)
                sel_in_parts.append(cin_b)
                sel_len_parts.append(clen_b)
        else:
            base = 0
            for rg in range(pf.num_row_groups):
                nr = pf.metadata.row_group(rg).num_rows
                lo = int(np.searchsorted(chosen, base, "left"))
                hi = int(np.searchsorted(chosen, base + nr, "left"))
                if hi > lo:
                    local_idx = (chosen[lo:hi] - base).astype(np.int64, copy=False)
                    tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
                    mzc = tbl.column("ms2_mzs").combine_chunks()
                    itc = tbl.column("ms2_normalized_intensities").combine_chunks()
                    m_off = mzc.offsets.to_numpy().astype(np.int64, copy=False)
                    i_off = itc.offsets.to_numpy().astype(np.int64, copy=False)
                    mz_raw = mzc.values.to_numpy(zero_copy_only=False)
                    in_raw = itc.values.to_numpy(zero_copy_only=False)
                    cmz_b, cin_b, clen_b = _preclean_indexed(
                        mz_raw, m_off, in_raw, i_off, local_idx, pmz_arr[chosen[lo:hi]]
                    )
                    sel_mz_parts.append(cmz_b)
                    sel_in_parts.append(cin_b)
                    sel_len_parts.append(clen_b)
                    del tbl, mzc, itc, m_off, i_off, mz_raw, in_raw
                base += nr

        all_mz_list = [np.concatenate(sel_mz_parts) if sel_mz_parts else np.zeros(0, dtype=np.float32)]
        all_in_list = [np.concatenate(sel_in_parts) if sel_in_parts else np.zeros(0, dtype=np.float32)]
        all_len_list = [np.concatenate(sel_len_parts) if sel_len_parts else np.zeros(0, dtype=np.int32)]
        del sel_mz_parts, sel_in_parts, sel_len_parts

        c_row_list = [chosen]
        c_pol_list = [pol_arr[chosen]]
        c_pmz_list = [pmz_arr[chosen]]
        c_nm_list = [nm_arr[chosen]]
        c_ik_list = [np.asarray([sys.intern(ik_list[r]) for r in chosen], dtype=object)]
        c_key_list = [np.asarray([sys.intern(self.own_map.get(ik_list[r], ik_list[r])) for r in chosen], dtype=object)]
        c_add_list = [np.asarray([sys.intern(str(add_list[r] or "")) for r in chosen], dtype=object)]
        del chosen, pol_arr, pmz_arr, nm_arr, ik_list, add_list, pf

        next_ext_id = -1
        shared_canon_cache: dict[str, str] = {}
        ext_fallback_map = train_key_map if not use_own_map else None
        for loader, path_arg in ((_load_gnps_extlib, ext_gnps_dir), (_load_massbank_extlib, ext_mb_path)):
            if path_arg is None or not path_arg.exists():
                continue
            emz, ein, elen, epol, epmz, enm, eik, ekey, eadd = loader(
                path_arg,
                self.own_map,
                ext_max_reps,
                self.ext_smiles,
                cache_path=ext_canon_cache,
                write_cache=write_ext_canon_cache,
                shared_cache=shared_canon_cache,
                fallback_map=ext_fallback_map,
            )
            if len(elen) == 0:
                continue
            self.n_ext_reps += len(elen)
            erids = np.arange(next_ext_id, next_ext_id - len(elen), -1, dtype=np.int64)
            next_ext_id -= len(elen)
            all_mz_list.append(emz)
            all_in_list.append(ein)
            all_len_list.append(elen)
            c_row_list.append(erids)
            c_pol_list.append(epol)
            c_pmz_list.append(epmz)
            c_nm_list.append(enm)
            c_ik_list.append(eik)
            c_key_list.append(ekey)
            c_add_list.append(eadd)

        self.alt_keys_by_key: dict[str, set[str]] = {}
        has_gnps_ext = ext_gnps_dir is not None and Path(ext_gnps_dir).exists()
        if ext_open_lib_dir is not None and Path(ext_open_lib_dir).exists():
            skip_libs = {"gnps-multiplex_ext"} if has_gnps_ext else None
            emz, ein, elen, epol, epmz, enm, eik, ekey, eadd = _load_open_lib_v2(
                Path(ext_open_lib_dir),
                self.own_map,
                ext_max_reps,
                self.ext_smiles,
                skip_libs=skip_libs,
                alt_keys_by_key=self.alt_keys_by_key,
            )
            if len(elen) > 0:
                self.n_ext_reps += len(elen)
                erids = np.arange(next_ext_id, next_ext_id - len(elen), -1, dtype=np.int64)
                next_ext_id -= len(elen)
                all_mz_list.append(emz)
                all_in_list.append(ein)
                all_len_list.append(elen)
                c_row_list.append(erids)
                c_pol_list.append(epol)
                c_pmz_list.append(epmz)
                c_nm_list.append(enm)
                c_ik_list.append(eik)
                c_key_list.append(ekey)
                c_add_list.append(eadd)

        extra_skip_sources = {"gnps_extlib_netnew"} if has_gnps_ext else None
        for ex_p in extra_ms2_parquets or ():
            if ex_p is None or not Path(ex_p).is_file():
                continue
            emz, ein, elen, epol, epmz, enm, eik, ekey, eadd = _load_extra_ms2_parquet(
                Path(ex_p),
                self.own_map,
                ext_max_reps,
                self.ext_smiles,
                skip_sources=extra_skip_sources,
                alt_keys_by_key=self.alt_keys_by_key,
            )
            if len(elen) > 0:
                self.n_ext_reps += len(elen)
                erids = np.arange(next_ext_id, next_ext_id - len(elen), -1, dtype=np.int64)
                next_ext_id -= len(elen)
                all_mz_list.append(emz)
                all_in_list.append(ein)
                all_len_list.append(elen)
                c_row_list.append(erids)
                c_pol_list.append(epol)
                c_pmz_list.append(epmz)
                c_nm_list.append(enm)
                c_ik_list.append(eik)
                c_key_list.append(ekey)
                c_add_list.append(eadd)

        all_mz = all_mz_list[0] if len(all_mz_list) == 1 else np.concatenate(all_mz_list)
        all_in = all_in_list[0] if len(all_in_list) == 1 else np.concatenate(all_in_list)
        all_len = all_len_list[0] if len(all_len_list) == 1 else np.concatenate(all_len_list)
        all_off = np.concatenate([[0], np.cumsum(all_len, dtype=np.int64)])
        c_row = c_row_list[0] if len(c_row_list) == 1 else np.concatenate(c_row_list)
        c_pol = c_pol_list[0] if len(c_pol_list) == 1 else np.concatenate(c_pol_list)
        c_pmz = c_pmz_list[0] if len(c_pmz_list) == 1 else np.concatenate(c_pmz_list)
        c_nm = c_nm_list[0] if len(c_nm_list) == 1 else np.concatenate(c_nm_list)
        c_ik = c_ik_list[0] if len(c_ik_list) == 1 else np.concatenate(c_ik_list)
        c_key = c_key_list[0] if len(c_key_list) == 1 else np.concatenate(c_key_list)
        c_add = c_add_list[0] if len(c_add_list) == 1 else np.concatenate(c_add_list)
        del (
            all_mz_list,
            all_in_list,
            all_len_list,
            c_row_list,
            c_pol_list,
            c_pmz_list,
            c_nm_list,
            c_ik_list,
            c_key_list,
            c_add_list,
        )

        for k, s in self.ext_smiles.items():
            self.ref_smiles.setdefault(k, s)

        pol_parts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for pol in (1, -1):
            mask = (c_pol == pol) & (all_len > 0)
            idx_p = np.flatnonzero(mask)
            ord_nm = idx_p[np.argsort(c_nm[idx_p], kind="mergesort")]
            mz_p = _gather_ragged_f32(all_mz, all_off, ord_nm)
            in_p = _gather_ragged_f32(all_in, all_off, ord_nm)
            len_p = all_len[ord_nm]
            off_p = np.concatenate([[0], np.cumsum(len_p, dtype=np.int64)])
            pol_parts[pol] = (
                c_row[ord_nm],
                c_key[ord_nm],
                c_ik[ord_nm],
                c_add[ord_nm],
                c_pmz[ord_nm],
                c_nm[ord_nm],
                mz_p,
                in_p,
                off_p,
            )
        del all_mz, all_in, all_len, all_off, c_row, c_pol, c_pmz, c_nm, c_ik, c_key, c_add
        gc.collect()

        coo_dev = torch.device("cpu") if self.offload_coo else self.device
        self.by_pol: dict[int, PolarityIndex] = {}
        for pol in (1, -1):
            row_p, key_p, ik_p, add_p, pmz_p, nm_p, mz_p, in_p, off_p = pol_parts.pop(pol)
            coo_f = _build_sparse_csr(mz_p, in_p, off_p, pmz_p, neutral_loss=False, device=coo_dev)
            coo_n = _build_sparse_csr(
                mz_p,
                in_p,
                off_p,
                pmz_p,
                neutral_loss=True,
                device=coo_dev,
                nm=nm_p,
                pol_sign=1.0 if pol > 0 else -1.0,
            )
            self.by_pol[pol] = PolarityIndex(
                pol=pol,
                row_ids=row_p,
                keys=key_p,
                ik14s=ik_p,
                adducts=add_p,
                pmz=pmz_p,
                nm=nm_p,
                mz=mz_p,
                inten=in_p,
                off=off_p,
                coo_frag=coo_f,
                coo_nl=coo_n,
            )
            gc.collect()
        deadline_active = bool(os.environ.get("CASMI_DEADLINE_EPOCH", "").strip())
        force_write = os.environ.get("CASMI_ANALOG_INDEX_CACHE_WRITE", "").strip().lower() in ("1", "true", "yes")
        allow_cache_write = (not deadline_active) or force_write
        if (
            allow_cache_write
            and target_cache_dir is not None
            and exact_sig
            and (cache_dir is not None or n_total >= _ANALOG_CACHE_MIN_TRAIN_ROWS)
        ):
            _save_analog_index_cache(self, target_cache_dir, exact_sig, port_sig)
        print(
            f"[AnalogIndex] ready in {time.time() - t0:.1f}s on {self.device}: "
            f"pos={len(self.by_pol[1].row_ids):,}, neg={len(self.by_pol[-1].row_ids):,} reps, "
            f"ext_smiles={len(self.ext_smiles):,}",
            flush=True,
        )

    def release_coo(self) -> None:
        for pidx in self.by_pol.values():
            pidx.coo_frag = None
            pidx.coo_nl = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def search_batch(
        self,
        q_df: pl.DataFrame,
        removed_rows: np.ndarray,
        *,
        removed_keys: set[str] | None = None,
        analog_win: float = 360.0,
        k_prefilter: int = 300,
        k_channel: int = 150,
        top_k: int = 128,
        hidden_electron_shift: bool | np.ndarray = True,
    ) -> list[dict]:
        removed_sorted = np.sort(np.asarray(removed_rows, dtype=np.int64))
        q_mids = [str(m) for m in q_df["molecule_id"].to_list()]
        q_adds = q_df["adduct"].to_list()
        q_adds_norm = [normalize_adduct_alias(a) for a in q_adds]
        q_modes = q_df["ionization_mode"].to_list()
        q_pmzs_raw = q_df["precursor_mz"].to_numpy().astype(np.float64)
        q_pols = np.array([c1_gate.polarity_code(m, a) for m, a in zip(q_modes, q_adds, strict=True)], dtype=np.int8)
        if isinstance(hidden_electron_shift, (bool, np.bool_)):
            shift_mask = np.full(q_df.height, bool(hidden_electron_shift), dtype=np.bool_)
        else:
            shift_mask = np.asarray(hidden_electron_shift, dtype=np.bool_).reshape(-1)
            if len(shift_mask) != q_df.height:
                raise ValueError(f"hidden_electron_shift length {len(shift_mask)} != q_df.height {q_df.height}")
        q_nms = np.array(
            [
                c1_gate.query_neutral_mass(p, a, hidden_electron_shift=bool(sh), pol=int(pc))
                for p, a, pc, sh in zip(q_pmzs_raw, q_adds, q_pols, shift_mask.tolist(), strict=True)
            ],
            dtype=np.float64,
        )
        e_shift = np.where((q_pols > 0) & shift_mask, c1_gate.ELECTRON, 0.0)
        q_pmzs = q_pmzs_raw - e_shift

        q_mz_list, q_in_list, q_lens = [], [], []
        for i, (m_arr, i_arr) in enumerate(zip(q_df["ms2_mzs"].to_list(), q_df["ms2_normalized_intensities"].to_list(), strict=True)):
            m_shifted = (np.asarray(m_arr, np.float64) - e_shift[i]).astype(np.float32)
            sm, si = clean_weighted(m_shifted, np.asarray(i_arr, np.float32), q_pmzs[i])
            q_mz_list.append(sm)
            q_in_list.append(si)
            q_lens.append(len(sm))
        q_mz = np.concatenate(q_mz_list) if q_mz_list else np.zeros(0, np.float32)
        q_in = np.concatenate(q_in_list) if q_in_list else np.zeros(0, np.float32)
        q_off = np.concatenate([[0], np.cumsum(q_lens, dtype=np.int64)])

        agg: dict[str, dict[str, tuple[float, float, float, float, int, int, float, float, str, str, int, int]]] = {}
        spec_best: dict[tuple[str, str], dict[int, float]] = {}
        matched_pols: dict[tuple[str, str], set[int]] = {}

        for pol in (1, -1):
            pidx = self.by_pol[pol]
            q_idx = np.flatnonzero((q_pols == pol) & np.isfinite(q_nms) & (np.array(q_lens) > 0))
            if len(q_idx) == 0:
                continue

            if len(removed_sorted) > 0:
                pos = np.searchsorted(removed_sorted, pidx.row_ids)
                in_rem = (pos < len(removed_sorted)) & (removed_sorted[np.minimum(pos, len(removed_sorted) - 1)] == pidx.row_ids)
                allowed_ref = ~in_rem
            else:
                allowed_ref = np.ones(len(pidx.row_ids), dtype=bool)
            if removed_keys:
                alt_map = getattr(self, "alt_keys_by_key", None)
                key_masked = np.fromiter(
                    (
                        (k in removed_keys)
                        or (ik in removed_keys)
                        or (bool(alt_map) and k in alt_map and bool(alt_map[k] & removed_keys))
                        for k, ik in zip(pidx.keys, pidx.ik14s, strict=True)
                    ),
                    dtype=bool,
                    count=len(pidx.row_ids),
                )
                allowed_ref = allowed_ref & (~key_masked)
            allowed_t = torch.from_numpy(allowed_ref).to(self.device)
            ref_nm_t = torch.from_numpy(pidx.nm.astype(np.float32)).to(self.device)
            coo_dev = torch.device("cpu") if self.offload_coo else self.device
            if pidx.coo_frag is None:
                pidx.coo_frag = _build_sparse_csr(
                    pidx.mz, pidx.inten, pidx.off, pidx.pmz, neutral_loss=False, device=coo_dev
                )
            if pidx.coo_nl is None:
                pidx.coo_nl = _build_sparse_csr(
                    pidx.mz,
                    pidx.inten,
                    pidx.off,
                    pidx.pmz,
                    neutral_loss=True,
                    device=coo_dev,
                    nm=pidx.nm,
                    pol_sign=1.0 if pol > 0 else -1.0,
                )
            coo_f_dev = pidx.coo_frag.to(self.device) if self.offload_coo else pidx.coo_frag
            coo_n_dev = pidx.coo_nl.to(self.device) if self.offload_coo else pidx.coo_nl

            pair_q_list: list[np.ndarray] = []
            pair_r_list: list[np.ndarray] = []
            chunk = 32
            for start in range(0, len(q_idx), chunk):
                end = min(start + chunk, len(q_idx))
                c_idx = q_idx[start:end]
                c_mz = _gather_ragged_f32(q_mz, q_off, c_idx)
                c_in = _gather_ragged_f32(q_in, q_off, c_idx)
                c_off = np.concatenate([[0], np.cumsum([q_lens[i] for i in c_idx], dtype=np.int64)])
                c_pmz = q_pmzs[c_idx]
                qf_d = _build_dense_queries(c_mz, c_in, c_off, c_pmz, neutral_loss=False, device=self.device)
                scores_f = torch.sparse.mm(coo_f_dev, qf_d).T
                del qf_d
                qn_d = _build_dense_queries(
                    c_mz,
                    c_in,
                    c_off,
                    c_pmz,
                    neutral_loss=True,
                    device=self.device,
                    nm=q_nms[c_idx],
                    pol_sign=1.0 if pol > 0 else -1.0,
                )
                scores_n = torch.sparse.mm(coo_n_dev, qn_d).T
                del qn_d
                q_nm_chunk = torch.from_numpy(q_nms[c_idx].astype(np.float32)).to(self.device)
                in_win = (torch.abs(ref_nm_t[None, :] - q_nm_chunk[:, None]) <= analog_win) & allowed_t[None, :]
                del q_nm_chunk
                scores_f.masked_fill_(~in_win, -1.0)
                scores_n.masked_fill_(~in_win, -1.0)
                k_c = min(k_prefilter, scores_f.shape[1])
                k_ch = min(k_channel, scores_f.shape[1])
                tv_f, ti_f = torch.topk(scores_f, k=k_ch, dim=1)
                tv_n, ti_n = torch.topk(scores_n, k=k_ch, dim=1)
                scores_f.add_(scores_n)
                del scores_n
                scores_f.masked_fill_(~in_win, -1.0)
                del in_win
                tv_c, ti_c = torch.topk(scores_f, k=k_c, dim=1)
                del scores_f
                tv_c_np, ti_c_np = tv_c.cpu().numpy(), ti_c.cpu().numpy()
                tv_f_np, ti_f_np = tv_f.cpu().numpy(), ti_f.cpu().numpy()
                tv_n_np, ti_n_np = tv_n.cpu().numpy(), ti_n.cpu().numpy()
                del tv_c, ti_c, tv_f, ti_f, tv_n, ti_n
                for local_j in range(end - start):
                    qi_global = int(c_idx[local_j])
                    qnm = float(q_nms[qi_global])
                    parts = []
                    vc = tv_c_np[local_j] > 0.02
                    if vc.any():
                        parts.append(ti_c_np[local_j, vc])
                    vf = tv_f_np[local_j] > 0.02
                    if vf.any():
                        parts.append(ti_f_np[local_j, vf])
                    vn = tv_n_np[local_j] > 0.02
                    if vn.any():
                        parts.append(ti_n_np[local_j, vn])
                    iso_tol = max(0.02, 20e-6 * max(abs(qnm), 200.0))
                    lo = int(np.searchsorted(pidx.nm, qnm - iso_tol, "left"))
                    hi = int(np.searchsorted(pidx.nm, qnm + iso_tol, "right"))
                    if hi > lo:
                        iso_r = np.arange(lo, hi, dtype=np.int64)
                        iso_r = iso_r[allowed_ref[iso_r]]
                        if len(iso_r) > 0:
                            parts.append(iso_r)
                    if parts:
                        rs = np.unique(np.concatenate(parts)).astype(np.int64)
                        pair_q_list.append(np.full(len(rs), qi_global, dtype=np.int64))
                        pair_r_list.append(rs)

            if self.offload_coo:
                del coo_f_dev, coo_n_dev, allowed_t, ref_nm_t
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            if not pair_q_list:
                continue
            pair_q = np.concatenate(pair_q_list)
            pair_r = np.concatenate(pair_r_list)
            sj, su, ss, nu, ns = score_candidates_batch(
                q_mz, q_in, q_off, q_pmzs, q_nms, pidx.mz, pidx.inten, pidx.off, pidx.pmz, pidx.nm, pair_q, pair_r, TOL
            )

            keep = np.flatnonzero((sj >= np.float32(0.05)) & ((nu + ns) > 0))
            if len(keep) == 0:
                continue
            r_adds_norm = getattr(pidx, "adducts_norm", None)
            if r_adds_norm is None:
                add_cache: dict[str, str] = {}
                r_adds_norm = np.empty(len(pidx.adducts), dtype=object)
                for idx_a, raw_a in enumerate(pidx.adducts):
                    s_a = str(raw_a)
                    v_a = add_cache.get(s_a)
                    if v_a is None:
                        v_a = sys.intern(normalize_adduct_alias(s_a))
                        add_cache[s_a] = v_a
                    r_adds_norm[idx_a] = v_a
                pidx.adducts_norm = r_adds_norm
            p_keys = pidx.keys
            p_nm = pidx.nm
            p_ik14s = pidx.ik14s
            p_adds = pidx.adducts
            q_nms_l = q_nms.tolist()
            pol_i = int(pol)
            for sv_raw, su_v, ss_v, nu_i, ns_i, qi, ri in zip(
                sj[keep].tolist(),
                su[keep].tolist(),
                ss[keep].tolist(),
                nu[keep].tolist(),
                ns[keep].tolist(),
                pair_q[keep].tolist(),
                pair_r[keep].tolist(),
                strict=True,
            ):
                n_tot = nu_i + ns_i
                sv = sv_raw * (float(n_tot) / (float(n_tot) + PK_SHRINK_K))
                mid = q_mids[qi]
                rkey = str(p_keys[ri])
                ref_nm = float(p_nm[ri])
                dm = float(q_nms_l[qi] - ref_nm)
                q_an = q_adds_norm[qi]
                same_add = 1 if (q_an and q_an == r_adds_norm[ri]) else 0
                if sv >= 0.10:
                    sb = spec_best.setdefault((mid, rkey), {})
                    if sv > sb.get(qi, 0.0):
                        sb[qi] = sv
                    matched_pols.setdefault((mid, rkey), set()).add(pol_i)
                d_mol = agg.setdefault(mid, {})
                prev = d_mol.get(rkey)
                if prev is None or sv > prev[0]:
                    d_mol[rkey] = (
                        sv,
                        sv_raw,
                        su_v,
                        ss_v,
                        nu_i,
                        ns_i,
                        dm,
                        ref_nm,
                        str(p_ik14s[ri]),
                        str(p_adds[ri]),
                        same_add,
                        pol_i,
                    )

        rows_out: list[dict] = []
        for mid, d_mol in agg.items():
            scored: list[
                tuple[float, str, tuple[float, float, float, float, int, int, float, float, str, str, int, int], int, float]
            ] = []
            for rkey, vals in d_mol.items():
                sv_base = vals[0]
                sb = spec_best.get((mid, rkey))
                n_hits = len(sb) if sb else 0
                sim_sum = float(sum(sb.values())) if sb else sv_base
                mpols = matched_pols.get((mid, rkey))
                corrob = 1.06 if (mpols is not None and len(mpols) >= 2) else 1.0
                sv_rank = min(1.0, sv_base * (1.0 + 0.08 * min(max(n_hits - 1, 0), 3)) * corrob)
                scored.append((sv_rank, rkey, vals, n_hits, sim_sum))
            scored.sort(key=lambda item: -item[0])
            selected = scored[:top_k]
            if len(scored) > top_k and top_k >= 2:
                pos_items = [it for it in scored if it[2][11] > 0]
                neg_items = [it for it in scored if it[2][11] < 0]
                if pos_items and neg_items:
                    quota = max(1, top_k // 4)
                    min_pos = min(quota, len(pos_items))
                    min_neg = min(quota, len(neg_items))
                    n_pos_top = sum(1 for it in selected if it[2][11] > 0)
                    n_neg_top = len(selected) - n_pos_top
                    if n_pos_top < min_pos or n_neg_top < min_neg:
                        reserved = pos_items[:min_pos] + neg_items[:min_neg]
                        res_keys = {it[1] for it in reserved}
                        rem = top_k - len(reserved)
                        if rem > 0:
                            reserved.extend(it for it in scored if it[1] not in res_keys)
                            reserved = reserved[:top_k]
                        reserved.sort(key=lambda item: -item[0])
                        selected = reserved
            for rank_i, (sv_rank, rkey, vals, n_hits, sim_sum) in enumerate(selected):
                _, sv_raw, su, ss, nu, ns, dm, ref_nm, rik, _, same_add, pol = vals
                plaus, ename = match_edit(dm, ref_nm)
                rows_out.append({
                    "molecule_id": mid,
                    "rank": rank_i,
                    "ref_key": rkey,
                    "ref_ik14": rik,
                    "sim_joint": sv_rank,
                    "sim_joint_raw": sv_raw,
                    "sim_unshifted": su,
                    "sim_shifted": ss,
                    "n_unshifted": nu,
                    "n_shifted": ns,
                    "n_spec_hits": n_hits,
                    "sim_joint_sum": sim_sum,
                    "delta_mass": dm,
                    "ref_nm": ref_nm,
                    "is_plausible_edit": plaus,
                    "edit_name": ename,
                    "same_adduct": same_add,
                    "polarity": pol,
                })
        return rows_out


def verify_no_leakage(df_cls: pl.DataFrame, df_all: pl.DataFrame) -> dict[str, int]:
    bags = pl.read_parquet(panel.PANEL / "staged_bags.parquet", columns=["molecule_id", "key"])
    rem = pl.read_parquet(panel.PANEL / "removal.parquet", columns=["molecule_id", "class"])
    own = _load_own_map()
    truth_by_mid = dict(zip(bags["molecule_id"].to_list(), bags["key"].to_list(), strict=True))
    cls_by_mid = dict(zip(rem["molecule_id"].to_list(), rem["class"].to_list(), strict=True))

    all_leaks = 0
    for mid, rkey, rik in zip(df_all["molecule_id"].to_list(), df_all["ref_key"].to_list(), df_all["ref_ik14"].to_list(), strict=True):
        tk = truth_by_mid.get(mid)
        if tk and (rkey == tk or own.get(rik, rik) == tk):
            all_leaks += 1

    cls_leaks = 0
    c1_self_hits = 0
    for mid, rkey, rik in zip(df_cls["molecule_id"].to_list(), df_cls["ref_key"].to_list(), df_cls["ref_ik14"].to_list(), strict=True):
        tk = truth_by_mid.get(mid)
        if tk and (rkey == tk or own.get(rik, rik) == tk):
            if int(cls_by_mid.get(mid, 0)) == 1:
                c1_self_hits += 1
            else:
                cls_leaks += 1

    if all_leaks > 0 or cls_leaks > 0:
        raise RuntimeError(f"Analog leakage detected: all_leaks={all_leaks}, cls_leaks={cls_leaks}")
    return {"all_leaks": all_leaks, "cls_leaks": cls_leaks, "c1_self_hits": c1_self_hits}


def _mol_ids_to_keys(mol_ids_col: list[list[int]], struct_path: Path = ROOT / "data/corpus/structures.parquet") -> list[set[str]]:
    struct = pl.read_parquet(struct_path, columns=["mol_id", "key", "train_ik14s"])
    mid_to_keys: dict[int, tuple[str, ...]] = {}
    for mid, k, iks in zip(struct["mol_id"].to_list(), struct["key"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        vals = [k]
        if iks:
            vals.extend(x for x in iks if x)
        mid_to_keys[int(mid)] = tuple(vals)
    out: list[set[str]] = []
    for mlist in mol_ids_col:
        ks: set[str] = set()
        for m in mlist:
            t = mid_to_keys.get(int(m))
            if t:
                ks.update(t)
        out.append(ks)
    return out


def _extra_mask_keys(
    mask_mode: str,
    held_fold: int | None = None,
    struct_path: Path = ROOT / "data/corpus/structures.parquet",
) -> set[str]:
    if mask_mode == "batch":
        return set()
    struct = pl.read_parquet(struct_path, columns=["mol_id", "key", "train_ik14s"])
    key_to_all: dict[str, tuple[str, ...]] = {}
    mid_to_all: dict[int, tuple[str, ...]] = {}
    for mid, k, iks in zip(struct["mol_id"].to_list(), struct["key"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        vals = (k, *(x for x in (iks or []) if x))
        key_to_all[k] = vals
        mid_to_all[int(mid)] = vals
    extra: set[str] = set()
    roster_p = panel.PANEL.parent / "roster.parquet"
    if mask_mode in ("no_absent", "fold_disjoint") and roster_p.is_file():
        abs_keys = pl.read_parquet(roster_p, columns=["key", "absent"]).filter(pl.col("absent"))["key"].unique().to_list()
        for k in abs_keys:
            extra.add(k)
            t = key_to_all.get(k)
            if t:
                extra.update(t)
    if mask_mode == "fold_disjoint":
        if held_fold is None:
            raise ValueError("held_fold is required when mask_mode='fold_disjoint'")
        bit = 1 << int(held_fold)
        folds = pl.read_parquet(panel.PANEL.parent / "folds.parquet", columns=["mol_id", "key", "fold", "buffer"])
        held = folds.filter((pl.col("fold") == int(held_fold)) | ((pl.col("buffer") & bit) != 0))
        for mid, k in zip(held["mol_id"].to_list(), held["key"].to_list(), strict=True):
            extra.add(k)
            t = mid_to_all.get(int(mid))
            if t:
                extra.update(t)
    return extra


def extract_panel_analogs(
    out_dir: Path,
    *,
    train_path: Path = ROOT / "data/raw/competition/train.parquet",
    max_reps: int = 4,
    ext_gnps_dir: Path | None = None,
    ext_mb_path: Path | None = None,
    ext_max_reps: int = 2,
    mask_mode: str = "batch",
    held_fold: int | None = None,
    analog_win: float = 300.0,
    k_prefilter: int = 300,
    k_channel: int = 150,
    top_k: int = 128,
    force: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    p_cls = out_dir / "analog_neighbors_class.parquet"
    p_all = out_dir / "analog_neighbors_all.parquet"
    meta_p = out_dir / "analog_neighbors_meta.json"
    has_ext = (ext_gnps_dir is not None) or (ext_mb_path is not None)
    if not force and p_cls.exists() and p_all.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if (
            meta.get("schema") == SCHEMA_VERSION
            and meta.get("panel") == panel.PANEL.name
            and bool(meta.get("has_ext", False)) == has_ext
            and meta.get("mask_mode", "batch") == mask_mode
            and meta.get("held_fold") == held_fold
            and float(meta.get("analog_win", -1.0)) == float(analog_win)
        ):
            return pl.read_parquet(p_cls), pl.read_parquet(p_all)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = AnalogIndex(
        train_path,
        max_reps=max_reps,
        device="cuda",
        ext_gnps_dir=ext_gnps_dir,
        ext_mb_path=ext_mb_path,
        ext_max_reps=ext_max_reps,
    )
    rem = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
    batches = [int(b) for b in rem["batch"].to_list()]
    rem_cls = {b: np.asarray(r, dtype=np.int64) for b, r in zip(batches, rem["remove_rows"].to_list(), strict=True)}
    rem_all = {b: np.asarray(r, dtype=np.int64) for b, r in zip(batches, rem["remove_rows_all"].to_list(), strict=True)}
    extra_keys = _extra_mask_keys(mask_mode, held_fold=held_fold)
    if has_ext or extra_keys:
        rk_cls_list = _mol_ids_to_keys(rem["remove_molecules"].to_list())
        rk_all_list = _mol_ids_to_keys(rem["remove_molecules_all"].to_list())
        rem_keys_cls = {b: (ks | extra_keys) for b, ks in zip(batches, rk_cls_list, strict=True)}
        rem_keys_all = {b: (ks | extra_keys) for b, ks in zip(batches, rk_all_list, strict=True)}
    else:
        rem_keys_cls = {b: None for b in batches}
        rem_keys_all = {b: None for b in batches}

    rows_cls: list[dict] = []
    rows_all: list[dict] = []
    for b_id in sorted(rem_cls):
        q_path = panel.QUERIES / f"batch{b_id:02d}/test.parquet"
        if not q_path.exists():
            continue
        q_df = pl.read_parquet(q_path)
        rc = idx.search_batch(
            q_df,
            rem_cls[b_id],
            removed_keys=rem_keys_cls[b_id],
            analog_win=analog_win,
            k_prefilter=k_prefilter,
            k_channel=k_channel,
            top_k=top_k,
        )
        for row in rc:
            row["batch"] = b_id
        rows_cls.extend(rc)
        same_rows = np.array_equal(np.sort(rem_cls[b_id]), np.sort(rem_all[b_id]))
        same_keys = rem_keys_cls[b_id] == rem_keys_all[b_id]
        if same_rows and same_keys:
            ra = [dict(r) for r in rc]
        else:
            ra = idx.search_batch(
                q_df,
                rem_all[b_id],
                removed_keys=rem_keys_all[b_id],
                analog_win=analog_win,
                k_prefilter=k_prefilter,
                k_channel=k_channel,
                top_k=top_k,
            )
            for row in ra:
                row["batch"] = b_id
        rows_all.extend(ra)
        print(f"[analog_s2] batch{b_id:02d} done in {time.time() - t0:.1f}s (cls={len(rows_cls):,}, all={len(rows_all):,})", flush=True)

    df_cls = pl.DataFrame(rows_cls)
    df_all = pl.DataFrame(rows_all)
    leak_check = verify_no_leakage(df_cls, df_all)
    df_cls.write_parquet(p_cls)
    df_all.write_parquet(p_all)
    if idx.ext_smiles:
        pl.DataFrame({"key": list(idx.ext_smiles.keys()), "smiles": list(idx.ext_smiles.values())}).write_parquet(
            out_dir / "ext_smiles.parquet"
        )
    meta_p.write_text(
        json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "panel": panel.PANEL.name,
                "max_reps": max_reps,
                "has_ext": has_ext,
                "ext_max_reps": ext_max_reps,
                "ext_smiles": len(idx.ext_smiles),
                "mask_mode": mask_mode,
                "held_fold": held_fold,
                "n_extra_mask_keys": len(extra_keys),
                "analog_win": analog_win,
                "k_prefilter": k_prefilter,
                "top_k": top_k,
                "elapsed_s": round(time.time() - t0, 2),
                "rows_class": df_cls.height,
                "rows_all": df_all.height,
                "leak_check": leak_check,
            },
            indent=2,
        )
        + "\n"
    )
    return df_cls, df_all
