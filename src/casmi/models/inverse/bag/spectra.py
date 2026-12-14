"""Bags of scans as packed token rows: per unit a bag token, then per scan its condition token and its peaks.

A unit is a bag (`multi`: every token of a unit attends to every other) or scans encoded apart (single: a token
attends within its scan; the bag token only to itself). Each scan keeps its own peak budget
(`min(PEAKS, max(MIN_SCAN_PEAKS, total // scans))`), so the bag's total stays bounded. The cross head's queries are
the unit's query token and its `CROSS_PEAKS` most intense peaks pooled over scans, a peak seen in several scans
taken once (its most intense instance).
"""

from __future__ import annotations

import json
import math
import mmap
import os
from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi.core.chem import ELECTRON, PROTON, parse_adduct
from casmi.core.isotopes import (
    DEFAULT_TOL_DA,
    M2_HEAVY_LO,
    M2_SPLIT,
    R1_VEC,
    R1SQ_VEC,
    R2_HEAVY_VEC,
    R2_LIGHT_VEC,
    SIDECAR_PATH,
    _extract_scan,
    adduct_ion_params,
)
from casmi.core.spectra import AdductVocab
from casmi.pipeline.crossfit import pack

MAX_SCANS = 7
PEAKS = pack.PEAKS
MIN_SCAN_PEAKS = 24
CROSS_PEAKS = 64
N_ISO = 8
N_PEAK_PHYS = 14
N_CURVE = 5
POOL_PPM = 10.0
POOL_ABS = 0.002
C13 = 1.0033548378
C13_2 = 2.006709670
CL37_S34 = 1.99704991
NL_H2O = 18.010565
NL_NH3 = 17.026549
NL_CO = 27.994915
NL_CO2 = 43.989829
NL_CH2 = 14.015650
NL_CH3 = 15.023475
NL_ACETYL = 42.010565
NL_HEXOSE = 162.052823
NL_DEOXYHEX = 146.057909
NL_PENTOSE = 132.042259
NL_GLUCURON = 176.032088
NL_SO3 = 79.956815
NL_TOL = 0.012
COMP_TOL = 0.015
ISO_SIDECAR_PATH = SIDECAR_PATH
KIND_PAD, KIND_BAG, KIND_SCAN, KIND_PEAK = 0, 1, 2, 3


class Spectra:
    """The crossfit pack in memory, with per-adduct ion deltas (protonation, carrier) for annotation."""

    def __init__(self):
        p = pack.load(mmap=True)
        self.mz = p["mz"]
        self.inten = _float32(p["inten"])
        if hasattr(self.mz, "_mmap") and self.mz._mmap is not None:
            self.mz._mmap.madvise(mmap.MADV_RANDOM)
        if hasattr(self.inten, "_mmap") and self.inten._mmap is not None:
            self.inten._mmap.madvise(mmap.MADV_RANDOM)
        self.count = np.asarray(p["count"]).astype(np.int64)
        self.precursor = np.asarray(p["precursor"])
        self.neutral = np.asarray(p["neutral"])
        self.adduct = np.asarray(p["adduct"]).astype(np.int64)
        self.positive = np.asarray(p["positive"])
        self.ce = np.asarray(p["ce"]).astype(np.float32)
        self.has_ce = np.asarray(p["has_ce"])
        self.names = p["manifest"]["adducts"]
        vocab = AdductVocab(self.names)
        self.deltas = np.stack([np.array([c * PROTON, m - c * ELECTRON if np.isfinite(m) else np.nan])
                                for c, m in zip(vocab.charge.tolist(), vocab.carrier_mass.tolist(), strict=True)])
        self.charge = np.maximum(np.abs(vocab.charge), 1).astype(np.int64)
        self._row_of = np.asarray(p["row_of"])
        self.raw_iso_table: np.ndarray | None = None
        assert all(parse_adduct(n) is not None for n in self.names)

    def ensure_iso_sidecar(self) -> np.ndarray:
        if self.raw_iso_table is None:
            side = np.load(ISO_SIDECAR_PATH, mmap_mode="r")
            assert len(side) == len(self._row_of), f"sidecar len {len(side)} != row_of {len(self._row_of)}"
            table = np.zeros((len(self.count), 6), np.float32)
            ok = self._row_of >= 0
            table[self._row_of[ok]] = side[ok].astype(np.float32)
            self.raw_iso_table = table
        return self.raw_iso_table


def _float32(inten: np.ndarray) -> np.ndarray:
    from casmi.pipeline.crossfit import folds

    from .rows import DIR

    path = DIR / "pack_inten32.npy"
    meta = DIR / "pack_inten32.json"
    want = {"fold_generation": folds.generation(), "shape": list(inten.shape)}
    ok = path.exists() and meta.exists() and json.loads(meta.read_text()) == want
    if not ok:
        DIR.mkdir(parents=True, exist_ok=True)
        tmp = DIR / f"pack_inten32.{os.getpid()}.npy"
        np.save(tmp, np.asarray(inten).astype(np.float32))
        os.replace(tmp, path)
        tmp_meta = DIR / f"pack_inten32.{os.getpid()}.json"
        tmp_meta.write_text(json.dumps(want) + "\n")
        os.replace(tmp_meta, meta)
    return np.load(path, mmap_mode="r")


@dataclass
class UnitShape:
    units: int
    rows: int
    row_len: int
    cross_peaks: int = CROSS_PEAKS

    def fields(self) -> dict:
        U, T = self.units, self.rows * self.row_len
        S = U * MAX_SCANS
        return {
            "rows": (np.uint8, (self.rows,)),
            "tok_mz": (np.float32, (T,)),
            "tok_int": (np.float32, (T,)),
            "tok_iso": (np.float32, (T, 3)),
            "tok_phys": (np.float32, (T, N_PEAK_PHYS)),
            "tok_kind": (np.uint8, (T,)),
            "tok_unit": (np.int32, (T,)),
            "tok_scan": (np.int32, (T,)),
            "sc_prec": (np.float32, (S,)),
            "sc_adduct": (np.int16, (S,)),
            "sc_ce": (np.float32, (S, 4)),
            "sc_iso": (np.float32, (S, N_ISO)),
            "sc_index": (np.int8, (S,)),
            "sc_tok": (np.int32, (S,)),
            "sc_valid": (np.bool_, (S,)),
            "sc_iso_ok": (np.bool_, (S,)),
            "sc_iso_delta": (np.float32, (S, 4)),
            "u_mass": (np.float32, (U,)),
            "u_scans": (np.float32, (U,)),
            "u_tok": (np.int32, (U,)),
            "u_valid": (np.bool_, (U,)),
            "x_tok": (np.int32, (U, self.cross_peaks + 1)),
            "x_len": (np.int16, (U,)),
            "x_curve": (np.float32, (U, self.cross_peaks + 1, N_CURVE)),
        }


@njit(cache=True, nogil=True)
def _first_fit(sizes, row_len, rows):
    n = len(sizes)
    row = np.full(n, -1, np.int64)
    off = np.zeros(n, np.int64)
    fill = np.zeros(rows, np.int64)
    for i in np.argsort(-sizes, kind="mergesort"):
        if sizes[i] > row_len:
            continue
        for r in range(rows):
            if fill[r] + sizes[i] <= row_len:
                row[i], off[i] = r, fill[r]
                fill[r] += sizes[i]
                break
    return row, off


@njit(cache=True, nogil=True)
def _iso(mz, w, n, pmz, out):
    out[:] = 0.0
    out[5] = min(max(pmz / 1000.0, 0.0), 5.0)
    out[7] = math.log1p(n) / 5.0
    if pmz <= 10.0 or n <= 0:
        return
    m0 = m1 = m2c = m2h = 0.0
    wmax = 1e-6
    for j in range(n):
        wj = w[j]
        wmax = max(wmax, wj)
        dm = mz[j] - pmz
        if abs(dm) <= 0.015 and wj > m0:
            m0 = wj
        if abs(dm - C13) <= 0.015 and wj > m1:
            m1 = wj
        if abs(dm - C13_2) <= 0.015 and wj > m2c:
            m2c = wj
        if abs(dm - CL37_S34) <= 0.008 and wj > m2h:
            m2h = wj
    denom = m0 if m0 > 1e-6 else wmax
    out[3] = 1.0 if m0 > 1e-6 else 0.0
    out[4] = 1.0 if (m1 > 0 or m2c > 0 or m2h > 0) else 0.0
    out[0] = min(m1 / denom, 2.0)
    out[1] = min(m2c / denom, 2.0)
    out[2] = min(m2h / denom, 2.0)


@njit(cache=True, nogil=True)
def _iso_raw(mz, w, n, n_kept, pmz, z, out):
    out[:] = 0.0
    out[5] = min(max(pmz / 1000.0, 0.0), 5.0)
    out[7] = math.log1p(n_kept) / 5.0
    if pmz <= 10.0 or n <= 0:
        return
    inv_z = 1.0 / max(z, 1)
    m0 = 0.0
    m0_mz = pmz
    wmax = 1e-6
    for j in range(n):
        wj = w[j]
        if wj > wmax:
            wmax = wj
        if abs(mz[j] - pmz) <= 0.015 and wj > m0:
            m0 = wj
            m0_mz = mz[j]
    m1 = m2c = m2h = 0.0
    d1 = C13 * inv_z
    d2c = C13_2 * inv_z
    d2h = CL37_S34 * inv_z
    t1 = 0.012 * inv_z
    t2 = 0.0045 * inv_z
    for j in range(n):
        wj = w[j]
        dm = mz[j] - m0_mz
        if abs(dm - d1) <= t1 and wj > m1:
            m1 = wj
        if abs(dm - d2c) <= t2 and wj > m2c:
            m2c = wj
        if abs(dm - d2h) <= t2 and wj > m2h:
            m2h = wj
    denom = m0 if m0 > 1e-6 else wmax
    out[3] = 1.0 if m0 > 1e-6 else 0.0
    out[4] = 1.0 if (m1 > 0 or m2c > 0 or m2h > 0) else 0.0
    out[0] = min(m1 / denom, 2.0)
    out[1] = min(m2c / denom, 2.0)
    out[2] = min(m2h / denom, 2.0)


@njit(cache=True, nogil=True)
def _iso_from_table(iso_row, n_kept, pmz, out):
    out[:] = 0.0
    out[5] = min(max(pmz / 1000.0, 0.0), 5.0)
    out[7] = math.log1p(n_kept) / 5.0
    if pmz <= 10.0:
        return
    i_m0 = float(iso_row[0])
    i_m1 = float(iso_row[1])
    i_m2h = float(iso_row[2])
    i_m2c = float(iso_row[3])
    has_iso = float(iso_row[5])
    out[0] = min(max(i_m1, 0.0), 2.0)
    out[1] = min(max(i_m2c, 0.0), 2.0)
    out[2] = min(max(i_m2h, 0.0), 2.0)
    out[3] = 1.0 if i_m0 >= 0.01 else 0.0
    out[4] = 1.0 if has_iso > 0.5 else 0.0


@njit(cache=True, nogil=True)
def _select(mz, inten, count, scans, caps, floors, keep, drop_mask):
    U = scans.shape[0]
    kept = np.zeros(scans.shape, np.int64)
    for u in range(U):
        for s in range(scans.shape[1]):
            r = scans[u, s]
            if r < 0:
                continue
            n = count[r]
            order = np.argsort(-inten[r, :n], kind="mergesort")
            m = 0
            for j in order[: caps[u, s]]:
                if m > 0 and drop_mask[u, s, j]:
                    continue
                if inten[r, j] >= floors[u, s] or m == 0:
                    keep[u, s, m] = j
                    m += 1
            keep[u, s, :m] = np.sort(keep[u, s, :m])
            kept[u, s] = m
    return kept


@njit(cache=True, nogil=True)
def _fill(mz, inten, count, prec, adduct, ce, has_ce, scans, keep, kept, mass, multi, row, start, row_len,
          tok_mz, tok_int, tok_iso, tok_phys, tok_kind, tok_unit, tok_scan, sc_prec, sc_adduct, sc_ce, sc_iso, sc_index,
          sc_tok, sc_valid, sc_iso_ok, sc_iso_delta, u_mass, u_scans, u_tok, u_valid, x_tok, x_len, x_curve, x_mz, x_delta, x_add,
          deltas, charge, adduct_iso_ok, adduct_iso_delta, scan_iso_ok, raw_iso, raw_iso_m2, iso_table, cal_scale, balanced_cross_pool):
    U, S = scans.shape
    Q = x_tok.shape[1] - 1
    max_pk = mz.shape[1]
    buf_mz = np.empty(max_pk)
    buf_w = np.empty(max_pk)
    for u in range(U):
        if row[u] < 0:
            continue
        cs = cal_scale[u]
        t = row[u] * row_len + start[u]
        u_tok[u] = t
        u_valid[u] = True
        u_mass[u] = mass[u]
        tok_kind[t] = KIND_BAG
        tok_unit[t] = u
        tok_scan[t] = -1 - u
        t += 1
        n_scans = 0
        cand_t = np.empty(S * max_pk, np.int64)
        cand_w = np.empty(S * max_pk)
        cand_mz = np.empty(S * max_pk)
        cand_s = np.empty(S * max_pk, np.int64)
        nc = 0
        for s in range(S):
            r = scans[u, s]
            if r < 0:
                continue
            g = u * S + s
            n_scans += 1
            p_r = prec[r] * cs
            sc_tok[g] = t
            sc_valid[g] = True
            sc_prec[g] = p_r
            sc_adduct[g] = adduct[r]
            sc_index[g] = s
            sc_ce[g, 0] = ce[r, 0]
            sc_ce[g, 1] = ce[r, 1]
            sc_ce[g, 2] = ce[r, 2]
            sc_ce[g, 3] = 1.0 if has_ce[r] else 0.0
            tok_kind[t] = KIND_SCAN
            tok_unit[t] = u
            tok_scan[t] = g
            tok_mz[t] = p_r
            t += 1
            nk = kept[u, s]
            t_pk0 = t
            for j in range(nk):
                c = keep[u, s, j]
                mj_s = mz[r, c] * cs
                buf_mz[j] = mj_s
                buf_w[j] = inten[r, c]
                tok_kind[t] = KIND_PEAK
                tok_unit[t] = u
                tok_scan[t] = g
                tok_mz[t] = mj_s
                tok_int[t] = inten[r, c]
                cand_t[nc] = t
                cand_w[nc] = inten[r, c]
                cand_mz[nc] = mj_s
                cand_s[nc] = s
                nc += 1
                t += 1
            a_r = adduct[r]
            z_r = charge[a_r] if 0 <= a_r < len(charge) else 1
            ad_ok = adduct_iso_ok[a_r] if 0 <= a_r < len(adduct_iso_ok) else True
            sp_ok = scan_iso_ok[r] if r < len(scan_iso_ok) else True
            sc_iso_ok[g] = ad_ok and sp_ok
            if 0 <= a_r < adduct_iso_delta.shape[0] and sp_ok:
                sc_iso_delta[g, 0] = adduct_iso_delta[a_r, 0]
                sc_iso_delta[g, 1] = adduct_iso_delta[a_r, 1]
                sc_iso_delta[g, 2] = adduct_iso_delta[a_r, 2]
                sc_iso_delta[g, 3] = adduct_iso_delta[a_r, 3]
            else:
                sc_iso_delta[g, 0] = 0.0
                sc_iso_delta[g, 1] = 0.0
                sc_iso_delta[g, 2] = 0.0
                sc_iso_delta[g, 3] = 0.0
            d0 = deltas[a_r, 0] if 0 <= a_r < len(deltas) else PROTON
            d1 = deltas[a_r, 1] if 0 <= a_r < len(deltas) else np.nan
            comp1 = p_r + d0
            has_comp2 = not math.isnan(d1)
            comp2 = p_r - d1 + 2.0 * d0 if has_comp2 else -1.0
            for j in range(nk):
                mj = buf_mz[j]
                wj = buf_w[j]
                if wj <= 1e-6:
                    continue
                tj = t_pk0 + j
                fm1 = 0.0
                fm2h = 0.0
                for k in range(j + 1, nk):
                    mk = buf_mz[k]
                    wk = buf_w[k]
                    dm = mk - mj
                    if dm <= 2.015:
                        if abs(dm - C13) <= 0.015:
                            rat = wk / wj
                            if rat > fm1:
                                fm1 = rat
                        elif M2_HEAVY_LO <= dm < M2_SPLIT:
                            rat = wk / wj
                            if rat > fm2h:
                                fm2h = rat
                    tk = t_pk0 + k
                    if z_r == 1 and (abs(mj + mk - comp1) <= COMP_TOL or (has_comp2 and abs(mj + mk - comp2) <= COMP_TOL)):
                        tok_phys[tj, 3] = 1.0
                        if wk > tok_phys[tj, 4]:
                            tok_phys[tj, 4] = min(wk, 1.0)
                        tok_phys[tk, 3] = 1.0
                        if wj > tok_phys[tk, 4]:
                            tok_phys[tk, 4] = min(wj, 1.0)
                    if dm <= 177.0:
                        if abs(dm - NL_H2O) <= NL_TOL:
                            tok_phys[tj, 5] = 1.0
                            tok_phys[tk, 5] = 1.0
                        elif abs(dm - NL_NH3) <= NL_TOL:
                            tok_phys[tj, 6] = 1.0
                            tok_phys[tk, 6] = 1.0
                        elif abs(dm - NL_CO) <= NL_TOL:
                            tok_phys[tj, 7] = 1.0
                            tok_phys[tk, 7] = 1.0
                        elif abs(dm - NL_CO2) <= NL_TOL:
                            tok_phys[tj, 8] = 1.0
                            tok_phys[tk, 8] = 1.0
                        elif abs(dm - NL_CH2) <= NL_TOL:
                            tok_phys[tj, 9] = 1.0
                            tok_phys[tk, 9] = 1.0
                        elif abs(dm - NL_CH3) <= NL_TOL:
                            tok_phys[tj, 10] = 1.0
                            tok_phys[tk, 10] = 1.0
                        elif abs(dm - NL_ACETYL) <= NL_TOL:
                            tok_phys[tj, 11] = 1.0
                            tok_phys[tk, 11] = 1.0
                        elif abs(dm - NL_HEXOSE) <= NL_TOL:
                            tok_phys[tj, 12] = 1.0
                            tok_phys[tk, 12] = 1.0
                        elif (abs(dm - NL_DEOXYHEX) <= NL_TOL or abs(dm - NL_PENTOSE) <= NL_TOL
                              or abs(dm - NL_GLUCURON) <= NL_TOL or abs(dm - NL_SO3) <= NL_TOL):
                            tok_phys[tj, 13] = 1.0
                            tok_phys[tk, 13] = 1.0
                if fm1 > 0.0 or fm2h > 0.0:
                    c1 = min(fm1, 2.0)
                    c2 = min(fm2h, 2.0)
                    tok_iso[tj, 0] = c1
                    tok_iso[tj, 1] = c2
                    tok_iso[tj, 2] = 1.0
                    tok_phys[tj, 0] = c1
                    tok_phys[tj, 1] = c2
                    tok_phys[tj, 2] = 1.0
            if raw_iso_m2:
                _iso_from_table(iso_table[r], kept[u, s], p_r, sc_iso[g])
            elif raw_iso:
                _iso_raw(mz[r], inten[r], count[r], kept[u, s], prec[r], z_r, sc_iso[g])
            else:
                _iso(buf_mz, buf_w, kept[u, s], p_r, sc_iso[g])
        u_scans[u] = n_scans
        for s in range(S):
            if scans[u, s] >= 0:
                sc_iso[u * S + s, 6] = min(n_scans, 8) / 8.0
        first = u_tok[u]
        if not multi and n_scans == 1:
            for s in range(S):
                if scans[u, s] >= 0:
                    first = sc_tok[u * S + s]
        x_tok[u, 0] = first
        x_mz[u, 0] = mass[u]
        x_delta[u, 0, 0] = 0.0
        x_delta[u, 0, 1] = np.nan
        x_add[u, 0] = -1
        order = np.argsort(-cand_w[:nc], kind="mergesort")
        m = 0
        use_bal = False
        u_adds = np.empty(S, np.int64)
        n_uadd = 0
        if balanced_cross_pool and nc > 0:
            for s in range(S):
                r_s = scans[u, s]
                if r_s < 0:
                    continue
                a_s = adduct[r_s]
                seen_a = False
                for ai in range(n_uadd):
                    if u_adds[ai] == a_s:
                        seen_a = True
                        break
                if not seen_a:
                    u_adds[n_uadd] = a_s
                    n_uadd += 1
            if n_uadd > 1:
                u_adds[:n_uadd].sort()
                use_bal = True
        if use_bal:
            ptr = np.zeros(n_uadd, np.int64)
            progressed = True
            while m < Q and progressed:
                progressed = False
                for ai in range(n_uadd):
                    if m == Q:
                        break
                    target_a = u_adds[ai]
                    p = ptr[ai]
                    picked = False
                    while p < nc:
                        idx_c = order[p]
                        p += 1
                        s_i = cand_s[idx_c]
                        a_i = adduct[scans[u, s_i]]
                        if a_i != target_a:
                            continue
                        dup = False
                        tol = max(POOL_PPM * 1e-6 * cand_mz[idx_c], POOL_ABS)
                        for k in range(m):
                            if abs(x_mz[u, 1 + k] - cand_mz[idx_c]) <= tol and x_add[u, 1 + k] == a_i:
                                dup = True
                                break
                        if dup:
                            continue
                        x_tok[u, 1 + m] = cand_t[idx_c]
                        x_mz[u, 1 + m] = cand_mz[idx_c]
                        x_delta[u, 1 + m, 0] = deltas[a_i, 0]
                        x_delta[u, 1 + m, 1] = deltas[a_i, 1]
                        x_add[u, 1 + m] = a_i
                        m += 1
                        picked = True
                        break
                    ptr[ai] = p
                    if picked:
                        progressed = True
        else:
            for i in order:
                if m == Q:
                    break
                dup = False
                s_i = cand_s[i]
                a_i = adduct[scans[u, s_i]]
                tol = max(POOL_PPM * 1e-6 * cand_mz[i], POOL_ABS)
                for k in range(m):
                    if abs(x_mz[u, 1 + k] - cand_mz[i]) <= tol and x_add[u, 1 + k] == a_i:
                        dup = True
                        break
                if dup:
                    continue
                x_tok[u, 1 + m] = cand_t[i]
                x_mz[u, 1 + m] = cand_mz[i]
                x_delta[u, 1 + m, 0] = deltas[a_i, 0]
                x_delta[u, 1 + m, 1] = deltas[a_i, 1]
                x_add[u, 1 + m] = a_i
                m += 1
        for k in range(m):
            xm = x_mz[u, 1 + k]
            xa = x_add[u, 1 + k]
            tol = max(POOL_PPM * 1e-6 * xm, POOL_ABS)
            seen_mask = np.int64(0)
            n_seen = 0
            multi_add = 0.0
            ce_num = 0.0
            ce_den = 0.0
            ce_lo = 1e9
            ce_hi = -1.0
            for i in range(nc):
                if abs(cand_mz[i] - xm) <= tol:
                    s_i = cand_s[i]
                    r_i = scans[u, s_i]
                    if adduct[r_i] != xa:
                        multi_add = 1.0
                    bit = np.int64(1) << np.int64(s_i)
                    if (seen_mask & bit) == 0:
                        seen_mask |= bit
                        n_seen += 1
                    if has_ce[r_i]:
                        cv = float(ce[r_i, 1])
                        if cv > 0.0:
                            wi = cand_w[i]
                            ce_num += wi * cv
                            ce_den += wi
                            if cv < ce_lo:
                                ce_lo = cv
                            if cv > ce_hi:
                                ce_hi = cv
            x_curve[u, 1 + k, 0] = n_seen / max(float(n_scans), 1.0)
            x_curve[u, 1 + k, 1] = (ce_num / ce_den) / 100.0 if ce_den > 0.0 else 0.0
            x_curve[u, 1 + k, 2] = (ce_hi - ce_lo) / 100.0 if ce_hi >= ce_lo else 0.0
            x_curve[u, 1 + k, 3] = math.log1p(float(n_seen)) / 2.0
            x_curve[u, 1 + k, 4] = multi_add
        for k in range(1 + m, Q + 1):
            x_tok[u, k] = first
        x_len[u] = 1 + m


def caps_of(scans: np.ndarray, total: int, max_scan_peaks: int = PEAKS) -> np.ndarray:
    n = np.maximum((scans >= 0).sum(1, keepdims=True), 1)
    return np.broadcast_to(np.minimum(max_scan_peaks, np.maximum(MIN_SCAN_PEAKS, total // n)), scans.shape).astype(np.int64).copy()


def augment(scans: np.ndarray, caps: np.ndarray, rng: np.random.Generator, p_top: float, p_floor: float
            ) -> tuple[np.ndarray, np.ndarray]:
    caps = caps.copy()
    cut = rng.random(scans.shape) < p_top
    caps[cut] = np.maximum(8, (rng.random(cut.sum()) * (caps[cut] - 7)).astype(np.int64) + 8).clip(max=caps[cut])
    bag_drop = rng.random((scans.shape[0], 1)) < p_floor
    bag_floor = np.exp(rng.uniform(np.log(1e-3), np.log(5e-2), (scans.shape[0], 1)))
    floors = np.broadcast_to(np.where(bag_drop, bag_floor, 0.0), scans.shape).copy()
    return caps, floors


def _adduct_iso_params(spectra) -> tuple[np.ndarray, np.ndarray]:
    cached = getattr(spectra, "_adduct_iso_params_arr", None)
    if cached is not None:
        return cached
    names = getattr(spectra, "names", None)
    if not names:
        n_a = len(spectra.deltas)
        arr = np.ones(n_a, np.bool_)
        dlt = np.zeros((n_a, 4), np.float32)
    else:
        n_a = len(names)
        arr = np.ones(n_a, np.bool_)
        dlt = np.zeros((n_a, 4), np.float32)
        for idx, nm in enumerate(names):
            n_mol, _, delta = adduct_ion_params(nm)
            if n_mol != 1:
                arr[idx] = False
                continue
            d_arr = np.asarray(delta, np.float64)
            dlt[idx, 0] = float(d_arr @ R1_VEC)
            dlt[idx, 1] = float(d_arr @ R1SQ_VEC)
            dlt[idx, 2] = float(d_arr @ R2_LIGHT_VEC)
            dlt[idx, 3] = float(d_arr @ R2_HEAVY_VEC)
    res = (arr, dlt)
    spectra._adduct_iso_params_arr = res
    return res


def units(spectra: Spectra, shape: UnitShape, v: dict, scans: np.ndarray, mass: np.ndarray, multi: bool, total: int,
          rng: np.random.Generator | None = None, p_top: float = 0.0, p_floor: float = 0.0,
          p_ce_drop: float = 0.0, ce_jitter: float = 0.0, p_peak_drop: float = 0.0,
          inten_jitter: float = 0.0, raw_iso: bool = False, raw_iso_m2: bool = False,
          p_iso_drop: float = 0.0, cal_scale: np.ndarray | None = None,
          balanced_cross_pool: bool = False) -> dict:
    U = len(scans)
    assert shape.units >= U
    max_scan_peaks = int(spectra.mz.shape[1]) if spectra.mz.ndim == 2 and spectra.mz.shape[1] > 0 else PEAKS
    caps = caps_of(scans, total, max_scan_peaks=max_scan_peaks)
    floors = np.zeros(scans.shape)
    drop_mask = np.zeros((*scans.shape, max_scan_peaks), np.bool_)
    if rng is not None:
        caps, floors = augment(scans, caps, rng, p_top, p_floor)
        if p_peak_drop > 0.0:
            drop_mask = rng.random((*scans.shape, max_scan_peaks)) < p_peak_drop
    keep = np.full((*scans.shape, max_scan_peaks), -1, np.int64)
    kept = _select(spectra.mz, spectra.inten, spectra.count, scans.astype(np.int64), caps, floors, keep, drop_mask)
    sizes = 1 + (scans >= 0).sum(1) + kept.sum(1)
    row, start = _first_fit(sizes.astype(np.int64), shape.row_len, shape.rows)
    v["tok_unit"][:] = shape.units
    v["tok_scan"][:] = -1 - np.arange(shape.rows * shape.row_len) - shape.units
    q1 = shape.cross_peaks + 1
    x_mz = np.zeros((shape.units, q1))
    x_delta = np.full((shape.units, q1, 2), np.nan)
    x_add = np.full((shape.units, q1), -1, np.int16)
    charge = getattr(spectra, "charge", np.ones(len(spectra.deltas), np.int64))
    if raw_iso_m2:
        iso_table = spectra.ensure_iso_sidecar() if hasattr(spectra, "ensure_iso_sidecar") else getattr(spectra, "raw_iso_table", None)
        if iso_table is None:
            n_sp = len(spectra.count)
            iso_table = np.zeros((n_sp, 6), np.float32)
            for idx_s in range(n_sp):
                cnt_s = int(spectra.count[idx_s])
                if cnt_s > 0:
                    a_s = int(spectra.adduct[idx_s])
                    z_s = int(charge[a_s]) if 0 <= a_s < len(charge) else 1
                    r0, r1, r2h, r2c, r3, rh = _extract_scan(
                        float(spectra.precursor[idx_s]),
                        np.asarray(spectra.mz[idx_s, :cnt_s], np.float64),
                        np.asarray(spectra.inten[idx_s, :cnt_s], np.float64),
                        0, cnt_s, DEFAULT_TOL_DA, z_s,
                    )
                    iso_table[idx_s] = (r0, r1, r2h, r2c, r3, rh)
            spectra.raw_iso_table = iso_table
        elif iso_table.dtype != np.float32:
            iso_table = np.asarray(iso_table, dtype=np.float32)
    else:
        iso_table = np.zeros((1, 6), np.float32)
    adduct_iso_ok, adduct_iso_delta = _adduct_iso_params(spectra)
    raw_scan_ok = getattr(spectra, "scan_iso_ok", None)
    scan_iso_ok = (
        np.asarray(raw_scan_ok, dtype=np.bool_)
        if raw_scan_ok is not None
        else np.ones(len(spectra.count), dtype=np.bool_)
    )
    cs_arr = np.ones(U, np.float64) if cal_scale is None else np.asarray(cal_scale, np.float64)
    sc_iso_delta = v.get("sc_iso_delta")
    if sc_iso_delta is None:
        sc_iso_delta = np.zeros((len(v["sc_iso_ok"]), 4), np.float32)
    _fill(spectra.mz, spectra.inten, spectra.count, spectra.precursor, spectra.adduct, spectra.ce, spectra.has_ce,
          scans.astype(np.int64), keep, kept, np.asarray(mass, np.float64), multi, row, start, shape.row_len,
          v["tok_mz"], v["tok_int"], v["tok_iso"], v["tok_phys"], v["tok_kind"], v["tok_unit"], v["tok_scan"], v["sc_prec"],
          v["sc_adduct"], v["sc_ce"], v["sc_iso"], v["sc_index"], v["sc_tok"], v["sc_valid"], v["sc_iso_ok"], sc_iso_delta, v["u_mass"],
          v["u_scans"], v["u_tok"], v["u_valid"], v["x_tok"], v["x_len"], v["x_curve"], x_mz, x_delta, x_add,
          spectra.deltas, charge, adduct_iso_ok, adduct_iso_delta, scan_iso_ok, raw_iso, raw_iso_m2, iso_table, cs_arr, balanced_cross_pool)
    if rng is not None and p_iso_drop > 0.0:
        drop_iso = rng.random(U) < p_iso_drop
        if drop_iso.any():
            sc_iso_u = v["sc_iso"][: U * MAX_SCANS].reshape(U, MAX_SCANS, N_ISO)
            sc_iso_u[drop_iso, :, :5] = 0.0
            tu = v["tok_unit"]
            in_u = (tu >= 0) & (tu < U)
            drop_tok = np.zeros(len(tu), np.bool_)
            drop_tok[in_u] = drop_iso[tu[in_u]]
            v["tok_iso"][drop_tok] = 0.0
            v["tok_phys"][drop_tok, :3] = 0.0
    if rng is not None and inten_jitter > 0.0:
        pk = v["tok_kind"] == KIND_PEAK
        n_pk = int(pk.sum())
        if n_pk:
            mult = np.exp(rng.normal(0.0, inten_jitter, n_pk)).astype(np.float32)
            v["tok_int"][pk] = np.clip(v["tok_int"][pk] * mult, 1e-4, 1.0)
    if rng is not None and (p_ce_drop > 0.0 or ce_jitter > 0.0):
        sc_ce = v["sc_ce"][: U * MAX_SCANS].reshape(U, MAX_SCANS, 4)
        xc_u = v["x_curve"][:U]
        if ce_jitter > 0.0:
            has = sc_ce[:, :, 3] > 0.5
            if has.any():
                bag_shift = rng.normal(0.0, ce_jitter * 2.0, (U, 1, 1)).astype(np.float32)
                scan_shift = rng.normal(0.0, ce_jitter, (U, MAX_SCANS, 1)).astype(np.float32)
                sc_ce[:, :, :3] = np.where(has[:, :, None], np.maximum(sc_ce[:, :, :3] + bag_shift + scan_shift, 1.0), 0.0)
                has_xc = xc_u[:, :, 1] > 0.0
                xc_u[:, :, 1] = np.where(has_xc, np.maximum(xc_u[:, :, 1] + bag_shift[:, :, 0] / 100.0, 0.01), 0.0)
        if p_ce_drop > 0.0:
            drop = rng.random(U) < p_ce_drop
            sc_ce[drop] = 0.0
            xc_u[drop, :, 1:3] = 0.0
    return {"x_mz": x_mz[:U], "x_delta": x_delta[:U], "x_len": v["x_len"][:U].astype(np.int64), "fit": row >= 0}
