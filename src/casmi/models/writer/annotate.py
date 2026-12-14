from __future__ import annotations

import numpy as np
from numba import njit

from casmi.core.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.models.inverse.annotate import I_H, M_H, MAX_MATCHES, RDBE_WEIGHT, TOL_ABS, TOL_PPM

ALTS = 4
ERR_UNIT = 1e-7
ISO_KINDS = 6
ABSENT = 255
N_CARRIERS = 4
TOL_PPM_ANALOG = 15.0
TOL_DA_MIN = 0.005

I_C = ELEMENT_INDEX["C"]
I_S = ELEMENT_INDEX["S"]
I_Cl = ELEMENT_INDEX["Cl"]
I_Br = ELEMENT_INDEX["Br"]
DM_13C = 1.003354835
DM_2C13 = 2.0 * DM_13C
DM_34S = 1.9957959
DM_37CL = 1.9970499
DM_81BR = 1.9979535
_ISO_PRIORITY = 1e3


def carrier_of_adduct(name: str) -> int:
    if name.endswith("-"):
        return 3
    if "+Na" in name or "+2Na" in name:
        return 1
    if "+K" in name or "+2K" in name:
        return 2
    return 0


def adduct_carrier_table(adduct_names: list[str] | tuple[str, ...]) -> np.ndarray:
    return np.array([carrier_of_adduct(n) for n in adduct_names], dtype=np.int8)


@njit(cache=True, nogil=True)
def _insert_alt(
    q: int,
    score: float,
    resid: float,
    mz_q: float,
    k_code: int,
    heavy: np.ndarray,
    counts: np.ndarray,
    nh: int,
    h: int,
    best: np.ndarray,
    alt: np.ndarray,
    err: np.ndarray,
    kind: np.ndarray,
    n: np.ndarray,
) -> None:
    a_max, n_el = alt.shape[1], alt.shape[2]
    if n[q] < MAX_MATCHES:
        n[q] += 1
    if score >= best[q, a_max - 1]:
        return
    a = a_max - 1
    while a > 0 and best[q, a - 1] > score:
        best[q, a] = best[q, a - 1]
        err[q, a] = err[q, a - 1]
        kind[q, a] = kind[q, a - 1]
        for e in range(n_el):
            alt[q, a, e] = alt[q, a - 1, e]
        a -= 1
    best[q, a] = score
    err[q, a] = int(np.round(resid / mz_q / ERR_UNIT))
    kind[q, a] = k_code
    for e in range(n_el):
        alt[q, a, e] = 0
    for j in range(nh):
        alt[q, a, heavy[j]] = counts[j]
    alt[q, a, I_H] = h


@njit(cache=True, nogil=True)
def _eval_iso_leaf(
    m: float,
    rdbe0: float,
    h_max: int,
    nh: int,
    heavy: np.ndarray,
    counts: np.ndarray,
    j_c: int,
    j_s: int,
    j_cl: int,
    j_br: int,
    n_del: int,
    del_v: np.ndarray,
    del_k: np.ndarray,
    mz_s: np.ndarray,
    tol_s: np.ndarray,
    order: np.ndarray,
    q_len: int,
    tol_pad: float,
    h_span: float,
    m2_shifts: np.ndarray,
    best: np.ndarray,
    alt: np.ndarray,
    err: np.ndarray,
    kind: np.ndarray,
    n: np.ndarray,
) -> None:
    has_c1 = j_c >= 0 and counts[j_c] >= 1
    nm2 = 0
    if j_c >= 0 and counts[j_c] >= 2:
        m2_shifts[nm2] = DM_2C13
        nm2 += 1
    if j_s >= 0 and counts[j_s] >= 1:
        m2_shifts[nm2] = DM_34S
        nm2 += 1
    if j_cl >= 0 and counts[j_cl] >= 1:
        m2_shifts[nm2] = DM_37CL
        nm2 += 1
    if j_br >= 0 and counts[j_br] >= 1:
        m2_shifts[nm2] = DM_81BR
        nm2 += 1
    max_iso_here = DM_2C13 if nm2 > 0 else (DM_13C if has_c1 else 0.0)
    for di in range(n_del):
        d = del_v[di]
        k = del_k[di]
        lo_v = m + d - tol_pad
        hi_v = m + d + h_span + max_iso_here
        lo_i = np.searchsorted(mz_s, lo_v)
        for idx in range(lo_i, q_len):
            mz_q = mz_s[idx]
            if mz_q > hi_v:
                break
            tol = tol_s[idx]
            q = order[idx]
            r0 = mz_q - d - m
            h = int(np.round(r0 / M_H))
            if 0 <= h <= h_max and rdbe0 - 0.5 * h >= -1.0:
                resid = r0 - h * M_H
                e_abs = abs(resid)
                if e_abs <= tol:
                    _insert_alt(q, e_abs, resid, mz_q, k, heavy, counts, nh, h, best, alt, err, kind, n)
            if has_c1:
                r1 = r0 - DM_13C
                h = int(np.round(r1 / M_H))
                if 0 <= h <= h_max and rdbe0 - 0.5 * h >= -1.0:
                    resid = r1 - h * M_H
                    e_abs = abs(resid)
                    if e_abs <= tol:
                        _insert_alt(
                            q, _ISO_PRIORITY + e_abs, resid, mz_q, k + 2, heavy, counts, nh, h, best, alt, err, kind, n
                        )
            if nm2 > 0:
                best_e2 = np.inf
                best_res2 = 0.0
                best_h2 = -1
                for c2 in range(nm2):
                    r2 = r0 - m2_shifts[c2]
                    h = int(np.round(r2 / M_H))
                    if 0 <= h <= h_max and rdbe0 - 0.5 * h >= -1.0:
                        resid = r2 - h * M_H
                        e_abs = abs(resid)
                        if e_abs <= tol and e_abs < best_e2:
                            best_e2 = e_abs
                            best_res2 = resid
                            best_h2 = h
                if best_h2 >= 0:
                    _insert_alt(
                        q,
                        2.0 * _ISO_PRIORITY + best_e2,
                        best_res2,
                        mz_q,
                        k + 4,
                        heavy,
                        counts,
                        nh,
                        best_h2,
                        best,
                        alt,
                        err,
                        kind,
                        n,
                    )


@njit(cache=True, nogil=True)
def annotate_top_iso(
    formula: np.ndarray,
    mz: np.ndarray,
    deltas: np.ndarray,
    alt: np.ndarray,
    err: np.ndarray,
    kind: np.ndarray,
    n: np.ndarray,
    tol_ppm: float = TOL_PPM,
    tol_abs: float = TOL_ABS,
) -> None:
    q_len = len(mz)
    if q_len == 0:
        return
    n_el = len(formula)
    a_max = alt.shape[1]
    heavy = np.empty(n_el, np.int64)
    hmass = np.empty(n_el, np.float64)
    hrdbe = np.empty(n_el, np.float64)
    hcap = np.empty(n_el, np.int64)
    nh = 0
    for e in range(n_el):
        if e != I_H and formula[e] > 0:
            heavy[nh] = e
            hmass[nh] = ELEMENT_MASSES[e]
            hrdbe[nh] = RDBE_WEIGHT[e]
            hcap[nh] = formula[e]
            nh += 1
    for i in range(nh):
        for j in range(i + 1, nh):
            if hmass[j] > hmass[i]:
                heavy[i], heavy[j] = heavy[j], heavy[i]
                hmass[i], hmass[j] = hmass[j], hmass[i]
                hrdbe[i], hrdbe[j] = hrdbe[j], hrdbe[i]
                hcap[i], hcap[j] = hcap[j], hcap[i]
    j_c, j_s, j_cl, j_br = -1, -1, -1, -1
    for j in range(nh):
        e = heavy[j]
        if e == I_C:
            j_c = j
        elif e == I_S:
            j_s = j
        elif e == I_Cl:
            j_cl = j
        elif e == I_Br:
            j_br = j

    h_max = int(formula[I_H])
    order = np.argsort(mz)
    mz_s = np.empty(q_len, np.float64)
    tol_s = np.empty(q_len, np.float64)
    tol_max = 0.0
    for i in range(q_len):
        v = mz[order[i]]
        mz_s[i] = v
        t = max(tol_ppm * 1e-6 * v, tol_abs)
        tol_s[i] = t
        if t > tol_max:
            tol_max = t

    n_del = 0
    del_v = np.empty(2, np.float64)
    del_k = np.empty(2, np.int64)
    min_del = np.inf
    max_del = -np.inf
    for k in range(2):
        d = deltas[k]
        if not np.isnan(d):
            del_v[n_del] = d
            del_k[n_del] = k
            n_del += 1
            if d < min_del:
                min_del = d
            if d > max_del:
                max_del = d
    if n_del == 0:
        return

    best = np.full((q_len, a_max), np.inf)
    tol_pad = tol_max + 1e-9
    h_span = h_max * M_H + tol_pad
    top = mz_s[q_len - 1] - min_del + tol_pad
    low_m = mz_s[0] - max_del - h_max * M_H - DM_2C13 - tol_pad
    m2_shifts = np.empty(4, np.float64)
    counts = np.zeros(max(nh, 1), np.int64)

    if nh == 0:
        if low_m <= 0.0 <= top:
            _eval_iso_leaf(
                0.0,
                1.0,
                h_max,
                0,
                heavy,
                counts,
                j_c,
                j_s,
                j_cl,
                j_br,
                n_del,
                del_v,
                del_k,
                mz_s,
                tol_s,
                order,
                q_len,
                tol_pad,
                h_span,
                m2_shifts,
                best,
                alt,
                err,
                kind,
                n,
            )
        return

    m_stack = np.zeros(nh + 1, np.float64)
    r_stack = np.ones(nh + 1, np.float64)
    rem_mass = np.zeros(nh, np.float64)
    for j in range(nh - 2, -1, -1):
        rem_mass[j] = rem_mass[j + 1] + hcap[j + 1] * hmass[j + 1]

    depth = 0
    counts[0] = -1
    while depth >= 0:
        c = counts[depth] + 1
        if c == 0:
            need = low_m - m_stack[depth] - rem_mass[depth]
            if need > 0.0:
                c = int(np.ceil(need / hmass[depth]))
                if c > 0 and m_stack[depth] + (c - 1) * hmass[depth] + rem_mass[depth] >= low_m:
                    c -= 1
        if c > hcap[depth]:
            depth -= 1
            continue
        m = m_stack[depth] + c * hmass[depth]
        if m > top:
            depth -= 1
            continue
        counts[depth] = c
        rdbe0 = r_stack[depth] + c * hrdbe[depth]
        if depth + 1 < nh:
            depth += 1
            m_stack[depth] = m
            r_stack[depth] = rdbe0
            counts[depth] = -1
        elif m >= low_m:
            _eval_iso_leaf(
                m,
                rdbe0,
                h_max,
                nh,
                heavy,
                counts,
                j_c,
                j_s,
                j_cl,
                j_br,
                n_del,
                del_v,
                del_k,
                mz_s,
                tol_s,
                order,
                q_len,
                tol_pad,
                h_span,
                m2_shifts,
                best,
                alt,
                err,
                kind,
                n,
            )


@njit(cache=True, nogil=True)
def annotate_row_iso(
    i: int,
    formula: np.ndarray,
    deltas: np.ndarray,
    s_adduct: np.ndarray,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_n: np.ndarray,
    p_alt: np.ndarray,
    p_err: np.ndarray,
    p_kind: np.ndarray,
) -> None:
    t_max = p_slot.shape[1]
    a_max = p_alt.shape[2]
    n_el = p_alt.shape[3]
    a = 0
    while a < t_max and p_slot[i, a] != ABSENT:
        ad = int(s_adduct[i, p_slot[i, a]])
        b = a + 1
        while b < t_max and p_slot[i, b] != ABSENT and int(s_adduct[i, p_slot[i, b]]) == ad:
            b += 1
        if ad >= 0 and ad < len(deltas):
            q = b - a
            alt = np.zeros((q, a_max, n_el), np.uint8)
            err = np.zeros((q, a_max), np.int16)
            kind = np.zeros((q, a_max), np.uint8)
            fit = np.zeros(q, np.uint8)
            annotate_top_iso(formula, p_mz[i, a:b].astype(np.float64), deltas[ad], alt, err, kind, fit)
            p_n[i, a:b] = fit
            p_alt[i, a:b] = alt
            p_err[i, a:b] = err
            p_kind[i, a:b] = kind
        a = b


@njit(cache=True, nogil=True)
def align_peaks_lossless(
    i: int,
    k: int,
    s_adduct: np.ndarray,
    cand_slot: np.ndarray,
    cand_mz: np.ndarray,
    cand_w: np.ndarray,
    n_cand: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    p_sw: np.ndarray,
) -> int:
    t_max = p_slot.shape[1]
    s_max = p_sw.shape[2]
    if n_cand == 0:
        return 0
    grp_adduct = np.empty(k, np.int16)
    grp_size = np.zeros(k, np.int64)
    slot_grp = np.empty(k, np.int64)
    n_grp = 0
    for s in range(k):
        ad = s_adduct[i, s]
        found = -1
        for g in range(n_grp):
            if grp_adduct[g] == ad:
                found = g
                break
        if found < 0:
            found = n_grp
            grp_adduct[n_grp] = ad
            n_grp += 1
        slot_grp[s] = found
        grp_size[found] += 1
    keys = np.empty(n_cand, np.float64)
    for j in range(n_cand):
        keys[j] = slot_grp[cand_slot[j]] * 1e6 + cand_mz[j]
    order = np.argsort(keys, kind="mergesort")
    cl_grp = np.empty(n_cand, np.int64)
    cl_rep_slot = np.empty(n_cand, np.int64)
    cl_rep_mz = np.empty(n_cand, np.float64)
    cl_rep_w = np.empty(n_cand, np.float32)
    cl_sw = np.zeros((n_cand, s_max), np.float32)
    n_cl = 0
    cur_grp = -1
    anchor_mz = -1.0
    for idx in range(n_cand):
        j = order[idx]
        sl = cand_slot[j]
        g = slot_grp[sl]
        mz = cand_mz[j]
        w = cand_w[j]
        tol = max(10e-6 * anchor_mz, 0.002) if anchor_mz > 0.0 else 0.0
        if n_cl == 0 or g != cur_grp or (mz - anchor_mz) > tol or cl_sw[n_cl - 1, sl] > 0.0:
            c = n_cl
            n_cl += 1
            cur_grp = g
            anchor_mz = mz
            cl_grp[c] = g
            cl_rep_slot[c] = sl
            cl_rep_mz[c] = mz
            cl_rep_w[c] = w
            cl_sw[c, sl] = w
        else:
            c = n_cl - 1
            cl_sw[c, sl] = w
            if w > cl_rep_w[c]:
                cl_rep_w[c] = w
                cl_rep_slot[c] = sl
                cl_rep_mz[c] = mz
    cl_imp = np.empty(n_cl, np.float64)
    for c in range(n_cl):
        n_pres = 0
        for s in range(k):
            if cl_sw[c, s] > 0.0:
                n_pres += 1
        cl_imp[c] = cl_rep_w[c] * (1.0 + 0.15 * (n_pres - 1) / grp_size[cl_grp[c]])
    keep = np.argsort(-cl_imp, kind="mergesort")[:t_max] if n_cl > t_max else np.arange(n_cl, dtype=np.int64)
    n_out = len(keep)
    out_keys = np.empty(n_out, np.float64)
    for idx in range(n_out):
        c = keep[idx]
        out_keys[idx] = cl_grp[c] * 1e6 + cl_rep_mz[c]
    out_ord = np.argsort(out_keys, kind="mergesort")
    for t in range(n_out):
        c = keep[out_ord[t]]
        p_slot[i, t] = cl_rep_slot[c]
        p_mz[i, t] = cl_rep_mz[c]
        p_w[i, t] = cl_rep_w[c]
        for s in range(k):
            p_sw[i, t, s] = cl_sw[c, s]
    return n_out


@njit(cache=True, nogil=True)
def _match_sorted(
    mz: float, arr_mz: np.ndarray, arr_w: np.ndarray, lo: int, hi: int, tol: float
) -> tuple[float, float]:
    if hi <= lo:
        return 0.0, 0.0
    left, right = lo, hi
    target = mz - tol
    while left < right:
        mid = (left + right) >> 1
        if arr_mz[mid] < target:
            left = mid + 1
        else:
            right = mid
    best_w = 0.0
    best_err = 0.0
    i = left
    upper = mz + tol
    while i < hi and arr_mz[i] <= upper:
        w = float(arr_w[i])
        if w > best_w:
            best_w = w
            best_err = (float(arr_mz[i]) - mz) / tol
        i += 1
    return best_w, best_err


@njit(cache=True, nogil=True)
def _has_match_sorted(mz: float, arr_mz: np.ndarray, lo: int, hi: int, tol: float) -> bool:
    if hi <= lo:
        return False
    left, right = lo, hi
    target = mz - tol
    while left < right:
        mid = (left + right) >> 1
        if arr_mz[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left < hi and arr_mz[left] <= mz + tol


@njit(cache=True, nogil=True)
def fill_peak_analog(
    ev_i: int,
    ctx_i: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    q_mass: float,
    a_mols: np.ndarray,
    a_masses: np.ndarray,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
    out_p_analog: np.ndarray,
    out_frac: np.ndarray,
) -> None:
    k_slots = len(a_mols)
    total_w = 0.0
    for j in range(q_peaks):
        total_w += float(p_w[ev_i, j])
    if total_w <= 0.0:
        return
    for r in range(k_slots):
        m = int(a_mols[r])
        if m < 0:
            continue
        dm = q_mass - float(a_masses[r])
        abs_dm = dm if dm >= 0.0 else -dm
        d_sum = 0.0
        s_sum = 0.0
        for j in range(q_peaks):
            sl = int(p_slot[ev_i, j])
            ad = int(s_adduct[ev_i, sl])
            if ad < 0 or ad >= len(adduct_carrier):
                continue
            cc = int(adduct_carrier[ad])
            lo = int(cc_off[m * N_CARRIERS + cc])
            hi = int(cc_off[m * N_CARRIERS + cc + 1])
            if hi <= lo:
                continue
            mz = float(p_mz[ev_i, j])
            tol = max(TOL_PPM_ANALOG * 1e-6 * mz, TOL_DA_MIN)
            dw, de = _match_sorted(mz, cc_mz, cc_w, lo, hi, tol)
            out_p_analog[ctx_i, j, r, 0] = dw
            out_p_analog[ctx_i, j, r, 1] = de
            if dw > 0.0:
                d_sum += float(p_w[ev_i, j])
            if abs_dm > 2.0 * tol and (mz - dm) > 10.0:
                sw, se = _match_sorted(mz - dm, cc_mz, cc_w, lo, hi, tol)
                out_p_analog[ctx_i, j, r, 2] = sw
                out_p_analog[ctx_i, j, r, 3] = se
                if sw > 0.0:
                    s_sum += float(p_w[ev_i, j])
        out_frac[ctx_i, r, 0] = d_sum / total_w
        out_frac[ctx_i, r, 1] = s_sum / total_w


@njit(cache=True, nogil=True)
def fill_decoy_absent(
    ev_i: int,
    ctx_i: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    q_mass: float,
    a_mols: np.ndarray,
    a_masses: np.ndarray,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
    out_absent: np.ndarray,
) -> None:
    if q_peaks <= 0:
        return
    q_cnt = np.zeros(N_CARRIERS, np.int32)
    q_cc_mz = np.empty((N_CARRIERS, q_peaks), np.float64)
    for j in range(q_peaks):
        sl = int(p_slot[ev_i, j])
        ad = int(s_adduct[ev_i, sl])
        if ad < 0 or ad >= len(adduct_carrier):
            continue
        cc = int(adduct_carrier[ad])
        c = q_cnt[cc]
        q_cc_mz[cc, c] = float(p_mz[ev_i, j])
        q_cnt[cc] = c + 1
    for cc in range(N_CARRIERS):
        if q_cnt[cc] > 1:
            q_cc_mz[cc, : q_cnt[cc]].sort()

    k_slots = len(a_mols)
    for r in range(k_slots):
        m = int(a_mols[r])
        if m < 0:
            continue
        dm = q_mass - float(a_masses[r])
        abs_dm = dm if dm >= 0.0 else -dm
        total_aw = 0.0
        absent_aw = 0.0
        for cc in range(N_CARRIERS):
            qc = int(q_cnt[cc])
            if qc == 0:
                continue
            lo = int(cc_off[m * N_CARRIERS + cc])
            hi = int(cc_off[m * N_CARRIERS + cc + 1])
            if hi <= lo:
                continue
            q_arr = q_cc_mz[cc]
            for k in range(lo, hi):
                amz = float(cc_mz[k])
                aw = float(cc_w[k])
                total_aw += aw
                tol = max(TOL_PPM_ANALOG * 1e-6 * amz, TOL_DA_MIN)
                if _has_match_sorted(amz, q_arr, 0, qc, tol):
                    continue
                if abs_dm > 2.0 * tol and _has_match_sorted(amz + dm, q_arr, 0, qc, tol):
                    continue
                absent_aw += aw
        out_absent[ctx_i, r] = absent_aw / total_aw if total_aw > 0.0 else 0.0


@njit(cache=True, nogil=True)
def calc_carrier_cos(
    ev_i: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    m: int,
    cc_off: np.ndarray,
    cc_mz: np.ndarray,
    cc_w: np.ndarray,
) -> float:
    if q_peaks <= 0 or m < 0:
        return 0.0
    dot = 0.0
    q_norm = 0.0
    a_norm = 0.0
    seen_cc = np.zeros(N_CARRIERS, np.int8)
    for j in range(q_peaks):
        sl = int(p_slot[ev_i, j])
        ad = int(s_adduct[ev_i, sl])
        if ad < 0 or ad >= len(adduct_carrier):
            continue
        cc = int(adduct_carrier[ad])
        lo = int(cc_off[m * N_CARRIERS + cc])
        hi = int(cc_off[m * N_CARRIERS + cc + 1])
        if hi <= lo:
            continue
        wq = float(p_w[ev_i, j])
        q_norm += wq * wq
        seen_cc[cc] = 1
        mz = float(p_mz[ev_i, j])
        tol = max(TOL_PPM_ANALOG * 1e-6 * mz, TOL_DA_MIN)
        aw, _ = _match_sorted(mz, cc_mz, cc_w, lo, hi, tol)
        if aw > 0.0:
            dot += wq * aw
    for cc in range(N_CARRIERS):
        if seen_cc[cc]:
            lo = int(cc_off[m * N_CARRIERS + cc])
            hi = int(cc_off[m * N_CARRIERS + cc + 1])
            for k in range(lo, hi):
                aw = float(cc_w[k])
                a_norm += aw * aw
    if q_norm <= 0.0 or a_norm <= 0.0:
        return 0.0
    c = dot / np.sqrt(q_norm * a_norm)
    return 1.0 if c > 1.0 else c


@njit(cache=True, nogil=True)
def fill_peak_analog_slot(
    ev_i: int,
    ctx_i: int,
    slot_r: int,
    q_peaks: int,
    p_slot: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    q_mass: float,
    a_mass: float,
    a_cc: int,
    a_mz: np.ndarray,
    a_w: np.ndarray,
    a_len: int,
    out_p_analog: np.ndarray,
) -> tuple[float, float, float, float, float]:
    total_w = 0.0
    for j in range(q_peaks):
        total_w += float(p_w[ev_i, j])
    if total_w <= 0.0 or a_len <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    dm = q_mass - a_mass
    abs_dm = dm if dm >= 0.0 else -dm
    d_sum = 0.0
    s_sum = 0.0
    dot_d = 0.0
    dot_m = 0.0
    q_norm = 0.0
    q_cnt = 0
    q_arr = np.empty(q_peaks, np.float64)
    a_is_neg = a_cc == 3
    for j in range(q_peaks):
        sl = int(p_slot[ev_i, j])
        ad = int(s_adduct[ev_i, sl])
        if ad < 0 or ad >= len(adduct_carrier):
            continue
        cc = int(adduct_carrier[ad])
        if a_cc >= 0 and (cc == 3) != a_is_neg:
            continue
        mz = float(p_mz[ev_i, j])
        wq = float(p_w[ev_i, j])
        q_arr[q_cnt] = mz
        q_cnt += 1
        q_norm += wq * wq
        tol = max(TOL_PPM_ANALOG * 1e-6 * mz, TOL_DA_MIN)
        dw, de = _match_sorted(mz, a_mz, a_w, 0, a_len, tol)
        out_p_analog[ctx_i, j, slot_r, 0] = dw
        out_p_analog[ctx_i, j, slot_r, 1] = de
        sw = 0.0
        if dw > 0.0:
            d_sum += wq
            dot_d += wq * dw
        if abs_dm > 2.0 * tol and (mz - dm) > 10.0:
            sw, se = _match_sorted(mz - dm, a_mz, a_w, 0, a_len, tol)
            out_p_analog[ctx_i, j, slot_r, 2] = sw
            out_p_analog[ctx_i, j, slot_r, 3] = se
            if sw > 0.0:
                s_sum += wq
        best_mw = dw if dw >= sw else sw
        if best_mw > 0.0:
            dot_m += wq * best_mw
    if q_cnt > 1:
        q_arr[:q_cnt].sort()
    a_norm = 0.0
    total_aw = 0.0
    absent_aw = 0.0
    for k in range(a_len):
        amz = float(a_mz[k])
        aw = float(a_w[k])
        a_norm += aw * aw
        total_aw += aw
        if q_cnt > 0:
            tol = max(TOL_PPM_ANALOG * 1e-6 * amz, TOL_DA_MIN)
            if not _has_match_sorted(amz, q_arr, 0, q_cnt, tol) and not (
                abs_dm > 2.0 * tol and _has_match_sorted(amz + dm, q_arr, 0, q_cnt, tol)
            ):
                absent_aw += aw
    denom = np.sqrt(q_norm * a_norm) if (q_norm > 0.0 and a_norm > 0.0) else 0.0
    cos_d = dot_d / denom if denom > 0.0 else 0.0
    cos_m = dot_m / denom if denom > 0.0 else 0.0
    if cos_d > 1.0:
        cos_d = 1.0
    if cos_m > 1.0:
        cos_m = 1.0
    frac_d = d_sum / total_w
    frac_s = s_sum / total_w
    frac_abs = absent_aw / total_aw if (total_aw > 0.0 and q_cnt > 0) else 0.0
    return cos_d, cos_m, frac_d, frac_s, frac_abs
