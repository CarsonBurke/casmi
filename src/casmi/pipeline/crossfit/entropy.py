from __future__ import annotations

import numpy as np
from numba import njit, prange

FLOOR = 0.005
TOP = 200
TOL = 0.01
TOL_V2 = 0.005
LN4 = np.log(4.0)


@njit(cache=True)
def _centroid_peaks(mz: np.ndarray, intensity: np.ndarray, centroid_da: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(mz)
    if n <= 1 or centroid_da <= 0.0:
        return mz.astype(np.float32), intensity.astype(np.float32)
    cur_m = mz.astype(np.float64)
    cur_i = intensity.astype(np.float64)
    while True:
        m_n = len(cur_m)
        if m_n <= 1:
            break
        order = np.argsort(-cur_i)
        used = np.zeros(m_n, np.bool_)
        out_m = np.empty(m_n, np.float64)
        out_i = np.empty(m_n, np.float64)
        k = 0
        merged_any = False
        for p in range(m_n):
            idx = order[p]
            if used[idx]:
                continue
            used[idx] = True
            center = cur_m[idx]
            w_sum = cur_i[idx]
            m_sum = center * w_sum
            j = idx - 1
            while j >= 0 and center - cur_m[j] <= centroid_da:
                if not used[j]:
                    used[j] = True
                    w_sum += cur_i[j]
                    m_sum += cur_m[j] * cur_i[j]
                    merged_any = True
                j -= 1
            j = idx + 1
            while j < m_n and cur_m[j] - center <= centroid_da:
                if not used[j]:
                    used[j] = True
                    w_sum += cur_i[j]
                    m_sum += cur_m[j] * cur_i[j]
                    merged_any = True
                j += 1
            out_m[k] = m_sum / w_sum
            out_i[k] = w_sum
            k += 1
        ord_m = np.argsort(out_m[:k])
        cur_m = out_m[:k][ord_m]
        cur_i = out_i[:k][ord_m]
        if not merged_any:
            break
    return cur_m.astype(np.float32), cur_i.astype(np.float32)


def clean(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor: float,
    *,
    centroid_da: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    mz, intensity = np.asarray(mz, np.float32), np.nan_to_num(np.asarray(intensity, np.float32))
    keep = mz <= (precursor + 2.0 if np.isfinite(precursor) else 1e9)
    if centroid_da > 0.0:
        keep &= np.isfinite(mz) & (mz > 0.0) & (intensity > 0.0)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz) or intensity.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    if centroid_da > 0.0 and len(mz) > 1:
        order0 = np.argsort(mz, kind="stable")
        mz, intensity = _centroid_peaks(mz[order0], intensity[order0], float(centroid_da))
    top = intensity.max()
    keep = intensity >= FLOOR * top
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > TOP:
        order = np.argsort(-intensity, kind="stable")[:TOP]
        mz, intensity = mz[order], intensity[order]
    order = np.argsort(mz, kind="stable")
    return mz[order], intensity[order] / top


@njit(cache=True)
def weight(p):
    p = p / p.sum()
    h = 0.0
    for v in p:
        if v > 0:
            h -= v * np.log(v)
    if h < 3.0:
        p = p ** (0.25 + 0.25 * h)
        p = p / p.sum()
    return p


@njit(cache=True)
def similarity(m1, i1, m2, i2, tol, tol_ppm=0.0):
    n1, n2 = len(m1), len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0
    a, b = weight(i1.astype(np.float64)), weight(i2.astype(np.float64))
    ps = np.empty(n1 * n2)
    pi = np.empty(n1 * n2, np.int64)
    pj = np.empty(n1 * n2, np.int64)
    ppm_frac = tol_ppm * 1e-6 if tol_ppm > 0.0 else 0.0
    if ppm_frac >= 0.5:
        ppm_frac = 0.5
    k, start = 0, 0
    for x in range(n1):
        mx = m1[x]
        if ppm_frac > 0.0:
            pm_tol = mx * ppm_frac
            lo_tol = tol if tol >= pm_tol else pm_tol
            hi_ppm = mx / (1.0 - ppm_frac)
            hi_da = mx + tol
            hi_mz = hi_da if hi_da >= hi_ppm else hi_ppm
        else:
            lo_tol = tol
            hi_mz = mx + tol
        while start < n2 and m2[start] < mx - lo_tol:
            start += 1
        y = start
        while y < n2 and m2[y] <= hi_mz:
            s = a[x] + b[y]
            ps[k] = (s * np.log(s) - a[x] * np.log(a[x]) - b[y] * np.log(b[y])) / LN4
            pi[k], pj[k] = x, y
            k += 1
            y += 1
    if k == 0:
        return 0.0
    order = np.argsort(-ps[:k])
    u1, u2 = np.zeros(n1, np.bool_), np.zeros(n2, np.bool_)
    total = 0.0
    for o in order:
        if not u1[pi[o]] and not u2[pj[o]]:
            total += ps[o]
            u1[pi[o]] = True
            u2[pj[o]] = True
    return total


@njit(cache=True)
def _noprec_sorted(m: np.ndarray, intensity: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    cut = p - 0.5 if np.isfinite(p) else 1e9
    n = len(m)
    count = 0
    for idx in range(n):
        if m[idx] < cut and m[idx] > 0.0 and intensity[idx] > 0.0:
            count += 1
    out_m = np.empty(count, np.float64)
    out_i = np.empty(count, np.float64)
    k = 0
    is_sorted = True
    prev = -1.0
    for idx in range(n):
        mv = float(m[idx])
        iv = float(intensity[idx])
        if mv < cut and mv > 0.0 and iv > 0.0:
            if k > 0 and mv < prev:
                is_sorted = False
            out_m[k] = mv
            out_i[k] = iv
            prev = mv
            k += 1
    if not is_sorted and count > 1:
        order = np.argsort(out_m)
        return out_m[order], out_i[order]
    return out_m, out_i


@njit(cache=True)
def noprec_stats(
    m1: np.ndarray,
    i1: np.ndarray,
    p1: float,
    m2: np.ndarray,
    i2: np.ndarray,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> tuple[float, int]:
    a_m, a_i = _noprec_sorted(m1, i1, p1)
    b_m, b_i = _noprec_sorted(m2, i2, p2)
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    sim = similarity(a_m, a_i, b_m, b_i, tol, tol_ppm)
    ppm_frac = tol_ppm * 1e-6 if tol_ppm > 0.0 else 0.0
    if ppm_frac >= 0.5:
        ppm_frac = 0.5
    matched = 0
    start = 0
    for x in range(n1):
        mx = a_m[x]
        if ppm_frac > 0.0:
            pm_tol = mx * ppm_frac
            lo_tol = tol if tol >= pm_tol else pm_tol
            hi_ppm = mx / (1.0 - ppm_frac)
            hi_da = mx + tol
            hi_mz = hi_da if hi_da >= hi_ppm else hi_ppm
        else:
            lo_tol = tol
            hi_mz = mx + tol
        while start < n2 and b_m[start] < mx - lo_tol:
            start += 1
        if start < n2 and b_m[start] <= hi_mz:
            matched += 1
            start += 1
    return sim, matched


@njit(cache=True)
def modcos_nl_noprec(
    m1: np.ndarray,
    i1: np.ndarray,
    p1: float,
    m2: np.ndarray,
    i2: np.ndarray,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> float:
    a_m, a_i = _noprec_sorted(m1, i1, p1)
    b_m, b_i = _noprec_sorted(m2, i2, p2)
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0.0
    w1 = np.empty(n1, np.float64)
    w2 = np.empty(n2, np.float64)
    s1 = 0.0
    for x in range(n1):
        p_val = a_m[x] * a_i[x]
        w1[x] = np.sqrt(p_val)
        s1 += p_val
    s2 = 0.0
    for y in range(n2):
        p_val = b_m[y] * b_i[y]
        w2[y] = np.sqrt(p_val)
        s2 += p_val
    denom = np.sqrt(s1 * s2)
    if denom <= 0.0:
        return 0.0
    cap = n1 * n2
    ps = np.empty(cap, np.float64)
    pi = np.empty(cap, np.int64)
    pj = np.empty(cap, np.int64)
    ppm_frac = tol_ppm * 1e-6 if tol_ppm > 0.0 else 0.0
    if ppm_frac >= 0.5:
        ppm_frac = 0.5
    k = 0
    start = 0
    for x in range(n1):
        mx = a_m[x]
        if ppm_frac > 0.0:
            pm_tol = mx * ppm_frac
            lo_tol = tol if tol >= pm_tol else pm_tol
            hi_ppm = mx / (1.0 - ppm_frac)
            hi_da = mx + tol
            hi_mz = hi_da if hi_da >= hi_ppm else hi_ppm
        else:
            lo_tol = tol
            hi_mz = mx + tol
        while start < n2 and b_m[start] < mx - lo_tol:
            start += 1
        y = start
        while y < n2 and b_m[y] <= hi_mz:
            ps[k] = w1[x] * w2[y]
            pi[k] = x
            pj[k] = y
            k += 1
            y += 1
    if np.isfinite(p1) and np.isfinite(p2):
        dm = float(p1) - float(p2)
        if abs(dm) > 1e-12:
            start_nl = 0
            for x in range(n1):
                mx = a_m[x]
                target = mx - dm
                if ppm_frac > 0.0:
                    lo_da = target - tol
                    lo_p1 = target - mx * ppm_frac
                    lo_mz = lo_da if lo_da <= lo_p1 else lo_p1
                    if target > 0.0:
                        lo_p2 = target / (1.0 + ppm_frac)
                        if lo_p2 < lo_mz:
                            lo_mz = lo_p2
                    hi_da = target + tol
                    hi_p1 = target + mx * ppm_frac
                    hi_mz = hi_da if hi_da >= hi_p1 else hi_p1
                    if target > 0.0:
                        hi_p2 = target / (1.0 - ppm_frac)
                        if hi_p2 > hi_mz:
                            hi_mz = hi_p2
                else:
                    lo_mz = target - tol
                    hi_mz = target + tol
                while start_nl < n2 and b_m[start_nl] < lo_mz:
                    start_nl += 1
                y = start_nl
                while y < n2 and b_m[y] <= hi_mz:
                    my = b_m[y]
                    eff = tol
                    if ppm_frac > 0.0:
                        mx_max = mx if mx >= my else my
                        pm = mx_max * ppm_frac
                        if pm > eff:
                            eff = pm
                    if abs(target - my) <= eff and abs(mx - my) > eff:
                        ps[k] = w1[x] * w2[y]
                        pi[k] = x
                        pj[k] = y
                        k += 1
                    y += 1
    if k == 0:
        return 0.0
    order = np.argsort(-ps[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    total = 0.0
    for o in order:
        ix = pi[o]
        iy = pj[o]
        if not u1[ix] and not u2[iy]:
            total += ps[o]
            u1[ix] = True
            u2[iy] = True
    score = total / denom
    if score > 1.0:
        return 1.0
    if score < 0.0:
        return 0.0
    return score


@njit(parallel=True, cache=True)
def score_pairs(qs, rs, mz, intensity, off, tol, tol_ppm=0.0):
    out = np.zeros(len(qs))
    for t in prange(len(qs)):
        q, r = qs[t], rs[t]
        out[t] = similarity(
            mz[off[q]:off[q + 1]],
            intensity[off[q]:off[q + 1]],
            mz[off[r]:off[r + 1]],
            intensity[off[r]:off[r + 1]],
            tol,
            tol_ppm,
        )
    return out


@njit(parallel=True, cache=True)
def score_modcos_nl_noprec_pairs(qs, rs, mz, intensity, off, pmz, tol, tol_ppm=0.0):
    out = np.zeros(len(qs), np.float64)
    for t in prange(len(qs)):
        q, r = qs[t], rs[t]
        out[t] = modcos_nl_noprec(
            mz[off[q]:off[q + 1]],
            intensity[off[q]:off[q + 1]],
            pmz[q],
            mz[off[r]:off[r + 1]],
            intensity[off[r]:off[r + 1]],
            pmz[r],
            tol,
            tol_ppm,
        )
    return out


@njit(parallel=True, cache=True)
def score_pairs_v2(qs, rs, mz, intensity, off, pmz, tol, tol_ppm=0.0):
    n = len(qs)
    s_all = np.zeros(n, np.float64)
    s_noprec = np.zeros(n, np.float64)
    n_frag = np.zeros(n, np.int32)
    s_modcos = np.zeros(n, np.float64)
    for t in prange(n):
        q, r = qs[t], rs[t]
        m1 = mz[off[q]:off[q + 1]]
        i1 = intensity[off[q]:off[q + 1]]
        m2 = mz[off[r]:off[r + 1]]
        i2 = intensity[off[r]:off[r + 1]]
        p1 = pmz[q]
        p2 = pmz[r]
        s_all[t] = similarity(m1, i1, m2, i2, tol, tol_ppm)
        sn, nf = noprec_stats(m1, i1, p1, m2, i2, p2, tol, tol_ppm)
        s_noprec[t] = sn
        n_frag[t] = nf
        s_modcos[t] = modcos_nl_noprec(m1, i1, p1, m2, i2, p2, tol, tol_ppm)
    return s_all, s_noprec, n_frag, s_modcos
