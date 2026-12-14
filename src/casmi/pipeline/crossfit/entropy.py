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
    n = len(p)
    out = np.zeros(n, np.float64)
    if n == 0:
        return out
    p_sum = 0.0
    for idx in range(n):
        v = float(p[idx])
        if np.isfinite(v) and v > 0.0:
            out[idx] = v
            p_sum += v
    if not np.isfinite(p_sum) or p_sum <= 0.0:
        return np.zeros(n, np.float64)
    for idx in range(n):
        out[idx] /= p_sum
    h = 0.0
    for idx in range(n):
        v = out[idx]
        if v > 0.0:
            h -= v * np.log(v)
    if h < 3.0:
        pw = 0.25 + 0.25 * h
        p_sum2 = 0.0
        for idx in range(n):
            v = out[idx]
            if v > 0.0:
                nv = v**pw
                out[idx] = nv
                p_sum2 += nv
        if not np.isfinite(p_sum2) or p_sum2 <= 0.0:
            return np.zeros(n, np.float64)
        for idx in range(n):
            out[idx] /= p_sum2
    return out


@njit(cache=True)
def _similarity_weighted(m1, a, m2, b, tol, tol_ppm=0.0):
    n1, n2 = len(m1), len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0
    ppm_frac = tol_ppm * 1e-6 if tol_ppm > 0.0 else 0.0
    if ppm_frac >= 0.5:
        ppm_frac = 0.5
    cap = 64
    base_cap = 8 * (n1 + n2)
    if base_cap > cap:
        cap = base_cap
    max_cap = n1 * n2
    if cap > max_cap:
        cap = max_cap
    ps = np.empty(cap, np.float64)
    pi = np.empty(cap, np.int64)
    pj = np.empty(cap, np.int64)
    k = 0
    start = 0
    for x in range(n1):
        mx = float(m1[x])
        ax = a[x]
        if ax <= 0.0:
            continue
        if ppm_frac > 0.0:
            pm_tol = mx * ppm_frac
            lo_tol = tol if tol >= pm_tol else pm_tol
            hi_ppm = mx / (1.0 - ppm_frac)
            hi_da = mx + tol
            hi_mz = hi_da if hi_da >= hi_ppm else hi_ppm
        else:
            lo_tol = tol
            hi_mz = mx + tol
        while start < n2 and (not np.isfinite(m2[start]) or float(m2[start]) < mx - lo_tol):
            start += 1
        y = start
        while y < n2 and float(m2[y]) <= hi_mz:
            by = b[y]
            if by > 0.0:
                my = float(m2[y])
                eff = tol
                if ppm_frac > 0.0:
                    mx_max = mx if mx >= my else my
                    pm = mx_max * ppm_frac
                    if pm > eff:
                        eff = pm
                if abs(mx - my) <= eff:
                    if k == cap:
                        new_cap = cap * 2
                        if new_cap > max_cap:
                            new_cap = max_cap
                        nps = np.empty(new_cap, np.float64)
                        npi = np.empty(new_cap, np.int64)
                        npj = np.empty(new_cap, np.int64)
                        nps[:k] = ps[:k]
                        npi[:k] = pi[:k]
                        npj[:k] = pj[:k]
                        ps, pi, pj, cap = nps, npi, npj, new_cap
                    s = ax + by
                    ps[k] = (s * np.log(s) - ax * np.log(ax) - by * np.log(by)) / LN4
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
def similarity(m1, i1, m2, i2, tol, tol_ppm=0.0):
    n1, n2 = len(m1), len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0
    a, b = weight(i1.astype(np.float64)), weight(i2.astype(np.float64))
    return _similarity_weighted(m1, a, m2, b, tol, tol_ppm)


@njit(cache=True)
def _noprec_sorted(m: np.ndarray, intensity: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    cut = p - 0.5 if np.isfinite(p) else 1e9
    n = len(m)
    count = 0
    for idx in range(n):
        mv = float(m[idx])
        iv = float(intensity[idx])
        if np.isfinite(mv) and np.isfinite(iv) and mv < cut and mv > 0.0 and iv > 0.0:
            count += 1
    out_m = np.empty(count, np.float64)
    out_i = np.empty(count, np.float64)
    k = 0
    is_sorted = True
    prev = -1.0
    for idx in range(n):
        mv = float(m[idx])
        iv = float(intensity[idx])
        if np.isfinite(mv) and np.isfinite(iv) and mv < cut and mv > 0.0 and iv > 0.0:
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
def _count_direct_matches(a_m: np.ndarray, b_m: np.ndarray, tol: float, tol_ppm: float = 0.0) -> int:
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0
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
        y = start
        while y < n2 and b_m[y] <= hi_mz:
            my = b_m[y]
            eff = tol
            if ppm_frac > 0.0:
                mx_max = mx if mx >= my else my
                pm = mx_max * ppm_frac
                if pm > eff:
                    eff = pm
            if abs(mx - my) <= eff:
                matched += 1
                start = y + 1
                break
            y += 1
    return matched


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
    matched = _count_direct_matches(a_m, b_m, tol, tol_ppm)
    return sim, matched


@njit(cache=True)
def _modcos_nl_precomputed(
    a_m: np.ndarray,
    w1: np.ndarray,
    s1: float,
    p1: float,
    b_m: np.ndarray,
    w2: np.ndarray,
    s2: float,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> tuple[float, int]:
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    denom = np.sqrt(s1 * s2)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0, 0
    max_cap = 2 * n1 * n2
    cap = 64
    base_cap = 8 * (n1 + n2)
    if base_cap > cap:
        cap = base_cap
    if cap > max_cap:
        cap = max_cap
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
            my = b_m[y]
            eff = tol
            if ppm_frac > 0.0:
                mx_max = mx if mx >= my else my
                pm = mx_max * ppm_frac
                if pm > eff:
                    eff = pm
            if abs(mx - my) <= eff:
                if k == cap:
                    new_cap = cap * 2
                    if new_cap > max_cap:
                        new_cap = max_cap
                    nps = np.empty(new_cap, np.float64)
                    npi = np.empty(new_cap, np.int64)
                    npj = np.empty(new_cap, np.int64)
                    nps[:k] = ps[:k]
                    npi[:k] = pi[:k]
                    npj[:k] = pj[:k]
                    ps, pi, pj, cap = nps, npi, npj, new_cap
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
                        if k == cap:
                            new_cap = cap * 2
                            if new_cap > max_cap:
                                new_cap = max_cap
                            nps = np.empty(new_cap, np.float64)
                            npi = np.empty(new_cap, np.int64)
                            npj = np.empty(new_cap, np.int64)
                            nps[:k] = ps[:k]
                            npi[:k] = pi[:k]
                            npj[:k] = pj[:k]
                            ps, pi, pj, cap = nps, npi, npj, new_cap
                        ps[k] = w1[x] * w2[y]
                        pi[k] = x
                        pj[k] = y
                        k += 1
                    y += 1
    if k == 0:
        return 0.0, 0
    order = np.argsort(-ps[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    total = 0.0
    matched = 0
    for o in order:
        ix = pi[o]
        iy = pj[o]
        if not u1[ix] and not u2[iy]:
            total += ps[o]
            u1[ix] = True
            u2[iy] = True
            matched += 1
    score = total / denom
    if score > 1.0:
        score = 1.0
    elif score < 0.0:
        score = 0.0
    return score, matched


@njit(cache=True)
def modcos_nl_noprec_stats(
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
    return _modcos_nl_precomputed(a_m, w1, s1, p1, b_m, w2, s2, p2, tol, tol_ppm)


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
    score, _ = modcos_nl_noprec_stats(m1, i1, p1, m2, i2, p2, tol, tol_ppm)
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


@njit(cache=True)
def _precompute_slots_v2(mz, intensity, off, pmz):
    n_slots = len(off) - 1
    tot_full = len(mz)
    full_w = np.zeros(tot_full, np.float64)
    np_counts = np.zeros(n_slots, np.int64)
    for s in range(n_slots):
        lo, hi = off[s], off[s + 1]
        if hi > lo:
            full_w[lo:hi] = weight(intensity[lo:hi].astype(np.float64))
            cut = pmz[s] - 0.5 if np.isfinite(pmz[s]) else 1e9
            cnt = 0
            for idx in range(lo, hi):
                mv = float(mz[idx])
                iv = float(intensity[idx])
                if np.isfinite(mv) and np.isfinite(iv) and mv < cut and mv > 0.0 and iv > 0.0:
                    cnt += 1
            np_counts[s] = cnt
    np_off = np.zeros(n_slots + 1, np.int64)
    tot_np = 0
    for s in range(n_slots):
        tot_np += np_counts[s]
        np_off[s + 1] = tot_np
    np_mz = np.empty(tot_np, np.float64)
    np_ent_w = np.empty(tot_np, np.float64)
    np_mc_w = np.empty(tot_np, np.float64)
    np_mc_s = np.zeros(n_slots, np.float64)
    for s in range(n_slots):
        lo, hi = off[s], off[s + 1]
        nlo, nhi = np_off[s], np_off[s + 1]
        if nhi > nlo:
            am, ai = _noprec_sorted(mz[lo:hi], intensity[lo:hi], pmz[s])
            np_mz[nlo:nhi] = am
            np_ent_w[nlo:nhi] = weight(ai)
            s_val = 0.0
            for j in range(len(am)):
                pv = am[j] * ai[j]
                np_mc_w[nlo + j] = np.sqrt(pv)
                s_val += pv
            np_mc_s[s] = s_val
    return full_w, np_off, np_mz, np_ent_w, np_mc_w, np_mc_s


@njit(parallel=True, cache=True)
def score_pairs_v2(qs, rs, mz, intensity, off, pmz, tol, tol_ppm=0.0):
    full_w, np_off, np_mz, np_ent_w, np_mc_w, np_mc_s = _precompute_slots_v2(mz, intensity, off, pmz)
    n = len(qs)
    s_all = np.zeros(n, np.float64)
    s_noprec = np.zeros(n, np.float64)
    n_frag_direct = np.zeros(n, np.int32)
    s_modcos = np.zeros(n, np.float64)
    n_frag_nl = np.zeros(n, np.int32)
    for t in prange(n):
        q, r = qs[t], rs[t]
        qlo, qhi = off[q], off[q + 1]
        rlo, rhi = off[r], off[r + 1]
        if qhi > qlo and rhi > rlo:
            s_all[t] = _similarity_weighted(
                mz[qlo:qhi],
                full_w[qlo:qhi],
                mz[rlo:rhi],
                full_w[rlo:rhi],
                tol,
                tol_ppm,
            )
        qnlo, qnhi = np_off[q], np_off[q + 1]
        rnlo, rnhi = np_off[r], np_off[r + 1]
        if qnhi > qnlo and rnhi > rnlo:
            am = np_mz[qnlo:qnhi]
            bm = np_mz[rnlo:rnhi]
            s_noprec[t] = _similarity_weighted(
                am,
                np_ent_w[qnlo:qnhi],
                bm,
                np_ent_w[rnlo:rnhi],
                tol,
                tol_ppm,
            )
            n_frag_direct[t] = _count_direct_matches(am, bm, tol, tol_ppm)
            mc, nf_nl = _modcos_nl_precomputed(
                am,
                np_mc_w[qnlo:qnhi],
                np_mc_s[q],
                pmz[q],
                bm,
                np_mc_w[rnlo:rnhi],
                np_mc_s[r],
                pmz[r],
                tol,
                tol_ppm,
            )
            s_modcos[t] = mc
            n_frag_nl[t] = nf_nl
    return s_all, s_noprec, n_frag_direct, s_modcos, n_frag_nl


@njit(cache=True)
def _precompute_slots_v3(mz, intensity, off, pmz):
    full_w, np_off, np_mz, np_ent_w, np_mc_w, np_mc_s = _precompute_slots_v2(mz, intensity, off, pmz)
    n_slots = len(off) - 1
    tot_np = len(np_mz)
    np_log_w = np.empty(tot_np, np.float64)
    np_log_s = np.zeros(n_slots, np.float64)
    np_sqrt_i = np.empty(tot_np, np.float64)
    np_sqrt_s = np.zeros(n_slots, np.float64)
    np_rel_i = np.empty(tot_np, np.float64)
    for s in range(n_slots):
        lo, hi = off[s], off[s + 1]
        nlo, nhi = np_off[s], np_off[s + 1]
        if nhi > nlo:
            _, ai = _noprec_sorted(mz[lo:hi], intensity[lo:hi], pmz[s])
            max_i = 0.0
            for j in range(len(ai)):
                if ai[j] > max_i:
                    max_i = ai[j]
            inv_max = 1.0 / max_i if max_i > 0.0 else 0.0
            ls = 0.0
            ss = 0.0
            for j in range(len(ai)):
                ri = ai[j] * inv_max
                np_rel_i[nlo + j] = ri
                lw = np.log1p(ri * 100.0)
                np_log_w[nlo + j] = lw
                ls += lw * lw
                sq = np.sqrt(ri) if ri > 0.0 else 0.0
                np_sqrt_i[nlo + j] = sq
                ss += sq
            np_log_s[s] = ls
            np_sqrt_s[s] = ss
    return full_w, np_off, np_mz, np_ent_w, np_mc_w, np_mc_s, np_log_w, np_log_s, np_sqrt_i, np_sqrt_s, np_rel_i


@njit(cache=True)
def _modcos_nl_v3_precomputed(
    a_m: np.ndarray,
    w1: np.ndarray,
    s1: float,
    lw1: np.ndarray,
    ls1: float,
    sq1: np.ndarray,
    ss1: float,
    ri1: np.ndarray,
    p1: float,
    b_m: np.ndarray,
    w2: np.ndarray,
    s2: float,
    lw2: np.ndarray,
    ls2: float,
    sq2: np.ndarray,
    ss2: float,
    ri2: np.ndarray,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> tuple[float, int, float, float, float]:
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0.0, 0, 0.0, 0.0, 1.0
    denom = np.sqrt(s1 * s2)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0, 0, 0.0, 0.0, 1.0
    denom_log = np.sqrt(ls1 * ls2)
    max_cap = 2 * n1 * n2
    cap = 64
    base_cap = 8 * (n1 + n2)
    if base_cap > cap:
        cap = base_cap
    if cap > max_cap:
        cap = max_cap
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
            my = b_m[y]
            eff = tol
            if ppm_frac > 0.0:
                mx_max = mx if mx >= my else my
                pm = mx_max * ppm_frac
                if pm > eff:
                    eff = pm
            if abs(mx - my) <= eff:
                if k == cap:
                    new_cap = cap * 2
                    if new_cap > max_cap:
                        new_cap = max_cap
                    nps = np.empty(new_cap, np.float64)
                    npi = np.empty(new_cap, np.int64)
                    npj = np.empty(new_cap, np.int64)
                    nps[:k] = ps[:k]
                    npi[:k] = pi[:k]
                    npj[:k] = pj[:k]
                    ps, pi, pj, cap = nps, npi, npj, new_cap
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
                        if k == cap:
                            new_cap = cap * 2
                            if new_cap > max_cap:
                                new_cap = max_cap
                            nps = np.empty(new_cap, np.float64)
                            npi = np.empty(new_cap, np.int64)
                            npj = np.empty(new_cap, np.int64)
                            nps[:k] = ps[:k]
                            npi[:k] = pi[:k]
                            npj[:k] = pj[:k]
                            ps, pi, pj, cap = nps, npi, npj, new_cap
                        ps[k] = w1[x] * w2[y]
                        pi[k] = x
                        pj[k] = y
                        k += 1
                    y += 1
    if k == 0:
        return 0.0, 0, 0.0, 0.0, 1.0
    order = np.argsort(-ps[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    total = 0.0
    total_log = 0.0
    expl1 = 0.0
    expl2 = 0.0
    matched = 0
    for o in order:
        ix = pi[o]
        iy = pj[o]
        if not u1[ix] and not u2[iy]:
            total += ps[o]
            total_log += lw1[ix] * lw2[iy]
            expl1 += sq1[ix]
            expl2 += sq2[iy]
            u1[ix] = True
            u2[iy] = True
            matched += 1
    score = total / denom
    if score > 1.0:
        score = 1.0
    elif score < 0.0:
        score = 0.0
    logcos = total_log / denom_log if (np.isfinite(denom_log) and denom_log > 0.0) else 0.0
    if logcos > 1.0:
        logcos = 1.0
    elif logcos < 0.0:
        logcos = 0.0
    e1 = expl1 / ss1 if ss1 > 0.0 else 0.0
    e2 = expl2 / ss2 if ss2 > 0.0 else 0.0
    min_expl = e1 if e1 <= e2 else e2
    max_unm = 0.0
    for x in range(n1):
        if not u1[x] and ri1[x] > max_unm:
            max_unm = ri1[x]
    for y in range(n2):
        if not u2[y] and ri2[y] > max_unm:
            max_unm = ri2[y]
    return score, matched, logcos, min_expl, max_unm


@njit(parallel=True, cache=True)
def score_pairs_v3(qs, rs, mz, intensity, off, pmz, tol, tol_ppm=0.0):
    (
        full_w,
        np_off,
        np_mz,
        np_ent_w,
        np_mc_w,
        np_mc_s,
        np_log_w,
        np_log_s,
        np_sqrt_i,
        np_sqrt_s,
        np_rel_i,
    ) = _precompute_slots_v3(mz, intensity, off, pmz)
    n = len(qs)
    s_all = np.zeros(n, np.float64)
    s_noprec = np.zeros(n, np.float64)
    n_frag_direct = np.zeros(n, np.int32)
    s_modcos = np.zeros(n, np.float64)
    n_frag_nl = np.zeros(n, np.int32)
    s_logcos = np.zeros(n, np.float64)
    min_expl = np.zeros(n, np.float64)
    max_unm = np.ones(n, np.float64)
    for t in prange(n):
        q, r = qs[t], rs[t]
        qlo, qhi = off[q], off[q + 1]
        rlo, rhi = off[r], off[r + 1]
        if qhi > qlo and rhi > rlo:
            s_all[t] = _similarity_weighted(
                mz[qlo:qhi],
                full_w[qlo:qhi],
                mz[rlo:rhi],
                full_w[rlo:rhi],
                tol,
                tol_ppm,
            )
        qnlo, qnhi = np_off[q], np_off[q + 1]
        rnlo, rnhi = np_off[r], np_off[r + 1]
        if qnhi > qnlo and rnhi > rnlo:
            am = np_mz[qnlo:qnhi]
            bm = np_mz[rnlo:rnhi]
            s_noprec[t] = _similarity_weighted(
                am,
                np_ent_w[qnlo:qnhi],
                bm,
                np_ent_w[rnlo:rnhi],
                tol,
                tol_ppm,
            )
            n_frag_direct[t] = _count_direct_matches(am, bm, tol, tol_ppm)
            mc, nf_nl, lc, me, mu = _modcos_nl_v3_precomputed(
                am,
                np_mc_w[qnlo:qnhi],
                np_mc_s[q],
                np_log_w[qnlo:qnhi],
                np_log_s[q],
                np_sqrt_i[qnlo:qnhi],
                np_sqrt_s[q],
                np_rel_i[qnlo:qnhi],
                pmz[q],
                bm,
                np_mc_w[rnlo:rnhi],
                np_mc_s[r],
                np_log_w[rnlo:rnhi],
                np_log_s[r],
                np_sqrt_i[rnlo:rnhi],
                np_sqrt_s[r],
                np_rel_i[rnlo:rnhi],
                pmz[r],
                tol,
                tol_ppm,
            )
            s_modcos[t] = mc
            n_frag_nl[t] = nf_nl
            s_logcos[t] = lc
            min_expl[t] = me
            max_unm[t] = mu
    return s_all, s_noprec, n_frag_direct, s_modcos, n_frag_nl, s_logcos, min_expl, max_unm


@njit(cache=True)
def _modcos_nl_v4_precomputed(
    a_m: np.ndarray,
    w1: np.ndarray,
    s1: float,
    lw1: np.ndarray,
    ls1: float,
    sq1: np.ndarray,
    ss1: float,
    ri1: np.ndarray,
    p1: float,
    b_m: np.ndarray,
    w2: np.ndarray,
    s2: float,
    lw2: np.ndarray,
    ls2: float,
    sq2: np.ndarray,
    ss2: float,
    ri2: np.ndarray,
    p2: float,
    tol: float,
    tol_ppm: float = 0.0,
) -> tuple[float, int, float, float, float, float, int]:
    n1, n2 = len(a_m), len(b_m)
    if n1 == 0 or n2 == 0:
        return 0.0, 0, 0.0, 0.0, 1.0, 0.0, 0
    denom = np.sqrt(s1 * s2)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0, 0, 0.0, 0.0, 1.0, 0.0, 0
    denom_log = np.sqrt(ls1 * ls2)
    max_cap = 2 * n1 * n2
    cap = 64
    base_cap = 8 * (n1 + n2)
    if base_cap > cap:
        cap = base_cap
    if cap > max_cap:
        cap = max_cap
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
            my = b_m[y]
            eff = tol
            if ppm_frac > 0.0:
                mx_max = mx if mx >= my else my
                pm = mx_max * ppm_frac
                if pm > eff:
                    eff = pm
            if abs(mx - my) <= eff:
                if k == cap:
                    new_cap = cap * 2
                    if new_cap > max_cap:
                        new_cap = max_cap
                    nps = np.empty(new_cap, np.float64)
                    npi = np.empty(new_cap, np.int64)
                    npj = np.empty(new_cap, np.int64)
                    nps[:k] = ps[:k]
                    npi[:k] = pi[:k]
                    npj[:k] = pj[:k]
                    ps, pi, pj, cap = nps, npi, npj, new_cap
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
                        if k == cap:
                            new_cap = cap * 2
                            if new_cap > max_cap:
                                new_cap = max_cap
                            nps = np.empty(new_cap, np.float64)
                            npi = np.empty(new_cap, np.int64)
                            npj = np.empty(new_cap, np.int64)
                            nps[:k] = ps[:k]
                            npi[:k] = pi[:k]
                            npj[:k] = pj[:k]
                            ps, pi, pj, cap = nps, npi, npj, new_cap
                        ps[k] = w1[x] * w2[y]
                        pi[k] = x
                        pj[k] = y
                        k += 1
                    y += 1
    if k == 0:
        n_u5_0 = 0
        for x in range(n1):
            if ri1[x] >= 0.05:
                n_u5_0 += 1
        for y in range(n2):
            if ri2[y] >= 0.05:
                n_u5_0 += 1
        return 0.0, 0, 0.0, 0.0, 1.0, 0.0, n_u5_0
    order = np.argsort(-ps[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    total = 0.0
    total_log = 0.0
    expl1 = 0.0
    expl2 = 0.0
    lr_num = 0.0
    lr_den = 0.0
    matched = 0
    for o in order:
        ix = pi[o]
        iy = pj[o]
        if not u1[ix] and not u2[iy]:
            total += ps[o]
            total_log += lw1[ix] * lw2[iy]
            expl1 += sq1[ix]
            expl2 += sq2[iy]
            r1 = ri1[ix]
            r2 = ri2[iy]
            rmax = r1 if r1 >= r2 else r2
            if rmax >= 0.05:
                lr_num += rmax * abs(np.log((r1 + 0.02) / (r2 + 0.02)))
                lr_den += rmax
            u1[ix] = True
            u2[iy] = True
            matched += 1
    score = total / denom
    if score > 1.0:
        score = 1.0
    elif score < 0.0:
        score = 0.0
    logcos = total_log / denom_log if (np.isfinite(denom_log) and denom_log > 0.0) else 0.0
    if logcos > 1.0:
        logcos = 1.0
    elif logcos < 0.0:
        logcos = 0.0
    e1 = expl1 / ss1 if ss1 > 0.0 else 0.0
    e2 = expl2 / ss2 if ss2 > 0.0 else 0.0
    min_expl = e1 if e1 <= e2 else e2
    max_unm = 0.0
    n_unm5 = 0
    for x in range(n1):
        if not u1[x]:
            if ri1[x] > max_unm:
                max_unm = ri1[x]
            if ri1[x] >= 0.05:
                n_unm5 += 1
    for y in range(n2):
        if not u2[y]:
            if ri2[y] > max_unm:
                max_unm = ri2[y]
            if ri2[y] >= 0.05:
                n_unm5 += 1
    w_lr = lr_num / lr_den if lr_den > 0.0 else 0.0
    return score, matched, logcos, min_expl, max_unm, w_lr, n_unm5


@njit(parallel=True, cache=True)
def score_pairs_v4(qs, rs, mz, intensity, off, pmz, tol, tol_ppm=0.0):
    (
        full_w,
        np_off,
        np_mz,
        np_ent_w,
        np_mc_w,
        np_mc_s,
        np_log_w,
        np_log_s,
        np_sqrt_i,
        np_sqrt_s,
        np_rel_i,
    ) = _precompute_slots_v3(mz, intensity, off, pmz)
    n = len(qs)
    s_all = np.zeros(n, np.float64)
    s_noprec = np.zeros(n, np.float64)
    n_frag_direct = np.zeros(n, np.int32)
    s_modcos = np.zeros(n, np.float64)
    n_frag_nl = np.zeros(n, np.int32)
    s_logcos = np.zeros(n, np.float64)
    min_expl = np.zeros(n, np.float64)
    max_unm = np.ones(n, np.float64)
    w_log_ratio = np.zeros(n, np.float64)
    n_unm5 = np.zeros(n, np.int32)
    for t in prange(n):
        q, r = qs[t], rs[t]
        qlo, qhi = off[q], off[q + 1]
        rlo, rhi = off[r], off[r + 1]
        if qhi > qlo and rhi > rlo:
            s_all[t] = _similarity_weighted(
                mz[qlo:qhi],
                full_w[qlo:qhi],
                mz[rlo:rhi],
                full_w[rlo:rhi],
                tol,
                tol_ppm,
            )
        qnlo, qnhi = np_off[q], np_off[q + 1]
        rnlo, rnhi = np_off[r], np_off[r + 1]
        if qnhi > qnlo and rnhi > rnlo:
            am = np_mz[qnlo:qnhi]
            bm = np_mz[rnlo:rnhi]
            s_noprec[t] = _similarity_weighted(
                am,
                np_ent_w[qnlo:qnhi],
                bm,
                np_ent_w[rnlo:rnhi],
                tol,
                tol_ppm,
            )
            n_frag_direct[t] = _count_direct_matches(am, bm, tol, tol_ppm)
            mc, nf_nl, lc, me, mu, wlr, nu5 = _modcos_nl_v4_precomputed(
                am,
                np_mc_w[qnlo:qnhi],
                np_mc_s[q],
                np_log_w[qnlo:qnhi],
                np_log_s[q],
                np_sqrt_i[qnlo:qnhi],
                np_sqrt_s[q],
                np_rel_i[qnlo:qnhi],
                pmz[q],
                bm,
                np_mc_w[rnlo:rnhi],
                np_mc_s[r],
                np_log_w[rnlo:rnhi],
                np_log_s[r],
                np_sqrt_i[rnlo:rnhi],
                np_sqrt_s[r],
                np_rel_i[rnlo:rnhi],
                pmz[r],
                tol,
                tol_ppm,
            )
            s_modcos[t] = mc
            n_frag_nl[t] = nf_nl
            s_logcos[t] = lc
            min_expl[t] = me
            max_unm[t] = mu
            w_log_ratio[t] = wlr
            n_unm5[t] = nu5
    return s_all, s_noprec, n_frag_direct, s_modcos, n_frag_nl, s_logcos, min_expl, max_unm, w_log_ratio, n_unm5
