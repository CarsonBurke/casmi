"""Numeric V4/V5 writer retrieval shared by offline bank builders and live inference.

All donor arrays and measured scans come from the caller. This module opens no
files and has no dependency on training scripts, query rosters or stores.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from casmi.aligned.analog_store import N_CARRIERS, TOL_DA_MIN, TOL_PPM

BIN_DA = 0.01
N_BINS = 200000
MZ_POW = 0.5
ADDUCT_SHIFTS = np.array([1.007276, 22.989218, 38.963158, -1.007276], dtype=np.float64)


@njit(cache=True, nogil=True)
def merge_carrier_peaks(mzs: np.ndarray, ws: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge within the carrier tolerance of the first peak. Retain the strongest representative."""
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
def query_batch(
    q_s1_off,
    q_s1_mz,
    q_s1_w,
    q_s2_off,
    q_s2_mz,
    q_s2_qw,
    q_s2_ent,
    q_cc_pmz,
    q_neutral,
    q_excl_key,
    f_off,
    f_mol,
    f_mz,
    f_val,
    f_norm,
    l_off,
    l_mol,
    l_mz,
    l_val,
    l_norm,
    lib_off,
    lib_mz,
    lib_qw,
    lib_ent,
    m_mass,
    m_key,
    m_e180,
    drop_e180,
    k_s1,
    k_out,
    n_threads,
):
    """Nominate by fragment and loss cosine, then rerank with carrier-specific matched peaks.

    The guarded trainer supplies owner exclusions. For an unknown query use
    zero exclusion keys and drop_e180=False. Output is padded with index -1.
    """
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
                    wv = np.sqrt(w) * (mz**MZ_POW)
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
                        wvl = np.sqrt(w) * (nl**MZ_POW)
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
                        q_s2_mz[qa:qb],
                        q_s2_qw[qa:qb],
                        q_s2_ent[qa:qb],
                        float(q_cc_pmz[qi, cc]),
                        lib_mz[la:lb],
                        lib_qw[la:lb],
                        lib_ent[la:lb],
                        float(m_mass[m]) + ADDUCT_SHIFTS[cc],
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


def pack_queries(scans_per_q, max_s1: int = 32):
    """Pack groups of (carrier, m/z, weight, precursor) scans in the two retrieval formats."""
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
                mm, mw = merge_carrier_peaks(
                    np.concatenate([x[0] for x in by_cc[cc]]),
                    np.concatenate([x[1] for x in by_cc[cc]]),
                    96,
                )
                ok2 = (mm >= 30.0) & (mm < pmz - 1.6) & (mw > 0.0)
                if ok2.any():
                    m2 = mm[ok2].astype(np.float32)
                    w2 = mw[ok2].astype(np.float32)
                    sw = np.sqrt(w2)
                    qw = sw * (m2**MZ_POW)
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
                        sc = np.sqrt(w1) * (m1**MZ_POW)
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
        s1_off,
        np.concatenate(s1_mzs) if s1_mzs else empty,
        np.concatenate(s1_ws) if s1_ws else empty,
        s2_off,
        np.concatenate(s2_mzs) if s2_mzs else empty,
        np.concatenate(s2_qws) if s2_qws else empty,
        np.concatenate(s2_ents) if s2_ents else empty,
        q_cc_pmz,
        q_neutral,
    )
