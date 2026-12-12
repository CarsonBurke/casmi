"""Per-candidate summaries of query-scan x reference pairs: the features of the pair-feature control and of the
presence / count / rule baselines.

For each candidate of a list (`casmi.libmatch.lists.Lists`), the pairs are the list's first `s_max` scans (in the
order given) x `k` references drawn per candidate (`draw_refs`: without replacement, cycling when the candidate has
fewer, so every candidate is read through the same number of draws and the reference count never enters).

Per pair, on the full stored spectra (`casmi.data.library.reference_store`):
  ef  entropy similarity at 10 ppm / .01 Da; an opposite-polarity reference is shifted by two proton masses
  ec  the same at .3 Da (nominal-mass references)
  ff  ef on fragments only (below precursor - 1.6 of each spectrum)
  es  ff with the reference's fragments shifted by the precursor difference (adduct / loss alignment)
  nm  query fragments matched at the fine tolerance
and the pair's acquisition: same polarity, same adduct, collision energies (same unit), domains, precision flag.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from casmi.spectral import entropy_similarity

PROTON = 1.007276
FEATURES = (
    "ef_max", "ec_max", "ff_max", "es_max", "ef_scan_mean", "ec_scan_mean", "nm_max", "frac_scans_ef50",
    "best_ref_n", "best_q_n", "best_same_adduct", "best_same_mode", "best_dce", "best_ref_ce_unit", "best_ref_domain",
    "best_ref_accurate", "best_dprec", "frac_same_mode", "frac_same_adduct", "min_dce", "ef_max_matched_acq",
    "ef_max_ce5", "rule",
)


def draw_refs(r_off: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """[n_candidates, k] positions into r_rows: a random order of each candidate's references, cycled to k."""
    n = np.diff(r_off)
    u = rng.random(r_off[-1])
    cand = np.repeat(np.arange(len(n)), n)
    order = np.lexsort((u, cand))  # positions grouped by candidate, random within
    j = np.arange(k)[None, :] % np.maximum(n, 1)[:, None]
    return order[r_off[:-1, None] + j].astype(np.int64)


@njit(cache=True)
def _matched(ma, mb, tol_da, tol_ppm):
    c = 0
    j = 0
    for x in ma:
        tol = max(tol_da, tol_ppm * x * 1e-6)
        while j < len(mb) and mb[j] < x - tol:
            j += 1
        if j < len(mb) and abs(mb[j] - x) <= tol:
            c += 1
    return c


@njit(parallel=True, cache=True)
def candidate_features(q_off, q_rows, c_off, r_rows, draws, s_max, mz, it, off, mode, adduct, domain, prec, ce_unit,
                       ce_mid, accurate, npk):
    """[n_candidates, len(FEATURES)] float32 (NaN where undefined)."""
    n_lists = len(q_off) - 1
    n_c = c_off[-1]
    k = draws.shape[1]
    out = np.full((n_c, 23), np.nan, np.float32)
    list_of = np.empty(n_c, np.int64)
    for li in range(n_lists):
        for c in range(c_off[li], c_off[li + 1]):
            list_of[c] = li
    for c in prange(n_c):
        li = list_of[c]
        q0 = q_off[li]
        ns = min(s_max, q_off[li + 1] - q0)
        if ns == 0:
            continue
        ef_max = 0.0
        ec_max = 0.0
        ff_max = 0.0
        es_max = 0.0
        nm_max = 0.0
        ef_sm = 0.0
        ec_sm = 0.0
        n50 = 0
        best = -1.0
        bq = -1
        br = -1
        same_mode = 0
        same_add = 0
        npair = 0
        min_dce = np.inf
        ef_acq = 0.0
        ef_ce5 = 0.0
        rule = 0.0
        bdce = np.nan
        for si in range(ns):
            a = q_rows[q0 + si]
            ma = mz[off[a]:off[a + 1]]
            ia = it[off[a]:off[a + 1]]
            fa = ma < prec[a] - 1.6
            s_ef = 0.0
            s_ec = 0.0
            for t in range(k):
                b = r_rows[draws[c, t]]
                mb = mz[off[b]:off[b + 1]].copy()
                ib = it[off[b]:off[b + 1]]
                sm = mode[a] == mode[b]
                shift = 0.0 if sm else (2 * PROTON if mode[a] == 0 else -2 * PROTON)
                mb += shift
                ef = entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9)
                ec = entropy_similarity(ma, ia, mb, ib, 0.3, 0.0, 1e9)
                pb = prec[b] + shift
                fb = mb < pb - 1.6
                ff = entropy_similarity(ma[fa], ia[fa], mb[fb], ib[fb], 0.01, 10.0, 1e9)
                es = entropy_similarity(ma[fa], ia[fa], mb[fb] + (prec[a] - pb), ib[fb], 0.01, 10.0, 1e9)
                nm = _matched(ma[fa], mb[fb], 0.01, 10.0)
                ef_max = max(ef_max, ef)
                ec_max = max(ec_max, ec)
                ff_max = max(ff_max, ff)
                es_max = max(es_max, es)
                nm_max = max(nm_max, nm)
                s_ef = max(s_ef, ef)
                s_ec = max(s_ec, ec)
                npair += 1
                same_mode += sm
                sa = adduct[a] == adduct[b]
                same_add += sa
                dce = np.nan
                if ce_unit[a] == ce_unit[b] and ce_unit[a] != 0 and not np.isnan(ce_mid[a]) and not np.isnan(ce_mid[b]):
                    dce = abs(ce_mid[a] - ce_mid[b])
                    min_dce = min(min_dce, dce)
                    if dce <= 5:
                        ef_ce5 = max(ef_ce5, ef)
                if sm and sa:
                    ef_acq = max(ef_acq, ef)
                r = (ef if accurate[b] else ec) * (1.0 if sm else 0.5)
                rule = max(rule, r)
                if ef > best:
                    best = ef
                    bq = a
                    br = b
                    bdce = dce
            ef_sm += s_ef
            ec_sm += s_ec
            n50 += s_ef >= 0.5
        out[c, 0] = ef_max
        out[c, 1] = ec_max
        out[c, 2] = ff_max
        out[c, 3] = es_max
        out[c, 4] = ef_sm / ns
        out[c, 5] = ec_sm / ns
        out[c, 6] = nm_max
        out[c, 7] = n50 / ns
        out[c, 8] = npk[br]
        out[c, 9] = npk[bq]
        out[c, 10] = adduct[bq] == adduct[br]
        out[c, 11] = mode[bq] == mode[br]
        out[c, 12] = bdce
        out[c, 13] = ce_unit[br]
        out[c, 14] = domain[br]
        out[c, 15] = accurate[br]
        out[c, 16] = abs(prec[bq] - prec[br])
        out[c, 17] = same_mode / npair
        out[c, 18] = same_add / npair
        out[c, 19] = min_dce if np.isfinite(min_dce) else np.nan
        out[c, 20] = ef_acq
        out[c, 21] = ef_ce5
        out[c, 22] = rule
    return out
