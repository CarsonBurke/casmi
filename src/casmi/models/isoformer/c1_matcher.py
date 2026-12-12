"""V4-Clean Cross-Instrument Neural Spectral-Pair Matcher (`C1NeuralMatcher`).

Replaces fixed cosine/peak-count heuristics in `candidate_library.py` with a compact,
zero-catalog-prior neural matcher (~0.48M params) that scores candidate-anchored
`(query_bag, ref_library_bag)` pairs across:
  1. Direct fragment alignment: `mz_q ≈ mz_r`
  2. Neutral-loss alignment: `(pmz_q - mz_q) ≈ (pmz_r - mz_r)`
  3. Exact adduct carrier-shift alignment: `(mz_q - delta_carrier) ≈ mz_r`

Architecture:
  - Stage A (Scan-Pair Peak Transformer): 2-layer pre-norm Set Transformer + PMA over
    up to `T_max=32` aligned peak-pair tokens (carrying intensities, m/z specificity,
    neutral loss, signed & unsigned ppm/Da errors for calibration-drift coherence,
    match-type indicators, and intensity ranks) plus a 24-dim scan-pair global context
    token (`[CLS]`). Strictly permutation-invariant.
  - Stage B (Bag-Level Attention Pooler): Learned PMA pooling over `(Q_scan, R_scan)`
    pair embeddings (no library-count prior, strictly permutation-invariant), outputting
    calibrated log-odds `log P(same_molecule | Q, R)`. Candidates with 0 matched peaks
    across all scan pairs are hard-floored to `-15.0`.

Strict zero-leakage & SwapGuard invariants:
  - Depends strictly on spectral peak agreement, precursor mass, adduct carrier shift,
    polarity, and collision energy. Zero catalog-count or popularity prior.
  - Designed for FP16 inference (<5s for 400 Kaggle queries).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange

from casmi.chem import parse_adduct
from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity

PEAK_FEAT_DIM = 14
PAIR_CTX_DIM = 28
BAG_STAT_DIM = 7
DEFAULT_T_MAX = 32
DEFAULT_M_MAX = 16
ZERO_MATCH_FLOOR = -15.0


def pre_rank_score(pair_ctx: np.ndarray) -> np.ndarray:
    """Symmetric, count-invariant pre-ranking score for selecting top `m_max` scan pairs per bag."""
    return (
        pair_ctx[:, 1]
        + pair_ctx[:, 2]
        + 0.05 * pair_ctx[:, 10]
        - 0.15 * (pair_ctx[:, 24] + pair_ctx[:, 25])
    )


def compute_compat_match_fracs(
    n_matched: np.ndarray,
    same_pol: np.ndarray,
    same_adduct: np.ndarray,
) -> tuple[float, float]:
    """Compute pre-truncation `(compat_pol_match_frac, compat_add_match_frac)` over compatible scans.

    Never penalizes a query for failing to match opposite-polarity (or incompatible-adduct) library scans:
      - `compat_pol_match_frac`: fraction of same-polarity pairs with `n_matched >= 2`
        (falls back to all pairs if 0 same-polarity pairs exist).
      - `compat_add_match_frac`: fraction of same-adduct pairs with `n_matched >= 2`
        (falls back to `compat_pol_match_frac` if 0 same-adduct pairs exist).
    Strictly permutation-invariant and library-count-invariant.
    """
    n = len(n_matched)
    if n == 0:
        return 0.0, 0.0
    hit = n_matched >= 2
    pol_m = same_pol > 0.5
    add_m = same_adduct > 0.5
    pol_frac = float(hit[pol_m].mean()) if bool(pol_m.any()) else float(hit.mean())
    add_frac = float(hit[add_m].mean()) if bool(add_m.any()) else pol_frac
    return pol_frac, add_frac


def build_adduct_carrier_table(adduct_names: list[str] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(carrier_mass, polarity)` arrays aligned to `store.adducts.names`.

    For singly charged monomer adducts (`n_mol == 1, |charge| == 1`), `carrier_mass`
    satisfies `precursor_mz = neutral_mass + carrier_mass`. Unknown/multimer adducts
    get `carrier_mass = nan` and `polarity = 0`.
    """
    n = len(adduct_names)
    carrier = np.full(n, np.nan, dtype=np.float64)
    pol = np.zeros(n, dtype=np.int8)
    for i, name in enumerate(adduct_names):
        if not name:
            continue
        ion = parse_adduct(str(name))
        if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1:
            carrier[i] = -float(ion.neutral_mass(0.0))
            pol[i] = 1 if ion.charge > 0 else -1
        else:
            s = str(name).strip()
            if s.endswith("+"):
                pol[i] = 1
            elif s.endswith("-"):
                pol[i] = -1
    return carrier, pol


@njit(cache=True)
def _clean_top_peaks(
    mz_raw: np.ndarray,
    in_raw: np.ndarray,
    prec: float,
    k_max: int,
    min_rel: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Filter `< prec - 1.6`, keep top `k_max` peaks above `min_rel * base`, return sorted by m/z.

    Returns `(mz, inten_norm, rank_by_int, sum_inten_norm)` where `rank_by_int[i]` is 0 for the
    base peak, 1 for second most intense, etc.
    """
    n_raw = len(mz_raw)
    max_i = 0.0
    n_frag = 0
    for i in range(n_raw):
        m = mz_raw[i]
        v = in_raw[i]
        if m < prec - 1.6 and v > 0.0 and np.isfinite(m) and np.isfinite(v):
            n_frag += 1
            if v > max_i:
                max_i = v
    if n_frag == 0 or max_i <= 0.0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            0.0,
        )

    thr = min_rel * max_i
    cnt = 0
    for i in range(n_raw):
        if mz_raw[i] < prec - 1.6 and in_raw[i] >= thr and np.isfinite(mz_raw[i]) and np.isfinite(in_raw[i]):
            cnt += 1
    if cnt == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            0.0,
        )

    tmp_m = np.empty(cnt, dtype=np.float64)
    tmp_i = np.empty(cnt, dtype=np.float64)
    k = 0
    for i in range(n_raw):
        m = mz_raw[i]
        v = in_raw[i]
        if m < prec - 1.6 and v >= thr and np.isfinite(m) and np.isfinite(v):
            tmp_m[k] = m
            tmp_i[k] = v / max_i
            k += 1

    # Sort descending by intensity to assign ranks and truncate to k_max
    order_i = np.argsort(-tmp_i)
    keep = min(cnt, k_max)
    sel_m = np.empty(keep, dtype=np.float64)
    sel_i = np.empty(keep, dtype=np.float64)
    sel_rk = np.empty(keep, dtype=np.int32)
    s_sum = 0.0
    for r in range(keep):
        idx = order_i[r]
        sel_m[r] = tmp_m[idx]
        sel_i[r] = tmp_i[idx]
        sel_rk[r] = r
        s_sum += tmp_i[idx]

    # Sort ascending by m/z for O(K_q + K_r) two-pointer alignment
    order_m = np.argsort(sel_m)
    out_m = np.empty(keep, dtype=np.float64)
    out_i = np.empty(keep, dtype=np.float64)
    out_rk = np.empty(keep, dtype=np.int32)
    for r in range(keep):
        idx = order_m[r]
        out_m[r] = sel_m[idx]
        out_i[r] = sel_i[idx]
        out_rk[r] = sel_rk[idx]
    return out_m, out_i, out_rk, s_sum


@njit(cache=True)
def _match_shifted_two_pointer(
    q_mz: np.ndarray,
    r_mz: np.ndarray,
    r_in: np.ndarray,
    shift: float,
    tol_da: float,
    tol_ppm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """For each query peak `i`, find best ref peak `j` with `|(q_mz[i] - shift) - r_mz[j]| <= tol`.

    Both `q_mz` and `r_mz` are sorted ascending. Returns `(best_j, signed_da_err)` per query peak.
    """
    nq = len(q_mz)
    nr = len(r_mz)
    best_j = np.full(nq, -1, dtype=np.int32)
    best_da = np.zeros(nq, dtype=np.float64)
    if nq == 0 or nr == 0:
        return best_j, best_da

    left = 0
    for i in range(nq):
        target = q_mz[i] - shift
        tol = max(tol_da, tol_ppm * 1e-6 * max(q_mz[i], 100.0))
        while left < nr and r_mz[left] < target - tol:
            left += 1
        j = left
        bj = -1
        bscore = -1.0
        bda = 0.0
        while j < nr and r_mz[j] <= target + tol:
            da = target - r_mz[j]
            ada = abs(da)
            # Prefer intense and accurate peak
            sc = np.sqrt(r_in[j]) / (1.0 + ada / 0.005)
            if sc > bscore:
                bscore = sc
                bj = j
                bda = da
            j += 1
        best_j[i] = bj
        best_da[i] = bda
    return best_j, best_da


@njit(parallel=True, cache=True)
def _extract_scan_pair_features_kernel(
    qa: np.ndarray,
    rb: np.ndarray,
    mz_q: np.ndarray,
    in_q: np.ndarray,
    off_q: np.ndarray,
    prec_q: np.ndarray,
    ce_q: np.ndarray,
    ad_q: np.ndarray,
    car_q: np.ndarray,
    pol_q: np.ndarray,
    mz_r: np.ndarray,
    in_r: np.ndarray,
    off_r: np.ndarray,
    prec_r: np.ndarray,
    ce_r: np.ndarray,
    ad_r: np.ndarray,
    car_r: np.ndarray,
    pol_r: np.ndarray,
    t_max: int = DEFAULT_T_MAX,
    k_peaks: int = 64,
    tol_da: float = 0.030,
    tol_ppm: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numba parallel 3-coordinate peak-pair token + global context extractor.

    Returns
    -------
    peak_feats: (N, t_max, 14) float32
    peak_mask:  (N, t_max) bool
    pair_ctx:   (N, 24) float32
    n_matched:  (N,) int32
    """
    n = len(qa)
    peak_feats = np.zeros((n, t_max, PEAK_FEAT_DIM), dtype=np.float32)
    peak_mask = np.zeros((n, t_max), dtype=np.bool_)
    pair_ctx = np.zeros((n, PAIR_CTX_DIM), dtype=np.float32)
    n_matched_out = np.zeros(n, dtype=np.int32)
    log101 = math.log(101.0)

    for t in prange(n):
        a = qa[t]
        b = rb[t]
        pq = float(prec_q[a])
        pr = float(prec_r[b])

        # Metadata features (always populated even if 0 peaks match)
        aq = int(ad_q[a])
        ar = int(ad_r[b])
        cq = car_q[aq] if aq >= 0 and aq < len(car_q) else np.nan
        cr = car_r[ar] if ar >= 0 and ar < len(car_r) else np.nan
        pq_pol = int(pol_q[aq]) if aq >= 0 and aq < len(pol_q) else 0
        pr_pol = int(pol_r[ar]) if ar >= 0 and ar < len(pol_r) else 0

        has_carrier = np.isfinite(cq) and np.isfinite(cr)
        delta_carrier = (cq - cr) if has_carrier else 0.0
        same_adduct = 1.0 if (has_carrier and abs(delta_carrier) < 1e-4 and pq_pol == pr_pol and pq_pol != 0) else 0.0
        same_pol = 1.0 if (pq_pol != 0 and pq_pol == pr_pol) else 0.0

        ceq = float(ce_q[a])
        cer = float(ce_r[b])
        ce_known = 1.0 if (np.isfinite(ceq) and np.isfinite(cer) and ceq > 0.0 and cer > 0.0) else 0.0
        ce_diff = min(abs(ceq - cer) / 50.0, 2.0) if ce_known > 0.5 else 0.0

        prec_res_ppm = 0.0
        if has_carrier and np.isfinite(pq) and np.isfinite(pr) and pq > 20.0:
            raw_ppm = ((pq - pr) - delta_carrier) / max(pq, 100.0) * 1e6
            prec_res_ppm = max(-2.0, min(2.0, raw_ppm / 25.0))

        pair_ctx[t, 19] = ce_diff
        pair_ctx[t, 20] = ce_known
        pair_ctx[t, 21] = same_adduct
        pair_ctx[t, 22] = same_pol
        pair_ctx[t, 23] = prec_res_ppm
        # Default unmatched-peak negative evidence (overwritten below when >=1 peak matches)
        pair_ctx[t, 24] = 1.0
        pair_ctx[t, 25] = 1.0
        pair_ctx[t, 26] = 0.0
        pair_ctx[t, 27] = 1.0

        ma_raw = mz_q[off_q[a] : off_q[a + 1]]
        ia_raw = in_q[off_q[a] : off_q[a + 1]]
        mb_raw = mz_r[off_r[b] : off_r[b + 1]]
        ib_raw = in_r[off_r[b] : off_r[b + 1]]

        qm, qi, qrk, q_sum = _clean_top_peaks(ma_raw, ia_raw, pq, k_peaks, 0.002)
        rm, ri, rrk, r_sum = _clean_top_peaks(mb_raw, ib_raw, pr, k_peaks, 0.002)
        nq = len(qm)
        nr = len(rm)
        pair_ctx[t, 13] = math.log1p(nq) / 4.0
        pair_ctx[t, 14] = math.log1p(nr) / 4.0
        if nq == 0 or nr == 0 or q_sum <= 0.0 or r_sum <= 0.0:
            continue

        # Entropy similarities on cleaned fragment spectra
        ent_fine = entropy_similarity(qm, qi, rm, ri, 0.01, 10.0, 1e9)
        ent_wide = entropy_similarity(qm, qi, rm, ri, 0.03, 25.0, 1e9)
        pair_ctx[t, 0] = ent_fine
        pair_ctx[t, 1] = ent_wide

        # 3 physical alignment coordinates (O(nq + nr) each)
        nl_shift = pq - pr
        j_dir, da_dir = _match_shifted_two_pointer(qm, rm, ri, 0.0, tol_da, tol_ppm)
        j_nl, da_nl = _match_shifted_two_pointer(qm, rm, ri, nl_shift, tol_da, tol_ppm)
        if has_carrier and abs(delta_carrier) > 0.05:
            j_car, da_car = _match_shifted_two_pointer(qm, rm, ri, delta_carrier, tol_da, tol_ppm)
        else:
            j_car = np.full(nq, -1, dtype=np.int32)
            da_car = np.zeros(nq, dtype=np.float64)

        # Compute sqrt-intensity cosines & matched intensity fractions
        denom = math.sqrt(q_sum * r_sum)
        used_q_any = np.zeros(nq, dtype=np.uint8)
        used_r_any = np.zeros(nr, dtype=np.uint8)
        used_r_dir = np.zeros(nr, dtype=np.uint8)
        used_r_nl = np.zeros(nr, dtype=np.uint8)
        used_r_car = np.zeros(nr, dtype=np.uint8)

        dot_dir = 0.0
        dot_nl = 0.0
        dot_car = 0.0
        dot_mod = 0.0
        matched_q_int = 0.0
        n_any = 0
        n_dir = 0
        n_nl = 0
        top5_q_hit = 0
        top5_q_tot = min(5, nq)

        # Candidate aligned peak-pair tokens (at most nq)
        tok_score = np.empty(nq, dtype=np.float64)
        tok_q = np.empty(nq, dtype=np.int32)
        tok_r = np.empty(nq, dtype=np.int32)
        tok_da = np.empty(nq, dtype=np.float64)
        tok_flags = np.empty((nq, 3), dtype=np.uint8)
        n_tok = 0

        ppm_signed = np.empty(nq, dtype=np.float64)
        ppm_abs = np.empty(nq, dtype=np.float64)

        for i in range(nq):
            sq = math.sqrt(qi[i])
            jd = j_dir[i]
            jn = j_nl[i]
            jc = j_car[i]

            if jd >= 0 and used_r_dir[jd] == 0:
                used_r_dir[jd] = 1
                dot_dir += sq * math.sqrt(ri[jd])
                n_dir += 1
            if jn >= 0 and used_r_nl[jn] == 0:
                used_r_nl[jn] = 1
                dot_nl += sq * math.sqrt(ri[jn])
                n_nl += 1
            if jc >= 0 and used_r_car[jc] == 0:
                used_r_car[jc] = 1
                dot_car += sq * math.sqrt(ri[jc])

            # Pick best coordinate match for query peak i (prefer highest intensity/accuracy)
            best_j = -1
            best_da = 0.0
            best_sc = -1.0
            f_dir = 0
            f_nl = 0
            f_car = 0

            if jd >= 0:
                sc = math.sqrt(qi[i] * ri[jd]) / (1.0 + abs(da_dir[i]) / 0.005)
                if sc > best_sc:
                    best_sc = sc
                    best_j = jd
                    best_da = da_dir[i]
            if jn >= 0:
                sc = math.sqrt(qi[i] * ri[jn]) / (1.0 + abs(da_nl[i]) / 0.005)
                if sc > best_sc:
                    best_sc = sc
                    best_j = jn
                    best_da = da_nl[i]
            if jc >= 0:
                sc = math.sqrt(qi[i] * ri[jc]) / (1.0 + abs(da_car[i]) / 0.005)
                if sc > best_sc:
                    best_sc = sc
                    best_j = jc
                    best_da = da_car[i]

            if best_j >= 0:
                used_q_any[i] = 1
                if jd == best_j:
                    f_dir = 1
                if jn == best_j:
                    f_nl = 1
                if jc == best_j:
                    f_car = 1
                n_any += 1
                matched_q_int += qi[i]
                if qrk[i] < 5:
                    top5_q_hit += 1
                if used_r_any[best_j] == 0:
                    used_r_any[best_j] = 1
                    dot_mod += sq * math.sqrt(ri[best_j])

                ppm = best_da / max(qm[i], 100.0) * 1e6
                ppm_signed[n_tok] = ppm
                ppm_abs[n_tok] = abs(ppm)
                tok_score[n_tok] = best_sc
                tok_q[n_tok] = i
                tok_r[n_tok] = best_j
                tok_da[n_tok] = best_da
                tok_flags[n_tok, 0] = f_dir
                tok_flags[n_tok, 1] = f_nl
                tok_flags[n_tok, 2] = f_car
                n_tok += 1

        n_matched_out[t] = n_any
        if n_tok == 0:
            continue

        matched_r_int = 0.0
        n_r_matched = 0
        top5_r_hit = 0
        top5_r_tot = min(5, nr)
        for j in range(nr):
            if used_r_any[j] != 0:
                n_r_matched += 1
                matched_r_int += ri[j]
                if rrk[j] < 5:
                    top5_r_hit += 1

        pair_ctx[t, 2] = min(dot_mod / denom, 1.0)
        pair_ctx[t, 3] = min(dot_nl / denom, 1.0)
        pair_ctx[t, 4] = min(dot_dir / denom, 1.0)
        pair_ctx[t, 5] = min(dot_car / denom, 1.0)
        pair_ctx[t, 6] = min(matched_q_int / q_sum, 1.0)
        pair_ctx[t, 7] = min(matched_r_int / r_sum, 1.0)
        pair_ctx[t, 8] = float(n_any) / float(nq)
        pair_ctx[t, 9] = float(n_r_matched) / float(nr)
        pair_ctx[t, 10] = math.log1p(n_any) / 4.0
        pair_ctx[t, 11] = math.log1p(n_dir) / 4.0
        pair_ctx[t, 12] = math.log1p(n_nl) / 4.0
        pair_ctx[t, 15] = float(top5_q_hit) / float(max(1, top5_q_tot))
        pair_ctx[t, 16] = float(top5_r_hit) / float(max(1, top5_r_tot))

        # Unmatched intense-peak negative evidence (critical for rejecting close structural isomers)
        q_top10_tot = 0.0
        q_top10_unm = 0.0
        max_unm_q = 0.0
        top15_q_hit = 0
        top15_q_tot = min(15, nq)
        for i in range(nq):
            if qrk[i] < 10:
                q_top10_tot += qi[i]
                if used_q_any[i] == 0:
                    q_top10_unm += qi[i]
            if used_q_any[i] == 0 and qi[i] > max_unm_q:
                max_unm_q = qi[i]
            if qrk[i] < 15 and used_q_any[i] != 0:
                top15_q_hit += 1

        r_top10_tot = 0.0
        r_top10_unm = 0.0
        max_unm_r = 0.0
        top15_r_hit = 0
        top15_r_tot = min(15, nr)
        for j in range(nr):
            if rrk[j] < 10:
                r_top10_tot += ri[j]
                if used_r_any[j] == 0:
                    r_top10_unm += ri[j]
            if used_r_any[j] == 0 and ri[j] > max_unm_r:
                max_unm_r = ri[j]
            if rrk[j] < 15 and used_r_any[j] != 0:
                top15_r_hit += 1

        pair_ctx[t, 24] = q_top10_unm / q_top10_tot if q_top10_tot > 0.0 else 1.0
        pair_ctx[t, 25] = r_top10_unm / r_top10_tot if r_top10_tot > 0.0 else 1.0
        top15_hit = min(top15_q_hit, top15_r_hit)
        jac_den = top15_q_tot + top15_r_tot - top15_hit
        pair_ctx[t, 26] = min(1.0, float(top15_hit) / float(max(1, jac_den)))
        pair_ctx[t, 27] = 0.5 * (max_unm_q + max_unm_r)

        # Calibration coherence stats over matched peaks
        p_abs_slice = np.sort(ppm_abs[:n_tok])
        med_abs_ppm = p_abs_slice[n_tok // 2]
        mean_s = 0.0
        for u in range(n_tok):
            mean_s += ppm_signed[u]
        mean_s /= float(n_tok)
        var_s = 0.0
        for u in range(n_tok):
            d = ppm_signed[u] - mean_s
            var_s += d * d
        std_s = math.sqrt(var_s / float(n_tok)) if n_tok >= 2 else med_abs_ppm
        pair_ctx[t, 17] = min(med_abs_ppm / 25.0, 2.0)
        pair_ctx[t, 18] = min(std_s / 25.0, 2.0)

        # Keep top t_max aligned peak-pair tokens by tok_score
        order_t = np.argsort(-tok_score[:n_tok])
        keep_t = min(n_tok, t_max)
        for u in range(keep_t):
            k = order_t[u]
            qi_idx = tok_q[k]
            ri_idx = tok_r[k]
            q_m = qm[qi_idx]
            liq = math.log1p(100.0 * qi[qi_idx]) / log101
            lir = math.log1p(100.0 * ri[ri_idx]) / log101
            da = tok_da[k]
            ppm = da / max(q_m, 100.0) * 1e6

            peak_mask[t, u] = True
            peak_feats[t, u, 0] = liq
            peak_feats[t, u, 1] = lir
            peak_feats[t, u, 2] = liq - lir
            peak_feats[t, u, 3] = min(q_m / 1000.0, 2.0)
            peak_feats[t, u, 4] = max(0.0, min(q_m / max(pq, 50.0), 1.0))
            peak_feats[t, u, 5] = max(0.0, min((pq - q_m) / 1000.0, 2.0))
            peak_feats[t, u, 6] = max(-1.5, min(1.5, ppm / 25.0))
            peak_feats[t, u, 7] = min(abs(ppm) / 25.0, 1.5)
            peak_feats[t, u, 8] = min(abs(da) / 0.030, 1.5)
            peak_feats[t, u, 9] = float(tok_flags[k, 0])
            peak_feats[t, u, 10] = float(tok_flags[k, 1])
            peak_feats[t, u, 11] = float(tok_flags[k, 2])
            peak_feats[t, u, 12] = min(float(qrk[qi_idx]) / 16.0, 2.0)
            peak_feats[t, u, 13] = min(float(rrk[ri_idx]) / 16.0, 2.0)

    return peak_feats, peak_mask, pair_ctx, n_matched_out


def scalar_ce_from_store(store: SpectrumStore) -> np.ndarray:
    """Return 1D float32 mean collision energy per spectrum (handles 1D `(N,)` or 2D `(N, C)` stepped CE)."""
    if not hasattr(store, "ce"):
        return np.full(len(store), np.nan, dtype=np.float32)
    ce = np.asarray(store.ce, dtype=np.float32)
    if ce.ndim == 1:
        return ce
    fin = np.isfinite(ce) & (ce > 0.0)
    cnt = fin.sum(axis=1)
    tot = np.where(fin, ce, 0.0).sum(axis=1)
    out = np.full(len(ce), np.nan, dtype=np.float32)
    ok = cnt > 0
    out[ok] = tot[ok] / cnt[ok]
    return out


def extract_scan_pair_features(
    qa: np.ndarray,
    rb: np.ndarray,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
    *,
    t_max: int = DEFAULT_T_MAX,
    k_peaks: int = 64,
    tol_da: float = 0.030,
    tol_ppm: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 3-coordinate peak-pair tokens and global context for `(qa[t], rb[t])` pairs."""
    qa_i = np.ascontiguousarray(qa, dtype=np.int64)
    rb_i = np.ascontiguousarray(rb, dtype=np.int64)
    car_q, pol_q = build_adduct_carrier_table(qstore.adducts.names)
    car_r, pol_r = build_adduct_carrier_table(rstore.adducts.names)
    ce_q = scalar_ce_from_store(qstore)
    ce_r = scalar_ce_from_store(rstore)
    return _extract_scan_pair_features_kernel(
        qa_i,
        rb_i,
        np.asarray(qstore.mz, dtype=np.float32),
        np.asarray(qstore.intensity, dtype=np.float32),
        np.asarray(qstore.peak_off, dtype=np.int64),
        np.asarray(qstore.precursor_mz, dtype=np.float64),
        ce_q,
        np.asarray(qstore.adduct_id, dtype=np.int16),
        car_q,
        pol_q,
        np.asarray(rstore.mz, dtype=np.float32),
        np.asarray(rstore.intensity, dtype=np.float32),
        np.asarray(rstore.peak_off, dtype=np.int64),
        np.asarray(rstore.precursor_mz, dtype=np.float64),
        ce_r,
        np.asarray(rstore.adduct_id, dtype=np.int16),
        car_r,
        pol_r,
        t_max,
        k_peaks,
        tol_da,
        tol_ppm,
    )


@dataclass
class C1MatcherConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.10
    peak_feat_dim: int = PEAK_FEAT_DIM
    pair_ctx_dim: int = PAIR_CTX_DIM
    bag_stat_dim: int = BAG_STAT_DIM
    t_max: int = DEFAULT_T_MAX
    m_max: int = DEFAULT_M_MAX
    n_bag_seeds: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


class _PreNormBlock(nn.Module):
    """Permutation-equivariant Pre-Norm Transformer block with safe FP16 masking."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # valid_mask: (B, L) bool, True = valid token. Caller guarantees >=1 True per row.
        h = self.ln1(x)
        out, _ = self.attn(h, h, h, key_padding_mask=~valid_mask, need_weights=False)
        x = x + out
        x = x + self.ff(self.ln2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class _PMA(nn.Module):
    """Pooling by Multihead Attention (strictly permutation-invariant)."""

    def __init__(self, d_model: int, n_heads: int, n_seeds: int, dropout: float) -> None:
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, n_seeds, d_model) * (d_model ** -0.5))
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        q = self.ln_q(self.seeds.expand(b, -1, -1))
        kv = self.ln_kv(x)
        # Ensure at least one valid position to avoid NaN in softmax for empty rows
        has_any = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = valid_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_any[:, 0])
        out, weights = self.attn(q, kv, kv, key_padding_mask=~safe_mask, need_weights=True, average_attn_weights=True)
        out = self.ln_out(out + q)
        out = out * has_any.unsqueeze(-1).to(out.dtype)
        return out, weights


class C1NeuralMatcher(nn.Module):
    """Cross-Instrument Peak-Pair Set Transformer + Bag-Level PMA Matcher."""

    def __init__(self, cfg: C1MatcherConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or C1MatcherConfig()
        d = self.cfg.d_model

        self.peak_proj = nn.Sequential(
            nn.Linear(self.cfg.peak_feat_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(self.cfg.pair_ctx_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.blocks = nn.ModuleList(
            [_PreNormBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout) for _ in range(self.cfg.n_layers)]
        )
        self.peak_pma = _PMA(d, self.cfg.n_heads, n_seeds=1, dropout=self.cfg.dropout)
        self.pair_fuse = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.pair_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Bag-level learned attention pooling over (Q_scan, R_scan) pairs + library-consistency stats
        self.bag_pma = _PMA(d, self.cfg.n_heads, n_seeds=self.cfg.n_bag_seeds, dropout=self.cfg.dropout)
        bag_in_dim = self.cfg.n_bag_seeds * d + self.cfg.bag_stat_dim
        self.bag_head = nn.Sequential(
            nn.LayerNorm(bag_in_dim),
            nn.Linear(bag_in_dim, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )
        self.pair_logit_scale = nn.Parameter(torch.tensor(0.5))
        # V4-clean selection Platt/temperature calibration buffers (identity until calibrated)
        self.register_buffer("cal_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.tensor(0.0, dtype=torch.float32))

    def calibrated_logit(self, bag_logit: torch.Tensor) -> torch.Tensor:
        """Apply V4-clean selection temperature/bias calibration while preserving zero-match floor."""
        cal = (bag_logit.float() + self.cal_bias) / self.cal_temp.clamp_min(0.05)
        return torch.where(bag_logit <= ZERO_MATCH_FLOOR + 1e-3, torch.full_like(cal, ZERO_MATCH_FLOOR), cal)

    def calibrated_prob(self, bag_logit: torch.Tensor) -> torch.Tensor:
        """Calibrated posterior `P(same_molecule | Q, R)` (exact 0.0 on zero-match floor)."""
        cal = self.calibrated_logit(bag_logit)
        prob = torch.sigmoid(cal.clamp(-30.0, 30.0))
        return torch.where(bag_logit <= ZERO_MATCH_FLOOR + 1e-3, torch.zeros_like(prob), prob)

    def encode_scan_pairs(
        self,
        peak_feats: torch.Tensor,
        peak_mask: torch.Tensor,
        pair_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(N, T, F_p)` peak tokens + `(N, F_c)` context into `(pair_emb, pair_logit)`."""
        n = peak_feats.shape[0]
        cls_tok = self.ctx_proj(pair_ctx).unsqueeze(1)  # (N, 1, d)
        pk_tok = self.peak_proj(peak_feats) * peak_mask.unsqueeze(-1).to(cls_tok.dtype)
        seq = torch.cat([cls_tok, pk_tok], dim=1)  # (N, 1 + T, d)
        cls_valid = torch.ones((n, 1), dtype=torch.bool, device=peak_mask.device)
        valid = torch.cat([cls_valid, peak_mask], dim=1)

        for blk in self.blocks:
            seq = blk(seq, valid)

        pooled, _ = self.peak_pma(seq, valid)  # (N, 1, d)
        pair_emb = self.pair_fuse(torch.cat([seq[:, 0], pooled[:, 0]], dim=-1))
        pair_logit = self.pair_head(pair_emb).squeeze(-1)
        return pair_emb, pair_logit

    def pool_bags(
        self,
        pair_emb: torch.Tensor,
        pair_logit: torch.Tensor,
        pair_mask: torch.Tensor,
        has_any_peak_match: torch.Tensor | None = None,
        compat_pol_match_frac: torch.Tensor | None = None,
        compat_add_match_frac: torch.Tensor | None = None,
        same_pol_mask: torch.Tensor | None = None,
        bag_match_frac: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool `(B, M, d)` scan-pair embeddings into `(bag_logit, max_pair_logit)`.

        Strictly permutation-invariant across the `M` scan pairs and strictly count-invariant
        (depends only on compatible-scan ratios/means/max, never raw library scan count or
        cross-polarity denominators).
        """
        b = pair_emb.shape[0]
        pooled, weights = self.bag_pma(pair_emb, pair_mask)  # (B, n_seeds, d), (B, n_seeds, M)

        # Attention-weighted logit over all valid pairs; mean & consistency strictly over
        # polarity-compatible pairs (falling back to all valid pairs when 0 same-polarity pairs exist)
        if same_pol_mask is not None:
            cm = pair_mask & same_pol_mask
            compat_mask = torch.where(cm.any(dim=-1, keepdim=True), cm, pair_mask)
        else:
            compat_mask = pair_mask
        compat_f = compat_mask.to(pair_logit.dtype)
        compat_cnt = compat_f.sum(dim=-1).clamp_min(1.0)

        w_avg = weights.float().mean(dim=1)  # (B, M), sums to 1 over valid pairs
        w_avg = w_avg * pair_mask.float()
        w_denom = w_avg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn_logit = ((w_avg / w_denom) * pair_logit.float()).sum(dim=-1).to(pair_logit.dtype)

        compat_mean_logit = (pair_logit * compat_f).sum(dim=-1) / compat_cnt
        compat_consistency_frac = (
            (torch.sigmoid(pair_logit.float().clamp(-20.0, 20.0)) * compat_mask.float()).sum(dim=-1)
            / compat_cnt.float()
        ).to(pair_logit.dtype)

        if compat_pol_match_frac is not None:
            pol_mf = compat_pol_match_frac.to(pair_logit.dtype)
        elif bag_match_frac is not None:
            pol_mf = bag_match_frac.to(pair_logit.dtype)
        else:
            pol_mf = compat_consistency_frac
        add_mf = compat_add_match_frac.to(pair_logit.dtype) if compat_add_match_frac is not None else pol_mf

        neg_fill = torch.full_like(pair_logit, ZERO_MATCH_FLOOR)
        masked_logits = torch.where(pair_mask, pair_logit, neg_fill)
        max_logit = masked_logits.max(dim=-1).values

        flat = pooled.reshape(b, -1)
        stats = torch.stack(
            [
                attn_logit,
                max_logit - attn_logit,
                compat_mean_logit,
                max_logit - compat_mean_logit,
                compat_consistency_frac,
                pol_mf,
                add_mf,
            ],
            dim=-1,
        )
        n_stats = int(self.bag_head[0].normalized_shape[0]) - flat.shape[-1]
        if n_stats < stats.shape[-1]:
            stats = stats[..., :n_stats]
        bag_in = torch.cat([flat, stats], dim=-1)
        bag_logit = self.bag_head(bag_in).squeeze(-1) + self.pair_logit_scale * attn_logit

        # Hard zero-match guard: if 0 peaks matched across all scan pairs, emit ZERO_MATCH_FLOOR
        valid_bag = pair_mask.any(dim=-1)
        if has_any_peak_match is not None:
            valid_bag = valid_bag & has_any_peak_match
        floor = torch.full_like(bag_logit, ZERO_MATCH_FLOOR)
        bag_logit = torch.where(valid_bag, bag_logit, floor)
        max_logit = torch.where(valid_bag, max_logit, floor)
        return bag_logit, max_logit

    def forward(
        self,
        peak_feats: torch.Tensor,
        peak_mask: torch.Tensor,
        pair_ctx: torch.Tensor,
        pair_mask: torch.Tensor,
        has_any_peak_match: torch.Tensor | None = None,
        compat_pol_match_frac: torch.Tensor | None = None,
        compat_add_match_frac: torch.Tensor | None = None,
        bag_match_frac: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """End-to-end forward for batched bags `(B, M, T, F_p)` -> `(bag_logit, max_pair_logit)`."""
        b, m, t, fp = peak_feats.shape
        flat_mask = pair_mask.reshape(b * m)
        valid_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)

        d = self.cfg.d_model
        dtype = next(self.parameters()).dtype
        pair_emb = torch.zeros((b * m, d), dtype=dtype, device=peak_feats.device)
        pair_logit = torch.full((b * m,), ZERO_MATCH_FLOOR, dtype=dtype, device=peak_feats.device)

        if valid_idx.numel() > 0:
            pf_v = peak_feats.reshape(b * m, t, fp)[valid_idx]
            pm_v = peak_mask.reshape(b * m, t)[valid_idx]
            pc_v = pair_ctx.reshape(b * m, -1)[valid_idx]
            emb_v, log_v = self.encode_scan_pairs(pf_v, pm_v, pc_v)
            pair_emb[valid_idx] = emb_v.to(pair_emb.dtype)
            pair_logit[valid_idx] = log_v.to(pair_logit.dtype)

        same_pol_mask = pair_ctx[..., 22] > 0.5
        return self.pool_bags(
            pair_emb.reshape(b, m, d),
            pair_logit.reshape(b, m),
            pair_mask,
            has_any_peak_match=has_any_peak_match,
            compat_pol_match_frac=compat_pol_match_frac,
            compat_add_match_frac=compat_add_match_frac,
            same_pol_mask=same_pol_mask,
            bag_match_frac=bag_match_frac,
        )


@torch.no_grad()
def score_candidate_pairs_neural(
    pairs: pl.DataFrame,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
    model: C1NeuralMatcher,
    device: torch.device,
    *,
    m_max: int = DEFAULT_M_MAX,
    pair_batch_size: int = 4096,
    bag_batch_size: int = 2048,
    use_fp16: bool = True,
) -> pl.DataFrame:
    """Score V4-clean candidate-anchored `(bag_id, row, key, query_row, lib_row)` pairs with `C1NeuralMatcher`.

    Deduplicates physical `(query_row, lib_row)` pairs so each scan pair is extracted and
    encoded at most once, then pools up to `m_max` top scan pairs per `(bag_id, row, key)`.
    """
    schema = {
        "bag_id": pl.Int64,
        "row": pl.Int64,
        "key": pl.String,
        "c1_logit": pl.Float32,
        "c1_prob": pl.Float32,
        "c1_max_pair_logit": pl.Float32,
        "c1_max_n_matched": pl.Int32,
        "c1_match_frac": pl.Float32,
        "c1_compat_pol_match_frac": pl.Float32,
        "c1_compat_add_match_frac": pl.Float32,
        "c1_n_pairs": pl.UInt32,
    }
    if pairs.is_empty():
        return pl.DataFrame(schema=schema)

    uniq = pairs.select("query_row", "lib_row").unique().sort("query_row", "lib_row").with_row_index("_pid")
    qa = uniq["query_row"].to_numpy().astype(np.int64)
    rb = uniq["lib_row"].to_numpy().astype(np.int64)

    peak_feats, peak_mask, pair_ctx, n_matched = extract_scan_pair_features(
        qa, rb, qstore, rstore, t_max=model.cfg.t_max
    )
    # Pre-ranking score for selecting top m_max scan pairs per candidate bag (deterministic, symmetric)
    pre_rank = pre_rank_score(pair_ctx)
    all_same_add = (pair_ctx[:, 21] > 0.5).astype(np.bool_)
    all_same_pol = (pair_ctx[:, 22] > 0.5).astype(np.bool_)

    n_uniq = len(qa)
    d = model.cfg.d_model
    all_emb = np.empty((n_uniq, d), dtype=np.float32)
    all_logit = np.empty(n_uniq, dtype=np.float32)

    model.eval()
    amp = bool(use_fp16 and device.type == "cuda")
    for i0 in range(0, n_uniq, pair_batch_size):
        i1 = min(i0 + pair_batch_size, n_uniq)
        pf_t = torch.from_numpy(peak_feats[i0:i1]).to(device, non_blocking=True)
        pm_t = torch.from_numpy(peak_mask[i0:i1]).to(device, non_blocking=True)
        pc_t = torch.from_numpy(pair_ctx[i0:i1]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            emb_t, log_t = model.encode_scan_pairs(pf_t, pm_t, pc_t)
        all_emb[i0:i1] = emb_t.float().cpu().numpy()
        all_logit[i0:i1] = log_t.float().cpu().numpy()

    # Map each (bag_id, row, key) to its scan pair indices & pre-truncation compatible-scan fractions
    uniq_meta = uniq.with_columns(
        pl.Series("_pre", pre_rank),
        pl.Series("_nm", n_matched),
        pl.Series("_same_pol", all_same_pol),
        pl.Series("_same_add", all_same_add),
    )
    joined = (
        pairs.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col("row").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            "query_row",
            "lib_row",
        )
        .join(uniq_meta, on=["query_row", "lib_row"], how="left", validate="m:1")
    )
    grouped = (
        joined.sort(["bag_id", "row", "key", "_pre", "_pid"], descending=[False, False, False, True, False])
        .group_by("bag_id", "row", "key", maintain_order=True)
        .agg(
            pl.col("_pid").head(m_max).alias("_pids"),
            pl.col("_nm").max().alias("c1_max_n_matched"),
            (pl.col("_nm") >= 2).mean().cast(pl.Float32).alias("c1_match_frac"),
            ((pl.col("_nm") >= 2) & pl.col("_same_pol")).sum().alias("_pol_hit"),
            pl.col("_same_pol").sum().alias("_pol_tot"),
            ((pl.col("_nm") >= 2) & pl.col("_same_add")).sum().alias("_add_hit"),
            pl.col("_same_add").sum().alias("_add_tot"),
            pl.len().cast(pl.UInt32).alias("c1_n_pairs"),
        )
        .with_columns(
            pl.when(pl.col("_pol_tot") > 0)
            .then(pl.col("_pol_hit") / pl.col("_pol_tot"))
            .otherwise(pl.col("c1_match_frac"))
            .cast(pl.Float32)
            .alias("c1_compat_pol_match_frac"),
        )
        .with_columns(
            pl.when(pl.col("_add_tot") > 0)
            .then(pl.col("_add_hit") / pl.col("_add_tot"))
            .otherwise(pl.col("c1_compat_pol_match_frac"))
            .cast(pl.Float32)
            .alias("c1_compat_add_match_frac"),
        )
    )

    n_bags = grouped.height
    pids_list = grouped["_pids"].to_list()
    max_nm = grouped["c1_max_n_matched"].to_numpy()
    compat_pol_mf = grouped["c1_compat_pol_match_frac"].to_numpy().astype(np.float32)
    compat_add_mf = grouped["c1_compat_add_match_frac"].to_numpy().astype(np.float32)
    bag_logits = np.empty(n_bags, dtype=np.float32)
    bag_probs = np.empty(n_bags, dtype=np.float32)
    max_pair_logits = np.empty(n_bags, dtype=np.float32)

    for b0 in range(0, n_bags, bag_batch_size):
        b1 = min(b0 + bag_batch_size, n_bags)
        bs = b1 - b0
        m_cur = max(len(x) for x in pids_list[b0:b1])
        emb_b = np.zeros((bs, m_cur, d), dtype=np.float32)
        log_b = np.full((bs, m_cur), ZERO_MATCH_FLOOR, dtype=np.float32)
        msk_b = np.zeros((bs, m_cur), dtype=np.bool_)
        sp_b = np.zeros((bs, m_cur), dtype=np.bool_)
        for i, pids in enumerate(pids_list[b0:b1]):
            k = len(pids)
            idx = np.asarray(pids, dtype=np.int64)
            emb_b[i, :k] = all_emb[idx]
            log_b[i, :k] = all_logit[idx]
            msk_b[i, :k] = True
            sp_b[i, :k] = all_same_pol[idx]
        has_pk = torch.from_numpy(max_nm[b0:b1] > 0).to(device, non_blocking=True)
        pol_t = torch.from_numpy(compat_pol_mf[b0:b1]).to(device, non_blocking=True)
        add_t = torch.from_numpy(compat_add_mf[b0:b1]).to(device, non_blocking=True)
        sp_t = torch.from_numpy(sp_b).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            bl, mpl = model.pool_bags(
                torch.from_numpy(emb_b).to(device, non_blocking=True),
                torch.from_numpy(log_b).to(device, non_blocking=True),
                torch.from_numpy(msk_b).to(device, non_blocking=True),
                has_any_peak_match=has_pk,
                compat_pol_match_frac=pol_t,
                compat_add_match_frac=add_t,
                same_pol_mask=sp_t,
            )
            bp = model.calibrated_prob(bl)
        bag_logits[b0:b1] = bl.float().cpu().numpy()
        bag_probs[b0:b1] = bp.float().cpu().numpy()
        max_pair_logits[b0:b1] = mpl.float().cpu().numpy()

    return (
        grouped.select(
            "bag_id",
            "row",
            "key",
            "c1_max_n_matched",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_n_pairs",
        )
        .with_columns(
            pl.Series("c1_logit", bag_logits),
            pl.Series("c1_prob", bag_probs),
            pl.Series("c1_max_pair_logit", max_pair_logits),
        )
        .select(
            "bag_id",
            "row",
            "key",
            "c1_logit",
            "c1_prob",
            "c1_max_pair_logit",
            "c1_max_n_matched",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_n_pairs",
        )
    )


def compute_c1_fusion_boost(
    c1_ik_df: pl.DataFrame,
    *,
    prob_thresh: float,
    weight: float,
    min_peaks: int = 2,
    margin_mode: str = "none",
    margin_thresh: float = 0.0,
    margin_scale: float = 0.20,
    id_col: str = "ik14",
) -> pl.DataFrame:
    """Compute per-`(bag_id, id_col)` C1 fusion boost with optional within-bag relative-margin gating.

    For each candidate `c` in a bag (after aggregating max eligible `c1_prob` per `(bag_id, id_col)`):
      - `p_c = c1_prob` if `c1_max_n_matched >= min_peaks` else `0.0`
      - `p_other_max(c) = max_{c' != c} p_{c'}` (exact 0.0 if `c` is the sole library candidate)
      - `margin_c = p_c - p_other_max(c)`

    Modes:
      - `"none"`: `weight * relu(p_c - prob_thresh)` (additive v2 baseline)
      - `"gate"`: `weight * relu(p_c - prob_thresh)` iff `(p_c >= prob_thresh) & (margin_c >= margin_thresh)`
      - `"soft"`: `weight * relu(p_c - prob_thresh) * clip(relu(margin_c) / margin_scale, 0, 1)`
                  iff `(p_c >= prob_thresh) & (margin_c >= margin_thresh)`
      - `"excess"`: `weight * relu(margin_c - margin_thresh)` iff `p_c >= prob_thresh`
    """
    out_schema = {"bag_id": pl.Int64, id_col: pl.String, "_boost": pl.Float64}
    if c1_ik_df.is_empty() or weight <= 0.0:
        return pl.DataFrame(schema=out_schema)

    agg = (
        c1_ik_df.with_columns(
            pl.when(pl.col("c1_max_n_matched") >= min_peaks)
            .then(pl.col("c1_prob").cast(pl.Float64))
            .otherwise(0.0)
            .alias("_p")
        )
        .group_by(["bag_id", id_col])
        .agg(pl.col("_p").max().alias("_p"))
    )

    if margin_mode == "none":
        return agg.select(
            pl.col("bag_id").cast(pl.Int64),
            pl.col(id_col),
            pl.when(pl.col("_p") >= prob_thresh)
            .then((pl.col("_p") - prob_thresh) * float(weight))
            .otherwise(0.0)
            .alias("_boost"),
        )

    # Exact O(N) within-bag second-best `p_other_max`:
    # If c is the unique max in its bag, p_other_max = max of strictly smaller p in the bag (else 0.0);
    # otherwise (non-max or tied for max), p_other_max = p_max1.
    bag_stats = (
        agg.with_columns(pl.col("_p").max().over("bag_id").alias("_p_max1"))
        .with_columns(
            (pl.col("_p") == pl.col("_p_max1")).sum().over("bag_id").alias("_n_max1"),
            pl.when(pl.col("_p") < pl.col("_p_max1"))
            .then(pl.col("_p"))
            .otherwise(0.0)
            .max()
            .over("bag_id")
            .alias("_p_max2"),
        )
        .with_columns(
            pl.when((pl.col("_p") == pl.col("_p_max1")) & (pl.col("_n_max1") == 1))
            .then(pl.col("_p_max2"))
            .otherwise(pl.col("_p_max1"))
            .alias("_p_other")
        )
        .with_columns((pl.col("_p") - pl.col("_p_other")).alias("_margin"))
    )

    if margin_mode == "gate":
        boost_expr = (
            pl.when((pl.col("_p") >= prob_thresh) & (pl.col("_margin") >= margin_thresh))
            .then((pl.col("_p") - prob_thresh) * float(weight))
            .otherwise(0.0)
        )
    elif margin_mode == "soft":
        scale = max(float(margin_scale), 1e-6)
        soft_w = (pl.col("_margin").clip(lower_bound=0.0) / scale).clip(upper_bound=1.0)
        boost_expr = (
            pl.when((pl.col("_p") >= prob_thresh) & (pl.col("_margin") >= margin_thresh))
            .then((pl.col("_p") - prob_thresh) * float(weight) * soft_w)
            .otherwise(0.0)
        )
    elif margin_mode == "excess":
        boost_expr = (
            pl.when((pl.col("_p") >= prob_thresh) & (pl.col("_margin") > margin_thresh))
            .then((pl.col("_margin") - margin_thresh) * float(weight))
            .otherwise(0.0)
        )
    else:
        raise ValueError(f"Unknown margin_mode: {margin_mode!r}")

    return bag_stats.select(
        pl.col("bag_id").cast(pl.Int64),
        pl.col(id_col),
        boost_expr.alias("_boost"),
    )
