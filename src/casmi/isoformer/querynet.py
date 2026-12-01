"""Test-Time Pure-Physics Query-to-Query Molecular Networking (`QueryNet v1`).

Zero-parameter, zero-RDKit test-time belief propagation across queries in an evaluation or
serving batch using:
  1. Frozen `C1NeuralMatcher v3` (`runs/c1_matcher/v3/best.pt`) for physics-verified
     Type A (same-precursor replicate) and Type B (shifted chemical-transform) edges.
  2. Strict Type B diagnostic peak gates (`mod_cos >= 0.70`, `n_matched >= 6`,
     `>= 3` matched peaks with `m/z > 120 Da`, and `>= 2` shifted matched peaks with
     `|mz_j - mz_i - Δpmz| <= 0.01 Da`) to reject timsTOF / `e180` false edges.
  3. Zero-parameter transform-consistent belief propagation with cached `morgan2-2048`
     uint64 popcount Tanimoto (`K(c_i, c_j; ΔF) = 1[F(c_j) - F(c_i) == ΔF] * max(0, Tan - 0.50)`),
     strictly zero-sum per query so false edges (`K == 0`) collapse identically to `0.0`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit, prange

from casmi.cache import FingerprintCache
from casmi.chem import (
    ELEMENT_INDEX,
    ELEMENTS,
    _morgan_bits_chunk,
    formula_mass,
    formula_vector,
    pack_morgan,
    parse_formula,
)
from casmi.isoformer.c1_matcher import (
    DEFAULT_M_MAX,
    DEFAULT_T_MAX,
    PAIR_CTX_DIM,
    PEAK_FEAT_DIM,
    ZERO_MATCH_FLOOR,
    C1MatcherConfig,
    C1NeuralMatcher,
    _clean_top_peaks,
    _match_shifted_two_pointer,
    build_adduct_carrier_table,
    extract_scan_pair_features,
    pre_rank_score,
    scalar_ce_from_store,
)
from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity

# 12 canonical biochemical / MS/MS transforms (mutually non-overlapping at ±0.015 Da)
CHEMICAL_TRANSFORMS: tuple[tuple[str, str], ...] = (
    ("H2", "H2"),
    ("CH2", "CH2"),
    ("O", "O"),
    ("H2O", "H2O"),
    ("CO", "CO"),
    ("C2H4", "C2H4"),
    ("CH2O", "CH2O"),
    ("C2H2O", "C2H2O"),
    ("C3H6", "C3H6"),
    ("deoxyhex", "C6H10O4"),
    ("hexose", "C6H10O5"),
    ("glucuron", "C6H8O6"),
)

N_ELEMENTS = len(ELEMENTS)


def build_transform_tables() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return `(names, masses_da, delta_vecs)` for the 12 chemical transforms."""
    names: list[str] = []
    masses = np.zeros(len(CHEMICAL_TRANSFORMS), dtype=np.float64)
    vecs = np.zeros((len(CHEMICAL_TRANSFORMS), N_ELEMENTS), dtype=np.int16)
    for idx, (name, form) in enumerate(CHEMICAL_TRANSFORMS):
        counts = parse_formula(form)
        names.append(name)
        masses[idx] = float(formula_mass(counts))
        vecs[idx] = formula_vector(counts).astype(np.int16)
    return names, masses, vecs


TRANSFORM_NAMES, TRANSFORM_MASSES, TRANSFORM_VECS = build_transform_tables()


@dataclass
class QueryNetConfig:
    """Physics-verified edge construction and zero-parameter BP hyperparameters."""

    # Type A (same-precursor / replicate) gates
    type_a_pmz_tol_da: float = 0.02
    type_a_prob_min: float = 0.85
    type_a_min_matched: int = 6

    # Type B (shifted chemical-transform) gates
    type_b_pmz_tol_da: float = 0.015
    type_b_mod_cos_min: float = 0.70
    type_b_min_matched: int = 6
    type_b_high_mz_thresh: float = 120.0
    type_b_min_high_mz: int = 3
    type_b_shift_tol_da: float = 0.010
    type_b_min_shifted: int = 2
    type_b_direct_tol_da: float = 0.015
    type_b_direct_tol_ppm: float = 15.0
    type_b_c1_floor: float = 0.60
    type_b_c1_scale: float = 0.40

    # Peak cleaning & C1 scoring
    k_peaks: int = 64
    min_rel_int: float = 0.002
    m_max: int = DEFAULT_M_MAX

    # Belief propagation (zero-parameter pure physics)
    temperature: float = 1.5
    top_k_msg: int = 16
    tanimoto_floor: float = 0.50
    gamma: float = 6.0
    eps_0: float = 1e-3
    beta: float = 1.0
    alpha: float = 0.35


@dataclass
class QueryNetwork:
    """Directed physics-verified query-to-query molecular network."""

    bag_ids: np.ndarray  # (Q,) int64
    edges_a: pl.DataFrame  # src_idx, dst_idx, src_bag, dst_bag, weight, p_c1, max_n_matched
    edges_b: pl.DataFrame  # src_idx, dst_idx, src_bag, dst_bag, transform_id, transform, sign, weight, p_c1_shift, mod_cos, max_n_matched, max_n_high_mz, max_n_shifted
    stats: dict = field(default_factory=dict)


def load_c1_matcher(ckpt_path: Path, device: torch.device) -> C1NeuralMatcher:
    """Load frozen `C1NeuralMatcher` checkpoint (`runs/c1_matcher/v3/best.pt`)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = C1MatcherConfig(**ckpt["cfg"])
    model = C1NeuralMatcher(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return model


def parse_formula_vectors(formulas: list[str | None] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parse chemical formula strings into `(vecs: (N, 16) int16, valid: (N,) bool)` with ZERO RDKit."""
    n = len(formulas)
    vecs = np.zeros((n, N_ELEMENTS), dtype=np.int16)
    valid = np.zeros(n, dtype=np.bool_)
    cache: dict[str, tuple[np.ndarray | None, bool]] = {}
    for i, f_raw in enumerate(formulas):
        if f_raw is None:
            continue
        f = str(f_raw).strip()
        if not f:
            continue
        hit = cache.get(f)
        if hit is None:
            try:
                counts = parse_formula(f)
                if counts and all(e in ELEMENT_INDEX for e in counts):
                    v = formula_vector(counts).astype(np.int16)
                    hit = (v, True)
                else:
                    hit = (None, False)
            except Exception:
                hit = (None, False)
            cache[f] = hit
        if hit[1] and hit[0] is not None:
            vecs[i] = hit[0]
            valid[i] = True
    return vecs, valid


def load_morgan_fps_for_smiles(
    smiles: list[str | None] | np.ndarray,
    morgan_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached Morgan2-2048 packed uint64 `(N, 32)` + popcount `(N,)` with ZERO RDKit."""
    n = len(smiles)
    fp = np.zeros((n, 32), dtype=np.uint64)
    pop = np.zeros(n, dtype=np.int32)
    if n == 0 or not morgan_root.exists():
        return fp, pop

    uniq_smi = list(dict.fromkeys(str(s) for s in smiles if s is not None and str(s)))
    if not uniq_smi:
        return fp, pop

    mc = FingerprintCache(morgan_root, _morgan_bits_chunk, val_dtype=None)
    found = mc.found(pl.Series("smiles", uniq_smi, dtype=pl.String))
    if found.is_empty():
        return fp, pop

    idx_arr, _, off_arr = mc.arrays()
    rows = found["row"].to_numpy().astype(np.int64)
    u_smi = found["smiles"].to_list()
    n_u = len(rows)
    u_fp = np.zeros((n_u, 32), dtype=np.uint64)
    u_pop = (off_arr[rows + 1] - off_arr[rows]).astype(np.int32)
    chunk = 32768
    for c0 in range(0, n_u, chunk):
        c1 = min(c0 + chunk, n_u)
        u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, rows[c0:c1])

    smi_to_u = {s: i for i, s in enumerate(u_smi)}
    for i, s_raw in enumerate(smiles):
        if s_raw is None:
            continue
        ui = smi_to_u.get(str(s_raw))
        if ui is not None:
            fp[i] = u_fp[ui]
            pop[i] = u_pop[ui]
    return fp, pop


@njit(cache=True)
def _popcnt64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _tanimoto_u64(fp_a: np.ndarray, pop_a: int, fp_b: np.ndarray, pop_b: int) -> float:
    if pop_a <= 0 or pop_b <= 0:
        return 0.0
    inter = 0
    for w in range(32):
        inter += _popcnt64(fp_a[w] & fp_b[w])
    denom = pop_a + pop_b - inter
    if denom <= 0:
        return 0.0
    return float(inter) / float(denom)


@njit(parallel=True, cache=True)
def _eval_type_b_scan_pairs_kernel(
    sa: np.ndarray,
    sb: np.ndarray,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    off_all: np.ndarray,
    prec_all: np.ndarray,
    k_peaks: int,
    min_rel: float,
    direct_tol_da: float,
    direct_tol_ppm: float,
    shift_tol_da: float,
    high_mz_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numba parallel Type B physics gate: greedy 1-to-1 modified cosine + diagnostic peak counts."""
    n = len(sa)
    out_cos = np.zeros(n, dtype=np.float32)
    out_nm = np.zeros(n, dtype=np.int32)
    out_nhigh = np.zeros(n, dtype=np.int32)
    out_nshift = np.zeros(n, dtype=np.int32)

    for t in prange(n):
        a = sa[t]
        b = sb[t]
        pa = float(prec_all[a])
        pb = float(prec_all[b])
        dpmz = pb - pa

        am, ai, _, a_sum = _clean_top_peaks(
            mz_all[off_all[a] : off_all[a + 1]],
            in_all[off_all[a] : off_all[a + 1]],
            pa,
            k_peaks,
            min_rel,
        )
        bm, bi, _, b_sum = _clean_top_peaks(
            mz_all[off_all[b] : off_all[b + 1]],
            in_all[off_all[b] : off_all[b + 1]],
            pb,
            k_peaks,
            min_rel,
        )
        na = len(am)
        nb = len(bm)
        if na == 0 or nb == 0 or a_sum <= 0.0 or b_sum <= 0.0:
            continue

        # Collect candidate peak pairs (direct + shifted)
        max_cand = na * 4 + 16
        c_pa = np.empty(max_cand, dtype=np.int32)
        c_pb = np.empty(max_cand, dtype=np.int32)
        c_sc = np.empty(max_cand, dtype=np.float64)
        c_sh = np.empty(max_cand, dtype=np.uint8)
        nc = 0

        # Direct matches: |bm[q] - am[p]| <= tol
        left_d = 0
        for p in range(na):
            tol_d = max(direct_tol_da, direct_tol_ppm * 1e-6 * max(am[p], 100.0))
            while left_d < nb and bm[left_d] < am[p] - tol_d:
                left_d += 1
            q = left_d
            while q < nb and bm[q] <= am[p] + tol_d:
                if nc < max_cand:
                    c_pa[nc] = p
                    c_pb[nc] = q
                    c_sc[nc] = math.sqrt(ai[p] * bi[q])
                    c_sh[nc] = 0
                    nc += 1
                q += 1

        # Shifted matches: |(bm[q] - am[p]) - dpmz| <= shift_tol_da
        left_s = 0
        for p in range(na):
            target = am[p] + dpmz
            while left_s < nb and bm[left_s] < target - shift_tol_da:
                left_s += 1
            q = left_s
            while q < nb and bm[q] <= target + shift_tol_da:
                if nc < max_cand:
                    c_pa[nc] = p
                    c_pb[nc] = q
                    c_sc[nc] = math.sqrt(ai[p] * bi[q])
                    c_sh[nc] = 1
                    nc += 1
                q += 1

        if nc == 0:
            continue

        order = np.argsort(-c_sc[:nc])
        used_a = np.zeros(na, dtype=np.uint8)
        used_b = np.zeros(nb, dtype=np.uint8)
        dot = 0.0
        nm = 0
        nhigh = 0
        nshift = 0
        for u in range(nc):
            idx = order[u]
            p = c_pa[idx]
            q = c_pb[idx]
            if used_a[p] == 0 and used_b[q] == 0:
                used_a[p] = 1
                used_b[q] = 1
                dot += c_sc[idx]
                nm += 1
                if am[p] > high_mz_thresh and bm[q] > high_mz_thresh:
                    nhigh += 1
                if c_sh[idx] == 1:
                    nshift += 1

        out_cos[t] = min(1.0, dot / math.sqrt(a_sum * b_sum))
        out_nm[t] = nm
        out_nhigh[t] = nhigh
        out_nshift[t] = nshift

    return out_cos, out_nm, out_nhigh, out_nshift


@njit(parallel=True, cache=True)
def _extract_shifted_pair_features_kernel(
    qa: np.ndarray,
    rb: np.ndarray,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    off_all: np.ndarray,
    prec_all: np.ndarray,
    ce_all: np.ndarray,
    ad_all: np.ndarray,
    car_all: np.ndarray,
    pol_all: np.ndarray,
    t_max: int = DEFAULT_T_MAX,
    k_peaks: int = 64,
    tol_da: float = 0.030,
    tol_ppm: float = 25.0,
    shift_align_da: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `C1NeuralMatcher` features for shifted pairs `(S_a, S_b^{shifted})` without copying the store.

    For each peak in `S_b` that matches `S_a` at the shifted coordinate (`mz_b - (prec_b - prec_a)`)
    within `shift_align_da` and does NOT match directly within `shift_align_da`, shifts its m/z by
    `-(prec_b - prec_a)` and sets `pr_shifted = prec_a`. Unmatched peaks stay untouched so
    `C1NeuralMatcher`'s unmatched-peak negative evidence is fully preserved.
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
        pq = float(prec_all[a])
        pr_orig = float(prec_all[b])
        shift = pr_orig - pq  # shift b down by `shift` so pr_shifted == pq

        aq = int(ad_all[a])
        ar = int(ad_all[b])
        cq = car_all[aq] if 0 <= aq < len(car_all) else np.nan
        cr = car_all[ar] if 0 <= ar < len(car_all) else np.nan
        pq_pol = int(pol_all[aq]) if 0 <= aq < len(pol_all) else 0
        pr_pol = int(pol_all[ar]) if 0 <= ar < len(pol_all) else 0

        has_carrier = np.isfinite(cq) and np.isfinite(cr)
        delta_carrier = (cq - cr) if has_carrier else 0.0
        same_adduct = 1.0 if (has_carrier and abs(delta_carrier) < 1e-4 and pq_pol == pr_pol and pq_pol != 0) else 0.0
        same_pol = 1.0 if (pq_pol != 0 and pq_pol == pr_pol) else 0.0

        ceq = float(ce_all[a])
        cer = float(ce_all[b])
        ce_known = 1.0 if (np.isfinite(ceq) and np.isfinite(cer) and ceq > 0.0 and cer > 0.0) else 0.0
        ce_diff = min(abs(ceq - cer) / 50.0, 2.0) if ce_known > 0.5 else 0.0

        pair_ctx[t, 19] = ce_diff
        pair_ctx[t, 20] = ce_known
        pair_ctx[t, 21] = same_adduct
        pair_ctx[t, 22] = same_pol
        pair_ctx[t, 23] = 0.0  # Δpmz factored out by chemical transform
        pair_ctx[t, 24] = 1.0
        pair_ctx[t, 25] = 1.0
        pair_ctx[t, 26] = 0.0
        pair_ctx[t, 27] = 1.0

        qm, qi, qrk, q_sum = _clean_top_peaks(
            mz_all[off_all[a] : off_all[a + 1]],
            in_all[off_all[a] : off_all[a + 1]],
            pq,
            k_peaks,
            0.002,
        )
        rm_raw, ri_raw, rrk_raw, r_sum = _clean_top_peaks(
            mz_all[off_all[b] : off_all[b + 1]],
            in_all[off_all[b] : off_all[b + 1]],
            pr_orig,
            k_peaks,
            0.002,
        )
        nq = len(qm)
        nr = len(rm_raw)
        pair_ctx[t, 13] = math.log1p(nq) / 4.0
        pair_ctx[t, 14] = math.log1p(nr) / 4.0
        if nq == 0 or nr == 0 or q_sum <= 0.0 or r_sum <= 0.0:
            continue

        # Construct shifted reference spectrum S_b^{shifted}: shift peaks that match at -shift and not directly
        rm_sh = rm_raw.copy()
        for j in range(nr):
            mz_b = rm_raw[j]
            # Check if mz_b matches any peak in qm directly
            has_dir = False
            for i in range(nq):
                if abs(qm[i] - mz_b) <= shift_align_da:
                    has_dir = True
                    break
            if not has_dir:
                mz_cand = mz_b - shift
                if mz_cand > 10.0:
                    for i in range(nq):
                        if abs(qm[i] - mz_cand) <= shift_align_da:
                            rm_sh[j] = mz_cand
                            break

        order_r = np.argsort(rm_sh)
        rm = np.empty(nr, dtype=np.float64)
        ri = np.empty(nr, dtype=np.float64)
        rrk = np.empty(nr, dtype=np.int32)
        for u in range(nr):
            idx = order_r[u]
            rm[u] = rm_sh[idx]
            ri[u] = ri_raw[idx]
            rrk[u] = rrk_raw[idx]

        # Entropy similarities on (S_a, S_b^{shifted})
        pair_ctx[t, 0] = entropy_similarity(qm, qi, rm, ri, 0.01, 10.0, 1e9)
        pair_ctx[t, 1] = entropy_similarity(qm, qi, rm, ri, 0.03, 25.0, 1e9)

        # Direct alignment on shifted spectrum (pr_shifted == pq, so nl_shift == 0)
        j_dir, da_dir = _match_shifted_two_pointer(qm, rm, ri, 0.0, tol_da, tol_ppm)
        denom = math.sqrt(q_sum * r_sum)
        used_q_any = np.zeros(nq, dtype=np.uint8)
        used_r_any = np.zeros(nr, dtype=np.uint8)

        dot_dir = 0.0
        matched_q_int = 0.0
        n_any = 0
        top5_q_hit = 0
        top5_q_tot = min(5, nq)

        tok_score = np.empty(nq, dtype=np.float64)
        tok_q = np.empty(nq, dtype=np.int32)
        tok_r = np.empty(nq, dtype=np.int32)
        tok_da = np.empty(nq, dtype=np.float64)
        n_tok = 0
        ppm_signed = np.empty(nq, dtype=np.float64)
        ppm_abs = np.empty(nq, dtype=np.float64)

        for i in range(nq):
            jd = j_dir[i]
            if jd >= 0:
                sq = math.sqrt(qi[i])
                used_q_any[i] = 1
                n_any += 1
                matched_q_int += qi[i]
                if qrk[i] < 5:
                    top5_q_hit += 1
                if used_r_any[jd] == 0:
                    used_r_any[jd] = 1
                    dot_dir += sq * math.sqrt(ri[jd])
                ppm = da_dir[i] / max(qm[i], 100.0) * 1e6
                ppm_signed[n_tok] = ppm
                ppm_abs[n_tok] = abs(ppm)
                tok_score[n_tok] = math.sqrt(qi[i] * ri[jd]) / (1.0 + abs(da_dir[i]) / 0.005)
                tok_q[n_tok] = i
                tok_r[n_tok] = jd
                tok_da[n_tok] = da_dir[i]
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

        cos_v = min(dot_dir / denom, 1.0)
        pair_ctx[t, 2] = cos_v
        pair_ctx[t, 3] = cos_v
        pair_ctx[t, 4] = cos_v
        pair_ctx[t, 5] = 0.0
        pair_ctx[t, 6] = min(matched_q_int / q_sum, 1.0)
        pair_ctx[t, 7] = min(matched_r_int / r_sum, 1.0)
        pair_ctx[t, 8] = float(n_any) / float(nq)
        pair_ctx[t, 9] = float(n_r_matched) / float(nr)
        pair_ctx[t, 10] = math.log1p(n_any) / 4.0
        pair_ctx[t, 11] = math.log1p(n_any) / 4.0
        pair_ctx[t, 12] = math.log1p(n_any) / 4.0
        pair_ctx[t, 15] = float(top5_q_hit) / float(max(1, top5_q_tot))
        pair_ctx[t, 16] = float(top5_r_hit) / float(max(1, top5_r_tot))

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
            peak_feats[t, u, 9] = 1.0
            peak_feats[t, u, 10] = 1.0
            peak_feats[t, u, 11] = 0.0
            peak_feats[t, u, 12] = min(float(qrk[qi_idx]) / 16.0, 2.0)
            peak_feats[t, u, 13] = min(float(rrk[ri_idx]) / 16.0, 2.0)

    return peak_feats, peak_mask, pair_ctx, n_matched_out


@torch.no_grad()
def _score_bag_scan_pairs_c1(
    bag_pair_keys: np.ndarray,  # (P, 2) int64 (bag_a, bag_b)
    sa: np.ndarray,
    sb: np.ndarray,
    peak_feats: np.ndarray,
    peak_mask: np.ndarray,
    pair_ctx: np.ndarray,
    n_matched: np.ndarray,
    model: C1NeuralMatcher,
    device: torch.device,
    *,
    m_max: int = DEFAULT_M_MAX,
    pair_batch_size: int = 4096,
    bag_batch_size: int = 2048,
    use_fp16: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode `(sa, sb)` scan pairs and pool into per-`(bag_a, bag_b)` `(u_a, u_b, c1_prob, max_n_matched)`."""
    n_pairs = len(sa)
    if n_pairs == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
        )

    pre_rank = pre_rank_score(pair_ctx)
    all_same_add = (pair_ctx[:, 21] > 0.5).astype(np.bool_)
    all_same_pol = (pair_ctx[:, 22] > 0.5).astype(np.bool_)

    d = model.cfg.d_model
    all_emb = np.empty((n_pairs, d), dtype=np.float32)
    all_logit = np.empty(n_pairs, dtype=np.float32)

    model.eval()
    amp = bool(use_fp16 and device.type == "cuda")
    for i0 in range(0, n_pairs, pair_batch_size):
        i1 = min(i0 + pair_batch_size, n_pairs)
        pf_t = torch.from_numpy(peak_feats[i0:i1]).to(device, non_blocking=True)
        pm_t = torch.from_numpy(peak_mask[i0:i1]).to(device, non_blocking=True)
        pc_t = torch.from_numpy(pair_ctx[i0:i1]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            emb_t, log_t = model.encode_scan_pairs(pf_t, pm_t, pc_t)
        all_emb[i0:i1] = emb_t.float().cpu().numpy()
        all_logit[i0:i1] = log_t.float().cpu().numpy()

    df = pl.DataFrame(
        {
            "ba": bag_pair_keys[:, 0],
            "bb": bag_pair_keys[:, 1],
            "_pid": np.arange(n_pairs, dtype=np.int64),
            "_pre": pre_rank,
            "_nm": n_matched,
            "_same_pol": all_same_pol,
            "_same_add": all_same_add,
        }
    )
    grouped = (
        df.sort(["ba", "bb", "_pre", "_pid"], descending=[False, False, True, False])
        .group_by("ba", "bb", maintain_order=True)
        .agg(
            pl.col("_pid").head(m_max).alias("_pids"),
            pl.col("_nm").max().alias("_max_nm"),
            (pl.col("_nm") >= 2).mean().cast(pl.Float32).alias("_mf"),
            ((pl.col("_nm") >= 2) & pl.col("_same_pol")).sum().alias("_pol_hit"),
            pl.col("_same_pol").sum().alias("_pol_tot"),
            ((pl.col("_nm") >= 2) & pl.col("_same_add")).sum().alias("_add_hit"),
            pl.col("_same_add").sum().alias("_add_tot"),
        )
        .with_columns(
            pl.when(pl.col("_pol_tot") > 0)
            .then(pl.col("_pol_hit") / pl.col("_pol_tot"))
            .otherwise(pl.col("_mf"))
            .cast(pl.Float32)
            .alias("_pol_mf"),
        )
        .with_columns(
            pl.when(pl.col("_add_tot") > 0)
            .then(pl.col("_add_hit") / pl.col("_add_tot"))
            .otherwise(pl.col("_pol_mf"))
            .cast(pl.Float32)
            .alias("_add_mf"),
        )
    )

    n_bags = grouped.height
    pids_list = grouped["_pids"].to_list()
    max_nm = grouped["_max_nm"].to_numpy().astype(np.int32)
    pol_mf = grouped["_pol_mf"].to_numpy().astype(np.float32)
    add_mf = grouped["_add_mf"].to_numpy().astype(np.float32)
    bag_probs = np.empty(n_bags, dtype=np.float32)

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
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
            bl, _ = model.pool_bags(
                torch.from_numpy(emb_b).to(device, non_blocking=True),
                torch.from_numpy(log_b).to(device, non_blocking=True),
                torch.from_numpy(msk_b).to(device, non_blocking=True),
                has_any_peak_match=torch.from_numpy(max_nm[b0:b1] > 0).to(device, non_blocking=True),
                compat_pol_match_frac=torch.from_numpy(pol_mf[b0:b1]).to(device, non_blocking=True),
                compat_add_match_frac=torch.from_numpy(add_mf[b0:b1]).to(device, non_blocking=True),
                same_pol_mask=torch.from_numpy(sp_b).to(device, non_blocking=True),
            )
            bp = model.calibrated_prob(bl)
        bag_probs[b0:b1] = bp.float().cpu().numpy()

    return (
        grouped["ba"].to_numpy().astype(np.int64),
        grouped["bb"].to_numpy().astype(np.int64),
        bag_probs,
        max_nm,
    )


def build_query_network(
    bag_ids: np.ndarray,
    bag_spectra: list[np.ndarray],
    store: SpectrumStore,
    model: C1NeuralMatcher,
    device: torch.device,
    cfg: QueryNetConfig | None = None,
) -> QueryNetwork:
    """Construct physics-verified Type A (replicate) and Type B (chemical-transform) query network."""
    cfg = cfg or QueryNetConfig()
    t0 = time.monotonic()

    bag_ids_arr = np.asarray(bag_ids, dtype=np.int64)
    n_q = len(bag_ids_arr)
    prec_all = np.asarray(store.precursor_mz, dtype=np.float64)
    ad_all = np.asarray(store.adduct_id, dtype=np.int16)
    car_all, pol_all = build_adduct_carrier_table(store.adducts.names)
    ce_all = scalar_ce_from_store(store)
    mz_all = np.asarray(store.mz, dtype=np.float32)
    in_all = np.asarray(store.intensity, dtype=np.float32)
    off_all = np.asarray(store.peak_off, dtype=np.int64)

    # Flatten query scans by adduct_id for O(Q^2) precursor-sorted two-pointer pre-filtering
    scan_rows_l: list[int] = []
    bag_idx_l: list[int] = []
    for qi, sp in enumerate(bag_spectra):
        for s in sp:
            si = int(s)
            if 0 <= si < len(prec_all) and np.isfinite(prec_all[si]) and prec_all[si] > 20.0:
                ad = int(ad_all[si])
                if 0 <= ad < len(pol_all) and pol_all[ad] != 0:
                    scan_rows_l.append(si)
                    bag_idx_l.append(qi)

    scan_rows = np.asarray(scan_rows_l, dtype=np.int64)
    bag_idxs = np.asarray(bag_idx_l, dtype=np.int64)
    scan_pmz = prec_all[scan_rows] if len(scan_rows) else np.empty(0, dtype=np.float64)
    scan_ad = ad_all[scan_rows] if len(scan_rows) else np.empty(0, dtype=np.int16)

    # Pre-filter Type A (same adduct, |Δpmz| <= type_a_pmz_tol_da) and Type B (same adduct, |Δpmz - dM| <= tol)
    type_a_sa: list[np.ndarray] = []
    type_a_sb: list[np.ndarray] = []
    type_a_ba: list[np.ndarray] = []
    type_a_bb: list[np.ndarray] = []

    type_b_sa: list[np.ndarray] = []
    type_b_sb: list[np.ndarray] = []
    type_b_ba: list[np.ndarray] = []
    type_b_bb: list[np.ndarray] = []
    type_b_tid: list[np.ndarray] = []

    uniq_ads = np.unique(scan_ad)
    for ad in uniq_ads:
        mask = scan_ad == ad
        idx_ad = np.nonzero(mask)[0]
        if len(idx_ad) < 2:
            continue
        pmz_ad = scan_pmz[idx_ad]
        ord_p = np.argsort(pmz_ad, kind="mergesort")
        pmz_s = pmz_ad[ord_p]
        sr_s = scan_rows[idx_ad[ord_p]]
        bi_s = bag_idxs[idx_ad[ord_p]]
        m = len(pmz_s)

        # Type A two-pointer: pmz_s[j] - pmz_s[i] <= tol
        right = np.searchsorted(pmz_s, pmz_s + cfg.type_a_pmz_tol_da, side="right")
        aa_s, ab_s, aa_b, ab_b = [], [], [], []
        for i in range(m):
            r = int(right[i])
            bi_i = int(bi_s[i])
            sr_i = int(sr_s[i])
            for j in range(i + 1, r):
                bi_j = int(bi_s[j])
                if bi_i != bi_j:
                    if bi_i < bi_j:
                        aa_s.append(sr_i)
                        ab_s.append(int(sr_s[j]))
                        aa_b.append(bi_i)
                        ab_b.append(bi_j)
                    else:
                        aa_s.append(int(sr_s[j]))
                        ab_s.append(sr_i)
                        aa_b.append(bi_j)
                        ab_b.append(bi_i)
        if aa_s:
            type_a_sa.append(np.asarray(aa_s, dtype=np.int64))
            type_a_sb.append(np.asarray(ab_s, dtype=np.int64))
            type_a_ba.append(np.asarray(aa_b, dtype=np.int64))
            type_a_bb.append(np.asarray(ab_b, dtype=np.int64))

        # Type B two-pointer per transform: pmz_s[j] - pmz_s[i] in [dM - tol, dM + tol]
        for tid, dm in enumerate(TRANSFORM_MASSES):
            lo = np.searchsorted(pmz_s, pmz_s + (dm - cfg.type_b_pmz_tol_da), side="left")
            hi = np.searchsorted(pmz_s, pmz_s + (dm + cfg.type_b_pmz_tol_da), side="right")
            cnt = int(np.sum(hi - lo))
            if cnt == 0:
                continue
            bsa, bsb, bba, bbb = [], [], [], []
            for i in range(m):
                l_i = int(lo[i])
                h_i = int(hi[i])
                if h_i <= l_i:
                    continue
                bi_i = int(bi_s[i])
                sr_i = int(sr_s[i])
                for j in range(l_i, h_i):
                    bi_j = int(bi_s[j])
                    if bi_i != bi_j:
                        bsa.append(sr_i)
                        bsb.append(int(sr_s[j]))
                        bba.append(bi_i)
                        bbb.append(bi_j)
            if bsa:
                type_b_sa.append(np.asarray(bsa, dtype=np.int64))
                type_b_sb.append(np.asarray(bsb, dtype=np.int64))
                type_b_ba.append(np.asarray(bba, dtype=np.int64))
                type_b_bb.append(np.asarray(bbb, dtype=np.int64))
                type_b_tid.append(np.full(len(bsa), tid, dtype=np.int32))

    t_prefilter = time.monotonic() - t0

    # --- Score Type A candidates with frozen C1NeuralMatcher v3 ---
    t_a0 = time.monotonic()
    edges_a_schema = {
        "src_idx": pl.Int64,
        "dst_idx": pl.Int64,
        "src_bag": pl.Int64,
        "dst_bag": pl.Int64,
        "weight": pl.Float32,
        "p_c1": pl.Float32,
        "max_n_matched": pl.Int32,
    }
    n_type_a_cand_pairs = 0
    if type_a_sa:
        ta_sa = np.concatenate(type_a_sa)
        ta_sb = np.concatenate(type_a_sb)
        ta_ba = np.concatenate(type_a_ba)
        ta_bb = np.concatenate(type_a_bb)
        # Deduplicate scan pairs
        ta_df = pl.DataFrame({"ba": ta_ba, "bb": ta_bb, "sa": ta_sa, "sb": ta_sb}).unique()
        n_type_a_cand_pairs = ta_df.height
        ta_sa = ta_df["sa"].to_numpy().astype(np.int64)
        ta_sb = ta_df["sb"].to_numpy().astype(np.int64)
        ta_keys = np.column_stack([ta_df["ba"].to_numpy().astype(np.int64), ta_df["bb"].to_numpy().astype(np.int64)])

        pf_a, pm_a, pc_a, nm_a = extract_scan_pair_features(ta_sa, ta_sb, store, store, t_max=model.cfg.t_max)
        u_ba, u_bb, p_c1_a, max_nm_a = _score_bag_scan_pairs_c1(
            ta_keys, ta_sa, ta_sb, pf_a, pm_a, pc_a, nm_a, model, device, m_max=cfg.m_max
        )
        keep_a = (p_c1_a >= cfg.type_a_prob_min) & (max_nm_a >= cfg.type_a_min_matched)
        if np.any(keep_a):
            ka_i = u_ba[keep_a]
            ka_j = u_bb[keep_a]
            ka_p = p_c1_a[keep_a]
            ka_nm = max_nm_a[keep_a]
            # Symmetric directed edges (i -> j) and (j -> i)
            src = np.concatenate([ka_i, ka_j])
            dst = np.concatenate([ka_j, ka_i])
            w = np.concatenate([ka_p, ka_p]).astype(np.float32)
            nm_d = np.concatenate([ka_nm, ka_nm]).astype(np.int32)
            edges_a = pl.DataFrame(
                {
                    "src_idx": src,
                    "dst_idx": dst,
                    "src_bag": bag_ids_arr[src],
                    "dst_bag": bag_ids_arr[dst],
                    "weight": w,
                    "p_c1": w,
                    "max_n_matched": nm_d,
                },
                schema=edges_a_schema,
            )
        else:
            edges_a = pl.DataFrame(schema=edges_a_schema)
    else:
        edges_a = pl.DataFrame(schema=edges_a_schema)
    t_type_a = time.monotonic() - t_a0

    # --- Physics-gate & score Type B candidates ---
    t_b0 = time.monotonic()
    edges_b_schema = {
        "src_idx": pl.Int64,
        "dst_idx": pl.Int64,
        "src_bag": pl.Int64,
        "dst_bag": pl.Int64,
        "transform_id": pl.Int32,
        "transform": pl.String,
        "sign": pl.Int8,
        "weight": pl.Float32,
        "p_c1_shift": pl.Float32,
        "mod_cos": pl.Float32,
        "max_n_matched": pl.Int32,
        "max_n_high_mz": pl.Int32,
        "max_n_shifted": pl.Int32,
    }
    n_type_b_cand_pairs = 0
    n_type_b_gate_pass = 0
    if type_b_sa:
        tb_sa = np.concatenate(type_b_sa)
        tb_sb = np.concatenate(type_b_sb)
        tb_ba = np.concatenate(type_b_ba)
        tb_bb = np.concatenate(type_b_bb)
        tb_tid = np.concatenate(type_b_tid)
        tb_df = pl.DataFrame({"ba": tb_ba, "bb": tb_bb, "tid": tb_tid, "sa": tb_sa, "sb": tb_sb}).unique()
        n_type_b_cand_pairs = tb_df.height

        sa_arr = tb_df["sa"].to_numpy().astype(np.int64)
        sb_arr = tb_df["sb"].to_numpy().astype(np.int64)
        mod_cos, nm_b, nhigh_b, nshift_b = _eval_type_b_scan_pairs_kernel(
            sa_arr,
            sb_arr,
            mz_all,
            in_all,
            off_all,
            prec_all,
            cfg.k_peaks,
            cfg.min_rel_int,
            cfg.type_b_direct_tol_da,
            cfg.type_b_direct_tol_ppm,
            cfg.type_b_shift_tol_da,
            cfg.type_b_high_mz_thresh,
        )
        gate_ok = (
            (mod_cos >= cfg.type_b_mod_cos_min)
            & (nm_b >= cfg.type_b_min_matched)
            & (nhigh_b >= cfg.type_b_min_high_mz)
            & (nshift_b >= cfg.type_b_min_shifted)
        )
        n_type_b_gate_pass = int(np.sum(gate_ok))
        if n_type_b_gate_pass > 0:
            pass_df = tb_df.filter(pl.Series(gate_ok)).with_columns(
                pl.Series("_cos", mod_cos[gate_ok]),
                pl.Series("_nm", nm_b[gate_ok]),
                pl.Series("_nhigh", nhigh_b[gate_ok]),
                pl.Series("_nshift", nshift_b[gate_ok]),
            )
            # Group key encodes (ba, bb, tid) via unique integer id for _score_bag_scan_pairs_c1
            edge_ids = (
                pass_df.select("ba", "bb", "tid")
                .unique(maintain_order=True)
                .with_row_index("_eid")
            )
            pass_df = pass_df.join(edge_ids, on=["ba", "bb", "tid"], how="left")
            p_sa = pass_df["sa"].to_numpy().astype(np.int64)
            p_sb = pass_df["sb"].to_numpy().astype(np.int64)
            p_eid = pass_df["_eid"].to_numpy().astype(np.int64)
            eid_keys = np.column_stack([p_eid, np.zeros_like(p_eid)])

            # Score both directions (a, b_shifted) and (b, a_shifted) for exact symmetry
            pf_f, pm_f, pc_f, nm_f = _extract_shifted_pair_features_kernel(
                p_sa, p_sb, mz_all, in_all, off_all, prec_all, ce_all, ad_all, car_all, pol_all,
                t_max=model.cfg.t_max, k_peaks=cfg.k_peaks,
            )
            u_eid_f, _, p_fwd, _ = _score_bag_scan_pairs_c1(
                eid_keys, p_sa, p_sb, pf_f, pm_f, pc_f, nm_f, model, device, m_max=cfg.m_max
            )
            pf_r, pm_r, pc_r, nm_r = _extract_shifted_pair_features_kernel(
                p_sb, p_sa, mz_all, in_all, off_all, prec_all, ce_all, ad_all, car_all, pol_all,
                t_max=model.cfg.t_max, k_peaks=cfg.k_peaks,
            )
            u_eid_r, _, p_rev, _ = _score_bag_scan_pairs_c1(
                eid_keys, p_sb, p_sa, pf_r, pm_r, pc_r, nm_r, model, device, m_max=cfg.m_max
            )

            # Align forward and reverse probabilities by _eid
            p_map_f = {int(e): float(p) for e, p in zip(u_eid_f, p_fwd, strict=True)}
            p_map_r = {int(e): float(p) for e, p in zip(u_eid_r, p_rev, strict=True)}
            edge_agg = (
                pass_df.group_by("_eid", "ba", "bb", "tid", maintain_order=True)
                .agg(
                    pl.col("_cos").max().alias("mod_cos"),
                    pl.col("_nm").max().alias("max_n_matched"),
                    pl.col("_nhigh").max().alias("max_n_high_mz"),
                    pl.col("_nshift").max().alias("max_n_shifted"),
                )
            )
            eids_u = edge_agg["_eid"].to_numpy()
            p_sym = np.array(
                [0.5 * (p_map_f.get(int(e), 0.0) + p_map_r.get(int(e), 0.0)) for e in eids_u],
                dtype=np.float32,
            )
            w_sym = np.clip(
                (p_sym - cfg.type_b_c1_floor) / max(cfg.type_b_c1_scale, 1e-6),
                0.0,
                1.0,
            ).astype(np.float32)

            keep_b = w_sym > 0.0
            if np.any(keep_b):
                kb_df = edge_agg.filter(pl.Series(keep_b)).with_columns(
                    pl.Series("p_c1_shift", p_sym[keep_b]),
                    pl.Series("weight", w_sym[keep_b]),
                )
                # Keep at most one best transform per unordered (ba, bb) pair
                kb_df = (
                    kb_df.sort("weight", descending=True)
                    .unique(subset=["ba", "bb"], keep="first", maintain_order=True)
                )
                ba_k = kb_df["ba"].to_numpy().astype(np.int64)
                bb_k = kb_df["bb"].to_numpy().astype(np.int64)
                tid_k = kb_df["tid"].to_numpy().astype(np.int32)
                w_k = kb_df["weight"].to_numpy().astype(np.float32)
                p_k = kb_df["p_c1_shift"].to_numpy().astype(np.float32)
                cos_k = kb_df["mod_cos"].to_numpy().astype(np.float32)
                nm_k = kb_df["max_n_matched"].to_numpy().astype(np.int32)
                nh_k = kb_df["max_n_high_mz"].to_numpy().astype(np.int32)
                ns_k = kb_df["max_n_shifted"].to_numpy().astype(np.int32)

                # Directed edges: ba -> bb (+ΔF, F(c_bb) - F(c_ba) == +ΔF) and bb -> ba (-ΔF)
                src = np.concatenate([ba_k, bb_k])
                dst = np.concatenate([bb_k, ba_k])
                tid_d = np.concatenate([tid_k, tid_k])
                sign_d = np.concatenate([np.ones(len(ba_k), dtype=np.int8), -np.ones(len(ba_k), dtype=np.int8)])
                t_names_d = [TRANSFORM_NAMES[int(x)] for x in tid_d]
                edges_b = pl.DataFrame(
                    {
                        "src_idx": src,
                        "dst_idx": dst,
                        "src_bag": bag_ids_arr[src],
                        "dst_bag": bag_ids_arr[dst],
                        "transform_id": tid_d,
                        "transform": t_names_d,
                        "sign": sign_d,
                        "weight": np.concatenate([w_k, w_k]),
                        "p_c1_shift": np.concatenate([p_k, p_k]),
                        "mod_cos": np.concatenate([cos_k, cos_k]),
                        "max_n_matched": np.concatenate([nm_k, nm_k]),
                        "max_n_high_mz": np.concatenate([nh_k, nh_k]),
                        "max_n_shifted": np.concatenate([ns_k, ns_k]),
                    },
                    schema=edges_b_schema,
                )
            else:
                edges_b = pl.DataFrame(schema=edges_b_schema)
        else:
            edges_b = pl.DataFrame(schema=edges_b_schema)
    else:
        edges_b = pl.DataFrame(schema=edges_b_schema)
    t_type_b = time.monotonic() - t_b0

    stats = {
        "n_queries": n_q,
        "n_scans": int(len(scan_rows)),
        "type_a_cand_scan_pairs": int(n_type_a_cand_pairs),
        "type_a_undirected_edges": int(edges_a.height // 2),
        "type_b_cand_scan_pairs": int(n_type_b_cand_pairs),
        "type_b_gate_pass_scan_pairs": int(n_type_b_gate_pass),
        "type_b_undirected_edges": int(edges_b.height // 2),
        "prefilter_s": round(t_prefilter, 3),
        "type_a_s": round(t_type_a, 3),
        "type_b_s": round(t_type_b, 3),
        "total_edge_build_s": round(time.monotonic() - t0, 3),
    }
    return QueryNetwork(bag_ids=bag_ids_arr, edges_a=edges_a, edges_b=edges_b, stats=stats)


@njit(parallel=True, cache=True)
def _bp_type_b_kernel(
    # Per-query candidate slices (CSR over candidates)
    cand_off: np.ndarray,  # (Q + 1,) int64
    cand_fvec: np.ndarray,  # (N, 16) int16
    cand_fvalid: np.ndarray,  # (N,) bool
    cand_fp: np.ndarray,  # (N, 32) uint64
    cand_pop: np.ndarray,  # (N,) int32
    # Precomputed top-K messages per query (CSR or fixed (Q, K))
    top_idx: np.ndarray,  # (Q, K) int64 (-1 if pad)
    top_prob: np.ndarray,  # (Q, K) float64
    # Incoming Type B edges grouped by src_idx (query i receiving from neighbor dst_idx j)
    edge_off: np.ndarray,  # (Q + 1,) int64
    edge_dst: np.ndarray,  # (E,) int64
    edge_w: np.ndarray,  # (E,) float64
    edge_dvec: np.ndarray,  # (E, 16) int16 (F(c_j) - F(c_i) == edge_dvec)
    gamma: float,
    eps_0: float,
    tan_floor: float,
) -> np.ndarray:
    """Compute zero-sum Type B belief propagation delta for all candidates across Q queries."""
    n_q = len(cand_off) - 1
    n_cands = len(cand_fvalid)
    k_msg = top_idx.shape[1]
    out_delta = np.zeros(n_cands, dtype=np.float64)

    for i in prange(n_q):
        e0 = edge_off[i]
        e1 = edge_off[i + 1]
        if e1 <= e0:
            continue
        c0 = cand_off[i]
        c1 = cand_off[i + 1]
        nc = c1 - c0
        if nc <= 0:
            continue

        # Accumulate delta_i(c_i) across all incoming Type B edges
        d_sum = 0.0
        for ci in range(c0, c1):
            acc = 0.0
            fv_i_ok = cand_fvalid[ci]
            pop_i = int(cand_pop[ci])
            for e in range(e0, e1):
                j = edge_dst[e]
                w_ij = edge_w[e]
                msg = 0.0
                for u in range(k_msg):
                    cj = top_idx[j, u]
                    if cj < 0:
                        break
                    p_j = top_prob[j, u]
                    k_val = 0.0
                    if fv_i_ok and cand_fvalid[cj]:
                        f_match = True
                        for el in range(N_ELEMENTS):
                            if int(cand_fvec[cj, el]) - int(cand_fvec[ci, el]) != int(edge_dvec[e, el]):
                                f_match = False
                                break
                        if f_match:
                            tan = _tanimoto_u64(cand_fp[ci], pop_i, cand_fp[cj], int(cand_pop[cj]))
                            if tan > tan_floor:
                                k_val = tan - tan_floor
                    if k_val > 0.0:
                        msg += p_j * math.exp(gamma * k_val)
                    else:
                        msg += p_j
                acc += w_ij * math.log(eps_0 + msg)
            out_delta[ci] = acc
            d_sum += acc

        # Strictly zero-sum per query (guarantees K == 0 collapses identically to 0.0)
        mean_d = d_sum / float(nc)
        for ci in range(c0, c1):
            v = out_delta[ci] - mean_d
            if abs(v) < 1e-13:
                v = 0.0
            out_delta[ci] = v

    return out_delta


def propagate_querynet_scores(
    cands_df: pl.DataFrame,
    network: QueryNetwork,
    *,
    score_col: str,
    bag_col: str = "bag_id",
    key_col: str = "ik14",
    formula_col: str = "formula",
    fp_u64: np.ndarray,
    fp_pop: np.ndarray,
    formula_vecs: np.ndarray | None = None,
    formula_valid: np.ndarray | None = None,
    cfg: QueryNetConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Run one damped, zero-sum Type B + Type A message-passing step on candidate scores.

    Parameters
    ----------
    cands_df : pl.DataFrame
        Candidate rows containing `bag_col`, `key_col`, `formula_col`, and `score_col`.
        Does NOT need to be pre-sorted; output array is aligned 1-to-1 with `cands_df` rows.
    network : QueryNetwork
        Physics-verified Type A and Type B edges from `build_query_network`.
    fp_u64, fp_pop : np.ndarray
        Cached Morgan2-2048 packed uint64 `(N, 32)` and popcount `(N,)` aligned to `cands_df`.
    formula_vecs, formula_valid : optional pre-parsed formula arrays aligned to `cands_df`.

    Returns
    -------
    new_scores : np.ndarray (N,) float64
        Updated scores aligned to `cands_df`.
    diag : dict
        Per-step timing and modification counts.
    """
    cfg = cfg or QueryNetConfig()
    t0 = time.monotonic()

    n_rows = cands_df.height
    base_scores = cands_df[score_col].to_numpy().astype(np.float64, copy=True)
    if n_rows == 0 or (network.edges_a.is_empty() and network.edges_b.is_empty()):
        return base_scores, {
            "bp_s": round(time.monotonic() - t0, 4),
            "n_queries_modified": 0,
            "n_queries_modified_type_a": 0,
            "n_queries_modified_type_b": 0,
            "max_abs_delta": 0.0,
        }

    # Map bag_id -> network index [0, Q)
    bag_to_q = {int(b): i for i, b in enumerate(network.bag_ids)}
    n_q = len(network.bag_ids)
    row_bags = cands_df[bag_col].to_numpy().astype(np.int64)
    row_q = np.array([bag_to_q.get(int(b), -1) for b in row_bags], dtype=np.int64)
    in_net = row_q >= 0
    if not np.any(in_net):
        return base_scores, {
            "bp_s": round(time.monotonic() - t0, 4),
            "n_queries_modified": 0,
            "n_queries_modified_type_a": 0,
            "n_queries_modified_type_b": 0,
            "max_abs_delta": 0.0,
        }

    if formula_vecs is None or formula_valid is None:
        formula_vecs, formula_valid = parse_formula_vectors(cands_df[formula_col].to_list())

    # Sort in-network rows by query index for contiguous CSR slices
    in_idx = np.nonzero(in_net)[0]
    ord_q = np.argsort(row_q[in_idx], kind="mergesort")
    sorted_orig = in_idx[ord_q]
    sorted_q = row_q[sorted_orig]

    cand_off = np.zeros(n_q + 1, dtype=np.int64)
    counts = np.bincount(sorted_q, minlength=n_q)
    np.cumsum(counts, out=cand_off[1:])

    s_sorted = base_scores[sorted_orig]
    fv_sorted = np.ascontiguousarray(formula_vecs[sorted_orig], dtype=np.int16)
    fok_sorted = np.ascontiguousarray(formula_valid[sorted_orig], dtype=np.bool_)
    fp_sorted = np.ascontiguousarray(fp_u64[sorted_orig], dtype=np.uint64)
    pop_sorted = np.ascontiguousarray(fp_pop[sorted_orig], dtype=np.int32)

    delta_b_sorted = np.zeros(len(sorted_orig), dtype=np.float64)
    delta_a_sorted = np.zeros(len(sorted_orig), dtype=np.float64)

    # --- Type B: zero-parameter transform-consistent belief propagation ---
    if not network.edges_b.is_empty() and cfg.beta != 0.0:
        k_msg = int(cfg.top_k_msg)
        top_idx = np.full((n_q, k_msg), -1, dtype=np.int64)
        top_prob = np.zeros((n_q, k_msg), dtype=np.float64)
        temp = max(float(cfg.temperature), 1e-4)

        # Only compute softmax/top-K for queries that are destinations (senders) in edges_b
        senders = np.unique(network.edges_b["dst_idx"].to_numpy().astype(np.int64))
        for j in senders:
            c0 = int(cand_off[j])
            c1 = int(cand_off[j + 1])
            if c1 <= c0:
                continue
            sj = s_sorted[c0:c1]
            # Numerically stable softmax
            z = (sj - float(np.max(sj))) / temp
            ez = np.exp(np.clip(z, -60.0, 0.0))
            pj = ez / max(float(np.sum(ez)), 1e-15)
            kk = min(k_msg, c1 - c0)
            ord_k = np.argsort(-sj, kind="mergesort")[:kk]
            top_idx[j, :kk] = c0 + ord_k
            top_prob[j, :kk] = pj[ord_k]

        # Build CSR of Type B edges grouped by src_idx (query i receiving message from dst_idx j)
        eb_src = network.edges_b["src_idx"].to_numpy().astype(np.int64)
        eb_dst = network.edges_b["dst_idx"].to_numpy().astype(np.int64)
        eb_w = network.edges_b["weight"].to_numpy().astype(np.float64)
        eb_tid = network.edges_b["transform_id"].to_numpy().astype(np.int32)
        eb_sign = network.edges_b["sign"].to_numpy().astype(np.int16)

        ord_e = np.argsort(eb_src, kind="mergesort")
        eb_src = eb_src[ord_e]
        eb_dst = eb_dst[ord_e]
        eb_w = eb_w[ord_e]
        eb_dvec = (TRANSFORM_VECS[eb_tid[ord_e]] * eb_sign[ord_e, None]).astype(np.int16)

        edge_off = np.zeros(n_q + 1, dtype=np.int64)
        ecnt = np.bincount(eb_src, minlength=n_q)
        np.cumsum(ecnt, out=edge_off[1:])

        raw_b = _bp_type_b_kernel(
            cand_off,
            fv_sorted,
            fok_sorted,
            fp_sorted,
            pop_sorted,
            top_idx,
            top_prob,
            edge_off,
            eb_dst,
            eb_w,
            eb_dvec,
            float(cfg.gamma),
            float(cfg.eps_0),
            float(cfg.tanimoto_floor),
        )
        delta_b_sorted = float(cfg.beta) * raw_b

    # --- Type A: replicate score pooling for shared metric_key candidates (zero-sum) ---
    if not network.edges_a.is_empty() and cfg.alpha != 0.0:
        keys_all = cands_df[key_col].to_list()
        keys_sorted = [keys_all[idx] for idx in sorted_orig]

        ea_src = network.edges_a["src_idx"].to_numpy().astype(np.int64)
        ea_dst = network.edges_a["dst_idx"].to_numpy().astype(np.int64)
        ea_w = network.edges_a["weight"].to_numpy().astype(np.float64)

        # Precompute centered neighbor score maps only for queries in edges_a
        neighbor_maps: dict[int, dict[str, float]] = {}
        for j in np.unique(ea_dst):
            ji = int(j)
            c0 = int(cand_off[ji])
            c1 = int(cand_off[ji + 1])
            if c1 <= c0:
                continue
            sj = s_sorted[c0:c1]
            zj = sj - float(np.mean(sj))
            kmap: dict[str, float] = {}
            for u in range(c0, c1):
                k = keys_sorted[u]
                if k is None:
                    continue
                val = float(zj[u - c0])
                prev = kmap.get(k)
                if prev is None or val > prev:
                    kmap[k] = val
            neighbor_maps[ji] = kmap

        # Group Type A edges by receiver src_idx
        by_src: dict[int, list[tuple[int, float]]] = {}
        for s_i, d_j, w_ij in zip(ea_src, ea_dst, ea_w, strict=True):
            by_src.setdefault(int(s_i), []).append((int(d_j), float(w_ij)))

        for qi, nbrs in by_src.items():
            c0 = int(cand_off[qi])
            c1 = int(cand_off[qi + 1])
            if c1 <= c0:
                continue
            acc = np.zeros(c1 - c0, dtype=np.float64)
            any_hit = False
            for j, w_ij in nbrs:
                kmap = neighbor_maps.get(j)
                if not kmap:
                    continue
                for u in range(c0, c1):
                    k = keys_sorted[u]
                    if k is not None and k in kmap:
                        acc[u - c0] += w_ij * kmap[k]
                        any_hit = True
            if any_hit:
                acc -= float(np.mean(acc))
                acc[np.abs(acc) < 1e-13] = 0.0
                delta_a_sorted[c0:c1] = float(cfg.alpha) * acc

    total_delta_sorted = delta_b_sorted + delta_a_sorted
    new_scores = base_scores.copy()
    new_scores[sorted_orig] = s_sorted + total_delta_sorted

    # Per-query modification diagnostics
    mod_a = 0
    mod_b = 0
    mod_any = 0
    for qi in range(n_q):
        c0 = int(cand_off[qi])
        c1 = int(cand_off[qi + 1])
        if c1 <= c0:
            continue
        ma = float(np.max(np.abs(delta_a_sorted[c0:c1]))) > 1e-9
        mb = float(np.max(np.abs(delta_b_sorted[c0:c1]))) > 1e-9
        if ma:
            mod_a += 1
        if mb:
            mod_b += 1
        if ma or mb:
            mod_any += 1

    diag = {
        "bp_s": round(time.monotonic() - t0, 4),
        "n_queries_modified": mod_any,
        "n_queries_modified_type_a": mod_a,
        "n_queries_modified_type_b": mod_b,
        "max_abs_delta": round(float(np.max(np.abs(total_delta_sorted))) if len(total_delta_sorted) else 0.0, 5),
    }
    return new_scores, diag
