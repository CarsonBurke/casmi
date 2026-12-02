"""Single-job V4-clean training + in-process W1/v9_clean/SpecUni/NP500/SwapGuard eval for C1PeakFormer.

Architecture & Training:
  1. SpecDenoise ABC + Top-48 Peak-Set Bi-Directional Cross-Attention (`C1PeakFormer`, ~1.31M params):
     - Intra-scan self-attention run ONCE per unique scan.
     - 2-layer symmetric bi-directional cross-attention with continuous pairwise `(Delta_mz, Delta_nl, Delta_carrier)`
       multi-scale RBF/ppm/signed-drift attention bias, fused with `v3`'s 28-dim exact 3-coordinate drift-coherence
       and compatible-scan features (`compat_pol_mf`, `compat_add_mf`, `compat_ce_mf`).
  2. Within-Bag Competitive Set Self-Attention Head:
     - Trained on V4-clean competitive query bags (multi-candidate positive bags with Tanimoto-high isomer rivals,
       solo `M=1` positive bags, all-negative `M=1..6` isomer bags mimicking NP500/C2/C3, and SwapGuard bags)
       with joint binary BCE + kind-aware hard-FP penalty + `(C+1)`-way absent-option listwise CE.
  3. High-utilization RTX 5090 execution:
     - GPU-resident deduplicated scan & pair tables (~200 MB VRAM), BF16 autocast, `torch.compile(dynamic=True)`
       on peak-set & cross-attention blocks, zero Python loops / CPU syncs inside training steps.

Strict compliance:
  - ZERO NIST, ZERO third-party weights, ZERO pc_sids, ZERO catalog prior, NEVER touches sealed H2.
  - Training strictly uses V4-clean `guard-v2/fit-scans.npy` excluding ALL blocked keys and `held-owners.npy`.
  - Validation, early stopping & temperature calibration strictly use V4-clean `selection-scans.npy`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from numba import njit, prange
from sklearn.metrics import average_precision_score, roc_auc_score

from casmi.absent import slotfill
from casmi.compile_cache import grant
from casmi.isoformer.c1_matcher import (
    DEFAULT_M_MAX,
    ZERO_MATCH_FLOOR,
    build_adduct_carrier_table,
    compute_c1_fusion_boost,
    extract_scan_pair_features,
    pre_rank_score,
    scalar_ce_from_store,
)
from casmi.isoformer.c1_peakformer import (
    DEFAULT_P_MAX,
    C1PeakFormer,
    C1PeakFormerConfig,
    compute_compat_match_fracs_v2,
    compute_pair_carrier_deltas,
    extract_denoised_scan_peaks,
    score_candidate_pairs_peakformer,
)
from casmi.spectra import LIB_ALIASES, SpectrumStore
from casmi.v8_unify.decision import load_bundle, score_bundle
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import load_w1_held_panel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.c1_matcher.train_eval import (  # noqa: E402
    _build_group_morgan_fps,
    _compute_ece,
    _eval_w1_fusion,
    _load_v4_guard_and_components,
    _popcnt64,
)
from scripts.iso_rag import c1_census as census  # noqa: E402
from scripts.iso_rag.reference_guard import c1_pairs as _c1_pairs  # noqa: E402
from scripts.w1_autopsy.inputs import load as load_w1_pack  # noqa: E402

MAIN_ROOT = ROOT if (ROOT / "data/library/spectra_store").exists() else ROOT.parents[1]
DATA = MAIN_ROOT / "data"
RUNS = MAIN_ROOT / "runs"


@njit(parallel=True, cache=True)
def _mine_tanimoto_multi_neighbors(
    ord_m: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    group_fp: np.ndarray,
    group_pop: np.ndarray,
    group_key_id: np.ndarray,
    anchors: np.ndarray,
    k_max: int = 5,
    tan_lo: float = 0.55,
    tan_hi: float = 0.98,
    max_scan: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """For each anchor position in `ord_m`, find up to `k_max` distinct high-Tanimoto different-key neighbors."""
    n = len(anchors)
    n_words = group_fp.shape[1]
    out_g2 = np.full((n, k_max), -1, dtype=np.int32)
    out_tan = np.zeros((n, k_max), dtype=np.float32)

    for t in prange(n):
        pos = anchors[t]
        g1 = ord_m[pos]
        p1 = group_pop[g1]
        if p1 <= 0:
            continue
        k1 = group_key_id[g1]
        l_idx = lo[pos]
        r_idx = hi[pos]
        win = r_idx - l_idx
        if win < 2:
            continue

        stride = 1 if win <= max_scan else (win + max_scan - 1) // max_scan
        start_off = (t * 2654435761) % stride

        best_g = np.full(k_max, -1, dtype=np.int32)
        best_k = np.full(k_max, -1, dtype=np.int32)
        best_t = np.zeros(k_max, dtype=np.float32)
        n_found = 0

        for j in range(l_idx + start_off, r_idx, stride):
            if j == pos:
                continue
            g2 = ord_m[j]
            k2 = group_key_id[g2]
            if k2 == k1:
                continue
            p2 = group_pop[g2]
            if p2 <= 0:
                continue
            pmin = p1 if p1 < p2 else p2
            pmax = p2 if p1 < p2 else p1
            if float(pmin) < tan_lo * float(pmax):
                continue

            # Skip duplicate keys already in top-k
            dup = False
            for u in range(n_found):
                if best_k[u] == k2:
                    dup = True
                    break
            if dup:
                continue

            inter = np.int32(0)
            for w in range(n_words):
                inter += _popcnt64(group_fp[g1, w] & group_fp[g2, w])
            union = p1 + p2 - inter
            if union <= 0:
                continue
            tan = float(inter) / float(union)
            if tan >= tan_lo and tan <= tan_hi:
                if n_found < k_max:
                    best_g[n_found] = g2
                    best_k[n_found] = k2
                    best_t[n_found] = tan
                    n_found += 1
                else:
                    min_i = 0
                    for u in range(1, k_max):
                        if best_t[u] < best_t[min_i]:
                            min_i = u
                    if tan > best_t[min_i]:
                        best_g[min_i] = g2
                        best_k[min_i] = k2
                        best_t[min_i] = tan

        for u in range(n_found):
            out_g2[t, u] = best_g[u]
            out_tan[t, u] = best_t[u]

    return out_g2, out_tan


def _sample_query_bags_from_pool(
    pool_df: pl.DataFrame,
    store: SpectrumStore,
    components: np.ndarray,
    key_to_smiles: dict[str, str],
    morgan_root: Path,
    *,
    n_q_pos_multi: int,
    n_q_pos_solo: int,
    n_q_neg_iso: int,
    n_q_neg_sg: int,
    c_max: int = 8,
    max_raw_pairs: int = 24,
    tan_lo: float = 0.55,
    tan_hi: float = 0.98,
    hard_neg_frac: float = 0.80,
    seed: int = 20261202,
) -> tuple[list[list[tuple[np.ndarray, np.ndarray, float, int]]], dict]:
    """Sample V4-clean competitive query-bags `[[(qa, rb, y, kind), ...], ...]`.

    Includes all 4 deployment regimes:
      1. Competitive positive bags (`C = 2..c_max`): 1 true match + Tanimoto-high & isobaric rival isomers.
      2. Solo positive bags (`C = 1`): 1 true match.
      3. Hard-isomer pre-filtered all-negative isomer bags (`C = 1..6`, ~40% solo `C=1` targeting NP500-k128,
         `>= hard_neg_frac` with `n_matched >= 2` and high Tanimoto-isomer density): 0 true matches.
      4. SwapGuard permuted-spectrum bags (`C = 1..4`): unrelated random molecules.
    """
    rng = np.random.default_rng(seed)
    car_tbl, pol_tbl = build_adduct_carrier_table(store.adducts.names)

    spec_rows = pool_df["spec_row"].to_numpy().astype(np.int64)
    keys = pool_df["key"].to_numpy()
    libs = pool_df["lib_canon"].to_numpy()
    adducts = store.adduct_id[spec_rows]
    precs = store.precursor_mz[spec_rows]
    ces = scalar_ce_from_store(store)[spec_rows]

    valid_ad = (adducts >= 0) & (adducts < len(car_tbl))
    carrier = np.where(valid_ad, car_tbl[np.maximum(adducts, 0)], np.nan)
    pol = np.where(valid_ad, pol_tbl[np.maximum(adducts, 0)], 0)
    neutral = precs - carrier
    ok = np.isfinite(neutral) & (pol != 0) & (neutral > 50.0)

    spec_rows = spec_rows[ok]
    keys = keys[ok]
    libs = libs[ok]
    adducts = adducts[ok]
    ces = ces[ok]
    pol = pol[ok]
    neutral = neutral[ok]
    comps = components[spec_rows]

    order = np.lexsort((libs, pol, keys))
    spec_rows = spec_rows[order]
    keys = keys[order]
    libs = libs[order]
    adducts = adducts[order]
    ces = ces[order]
    pol = pol[order]
    neutral = neutral[order]
    comps = comps[order]

    n_tot = len(spec_rows)
    change = np.ones(n_tot, dtype=bool)
    change[1:] = (keys[1:] != keys[:-1]) | (pol[1:] != pol[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n_tot)
    n_g = len(starts)

    all_groups = [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]
    group_neutral = np.array([float(np.median(neutral[s:e])) for s, e in all_groups], dtype=np.float64)
    group_pol = np.array([int(pol[s]) for s, _ in all_groups], dtype=np.int8)
    group_key = np.array([keys[s] for s, _ in all_groups], dtype=object)

    xlib_gids: list[int] = []
    multi_gids: list[int] = []
    for gi, (s, e) in enumerate(all_groups):
        if e - s >= 2:
            multi_gids.append(gi)
            if np.any(libs[s:e] != libs[s]):
                xlib_gids.append(gi)

    uniq_key_map = {str(k): i for i, k in enumerate(dict.fromkeys(str(x) for x in group_key))}
    group_key_id = np.array([uniq_key_map[str(k)] for k in group_key], dtype=np.int32)

    t_fp = time.monotonic()
    group_fp, group_pop = _build_group_morgan_fps(group_key, key_to_smiles, morgan_root)
    fp_cov = float((group_pop > 0).mean()) if len(group_pop) else 0.0
    fp_s = time.monotonic() - t_fp

    # Build 20-mDa neutral-mass windows & pre-mine Tanimoto-high neighbors for EVERY group with a neighbor
    t_mine = time.monotonic()
    k_tan = 8
    group_win_ord: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    group_pos_in_pol = np.full(n_g, -1, dtype=np.int32)
    group_tan_nbrs = np.full((n_g, k_tan), -1, dtype=np.int32)
    has_iso_nbr = np.zeros(n_g, dtype=bool)
    tan_vals_all: list[float] = []

    for pval in (1, -1):
        g_sub = np.flatnonzero(group_pol == pval)
        if len(g_sub) < 2:
            continue
        ord_m = g_sub[np.argsort(group_neutral[g_sub])].astype(np.int32)
        nm_sorted = group_neutral[ord_m]
        lo = np.searchsorted(nm_sorted, nm_sorted - 0.02, side="left").astype(np.int32)
        hi = np.searchsorted(nm_sorted, nm_sorted + 0.02, side="right").astype(np.int32)
        group_win_ord[pval] = (ord_m, lo, hi)
        group_pos_in_pol[ord_m] = np.arange(len(ord_m), dtype=np.int32)

        has_nbr = np.flatnonzero((hi - lo) >= 2).astype(np.int32)
        if len(has_nbr) > 0:
            has_iso_nbr[ord_m[has_nbr]] = True
            mg2, mtan = _mine_tanimoto_multi_neighbors(
                ord_m, lo, hi, group_fp, group_pop, group_key_id, has_nbr, k_tan, tan_lo, tan_hi
            )
            for idx_i, pos in enumerate(has_nbr):
                g1 = int(ord_m[pos])
                group_tan_nbrs[g1] = mg2[idx_i]
                for u in range(k_tan):
                    if mg2[idx_i, u] >= 0:
                        tan_vals_all.append(float(mtan[idx_i, u]))
    mine_s = time.monotonic() - t_mine
    has_tan_nbr = group_tan_nbrs[:, 0] >= 0

    def _make_pairs(q_r: np.ndarray, r_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qa = np.repeat(q_r, len(r_r))
        rb = np.tile(r_r, len(q_r))
        if len(qa) > max_raw_pairs:
            sel = rng.choice(len(qa), size=max_raw_pairs, replace=False)
            qa, rb = qa[sel], rb[sel]
        return qa.astype(np.int64), rb.astype(np.int64)

    def _sample_pos_qr(gi: int, prefer_xlib: bool) -> tuple[np.ndarray, np.ndarray, int] | None:
        s, e = all_groups[gi]
        if e - s < 2:
            return None
        if prefer_xlib:
            ulibs = np.unique(libs[s:e])
            if len(ulibs) >= 2:
                qlib = ulibs[int(rng.integers(0, len(ulibs)))]
                q_loc = np.flatnonzero(libs[s:e] == qlib) + s
                r_loc = np.flatnonzero(libs[s:e] != qlib) + s
                sq = int(rng.integers(1, min(3, len(q_loc)) + 1))
                q_pick = rng.choice(q_loc, size=sq, replace=False)
                q_comps = set(comps[q_pick].tolist())
                r_ok = [idx for idx in r_loc if int(comps[idx]) not in q_comps]
                if r_ok:
                    sr = int(rng.integers(1, min(8, len(r_ok)) + 1))
                    r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
                    return spec_rows[q_pick], spec_rows[r_pick], 1

        idxs = np.arange(s, e)
        q_pick = rng.choice(idxs, size=int(rng.integers(1, min(3, len(idxs)) + 1)), replace=False)
        q_comps = set(comps[q_pick].tolist())
        q_ads = set(adducts[q_pick].tolist())
        q_ce = float(np.nanmedian(ces[q_pick])) if np.any(np.isfinite(ces[q_pick])) else np.nan
        r_ok = []
        for idx in idxs:
            if int(comps[idx]) in q_comps:
                continue
            if (int(adducts[idx]) not in q_ads) or (
                np.isfinite(q_ce) and np.isfinite(ces[idx]) and abs(float(ces[idx]) - q_ce) >= 10.0
            ):
                r_ok.append(int(idx))
        if not r_ok:
            r_ok = [int(idx) for idx in idxs if int(comps[idx]) not in q_comps]
        if not r_ok:
            return None
        sr = int(rng.integers(1, min(8, len(r_ok)) + 1))
        r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
        return spec_rows[q_pick], spec_rows[r_pick], 2

    def _sample_rivals(gi: int, n_want: int) -> list[tuple[int, int]]:
        """Return up to `n_want` distinct `(neg_gid, kind)` rivals from gi's 20-mDa window (Tanimoto first)."""
        rivals: list[tuple[int, int]] = []
        used_keys = {int(group_key_id[gi])}
        # 1. High-Tanimoto structural isomers first
        tn = group_tan_nbrs[gi]
        valid_tn = [int(x) for x in tn if x >= 0]
        if valid_tn:
            rng.shuffle(valid_tn)
            for g2 in valid_tn:
                if len(rivals) >= n_want:
                    break
                k2 = int(group_key_id[g2])
                if k2 not in used_keys:
                    used_keys.add(k2)
                    rivals.append((g2, 3))
        # 2. Fill remaining from 20-mDa isobaric window
        pval = int(group_pol[gi])
        if len(rivals) < n_want and pval in group_win_ord:
            ord_m, lo, hi = group_win_ord[pval]
            pos = int(group_pos_in_pol[gi])
            if pos >= 0:
                l_i, r_i = int(lo[pos]), int(hi[pos])
                if r_i - l_i >= 2:
                    n_try = min((n_want - len(rivals)) * 4, r_i - l_i)
                    picks = rng.integers(l_i, r_i, size=n_try)
                    for j in picks:
                        if len(rivals) >= n_want:
                            break
                        g2 = int(ord_m[int(j)])
                        k2 = int(group_key_id[g2])
                        if k2 not in used_keys:
                            used_keys.add(k2)
                            rivals.append((g2, 0))
        return rivals

    def _pick_ref_scans(g2: int) -> np.ndarray:
        s2, e2 = all_groups[g2]
        sr = int(rng.integers(1, min(8, e2 - s2) + 1))
        return spec_rows[rng.choice(np.arange(s2, e2), size=sr, replace=False)]

    query_bags: list[list[tuple[np.ndarray, np.ndarray, float, int]]] = []
    n_pos_cand = 0
    n_tan_cand = 0
    n_iso_cand = 0
    n_sg_cand = 0

    # 1. Competitive positive query-bags (C = 2..c_max)
    xlib_arr = np.asarray(xlib_gids, dtype=np.int64)
    multi_arr = np.asarray(multi_gids, dtype=np.int64)
    xlib_tan_arr = xlib_arr[has_tan_nbr[xlib_arr]] if len(xlib_arr) else np.empty(0, dtype=np.int64)
    multi_tan_arr = multi_arr[has_tan_nbr[multi_arr]] if len(multi_arr) else np.empty(0, dtype=np.int64)
    n_want_xlib = int(0.65 * n_q_pos_multi)
    got = 0
    for _attempt in range(n_q_pos_multi * 3):
        if got >= n_q_pos_multi:
            break
        use_xlib = (got < n_want_xlib) and (len(xlib_arr) > 0)
        if use_xlib:
            if len(xlib_tan_arr) > 0 and rng.random() < 0.35:
                gi = int(xlib_tan_arr[rng.integers(0, len(xlib_tan_arr))])
            else:
                gi = int(xlib_arr[rng.integers(0, len(xlib_arr))])
        else:
            if len(multi_tan_arr) > 0 and rng.random() < 0.35:
                gi = int(multi_tan_arr[rng.integers(0, len(multi_tan_arr))])
            else:
                gi = int(multi_arr[rng.integers(0, len(multi_arr))])
        n_riv_want = int(rng.integers(1, c_max))  # 1..c_max-1 rivals
        rivals = _sample_rivals(gi, n_riv_want)
        if not rivals:
            continue
        res = _sample_pos_qr(gi, prefer_xlib=use_xlib)
        if res is None:
            continue
        q_r, r_pos, pos_kind = res
        cands: list[tuple[np.ndarray, np.ndarray, float, int]] = [(*_make_pairs(q_r, r_pos), 1.0, pos_kind)]
        n_pos_cand += 1
        for g2, rkind in rivals:
            cands.append((*_make_pairs(q_r, _pick_ref_scans(g2)), 0.0, rkind))
            if rkind == 3:
                n_tan_cand += 1
            else:
                n_iso_cand += 1
        rng.shuffle(cands)
        query_bags.append(cands)
        got += 1

    # 2. Solo positive query-bags (C = 1)
    n_solo_xlib = int(0.65 * n_q_pos_solo)
    got_solo = 0
    for _ in range(n_q_pos_solo * 3):
        if got_solo >= n_q_pos_solo:
            break
        use_xlib = (got_solo < n_solo_xlib) and (len(xlib_arr) > 0)
        gi = int(xlib_arr[rng.integers(0, len(xlib_arr))]) if use_xlib else int(multi_arr[rng.integers(0, len(multi_arr))])
        res = _sample_pos_qr(gi, prefer_xlib=use_xlib)
        if res is None:
            continue
        q_r, r_pos, pos_kind = res
        query_bags.append([(*_make_pairs(q_r, r_pos), 1.0, pos_kind)])
        n_pos_cand += 1
        got_solo += 1

    # 3. Hard-isomer pre-filtered all-negative isomer query-bags (NP500 / C2 / C3 regime; 40% solo C=1, 60% C=2..6)
    #    Oversample 3x with 70% Tanimoto-neighbor anchors, compute exact Numba `n_matched`, and select
    #    `hard_neg_frac` (~80%) hard all-negative bags where EVERY candidate has `n_matched >= 2`.
    t_neg_flt = time.monotonic()
    tan_nbr_gids = np.flatnonzero(has_tan_nbr)
    iso_nbr_gids = np.flatnonzero(has_iso_nbr)
    raw_neg_bags: list[tuple[int, list[tuple[np.ndarray, np.ndarray, float, int]]]] = []
    n_raw_neg_target = int(n_q_neg_iso * 3.0)
    if len(iso_nbr_gids) > 0 and n_q_neg_iso > 0:
        for _ in range(n_raw_neg_target * 2):
            if len(raw_neg_bags) >= n_raw_neg_target:
                break
            if len(tan_nbr_gids) > 0 and rng.random() < 0.70:
                gi = int(tan_nbr_gids[rng.integers(0, len(tan_nbr_gids))])
            else:
                gi = int(iso_nbr_gids[rng.integers(0, len(iso_nbr_gids))])
            n_riv_want = 1 if rng.random() < 0.40 else int(rng.integers(2, min(7, c_max + 1)))
            n_riv_sample = min(max(n_riv_want * 2, n_riv_want + 2), c_max)
            rivals = _sample_rivals(gi, n_riv_sample)
            if not rivals:
                continue
            s1, e1 = all_groups[gi]
            sq = int(rng.integers(1, min(3, e1 - s1) + 1))
            q_r = spec_rows[rng.choice(np.arange(s1, e1), size=sq, replace=False)]
            cands = [(*_make_pairs(q_r, _pick_ref_scans(g2)), 0.0, rkind) for g2, rkind in rivals]
            raw_neg_bags.append((n_riv_want, cands))

    neg_iso_hard_cands = 0
    neg_iso_tot_cands = 0
    if raw_neg_bags:
        flat_qa_parts: list[np.ndarray] = []
        flat_rb_parts: list[np.ndarray] = []
        cand_pair_lens: list[int] = []
        for _nw, cands in raw_neg_bags:
            for qa, rb, _y, _k in cands:
                flat_qa_parts.append(qa)
                flat_rb_parts.append(rb)
                cand_pair_lens.append(len(qa))
        all_n_qa = np.concatenate(flat_qa_parts)
        all_n_rb = np.concatenate(flat_rb_parts)
        # Deduplicate pairs before Numba n_matched extraction for speed
        neg_pdf = pl.DataFrame({"q": all_n_qa, "r": all_n_rb})
        neg_uniq = neg_pdf.unique().sort("q", "r").with_row_index("_pid")
        neg_pids = neg_pdf.join(neg_uniq, on=["q", "r"], how="left", validate="m:1")["_pid"].to_numpy()
        _, _, _, neg_u_nm = extract_scan_pair_features(
            neg_uniq["q"].to_numpy().astype(np.int64),
            neg_uniq["r"].to_numpy().astype(np.int64),
            store,
            store,
            t_max=1,
        )
        all_n_nm = neg_u_nm[neg_pids]

        hard_neg_bags: list[list[tuple[np.ndarray, np.ndarray, float, int]]] = []
        easy_neg_bags: list[list[tuple[np.ndarray, np.ndarray, float, int]]] = []
        p_cur = 0
        c_cur = 0
        for n_riv_want, cands in raw_neg_bags:
            h_c: list[tuple[np.ndarray, np.ndarray, float, int]] = []
            e_c: list[tuple[np.ndarray, np.ndarray, float, int]] = []
            for cand in cands:
                plen = cand_pair_lens[c_cur]
                c_max_nm = int(all_n_nm[p_cur : p_cur + plen].max()) if plen > 0 else 0
                p_cur += plen
                c_cur += 1
                if c_max_nm >= 2:
                    h_c.append(cand)
                else:
                    e_c.append(cand)
            if h_c:
                hard_neg_bags.append(h_c[:n_riv_want])
            elif e_c:
                easy_neg_bags.append(e_c[:n_riv_want])

        n_take_hard = min(len(hard_neg_bags), int(round(hard_neg_frac * n_q_neg_iso)))
        n_take_easy = min(len(easy_neg_bags), n_q_neg_iso - n_take_hard)
        if n_take_hard + n_take_easy < n_q_neg_iso and len(hard_neg_bags) > n_take_hard:
            n_take_hard = min(len(hard_neg_bags), n_q_neg_iso - n_take_easy)

        chosen_h = rng.choice(len(hard_neg_bags), size=n_take_hard, replace=False) if n_take_hard > 0 else []
        chosen_e = rng.choice(len(easy_neg_bags), size=n_take_easy, replace=False) if n_take_easy > 0 else []
        for idx in chosen_h:
            bag = hard_neg_bags[int(idx)]
            query_bags.append(bag)
            neg_iso_hard_cands += len(bag)
            neg_iso_tot_cands += len(bag)
            for _qa, _rb, _y, rkind in bag:
                if rkind == 3:
                    n_tan_cand += 1
                else:
                    n_iso_cand += 1
        for idx in chosen_e:
            bag = easy_neg_bags[int(idx)]
            query_bags.append(bag)
            neg_iso_tot_cands += len(bag)
            for _qa, _rb, _y, rkind in bag:
                if rkind == 3:
                    n_tan_cand += 1
                else:
                    n_iso_cand += 1
    neg_flt_s = time.monotonic() - t_neg_flt

    # 4. SwapGuard permuted-spectrum query-bags (C = 1..4 unrelated random molecules)
    for _ in range(n_q_neg_sg):
        gi = int(rng.integers(0, n_g))
        s1, e1 = all_groups[gi]
        sq = int(rng.integers(1, min(3, e1 - s1) + 1))
        q_r = spec_rows[rng.choice(np.arange(s1, e1), size=sq, replace=False)]
        c_sg = int(rng.integers(1, 5))
        cands = []
        used_k = {int(group_key_id[gi])}
        for _c in range(c_sg):
            g2 = int(rng.integers(0, n_g))
            if int(group_key_id[g2]) in used_k:
                g2 = (g2 + 1) % n_g
            used_k.add(int(group_key_id[g2]))
            cands.append((*_make_pairs(q_r, _pick_ref_scans(g2)), 0.0, -1))
            n_sg_cand += 1
        query_bags.append(cands)

    tot_cands = n_pos_cand + n_tan_cand + n_iso_cand + n_sg_cand
    stats = {
        "fp_cov": round(fp_cov, 4),
        "fp_load_s": round(fp_s, 2),
        "tan_mine_s": round(mine_s, 2),
        "neg_flt_s": round(neg_flt_s, 2),
        "n_q_bags": len(query_bags),
        "n_pos_cand": n_pos_cand,
        "n_tan_cand": n_tan_cand,
        "n_iso_cand": n_iso_cand,
        "n_sg_cand": n_sg_cand,
        "pos_cand_frac": round(n_pos_cand / max(1, tot_cands), 4),
        "neg_iso_hard_cand_frac": round(neg_iso_hard_cands / max(1, neg_iso_tot_cands), 4),
        "tan_median": round(float(np.median(tan_vals_all)), 3) if tan_vals_all else 0.0,
    }
    return query_bags, stats


class _GPUQueryBagDataset:
    """GPU-resident deduplicated scan + pair + candidate + query-bag dataset (zero CPU loops/syncs in train step)."""

    def __init__(
        self,
        query_bags: list[list[tuple[np.ndarray, np.ndarray, float, int]]],
        store: SpectrumStore,
        device: torch.device,
        *,
        p_max: int = DEFAULT_P_MAX,
        m_max: int = DEFAULT_M_MAX,
        c_max: int = 8,
    ) -> None:
        self.n_q = len(query_bags)
        self.c_max = c_max
        self.m_max = m_max
        self.device = device

        # Flatten all candidate-bags
        flat_cands: list[tuple[np.ndarray, np.ndarray]] = []
        q_cand_idx = np.zeros((self.n_q, c_max), dtype=np.int32)
        q_cand_mask = np.zeros((self.n_q, c_max), dtype=np.bool_)
        q_y = np.zeros((self.n_q, c_max), dtype=np.float32)
        q_kind = np.zeros((self.n_q, c_max), dtype=np.int8)
        q_target = np.full(self.n_q, c_max, dtype=np.int64)  # c_max = absent/null option!

        cid = 0
        for qi, cands in enumerate(query_bags):
            k = min(len(cands), c_max)
            for ci in range(k):
                qa, rb, y, kind = cands[ci]
                flat_cands.append((qa, rb))
                q_cand_idx[qi, ci] = cid
                q_cand_mask[qi, ci] = True
                q_y[qi, ci] = y
                q_kind[qi, ci] = kind
                if y > 0.5:
                    q_target[qi] = ci
                cid += 1

        self.n_cands = cid
        all_qa = np.concatenate([c[0] for c in flat_cands])
        all_rb = np.concatenate([c[1] for c in flat_cands])
        raw_off = np.zeros(self.n_cands + 1, dtype=np.int64)
        for i, c in enumerate(flat_cands):
            raw_off[i + 1] = raw_off[i] + len(c[0])

        # Deduplicate scan pairs
        pair_df = pl.DataFrame({"q": all_qa, "r": all_rb})
        uniq = pair_df.unique().sort("q", "r").with_row_index("_pid")
        raw_pids = pair_df.join(uniq, on=["q", "r"], how="left", validate="m:1")["_pid"].to_numpy().astype(np.int32)
        u_qa = uniq["q"].to_numpy().astype(np.int64)
        u_rb = uniq["r"].to_numpy().astype(np.int64)
        self.n_uniq_pairs = len(u_qa)

        # Extract Numba pair_ctx + carrier deltas
        _, _, pc, nm = extract_scan_pair_features(u_qa, u_rb, store, store, t_max=1)
        dcar, hcar = compute_pair_carrier_deltas(u_qa, u_rb, store, store)
        pre = pre_rank_score(pc)

        # Deduplicate unique scans & extract SpecDenoise ABC top-p_max peaks
        u_scans = np.unique(np.concatenate([u_qa, u_rb]))
        self.n_uniq_scans = len(u_scans)
        s_feat, s_mz, s_nl, s_mask = extract_denoised_scan_peaks(u_scans, store, p_max=p_max)
        qa_loc = np.searchsorted(u_scans, u_qa).astype(np.int32)
        rb_loc = np.searchsorted(u_scans, u_rb).astype(np.int32)

        # Build candidate-bag pair tables with exact pre-truncation compat fracs & top-m_max selection
        cand_pids = np.zeros((self.n_cands, m_max), dtype=np.int32)
        cand_pmask = np.zeros((self.n_cands, m_max), dtype=np.bool_)
        cand_has_pk = np.zeros(self.n_cands, dtype=np.bool_)
        cand_pol_mf = np.zeros(self.n_cands, dtype=np.float32)
        cand_add_mf = np.zeros(self.n_cands, dtype=np.float32)
        cand_ce_mf = np.zeros(self.n_cands, dtype=np.float32)

        same_add_all = pc[:, 21]
        same_pol_all = pc[:, 22]
        ce_diff_all = pc[:, 19]
        ce_known_all = pc[:, 20]

        for i in range(self.n_cands):
            s = raw_off[i]
            e = raw_off[i + 1]
            pids = raw_pids[s:e]
            pmf, amf, cmf = compute_compat_match_fracs_v2(
                nm[pids], same_pol_all[pids], same_add_all[pids], ce_diff_all[pids], ce_known_all[pids]
            )
            cand_pol_mf[i] = pmf
            cand_add_mf[i] = amf
            cand_ce_mf[i] = cmf
            if len(pids) > m_max:
                ord_p = np.argsort(-pre[pids])[:m_max]
                pids = pids[ord_p]
            k = len(pids)
            cand_pids[i, :k] = pids
            cand_pmask[i, :k] = True
            cand_has_pk[i] = bool(nm[pids].max() > 0)

        # Move compact tables to GPU (~200 MB total for 80k query-bags)
        self.scan_feat = torch.from_numpy(s_feat.astype(np.float16)).to(device)
        self.scan_mz = torch.from_numpy(s_mz).to(device)
        self.scan_nl = torch.from_numpy(s_nl).to(device)
        self.scan_mask = torch.from_numpy(s_mask).to(device)

        self.pair_qloc = torch.from_numpy(qa_loc).to(device)
        self.pair_rloc = torch.from_numpy(rb_loc).to(device)
        self.pair_ctx = torch.from_numpy(pc.astype(np.float16)).to(device)
        self.pair_dcar = torch.from_numpy(dcar).to(device)
        self.pair_hcar = torch.from_numpy(hcar).to(device)
        self.pair_same_pol = torch.from_numpy((same_pol_all > 0.5).astype(np.bool_)).to(device)

        self.cand_pids = torch.from_numpy(cand_pids).to(device)
        self.cand_pmask = torch.from_numpy(cand_pmask).to(device)
        self.cand_has_pk = torch.from_numpy(cand_has_pk).to(device)
        self.cand_pol_mf = torch.from_numpy(cand_pol_mf).to(device)
        self.cand_add_mf = torch.from_numpy(cand_add_mf).to(device)
        self.cand_ce_mf = torch.from_numpy(cand_ce_mf).to(device)

        self.q_cand_idx = torch.from_numpy(q_cand_idx).to(device)
        self.q_cand_mask = torch.from_numpy(q_cand_mask).to(device)
        self.q_y = torch.from_numpy(q_y).to(device)
        self.q_kind = torch.from_numpy(q_kind).to(device)
        self.q_target = torch.from_numpy(q_target).to(device)

        # Keep CPU copies of labels/kinds for sklearn metrics
        self.q_cand_mask_np = q_cand_mask
        self.q_y_np = q_y
        self.q_kind_np = q_kind
        self.q_target_np = q_target


def _forward_query_batch(
    model: C1PeakFormer,
    enc_scans_fn,
    enc_pairs_fn,
    ds: _GPUQueryBagDataset,
    q_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-GPU batched forward over `B_q` query-bags -> `(comp_logit, marg_logit, max_pl, c_mask, y, kind, target)`."""
    bq = q_idx.shape[0]
    c_max = ds.c_max
    m_max = ds.m_max
    d = model.cfg.d_model
    dev = q_idx.device

    c_idx = ds.q_cand_idx[q_idx]      # (B_q, C)
    c_mask = ds.q_cand_mask[q_idx]    # (B_q, C)
    y = ds.q_y[q_idx]                 # (B_q, C)
    kind = ds.q_kind[q_idx]           # (B_q, C)
    target = ds.q_target[q_idx]       # (B_q,)

    # Flatten valid candidates
    valid_c = c_idx[c_mask].long()    # (N_vc,)
    n_vc = valid_c.shape[0]
    p_idx = ds.cand_pids[valid_c]     # (N_vc, M)
    p_mask = ds.cand_pmask[valid_c]   # (N_vc, M)

    # Flatten valid scan pairs
    flat_p = p_idx[p_mask].long()     # (N_vp,)
    ql = ds.pair_qloc[flat_p].long()
    rl = ds.pair_rloc[flat_p].long()

    # Deduplicate unique scans within this batch for fast intra-scan self-attention
    both_scans = torch.cat([ql, rl], dim=0)
    u_scans, inv = torch.unique(both_scans, return_inverse=True)
    n_vp = flat_p.shape[0]
    q_inv = inv[:n_vp]
    r_inv = inv[n_vp:]

    u_emb = enc_scans_fn(ds.scan_feat[u_scans].float(), ds.scan_mask[u_scans])
    q_emb = u_emb[q_inv]
    r_emb = u_emb[r_inv]

    pe_flat, pl_flat = enc_pairs_fn(
        q_emb,
        ds.scan_mz[ql],
        ds.scan_nl[ql],
        ds.scan_mask[ql],
        r_emb,
        ds.scan_mz[rl],
        ds.scan_nl[rl],
        ds.scan_mask[rl],
        ds.pair_dcar[flat_p],
        ds.pair_hcar[flat_p],
        ds.pair_ctx[flat_p].float(),
    )

    # Scatter scan-pair embeddings back into (N_vc, M, d)
    pe_bag = torch.zeros((n_vc, m_max, d), dtype=pe_flat.dtype, device=dev)
    pl_bag = torch.full((n_vc, m_max), ZERO_MATCH_FLOOR, dtype=pl_flat.dtype, device=dev)
    sp_bag = torch.zeros((n_vc, m_max), dtype=torch.bool, device=dev)
    pe_bag[p_mask] = pe_flat
    pl_bag[p_mask] = pl_flat
    sp_bag[p_mask] = ds.pair_same_pol[flat_p]

    ce_v, ml_v, mpl_v = model.pool_candidate_bags(
        pe_bag,
        pl_bag,
        p_mask,
        has_any_peak_match=ds.cand_has_pk[valid_c],
        compat_pol_match_frac=ds.cand_pol_mf[valid_c],
        compat_add_match_frac=ds.cand_add_mf[valid_c],
        compat_ce_match_frac=ds.cand_ce_mf[valid_c],
        same_pol_mask=sp_bag,
    )

    # Scatter candidate embeddings back into (B_q, C, d)
    ce_q = torch.zeros((bq, c_max, d), dtype=ce_v.dtype, device=dev)
    ml_q = torch.full((bq, c_max), ZERO_MATCH_FLOOR, dtype=ml_v.dtype, device=dev)
    mpl_q = torch.full((bq, c_max), ZERO_MATCH_FLOOR, dtype=mpl_v.dtype, device=dev)
    hpk_q = torch.zeros((bq, c_max), dtype=torch.bool, device=dev)
    ce_q[c_mask] = ce_v
    ml_q[c_mask] = ml_v
    mpl_q[c_mask] = mpl_v
    hpk_q[c_mask] = ds.cand_has_pk[valid_c]

    comp_q = model.compete_query_bags(ce_q, ml_q, mpl_q, c_mask, has_any_peak_match=hpk_q)
    return comp_q, ml_q, mpl_q, c_mask, y, kind, target


@torch.no_grad()
def _predict_val(
    model: C1PeakFormer,
    ds: _GPUQueryBagDataset,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    comp_all = np.full((ds.n_q, ds.c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
    marg_all = np.full((ds.n_q, ds.c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
    amp = ds.device.type == "cuda"
    for i0 in range(0, ds.n_q, batch_size):
        i1 = min(i0 + batch_size, ds.n_q)
        q_idx = torch.arange(i0, i1, device=ds.device, dtype=torch.long)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            comp_q, ml_q, _, _, _, _, _ = _forward_query_batch(
                model, model.encode_scans, model.encode_scan_pairs, ds, q_idx
            )
        comp_all[i0:i1] = comp_q.float().cpu().numpy()
        marg_all[i0:i1] = ml_q.float().cpu().numpy()
    return comp_all, marg_all


def _eval_val_dataset(model: C1PeakFormer, ds: _GPUQueryBagDataset, batch_size: int = 128) -> dict:
    comp_q, marg_q = _predict_val(model, ds, batch_size=batch_size)
    m = ds.q_cand_mask_np
    logits = comp_q[m]
    marg_l = marg_q[m]
    y = ds.q_y_np[m]
    kinds = ds.q_kind_np[m]

    auroc = float(roc_auc_score(y, logits))
    ap = float(average_precision_score(y, logits))
    marg_auroc = float(roc_auc_score(y, marg_l))

    pos_l = logits[y > 0.5]
    tan_l = logits[kinds == 3]
    hard_l = logits[kinds == 0]
    sg_l = logits[kinds == -1]

    tau_sg01 = float(np.quantile(sg_l, 0.999)) if len(sg_l) else 0.0
    tau_tan05 = float(np.quantile(tan_l, 0.995)) if len(tan_l) else 0.0
    tau_hard05 = float(np.quantile(hard_l, 0.995)) if len(hard_l) else 0.0
    tau_cal = max(0.0, tau_sg01, tau_tan05, tau_hard05)

    # Multi-candidate positive query-bag Top-1 accuracy (truth beats ALL rival isomers in same bag)
    multi_pos_mask = (ds.q_target_np < ds.c_max) & (ds.q_cand_mask_np.sum(axis=1) >= 2)
    if multi_pos_mask.any():
        sub_comp = np.where(ds.q_cand_mask_np[multi_pos_mask], comp_q[multi_pos_mask], -1e9)
        sub_marg = np.where(ds.q_cand_mask_np[multi_pos_mask], marg_q[multi_pos_mask], -1e9)
        sub_tgt = ds.q_target_np[multi_pos_mask]
        qbag_top1_comp = float((sub_comp.argmax(axis=1) == sub_tgt).mean())
        qbag_top1_marg = float((sub_marg.argmax(axis=1) == sub_tgt).mean())
    else:
        qbag_top1_comp = 0.0
        qbag_top1_marg = 0.0

    return {
        "auroc": round(auroc, 5),
        "ap": round(ap, 5),
        "marg_auroc": round(marg_auroc, 5),
        "qbag_top1_comp": round(qbag_top1_comp, 5),
        "qbag_top1_marg": round(qbag_top1_marg, 5),
        "tpr_at_0": round(float((pos_l > 0.0).mean()), 4),
        "tan_fp_at_0": round(float((tan_l > 0.0).mean()), 4) if len(tan_l) else 0.0,
        "hard_fp_at_0": round(float((hard_l > 0.0).mean()), 4) if len(hard_l) else 0.0,
        "sg_fp_at_0": round(float((sg_l > 0.0).mean()), 5) if len(sg_l) else 0.0,
        "tau_cal": round(tau_cal, 3),
        "tpr_at_cal": round(float((pos_l > tau_cal).mean()), 4),
        "tan_fp_at_cal": round(float((tan_l > tau_cal).mean()), 4) if len(tan_l) else 0.0,
        "hard_fp_at_cal": round(float((hard_l > tau_cal).mean()), 4) if len(hard_l) else 0.0,
        "sg_fp_at_cal": round(float((sg_l > tau_cal).mean()), 5) if len(sg_l) else 0.0,
    }


def _fit_temperature_calibration(model: C1PeakFormer, ds: _GPUQueryBagDataset) -> dict:
    """Fit 2-parameter Platt/temperature scaling `(cal_temp, cal_bias)` strictly on V4-clean selection validation."""
    comp_q, _ = _predict_val(model, ds)
    m = ds.q_cand_mask_np
    logits_np = comp_q[m]
    y_np = ds.q_y_np[m]
    valid = logits_np > (ZERO_MATCH_FLOOR + 1e-3)

    raw_probs = np.where(valid, 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0))), 0.0)
    pre_ece = _compute_ece(raw_probs, y_np)

    l_t = torch.from_numpy(logits_np[valid]).float()
    y_t = torch.from_numpy(y_np[valid]).float()
    pre_nll = float(F.binary_cross_entropy_with_logits(l_t, y_t).item())

    log_temp = torch.nn.Parameter(torch.tensor(0.0))
    bias = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([log_temp, bias], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 4.0)
        loss = F.binary_cross_entropy_with_logits((l_t + bias) / temp, y_t)
        loss.backward()
        opt.step()

    cal_temp = float(torch.exp(log_temp).clamp(0.25, 4.0).item())
    cal_bias = float(bias.item())
    post_nll = float(F.binary_cross_entropy_with_logits((l_t + cal_bias) / cal_temp, y_t).item())
    cal_probs = np.where(valid, 1.0 / (1.0 + np.exp(-np.clip((logits_np + cal_bias) / cal_temp, -30.0, 30.0))), 0.0)
    post_ece = _compute_ece(cal_probs, y_np)

    with torch.no_grad():
        model.cal_temp.fill_(cal_temp)
        model.cal_bias.fill_(cal_bias)

    return {
        "cal_temp": round(cal_temp, 4),
        "cal_bias": round(cal_bias, 4),
        "pre_nll": round(pre_nll, 5),
        "post_nll": round(post_nll, 5),
        "pre_ece": round(pre_ece, 5),
        "post_ece": round(post_ece, 5),
    }


def _mrr_np500(
    base_df: pl.DataFrame,
    c1_ik_df: pl.DataFrame,
    n_bags: int,
    p_thr: float,
    w: float,
    mp: int,
    mmode: str = "none",
    mthr: float = 0.0,
    mscale: float = 0.20,
) -> dict:
    c1_agg = compute_c1_fusion_boost(
        c1_ik_df,
        prob_thresh=p_thr,
        weight=w,
        min_peaks=mp,
        margin_mode=mmode,
        margin_thresh=mthr,
        margin_scale=mscale,
    )
    df = base_df.join(c1_agg, on=["bag_id", "ik14"], how="left").with_columns(
        (pl.col("specuni_rag") + pl.col("_boost").fill_null(0.0)).alias("_sc")
    )
    r = df.with_columns(pl.col("_sc").rank(method="ordinal", descending=True).over("bag_id").alias("_rk"))
    t = r.filter("is_true").group_by("bag_id").agg(pl.col("_rk").min().alias("_rk"))
    mrr = float(t.filter(pl.col("_rk") <= 25).select((1.0 / pl.col("_rk")).sum()).item() or 0.0) / float(n_bags)
    top1 = float(t.filter(pl.col("_rk") == 1).height) / float(n_bags)
    return {"mrr": round(mrr, 5), "top1": round(top1, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/c1_peakformer_v2_20261201")
    ap.add_argument("--ckpt-dir", type=Path, default=RUNS / "c1_matcher/peakformer_v2")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--n-q-pos-multi", type=int, default=30000)
    ap.add_argument("--n-q-pos-solo", type=int, default=10000)
    ap.add_argument("--n-q-neg-iso", type=int, default=24000)
    ap.add_argument("--n-q-neg-sg", type=int, default=6000)
    ap.add_argument("--hard-neg-frac", type=float, default=0.80)
    ap.add_argument("--m-max-train", type=int, default=10)
    ap.add_argument("--no-suppress-only", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    suppress_only = not args.no_suppress_only
    print(
        f"[c1_peakformer v2] device={device} threads={n_threads} suppress_only={suppress_only} "
        f"hard_neg_frac={args.hard_neg_frac} bs={args.batch_size}",
        flush=True,
    )

    # 1. Load V4-clean pools
    store = SpectrumStore(DATA / census.LIBRARY)
    meta, components, fit_scans, sel_scans, held_owners, (fit_blocked, eval_blocked), key_to_smiles = (
        _load_v4_guard_and_components(store)
    )
    morgan_root = DATA / "cache/rdkit-2026.03.3/morgan2-2048"

    fit_df = meta.filter(
        pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(fit_scans, dtype=pl.Int64).implode())
        & pl.col("high_res")
        & (pl.col("key").str.len_bytes() == 14)
        & ~pl.col("key").is_in(pl.Series(list(fit_blocked), dtype=pl.String).implode())
        & ~pl.col("mol_id").is_in(pl.Series(held_owners).implode())
        & (pl.col("n_peaks") >= 2)
    ).with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))

    val_df = meta.filter(
        pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(sel_scans, dtype=pl.Int64).implode())
        & pl.col("high_res")
        & (pl.col("key").str.len_bytes() == 14)
        & ~pl.col("key").is_in(pl.Series(list(eval_blocked), dtype=pl.String).implode())
        & (pl.col("n_peaks") >= 2)
    ).with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))

    fit_keys = set(fit_df["key"].unique().to_list())
    val_keys = set(val_df["key"].unique().to_list())
    assert len(fit_keys & eval_blocked) == 0, "LEAK: fit overlaps eval_blocked!"
    assert len(val_keys & eval_blocked) == 0, "LEAK: val overlaps eval_blocked!"
    assert len(fit_keys & val_keys) == 0, "LEAK: fit overlaps val!"
    print(f"[v4-clean] fit: {fit_df.height} scans ({len(fit_keys)} keys) | val: {val_df.height} scans ({len(val_keys)} keys)", flush=True)

    # 2. Sample & pack GPU-resident competitive query-bag datasets
    t_data = time.monotonic()
    cfg = C1PeakFormerConfig(
        d_model=160,
        n_heads=4,
        n_self_layers=1,
        n_cross_layers=2,
        d_ff=320,
        dropout=0.10,
        p_max=DEFAULT_P_MAX,
        m_max=DEFAULT_M_MAX,
        suppress_only=suppress_only,
    )
    tr_qbags, tr_stats = _sample_query_bags_from_pool(
        fit_df, store, components, key_to_smiles, morgan_root,
        n_q_pos_multi=args.n_q_pos_multi,
        n_q_pos_solo=args.n_q_pos_solo,
        n_q_neg_iso=args.n_q_neg_iso,
        n_q_neg_sg=args.n_q_neg_sg,
        c_max=8,
        max_raw_pairs=16,
        hard_neg_frac=args.hard_neg_frac,
        seed=args.seed,
    )
    va_qbags, va_stats = _sample_query_bags_from_pool(
        val_df, store, components, key_to_smiles, morgan_root,
        n_q_pos_multi=1500,
        n_q_pos_solo=500,
        n_q_neg_iso=5000,
        n_q_neg_sg=1500,
        c_max=8,
        max_raw_pairs=16,
        hard_neg_frac=args.hard_neg_frac,
        seed=args.seed + 1,
    )
    tr_ds = _GPUQueryBagDataset(tr_qbags, store, device, p_max=cfg.p_max, m_max=args.m_max_train, c_max=8)
    va_ds = _GPUQueryBagDataset(va_qbags, store, device, p_max=cfg.p_max, m_max=cfg.m_max, c_max=8)
    del tr_qbags, va_qbags
    data_s = time.monotonic() - t_data
    print(
        f"[data] built in {data_s:.1f}s | train={tr_ds.n_q:,} q-bags ({tr_ds.n_cands:,} cands, "
        f"{tr_ds.n_uniq_pairs:,} pairs, {tr_ds.n_uniq_scans:,} scans) {tr_stats} | "
        f"val={va_ds.n_q:,} q-bags ({va_ds.n_cands:,} cands, {va_ds.n_uniq_pairs:,} pairs)",
        flush=True,
    )

    # 3. Train C1PeakFormer with BF16 + torch.compile + EMA + joint BCE/FP/Listwise CE
    model = C1PeakFormer(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] C1PeakFormer n_params={n_params:,}", flush=True)

    if device.type == "cuda" and not args.no_compile:
        enc_scans_fn = torch.compile(model.encode_scans, dynamic=True)
        enc_pairs_fn = torch.compile(model.encode_scan_pairs, dynamic=True)
    else:
        enc_scans_fn = model.encode_scans
        enc_pairs_fn = model.encode_scan_pairs

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = max(1, (tr_ds.n_q + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(200, total_steps // 10)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    best_score = -1.0
    best_val = {}
    best_state = None
    amp = device.type == "cuda"

    t_tr = time.monotonic()
    for ep in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        perm = torch.randperm(tr_ds.n_q, device=device)
        loss_accum = torch.zeros((), device=device)
        n_steps = 0

        for i0 in range(0, tr_ds.n_q, args.batch_size):
            q_idx = perm[i0 : i0 + args.batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                comp_q, ml_q, mpl_q, c_mask, y, kind, target = _forward_query_batch(
                    model, enc_scans_fn, enc_pairs_fn, tr_ds, q_idx
                )
                # Valid-candidate masks
                c_comp = comp_q[c_mask]
                c_marg = ml_q[c_mask]
                c_mpl = mpl_q[c_mask]
                c_y = y[c_mask]
                c_k = kind[c_mask]

                fp_w = torch.where(
                    c_k == 3,
                    torch.full_like(c_comp, 0.75),
                    torch.where(c_k == -1, torch.full_like(c_comp, 1.0), torch.full_like(c_comp, 0.50)),
                )
                bce_comp = F.binary_cross_entropy_with_logits(c_comp, c_y, reduction="none")
                fp_comp = (1.0 - c_y) * fp_w * F.relu(c_comp + 0.5).pow(2)
                loss_comp = (bce_comp + fp_comp).mean()

                bce_marg = F.binary_cross_entropy_with_logits(c_marg, c_y, reduction="none")
                fp_marg = (1.0 - c_y) * fp_w * F.relu(c_marg + 0.5).pow(2)
                loss_marg = (bce_marg + fp_marg).mean()

                loss_pair = F.binary_cross_entropy_with_logits(c_mpl, c_y)

                # (C+1)-way absent-option listwise CE over [comp_1, ..., comp_C, null_logit]
                masked_comp = torch.where(c_mask, comp_q.float(), torch.full_like(comp_q.float(), -1e4))
                null_col = model.null_logit.float().view(1, 1).expand(comp_q.shape[0], 1)
                list_logits = torch.cat([masked_comp, null_col], dim=-1)
                loss_list = F.cross_entropy(list_logits, target)

                loss = loss_comp + 0.5 * loss_marg + 0.5 * loss_list + 0.20 * loss_pair

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_e, p_m in zip(ema.parameters(), model.parameters(), strict=True):
                    p_e.data.mul_(0.995).add_(p_m.data, alpha=0.005)
            loss_accum += loss.detach()
            n_steps += 1

        val_m = _eval_val_dataset(ema, va_ds)
        sel_metric = val_m["tpr_at_cal"] + 0.5 * val_m["ap"] + 0.5 * val_m["qbag_top1_comp"]
        if sel_metric > best_score:
            best_score = sel_metric
            best_val = val_m
            best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        ep_s = time.monotonic() - t_ep
        print(
            f"[ep {ep:02d}/{args.epochs} {ep_s:.1f}s] loss={float(loss_accum.item())/n_steps:.4f} "
            f"| val_ap={val_m['ap']:.5f} auroc={val_m['auroc']:.5f} (marg={val_m['marg_auroc']:.5f}) "
            f"qbagT1={val_m['qbag_top1_comp']*100:.2f}% (marg={val_m['qbag_top1_marg']*100:.2f}%) "
            f"tpr@cal={val_m['tpr_at_cal']:.4f} (tau={val_m['tau_cal']:.2f} tanFP={val_m['tan_fp_at_cal']:.4f} "
            f"sgFP={val_m['sg_fp_at_cal']:.5f})",
            flush=True,
        )

    train_s = time.monotonic() - t_tr
    assert best_state is not None
    ema.load_state_dict(best_state)
    ema.to(device).eval()

    cal_info = _fit_temperature_calibration(ema, va_ds)
    best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
    ckpt_path = args.ckpt_dir / "best.pt"
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "state_dict": best_state,
            "val_metrics": best_val,
            "calibration": cal_info,
            "n_params": n_params,
        },
        ckpt_path,
    )
    print(f"[train] done in {train_s:.1f}s | n_params={n_params:,} | cal={cal_info} | best_val={best_val}", flush=True)

    train_peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    del tr_ds, va_ds, model, opt, sched, enc_scans_fn, enc_pairs_fn
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # 4. W1 Evaluation (exact V4-clean c1-w1-cross-adduct pairs + SwapGuard control)
    w1_pairs = pl.read_parquet(DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/pairs.parquet")
    cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    if cont_path.exists():
        cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"])
        if cw.height:
            w1_pairs = w1_pairs.join(
                cw.rename({"reference_row": "lib_row"}), on=["query_row", "lib_row"], how="anti"
            )
    t_w1 = time.monotonic()
    w1_c1 = score_candidate_pairs_peakformer(w1_pairs, store, store, ema, device, m_max=DEFAULT_M_MAX)
    w1_score_s = time.monotonic() - t_w1
    infer_peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    w1_c1.write_parquet(args.out_dir / "w1_c1_scores.parquet")

    w1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/lists_s3.parquet", columns=["bag_id", "row", "ik14", "key"])
    w1_c1_ik = w1_c1.join(w1_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left")

    # Exact SwapGuard permuted-spectrum control
    w1_bags_df = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet", columns=["bag_id", "spectra"])
    bag_ids_sorted = w1_bags_df["bag_id"].sort().to_list()
    shift_map = {bag_ids_sorted[i]: bag_ids_sorted[(i + 137) % len(bag_ids_sorted)] for i in range(len(bag_ids_sorted))}
    perm_bags = w1_bags_df.with_columns(bag_id=pl.col("bag_id").replace_strict(shift_map))
    elig_ref = meta.filter(pl.col("spec_row").cast(pl.Int64).is_in(w1_pairs["lib_row"].unique().implode()))
    sg_pairs = _c1_pairs(
        perm_bags, w1_lists.select("bag_id", "row", "key"), meta, elig_ref, components, precursor_da=0.02, cross_adduct=True
    )
    sg_c1 = score_candidate_pairs_peakformer(sg_pairs, store, store, ema, device, m_max=DEFAULT_M_MAX)

    pack = load_w1_pack(DATA, include_v3=True)
    strict_q = pack.queries.filter("guarded")
    truth_ca = (
        w1_c1_ik.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()
    )
    truth_in_ca_bags = set(truth_ca["bag_id"].to_list())
    strict_bag_set = set(strict_q["bag_id"].to_list())
    sg_strict = sg_c1.filter(pl.col("bag_id").is_in(list(strict_bag_set)))

    # Standalone W1 discrimination (comp_logit vs marg_logit)
    w1_strict_cands = (
        w1_c1_ik.filter(pl.col("bag_id").is_in(list(strict_bag_set)))
        .join(strict_q.select("bag_id", "truth_key"), on="bag_id", how="left")
        .with_columns((pl.col("key") == pl.col("truth_key")).alias("is_true"))
    )
    y_w1 = w1_strict_cands["is_true"].to_numpy()
    w1_stand_auroc = float(roc_auc_score(y_w1, w1_strict_cands["c1_logit"].to_numpy()))
    w1_stand_ap = float(average_precision_score(y_w1, w1_strict_cands["c1_logit"].to_numpy()))
    w1_marg_auroc = float(roc_auc_score(y_w1, w1_strict_cands["c1_marg_logit"].to_numpy()))
    w1_marg_ap = float(average_precision_score(y_w1, w1_strict_cands["c1_marg_logit"].to_numpy()))

    def _win_rate(col: str) -> float:
        sb = (
            w1_strict_cands.group_by("bag_id")
            .agg(
                pl.col(col).filter("is_true").max().alias("t_l"),
                pl.col(col).filter(~pl.col("is_true")).max().fill_null(ZERO_MATCH_FLOOR - 1.0).alias("f_l"),
            )
            .filter(pl.col("t_l").is_not_null())
        )
        return float((sb["t_l"] > sb["f_l"]).mean()) if sb.height else 0.0

    w1_stand_win = _win_rate("c1_logit")
    w1_marg_win = _win_rate("c1_marg_logit")

    # Bag-level TP vs all-negative bag FP diagnostic (n=1,669 all-negative W1 bags)
    w1_bag_diag_df = w1_strict_cands.group_by("bag_id").agg(
        pl.col("is_true").any().alias("has_true"),
        pl.when(pl.col("c1_max_n_matched") >= 2)
        .then(pl.col("c1_prob"))
        .otherwise(0.0)
        .filter("is_true")
        .max()
        .fill_null(0.0)
        .alias("true_p"),
        pl.when(pl.col("c1_max_n_matched") >= 2)
        .then(pl.col("c1_prob"))
        .otherwise(0.0)
        .max()
        .fill_null(0.0)
        .alias("max_p"),
    )
    pos_b_df = w1_bag_diag_df.filter("has_true")
    neg_b_df = w1_bag_diag_df.filter(~pl.col("has_true"))
    w1_allneg_diag = {"n_pos_bags": int(pos_b_df.height), "n_allneg_bags": int(neg_b_df.height), "by_thresh": {}}
    for thr in (0.35, 0.50, 0.65, 0.80, 0.85, 0.90):
        tp_b = int((pos_b_df["true_p"] >= thr).sum())
        fp_b = int((neg_b_df["max_p"] >= thr).sum())
        w1_allneg_diag["by_thresh"][f"p>={thr:.2f}"] = {
            "tp_bags": tp_b,
            "allneg_fp_bags": fp_b,
            "allneg_fp_pct": round(100.0 * fp_b / max(1, neg_b_df.height), 2),
        }

    print(
        f"[w1] scored {w1_pairs.height:,} pairs ({w1_c1.height:,} cand-bags, {len(truth_in_ca_bags)} truth_IN_ca) "
        f"in {w1_score_s:.2f}s (est Kaggle 400q: {w1_score_s * 400 / 2736:.2f}s, infer VRAM: {infer_peak_gib:.2f} GiB) | "
        f"comp AUROC={w1_stand_auroc:.5f} AP={w1_stand_ap:.5f} win_rate={w1_stand_win*100:.2f}% | "
        f"marg AUROC={w1_marg_auroc:.5f} AP={w1_marg_ap:.5f} win_rate={w1_marg_win*100:.2f}%",
        flush=True,
    )
    print(f"[w1_allneg_diag] {w1_allneg_diag}", flush=True)

    # 5. Load base rankers: v9_clean, SpecUni data10x_v1, data10x_v3, v7-arch, v8-recycle
    v7_w1 = pl.read_parquet(DATA / "tmp/specuni_v7_arch_20261130/eval_full/w1.parquet")
    v8_w1 = pl.read_parquet(DATA / "tmp/specuni_v8_recycle_20261130/eval_full/w1.parquet")
    d10_v1_w1 = pl.read_parquet(DATA / "tmp/specuni_data10x_v1_20261201/eval_full/w1.parquet")
    d10_v3_w1 = pl.read_parquet(DATA / "tmp/specuni_data10x_v3_20261201/eval_full/w1.parquet")

    extra = build_plugin_manifest(specuni={"w1": DATA / "tmp/specuni_v7_arch_20261130/eval_full/w1.parquet"})
    w1_unify = load_w1_held_panel(DATA, extra_plugins=extra["w1"])
    v9_bundle = load_bundle(DATA / "tmp/v9_release_20261130/ablations/v9_clean_su234_s2anchor/model_bundle.json")
    sf_w = slotfill.Weights.load(DATA / v9_bundle.slot_fill_weights_rel)
    v9_sc, _ = score_bundle(w1_unify.slots, v9_bundle, sf_w, arm="arm2")
    v9_w1 = pl.DataFrame(
        {
            "bag_id": w1_unify.slots["qid"].cast(pl.Int64),
            "ik14": w1_unify.slots["ik14"],
            "v9_clean": v9_sc.astype(np.float32),
        }
    )

    sweeps = [
        ("add_p0.20_w15", 0.20, 15.0, 2, "none", 0.0, 0.20),
        ("add_p0.25_w15", 0.25, 15.0, 2, "none", 0.0, 0.20),
        ("add_p0.35_w20", 0.35, 20.0, 2, "none", 0.0, 0.20),
        ("add_p0.50_w20", 0.50, 20.0, 2, "none", 0.0, 0.20),
        ("add_p0.65_w25", 0.65, 25.0, 2, "none", 0.0, 0.20),
        ("add_p0.80_w35", 0.80, 35.0, 2, "none", 0.0, 0.20),
        ("add_p0.85_w40", 0.85, 40.0, 2, "none", 0.0, 0.20),
        ("add_p0.90_w40", 0.90, 40.0, 2, "none", 0.0, 0.20),
        ("soft_p0.30_s0.20_w25", 0.30, 25.0, 2, "soft", 0.0, 0.20),
        ("soft_p0.40_s0.20_w30", 0.40, 30.0, 2, "soft", 0.0, 0.20),
        ("soft_p0.50_s0.20_w35", 0.50, 35.0, 2, "soft", 0.0, 0.20),
        ("soft_p0.60_s0.25_w40", 0.60, 40.0, 2, "soft", 0.0, 0.25),
        ("gate_p0.50_m0.10_w30", 0.50, 30.0, 2, "gate", 0.10, 0.20),
        ("gate_p0.60_m0.10_w35", 0.60, 35.0, 2, "gate", 0.10, 0.20),
    ]

    def _run_panel_sweeps(base_df: pl.DataFrame, col: str, c1_df: pl.DataFrame) -> dict:
        res = {
            "baseline": _eval_w1_fusion(pack, base_df, col, c1_df.head(0), truth_in_ca_bags, prob_thresh=1.0, weight=0.0)
        }
        for name, p_thr, w, mp, mmode, mthr, mscale in sweeps:
            res[name] = _eval_w1_fusion(
                pack, base_df, col, c1_df, truth_in_ca_bags,
                prob_thresh=p_thr, weight=w, min_peaks=mp, margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale,
            )
        return res

    v9_results = _run_panel_sweeps(v9_w1, "v9_clean", w1_c1_ik)
    d10v1_results = _run_panel_sweeps(d10_v1_w1, "specuni_rag", w1_c1_ik)
    d10v3_results = _run_panel_sweeps(d10_v3_w1, "specuni_rag", w1_c1_ik)
    v7_results = _run_panel_sweeps(v7_w1, "specuni_rag", w1_c1_ik)
    v8_results = _run_panel_sweeps(v8_w1, "specuni_rag", w1_c1_ik)

    # Head-to-head v3 comparison on data10x_v1 & data10x_v3 (v3 scores already cached)
    v3_scores_path = DATA / "tmp/c1_matcher_v3_20261201/w1_c1_scores.parquet"
    v3_d10v1 = {}
    v3_d10v3 = {}
    if v3_scores_path.exists():
        v3_c1 = pl.read_parquet(v3_scores_path).join(
            w1_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left"
        )
        for name, p_thr, w, mp, mmode, mthr, mscale in [
            ("add_p0.25_w15", 0.25, 15.0, 2, "none", 0.0, 0.20),
            ("add_p0.80_w35", 0.80, 35.0, 2, "none", 0.0, 0.20),
            ("soft_p0.60_s0.25_w40", 0.60, 40.0, 2, "soft", 0.0, 0.25),
        ]:
            v3_d10v1[name] = _eval_w1_fusion(
                pack, d10_v1_w1, "specuni_rag", v3_c1, truth_in_ca_bags,
                prob_thresh=p_thr, weight=w, min_peaks=mp, margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale,
            )
            v3_d10v3[name] = _eval_w1_fusion(
                pack, d10_v3_w1, "specuni_rag", v3_c1, truth_in_ca_bags,
                prob_thresh=p_thr, weight=w, min_peaks=mp, margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale,
            )

    sg_results = {}
    for name, p_thr, w, mp, mmode, mthr, mscale in sweeps:
        sg_boost = compute_c1_fusion_boost(
            sg_strict, prob_thresh=p_thr, weight=w, min_peaks=mp,
            margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale, id_col="key",
        )
        fp_bags = sg_boost.filter(pl.col("_boost") > 0.0)["bag_id"].n_unique() if not sg_boost.is_empty() else 0
        sg_results[name] = {"fp_bags": int(fp_bags), "fp_pct": round(100.0 * fp_bags / strict_q.height, 4)}

    # 6. NP500-k128 zero-degradation check (V4-clean: eval_blocked keys excluded from reference library)
    np_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
    np_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet")
    np_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/lists_s3.parquet")
    np_qmeta = np_qstore.meta.with_row_index("spec_row").select(
        query_row=pl.col("spec_row").cast(pl.Int64),
        query_precursor="precursor_mz",
        mode="mode",
        adduct="adduct",
    )
    np_q = (
        np_bags.select("bag_id", "spectra")
        .explode("spectra", empty_as_null=False)
        .rename({"spectra": "query_row"})
        .cast({"query_row": pl.Int64})
        .join(np_qmeta, on="query_row", how="left")
    )
    np_ref = (
        meta.filter(
            pl.col("high_res")
            & (pl.col("key").str.len_bytes() == 14)
            & ~pl.col("key").is_in(pl.Series(list(eval_blocked), dtype=pl.String).implode())
        )
        .select("key", "mode", "adduct", lib_row=pl.col("spec_row").cast(pl.Int64), ref_precursor="precursor_mz")
    )
    from casmi.chem import parse_adduct as _parse_adduct
    ad_masses = {}
    for name in pl.concat([np_q["adduct"], np_ref["adduct"]]).drop_nulls().unique():
        ion = _parse_adduct(name)
        if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1:
            ad_masses[name] = ion.neutral_mass(0)
    np_q = np_q.with_columns(q_neu=pl.col("query_precursor") + pl.col("adduct").replace_strict(ad_masses, default=None, return_dtype=pl.Float64))
    np_ref = np_ref.with_columns(r_neu=pl.col("ref_precursor") + pl.col("adduct").replace_strict(ad_masses, default=None, return_dtype=pl.Float64))
    np_pairs = (
        np_lists.select("bag_id", "row", "key")
        .filter((pl.col("key").str.len_bytes() == 14) & pl.col("key").is_in(np_ref["key"].unique().implode()))
        .join(np_q, on="bag_id")
        .join(np_ref, on=["key", "mode"])
        .filter(
            ((pl.col("adduct") == pl.col("adduct_right")) & ((pl.col("query_precursor") - pl.col("ref_precursor")).abs() <= 0.02))
            | ((pl.col("q_neu") - pl.col("r_neu")).abs() <= 0.02)
        )
        .select("bag_id", "row", "key", "query_row", "lib_row")
        .unique()
    )
    np_c1 = score_candidate_pairs_peakformer(np_pairs, np_qstore, store, ema, device, m_max=DEFAULT_M_MAX)
    np_c1_ik = np_c1.join(np_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left")

    v7_np = pl.read_parquet(DATA / "tmp/specuni_v7_arch_20261130/eval_full/np500_k128.parquet")
    d10v1_np = pl.read_parquet(DATA / "tmp/specuni_data10x_v1_20261201/eval_full/np500_k128.parquet")
    d10v3_np = pl.read_parquet(DATA / "tmp/specuni_data10x_v3_20261201/eval_full/np500_k128.parquet")
    n_np = np_bags.height
    np500_res = {
        "n_pairs": int(np_pairs.height),
        "n_cand_bags": int(np_c1.height),
        "v7_baseline": _mrr_np500(v7_np, np_c1_ik.head(0), n_np, 1.0, 0.0, 2),
        "d10v1_baseline": _mrr_np500(d10v1_np, np_c1_ik.head(0), n_np, 1.0, 0.0, 2),
        "d10v3_baseline": _mrr_np500(d10v3_np, np_c1_ik.head(0), n_np, 1.0, 0.0, 2),
    }
    for name, p_thr, w, mp, mmode, mthr, mscale in sweeps:
        np500_res[f"v7_{name}"] = _mrr_np500(v7_np, np_c1_ik, n_np, p_thr, w, mp, mmode, mthr, mscale)
        np500_res[f"d10v1_{name}"] = _mrr_np500(d10v1_np, np_c1_ik, n_np, p_thr, w, mp, mmode, mthr, mscale)
        np500_res[f"d10v3_{name}"] = _mrr_np500(d10v3_np, np_c1_ik, n_np, p_thr, w, mp, mmode, mthr, mscale)

    report = {
        "n_params": n_params,
        "cfg": cfg.to_dict(),
        "train_sampling_stats": tr_stats,
        "val_sampling_stats": va_stats,
        "timing_s": {
            "data_build_s": round(data_s, 2),
            "train_s": round(train_s, 2),
            "w1_score_s": round(w1_score_s, 2),
            "est_kaggle_400q_s": round(w1_score_s * 400.0 / 2736.0, 2),
            "total_s": round(time.monotonic() - t0, 2),
        },
        "vram_gib": {
            "train_peak": round(train_peak_gib, 3),
            "infer_peak": round(infer_peak_gib, 3),
        },
        "v4_val_selection": best_val,
        "calibration": cal_info,
        "w1_pairs": int(w1_pairs.height),
        "w1_cand_bags": int(w1_c1.height),
        "w1_standalone": {
            "comp_auroc": round(w1_stand_auroc, 5),
            "comp_ap": round(w1_stand_ap, 5),
            "comp_truth_in_ca_win_rate": round(w1_stand_win, 5),
            "marg_auroc": round(w1_marg_auroc, 5),
            "marg_ap": round(w1_marg_ap, 5),
            "marg_truth_in_ca_win_rate": round(w1_marg_win, 5),
        },
        "w1_allneg_diag": w1_allneg_diag,
        "truth_IN_ca_n": len(truth_in_ca_bags),
        "swapguard_perm_fp": sg_results,
        "v9_clean": v9_results,
        "specuni_data10x_v1": d10v1_results,
        "specuni_data10x_v3": d10v3_results,
        "specuni_v7_arch": v7_results,
        "specuni_v8_recycle": v8_results,
        "v3_ref_data10x_v1": v3_d10v1,
        "v3_ref_data10x_v3": v3_d10v3,
        "np500_k128": np500_res,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))

    def _print_table(title: str, res_dict: dict, np_prefix: str) -> None:
        np_base = np500_res[f"{np_prefix}_baseline"]["mrr"]
        print(f"\n=== SUMMARY ({title}) ===", flush=True)
        for k, r in res_dict.items():
            sg = sg_results.get(k, {"fp_bags": 0})
            np_m = np500_res.get(f"{np_prefix}_{k}", np500_res[f"{np_prefix}_baseline"])["mrr"]
            print(
                f"  {k:22s} | strict={r['strict_2736']['mrr']:.5f} (T1 {r['strict_2736']['top1']*100:.2f}%) "
                f"| C1={r['C1_175']['mrr']:.5f} (T1 {r['C1_175']['top1']*100:.2f}%) "
                f"| IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%) "
                f"| disj0={r['disjoint_exact0']['mrr']:.5f} | e180={r['e180']['mrr']:.5f} "
                f"| NP500={np_m:.5f} ({np_m - np_base:+.5f}) | SG_FP={sg['fp_bags']}/{strict_q.height}",
                flush=True,
            )

    _print_table("v9_clean / v8_unify W1 + v7 NP500", v9_results, "v7")
    _print_table("SpecUni data10x_v1 W1 + NP500", d10v1_results, "d10v1")
    _print_table("SpecUni data10x_v3 W1 + NP500", d10v3_results, "d10v3")
    _print_table("SpecUni v7-arch W1 + NP500", v7_results, "v7")
    if v3_d10v1:
        print("\n=== v3 BASELINE REFERENCE (data10x_v1 / data10x_v3) ===", flush=True)
        for k, r in v3_d10v1.items():
            print(f"  v3 d10v1 {k:20s} | strict={r['strict_2736']['mrr']:.5f} | C1={r['C1_175']['mrr']:.5f} | IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%)", flush=True)
        for k, r in v3_d10v3.items():
            print(f"  v3 d10v3 {k:20s} | strict={r['strict_2736']['mrr']:.5f} | C1={r['C1_175']['mrr']:.5f} | IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
