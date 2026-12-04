"""Train `SpecEmbed-ANN v3` (Co-Trained `library_open_v2` + `2.44M` Distilled Dual-Pol `timsTOF`
COCONUT+LOTUS NPs + 50% CE-Dropout + Multi-Scan Bag Gate + C1/Analog Dual-Objective Embedder).

Strictly V4-clean (`v4_leak_check == 0` across ALL training keys), ZERO NIST, ZERO `pc_sids`,
NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import compile_cache, usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    MAX_ADDUCT_ID,
    SpecEmbedEncoderV3,
    SpecEmbedV3Config,
    adduct_neutral_offset_lut,
    extract_mean_ce_ev,
    pool_bag_embeddings,
)
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.denoise import (  # noqa: E402
    ABOVE_PMZ_DA,
    DEFECT_NEG_INTERCEPT,
    DEFECT_NEG_SLOPE,
    DEFECT_POS_INTERCEPT,
    DEFECT_POS_SLOPE,
    RINGING_MAX_DA,
    RINGING_MIN_DA,
)
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel  # noqa: E402
from scripts.analogs.train_eval_specembed_ann import _gpu_tanimoto_matrix  # noqa: E402

PROTON_MASS = 1.007276466621
DISTILL_CH_CE = np.array([20.0, 40.0, 60.0, 20.0, 40.0, 60.0], dtype=np.float32)
DISTILL_CH_POL = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)


@njit(cache=True)
def _xorshift64(state: np.uint64) -> tuple[np.uint64, float]:
    state ^= state >> np.uint64(12)
    state ^= state << np.uint64(25)
    state ^= state >> np.uint64(27)
    u = float((state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return state, u


@njit(cache=True)
def _popcount_u64(x: np.uint64) -> int:
    c = 0
    v = x
    while v != np.uint64(0):
        v &= v - np.uint64(1)
        c += 1
    return c


@njit(cache=True)
def _pair_tanimoto_u64(fp_a: np.ndarray, pop_a: int, fp_b: np.ndarray, pop_b: int) -> float:
    if pop_a <= 0 or pop_b <= 0:
        return 0.0
    inter = 0
    for j in range(fp_a.shape[0]):
        inter += _popcount_u64(fp_a[j] & fp_b[j])
    denom = pop_a + pop_b - inter
    if denom <= 0:
        return 0.0
    return float(inter) / float(denom)


@njit(cache=True)
def _pick_real_scan_idx(
    lo: int,
    hi: int,
    scan_pol: np.ndarray,
    scan_add: np.ndarray,
    avoid_pos: int,
    avoid_pol: int,
    avoid_add: int,
    prefer_cross: bool,
    state: np.uint64,
) -> tuple[int, np.uint64]:
    n_s = hi - lo
    if n_s <= 1:
        return lo, state
    best_p = -1
    if prefer_cross:
        # First prefer opposite polarity
        n_xp = 0
        for pos in range(lo, hi):
            if pos != avoid_pos and scan_pol[pos] != avoid_pol:
                n_xp += 1
        if n_xp > 0:
            state, u = _xorshift64(state)
            pick = int(u * n_xp)
            if pick >= n_xp:
                pick = n_xp - 1
            seen = 0
            for pos in range(lo, hi):
                if pos != avoid_pos and scan_pol[pos] != avoid_pol:
                    if seen == pick:
                        best_p = pos
                        break
                    seen += 1
        else:
            # Else prefer different adduct
            n_xa = 0
            for pos in range(lo, hi):
                if pos != avoid_pos and scan_add[pos] != avoid_add:
                    n_xa += 1
            if n_xa > 0:
                state, u = _xorshift64(state)
                pick = int(u * n_xa)
                if pick >= n_xa:
                    pick = n_xa - 1
                seen = 0
                for pos in range(lo, hi):
                    if pos != avoid_pos and scan_add[pos] != avoid_add:
                        if seen == pick:
                            best_p = pos
                            break
                        seen += 1
    if best_p < 0:
        state, u = _xorshift64(state)
        if avoid_pos >= lo and avoid_pos < hi:
            off_p = int(u * (n_s - 1))
            if off_p >= n_s - 1:
                off_p = n_s - 2
            best_p = lo + off_p + (1 if (lo + off_p) >= avoid_pos else 0)
        else:
            off_p = int(u * n_s)
            if off_p >= n_s:
                off_p = n_s - 1
            best_p = lo + off_p
    return best_p, state


@njit(cache=True)
def _sample_v3_batch_plan(
    cdf: np.ndarray,
    real_off: np.ndarray,
    real_scans: np.ndarray,
    real_pol: np.ndarray,
    real_add: np.ndarray,
    distill_row: np.ndarray,
    xmass_oidx: np.ndarray,
    xmass_cnt: np.ndarray,
    owner_mass: np.ndarray,
    mass_sorted: np.ndarray,
    mass_order: np.ndarray,
    owner_fp: np.ndarray,
    owner_pop: np.ndarray,
    b_anchor: int,
    ce_drop_prob: float,
    seed: np.uint64,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Sample fixed-size `5 * b_anchor` (`1280`) scan descriptors pooled into `4 * b_anchor` (`1024`) bags.

    Bag layout (`n_bags = 4 * b_anchor`):
      - `[0 .. b_anchor)`: Anchors `A` (first `b_anchor // 2` get 2 scans, rest 1 scan -> `1.5 * b_anchor` scans)
      - `[b_anchor .. 2*b_anchor)`: Same-mol positive views `V` (first `b_anchor // 2` get 2 scans -> `1.5 * b_anchor` scans)
      - `[2*b_anchor .. 3*b_anchor)`: Cross-mass structural analogs `X` (`1 * b_anchor` scans)
      - `[3*b_anchor .. 4*b_anchor)`: Hard negatives `H` (50% tight `<=0.02 Da` isomers, 50% `<=2.0 Da` low-Tan -> `1 * b_anchor` scans)

    Returns:
      - `scan_src`: `(M,)` int8 (`0` = real `library_open_v2`, `1` = distilled `timsTOF`)
      - `scan_row`: `(M,)` int64 (store row if real, distill mol idx if distilled)
      - `scan_ch`: `(M,)` int8 (0..5 channel if distilled, -1 if real)
      - `scan_aug`: `(M,)` bool
      - `scan_ce_drop`: `(M,)` bool (bag-level 50% CE-dropout)
      - `scan_bag_id`: `(M,)` int64 in `[0, 4 * b_anchor)`
      - `bag_owner`: `(4 * b_anchor,)` int64 owner index
      - `bag_is_real_anchor`: `(4 * b_anchor,)` bool
    """
    n_owners = len(cdf)
    n_two = b_anchor // 2
    n_bags = 4 * b_anchor
    n_scans_total = 5 * b_anchor  # 1.5 + 1.5 + 1.0 + 1.0

    scan_src = np.zeros(n_scans_total, dtype=np.int8)
    scan_row = np.zeros(n_scans_total, dtype=np.int64)
    scan_ch = np.full(n_scans_total, -1, dtype=np.int8)
    scan_aug = np.zeros(n_scans_total, dtype=np.bool_)
    scan_ce_drop = np.zeros(n_scans_total, dtype=np.bool_)
    scan_bag_id = np.zeros(n_scans_total, dtype=np.int64)
    bag_owner = np.zeros(n_bags, dtype=np.int64)
    bag_is_real = np.zeros(n_bags, dtype=np.bool_)

    state = seed ^ np.uint64(0xD1B54A32D192ED03)
    s_ptr = 0

    anchors = np.empty(b_anchor, dtype=np.int64)
    # Track first scan info of each anchor to force cross-pol / cross-CE / cross-domain in View V
    a_first_src = np.zeros(b_anchor, dtype=np.int8)
    a_first_pos = np.full(b_anchor, -1, dtype=np.int64)
    a_first_pol = np.zeros(b_anchor, dtype=np.int64)
    a_first_add = np.zeros(b_anchor, dtype=np.int64)
    a_first_ch = np.full(b_anchor, -1, dtype=np.int8)

    # 1. Sample Anchors A (`bag_id = 0 .. b_anchor - 1`)
    for i in range(b_anchor):
        state, u = _xorshift64(state)
        oi = int(np.searchsorted(cdf, u, side="right"))
        if oi >= n_owners:
            oi = n_owners - 1
        anchors[i] = oi
        bag_owner[i] = oi

        r_lo = real_off[oi]
        r_hi = real_off[oi + 1]
        has_real = r_hi > r_lo
        d_row = distill_row[oi]
        has_dist = d_row >= 0
        bag_is_real[i] = has_real

        state, u_cd = _xorshift64(state)
        drop_ce = u_cd < ce_drop_prob

        k_scans = 2 if i < n_two else 1
        for k in range(k_scans):
            # Choose real vs distilled for this scan
            use_dist = False
            if has_real and has_dist:
                state, u_br = _xorshift64(state)
                # For bridge owners, anchor mostly uses real (70%) so V can bridge real <-> distill
                use_dist = u_br < 0.30
            elif has_dist:
                use_dist = True

            scan_bag_id[s_ptr] = i
            scan_ce_drop[s_ptr] = drop_ce
            if use_dist:
                scan_src[s_ptr] = 1
                scan_row[s_ptr] = d_row
                if k == 0:
                    state, u_ch = _xorshift64(state)
                    ch = int(u_ch * 6.0)
                    if ch >= 6:
                        ch = 5
                    a_first_src[i] = 1
                    a_first_ch[i] = ch
                    a_first_pol[i] = 1 if ch < 3 else 2
                else:
                    # Second scan in anchor bag: pick different polarity or different CE
                    prev_ch = int(a_first_ch[i]) if a_first_src[i] == 1 else -1
                    state, u_ch = _xorshift64(state)
                    if prev_ch >= 0:
                        # Opposite polarity 60%, else different CE same polarity
                        state, u_op = _xorshift64(state)
                        if u_op < 0.60:
                            base = 3 if prev_ch < 3 else 0
                            ch = base + int(u_ch * 3.0)
                            if ch >= base + 3:
                                ch = base + 2
                        else:
                            base = 0 if prev_ch < 3 else 3
                            off_c = int(u_ch * 2.0)
                            if off_c >= 2:
                                off_c = 1
                            rel = prev_ch - base
                            ch = base + off_c + (1 if off_c >= rel else 0)
                    else:
                        ch = int(u_ch * 6.0)
                        if ch >= 6:
                            ch = 5
                scan_ch[s_ptr] = ch
                scan_aug[s_ptr] = True
            else:
                scan_src[s_ptr] = 0
                if k == 0:
                    pos, state = _pick_real_scan_idx(r_lo, r_hi, real_pol, real_add, -1, -1, -1, False, state)
                    a_first_src[i] = 0
                    a_first_pos[i] = pos
                    a_first_pol[i] = real_pol[pos]
                    a_first_add[i] = real_add[pos]
                    state, u_aug = _xorshift64(state)
                    scan_aug[s_ptr] = u_aug < 0.30
                else:
                    pos, state = _pick_real_scan_idx(
                        r_lo, r_hi, real_pol, real_add, a_first_pos[i], a_first_pol[i], a_first_add[i], True, state
                    )
                    scan_aug[s_ptr] = (pos == a_first_pos[i]) or (r_hi - r_lo <= 1)
                scan_row[s_ptr] = real_scans[pos]
                scan_ch[s_ptr] = -1
            s_ptr += 1

    # 2. Sample Same-Molecule Positive Views V (`bag_id = b_anchor .. 2*b_anchor - 1`)
    for i in range(b_anchor):
        oi = anchors[i]
        bag_id = b_anchor + i
        bag_owner[bag_id] = oi

        r_lo = real_off[oi]
        r_hi = real_off[oi + 1]
        has_real = r_hi > r_lo
        d_row = distill_row[oi]
        has_dist = d_row >= 0
        bag_is_real[bag_id] = has_real

        state, u_cd = _xorshift64(state)
        drop_ce = u_cd < ce_drop_prob

        k_scans = 2 if i < n_two else 1
        prev_v_pos = a_first_pos[i]
        prev_v_ch = int(a_first_ch[i])
        for _k in range(k_scans):
            use_dist = False
            if has_real and has_dist:
                # Bridge owner: strongly cross-domain (if A was real -> 65% distilled; if A was distill -> 85% real)
                state, u_br = _xorshift64(state)
                use_dist = u_br < 0.65 if a_first_src[i] == 0 else u_br >= 0.85
            elif has_dist:
                use_dist = True

            scan_bag_id[s_ptr] = bag_id
            scan_ce_drop[s_ptr] = drop_ce
            if use_dist:
                scan_src[s_ptr] = 1
                scan_row[s_ptr] = d_row
                # Strongly prefer opposite polarity (80%) or different CE from anchor
                state, u_op = _xorshift64(state)
                state, u_ch = _xorshift64(state)
                want_opp = u_op < 0.80
                if want_opp and a_first_pol[i] in (1, 2):
                    base = 3 if a_first_pol[i] == 1 else 0
                    ch = base + int(u_ch * 3.0)
                    if ch >= base + 3:
                        ch = base + 2
                elif prev_v_ch >= 0:
                    ch = (prev_v_ch + 1 + int(u_ch * 5.0)) % 6
                else:
                    ch = int(u_ch * 6.0)
                    if ch >= 6:
                        ch = 5
                prev_v_ch = ch
                scan_ch[s_ptr] = ch
                scan_aug[s_ptr] = True
            else:
                scan_src[s_ptr] = 0
                pos, state = _pick_real_scan_idx(
                    r_lo, r_hi, real_pol, real_add, prev_v_pos, a_first_pol[i], a_first_add[i], True, state
                )
                prev_v_pos = pos
                scan_row[s_ptr] = real_scans[pos]
                scan_ch[s_ptr] = -1
                state, u_aug = _xorshift64(state)
                scan_aug[s_ptr] = (pos == a_first_pos[i]) or (u_aug < 0.35)
            s_ptr += 1

    # 3. Sample Cross-Mass Structural Analogs X (`bag_id = 2*b_anchor .. 3*b_anchor - 1`)
    for i in range(b_anchor):
        ai = anchors[i]
        bag_id = 2 * b_anchor + i
        xc = xmass_cnt[ai]
        if xc > 0:
            lim = xc if xc < 16 else 16
            state, u_x = _xorshift64(state)
            pick = int(u_x * lim)
            if pick >= lim:
                pick = lim - 1
            xoi = np.int64(xmass_oidx[ai, pick])
            if xoi < 0 or xoi >= n_owners:
                xoi = (ai + 1) % n_owners
        else:
            state, u_x = _xorshift64(state)
            xoi = int(u_x * n_owners)
            if xoi >= n_owners:
                xoi = n_owners - 1
            if xoi == ai:
                xoi = (xoi + 1) % n_owners

        bag_owner[bag_id] = xoi
        r_lo = real_off[xoi]
        r_hi = real_off[xoi + 1]
        has_real = r_hi > r_lo
        d_row = distill_row[xoi]
        has_dist = d_row >= 0
        bag_is_real[bag_id] = has_real

        state, u_cd = _xorshift64(state)
        scan_bag_id[s_ptr] = bag_id
        scan_ce_drop[s_ptr] = u_cd < ce_drop_prob

        use_dist = False
        if has_real and has_dist:
            state, u_br = _xorshift64(state)
            use_dist = u_br < 0.40
        elif has_dist:
            use_dist = True

        if use_dist:
            scan_src[s_ptr] = 1
            scan_row[s_ptr] = d_row
            state, u_ch = _xorshift64(state)
            ch = int(u_ch * 6.0)
            if ch >= 6:
                ch = 5
            scan_ch[s_ptr] = ch
            scan_aug[s_ptr] = True
        else:
            scan_src[s_ptr] = 0
            pos, state = _pick_real_scan_idx(r_lo, r_hi, real_pol, real_add, -1, -1, -1, False, state)
            scan_row[s_ptr] = real_scans[pos]
            scan_ch[s_ptr] = -1
            state, u_aug = _xorshift64(state)
            scan_aug[s_ptr] = u_aug < 0.25
        s_ptr += 1

    # 4. Sample Hard Negatives H (`bag_id = 3*b_anchor .. 4*b_anchor - 1`)
    # 50% tight-mass / same-formula C1 isomers (`|Δm| <= 0.02 Da`), 50% same-mass low-Tan (`|Δm| <= 2.0 Da`, `Tan < 0.25`)
    for i in range(b_anchor):
        ai = anchors[i]
        bag_id = 3 * b_anchor + i
        m = owner_mass[ai]
        tight_mode = (i & 1) == 0
        chosen = -1

        if tight_mode:
            lo = np.searchsorted(mass_sorted, m - 0.02, side="left")
            hi = np.searchsorted(mass_sorted, m + 0.02, side="right")
            span = hi - lo
            if span > 1:
                trials = 8 if span >= 8 else span
                for _ in range(trials):
                    state, u_r = _xorshift64(state)
                    r = int(u_r * span)
                    if r >= span:
                        r = span - 1
                    cand = mass_order[lo + r]
                    if cand != ai:
                        chosen = cand
                        break

        if chosen < 0:
            lo = np.searchsorted(mass_sorted, m - 2.0, side="left")
            hi = np.searchsorted(mass_sorted, m + 2.0, side="right")
            span = hi - lo
            best_tan = 2.0
            best_cand = -1
            if span > 1:
                trials = 10 if span >= 10 else span
                for _ in range(trials):
                    state, u_r = _xorshift64(state)
                    r = int(u_r * span)
                    if r >= span:
                        r = span - 1
                    cand = mass_order[lo + r]
                    if cand == ai:
                        continue
                    t = _pair_tanimoto_u64(owner_fp[ai], int(owner_pop[ai]), owner_fp[cand], int(owner_pop[cand]))
                    if t < 0.25:
                        chosen = cand
                        break
                    if t < best_tan:
                        best_tan = t
                        best_cand = cand
            if chosen < 0:
                if best_cand >= 0:
                    chosen = best_cand
                else:
                    state, u_r = _xorshift64(state)
                    cand = int(u_r * n_owners)
                    if cand >= n_owners:
                        cand = n_owners - 1
                    if cand == ai:
                        cand = (cand + 1) % n_owners
                    chosen = cand

        bag_owner[bag_id] = chosen
        r_lo = real_off[chosen]
        r_hi = real_off[chosen + 1]
        has_real = r_hi > r_lo
        d_row = distill_row[chosen]
        has_dist = d_row >= 0
        bag_is_real[bag_id] = has_real

        state, u_cd = _xorshift64(state)
        scan_bag_id[s_ptr] = bag_id
        scan_ce_drop[s_ptr] = u_cd < ce_drop_prob

        use_dist = False
        if has_real and has_dist:
            state, u_br = _xorshift64(state)
            use_dist = u_br < 0.40
        elif has_dist:
            use_dist = True

        if use_dist:
            scan_src[s_ptr] = 1
            scan_row[s_ptr] = d_row
            state, u_ch = _xorshift64(state)
            ch = int(u_ch * 6.0)
            if ch >= 6:
                ch = 5
            scan_ch[s_ptr] = ch
            scan_aug[s_ptr] = True
        else:
            scan_src[s_ptr] = 0
            pos, state = _pick_real_scan_idx(r_lo, r_hi, real_pol, real_add, -1, -1, -1, False, state)
            scan_row[s_ptr] = real_scans[pos]
            scan_ch[s_ptr] = -1
            scan_aug[s_ptr] = False
        s_ptr += 1

    return scan_src, scan_row, scan_ch, scan_aug, scan_ce_drop, scan_bag_id, bag_owner, bag_is_real


@njit(parallel=True, cache=True)
def _tokenize_mixed_v3_batch(
    scan_src: np.ndarray,
    scan_row: np.ndarray,
    scan_ch: np.ndarray,
    scan_aug: np.ndarray,
    scan_ce_drop: np.ndarray,
    # Real library_open_v2 CSR arrays
    r_off: np.ndarray,
    r_mz: np.ndarray,
    r_w: np.ndarray,
    r_pmz: np.ndarray,
    r_add: np.ndarray,
    r_chg: np.ndarray,
    r_ce: np.ndarray,
    add_offset_lut: np.ndarray,
    add_pol_lut: np.ndarray,
    # Distilled COCONUT+LOTUS per-batch gathered arrays (float32, shape `(B, 64)`)
    d_mz_b: np.ndarray,
    d_prob_b: np.ndarray,
    d_mono: np.ndarray,
    mh_aid: int,
    mmh_aid: int,
    max_peaks: int,
    aug_seed: np.int64,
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
    """Numba-parallel `SpecDenoise ABC` + realism augmentation for mixed real + distilled scans."""
    b = len(scan_src)
    p_mz = np.zeros((b, max_peaks), dtype=np.float32)
    p_nl = np.zeros((b, max_peaks), dtype=np.float32)
    p_int = np.zeros((b, max_peaks), dtype=np.float32)
    p_mask = np.zeros((b, max_peaks), dtype=np.bool_)
    out_pmz = np.zeros(b, dtype=np.float32)
    out_neu = np.zeros(b, dtype=np.float32)
    out_add = np.zeros(b, dtype=np.int64)
    out_pol = np.zeros(b, dtype=np.int64)
    out_ce = np.zeros(b, dtype=np.float32)
    n_lut = len(add_offset_lut)

    for i in prange(b):
        src = int(scan_src[i])
        row = int(scan_row[i])
        do_aug = bool(scan_aug[i])
        drop_ce = bool(scan_ce_drop[i])
        rng_state = np.uint64(aug_seed) ^ np.uint64((i + 1) * 0x9E3779B97F4A7C15)

        if src == 0:
            # Real library_open_v2 scan
            lo = r_off[row]
            hi = r_off[row + 1]
            pmz = float(r_pmz[row])
            aid = int(r_add[row])
            chg = int(r_chg[row])
            ce_v = 0.0 if drop_ce else float(r_ce[row])
            if aid < 0 or aid >= n_lut:
                aid_c = 0
                a_off = 0.0
                pol = 1 if chg > 0 else (2 if chg < 0 else 0)
            else:
                aid_c = aid if aid <= MAX_ADDUCT_ID else MAX_ADDUCT_ID
                a_off = float(add_offset_lut[aid])
                pol = int(add_pol_lut[aid])
                if pol == 0:
                    pol = 1 if chg > 0 else (2 if chg < 0 else 0)
            out_pmz[i] = np.float32(pmz)
            out_neu[i] = np.float32(pmz + a_off if pmz > 0.0 else 0.0)
            out_add[i] = aid_c
            out_pol[i] = pol
            out_ce[i] = np.float32(ce_v)

            n = hi - lo
            if n <= 0 or not np.isfinite(pmz) or pmz <= 0.0:
                continue

            keep = np.empty(n, dtype=np.bool_)
            n_keep = 0
            w_keep_sum = 0.0
            abs_chg = abs(chg)
            for j in range(n):
                m = float(r_mz[lo + j])
                w = float(r_w[lo + j])
                ok = True
                d = abs(m - pmz)
                if d > RINGING_MIN_DA and d < RINGING_MAX_DA:
                    ok = False
                if ok and m > pmz + ABOVE_PMZ_DA:
                    ok = False
                if ok and abs_chg == 1:
                    frac = m - math.floor(m)
                    max_pos = DEFECT_POS_SLOPE * m + DEFECT_POS_INTERCEPT
                    max_neg = DEFECT_NEG_SLOPE * m + DEFECT_NEG_INTERCEPT
                    if not (frac <= max_pos or frac >= (1.0 - max_neg)):
                        ok = False
                keep[j] = ok
                if ok:
                    n_keep += 1
                    w_keep_sum += w

            min_req = 2 if n >= 2 else n
            use_filter = (n_keep >= min_req) and (w_keep_sum > 0.0)
            m_cnt = n_keep if use_filter else n
            buf_m = np.empty(m_cnt, dtype=np.float32)
            buf_w = np.empty(m_cnt, dtype=np.float32)
            idx = 0
            for j in range(n):
                if (not use_filter) or keep[j]:
                    w = float(r_w[lo + j])
                    if do_aug and m_cnt > 4:
                        rng_state, u = _xorshift64(rng_state)
                        if u < 0.10:
                            w = 0.0
                        else:
                            w *= 0.75 + 0.55 * u
                    buf_m[idx] = np.float32(r_mz[lo + j])
                    buf_w[idx] = np.float32(w)
                    idx += 1

            order = np.argsort(-buf_w)
            k = m_cnt if m_cnt < max_peaks else max_peaks
            w_sum = 0.0
            for t in range(k):
                w_sum += float(buf_w[order[t]])
            if w_sum <= 0.0:
                w_sum = 1.0
            for t in range(k):
                oj = order[t]
                wt = buf_w[oj] / np.float32(w_sum)
                if wt <= np.float32(0.0):
                    continue
                mt = buf_m[oj]
                nl = np.float32(pmz) - mt
                if nl < np.float32(-1.0):
                    nl = np.float32(-1.0)
                elif nl > np.float32(2000.0):
                    nl = np.float32(2000.0)
                p_mz[i, t] = mt
                p_nl[i, t] = nl
                p_int[i, t] = wt
                p_mask[i, t] = True
        else:
            # Distilled COCONUT+LOTUS timsTOF scan (64 peaks, 6 channels)
            ch = int(scan_ch[i])
            mono = float(d_mono[row])
            is_pos = ch < 3
            pmz = mono + PROTON_MASS if is_pos else mono - PROTON_MASS
            aid_c = mh_aid if is_pos else mmh_aid
            pol = 1 if is_pos else 2
            ce_v = 0.0 if drop_ce else float(DISTILL_CH_CE[ch])

            out_pmz[i] = np.float32(pmz)
            out_neu[i] = np.float32(mono)
            out_add[i] = aid_c
            out_pol[i] = pol
            out_ce[i] = np.float32(ce_v)

            if not np.isfinite(pmz) or pmz <= 0.0:
                continue

            # Realism sparsification so distilled 64-peak spectra match real timsTOF/Orbitrap peak counts (10..64)
            n_src = d_mz_b.shape[1]
            rng_state, u_sp = _xorshift64(rng_state)
            if do_aug and u_sp < 0.75:
                rng_state, u_k = _xorshift64(rng_state)
                # Log-uniform k_cap in [10, 64]
                k_cap = int(10.0 * math.pow(6.4, u_k))
                if k_cap < 10:
                    k_cap = 10
                elif k_cap > n_src:
                    k_cap = n_src
                rng_state, u_fl = _xorshift64(rng_state)
                rel_floor = 0.001 * math.pow(25.0, u_fl)  # [0.001, 0.025]
            else:
                k_cap = n_src
                rel_floor = 0.0

            # First find max prob for relative floor & collect filtered peaks
            max_p = 0.0
            for j in range(n_src):
                pv = float(d_prob_b[i, j])
                if pv > max_p:
                    max_p = pv
            if max_p <= 0.0:
                continue

            buf_m = np.empty(n_src, dtype=np.float32)
            buf_w = np.empty(n_src, dtype=np.float32)
            cnt = 0
            for j in range(k_cap):
                m = float(d_mz_b[i, j])
                w = float(d_prob_b[i, j])
                if w <= 0.0 or not np.isfinite(m) or m <= 0.0:
                    continue
                if cnt >= 4 and w < rel_floor * max_p:
                    continue
                # SpecDenoise ABC filter pass
                d_prec = abs(m - pmz)
                if d_prec > RINGING_MIN_DA and d_prec < RINGING_MAX_DA:
                    continue
                if m > pmz + ABOVE_PMZ_DA:
                    continue
                frac = m - math.floor(m)
                max_pos = DEFECT_POS_SLOPE * m + DEFECT_POS_INTERCEPT
                max_neg = DEFECT_NEG_SLOPE * m + DEFECT_NEG_INTERCEPT
                if not (frac <= max_pos or frac >= (1.0 - max_neg)):
                    continue

                if do_aug:
                    rng_state, u_d = _xorshift64(rng_state)
                    if cnt >= 4 and u_d < 0.12:
                        continue
                    # Fast approximate log-normal jitter (sum of 3 uniforms - 1.5 ~ N(0, 0.25))
                    rng_state, u1 = _xorshift64(rng_state)
                    rng_state, u2 = _xorshift64(rng_state)
                    rng_state, u3 = _xorshift64(rng_state)
                    z_n = (u1 + u2 + u3 - 1.5) * 0.70
                    w *= math.exp(z_n)
                    # Tiny m/z jitter ±0.003 Da so exact theoretical masses don't watermark distilled scans
                    rng_state, u_mz = _xorshift64(rng_state)
                    m += (u_mz - 0.5) * 0.006

                buf_m[cnt] = np.float32(m)
                buf_w[cnt] = np.float32(w)
                cnt += 1

            # Fallback to unfiltered top-8 if augmentation pruned too heavily
            if cnt < 2:
                cnt = 0
                lim_fb = 8 if n_src >= 8 else n_src
                for j in range(lim_fb):
                    m = float(d_mz_b[i, j])
                    w = float(d_prob_b[i, j])
                    if w > 0.0 and np.isfinite(m) and m > 0.0:
                        buf_m[cnt] = np.float32(m)
                        buf_w[cnt] = np.float32(w)
                        cnt += 1
            if cnt == 0:
                continue

            sub_w = buf_w[:cnt]
            order = np.argsort(-sub_w)
            k = cnt if cnt < max_peaks else max_peaks
            w_sum = 0.0
            for t in range(k):
                w_sum += float(buf_w[order[t]])
            if w_sum <= 0.0:
                w_sum = 1.0
            for t in range(k):
                oj = order[t]
                mt = buf_m[oj]
                wt = buf_w[oj] / np.float32(w_sum)
                nl = np.float32(pmz) - mt
                if nl < np.float32(-1.0):
                    nl = np.float32(-1.0)
                elif nl > np.float32(2000.0):
                    nl = np.float32(2000.0)
                p_mz[i, t] = mt
                p_nl[i, t] = nl
                p_int[i, t] = wt
                p_mask[i, t] = True

    return p_mz, p_nl, p_int, p_mask, out_pmz, out_neu, out_add, out_pol, out_ce


class _V4UnifiedCoTrainData:
    """Strictly V4-clean unified `library_open_v2` (380k) + `distill_coconut_lotus_fwd5_v4clean` (406k) dataset."""

    def __init__(self, data_root: Path, *, real_mix_prob: float = 0.55) -> None:
        t0 = time.monotonic()
        repo_root = data_root.parent
        lib_dir = check_unsealed(data_root / "library_open_v2")
        dist_dir = check_unsealed(data_root / "cache/distill_coconut_lotus_fwd5_v4clean")

        self.store = SpectrumStore(lib_dir / "spectra_store")
        adducts = list(self.store.adducts.names)
        self.add_off_lut, self.add_pol_lut = adduct_neutral_offset_lut(adducts)
        self.mh_aid = adducts.index("[M+H]+")
        self.mmh_aid = adducts.index("[M-H]-")

        # Precompute charge + mean CE arrays for real library_open_v2 scans
        mode_arr = self.store.meta["mode"].to_numpy()
        self.store_chg = np.where(mode_arr == "positive", 1, np.where(mode_arr == "negative", -1, 0)).astype(np.int32)
        self.store_add = self.store.meta["adduct_id"].to_numpy().astype(np.int32)
        self.store_ce = extract_mean_ce_ev(self.store.ce)

        # Memory-mapped distilled COCONUT+LOTUS arrays (0 anon!)
        self.d_mz = np.asarray(np.load(dist_dir / "top_mz.npy", mmap_mode="r"))
        self.d_prob = np.asarray(np.load(dist_dir / "top_prob.npy", mmap_mode="r"))

        # Strict V4 zero-exposure embargo (ALL evaluation panels; NEVER touches sealed H2!)
        blocked_keys, _, _, _, _ = _build_strict_v4_blocked(repo_root)
        v4_bk = set(
            pl.read_parquet(
                check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"),
                columns=["metric_key"],
            )["metric_key"].to_list()
        )
        znp_k = set(
            pl.read_parquet(
                check_unsealed(data_root / "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet"),
                columns=["key"],
            )["key"]
            .cast(pl.String)
            .str.slice(0, 14)
            .to_list()
        )
        h1_k = set(load_h1_panel(data_root, include_archived_plugins=False).owners["truth_key"].to_list())
        np500_k = set(load_np500_panel(data_root, include_archived_plugins=False).owners["truth_key"].to_list())
        w1_k = set(
            pl.read_parquet(check_unsealed(data_root / "splits/queries.parquet"), columns=["key"])["key"]
            .cast(pl.String)
            .str.slice(0, 14)
            .to_list()
        )
        all_blocked = blocked_keys | v4_bk | znp_k | h1_k | np500_k | w1_k
        blocked_list = sorted(all_blocked)

        # 1. Load real V4-clean library_open_v2 owners (up to 16 diverse HR scans/key)
        struct = (
            pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "smiles", "mass"])
            .with_columns(
                pl.col("mol_id").cast(pl.Int64),
                pl.col("key").cast(pl.String),
                pl.col("smiles").cast(pl.String),
                pl.col("mass").cast(pl.Float64),
            )
            .filter(
                pl.col("key").is_not_null()
                & (pl.col("key").str.len_bytes() == 14)
                & pl.col("smiles").is_not_null()
                & (pl.col("smiles") != "")
                & pl.col("mass").is_finite()
                & (pl.col("mass") > 30.0)
                & (~pl.col("key").is_in(blocked_list))
            )
        )
        meta = (
            self.store.meta.with_row_index("lib_row")
            .with_columns(pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
            .filter(
                pl.col("high_res").fill_null(False)
                & (pl.col("n_peaks") >= 2)
                & (pl.col("adduct_id") >= 0)
                & pl.col("precursor_mz").is_finite()
                & (pl.col("precursor_mz") > 0.0)
            )
            .join(struct, on="mol_id", how="inner")
        )
        meta_sel = (
            meta.sort(["key", "mode", "adduct", "n_peaks"], descending=[False, False, False, True])
            .with_columns(pl.int_range(0, pl.len()).over("key").alias("_rk"))
            .filter(pl.col("_rk") < 16)
        )
        real_df = (
            meta_sel.group_by("key", maintain_order=True)
            .agg(
                pl.col("smiles").first().alias("smiles"),
                pl.col("mass").first().alias("mass"),
                pl.col("lib_row").alias("scans"),
                pl.col("adduct_id").alias("aids"),
                pl.col("mode").alias("modes"),
            )
            .sort("key")
        )
        del meta_sel, meta, struct

        # 2. Load distilled V4-clean COCONUT+LOTUS owners (re-verified against all_blocked!)
        d_meta = (
            pl.read_parquet(dist_dir / "meta.parquet", columns=["ik14", "smiles", "mono"])
            .with_row_index("d_row")
            .with_columns(
                pl.col("d_row").cast(pl.Int64),
                pl.col("ik14").cast(pl.String).str.slice(0, 14).alias("key"),
                pl.col("smiles").cast(pl.String),
                pl.col("mono").cast(pl.Float64),
            )
            .filter(
                pl.col("key").is_not_null()
                & (pl.col("key").str.len_bytes() == 14)
                & pl.col("smiles").is_not_null()
                & (pl.col("smiles") != "")
                & pl.col("mono").is_finite()
                & (pl.col("mono") > 30.0)
                & (~pl.col("key").is_in(blocked_list))
            )
            .unique("key", keep="first", maintain_order=True)
        )
        self.d_mono = pl.read_parquet(dist_dir / "meta.parquet", columns=["mono"])["mono"].to_numpy().astype(np.float32)

        # 3. Unify by 14-char InChIKey (preserving real-only, bridge, and distilled-only owners!)
        joined = (
            real_df.join(
                d_meta.select("key", "d_row", pl.col("smiles").alias("d_smiles"), pl.col("mono").alias("d_mass")),
                on="key",
                how="full",
                coalesce=True,
            )
            .with_columns(
                pl.coalesce(["smiles", "d_smiles"]).alias("u_smiles"),
                pl.coalesce(["mass", "d_mass"]).alias("u_mass"),
                pl.col("d_row").fill_null(-1).cast(pl.Int64),
            )
            .sort("key")
        )
        del real_df, d_meta

        # Hard V4 zero-exposure invariant assertion
        train_keys = joined["key"].to_list()
        v4_leaks = sum(1 for k in train_keys if k in all_blocked)
        if v4_leaks > 0:
            raise RuntimeError(f"FATAL V4 embargo leak in SpecEmbed-v3 training set: {v4_leaks}")
        self.v4_leak_check = 0
        del train_keys

        self.n_owners = joined.height
        self.owner_key_id = np.arange(self.n_owners, dtype=np.int64)
        self.owner_mass = joined["u_mass"].to_numpy().astype(np.float32)
        self.distill_row = joined["d_row"].to_numpy().astype(np.int64)
        o_smis = joined["u_smiles"].to_list()

        # Flatten real CSR scans per unified owner
        scans_lists = joined["scans"].to_list()
        aids_lists = joined["aids"].to_list()
        modes_lists = joined["modes"].to_list()
        del joined

        total_real_scans = sum(len(s) for s in scans_lists if s is not None)
        self.real_off = np.zeros(self.n_owners + 1, dtype=np.int64)
        self.real_scans = np.empty(total_real_scans, dtype=np.int64)
        self.real_pol = np.empty(total_real_scans, dtype=np.int8)
        self.real_add = np.empty(total_real_scans, dtype=np.int16)
        self.owner_has_real = np.zeros(self.n_owners, dtype=np.bool_)

        w_real = np.zeros(self.n_owners, dtype=np.float64)
        w_dist_only = np.zeros(self.n_owners, dtype=np.float64)

        pos = 0
        n_real_only = 0
        n_bridge = 0
        n_dist_only = 0
        n_heavy_real = 0
        n_heavy_dist = 0

        for i in range(self.n_owners):
            ss = scans_lists[i]
            has_d = self.distill_row[i] >= 0
            is_heavy = self.owner_mass[i] > 500.0
            if ss is not None and len(ss) > 0:
                aa = aids_lists[i]
                mm = modes_lists[i]
                k_len = len(ss)
                pols_set = set()
                adds_set = set()
                for j in range(k_len):
                    self.real_scans[pos + j] = int(ss[j])
                    aid = int(aa[j])
                    self.real_add[pos + j] = aid
                    pol = 1 if mm[j] == "positive" else (2 if mm[j] == "negative" else 0)
                    self.real_pol[pos + j] = pol
                    pols_set.add(pol)
                    adds_set.add(aid)
                pos += k_len
                self.owner_has_real[i] = True
                wi = 1.0
                if 1 in pols_set and 2 in pols_set:
                    wi *= 1.8
                elif len(adds_set) >= 2:
                    wi *= 1.3
                if is_heavy:
                    wi *= 1.5
                    n_heavy_real += 1
                if has_d:
                    wi *= 2.5  # Strongly upweight bridge molecules aligning real <-> distilled!
                    n_bridge += 1
                else:
                    n_real_only += 1
                w_real[i] = wi
            else:
                n_dist_only += 1
                wi = 1.8 if is_heavy else 1.0
                if is_heavy:
                    n_heavy_dist += 1
                w_dist_only[i] = wi
            self.real_off[i + 1] = pos

        del scans_lists, aids_lists, modes_lists

        # Combine real (55%) + distilled-only (45%) sampling CDF
        p_real = float(real_mix_prob)
        w_real = (w_real / max(w_real.sum(), 1e-12)) * p_real
        w_dist_only = (w_dist_only / max(w_dist_only.sum(), 1e-12)) * (1.0 - p_real)
        probs = w_real + w_dist_only
        probs /= probs.sum()
        self.sample_cdf = np.cumsum(probs, dtype=np.float64)
        self.sample_cdf[-1] = 1.0

        # Load precomputed Morgan2-2048 fingerprints (ZERO RDKit)
        mc = FingerprintCache(data_root / "cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        idx_arr, _, off_arr = mc.arrays()
        found = mc.found(pl.Series("smiles", o_smis, dtype=pl.String))
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        u_fp = np.zeros((len(f_rows), 32), dtype=np.uint64)
        u_pop = (off_arr[f_rows + 1] - off_arr[f_rows]).astype(np.int32)
        for c0 in range(0, len(f_rows), 32768):
            c1 = min(c0 + 32768, len(f_rows))
            u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, f_rows[c0:c1])
        s2u = {s: i for i, s in enumerate(f_smis)}
        self.owner_fp = np.zeros((self.n_owners, 32), dtype=np.uint64)
        self.owner_pop = np.zeros(self.n_owners, dtype=np.int32)
        for i, s in enumerate(o_smis):
            ui = s2u.get(s)
            if ui is not None:
                self.owner_fp[i] = u_fp[ui]
                self.owner_pop[i] = u_pop[ui]
        del o_smis, f_smis, s2u, u_fp, u_pop, found

        # Mass-sorted index for O(log N) tight-mass (<=0.02 Da) & same-mass (<=2.0 Da) hard neg sampling
        self.mass_order = np.argsort(self.owner_mass).astype(np.int64)
        self.mass_sorted = self.owner_mass[self.mass_order].astype(np.float32)

        # Populated by mine_cross_mass_analogs_gpu()
        self.xmass_oidx = np.full((self.n_owners, 16), -1, dtype=np.int32)
        self.xmass_cnt = np.zeros(self.n_owners, dtype=np.int32)

        n_fp_ok = int((self.owner_pop > 0).sum())
        self.stats = {
            "n_owners": self.n_owners,
            "n_real_only": n_real_only,
            "n_bridge": n_bridge,
            "n_dist_only": n_dist_only,
            "n_real_scans": total_real_scans,
            "n_dist_spectra": int((self.distill_row >= 0).sum()) * 6,
            "n_heavy_real": n_heavy_real,
            "n_heavy_dist_only": n_heavy_dist,
            "n_fp_ok": n_fp_ok,
            "v4_leak_check": self.v4_leak_check,
            "real_mix_prob": p_real,
        }
        print(
            f"[train_data_v3] loaded in {time.monotonic() - t0:.1f}s | {json.dumps(self.stats)}",
            flush=True,
        )

    @torch.no_grad()
    def mine_cross_mass_analogs_gpu(
        self,
        device: torch.device,
        *,
        k: int = 16,
        min_tan: float = 0.45,
        min_delta_mass: float = 5.0,
        cache_dir: Path | None = None,
    ) -> None:
        """Mine top-16 cross-mass (`|Δm| > 5 Da`, `Tan >= 0.45`) analogs across all 771k unified keys on GPU.

        For real owners (`owner_has_real`), reserves up to 8 slots for real-to-real cross-mass analogs and
        fills the remaining slots with unified (real + distilled COCONUT/LOTUS) analogs (deduplicated).
        """
        if cache_dir is not None:
            p_idx = cache_dir / f"xmass_oidx_{self.n_owners}.npy"
            p_cnt = cache_dir / f"xmass_cnt_{self.n_owners}.npy"
            if p_idx.is_file() and p_cnt.is_file():
                self.xmass_oidx = np.load(p_idx)
                self.xmass_cnt = np.load(p_cnt)
                n_ge1 = int((self.xmass_cnt > 0).sum())
                print(
                    f"[xmass_mine] loaded cached ({n_ge1:,}/{self.n_owners:,} keys) from {cache_dir}",
                    flush=True,
                )
                return

        t0 = time.monotonic()
        n = self.n_owners
        bit_masks = torch.ones(64, device=device, dtype=torch.int64) << torch.arange(64, device=device, dtype=torch.int64)
        fp_all = torch.empty((n, 2048), device=device, dtype=torch.float16)
        for c0 in range(0, n, 16384):
            c1 = min(c0 + 16384, n)
            u64 = torch.from_numpy(self.owner_fp[c0:c1].view(np.int64)).to(device)
            fp_all[c0:c1] = ((u64.unsqueeze(-1) & bit_masks) != 0).reshape(c1 - c0, 2048).to(torch.float16)
        pop_all = torch.from_numpy(self.owner_pop.astype(np.float32)).to(device).clamp_min(1.0)
        mass_all = torch.from_numpy(self.owner_mass).to(device)
        is_real_col = torch.from_numpy(self.owner_has_real).to(device)  # (N,) bool

        out_idx = np.full((n, k), -1, dtype=np.int32)
        out_cnt = np.zeros(n, dtype=np.int32)
        k_real = k // 2
        chunk = 512

        for c0 in range(0, n, chunk):
            c1 = min(c0 + chunk, n)
            inter = torch.matmul(fp_all[c0:c1], fp_all.T).float()
            denom = (pop_all[c0:c1].unsqueeze(1) + pop_all.unsqueeze(0) - inter).clamp_min(1.0)
            tan = inter / denom
            dm = torch.abs(mass_all[c0:c1].unsqueeze(1) - mass_all.unsqueeze(0))
            tan.masked_fill_(dm <= float(min_delta_mass), -1.0)

            # Unified top-k
            v_u, i_u = torch.topk(tan, k=k, dim=-1, largest=True, sorted=True)
            v_u_np = v_u.cpu().numpy()
            i_u_np = i_u.cpu().numpy().astype(np.int32)

            # Real-only top-(k/2) for real anchors in this chunk
            tan_r = tan.masked_fill(~is_real_col.unsqueeze(0), -1.0)
            v_r, i_r = torch.topk(tan_r, k=k_real, dim=-1, largest=True, sorted=True)
            v_r_np = v_r.cpu().numpy()
            i_r_np = i_r.cpu().numpy().astype(np.int32)

            for j in range(c1 - c0):
                oi = c0 + j
                if self.owner_has_real[oi]:
                    picked: list[int] = []
                    seen: set[int] = set()
                    for m_i in range(k_real):
                        if v_r_np[j, m_i] >= min_tan:
                            cand = int(i_r_np[j, m_i])
                            picked.append(cand)
                            seen.add(cand)
                    for m_i in range(k):
                        if len(picked) >= k:
                            break
                        if v_u_np[j, m_i] >= min_tan:
                            cand = int(i_u_np[j, m_i])
                            if cand not in seen:
                                picked.append(cand)
                                seen.add(cand)
                    cnt = len(picked)
                    if cnt > 0:
                        out_idx[oi, :cnt] = picked
                        out_cnt[oi] = cnt
                else:
                    cnt = int((v_u_np[j] >= min_tan).sum())
                    if cnt > 0:
                        out_idx[oi, :cnt] = i_u_np[j, :cnt]
                        out_cnt[oi] = cnt

        del fp_all, pop_all, mass_all, is_real_col
        torch.cuda.empty_cache()
        self.xmass_oidx = out_idx
        self.xmass_cnt = out_cnt
        n_ge1 = int((out_cnt > 0).sum())
        print(
            f"[xmass_mine] mined top-{k} unified+real cross-mass (|Δm|>{min_delta_mass}Da, Tan>={min_tan}) "
            f"for {n_ge1:,}/{n:,} ({100.0 * n_ge1 / n:.1f}%) keys in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_dir / f"xmass_oidx_{self.n_owners}.npy", out_idx)
            np.save(cache_dir / f"xmass_cnt_{self.n_owners}.npy", out_cnt)

    def sample_batch(
        self,
        rng: np.random.Generator,
        *,
        b_anchor: int = 256,
        max_peaks: int = 96,
        ce_drop_prob: float = 0.50,
    ) -> dict[str, np.ndarray]:
        scan_src, scan_row, scan_ch, scan_aug, scan_ce_drop, scan_bag_id, bag_owner, _ = _sample_v3_batch_plan(
            self.sample_cdf,
            self.real_off,
            self.real_scans,
            self.real_pol,
            self.real_add,
            self.distill_row,
            self.xmass_oidx,
            self.xmass_cnt,
            self.owner_mass,
            self.mass_sorted,
            self.mass_order,
            self.owner_fp,
            self.owner_pop,
            b_anchor,
            ce_drop_prob,
            np.uint64(rng.integers(1, 2**62)),
        )
        # Gather only the distilled rows in this batch as float32 (~0.3 MB) so Numba never touches float16
        n_m = len(scan_src)
        k_d = self.d_mz.shape[2]
        d_mz_b = np.zeros((n_m, k_d), dtype=np.float32)
        d_prob_b = np.zeros((n_m, k_d), dtype=np.float32)
        d_mask = scan_src == 1
        if d_mask.any():
            dr = scan_row[d_mask]
            dc = scan_ch[d_mask]
            d_mz_b[d_mask] = self.d_mz[dr, dc]
            d_prob_b[d_mask] = self.d_prob[dr, dc].astype(np.float32)

        p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id, ce_ev = _tokenize_mixed_v3_batch(
            scan_src,
            scan_row,
            scan_ch,
            scan_aug,
            scan_ce_drop,
            self.store.peak_off,
            self.store.mz,
            self.store.intensity,
            self.store.precursor_mz,
            self.store_add,
            self.store_chg,
            self.store_ce,
            self.add_off_lut,
            self.add_pol_lut,
            d_mz_b,
            d_prob_b,
            self.d_mono,
            self.mh_aid,
            self.mmh_aid,
            max_peaks,
            np.int64(rng.integers(1, 2**62)),
        )
        return {
            "p_mz": p_mz,
            "p_nl": p_nl,
            "p_int": p_int,
            "p_mask": p_mask,
            "pmz": pmz,
            "neutral_mass": neu,
            "adduct_id": add_id,
            "polarity_id": pol_id,
            "ce": ce_ev,
            "bag_id": scan_bag_id,
            "key_id": self.owner_key_id[bag_owner],
            "mass": self.owner_mass[bag_owner],
            "fp": self.owner_fp[bag_owner],
            "pop": self.owner_pop[bag_owner],
        }


def _compute_v3_loss(
    z_bags: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_c1: torch.Tensor,
    tan: torch.Tensor,
    key_id: torch.Tensor,
    mass: torch.Tensor,
    b_anchor: int,
    *,
    return_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sync-free Unified Analog + C1 + Tight-Isomer + Anti-Hubness Loss on `(4*B, D)` bag embeddings.

    Bag layout: `[0..B): A | [B..2B): V (same-mol pos) | [2B..3B): X (cross-mass analog) | [3B..4B): H (hard neg)]`.
    """
    n = z_bags.shape[0]
    sim = z_bags @ z_bags.T  # (N, N) float32 in [-1, 1]
    eye = torch.eye(n, device=z_bags.device, dtype=torch.bool)
    same_key = key_id.unsqueeze(1) == key_id.unsqueeze(0)
    dm = torch.abs(mass.unsqueeze(1) - mass.unsqueeze(0))

    err = F.smooth_l1_loss(sim, tan, beta=0.05, reduction="none")
    not_self_key = (~eye) & (~same_key)

    # Stratum A: Background calibration + anti-hubness upper hinge
    m_bg = (not_self_key & (dm > 2.0) & (tan < 0.45)).float()
    c_bg = m_bg.sum().clamp_min(1.0)
    hinge_bg = F.relu(sim - (tan + 0.08)).pow(2)
    l_bg = ((err + 1.5 * hinge_bg) * m_bg).sum() / c_bg

    # Stratum B1: Same-mass low-Tanimoto hard negatives (|Δm| <= 2.0 Da, Tan < 0.25)
    m_hneg = (not_self_key & (dm <= 2.0) & (tan < 0.25)).float()
    c_hneg = m_hneg.sum().clamp_min(1.0)
    hinge_hneg = F.relu(sim - (tan + 0.05)).pow(2)
    l_hneg = ((err + 3.0 * hinge_hneg) * m_hneg).sum() / c_hneg

    # Stratum B2: Tight-mass / same-formula C1 isomers (|Δm| <= 0.02 Da, any non-identical molecule)
    m_iso = (not_self_key & (dm <= 0.02) & (tan < 0.99)).float()
    c_iso = m_iso.sum().clamp_min(1.0)
    hinge_iso = F.relu(sim - (tan + 0.05)).pow(2)
    l_iso = ((err + 2.5 * hinge_iso) * m_iso).sum() / c_iso

    # Stratum C: Cross-mass structural analogs (|Δm| > 5.0 Da, Tan >= 0.45) + high-Tan pull-up margin
    m_xpos = (not_self_key & (dm > 5.0) & (tan >= 0.45)).float()
    c_xpos = m_xpos.sum().clamp_min(1.0)
    w_xp = (1.0 + 2.0 * (tan >= 0.65).float() + 2.0 * (tan >= 0.80).float()) * m_xpos
    margin_xp = F.relu((tan - 0.05) - sim).pow(2) * (tan >= 0.65).float()
    l_xpos = ((err + 1.5 * margin_xp) * w_xp).sum() / w_xp.sum().clamp_min(1.0)

    # Stratum D: Same-molecule cross-ion / cross-CE / CE-dropout / real-vs-distill alignment
    m_same = ((~eye) & same_key).float()
    c_same = m_same.sum().clamp_min(1.0)
    l_same = (err * m_same).sum() / c_same

    # Same-Molecule C1 Contrastive InfoNCE (symmetric A <-> V against all non-same-key bags incl. tight isomers H!)
    ar = torch.arange(b_anchor, device=z_bags.device)
    v_idx = ar + b_anchor
    logits_av = sim[:b_anchor] * logit_scale_c1
    mask_av = same_key[:b_anchor].clone()
    mask_av[ar, v_idx] = False
    logits_av = logits_av.masked_fill(mask_av, -1e4)
    l_c1_a = F.cross_entropy(logits_av, v_idx)

    logits_va = sim[b_anchor : 2 * b_anchor] * logit_scale_c1
    mask_va = same_key[b_anchor : 2 * b_anchor].clone()
    mask_va[ar, ar] = False
    logits_va = logits_va.masked_fill(mask_va, -1e4)
    l_c1_v = F.cross_entropy(logits_va, ar)
    l_c1nce = 0.5 * (l_c1_a + l_c1_v)

    # Cross-Mass Analog InfoNCE (A -> X where |Δm| > 5 Da and Tan >= 0.45)
    x_idx = ar + 2 * b_anchor
    valid_x = ((dm[ar, x_idx] > 5.0) & (tan[ar, x_idx] >= 0.45) & (~same_key[ar, x_idx])).float()
    logits_ax = sim[:b_anchor] * logit_scale
    mask_ax = same_key[:b_anchor] | (tan[:b_anchor] >= 0.45)
    mask_ax[ar, x_idx] = False
    logits_ax = logits_ax.masked_fill(mask_ax, -1e4)
    ce_per = F.cross_entropy(logits_ax, x_idx, reduction="none")
    c_vx = valid_x.sum().clamp_min(1.0)
    l_xnce = (ce_per * valid_x).sum() / c_vx

    # Analog-Only Listwise Tanimoto-KL
    s_ana = sim.masked_fill(same_key, -1e4)
    t_ana = tan.masked_fill(same_key, -1e4)
    p_tgt = F.softmax(t_ana / 0.08, dim=-1)
    log_p_pred = F.log_softmax(s_ana / 0.08, dim=-1)
    l_kl = F.kl_div(log_p_pred, p_tgt, reduction="batchmean")

    loss = (
        1.5 * l_bg
        + 4.0 * l_hneg
        + 3.0 * l_iso
        + 4.0 * l_xpos
        + 1.5 * l_same
        + 0.75 * l_c1nce
        + 0.75 * l_xnce
        + 1.0 * l_kl
    )
    if not return_metrics:
        return loss, {}

    with torch.no_grad():
        xnce_acc1 = float((((logits_ax.argmax(dim=-1) == x_idx).float() * valid_x).sum() / c_vx).item())
        c1_acc1 = float(((logits_av.argmax(dim=-1) == v_idx).float().mean()).item())
        return loss, {
            "loss": float(loss.item()),
            "bg": float(l_bg.item()),
            "hneg": float(l_hneg.item()),
            "iso": float(l_iso.item()),
            "xpos": float(l_xpos.item()),
            "same": float(l_same.item()),
            "c1nce": float(l_c1nce.item()),
            "xnce": float(l_xnce.item()),
            "kl": float(l_kl.item()),
            "cos_bg": float(((sim * m_bg).sum() / c_bg).item()),
            "cos_hneg": float(((sim * m_hneg).sum() / c_hneg).item()),
            "cos_iso": float(((sim * m_iso).sum() / c_iso).item()),
            "cos_xpos": float(((sim * m_xpos).sum() / c_xpos).item()),
            "cos_same": float(((sim * m_same).sum() / c_same).item()),
            "c1_acc1": c1_acc1,
            "xnce_acc1": xnce_acc1,
            "scale": float(logit_scale.item()),
            "scale_c1": float(logit_scale_c1.item()),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs/analogs/specembed_ann_v3"))
    ap.add_argument("--xmass-cache", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data/tmp/specembed_v3_20261204/xmass_cache"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--b-anchor", type=int, default=256)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-pma-slots", type=int, default=4)
    ap.add_argument("--real-mix-prob", type=float, default=0.55)
    ap.add_argument("--ce-drop-prob", type=float, default=0.50)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile-only", action="store_true", help="Run short throughput/VRAM profile without saving best.pt")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import numba

    numba.set_num_threads(max(1, min(4, compile_cache.grant())))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope:
        train_data = _V4UnifiedCoTrainData(args.data_root.resolve(), real_mix_prob=args.real_mix_prob)
        train_data.mine_cross_mass_analogs_gpu(
            device, k=16, min_tan=0.45, min_delta_mass=5.0, cache_dir=args.xmass_cache
        )

        cfg = SpecEmbedV3Config(
            max_peaks=args.max_peaks,
            n_layers=args.n_layers,
            n_pma_slots=args.n_pma_slots,
        )
        model = SpecEmbedEncoderV3(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] SpecEmbedEncoderV3 params={n_params:,} cfg={cfg.to_dict()}", flush=True)

        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        compiled_model = torch.compile(model)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-2,
            betas=(0.9, 0.98),
            fused=(device.type == "cuda"),
        )
        bit_masks = torch.ones(64, device=device, dtype=torch.int64) << torch.arange(64, device=device, dtype=torch.int64)

        # Warm up Numba kernels before starting background prefetch
        t_nb0 = time.monotonic()
        rng_warm = np.random.default_rng(args.seed + 1)
        _ = train_data.sample_batch(
            rng_warm, b_anchor=args.b_anchor, max_peaks=args.max_peaks, ce_drop_prob=args.ce_drop_prob
        )
        t_nb1 = time.monotonic()
        _ = train_data.sample_batch(
            rng_warm, b_anchor=args.b_anchor, max_peaks=args.max_peaks, ce_drop_prob=args.ce_drop_prob
        )
        print(
            f"[numba] compile+1st={t_nb1 - t_nb0:.2f}s | warm batch={(time.monotonic() - t_nb1) * 1000.0:.2f} ms",
            flush=True,
        )

        q_batches: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _prefetch_worker() -> None:
            rng_w = np.random.default_rng(args.seed)
            while not stop_ev.is_set():
                b = train_data.sample_batch(
                    rng_w, b_anchor=args.b_anchor, max_peaks=args.max_peaks, ce_drop_prob=args.ce_drop_prob
                )
                while not stop_ev.is_set():
                    try:
                        q_batches.put(b, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        pref = threading.Thread(target=_prefetch_worker, daemon=True)
        pref.start()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_train0 = time.monotonic()
        warmup = min(600, max(10, args.steps // 10))
        ema_decay = 0.9985
        ema_params = list(ema_model.parameters())
        mod_params = list(model.parameters())
        n_bags = 4 * args.b_anchor
        history: list[dict] = []
        t_after_compile: float | None = None

        try:
            for step in range(1, args.steps + 1):
                if step <= warmup:
                    lr_cur = args.lr * (step / float(max(1, warmup)))
                else:
                    prog = (step - warmup) / float(max(1, args.steps - warmup))
                    lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                batch = q_batches.get()
                p_mz = torch.from_numpy(batch["p_mz"]).to(device, non_blocking=True)
                p_nl = torch.from_numpy(batch["p_nl"]).to(device, non_blocking=True)
                p_int = torch.from_numpy(batch["p_int"]).to(device, non_blocking=True)
                p_mask = torch.from_numpy(batch["p_mask"]).to(device, non_blocking=True)
                pmz = torch.from_numpy(batch["pmz"]).to(device, non_blocking=True)
                neu = torch.from_numpy(batch["neutral_mass"]).to(device, non_blocking=True)
                add_id = torch.from_numpy(batch["adduct_id"]).to(device, non_blocking=True)
                pol_id = torch.from_numpy(batch["polarity_id"]).to(device, non_blocking=True)
                ce_ev = torch.from_numpy(batch["ce"]).to(device, non_blocking=True)
                bag_id = torch.from_numpy(batch["bag_id"]).to(device, non_blocking=True)
                key_id = torch.from_numpy(batch["key_id"]).to(device, non_blocking=True)
                mass = torch.from_numpy(batch["mass"]).to(device, non_blocking=True)
                fp_u64 = torch.from_numpy(batch["fp"].view(np.int64)).to(device, non_blocking=True)
                pop = torch.from_numpy(batch["pop"]).to(device, non_blocking=True)

                tan = _gpu_tanimoto_matrix(fp_u64, pop, key_id, bit_masks)

                do_log = (step == 1) or (step % args.log_every == 0) or (step == args.steps)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_scans, g_scans = compiled_model(p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id, ce=ce_ev)
                z_bags = pool_bag_embeddings(z_scans.float(), g_scans.float(), bag_id, n_bags=n_bags)
                loss, m = _compute_v3_loss(
                    z_bags,
                    model.logit_scale,
                    model.logit_scale_c1,
                    tan,
                    key_id,
                    mass,
                    args.b_anchor,
                    return_metrics=do_log,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

                with torch.no_grad():
                    for ep, mp in zip(ema_params, mod_params, strict=True):
                        ep.mul_(ema_decay).add_(mp, alpha=1.0 - ema_decay)

                if step == 5 and device.type == "cuda":
                    torch.cuda.synchronize(device)
                    t_after_compile = time.monotonic()

                if do_log:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt = time.monotonic() - t_train0
                    if t_after_compile is not None and step > 5:
                        ms_steady = 1000.0 * (time.monotonic() - t_after_compile) / (step - 5)
                    else:
                        ms_steady = 1000.0 * dt / step
                    m["step"] = step
                    m["lr"] = round(lr_cur, 6)
                    m["ms_step"] = round(ms_steady, 2)
                    m["gate_std"] = round(float(g_scans.detach().float().std().item()), 4)
                    history.append(m)
                    print(
                        f"[step {step:5d}/{args.steps}] loss={m['loss']:.4f} bg={m['bg']:.4f} hneg={m['hneg']:.4f} "
                        f"iso={m['iso']:.4f} xpos={m['xpos']:.4f} c1={m['c1nce']:.3f}(a1={m['c1_acc1']:.3f}) "
                        f"xn={m['xnce']:.3f}(a1={m['xnce_acc1']:.3f}) kl={m['kl']:.3f} | "
                        f"cos[bg={m['cos_bg']:.3f} hn={m['cos_hneg']:.3f} iso={m['cos_iso']:.3f} "
                        f"xp={m['cos_xpos']:.3f} sm={m['cos_same']:.3f}] g_sd={m['gate_std']:.3f} | {ms_steady:.1f}ms/st",
                        flush=True,
                    )
        finally:
            stop_ev.set()
            pref.join(timeout=2.0)

        train_wall_s = round(time.monotonic() - t_train0, 2)
        peak_vram_gib = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
            if device.type == "cuda"
            else 0.0
        )

        if not args.profile_only:
            ckpt_path = args.out_dir / "best.pt"
            torch.save(
                {
                    "arch": "specembed_ann_v3",
                    "cfg": cfg.to_dict(),
                    "state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                    "steps": args.steps,
                    "train_wall_s": train_wall_s,
                    "peak_vram_gib": peak_vram_gib,
                    "n_v4_clean_keys": train_data.n_owners,
                    "data_stats": train_data.stats,
                    "ce_drop_prob": args.ce_drop_prob,
                    "real_mix_prob": args.real_mix_prob,
                    "v4_leak_check": train_data.v4_leak_check,
                },
                ckpt_path,
            )
            print(f"[saved] {ckpt_path} | train_wall={train_wall_s}s | peak_vram={peak_vram_gib} GiB", flush=True)
        else:
            print(f"[profile] wall={train_wall_s}s | peak_vram={peak_vram_gib} GiB", flush=True)

    meta_out = {
        "arch": "specembed_ann_v3",
        "cfg": cfg.to_dict(),
        "params": n_params,
        "steps": args.steps,
        "b_anchor": args.b_anchor,
        "real_mix_prob": args.real_mix_prob,
        "ce_drop_prob": args.ce_drop_prob,
        "train_wall_s": train_wall_s,
        "peak_vram_gib": peak_vram_gib,
        "data_stats": train_data.stats,
        "v4_leak_check": train_data.v4_leak_check,
        "final_metrics": history[-1] if history else {},
        "history": history,
        "usage": scope.report(),
    }
    meta_name = "profile_meta.json" if args.profile_only else "train_meta.json"
    (args.out_dir / meta_name).write_text(json.dumps(meta_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
