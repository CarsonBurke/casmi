"""Zero-RDKit, mmap-backed heavy-atom-bucketed data loader & multi-scale curriculum corrupter
for `GraphCompletionDecoder`.

Reads the prepared V4+H2-clean CSR graph store + memory-mapped `library_open_v2/spectra_store`
and `DistillStore` (`COCONUT+LOTUS` timsTOF NPs), builds permutation-aligned multi-scale
corrupted partial graphs (local substituent deletion, missing ring / half-core removal,
intermediate frontier states, and 100% empty-start de-novo assembly), and packs static-shape
heavy-atom buckets (`<=20`, `21-35`, `36-50`, `51-72`, `73-96`) for zero-recompile `torch.compile`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numba import njit

from casmi.chem import ELEMENTS
from casmi.distill.store import CHANNEL_ADDUCT, CHANNEL_CE, PROTON_MASS, DistillStore
from casmi.spectra import SpectrumStore
from casmi.specworld.bond_frontier import (
    _H_MASS,
    _MASS_BY_Z,
    CERTIFIED_VALENCE_TABLE,
    ORGANIC_MAX_VALENCE_TABLE,
    compute_observed_partial_features,
)
from casmi.specworld.discrete_generator import MASK_CHARGE, encode_adduct_id

# Heavy-atom buckets: (min_atoms, max_atoms, pad_N, default_batch_size)
ATOM_BUCKETS: tuple[tuple[int, int, int, int], ...] = (
    (2, 20, 20, 64),
    (21, 35, 36, 48),
    (36, 50, 52, 32),
    (51, 72, 72, 16),
    (73, 96, 96, 8),
)

# High-utilization RTX 5090 buckets (equalized B*N^2 across buckets -> >=455 W / >=1,400 g/s in BF16!)
ATOM_BUCKETS_V3: tuple[tuple[int, int, int, int], ...] = (
    (2, 20, 20, 512),
    (21, 35, 36, 288),
    (36, 50, 52, 144),
    (51, 72, 72, 72),
    (73, 96, 96, 36),
)

# High-utilization RTX 5090 buckets for 17.4M-param GC v6 (`d_model=256, d_pair=256, n_layers=8`, <=20 GiB VRAM!)
ATOM_BUCKETS_V6: tuple[tuple[int, int, int, int], ...] = (
    (2, 20, 20, 384),
    (21, 35, 36, 192),
    (36, 50, 52, 96),
    (51, 72, 72, 48),
    (73, 96, 96, 24),
)


@njit(cache=True)
def _mix64(x: np.uint64) -> np.uint64:
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


@njit(cache=True)
def _build_adj_and_wl2(
    n: int,
    atom_z: np.ndarray,
    atom_q: np.ndarray,
    atom_ring: np.ndarray,
    uv: np.ndarray,
    b_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build dense bond matrix `(n, n)` and 0/1/2-hop Weisfeiler-Lehman atom environment hashes."""
    bmat = np.zeros((n, n), dtype=np.int8)
    for k in range(len(uv)):
        u = int(uv[k, 0])
        v = int(uv[k, 1])
        o = int(b_order[k])
        bmat[u, v] = o
        bmat[v, u] = o

    h0 = np.empty(n, dtype=np.uint64)
    for i in range(n):
        r_bit = np.uint64(1 if int(atom_ring[i]) > 0 else 0)
        q_off = np.uint64(int(atom_q[i]) + 4)
        h0[i] = _mix64(np.uint64(int(atom_z[i])) * np.uint64(131) + q_off * np.uint64(17) + r_bit)

    h1 = np.empty(n, dtype=np.uint64)
    for i in range(n):
        s_acc = np.uint64(0)
        x_acc = np.uint64(0)
        deg = 0
        for j in range(n):
            o = int(bmat[i, j])
            if o > 0:
                term = _mix64(h0[j] ^ (np.uint64(o) * np.uint64(0x9E3779B97F4A7C15)))
                s_acc += term
                x_acc ^= term
                deg += 1
        h1[i] = _mix64(h0[i] ^ (s_acc * np.uint64(31)) ^ x_acc ^ (np.uint64(deg) * np.uint64(0x517CC1B727220A95)))

    h2 = np.empty(n, dtype=np.uint64)
    for i in range(n):
        s_acc = np.uint64(0)
        x_acc = np.uint64(0)
        for j in range(n):
            o = int(bmat[i, j])
            if o > 0:
                term = _mix64(h1[j] ^ (np.uint64(o) * np.uint64(0x9E3779B97F4A7C15)))
                s_acc += term
                x_acc ^= term
        h2[i] = _mix64(h1[i] ^ (s_acc * np.uint64(37)) ^ x_acc)
    return bmat, h0, h1, h2


@njit(cache=True)
def extract_wl2_mcs_core(
    t_z: np.ndarray,
    t_q: np.ndarray,
    t_ring: np.ndarray,
    t_uv: np.ndarray,
    t_bo: np.ndarray,
    d_z: np.ndarray,
    d_q: np.ndarray,
    d_ring: np.ndarray,
    d_uv: np.ndarray,
    d_bo: np.ndarray,
) -> np.ndarray:
    """Fast zero-RDKit Numba extractor of the largest connected induced common subgraph (`MCS` proxy)
    between target graph `T` and a real cross-formula analog `D`.

    Returns sorted target atom indices in the matched core (empty if no valid core >= 2 atoms found).
    """
    nt = len(t_z)
    nd = len(d_z)
    if nt < 4 or nd < 3:
        return np.empty(0, dtype=np.int64)

    tb, th0, th1, th2 = _build_adj_and_wl2(nt, t_z, t_q, t_ring, t_uv, t_bo)
    db, dh0, dh1, dh2 = _build_adj_and_wl2(nd, d_z, d_q, d_ring, d_uv, d_bo)

    # Collect up to 8 seed anchor pairs: prefer WL-2 ring matches, then WL-2 any, then WL-1 ring/any
    seed_t = np.empty(8, dtype=np.int32)
    seed_d = np.empty(8, dtype=np.int32)
    n_seeds = 0
    for level in range(4):
        if n_seeds >= 8:
            break
        for i in range(nt):
            if n_seeds >= 8:
                break
            if (level == 0 or level == 2) and int(t_ring[i]) == 0:
                continue
            for j in range(nd):
                if int(t_z[i]) != int(d_z[j]):
                    continue
                ok = (th2[i] == dh2[j]) if level < 2 else (th1[i] == dh1[j])
                if ok:
                    seed_t[n_seeds] = i
                    seed_d[n_seeds] = j
                    n_seeds += 1
                    break

    if n_seeds == 0:
        return np.empty(0, dtype=np.int64)

    best_mask = np.zeros(nt, dtype=np.bool_)
    best_cnt = 0

    t2d = np.empty(nt, dtype=np.int32)
    used_d = np.empty(nd, dtype=np.bool_)
    q_t = np.empty(nt, dtype=np.int32)

    for si in range(n_seeds):
        t2d.fill(-1)
        used_d.fill(False)
        st_i = seed_t[si]
        sd_i = seed_d[si]
        t2d[st_i] = sd_i
        used_d[sd_i] = True
        q_t[0] = st_i
        head = 0
        tail = 1

        while head < tail:
            ut = q_t[head]
            head += 1
            ud = t2d[ut]
            for vt in range(nt):
                o_t = int(tb[ut, vt])
                if o_t == 0 or t2d[vt] >= 0:
                    continue
                # Find best consistent unmatched neighbor vd of ud in D
                best_vd = -1
                best_prio = -1
                for vd in range(nd):
                    if used_d[vd] or int(db[ud, vd]) != o_t or int(d_z[vd]) != int(t_z[vt]):
                        continue
                    # Enforce exact induced subgraph consistency with all already-matched neighbors of vt!
                    consistent = True
                    for wt in range(nt):
                        wd = t2d[wt]
                        if wd >= 0 and int(tb[vt, wt]) != int(db[vd, wd]):
                            consistent = False
                            break
                    if not consistent:
                        continue
                    prio = 3 if th2[vt] == dh2[vd] else (2 if th1[vt] == dh1[vd] else (1 if th0[vt] == dh0[vd] else 0))
                    if prio > best_prio:
                        best_prio = prio
                        best_vd = vd
                        if prio == 3:
                            break
                if best_vd >= 0:
                    t2d[vt] = best_vd
                    used_d[best_vd] = True
                    q_t[tail] = vt
                    tail += 1

        if tail > best_cnt:
            best_cnt = tail
            best_mask.fill(False)
            for k in range(tail):
                best_mask[q_t[k]] = True

    if best_cnt < 2:
        return np.empty(0, dtype=np.int64)

    # Ensure strictly proper subgraph (`best_cnt < nt`) by dropping 1 peripheral atom if needed
    if best_cnt >= nt:
        drop_u = nt - 1
        for i in range(nt):
            deg_i = 0
            for j in range(nt):
                if tb[i, j] > 0:
                    deg_i += 1
            if deg_i == 1:
                drop_u = i
                break
        best_mask[drop_u] = False
        best_cnt -= 1

    out = np.empty(best_cnt, dtype=np.int64)
    p = 0
    for i in range(nt):
        if best_mask[i]:
            out[p] = i
            p += 1
    return out

@njit(cache=True)
def _is_connected_bmat(bmat: np.ndarray, m: int) -> bool:
    """True iff the `m`-atom bond matrix `bmat[:m, :m]` forms a single connected component."""
    if m <= 1:
        return True
    visited = np.zeros(m, dtype=np.bool_)
    queue = np.empty(m, dtype=np.int32)
    visited[0] = True
    queue[0] = 0
    head = 0
    tail = 1
    while head < tail:
        cur = int(queue[head])
        head += 1
        for nb in range(m):
            if (not visited[nb]) and int(bmat[cur, nb]) > 0:
                visited[nb] = True
                queue[tail] = nb
                tail += 1
    return tail == m


@njit(cache=True)
def align_incompatible_donor_core(
    t_z: np.ndarray,
    t_q: np.ndarray,
    t_ring: np.ndarray,
    t_uv: np.ndarray,
    t_bo: np.ndarray,
    d_z: np.ndarray,
    d_q: np.ndarray,
    d_ring: np.ndarray,
    d_uv: np.ndarray,
    d_bo: np.ndarray,
    keep_frac: float,
    allow_full: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align a real cross-formula donor `D` to target `T` INCLUDING `D`'s incompatible region!

    1. Finds largest WL-2-hop MCS bijection `(t_i <-> d_i)` between `T` and `D`.
    2. Expands outward in `D` beyond the MCS up to `round(nd * keep_frac)` atoms, pairing each
       mismatched donor atom with an element-matched unmatched target atom closest in `T` to the MCS.
    3. Returns `(t_order, donor_bonds, donor_charges)` where `donor_bonds` and `donor_charges`
       come STRICTLY from the REAL donor `D` (containing real wrong rings/linkers/substituents!),
       NOT from the target graph `T`!
    """
    nt = len(t_z)
    nd = len(d_z)
    empty_idx = np.empty(0, dtype=np.int64)
    empty_b = np.empty((0, 0), dtype=np.int8)
    empty_q = np.empty(0, dtype=np.int8)
    if nt < 5 or nd < 4:
        return empty_idx, empty_b, empty_q

    tb, th0, th1, th2 = _build_adj_and_wl2(nt, t_z, t_q, t_ring, t_uv, t_bo)
    db, dh0, dh1, dh2 = _build_adj_and_wl2(nd, d_z, d_q, d_ring, d_uv, d_bo)

    seed_t = np.empty(8, dtype=np.int32)
    seed_d = np.empty(8, dtype=np.int32)
    n_seeds = 0
    for level in range(4):
        if n_seeds >= 8:
            break
        for i in range(nt):
            if n_seeds >= 8:
                break
            if (level == 0 or level == 2) and int(t_ring[i]) == 0:
                continue
            for j in range(nd):
                if int(t_z[i]) != int(d_z[j]):
                    continue
                ok = (th2[i] == dh2[j]) if level < 2 else (th1[i] == dh1[j])
                if ok:
                    seed_t[n_seeds] = i
                    seed_d[n_seeds] = j
                    n_seeds += 1
                    break

    if n_seeds == 0:
        return empty_idx, empty_b, empty_q

    best_t2d = np.full(nt, -1, dtype=np.int32)
    best_used_d = np.zeros(nd, dtype=np.bool_)
    best_cnt = 0

    t2d = np.empty(nt, dtype=np.int32)
    used_d = np.empty(nd, dtype=np.bool_)
    q_t = np.empty(nt, dtype=np.int32)

    for si in range(n_seeds):
        t2d.fill(-1)
        used_d.fill(False)
        st_i = seed_t[si]
        sd_i = seed_d[si]
        t2d[st_i] = sd_i
        used_d[sd_i] = True
        q_t[0] = st_i
        head = 0
        tail = 1
        while head < tail:
            ut = q_t[head]
            head += 1
            ud = t2d[ut]
            for vt in range(nt):
                o_t = int(tb[ut, vt])
                if o_t == 0 or t2d[vt] >= 0:
                    continue
                best_vd = -1
                best_prio = -1
                for vd in range(nd):
                    if used_d[vd] or int(db[ud, vd]) != o_t or int(d_z[vd]) != int(t_z[vt]):
                        continue
                    consistent = True
                    for wt in range(nt):
                        wd = t2d[wt]
                        if wd >= 0 and int(tb[vt, wt]) != int(db[vd, wd]):
                            consistent = False
                            break
                    if not consistent:
                        continue
                    prio = 3 if th2[vt] == dh2[vd] else (2 if th1[vt] == dh1[vd] else (1 if th0[vt] == dh0[vd] else 0))
                    if prio > best_prio:
                        best_prio = prio
                        best_vd = vd
                        if prio == 3:
                            break
                if best_vd >= 0:
                    t2d[vt] = best_vd
                    used_d[best_vd] = True
                    q_t[tail] = vt
                    tail += 1
        if tail > best_cnt:
            best_cnt = tail
            for i in range(nt):
                best_t2d[i] = t2d[i]
            for j in range(nd):
                best_used_d[j] = used_d[j]

    if best_cnt < 2:
        return empty_idx, empty_b, empty_q

    # Compute shortest-path distance in T from matched MCS core
    dist_t = np.full(nt, nt + 1, dtype=np.int32)
    bfs_t = np.empty(nt, dtype=np.int32)
    h_t = 0
    t_t = 0
    for i in range(nt):
        if best_t2d[i] >= 0:
            dist_t[i] = 0
            bfs_t[t_t] = i
            t_t += 1
    while h_t < t_t:
        u = bfs_t[h_t]
        h_t += 1
        du = dist_t[u] + 1
        for v in range(nt):
            if tb[u, v] > 0 and du < dist_t[v]:
                dist_t[v] = du
                bfs_t[t_t] = v
                t_t += 1

    # Expand outward in donor D beyond MCS, pairing mismatched donor atoms with element-matched T atoms!
    max_m = nt if allow_full else (nt - 1)
    m_want = int(round(float(nd) * keep_frac))
    if m_want < best_cnt + 1:
        m_want = best_cnt + 1
    if m_want > max_m:
        m_want = max_m

    q_d = np.empty(nd, dtype=np.int32)
    hd = 0
    td = 0
    for j in range(nd):
        if best_used_d[j]:
            q_d[td] = j
            td += 1

    cur_cnt = best_cnt
    while hd < td and cur_cnt < m_want:
        ud = q_d[hd]
        hd += 1
        for vd in range(nd):
            if best_used_d[vd] or db[ud, vd] == 0:
                continue
            z_need = int(d_z[vd])
            best_vt = -1
            best_dist = nt + 5
            for vt in range(nt):
                if best_t2d[vt] < 0 and int(t_z[vt]) == z_need and dist_t[vt] < best_dist:
                    best_dist = dist_t[vt]
                    best_vt = vt
            if best_vt >= 0:
                best_t2d[best_vt] = vd
                best_used_d[vd] = True
                q_d[td] = vd
                td += 1
                cur_cnt += 1
                if cur_cnt >= m_want:
                    break

    if cur_cnt < 3:
        return empty_idx, empty_b, empty_q
    if (not allow_full) and cur_cnt >= nt:
        # Drop 1 atom whose removal preserves donor-subgraph connectivity!
        dropped = False
        for cand_drop in range(nt - 1, -1, -1):
            if best_t2d[cand_drop] < 0:
                continue
            # Build trial donor adjacency over remaining `cur_cnt - 1` atoms
            rem_n = cur_cnt - 1
            rem_d = np.empty(rem_n, dtype=np.int32)
            rp = 0
            for i in range(nt):
                if i != cand_drop and best_t2d[i] >= 0:
                    rem_d[rp] = best_t2d[i]
                    rp += 1
            trial_b = np.zeros((rem_n, rem_n), dtype=np.int8)
            for a in range(rem_n):
                da = rem_d[a]
                for b in range(a + 1, rem_n):
                    o = int(db[da, rem_d[b]])
                    if o > 0:
                        trial_b[a, b] = o
                        trial_b[b, a] = o
            if _is_connected_bmat(trial_b, rem_n):
                best_t2d[cand_drop] = -1
                cur_cnt = rem_n
                dropped = True
                break
        if not dropped or cur_cnt < 3:
            return empty_idx, empty_b, empty_q

    t_order = np.empty(cur_cnt, dtype=np.int64)
    d_order = np.empty(cur_cnt, dtype=np.int32)
    p = 0
    for i in range(nt):
        if best_t2d[i] >= 0:
            t_order[p] = i
            d_order[p] = best_t2d[i]
            p += 1

    d_bonds = np.zeros((cur_cnt, cur_cnt), dtype=np.int8)
    d_charges = np.empty(cur_cnt, dtype=np.int8)
    has_core_edit = False
    for a in range(cur_cnt):
        da = d_order[a]
        ta = int(t_order[a])
        d_charges[a] = int(d_q[da])
        if int(d_charges[a]) != int(t_q[ta]):
            has_core_edit = True
        for b in range(a + 1, cur_cnt):
            o = int(db[da, d_order[b]])
            if o > 0:
                d_bonds[a, b] = o
                d_bonds[b, a] = o
            if o != int(tb[ta, int(t_order[b])]):
                has_core_edit = True

    # Require BOTH a connected donor core AND at least one genuine mapped bond/charge edit!
    if (not has_core_edit) or (not _is_connected_bmat(d_bonds, cur_cnt)):
        return empty_idx, empty_b, empty_q
    return t_order, d_bonds, d_charges


_ADDUCT_STR_CACHE: dict[int, int] = {}


def _build_store_adduct_lut(sp_store: SpectrumStore) -> np.ndarray:
    """Precompute `store.adduct_id -> compact bucket 0..11` lookup table (zero string work in hot path!)."""
    adducts = list(sp_store.adducts.names)
    lut = np.full(max(len(adducts), 1) + 1, 10, dtype=np.int64)
    for i, name in enumerate(adducts):
        pol = -1 if str(name).endswith("-") else 1
        lut[i] = encode_adduct_id(str(name), pol)
    return lut


def _build_store_pol_lut(sp_store: SpectrumStore) -> np.ndarray:
    """Precompute `store.adduct_id -> polarity (1=pos, 2=neg)` lookup table."""
    adducts = list(sp_store.adducts.names)
    lut = np.ones(max(len(adducts), 1) + 1, dtype=np.int64)
    for i, name in enumerate(adducts):
        lut[i] = 2 if str(name).endswith("-") else 1
    return lut


def pack_scans_for_completion(
    scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]],
    *,
    max_peaks: int = 128,
) -> dict[str, np.ndarray]:
    """Pack a query's multi-scan MS/MS bag into fixed `(max_peaks,)` arrays.

    Each element of `scans` is `(mz, inten, precursor_mz, adduct_id, ce_norm, has_ce, pol_12)`
    where `pol_12` is `1` for positive and `2` for negative.
    Allocates peak slots fairly across scans (preserving scan-level adduct/CE/polarity metadata!).
    """
    p_mz = np.zeros(max_peaks, dtype=np.float32)
    p_nl = np.zeros(max_peaks, dtype=np.float32)
    p_int = np.zeros(max_peaks, dtype=np.float32)
    p_add = np.zeros(max_peaks, dtype=np.int64)
    p_ce = np.zeros(max_peaks, dtype=np.float32)
    p_hce = np.zeros(max_peaks, dtype=np.float32)
    p_pol = np.zeros(max_peaks, dtype=np.int64)
    p_mask = np.zeros(max_peaks, dtype=np.bool_)

    valid_scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
    for mz, inten, pmz, aid, ce_n, hce, pol in scans:
        if len(mz) == 0 or len(inten) == 0 or pmz <= 0.0:
            continue
        mx = float(np.max(inten))
        if mx <= 0.0:
            continue
        rel = (inten.astype(np.float32, copy=False) / mx)
        keep = (mz >= 30.0) & (rel >= 0.002)
        if not np.any(keep):
            continue
        valid_scans.append((mz[keep].astype(np.float32, copy=False), rel[keep], pmz, aid, ce_n, hce, pol))

    if not valid_scans:
        return {
            "peak_mz": p_mz,
            "peak_nl": p_nl,
            "peak_int": p_int,
            "peak_adduct": p_add,
            "peak_ce": p_ce,
            "peak_has_ce": p_hce,
            "peak_pol": p_pol,
            "peak_mask": p_mask,
        }

    n_sc = len(valid_scans)
    per_sc = max(1, max_peaks // n_sc)
    pos = 0
    for si, (mz, rel, pmz, aid, ce_n, hce, pol) in enumerate(valid_scans):
        cap = (max_peaks - pos) if si == n_sc - 1 else min(per_sc, max_peaks - pos)
        if cap <= 0:
            break
        if len(mz) > cap:
            top = np.argpartition(rel, -cap)[-cap:]
            top = top[np.argsort(-rel[top])]
            mz_k = mz[top]
            rel_k = rel[top]
        else:
            order = np.argsort(-rel)
            mz_k = mz[order]
            rel_k = rel[order]
        k = len(mz_k)
        p_mz[pos : pos + k] = mz_k
        p_nl[pos : pos + k] = np.clip(pmz - mz_k, -2.0, 2500.0)
        p_int[pos : pos + k] = np.clip(rel_k, 0.0, 1.0)
        p_add[pos : pos + k] = aid
        p_ce[pos : pos + k] = ce_n
        p_hce[pos : pos + k] = hce
        p_pol[pos : pos + k] = pol
        p_mask[pos : pos + k] = True
        pos += k

    return {
        "peak_mz": p_mz,
        "peak_nl": p_nl,
        "peak_int": p_int,
        "peak_adduct": p_add,
        "peak_ce": p_ce,
        "peak_has_ce": p_hce,
        "peak_pol": p_pol,
        "peak_mask": p_mask,
    }


def _bfs_connected_subset(n: int, adj: list[list[int]], target_m: int, start: int, rng: np.random.Generator) -> list[int]:
    """Sample a connected BFS subgraph of size `target_m` starting at `start`."""
    visited = [start]
    seen = {start}
    idx = 0
    while idx < len(visited) and len(visited) < target_m:
        u = visited[idx]
        idx += 1
        nbs = adj[u]
        if len(nbs) > 1:
            order = rng.permutation(len(nbs))
            for oi in order:
                v = nbs[int(oi)]
                if v not in seen:
                    seen.add(v)
                    visited.append(v)
                    if len(visited) >= target_m:
                        break
        elif len(nbs) == 1:
            v = nbs[0]
            if v not in seen:
                seen.add(v)
                visited.append(v)
    return visited


def _largest_connected_subset(adj: list[list[int]], keep_set: set[int]) -> list[int]:
    """Return sorted atom indices of the largest connected component induced by `keep_set`."""
    visited_all: set[int] = set()
    best: list[int] = []
    for s in keep_set:
        if s in visited_all:
            continue
        comp = [s]
        visited_all.add(s)
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in adj[u]:
                if v in keep_set and v not in visited_all:
                    visited_all.add(v)
                    comp.append(v)
        if len(comp) > len(best):
            best = comp
    best.sort()
    return best


def _delete_one_ring_core(
    n: int,
    adj: list[list[int]],
    atom_ring: np.ndarray,
    rng: np.random.Generator,
) -> list[int] | None:
    """Delete one whole ring (preferring peripheral rings) + any disconnected pendant branches."""
    ring_atoms = np.flatnonzero(atom_ring > 0)
    if len(ring_atoms) < 3 or n < 6:
        return None
    # Prefer starting on a peripheral ring atom (ring degree == 2) so we delete an outer ring cleanly
    periph = [int(i) for i in ring_atoms.tolist() if sum(1 for nb in adj[int(i)] if atom_ring[nb] > 0) <= 2]
    start = int(periph[int(rng.integers(len(periph)))]) if periph else int(ring_atoms[int(rng.integers(len(ring_atoms)))])
    # Collect 4..6 contiguous ring atoms around `start`
    max_del = int(rng.integers(4, 7))
    del_ring = [start]
    del_set = {start}
    head = 0
    while head < len(del_ring) and len(del_ring) < max_del:
        u = del_ring[head]
        head += 1
        nbs = [nb for nb in adj[u] if atom_ring[nb] > 0 and nb not in del_set]
        # Prefer non-fusion ring neighbors first so we don't chew into an adjacent fused ring
        nbs.sort(key=lambda nb: sum(1 for k in adj[nb] if atom_ring[k] > 0))
        for nb in nbs:
            if nb not in del_set:
                del_set.add(nb)
                del_ring.append(nb)
                if len(del_ring) >= max_del:
                    break
    keep_set = {i for i in range(n) if i not in del_set}
    if len(keep_set) < 2:
        return None
    kept = _largest_connected_subset(adj, keep_set)
    if len(kept) < 2 or len(kept) >= n:
        return None
    return kept


def _bfs_distances_from_set(n: int, adj: list[list[int]], seeds: list[int]) -> np.ndarray:
    """Shortest-path distance in the target graph from `seeds` (for canonical frontier-first ordering)."""
    dist = np.full(n, n + 1, dtype=np.int32)
    q: list[int] = []
    for s in seeds:
        dist[s] = 0
        q.append(s)
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        du = int(dist[u]) + 1
        for v in adj[u]:
            if du < int(dist[v]):
                dist[v] = du
                q.append(v)
    return dist


def apply_synthetic_wrong_core_edits(
    cur_bonds_sub: np.ndarray,
    target_bonds_sub: np.ndarray,
    ez_sub: np.ndarray,
    aq_sub: np.ndarray,
    rng: np.random.Generator,
    *,
    n_edits: int | None = None,
) -> tuple[np.ndarray, bool]:
    """Apply chemically valid synthetic wrong-core edits (leaf shift, connected edge swap, bond-order flip).

    Strictly enforces BOTH:
      1. Every committed edit preserves single-component connectivity of the `m`-atom core, and
      2. Returns `(edited_bonds, True)` ONLY if the final core is connected AND has >= 1 genuine bond change
         relative to `target_bonds_sub` (otherwise returns `(target_bonds_sub.copy(), False)`).
    """
    m = int(cur_bonds_sub.shape[0])
    if m < 3:
        return target_bonds_sub.copy(), False
    out_b = np.asarray(cur_bonds_sub, dtype=np.int8).copy()
    if not _is_connected_bmat(out_b, m):
        return target_bonds_sub.copy(), False
    cur_deg = out_b.sum(axis=1).astype(np.int16)

    def _try_leaf_shift(b_i: int, a_i: int, ap: int) -> bool:
        ord_ab = int(out_b[a_i, b_i])
        if ord_ab <= 0 or ap in (a_i, b_i) or out_b[ap, b_i] > 0 or target_bonds_sub[ap, b_i] > 0:
            return False
        v_ap = int(ORGANIC_MAX_VALENCE_TABLE[int(ez_sub[ap]), int(aq_sub[ap]) + 2])
        if int(cur_deg[ap]) + ord_ab > v_ap:
            return False
        out_b[a_i, b_i] = out_b[b_i, a_i] = 0
        out_b[ap, b_i] = out_b[b_i, ap] = ord_ab
        if not _is_connected_bmat(out_b, m):
            out_b[ap, b_i] = out_b[b_i, ap] = 0
            out_b[a_i, b_i] = out_b[b_i, a_i] = ord_ab
            return False
        cur_deg[a_i] -= ord_ab
        cur_deg[ap] += ord_ab
        return True

    def _try_edge_swap(u_b: int, v_b: int, w_i: int) -> bool:
        if int(out_b[u_b, v_b]) != 1 or w_i in (u_b, v_b) or out_b[u_b, w_i] > 0 or target_bonds_sub[u_b, w_i] > 0:
            return False
        v_w = int(ORGANIC_MAX_VALENCE_TABLE[int(ez_sub[w_i]), int(aq_sub[w_i]) + 2])
        if int(cur_deg[w_i]) + 1 > v_w:
            return False
        out_b[u_b, v_b] = out_b[v_b, u_b] = 0
        out_b[u_b, w_i] = out_b[w_i, u_b] = 1
        if not _is_connected_bmat(out_b, m):
            out_b[u_b, w_i] = out_b[w_i, u_b] = 0
            out_b[u_b, v_b] = out_b[v_b, u_b] = 1
            return False
        cur_deg[v_b] -= 1
        cur_deg[w_i] += 1
        return True

    def _try_bond_order_flip(u_b: int, v_b: int) -> bool:
        old = int(out_b[u_b, v_b])
        if old <= 0:
            return False
        if old >= 2:
            if old - 1 == int(target_bonds_sub[u_b, v_b]) and np.array_equal(out_b, target_bonds_sub):
                return False
            out_b[u_b, v_b] = out_b[v_b, u_b] = old - 1
            cur_deg[u_b] -= 1
            cur_deg[v_b] -= 1
            return True
        vu = int(ORGANIC_MAX_VALENCE_TABLE[int(ez_sub[u_b]), int(aq_sub[u_b]) + 2])
        vv = int(ORGANIC_MAX_VALENCE_TABLE[int(ez_sub[v_b]), int(aq_sub[v_b]) + 2])
        if int(cur_deg[u_b]) + 1 <= vu and int(cur_deg[v_b]) + 1 <= vv:
            out_b[u_b, v_b] = out_b[v_b, u_b] = 2
            cur_deg[u_b] += 1
            cur_deg[v_b] += 1
            return True
        return False

    steps = int(rng.integers(1, 4)) if n_edits is None else int(n_edits)
    for _ed in range(steps):
        u_ed = float(rng.random())
        if u_ed < 0.50:
            leaves = [b_i for b_i in range(m) if int((out_b[:, b_i] > 0).sum()) == 1]
            if leaves:
                b_i = int(leaves[int(rng.integers(len(leaves)))])
                a_i = int(np.flatnonzero(out_b[:, b_i] > 0)[0])
                cands = [ap for ap in range(m) if ap not in (a_i, b_i)]
                rng.shuffle(cands)
                for ap in cands:
                    if _try_leaf_shift(b_i, a_i, ap):
                        break
        elif u_ed < 0.80:
            us_c, vs_c = np.nonzero(np.triu(out_b == 1, 1))
            if len(us_c) > 0:
                order_e = rng.permutation(len(us_c))
                done_swap = False
                for k_pick in order_e.tolist():
                    u_b = int(us_c[k_pick])
                    v_b = int(vs_c[k_pick])
                    w_cands = [w_i for w_i in range(m) if w_i not in (u_b, v_b)]
                    rng.shuffle(w_cands)
                    for w_i in w_cands:
                        if _try_edge_swap(u_b, v_b, w_i):
                            done_swap = True
                            break
                    if done_swap:
                        break
        else:
            us_c, vs_c = np.nonzero(np.triu(out_b > 0, 1))
            if len(us_c) > 0:
                order_e = rng.permutation(len(us_c))
                for k_pick in order_e.tolist():
                    if _try_bond_order_flip(int(us_c[k_pick]), int(vs_c[k_pick])):
                        break

    # Deterministic fallback if random attempts left the core unchanged
    if np.array_equal(out_b, target_bonds_sub):
        fixed = False
        for b_i in range(m):
            if int((out_b[:, b_i] > 0).sum()) == 1:
                a_i = int(np.flatnonzero(out_b[:, b_i] > 0)[0])
                for ap in range(m):
                    if _try_leaf_shift(b_i, a_i, ap) and not np.array_equal(out_b, target_bonds_sub):
                        fixed = True
                        break
            if fixed:
                break
        if not fixed:
            us_c, vs_c = np.nonzero(np.triu(out_b == 1, 1))
            for k_pick in range(len(us_c)):
                u_b, v_b = int(us_c[k_pick]), int(vs_c[k_pick])
                for w_i in range(m):
                    if _try_edge_swap(u_b, v_b, w_i) and not np.array_equal(out_b, target_bonds_sub):
                        fixed = True
                        break
                if fixed:
                    break
        if not fixed:
            us_c, vs_c = np.nonzero(np.triu(out_b > 0, 1))
            for k_pick in range(len(us_c)):
                if _try_bond_order_flip(int(us_c[k_pick]), int(vs_c[k_pick])) and not np.array_equal(
                    out_b, target_bonds_sub
                ):
                    break

    ok = _is_connected_bmat(out_b, m) and (not np.array_equal(out_b, target_bonds_sub))
    if not ok:
        return target_bonds_sub.copy(), False
    return out_b, True


def corrupt_and_align_graph(
    atom_z: np.ndarray,
    atom_q: np.ndarray,
    atom_h: np.ndarray,
    atom_v: np.ndarray,
    atom_ring: np.ndarray,
    uv: np.ndarray,
    b_order: np.ndarray,
    b_flags: np.ndarray,
    rng: np.random.Generator,
    *,
    force_mode: str | None = None,
    allow_perturb: bool = True,
    external_core: np.ndarray | None = None,
    external_incompat: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    curriculum: str = "v2",
) -> dict[str, np.ndarray]:
    """Multi-scale serving-matched curriculum corruption with ZERO target-valence leak.

    `curriculum="v2"` modes: `local` (20%), `ring_del` (20%), `ring_half` (20%), `frontier` (20%), `empty` (20%).
    `curriculum="v3"` donor-conditioned scaffold-hop modes:
      - `xform_mcs` (25%), `low_keep` (20%), `ring_del` (15%), `local` (10%), `frontier` (15%), `empty` (15%).
    `curriculum="v4"` wrong-core rewrite modes (real incompatible donors + regioisomer/wrong-ring cores!):
      - `xform_incompat` (25%): REAL cross-formula analog bonds & charges (including wrong rings/linkers/branches!),
      - `wrong_core_synth` (15%): chemically valid regioisomer shift / wrong-ring closure / multi-bond-order edit,
      - `xform_mcs` (15%), `low_keep` (15%), `ring_del` (10%), `frontier` (10%), `empty` (10%).

    All observed inputs (`cur_rem`, `cur_max_rem`, `cur_charges`, `comp_mass`, `progress`) are
    computed STRICTLY via `compute_observed_partial_features` from `(elements_z, cur_bonds,
    donor_atom_mask, donor_charges, h_target)` with ZERO dependence on target valence/charges/bonds!
    """
    n = len(atom_z)
    if force_mode is None:
        u_mode = float(rng.random())
        if curriculum == "v6b":
            if u_mode < 0.40:
                mode = "xform_incompat" if (external_incompat is not None and len(external_incompat[0]) >= 3) else "wrong_core_synth"
            elif u_mode < 0.55:
                mode = "ring_del"
            elif u_mode < 0.70:
                mode = "low_keep"
            elif u_mode < 0.80:
                mode = "xform_mcs" if (external_core is not None and 2 <= len(external_core) < n) else "low_keep"
            elif u_mode < 0.90:
                mode = "wrong_core_synth"
            else:
                mode = "empty"
        elif curriculum == "v6":
            if u_mode < 0.55:
                mode = "xform_incompat" if (external_incompat is not None and len(external_incompat[0]) >= 3) else "wrong_core_synth"
            elif u_mode < 0.70:
                mode = "xform_mcs" if (external_core is not None and 2 <= len(external_core) < n) else "low_keep"
            elif u_mode < 0.80:
                mode = "low_keep"
            elif u_mode < 0.90:
                mode = "wrong_core_synth"
            else:
                mode = "empty"
        elif curriculum == "v4":
            if u_mode < 0.25:
                mode = "xform_incompat" if (external_incompat is not None and len(external_incompat[0]) >= 3) else "wrong_core_synth"
            elif u_mode < 0.40:
                mode = "wrong_core_synth"
            elif u_mode < 0.55:
                mode = "xform_mcs" if (external_core is not None and 2 <= len(external_core) < n) else "low_keep"
            elif u_mode < 0.70:
                mode = "low_keep"
            elif u_mode < 0.80:
                mode = "ring_del"
            elif u_mode < 0.90:
                mode = "frontier"
            else:
                mode = "empty"
        elif curriculum == "v3":
            if u_mode < 0.25:
                mode = "xform_mcs" if (external_core is not None and 2 <= len(external_core) < n) else "low_keep"
            elif u_mode < 0.45:
                mode = "low_keep"
            elif u_mode < 0.60:
                mode = "ring_del"
            elif u_mode < 0.70:
                mode = "local"
            elif u_mode < 0.85:
                mode = "frontier"
            else:
                mode = "empty"
        else:
            if u_mode < 0.20:
                mode = "local"
            elif u_mode < 0.40:
                mode = "ring_del"
            elif u_mode < 0.60:
                mode = "ring_half"
            elif u_mode < 0.80:
                mode = "frontier"
            else:
                mode = "empty"
    else:
        mode = force_mode

    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in uv.tolist():
        adj[u].append(v)
        adj[v].append(u)

    donor_atom_mask = np.zeros(n, dtype=np.bool_)
    donor_pair_state = np.zeros((n, n), dtype=np.int8)
    cur_bonds = np.zeros((n, n), dtype=np.int8)
    incompat_bonds: np.ndarray | None = None
    incompat_charges: np.ndarray | None = None

    if mode == "xform_incompat" and external_incompat is not None and 3 <= len(external_incompat[0]) <= n:
        t_ord, d_bmat, d_qvec = external_incompat
        kept = t_ord.tolist()
        kept_set = set(kept)
        bfs_d = _bfs_distances_from_set(n, adj, kept)
        rest = [i for i in range(n) if i not in kept_set]
        rest.sort(key=lambda i: (int(atom_z[i]), int(bfs_d[i]), i))
        perm = np.asarray(kept + rest, dtype=np.int64)
        m = len(kept)
        donor_atom_mask[:m] = True
        incompat_bonds = d_bmat
        incompat_charges = d_qvec
    elif mode in ("wrong_core_synth", "xform_mcs", "low_keep", "local", "ring_del", "ring_half") and n >= 4:
        kept: list[int] | None = None
        if mode == "xform_mcs" and external_core is not None and 2 <= len(external_core) < n:
            # Optionally trim oversized MCS cores (30% chance) to also train scaffold-hop extensions from real analogs!
            c_list = external_core.tolist()
            if len(c_list) > max(4, int(0.75 * n)) and rng.random() < 0.30:
                target_m = max(2, min(len(c_list) - 1, int(round(len(c_list) * float(rng.uniform(0.45, 0.80))))))
                c_set = set(c_list)
                sub_adj = [[nb for nb in adj[i] if nb in c_set] for i in range(n)]
                start_c = int(c_list[int(rng.integers(len(c_list)))])
                kept = sorted(_bfs_connected_subset(n, sub_adj, target_m, start_c, rng))
            else:
                kept = sorted(c_list)
        elif mode == "ring_del":
            kept = _delete_one_ring_core(n, adj, atom_ring, rng)
        if kept is None:
            if mode == "local":
                frac = float(rng.uniform(0.75, 0.95))
            elif mode == "wrong_core_synth":
                frac = float(rng.uniform(0.65, 1.00))
            elif mode == "low_keep":
                frac = float(rng.uniform(0.10, 0.40))
            else:
                frac = float(rng.uniform(0.30, 0.70))
            max_k = n if (mode == "wrong_core_synth" and frac >= 0.96) else (n - 1)
            target_m = max(2, min(max_k, int(round(n * frac))))
            ring_atoms = np.flatnonzero(atom_ring > 0)
            if len(ring_atoms) > 0 and rng.random() < 0.75:
                start = int(ring_atoms[int(rng.integers(len(ring_atoms)))])
            else:
                start = int(rng.integers(n))
            kept = _bfs_connected_subset(n, adj, target_m, start, rng)
            kept.sort()
        kept_set = set(kept)
        # Canonical frontier-first ordering within each residual element block
        bfs_d = _bfs_distances_from_set(n, adj, kept)
        rest = [i for i in range(n) if i not in kept_set]
        rest.sort(key=lambda i: (int(atom_z[i]), int(bfs_d[i]), i))
        perm = np.asarray(kept + rest, dtype=np.int64)
        m = len(kept)
        donor_atom_mask[:m] = True
    else:
        perm = np.argsort(atom_z.astype(np.int32) * 1024 + np.arange(n, dtype=np.int32), kind="stable")
        m = 0

    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)

    ez = atom_z[perm].astype(np.int64)
    aq_signed = atom_q[perm].astype(np.int8)
    tq = (aq_signed.astype(np.int64) + 2).clip(0, 4)
    th = atom_h[perm].astype(np.int64).clip(0, 4)
    tv = atom_v[perm].astype(np.int64).clip(0, 6)

    tb = np.zeros((n, n), dtype=np.int8)
    ta = np.zeros((n, n), dtype=np.bool_)
    if len(uv) > 0:
        pu = inv_perm[uv[:, 0]]
        pv = inv_perm[uv[:, 1]]
        tb[pu, pv] = b_order
        tb[pv, pu] = b_order
        is_ar = (b_flags & 1) != 0
        ta[pu, pv] = is_ar
        ta[pv, pu] = is_ar

    if m > 0:
        if incompat_bonds is not None:
            # Verify incompatible donor core is BOTH connected AND genuinely edited (bond or charge change)!
            has_inc_edit = (not np.array_equal(incompat_bonds, tb[:m, :m])) or (
                incompat_charges is not None and (not np.array_equal(incompat_charges, aq_signed[:m]))
            )
            if has_inc_edit and _is_connected_bmat(incompat_bonds, m):
                cur_bonds[:m, :m] = incompat_bonds
            else:
                # Reject unchanged or disconnected donor core -> synthesize a genuine connected wrong core
                incompat_bonds = None
                incompat_charges = None
                mode = "wrong_core_synth"
                cur_bonds[:m, :m] = tb[:m, :m]
        else:
            cur_bonds[:m, :m] = tb[:m, :m]
        if mode == "wrong_core_synth" and m >= 3:
            edited_b, ok_wc = apply_synthetic_wrong_core_edits(
                cur_bonds[:m, :m], tb[:m, :m], ez[:m], aq_signed[:m], rng
            )
            if ok_wc:
                cur_bonds[:m, :m] = edited_b
            else:
                # Reject unchanged/disconnected core: drop donor core cleanly to empty-start
                donor_atom_mask[:m] = False
                cur_bonds[:m, :m] = 0
                m = 0

        if m > 0:
            dp_sub = np.where(cur_bonds[:m, :m] > 0, 1, 2).astype(np.int8)
            np.fill_diagonal(dp_sub, 0)
            donor_pair_state[:m, :m] = dp_sub
        # With 30% chance (when clean/partial), also reveal a connected frontier step beyond the donor
        if m > 0 and mode not in ("xform_incompat", "wrong_core_synth") and rng.random() < 0.30 and len(uv) > 0:
            frontier_nodes = set(range(m))
            cand_edges = [(int(u), int(v)) for u, v in zip(pu.tolist(), pv.tolist(), strict=True) if u >= m or v >= m]
            if cand_edges:
                k_extra = int(rng.integers(1, max(2, int(len(cand_edges) * 0.7) + 1)))
                added_e = 0
                rng.shuffle(cand_edges)
                for _pass in range(3):
                    for u, v in cand_edges:
                        if cur_bonds[u, v] > 0:
                            continue
                        if u in frontier_nodes or v in frontier_nodes:
                            cur_bonds[u, v] = cur_bonds[v, u] = tb[u, v]
                            frontier_nodes.add(u)
                            frontier_nodes.add(v)
                            added_e += 1
                            if added_e >= k_extra:
                                break
                    if added_e >= k_extra:
                        break
    elif mode == "frontier" and len(uv) > 0:
        keep_frac = float(rng.uniform(0.10, 0.85))
        n_edges = len(uv)
        k_keep = max(1, min(n_edges - 1, int(round(n_edges * keep_frac))))
        p_adj: list[list[int]] = [[] for _ in range(n)]
        for u, v in zip(pu.tolist(), pv.tolist(), strict=True):
            p_adj[u].append(v)
            p_adj[v].append(u)
        start = int(rng.integers(n))
        vis = [start]
        seen_v = {start}
        head = 0
        revealed = 0
        while head < len(vis) and revealed < k_keep:
            u = vis[head]
            head += 1
            nbs = p_adj[u]
            if len(nbs) > 1:
                order = rng.permutation(len(nbs))
                iter_nbs = [nbs[int(oi)] for oi in order]
            else:
                iter_nbs = nbs
            for v in iter_nbs:
                if cur_bonds[u, v] == 0:
                    cur_bonds[u, v] = cur_bonds[v, u] = tb[u, v]
                    revealed += 1
                if v not in seen_v:
                    seen_v.add(v)
                    vis.append(v)
                if revealed >= k_keep:
                    break

    # Realistic imperfect-donor / imperfect-prefix perturbations!
    # In v3 `xform_mcs` (30% chance), ALSO perturb a peripheral donor-boundary bond (mismatching donor branch
    # or bond order) so the model learns to detect & repair imperfect real cross-formula donors!
    perturb_prob = 0.30 if (curriculum == "v3" and mode == "xform_mcs") else 0.15
    if allow_perturb and mode != "empty" and n >= 5 and rng.random() < perturb_prob:
        cur_deg_tmp = cur_bonds.sum(axis=1).astype(np.int16)
        active_nodes = [i for i in range(n) if cur_deg_tmp[i] > 0]
        if curriculum == "v3" and mode == "xform_mcs" and m >= 3 and rng.random() < 0.50:
            # Perturb 1 peripheral boundary bond on the donor core (spurious bond to residual atom OR bond-order tweak)
            boundary_nodes = [i for i in range(m) if any(tb[i, j] > 0 for j in range(m, n))]
            if not boundary_nodes:
                boundary_nodes = list(range(m))
            u = int(boundary_nodes[int(rng.integers(len(boundary_nodes)))])
            if m < n and rng.random() < 0.65:
                # Attach 1 wrong peripheral single bond from donor boundary atom to a random residual atom
                for _att in range(5):
                    v = int(rng.integers(m, n))
                    if cur_bonds[u, v] > 0 or tb[u, v] > 0:
                        continue
                    qu = int(aq_signed[u])
                    vu = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[u]), qu + 2])
                    vv = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[v]), 2])
                    if cur_deg_tmp[u] + 1 <= vu and cur_deg_tmp[v] + 1 <= vv:
                        cur_bonds[u, v] = cur_bonds[v, u] = 1
                        break
            else:
                # Perturb order of 1 existing bond touching boundary atom `u` (e.g. C-O vs C=O donor mismatch)
                nbs_u = [j for j in range(m) if cur_bonds[u, j] > 0]
                if nbs_u:
                    v = int(nbs_u[int(rng.integers(len(nbs_u)))])
                    if cur_bonds[u, v] >= 2:
                        cur_bonds[u, v] -= 1
                        cur_bonds[v, u] -= 1
                    else:
                        qu = int(aq_signed[u])
                        qv = int(aq_signed[v])
                        vu = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[u]), qu + 2])
                        vv = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[v]), qv + 2])
                        if cur_deg_tmp[u] + 1 <= vu and cur_deg_tmp[v] + 1 <= vv:
                            cur_bonds[u, v] += 1
                            cur_bonds[v, u] += 1
        elif len(active_nodes) >= 2:
            for _attempt in range(6):
                u = int(active_nodes[int(rng.integers(len(active_nodes)))])
                v = int(active_nodes[int(rng.integers(len(active_nodes)))])
                if u == v or cur_bonds[u, v] >= 3 or (donor_atom_mask[u] and donor_atom_mask[v]):
                    continue
                qu = int(aq_signed[u]) if donor_atom_mask[u] else 0
                qv = int(aq_signed[v]) if donor_atom_mask[v] else 0
                vu = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[u]), qu + 2])
                vv = int(ORGANIC_MAX_VALENCE_TABLE[int(ez[v]), qv + 2])
                if cur_deg_tmp[u] + 1 <= vu and cur_deg_tmp[v] + 1 <= vv:
                    cur_bonds[u, v] += 1
                    cur_bonds[v, u] += 1
                    break

    # STRICT ZERO-LEAK OBSERVED FEATURES: identical kernel used at training AND serving!
    if incompat_charges is not None:
        donor_charges_obs = np.zeros(n, dtype=np.int8)
        donor_charges_obs[:m] = incompat_charges
    else:
        donor_charges_obs = np.where(donor_atom_mask, aq_signed, 0).astype(np.int8)
    h_tot_int = int(atom_h.sum())
    obs_rem, max_rem, comp_mass, progress, obs_q_enc, _ = compute_observed_partial_features(
        ez.astype(np.int16),
        cur_bonds,
        donor_atom_mask,
        donor_charges_obs,
        h_tot_int,
        CERTIFIED_VALENCE_TABLE,
        ORGANIC_MAX_VALENCE_TABLE,
        _MASS_BY_Z,
        _H_MASS,
    )

    return {
        "elements_z": ez,
        "cur_bonds": cur_bonds.astype(np.int64),
        "cur_charges": obs_q_enc.astype(np.int64),
        "cur_rem": obs_rem.astype(np.int64),
        "cur_max_rem": max_rem.astype(np.int64),
        "donor_atom_mask": donor_atom_mask,
        "donor_pair_state": donor_pair_state.astype(np.int64),
        "comp_mass": comp_mass,
        "progress": progress,
        "target_bonds": tb.astype(np.int64),
        "target_arom": ta,
        "target_charges": tq,
        "target_h": th,
        "target_valence": tv,
    }


PREP_MOL_ORDER_FILES: tuple[str, ...] = (
    "mol_formula.npy",
    "mol_mass.npy",
    "mol_n_heavy.npy",
    "mol_source.npy",
    "mol_real_idx.npy",
    "mol_dist_idx.npy",
    "mol_atom_off.npy",
    "mol_bond_off.npy",
)

PREP_GRAPH_PAYLOAD_FILES: tuple[str, ...] = (
    "mol_atom_z.npy",
    "mol_atom_q.npy",
    "mol_atom_h.npy",
    "mol_atom_v.npy",
    "mol_atom_ring.npy",
    "mol_bond_uv.npy",
    "mol_bond_order.npy",
    "mol_bond_flags.npy",
)

PREP_KEY_FILE: str = "mol_key.npy"


def _sha256_file_hex(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def compute_prep_molecule_split_digests(prep_dir: Path) -> dict[str, str]:
    """Compute ordered molecule-table, structure-key, graph-payload, and split SHA-256 digests
    binding sidecar neighbor indices to the exact prep store payloads."""
    d = Path(prep_dir)
    mol_h = hashlib.sha256()
    for fname in PREP_MOL_ORDER_FILES:
        fp = d / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Prep store missing required molecule identity array: {fp}")
        mol_h.update(f"{fname}:{_sha256_file_hex(fp)}\n".encode())
    payload_h = hashlib.sha256()
    for fname in PREP_GRAPH_PAYLOAD_FILES:
        fp = d / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Prep store missing required graph payload array: {fp}")
        f_sha = _sha256_file_hex(fp)
        payload_h.update(f"{fname}:{f_sha}\n".encode())
        mol_h.update(f"{fname}:{f_sha}\n".encode())
    key_p = d / PREP_KEY_FILE
    if not key_p.is_file():
        raise FileNotFoundError(f"Prep store missing required ordered structure key array: {key_p}")
    keys_sha = _sha256_file_hex(key_p)
    mol_h.update(f"{PREP_KEY_FILE}:{keys_sha}\n".encode())
    split_p = d / "mol_split.npy"
    if not split_p.is_file():
        raise FileNotFoundError(f"Prep store missing required split array: {split_p}")
    return {
        "prep_mol_order_sha256": mol_h.hexdigest(),
        "prep_graph_payload_sha256": payload_h.hexdigest(),
        "prep_keys_sha256": keys_sha,
        "prep_split_sha256": _sha256_file_hex(split_p),
    }


def verify_xform_neighbor_store(
    prep_dir: Path,
    xform_nbr_dir: Path,
    split: np.ndarray,
    n_mols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and verify cross-formula training neighbor arrays against ordered molecule, structure-key,
    graph-payload, and split digests.

    Fails closed if `manifest.json`, ANY required prep digest, or EITHER sidecar hash (`idx_sha256`,
    `cnt_sha256`) is missing/mismatched, if array shapes are incompatible, if any non-train row has
    neighbors, or if ANY loaded neighbor has `split[nbr_idx] != 0`.
    """
    xd = Path(xform_nbr_dir)
    idx_p = xd / "xform_nbr_idx.npy"
    cnt_p = xd / "xform_nbr_cnt.npy"
    man_p = xd / "manifest.json"
    for req_p in (idx_p, cnt_p, man_p):
        if not req_p.is_file():
            raise FileNotFoundError(f"xform neighbor store missing required file: {req_p}")

    manifest = json.loads(man_p.read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"xform neighbor manifest is not a JSON object: {man_p}")

    expected_digests = compute_prep_molecule_split_digests(prep_dir)
    for k_dig, exp_val in expected_digests.items():
        got_val = manifest.get(k_dig)
        if not got_val:
            raise ValueError(
                f"xform neighbor manifest {man_p} missing required digest `{k_dig}`; "
                "refusing to load unbound neighbor indices"
            )
        if str(got_val) != exp_val:
            raise ValueError(
                f"xform neighbor manifest {k_dig} mismatch for {xd}: "
                f"expected {exp_val[:16]}..., got {str(got_val)[:16]}... (stale neighbor indices)"
            )

    rec_idx_sha = manifest.get("idx_sha256")
    if not rec_idx_sha or str(rec_idx_sha) != _sha256_file_hex(idx_p):
        raise ValueError(f"xform_nbr_idx.npy SHA-256 missing or mismatch against {man_p}")
    rec_cnt_sha = manifest.get("cnt_sha256")
    if not rec_cnt_sha or str(rec_cnt_sha) != _sha256_file_hex(cnt_p):
        raise ValueError(f"xform_nbr_cnt.npy SHA-256 missing or mismatch against {man_p}")

    nbr_idx = np.load(idx_p, mmap_mode="r")
    nbr_cnt = np.load(cnt_p, mmap_mode="r")
    if nbr_idx.ndim != 2 or nbr_idx.shape[0] != n_mols:
        raise ValueError(f"xform_nbr_idx shape {nbr_idx.shape} != ({n_mols}, K)")
    if nbr_cnt.ndim != 1 or nbr_cnt.shape[0] != n_mols:
        raise ValueError(f"xform_nbr_cnt shape {nbr_cnt.shape} != ({n_mols},)")

    k = int(nbr_idx.shape[1])
    cnt_arr = np.asarray(nbr_cnt, dtype=np.int64)
    idx_arr = np.asarray(nbr_idx, dtype=np.int64)
    split_arr = np.asarray(split)
    if (cnt_arr < 0).any() or (cnt_arr > k).any():
        raise ValueError(f"xform_nbr_cnt has out-of-range counts (expected in [0, {k}])")

    non_train_mask = split_arr != 0
    if bool(non_train_mask.any()) and (
        int(cnt_arr[non_train_mask].sum()) != 0 or bool((idx_arr[non_train_mask] >= 0).any())
    ):
        raise ValueError("xform neighbor store assigns neighbors to non-train (split != 0) rows")

    # Every active slot `j < cnt[m]` must be in bounds and point strictly to `split == 0`.
    active_slots = np.arange(k, dtype=np.int64)[None, :] < cnt_arr[:, None]
    if bool(active_slots.any()):
        active_nbrs = idx_arr[active_slots]
        if bool(((active_nbrs < 0) | (active_nbrs >= n_mols)).any()):
            raise ValueError("xform_nbr_idx contains negative or out-of-bounds active neighbor indices")
        bad_split = int((split_arr[active_nbrs] != 0).sum())
        if bad_split > 0:
            raise ValueError(f"xform_nbr_idx leaks {bad_split} non-train (split != 0) active neighbors")

    # Also check ALL non-negative entries anywhere in `nbr_idx` (even beyond `cnt`).
    nonneg_mask = idx_arr >= 0
    if bool(nonneg_mask.any()):
        all_nbrs = idx_arr[nonneg_mask]
        if bool((all_nbrs >= n_mols).any()):
            raise ValueError("xform_nbr_idx contains out-of-bounds neighbor indices")
        bad_all = int((split_arr[all_nbrs] != 0).sum())
        if bad_all > 0:
            raise ValueError(f"xform_nbr_idx leaks {bad_all} non-train (split != 0) neighbors")

    return nbr_idx, nbr_cnt


def verify_same_form_neighbor_store(
    prep_dir: Path,
    same_form_nbr_dir: Path,
    split: np.ndarray,
    n_mols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and verify same-formula regioisomer training neighbor arrays (fail-closed on digests & split==0)."""
    sd = Path(same_form_nbr_dir)
    idx_p = sd / "same_form_nbr_idx.npy"
    cnt_p = sd / "same_form_nbr_cnt.npy"
    man_p = sd / "manifest.json"
    for req_p in (idx_p, cnt_p, man_p):
        if not req_p.is_file():
            raise FileNotFoundError(f"same-form neighbor store missing required file: {req_p}")

    manifest = json.loads(man_p.read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"same-form neighbor manifest is not a JSON object: {man_p}")

    expected_digests = compute_prep_molecule_split_digests(prep_dir)
    for k_dig, exp_val in expected_digests.items():
        got_val = manifest.get(k_dig)
        if not got_val:
            raise ValueError(f"same-form neighbor manifest {man_p} missing required digest `{k_dig}`")
        if str(got_val) != exp_val:
            raise ValueError(
                f"same-form neighbor manifest {k_dig} mismatch for {sd}: "
                f"expected {exp_val[:16]}..., got {str(got_val)[:16]}..."
            )

    rec_idx_sha = manifest.get("idx_sha256")
    if not rec_idx_sha or str(rec_idx_sha) != _sha256_file_hex(idx_p):
        raise ValueError(f"same_form_nbr_idx.npy SHA-256 missing or mismatch against {man_p}")
    rec_cnt_sha = manifest.get("cnt_sha256")
    if not rec_cnt_sha or str(rec_cnt_sha) != _sha256_file_hex(cnt_p):
        raise ValueError(f"same_form_nbr_cnt.npy SHA-256 missing or mismatch against {man_p}")

    nbr_idx = np.load(idx_p, mmap_mode="r")
    nbr_cnt = np.load(cnt_p, mmap_mode="r")
    if nbr_idx.ndim != 2 or nbr_idx.shape[0] != n_mols:
        raise ValueError(f"same_form_nbr_idx shape {nbr_idx.shape} != ({n_mols}, K)")
    if nbr_cnt.ndim != 1 or nbr_cnt.shape[0] != n_mols:
        raise ValueError(f"same_form_nbr_cnt shape {nbr_cnt.shape} != ({n_mols},)")

    k = int(nbr_idx.shape[1])
    cnt_arr = np.asarray(nbr_cnt, dtype=np.int64)
    idx_arr = np.asarray(nbr_idx, dtype=np.int64)
    split_arr = np.asarray(split)
    if (cnt_arr < 0).any() or (cnt_arr > k).any():
        raise ValueError(f"same_form_nbr_cnt has out-of-range counts (expected in [0, {k}])")

    non_train_mask = split_arr != 0
    if bool(non_train_mask.any()) and (
        int(cnt_arr[non_train_mask].sum()) != 0 or bool((idx_arr[non_train_mask] >= 0).any())
    ):
        raise ValueError("same-form neighbor store assigns neighbors to non-train (split != 0) rows")

    nonneg_mask = idx_arr >= 0
    if bool(nonneg_mask.any()):
        all_nbrs = idx_arr[nonneg_mask]
        if bool((all_nbrs >= n_mols).any()):
            raise ValueError("same_form_nbr_idx contains out-of-bounds neighbor indices")
        bad_all = int((split_arr[all_nbrs] != 0).sum())
        if bad_all > 0:
            raise ValueError(f"same_form_nbr_idx leaks {bad_all} non-train (split != 0) neighbors")

    return nbr_idx, nbr_cnt


@dataclass
class PreparedGraphStore:
    """Memory-mapped reader for `prep_graph_completion_data.py` output + spectra & Morgan2 stores."""

    prep_dir: Path
    lib_spectra_dir: Path
    distill_dir: Path | None = None
    fp_path: Path | None = None
    xform_nbr_dir: Path | None = None
    same_form_nbr_dir: Path | None = None

    def __post_init__(self) -> None:
        d = Path(self.prep_dir)
        self.atom_off = np.load(d / "mol_atom_off.npy", mmap_mode="r")
        self.atom_z = np.load(d / "mol_atom_z.npy", mmap_mode="r")
        self.atom_q = np.load(d / "mol_atom_q.npy", mmap_mode="r")
        self.atom_h = np.load(d / "mol_atom_h.npy", mmap_mode="r")
        self.atom_v = np.load(d / "mol_atom_v.npy", mmap_mode="r")
        self.atom_ring = np.load(d / "mol_atom_ring.npy", mmap_mode="r")
        self.bond_off = np.load(d / "mol_bond_off.npy", mmap_mode="r")
        self.bond_uv = np.load(d / "mol_bond_uv.npy", mmap_mode="r")
        self.bond_order = np.load(d / "mol_bond_order.npy", mmap_mode="r")
        self.bond_flags = np.load(d / "mol_bond_flags.npy", mmap_mode="r")
        self.formula = np.load(d / "mol_formula.npy", mmap_mode="r")
        self.mass = np.load(d / "mol_mass.npy", mmap_mode="r")
        self.n_heavy = np.load(d / "mol_n_heavy.npy", mmap_mode="r")
        self.source = np.load(d / "mol_source.npy", mmap_mode="r")
        self.is_np = np.load(d / "mol_is_np.npy", mmap_mode="r")
        self.split = np.load(d / "mol_split.npy", mmap_mode="r")
        self.real_idx = np.load(d / "mol_real_idx.npy", mmap_mode="r")
        self.dist_idx = np.load(d / "mol_dist_idx.npy", mmap_mode="r")
        self.real_scan_off = np.load(d / "real_scan_off.npy", mmap_mode="r")
        self.real_scan_lib_row = np.load(d / "real_scan_lib_row.npy", mmap_mode="r")
        self.morgan_fp = (
            np.load(self.fp_path, mmap_mode="r")
            if (self.fp_path is not None and Path(self.fp_path).is_file())
            else None
        )
        if self.morgan_fp is not None and len(self.morgan_fp) != len(self.n_heavy):
            raise ValueError(
                f"Morgan2 sidecar rows ({len(self.morgan_fp)}) != prep molecules ({len(self.n_heavy)})"
            )
        self.xform_nbr_idx = None
        self.xform_nbr_cnt = None
        if self.xform_nbr_dir is not None:
            self.xform_nbr_idx, self.xform_nbr_cnt = verify_xform_neighbor_store(
                d,
                Path(self.xform_nbr_dir),
                self.split,
                len(self.n_heavy),
            )
        self.same_form_nbr_idx = None
        self.same_form_nbr_cnt = None
        if self.same_form_nbr_dir is not None:
            self.same_form_nbr_idx, self.same_form_nbr_cnt = verify_same_form_neighbor_store(
                d,
                Path(self.same_form_nbr_dir),
                self.split,
                len(self.n_heavy),
            )

        self.sp_store = SpectrumStore(self.lib_spectra_dir)
        self.adduct_lut = _build_store_adduct_lut(self.sp_store)
        self.pol_lut = _build_store_pol_lut(self.sp_store)
        self.distill = DistillStore(self.distill_dir, load_meta=False) if self.distill_dir is not None else None

    def sample_spectrum_for_mol(
        self,
        mol_idx: int,
        rng: np.random.Generator,
        *,
        max_peaks: int = 128,
        deterministic: bool = False,
    ) -> dict[str, np.ndarray]:
        src = int(self.source[mol_idx])
        scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
        if src == 0:
            ridx = int(self.real_idx[mol_idx])
            s0, s1 = int(self.real_scan_off[ridx]), int(self.real_scan_off[ridx + 1])
            avail = np.asarray(self.real_scan_lib_row[s0:s1], dtype=np.int64)
            if len(avail) > 0:
                if deterministic:
                    picked = avail[: min(3, len(avail))]
                else:
                    k = int(rng.integers(1, min(4, len(avail) + 1)))
                    picked = rng.choice(avail, size=k, replace=False) if len(avail) > k else avail
                for lr in picked.tolist():
                    mz, inten = self.sp_store.peaks(lr)
                    pmz = float(self.sp_store.precursor_mz[lr])
                    aid_raw = int(self.sp_store.adduct_id[lr])
                    aid = int(self.adduct_lut[aid_raw]) if 0 <= aid_raw < len(self.adduct_lut) else 10
                    pol = int(self.pol_lut[aid_raw]) if 0 <= aid_raw < len(self.pol_lut) else 1
                    ce_row = self.sp_store.ce[lr]
                    ce_pos = ce_row[np.isfinite(ce_row) & (ce_row > 0)]
                    if len(ce_pos) > 0 and (deterministic or rng.random() > 0.15):
                        ce_n = float(np.mean(ce_pos)) / 100.0
                        hce = 1.0
                    else:
                        ce_n = 0.0
                        hce = 0.0
                    scans.append((mz, inten, pmz, aid, ce_n, hce, pol))
        elif self.distill is not None:
            didx = int(self.dist_idx[mol_idx])
            mass = float(self.mass[mol_idx])
            # Pick 1..3 channels (matching multi-CE timsTOF query bags!)
            if deterministic:
                chs = [0, 1, 2]
            else:
                mode_p = float(rng.random())
                if mode_p < 0.55:
                    # Positive-only 1..3 CEs
                    k = int(rng.integers(1, 4))
                    chs = rng.choice([0, 1, 2], size=k, replace=False).tolist()
                elif mode_p < 0.80:
                    # Dual polarity
                    chs = [int(rng.integers(0, 3)), int(rng.integers(3, 6))]
                    if rng.random() < 0.5:
                        chs.append(int(rng.integers(0, 3)))
                else:
                    # Negative-only 1..2 CEs
                    k = int(rng.integers(1, 3))
                    chs = rng.choice([3, 4, 5], size=k, replace=False).tolist()
            for ch in chs:
                mz, pr = self.distill.spectrum(didx, ch)
                if len(mz) == 0:
                    continue
                if not deterministic:
                    # Realistic timsTOF mass jitter (+-2 mDa) & intensity jitter (+-15%)
                    mz = mz + rng.normal(0.0, 0.002, size=len(mz)).astype(np.float32)
                    pr = pr * np.exp(rng.normal(0.0, 0.15, size=len(pr))).astype(np.float32)
                adduct = CHANNEL_ADDUCT[ch]
                pol = 1 if adduct == "[M+H]+" else 2
                pmz = mass + (PROTON_MASS if pol == 1 else -PROTON_MASS)
                aid = 0 if pol == 1 else 1
                if deterministic or rng.random() > 0.20:
                    ce_n = float(CHANNEL_CE[ch]) / 100.0
                    hce = 1.0
                else:
                    ce_n = 0.0
                    hce = 0.0
                scans.append((mz, pr, pmz, aid, ce_n, hce, pol))
        return pack_scans_for_completion(scans, max_peaks=max_peaks)

    def _sample_xform_mcs_core(self, m: int, rng: np.random.Generator) -> np.ndarray | None:
        if self.xform_nbr_idx is None or self.xform_nbr_cnt is None:
            return None
        if int(self.split[m]) != 0:
            raise ValueError(f"Refusing to sample xform training neighbor for non-train row m={m} (split={int(self.split[m])})")
        cnt = int(self.xform_nbr_cnt[m])
        if cnt <= 0:
            return None
        d_idx = int(self.xform_nbr_idx[m, int(rng.integers(cnt))])
        if d_idx < 0 or d_idx >= len(self.split):
            return None
        if int(self.split[d_idx]) != 0:
            raise ValueError(
                f"Loaded xform neighbor d_idx={d_idx} for row m={m} is not in train split (split={int(self.split[d_idx])})"
            )
        ta0, ta1 = int(self.atom_off[m]), int(self.atom_off[m + 1])
        tb0, tb1 = int(self.bond_off[m]), int(self.bond_off[m + 1])
        da0, da1 = int(self.atom_off[d_idx]), int(self.atom_off[d_idx + 1])
        db0, db1 = int(self.bond_off[d_idx]), int(self.bond_off[d_idx + 1])
        core = extract_wl2_mcs_core(
            np.asarray(self.atom_z[ta0:ta1]),
            np.asarray(self.atom_q[ta0:ta1]),
            np.asarray(self.atom_ring[ta0:ta1]),
            np.asarray(self.bond_uv[tb0:tb1]),
            np.asarray(self.bond_order[tb0:tb1]),
            np.asarray(self.atom_z[da0:da1]),
            np.asarray(self.atom_q[da0:da1]),
            np.asarray(self.atom_ring[da0:da1]),
            np.asarray(self.bond_uv[db0:db1]),
            np.asarray(self.bond_order[db0:db1]),
        )
        return core if len(core) >= 2 else None

    def _sample_xform_incompat_core(
        self,
        m: int,
        rng: np.random.Generator,
        *,
        keep_lo: float = 0.68,
        keep_hi: float = 0.96,
        allow_full_prob: float = 0.20,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.xform_nbr_idx is None or self.xform_nbr_cnt is None:
            return None
        if int(self.split[m]) != 0:
            raise ValueError(f"Refusing to sample xform training neighbor for non-train row m={m} (split={int(self.split[m])})")
        cnt = int(self.xform_nbr_cnt[m])
        if cnt <= 0:
            return None
        d_idx = int(self.xform_nbr_idx[m, int(rng.integers(cnt))])
        if d_idx < 0 or d_idx >= len(self.split):
            return None
        if int(self.split[d_idx]) != 0:
            raise ValueError(
                f"Loaded xform neighbor d_idx={d_idx} for row m={m} is not in train split (split={int(self.split[d_idx])})"
            )
        return self.align_donor_pair(
            m,
            d_idx,
            keep_frac=float(rng.uniform(keep_lo, keep_hi)),
            allow_full=bool(rng.random() < allow_full_prob),
        )

    def _sample_same_form_regio_core(
        self, m: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.same_form_nbr_idx is None or self.same_form_nbr_cnt is None:
            return None
        if int(self.split[m]) != 0:
            raise ValueError(f"Refusing to sample same-form training neighbor for non-train row m={m} (split={int(self.split[m])})")
        cnt = int(self.same_form_nbr_cnt[m])
        if cnt <= 0:
            return None
        d_idx = int(self.same_form_nbr_idx[m, int(rng.integers(cnt))])
        if d_idx < 0 or d_idx >= len(self.split):
            return None
        if int(self.split[d_idx]) != 0:
            raise ValueError(
                f"Loaded same-form neighbor d_idx={d_idx} for row m={m} is not in train split (split={int(self.split[d_idx])})"
            )
        allow_full = bool(rng.random() < 0.70)
        keep_frac = 1.0 if allow_full else float(rng.uniform(0.70, 0.96))
        return self.align_donor_pair(m, d_idx, keep_frac=keep_frac, allow_full=allow_full)

    def align_donor_pair(
        self,
        target_m: int,
        donor_m: int,
        *,
        keep_frac: float = 1.0,
        allow_full: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Align real donor molecule `donor_m` to target molecule `target_m` via WL-2 incompatible core."""
        ta0, ta1 = int(self.atom_off[target_m]), int(self.atom_off[target_m + 1])
        tb0, tb1 = int(self.bond_off[target_m]), int(self.bond_off[target_m + 1])
        da0, da1 = int(self.atom_off[donor_m]), int(self.atom_off[donor_m + 1])
        db0, db1 = int(self.bond_off[donor_m]), int(self.bond_off[donor_m + 1])
        t_ord, d_bm, d_qv = align_incompatible_donor_core(
            np.asarray(self.atom_z[ta0:ta1]),
            np.asarray(self.atom_q[ta0:ta1]),
            np.asarray(self.atom_ring[ta0:ta1]),
            np.asarray(self.bond_uv[tb0:tb1]),
            np.asarray(self.bond_order[tb0:tb1]),
            np.asarray(self.atom_z[da0:da1]),
            np.asarray(self.atom_q[da0:da1]),
            np.asarray(self.atom_ring[da0:da1]),
            np.asarray(self.bond_uv[db0:db1]),
            np.asarray(self.bond_order[db0:db1]),
            float(keep_frac),
            bool(allow_full),
        )
        return (t_ord, d_bm, d_qv) if (len(t_ord) >= 3 and _is_connected_bmat(d_bm, len(t_ord))) else None

    def build_bucket_batch(
        self,
        mol_indices: np.ndarray,
        pad_n: int,
        rng: np.random.Generator,
        *,
        max_peaks: int = 128,
        deterministic: bool = False,
        force_mode: str | None = None,
        curriculum: str = "v2",
        spec_drop_prob: float = 0.0,
        pin_memory: bool = False,
        explicit_donor_map: dict[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Materialize one static-shape `(B, pad_n, max_peaks)` batch dict (zero RDKit!)."""
        b = len(mol_indices)
        el = np.zeros((b, pad_n), dtype=np.int64)
        cb = np.zeros((b, pad_n, pad_n), dtype=np.int64)
        cq = np.full((b, pad_n), MASK_CHARGE, dtype=np.int64)
        cr = np.full((b, pad_n), 7, dtype=np.int64)
        cmr = np.full((b, pad_n), 7, dtype=np.int64)
        dm = np.zeros((b, pad_n), dtype=np.bool_)
        dp = np.zeros((b, pad_n, pad_n), dtype=np.int64)
        cm = np.zeros((b, pad_n), dtype=np.float32)
        prog = np.zeros((b, 4), dtype=np.float32)

        tb = np.zeros((b, pad_n, pad_n), dtype=np.int64)
        ta = np.zeros((b, pad_n, pad_n), dtype=np.bool_)
        tq = np.full((b, pad_n), 2, dtype=np.int64)
        th = np.zeros((b, pad_n), dtype=np.int64)
        tv = np.zeros((b, pad_n), dtype=np.int64)

        pmz = np.zeros((b, max_peaks), dtype=np.float32)
        pnl = np.zeros((b, max_peaks), dtype=np.float32)
        pint = np.zeros((b, max_peaks), dtype=np.float32)
        padd = np.zeros((b, max_peaks), dtype=np.int64)
        pce = np.zeros((b, max_peaks), dtype=np.float32)
        phce = np.zeros((b, max_peaks), dtype=np.float32)
        ppol = np.zeros((b, max_peaks), dtype=np.int64)
        pmask = np.zeros((b, max_peaks), dtype=np.bool_)
        pmass = np.zeros((b,), dtype=np.float32)
        fvec = np.zeros((b, len(ELEMENTS)), dtype=np.float32)

        use_xform_mcs = (curriculum in ("v3", "v4", "v6", "v6b")) and (not deterministic) and (force_mode is None or force_mode in ("xform_mcs", "xform_incompat", "same_form_regio"))
        for i, m in enumerate(mol_indices.tolist()):
            a0, a1 = int(self.atom_off[m]), int(self.atom_off[m + 1])
            b0, b1 = int(self.bond_off[m]), int(self.bond_off[m + 1])
            na = a1 - a0
            # Only run WL-2 alignment when this sample draws from `xform_mcs` / `xform_incompat` / `same_form_regio`!
            ext_core: np.ndarray | None = None
            ext_incompat: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
            fm_i = force_mode
            if use_xform_mcs and force_mode is None:
                u_m = float(rng.random())
                if curriculum == "v6b":
                    if u_m < 0.25:
                        ext_incompat = self._sample_xform_incompat_core(
                            m, rng, keep_lo=0.45, keep_hi=0.96, allow_full_prob=0.25
                        )
                        fm_i = "xform_incompat" if ext_incompat is not None else "wrong_core_synth"
                    elif u_m < 0.40:
                        ext_incompat = self._sample_same_form_regio_core(m, rng)
                        if ext_incompat is None:
                            ext_incompat = self._sample_xform_incompat_core(
                                m, rng, keep_lo=0.55, keep_hi=0.96, allow_full_prob=0.25
                            )
                        fm_i = "xform_incompat" if ext_incompat is not None else "wrong_core_synth"
                    elif u_m < 0.55:
                        fm_i = "ring_del"
                    elif u_m < 0.70:
                        fm_i = "low_keep"
                    elif u_m < 0.80:
                        ext_core = self._sample_xform_mcs_core(m, rng)
                        fm_i = "xform_mcs" if ext_core is not None else "low_keep"
                    elif u_m < 0.90:
                        fm_i = "wrong_core_synth"
                    else:
                        fm_i = "empty"
                elif curriculum == "v6":
                    if u_m < 0.35:
                        ext_incompat = self._sample_xform_incompat_core(
                            m, rng, keep_lo=0.45, keep_hi=0.96, allow_full_prob=0.25
                        )
                        fm_i = "xform_incompat" if ext_incompat is not None else "wrong_core_synth"
                    elif u_m < 0.55:
                        ext_incompat = self._sample_same_form_regio_core(m, rng)
                        if ext_incompat is None:
                            ext_incompat = self._sample_xform_incompat_core(
                                m, rng, keep_lo=0.55, keep_hi=0.96, allow_full_prob=0.25
                            )
                        fm_i = "xform_incompat" if ext_incompat is not None else "wrong_core_synth"
                    elif u_m < 0.70:
                        ext_core = self._sample_xform_mcs_core(m, rng)
                        fm_i = "xform_mcs" if ext_core is not None else "low_keep"
                    elif u_m < 0.80:
                        fm_i = "low_keep"
                    elif u_m < 0.90:
                        fm_i = "wrong_core_synth"
                    else:
                        fm_i = "empty"
                elif curriculum == "v4":
                    if u_m < 0.25:
                        ext_incompat = self._sample_xform_incompat_core(m, rng)
                        fm_i = "xform_incompat" if ext_incompat is not None else "wrong_core_synth"
                    elif u_m < 0.40:
                        fm_i = "wrong_core_synth"
                    elif u_m < 0.55:
                        ext_core = self._sample_xform_mcs_core(m, rng)
                        fm_i = "xform_mcs" if ext_core is not None else "low_keep"
                    elif u_m < 0.70:
                        fm_i = "low_keep"
                    elif u_m < 0.80:
                        fm_i = "ring_del"
                    elif u_m < 0.90:
                        fm_i = "frontier"
                    else:
                        fm_i = "empty"
                else:
                    if u_m < 0.25:
                        ext_core = self._sample_xform_mcs_core(m, rng)
                        fm_i = "xform_mcs" if ext_core is not None else "low_keep"
                    elif u_m < 0.45:
                        fm_i = "low_keep"
                    elif u_m < 0.60:
                        fm_i = "ring_del"
                    elif u_m < 0.70:
                        fm_i = "local"
                    elif u_m < 0.85:
                        fm_i = "frontier"
                    else:
                        fm_i = "empty"
            elif use_xform_mcs and force_mode == "xform_mcs":
                ext_core = self._sample_xform_mcs_core(m, rng)
                if ext_core is None:
                    fm_i = "low_keep"
            elif use_xform_mcs and force_mode == "xform_incompat":
                ext_incompat = self._sample_xform_incompat_core(m, rng)
                if ext_incompat is None:
                    fm_i = "wrong_core_synth"
            elif force_mode == "real_regio" and explicit_donor_map is not None:
                d_idx = explicit_donor_map.get(int(m), -1)
                if d_idx >= 0 and int(self.split[d_idx]) == 0:
                    ext_incompat = self.align_donor_pair(m, d_idx, keep_frac=1.0, allow_full=True)
                fm_i = "xform_incompat" if ext_incompat is not None else "wrong_core_synth"

            g = corrupt_and_align_graph(
                np.asarray(self.atom_z[a0:a1]),
                np.asarray(self.atom_q[a0:a1]),
                np.asarray(self.atom_h[a0:a1]),
                np.asarray(self.atom_v[a0:a1]),
                np.asarray(self.atom_ring[a0:a1]),
                np.asarray(self.bond_uv[b0:b1]),
                np.asarray(self.bond_order[b0:b1]),
                np.asarray(self.bond_flags[b0:b1]),
                rng,
                force_mode=fm_i,
                allow_perturb=not deterministic,
                external_core=ext_core,
                external_incompat=ext_incompat,
                curriculum=curriculum,
            )
            el[i, :na] = g["elements_z"]
            cb[i, :na, :na] = g["cur_bonds"]
            cq[i, :na] = g["cur_charges"]
            cr[i, :na] = g["cur_rem"]
            cmr[i, :na] = g["cur_max_rem"]
            dm[i, :na] = g["donor_atom_mask"]
            dp[i, :na, :na] = g["donor_pair_state"]
            cm[i, :na] = g["comp_mass"]
            prog[i] = g["progress"]
            tb[i, :na, :na] = g["target_bonds"]
            ta[i, :na, :na] = g["target_arom"]
            tq[i, :na] = g["target_charges"]
            th[i, :na] = g["target_h"]
            tv[i, :na] = g["target_valence"]

            sp = self.sample_spectrum_for_mol(m, rng, max_peaks=max_peaks, deterministic=deterministic)
            if (not deterministic) and spec_drop_prob > 0.0 and rng.random() < spec_drop_prob:
                # Calibrated null-spectrum dropout for exact Bayesian Spectrum CFG at inference!
                pmask[i, :] = False
            else:
                pmz[i] = sp["peak_mz"]
                pnl[i] = sp["peak_nl"]
                pint[i] = sp["peak_int"]
                padd[i] = sp["peak_adduct"]
                pce[i] = sp["peak_ce"]
                phce[i] = sp["peak_has_ce"]
                ppol[i] = sp["peak_pol"]
                pmask[i] = sp["peak_mask"]
            pmass[i] = float(self.mass[m])
            fvec[i] = np.asarray(self.formula[m], dtype=np.float32)

        if self.morgan_fp is not None:
            packed = np.asarray(self.morgan_fp[mol_indices], dtype=np.uint8)
            tfp = np.unpackbits(packed, axis=-1).astype(np.float32)
            has_fp = np.ones((b,), dtype=np.bool_)
        else:
            tfp = np.zeros((b, 2048), dtype=np.float32)
            has_fp = np.zeros((b,), dtype=np.bool_)

        out = {
            "elements_z": torch.from_numpy(el),
            "cur_bonds": torch.from_numpy(cb),
            "cur_charges": torch.from_numpy(cq),
            "cur_rem": torch.from_numpy(cr),
            "cur_max_rem": torch.from_numpy(cmr),
            "donor_atom_mask": torch.from_numpy(dm),
            "donor_pair_state": torch.from_numpy(dp),
            "comp_mass": torch.from_numpy(cm),
            "progress": torch.from_numpy(prog),
            "peak_mz": torch.from_numpy(pmz),
            "peak_nl": torch.from_numpy(pnl),
            "peak_int": torch.from_numpy(pint),
            "peak_adduct": torch.from_numpy(padd),
            "peak_ce": torch.from_numpy(pce),
            "peak_has_ce": torch.from_numpy(phce),
            "peak_pol": torch.from_numpy(ppol),
            "peak_mask": torch.from_numpy(pmask),
            "precursor_mass": torch.from_numpy(pmass),
            "formula_vec": torch.from_numpy(fvec),
            "target_bonds": torch.from_numpy(tb),
            "target_arom": torch.from_numpy(ta),
            "target_charges": torch.from_numpy(tq),
            "target_h": torch.from_numpy(th),
            "target_valence": torch.from_numpy(tv),
            "target_fp": torch.from_numpy(tfp),
            "has_fp": torch.from_numpy(has_fp),
        }
        if pin_memory and torch.cuda.is_available():
            out = {k: v.pin_memory() for k, v in out.items()}
        return out


class BucketedCompletionStream:
    """Weighted heavy-atom-bucketed batch sampler (supports `real_only` and `real_distill` arms,
    v2 and v3 donor-conditioned scaffold-hop curricula, and `>= 500 Da` heavy-NP upweighting).
    """

    def __init__(
        self,
        store: PreparedGraphStore,
        *,
        include_distill: bool = False,
        real_np_boost: float = 4.0,
        heavy_500_boost: float = 1.0,
        distill_share: float = 0.55,
        batch_sizes: tuple[int, ...] | None = None,
        bucket_probs: tuple[float, ...] | None = None,
        curriculum: str = "v2",
        spec_drop_prob: float = 0.0,
        pin_memory: bool = False,
        seed: int = 20261204,
    ) -> None:
        self.store = store
        self.include_distill = include_distill
        self.real_np_boost = float(real_np_boost)
        self.heavy_500_boost = float(heavy_500_boost)
        self.distill_share = float(distill_share)
        self.batch_sizes = batch_sizes
        self.curriculum = curriculum
        self.spec_drop_prob = float(spec_drop_prob)
        self.pin_memory = pin_memory
        self.rng = np.random.default_rng(seed)

        sp = np.asarray(store.split)
        src = np.asarray(store.source)
        nh = np.asarray(store.n_heavy)
        is_np = np.asarray(store.is_np)
        mass = np.asarray(store.mass)

        self.buckets: list[dict[str, Any]] = []
        bucket_weights: list[float] = []
        target_b_probs = (
            bucket_probs
            if bucket_probs is not None
            else (
                (0.12, 0.28, 0.30, 0.22, 0.08)
                if curriculum in ("v6", "v6b")
                else ((0.14, 0.30, 0.30, 0.20, 0.06) if curriculum in ("v3", "v4") else (0.18, 0.34, 0.28, 0.16, 0.04))
            )
        )
        self._target_b_probs = target_b_probs
        if batch_sizes is None:
            if curriculum in ("v6", "v6b"):
                base_buckets = ATOM_BUCKETS_V6
            elif curriculum in ("v3", "v4"):
                base_buckets = ATOM_BUCKETS_V3
            else:
                base_buckets = ATOM_BUCKETS
        else:
            base_buckets = ATOM_BUCKETS

        for bi, (lo, hi, pad_n, def_bs) in enumerate(base_buckets):
            bs = batch_sizes[bi] if batch_sizes is not None else def_bs
            mask_real = (sp == 0) & (src == 0) & (nh >= lo) & (nh <= hi)
            idx_real = np.flatnonzero(mask_real)
            w_real = np.where(is_np[idx_real], real_np_boost, 1.0).astype(np.float64)
            if heavy_500_boost != 1.0 and len(idx_real) > 0:
                w_real *= np.where(mass[idx_real] >= 500.0, heavy_500_boost, 1.0)
            if w_real.sum() > 0:
                w_real /= w_real.sum()

            idx_dist = np.empty(0, dtype=np.int64)
            p_dist: np.ndarray | None = None
            if include_distill and store.distill is not None:
                mask_dist = (sp == 0) & (src == 1) & (nh >= lo) & (nh <= hi)
                idx_dist = np.flatnonzero(mask_dist)
                if heavy_500_boost != 1.0 and len(idx_dist) > 0:
                    w_d = np.where(mass[idx_dist] >= 500.0, heavy_500_boost, 1.0).astype(np.float64)
                    w_d /= w_d.sum()
                    p_dist = w_d

            if len(idx_real) == 0 and len(idx_dist) == 0:
                continue
            self.buckets.append(
                {
                    "id": bi,
                    "pad_n": pad_n,
                    "batch_size": bs,
                    "idx_real": idx_real,
                    "p_real": w_real,
                    "idx_dist": idx_dist,
                    "p_dist": p_dist,
                    "dist_share": distill_share if len(idx_dist) > 0 and len(idx_real) > 0 else (1.0 if len(idx_real) == 0 else 0.0),
                }
            )
            bucket_weights.append(target_b_probs[bi])

        bw = np.asarray(bucket_weights, dtype=np.float64)
        self.bucket_probs = bw / bw.sum()

    def sample_batch(self, bucket_idx: int | None = None, *, max_peaks: int = 128) -> tuple[int, dict[str, torch.Tensor]]:
        bi = int(self.rng.choice(len(self.buckets), p=self.bucket_probs)) if bucket_idx is None else bucket_idx
        binfo = self.buckets[bi]
        bs = int(binfo["batch_size"])
        n_dist = int(round(bs * float(binfo["dist_share"])))
        n_real = bs - n_dist

        picks: list[np.ndarray] = []
        if n_real > 0 and len(binfo["idx_real"]) > 0:
            picks.append(self.rng.choice(binfo["idx_real"], size=n_real, replace=True, p=binfo["p_real"]))
        if n_dist > 0 and len(binfo["idx_dist"]) > 0:
            picks.append(self.rng.choice(binfo["idx_dist"], size=n_dist, replace=True, p=binfo["p_dist"]))
        mols = np.concatenate(picks) if len(picks) > 1 else picks[0]
        if len(mols) < bs:
            extra = self.rng.choice(mols, size=bs - len(mols), replace=True)
            mols = np.concatenate((mols, extra))
        self.rng.shuffle(mols)
        return binfo["id"], self.store.build_bucket_batch(
            mols,
            binfo["pad_n"],
            self.rng,
            max_peaks=max_peaks,
            curriculum=self.curriculum,
            spec_drop_prob=self.spec_drop_prob,
            pin_memory=self.pin_memory,
        )
