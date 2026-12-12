"""Shared Forward-v10/v8 GPU single-pass scoring, basis-invariant sketches, OOF routing, and compact `.npz` pack I/O.

Designed for zero-stall GPU throughput and bounded host RSS:
  - Reuses ``casmi.forward.serve_scorer`` (``load_native_forward_v5``, ``_ServeTrunkMod``,
    ``_ServeEnergyMod``, ``compute_peak_posterior_attribution``, ``infer_query_shared_em``).
  - Extracts in ONE GPU forward pass per unique molecule / scan:
      1. Bag-joint ``ll_fwd`` + separate absence scalars (``ll_obs, unmatched_mass, smooth_log_m``).
      2. Per-observed-peak ``peak_ll, peak_explained, peak_llr, peak_matched, obs_p_pred``,
         exact 6-ch ``obs_attrib``, and basis-invariant 32-dim posterior-weighted
         ``(obs_frag_sketch_32, obs_comp_sketch_32)``.
      3. Sparse predicted-fragment pool (``p_pred >= min_p_pred``, top-K per ``(cand, scan)``)
         with exact FP64 ion m/z matching ``item_table_v10``, 6-ch predicted attribution,
         and 32-dim ``(frag_sketch_32, comp_sketch_32)`` for disagreement-ranked ``P_pred_absent``.
  - Provides mmap-backed ``ReflibV10SketchStore`` for O(1) template sketch lookup.
  - Provides sparse-indexed lossless ``.npz`` v33 pack serialization (~10x smaller than dense
    ``(C, P, 32)`` on disk) directly consumable by ``scripts/v33/train_e_v33.py``.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from casmi.chem import ELECTRON
from casmi.e2s.gpumatch import match as cpu_match
from casmi.e2s.kpack import SIZE_BITS, RaggedShape, size_class
from casmi.forward.data import (
    ITEMS_V8,
    ITEMS_V10,
    LANE64_NL_MASS_DELTA,
    M_H,
    M_H2O,
    N_CARRIER,
    N_LOSS,
)
from casmi.forward.likelihood import measurement_log_density, mixture_likelihood, scatter_lse
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    apply_count_noise_weights,
    detect_count_spectra,
    grass_safe_weights,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
    spec_denoise_keep_mask,
)
from casmi.forward.serve_scorer import (
    N_POST_ATTR,
    ServeScanRecord,
    _default_amp_dtype,
    _expand_with_peak_features,
    _fill_ragged_batch_into,
    _pack_scan_records,
    _plan_ragged_chunk,
    _PlannedChunk,
    _sanitize_bpi,
    _ServeEnergyMod,
    _ServeTrunkMod,
    _static_shape_for_plans,
    compute_peak_posterior_attribution,
    normalize_adduct_alias,
    try_normalize_adduct_alias,
)
from casmi.forward.tta import TTA_DOMAIN_IDS, infer_query_shared_em
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.molstore import MolStore
from casmi.v33.bilateral_packer import (
    ATTRIB_DIM,
    DEFAULT_SKETCH_DIM,
    PEAK_STATIC_DIM,
    TMPL_PEAK_FEAT_DIM,
    TemplateSpectrum,
)

SKETCH_FULL_DIM: int = 32
_COUNT_SKETCH_DIM: int = 16
_MASK34 = (1 << 34) - 1
_MASK33 = (1 << 33) - 1
_K_MUL1 = 0x2545F4914F6CDD1D  # odd 64-bit multiplier (fits signed int64 via two's complement)
_K_MUL2 = 0x369DEA0F31A53F85
_K_BOND = 0x1B873593E1B24A37
_K_R1 = 0x517CC1B727220A95
_K_R2 = 0x4CF5AD432745937F


# ---------------------------------------------------------------------------
# 1. Basis-Invariant 32-dim Fragment & Complement Atom-Env + Provenance Sketch
# ---------------------------------------------------------------------------


def _mix64_torch(x: torch.Tensor) -> torch.Tensor:
    """Deterministic unsigned-equivalent 64-bit integer mixer in PyTorch (CPU & CUDA identical)."""
    # Keep shifts unsigned-equivalent by masking off sign-extended top bits.
    z = x ^ ((x >> 30) & _MASK34)
    z = z * _K_MUL1
    z = z ^ ((z >> 31) & _MASK33)
    z = z * _K_MUL2
    z = z ^ ((z >> 30) & _MASK34)
    return z


@torch.no_grad()
def compute_token_sketch_basis_torch(
    tok_feat: torch.Tensor,   # (T, 9) int/long
    bond_tok: torch.Tensor,   # (B, 2) int/long
    bond_feat: torch.Tensor,  # (B, 3) int/long
) -> torch.Tensor:
    """Compute strictly basis-invariant, permutation-invariant per-token 32-dim sketch basis `(T, 32)` fp32.

    Layout of the 32 channels (identical across molecules, checkpoints, folds, CPU & GPU):
      - ``[0..15]`` (16 dims): Signed CountSketch of permutation-invariant WL/Morgan radius-0,1,2
        atom-environment hashes (weights 0.5, 1.0, 1.0).
      - ``[16..23]`` (8 dims): Chemical substructure provenance indicators:
        ``[is_arom, is_ring, is_hetero, is_sp2, is_sp3, is_fused_ring, degree/4, atom_count_one]``.
      - ``[24..31]`` (8 dims): Scale-free elemental composition indicators:
        ``[is_C, is_N, is_O, is_S, is_P, is_Halogen, total_H/4, other_or_charged]``.
    """
    dev = tok_feat.device
    T = int(tok_feat.shape[0])
    basis = torch.zeros((T, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
    if T == 0:
        return basis

    tf = tok_feat.to(dtype=torch.int64)
    # Radius-0 hash over the 9 integer atom features.
    h0 = torch.full((T,), 0x243F6A8885A308D, device=dev, dtype=torch.int64)
    for col in range(min(9, int(tf.shape[1]))):
        v = (tf[:, col] + 16) + (col + 1) * 0x1000001B3
        h0 = _mix64_torch(h0 ^ v)

    # Commutative (neighbor-order invariant) message-passing WL hashes at radii 1 and 2.
    B_bonds = int(bond_tok.shape[0]) if bond_tok.ndim == 2 else 0
    if B_bonds > 0:
        bt = bond_tok.to(dtype=torch.int64)
        u = bt[:, 0]
        v = bt[:, 1]
        valid_e = (u >= 0) & (v >= 0) & (u < T) & (v < T) & (u != v)
        if bool(valid_e.any()):
            u = u[valid_e]
            v = v[valid_e]
            bf = bond_feat[valid_e].to(dtype=torch.int64)
            bcode = (bf[:, 0] & 7) | ((bf[:, 1] & 3) << 3) | ((bf[:, 2] & 3) << 5)
            bmix = bcode * _K_BOND

            agg1 = torch.zeros(T, device=dev, dtype=torch.int64)
            agg1.index_add_(0, u, _mix64_torch(h0[v] ^ bmix))
            agg1.index_add_(0, v, _mix64_torch(h0[u] ^ bmix))
            h1 = _mix64_torch(h0 ^ (agg1 * _K_R1))

            agg2 = torch.zeros(T, device=dev, dtype=torch.int64)
            agg2.index_add_(0, u, _mix64_torch(h1[v] ^ bmix))
            agg2.index_add_(0, v, _mix64_torch(h1[u] ^ bmix))
            h2 = _mix64_torch(h1 ^ (agg2 * _K_R2))
        else:
            h1 = _mix64_torch(h0 ^ _K_R1)
            h2 = _mix64_torch(h1 ^ _K_R2)
    else:
        h1 = _mix64_torch(h0 ^ _K_R1)
        h2 = _mix64_torch(h1 ^ _K_R2)

    # Fold r1+r2 WL hashes (Track 245 optimal basis; r0 elemental/atom info lives in dims 16..31) into 16-dim signed CountSketch.
    for hr in (h1, h2):
        b_idx = (hr & 15).long().unsqueeze(-1)
        sgn = torch.where(((hr >> 4) & 1) == 0, 1.0, -1.0).to(dtype=torch.float32).unsqueeze(-1)
        basis.scatter_add_(1, b_idx, sgn)

    # Substructure provenance [16..23]
    el = tf[:, 0]
    basis[:, 16] = (tf[:, 4] > 0).float()                           # aromatic
    basis[:, 17] = (tf[:, 5] > 0).float()                           # in-ring
    basis[:, 18] = (el != 0).float()                                # heteroatom (non-C)
    basis[:, 19] = (tf[:, 7] == 2).float()                          # sp2
    basis[:, 20] = (tf[:, 7] == 3).float()                          # sp3
    basis[:, 21] = (tf[:, 5] >= 2).float()                          # fused/junction ring
    basis[:, 22] = (tf[:, 1].float() / 4.0).clamp(0.0, 1.5)         # degree / 4
    basis[:, 23] = 1.0                                              # atom counter

    # Elemental composition [24..31] (ELEMENTS: 0=C, 1=H, 2=N, 3=O, 4=P, 5=S, 6..9=F/Cl/Br/I)
    basis[:, 24] = (el == 0).float()                                # C
    basis[:, 25] = (el == 2).float()                                # N
    basis[:, 26] = (el == 3).float()                                # O
    basis[:, 27] = (el == 5).float()                                # S
    basis[:, 28] = (el == 4).float()                                # P
    basis[:, 29] = ((el >= 6) & (el <= 9)).float()                  # Halogens
    basis[:, 30] = (tf[:, 2].float() / 4.0).clamp(0.0, 1.0)         # attached H / 4
    basis[:, 31] = ((el >= 10) | (tf[:, 3] != 2)).float()           # other heavy or formal charge != 0
    return basis


@njit(cache=False, nogil=True)
def _mix64_i64(x: np.int64) -> np.int64:
    """Bit-for-bit identical 64-bit integer mixer to ``_mix64_torch`` in Numba (signed int64 wrap)."""
    m34 = np.int64((1 << 34) - 1)
    m33 = np.int64((1 << 33) - 1)
    k1 = np.int64(0x2545F4914F6CDD1D)
    k2 = np.int64(0x369DEA0F31A53F85)
    z = x ^ ((x >> np.int64(30)) & m34)
    z = np.int64(z * k1)
    z = z ^ ((z >> np.int64(31)) & m33)
    z = np.int64(z * k2)
    z = z ^ ((z >> np.int64(30)) & m34)
    return z


@njit(cache=False, nogil=True)
def compute_mol_atom_sketch_basis_numba(
    atom_feat: np.ndarray,  # (N, 9) int8
    bonds: np.ndarray,      # (B, 2) int16
    bond_feat: np.ndarray,  # (B, 3) int8
) -> np.ndarray:
    """Numba CPU implementation bit-for-bit matching ``compute_token_sketch_basis_torch`` (r1+r2 WL + prov + elem)."""
    n = atom_feat.shape[0]
    basis = np.zeros((n, SKETCH_FULL_DIM), dtype=np.float32)
    if n == 0:
        return basis

    h0 = np.empty(n, dtype=np.int64)
    ncol = min(9, atom_feat.shape[1])
    for i in range(n):
        h = np.int64(0x243F6A8885A308D)
        for col in range(ncol):
            v = np.int64(int(atom_feat[i, col]) + 16) + np.int64(col + 1) * np.int64(0x1000001B3)
            h = _mix64_i64(h ^ v)
        h0[i] = h

    b_cnt = bonds.shape[0]
    has_valid = False
    for e in range(b_cnt):
        u = int(bonds[e, 0])
        v = int(bonds[e, 1])
        if 0 <= u < n and 0 <= v < n and u != v:
            has_valid = True
            break

    k_bond = np.int64(0x1B873593E1B24A37)
    k_r1 = np.int64(0x517CC1B727220A95)
    k_r2 = np.int64(0x4CF5AD432745937F)

    h1 = np.empty(n, dtype=np.int64)
    h2 = np.empty(n, dtype=np.int64)
    if has_valid:
        agg1 = np.zeros(n, dtype=np.int64)
        for e in range(b_cnt):
            u = int(bonds[e, 0])
            v = int(bonds[e, 1])
            if 0 <= u < n and 0 <= v < n and u != v:
                bc = np.int64(
                    (int(bond_feat[e, 0]) & 7)
                    | ((int(bond_feat[e, 1]) & 3) << 3)
                    | ((int(bond_feat[e, 2]) & 3) << 5)
                )
                bmix = np.int64(bc * k_bond)
                agg1[u] = np.int64(agg1[u] + _mix64_i64(h0[v] ^ bmix))
                agg1[v] = np.int64(agg1[v] + _mix64_i64(h0[u] ^ bmix))
        for i in range(n):
            h1[i] = _mix64_i64(h0[i] ^ np.int64(agg1[i] * k_r1))

        agg2 = np.zeros(n, dtype=np.int64)
        for e in range(b_cnt):
            u = int(bonds[e, 0])
            v = int(bonds[e, 1])
            if 0 <= u < n and 0 <= v < n and u != v:
                bc = np.int64(
                    (int(bond_feat[e, 0]) & 7)
                    | ((int(bond_feat[e, 1]) & 3) << 3)
                    | ((int(bond_feat[e, 2]) & 3) << 5)
                )
                bmix = np.int64(bc * k_bond)
                agg2[u] = np.int64(agg2[u] + _mix64_i64(h1[v] ^ bmix))
                agg2[v] = np.int64(agg2[v] + _mix64_i64(h1[u] ^ bmix))
        for i in range(n):
            h2[i] = _mix64_i64(h1[i] ^ np.int64(agg2[i] * k_r2))
    else:
        for i in range(n):
            h1[i] = _mix64_i64(h0[i] ^ k_r1)
            h2[i] = _mix64_i64(h1[i] ^ k_r2)

    for i in range(n):
        for hr in (h1[i], h2[i]):
            b_idx = int(hr & np.int64(15))
            sgn = np.float32(1.0) if ((hr >> np.int64(4)) & np.int64(1)) == 0 else np.float32(-1.0)
            basis[i, b_idx] += sgn

        el = int(atom_feat[i, 0])
        deg = float(atom_feat[i, 1]) * 0.25
        if deg < 0.0:
            deg = 0.0
        elif deg > 1.5:
            deg = 1.5
        hs = float(atom_feat[i, 2]) * 0.25
        if hs < 0.0:
            hs = 0.0
        elif hs > 1.0:
            hs = 1.0

        basis[i, 16] = 1.0 if atom_feat[i, 4] > 0 else 0.0
        basis[i, 17] = 1.0 if atom_feat[i, 5] > 0 else 0.0
        basis[i, 18] = 1.0 if el != 0 else 0.0
        basis[i, 19] = 1.0 if atom_feat[i, 7] == 2 else 0.0
        basis[i, 20] = 1.0 if atom_feat[i, 7] == 3 else 0.0
        basis[i, 21] = 1.0 if atom_feat[i, 5] >= 2 else 0.0
        basis[i, 22] = np.float32(deg)
        basis[i, 23] = 1.0

        basis[i, 24] = 1.0 if el == 0 else 0.0
        basis[i, 25] = 1.0 if el == 2 else 0.0
        basis[i, 26] = 1.0 if el == 3 else 0.0
        basis[i, 27] = 1.0 if el == 5 else 0.0
        basis[i, 28] = 1.0 if el == 4 else 0.0
        basis[i, 29] = 1.0 if (6 <= el <= 9) else 0.0
        basis[i, 30] = np.float32(hs)
        basis[i, 31] = 1.0 if (el >= 10 or atom_feat[i, 3] != 2) else 0.0

    return basis


@njit(cache=False, nogil=True)
def _popcnt64_u64(x: np.uint64) -> int:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=False, nogil=True)
def compute_peak_q_unif_sketches_numba(
    peak_mz: np.ndarray,        # (P,) float64
    atom_basis: np.ndarray,     # (N_atoms, 32) float32
    frag_lo: np.ndarray,        # (Nf,) uint64
    frag_hi: np.ndarray,        # (Nf,) uint64
    frag_cuts: np.ndarray,      # (Nf,) int8
    u_frag_off: np.ndarray,     # (U+1,) int32
    u_frag_idx: np.ndarray,     # (Nf,) int32
    formula_mass: np.ndarray,   # (U,) float64
    formula_order: np.ndarray,  # (U,) int64
    item_mz: np.ndarray,        # (U, n_items) float64
    item_valid: np.ndarray,     # (U, n_items) bool
    ppm: float = 15.0,
    abs_tol: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track 245 winning ``q_unif`` min-cut uniform per-peak 32-dim ``(frag_sketch_32, comp_sketch_32)`` kernel.

    Zero GPU required, 100% fold-invariant, exact basis alignment with ``compute_token_sketch_basis_torch``.
    Returns ``(frag_sk (P, 32) f16, comp_sk (P, 32) f16, matched (P,) u8, entropy (P,) f16)``.
    """
    n_p = peak_mz.shape[0]
    n_atoms = atom_basis.shape[0]
    n_u = formula_mass.shape[0]
    n_j = item_mz.shape[1]

    frag_out = np.zeros((n_p, SKETCH_FULL_DIM), dtype=np.float32)
    comp_out = np.zeros((n_p, SKETCH_FULL_DIM), dtype=np.float32)
    matched = np.zeros(n_p, dtype=np.uint8)
    ent_out = np.zeros(n_p, dtype=np.float32)
    if n_p == 0 or n_u == 0 or n_atoms == 0:
        return frag_out, comp_out, matched, ent_out

    mol_sum = np.zeros(SKETCH_FULL_DIM, dtype=np.float64)
    for a in range(n_atoms):
        for d in range(SKETCH_FULL_DIM):
            mol_sum[d] += float(atom_basis[a, d])

    sb = formula_mass[formula_order]
    col_off = np.full(n_j, np.nan, dtype=np.float64)
    for j in range(n_j):
        for u in range(n_u):
            if item_valid[u, j]:
                col_off[j] = item_mz[u, j] - formula_mass[u]
                break

    cap = 128
    cand_f = np.empty(cap, dtype=np.int32)
    cand_cut = np.empty(cap, dtype=np.int8)
    raw_f = np.empty(SKETCH_FULL_DIM, dtype=np.float64)
    raw_c = np.empty(SKETCH_FULL_DIM, dtype=np.float64)
    inv_na = 1.0 / float(max(n_atoms, 1))

    for p in range(n_p):
        m = float(peak_mz[p])
        if m <= 1.0:
            continue
        tol = abs_tol
        pt = m * ppm * 1e-6
        if pt > tol:
            tol = pt

        n_hit = 0
        min_cut = 127
        for j in range(n_j):
            off_j = col_off[j]
            if np.isnan(off_j):
                continue
            target_lo = m - tol - off_j - 1e-6
            target_hi = m + tol - off_j + 1e-6
            lo = 0
            hi = n_u
            while lo < hi:
                mid = (lo + hi) >> 1
                if sb[mid] < target_lo:
                    lo = mid + 1
                else:
                    hi = mid
            r = lo
            while r < n_u and sb[r] <= target_hi:
                u = int(formula_order[r])
                r += 1
                if not item_valid[u, j]:
                    continue
                diff = m - item_mz[u, j]
                if diff < -tol or diff > tol:
                    continue
                f_start = u_frag_off[u]
                f_end = u_frag_off[u + 1]
                for fi_pos in range(f_start, f_end):
                    f = int(u_frag_idx[fi_pos])
                    c_f = int(frag_cuts[f])
                    if c_f > min_cut:
                        continue
                    if c_f < min_cut:
                        min_cut = c_f
                    # Deduplicate f
                    dup = False
                    for k in range(n_hit):
                        if cand_f[k] == f:
                            dup = True
                            break
                    if not dup:
                        if n_hit == cap:
                            new_cap = cap * 2
                            nf_a = np.empty(new_cap, dtype=np.int32)
                            nc_a = np.empty(new_cap, dtype=np.int8)
                            for k in range(cap):
                                nf_a[k] = cand_f[k]
                                nc_a[k] = cand_cut[k]
                            cand_f = nf_a
                            cand_cut = nc_a
                            cap = new_cap
                        cand_f[n_hit] = f
                        cand_cut[n_hit] = np.int8(c_f)
                        n_hit += 1

        if n_hit == 0:
            continue

        matched[p] = 1
        for d in range(SKETCH_FULL_DIM):
            raw_f[d] = 0.0
        n_mc = 0
        for k in range(n_hit):
            if int(cand_cut[k]) != min_cut:
                continue
            n_mc += 1
            f = int(cand_f[k])
            mm = frag_lo[f]
            while mm != np.uint64(0):
                lsb = mm & (~mm + np.uint64(1))
                ai = _popcnt64_u64(lsb - np.uint64(1))
                if ai < n_atoms:
                    for d in range(SKETCH_FULL_DIM):
                        raw_f[d] += float(atom_basis[ai, d])
                mm ^= lsb
            mm = frag_hi[f]
            while mm != np.uint64(0):
                lsb = mm & (~mm + np.uint64(1))
                ai = 64 + _popcnt64_u64(lsb - np.uint64(1))
                if ai < n_atoms:
                    for d in range(SKETCH_FULL_DIM):
                        raw_f[d] += float(atom_basis[ai, d])
                mm ^= lsb

        if n_mc == 0:
            continue
        ent_out[p] = np.float32(math.log(float(n_mc)))
        inv_mc = 1.0 / float(n_mc)
        for d in range(SKETCH_FULL_DIM):
            rf = raw_f[d] * inv_mc
            raw_f[d] = rf
            raw_c[d] = mol_sum[d] - rf

        # Normalize fragment and complement sketches identically to normalize_subset_sketch_torch!
        for is_comp in range(2):
            src = raw_c if is_comp == 1 else raw_f
            dst = comp_out if is_comp == 1 else frag_out
            n_sub = src[23]
            if n_sub <= 1e-4:
                continue
            cs_sq = 0.0
            for d in range(16):
                cs_sq += src[d] * src[d]
            cs_n = math.sqrt(cs_sq)
            if cs_n > 1e-6:
                inv_cs = 1.0 / cs_n
                for d in range(16):
                    dst[p, d] = np.float32(src[d] * inv_cs)
            inv_sub = 1.0 / max(n_sub, 1.0)
            for d in range(16, 23):
                v = src[d] * inv_sub
                if v < 0.0:
                    v = 0.0
                elif v > 1.5:
                    v = 1.5
                dst[p, d] = np.float32(v)
            af = n_sub * inv_na
            if af < 0.0:
                af = 0.0
            elif af > 1.0:
                af = 1.0
            dst[p, 23] = np.float32(af)
            for d in range(24, 32):
                v = src[d] * inv_sub
                if v < 0.0:
                    v = 0.0
                elif v > 1.5:
                    v = 1.5
                dst[p, d] = np.float32(v)

    return frag_out, comp_out, matched, ent_out


def retrieve_top_templates_pure_sim(
    reflib: Any,
    scans: Sequence[Any],
    *,
    max_templates: int = 8,
    n_prefilter: int = 256,
    exclude: np.ndarray | None = None,
    n_index: int = 16,
    min_abs_dm: float = 0.0,
    filter_query_copies: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve top-M templates by PURE spectral similarity across ALL non-excluded ``reflib_v2`` spectra.

    - Zero hardcoded ``c1_share=0.5`` quota and zero hardcoded ``|dM| >= 0.05`` cutoff (default
      ``min_abs_dm=0.0``; set ``> 0.0`` only for ablation).
    - Pools BOTH precursor-matched same-formula isomers (``dM ≈ 0``) AND fragment/neutral-loss
      inverted-index shifted analogs (``|dM| > 0``), deduplicates by ``spec_id``, and takes the
      top-``max_templates`` strictly by descending spectral similarity!
    """
    from casmi.retrieval.reflib_v2 import (
        BIN,
        FRAG_MARGIN,
        _clean,
        _index_scores,
        _loss_sims,
        _prep,
        is_query_copy_mask,
        prepare,
    )

    if not scans or max_templates <= 0:
        return []
    q = prepare(list(scans))
    excl_arr = np.asarray(exclude, dtype=np.int64) if (exclude is not None and len(exclude) > 0) else None
    excl_set = set(excl_arr.tolist()) if excl_arr is not None else None
    best_sim: dict[int, float] = {}
    best_route: dict[int, str] = {}

    # 1. Precursor-window candidates (same-formula isomers / dM ~ 0)
    pq_l: list[np.ndarray] = []
    pr_l: list[np.ndarray] = []
    for s in range(len(q.pmz)):
        w = reflib.precursor_window(float(q.pmz[s]), bool(q.neg[s]))
        if excl_set is not None and len(w):
            w = w[np.fromiter((int(x) not in excl_set for x in w.tolist()), dtype=np.bool_, count=len(w))]
        if len(w):
            pq_l.append(np.full(len(w), s, dtype=np.int64))
            pr_l.append(w)
    if pr_l:
        pq = np.concatenate(pq_l)
        pr = np.concatenate(pr_l)
        full, frag, _ = reflib._sims(q, pq, pr, frag=True)
        sc_win = np.maximum(full, frag)
        for r, v in zip(pr.tolist(), sc_win.tolist(), strict=True):
            if v > best_sim.get(r, -1.0):
                best_sim[r] = float(v)
                best_route[r] = "c1_isomer"

    # 2. Inverted-index fragment + neutral-loss analog candidates (all masses!)
    for s, scan in enumerate(scans):
        mz, y = _clean(scan)
        fr = mz < scan.precursor_mz - FRAG_MARGIN
        gm, gy = mz[fr], y[fr]
        if len(gm) == 0:
            continue
        top = np.argsort(-gy)[:n_index]
        w = np.sqrt(gy[top])
        w = (w / max(float(np.linalg.norm(w)), 1e-12)).astype(np.float32)
        fb = np.rint(gm[top] * BIN).astype(np.int32)
        lb = np.rint((q.pmz[s] - gm[top]) * BIN).astype(np.int32)
        acc = _index_scores(fb, w, reflib.frag_bins, reflib.frag_off, reflib.frag_spec, reflib.frag_w, reflib.n_spec)
        acc += _index_scores(lb, w, reflib.loss_bins, reflib.loss_off, reflib.loss_spec, reflib.loss_w, reflib.n_spec)
        if excl_arr is not None:
            acc[excl_arr] = 0.0
        lo, hi = (int(reflib.pos_end), reflib.n_spec) if q.neg[s] else (0, int(reflib.pos_end))
        acc_pol = acc[lo:hi]
        pos_nz = np.flatnonzero(acc_pol > 0)
        if pos_nz.size == 0:
            continue
        k = min(int(n_prefilter), int(pos_nz.size))
        if pos_nz.size > k:
            vals_nz = acc_pol[pos_nz]
            top_sub = np.argpartition(-vals_nz, k - 1)[:k]
            pre = (pos_nz[top_sub] + lo).astype(np.int64)
        else:
            pre = (pos_nz + lo).astype(np.int64)
        _, frag_a, _ = reflib._sims(q, np.full(k, s, dtype=np.int64), pre, frag=True)
        lmp, lpp = _prep((q.pmz[s] - gm)[::-1], gy[::-1], np.inf)
        loss_a = _loss_sims(lmp, lpp, pre, reflib.peak_off, reflib.peak_mz, reflib.peak_in, reflib.precursor_mz)
        sc_an = np.maximum(frag_a, loss_a)
        for r, v in zip(pre.tolist(), sc_an.tolist(), strict=True):
            if v > best_sim.get(r, -1.0):
                best_sim[r] = float(v)
                best_route[r] = "analog"

    q_pmz_ref = float(q.pmz[0])
    ranked = sorted(best_sim.items(), key=lambda t: (-t[1], t[0]))

    def _is_query_copy(spec_ids: list[int]) -> set[int]:
        """Unified ``reflib_v2.is_query_copy_mask`` (same-precursor + canonical adduct-shift copy check)."""
        if not spec_ids:
            return set()
        r_arr = np.asarray(spec_ids, dtype=np.int64)
        bad = is_query_copy_mask(reflib, q, r_arr)
        return {int(rid) for rid in r_arr[bad].tolist()}

    out: list[dict[str, Any]] = []
    pos = 0
    n_ranked = len(ranked)
    while pos < n_ranked and len(out) < int(max_templates):
        chunk_end = min(n_ranked, pos + max(int(max_templates) * 4, 32)) if filter_query_copies else n_ranked
        chunk = ranked[pos:chunk_end]
        pos = chunk_end
        copy_bad = _is_query_copy([r for r, v in chunk if v > 0.0]) if filter_query_copies else set()
        for r, v in chunk:
            if v <= 0.0 or int(r) in copy_bad:
                continue
            r_pmz = float(reflib.precursor_mz[r])
            if min_abs_dm > 0.0 and abs(q_pmz_ref - r_pmz) < float(min_abs_dm):
                continue
            out.append(
                {
                    "spec": int(r),
                    "sim": float(v),
                    "route": best_route.get(r, "analog"),
                    "precursor_mz": r_pmz,
                    "neutral_mass": float(reflib.spec_neutral_mass[r]),
                    "adduct": str(reflib.adduct_names[reflib.spec_adduct[r]]),
                    "mol": int(reflib.spec_mol[r]),
                }
            )
            if len(out) >= int(max_templates):
                break
    return out


@torch.no_grad()
def normalize_subset_sketch_torch(
    raw_sum: torch.Tensor,      # (..., 32) float32
    n_mol_atoms: torch.Tensor,  # (...) float32
) -> torch.Tensor:
    """Convert raw summed atom-basis vector into bounded scale-free 32-dim sketch in `[-1, 1]`."""
    out = torch.zeros_like(raw_sum, dtype=torch.float32)
    cs = raw_sum[..., :_COUNT_SKETCH_DIM]
    cs_norm = torch.linalg.vector_norm(cs, dim=-1, keepdim=True).clamp(min=1e-6)
    has_atoms = raw_sum[..., 23:24] > 1e-4
    out[..., :_COUNT_SKETCH_DIM] = torch.where(has_atoms, cs / cs_norm, torch.zeros_like(cs))

    n_sub = raw_sum[..., 23:24].clamp(min=1.0)
    out[..., 16:23] = torch.where(has_atoms, (raw_sum[..., 16:23] / n_sub).clamp(0.0, 1.5), 0.0)
    out[..., 23:24] = torch.where(
        has_atoms,
        (raw_sum[..., 23:24] / n_mol_atoms.unsqueeze(-1).clamp(min=1.0)).clamp(0.0, 1.0),
        0.0,
    )
    out[..., 24:32] = torch.where(has_atoms, (raw_sum[..., 24:32] / n_sub).clamp(0.0, 1.5), 0.0)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def normalize_subset_sketch_np(sketch_32: np.ndarray) -> np.ndarray:
    """Re-normalize the 16-dim CountSketch block of an averaged 32-dim sketch (e.g. after 2-fold mean)."""
    arr = np.nan_to_num(np.asarray(sketch_32, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if arr.size == 0:
        return arr
    cs = arr[..., :_COUNT_SKETCH_DIM]
    nrm = np.linalg.norm(cs, axis=-1, keepdims=True)
    nz = nrm > 1e-6
    arr[..., :_COUNT_SKETCH_DIM] = np.where(nz, cs / np.maximum(nrm, 1e-6), 0.0)
    return arr


def _fold_32_to_16_np(sk32: np.ndarray) -> np.ndarray:
    """Deterministic basis-invariant compression from 32-dim sketch -> 16-dim half-sketch."""
    s = np.nan_to_num(np.asarray(sk32, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros(s.shape[:-1] + (16,), dtype=np.float32)
    if s.size == 0:
        return out
    cs8 = (s[..., 0:8] + s[..., 8:16]) * (1.0 / math.sqrt(2.0))
    nrm = np.linalg.norm(cs8, axis=-1, keepdims=True)
    out[..., 0:8] = np.where(nrm > 1e-6, cs8 / np.maximum(nrm, 1e-6), 0.0)
    # 4 key substructure channels: arom, ring, hetero, atom_frac
    out[..., 8] = s[..., 16]
    out[..., 9] = s[..., 17]
    out[..., 10] = s[..., 18]
    out[..., 11] = s[..., 23]
    # 4 key elemental channels: C, N, O, S+P+Hal
    out[..., 12] = s[..., 24]
    out[..., 13] = s[..., 25]
    out[..., 14] = s[..., 26]
    out[..., 15] = np.clip(s[..., 27] + s[..., 28] + s[..., 29], 0.0, 1.5)
    return out


def pack_frag_comp_sketch(
    frag_32: np.ndarray,
    comp_32: np.ndarray,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
) -> np.ndarray:
    """Pack `(frag_sketch_32, comp_sketch_32)` into unified `sketch_dim` tensor in the exact shared basis.

    - ``sketch_dim == 64``: exact concatenation ``[frag_32, comp_32]``.
    - ``sketch_dim == 32`` (default): exact basis-invariant ``[fold16(frag_32), fold16(comp_32)]``
      so unshifted peaks align via the first 16 dims and ``+ΔM`` shifted peaks via the last 16 dims!
    """
    d = int(sketch_dim)
    f = np.nan_to_num(np.asarray(frag_32, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c = np.nan_to_num(np.asarray(comp_32, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if d == 64:
        return np.concatenate((f, c), axis=-1).astype(np.float32, copy=False)
    if d == 32:
        return np.concatenate((_fold_32_to_16_np(f), _fold_32_to_16_np(c)), axis=-1).astype(np.float32, copy=False)
    full64 = np.concatenate((f, c), axis=-1)
    if d < 64:
        half = d // 2
        f16 = _fold_32_to_16_np(f)
        c16 = _fold_32_to_16_np(c)
        if half <= 16:
            cat = np.concatenate((f16[..., :half], c16[..., : d - half]), axis=-1)
            return cat.astype(np.float32, copy=False)
        return full64[..., :d].astype(np.float32, copy=False)
    out = np.zeros(f.shape[:-1] + (d,), dtype=np.float32)
    out[..., :64] = full64
    return out


@torch.no_grad()
def _compute_slot_frag_comp_sketches(
    indexed: Mapping[str, torch.Tensor],
    chunk_slots: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-fragment-slot `(SL, 32)` normalized `(frag_sketch_32, comp_sketch_32)` on GPU."""
    tok_feat = indexed["tok_feat"]
    bond_tok = indexed["bond_tok"]
    bond_feat = indexed["bond_feat"]
    dev = tok_feat.device
    SL = int(indexed["frag_lo"].shape[0])
    M_mols = int(indexed["mol_atoms"].shape[0])
    T = int(tok_feat.shape[0])
    if SL == 0 or M_mols == 0 or T == 0:
        z = torch.zeros((SL, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
        return z, z.clone()

    tok_basis = compute_token_sketch_basis_torch(tok_feat, bond_tok, bond_feat)  # (T, 32)
    j128 = torch.arange(128, device=dev, dtype=torch.int64)
    mol_na = indexed["mol_atoms"].long()
    atom_in_mol = j128[None, :] < mol_na[:, None]  # (M_mols, 128)
    atom_tok_idx = (indexed["mol_tok"].long()[:, None] + 1 + j128[None, :]).clamp(0, T - 1)
    mol_atom_basis = torch.where(
        atom_in_mol.unsqueeze(-1),
        tok_basis[atom_tok_idx],
        torch.zeros((1, 1, SKETCH_FULL_DIM), device=dev, dtype=torch.float32),
    )  # (M_mols, 128, 32)
    mol_sum_basis = mol_atom_basis.sum(dim=1)  # (M_mols, 32)

    frag_lo = indexed["frag_lo"]
    frag_hi = indexed["frag_hi"]
    frag_mol = indexed["frag_mol"].long().clamp(0, M_mols - 1)
    is_real = (frag_lo != 0) | (frag_hi != 0)

    frag_sk = torch.zeros((SL, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
    comp_sk = torch.zeros((SL, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
    shift = j128 & 63
    is_lo = j128 < 64

    for c0 in range(0, SL, chunk_slots):
        c1 = min(SL, c0 + chunk_slots)
        fm = frag_mol[c0:c1]
        flo = frag_lo[c0:c1]
        fhi = frag_hi[c0:c1]
        word = torch.where(is_lo[None, :], flo[:, None], fhi[:, None])
        in_f = ((((word >> shift[None, :]) & 1) == 1) & atom_in_mol[fm]).float()  # (nc, 128)
        raw_f = torch.einsum("na,nad->nd", in_f, mol_atom_basis[fm])
        raw_c = mol_sum_basis[fm] - raw_f
        na_f = mol_na[fm].float()
        f_norm = normalize_subset_sketch_torch(raw_f, na_f)
        c_norm = normalize_subset_sketch_torch(raw_c, na_f)
        rm = is_real[c0:c1].unsqueeze(-1)
        frag_sk[c0:c1] = torch.where(rm, f_norm, torch.zeros_like(f_norm))
        comp_sk[c0:c1] = torch.where(rm, c_norm, torch.zeros_like(c_norm))

    return frag_sk, comp_sk


# ---------------------------------------------------------------------------
# 2. Exact GPU Ion m/z + Per-Peak Posterior Sketches + Sparse Predicted Peaks
# ---------------------------------------------------------------------------


def _lane_mz_tables(n_items: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute lane mass offsets & carrier/dehydration/NL64 flags matching ``item_table_v10`` bit-for-bit."""
    base_delta = np.zeros(n_items, dtype=np.float64)
    is_c1 = np.zeros(n_items, dtype=np.bool_)
    is_h2o = np.zeros(n_items, dtype=np.float32)
    is_nl64 = np.zeros(n_items, dtype=np.float32)
    for j in range(min(n_items, ITEMS_V8)):
        hi = j // (N_LOSS * N_CARRIER)
        h = hi - 3
        loss = (j // N_CARRIER) % N_LOSS
        k = j % N_CARRIER
        base_delta[j] = h * M_H - loss * M_H2O
        is_c1[j] = k == 1
        if loss > 0:
            is_h2o[j] = 1.0
    for j in range(ITEMS_V8, min(n_items, ITEMS_V10)):
        base_delta[j] = float(LANE64_NL_MASS_DELTA[j])
        is_c1[j] = False
        is_nl64[j] = 1.0
        if j == 60:  # -3H2O lane
            is_h2o[j] = 1.0
    return (
        torch.as_tensor(base_delta, device=device, dtype=torch.float64),
        torch.as_tensor(is_c1, device=device, dtype=torch.bool),
        torch.as_tensor(is_h2o, device=device, dtype=torch.float32),
        torch.as_tensor(is_nl64, device=device, dtype=torch.float32),
    )


@torch.no_grad()
def _compute_row_sketches_and_cuts(
    pair_salience: torch.Tensor,  # (P_pairs,) float32
    pair_row: torch.Tensor,       # (P_pairs,) long
    pair_frag: torch.Tensor,      # (P_pairs,) long
    frag_cuts: torch.Tensor,      # (SL,) int/long
    slot_frag_sk: torch.Tensor | None,  # (SL, 32) float32 or None
    slot_comp_sk: torch.Tensor | None,  # (SL, 32) float32 or None
    n_rows: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Aggregate fragment-level sketches (salience-softmax within each formula row) and min-cuts `(R,)`."""
    dev = pair_row.device
    pr = pair_row.long().clamp(0, max(n_rows - 1, 0))
    pf = pair_frag.long()

    fc = (frag_cuts[pf].float() / 3.0).clamp(0.0, 1.0)
    row_cuts = torch.full((n_rows,), float("inf"), device=dev, dtype=torch.float32)
    if pr.numel() > 0 and n_rows > 0:
        row_cuts.scatter_reduce_(0, pr, fc, reduce="amin", include_self=True)
    row_cuts = torch.where(torch.isfinite(row_cuts), row_cuts, torch.zeros_like(row_cuts)).clamp(0.0, 1.0)

    if slot_frag_sk is None or slot_comp_sk is None or n_rows == 0 or pr.numel() == 0:
        z = (
            torch.zeros((n_rows, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
            if slot_frag_sk is not None
            else None
        )
        return row_cuts, z, (z.clone() if z is not None else None)

    ps = torch.nan_to_num(pair_salience.float(), nan=-30.0, posinf=30.0, neginf=-30.0)
    row_max = torch.full((n_rows,), -1e9, device=dev, dtype=torch.float32)
    row_max.scatter_reduce_(0, pr, ps, reduce="amax", include_self=True)
    w_exp = torch.exp((ps - row_max[pr]).clamp(-30.0, 0.0))
    w_sum = torch.zeros(n_rows, device=dev, dtype=torch.float32).index_add_(0, pr, w_exp)
    w = w_exp / w_sum[pr].clamp(min=1e-12)

    row_frag = torch.zeros((n_rows, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
    row_comp = torch.zeros((n_rows, SKETCH_FULL_DIM), device=dev, dtype=torch.float32)
    row_frag.index_add_(0, pr, w[:, None] * slot_frag_sk[pf])
    row_comp.index_add_(0, pr, w[:, None] * slot_comp_sk[pf])
    return row_cuts, row_frag, row_comp


@torch.no_grad()
def _compute_obs_p_pred_and_sketches(
    log_p_det: torch.Tensor,
    iv: torch.Tensor,
    ep: torch.Tensor,
    ei: torch.Tensor,
    dm: torch.Tensor,
    emz: torch.Tensor,
    n_edges: torch.Tensor | int,
    row_spec: torch.Tensor,
    peak_spec: torch.Tensor,
    domain_id: torch.Tensor,
    mode: torch.Tensor,
    offset_ppm: torch.Tensor,
    log_sigma_ppm: torch.Tensor,
    log_sigma_abs: torch.Tensor,
    row_frag_sk: torch.Tensor | None,
    row_comp_sk: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Compute exact per-observed-peak `obs_p_pred (Q,)`, `obs_ent (Q,)`, posterior-weighted
    `obs_frag_sketch_32 (Q, 32)` & `obs_comp_sketch_32 (Q, 32)`, and per-spectrum partition `z_s_safe (S,)`.
    """
    dev = log_p_det.device
    Q = int(peak_spec.shape[0])
    R, n_items = int(log_p_det.shape[0]), int(log_p_det.shape[1])
    S = int(domain_id.shape[0])

    with torch.autocast(dev.type, enabled=False):
        j_ar = torch.arange(n_items, device=dev, dtype=torch.int64)
        item_valid = ((iv.to(torch.int64)[:, None] >> j_ar[None, :]) & 1) != 0
        lp = torch.where(item_valid, log_p_det.float(), torch.full_like(log_p_det, -torch.inf, dtype=torch.float32))
        rs = row_spec.long()
        z_s = segment_lse_1d(safe_row_lse(lp, item_valid), rs, S, presorted=True)
        z_s_safe = torch.where(torch.isfinite(z_s), z_s, torch.zeros_like(z_s))

        obs_p_pred = torch.zeros(Q, device=dev, dtype=torch.float32)
        obs_ent = torch.zeros(Q, device=dev, dtype=torch.float32)
        obs_frag = torch.zeros((Q, SKETCH_FULL_DIM), device=dev, dtype=torch.float32) if row_frag_sk is not None else None
        obs_comp = torch.zeros((Q, SKETCH_FULL_DIM), device=dev, dtype=torch.float32) if row_comp_sk is not None else None

        k = int(n_edges.item()) if isinstance(n_edges, torch.Tensor) else int(n_edges)
        k = min(k, int(ep.shape[0]))
        if k <= 0 or Q == 0 or R == 0:
            return obs_p_pred, obs_ent, obs_frag, obs_comp, z_s_safe

        ep_r = ep[:k].long()
        ei_r = ei[:k].long()
        dm_r = dm[:k].float()
        emz_r = emz[:k].float()
        ps_long = peak_spec.long()
        e_spec = ps_long[ep_r]
        e_row = torch.div(ei_r, n_items, rounding_mode="floor").clamp(0, R - 1)

        lp_flat = lp.reshape(-1)
        log_p_edge = lp_flat[ei_r] - z_s_safe[e_spec]
        log_p_pk = scatter_lse(log_p_edge, ep_r, Q)
        obs_p_pred = torch.where(torch.isfinite(log_p_pk), torch.exp(log_p_pk.clamp(-30.0, 0.0)), obs_p_pred).clamp(0.0, 1.0)

        log_gauss = measurement_log_density(
            emz_r,
            dm_r,
            domain_id.long()[e_spec],
            mode.long()[e_spec],
            offset_ppm.float(),
            log_sigma_ppm.float(),
            log_sigma_abs.float(),
        )
        log_a = log_p_edge + log_gauss
        log_u = scatter_lse(log_a, ep_r, Q)
        matched = torch.isfinite(log_u)
        edge_ok = torch.isfinite(log_a) & matched[ep_r]
        q_edge = torch.where(
            edge_ok,
            torch.exp(torch.where(edge_ok, log_a - log_u[ep_r], torch.zeros_like(log_a)).clamp(max=0.0)),
            torch.zeros_like(log_a),
        )
        q_sum = torch.zeros(Q, device=dev, dtype=torch.float32).index_add_(0, ep_r, q_edge)
        q_edge = torch.where(edge_ok, q_edge / q_sum[ep_r].clamp(min=1e-12), torch.zeros_like(q_edge))

        ent_edge = torch.where(q_edge > 1e-12, -q_edge * torch.log(q_edge.clamp(min=1e-12)), torch.zeros_like(q_edge))
        obs_ent.index_add_(0, ep_r, ent_edge)
        obs_ent = torch.where(matched, obs_ent.clamp(min=0.0), torch.zeros_like(obs_ent))

        if obs_frag is not None and row_frag_sk is not None:
            obs_frag.index_add_(0, ep_r, q_edge[:, None] * row_frag_sk[e_row])
            # Re-normalize CountSketch half so posterior blend keeps unit norm on dims 0..15.
            f_cs = obs_frag[:, :_COUNT_SKETCH_DIM]
            f_n = torch.linalg.vector_norm(f_cs, dim=-1, keepdim=True)
            obs_frag[:, :_COUNT_SKETCH_DIM] = torch.where(
                matched[:, None] & (f_n > 1e-6), f_cs / f_n.clamp(min=1e-6), torch.zeros_like(f_cs)
            )
            obs_frag = torch.where(matched[:, None], obs_frag, torch.zeros_like(obs_frag))
        if obs_comp is not None and row_comp_sk is not None:
            obs_comp.index_add_(0, ep_r, q_edge[:, None] * row_comp_sk[e_row])
            c_cs = obs_comp[:, :_COUNT_SKETCH_DIM]
            c_n = torch.linalg.vector_norm(c_cs, dim=-1, keepdim=True)
            obs_comp[:, :_COUNT_SKETCH_DIM] = torch.where(
                matched[:, None] & (c_n > 1e-6), c_cs / c_n.clamp(min=1e-6), torch.zeros_like(c_cs)
            )
            obs_comp = torch.where(matched[:, None], obs_comp, torch.zeros_like(obs_comp))

        return obs_p_pred, obs_ent, obs_frag, obs_comp, z_s_safe


@torch.no_grad()
def _extract_sparse_predicted_peaks_gpu(
    p_rj_nd: torch.Tensor,          # (R, n_items, D_dom) float32 (D_dom = 1 or 3)
    item_valid: torch.Tensor,       # (R, n_items) bool
    row_spec: torch.Tensor,         # (R,) long
    row_mass: torch.Tensor,         # (R,) float64/float32
    spec_charge: torch.Tensor,      # (S,) int
    spec_carrier_mass: torch.Tensor,  # (S,) float64/float32
    row_cuts: torch.Tensor,         # (R,) float32
    row_frag_sk: torch.Tensor | None,  # (R, 32) float32
    row_comp_sk: torch.Tensor | None,  # (R, 32) float32
    n_valid_specs: int,
    *,
    min_p_pred: float = 1e-3,
    top_k_per_spec: int = 48,
) -> dict[str, np.ndarray]:
    """Extract top-K sparse predicted-fragment peaks `(p_pred >= min_p_pred)` per spectrum on GPU.

    Returns compact CPU numpy arrays grouped in ascending ``spec_idx`` order so callers can slice
    each ``(cand, scan)`` in O(1) via ``pred_off[s] : pred_off[s+1]``.
    """
    dev = p_rj_nd.device
    R, n_items, D_dom = p_rj_nd.shape
    S_v = int(n_valid_specs)
    empty_out = {
        "pred_off": np.zeros(S_v + 1, dtype=np.int64),
        "pred_mz": np.zeros(0, dtype=np.float32),
        "pred_p_dom": np.zeros((0, D_dom), dtype=np.float32),
        "pred_attrib": np.zeros((0, N_POST_ATTR), dtype=np.float16),
        "pred_frag_sk": np.zeros((0, SKETCH_FULL_DIM), dtype=np.float16) if row_frag_sk is not None else None,
        "pred_comp_sk": np.zeros((0, SKETCH_FULL_DIM), dtype=np.float16) if row_comp_sk is not None else None,
    }
    if S_v <= 0 or R == 0:
        return empty_out

    with torch.autocast(dev.type, enabled=False):
        rs = row_spec.long()
        valid_r = (rs >= 0) & (rs < S_v)
        p_max_d = p_rj_nd.max(dim=-1).values  # (R, n_items)
        keep_mask = item_valid & valid_r[:, None] & (p_max_d >= float(min_p_pred))
        nz = torch.nonzero(keep_mask, as_tuple=False)  # (N_nz, 2)
        if nz.numel() == 0:
            return empty_out

        r_idx = nz[:, 0]
        j_idx = nz[:, 1]
        s_idx = rs[r_idx]
        p_score = p_rj_nd[r_idx, j_idx].mean(dim=-1)  # (N_nz,)

        # Sort by (s_idx asc, p_score desc) and keep top_k_per_spec per spectrum (fully vectorized!).
        ord_p = torch.argsort(p_score, descending=True, stable=True)
        ord_all = ord_p[torch.argsort(s_idx[ord_p], descending=False, stable=True)]
        s_sorted = s_idx[ord_all]
        counts = torch.bincount(s_sorted, minlength=S_v)
        starts = torch.cumsum(counts, dim=0) - counts
        rank_in_s = torch.arange(ord_all.shape[0], device=dev, dtype=torch.int64) - starts[s_sorted]
        keep_top = rank_in_s < int(top_k_per_spec)
        sel = ord_all[keep_top]

        r_sel = r_idx[sel]
        j_sel = j_idx[sel]
        s_sel = rs[r_sel]
        p_dom = p_rj_nd[r_sel, j_sel].float()  # (N_k, D_dom)

        # Exact ion m/z matching item_table_v10 bit-for-bit.
        lane_delta, lane_c1, lane_h2o, lane_nl64 = _lane_mz_tables(n_items, dev)
        chg = spec_charge[s_sel].double()
        proton_delta = torch.where(chg > 0, float(M_H), float(-M_H))
        carrier = torch.where(lane_c1[j_sel], spec_carrier_mass[s_sel].double(), proton_delta)
        mz_sel = (row_mass[r_sel].double() + lane_delta[j_sel] + carrier - chg * float(ELECTRON)).float()

        # Matching 6-ch attribution for predicted-absent peaks: [0, 0, is_h2o, is_nl64, row_cuts, 0]
        N_k = int(r_sel.shape[0])
        attr_sel = torch.zeros((N_k, N_POST_ATTR), device=dev, dtype=torch.float32)
        attr_sel[:, 2] = lane_h2o[j_sel]
        attr_sel[:, 3] = lane_nl64[j_sel]
        attr_sel[:, 4] = row_cuts[r_sel]

        kept_counts = torch.bincount(s_sel, minlength=S_v).cpu().numpy().astype(np.int64)
        pred_off = np.concatenate(([0], np.cumsum(kept_counts))).astype(np.int64)
        out = {
            "pred_off": pred_off,
            "pred_mz": mz_sel.cpu().numpy().astype(np.float32),
            "pred_p_dom": p_dom.cpu().numpy().astype(np.float32),
            "pred_attrib": attr_sel.to(torch.float16).cpu().numpy(),
            "pred_frag_sk": (
                row_frag_sk[r_sel].to(torch.float16).cpu().numpy() if row_frag_sk is not None else None
            ),
            "pred_comp_sk": (
                row_comp_sk[r_sel].to(torch.float16).cpu().numpy() if row_comp_sk is not None else None
            ),
        }
        return out


# ---------------------------------------------------------------------------
# 3. Unified Single-Pass GPU Scorer (Reusing serve_scorer.py primitives)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _forward_v33_batch(
    model: ForwardPhysicsV5,
    trunk_fn: Any,
    energy_fn: Any,
    batch: dict[str, torch.Tensor],
    matching: dict[str, torch.Tensor],
    *,
    n_valid_specs: int,
    n_valid_peaks: int,
    edges: int,
    hits: int,
    use_domain_em: bool = True,
    need_per_peak: bool = True,
    need_attrib: bool = True,
    need_sketches: bool = True,
    need_pred_absent: bool = True,
    min_p_pred: float = 1e-3,
    top_k_pred: int = 48,
    allow_overflow: bool = False,
) -> dict[str, Any]:
    """Single-pass GPU forward for one ragged batch returning ll, per-peak, 6-ch attrib, sketches & sparse pred peaks."""
    full = batch | matching
    indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
    dev = indexed["row_spec"].device
    n_items = model.n_items
    S_b = int(batch["spec_valid"].shape[0])
    R_rows = int(indexed["row_spec"].shape[0])
    Q_peaks = int(batch["peak_w"].shape[0])
    denoise_on = model.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

    with torch.autocast(dev.type, enabled=False):
        peak_keep = spec_denoise_keep_mask(
            full["peak_mz"],
            batch["peak_w"],
            batch["peak_spec"],
            full["spec_pmz"],
            full["spec_charge"],
            batch["spec_valid"],
            model.cfg.denoise_mode,
            presorted=True,
        )
        w_safe, f_obs = grass_safe_weights(
            batch["peak_w"],
            batch["peak_spec"],
            batch["spec_valid"],
            model.cfg.grass_tau,
            presorted=True,
            peak_keep=peak_keep if denoise_on else None,
        )
        if model.cfg.use_count_noise:
            spec_bpi = batch.get("spec_bpi", matching.get("spec_bpi", batch.get("bpi", None)))
            is_count, peak_cnt = detect_count_spectra(
                batch["peak_w"],
                batch["peak_spec"],
                batch["spec_valid"],
                spec_bpi,
                presorted=True,
                peak_keep=peak_keep if denoise_on else None,
            )
            w_safe = apply_count_noise_weights(
                w_safe, peak_cnt, is_count, batch["peak_spec"], batch["spec_valid"], presorted=True
            )
        else:
            spec_bpi = None
            is_count = None

        m_c = full.get("row_c") if n_items > ITEMS_V8 else None
        m_n = full.get("row_n") if n_items > ITEMS_V8 else None
        if dev.type == "cuda":
            iv_m, ep, ei, dm, emz, info = _compact_op(
                full["row_mass"],
                full["row_h"],
                full["row_o"],
                full["row_spec"],
                full["spec_charge"],
                full["spec_carrier_mass"],
                full["spec_carrier_h"],
                full["spec_pmz"],
                full["spec_valid"],
                full["peak_spec"],
                full["peak_mz"],
                edges,
                hits,
                None,
                None,
                n_items,
                m_c,
                m_n,
            )
            n_edges = info[0]
            e_ov = int(info[1].item())
            h_ov = int(info[2].item())
            cpu_fields = None
        else:
            cpu_fields, cpu_info = cpu_match(full, edges, hits, n_items=n_items)
            cpu_fields |= {"e_dmz": cpu_fields["e_dmz"].float(), "e_mz": cpu_fields["e_mz"].float()}
            iv_m = cpu_fields["item_valid"]
            ep = cpu_fields["e_peak"]
            ei = cpu_fields["e_item"]
            dm = cpu_fields["e_dmz"].float()
            emz = cpu_fields["e_mz"].float()
            n_edges = cpu_info["edges"]
            e_ov = int(cpu_info["edge_overflow"].item())
            h_ov = int(cpu_info["hit_overflow"].item())

        if (e_ov > 0 or h_ov > 0) and not allow_overflow:
            return {"edge_overflow": e_ov, "hit_overflow": h_ov}

    # Trunk ONCE per unique molecule in batch!
    h_in, cond_base, pair_spec_l, pair_row_l, fg_pair_bias = trunk_fn(indexed)

    # Per-slot basis-invariant 32-dim (frag, comp) sketches computed ONCE per unique molecule!
    slot_frag_sk: torch.Tensor | None = None
    slot_comp_sk: torch.Tensor | None = None
    if need_sketches:
        with torch.autocast(dev.type, enabled=False):
            slot_frag_sk, slot_comp_sk = _compute_slot_frag_comp_sketches(indexed)

    off_c = model.obs.offset_ppm.float().contiguous()
    lsp_c = model.obs.log_sigma_ppm.float().contiguous()
    lsa_c = model.obs.log_sigma_abs.float().contiguous()
    true_dom = full["domain_id"]
    true_dom_c = true_dom.contiguous()
    rs_c = full["row_spec"].contiguous()
    ps_c = full["peak_spec"].contiguous()
    ws_c = w_safe.contiguous()
    mode_c = full["mode"].contiguous()
    lr_c = full["log_range"].float().contiguous()
    sv_c = full["spec_valid"].contiguous()
    abs_w = float(model.cfg.absence_weight)

    dom_loop = list(TTA_DOMAIN_IDS) if use_domain_em else [None]
    D_dom = len(dom_loop)

    bilat_nd = torch.empty((S_b, D_dom), dtype=torch.float32, device=dev)
    ll_obs_nd = torch.empty((S_b, D_dom), dtype=torch.float32, device=dev) if need_per_peak else None
    unmatched_nd = torch.empty((S_b, D_dom), dtype=torch.float32, device=dev) if need_per_peak else None
    smooth_log_m_nd = torch.empty((S_b, D_dom), dtype=torch.float32, device=dev) if need_per_peak else None
    pp_ll_nd = torch.empty((Q_peaks, D_dom), dtype=torch.float32, device=dev) if need_per_peak else None
    pp_exp_nd = torch.empty((Q_peaks, D_dom), dtype=torch.float32, device=dev) if need_per_peak else None
    pp_llr_nd = torch.empty((Q_peaks, D_dom), dtype=torch.float32, device=dev) if need_per_peak else None
    pp_p_pred_nd = torch.empty((Q_peaks, D_dom), dtype=torch.float32, device=dev) if (need_per_peak or need_sketches) else None
    pp_ent_nd = torch.empty((Q_peaks, D_dom), dtype=torch.float32, device=dev) if need_sketches else None
    pp_attr_nd = torch.empty((Q_peaks, D_dom, N_POST_ATTR), dtype=torch.float32, device=dev) if need_attrib else None
    pp_frag_nd = torch.empty((Q_peaks, D_dom, SKETCH_FULL_DIM), dtype=torch.float32, device=dev) if need_sketches else None
    pp_comp_nd = torch.empty((Q_peaks, D_dom, SKETCH_FULL_DIM), dtype=torch.float32, device=dev) if need_sketches else None
    p_rj_nd = torch.zeros((R_rows, n_items, D_dom), dtype=torch.float32, device=dev) if need_pred_absent else None
    pp_matched_out: torch.Tensor | None = None
    item_valid_out: torch.Tensor | None = None

    row_cuts: torch.Tensor | None = None
    row_frag_sk: torch.Tensor | None = None
    row_comp_sk: torch.Tensor | None = None

    for d_i, d_id in enumerate(dom_loop):
        dom_t = torch.full((S_b,), int(d_id), dtype=true_dom.dtype, device=dev) if d_id is not None else true_dom
        with torch.autocast(dev.type, enabled=False):
            ce_eff, live, log_pi, has_ce = model.obs.calibrate_ce(indexed["ce"], indexed["precursor_mz"], dom_t.long())
            log_pi = model.apply_stepped_weights(
                ce_eff, live, log_pi, has_ce, indexed["precursor_mz"], indexed["adduct_id"]
            )
            ce_eff, log_pi, _ = model.apply_latent_ce(
                ce_eff,
                log_pi,
                has_ce,
                dom_t.long(),
                full["peak_mz"],
                w_safe,
                peak_keep,
                batch["peak_spec"],
                full["spec_pmz"],
                full["spec_charge"],
                batch["spec_valid"],
                ce_true=None,
                presorted=True,
            )
            gamma_e, beta_e = model.energy_cond(ce_eff, has_ce)

        K_e = ce_eff.shape[1]
        per_k = [energy_fn(h_in, gamma_e[:, k], beta_e[:, k], pair_spec_l) for k in range(K_e)]
        if fg_pair_bias is not None:
            per_k = [ck + fg_pair_bias for ck in per_k]

        with torch.autocast(dev.type, enabled=False):
            capped_all = per_k[0] if K_e == 1 else torch.cat(per_k, dim=-1)
            # Compute row-level salience-weighted sketches & min-cuts on the first domain pass (reused for all domains).
            if row_cuts is None and (need_sketches or need_pred_absent):
                pair_sal = torch.logsumexp(capped_all.float(), dim=-1)
                row_cuts, row_frag_sk, row_comp_sk = _compute_row_sketches_and_cuts(
                    pair_sal,
                    pair_row_l,
                    indexed["pair_frag"],
                    indexed["frag_cuts"],
                    slot_frag_sk,
                    slot_comp_sk,
                    R_rows,
                )
            pooled = segment_lse_2d(capped_all, pair_row_l, R_rows, presorted=True, all_finite=True)
            rl_k = pooled.view(R_rows, K_e, n_items).permute(1, 0, 2)

        t_out = model.noise_logits(
            indexed,
            cond_base,
            ce_eff=ce_eff,
            live=live,
            has_ce=has_ce,
            peak_valid=peak_keep if denoise_on else None,
        )
        with torch.autocast(dev.type, enabled=False):
            trans_d = model.obs.transmission(full["row_mass"], full["spec_pmz"], full["row_spec"], dom_t, presorted=True)
            log_p_det, item_valid = model.combine_energies_and_observe(
                rl_k,
                iv_m,
                full["row_mass"],
                full["spec_pmz"],
                full["row_spec"],
                dom_t,
                live,
                log_pi,
                f_obs,
                presorted=True,
                is_count=is_count,
                spec_bpi=spec_bpi,
                trans=trans_d,
            )
            item_valid_out = item_valid
            need_pp_any = bool(need_per_peak or need_attrib or need_sketches)
            if dev.type == "cuda":
                edge_out, _edge_z, peak_u, *_ = _edge_op(
                    log_p_det.contiguous(),
                    t_out.contiguous(),
                    iv_m,
                    rs_c,
                    ps_c,
                    ws_c,
                    true_dom_c,
                    mode_c,
                    lr_c,
                    ep,
                    ei,
                    dm,
                    emz,
                    off_c,
                    lsp_c,
                    lsa_c,
                    sv_c,
                    None,
                    True,
                    False,
                    False,
                )
                spec_ll = edge_out[:, 0]
            else:
                assert cpu_fields is not None
                lik = mixture_likelihood(
                    full | cpu_fields | {"peak_w": w_safe},
                    log_p_det,
                    t_out,
                    off_c,
                    lsp_c,
                    lsa_c,
                    per_peak=True,
                    peak_signal=need_pp_any,
                )
                spec_ll = lik["spec_ll"]
                peak_u = lik.get("peak_signal", None)

            if need_pp_any:
                assert peak_u is not None
                ps_long = full["peak_spec"].long()
                peak_signal = peak_u.float() + F.logsigmoid(-t_out.float())
                peak_noise = F.logsigmoid(t_out.float()) - lr_c[ps_long]
                peak_ll_d = torch.logaddexp(peak_signal, peak_noise)
                if pp_matched_out is None:
                    pp_matched_out = torch.isfinite(peak_u)
                if need_per_peak:
                    assert pp_ll_nd is not None and pp_exp_nd is not None and pp_llr_nd is not None
                    pp_ll_nd[:, d_i] = peak_ll_d
                    pp_exp_nd[:, d_i] = torch.sigmoid(peak_signal - peak_noise)
                    pp_llr_nd[:, d_i] = (peak_signal - peak_noise).clamp(-15.0, 25.0)
                if need_attrib:
                    assert pp_attr_nd is not None
                    pp_attr_nd[:, d_i, :] = compute_peak_posterior_attribution(
                        log_p_det,
                        iv_m,
                        ep,
                        ei,
                        dm,
                        emz,
                        n_edges,
                        rs_c,
                        pair_row_l,
                        indexed["pair_frag"],
                        indexed["frag_cuts"],
                        ps_c,
                        w_safe,
                        peak_ll_d,
                        peak_noise,
                        lr_c,
                        true_dom_c,
                        mode_c,
                        off_c,
                        lsp_c,
                        lsa_c,
                    )

            obs_pp_d, obs_ent_d, obs_f_d, obs_c_d, z_s_safe = _compute_obs_p_pred_and_sketches(
                log_p_det,
                iv_m,
                ep,
                ei,
                dm,
                emz,
                n_edges,
                rs_c,
                ps_c,
                true_dom_c,
                mode_c,
                off_c,
                lsp_c,
                lsa_c,
                row_frag_sk if need_sketches else None,
                row_comp_sk if need_sketches else None,
            )
            if pp_p_pred_nd is not None:
                pp_p_pred_nd[:, d_i] = obs_pp_d
            if pp_ent_nd is not None:
                pp_ent_nd[:, d_i] = obs_ent_d
            if pp_frag_nd is not None and obs_f_d is not None:
                pp_frag_nd[:, d_i, :] = obs_f_d
            if pp_comp_nd is not None and obs_c_d is not None:
                pp_comp_nd[:, d_i, :] = obs_c_d

            if p_rj_nd is not None:
                lp_norm = torch.where(
                    item_valid,
                    (log_p_det.float() - z_s_safe[rs_c.long()][:, None]).clamp(-30.0, 0.0),
                    torch.full_like(log_p_det, -30.0, dtype=torch.float32),
                )
                p_rj_nd[:, :, d_i] = torch.where(item_valid, torch.exp(lp_norm), torch.zeros_like(lp_norm))

            smooth_log_m, unmatched_mass = model.censored_absence_score(
                log_p_det,
                item_valid,
                ei,
                n_edges,
                full["row_spec"],
                full["spec_valid"],
                presorted=True,
                e_peak=ep if denoise_on else None,
                peak_keep=peak_keep if denoise_on else None,
            )
            bilat_nd[:, d_i] = (spec_ll + abs_w * smooth_log_m).float()
            if need_per_peak:
                assert ll_obs_nd is not None and unmatched_nd is not None and smooth_log_m_nd is not None
                ll_obs_nd[:, d_i] = spec_ll.float()
                unmatched_nd[:, d_i] = unmatched_mass.float()
                smooth_log_m_nd[:, d_i] = smooth_log_m.float()

    pred_sparse = None
    if need_pred_absent and p_rj_nd is not None and item_valid_out is not None and row_cuts is not None:
        pred_sparse = _extract_sparse_predicted_peaks_gpu(
            p_rj_nd,
            item_valid_out,
            rs_c,
            full["row_mass"],
            full["spec_charge"],
            full["spec_carrier_mass"],
            row_cuts,
            row_frag_sk,
            row_comp_sk,
            n_valid_specs=n_valid_specs,
            min_p_pred=min_p_pred,
            top_k_per_spec=top_k_pred,
        )

    res: dict[str, Any] = {
        "edge_overflow": 0,
        "hit_overflow": 0,
        "bilat_nd": bilat_nd[:n_valid_specs].float().cpu().numpy(),
        "peak_keep": peak_keep[:n_valid_peaks].bool().cpu().numpy(),
    }
    if need_per_peak:
        assert ll_obs_nd is not None and unmatched_nd is not None and smooth_log_m_nd is not None
        assert pp_ll_nd is not None and pp_exp_nd is not None and pp_llr_nd is not None
        res["ll_obs_nd"] = ll_obs_nd[:n_valid_specs].float().cpu().numpy()
        res["unmatched_nd"] = unmatched_nd[:n_valid_specs].float().cpu().numpy()
        res["smooth_log_m_nd"] = smooth_log_m_nd[:n_valid_specs].float().cpu().numpy()
        res["peak_ll_nd"] = pp_ll_nd[:n_valid_peaks].float().cpu().numpy()
        res["peak_exp_nd"] = pp_exp_nd[:n_valid_peaks].float().cpu().numpy()
        res["peak_llr_nd"] = pp_llr_nd[:n_valid_peaks].float().cpu().numpy()
        res["peak_w_safe"] = w_safe[:n_valid_peaks].float().cpu().numpy()
    if pp_matched_out is not None:
        res["peak_matched"] = pp_matched_out[:n_valid_peaks].bool().cpu().numpy()
    if pp_p_pred_nd is not None:
        res["peak_p_pred_nd"] = pp_p_pred_nd[:n_valid_peaks].float().cpu().numpy()
    if pp_ent_nd is not None:
        res["peak_ent_nd"] = pp_ent_nd[:n_valid_peaks].float().cpu().numpy()
    if pp_attr_nd is not None:
        res["peak_attr_nd"] = pp_attr_nd[:n_valid_peaks].float().cpu().numpy()
    if pp_frag_nd is not None:
        res["peak_frag_sk_nd"] = pp_frag_nd[:n_valid_peaks].to(torch.float16).cpu().numpy()
    if pp_comp_nd is not None:
        res["peak_comp_sk_nd"] = pp_comp_nd[:n_valid_peaks].to(torch.float16).cpu().numpy()
    if pred_sparse is not None:
        res["pred_sparse"] = pred_sparse
    return res


def score_bags_v33_single_pass(
    model: ForwardPhysicsV5,
    adduct_vocab: tuple[str, ...],
    mol_store: MolStore,
    cand_mol_idx: np.ndarray,
    cand_q_idx: np.ndarray,
    query_scans: Sequence[Sequence[ServeScanRecord]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    pair_budget: int | None = None,
    max_inst_per_batch: int | None = None,
    max_peaks: int = 128,
    workers: int = 1,
    use_domain_em: bool = True,
    domain_em_top_k: int = 32,
    domain_em_beta: float = 4.0,
    domain_em_prior_alpha: float = 0.5,
    cand_adducts: Sequence[str | None] | None = None,
    need_per_peak: bool = True,
    need_attrib: bool = True,
    need_sketches: bool = True,
    need_pred_absent: bool = True,
    min_p_pred: float = 1e-3,
    top_k_pred: int = 48,
    use_compile: bool | None = None,
    min_shape: RaggedShape | None = None,
    shape_headroom: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Single-pass GPU scorer extracting ll_fwd, absence scalars, per-peak scores, 6-ch attrib,
    32-dim (frag, comp) sketches, and sparse predicted-absent peaks in ONE trunk pass!

    Strictly preserves per-candidate adducts (``cand_adducts``) without overwriting with query-level
    ``[M+H]+``, deduplicating molecules across queries via ``first_unique``.
    """
    t0 = time.monotonic()
    cand_mol_idx = np.asarray(cand_mol_idx, dtype=np.int64)
    cand_q_idx = np.asarray(cand_q_idx, dtype=np.int64)
    n_cands = len(cand_mol_idx)
    ll_sum = np.full(n_cands, np.nan, dtype=np.float64)

    eff_amp = amp_dtype if amp_dtype is not None else _default_amp_dtype(device)
    if pair_budget is None:
        if eff_amp == torch.float16:
            pair_budget = 192_000
        elif device.type == "cuda":
            try:
                vram_gib = torch.cuda.get_device_properties(device).total_memory / float(1 << 30)
            except Exception:
                vram_gib = 16.0
            pair_budget = 1_536_000 if vram_gib >= 20.0 else 512_000
        else:
            pair_budget = 512_000
    if max_inst_per_batch is None:
        max_inst_per_batch = 1024 if eff_amp == torch.float16 else (4096 if pair_budget >= 1_000_000 else 2048)

    if n_cands == 0:
        return ll_sum, {"wall_s": 0.0, "n_cands": 0, "n_scored": 0, "n_inst": 0, "per_peak": None}

    # Build flat scan records with per-candidate adduct preservation (NEVER overwrite with [M+H]+!).
    flat_scans: list[ServeScanRecord] = []
    q_scan_ranges: list[tuple[int, int]] = []
    q_kept_scans: list[list[ServeScanRecord]] = []
    for scans in query_scans:
        a = len(flat_scans)
        valid_adduct_scans = [s for s in scans if try_normalize_adduct_alias(s.adduct) is not None]
        kept_scans = valid_adduct_scans if valid_adduct_scans else list(scans)
        q_kept_scans.append(kept_scans)
        flat_scans.extend(kept_scans)
        q_scan_ranges.append((a, len(flat_scans)))

    alt_q_ad_ranges: dict[tuple[int, str], tuple[int, int]] = {}
    cand_alt_adduct: list[str | None] | None = None
    if cand_adducts is not None and len(cand_adducts) == n_cands:
        adduct_set = set(adduct_vocab)
        cand_alt_adduct = [None] * n_cands
        for ci, raw_ad in enumerate(cand_adducts):
            if not raw_ad:
                continue
            norm_ad = try_normalize_adduct_alias(str(raw_ad))
            if norm_ad is None or norm_ad not in adduct_set:
                continue
            qi = int(cand_q_idx[ci])
            kept_q = q_kept_scans[qi]
            if not kept_q:
                continue
            if all(normalize_adduct_alias(s.adduct) == norm_ad for s in kept_q):
                continue
            cand_alt_adduct[ci] = norm_ad
            key_qa = (qi, norm_ad)
            if key_qa not in alt_q_ad_ranges:
                a_alt = len(flat_scans)
                for s in kept_q:
                    flat_scans.append(
                        ServeScanRecord(
                            mz=s.mz,
                            intensity=s.intensity,
                            precursor_mz=s.precursor_mz,
                            adduct=norm_ad,
                            ce=s.ce,
                            domain=s.domain,
                            base_peak_intensity=s.base_peak_intensity,
                        )
                    )
                alt_q_ad_ranges[key_qa] = (a_alt, len(flat_scans))

    packed_sp, scan_kept = _pack_scan_records(flat_scans, adduct_vocab, max_peaks=max_peaks)
    flat_bpi = np.fromiter((_sanitize_bpi(s.base_peak_intensity) for s in flat_scans), dtype=np.float64, count=len(flat_scans))
    use_count_noise = bool(model.cfg.use_count_noise)

    q_valid_sids: list[np.ndarray] = []
    for a, b in q_scan_ranges:
        if b > a:
            sids = np.arange(a, b, dtype=np.int64)
            q_valid_sids.append(sids[scan_kept[a:b]])
        else:
            q_valid_sids.append(np.empty(0, dtype=np.int64))
    alt_valid_sids: dict[tuple[int, str], np.ndarray] = {}
    for key_qa, (a_alt, b_alt) in alt_q_ad_ranges.items():
        if b_alt > a_alt:
            sids_alt = np.arange(a_alt, b_alt, dtype=np.int64)
            sids_alt = sids_alt[scan_kept[a_alt:b_alt]]
            if len(sids_alt) == len(q_valid_sids[key_qa[0]]):
                alt_valid_sids[key_qa] = sids_alt

    mol_ok = np.asarray(mol_store.status)[cand_mol_idx] != 2
    cand_n_scans = np.fromiter((len(q_valid_sids[int(q)]) for q in cand_q_idx), dtype=np.int64, count=n_cands)
    valid_cands = np.flatnonzero(mol_ok & (cand_n_scans > 0))
    if len(valid_cands) == 0:
        return ll_sum, {"wall_s": round(time.monotonic() - t0, 3), "n_cands": n_cands, "n_scored": 0, "n_inst": 0, "per_peak": None}

    valid_cands_ordered = valid_cands[np.argsort(cand_mol_idx[valid_cands], kind="stable")]
    tot_inst = int(cand_n_scans[valid_cands_ordered].sum())
    inst_cand = np.empty(tot_inst, dtype=np.int64)
    inst_mol = np.empty(tot_inst, dtype=np.int64)
    inst_spec = np.empty(tot_inst, dtype=np.int64)
    inst_q = np.empty(tot_inst, dtype=np.int64)
    inst_spos = np.empty(tot_inst, dtype=np.int64)
    pos = 0
    for ci in valid_cands_ordered.tolist():
        qi = int(cand_q_idx[ci])
        alt_ad = cand_alt_adduct[ci] if cand_alt_adduct is not None else None
        sids = alt_valid_sids.get((qi, alt_ad), q_valid_sids[qi]) if alt_ad is not None else q_valid_sids[qi]
        ln = len(sids)
        inst_cand[pos : pos + ln] = ci
        inst_mol[pos : pos + ln] = int(cand_mol_idx[ci])
        inst_spec[pos : pos + ln] = sids
        inst_q[pos : pos + ln] = qi
        inst_spos[pos : pos + ln] = np.arange(ln, dtype=np.int64)
        pos += ln

    atom_off = np.asarray(mol_store.atom_off)
    bond_off = np.asarray(mol_store.bond_off)
    formula_off = np.asarray(mol_store.formula_off)
    frag_off = np.asarray(mol_store.frag_off)
    sp_off = np.asarray(packed_sp.off)
    uniq_valid_mols = np.unique(inst_mol)
    if getattr(mol_store, "has_overlay", False):
        if len(uniq_valid_mols):
            mol_store.precompute_rows(uniq_valid_mols, threads=max(1, int(workers)))
        inst_pairs = mol_store.group_sizes("frag_off", inst_mol).astype(np.int64)
    else:
        inst_pairs = (frag_off[inst_mol + 1] - frag_off[inst_mol]).astype(np.int64)

    chunks: list[tuple[int, int]] = []
    cur_start = 0
    cur_pairs = 0
    for idx in range(tot_inst):
        p = int(inst_pairs[idx])
        if idx > cur_start and (cur_pairs + p > pair_budget or (idx - cur_start) >= max_inst_per_batch):
            chunks.append((cur_start, idx))
            cur_start = idx
            cur_pairs = p
        else:
            cur_pairs += p
    if cur_start < tot_inst:
        chunks.append((cur_start, tot_inst))

    max_tok_all = int((atom_off[uniq_valid_mols + 1] - atom_off[uniq_valid_mols] + 1).max()) if len(uniq_valid_mols) else 1
    row_len = max(64, 256 if len(uniq_valid_mols) >= 32 else 64, ((max_tok_all + 63) // 64) * 64)
    chunk_len = 128 if len(uniq_valid_mols) >= 32 else 32
    if min_shape is not None:
        row_len = max(row_len, int(min_shape.row_len))
        chunk_len = max(chunk_len, int(min_shape.chunk_len))
    plans = [
        _plan_ragged_chunk(
            atom_off, bond_off, formula_off, frag_off, sp_off, inst_mol, inst_spec, a, b,
            row_len=row_len, chunk_len=chunk_len, ms=mol_store,
        )
        for a, b in chunks
    ]

    use_iso = bool(model.cfg.use_isotope_envelope)
    pin_mem = device.type == "cuda"
    shape = _static_shape_for_plans(
        plans,
        use_isotope_envelope=use_iso,
        n_items=model.n_items,
        snap=pin_mem,
        min_shape=min_shape,
        headroom=shape_headroom,
    )
    layout, nbytes = shape.layout()
    eff_hits = size_class(32 if use_iso else 4, SIZE_BITS["hits"])
    use_amp = (device.type == "cuda") and (eff_amp is not None)
    gather_threads = max(1, int(workers))

    n_bufs = 2 if (pin_mem and len(plans) > 1) else 1
    host_bufs_t: list[torch.Tensor] = []
    host_bufs_np: list[np.ndarray] = []
    for _ in range(n_bufs):
        if pin_mem:
            bt = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            host_bufs_t.append(bt)
            host_bufs_np.append(bt.numpy())
        else:
            bn = np.empty(nbytes, dtype=np.uint8)
            host_bufs_np.append(bn)
            host_bufs_t.append(torch.from_numpy(bn))

    buf_dev = torch.empty(nbytes, dtype=torch.uint8, device=device) if pin_mem else None
    s_bpi_host = torch.zeros(shape.uspectra, dtype=torch.float64, pin_memory=pin_mem) if use_count_noise else None
    s_bpi_dev = torch.zeros(shape.uspectra, dtype=torch.float64, device=device) if (use_count_noise and pin_mem) else None
    spec_bpi_zero = torch.zeros(shape.spectra, dtype=torch.float64, device=device) if use_count_noise else None

    D_dom = 3 if use_domain_em else 1
    inst_bilat_nd = np.empty((tot_inst, D_dom), dtype=np.float32)
    inst_ll_obs_nd = np.empty((tot_inst, D_dom), dtype=np.float32) if need_per_peak else None
    inst_unm_nd = np.empty((tot_inst, D_dom), dtype=np.float32) if need_per_peak else None
    inst_slm_nd = np.empty((tot_inst, D_dom), dtype=np.float32) if need_per_peak else None

    inst_pk_len = (sp_off[inst_spec + 1] - sp_off[inst_spec]).astype(np.int64)
    inst_pk_off = np.concatenate(([0], np.cumsum(inst_pk_len))).astype(np.int64)
    tot_pk = int(inst_pk_off[-1])

    pp_keep = np.ones(tot_pk, dtype=np.bool_)
    pp_ll_nd = np.empty((tot_pk, D_dom), dtype=np.float32) if need_per_peak else None
    pp_exp_nd = np.empty((tot_pk, D_dom), dtype=np.float32) if need_per_peak else None
    pp_llr_nd = np.empty((tot_pk, D_dom), dtype=np.float32) if need_per_peak else None
    pp_wsafe = np.empty(tot_pk, dtype=np.float32) if need_per_peak else None
    pp_matched = np.zeros(tot_pk, dtype=np.bool_)
    pp_p_pred_nd = np.empty((tot_pk, D_dom), dtype=np.float32) if (need_per_peak or need_sketches) else None
    pp_ent_nd = np.empty((tot_pk, D_dom), dtype=np.float32) if need_sketches else None
    pp_attr_nd = np.empty((tot_pk, D_dom, N_POST_ATTR), dtype=np.float32) if need_attrib else None
    pp_frag_nd = np.empty((tot_pk, D_dom, SKETCH_FULL_DIM), dtype=np.float16) if need_sketches else None
    pp_comp_nd = np.empty((tot_pk, D_dom, SKETCH_FULL_DIM), dtype=np.float16) if need_sketches else None

    # Sparse predicted peaks collected per batch and concatenated once.
    pred_inst_mz: list[np.ndarray] = []
    pred_inst_p_dom: list[np.ndarray] = []
    pred_inst_attr: list[np.ndarray] = []
    pred_inst_frag: list[np.ndarray] = []
    pred_inst_comp: list[np.ndarray] = []
    pred_inst_lens = np.zeros(tot_inst, dtype=np.int64)

    do_compile = use_compile
    if do_compile is None:
        do_compile = bool(device.type == "cuda" and eff_amp == torch.bfloat16 and len(plans) >= 2)
    if do_compile and device.type == "cuda":
        cache_key = (str(device), eff_amp, False)
        compiled_cache = getattr(model, "_serve_compiled_3dom", None)
        if compiled_cache is None:
            compiled_cache = {}
            setattr(model, "_serve_compiled_3dom", compiled_cache)
        cached_pair = compiled_cache.get(cache_key)
        if cached_pair is None:
            from casmi.cuda_graph import compiled as cg_compiled

            trunk_mod = _ServeTrunkMod(model, return_frag_tokens=False).to(device).eval()
            energy_mod = _ServeEnergyMod(model).eval()
            cached_pair = (
                cg_compiled(trunk_mod, variants=16, dynamic=False),
                cg_compiled(energy_mod, variants=16, dynamic=False),
            )
            compiled_cache[cache_key] = cached_pair
        trunk_fn, energy_fn = cached_pair
    else:
        trunk_fn = _ServeTrunkMod(model, return_frag_tokens=False).to(device).eval()
        energy_fn = _ServeEnergyMod(model).eval()

    fp32_fallbacks = 0

    def _run_plan(cur_plan: _PlannedChunk, cur_shape: RaggedShape, dev_t: torch.Tensor) -> dict[str, Any]:
        nonlocal fp32_fallbacks
        raw = cur_shape.views(dev_t)
        batch, matching = _expand_with_peak_features(raw, cur_shape)
        if use_count_noise:
            assert s_bpi_host is not None and spec_bpi_zero is not None
            ns = len(cur_plan.specs)
            s_bpi_host.zero_()
            if ns > 0:
                s_bpi_host[:ns].copy_(torch.from_numpy(flat_bpi[cur_plan.specs]))
            if s_bpi_dev is not None:
                s_bpi_dev.copy_(s_bpi_host, non_blocking=True)
                s_bpi_use = s_bpi_dev
            else:
                s_bpi_use = s_bpi_host.to(device)
            batch["spec_bpi"] = torch.where(batch["spec_valid"], s_bpi_use[matching["inst_spec"].long()], spec_bpi_zero)

        edges_cap = cur_shape.edges
        hits_cap = eff_hits
        n_b = cur_plan.b - cur_plan.a
        out: dict[str, Any] | None = None
        for retry in range(6):
            is_last = retry == 5
            if use_amp:
                with torch.autocast("cuda", dtype=eff_amp):
                    out = _forward_v33_batch(
                        model, trunk_fn, energy_fn, batch, matching,
                        n_valid_specs=n_b, n_valid_peaks=cur_plan.peaks,
                        edges=edges_cap, hits=hits_cap,
                        use_domain_em=use_domain_em,
                        need_per_peak=need_per_peak,
                        need_attrib=need_attrib,
                        need_sketches=need_sketches,
                        need_pred_absent=need_pred_absent,
                        min_p_pred=min_p_pred,
                        top_k_pred=top_k_pred,
                        allow_overflow=is_last,
                    )
            else:
                out = _forward_v33_batch(
                    model, trunk_fn, energy_fn, batch, matching,
                    n_valid_specs=n_b, n_valid_peaks=cur_plan.peaks,
                    edges=edges_cap, hits=hits_cap,
                    use_domain_em=use_domain_em,
                    need_per_peak=need_per_peak,
                    need_attrib=need_attrib,
                    need_sketches=need_sketches,
                    need_pred_absent=need_pred_absent,
                    min_p_pred=min_p_pred,
                    top_k_pred=top_k_pred,
                    allow_overflow=is_last,
                )
            if out["edge_overflow"] == 0 and out["hit_overflow"] == 0:
                break
            if out["edge_overflow"] > 0:
                edges_cap = size_class(edges_cap * 2, SIZE_BITS["edges"])
            if out["hit_overflow"] > 0:
                hits_cap = size_class(hits_cap * 2, SIZE_BITS["hits"])

        assert out is not None
        if not np.isfinite(out["bilat_nd"]).all() and use_amp:
            fp32_fallbacks += 1
            if device.type == "cuda":
                torch.cuda.empty_cache()
            out = _forward_v33_batch(
                model,
                _ServeTrunkMod(model, return_frag_tokens=False).to(device).eval(),
                _ServeEnergyMod(model).eval(),
                batch, matching,
                n_valid_specs=n_b, n_valid_peaks=cur_plan.peaks,
                edges=edges_cap, hits=hits_cap,
                use_domain_em=use_domain_em,
                need_per_peak=need_per_peak,
                need_attrib=need_attrib,
                need_sketches=need_sketches,
                need_pred_absent=need_pred_absent,
                min_p_pred=min_p_pred,
                top_k_pred=top_k_pred,
                allow_overflow=True,
            )
        if not np.isfinite(out["bilat_nd"]).all():
            raise RuntimeError("ForwardPhysicsV5 produced nonfinite bilateral_ll values")
        return out

    def _fill_slot(slot: int, plan_idx: int) -> int:
        _fill_ragged_batch_into(host_bufs_np[slot], layout, mol_store, packed_sp, plans[plan_idx], gather_threads=gather_threads)
        return slot

    use_prefetch = n_bufs == 2
    pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
    try:
        next_fut = pool.submit(_fill_slot, 0, 0) if pool is not None else None
        with torch.no_grad():
            for bi, plan in enumerate(plans):
                slot = next_fut.result() if next_fut is not None else _fill_slot(0, bi)
                if buf_dev is not None:
                    buf_dev.copy_(host_bufs_t[slot], non_blocking=True)
                    dev_t = buf_dev
                else:
                    dev_t = host_bufs_t[slot].to(device)
                if pool is not None and (bi + 1) < len(plans):
                    next_fut = pool.submit(_fill_slot, 1 - slot, bi + 1)
                else:
                    next_fut = None

                out = _run_plan(plan, shape, dev_t)
                a, b = plan.a, plan.b
                pa, pb = int(inst_pk_off[a]), int(inst_pk_off[b])
                inst_bilat_nd[a:b] = out["bilat_nd"]
                pp_keep[pa:pb] = out["peak_keep"]
                if need_per_peak:
                    assert inst_ll_obs_nd is not None and inst_unm_nd is not None and inst_slm_nd is not None
                    assert pp_ll_nd is not None and pp_exp_nd is not None and pp_llr_nd is not None and pp_wsafe is not None
                    inst_ll_obs_nd[a:b] = out["ll_obs_nd"]
                    inst_unm_nd[a:b] = out["unmatched_nd"]
                    inst_slm_nd[a:b] = out["smooth_log_m_nd"]
                    pp_ll_nd[pa:pb] = out["peak_ll_nd"]
                    pp_exp_nd[pa:pb] = out["peak_exp_nd"]
                    pp_llr_nd[pa:pb] = out["peak_llr_nd"]
                    pp_wsafe[pa:pb] = out["peak_w_safe"]
                if "peak_matched" in out:
                    pp_matched[pa:pb] = out["peak_matched"]
                if pp_p_pred_nd is not None and "peak_p_pred_nd" in out:
                    pp_p_pred_nd[pa:pb] = out["peak_p_pred_nd"]
                if pp_ent_nd is not None and "peak_ent_nd" in out:
                    pp_ent_nd[pa:pb] = out["peak_ent_nd"]
                if pp_attr_nd is not None and "peak_attr_nd" in out:
                    pp_attr_nd[pa:pb] = out["peak_attr_nd"]
                if pp_frag_nd is not None and "peak_frag_sk_nd" in out:
                    pp_frag_nd[pa:pb] = out["peak_frag_sk_nd"]
                if pp_comp_nd is not None and "peak_comp_sk_nd" in out:
                    pp_comp_nd[pa:pb] = out["peak_comp_sk_nd"]
                if need_pred_absent and out.get("pred_sparse") is not None:
                    ps = out["pred_sparse"]
                    pred_inst_lens[a:b] = np.diff(ps["pred_off"])
                    pred_inst_mz.append(ps["pred_mz"])
                    pred_inst_p_dom.append(ps["pred_p_dom"])
                    pred_inst_attr.append(ps["pred_attrib"])
                    if ps["pred_frag_sk"] is not None:
                        pred_inst_frag.append(ps["pred_frag_sk"])
                    if ps["pred_comp_sk"] is not None:
                        pred_inst_comp.append(ps["pred_comp_sk"])
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # Combine across domains (exact 3-domain query-shared EM when use_domain_em=True, else identity).
    inst_bilat = np.empty(tot_inst, dtype=np.float64)
    inst_ll_obs = np.empty(tot_inst, dtype=np.float64) if need_per_peak else None
    inst_unm = np.empty(tot_inst, dtype=np.float64) if need_per_peak else None
    inst_slm = np.empty(tot_inst, dtype=np.float64) if need_per_peak else None
    domain_posteriors: dict[int, list[float]] | None = None
    alpha_by_q = np.ones((len(query_scans), D_dom), dtype=np.float32)

    if use_domain_em:
        domain_posteriors = {}
        unif_prior = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        spec_dom_all = np.asarray(packed_sp.domain_id, dtype=np.int64)
        spec_tta_d = np.where(spec_dom_all == 0, 0, np.where(spec_dom_all == 1, 1, 2))
        order_q = np.argsort(inst_q, kind="stable")
        q_splits = np.flatnonzero(np.diff(inst_q[order_q])) + 1
        for grp in np.split(order_q, q_splits):
            qi = int(inst_q[grp[0]])
            sids = q_valid_sids[qi]
            S = len(sids)
            if S == 0:
                continue
            c_ids = inst_cand[grp]
            u_cands, inv_c = np.unique(c_ids, return_inverse=True)
            K = len(u_cands)
            sp_idx = inst_spos[grp]
            L_3d = np.zeros((K, S, 3), dtype=np.float64)
            L_3d[inv_c, sp_idx] = inst_bilat_nd[grp]
            tta_s = spec_tta_d[sids]
            nom_k = np.sum(L_3d[:, np.arange(S), tta_s], axis=1)
            k_est = min(K, max(1, int(domain_em_top_k)))
            L_est = L_3d[np.argpartition(nom_k, -k_est)[-k_est:]] if K > k_est else L_3d
            _, alpha_q = infer_query_shared_em(
                L_est, prior=unif_prior, beta=float(domain_em_beta),
                prior_alpha=float(domain_em_prior_alpha), n_iters=3, score_mode="expected",
            )
            domain_posteriors[qi] = [round(float(x), 6) for x in alpha_q]
            alpha_by_q[qi] = alpha_q.astype(np.float32)
            inst_bilat[grp] = inst_bilat_nd[grp].astype(np.float64) @ alpha_q
            if need_per_peak:
                assert inst_ll_obs is not None and inst_unm is not None and inst_slm is not None
                assert inst_ll_obs_nd is not None and inst_unm_nd is not None and inst_slm_nd is not None
                inst_ll_obs[grp] = inst_ll_obs_nd[grp].astype(np.float64) @ alpha_q
                inst_unm[grp] = inst_unm_nd[grp].astype(np.float64) @ alpha_q
                inst_slm[grp] = inst_slm_nd[grp].astype(np.float64) @ alpha_q

        pk_alpha = np.repeat(alpha_by_q[inst_q], np.diff(inst_pk_off), axis=0)  # (tot_pk, 3)
        pp_ll = (pp_ll_nd * pk_alpha).sum(axis=1, dtype=np.float32) if pp_ll_nd is not None else None
        pp_exp = (pp_exp_nd * pk_alpha).sum(axis=1, dtype=np.float32) if pp_exp_nd is not None else None
        pp_llr = (pp_llr_nd * pk_alpha).sum(axis=1, dtype=np.float32) if pp_llr_nd is not None else None
        pp_p_pred = (pp_p_pred_nd * pk_alpha).sum(axis=1, dtype=np.float32) if pp_p_pred_nd is not None else None
        pp_ent = (pp_ent_nd * pk_alpha).sum(axis=1, dtype=np.float32) if pp_ent_nd is not None else None
        pp_attr = (
            np.nan_to_num(np.einsum("pdc,pd->pc", pp_attr_nd, pk_alpha, optimize=True), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
            if pp_attr_nd is not None
            else None
        )
        pp_frag = (
            normalize_subset_sketch_np(np.einsum("pdc,pd->pc", pp_frag_nd.astype(np.float32), pk_alpha, optimize=True)).astype(np.float16)
            if pp_frag_nd is not None
            else None
        )
        pp_comp = (
            normalize_subset_sketch_np(np.einsum("pdc,pd->pc", pp_comp_nd.astype(np.float32), pk_alpha, optimize=True)).astype(np.float16)
            if pp_comp_nd is not None
            else None
        )
    else:
        inst_bilat[:] = inst_bilat_nd[:, 0].astype(np.float64)
        if need_per_peak:
            assert inst_ll_obs is not None and inst_unm is not None and inst_slm is not None
            assert inst_ll_obs_nd is not None and inst_unm_nd is not None and inst_slm_nd is not None
            inst_ll_obs[:] = inst_ll_obs_nd[:, 0].astype(np.float64)
            inst_unm[:] = inst_unm_nd[:, 0].astype(np.float64)
            inst_slm[:] = inst_slm_nd[:, 0].astype(np.float64)
        pp_ll = pp_ll_nd[:, 0] if pp_ll_nd is not None else None
        pp_exp = pp_exp_nd[:, 0] if pp_exp_nd is not None else None
        pp_llr = pp_llr_nd[:, 0] if pp_llr_nd is not None else None
        pp_p_pred = pp_p_pred_nd[:, 0] if pp_p_pred_nd is not None else None
        pp_ent = pp_ent_nd[:, 0] if pp_ent_nd is not None else None
        pp_attr = np.nan_to_num(pp_attr_nd[:, 0, :], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16) if pp_attr_nd is not None else None
        pp_frag = pp_frag_nd[:, 0, :] if pp_frag_nd is not None else None
        pp_comp = pp_comp_nd[:, 0, :] if pp_comp_nd is not None else None

    # Finalize sparse predicted peaks with domain-EM weighting.
    pred_out: dict[str, Any] | None = None
    if need_pred_absent:
        pred_off_all = np.concatenate(([0], np.cumsum(pred_inst_lens))).astype(np.int64)
        if pred_inst_mz and int(pred_off_all[-1]) > 0:
            p_mz_cat = np.concatenate(pred_inst_mz, axis=0)
            p_dom_cat = np.concatenate(pred_inst_p_dom, axis=0)
            if use_domain_em:
                pred_alpha = np.repeat(alpha_by_q[inst_q], pred_inst_lens, axis=0)
                p_val_cat = np.clip((p_dom_cat * pred_alpha).sum(axis=1, dtype=np.float32), 0.0, 1.0)
            else:
                p_val_cat = np.clip(p_dom_cat[:, 0].astype(np.float32), 0.0, 1.0)
            pred_out = {
                "pred_off": pred_off_all,
                "pred_mz": p_mz_cat,
                "pred_p": p_val_cat,
                "pred_attrib": np.concatenate(pred_inst_attr, axis=0),
                "pred_frag_sk": np.concatenate(pred_inst_frag, axis=0) if pred_inst_frag else None,
                "pred_comp_sk": np.concatenate(pred_inst_comp, axis=0) if pred_inst_comp else None,
            }
        else:
            pred_out = {
                "pred_off": pred_off_all,
                "pred_mz": np.zeros(0, dtype=np.float32),
                "pred_p": np.zeros(0, dtype=np.float32),
                "pred_attrib": np.zeros((0, N_POST_ATTR), dtype=np.float16),
                "pred_frag_sk": np.zeros((0, SKETCH_FULL_DIM), dtype=np.float16) if need_sketches else None,
                "pred_comp_sk": np.zeros((0, SKETCH_FULL_DIM), dtype=np.float16) if need_sketches else None,
            }

    summed = np.bincount(inst_cand, weights=inst_bilat, minlength=n_cands)
    ll_sum[valid_cands] = summed[valid_cands]

    cand_ll_obs = (
        np.nan_to_num(np.bincount(inst_cand, weights=inst_ll_obs, minlength=n_cands), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if inst_ll_obs is not None
        else np.zeros(n_cands, dtype=np.float32)
    )
    cand_unm = (
        np.nan_to_num(np.bincount(inst_cand, weights=inst_unm, minlength=n_cands), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if inst_unm is not None
        else np.zeros(n_cands, dtype=np.float32)
    )
    cand_slm = (
        np.nan_to_num(np.bincount(inst_cand, weights=inst_slm, minlength=n_cands), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if inst_slm is not None
        else np.zeros(n_cands, dtype=np.float32)
    )

    stats: dict[str, Any] = {
        "wall_s": round(time.monotonic() - t0, 3),
        "n_cands": int(n_cands),
        "n_scored": int(len(valid_cands)),
        "n_inst": int(tot_inst),
        "n_batches": int(len(plans)),
        "fp32_fallbacks": int(fp32_fallbacks),
        "ragged_shape": shape,
        "domain_posteriors": domain_posteriors,
        "per_peak": {
            "inst_cand": inst_cand,
            "inst_spec": inst_spec,
            "inst_q": inst_q,
            "inst_spos": inst_spos,
            "inst_pk_off": inst_pk_off,
            "inst_bilat": inst_bilat,
            "packed_sp": packed_sp,
            "q_valid_sids": q_valid_sids,
            "q_kept_scans": q_kept_scans,
            "peak_keep": pp_keep,
            "peak_ll": pp_ll,
            "peak_explained": pp_exp,
            "peak_llr": pp_llr,
            "peak_w_safe": pp_wsafe,
            "peak_matched": pp_matched,
            "peak_p_pred": pp_p_pred,
            "peak_ent": pp_ent,
            "peak_attrib": pp_attr,
            "peak_frag_sk": pp_frag,
            "peak_comp_sk": pp_comp,
            "pred_sparse": pred_out,
            "cand_ll_obs": cand_ll_obs,
            "cand_unmatched_mass": cand_unm,
            "cand_smooth_log_m": cand_slm,
        },
    }
    return ll_sum, stats


# ---------------------------------------------------------------------------
# 4. Fail-Closed 2-Fold OOF Checkpoint Verification
# ---------------------------------------------------------------------------


def _extract_excluded_folds_from_cfg(raw_cfg: Mapping[str, Any], *, source_label: str) -> set[int]:
    """Extract & audit OOF excluded skeleton folds from a Forward config dict (fail-closed on overlap)."""
    found: set[int] = set()
    oof_blocks: list[Mapping[str, Any]] = []
    if isinstance(raw_cfg.get("oof_exclusion"), Mapping):
        oof_blocks.append(raw_cfg["oof_exclusion"])
    rp = (raw_cfg.get("data_summary") or {}).get("real_pool") if isinstance(raw_cfg.get("data_summary"), Mapping) else None
    if isinstance(rp, Mapping) and isinstance(rp.get("oof_exclusion"), Mapping):
        oof_blocks.append(rp["oof_exclusion"])

    def _add_folds(val: Any) -> None:
        if isinstance(val, (list, tuple, set)):
            for x in val:
                if x is not None and int(x) >= 0:
                    found.add(int(x))
        elif isinstance(val, (int, np.integer)) and int(val) >= 0:
            found.add(int(val))

    _add_folds(raw_cfg.get("excluded_skeleton_folds"))
    _add_folds(raw_cfg.get("excluded_folds"))
    for blk in oof_blocks:
        _add_folds(blk.get("excluded_folds"))
        _add_folds(blk.get("excluded_skeleton_folds"))
        ef = blk.get("excluded_fold")
        if isinstance(ef, (int, np.integer)) and int(ef) >= 0:
            found.add(int(ef))
        for ov_k in ("kept_vs_excluded_ik14_overlap", "kept_vs_excluded_skel_overlap", "ik14_overlap", "skel_overlap"):
            ov_v = blk.get(ov_k)
            if ov_v is not None and int(ov_v) != 0:
                raise ValueError(f"FAIL-CLOSED: {source_label} has non-zero {ov_k}={ov_v}!")
    return found


def verify_oof_ckpt_excluded_folds(ckpt_path: Path | str, required_folds: set[int]) -> set[int]:
    """Fail-closed verification that ``ckpt_path`` (and any Stage-1 ``init_ckpt``) excludes ``required_folds``."""
    ckpt_p = Path(ckpt_path)
    raw_cfg: dict[str, Any] = {}
    sib = ckpt_p.parent / "config.json"
    if sib.is_file():
        raw_cfg = json.loads(sib.read_text(encoding="utf-8"))
    found = _extract_excluded_folds_from_cfg(raw_cfg, source_label=str(sib if sib.is_file() else ckpt_p))
    if not found and ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            emb = ck.get("config") if isinstance(ck.get("config"), Mapping) else ck
            found = _extract_excluded_folds_from_cfg(emb, source_label=str(ckpt_p))
            if not raw_cfg and isinstance(emb, Mapping):
                raw_cfg = dict(emb)
    if not found:
        raise ValueError(
            f"FAIL-CLOSED: checkpoint {ckpt_p} has no excluded_folds / oof_exclusion metadata "
            f"(required excluded folds {sorted(required_folds)}); refusing 2-fold OOF scoring!"
        )
    if not required_folds.issubset(found):
        raise ValueError(
            f"FAIL-CLOSED: checkpoint {ckpt_p} excludes folds {sorted(found)}, "
            f"missing required {sorted(required_folds)}!"
        )
    init_p_raw = raw_cfg.get("init_ckpt")
    if isinstance(init_p_raw, str) and init_p_raw.strip():
        init_sib = Path(init_p_raw).parent / "config.json"
        if init_sib.is_file():
            init_cfg = json.loads(init_sib.read_text(encoding="utf-8"))
            init_found = _extract_excluded_folds_from_cfg(init_cfg, source_label=str(init_sib))
            if not required_folds.issubset(init_found):
                raise ValueError(
                    f"FAIL-CLOSED: Stage-1 parent {init_sib} of {ckpt_p} excludes folds {sorted(init_found)}, "
                    f"missing required {sorted(required_folds)}!"
                )
    return found


def route_fold_to_group(fold_id: int) -> str:
    """Map canonical 4-fold skeleton-disjoint ``fold_id`` -> ``'foldA'`` ({0,1}) or ``'foldB'`` ({2,3})."""
    f = int(fold_id)
    if f in (0, 1):
        return "foldA"
    if f in (2, 3):
        return "foldB"
    raise ValueError(f"Expected canonical 4-fold ID in {{0,1,2,3}}, got {fold_id!r}")


# ---------------------------------------------------------------------------
# 5. Mmap-Backed Persistent Reflib-v2 Forward-v10 Sketch Store Reader
# ---------------------------------------------------------------------------


class ReflibV10SketchStore:
    """Memory-mapped reader for ``data/cache/reflib_v2_v10_sketches/``."""

    def __init__(self, store_dir: Path | str) -> None:
        self.root = Path(store_dir)
        self.spec_off = np.load(self.root / "spec_off.npy", mmap_mode="r")
        self.peak_mz = np.load(self.root / "peak_mz.npy", mmap_mode="r")
        self.peak_in = np.load(self.root / "peak_in.npy", mmap_mode="r")
        self.frag_sketch_32 = np.load(self.root / "frag_sketch_32.npy", mmap_mode="r")
        self.comp_sketch_32 = np.load(self.root / "comp_sketch_32.npy", mmap_mode="r")
        self.peak_matched = np.load(self.root / "peak_matched.npy", mmap_mode="r")
        ent_p = self.root / "peak_entropy.npy"
        self.peak_entropy = np.load(ent_p, mmap_mode="r") if ent_p.is_file() else None
        meta_p = self.root / "meta.json"
        self.meta: dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        self.n_spectra = int(len(self.spec_off) - 1)

    def get_template_spectrum(
        self,
        spec_id: int,
        *,
        precursor_mz: float,
        sim: float,
        query_pmz: float | None = None,
        sketch_dim: int = DEFAULT_SKETCH_DIM,
    ) -> TemplateSpectrum | None:
        s = int(spec_id)
        if s < 0 or s >= self.n_spectra:
            return None
        a = int(self.spec_off[s])
        b = int(self.spec_off[s + 1])
        if b <= a:
            return None
        mz = np.asarray(self.peak_mz[a:b], dtype=np.float32)
        inten = np.asarray(self.peak_in[a:b], dtype=np.float32)
        f32 = np.asarray(self.frag_sketch_32[a:b], dtype=np.float32)
        c32 = np.asarray(self.comp_sketch_32[a:b], dtype=np.float32)
        sk = pack_frag_comp_sketch(f32, c32, sketch_dim=sketch_dim)
        dpmz = (float(query_pmz) - float(precursor_mz)) if query_pmz is not None else None
        return TemplateSpectrum(
            mz=mz,
            intensity=inten,
            precursor_mz=float(precursor_mz),
            sim=float(sim),
            dpmz=dpmz,
            sketch=sk,
        )


# ---------------------------------------------------------------------------
# 6. Sparse-Indexed Compact `.npz` v33 Pack Writer & Loader (~10x smaller!)
# ---------------------------------------------------------------------------


def _same_formula_to_ids(sf: np.ndarray, cv: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Compress transitive equivalence relation ``same_formula (C, C)`` into ``formula_id (C,) int32``."""
    C = int(sf.shape[0])
    if C == 0:
        return np.zeros(0, dtype=np.int32), True
    sf_v = (sf | np.eye(C, dtype=np.bool_)) & cv[:, None] & cv[None, :]
    fids = np.argmax(sf_v, axis=1).astype(np.int32)
    fids = np.where(cv, fids, -1 - np.arange(C, dtype=np.int32))
    recon = (fids[:, None] == fids[None, :]) & cv[:, None] & cv[None, :]
    if np.array_equal(recon, sf & cv[:, None] & cv[None, :]):
        return fids, True
    return None, False


def save_v33_pack_npz(path: Path | str, bags: Sequence[Mapping[str, Any]], *, compress: bool = False) -> Path:
    """Save a list of v33 bags into a compact, zero-pickle, sparse-indexed `.npz` archive.

    Stores ``attrib (C, P, 6)`` and ``cand_sketch (C, P, D_sk)`` strictly on active ``(c, p)``
    cells (typically ~20-30% of cells), saving ~8-10x disk & I/O while reconstructing identical
    v33 bag dicts for ``collate_v33_bags`` and ``scripts/v33/train_e_v33.py``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    N = len(bags)

    meta_rows: list[dict[str, Any]] = []
    c_off = np.zeros(N + 1, dtype=np.int64)
    p_off = np.zeros(N + 1, dtype=np.int64)
    cp_off = np.zeros(N + 1, dtype=np.int64)
    act_off = np.zeros(N + 1, dtype=np.int64)
    tm_off = np.zeros(N + 1, dtype=np.int64)
    tmp_off = np.zeros(N + 1, dtype=np.int64)

    sketch_dim = DEFAULT_SKETCH_DIM
    phys_dim = 0
    ctx_dim = 0
    has_is_gen = False
    has_oof_phys = False
    for b in bags:
        if b.get("cand_sketch") is not None:
            sketch_dim = int(np.asarray(b["cand_sketch"]).shape[-1])
        if b.get("cand_phys_feat") is not None:
            phys_dim = max(phys_dim, int(np.asarray(b["cand_phys_feat"]).shape[-1]))
        if b.get("ctx_feat") is not None:
            ctx_dim = max(ctx_dim, int(np.asarray(b["ctx_feat"]).shape[-1]))
        if b.get("is_gen") is not None:
            has_is_gen = True
        if b.get("oof_ll_phys") is not None:
            has_oof_phys = True

    l_pmz: list[np.ndarray] = []
    l_pfeat: list[np.ndarray] = []
    l_pw: list[np.ndarray] = []
    l_padd: list[np.ndarray] = []
    l_pinst: list[np.ndarray] = []
    l_pce: list[np.ndarray] = []
    l_phce: list[np.ndarray] = []
    l_pabs: list[np.ndarray] = []
    l_psid: list[np.ndarray] = []
    l_pval: list[np.ndarray] = []

    l_pll: list[np.ndarray] = []
    l_pexp: list[np.ndarray] = []
    l_pllr: list[np.ndarray] = []
    l_pmat: list[np.ndarray] = []
    l_ppred: list[np.ndarray] = []
    l_act_idx: list[np.ndarray] = []
    l_act_attr: list[np.ndarray] = []
    l_act_sk: list[np.ndarray] = []

    l_llfwd: list[np.ndarray] = []
    l_cval: list[np.ndarray] = []
    l_fid: list[np.ndarray] = []
    l_cphys: list[np.ndarray] = []
    l_ctx: list[np.ndarray] = []
    l_isgen: list[np.ndarray] = []
    l_oof: list[np.ndarray] = []

    l_tpf: list[np.ndarray] = []
    l_tsk: list[np.ndarray] = []
    l_tmz: list[np.ndarray] = []
    l_tdpmz: list[np.ndarray] = []
    l_tval: list[np.ndarray] = []

    for i, b in enumerate(bags):
        pll = np.asarray(b["peak_ll"], dtype=np.float16)
        C, P = int(pll.shape[0]), int(pll.shape[1])
        c_off[i + 1] = c_off[i] + C
        p_off[i + 1] = p_off[i] + P
        cp_off[i + 1] = cp_off[i] + C * P

        l_pmz.append(np.asarray(b["peak_mz"], dtype=np.float32).reshape(P))
        l_pfeat.append(np.asarray(b["peak_feat"], dtype=np.float16).reshape(P, PEAK_STATIC_DIM))
        l_pw.append(np.asarray(b["peak_w_safe"], dtype=np.float32).reshape(P))
        l_padd.append(np.asarray(b["peak_adduct"], dtype=np.int16).reshape(P))
        l_pinst.append(np.asarray(b["peak_instrument"], dtype=np.int16).reshape(P))
        l_pce.append(np.asarray(b["peak_ce_norm"], dtype=np.float32).reshape(P))
        l_phce.append(np.asarray(b["peak_has_ce"], dtype=np.float32).reshape(P) > 0.5)
        l_pabs.append(np.asarray(b["peak_is_absent"], dtype=np.bool_).reshape(P))
        psid = b.get("peak_scan_id")
        l_psid.append(np.asarray(psid, dtype=np.int16).reshape(P) if psid is not None else np.zeros(P, dtype=np.int16))
        l_pval.append(np.asarray(b["peak_valid"], dtype=np.bool_).reshape(P))

        pexp = np.asarray(b["peak_explained"], dtype=np.float16).reshape(C * P)
        pllr = np.asarray(b["peak_llr"], dtype=np.float16).reshape(C * P)
        pmat = (np.asarray(b["peak_matched"], dtype=np.float32) > 0.5).reshape(C * P)
        ppred = np.asarray(b["p_pred"], dtype=np.float16).reshape(C * P)
        l_pll.append(pll.reshape(C * P))
        l_pexp.append(pexp)
        l_pllr.append(pllr)
        l_pmat.append(pmat)
        l_ppred.append(ppred)

        attr_f = (
            np.asarray(b["attrib"], dtype=np.float16).reshape(C * P, ATTRIB_DIM)
            if b.get("attrib") is not None
            else np.zeros((C * P, ATTRIB_DIM), dtype=np.float16)
        )
        sk_f = (
            np.asarray(b["cand_sketch"], dtype=np.float16).reshape(C * P, sketch_dim)
            if b.get("cand_sketch") is not None
            else np.zeros((C * P, sketch_dim), dtype=np.float16)
        )
        act_mask = pmat | (ppred > 0) | np.any(attr_f != 0, axis=1) | np.any(sk_f != 0, axis=1)
        act_idx = np.flatnonzero(act_mask).astype(np.int32)
        act_off[i + 1] = act_off[i] + int(act_idx.size)
        l_act_idx.append(act_idx)
        l_act_attr.append(attr_f[act_idx])
        l_act_sk.append(sk_f[act_idx])

        l_llfwd.append(np.asarray(b["ll_fwd"], dtype=np.float32).reshape(C))
        cv = np.asarray(b["cand_valid"], dtype=np.bool_).reshape(C)
        l_cval.append(cv)
        sf = np.asarray(b["same_formula"], dtype=np.bool_).reshape(C, C)
        fids, ok_fid = _same_formula_to_ids(sf, cv)
        if not ok_fid or fids is None:
            fids = np.arange(C, dtype=np.int32)
        l_fid.append(fids)

        if phys_dim > 0:
            pf = np.zeros((C, phys_dim), dtype=np.float32)
            if b.get("cand_phys_feat") is not None:
                src = np.asarray(b["cand_phys_feat"], dtype=np.float32)
                d_u = min(phys_dim, int(src.shape[-1]))
                pf[:, :d_u] = src[:C, :d_u]
            l_cphys.append(pf)
        if ctx_dim > 0:
            cf = np.zeros((C, ctx_dim), dtype=np.float32)
            if b.get("ctx_feat") is not None:
                src = np.asarray(b["ctx_feat"], dtype=np.float32)
                d_u = min(ctx_dim, int(src.shape[-1]))
                cf[:, :d_u] = src[:C, :d_u]
            l_ctx.append(cf)
        if has_is_gen:
            ig = np.asarray(b["is_gen"], dtype=np.bool_).reshape(C) if b.get("is_gen") is not None else np.zeros(C, dtype=np.bool_)
            l_isgen.append(ig)
        if has_oof_phys:
            of = np.asarray(b["oof_ll_phys"], dtype=np.float32).reshape(C) if b.get("oof_ll_phys") is not None else np.full(C, np.nan, dtype=np.float32)
            l_oof.append(of)

        M = 0
        Pt = 0
        if b.get("tmpl_peak_feat") is not None:
            tval = np.asarray(b["tmpl_valid"], dtype=np.bool_)
            if bool(tval.any()):
                tpf = np.asarray(b["tmpl_peak_feat"], dtype=np.float16)
                M, Pt = int(tpf.shape[0]), int(tpf.shape[1])
                l_tpf.append(tpf.reshape(M * Pt, TMPL_PEAK_FEAT_DIM))
                tsk = (
                    np.asarray(b["tmpl_sketch"], dtype=np.float16).reshape(M * Pt, sketch_dim)
                    if b.get("tmpl_sketch") is not None
                    else np.zeros((M * Pt, sketch_dim), dtype=np.float16)
                )
                l_tsk.append(tsk)
                l_tmz.append(np.asarray(b["tmpl_mz"], dtype=np.float32).reshape(M * Pt))
                l_tdpmz.append(np.asarray(b["tmpl_dpmz"], dtype=np.float32).reshape(M))
                l_tval.append(tval.reshape(M * Pt))
        tm_off[i + 1] = tm_off[i] + M
        tmp_off[i + 1] = tmp_off[i] + M * Pt

        mrec: dict[str, Any] = {
            "C": C,
            "P": P,
            "M": M,
            "Pt": Pt,
            "target": int(b.get("target", -1)),
            "n_obs_peaks": int(b.get("n_obs_peaks", int(np.sum(~np.asarray(b["peak_is_absent"], dtype=np.bool_))))),
            "n_absent_peaks": int(b.get("n_absent_peaks", int(np.sum(np.asarray(b["peak_is_absent"], dtype=np.bool_))))),
            "bag_pmz": float(b.get("bag_pmz", 300.0)),
            "precursor_survival": float(b.get("precursor_survival", 0.0)),
        }
        for sk_k in ("query_id", "mol_id", "family_id", "fold_id", "regime", "sample_weight", "metric_keys"):
            if sk_k in b and b[sk_k] is not None:
                val = b[sk_k]
                if sk_k == "metric_keys":
                    mrec[sk_k] = [str(x) for x in val]
                elif sk_k in ("mol_id", "fold_id"):
                    mrec[sk_k] = int(val)
                elif sk_k == "sample_weight":
                    mrec[sk_k] = float(val)
                else:
                    mrec[sk_k] = str(val)
        meta_rows.append(mrec)

    header = {
        "format": "casmi_v33_pack_npz_v1",
        "n_bags": N,
        "sketch_dim": sketch_dim,
        "phys_dim": phys_dim,
        "ctx_dim": ctx_dim,
        "has_is_gen": has_is_gen,
        "has_oof_phys": has_oof_phys,
        "has_tmpl": bool(l_tpf),
        "bags": meta_rows,
    }
    meta_bytes = np.frombuffer(json.dumps(header, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)

    def _cat(lst: list[np.ndarray], shape_empty: tuple[int, ...], dtype: Any) -> np.ndarray:
        return np.concatenate(lst, axis=0) if lst else np.zeros(shape_empty, dtype=dtype)

    arrays: dict[str, np.ndarray] = {
        "meta_json_u8": meta_bytes,
        "c_off": c_off,
        "p_off": p_off,
        "cp_off": cp_off,
        "act_off": act_off,
        "tm_off": tm_off,
        "tmp_off": tmp_off,
        "peak_mz": _cat(l_pmz, (0,), np.float32),
        "peak_feat": _cat(l_pfeat, (0, PEAK_STATIC_DIM), np.float16),
        "peak_w_safe": _cat(l_pw, (0,), np.float32),
        "peak_adduct": _cat(l_padd, (0,), np.int16),
        "peak_instrument": _cat(l_pinst, (0,), np.int16),
        "peak_ce_norm": _cat(l_pce, (0,), np.float32),
        "peak_has_ce": _cat(l_phce, (0,), np.bool_),
        "peak_is_absent": _cat(l_pabs, (0,), np.bool_),
        "peak_scan_id": _cat(l_psid, (0,), np.int16),
        "peak_valid": _cat(l_pval, (0,), np.bool_),
        "peak_ll": _cat(l_pll, (0,), np.float16),
        "peak_explained": _cat(l_pexp, (0,), np.float16),
        "peak_llr": _cat(l_pllr, (0,), np.float16),
        "peak_matched": _cat(l_pmat, (0,), np.bool_),
        "p_pred": _cat(l_ppred, (0,), np.float16),
        "act_idx": _cat(l_act_idx, (0,), np.int32),
        "act_attrib": _cat(l_act_attr, (0, ATTRIB_DIM), np.float16),
        "act_sketch": _cat(l_act_sk, (0, sketch_dim), np.float16),
        "ll_fwd": _cat(l_llfwd, (0,), np.float32),
        "cand_valid": _cat(l_cval, (0,), np.bool_),
        "formula_id": _cat(l_fid, (0,), np.int32),
    }
    if phys_dim > 0:
        arrays["cand_phys_feat"] = _cat(l_cphys, (0, phys_dim), np.float32)
    if ctx_dim > 0:
        arrays["ctx_feat"] = _cat(l_ctx, (0, ctx_dim), np.float32)
    if has_is_gen:
        arrays["is_gen"] = _cat(l_isgen, (0,), np.bool_)
    if has_oof_phys:
        arrays["oof_ll_phys"] = _cat(l_oof, (0,), np.float32)
    if l_tpf:
        arrays["tmpl_peak_feat"] = _cat(l_tpf, (0, TMPL_PEAK_FEAT_DIM), np.float16)
        arrays["tmpl_sketch"] = _cat(l_tsk, (0, sketch_dim), np.float16)
        arrays["tmpl_mz"] = _cat(l_tmz, (0,), np.float32)
        arrays["tmpl_dpmz"] = _cat(l_tdpmz, (0,), np.float32)
        arrays["tmpl_valid"] = _cat(l_tval, (0,), np.bool_)

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.npz")
    if compress:
        np.savez_compressed(tmp_path, **arrays)
    else:
        np.savez(tmp_path, **arrays)
    os.replace(tmp_path, out_path)
    return out_path


def load_v33_pack_npz(path: Path | str) -> list[dict[str, Any]]:
    """Load a compact sparse-indexed `.npz` v33 pack into standard bag dicts for ``collate_v33_bags``."""
    with np.load(Path(path), allow_pickle=False) as z:
        header = json.loads(bytes(z["meta_json_u8"].tobytes()).decode("utf-8"))
        N = int(header["n_bags"])
        sketch_dim = int(header["sketch_dim"])
        phys_dim = int(header["phys_dim"])
        ctx_dim = int(header["ctx_dim"])
        has_is_gen = bool(header.get("has_is_gen", False))
        has_oof_phys = bool(header.get("has_oof_phys", False))
        has_tmpl = bool(header.get("has_tmpl", False))
        meta_rows = header["bags"]

        c_off = z["c_off"]
        p_off = z["p_off"]
        cp_off = z["cp_off"]
        act_off = z["act_off"]
        tm_off = z["tm_off"]
        tmp_off = z["tmp_off"]

        pmz = z["peak_mz"]
        pfeat = z["peak_feat"]
        pw = z["peak_w_safe"]
        padd = z["peak_adduct"]
        pinst = z["peak_instrument"]
        pce = z["peak_ce_norm"]
        phce = z["peak_has_ce"]
        pabs = z["peak_is_absent"]
        psid = z["peak_scan_id"]
        pval = z["peak_valid"]

        pll = z["peak_ll"]
        pexp = z["peak_explained"]
        pllr = z["peak_llr"]
        pmat = z["peak_matched"]
        ppred = z["p_pred"]
        act_idx = z["act_idx"]
        act_attr = z["act_attrib"]
        act_sk = z["act_sketch"]

        llfwd = z["ll_fwd"]
        cval = z["cand_valid"]
        fid = z["formula_id"]
        cphys = z["cand_phys_feat"] if phys_dim > 0 and "cand_phys_feat" in z else None
        ctx = z["ctx_feat"] if ctx_dim > 0 and "ctx_feat" in z else None
        is_gen = z["is_gen"] if has_is_gen and "is_gen" in z else None
        oof_phys = z["oof_ll_phys"] if has_oof_phys and "oof_ll_phys" in z else None

        tpf = z["tmpl_peak_feat"] if has_tmpl and "tmpl_peak_feat" in z else None
        tsk = z["tmpl_sketch"] if has_tmpl and "tmpl_sketch" in z else None
        tmz = z["tmpl_mz"] if has_tmpl and "tmpl_mz" in z else None
        tdpmz = z["tmpl_dpmz"] if has_tmpl and "tmpl_dpmz" in z else None
        tval = z["tmpl_valid"] if has_tmpl and "tmpl_valid" in z else None

        bags: list[dict[str, Any]] = []
        for i in range(N):
            m = meta_rows[i]
            C, P = int(m["C"]), int(m["P"])
            c0, c1 = int(c_off[i]), int(c_off[i + 1])
            p0, p1 = int(p_off[i]), int(p_off[i + 1])
            cp0, cp1 = int(cp_off[i]), int(cp_off[i + 1])
            a0, a1 = int(act_off[i]), int(act_off[i + 1])

            attr_dense = np.zeros((C * P, ATTRIB_DIM), dtype=np.float16)
            sk_dense = np.zeros((C * P, sketch_dim), dtype=np.float16)
            if a1 > a0:
                ai = act_idx[a0:a1]
                attr_dense[ai] = act_attr[a0:a1]
                sk_dense[ai] = act_sk[a0:a1]

            cv_i = cval[c0:c1].copy()
            fid_i = fid[c0:c1]
            sf_i = (fid_i[:, None] == fid_i[None, :]) & cv_i[:, None] & cv_i[None, :]

            bag: dict[str, Any] = {
                "peak_mz": pmz[p0:p1].astype(np.float32, copy=True),
                "peak_feat": pfeat[p0:p1].astype(np.float32, copy=False),
                "peak_w_safe": pw[p0:p1].astype(np.float32, copy=True),
                "peak_adduct": padd[p0:p1].astype(np.int64, copy=False),
                "peak_instrument": pinst[p0:p1].astype(np.int64, copy=False),
                "peak_ce_norm": pce[p0:p1].astype(np.float32, copy=True),
                "peak_has_ce": phce[p0:p1].astype(np.float32, copy=False),
                "peak_is_absent": pabs[p0:p1].copy(),
                "peak_scan_id": psid[p0:p1].astype(np.int64, copy=False),
                "peak_valid": pval[p0:p1].copy(),
                "peak_ll": pll[cp0:cp1].reshape(C, P).astype(np.float32, copy=False),
                "peak_explained": pexp[cp0:cp1].reshape(C, P).astype(np.float32, copy=False),
                "peak_llr": pllr[cp0:cp1].reshape(C, P).astype(np.float32, copy=False),
                "peak_matched": pmat[cp0:cp1].reshape(C, P).astype(np.float32, copy=False),
                "p_pred": ppred[cp0:cp1].reshape(C, P).astype(np.float32, copy=False),
                "attrib": attr_dense.reshape(C, P, ATTRIB_DIM).astype(np.float32, copy=False),
                "cand_sketch": sk_dense.reshape(C, P, sketch_dim).astype(np.float32, copy=False),
                "ll_fwd": llfwd[c0:c1].astype(np.float32, copy=True),
                "cand_valid": cv_i,
                "same_formula": sf_i,
                "target": int(m["target"]),
                "n_obs_peaks": int(m["n_obs_peaks"]),
                "n_absent_peaks": int(m["n_absent_peaks"]),
                "bag_pmz": float(m["bag_pmz"]),
                "precursor_survival": float(m["precursor_survival"]),
            }
            for sk_k in ("query_id", "mol_id", "family_id", "fold_id", "regime", "sample_weight", "metric_keys"):
                if sk_k in m:
                    bag[sk_k] = m[sk_k]
            if cphys is not None:
                bag["cand_phys_feat"] = cphys[c0:c1].astype(np.float32, copy=True)
            if ctx is not None:
                bag["ctx_feat"] = ctx[c0:c1].astype(np.float32, copy=True)
            if is_gen is not None:
                bag["is_gen"] = is_gen[c0:c1].copy()
            if oof_phys is not None:
                arr_oof = oof_phys[c0:c1]
                if np.all(np.isfinite(arr_oof)):
                    bag["oof_ll_phys"] = arr_oof.astype(np.float32, copy=True)

            M_i, Pt_i = int(m["M"]), int(m["Pt"])
            if M_i > 0 and Pt_i > 0 and tpf is not None and tsk is not None and tmz is not None and tdpmz is not None and tval is not None:
                tm0, tm1 = int(tm_off[i]), int(tm_off[i + 1])
                tp0, tp1 = int(tmp_off[i]), int(tmp_off[i + 1])
                bag["tmpl_peak_feat"] = tpf[tp0:tp1].reshape(M_i, Pt_i, TMPL_PEAK_FEAT_DIM).astype(np.float32, copy=False)
                bag["tmpl_sketch"] = tsk[tp0:tp1].reshape(M_i, Pt_i, sketch_dim).astype(np.float32, copy=False)
                bag["tmpl_mz"] = tmz[tp0:tp1].reshape(M_i, Pt_i).astype(np.float32, copy=True)
                bag["tmpl_dpmz"] = tdpmz[tm0:tm1].astype(np.float32, copy=True)
                bag["tmpl_valid"] = tval[tp0:tp1].reshape(M_i, Pt_i).copy()
            else:
                bag["tmpl_peak_feat"] = np.zeros((0, 0, TMPL_PEAK_FEAT_DIM), dtype=np.float32)
                bag["tmpl_sketch"] = np.zeros((0, 0, sketch_dim), dtype=np.float32)
                bag["tmpl_mz"] = np.zeros((0, 0), dtype=np.float32)
                bag["tmpl_dpmz"] = np.zeros((0,), dtype=np.float32)
                bag["tmpl_valid"] = np.zeros((0, 0), dtype=np.bool_)
            bags.append(bag)
        return bags
