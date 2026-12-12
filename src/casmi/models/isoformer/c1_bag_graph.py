"""C1BagGraphMatcher (C1PeakFormer v4): Multi-Scan Bag-to-Bag + Zero-RDKit Graph-Fragment Cross-Encoder.

Eliminates the three fundamental ceilings of `C1PeakFormer v3`:
  1. Single-Scan-Pair Myopia -> Stratified multi-scan bags (`S_q <= 8` x `S_r <= 8`) across polarity,
     adduct kind, and effective collision energy, scored by BOTH:
       - a 2D Axial `(S_q x S_r)` Scan-Pair Grid Transformer (row-wise & col-wise attention capturing
         cross-CE fragmentation trajectories, multi-adduct consensus, and cross-mode contradictions), AND
       - a Bag-Composite Unified Peak-Set Bi-Directional Cross-Encoder (top-64 reproducible peaks across
         each bag, enabling ramped/merged-vs-stepped-CE and cross-adduct neutral-loss alignment).
  2. Graph-Blind Spectral Matching -> Zero-RDKit Candidate Graph & Fragment Verification:
       - Per-peak 1-cut / 2-cut / 3-cut connected graph-fragment verification against precomputed
         `MolStore` / `PackedStore` fragment mass tables (with graceful formula-only fallback),
       - Empirical V4+H2-clean Peak & Neutral-Loss IDF buffers (down-weighting generic `m/z 91`, `NL 18`
         background peaks and amplifying structure-specific diagnostic fragments),
       - Asymmetric Query-vs-Reference graph explanation gap features (`q_minus_r_1cut_gap`,
         `unmatched_q_1cut_miss_int`) to reject `Tan >= 0.70` regioisomer decoys.
  3. 0%-CE Robustness & Zero-Shortcut Invariants:
       - Physical effective-fragmentation-depth proxies (precursor survival, mean NL fraction, spectral
         entropy) + 50% CE-dropout during training so `0%-CE` Orbitrap/timsTOF works seamlessly,
       - Strictly permutation-invariant over peaks & scans, permutation-equivariant over candidates,
       - Pure competitive suppression (`suppress_only=True`, `comp_logit <= marg_logit`, exact equality at M=1),
       - Zero `lib_id` / catalog-count / `pc_sids` shortcuts; hard-floored to `ZERO_MATCH_FLOOR` (`c1_prob=0.0`)
         on 0-matched-peak candidates (`0.000%` SwapGuard FP).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange

from casmi.chem import (
    ADDUCT_KINDS,
    MONOISOTOPIC,
    PROTON,
    adduct_kind,
    parse_formula,
)
from casmi.isoformer.c1_matcher import (
    _PMA,
    PAIR_CTX_DIM,
    ZERO_MATCH_FLOOR,
    build_adduct_carrier_table,
    extract_scan_pair_features,
    scalar_ce_from_store,
)
from casmi.isoformer.c1_peakformer import (
    _BiCrossAttnLayer,
    _SDPASelfAttnBlock,
    compute_pair_carrier_deltas,
)
from casmi.spectra import SpectrumStore
from casmi.specuni.denoise import (
    ABOVE_PMZ_DA,
    DEFECT_NEG_INTERCEPT,
    DEFECT_NEG_SLOPE,
    DEFECT_POS_INTERCEPT,
    DEFECT_POS_SLOPE,
    RINGING_MAX_DA,
    RINGING_MIN_DA,
)

H_MASS = float(MONOISOTOPIC["H"])
DEFAULT_P_MAX_V4 = 64
DEFAULT_S_Q_MAX = 8
DEFAULT_S_R_MAX = 8
DEFAULT_S_R_MAX_V6 = 12

IDF_N_BINS = 40000
IDF_BIN_DA = 0.05  # covers 0 .. 2000 Da at 0.05 Da resolution (160 KB buffer)

SCAN_PEAK_DIM = 10
SCAN_PEAK_DIM_V6 = 14  # 10 base + 4 base-peak-swap-invariant intensity features
SCAN_CTX_DIM = 12
PAIR_BIAS_DIM_V4 = 18
PAIR_CTX_DIM_V4 = PAIR_CTX_DIM + 6  # 34
PAIR_CTX_DIM_V6 = PAIR_CTX_DIM + 14  # 42 (+8 sub-ppm coherence, int-corr, matched/unmatched IDF, sqrt-cos, log-nm)
COMP_PEAK_DIM = 19  # 10 base + 4 cross-scan repro + 5 candidate graph-frag support
COMP_PEAK_DIM_V6 = 23  # 14 v6 scan_peak + 4 cross-scan repro + 5 candidate graph-frag support
COMP_BIAS_DIM = 16
MOL_FEAT_DIM = 24  # 17 formula + 7 MolStore graph topology
GRAPH_VERIF_DIM = 14
GRID_STAT_DIM = 12
GRID_STAT_DIM_V6 = 18  # 12 base + 6 info-content/coherence/contradiction stats
COMP_REL_DIM = 6
COMP_REL_DIM_V6 = 10  # 6 base + 4 Bayes LSE / IDF-cos margin / unm-Q margin / log-nm

_ADDUCT_KIND_IDX = {name: i for i, name in enumerate(ADDUCT_KINDS)}
_ELEM_TEN = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")


# ---------------------------------------------------------------------------
# 1. Zero-RDKit Formula & MolStore/PackedStore Graph-Fragment Tables
# ---------------------------------------------------------------------------


def parse_formula_features_batch(
    formulas: list[str] | np.ndarray,
    masses: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 17-dim float32 formula descriptors + exact monoisotopic mass with ZERO RDKit.

    Returns `(formula_feats (N, 17), exact_mass (N,))`.
    """
    n = len(formulas)
    feats = np.zeros((n, 17), dtype=np.float32)
    ex_mass = np.zeros(n, dtype=np.float64)
    for i in range(n):
        f_raw = formulas[i]
        f_str = str(f_raw) if f_raw is not None else ""
        counts: dict[str, int] = {}
        if f_str:
            try:
                counts = parse_formula(f_str)
            except ValueError:
                counts = {}
        c = float(counts.get("C", 0))
        h = float(counts.get("H", 0))
        n_at = float(counts.get("N", 0))
        o = float(counts.get("O", 0))
        p = float(counts.get("P", 0))
        s = float(counts.get("S", 0))
        fl = float(counts.get("F", 0))
        cl = float(counts.get("Cl", 0))
        br = float(counts.get("Br", 0))
        iod = float(counts.get("I", 0))
        hal = fl + cl + br + iod
        heavy = sum(float(v) for k, v in counts.items() if k != "H")
        if counts:
            m_calc = sum(MONOISOTOPIC.get(k, 0.0) * v for k, v in counts.items())
        else:
            m_calc = float(masses[i]) if (masses is not None and np.isfinite(masses[i])) else 0.0
        if m_calc <= 0.0 and masses is not None and np.isfinite(masses[i]):
            m_calc = float(masses[i])
        ex_mass[i] = m_calc
        dbe = max(0.0, c - 0.5 * (h + hal) + 0.5 * (n_at + p) + 1.0) if counts else 0.0
        c_den = max(c, 1.0)
        h_den = max(heavy, 1.0)
        mass_def = m_calc - round(m_calc) if m_calc > 0.0 else 0.0

        feats[i, 0] = min(m_calc / 1000.0, 2.5)
        feats[i, 1] = min(heavy / 50.0, 3.0)
        feats[i, 2] = min(dbe / 20.0, 2.5)
        feats[i, 3] = min(dbe / h_den, 2.0)
        feats[i, 4] = min(c / 40.0, 2.5)
        feats[i, 5] = min(h / 60.0, 2.5)
        feats[i, 6] = min(n_at / 10.0, 2.5)
        feats[i, 7] = min(o / 15.0, 2.5)
        feats[i, 8] = min(p / 4.0, 2.0)
        feats[i, 9] = min(s / 4.0, 2.0)
        feats[i, 10] = min(fl / 6.0, 2.0)
        feats[i, 11] = min((cl + br + iod) / 4.0, 2.0)
        feats[i, 12] = min(o / c_den, 2.5)
        feats[i, 13] = min(n_at / c_den, 2.5)
        feats[i, 14] = min(h / c_den, 3.5)
        feats[i, 15] = min((n_at + o + p + s + hal) / h_den, 1.5)
        feats[i, 16] = max(-0.5, min(0.5, mass_def))
    return feats, ex_mass


@njit(parallel=True, cache=True)
def _extract_molstore_topology_and_counts_kernel(
    mol_rows: np.ndarray,
    status: np.ndarray,
    atom_feat: np.ndarray,
    atom_off: np.ndarray,
    bond_feat: np.ndarray,
    bond_off: np.ndarray,
    formula_off: np.ndarray,
    frag_cuts: np.ndarray,
    frag_formula: np.ndarray,
    frag_off: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 7-dim graph topology descriptors and valid unique-fragment counts per molecule."""
    n = len(mol_rows)
    topo = np.zeros((n, 7), dtype=np.float32)
    u_counts = np.zeros(n, dtype=np.int64)
    n_store = len(status)

    for i in prange(n):
        r = mol_rows[i]
        if r < 0 or r >= n_store:
            continue
        if status[r] >= 2:
            continue
        a0 = atom_off[r]
        a1 = atom_off[r + 1]
        b0 = bond_off[r]
        b1 = bond_off[r + 1]
        u0 = formula_off[r]
        u1 = formula_off[r + 1]
        f0 = frag_off[r]
        f1 = frag_off[r + 1]

        na = a1 - a0
        nb = b1 - b0
        nu = u1 - u0
        if na <= 0 or nu <= 0:
            continue

        n_arom = 0
        n_ring_a = 0
        n_sp3 = 0
        for a in range(a0, a1):
            if atom_feat[a, 4] > 0:
                n_arom += 1
            if atom_feat[a, 5] > 0:
                n_ring_a += 1
            if atom_feat[a, 7] == 3:
                n_sp3 += 1

        n_ring_b = 0
        for b in range(b0, b1):
            if bond_feat[b, 2] > 0:
                n_ring_b += 1

        n_1cut = 0
        n_2cut = 0
        for f in range(f0, f1):
            c = frag_cuts[f]
            if c == 1:
                n_1cut += 1
            elif c == 2:
                n_2cut += 1

        topo[i, 0] = float(n_arom) / float(na)
        topo[i, 1] = float(n_ring_a) / float(na)
        topo[i, 2] = float(n_ring_b) / float(max(nb, 1))
        topo[i, 3] = float(n_sp3) / float(na)
        topo[i, 4] = math.log1p(float(n_1cut)) / 5.0
        topo[i, 5] = math.log1p(float(n_2cut)) / 7.0
        topo[i, 6] = 1.0  # has_graph_frags
        u_counts[i] = nu

    return topo, u_counts


@njit(cache=True)
def _fill_one_mol_sorted_frags(
    r: int,
    dst0: int,
    dst1: int,
    formula_mass: np.ndarray,
    formula_off: np.ndarray,
    frag_cuts: np.ndarray,
    frag_formula: np.ndarray,
    frag_off: np.ndarray,
    out_mass: np.ndarray,
    out_cuts: np.ndarray,
) -> None:
    u0 = formula_off[r]
    u1 = formula_off[r + 1]
    nu = u1 - u0
    if nu <= 0 or dst1 - dst0 != nu:
        return
    min_c = np.full(nu, 4, dtype=np.int8)
    f0 = frag_off[r]
    f1 = frag_off[r + 1]
    for f in range(f0, f1):
        fi = frag_formula[f]
        c = frag_cuts[f]
        if 0 <= fi < nu and c < min_c[fi]:
            min_c[fi] = c
    masses = np.empty(nu, dtype=np.float64)
    for k in range(nu):
        masses[k] = formula_mass[u0 + k]
    ord_m = np.argsort(masses)
    for k in range(nu):
        idx = ord_m[k]
        out_mass[dst0 + k] = masses[idx]
        out_cuts[dst0 + k] = min_c[idx]


@njit(parallel=True, cache=True)
def _fill_sorted_frags_csr_kernel(
    mol_rows: np.ndarray,
    out_off: np.ndarray,
    formula_mass: np.ndarray,
    formula_off: np.ndarray,
    frag_cuts: np.ndarray,
    frag_formula: np.ndarray,
    frag_off: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(mol_rows)
    tot = int(out_off[n])
    out_mass = np.zeros(tot, dtype=np.float64)
    out_cuts = np.full(tot, 4, dtype=np.int8)
    for i in prange(n):
        d0 = out_off[i]
        d1 = out_off[i + 1]
        if d1 > d0:
            _fill_one_mol_sorted_frags(
                int(mol_rows[i]),
                int(d0),
                int(d1),
                formula_mass,
                formula_off,
                frag_cuts,
                frag_formula,
                frag_off,
                out_mass,
                out_cuts,
            )
    return out_mass, out_cuts


@dataclass
class MolGraphFragTable:
    """Compact resident per-candidate molecular descriptor + sorted fragment-mass CSR table."""

    mol_feat: np.ndarray      # (N_m, 24) float32
    exact_mass: np.ndarray    # (N_m,) float64
    frag_off: np.ndarray      # (N_m + 1,) int64
    frag_mass: np.ndarray     # (Total_U,) float64 (sorted ascending within each molecule)
    frag_cuts: np.ndarray     # (Total_U,) int8 (minimum bond cuts 0..3; 4 = unreachable)
    has_graph: np.ndarray     # (N_m,) bool


def build_mol_graph_frag_table(
    formulas: list[str] | np.ndarray,
    masses: np.ndarray | None,
    mol_store: Any | None = None,
    mol_rows: np.ndarray | None = None,
) -> MolGraphFragTable:
    """Build compact zero-RDKit `MolGraphFragTable` for `N_m` unique candidate molecules."""
    n = len(formulas)
    form_feat, ex_mass = parse_formula_features_batch(formulas, masses)
    mol_feat = np.zeros((n, MOL_FEAT_DIM), dtype=np.float32)
    mol_feat[:, :17] = form_feat

    if mol_store is None or mol_rows is None or n == 0:
        return MolGraphFragTable(
            mol_feat=mol_feat,
            exact_mass=ex_mass,
            frag_off=np.zeros(n + 1, dtype=np.int64),
            frag_mass=np.zeros(0, dtype=np.float64),
            frag_cuts=np.zeros(0, dtype=np.int8),
            has_graph=np.zeros(n, dtype=np.bool_),
        )

    rows_i = np.ascontiguousarray(mol_rows, dtype=np.int64)
    is_direct_store = (
        getattr(mol_store, "part", None) is None
        and not getattr(mol_store, "computed", False)
        and hasattr(mol_store, "frag_cuts")
        and hasattr(mol_store, "frag_formula")
    )
    if is_direct_store:
        topo, u_counts = _extract_molstore_topology_and_counts_kernel(
            rows_i,
            np.asarray(mol_store.status, dtype=np.int8),
            np.asarray(mol_store.atom_feat, dtype=np.int8),
            np.asarray(mol_store.atom_off, dtype=np.int64),
            np.asarray(mol_store.bond_feat, dtype=np.int8),
            np.asarray(mol_store.bond_off, dtype=np.int64),
            np.asarray(mol_store.formula_off, dtype=np.int64),
            np.asarray(mol_store.frag_cuts, dtype=np.int8),
            np.asarray(mol_store.frag_formula, dtype=np.int32),
            np.asarray(mol_store.frag_off, dtype=np.int64),
        )
        mol_feat[:, 17:24] = topo
        frag_off = np.zeros(n + 1, dtype=np.int64)
        frag_off[1:] = np.cumsum(u_counts)
        frag_mass, frag_cuts = _fill_sorted_frags_csr_kernel(
            rows_i,
            frag_off,
            np.asarray(mol_store.formula_mass, dtype=np.float64),
            np.asarray(mol_store.formula_off, dtype=np.int64),
            np.asarray(mol_store.frag_cuts, dtype=np.int8),
            np.asarray(mol_store.frag_formula, dtype=np.int32),
            np.asarray(mol_store.frag_off, dtype=np.int64),
        )
        has_graph = (topo[:, 6] > 0.5).astype(np.bool_)
        return MolGraphFragTable(
            mol_feat=mol_feat,
            exact_mass=ex_mass,
            frag_off=frag_off,
            frag_mass=frag_mass,
            frag_cuts=frag_cuts,
            has_graph=has_graph,
        )

    # Compact `PackedStore` (`part is not None`) or computed `MolStore` (`computed=True`):
    # read through the store's public `atoms`, `bond_arrays`, `fragments`, `formula_table` APIs.
    status_arr = np.asarray(mol_store.status, dtype=np.int8)
    n_store = len(status_arr)
    topo = np.zeros((n, 7), dtype=np.float32)
    mass_parts: list[np.ndarray] = []
    cuts_parts: list[np.ndarray] = []
    u_counts = np.zeros(n, dtype=np.int64)
    for i, r_val in enumerate(rows_i.tolist()):
        if r_val < 0 or r_val >= n_store or int(status_arr[r_val]) != 0:
            continue
        af = np.asarray(mol_store.atoms(r_val), dtype=np.int8)
        na = len(af)
        if na <= 0:
            continue
        _, bf = mol_store.bond_arrays(r_val)
        bf_arr = np.asarray(bf, dtype=np.int8)
        nb = len(bf_arr)
        _, _, f_cuts_r, _, f_form_r = mol_store.fragments(r_val)
        _, f_mass_r = mol_store.formula_table(r_val)
        f_mass_arr = np.asarray(f_mass_r, dtype=np.float64)
        nu = len(f_mass_arr)
        if nu <= 0:
            continue
        f_cuts_arr = np.asarray(f_cuts_r, dtype=np.int8)
        f_form_arr = np.asarray(f_form_r, dtype=np.int32)

        n_arom = int((af[:, 4] > 0).sum())
        n_ring_a = int((af[:, 5] > 0).sum())
        n_sp3 = int((af[:, 7] == 3).sum())
        n_ring_b = int((bf_arr[:, 2] > 0).sum()) if nb > 0 else 0
        n_1cut = int((f_cuts_arr == 1).sum())
        n_2cut = int((f_cuts_arr == 2).sum())

        topo[i, 0] = float(n_arom) / float(na)
        topo[i, 1] = float(n_ring_a) / float(na)
        topo[i, 2] = float(n_ring_b) / float(max(nb, 1))
        topo[i, 3] = float(n_sp3) / float(na)
        topo[i, 4] = math.log1p(float(n_1cut)) / 5.0
        topo[i, 5] = math.log1p(float(n_2cut)) / 7.0
        topo[i, 6] = 1.0

        min_c = np.full(nu, 4, dtype=np.int8)
        valid_f = (f_form_arr >= 0) & (f_form_arr < nu)
        if valid_f.any():
            np.minimum.at(min_c, f_form_arr[valid_f], f_cuts_arr[valid_f])
        ord_m = np.argsort(f_mass_arr)
        mass_parts.append(f_mass_arr[ord_m])
        cuts_parts.append(min_c[ord_m])
        u_counts[i] = nu

    mol_feat[:, 17:24] = topo
    frag_off = np.zeros(n + 1, dtype=np.int64)
    frag_off[1:] = np.cumsum(u_counts)
    frag_mass = np.concatenate(mass_parts) if mass_parts else np.zeros(0, dtype=np.float64)
    frag_cuts = np.concatenate(cuts_parts) if cuts_parts else np.zeros(0, dtype=np.int8)
    has_graph = (topo[:, 6] > 0.5).astype(np.bool_)
    return MolGraphFragTable(
        mol_feat=mol_feat,
        exact_mass=ex_mass,
        frag_off=frag_off,
        frag_mass=frag_mass,
        frag_cuts=frag_cuts,
        has_graph=has_graph,
    )


# ---------------------------------------------------------------------------
# 2. Empirical Peak & Neutral-Loss IDF Computation (V4+H2-Clean Train Only)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _accumulate_idf_counts_kernel(
    mol_scan_off: np.ndarray,
    mol_scan_rows: np.ndarray,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    peak_off: np.ndarray,
    prec_all: np.ndarray,
    n_bins: int,
    bin_da: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Count distinct molecules exhibiting each 0.05-Da m/z and neutral-loss bin."""
    mz_df = np.zeros(n_bins, dtype=np.int32)
    nl_df = np.zeros(n_bins, dtype=np.int32)
    seen_mz = np.full(n_bins, -1, dtype=np.int32)
    seen_nl = np.full(n_bins, -1, dtype=np.int32)
    n_mols = len(mol_scan_off) - 1
    inv_bin = 1.0 / bin_da

    for m_i in range(n_mols):
        s0 = mol_scan_off[m_i]
        s1 = mol_scan_off[m_i + 1]
        for s_pos in range(s0, s1):
            row = mol_scan_rows[s_pos]
            p0 = peak_off[row]
            p1 = peak_off[row + 1]
            pmz = float(prec_all[row])
            pmz_ok = np.isfinite(pmz) and pmz > 0.0
            max_v = 0.0
            for p in range(p0, p1):
                m = float(mz_all[p])
                v = float(in_all[p])
                if v > max_v and np.isfinite(m) and ((not pmz_ok) or m < pmz - 1.6):
                    max_v = v
            if max_v <= 0.0:
                continue
            thr = 0.01 * max_v
            for p in range(p0, p1):
                m = float(mz_all[p])
                v = float(in_all[p])
                if not (np.isfinite(m) and np.isfinite(v) and v >= thr and m > 0.0):
                    continue
                if pmz_ok and m >= pmz - 1.6:
                    continue
                bm = int(m * inv_bin)
                if 0 <= bm < n_bins and seen_mz[bm] != m_i:
                    seen_mz[bm] = m_i
                    mz_df[bm] += 1
                if pmz_ok:
                    nl = pmz - m
                    bn = int(nl * inv_bin)
                    if 0 <= bn < n_bins and seen_nl[bn] != m_i:
                        seen_nl[bn] = m_i
                        nl_df[bn] += 1
    return mz_df, nl_df


def compute_empirical_peak_idf(
    scan_rows: np.ndarray,
    mol_ids: np.ndarray,
    store: SpectrumStore,
    *,
    n_bins: int = IDF_N_BINS,
    bin_da: float = IDF_BIN_DA,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized `[0, 1]` empirical m/z & neutral-loss IDF tables strictly on clean train scans."""
    if len(scan_rows) == 0:
        return np.full(n_bins, 0.5, dtype=np.float32), np.full(n_bins, 0.5, dtype=np.float32)
    order = np.argsort(mol_ids)
    m_sorted = mol_ids[order]
    s_sorted = np.ascontiguousarray(scan_rows[order], dtype=np.int64)
    change = np.ones(len(m_sorted), dtype=bool)
    change[1:] = m_sorted[1:] != m_sorted[:-1]
    starts = np.flatnonzero(change)
    off = np.append(starts, len(m_sorted)).astype(np.int64)
    n_mols = len(starts)

    mz_df, nl_df = _accumulate_idf_counts_kernel(
        off,
        s_sorted,
        np.asarray(store.mz, dtype=np.float32),
        np.asarray(store.intensity, dtype=np.float32),
        np.asarray(store.peak_off, dtype=np.int64),
        np.asarray(store.precursor_mz, dtype=np.float64),
        n_bins,
        bin_da,
    )
    denom = math.log(float(n_mols) + 1.0)
    mz_idf = np.clip(np.log((float(n_mols) + 1.0) / (mz_df.astype(np.float64) + 1.0)) / max(denom, 1.0), 0.0, 1.0)
    nl_idf = np.clip(np.log((float(n_mols) + 1.0) / (nl_df.astype(np.float64) + 1.0)) / max(denom, 1.0), 0.0, 1.0)
    return mz_idf.astype(np.float32), nl_idf.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Scan-Level Peak + Context + IDF Extractor (SpecDenoise ABC Top-64)
# ---------------------------------------------------------------------------


def build_adduct_kind_table(adduct_names: list[str] | np.ndarray) -> np.ndarray:
    out = np.full(len(adduct_names), _ADDUCT_KIND_IDX["unknown"], dtype=np.int8)
    for i, name in enumerate(adduct_names):
        k = adduct_kind(str(name) if name else None)
        out[i] = _ADDUCT_KIND_IDX.get(k, _ADDUCT_KIND_IDX["unknown"])
    return out


@njit(cache=True)
def _lookup_idf(val: float, idf_tbl: np.ndarray, bin_da: float) -> float:
    n = len(idf_tbl)
    if n == 0 or val < 0.0:
        return 0.5
    b = int(val / bin_da)
    if b < 0:
        return float(idf_tbl[0])
    if b >= n:
        return float(idf_tbl[n - 1])
    return float(idf_tbl[b])


@njit(cache=True)
def _extract_one_scan_v4(
    s_idx: int,
    row: int,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    off_all: np.ndarray,
    prec_all: np.ndarray,
    ce_all: np.ndarray,
    ad_all: np.ndarray,
    car_tbl: np.ndarray,
    pol_tbl: np.ndarray,
    akind_tbl: np.ndarray,
    mz_idf: np.ndarray,
    nl_idf: np.ndarray,
    bin_da: float,
    p_max: int,
    min_rel: float,
    log101: float,
    peak_feat: np.ndarray,
    peak_mz: np.ndarray,
    peak_nl: np.ndarray,
    peak_mask: np.ndarray,
    scan_ctx: np.ndarray,
    scan_pol: np.ndarray,
    scan_car: np.ndarray,
    scan_eff_ce: np.ndarray,
) -> None:
    pmz = float(prec_all[row])
    pmz_ok = np.isfinite(pmz) and pmz > 0.0
    ad = int(ad_all[row])
    pol = int(pol_tbl[ad]) if (0 <= ad < len(pol_tbl)) else 0
    car = float(car_tbl[ad]) if (0 <= ad < len(car_tbl)) else np.nan
    ak = int(akind_tbl[ad]) if (0 <= ad < len(akind_tbl)) else 5
    scan_pol[s_idx] = np.int8(pol)
    scan_car[s_idx] = np.float32(car if np.isfinite(car) else (PROTON if pol >= 0 else -PROTON))

    # Populate metadata part of scan_ctx (12 dims):
    # [0]=pol, [1..6]=adduct_kind_onehot(6), [7]=ce_norm, [8]=ce_known, [9]=prec_surv, [10]=mean_nl_frac, [11]=entropy
    scan_ctx[s_idx, 0] = np.float32(float(pol))
    if 0 <= ak < 6:
        scan_ctx[s_idx, 1 + ak] = np.float32(1.0)
    ce = float(ce_all[row])
    if np.isfinite(ce) and ce > 0.0:
        scan_ctx[s_idx, 7] = np.float32(min(ce / 100.0, 2.0))
        scan_ctx[s_idx, 8] = np.float32(1.0)

    p0 = off_all[row]
    p1 = off_all[row + 1]
    n_raw = p1 - p0
    if n_raw <= 0:
        scan_eff_ce[s_idx] = np.float32(min(ce / 100.0, 2.0) if (np.isfinite(ce) and ce > 0.0) else 0.5)
        return

    use_defect = pol != 0
    keep = np.zeros(n_raw, dtype=np.uint8)
    n_fin = 0
    n_keep = 0
    w_keep = 0.0
    for i in range(n_raw):
        m = float(mz_all[p0 + i])
        v = float(in_all[p0 + i])
        if not (np.isfinite(m) and np.isfinite(v) and v > 0.0 and m > 0.0):
            continue
        n_fin += 1
        ok = True
        if pmz_ok:
            delta = abs(m - pmz)
            if delta > RINGING_MIN_DA and delta < RINGING_MAX_DA:
                ok = False
            if m > pmz + ABOVE_PMZ_DA:
                ok = False
        if ok and use_defect:
            frac = m - math.floor(m)
            max_pos = DEFECT_POS_SLOPE * m + DEFECT_POS_INTERCEPT
            max_neg = DEFECT_NEG_SLOPE * m + DEFECT_NEG_INTERCEPT
            if frac > max_pos and frac < (1.0 - max_neg):
                ok = False
        if ok:
            keep[i] = 1
            n_keep += 1
            w_keep += v

    if n_fin == 0:
        return
    min_need = 2 if n_fin >= 2 else n_fin
    if n_keep < min_need or w_keep <= 0.0:
        for i in range(n_raw):
            m = float(mz_all[p0 + i])
            v = float(in_all[p0 + i])
            keep[i] = 1 if (np.isfinite(m) and np.isfinite(v) and v > 0.0 and m > 0.0) else 0

    best_prec_i = -1
    best_prec_v = 0.0
    max_frag_v = 0.0
    sum_frag_v = 0.0
    for i in range(n_raw):
        if keep[i] == 0:
            continue
        m = float(mz_all[p0 + i])
        v = float(in_all[p0 + i])
        if pmz_ok and abs(m - pmz) <= 0.05:
            if v > best_prec_v:
                best_prec_v = v
                best_prec_i = i
        elif (not pmz_ok) or (m < pmz - 1.6):
            sum_frag_v += v
            if v > max_frag_v:
                max_frag_v = v

    base_v = max_frag_v if max_frag_v > 0.0 else best_prec_v
    if base_v <= 0.0:
        return

    prec_surv = best_prec_v / (best_prec_v + sum_frag_v) if (best_prec_v + sum_frag_v) > 0.0 else 0.0
    scan_ctx[s_idx, 9] = np.float32(prec_surv)
    eff_ce = min(ce / 100.0, 2.0) if (np.isfinite(ce) and ce > 0.0) else (1.0 - prec_surv)
    scan_eff_ce[s_idx] = np.float32(eff_ce)

    thr = min_rel * base_v
    frag_cnt = 0
    for i in range(n_raw):
        if keep[i] == 0 or i == best_prec_i:
            continue
        m = float(mz_all[p0 + i])
        v = float(in_all[p0 + i])
        if ((not pmz_ok) or (m < pmz - 1.6)) and v >= thr:
            frag_cnt += 1

    has_prec = 1 if best_prec_i >= 0 else 0
    max_frags = p_max - has_prec
    n_take = frag_cnt if frag_cnt < max_frags else max_frags
    pmz_den = max(pmz, 50.0) if pmz_ok else 300.0

    out_pos = 0
    if has_prec == 1 and out_pos < p_max:
        m_p = float(mz_all[p0 + best_prec_i])
        rel_p = min(best_prec_v / base_v, 5.0)
        peak_mask[s_idx, out_pos] = True
        peak_mz[s_idx, out_pos] = np.float32(m_p)
        peak_nl[s_idx, out_pos] = np.float32(0.0)
        peak_feat[s_idx, out_pos, 0] = np.float32(min(m_p / 1000.0, 2.0))
        peak_feat[s_idx, out_pos, 1] = np.float32(0.0)
        peak_feat[s_idx, out_pos, 2] = np.float32(1.0)
        peak_feat[s_idx, out_pos, 3] = np.float32(math.log1p(100.0 * rel_p) / log101)
        peak_feat[s_idx, out_pos, 4] = np.float32(min(rel_p, 2.0))
        peak_feat[s_idx, out_pos, 5] = np.float32(1.0)
        peak_feat[s_idx, out_pos, 6] = np.float32(0.0)
        peak_feat[s_idx, out_pos, 7] = np.float32(m_p - math.floor(m_p))
        peak_feat[s_idx, out_pos, 8] = np.float32(_lookup_idf(m_p, mz_idf, bin_da))
        peak_feat[s_idx, out_pos, 9] = np.float32(0.0)
        out_pos += 1

    if n_take > 0:
        fm = np.empty(frag_cnt, dtype=np.float64)
        neg_fv = np.empty(frag_cnt, dtype=np.float64)
        k = 0
        for i in range(n_raw):
            if keep[i] == 0 or i == best_prec_i:
                continue
            m = float(mz_all[p0 + i])
            v = float(in_all[p0 + i])
            if ((not pmz_ok) or (m < pmz - 1.6)) and v >= thr:
                fm[k] = m
                neg_fv[k] = -(v / base_v)
                k += 1

        # Stable lexicographical sort: descending intensity, tie-broken ascending by m/z (0.0 ULP peak-order invariant!)
        ord_m = np.argsort(fm)
        ord_f = ord_m[np.argsort(neg_fv[ord_m], kind="mergesort")]
        sum_rel = 0.0
        sum_rel_nl = 0.0
        for rk in range(n_take):
            rel_rk = -neg_fv[ord_f[rk]]
            sum_rel += rel_rk
        sqrt_sum_rel = math.sqrt(max(sum_rel, 1e-12))
        med_rel = -neg_fv[ord_f[n_take // 2]]
        log_med_rel = math.log(max(med_rel, 1e-6))
        cum_rel = 0.0
        d_pk = peak_feat.shape[2]
        for rk in range(n_take):
            idx = ord_f[rk]
            m_f = fm[idx]
            rel_f = -neg_fv[idx]
            nl_f = max(0.0, pmz - m_f) if pmz_ok else 0.0
            sum_rel_nl += rel_f * nl_f
            cum_rel += rel_f
            peak_mask[s_idx, out_pos] = True
            peak_mz[s_idx, out_pos] = np.float32(m_f)
            peak_nl[s_idx, out_pos] = np.float32(nl_f)
            peak_feat[s_idx, out_pos, 0] = np.float32(min(m_f / 1000.0, 2.0))
            peak_feat[s_idx, out_pos, 1] = np.float32(min(nl_f / 1000.0, 2.0))
            peak_feat[s_idx, out_pos, 2] = np.float32(min(m_f / pmz_den, 1.5))
            peak_feat[s_idx, out_pos, 3] = np.float32(math.log1p(100.0 * rel_f) / log101)
            peak_feat[s_idx, out_pos, 4] = np.float32(min(rel_f, 2.0))
            peak_feat[s_idx, out_pos, 5] = np.float32(0.0)
            peak_feat[s_idx, out_pos, 6] = np.float32(float(rk) / float(p_max))
            peak_feat[s_idx, out_pos, 7] = np.float32(m_f - math.floor(m_f))
            peak_feat[s_idx, out_pos, 8] = np.float32(_lookup_idf(m_f, mz_idf, bin_da))
            peak_feat[s_idx, out_pos, 9] = np.float32(_lookup_idf(nl_f, nl_idf, bin_da))
            if d_pk >= 14:
                peak_feat[s_idx, out_pos, 10] = np.float32(math.sqrt(max(rel_f, 0.0)) / sqrt_sum_rel)
                peak_feat[s_idx, out_pos, 11] = np.float32(1.0 - float(rk) / float(max(n_take, 1)))
                lr_med = (math.log(max(rel_f, 1e-6)) - log_med_rel) / 5.0
                peak_feat[s_idx, out_pos, 12] = np.float32(max(-2.0, min(2.0, lr_med)))
                peak_feat[s_idx, out_pos, 13] = np.float32(min(cum_rel / max(sum_rel, 1e-12), 1.0))
            out_pos += 1

        if sum_rel > 0.0:
            scan_ctx[s_idx, 10] = np.float32(min((sum_rel_nl / sum_rel) / pmz_den, 1.5))
            ent = 0.0
            for rk in range(n_take):
                p_i = (-neg_fv[ord_f[rk]]) / sum_rel
                if p_i > 1e-12:
                    ent -= p_i * math.log(p_i)
            scan_ctx[s_idx, 11] = np.float32(ent / math.log(float(p_max)))


@njit(parallel=True, cache=True)
def _extract_scans_v4_kernel(
    scan_rows: np.ndarray,
    mz_all: np.ndarray,
    in_all: np.ndarray,
    off_all: np.ndarray,
    prec_all: np.ndarray,
    ce_all: np.ndarray,
    ad_all: np.ndarray,
    car_tbl: np.ndarray,
    pol_tbl: np.ndarray,
    akind_tbl: np.ndarray,
    mz_idf: np.ndarray,
    nl_idf: np.ndarray,
    bin_da: float,
    p_max: int,
    min_rel: float,
    scan_peak_dim: int = SCAN_PEAK_DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_s = len(scan_rows)
    peak_feat = np.zeros((n_s, p_max, scan_peak_dim), dtype=np.float32)
    peak_mz = np.zeros((n_s, p_max), dtype=np.float32)
    peak_nl = np.zeros((n_s, p_max), dtype=np.float32)
    peak_mask = np.zeros((n_s, p_max), dtype=np.bool_)
    scan_ctx = np.zeros((n_s, SCAN_CTX_DIM), dtype=np.float32)
    scan_pol = np.zeros(n_s, dtype=np.int8)
    scan_car = np.zeros(n_s, dtype=np.float32)
    scan_eff_ce = np.zeros(n_s, dtype=np.float32)
    log101 = math.log(101.0)

    for s_idx in prange(n_s):
        _extract_one_scan_v4(
            s_idx,
            int(scan_rows[s_idx]),
            mz_all,
            in_all,
            off_all,
            prec_all,
            ce_all,
            ad_all,
            car_tbl,
            pol_tbl,
            akind_tbl,
            mz_idf,
            nl_idf,
            bin_da,
            p_max,
            min_rel,
            log101,
            peak_feat,
            peak_mz,
            peak_nl,
            peak_mask,
            scan_ctx,
            scan_pol,
            scan_car,
            scan_eff_ce,
        )
    return peak_feat, peak_mz, peak_nl, peak_mask, scan_ctx, scan_pol, scan_car, scan_eff_ce


def extract_scans_v4(
    scan_rows: np.ndarray,
    store: SpectrumStore,
    mz_idf: np.ndarray,
    nl_idf: np.ndarray,
    *,
    p_max: int = DEFAULT_P_MAX_V4,
    min_rel: float = 0.001,
    bin_da: float = IDF_BIN_DA,
    scan_peak_dim: int = SCAN_PEAK_DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract SpecDenoise ABC top-`p_max` peaks + IDF + physical scan context for unique `scan_rows`."""
    rows_i = np.ascontiguousarray(scan_rows, dtype=np.int64)
    car_tbl, pol_tbl = build_adduct_carrier_table(store.adducts.names)
    akind_tbl = build_adduct_kind_table(store.adducts.names)
    ce_all = scalar_ce_from_store(store)
    return _extract_scans_v4_kernel(
        rows_i,
        np.asarray(store.mz, dtype=np.float32),
        np.asarray(store.intensity, dtype=np.float32),
        np.asarray(store.peak_off, dtype=np.int64),
        np.asarray(store.precursor_mz, dtype=np.float64),
        np.asarray(ce_all, dtype=np.float32),
        np.asarray(store.adduct_id, dtype=np.int16),
        car_tbl,
        pol_tbl,
        akind_tbl,
        np.ascontiguousarray(mz_idf, dtype=np.float32),
        np.ascontiguousarray(nl_idf, dtype=np.float32),
        float(bin_da),
        int(p_max),
        float(min_rel),
        int(scan_peak_dim),
    )


# ---------------------------------------------------------------------------
# 4. Stratified Multi-Scan Selection (Preserves Polarity, Adduct, CE Ladder)
# ---------------------------------------------------------------------------


def select_stratified_scans(
    scan_ids: np.ndarray,
    pols: np.ndarray,
    akinds: np.ndarray,
    eff_ces: np.ndarray,
    max_scans: int,
) -> np.ndarray:
    """Deterministically select up to `max_scans` unique scans stratified across `(pol, adduct_kind, eff_ce)`.

    Strictly permutation-invariant w.r.t. input ordering of `scan_ids`.
    """
    if len(scan_ids) <= max_scans:
        return np.sort(scan_ids)
    # Group indices by (pol, akind), sort each bucket by (eff_ce, scan_id)
    buckets: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for sid, p, ak, ec in zip(scan_ids.tolist(), pols.tolist(), akinds.tolist(), eff_ces.tolist(), strict=True):
        buckets.setdefault((int(p), int(ak)), []).append((float(ec), int(sid)))
    ordered_keys = sorted(buckets.keys())
    # For each bucket, order by quantile spread (lowest CE, highest CE, median, quartiles, ...)
    spread_lists: list[list[int]] = []
    for k in ordered_keys:
        arr = sorted(buckets[k], key=lambda t: (t[0], t[1]))
        n = len(arr)
        if n <= 2:
            spread_lists.append([t[1] for t in arr])
        else:
            # Spread indices: 0, n-1, n//2, n//4, 3n//4, ...
            picked_idx: list[int] = []
            used = set()
            queue = [(0, n - 1)]
            for idx in (0, n - 1):
                picked_idx.append(idx)
                used.add(idx)
            while queue and len(picked_idx) < n:
                lo, hi = queue.pop(0)
                mid = (lo + hi) // 2
                if mid not in used:
                    picked_idx.append(mid)
                    used.add(mid)
                if mid - lo > 1:
                    queue.append((lo, mid))
                if hi - mid > 1:
                    queue.append((mid, hi))
            for idx in range(n):
                if idx not in used:
                    picked_idx.append(idx)
            spread_lists.append([arr[idx][1] for idx in picked_idx])

    chosen: list[int] = []
    pos = [0] * len(spread_lists)
    while len(chosen) < max_scans:
        progressed = False
        for bi, lst in enumerate(spread_lists):
            if pos[bi] < len(lst):
                chosen.append(lst[pos[bi]])
                pos[bi] += 1
                progressed = True
                if len(chosen) >= max_scans:
                    break
        if not progressed:
            break
    return np.sort(np.asarray(chosen, dtype=np.int64))


def select_matched_stratified_scans(
    scan_ids: np.ndarray,
    pols: np.ndarray,
    akinds: np.ndarray,
    eff_ces: np.ndarray,
    match_scores: np.ndarray,
    match_counts: np.ndarray,
    max_scans: int,
    *,
    k_best: int = 6,
) -> np.ndarray:
    """Similarity-guided stratified scan selection (C1 Matcher v6).

    Locks in the top-`k_best` highest-similarity matched scans FIRST (guaranteeing that the
    best-matching CE / instrument / adduct reference scans are NEVER dropped when a molecule
    has 10..300 reference scans), then fills the remaining `max_scans - k_best` slots via
    stratified `(pol, akind, eff_ce)` spread so multi-CE / multi-mode contradictions remain visible.

    Strictly permutation-invariant w.r.t. input ordering of `scan_ids`.
    """
    n = len(scan_ids)
    if n <= max_scans:
        return np.sort(scan_ids)
    # Canonicalize by scan_id first for deterministic tie-breaking
    ord_id = np.argsort(scan_ids)
    sids = scan_ids[ord_id]
    p_s = pols[ord_id]
    ak_s = akinds[ord_id]
    ec_s = eff_ces[ord_id]
    sc_s = match_scores[ord_id]
    mc_s = match_counts[ord_id]

    k_top = min(max(0, int(k_best)), max_scans)
    if k_top > 0:
        # Rank descending by (match_score, match_count), ascending by scan_id
        rank_ord = np.lexsort((sids, -mc_s, -sc_s))
        top_idx = rank_ord[:k_top]
        keep_mask = np.zeros(n, dtype=np.bool_)
        keep_mask[top_idx] = True
        rem_idx = np.flatnonzero(~keep_mask)
        top_sids = sids[top_idx]
        n_rem_want = max_scans - len(top_sids)
        if n_rem_want > 0 and len(rem_idx) > 0:
            rem_sids = select_stratified_scans(
                sids[rem_idx], p_s[rem_idx], ak_s[rem_idx], ec_s[rem_idx], n_rem_want
            )
            return np.sort(np.concatenate([top_sids, rem_sids]))
        return np.sort(top_sids)
    return select_stratified_scans(sids, p_s, ak_s, ec_s, max_scans)


# ---------------------------------------------------------------------------
# 5. Bag-Composite Reproducible Peak Builder + Zero-RDKit Graph Verification
# ---------------------------------------------------------------------------


@njit(cache=True)
def _query_graph_frag_hit(
    mz_val: float,
    nl_val: float,
    carrier: float,
    pol: int,
    parent_mass: float,
    f_masses: np.ndarray,
    f_cuts: np.ndarray,
    f0: int,
    f1: int,
) -> tuple[float, float, float, float, float]:
    """Binary-search candidate's sorted connected fragment masses for `(mz_val, nl_val)` with H-shifts `{-2..+2}`.

    Returns `(g_1cut, g_2cut, g_3cut, g_mass_acc, g_h_clean)`.
    """
    if f1 <= f0 or mz_val <= 1.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    tol = max(0.015, 15.0 * 1e-6 * max(mz_val, 100.0))
    best_cuts = 4
    best_err = 1e9
    best_abs_h = 3

    # Build up to 3 candidate neutral fragment mass hypotheses:
    # 0: protonated/deprotonated ion (mz - pol*PROTON)
    # 1: carrier-retaining ion (mz - carrier) if carrier != ±PROTON
    # 2: complementary neutral loss (parent_mass - nl) if parent_mass > nl > 1.0
    hyps = np.empty(3, dtype=np.float64)
    n_hyp = 0
    prot_shift = PROTON if pol >= 0 else -PROTON
    hyps[n_hyp] = mz_val - prot_shift
    n_hyp += 1
    if np.isfinite(carrier) and abs(carrier - prot_shift) > 0.05:
        hyps[n_hyp] = mz_val - carrier
        n_hyp += 1
    if parent_mass > 20.0 and nl_val > 1.0 and parent_mass - nl_val > 10.0:
        hyps[n_hyp] = parent_mass - nl_val
        n_hyp += 1

    for hi in range(n_hyp):
        base_m = hyps[hi]
        for h_shift in (0, -1, 1, -2, 2):
            target = base_m - float(h_shift) * H_MASS
            if target <= 1.0:
                continue
            # Lower bound binary search in f_masses[f0:f1]
            lo = f0
            hi_b = f1
            t_lo = target - tol
            while lo < hi_b:
                mid = (lo + hi_b) >> 1
                if f_masses[mid] < t_lo:
                    lo = mid + 1
                else:
                    hi_b = mid
            j = lo
            while j < f1 and f_masses[j] <= target + tol:
                err = abs(f_masses[j] - target)
                c = int(f_cuts[j])
                ah = abs(h_shift)
                if c < best_cuts or (c == best_cuts and ah < best_abs_h) or (c == best_cuts and ah == best_abs_h and err < best_err):
                    best_cuts = c
                    best_err = err
                    best_abs_h = ah
                j += 1

    if best_cuts >= 4:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    g1 = 1.0 if best_cuts <= 1 else 0.0
    g2 = 1.0 if best_cuts <= 2 else 0.0
    g3 = 1.0 if best_cuts <= 3 else 0.0
    acc = math.exp(-((best_err / 0.008) ** 2))
    h_clean = max(0.0, 1.0 - 0.35 * float(best_abs_h))
    return g1, g2, g3, acc, h_clean


@njit(cache=True)
def _build_one_bag_composite(
    scan_locs: np.ndarray,
    n_scans: int,
    s_feat: np.ndarray,
    s_mz: np.ndarray,
    s_nl: np.ndarray,
    s_mask: np.ndarray,
    s_pol: np.ndarray,
    s_car: np.ndarray,
    s_eff_ce: np.ndarray,
    parent_mass: float,
    f_masses: np.ndarray,
    f_cuts: np.ndarray,
    f0: int,
    f1: int,
    p_out: int,
    out_feat: np.ndarray,
    out_mz: np.ndarray,
    out_mz_eq: np.ndarray,
    out_nl: np.ndarray,
    out_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Merge peaks from up to 8 scans into a top-`p_out` reproducible, graph-annotated bag composite.

    Returns `(bag_1cut_int_frac, bag_2cut_int_frac, bag_3cut_int_frac)` over fragment peaks.
    """
    if n_scans <= 0:
        return 0.0, 0.0, 0.0
    p_scan = s_mz.shape[1]
    max_raw = n_scans * p_scan

    raw_mz = np.empty(max_raw, dtype=np.float64)
    raw_mz_eq = np.empty(max_raw, dtype=np.float64)
    raw_nl = np.empty(max_raw, dtype=np.float64)
    raw_rel = np.empty(max_raw, dtype=np.float64)
    raw_scan = np.empty(max_raw, dtype=np.int32)
    raw_pidx = np.empty(max_raw, dtype=np.int32)
    raw_is_prec = np.empty(max_raw, dtype=np.uint8)
    raw_ce = np.empty(max_raw, dtype=np.float64)
    n_raw = 0

    # Canonicalize scan traversal order by scan content (strictly invariant to `scan_locs` permutation).
    s_ord = np.empty(n_scans, dtype=np.int32)
    s_key = np.empty(n_scans, dtype=np.float64)
    for si in range(n_scans):
        loc = scan_locs[si]
        s_ord[si] = si
        p0_mz = float(s_mz[loc, 0]) if (p_scan > 0 and s_mask[loc, 0]) else 0.0
        p0_nl = float(s_nl[loc, 0]) if (p_scan > 0 and s_mask[loc, 0]) else 0.0
        s_key[si] = (
            float(s_pol[loc]) * 1e6
            + float(s_car[loc]) * 1e3
            + float(s_eff_ce[loc]) * 10.0
            + p0_mz * 1e-3
            + p0_nl * 1e-6
        )
    # Insertion sort for n_scans <= 8
    for i in range(1, n_scans):
        kv = s_key[i]
        ov = s_ord[i]
        j = i - 1
        while j >= 0 and s_key[j] > kv:
            s_key[j + 1] = s_key[j]
            s_ord[j + 1] = s_ord[j]
            j -= 1
        s_key[j + 1] = kv
        s_ord[j + 1] = ov

    for si_c in range(n_scans):
        si = s_ord[si_c]
        loc = scan_locs[si]
        car = float(s_car[loc])
        ce = float(s_eff_ce[loc])
        for pi in range(p_scan):
            if not s_mask[loc, pi]:
                continue
            m = float(s_mz[loc, pi])
            nl = float(s_nl[loc, pi])
            rel = float(s_feat[loc, pi, 4])
            isp = 1 if s_feat[loc, pi, 5] > 0.5 else 0
            raw_mz[n_raw] = m
            raw_mz_eq[n_raw] = m - car + PROTON
            raw_nl[n_raw] = nl
            raw_rel[n_raw] = rel
            raw_scan[n_raw] = si
            raw_pidx[n_raw] = pi
            raw_is_prec[n_raw] = isp
            raw_ce[n_raw] = ce
            n_raw += 1

    if n_raw == 0:
        return 0.0, 0.0, 0.0

    # Greedy intensity-first peak clustering (strictly permutation-invariant via content-canonical order + mergesort)
    sort_key = np.empty(n_raw, dtype=np.float64)
    for i in range(n_raw):
        sort_key[i] = -raw_rel[i] + 1e-9 * raw_mz_eq[i] + 1e-13 * raw_nl[i] + 1e-15 * raw_ce[i]
    ord_i = np.argsort(sort_key, kind="mergesort")

    used = np.zeros(n_raw, dtype=np.uint8)
    cl_rep = np.empty(p_out, dtype=np.int32)
    cl_mz_repro = np.zeros(p_out, dtype=np.float32)
    cl_nl_repro = np.zeros(p_out, dtype=np.float32)
    cl_max_rel = np.zeros(p_out, dtype=np.float32)
    cl_ce_span = np.zeros(p_out, dtype=np.float32)
    n_cl = 0
    inv_ns = 1.0 / float(max(n_scans - 1, 1))

    for k in range(n_raw):
        idx = ord_i[k]
        if used[idx] != 0:
            continue
        if n_cl >= p_out:
            break
        used[idx] = 1
        m0 = raw_mz[idx]
        me0 = raw_mz_eq[idx]
        nl0 = raw_nl[idx]
        isp0 = raw_is_prec[idx]
        s0 = raw_scan[idx]
        tol_m = max(0.015, 15.0 * 1e-6 * max(m0, 100.0))

        # Track which distinct other scans match by mz or nl
        mz_scans = np.zeros(n_scans, dtype=np.uint8)
        nl_scans = np.zeros(n_scans, dtype=np.uint8)
        mz_scans[s0] = 1
        nl_scans[s0] = 1
        ce_min = raw_ce[idx]
        ce_max = raw_ce[idx]
        max_r = raw_rel[idx]

        for j_ord in range(k + 1, n_raw):
            j = ord_i[j_ord]
            if used[j] != 0 or raw_is_prec[j] != isp0:
                continue
            hit_mz = abs(raw_mz[j] - m0) <= tol_m or abs(raw_mz_eq[j] - me0) <= tol_m
            hit_nl = (isp0 == 0) and (abs(raw_nl[j] - nl0) <= tol_m)
            if hit_mz or hit_nl:
                sj = raw_scan[j]
                if hit_mz:
                    mz_scans[sj] = 1
                    used[j] = 1
                if hit_nl:
                    nl_scans[sj] = 1
                    if not hit_mz and sj == s0:
                        pass
                    elif hit_nl and abs(raw_mz_eq[j] - me0) <= 0.05:
                        used[j] = 1
                if raw_ce[j] < ce_min:
                    ce_min = raw_ce[j]
                if raw_ce[j] > ce_max:
                    ce_max = raw_ce[j]
                if raw_rel[j] > max_r:
                    max_r = raw_rel[j]

        n_mz_other = 0
        n_nl_other = 0
        for s_chk in range(n_scans):
            if s_chk == s0:
                continue
            n_mz_other += int(mz_scans[s_chk])
            n_nl_other += int(nl_scans[s_chk])

        cl_rep[n_cl] = idx
        cl_mz_repro[n_cl] = np.float32(float(n_mz_other) * inv_ns if n_scans > 1 else 0.0)
        cl_nl_repro[n_cl] = np.float32(float(n_nl_other) * inv_ns if n_scans > 1 else 0.0)
        cl_max_rel[n_cl] = np.float32(min(max_r, 2.0))
        cl_ce_span[n_cl] = np.float32(min(ce_max - ce_min, 1.5))
        n_cl += 1

    # Populate output arrays and compute candidate graph-fragment verification
    w_tot = 0.0
    w_g1 = 0.0
    w_g2 = 0.0
    w_g3 = 0.0
    has_g = f1 > f0

    d_scan = s_feat.shape[2]
    rep_off = d_scan
    g_off = d_scan + 4

    for ci in range(n_cl):
        idx = cl_rep[ci]
        si = raw_scan[idx]
        loc = scan_locs[si]
        pi = raw_pidx[idx]
        m = raw_mz[idx]
        me = raw_mz_eq[idx]
        nl = raw_nl[idx]
        isp = raw_is_prec[idx]

        out_mask[ci] = True
        out_mz[ci] = np.float32(m)
        out_mz_eq[ci] = np.float32(me)
        out_nl[ci] = np.float32(nl)
        for d_i in range(d_scan):
            out_feat[ci, d_i] = s_feat[loc, pi, d_i]
        out_feat[ci, 6] = np.float32(float(ci) / float(p_out))
        out_feat[ci, rep_off] = cl_mz_repro[ci]
        out_feat[ci, rep_off + 1] = cl_nl_repro[ci]
        out_feat[ci, rep_off + 2] = cl_max_rel[ci]
        out_feat[ci, rep_off + 3] = cl_ce_span[ci]

        if has_g and isp == 0:
            g1, g2, g3, gacc, gh = _query_graph_frag_hit(
                m, nl, float(s_car[loc]), int(s_pol[loc]), parent_mass, f_masses, f_cuts, f0, f1
            )
            out_feat[ci, g_off] = np.float32(g1)
            out_feat[ci, g_off + 1] = np.float32(g2)
            out_feat[ci, g_off + 2] = np.float32(g3)
            out_feat[ci, g_off + 3] = np.float32(gacc)
            out_feat[ci, g_off + 4] = np.float32(gh)
            w = float(cl_max_rel[ci])
            w_tot += w
            w_g1 += w * g1
            w_g2 += w * g2
            w_g3 += w * g3
        elif has_g and isp == 1:
            out_feat[ci, g_off] = np.float32(1.0)
            out_feat[ci, g_off + 1] = np.float32(1.0)
            out_feat[ci, g_off + 2] = np.float32(1.0)
            out_feat[ci, g_off + 3] = np.float32(1.0)
            out_feat[ci, g_off + 4] = np.float32(1.0)

    if w_tot > 0.0:
        return w_g1 / w_tot, w_g2 / w_tot, w_g3 / w_tot
    return 0.0, 0.0, 0.0


@njit(parallel=True, cache=True)
def build_cand_bag_composites_and_verif_kernel(
    cand_q_locs: np.ndarray,     # (N_c, S_q) int32
    cand_q_cnt: np.ndarray,      # (N_c,) int32
    cand_r_locs: np.ndarray,     # (N_c, S_r) int32
    cand_r_cnt: np.ndarray,      # (N_c,) int32
    cand_mol_idx: np.ndarray,    # (N_c,) int32
    q_s_feat: np.ndarray,
    q_s_mz: np.ndarray,
    q_s_nl: np.ndarray,
    q_s_mask: np.ndarray,
    q_s_pol: np.ndarray,
    q_s_car: np.ndarray,
    q_s_eff_ce: np.ndarray,
    r_s_feat: np.ndarray,
    r_s_mz: np.ndarray,
    r_s_nl: np.ndarray,
    r_s_mask: np.ndarray,
    r_s_pol: np.ndarray,
    r_s_car: np.ndarray,
    r_s_eff_ce: np.ndarray,
    mol_exact_mass: np.ndarray,
    frag_off: np.ndarray,
    frag_mass: np.ndarray,
    frag_cuts: np.ndarray,
    has_graph: np.ndarray,
    p_comp: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray,
]:
    """Build unified `(Q_comp, R_comp)` peak sets + 14-dim graph-verification summaries for all candidates."""
    n_c = len(cand_q_cnt)
    d_scan = q_s_feat.shape[2]
    d_comp = d_scan + 9
    rel_col = d_scan + 2
    g1_col = d_scan + 4
    g2_col = d_scan + 5

    q_cfeat = np.zeros((n_c, p_comp, d_comp), dtype=np.float32)
    q_cmz = np.zeros((n_c, p_comp), dtype=np.float32)
    q_cmz_eq = np.zeros((n_c, p_comp), dtype=np.float32)
    q_cnl = np.zeros((n_c, p_comp), dtype=np.float32)
    q_cmask = np.zeros((n_c, p_comp), dtype=np.bool_)

    r_cfeat = np.zeros((n_c, p_comp, d_comp), dtype=np.float32)
    r_cmz = np.zeros((n_c, p_comp), dtype=np.float32)
    r_cmz_eq = np.zeros((n_c, p_comp), dtype=np.float32)
    r_cnl = np.zeros((n_c, p_comp), dtype=np.float32)
    r_cmask = np.zeros((n_c, p_comp), dtype=np.bool_)

    verif = np.zeros((n_c, GRAPH_VERIF_DIM), dtype=np.float32)

    for ci in prange(n_c):
        mi = int(cand_mol_idx[ci])
        pm = float(mol_exact_mass[mi]) if mi >= 0 else 0.0
        hg = bool(has_graph[mi]) if mi >= 0 else False
        f0 = int(frag_off[mi]) if hg else 0
        f1 = int(frag_off[mi + 1]) if hg else 0

        q1, q2, q3 = _build_one_bag_composite(
            cand_q_locs[ci],
            int(cand_q_cnt[ci]),
            q_s_feat,
            q_s_mz,
            q_s_nl,
            q_s_mask,
            q_s_pol,
            q_s_car,
            q_s_eff_ce,
            pm,
            frag_mass,
            frag_cuts,
            f0,
            f1,
            p_comp,
            q_cfeat[ci],
            q_cmz[ci],
            q_cmz_eq[ci],
            q_cnl[ci],
            q_cmask[ci],
        )
        r1, r2, _r3 = _build_one_bag_composite(
            cand_r_locs[ci],
            int(cand_r_cnt[ci]),
            r_s_feat,
            r_s_mz,
            r_s_nl,
            r_s_mask,
            r_s_pol,
            r_s_car,
            r_s_eff_ce,
            pm,
            frag_mass,
            frag_cuts,
            f0,
            f1,
            p_comp,
            r_cfeat[ci],
            r_cmz[ci],
            r_cmz_eq[ci],
            r_cnl[ci],
            r_cmask[ci],
        )

        # Compute matched / unmatched IDF + graph-verified diagnostic summary between Q_comp and R_comp
        q_norm2 = 0.0
        r_norm2 = 0.0
        dot_idf = 0.0
        m_1cut_idf = 0.0
        m_2cut_idf = 0.0
        unm_q_1cut_miss = 0.0
        unm_q_int_tot = 0.0
        unm_q_idf = 0.0
        unm_r_idf = 0.0
        r_matched = np.zeros(p_comp, dtype=np.uint8)

        for j in range(p_comp):
            if not r_cmask[ci, j] or r_cfeat[ci, j, 5] > 0.5:
                continue
            wr = math.sqrt(float(r_cfeat[ci, j, rel_col])) * (0.2 + float(r_cfeat[ci, j, 8]))
            r_norm2 += wr * wr

        for i in range(p_comp):
            if not q_cmask[ci, i] or q_cfeat[ci, i, 5] > 0.5:
                continue
            qm = float(q_cmz[ci, i])
            qme = float(q_cmz_eq[ci, i])
            qnl = float(q_cnl[ci, i])
            qrel = float(q_cfeat[ci, i, rel_col])
            qidf = max(float(q_cfeat[ci, i, 8]), float(q_cfeat[ci, i, 9]))
            wq = math.sqrt(qrel) * (0.2 + float(q_cfeat[ci, i, 8]))
            q_norm2 += wq * wq
            tol = max(0.020, 20.0 * 1e-6 * max(qm, 100.0))

            best_j = -1
            best_sc = -1.0
            for j in range(p_comp):
                if not r_cmask[ci, j] or r_cfeat[ci, j, 5] > 0.5:
                    continue
                if (
                    abs(qm - float(r_cmz[ci, j])) <= tol
                    or abs(qme - float(r_cmz_eq[ci, j])) <= tol
                    or abs(qnl - float(r_cnl[ci, j])) <= tol
                ):
                    sc = float(r_cfeat[ci, j, rel_col])
                    if sc > best_sc:
                        best_sc = sc
                        best_j = j

            if best_j >= 0:
                r_matched[best_j] = 1
                wr = math.sqrt(float(r_cfeat[ci, best_j, rel_col])) * (0.2 + float(r_cfeat[ci, best_j, 8]))
                dot_idf += wq * wr
                g1_both = float(q_cfeat[ci, i, g1_col]) * float(r_cfeat[ci, best_j, g1_col])
                g2_both = float(q_cfeat[ci, i, g2_col]) * float(r_cfeat[ci, best_j, g2_col])
                m_1cut_idf += math.sqrt(qrel * float(r_cfeat[ci, best_j, rel_col])) * qidf * g1_both
                m_2cut_idf += math.sqrt(qrel * float(r_cfeat[ci, best_j, rel_col])) * qidf * g2_both
            else:
                unm_q_int_tot += qrel
                unm_q_idf += qrel * qidf
                if hg and float(q_cfeat[ci, i, g2_col]) < 0.5:
                    unm_q_1cut_miss += qrel

        for j in range(p_comp):
            if not r_cmask[ci, j] or r_cfeat[ci, j, 5] > 0.5 or r_matched[j] != 0:
                continue
            rrel = float(r_cfeat[ci, j, rel_col])
            ridf = max(float(r_cfeat[ci, j, 8]), float(r_cfeat[ci, j, 9]))
            unm_r_idf += rrel * ridf

        idf_cos = dot_idf / math.sqrt(q_norm2 * r_norm2) if (q_norm2 > 1e-12 and r_norm2 > 1e-12) else 0.0

        verif[ci, 0] = np.float32(q1)
        verif[ci, 1] = np.float32(q2)
        verif[ci, 2] = np.float32(q3)
        verif[ci, 3] = np.float32(r1)
        verif[ci, 4] = np.float32(r2)
        verif[ci, 5] = np.float32(q1 - r1 if hg else 0.0)
        verif[ci, 6] = np.float32(q2 - r2 if hg else 0.0)
        verif[ci, 7] = np.float32(math.log1p(m_1cut_idf))
        verif[ci, 8] = np.float32(math.log1p(m_2cut_idf))
        verif[ci, 9] = np.float32(unm_q_1cut_miss / max(unm_q_int_tot, 1e-4) if (hg and unm_q_int_tot > 0.0) else 0.0)
        verif[ci, 10] = np.float32(math.log1p(unm_q_idf))
        verif[ci, 11] = np.float32(math.log1p(unm_r_idf))
        verif[ci, 12] = np.float32(min(idf_cos, 1.0))
        verif[ci, 13] = np.float32(1.0 if hg else 0.0)

    return (
        q_cfeat, q_cmz, q_cmz_eq, q_cnl, q_cmask,
        r_cfeat, r_cmz, r_cmz_eq, r_cnl, r_cmask,
        verif,
    )


@njit(parallel=True, cache=True)
def _compute_pair_idf_and_prec_extra_kernel(
    qa_loc: np.ndarray,
    rb_loc: np.ndarray,
    delta_car: np.ndarray,
    has_car: np.ndarray,
    q_mz: np.ndarray,
    q_nl: np.ndarray,
    q_feat: np.ndarray,
    q_mask: np.ndarray,
    q_ctx: np.ndarray,
    r_mz: np.ndarray,
    r_nl: np.ndarray,
    r_feat: np.ndarray,
    r_mask: np.ndarray,
    r_ctx: np.ndarray,
) -> np.ndarray:
    """Compute 6 extra physical pair_ctx dims: `[idf_cos_dir, idf_cos_nl, idf_cos_mod, prec_surv_diff, q_ps, r_ps]`."""
    n = len(qa_loc)
    p = q_mz.shape[1]
    out = np.zeros((n, 6), dtype=np.float32)

    for t in prange(n):
        qi = qa_loc[t]
        ri = rb_loc[t]
        qps = float(q_ctx[qi, 9])
        rps = float(r_ctx[ri, 9])
        out[t, 3] = np.float32(abs(qps - rps))
        out[t, 4] = np.float32(qps)
        out[t, 5] = np.float32(rps)

        qn2 = 0.0
        rn2 = 0.0
        for j in range(p):
            if not r_mask[ri, j] or r_feat[ri, j, 5] > 0.5:
                continue
            wr = math.sqrt(float(r_feat[ri, j, 4])) * (0.2 + float(r_feat[ri, j, 8]))
            rn2 += wr * wr
        for i in range(p):
            if not q_mask[qi, i] or q_feat[qi, i, 5] > 0.5:
                continue
            wq = math.sqrt(float(q_feat[qi, i, 4])) * (0.2 + float(q_feat[qi, i, 8]))
            qn2 += wq * wq
        if qn2 <= 1e-12 or rn2 <= 1e-12:
            continue
        denom = math.sqrt(qn2 * rn2)
        dc = float(delta_car[t])
        hc = bool(has_car[t])
        d_dir = 0.0
        d_nl = 0.0
        d_mod = 0.0
        for i in range(p):
            if not q_mask[qi, i] or q_feat[qi, i, 5] > 0.5:
                continue
            qm = float(q_mz[qi, i])
            qnl = float(q_nl[qi, i])
            wq = math.sqrt(float(q_feat[qi, i, 4])) * (0.2 + float(q_feat[qi, i, 8]))
            tol = max(0.020, 20.0 * 1e-6 * max(qm, 100.0))
            b_dir = 0.0
            b_nl = 0.0
            b_mod = 0.0
            for j in range(p):
                if not r_mask[ri, j] or r_feat[ri, j, 5] > 0.5:
                    continue
                rm = float(r_mz[ri, j])
                rnl = float(r_nl[ri, j])
                wr = math.sqrt(float(r_feat[ri, j, 4])) * (0.2 + float(r_feat[ri, j, 8]))
                h_d = abs(qm - rm) <= tol
                h_n = abs(qnl - rnl) <= tol
                h_c = hc and (abs((qm - dc) - rm) <= tol)
                if h_d and wr > b_dir:
                    b_dir = wr
                if h_n and wr > b_nl:
                    b_nl = wr
                if (h_d or h_n or h_c) and wr > b_mod:
                    b_mod = wr
            d_dir += wq * b_dir
            d_nl += wq * b_nl
            d_mod += wq * b_mod
        out[t, 0] = np.float32(min(d_dir / denom, 1.0))
        out[t, 1] = np.float32(min(d_nl / denom, 1.0))
        out[t, 2] = np.float32(min(d_mod / denom, 1.0))
    return out


@njit(parallel=True, cache=True)
def _compute_pair_v6_extra_kernel(
    qa_loc: np.ndarray,
    rb_loc: np.ndarray,
    delta_car: np.ndarray,
    has_car: np.ndarray,
    q_mz: np.ndarray,
    q_nl: np.ndarray,
    q_feat: np.ndarray,
    q_mask: np.ndarray,
    q_ctx: np.ndarray,
    r_mz: np.ndarray,
    r_nl: np.ndarray,
    r_feat: np.ndarray,
    r_mask: np.ndarray,
    r_ctx: np.ndarray,
) -> np.ndarray:
    """Compute 14 extra physical pair_ctx dims for C1 Matcher v6:
    [0..5]:  idf_cos_dir, idf_cos_nl, idf_cos_mod, prec_surv_diff, q_ps, r_ps
    [6..13]: med_ppm_drift, ppm_coherence (drift-corrected sub-ppm MAD), matched_int_log_corr,
             log1p(sum_matched_idf), log1p(unm_q_intense_idf), log1p(unm_r_intense_idf),
             sqrt_cos_mod, log1p(n_matched_v6)/4.0.
    """
    n = len(qa_loc)
    p = q_mz.shape[1]
    out = np.zeros((n, 14), dtype=np.float32)

    for t in prange(n):
        qi = qa_loc[t]
        ri = rb_loc[t]
        qps = float(q_ctx[qi, 9])
        rps = float(r_ctx[ri, 9])
        out[t, 3] = np.float32(abs(qps - rps))
        out[t, 4] = np.float32(qps)
        out[t, 5] = np.float32(rps)

        qn2 = 0.0
        rn2 = 0.0
        qn2_s = 0.0
        rn2_s = 0.0
        for j in range(p):
            if not r_mask[ri, j] or r_feat[ri, j, 5] > 0.5:
                continue
            rv = float(r_feat[ri, j, 4])
            ws = math.sqrt(max(rv, 0.0))
            wr = ws * (0.2 + float(r_feat[ri, j, 8]))
            rn2 += wr * wr
            rn2_s += ws * ws
        for i in range(p):
            if not q_mask[qi, i] or q_feat[qi, i, 5] > 0.5:
                continue
            qv = float(q_feat[qi, i, 4])
            ws = math.sqrt(max(qv, 0.0))
            wq = ws * (0.2 + float(q_feat[qi, i, 8]))
            qn2 += wq * wq
            qn2_s += ws * ws
        if qn2 <= 1e-12 or rn2 <= 1e-12:
            continue
        denom = math.sqrt(qn2 * rn2)
        denom_s = math.sqrt(max(qn2_s * rn2_s, 1e-12))
        dc = float(delta_car[t])
        hc = bool(has_car[t])

        d_dir = 0.0
        d_nl = 0.0
        d_mod = 0.0
        d_sqrt_mod = 0.0
        sum_m_idf = 0.0
        unm_q_idf = 0.0
        unm_r_idf = 0.0
        r_hit = np.zeros(p, dtype=np.uint8)
        ppm_buf = np.empty(p, dtype=np.float64)
        lq_buf = np.empty(p, dtype=np.float64)
        lr_buf = np.empty(p, dtype=np.float64)
        n_m = 0

        for i in range(p):
            if not q_mask[qi, i] or q_feat[qi, i, 5] > 0.5:
                continue
            qm = float(q_mz[qi, i])
            qnl = float(q_nl[qi, i])
            qv = float(q_feat[qi, i, 4])
            qidf = max(float(q_feat[qi, i, 8]), float(q_feat[qi, i, 9]))
            wqs = math.sqrt(max(qv, 0.0))
            wq = wqs * (0.2 + float(q_feat[qi, i, 8]))
            tol = max(0.020, 20.0 * 1e-6 * max(qm, 100.0))
            b_dir = 0.0
            b_nl = 0.0
            b_mod = 0.0
            b_smod = 0.0
            best_j = -1
            best_err_ppm = 0.0
            for j in range(p):
                if not r_mask[ri, j] or r_feat[ri, j, 5] > 0.5:
                    continue
                rm = float(r_mz[ri, j])
                rnl = float(r_nl[ri, j])
                rv = float(r_feat[ri, j, 4])
                wrs = math.sqrt(max(rv, 0.0))
                wr = wrs * (0.2 + float(r_feat[ri, j, 8]))
                h_d = abs(qm - rm) <= tol
                h_n = abs(qnl - rnl) <= tol
                h_c = hc and (abs((qm - dc) - rm) <= tol)
                if h_d and wr > b_dir:
                    b_dir = wr
                if h_n and wr > b_nl:
                    b_nl = wr
                if (h_d or h_n or h_c) and wr > b_mod:
                    b_mod = wr
                    b_smod = wrs
                    best_j = j
                    den_m = max(qm, 100.0)
                    if h_d:
                        best_err_ppm = (qm - rm) / den_m * 1e6
                    elif h_c:
                        best_err_ppm = ((qm - dc) - rm) / den_m * 1e6
                    else:
                        best_err_ppm = (qnl - rnl) / den_m * 1e6
            d_dir += wq * b_dir
            d_nl += wq * b_nl
            d_mod += wq * b_mod
            d_sqrt_mod += wqs * b_smod
            if best_j >= 0:
                r_hit[best_j] = 1
                sum_m_idf += qidf
                ppm_buf[n_m] = best_err_ppm
                lq_buf[n_m] = math.log(max(qv, 1e-5))
                lr_buf[n_m] = math.log(max(float(r_feat[ri, best_j, 4]), 1e-5))
                n_m += 1
            elif qv >= 0.08:
                unm_q_idf += qv * qidf

        for j in range(p):
            if not r_mask[ri, j] or r_feat[ri, j, 5] > 0.5 or r_hit[j] != 0:
                continue
            rv = float(r_feat[ri, j, 4])
            if rv >= 0.08:
                ridf = max(float(r_feat[ri, j, 8]), float(r_feat[ri, j, 9]))
                unm_r_idf += rv * ridf

        out[t, 0] = np.float32(min(d_dir / denom, 1.0))
        out[t, 1] = np.float32(min(d_nl / denom, 1.0))
        out[t, 2] = np.float32(min(d_mod / denom, 1.0))

        # Systematic drift-corrected sub-ppm coherence + log-intensity correlation
        if n_m >= 1:
            # Insertion sort ppm_buf[:n_m] (n_m <= 64) for exact median & MAD
            for a_i in range(1, n_m):
                kv = ppm_buf[a_i]
                b_i = a_i - 1
                while b_i >= 0 and ppm_buf[b_i] > kv:
                    ppm_buf[b_i + 1] = ppm_buf[b_i]
                    b_i -= 1
                ppm_buf[b_i + 1] = kv
            med_ppm = ppm_buf[n_m // 2]
            out[t, 6] = np.float32(max(-2.0, min(2.0, med_ppm / 25.0)))
            if n_m >= 2:
                mad_buf = np.empty(n_m, dtype=np.float64)
                for a_i in range(n_m):
                    mad_buf[a_i] = abs(ppm_buf[a_i] - med_ppm)
                for a_i in range(1, n_m):
                    kv = mad_buf[a_i]
                    b_i = a_i - 1
                    while b_i >= 0 and mad_buf[b_i] > kv:
                        mad_buf[b_i + 1] = mad_buf[b_i]
                        b_i -= 1
                    mad_buf[b_i + 1] = kv
                mad_ppm = mad_buf[n_m // 2]
                out[t, 7] = np.float32(math.exp(-((mad_ppm / 3.0) ** 2)))
            else:
                out[t, 7] = np.float32(math.exp(-((abs(med_ppm) / 5.0) ** 2)))

            if n_m >= 3:
                mq = 0.0
                mr = 0.0
                for a_i in range(n_m):
                    mq += lq_buf[a_i]
                    mr += lr_buf[a_i]
                mq /= float(n_m)
                mr /= float(n_m)
                cov = 0.0
                vq = 0.0
                vr = 0.0
                for a_i in range(n_m):
                    dq = lq_buf[a_i] - mq
                    dr = lr_buf[a_i] - mr
                    cov += dq * dr
                    vq += dq * dq
                    vr += dr * dr
                if vq > 1e-9 and vr > 1e-9:
                    out[t, 8] = np.float32(max(-1.0, min(1.0, cov / math.sqrt(vq * vr))))

        out[t, 9] = np.float32(math.log1p(sum_m_idf))
        out[t, 10] = np.float32(math.log1p(unm_q_idf))
        out[t, 11] = np.float32(math.log1p(unm_r_idf))
        out[t, 12] = np.float32(min(d_sqrt_mod / denom_s, 1.0))
        out[t, 13] = np.float32(math.log1p(float(n_m)) / 4.0)
    return out


# ---------------------------------------------------------------------------
# 6. Neural Architecture: C1BagGraphMatcher (~4.3M params, < 1.0 GiB FP16)
# ---------------------------------------------------------------------------


@dataclass
class C1BagGraphConfig:
    d_model: int = 192
    n_heads: int = 6
    n_self_layers: int = 2
    n_cross_layers: int = 2
    n_comp_cross_layers: int = 2
    n_grid_layers: int = 2
    n_comp_layers: int = 2
    d_ff: int = 384
    dropout: float = 0.10
    p_max: int = DEFAULT_P_MAX_V4
    s_q_max: int = DEFAULT_S_Q_MAX
    s_r_max: int = DEFAULT_S_R_MAX
    scan_peak_dim: int = SCAN_PEAK_DIM
    scan_ctx_dim: int = SCAN_CTX_DIM
    pair_bias_dim: int = PAIR_BIAS_DIM_V4
    pair_ctx_dim: int = PAIR_CTX_DIM_V4
    comp_peak_dim: int = COMP_PEAK_DIM
    comp_bias_dim: int = COMP_BIAS_DIM
    mol_feat_dim: int = MOL_FEAT_DIM
    graph_verif_dim: int = GRAPH_VERIF_DIM
    grid_stat_dim: int = GRID_STAT_DIM
    comp_rel_dim: int = COMP_REL_DIM
    n_grid_seeds: int = 2
    suppress_only: bool = True
    idf_n_bins: int = IDF_N_BINS
    idf_bin_da: float = IDF_BIN_DA
    arch_version: int = 4

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> C1BagGraphConfig:
        d = dict(data)
        d.setdefault("suppress_only", True)
        d.setdefault("comp_rel_dim", COMP_REL_DIM)
        d.setdefault("arch_version", 4)
        return cls(**d)

    @classmethod
    def v6(cls, **overrides: Any) -> C1BagGraphConfig:
        """Factory for C1 Matcher v6 (root-cause upgrade: s_r=12, base-peak-invariant, sub-ppm coherence, Bayes comp)."""
        base: dict[str, Any] = {
            "d_model": 256,
            "n_heads": 8,
            "n_self_layers": 2,
            "n_cross_layers": 2,
            "n_comp_cross_layers": 2,
            "n_grid_layers": 2,
            "n_comp_layers": 2,
            "d_ff": 512,
            "dropout": 0.10,
            "p_max": DEFAULT_P_MAX_V4,
            "s_q_max": DEFAULT_S_Q_MAX,
            "s_r_max": DEFAULT_S_R_MAX_V6,
            "scan_peak_dim": SCAN_PEAK_DIM_V6,
            "scan_ctx_dim": SCAN_CTX_DIM,
            "pair_bias_dim": PAIR_BIAS_DIM_V4,
            "pair_ctx_dim": PAIR_CTX_DIM_V6,
            "comp_peak_dim": COMP_PEAK_DIM_V6,
            "comp_bias_dim": COMP_BIAS_DIM,
            "mol_feat_dim": MOL_FEAT_DIM,
            "graph_verif_dim": GRAPH_VERIF_DIM,
            "grid_stat_dim": GRID_STAT_DIM_V6,
            "comp_rel_dim": COMP_REL_DIM_V6,
            "n_grid_seeds": 2,
            "suppress_only": True,
            "idf_n_bins": IDF_N_BINS,
            "idf_bin_da": IDF_BIN_DA,
            "arch_version": 6,
        }
        base.update(overrides)
        return cls(**base)


def _compute_pairwise_mass_features_v4(
    q_mz: torch.Tensor,
    q_nl: torch.Tensor,
    r_mz: torch.Tensor,
    r_nl: torch.Tensor,
    delta_carrier: torch.Tensor,
    has_carrier: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """18-dim pairwise `(Delta_mz, Delta_nl, Delta_carrier, ±H)` features for `Q->R` and `R->Q`."""
    with torch.no_grad():
        qm = q_mz.float().unsqueeze(2)
        rm = r_mz.float().unsqueeze(1)
        qnl = q_nl.float().unsqueeze(2)
        rnl = r_nl.float().unsqueeze(1)

        diff_mz = qm - rm
        abs_mz = diff_mz.abs()
        denom = torch.maximum(qm, rm).clamp_min(100.0)
        ppm_mz = abs_mz / denom * 1e6
        drift_mz = (diff_mz / 0.030).clamp(-1.0, 1.0) * (abs_mz < 0.035).float()

        diff_nl = qnl - rnl
        abs_nl = diff_nl.abs()
        ppm_nl = abs_nl / denom * 1e6
        drift_nl = (diff_nl / 0.030).clamp(-1.0, 1.0) * (abs_nl < 0.035).float()

        dc = delta_carrier.float().view(-1, 1, 1)
        hc = has_carrier.float().view(-1, 1, 1)
        abs_car = (diff_mz - dc).abs()

        # ±1H radical/H-transfer shifts (key for cross-polarity & odd-electron matching)
        abs_h_mz = (abs_mz - H_MASS).abs()
        abs_h_nl = (abs_nl - H_MASS).abs()

        dt = out_dtype if out_dtype is not None else torch.float32
        f_mz_4 = torch.exp(-(abs_mz * (1.0 / 0.004)).pow(2)).to(dt)
        f_mz_12 = torch.exp(-(abs_mz * (1.0 / 0.012)).pow(2)).to(dt)
        f_mz_30 = torch.exp(-(abs_mz * (1.0 / 0.030)).pow(2)).to(dt)
        f_mz_ppm5 = torch.exp(-(ppm_mz * (1.0 / 5.0)).pow(2)).to(dt)
        f_mz_ppm15 = torch.exp(-(ppm_mz * (1.0 / 15.0)).pow(2)).to(dt)
        f_mz_log = (torch.log1p(abs_mz * 50.0) * 0.1).to(dt)
        d_mz = drift_mz.to(dt)

        f_nl_4 = torch.exp(-(abs_nl * (1.0 / 0.004)).pow(2)).to(dt)
        f_nl_12 = torch.exp(-(abs_nl * (1.0 / 0.012)).pow(2)).to(dt)
        f_nl_30 = torch.exp(-(abs_nl * (1.0 / 0.030)).pow(2)).to(dt)
        f_nl_ppm5 = torch.exp(-(ppm_nl * (1.0 / 5.0)).pow(2)).to(dt)
        f_nl_ppm15 = torch.exp(-(ppm_nl * (1.0 / 15.0)).pow(2)).to(dt)
        f_nl_log = (torch.log1p(abs_nl * 50.0) * 0.1).to(dt)
        d_nl = drift_nl.to(dt)

        f_car_15 = (torch.exp(-(abs_car * (1.0 / 0.015)).pow(2)) * hc).to(dt)
        f_car_35 = (torch.exp(-(abs_car * (1.0 / 0.035)).pow(2)) * hc).to(dt)
        f_hmz = torch.exp(-(abs_h_mz * (1.0 / 0.012)).pow(2)).to(dt)
        f_hnl = torch.exp(-(abs_h_nl * (1.0 / 0.012)).pow(2)).to(dt)

        feat_qr = torch.stack(
            [
                f_mz_4, f_mz_12, f_mz_30, f_mz_ppm5, f_mz_ppm15, d_mz, f_mz_log,
                f_nl_4, f_nl_12, f_nl_30, f_nl_ppm5, f_nl_ppm15, d_nl, f_nl_log,
                f_car_15, f_car_35, f_hmz, f_hnl,
            ],
            dim=-1,
        )
        feat_rq = torch.stack(
            [
                f_mz_4, f_mz_12, f_mz_30, f_mz_ppm5, f_mz_ppm15, -d_mz, f_mz_log,
                f_nl_4, f_nl_12, f_nl_30, f_nl_ppm5, f_nl_ppm15, -d_nl, f_nl_log,
                f_car_15, f_car_35, f_hmz, f_hnl,
            ],
            dim=-1,
        ).transpose(1, 2).contiguous()
    return feat_qr, feat_rq


def _compute_composite_pair_bias_features(
    q_mz: torch.Tensor,
    q_mz_eq: torch.Tensor,
    q_nl: torch.Tensor,
    q_cfeat: torch.Tensor,
    r_mz: torch.Tensor,
    r_mz_eq: torch.Tensor,
    r_nl: torch.Tensor,
    r_cfeat: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """16-dim bag-composite pairwise bias including proton-equivalent m/z, NL, graph-1cut/2cut & IDF agreement."""
    with torch.no_grad():
        qm = q_mz.float().unsqueeze(2)
        rm = r_mz.float().unsqueeze(1)
        qme = q_mz_eq.float().unsqueeze(2)
        rme = r_mz_eq.float().unsqueeze(1)
        qnl = q_nl.float().unsqueeze(2)
        rnl = r_nl.float().unsqueeze(1)

        abs_mz = (qm - rm).abs()
        abs_me = (qme - rme).abs()
        abs_nl = (qnl - rnl).abs()
        denom = torch.maximum(qm, rm).clamp_min(100.0)
        ppm_me = abs_me / denom * 1e6
        ppm_nl = abs_nl / denom * 1e6

        f_mz_10 = torch.exp(-(abs_mz * (1.0 / 0.010)).pow(2))
        f_mz_25 = torch.exp(-(abs_mz * (1.0 / 0.025)).pow(2))
        f_me_10 = torch.exp(-(abs_me * (1.0 / 0.010)).pow(2))
        f_me_25 = torch.exp(-(abs_me * (1.0 / 0.025)).pow(2))
        f_me_ppm = torch.exp(-(ppm_me * (1.0 / 15.0)).pow(2))
        f_nl_10 = torch.exp(-(abs_nl * (1.0 / 0.010)).pow(2))
        f_nl_25 = torch.exp(-(abs_nl * (1.0 / 0.025)).pow(2))
        f_nl_ppm = torch.exp(-(ppm_nl * (1.0 / 15.0)).pow(2))
        f_hmz = torch.exp(-((abs_me - H_MASS).abs() * (1.0 / 0.012)).pow(2))
        f_hnl = torch.exp(-((abs_nl - H_MASS).abs() * (1.0 / 0.012)).pow(2))

        any_match = torch.maximum(torch.maximum(f_mz_25, f_me_25), f_nl_25)

        # Graph-fragment & IDF & cross-scan reproducibility joint evidence on matched pairs
        d_cf = q_cfeat.shape[-1]
        g_off = d_cf - 5
        rep_off = d_cf - 9
        qg1 = q_cfeat[..., g_off].float().unsqueeze(2)
        rg1 = r_cfeat[..., g_off].float().unsqueeze(1)
        qg2 = q_cfeat[..., g_off + 1].float().unsqueeze(2)
        rg2 = r_cfeat[..., g_off + 1].float().unsqueeze(1)
        qidf = torch.maximum(q_cfeat[..., 8].float(), q_cfeat[..., 9].float()).unsqueeze(2)
        ridf = torch.maximum(r_cfeat[..., 8].float(), r_cfeat[..., 9].float()).unsqueeze(1)
        qrep = torch.maximum(q_cfeat[..., rep_off].float(), q_cfeat[..., rep_off + 1].float()).unsqueeze(2)
        rrep = torch.maximum(r_cfeat[..., rep_off].float(), r_cfeat[..., rep_off + 1].float()).unsqueeze(1)

        f_g1_match = any_match * qg1 * rg1
        f_g2_match = any_match * qg2 * rg2
        f_idf_match = any_match * torch.minimum(qidf, ridf)
        f_rep_match = any_match * torch.minimum(qrep, rrep)
        f_log_me = torch.log1p(abs_me * 50.0) * 0.1
        f_log_nl = torch.log1p(abs_nl * 50.0) * 0.1

        dt = out_dtype if out_dtype is not None else torch.float32
        feat_qr = torch.stack(
            [
                f_mz_10, f_mz_25, f_me_10, f_me_25, f_me_ppm,
                f_nl_10, f_nl_25, f_nl_ppm, f_hmz, f_hnl,
                f_g1_match, f_g2_match, f_idf_match, f_rep_match,
                f_log_me, f_log_nl,
            ],
            dim=-1,
        ).to(dt)
        feat_rq = feat_qr.transpose(1, 2).contiguous()
    return feat_qr, feat_rq


class _AxialGridLayer(nn.Module):
    """2D Axial Attention over `(B, S_q, S_r, d)` scan-pair grid (strictly permutation-equivariant in Q & R)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout_p = float(dropout)

        self.ln_row = nn.LayerNorm(d_model)
        self.row_qkv = nn.Linear(d_model, 3 * d_model)
        self.row_o = nn.Linear(d_model, d_model)

        self.ln_col = nn.LayerNorm(d_model)
        self.col_qkv = nn.Linear(d_model, 3 * d_model)
        self.col_o = nn.Linear(d_model, d_model)

        self.drop = nn.Dropout(dropout)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def _axis_attn(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        ln: nn.LayerNorm,
        qkv_proj: nn.Linear,
        o_proj: nn.Linear,
    ) -> torch.Tensor:
        # x: (N_lines, L, d), valid: (N_lines, L) bool
        nl, seq_len, _ = x.shape
        has_any = valid.any(dim=-1, keepdim=True)
        safe = valid.clone()
        safe[:, 0] = safe[:, 0] | (~has_any[:, 0])

        h = ln(x)
        qkv = qkv_proj(h).view(nl, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        bias = torch.zeros((nl, 1, 1, seq_len), dtype=q.dtype, device=x.device)
        bias = bias.masked_fill(~safe[:, None, None, :], -1e4)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(nl, seq_len, self.d_model)
        return self.drop(o_proj(out)) * valid.unsqueeze(-1).to(x.dtype)

    def forward(self, g: torch.Tensor, g_mask: torch.Tensor) -> torch.Tensor:
        # g: (B, Sq, Sr, d), g_mask: (B, Sq, Sr) bool
        b, sq, sr, d = g.shape
        # Row attention (along Sr for each query scan)
        row_delta = self._axis_attn(
            g.reshape(b * sq, sr, d), g_mask.reshape(b * sq, sr), self.ln_row, self.row_qkv, self.row_o
        ).reshape(b, sq, sr, d)
        g = g + row_delta

        # Col attention (along Sq for each reference scan)
        g_t = g.transpose(1, 2).contiguous()
        m_t = g_mask.transpose(1, 2).contiguous()
        col_delta = self._axis_attn(
            g_t.reshape(b * sr, sq, d), m_t.reshape(b * sr, sq), self.ln_col, self.col_qkv, self.col_o
        ).reshape(b, sr, sq, d).transpose(1, 2).contiguous()
        g = g + col_delta

        g = g + self.ff(self.ln_ff(g))
        return g * g_mask.unsqueeze(-1).to(g.dtype)


class C1BagGraphMatcher(nn.Module):
    """Multi-Scan Bag-to-Bag + Zero-RDKit Graph-Fragment Cross-Encoder (`C1PeakFormer v4`)."""

    def __init__(self, cfg: C1BagGraphConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or C1BagGraphConfig()
        d = self.cfg.d_model

        # Stage 0: Unique Scan Encoder (peaks + IDF + scan_ctx, 2-layer SDPA self-attention)
        self.peak_proj = nn.Sequential(
            nn.Linear(self.cfg.scan_peak_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.scan_ctx_proj = nn.Sequential(
            nn.Linear(self.cfg.scan_ctx_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.self_blocks = nn.ModuleList(
            [
                _SDPASelfAttnBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_self_layers)
            ]
        )
        self.scan_pma = _PMA(d, self.cfg.n_heads, n_seeds=1, dropout=self.cfg.dropout)

        # Stage 1A: Deduplicated Scan-Pair Bi-Directional Peak-Set Cross-Attention
        self.bias_mlp = nn.Sequential(
            nn.Linear(self.cfg.pair_bias_dim, 48),
            nn.GELU(),
            nn.Linear(48, self.cfg.n_heads),
        )
        self.cross_layers = nn.ModuleList(
            [
                _BiCrossAttnLayer(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_cross_layers)
            ]
        )
        self.peak_pma = _PMA(d, self.cfg.n_heads, n_seeds=1, dropout=self.cfg.dropout)
        self.ctx_proj = nn.Sequential(
            nn.Linear(self.cfg.pair_ctx_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.pair_fuse = nn.Sequential(
            nn.Linear(4 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        self.pair_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Stage 1B: Bag-Composite Peak + Zero-RDKit Graph-Fragment Cross-Attention
        self.comp_peak_proj = nn.Sequential(
            nn.Linear(self.cfg.comp_peak_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.comp_bias_mlp = nn.Sequential(
            nn.Linear(self.cfg.comp_bias_dim, 48),
            nn.GELU(),
            nn.Linear(48, self.cfg.n_heads),
        )
        self.comp_cross_layers = nn.ModuleList(
            [
                _BiCrossAttnLayer(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_comp_cross_layers)
            ]
        )
        self.comp_peak_pma = _PMA(d, self.cfg.n_heads, n_seeds=1, dropout=self.cfg.dropout)
        self.mol_graph_proj = nn.Sequential(
            nn.Linear(self.cfg.mol_feat_dim + self.cfg.graph_verif_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.comp_bag_fuse = nn.Sequential(
            nn.Linear(4 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        self.comp_bag_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Stage 2: 2D Axial (S_q x S_r) Scan-Pair Grid Transformer + Bag-Graph Fusion
        self.grid_scan_fuse = nn.Linear(3 * d + 2, d)
        self.grid_layers = nn.ModuleList(
            [
                _AxialGridLayer(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_grid_layers)
            ]
        )
        self.grid_pma = _PMA(d, self.cfg.n_heads, n_seeds=self.cfg.n_grid_seeds, dropout=self.cfg.dropout)
        bag_in_dim = self.cfg.n_grid_seeds * d + d + d + self.cfg.grid_stat_dim
        self.bag_proj = nn.Sequential(
            nn.LayerNorm(bag_in_dim),
            nn.Linear(bag_in_dim, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
        )
        self.marg_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.pair_logit_scale = nn.Parameter(torch.tensor(0.4))
        self.comp_bag_scale = nn.Parameter(torch.tensor(0.3))

        # Stage 3: Within-Bag Competitive Set Self-Attention (2 layers, suppress_only=True)
        self.comp_in_proj = nn.Linear(self.cfg.comp_rel_dim, d)
        self.comp_blocks = nn.ModuleList(
            [
                _SDPASelfAttnBlock(d, self.cfg.n_heads, self.cfg.d_ff, self.cfg.dropout)
                for _ in range(self.cfg.n_comp_layers)
            ]
        )
        self.comp_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.null_logit = nn.Parameter(torch.tensor(0.0))

        # Self-contained calibration & V4+H2-clean empirical IDF buffers
        self.register_buffer("cal_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("mz_idf", torch.full((self.cfg.idf_n_bins,), 0.5, dtype=torch.float32))
        self.register_buffer("nl_idf", torch.full((self.cfg.idf_n_bins,), 0.5, dtype=torch.float32))

    def set_idf_tables(self, mz_idf: np.ndarray, nl_idf: np.ndarray) -> None:
        with torch.no_grad():
            self.mz_idf.copy_(torch.from_numpy(np.asarray(mz_idf, dtype=np.float32)))
            self.nl_idf.copy_(torch.from_numpy(np.asarray(nl_idf, dtype=np.float32)))

    def calibrated_logit(self, logit: torch.Tensor) -> torch.Tensor:
        cal = (logit.float() + self.cal_bias) / self.cal_temp.clamp_min(0.05)
        return torch.where(logit <= ZERO_MATCH_FLOOR + 1e-3, torch.full_like(cal, ZERO_MATCH_FLOOR), cal)

    def calibrated_prob(self, logit: torch.Tensor) -> torch.Tensor:
        cal = self.calibrated_logit(logit)
        prob = torch.sigmoid(cal.clamp(-30.0, 30.0))
        return torch.where(logit <= ZERO_MATCH_FLOOR + 1e-3, torch.zeros_like(prob), prob)

    def encode_scans(
        self,
        peak_feat: torch.Tensor,
        peak_mask: torch.Tensor,
        scan_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode unique scans `(N_s, P, 10)` + `scan_ctx (N_s, 12)` -> `(H_scan (N_s, P, d), z_scan (N_s, d))`."""
        ctx_h = self.scan_ctx_proj(scan_ctx.to(peak_feat.dtype)).unsqueeze(1)
        h = (self.peak_proj(peak_feat) + ctx_h) * peak_mask.unsqueeze(-1).to(peak_feat.dtype)
        has_any = peak_mask.any(dim=-1, keepdim=True)
        safe_mask = peak_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_any[:, 0])
        for blk in self.self_blocks:
            h = blk(h, safe_mask)
        h = h * peak_mask.unsqueeze(-1).to(h.dtype)
        z, _ = self.scan_pma(h, peak_mask)
        z = z[:, 0] * has_any.to(h.dtype)
        return h, z

    def encode_scan_pairs(
        self,
        q_emb: torch.Tensor,
        q_mz: torch.Tensor,
        q_nl: torch.Tensor,
        q_mask: torch.Tensor,
        r_emb: torch.Tensor,
        r_mz: torch.Tensor,
        r_nl: torch.Tensor,
        r_mask: torch.Tensor,
        delta_carrier: torch.Tensor,
        has_carrier: torch.Tensor,
        pair_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Symmetric Bi-Directional Peak-Set Cross-Attention over `(Q_peaks, R_peaks)` -> `(pair_emb, pair_logit)`."""
        dtype = q_emb.dtype
        feat_qr, feat_rq = _compute_pairwise_mass_features_v4(
            q_mz, q_nl, r_mz, r_nl, delta_carrier, has_carrier, out_dtype=dtype
        )
        bias_qr = self.bias_mlp(feat_qr).permute(0, 3, 1, 2).contiguous()
        bias_rq = self.bias_mlp(feat_rq).permute(0, 3, 1, 2).contiguous()

        r_has = r_mask.any(dim=-1, keepdim=True)
        r_safe = r_mask.clone()
        r_safe[:, 0] = r_safe[:, 0] | (~r_has[:, 0])
        q_has = q_mask.any(dim=-1, keepdim=True)
        q_safe = q_mask.clone()
        q_safe[:, 0] = q_safe[:, 0] | (~q_has[:, 0])

        bias_qr = bias_qr.masked_fill(~r_safe[:, None, None, :], -1e4)
        bias_rq = bias_rq.masked_fill(~q_safe[:, None, None, :], -1e4)

        hq = q_emb
        hr = r_emb
        for layer in self.cross_layers:
            hq, hr = layer(hq, hr, q_mask, r_mask, bias_qr, bias_rq)

        uq, _ = self.peak_pma(hq, q_mask)
        ur, _ = self.peak_pma(hr, r_mask)
        uq = uq[:, 0]
        ur = ur[:, 0]

        u_sym = 0.5 * (uq + ur)
        u_diff = (uq - ur).abs()
        u_prod = uq * ur
        u_ctx = self.ctx_proj(pair_ctx.to(dtype))

        pair_emb = self.pair_fuse(torch.cat([u_sym, u_diff, u_prod, u_ctx], dim=-1))
        pair_logit = self.pair_head(pair_emb).squeeze(-1)
        return pair_emb, pair_logit

    def encode_bag_composite(
        self,
        q_cfeat: torch.Tensor,
        q_cmz: torch.Tensor,
        q_cmz_eq: torch.Tensor,
        q_cnl: torch.Tensor,
        q_cmask: torch.Tensor,
        r_cfeat: torch.Tensor,
        r_cmz: torch.Tensor,
        r_cmz_eq: torch.Tensor,
        r_cnl: torch.Tensor,
        r_cmask: torch.Tensor,
        mol_feat: torch.Tensor,
        verif_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bag-Composite Peak + Zero-RDKit Graph-Fragment Cross-Attention -> `(comp_bag_emb, comp_bag_logit, g_emb)`."""
        hq = self.comp_peak_proj(q_cfeat) * q_cmask.unsqueeze(-1).to(q_cfeat.dtype)
        hr = self.comp_peak_proj(r_cfeat) * r_cmask.unsqueeze(-1).to(r_cfeat.dtype)
        dtype = hq.dtype

        feat_qr, feat_rq = _compute_composite_pair_bias_features(
            q_cmz, q_cmz_eq, q_cnl, q_cfeat, r_cmz, r_cmz_eq, r_cnl, r_cfeat, out_dtype=dtype
        )
        bias_qr = self.comp_bias_mlp(feat_qr).permute(0, 3, 1, 2).contiguous()
        bias_rq = self.comp_bias_mlp(feat_rq).permute(0, 3, 1, 2).contiguous()

        r_has = r_cmask.any(dim=-1, keepdim=True)
        r_safe = r_cmask.clone()
        r_safe[:, 0] = r_safe[:, 0] | (~r_has[:, 0])
        q_has = q_cmask.any(dim=-1, keepdim=True)
        q_safe = q_cmask.clone()
        q_safe[:, 0] = q_safe[:, 0] | (~q_has[:, 0])

        bias_qr = bias_qr.masked_fill(~r_safe[:, None, None, :], -1e4)
        bias_rq = bias_rq.masked_fill(~q_safe[:, None, None, :], -1e4)

        for layer in self.comp_cross_layers:
            hq, hr = layer(hq, hr, q_cmask, r_cmask, bias_qr, bias_rq)

        uq, _ = self.comp_peak_pma(hq, q_cmask)
        ur, _ = self.comp_peak_pma(hr, r_cmask)
        uq = uq[:, 0]
        ur = ur[:, 0]

        g_emb = self.mol_graph_proj(torch.cat([mol_feat.to(dtype), verif_feat.to(dtype)], dim=-1))
        comp_bag_emb = self.comp_bag_fuse(torch.cat([0.5 * (uq + ur), (uq - ur).abs(), uq * ur, g_emb], dim=-1))
        comp_bag_logit = self.comp_bag_head(comp_bag_emb).squeeze(-1)
        return comp_bag_emb, comp_bag_logit, g_emb

    def pool_scan_grid(
        self,
        grid_emb: torch.Tensor,           # (B_c, Sq, Sr, d)
        grid_logit: torch.Tensor,         # (B_c, Sq, Sr)
        grid_mask: torch.Tensor,          # (B_c, Sq, Sr) bool
        q_scan_emb: torch.Tensor,         # (B_c, Sq, d)
        r_scan_emb: torch.Tensor,         # (B_c, Sr, d)
        same_pol_grid: torch.Tensor,      # (B_c, Sq, Sr) bool
        same_add_grid: torch.Tensor,      # (B_c, Sq, Sr) bool
        comp_bag_emb: torch.Tensor,       # (B_c, d)
        comp_bag_logit: torch.Tensor,     # (B_c,)
        g_emb: torch.Tensor,              # (B_c, d)
        compat_pol_mf: torch.Tensor,      # (B_c,)
        compat_add_mf: torch.Tensor,      # (B_c,)
        compat_ce_mf: torch.Tensor,       # (B_c,)
        has_any_peak_match: torch.Tensor, # (B_c,) bool
        extra_grid_stats: torch.Tensor | None = None,  # (B_c, 6) for v6
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """2D Axial Scan-Grid Transformer + Bag-Composite Graph Fusion -> `(cand_emb, marg_logit, max_pair_logit)`."""
        b, sq, sr, d = grid_emb.shape
        dtype = grid_emb.dtype

        q_exp = q_scan_emb.unsqueeze(2).expand(b, sq, sr, d)
        r_exp = r_scan_emb.unsqueeze(1).expand(b, sq, sr, d)
        sp_f = same_pol_grid.to(dtype).unsqueeze(-1)
        sa_f = same_add_grid.to(dtype).unsqueeze(-1)

        g = self.grid_scan_fuse(torch.cat([grid_emb, q_exp, r_exp, sp_f, sa_f], dim=-1))
        g = g * grid_mask.unsqueeze(-1).to(dtype)
        for layer in self.grid_layers:
            g = layer(g, grid_mask)

        flat_g = g.reshape(b, sq * sr, d)
        flat_m = grid_mask.reshape(b, sq * sr)
        flat_l = grid_logit.reshape(b, sq * sr)
        flat_sp = same_pol_grid.reshape(b, sq * sr)
        flat_sa = same_add_grid.reshape(b, sq * sr)

        pooled, weights = self.grid_pma(flat_g, flat_m)

        # Compatible & multi-mode grid statistics (strictly permutation-invariant and count-invariant!)
        cm = flat_m & flat_sp
        has_sp = cm.any(dim=-1, keepdim=True)
        compat_m = torch.where(has_sp, cm, flat_m)
        compat_f = compat_m.to(flat_l.dtype)
        compat_cnt = compat_f.sum(dim=-1).clamp_min(1.0)

        w_avg = weights.float().mean(dim=1) * flat_m.float()
        w_denom = w_avg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn_logit = ((w_avg / w_denom) * flat_l.float()).sum(dim=-1).to(flat_l.dtype)

        compat_mean = (flat_l * compat_f).sum(dim=-1) / compat_cnt
        compat_consist = (
            (torch.sigmoid(flat_l.float().clamp(-20.0, 20.0)) * compat_m.float()).sum(dim=-1)
            / compat_cnt.float()
        ).to(flat_l.dtype)

        neg_fill = torch.full_like(flat_l, ZERO_MATCH_FLOOR)
        max_logit = torch.where(flat_m, flat_l, neg_fill).max(dim=-1).values

        # Cross-adduct & cross-polarity best evidence + multi-mode agreement indicator
        xadd_m = flat_m & flat_sp & (~flat_sa)
        xpol_m = flat_m & (~flat_sp)
        has_xadd = xadd_m.any(dim=-1)
        has_xpol = xpol_m.any(dim=-1)
        xadd_max = torch.where(has_xadd, torch.where(xadd_m, flat_l, neg_fill).max(dim=-1).values, compat_mean)
        xpol_max = torch.where(has_xpol, torch.where(xpol_m, flat_l, neg_fill).max(dim=-1).values, compat_mean)
        # Multi-scan query coverage: fraction of active query scans that have at least one matching ref scan (logit > 0)
        q_active = grid_mask.any(dim=-1)  # (B, Sq)
        q_row_max = torch.where(grid_mask, grid_logit, torch.full_like(grid_logit, ZERO_MATCH_FLOOR)).max(dim=-1).values
        q_row_prob = torch.sigmoid(q_row_max.float().clamp(-20.0, 20.0)) * q_active.float()
        q_cov_prob = (q_row_prob.sum(dim=-1) / q_active.float().sum(dim=-1).clamp_min(1.0)).to(flat_l.dtype)

        stats = torch.stack(
            [
                attn_logit,
                max_logit - attn_logit,
                compat_mean,
                max_logit - compat_mean,
                compat_consist,
                compat_pol_mf.to(flat_l.dtype),
                compat_add_mf.to(flat_l.dtype),
                compat_ce_mf.to(flat_l.dtype),
                xadd_max - compat_mean,
                xpol_max - compat_mean,
                q_cov_prob,
                comp_bag_logit.to(flat_l.dtype) - attn_logit,
            ],
            dim=-1,
        )
        if self.cfg.grid_stat_dim > 12:
            n_ex = self.cfg.grid_stat_dim - 12
            if extra_grid_stats is not None:
                ex_s = extra_grid_stats.to(flat_l.dtype)
            else:
                ex_s = torch.zeros((b, n_ex), dtype=flat_l.dtype, device=stats.device)
            stats = torch.cat([stats, ex_s], dim=-1)

        bag_in = torch.cat([pooled.reshape(b, -1), comp_bag_emb, g_emb, stats.to(dtype)], dim=-1)
        cand_emb = self.bag_proj(bag_in)
        marg_logit = (
            self.marg_head(cand_emb).squeeze(-1)
            + self.pair_logit_scale * attn_logit
            + self.comp_bag_scale * comp_bag_logit.to(flat_l.dtype)
        )

        valid_bag = flat_m.any(dim=-1) & has_any_peak_match
        floor = torch.full_like(marg_logit, ZERO_MATCH_FLOOR)
        marg_logit = torch.where(valid_bag, marg_logit, floor)
        max_logit = torch.where(valid_bag, max_logit, floor)
        cand_emb = cand_emb * valid_bag.unsqueeze(-1).to(cand_emb.dtype)
        return cand_emb, marg_logit, max_logit

    def compete_query_bags(
        self,
        cand_emb: torch.Tensor,
        marg_logit: torch.Tensor,
        max_pair_logit: torch.Tensor,
        comp_bag_logit: torch.Tensor,
        q_1cut_frac: torch.Tensor,
        cand_mask: torch.Tensor,
        has_any_peak_match: torch.Tensor | None = None,
        extra_comp_feats: torch.Tensor | None = None,  # (B_q, C, 3): [best_idf_cos, min_unm_q_idf, log1p_max_nm]
    ) -> torch.Tensor:
        """2-layer permutation-equivariant competitive suppression over `(B_q, C, d)` candidates."""
        bq, c_max, _ = cand_emb.shape
        active = cand_mask if has_any_peak_match is None else (cand_mask & has_any_peak_match)
        dtype = cand_emb.dtype

        n_active = active.sum(dim=-1, keepdim=True)
        is_sole = (n_active <= 1).to(dtype).expand(bq, c_max)

        neg_inf = torch.full_like(marg_logit, -1e4)
        act_marg = torch.where(active, marg_logit, neg_inf)
        act_g1 = torch.where(active, q_1cut_frac.to(marg_logit.dtype), neg_inf)
        if c_max >= 2:
            top2_val, top2_idx = torch.topk(act_marg, k=2, dim=-1)
            is_top1 = torch.arange(c_max, device=cand_emb.device).unsqueeze(0) == top2_idx[:, 0:1]
            other_max = torch.where(is_top1, top2_val[:, 1:2], top2_val[:, 0:1])

            g2_val, g2_idx = torch.topk(act_g1, k=2, dim=-1)
            g_top1 = torch.arange(c_max, device=cand_emb.device).unsqueeze(0) == g2_idx[:, 0:1]
            other_g1 = torch.where(g_top1, g2_val[:, 1:2], g2_val[:, 0:1])
        else:
            other_max = torch.zeros_like(marg_logit)
            other_g1 = torch.zeros_like(marg_logit)

        margin = torch.where(n_active > 1, marg_logit - other_max, torch.zeros_like(marg_logit))
        g1_margin = torch.where(n_active > 1, q_1cut_frac.to(marg_logit.dtype) - other_g1, torch.zeros_like(marg_logit))

        rel_list = [
            marg_logit.clamp(-15.0, 15.0) * 0.2,
            margin.clamp(-15.0, 15.0) * 0.2,
            max_pair_logit.clamp(-15.0, 15.0) * 0.2,
            comp_bag_logit.clamp(-15.0, 15.0) * 0.2,
            g1_margin.clamp(-1.0, 1.0),
            is_sole,
        ]
        if self.cfg.comp_rel_dim > 6:
            # Exact Bayes log-sum-exp of OTHER active candidates' marginal logits
            eye_c = torch.eye(c_max, device=cand_emb.device, dtype=torch.bool).unsqueeze(0)
            other_act = active.unsqueeze(1) & (~eye_c)
            other_l = marg_logit.float().unsqueeze(1).expand(bq, c_max, c_max)
            other_l = torch.where(other_act, other_l, torch.full_like(other_l, -1e4))
            has_other_c = other_act.any(dim=-1)
            lse_other = torch.where(
                has_other_c, torch.logsumexp(other_l, dim=-1), torch.zeros_like(marg_logit.float())
            ).to(marg_logit.dtype)
            if extra_comp_feats is not None:
                ex_c = extra_comp_feats.to(marg_logit.dtype)
                idf_c = ex_c[..., 0]
                unm_q = ex_c[..., 1]
                log_nm = ex_c[..., 2]
            else:
                idf_c = torch.zeros_like(marg_logit)
                unm_q = torch.zeros_like(marg_logit)
                log_nm = torch.zeros_like(marg_logit)

            if c_max >= 2:
                act_idf = torch.where(active, idf_c, neg_inf)
                i2_val, i2_idx = torch.topk(act_idf, k=2, dim=-1)
                i_top1 = torch.arange(c_max, device=cand_emb.device).unsqueeze(0) == i2_idx[:, 0:1]
                other_idf = torch.where(i_top1, i2_val[:, 1:2], i2_val[:, 0:1])
                idf_margin = torch.where(n_active > 1, idf_c - other_idf, torch.zeros_like(idf_c))

                # Lower unm_q is better; compute best rival's unm_q minus self unm_q
                pos_inf = torch.full_like(unm_q, 1e4)
                act_unm = torch.where(active, unm_q, pos_inf)
                u2_val, u2_idx = torch.topk(-act_unm, k=2, dim=-1)
                u_top1 = torch.arange(c_max, device=cand_emb.device).unsqueeze(0) == u2_idx[:, 0:1]
                other_unm = -torch.where(u_top1, u2_val[:, 1:2], u2_val[:, 0:1])
                unm_margin = torch.where(n_active > 1, other_unm - unm_q, torch.zeros_like(unm_q))
            else:
                idf_margin = torch.zeros_like(idf_c)
                unm_margin = torch.zeros_like(unm_q)

            rel_list.extend(
                [
                    (marg_logit - lse_other).clamp(-15.0, 15.0) * 0.2,
                    idf_margin.clamp(-1.0, 1.0),
                    unm_margin.clamp(-2.0, 2.0),
                    log_nm.clamp(0.0, 2.0),
                ]
            )

        rel_feats = torch.stack(rel_list, dim=-1).to(dtype)

        h = (cand_emb + self.comp_in_proj(rel_feats)) * active.unsqueeze(-1).to(dtype)
        has_any = active.any(dim=-1, keepdim=True)
        safe_active = active.clone()
        safe_active[:, 0] = safe_active[:, 0] | (~has_any[:, 0])

        for blk in self.comp_blocks:
            h = blk(h, safe_active)
        delta_comp = self.comp_head(h).squeeze(-1)

        if self.cfg.suppress_only:
            has_other = (n_active > 1).to(marg_logit.dtype)
            suppression = F.softplus(delta_comp.float()).to(marg_logit.dtype)
            comp_logit = marg_logit - has_other * suppression
        else:
            comp_logit = marg_logit + delta_comp

        floor = torch.full_like(comp_logit, ZERO_MATCH_FLOOR)
        return torch.where(active, comp_logit, floor)


# ---------------------------------------------------------------------------
# 7. Drop-In T4-Safe FP16 Live Scorer (`score_candidate_pairs_bag_graph`)
# ---------------------------------------------------------------------------


def _resolve_candidate_mol_table(
    cand_keys: list[str],
    ref_structures: pl.DataFrame | None,
    mol_store: Any | None,
    mol_cache_obj: Any | None = None,
    key_to_mol_row: dict[str, int] | None = None,
) -> tuple[MolGraphFragTable, np.ndarray]:
    """Map candidate `key` to a deduplicated `MolGraphFragTable` + `cand_mol_idx` (ZERO RDKit)."""
    n_cands = len(cand_keys)
    if n_cands == 0:
        return build_mol_graph_frag_table([], None, None, None), np.zeros(0, dtype=np.int32)

    uniq_keys = list(dict.fromkeys(cand_keys))
    k_to_i = {k: i for i, k in enumerate(uniq_keys)}
    cand_mol_idx = np.array([k_to_i[k] for k in cand_keys], dtype=np.int32)
    n_u = len(uniq_keys)

    forms = [""] * n_u
    smiles = [""] * n_u
    masses = np.zeros(n_u, dtype=np.float64)
    if ref_structures is not None and not ref_structures.is_empty():
        kcol = "key" if "key" in ref_structures.columns else "metric_key"
        cols = [pl.col(kcol).cast(pl.String).alias("key")]
        if "formula" in ref_structures.columns:
            cols.append(pl.col("formula").cast(pl.String))
        if "smiles" in ref_structures.columns:
            cols.append(pl.col("smiles").cast(pl.String))
        if "mass" in ref_structures.columns:
            cols.append(pl.col("mass").cast(pl.Float64))
        wanted = pl.DataFrame({"key": uniq_keys})
        sub = ref_structures.select(cols).unique(subset=["key"], keep="first").join(wanted, on="key", how="semi")
        f_col = sub["formula"].to_list() if "formula" in sub.columns else [""] * sub.height
        s_col = sub["smiles"].to_list() if "smiles" in sub.columns else [""] * sub.height
        m_col = sub["mass"].to_list() if "mass" in sub.columns else [0.0] * sub.height
        for k_s, f_s, sm_s, m_v in zip(sub["key"].to_list(), f_col, s_col, m_col, strict=True):
            ui = k_to_i.get(str(k_s))
            if ui is not None:
                forms[ui] = str(f_s or "")
                smiles[ui] = str(sm_s or "")
                masses[ui] = float(m_v) if (m_v is not None and np.isfinite(m_v)) else 0.0

    mol_rows: np.ndarray | None = None
    if mol_store is not None:
        if key_to_mol_row is not None:
            mol_rows = np.array([int(key_to_mol_row.get(k, -1)) for k in uniq_keys], dtype=np.int64)
        elif mol_cache_obj is not None:
            valid_sm = [s for s in smiles if s]
            if valid_sm:
                found = mol_cache_obj.found(pl.Series("smiles", list(dict.fromkeys(valid_sm))))
                if not found.is_empty():
                    sm_to_row = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))
                    mol_rows = np.array([int(sm_to_row.get(s, -1)) for s in smiles], dtype=np.int64)

    tbl = build_mol_graph_frag_table(
        forms, masses, mol_store=mol_store if mol_rows is not None else None, mol_rows=mol_rows
    )
    return tbl, cand_mol_idx


@torch.no_grad()
def score_candidate_pairs_bag_graph(
    pairs: pl.DataFrame,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
    model: C1BagGraphMatcher,
    device: torch.device,
    *,
    ref_structures: pl.DataFrame | None = None,
    mol_store: Any | None = None,
    mol_cache_obj: Any | None = None,
    key_to_mol_row: dict[str, int] | None = None,
    scan_batch_size: int = 2048,
    pair_batch_size: int = 512,
    bag_batch_size: int = 512,
    query_batch_size: int = 512,
    use_fp16: bool = True,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> pl.DataFrame:
    """Drop-in T4-safe FP16 scorer for `C1BagGraphMatcher` emitting the exact `C1PeakFormer` schema."""
    schema = {
        "bag_id": pl.Int64,
        "row": pl.Int64,
        "key": pl.String,
        "c1_logit": pl.Float32,
        "c1_prob": pl.Float32,
        "c1_marg_logit": pl.Float32,
        "c1_max_pair_logit": pl.Float32,
        "c1_max_n_matched": pl.Int32,
        "c1_match_frac": pl.Float32,
        "c1_compat_pol_match_frac": pl.Float32,
        "c1_compat_add_match_frac": pl.Float32,
        "c1_compat_ce_match_frac": pl.Float32,
        "c1_n_pairs": pl.UInt32,
        "c1_has_graph": pl.Boolean,
    }
    if pairs.is_empty():
        return pl.DataFrame(schema=schema)

    if exclude_keys or per_qid_exclude_keys:
        eff_g = exclude_keys
        eff_pq = per_qid_exclude_keys
        if ref_structures is not None:
            from casmi.isoformer.library_live import expand_exclusions_via_structures

            exp_g, exp_pq, _, _ = expand_exclusions_via_structures(
                ref_structures,
                exclude_keys=exclude_keys,
                per_qid_exclude_keys=per_qid_exclude_keys,
            )
            eff_g = exp_g or None
            eff_pq = exp_pq or None
        if eff_g:
            g_excl = sorted({str(k).strip()[:14] for k in eff_g if k and str(k).strip()})
            if g_excl:
                pairs = pairs.filter(
                    ~pl.col("key").cast(pl.String).str.slice(0, 14).is_in(pl.Series(g_excl, dtype=pl.String).implode())
                )
        if eff_pq and not pairs.is_empty():
            pq_rows = [
                (int(q), str(k).strip()[:14])
                for q, ks in eff_pq.items()
                for k in ks
                if k and str(k).strip()
            ]
            if pq_rows:
                pq_df = pl.DataFrame(
                    pq_rows,
                    schema={"__pq_bag": pl.Int64, "__pq_key": pl.String},
                    orient="row",
                ).unique()
                pairs = (
                    pairs.with_columns(
                        pl.col("bag_id").cast(pl.Int64).alias("__pq_bag"),
                        pl.col("key").cast(pl.String).str.slice(0, 14).alias("__pq_key"),
                    )
                    .join(pq_df, on=["__pq_bag", "__pq_key"], how="anti")
                    .drop("__pq_bag", "__pq_key")
                )
    if pairs.is_empty():
        return pl.DataFrame(schema=schema)

    model.eval()
    amp = bool(use_fp16 and device.type == "cuda")
    p_max = model.cfg.p_max
    sq_max = model.cfg.s_q_max
    sr_max = model.cfg.s_r_max
    d = model.cfg.d_model
    is_v6 = int(getattr(model.cfg, "arch_version", 4)) >= 6
    scan_pk_dim = int(getattr(model.cfg, "scan_peak_dim", SCAN_PEAK_DIM))
    mz_idf_np = model.mz_idf.detach().float().cpu().numpy()
    nl_idf_np = model.nl_idf.detach().float().cpu().numpy()

    # 1. Deduplicate scan pairs & compute cheap Numba pair_ctx + n_matched BEFORE any GPU work
    uniq = pairs.select("query_row", "lib_row").unique().sort("query_row", "lib_row").with_row_index("_pid")
    qa = uniq["query_row"].to_numpy().astype(np.int64)
    rb = uniq["lib_row"].to_numpy().astype(np.int64)
    _, _, pair_ctx_28, n_matched = extract_scan_pair_features(qa, rb, qstore, rstore, t_max=1)
    all_same_add = (pair_ctx_28[:, 21] > 0.5).astype(np.bool_)
    all_same_pol = (pair_ctx_28[:, 22] > 0.5).astype(np.bool_)
    all_ce_compat = (all_same_pol & ((pair_ctx_28[:, 20] < 0.5) | (pair_ctx_28[:, 19] <= 0.40))).astype(np.bool_)

    uniq_meta = uniq.with_columns(
        pl.Series("_nm", n_matched),
        pl.Series("_same_pol", all_same_pol),
        pl.Series("_same_add", all_same_add),
        pl.Series("_ce_compat", all_ce_compat),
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
        joined.sort(["bag_id", "row", "key", "query_row", "lib_row"])
        .group_by("bag_id", "row", "key", maintain_order=True)
        .agg(
            pl.col("query_row").unique().sort().alias("_qrows"),
            pl.col("lib_row").unique().sort().alias("_rrows"),
            pl.col("_pid").alias("_pids"),
            pl.col("query_row").alias("_pair_q"),
            pl.col("lib_row").alias("_pair_r"),
            pl.col("_nm").max().alias("c1_max_n_matched"),
            (pl.col("_nm") >= 2).mean().cast(pl.Float32).alias("c1_match_frac"),
            ((pl.col("_nm") >= 2) & pl.col("_same_pol")).sum().alias("_pol_hit"),
            pl.col("_same_pol").sum().alias("_pol_tot"),
            ((pl.col("_nm") >= 2) & pl.col("_same_add")).sum().alias("_add_hit"),
            pl.col("_same_add").sum().alias("_add_tot"),
            ((pl.col("_nm") >= 2) & pl.col("_ce_compat")).sum().alias("_ce_hit"),
            pl.col("_ce_compat").sum().alias("_ce_tot"),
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
            pl.when(pl.col("_ce_tot") > 0)
            .then(pl.col("_ce_hit") / pl.col("_ce_tot"))
            .otherwise(pl.col("c1_compat_pol_match_frac"))
            .cast(pl.Float32)
            .alias("c1_compat_ce_match_frac"),
        )
    )

    n_cands = grouped.height
    max_nm = grouped["c1_max_n_matched"].to_numpy()
    compat_pol_mf = grouped["c1_compat_pol_match_frac"].to_numpy().astype(np.float32)
    compat_add_mf = grouped["c1_compat_add_match_frac"].to_numpy().astype(np.float32)
    compat_ce_mf = grouped["c1_compat_ce_match_frac"].to_numpy().astype(np.float32)

    cand_embs = np.zeros((n_cands, d), dtype=np.float32)
    marg_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    max_pair_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    comp_bag_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    q_1cut_fracs = np.zeros(n_cands, dtype=np.float32)
    extra_comp_all = np.zeros((n_cands, 3), dtype=np.float32)
    comp_logits = np.full(n_cands, ZERO_MATCH_FLOOR, dtype=np.float32)
    comp_probs = np.zeros(n_cands, dtype=np.float32)
    has_graph_all = np.zeros(n_cands, dtype=np.bool_)

    active_cand_idx = np.flatnonzero(max_nm > 0)
    if len(active_cand_idx) > 0:
        n_act = len(active_cand_idx)
        qrows_all = grouped["_qrows"].to_list()
        rrows_all = grouped["_rrows"].to_list()
        pids_all = grouped["_pids"].to_list()
        pair_q_all = grouped["_pair_q"].to_list()
        pair_r_all = grouped["_pair_r"].to_list()
        keys_all = grouped["key"].to_list()

        # Precompute cheap scan stratification metadata for qstore & rstore
        _, q_pol_tbl = build_adduct_carrier_table(qstore.adducts.names)
        _, r_pol_tbl = build_adduct_carrier_table(rstore.adducts.names)
        q_ak_tbl = build_adduct_kind_table(qstore.adducts.names)
        r_ak_tbl = build_adduct_kind_table(rstore.adducts.names)
        q_ce_store = scalar_ce_from_store(qstore)
        r_ce_store = scalar_ce_from_store(rstore)
        q_ad_store = np.asarray(qstore.adduct_id, dtype=np.int64)
        r_ad_store = np.asarray(rstore.adduct_id, dtype=np.int64)

        def _stratify(rows_list: list[int], ad_arr: np.ndarray, pol_t: np.ndarray, ak_t: np.ndarray, ce_arr: np.ndarray, k_cap: int) -> np.ndarray:
            arr = np.asarray(rows_list, dtype=np.int64)
            if len(arr) <= k_cap:
                return np.sort(arr)
            ad_ids = ad_arr[arr]
            pols = np.zeros(len(arr), dtype=np.int8)
            aks = np.full(len(arr), 5, dtype=np.int8)
            if len(pol_t) > 0:
                valid_ad = (ad_ids >= 0) & (ad_ids < len(pol_t))
                if valid_ad.any():
                    pols[valid_ad] = pol_t[ad_ids[valid_ad]]
                    aks[valid_ad] = ak_t[ad_ids[valid_ad]]
            ces = ce_arr[arr]
            eff = np.where(np.isfinite(ces) & (ces > 0.0), ces, 50.0)
            return select_stratified_scans(arr, pols, aks, eff, k_cap)

        def _stratify_matched_first(
            all_rows: list[int],
            matched_rows: list[int],
            ad_arr: np.ndarray,
            pol_t: np.ndarray,
            ak_t: np.ndarray,
            ce_arr: np.ndarray,
            k_cap: int,
            row_best_cos: dict[int, float] | None = None,
            row_best_nm: dict[int, int] | None = None,
        ) -> np.ndarray:
            if len(all_rows) <= k_cap:
                return np.sort(np.asarray(all_rows, dtype=np.int64))
            if not matched_rows:
                return _stratify(all_rows, ad_arr, pol_t, ak_t, ce_arr, k_cap)
            if len(matched_rows) >= k_cap:
                if is_v6 and row_best_cos is not None and row_best_nm is not None:
                    arr = np.asarray(matched_rows, dtype=np.int64)
                    ad_ids = ad_arr[arr]
                    pols = np.zeros(len(arr), dtype=np.int8)
                    aks = np.full(len(arr), 5, dtype=np.int8)
                    if len(pol_t) > 0:
                        valid_ad = (ad_ids >= 0) & (ad_ids < len(pol_t))
                        if valid_ad.any():
                            pols[valid_ad] = pol_t[ad_ids[valid_ad]]
                            aks[valid_ad] = ak_t[ad_ids[valid_ad]]
                    ces = ce_arr[arr]
                    eff = np.where(np.isfinite(ces) & (ces > 0.0), ces, 50.0)
                    sc_arr = np.array([row_best_cos.get(int(r), 0.0) for r in arr.tolist()], dtype=np.float64)
                    nm_arr = np.array([row_best_nm.get(int(r), 0) for r in arr.tolist()], dtype=np.int64)
                    return select_matched_stratified_scans(
                        arr, pols, aks, eff, sc_arr, nm_arr, k_cap, k_best=0
                    )
                return _stratify(matched_rows, ad_arr, pol_t, ak_t, ce_arr, k_cap)
            m_set = set(matched_rows)
            unmatched = [r for r in all_rows if r not in m_set]
            extra = _stratify(unmatched, ad_arr, pol_t, ak_t, ce_arr, k_cap - len(matched_rows))
            return np.sort(np.concatenate([np.asarray(matched_rows, dtype=np.int64), extra]))

        # Stratified S_q <= 8 and S_r <= 8/12 scan selection per active candidate (v6: similarity-guided!)
        all_cos_mod = pair_ctx_28[:, 2]
        act_q_scans: list[np.ndarray] = []
        act_r_scans: list[np.ndarray] = []
        act_grid_pids: list[np.ndarray] = []  # (Sq, Sr) int64 (-1 where pair absent)
        grid_has_pk = np.zeros(n_act, dtype=np.bool_)
        used_pid_parts: list[np.ndarray] = []

        for ai, ci in enumerate(active_cand_idx.tolist()):
            p_qs = pair_q_all[ci]
            p_rs = pair_r_all[ci]
            p_ids = pids_all[ci]
            m_q_set: set[int] = set()
            m_r_set: set[int] = set()
            q_bcos: dict[int, float] = {}
            q_bnm: dict[int, int] = {}
            r_bcos: dict[int, float] = {}
            r_bnm: dict[int, int] = {}
            for qv, rv, pv in zip(p_qs, p_rs, p_ids, strict=True):
                pvi = int(pv)
                nm_v = int(n_matched[pvi])
                if nm_v > 0:
                    qvi = int(qv)
                    rvi = int(rv)
                    m_q_set.add(qvi)
                    m_r_set.add(rvi)
                    if is_v6:
                        cv = float(all_cos_mod[pvi])
                        if cv > q_bcos.get(qvi, -1.0):
                            q_bcos[qvi] = cv
                        if nm_v > q_bnm.get(qvi, -1):
                            q_bnm[qvi] = nm_v
                        if cv > r_bcos.get(rvi, -1.0):
                            r_bcos[rvi] = cv
                        if nm_v > r_bnm.get(rvi, -1):
                            r_bnm[rvi] = nm_v
            if is_v6:
                # v6 exact train/calib/serve parity: pure deterministic stratified selection over ALL scans
                # (no match-conditioned cherry-picking bias!).
                qs = _stratify(qrows_all[ci], q_ad_store, q_pol_tbl, q_ak_tbl, q_ce_store, sq_max)
                rs = _stratify(rrows_all[ci], r_ad_store, r_pol_tbl, r_ak_tbl, r_ce_store, sr_max)
            else:
                qs = _stratify_matched_first(
                    qrows_all[ci], sorted(m_q_set), q_ad_store, q_pol_tbl, q_ak_tbl, q_ce_store, sq_max
                )
                rs = _stratify_matched_first(
                    rrows_all[ci], sorted(m_r_set), r_ad_store, r_pol_tbl, r_ak_tbl, r_ce_store, sr_max
                )
            act_q_scans.append(qs)
            act_r_scans.append(rs)

            q_pos = {int(v): idx for idx, v in enumerate(qs.tolist())}
            r_pos = {int(v): idx for idx, v in enumerate(rs.tolist())}
            gp = np.full((len(qs), len(rs)), -1, dtype=np.int64)
            for qv, rv, pv in zip(p_qs, p_rs, p_ids, strict=True):
                iq = q_pos.get(int(qv))
                ir = r_pos.get(int(rv))
                if iq is not None and ir is not None:
                    gp[iq, ir] = int(pv)
            act_grid_pids.append(gp)
            valid_p = gp[gp >= 0]
            if len(valid_p):
                used_pid_parts.append(valid_p)
                grid_has_pk[ai] = bool((n_matched[valid_p] > 0).any())
                if is_v6:
                    # Exact train/calib/serve parity: compute compat match fracs on the selected grid pairs
                    nm_vp = n_matched[valid_p] >= 2
                    sp_vp = all_same_pol[valid_p]
                    sa_vp = all_same_add[valid_p]
                    ce_vp = all_ce_compat[valid_p]
                    base_mf = float(nm_vp.mean())
                    p_mf = float((nm_vp & sp_vp).sum() / sp_vp.sum()) if sp_vp.any() else base_mf
                    a_mf = float((nm_vp & sa_vp).sum() / sa_vp.sum()) if sa_vp.any() else p_mf
                    c_mf = float((nm_vp & ce_vp).sum() / ce_vp.sum()) if ce_vp.any() else p_mf
                    compat_pol_mf[ci] = p_mf
                    compat_add_mf[ci] = a_mf
                    compat_ce_mf[ci] = c_mf

        keep_act = np.flatnonzero(grid_has_pk)
        if len(keep_act) > 0:
            if len(keep_act) < n_act:
                active_cand_idx = active_cand_idx[keep_act]
                act_q_scans = [act_q_scans[i] for i in keep_act.tolist()]
                act_r_scans = [act_r_scans[i] for i in keep_act.tolist()]
                act_grid_pids = [act_grid_pids[i] for i in keep_act.tolist()]
                grid_has_pk = grid_has_pk[keep_act]
                n_act = len(active_cand_idx)
                used_pid_parts = [gp[gp >= 0] for gp in act_grid_pids if (gp >= 0).any()]
            active_pids = np.unique(np.concatenate(used_pid_parts)) if used_pid_parts else np.zeros(0, dtype=np.int64)
        else:
            active_cand_idx = np.zeros(0, dtype=np.int64)
            active_pids = np.zeros(0, dtype=np.int64)

    if len(active_cand_idx) > 0 and len(active_pids) > 0:
        qa_act = qa[active_pids]
        rb_act = rb[active_pids]
        delta_car_act, has_car_act = compute_pair_carrier_deltas(qa_act, rb_act, qstore, rstore)

        # Deduplicate & encode unique surviving scans (Stage 0)
        emb_np_dtype = np.float16 if amp else np.float32
        same_store = qstore is rstore
        if same_store:
            u_scans = np.unique(np.concatenate([*act_q_scans, *act_r_scans]))
            s_feat, s_mz, s_nl, s_mask, s_ctx, s_pol, s_car, s_eff = extract_scans_v4(
                u_scans, qstore, mz_idf_np, nl_idf_np, p_max=p_max, scan_peak_dim=scan_pk_dim
            )
            s_emb = np.empty((len(u_scans), p_max, d), dtype=emb_np_dtype)
            s_z = np.empty((len(u_scans), d), dtype=np.float32)
            for i0 in range(0, len(u_scans), scan_batch_size):
                i1 = min(i0 + scan_batch_size, len(u_scans))
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    et, zt = model.encode_scans(
                        torch.from_numpy(s_feat[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(s_mask[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(s_ctx[i0:i1]).to(device, non_blocking=True),
                    )
                s_emb[i0:i1] = (et.half() if amp else et.float()).cpu().numpy()
                s_z[i0:i1] = zt.float().cpu().numpy()
            q_emb_tbl, q_z_tbl, q_feat_tbl, q_mz_tbl, q_nl_tbl, q_mask_tbl, q_ctx_tbl, q_pol_tbl_s, q_car_tbl_s, q_eff_tbl = (
                s_emb, s_z, s_feat, s_mz, s_nl, s_mask, s_ctx, s_pol, s_car, s_eff
            )
            r_emb_tbl, r_z_tbl, r_feat_tbl, r_mz_tbl, r_nl_tbl, r_mask_tbl, r_ctx_tbl, r_pol_tbl_s, r_car_tbl_s, r_eff_tbl = (
                s_emb, s_z, s_feat, s_mz, s_nl, s_mask, s_ctx, s_pol, s_car, s_eff
            )
            uq_scans = u_scans
            ur_scans = u_scans
        else:
            uq_scans = np.unique(np.concatenate(act_q_scans))
            ur_scans = np.unique(np.concatenate(act_r_scans))
            q_feat_tbl, q_mz_tbl, q_nl_tbl, q_mask_tbl, q_ctx_tbl, q_pol_tbl_s, q_car_tbl_s, q_eff_tbl = extract_scans_v4(
                uq_scans, qstore, mz_idf_np, nl_idf_np, p_max=p_max, scan_peak_dim=scan_pk_dim
            )
            r_feat_tbl, r_mz_tbl, r_nl_tbl, r_mask_tbl, r_ctx_tbl, r_pol_tbl_s, r_car_tbl_s, r_eff_tbl = extract_scans_v4(
                ur_scans, rstore, mz_idf_np, nl_idf_np, p_max=p_max, scan_peak_dim=scan_pk_dim
            )
            q_emb_tbl = np.empty((len(uq_scans), p_max, d), dtype=emb_np_dtype)
            q_z_tbl = np.empty((len(uq_scans), d), dtype=np.float32)
            for i0 in range(0, len(uq_scans), scan_batch_size):
                i1 = min(i0 + scan_batch_size, len(uq_scans))
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    et, zt = model.encode_scans(
                        torch.from_numpy(q_feat_tbl[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(q_mask_tbl[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(q_ctx_tbl[i0:i1]).to(device, non_blocking=True),
                    )
                q_emb_tbl[i0:i1] = (et.half() if amp else et.float()).cpu().numpy()
                q_z_tbl[i0:i1] = zt.float().cpu().numpy()

            r_emb_tbl = np.empty((len(ur_scans), p_max, d), dtype=emb_np_dtype)
            r_z_tbl = np.empty((len(ur_scans), d), dtype=np.float32)
            for i0 in range(0, len(ur_scans), scan_batch_size):
                i1 = min(i0 + scan_batch_size, len(ur_scans))
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                    et, zt = model.encode_scans(
                        torch.from_numpy(r_feat_tbl[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(r_mask_tbl[i0:i1]).to(device, non_blocking=True),
                        torch.from_numpy(r_ctx_tbl[i0:i1]).to(device, non_blocking=True),
                    )
                r_emb_tbl[i0:i1] = (et.half() if amp else et.float()).cpu().numpy()
                r_z_tbl[i0:i1] = zt.float().cpu().numpy()

        qa_loc = np.searchsorted(uq_scans, qa_act).astype(np.int32)
        rb_loc = np.searchsorted(ur_scans, rb_act).astype(np.int32)

        # 34-dim (v4/v5) or 42-dim (v6) pair_ctx
        if is_v6:
            extra_p = _compute_pair_v6_extra_kernel(
                qa_loc, rb_loc, delta_car_act, has_car_act,
                q_mz_tbl, q_nl_tbl, q_feat_tbl, q_mask_tbl, q_ctx_tbl,
                r_mz_tbl, r_nl_tbl, r_feat_tbl, r_mask_tbl, r_ctx_tbl,
            )
        else:
            extra_p = _compute_pair_idf_and_prec_extra_kernel(
                qa_loc, rb_loc, delta_car_act, has_car_act,
                q_mz_tbl, q_nl_tbl, q_feat_tbl, q_mask_tbl, q_ctx_tbl,
                r_mz_tbl, r_nl_tbl, r_feat_tbl, r_mask_tbl, r_ctx_tbl,
            )
        pair_ctx_act = np.concatenate([pair_ctx_28[active_pids], extra_p], axis=1)

        # Stage 1A: Encode deduplicated scan pairs
        n_act_pairs = len(qa_act)
        act_emb = np.empty((n_act_pairs, d), dtype=np.float32)
        act_logit = np.empty(n_act_pairs, dtype=np.float32)
        for i0 in range(0, n_act_pairs, pair_batch_size):
            i1 = min(i0 + pair_batch_size, n_act_pairs)
            ql = qa_loc[i0:i1]
            rl = rb_loc[i0:i1]
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                emb_t, log_t = model.encode_scan_pairs(
                    torch.from_numpy(q_emb_tbl[ql]).to(device, dtype=torch.float16 if amp else torch.float32, non_blocking=True),
                    torch.from_numpy(q_mz_tbl[ql]).to(device, non_blocking=True),
                    torch.from_numpy(q_nl_tbl[ql]).to(device, non_blocking=True),
                    torch.from_numpy(q_mask_tbl[ql]).to(device, non_blocking=True),
                    torch.from_numpy(r_emb_tbl[rl]).to(device, dtype=torch.float16 if amp else torch.float32, non_blocking=True),
                    torch.from_numpy(r_mz_tbl[rl]).to(device, non_blocking=True),
                    torch.from_numpy(r_nl_tbl[rl]).to(device, non_blocking=True),
                    torch.from_numpy(r_mask_tbl[rl]).to(device, non_blocking=True),
                    torch.from_numpy(delta_car_act[i0:i1]).to(device, non_blocking=True),
                    torch.from_numpy(has_car_act[i0:i1]).to(device, non_blocking=True),
                    torch.from_numpy(pair_ctx_act[i0:i1]).to(device, non_blocking=True),
                )
            act_emb[i0:i1] = emb_t.float().cpu().numpy()
            act_logit[i0:i1] = log_t.float().cpu().numpy()

        # Build zero-RDKit candidate MolGraphFragTable + Bag-Composite peaks (Stage 1B + Stage 2)
        act_keys = [keys_all[i] for i in active_cand_idx.tolist()]
        mol_tbl, act_mol_idx = _resolve_candidate_mol_table(
            act_keys,
            ref_structures,
            mol_store,
            mol_cache_obj=mol_cache_obj,
            key_to_mol_row=key_to_mol_row,
        )
        has_graph_all[active_cand_idx] = mol_tbl.has_graph[act_mol_idx]

        cand_q_locs = np.zeros((n_act, sq_max), dtype=np.int32)
        cand_q_cnt = np.zeros(n_act, dtype=np.int32)
        cand_r_locs = np.zeros((n_act, sr_max), dtype=np.int32)
        cand_r_cnt = np.zeros(n_act, dtype=np.int32)
        for ai in range(n_act):
            ql = np.searchsorted(uq_scans, act_q_scans[ai]).astype(np.int32)
            rl = np.searchsorted(ur_scans, act_r_scans[ai]).astype(np.int32)
            cand_q_locs[ai, : len(ql)] = ql
            cand_q_cnt[ai] = len(ql)
            cand_r_locs[ai, : len(rl)] = rl
            cand_r_cnt[ai] = len(rl)

        for a0 in range(0, n_act, bag_batch_size):
            a1 = min(a0 + bag_batch_size, n_act)
            bs = a1 - a0
            c_idx = active_cand_idx[a0:a1]

            (
                qc_f, qc_mz, qc_me, qc_nl, qc_m,
                rc_f, rc_mz, rc_me, rc_nl, rc_m,
                verif_b,
            ) = build_cand_bag_composites_and_verif_kernel(
                cand_q_locs[a0:a1],
                cand_q_cnt[a0:a1],
                cand_r_locs[a0:a1],
                cand_r_cnt[a0:a1],
                act_mol_idx[a0:a1],
                q_feat_tbl, q_mz_tbl, q_nl_tbl, q_mask_tbl, q_pol_tbl_s, q_car_tbl_s, q_eff_tbl,
                r_feat_tbl, r_mz_tbl, r_nl_tbl, r_mask_tbl, r_pol_tbl_s, r_car_tbl_s, r_eff_tbl,
                mol_tbl.exact_mass, mol_tbl.frag_off, mol_tbl.frag_mass, mol_tbl.frag_cuts, mol_tbl.has_graph,
                p_max,
            )
            mol_b = mol_tbl.mol_feat[act_mol_idx[a0:a1]]

            sq_b = int(cand_q_cnt[a0:a1].max())
            sr_b = int(cand_r_cnt[a0:a1].max())
            g_emb_b = np.zeros((bs, sq_b, sr_b, d), dtype=np.float32)
            g_log_b = np.full((bs, sq_b, sr_b), ZERO_MATCH_FLOOR, dtype=np.float32)
            g_msk_b = np.zeros((bs, sq_b, sr_b), dtype=np.bool_)
            g_sp_b = np.zeros((bs, sq_b, sr_b), dtype=np.bool_)
            g_sa_b = np.zeros((bs, sq_b, sr_b), dtype=np.bool_)
            qz_b = np.zeros((bs, sq_b, d), dtype=np.float32)
            rz_b = np.zeros((bs, sr_b, d), dtype=np.float32)
            ex_gstat_b = np.zeros((bs, 6), dtype=np.float32) if is_v6 else None

            for i in range(bs):
                ai = a0 + i
                kq = int(cand_q_cnt[ai])
                kr = int(cand_r_cnt[ai])
                qz_b[i, :kq] = q_z_tbl[cand_q_locs[ai, :kq]]
                rz_b[i, :kr] = r_z_tbl[cand_r_locs[ai, :kr]]
                gp = act_grid_pids[ai]
                valid_mask = gp >= 0
                if valid_mask.any():
                    vp = gp[valid_mask]
                    loc = np.searchsorted(active_pids, vp)
                    sub_e = np.zeros((kq, kr, d), dtype=np.float32)
                    sub_l = np.full((kq, kr), ZERO_MATCH_FLOOR, dtype=np.float32)
                    sub_sp = np.zeros((kq, kr), dtype=np.bool_)
                    sub_sa = np.zeros((kq, kr), dtype=np.bool_)
                    sub_e[valid_mask] = act_emb[loc]
                    sub_l[valid_mask] = act_logit[loc]
                    sub_sp[valid_mask] = all_same_pol[vp]
                    sub_sa[valid_mask] = all_same_add[vp]
                    g_emb_b[i, :kq, :kr] = sub_e
                    g_log_b[i, :kq, :kr] = sub_l
                    g_msk_b[i, :kq, :kr] = valid_mask
                    g_sp_b[i, :kq, :kr] = sub_sp
                    g_sa_b[i, :kq, :kr] = sub_sa
                    if is_v6 and ex_gstat_b is not None:
                        ep_sub = extra_p[loc]
                        ex_gstat_b[i, 0] = float(ep_sub[:, 13].max())  # log1p(max_nm)/4
                        ex_gstat_b[i, 1] = float(ep_sub[:, 2].max())   # best_idf_cos
                        ex_gstat_b[i, 2] = float(ep_sub[:, 7].max())   # best_ppm_coherence
                        ex_gstat_b[i, 3] = float(ep_sub[:, 8].max())   # best_int_corr
                        ex_gstat_b[i, 4] = float(ep_sub[:, 10].min())  # min_unm_q_idf
                        ex_gstat_b[i, 5] = float(ep_sub[:, 11].min())  # min_unm_r_idf

            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                cb_e, cb_l, gm_e = model.encode_bag_composite(
                    torch.from_numpy(qc_f).to(device, non_blocking=True),
                    torch.from_numpy(qc_mz).to(device, non_blocking=True),
                    torch.from_numpy(qc_me).to(device, non_blocking=True),
                    torch.from_numpy(qc_nl).to(device, non_blocking=True),
                    torch.from_numpy(qc_m).to(device, non_blocking=True),
                    torch.from_numpy(rc_f).to(device, non_blocking=True),
                    torch.from_numpy(rc_mz).to(device, non_blocking=True),
                    torch.from_numpy(rc_me).to(device, non_blocking=True),
                    torch.from_numpy(rc_nl).to(device, non_blocking=True),
                    torch.from_numpy(rc_m).to(device, non_blocking=True),
                    torch.from_numpy(mol_b).to(device, non_blocking=True),
                    torch.from_numpy(verif_b).to(device, non_blocking=True),
                )
                ce_t, ml_t, mpl_t = model.pool_scan_grid(
                    torch.from_numpy(g_emb_b).to(device, non_blocking=True),
                    torch.from_numpy(g_log_b).to(device, non_blocking=True),
                    torch.from_numpy(g_msk_b).to(device, non_blocking=True),
                    torch.from_numpy(qz_b).to(device, non_blocking=True),
                    torch.from_numpy(rz_b).to(device, non_blocking=True),
                    torch.from_numpy(g_sp_b).to(device, non_blocking=True),
                    torch.from_numpy(g_sa_b).to(device, non_blocking=True),
                    cb_e,
                    cb_l,
                    gm_e,
                    torch.from_numpy(compat_pol_mf[c_idx]).to(device, non_blocking=True),
                    torch.from_numpy(compat_add_mf[c_idx]).to(device, non_blocking=True),
                    torch.from_numpy(compat_ce_mf[c_idx]).to(device, non_blocking=True),
                    torch.from_numpy(grid_has_pk[a0:a1]).to(device, non_blocking=True),
                    extra_grid_stats=(
                        torch.from_numpy(ex_gstat_b).to(device, non_blocking=True)
                        if (is_v6 and ex_gstat_b is not None)
                        else None
                    ),
                )
            cand_embs[c_idx] = ce_t.float().cpu().numpy()
            marg_logits[c_idx] = ml_t.float().cpu().numpy()
            max_pair_logits[c_idx] = mpl_t.float().cpu().numpy()
            comp_bag_logits[c_idx] = cb_l.float().cpu().numpy()
            q_1cut_fracs[c_idx] = verif_b[:, 0]
            if is_v6 and ex_gstat_b is not None:
                extra_comp_all[c_idx, 0] = ex_gstat_b[:, 1]  # best_idf_cos
                extra_comp_all[c_idx, 1] = ex_gstat_b[:, 4]  # min_unm_q_idf
                extra_comp_all[c_idx, 2] = ex_gstat_b[:, 0]  # log1p(max_nm)/4

        # Stage 3: Within-bag competitive set self-attention (strictly gated by post-stratification `grid_has_pk`)
        bag_ids = grouped["bag_id"].to_numpy()
        change = np.ones(n_cands, dtype=bool)
        change[1:] = bag_ids[1:] != bag_ids[:-1]
        q_starts = np.flatnonzero(change)
        q_ends = np.append(q_starts[1:], n_cands)
        has_pk_all = np.zeros(n_cands, dtype=np.bool_)
        has_pk_all[active_cand_idx] = grid_has_pk
        active_q = [qi for qi in range(len(q_starts)) if bool(has_pk_all[q_starts[qi] : q_ends[qi]].any())]

        for aq0 in range(0, len(active_q), query_batch_size):
            aq_slice = active_q[aq0 : aq0 + query_batch_size]
            bs = len(aq_slice)
            c_max = max(int(q_ends[qi] - q_starts[qi]) for qi in aq_slice)
            ce_q = np.zeros((bs, c_max, d), dtype=np.float32)
            ml_q = np.full((bs, c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
            mpl_q = np.full((bs, c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
            cbl_q = np.full((bs, c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
            g1_q = np.zeros((bs, c_max), dtype=np.float32)
            exc_q = np.zeros((bs, c_max, 3), dtype=np.float32) if is_v6 else None
            cm_q = np.zeros((bs, c_max), dtype=np.bool_)
            hp_q = np.zeros((bs, c_max), dtype=np.bool_)
            for i, qi in enumerate(aq_slice):
                s = int(q_starts[qi])
                e = int(q_ends[qi])
                k = e - s
                ce_q[i, :k] = cand_embs[s:e]
                ml_q[i, :k] = marg_logits[s:e]
                mpl_q[i, :k] = max_pair_logits[s:e]
                cbl_q[i, :k] = comp_bag_logits[s:e]
                g1_q[i, :k] = q_1cut_fracs[s:e]
                if is_v6 and exc_q is not None:
                    exc_q[i, :k] = extra_comp_all[s:e]
                cm_q[i, :k] = True
                hp_q[i, :k] = has_pk_all[s:e]
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.float16):
                cl_t = model.compete_query_bags(
                    torch.from_numpy(ce_q).to(device, non_blocking=True),
                    torch.from_numpy(ml_q).to(device, non_blocking=True),
                    torch.from_numpy(mpl_q).to(device, non_blocking=True),
                    torch.from_numpy(cbl_q).to(device, non_blocking=True),
                    torch.from_numpy(g1_q).to(device, non_blocking=True),
                    torch.from_numpy(cm_q).to(device, non_blocking=True),
                    has_any_peak_match=torch.from_numpy(hp_q).to(device, non_blocking=True),
                    extra_comp_feats=(
                        torch.from_numpy(exc_q).to(device, non_blocking=True)
                        if (is_v6 and exc_q is not None)
                        else None
                    ),
                )
                cp_t = model.calibrated_prob(cl_t)
            cl_np = cl_t.float().cpu().numpy()
            cp_np = cp_t.float().cpu().numpy()
            for i, qi in enumerate(aq_slice):
                s = int(q_starts[qi])
                e = int(q_ends[qi])
                k = e - s
                comp_logits[s:e] = cl_np[i, :k]
                comp_probs[s:e] = cp_np[i, :k]

    return (
        grouped.select(
            "bag_id",
            "row",
            "key",
            "c1_max_n_matched",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_compat_ce_match_frac",
            "c1_n_pairs",
        )
        .with_columns(
            pl.Series("c1_logit", comp_logits),
            pl.Series("c1_prob", comp_probs),
            pl.Series("c1_marg_logit", marg_logits),
            pl.Series("c1_max_pair_logit", max_pair_logits),
            pl.Series("c1_has_graph", has_graph_all),
        )
        .select(
            "bag_id",
            "row",
            "key",
            "c1_logit",
            "c1_prob",
            "c1_marg_logit",
            "c1_max_pair_logit",
            "c1_max_n_matched",
            "c1_match_frac",
            "c1_compat_pol_match_frac",
            "c1_compat_add_match_frac",
            "c1_compat_ce_match_frac",
            "c1_n_pairs",
            "c1_has_graph",
        )
    )
