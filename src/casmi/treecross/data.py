"""Zero-rebuild, leak-safe multi-scan donor-centered data engine & GPU fragment assembly for TreeCrossFormer.

Reuses the prebuilt `inverse_store` parts on disk (`mols0`, `mols1`, `spectra`) directly via mmap with
`RELEASE_EVERY=16` (`casmi.cache.release_random`), so peak host anonymous RSS stays low (~3.5 GiB) and ZERO
RDKit parsing or store rebuild is required.

Exclusion contract (verified at startup and written into checkpoint `fit_exclusion_receipt`):
  Blocks every `metric_key` in:
    1. `casmi.holdout.held_out_keys(data/splits)`
    2. `data/bench/series-guard/v2/held-corpus.parquet`
    3. `NP500`, `H1-K128`, and `W1` truth keys
    4. `s1-novel-z/inverse-prepared/splits/train_excluded_mols.npy` (includes scaffold vetoes & novel-z twins)
  both as training truth owners AND as same-formula DB decoys.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import IterableDataset

from casmi.chem import ELEMENT_MASSES
from casmi.data.held_panels import CLEAN_SERIES
from casmi.data.held_panels import exclusion as held_panel_exclusion
from casmi.holdout import held_out_keys
from casmi.inverse.annotate import N_ANN, N_ELEMENTS, TOL_ABS, TOL_PPM, annotate, ion_deltas
from casmi.inverse.collate import F_ELEMENT, F_HS, RELEASE_EVERY, _expand
from casmi.inverse.data import pack_first_fit
from casmi.inverse.fingerprint import FP_DIM
from casmi.inverse.fragments import M_H, N_FRAGMENT_STATS
from casmi.inverse.store import ANN_BYTES, MoleculePart, SpectrumPart
from casmi.molgraph import BONDS_PER_TOKEN, HEADER, MAX_ATOMS
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.specuni.denoise import DenoiseConfig, denoise_scan

# Instrument domain rebalancing weights (DOMAINS order: timstof, qtof, orbitrap, itft, ...)
DEFAULT_DOMAIN_WEIGHTS: tuple[float, float, float, float] = (0.60, 1.60, 1.40, 1.35)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INVERSE_STORE = ROOT / "data/cache/rdkit-2026.03.3/inverse_store"
DEFAULT_MOLS0 = DEFAULT_INVERSE_STORE / "mols0-dddd5491a65be51ef058"
DEFAULT_MOLS1 = DEFAULT_INVERSE_STORE / "mols1-53e44b76cf7d26063e44"
DEFAULT_MOLS5 = DEFAULT_INVERSE_STORE / "mols5-107e1a45f54adf834589"
DEFAULT_MOLS6 = DEFAULT_INVERSE_STORE / "mols6-721b779eb3f9cd10ad07"
DEFAULT_SPECTRA_PART = DEFAULT_INVERSE_STORE / "spectra-3568efedfe5270271ac5"
DEFAULT_S1P_EXCL = ROOT / "data/tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared/splits/train_excluded_mols.npy"
DEFAULT_V4_COPY_SCANS = ROOT / "data/tmp/omni_np_v4_20261125/corpus/blocked-copy-scans.npy"


def build_blocked_keys(root: Path = ROOT) -> tuple[set[str], dict]:
    """Collect strict union of all held-out `metric_key`s across splits, series-guard-v2, NP500, H1, and W1."""
    blocked: set[str] = set()
    sources: dict[str, int] = {}
    splits_dir = root / "data/splits"
    if (splits_dir / "queries.parquet").is_file():
        ks = held_out_keys(splits_dir, structures=root / "data/corpus/structures.parquet").tolist()
        blocked.update(ks)
        sources["data/splits"] = len(ks)
    for label, rel, col in (
        ("series-guard-v2", "data/bench/series-guard/v2/held-corpus.parquet", "key"),
        ("np500", "data/tmp/setrank_20261124/cv/np500.queries.parquet", "metric_key"),
        ("h1-k128", "data/tmp/iso_unified_20261124/eval/h1-k128/bags.parquet", "truth_key"),
        ("w1", "data/tmp/iso_unified_20261124/eval/w1/bags.parquet", "truth_key"),
    ):
        p = root / rel
        if p.is_file():
            ks = pl.read_parquet(p, columns=[col])[col].drop_nulls().to_list()
            blocked.update(ks)
            sources[label] = len(ks)
    digest = hashlib.sha256("\n".join(sorted(blocked)).encode()).hexdigest()
    return blocked, {"n_blocked_keys": len(blocked), "sha256": digest, "sources": sources}


def _str_hashes(keys: pl.Series) -> np.ndarray:
    return (
        pl.DataFrame({"k": keys})
        .select(pl.col("k").hash(seed=0).reinterpret(signed=True))
        .to_series()
        .to_numpy()
        .astype(np.int64)
    )


def _scan_energy_features(mz: np.ndarray, w: np.ndarray, pmz: float) -> np.ndarray:
    """4 density-invariant spectral shape features: `[norm_entropy, max_w, low_mz_frac, mean_rel_loss]`."""
    out = np.zeros(4, dtype=np.float32)
    if len(w) == 0:
        return out
    pmz_f = float(pmz) if np.isfinite(pmz) else 1.0
    pmz_safe = max(pmz_f, 1.0)
    w64 = w.astype(np.float64, copy=False)
    mz64 = mz.astype(np.float64, copy=False)
    ok = np.isfinite(w64) & (w64 > 0.0) & np.isfinite(mz64)
    if not np.any(ok):
        return out
    wp = w64[ok]
    mzp = mz64[ok]
    s = float(wp.sum())
    if not np.isfinite(s) or s <= 0.0:
        return out
    p = wp / s
    ent = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
    out[0] = np.float32(ent / max(np.log(max(len(p), 2)), 1.0))
    out[1] = np.float32(p.max())
    out[2] = np.float32(p[mzp < 0.5 * pmz_safe].sum())
    out[3] = np.float32(np.clip(((pmz_f - mzp) / pmz_safe * p).sum(), -0.5, 1.5))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _pack_graph_records_host(
    g_data: np.ndarray,
    g_off: np.ndarray,
    atoms: np.ndarray,
    bonds: np.ndarray,
    a_max: int,
    row_len: int = 136,
) -> dict[str, np.ndarray]:
    """Pack `N_mol` unique batch molecules into `GraphEncoder` + `mol_bond_adj (N_mol, a_max, a_max)` arrays."""
    N = len(atoms)
    # Clamp atom count <= row_len - 1 (all corpus/decoy molecules have <= 128 atoms)
    sizes = 1 + atoms.astype(np.int64)
    # First-fit packing into rows of `row_len`
    max_rows = max(1, N)
    row, start = pack_first_fit(sizes, row_len, max_rows)
    raw_rows = int(row.max()) + 1 if N > 0 and (row >= 0).any() else 1
    # Bucket row count to multiples of 32 so torch.compile sees <= 3 shapes and never recompiles
    n_rows = ((raw_rows + 31) // 32) * 32 if N >= 64 else raw_rows
    B_cap = BONDS_PER_TOKEN * row_len

    g_feat = np.zeros((n_rows * row_len, N_ATOM_FEAT), dtype=np.uint8)
    g_kind = np.zeros((n_rows * row_len,), dtype=np.uint8)
    g_mol = np.zeros((n_rows * row_len,), dtype=np.int16)
    g_bond_pos = np.zeros((n_rows, B_cap, 2), dtype=np.uint8)
    g_bond = np.zeros((n_rows, B_cap), dtype=np.uint8)
    g_mol_tok = np.zeros((N,), dtype=np.int32)
    g_tok = np.zeros((N, a_max + 1), dtype=np.int32)
    g_len = np.ones((N,), dtype=np.int16)
    bond_adj = np.zeros((N, a_max, a_max), dtype=np.uint8)

    used_bonds = np.zeros(n_rows, dtype=np.int64)
    for i in range(N):
        r = int(row[i])
        if r < 0:
            continue
        o = int(start[i])
        rec = int(g_off[i])
        n = int(g_data[rec])
        m = int(g_data[rec + 1]) + 256 * int(g_data[rec + 2])
        base = r * row_len + o
        g_kind[base] = 1
        g_mol[base] = i
        g_mol_tok[i] = base
        g_len[i] = 1 + n
        # Fill g_tok[i]: 0 -> glob, 1..min(n, a_max) -> atoms, rest -> base
        g_tok[i, :] = base
        lim = min(n, a_max)
        if lim > 0:
            g_tok[i, 1 : 1 + lim] = base + 1 + np.arange(lim, dtype=np.int32)
            # Self-loop code 5 on valid atoms
            ar = np.arange(lim, dtype=np.int64)
            bond_adj[i, ar, ar] = 5
        at = rec + HEADER
        if n > 0:
            af = g_data[at : at + n * N_ATOM_FEAT].reshape(n, N_ATOM_FEAT)
            g_feat[base + 1 : base + 1 + n] = af
            g_kind[base + 1 : base + 1 + n] = 2
            g_mol[base + 1 : base + 1 + n] = i
        bd = at + n * N_ATOM_FEAT
        bf = bd + 2 * m
        if m > 0 and used_bonds[r] + m <= B_cap:
            b_u = g_data[bd : bd + 2 * m : 2]
            b_v = g_data[bd + 1 : bd + 2 * m : 2]
            b_t = g_data[bf : bf + m * N_BOND_FEAT : N_BOND_FEAT]
            e0 = int(used_bonds[r])
            g_bond_pos[r, e0 : e0 + m, 0] = o + 1 + b_u
            g_bond_pos[r, e0 : e0 + m, 1] = o + 1 + b_v
            g_bond[r, e0 : e0 + m] = b_t
            used_bonds[r] += m
            # Fill dense (a_max, a_max) bond adjacency for bidirectional Atom<-Peak bond propagation
            in_b = (b_u < a_max) & (b_v < a_max)
            if in_b.any():
                uu = b_u[in_b].astype(np.int64)
                vv = b_v[in_b].astype(np.int64)
                tt = np.clip(b_t[in_b], 1, 4)
                bond_adj[i, uu, vv] = tt
                bond_adj[i, vv, uu] = tt

    return {
        "g_feat": g_feat,
        "g_kind": g_kind,
        "g_mol": g_mol,
        "g_bond_pos": g_bond_pos,
        "g_bond": g_bond,
        "g_mol_tok": g_mol_tok,
        "g_tok": g_tok,
        "g_len": g_len,
        "mol_bond_adj": bond_adj,
    }


@dataclass
class CorpusIndex:
    """In-memory compact index over clean multi-owner + single-owner same-formula groups, spectra, and leak-safe decoys."""

    # Multi-owner formula groups (each has >= 2 clean owners with >= 1 eligible spectrum)
    grp_owner_off: np.ndarray  # (G+1,)
    grp_owners: np.ndarray  # (N_mo,) corpus mol_ids (source=0)
    grp_decoy_off: np.ndarray  # (G+1,)
    grp_decoys: np.ndarray  # (N_dec,) decoy rows (source=1)
    grp_formula: np.ndarray  # (G, N_ELEMENTS) int16
    grp_weights: np.ndarray  # (G,) float64 sampling probs (mass/NP-balanced!)

    # Per-owner eligible spectrum lists (indices into SpectrumPart rows 0..N_el-1)
    owner_spec_off: np.ndarray  # (N_corpus+1,)
    owner_spec_rows: np.ndarray  # (N_clean_spec,) index into SpectrumPart
    owner_hash: np.ndarray  # (N_corpus,) int64 metric_key hash
    owner_weight: np.ndarray  # (N_corpus,) float64 (downweights e180-only synthetic structures!)
    decoy_hash: np.ndarray  # (N_dec_table,) int64 metric_key hash

    # Per-owner leak-safe hard near-isomer rivals (src=6: switch1 1-2-switch edits, src=5: generated_far)
    owner_sw_off: np.ndarray  # (N_corpus+1,)
    owner_sw_rows: np.ndarray  # (N_sw,) row indices into switch1.parquet (src=6)
    sw_hash: np.ndarray  # (N_sw_table,) int64 metric_key hash
    owner_gen_off: np.ndarray  # (N_corpus+1,)
    owner_gen_rows: np.ndarray  # (N_gen,) row indices into generated_far.parquet (src=5)
    gen_hash: np.ndarray  # (N_gen_table,) int64 metric_key hash

    # Spectrum metadata aligned to SpectrumPart row `p`
    sp_precursor_mz: np.ndarray  # (N_el,) float64
    sp_adduct_id: np.ndarray  # (N_el,) int32
    sp_polarity: np.ndarray  # (N_el,) int8 (0=neg, 1=pos, 2=unk)
    sp_ce: np.ndarray  # (N_el, MAX_CE_VALUES) float32
    adduct_deltas: np.ndarray  # (N_adducts, 2) float64
    receipt: dict

    # Single-owner formula groups (v6: restores all ~22.4k clean single-owner molecules with >=1 same-formula rival!)
    so_owners: np.ndarray | None = None  # (G_so,) corpus mol_ids (source=0)
    so_decoy_off: np.ndarray | None = None  # (G_so+1,)
    so_decoys: np.ndarray | None = None  # (N_so_dec,) decoy rows (source=1)
    so_formula: np.ndarray | None = None  # (G_so, N_ELEMENTS) int16
    so_weights: np.ndarray | None = None  # (G_so,) float64 mass/NP-balanced sampling probs
    sp_adduct_weight: np.ndarray | None = None  # (N_el,) float32 mild minor-adduct boost
    # Cross-instrument & cross-polarity bridge pools (DualPol-Bridge: ALL clean owners incl. single-owners!)
    sp_domain_id: np.ndarray | None = None  # (N_el,) int8 physical instrument domain id
    bridge_dom_owners: np.ndarray | None = None  # (N_dom_br,) clean owners with >=2 distinct domains
    bridge_dom_weights: np.ndarray | None = None  # (N_dom_br,) float64 sampling weights
    bridge_pol_owners: np.ndarray | None = None  # (N_pol_br,) clean owners with both pos & neg scans
    bridge_pol_weights: np.ndarray | None = None  # (N_pol_br,) float64 sampling weights
    sp_charge: np.ndarray | None = None  # (N_el,) int8 exact adduct charge (for Filter C |z|==1 exemption)
    # Pre-ranked top-K Tanimoto-hard clean `mols1` DB decoy rows per corpus owner (`(N_corpus, K_hard)` int32, -1=pad)
    owner_hard_dec: np.ndarray | None = None
    # Unified mass-sorted formula-group lookup for fast 10-20 ppm cross-formula negative sampling
    xf_formula: np.ndarray | None = None  # (G_all, N_ELEMENTS) int16
    xf_is_mo: np.ndarray | None = None  # (G_all,) bool
    xf_local_id: np.ndarray | None = None  # (G_all,) int32
    xf_order: np.ndarray | None = None  # (G_all,) int32 (indices into 0..G_all-1 sorted by mass)
    xf_mass_sorted: np.ndarray | None = None  # (G_all,) float64


def _mass_balanced_weights(
    raw_w: np.ndarray,
    masses: np.ndarray,
    bin_probs: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Reweight groups across `<400`, `400-550`, `550-650`, `>=650` Da while preserving relative weights inside each bin."""
    w = np.maximum(np.asarray(raw_w, dtype=np.float64), 1e-12)
    if len(w) == 0:
        return w
    if bin_probs is None:
        return w / w.sum()
    edges = ((0.0, 400.0), (400.0, 550.0), (550.0, 650.0), (650.0, 1e18))
    out = np.zeros_like(w)
    for (lo, hi), p_bin in zip(edges, bin_probs, strict=True):
        m = (masses >= lo) & (masses < hi)
        if m.any() and p_bin > 0.0:
            s = float(w[m].sum())
            if s > 0.0:
                out[m] = float(p_bin) * (w[m] / s)
    tot = float(out.sum())
    return out / tot if tot > 0.0 else w / w.sum()


def _mine_tanimoto_hard_decoys(
    m0: MoleculePart,
    m1: MoleculePart,
    n_corpus: int,
    grp_owner_off: np.ndarray,
    grp_owners: np.ndarray,
    grp_decoy_off: np.ndarray,
    grp_decoys: np.ndarray,
    so_owners: np.ndarray,
    so_decoy_off: np.ndarray,
    so_decoys: np.ndarray,
    k_hard: int = 12,
) -> np.ndarray:
    """Fast Numba top-K full-FP_DIM count-Tanimoto (Ruzicka) `mols1` DB decoy ranking per clean owner."""
    from numba import njit, prange

    fp_dim = int(FP_DIM)

    @njit(parallel=True, cache=True)
    def _rank_groups(
        g_own_off: np.ndarray,
        g_owns: np.ndarray,
        g_dec_off: np.ndarray,
        g_decs: np.ndarray,
        m0_r2p: np.ndarray,
        m0_off: np.ndarray,
        m0_idx: np.ndarray,
        m0_val: np.ndarray,
        m1_r2p: np.ndarray,
        m1_off: np.ndarray,
        m1_idx: np.ndarray,
        m1_val: np.ndarray,
        out_hard: np.ndarray,
        k: int,
        dim: int,
    ) -> None:
        G = len(g_own_off) - 1
        for g in prange(G):
            d0 = g_dec_off[g]
            d1 = g_dec_off[g + 1]
            n_d = d1 - d0
            o0 = g_own_off[g]
            o1 = g_own_off[g + 1]
            if n_d <= 0 or o1 <= o0:
                continue
            dec_row = np.empty(n_d, dtype=np.int32)
            dec_lo = np.empty(n_d, dtype=np.int64)
            dec_hi = np.empty(n_d, dtype=np.int64)
            dec_sum = np.zeros(n_d, dtype=np.int32)
            for j in range(n_d):
                dr = g_decs[d0 + j]
                dec_row[j] = np.int32(dr)
                dp = m1_r2p[dr]
                if dp >= 0:
                    lo_d = m1_off[dp]
                    hi_d = m1_off[dp + 1]
                    dec_lo[j] = lo_d
                    dec_hi[j] = hi_d
                    s_d = np.int32(0)
                    for p in range(lo_d, hi_d):
                        b = int(m1_idx[p])
                        v = np.int32(m1_val[p])
                        if 0 <= b < dim and v > 0:
                            s_d += v
                    dec_sum[j] = s_d
                else:
                    dec_lo[j] = 0
                    dec_hi[j] = 0
            own_cnt = np.zeros(dim, dtype=np.int32)
            top_r = np.empty(k, dtype=np.int32)
            top_t = np.empty(k, dtype=np.float32)
            for oi in range(o0, o1):
                mid = g_owns[oi]
                op = m0_r2p[mid]
                if op < 0:
                    continue
                lo_o = m0_off[op]
                hi_o = m0_off[op + 1]
                own_sum = np.int32(0)
                for p in range(lo_o, hi_o):
                    b = int(m0_idx[p])
                    v = np.int32(m0_val[p])
                    if 0 <= b < dim and v > 0:
                        own_cnt[b] += v
                        own_sum += v
                if own_sum <= 0:
                    for p in range(lo_o, hi_o):
                        b = int(m0_idx[p])
                        if 0 <= b < dim:
                            own_cnt[b] = np.int32(0)
                    continue
                n_fill = 0
                min_pos = 0
                min_val = np.float32(-1.0)
                for j in range(n_d):
                    dsum = dec_sum[j]
                    if dsum <= 0:
                        continue
                    lo_d = dec_lo[j]
                    hi_d = dec_hi[j]
                    inter = np.int32(0)
                    for p in range(lo_d, hi_d):
                        b = int(m1_idx[p])
                        if 0 <= b < dim:
                            ov = own_cnt[b]
                            if ov > 0:
                                dv = np.int32(m1_val[p])
                                if dv > 0:
                                    inter += ov if ov < dv else dv
                    denom = own_sum + dsum - inter
                    tan = np.float32(inter) / np.float32(denom) if denom > 0 else np.float32(0.0)
                    if n_fill < k:
                        top_r[n_fill] = dec_row[j]
                        top_t[n_fill] = tan
                        n_fill += 1
                        if n_fill == k:
                            mp = 0
                            mv = top_t[0]
                            for t in range(1, k):
                                if top_t[t] < mv:
                                    mv = top_t[t]
                                    mp = t
                            min_pos = mp
                            min_val = mv
                    elif tan > min_val:
                        top_r[min_pos] = dec_row[j]
                        top_t[min_pos] = tan
                        mp = 0
                        mv = top_t[0]
                        for t in range(1, k):
                            if top_t[t] < mv:
                                mv = top_t[t]
                                mp = t
                        min_pos = mp
                        min_val = mv
                for p in range(lo_o, hi_o):
                    b = int(m0_idx[p])
                    if 0 <= b < dim:
                        own_cnt[b] = np.int32(0)
                # Insertion sort descending by count-Tanimoto (Ruzicka)
                for a in range(1, n_fill):
                    kr = top_r[a]
                    kt = top_t[a]
                    b_i = a - 1
                    while b_i >= 0 and top_t[b_i] < kt:
                        top_r[b_i + 1] = top_r[b_i]
                        top_t[b_i + 1] = top_t[b_i]
                        b_i -= 1
                    top_r[b_i + 1] = kr
                    top_t[b_i + 1] = kt
                for a in range(n_fill):
                    out_hard[mid, a] = top_r[a]

    out_hard = np.full((n_corpus, k_hard), -1, dtype=np.int32)
    m0_rows = np.asarray(m0.rows, dtype=np.int64)
    m0_r2p = np.full(max(n_corpus, int(m0_rows.max()) + 1 if len(m0_rows) else 1), -1, dtype=np.int64)
    m0_r2p[m0_rows] = np.arange(len(m0_rows), dtype=np.int64)
    m1_rows = np.asarray(m1.rows, dtype=np.int64)
    max_d = max(
        int(m1_rows.max()) + 1 if len(m1_rows) else 1,
        int(grp_decoys.max()) + 1 if len(grp_decoys) else 1,
        int(so_decoys.max()) + 1 if len(so_decoys) else 1,
    )
    m1_r2p = np.full(max_d, -1, dtype=np.int64)
    m1_r2p[m1_rows] = np.arange(len(m1_rows), dtype=np.int64)

    m0_off = np.asarray(m0.fp_off, dtype=np.int64)
    m0_idx = np.asarray(m0.fp_idx, dtype=np.int16)
    m0_val = np.asarray(m0.fp_val, dtype=np.uint8)
    m1_off = np.asarray(m1.fp_off, dtype=np.int64)
    m1_idx = np.asarray(m1.fp_idx, dtype=np.int16)
    m1_val = np.asarray(m1.fp_val, dtype=np.uint8)

    if len(grp_owners) > 0 and len(grp_decoys) > 0:
        _rank_groups(
            grp_owner_off, grp_owners, grp_decoy_off, grp_decoys,
            m0_r2p, m0_off, m0_idx, m0_val,
            m1_r2p, m1_off, m1_idx, m1_val,
            out_hard, k_hard, fp_dim,
        )
    if len(so_owners) > 0 and len(so_decoys) > 0:
        so_own_off = np.arange(len(so_owners) + 1, dtype=np.int64)
        _rank_groups(
            so_own_off, so_owners, so_decoy_off, so_decoys,
            m0_r2p, m0_off, m0_idx, m0_val,
            m1_r2p, m1_off, m1_idx, m1_val,
            out_hard, k_hard, fp_dim,
        )
    return out_hard


def build_corpus_index(
    mols0_dir: Path = DEFAULT_MOLS0,
    mols1_dir: Path = DEFAULT_MOLS1,
    spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
    s1p_excl_path: Path = DEFAULT_S1P_EXCL,
    root: Path = ROOT,
    *,
    mols5_dir: Path | None = DEFAULT_MOLS5,
    mols6_dir: Path | None = DEFAULT_MOLS6,
    include_hard_rivals: bool = True,
    include_single_owners: bool = True,
    e180_weight: float = 0.25,
    mo_mass_bin_probs: tuple[float, float, float, float] | None = (0.70, 0.20, 0.035, 0.065),
    so_mass_bin_probs: tuple[float, float, float, float] | None = (0.38, 0.32, 0.13, 0.17),
    minor_adduct_boost: float = 2.0,
    domain_rebalance: bool = False,
    domain_weights: tuple[float, float, float, float] = DEFAULT_DOMAIN_WEIGHTS,
    mine_hard_db_decoys: bool = False,
    hard_db_k: int = 12,
    use_clean_series_guard: bool = True,
    v4_copy_scans_path: Path | None = DEFAULT_V4_COPY_SCANS,
) -> CorpusIndex:
    """Build airtight leak-safe multi-owner + single-owner formula index from existing disk tables (~3 s on CPU)."""
    blocked, blk_rec = build_blocked_keys(root)
    sp_excl = set(np.load(s1p_excl_path).tolist()) if s1p_excl_path.is_file() else set()

    # Strictest V4 zero-exposure closure: CLEAN_SERIES (series-guard-v2 + weights-v3 + WFSR/Tuebingen) + Omni-V4 copy veto!
    cs_excl = None
    cs_rec: dict = {}
    if use_clean_series_guard and (root / "data/bench/series-guard/v2/held-corpus.parquet").is_file():
        cs_excl = held_panel_exclusion(CLEAN_SERIES, corpus=root / "data/corpus", bench=root / "data/bench")
        cs_keys = cs_excl.keys.drop_nulls().to_list()
        blocked.update(cs_keys)
        sp_excl.update(cs_excl.mols.tolist())
        cs_rec = {
            "panels": list(CLEAN_SERIES),
            "n_held_mols": int(len(cs_excl.mols)),
            "n_held_keys": int(len(cs_keys)),
            "n_held_spectra": int(cs_excl.spectra.sum()),
        }

    v4_copy_scans: np.ndarray | None = None
    v4_copy_rec: dict = {}
    if v4_copy_scans_path is not None and Path(v4_copy_scans_path).is_file():
        v4_p = Path(v4_copy_scans_path)
        v4_copy_scans = np.load(v4_p).astype(np.int64)
        v4_copy_rec = {
            "path": str(v4_p),
            "n_scans": int(len(v4_copy_scans)),
            "sha256": hashlib.sha256(v4_p.read_bytes()).hexdigest(),
        }

    struct = pl.read_parquet(root / "data/corpus/structures.parquet", columns=["mol_id", "key", "formula", "libs"])
    n_corpus = struct.height
    owner_hash = _str_hashes(struct["key"])
    is_e180_only = np.fromiter((libs == ["enveda-180"] for libs in struct["libs"].to_list()), dtype=np.bool_, count=n_corpus)
    owner_weight = np.where(is_e180_only, float(e180_weight), 1.0).astype(np.float64)

    # Guarantee every active owner exists in prebuilt `mols0` and every DB decoy exists in prebuilt `mols1`
    m0_rows = np.asarray(MoleculePart.open(Path(mols0_dir)).rows, dtype=np.int64)
    in_m0 = np.zeros(n_corpus, dtype=np.bool_)
    in_m0[m0_rows[(m0_rows >= 0) & (m0_rows < n_corpus)]] = True
    st_clean = struct.filter(
        pl.Series(in_m0) & (~pl.col("key").is_in(list(blocked))) & (~pl.col("mol_id").is_in(list(sp_excl)))
    )
    clean_mols = np.sort(st_clean["mol_id"].to_numpy().astype(np.int64))

    # Load eligible spectrum part + spectra metadata
    sp_part = SpectrumPart.open(spectra_part_dir)
    el_spec = np.asarray(sp_part.spec, dtype=np.int64)
    sp_store = SpectrumStore(root / "data/corpus/spectra_store")
    meta = pl.read_parquet(
        root / "data/corpus/spectra_store/meta.parquet",
        columns=["mol_id", "precursor_mz", "adduct_id", "mode", "lib", "domain_id"],
    )
    meta_mol = meta["mol_id"].to_numpy().astype(np.int64)
    el_mol = meta_mol[el_spec]

    # Filter to clean training molecules AND clean physical scans (CLEAN_SERIES + Omni-V4 copy veto)
    in_clean = np.isin(el_mol, clean_mols)
    if cs_excl is not None:
        in_clean &= ~cs_excl.spectra[el_spec]
    if v4_copy_scans is not None:
        in_clean &= ~np.isin(el_spec, v4_copy_scans)
    # Build per-owner CSR of SpectrumPart row indices `p` (0..len(el_spec)-1)
    p_clean = np.flatnonzero(in_clean).astype(np.int64)
    m_clean = el_mol[p_clean]
    order = np.argsort(m_clean, kind="mergesort")
    p_sorted = p_clean[order]
    m_sorted = m_clean[order]
    counts = np.bincount(m_sorted, minlength=n_corpus)
    owner_spec_off = np.zeros(n_corpus + 1, dtype=np.int64)
    np.cumsum(counts, out=owner_spec_off[1:])

    # Keep only clean owners with >= 1 eligible spectrum and partition into multi-owner (>=2) and single-owner (==1)
    has_spec = np.flatnonzero(counts > 0)
    st_active = st_clean.filter(pl.col("mol_id").is_in(has_spec.tolist()))
    f_all_cnt = st_active.group_by("formula").len()
    f_counts = f_all_cnt.filter(pl.col("len") >= 2).sort("formula")
    formulas_keep = f_counts["formula"].to_list()
    f_to_g = {f: i for i, f in enumerate(formulas_keep)}
    G = len(formulas_keep)

    st_mo = st_active.filter(pl.col("formula").is_in(formulas_keep))
    mo_mids = st_mo["mol_id"].to_numpy().astype(np.int64)
    mo_grps = np.fromiter((f_to_g[f] for f in st_mo["formula"].to_list()), dtype=np.int64, count=st_mo.height)
    mo_ord = np.argsort(mo_grps, kind="mergesort")
    mo_mids_s = mo_mids[mo_ord]
    mo_cnt = np.bincount(mo_grps[mo_ord], minlength=G)
    grp_owner_off = np.zeros(G + 1, dtype=np.int64)
    np.cumsum(mo_cnt, out=grp_owner_off[1:])

    # Extract each multi-owner formula group's (16,) int16 element vector directly from sp_part.formula!
    grp_formula = np.zeros((G, N_ELEMENTS), dtype=np.int16)
    for g in range(G):
        mid0 = mo_mids_s[grp_owner_off[g]]
        p0 = p_sorted[owner_spec_off[mid0]]
        grp_formula[g] = sp_part.formula[p0]

    # Active clean owner mask for hard near-isomer rivals (`switch1` & `generated_far`): MO + (optional) SO!
    active_clean_mask = np.zeros(n_corpus, dtype=np.bool_)
    if include_single_owners:
        active_clean_mask[st_active["mol_id"].to_numpy().astype(np.int64)] = True
    else:
        active_clean_mask[mo_mids_s] = True

    def _build_owned_csr(pq_rel: str, part_dir: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty_off = np.zeros(n_corpus + 1, dtype=np.int64)
        empty_arr = np.zeros(0, dtype=np.int64)
        pq_path = root / pq_rel
        if not include_hard_rivals or part_dir is None or not part_dir.is_dir() or not pq_path.is_file():
            return empty_off, empty_arr, empty_arr
        mp = MoleculePart.open(part_dir)
        part_rows = np.asarray(mp.rows, dtype=np.int64)
        sch = pl.read_parquet_schema(pq_path)
        read_cols = [c for c in ("mol_id", "key", "same_formula", "wl_hash") if c in sch]
        tbl = pl.read_parquet(pq_path, columns=read_cols)
        if "wl_hash" in tbl.columns:
            # Novel synthetic 1-switch graphs have key=null & unique wl_hash; use key hash where present else wl_hash!
            k_h = _str_hashes(tbl["key"].fill_null(""))
            wl_h = tbl["wl_hash"].reinterpret(signed=True).to_numpy().astype(np.int64)
            h_all = np.where(tbl["key"].is_not_null().to_numpy(), k_h, wl_h)
        else:
            h_all = _str_hashes(tbl["key"].fill_null(""))
        # Filter strictly to: in prebuilt part, same_formula, owner in clean active set, and NOT in blocked keys!
        part_mask = np.zeros(tbl.height, dtype=np.bool_)
        in_rng = (part_rows >= 0) & (part_rows < tbl.height)
        part_mask[part_rows[in_rng]] = True
        mids_all = tbl["mol_id"].to_numpy().astype(np.int64)
        owner_ok = (mids_all >= 0) & (mids_all < n_corpus) & active_clean_mask[np.clip(mids_all, 0, n_corpus - 1)]
        sf_ok = tbl["same_formula"].fill_null(False).to_numpy().astype(np.bool_)
        not_blk = (~tbl["key"].fill_null("").is_in(list(blocked))).to_numpy().astype(np.bool_)
        keep = part_mask & owner_ok & sf_ok & not_blk
        r_keep = np.flatnonzero(keep).astype(np.int64)
        if len(r_keep) == 0:
            return empty_off, empty_arr, h_all
        m_keep = mids_all[r_keep]
        ord_k = np.argsort(m_keep, kind="mergesort")
        r_s = r_keep[ord_k]
        m_s = m_keep[ord_k]
        cnt = np.bincount(m_s, minlength=n_corpus)
        off = np.zeros(n_corpus + 1, dtype=np.int64)
        np.cumsum(cnt, out=off[1:])
        return off, r_s, h_all

    owner_sw_off, owner_sw_rows, sw_hash = _build_owned_csr("data/decoys/switch1.parquet", mols6_dir)
    owner_gen_off, owner_gen_rows, gen_hash = _build_owned_csr("data/decoys/generated_far.parquet", mols5_dir)

    # Load leak-safe DB decoys (source=1 = data/decoys/decoys.parquet) verified present in prebuilt `mols1`!
    dec = pl.read_parquet(root / "data/decoys/decoys.parquet", columns=["formula", "key", "source"])
    decoy_hash = _str_hashes(dec["key"])
    m1_rows = np.asarray(MoleculePart.open(Path(mols1_dir)).rows, dtype=np.int64)
    in_m1 = np.zeros(dec.height, dtype=np.bool_)
    in_m1[m1_rows[(m1_rows >= 0) & (m1_rows < dec.height)]] = True
    dec_clean = dec.with_row_index("_row").filter(
        pl.Series(in_m1) & (pl.col("source") == "db") & (~pl.col("key").is_in(list(blocked)))
    )

    dec_mo = dec_clean.filter(pl.col("formula").is_in(formulas_keep))
    d_rows = dec_mo["_row"].to_numpy().astype(np.int64)
    d_grps = np.fromiter((f_to_g[f] for f in dec_mo["formula"].to_list()), dtype=np.int64, count=dec_mo.height)
    d_ord = np.argsort(d_grps, kind="mergesort")
    d_rows_s = d_rows[d_ord]
    d_cnt = np.bincount(d_grps[d_ord], minlength=G)
    grp_decoy_off = np.zeros(G + 1, dtype=np.int64)
    np.cumsum(d_cnt, out=grp_decoy_off[1:])

    # Compact per-spectrum arrays indexed by SpectrumPart row `p` (computed before mass-balanced owner weighting!)
    sp_pmz = meta["precursor_mz"].to_numpy().astype(np.float64)[el_spec]
    sp_add = meta["adduct_id"].to_numpy().astype(np.int32)[el_spec]
    sp_dom = meta["domain_id"].to_numpy().astype(np.int8)[el_spec]
    # Derive polarity strictly from adduct charge (matches eval.py `charge > 0 -> 1, < 0 -> 0, else 2` 100%!)
    add_chg = np.asarray(sp_store.adducts.charge, dtype=np.int8)
    sp_chg = np.where((sp_add >= 0) & (sp_add < len(add_chg)), add_chg[np.clip(sp_add, 0, len(add_chg) - 1)], 0)
    sp_pol = np.where(sp_chg > 0, 1, np.where(sp_chg < 0, 0, 2)).astype(np.int8)
    sp_ce = np.asarray(sp_store.ce[el_spec], dtype=np.float32)

    # Optional instrument domain rebalancing (upweights Orbitrap/QTOF/ITFT vs TimsTOF on both owners & scans!)
    sp_dom_w: np.ndarray | None = None
    if domain_rebalance:
        dw_lut = np.ones(16, dtype=np.float32)
        for di, wv in enumerate(domain_weights):
            dw_lut[di] = float(wv)
        sp_dom_w = dw_lut[np.clip(sp_dom, 0, len(dw_lut) - 1)]
        # Reweight each owner by mean domain weight of its clean scans
        if len(p_sorted) > 0:
            own_dom_sum = np.bincount(m_sorted, weights=sp_dom_w[p_sorted].astype(np.float64), minlength=n_corpus)
            own_dom_mean = np.where(counts > 0, own_dom_sum / np.maximum(counts, 1), 1.0)
            owner_weight = owner_weight * own_dom_mean

    # Mass-balanced + NP-balanced sampling weights for MO groups
    em = np.asarray(ELEMENT_MASSES, dtype=np.float64)
    grp_mass = grp_formula.astype(np.float64) @ em
    grp_w_raw = np.add.reduceat(owner_weight[mo_mids_s], grp_owner_off[:-1])
    w_g = _mass_balanced_weights(np.power(np.maximum(grp_w_raw, 1e-6), 0.75), grp_mass, mo_mass_bin_probs)

    # Single-owner groups (v6): restore ALL clean single-owner molecules with >= 1 same-formula rival (DB/switch1/gen_far)!
    so_owners = np.zeros(0, dtype=np.int64)
    so_decoy_off = np.zeros(1, dtype=np.int64)
    so_decoys = np.zeros(0, dtype=np.int64)
    so_formula = np.zeros((0, N_ELEMENTS), dtype=np.int16)
    so_weights = np.zeros(0, dtype=np.float64)
    so_mass_counts: dict[str, int] = {}
    if include_single_owners:
        so_forms_all = f_all_cnt.filter(pl.col("len") == 1).sort("formula")["formula"].to_list()
        if so_forms_all:
            st_so_raw = st_active.filter(pl.col("formula").is_in(so_forms_all)).sort("formula")
            raw_mids = st_so_raw["mol_id"].to_numpy().astype(np.int64)
            raw_forms = st_so_raw["formula"].to_list()
            raw_f2i = {f: i for i, f in enumerate(raw_forms)}
            G_so_raw = len(raw_forms)

            dec_so_raw = dec_clean.filter(pl.col("formula").is_in(so_forms_all))
            sd_rows = dec_so_raw["_row"].to_numpy().astype(np.int64)
            sd_grps = np.fromiter((raw_f2i[f] for f in dec_so_raw["formula"].to_list()), dtype=np.int64, count=dec_so_raw.height)
            sd_ord = np.argsort(sd_grps, kind="mergesort")
            sd_rows_s = sd_rows[sd_ord]
            sd_cnt = np.bincount(sd_grps[sd_ord], minlength=G_so_raw)
            sd_off_raw = np.zeros(G_so_raw + 1, dtype=np.int64)
            np.cumsum(sd_cnt, out=sd_off_raw[1:])

            sw_cnt_so = owner_sw_off[raw_mids + 1] - owner_sw_off[raw_mids]
            gn_cnt_so = owner_gen_off[raw_mids + 1] - owner_gen_off[raw_mids]
            has_rival = (sd_cnt + sw_cnt_so + gn_cnt_so) >= 1
            keep_so = np.flatnonzero(has_rival)
            G_so = len(keep_so)
            if G_so > 0:
                so_owners = raw_mids[keep_so]
                so_formula = np.zeros((G_so, N_ELEMENTS), dtype=np.int16)
                so_dec_chunks: list[np.ndarray] = []
                so_dec_lens = np.zeros(G_so, dtype=np.int64)
                for j, raw_i in enumerate(keep_so.tolist()):
                    mid_j = int(raw_mids[raw_i])
                    p0 = p_sorted[owner_spec_off[mid_j]]
                    so_formula[j] = sp_part.formula[p0]
                    c0, c1 = int(sd_off_raw[raw_i]), int(sd_off_raw[raw_i + 1])
                    if c1 > c0:
                        so_dec_chunks.append(sd_rows_s[c0:c1])
                        so_dec_lens[j] = c1 - c0
                so_decoy_off = np.zeros(G_so + 1, dtype=np.int64)
                np.cumsum(so_dec_lens, out=so_decoy_off[1:])
                so_decoys = np.concatenate(so_dec_chunks) if so_dec_chunks else np.zeros(0, dtype=np.int64)
                so_mass = so_formula.astype(np.float64) @ em
                so_weights = _mass_balanced_weights(owner_weight[so_owners], so_mass, so_mass_bin_probs)
                for lo, hi, lbl in ((0.0, 400.0, "<400"), (400.0, 550.0, "400-550"), (550.0, 650.0, "550-650"), (650.0, 1e18, ">=650")):
                    so_mass_counts[lbl] = int(((so_mass >= lo) & (so_mass < hi)).sum())

    # Unified mass-sorted formula-group index for fast 10-20 ppm cross-formula negative sampling
    xf_formula = np.vstack([grp_formula, so_formula]) if len(so_formula) > 0 else grp_formula.copy()
    xf_is_mo = np.r_[np.ones(G, dtype=np.bool_), np.zeros(len(so_owners), dtype=np.bool_)]
    xf_local_id = np.r_[np.arange(G, dtype=np.int32), np.arange(len(so_owners), dtype=np.int32)]
    xf_mass_all = xf_formula.astype(np.float64) @ em
    xf_order = np.argsort(xf_mass_all, kind="mergesort").astype(np.int32)
    xf_mass_sorted = xf_mass_all[xf_order]

    # Optional Numba top-K Tanimoto-hard `mols1` DB decoy ranking per clean owner (0 RDKit!)
    owner_hard_dec: np.ndarray | None = None
    if mine_hard_db_decoys:
        owner_hard_dec = _mine_tanimoto_hard_decoys(
            MoleculePart.open(Path(mols0_dir)),
            MoleculePart.open(Path(mols1_dir)),
            n_corpus,
            grp_owner_off,
            mo_mids_s,
            grp_decoy_off,
            d_rows_s,
            so_owners,
            so_decoy_off,
            so_decoys,
            k_hard=int(hard_db_k),
        )

    # Clean cross-instrument (>=2 distinct domains) and cross-polarity (both pos & neg) bridge pools across ALL clean owners!
    clean_active_mids = st_active["mol_id"].to_numpy().astype(np.int64)
    dom_owners_list: list[int] = []
    dom_w_list: list[float] = []
    pol_owners_list: list[int] = []
    pol_w_list: list[float] = []
    for m_id in clean_active_mids.tolist():
        s0, s1 = int(owner_spec_off[m_id]), int(owner_spec_off[m_id + 1])
        if s1 - s0 < 2:
            continue
        ps_m = p_sorted[s0:s1]
        ds_m = sp_dom[ps_m]
        pls_m = sp_pol[ps_m]
        is_heavy = float(sp_pmz[ps_m[0]]) >= 550.0
        base_w = float(owner_weight[m_id]) * (1.5 if is_heavy else 1.0)
        if np.any(ds_m != ds_m[0]):
            dom_owners_list.append(m_id)
            dom_w_list.append(base_w)
        if np.any(pls_m == 1) and np.any(pls_m == 0):
            pol_owners_list.append(m_id)
            pol_w_list.append(base_w)
    bridge_dom_owners = np.asarray(dom_owners_list, dtype=np.int64)
    bridge_dom_weights = np.asarray(dom_w_list, dtype=np.float64)
    if len(bridge_dom_weights) > 0:
        bridge_dom_weights /= bridge_dom_weights.sum()
    bridge_pol_owners = np.asarray(pol_owners_list, dtype=np.int64)
    bridge_pol_weights = np.asarray(pol_w_list, dtype=np.float64)
    if len(bridge_pol_weights) > 0:
        bridge_pol_weights /= bridge_pol_weights.sum()

    # Mild adduct boost on multi-adduct owners so [M+Na]+/[M+NH4]+/[M+CH2O2-H]-/[M+Cl]- aren't drowned by [M+H]+!
    add_names = list(sp_store.adducts.names)
    add_w_lut = np.full(len(add_names) + 1, float(minor_adduct_boost), dtype=np.float32)
    for a_i, nm in enumerate(add_names):
        if nm == "[M+H]+":
            add_w_lut[a_i] = 1.0
        elif nm == "[M-H]-":
            add_w_lut[a_i] = 1.4
    sp_add_w = add_w_lut[np.clip(sp_add, 0, len(add_names))]
    if sp_dom_w is not None:
        sp_add_w = (sp_add_w * sp_dom_w).astype(np.float32)

    n_add = len(sp_store.adducts.charge)
    add_deltas = np.full((n_add + 1, 2), np.nan, dtype=np.float64)
    for a in range(n_add):
        add_deltas[a] = ion_deltas(int(sp_store.adducts.charge[a]), float(sp_store.adducts.carrier_mass[a]))

    rec = {
        "blocked": blk_rec,
        "clean_series": cs_rec,
        "v4_copy_scans": v4_copy_rec,
        "s1p_excluded_mols": len(sp_excl),
        "n_clean_owners": len(has_spec),
        "n_clean_spectra": int(len(p_sorted)),
        "n_multi_owner_groups": G,
        "n_multi_owner_mols": int(len(mo_mids_s)),
        "n_single_owner_mols": int(len(so_owners)),
        "so_mass_counts": so_mass_counts,
        "n_bridge_dom_owners": int(len(bridge_dom_owners)),
        "n_bridge_pol_owners": int(len(bridge_pol_owners)),
        "n_clean_db_decoys_mo": int(len(d_rows_s)),
        "n_clean_db_decoys_so": int(len(so_decoys)),
        "n_clean_switch1": int(len(owner_sw_rows)),
        "n_clean_generated": int(len(owner_gen_rows)),
        "e180_weight": float(e180_weight),
        "mo_mass_bin_probs": list(mo_mass_bin_probs) if mo_mass_bin_probs is not None else None,
        "so_mass_bin_probs": list(so_mass_bin_probs) if so_mass_bin_probs is not None else None,
        "minor_adduct_boost": float(minor_adduct_boost),
        "domain_rebalance": bool(domain_rebalance),
        "domain_weights": list(domain_weights) if domain_rebalance else None,
        "mine_hard_db_decoys": bool(mine_hard_db_decoys),
        "n_owners_with_hard_db": int((owner_hard_dec[:, 0] >= 0).sum()) if owner_hard_dec is not None else 0,
    }
    return CorpusIndex(
        grp_owner_off=grp_owner_off,
        grp_owners=mo_mids_s,
        grp_decoy_off=grp_decoy_off,
        grp_decoys=d_rows_s,
        grp_formula=grp_formula,
        grp_weights=w_g,
        owner_spec_off=owner_spec_off,
        owner_spec_rows=p_sorted,
        owner_hash=owner_hash,
        owner_weight=owner_weight,
        decoy_hash=decoy_hash,
        owner_sw_off=owner_sw_off,
        owner_sw_rows=owner_sw_rows,
        sw_hash=sw_hash,
        owner_gen_off=owner_gen_off,
        owner_gen_rows=owner_gen_rows,
        gen_hash=gen_hash,
        sp_precursor_mz=sp_pmz,
        sp_adduct_id=sp_add,
        sp_polarity=sp_pol,
        sp_ce=sp_ce,
        adduct_deltas=add_deltas,
        receipt=rec,
        so_owners=so_owners,
        so_decoy_off=so_decoy_off,
        so_decoys=so_decoys,
        so_formula=so_formula,
        so_weights=so_weights,
        sp_adduct_weight=sp_add_w,
        sp_domain_id=sp_dom,
        bridge_dom_owners=bridge_dom_owners,
        bridge_dom_weights=bridge_dom_weights,
        bridge_pol_owners=bridge_pol_owners,
        bridge_pol_weights=bridge_pol_weights,
        sp_charge=sp_chg,
        owner_hard_dec=owner_hard_dec,
        xf_formula=xf_formula,
        xf_is_mo=xf_is_mo,
        xf_local_id=xf_local_id,
        xf_order=xf_order,
        xf_mass_sorted=xf_mass_sorted,
    )


def _split_disjoint_views(
    avail_p: np.ndarray,
    sp_dom: np.ndarray | None,
    sp_pol: np.ndarray,
    rng: np.random.Generator,
    *,
    mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Split a molecule's scan pool into two disjoint view pools.

    Returns `(pool_a, pool_b, is_disjoint, kind)` where `kind`:
      0 = single scan (not disjoint), 1 = cross-domain, 2 = cross-polarity, 3 = random disjoint scans.
    """
    n = len(avail_p)
    if n < 2:
        return avail_p, avail_p, False, 0

    if mode in ("auto", "dom") and sp_dom is not None:
        doms = sp_dom[avail_p]
        u_doms = np.unique(doms)
        if len(u_doms) >= 2:
            pick_d = rng.choice(u_doms, size=2, replace=False)
            pa = avail_p[doms == pick_d[0]]
            pb = avail_p[doms == pick_d[1]]
            if len(pa) > 0 and len(pb) > 0:
                return pa, pb, True, 1

    if mode in ("auto", "pol"):
        pols = sp_pol[avail_p]
        pos_p = avail_p[pols == 1]
        neg_p = avail_p[pols == 0]
        if len(pos_p) > 0 and len(neg_p) > 0:
            if rng.random() < 0.5:
                return pos_p, neg_p, True, 2
            return neg_p, pos_p, True, 2

    perm = avail_p[rng.permutation(n)]
    mid = max(1, n // 2)
    return perm[:mid], perm[mid:], True, 3


def _sample_exchangeable_formula_caps(
    rng: np.random.Generator,
    total_slots: int,
    n_wrong: int,
    min_per_formula: int = 1,
    max_per_formula: int | None = None,
) -> tuple[int, list[int]]:
    """Draw strictly exchangeable feasible slot capacities `(true_cap, wrong_caps)` under shared bounds.

    Every formula (true and each wrong formula) receives a uniformly permuted part of a random
    bounded composition of `T = min(total_slots, n_f * ub)` into `n_f = 1 + n_wrong` parts in
    `[min_per_formula, ub]`. Raises `ValueError` on infeasible inputs so callers can never silently
    violate slot budgets or favor the true formula.
    """
    n_wrong_i = int(n_wrong)
    total_i = int(total_slots)
    lb = int(min_per_formula)
    if n_wrong_i < 0:
        raise ValueError(f"n_wrong must be >= 0, got {n_wrong_i}")
    if lb < 1:
        raise ValueError(f"min_per_formula must be >= 1, got {lb}")
    n_f = 1 + n_wrong_i
    if n_f * lb > total_i:
        raise ValueError(
            f"Infeasible formula caps: n_f={n_f} * min_per_formula={lb} > total_slots={total_i}"
        )
    if max_per_formula is not None:
        ub = int(max_per_formula)
        if ub < lb:
            raise ValueError(
                f"Infeasible formula caps: max_per_formula={ub} < min_per_formula={lb}"
            )
        eff_total = min(total_i, n_f * ub)
    else:
        ub = total_i - (n_f - 1) * lb
        eff_total = total_i

    if n_f == 1:
        return eff_total, []

    rem = eff_total - n_f * lb
    cap_rem = ub - lb
    if rem == 0:
        parts = [lb] * n_f
    elif rem == n_f * cap_rem:
        parts = [ub] * n_f
    elif n_f == 2:
        r_lo = max(0, rem - cap_rem)
        r_hi = min(cap_rem, rem)
        r0 = int(rng.integers(r_lo, r_hi + 1))
        parts = [lb + r0, lb + (rem - r0)]
    elif rem <= cap_rem:
        # Unbounded stars-and-bars is exact when no part can exceed `cap_rem`.
        cuts = np.sort(rng.choice(rem + n_f - 1, size=n_f - 1, replace=False))
        ext = np.concatenate(([-1], cuts, [rem + n_f - 1]))
        parts = [int(lb + (ext[i + 1] - ext[i] - 1)) for i in range(n_f)]
        rng.shuffle(parts)
    else:
        # Exact uniform bounded-composition sampling via tiny DP over (k, sum)
        dp = np.zeros((n_f + 1, rem + 1), dtype=np.float64)
        dp[0, 0] = 1.0
        for k_i in range(1, n_f + 1):
            for s_i in range(rem + 1):
                lo_prev = max(0, s_i - cap_rem)
                dp[k_i, s_i] = dp[k_i - 1, lo_prev : s_i + 1].sum()
        parts = []
        s_rem = rem
        for k_i in range(n_f, 0, -1):
            v_lo = max(0, s_rem - (k_i - 1) * cap_rem)
            v_hi = min(cap_rem, s_rem)
            weights = np.array([dp[k_i - 1, s_rem - v] for v in range(v_lo, v_hi + 1)], dtype=np.float64)
            probs = weights / weights.sum()
            v_pick = int(v_lo + int(rng.choice(len(weights), p=probs)))
            parts.append(lb + v_pick)
            s_rem -= v_pick
        rng.shuffle(parts)
    return int(parts[0]), [int(x) for x in parts[1:]]


class TreeCrossBatchDataset(IterableDataset):
    """Infinite donor-centered + single-owner multi-scan batch generator (runs in DataLoader worker with zero GPU usage)."""

    def __init__(
        self,
        index: CorpusIndex,
        mols0_dir: Path = DEFAULT_MOLS0,
        mols1_dir: Path = DEFAULT_MOLS1,
        spectra_part_dir: Path = DEFAULT_SPECTRA_PART,
        *,
        u_groups: int = 32,
        u_single_owner: int = 6,
        k_mem: int = 2,
        cands: int = 16,
        p_max: int = 96,
        s_max: int = 4,
        a_max: int = 96,
        single_scan_prob: float = 0.35,
        ce_dropout: float = 0.50,
        trunc_prob: float = 0.40,
        max_corpus_rivals: int = 4,
        n_switch_per_owner: int = 2,
        n_gen_per_owner: int = 1,
        n_switch_so: int = 4,
        n_gen_so: int = 2,
        perm_queries: int = 12,
        bridge_pairs: int = 0,
        bridge_s_max: int = 3,
        cv_groups: int = 0,
        smart_so_split: bool = False,
        denoise_mode: str = "raw",
        tanimoto_hard_frac: float = 0.0,
        xform_cand_prob: float = 0.0,
        xform_f_max: int = 4,
        xform_tol_ppm: float = 20.0,
        seed: int = 0,
    ):
        super().__init__()
        self.index = index
        self.mols0_dir = Path(mols0_dir)
        self.mols1_dir = Path(mols1_dir)
        self.spectra_part_dir = Path(spectra_part_dir)
        self.u_groups = u_groups
        self.u_single_owner = int(u_single_owner)
        self.k_mem = k_mem
        self.cands = cands
        self.p_max = p_max
        self.s_max = s_max
        self.a_max = a_max
        self.single_scan_prob = single_scan_prob
        self.ce_dropout = ce_dropout
        self.trunc_prob = trunc_prob
        self.max_corpus_rivals = max_corpus_rivals
        self.n_switch_per_owner = n_switch_per_owner
        self.n_gen_per_owner = n_gen_per_owner
        self.n_switch_so = int(n_switch_so)
        self.n_gen_so = int(n_gen_so)
        self.perm_queries = int(perm_queries)
        self.bridge_pairs = int(bridge_pairs)
        self.bridge_s_max = int(bridge_s_max)
        self.cv_groups = int(cv_groups)
        self.smart_so_split = bool(smart_so_split)
        self.denoise_mode = str(denoise_mode)
        self.denoise_cfg = DenoiseConfig.from_mode(self.denoise_mode)
        self.tanimoto_hard_frac = float(tanimoto_hard_frac)
        self.xform_cand_prob = float(xform_cand_prob)
        self.xform_f_max = max(2, int(xform_f_max))
        self.xform_tol_ppm = float(xform_tol_ppm)
        self.seed = seed

    def _open_stores(self):
        return SpectrumPart.open(self.spectra_part_dir)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * (wid + 1))
        sp_part = self._open_stores()
        idx = self.index
        U, K, C, P, S = self.u_groups, self.k_mem, self.cands, self.p_max, self.s_max
        B_q = U * K
        G = len(idx.grp_weights)
        G_so = len(idx.so_owners) if (idx.so_owners is not None and idx.so_weights is not None) else 0
        U_so = min(self.u_single_owner, U - 1, G_so) if (self.u_single_owner > 0 and G_so > 0) else 0
        U_mo = U - U_so
        sp_add_w = idx.sp_adduct_weight
        em_vec = np.asarray(ELEMENT_MASSES, dtype=np.float64)
        use_xf = (
            self.xform_cand_prob > 0.0
            and idx.xf_mass_sorted is not None
            and idx.xf_order is not None
            and idx.xf_formula is not None
            and idx.xf_is_mo is not None
            and idx.xf_local_id is not None
            and len(idx.xf_order) >= 2
        )
        F_max = self.xform_f_max
        # Strict feasibility cap & fixed mixed-bag formula count `F_mix` so `P(true | realized_size == s) = 1 / F_mix`
        # is exact across ALL realized sizes (zero Simpson's paradox across varying `n_f`, zero `n_f * K > C`!).
        max_f_so = min(F_max, C)
        max_f_mo = min(F_max, C // max(1, K))
        if U_mo > 0 and U_so > 0:
            F_mix = min(max_f_so, max_f_mo)
        elif U_mo > 0:
            F_mix = max_f_mo
        else:
            F_mix = max_f_so
        if F_mix < 2:
            use_xf = False
        xf_pool_sz: np.ndarray | None = None
        if use_xf:
            n_xf_all = len(idx.xf_is_mo)
            xf_pool_sz = np.zeros(n_xf_all, dtype=np.int64)
            mo_m = idx.xf_is_mo
            if np.any(mo_m):
                loc_m = idx.xf_local_id[mo_m]
                xf_pool_sz[mo_m] = (
                    (idx.grp_owner_off[loc_m + 1] - idx.grp_owner_off[loc_m])
                    + (idx.grp_decoy_off[loc_m + 1] - idx.grp_decoy_off[loc_m])
                )
            so_m = ~mo_m
            if np.any(so_m) and idx.so_decoy_off is not None:
                loc_s = idx.xf_local_id[so_m]
                xf_pool_sz[so_m] = 1 + (idx.so_decoy_off[loc_s + 1] - idx.so_decoy_off[loc_s])
        step_i = 0

        def _sample_xf_neighbors(true_fvec: np.ndarray, n_need: int, min_pool: int = 1) -> list[int]:
            """Find `n_need` distinct mass-matched wrong-formula unified group IDs with pool size >= `min_pool`."""
            if not use_xf or n_need <= 0 or xf_pool_sz is None:
                return []
            mass = float(true_fvec.astype(np.float64) @ em_vec)
            tol = max(self.xform_tol_ppm * 1e-6 * mass, 0.005)
            lo = int(np.searchsorted(idx.xf_mass_sorted, mass - tol, side="left"))
            hi = int(np.searchsorted(idx.xf_mass_sorted, mass + tol, side="right"))
            if hi <= lo:
                return []
            cands_g = idx.xf_order[lo:hi]
            # Filter out identical formula vector and pools too small to meet `min_pool`
            ok = np.any(idx.xf_formula[cands_g] != true_fvec[None, :], axis=1) & (xf_pool_sz[cands_g] >= min_pool)
            cands_g = cands_g[ok]
            if len(cands_g) < n_need:
                return []
            # Draw slightly more than `n_need` (up to all available) so deduplication can still satisfy `n_need`
            take = min(len(cands_g), max(n_need, min(n_need + 4, len(cands_g))))
            picked = rng.choice(cands_g, size=take, replace=False)
            return [int(x) for x in picked.tolist()]

        def _sample_mols_from_xf_group(
            ug: int,
            n_want: int,
            seen_h: set[int],
        ) -> list[tuple[int, int, int]]:
            """Sample up to `n_want` distinct clean `(src, row, hash)` candidates from unified formula group `ug`."""
            pool: list[tuple[int, int, int]] = []
            loc = int(idx.xf_local_id[ug])
            if bool(idx.xf_is_mo[ug]):
                o0, o1 = int(idx.grp_owner_off[loc]), int(idx.grp_owner_off[loc + 1])
                owners = idx.grp_owners[o0:o1]
                d0, d1 = int(idx.grp_decoy_off[loc]), int(idx.grp_decoy_off[loc + 1])
                decs = idx.grp_decoys[d0:d1]
            else:
                owners = idx.so_owners[loc : loc + 1] if idx.so_owners is not None else np.zeros(0, dtype=np.int64)
                d0, d1 = (int(idx.so_decoy_off[loc]), int(idx.so_decoy_off[loc + 1])) if idx.so_decoy_off is not None else (0, 0)
                decs = idx.so_decoys[d0:d1] if idx.so_decoys is not None else np.zeros(0, dtype=np.int64)
            # Sample balanced mix of clean owners (src=0) & clean DB decoys (src=1), filling remainder from either!
            perm_o = owners[rng.permutation(len(owners))] if len(owners) > 1 else owners
            perm_d = decs[rng.permutation(len(decs))] if len(decs) > 1 else decs
            n_o_target = min(len(perm_o), max(1, n_want // 2)) if len(perm_o) > 0 else 0
            o_cursor = 0
            while o_cursor < len(perm_o) and len(pool) < n_o_target:
                m_r = int(perm_o[o_cursor])
                o_cursor += 1
                h = int(idx.owner_hash[m_r])
                if h not in seen_h:
                    pool.append((0, m_r, h))
                    seen_h.add(h)
            d_cursor = 0
            while d_cursor < len(perm_d) and len(pool) < n_want:
                d_r = int(perm_d[d_cursor])
                d_cursor += 1
                h = int(idx.decoy_hash[d_r])
                if h not in seen_h:
                    pool.append((1, d_r, h))
                    seen_h.add(h)
            while o_cursor < len(perm_o) and len(pool) < n_want:
                m_r = int(perm_o[o_cursor])
                o_cursor += 1
                h = int(idx.owner_hash[m_r])
                if h not in seen_h:
                    pool.append((0, m_r, h))
                    seen_h.add(h)
            return pool

        def _append_db_decoys(
            owner_ids: list[int],
            decs: np.ndarray,
            n_need: int,
            slate_src: list[int],
            slate_row: list[int],
            slate_h: list[int],
            seen_h: set[int],
            slate_fid: list[int] | None = None,
            fid_val: int = 0,
        ) -> None:
            if n_need <= 0:
                return
            added = 0
            # First add Tanimoto-hard same-formula `mols1` DB regioisomers when enabled
            if self.tanimoto_hard_frac > 0.0 and idx.owner_hard_dec is not None:
                n_hard = max(1, int(round(n_need * self.tanimoto_hard_frac)))
                hard_pool: list[int] = []
                for mid in owner_ids:
                    row_h = idx.owner_hard_dec[mid]
                    for dr in row_h.tolist():
                        if dr >= 0:
                            hard_pool.append(int(dr))
                if hard_pool:
                    if len(hard_pool) > 1:
                        hp_arr = np.asarray(hard_pool, dtype=np.int64)
                        hp_arr = hp_arr[rng.permutation(len(hp_arr))]
                        hard_pool = hp_arr.tolist()
                    for d_row in hard_pool:
                        h = int(idx.decoy_hash[d_row])
                        if h not in seen_h:
                            slate_src.append(1)
                            slate_row.append(d_row)
                            slate_h.append(h)
                            if slate_fid is not None:
                                slate_fid.append(fid_val)
                            seen_h.add(h)
                            added += 1
                            if added >= n_hard or added >= n_need:
                                break
            rem = n_need - added
            if rem > 0 and len(decs) > 0:
                pick_d = rng.choice(decs, size=min(len(decs), rem * 2), replace=False)
                for d_row in pick_d.tolist():
                    h = int(idx.decoy_hash[d_row])
                    if h not in seen_h:
                        slate_src.append(1)
                        slate_row.append(d_row)
                        slate_h.append(h)
                        if slate_fid is not None:
                            slate_fid.append(fid_val)
                        seen_h.add(h)
                        added += 1
                        if added >= n_need:
                            break

        def _pick_scans(avail_p: np.ndarray, n_sc: int) -> np.ndarray:
            if n_sc >= len(avail_p):
                return avail_p
            if sp_add_w is not None:
                aw = sp_add_w[avail_p].astype(np.float64)
                s = float(aw.sum())
                if s > 0.0:
                    return rng.choice(avail_p, size=n_sc, replace=False, p=aw / s)
            return rng.choice(avail_p, size=n_sc, replace=False)

        while True:
            step_i += 1
            if step_i % RELEASE_EVERY == 0:
                from casmi.cache import release_random

                release_random()

            # Sample U_so distinct single-owner groups (placed FIRST at u=0..U_so-1 so S_perm covers 100% of them!)
            # and U_mo distinct multi-owner formula groups (u=U_so..U-1).
            so_grps = rng.choice(G_so, size=U_so, replace=False, p=idx.so_weights) if U_so > 0 else np.zeros(0, dtype=np.int64)
            mo_grps = rng.choice(G, size=U_mo, replace=False, p=idx.grp_weights)

            # Build unique molecule list + (B_q, C) candidate index table
            mol_map: dict[tuple[int, int], int] = {}
            mol_src_list: list[int] = []
            mol_row_list: list[int] = []
            mol_hash_list: list[int] = []

            def add_mol(
                src: int,
                row: int,
                h: int,
                _map=mol_map,
                _srcs=mol_src_list,
                _rows=mol_row_list,
                _hashes=mol_hash_list,
            ) -> int:
                key = (src, row)
                mid = _map.get(key)
                if mid is None:
                    mid = len(_srcs)
                    _map[key] = mid
                    _srcs.append(src)
                    _rows.append(row)
                    _hashes.append(h)
                return mid

            cand_mol = np.zeros((B_q, C), dtype=np.int64)
            cand_valid = np.zeros((B_q, C), dtype=np.bool_)
            cand_hash = np.zeros((B_q, C), dtype=np.int64)
            cand_formula_id = np.zeros((B_q, C), dtype=np.int64) if use_xf else None
            bag_f_vecs = np.zeros((B_q, F_max, N_ELEMENTS), dtype=np.int16) if use_xf else None
            bag_n_f = np.ones((B_q,), dtype=np.int64) if use_xf else None
            truth_slot = np.zeros((B_q,), dtype=np.int64)
            truth_hash = np.zeros((B_q,), dtype=np.int64)
            group_is_mo = np.zeros((U,), dtype=np.bool_)

            mz = np.zeros((B_q, P), dtype=np.float64)
            pmz = np.zeros((B_q, P), dtype=np.float32)
            w = np.zeros((B_q, P), dtype=np.float32)
            peak_valid = np.zeros((B_q, P), dtype=np.bool_)
            scan_idx = np.zeros((B_q, P), dtype=np.int64)
            adduct = np.zeros((B_q, P), dtype=np.int64)
            polarity = np.zeros((B_q, P), dtype=np.int64)
            ce = np.full((B_q, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
            ann_rec = np.zeros((B_q, P, ANN_BYTES), dtype=np.uint8)
            bag_formula = np.zeros((B_q, N_ELEMENTS), dtype=np.int16)

            s_valid = np.zeros((B_q, S), dtype=np.bool_)
            s_add = np.zeros((B_q, S), dtype=np.int64)
            s_pol = np.zeros((B_q, S), dtype=np.int64)
            s_ce = np.full((B_q, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
            s_ce_true = np.full((B_q, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
            s_energy = np.zeros((B_q, S, 4), dtype=np.float32)
            s_deltas = np.full((B_q, S, 2), np.nan, dtype=np.float64)

            def _fill_bag_into(
                row_i: int,
                picked_p: np.ndarray,
                o_mz: np.ndarray,
                o_pmz: np.ndarray,
                o_w: np.ndarray,
                o_pv: np.ndarray,
                o_si: np.ndarray,
                o_add: np.ndarray,
                o_pol: np.ndarray,
                o_ce: np.ndarray,
                o_sv: np.ndarray,
                o_sa: np.ndarray,
                o_sp: np.ndarray,
                o_sce: np.ndarray,
                o_se: np.ndarray,
                o_ann: np.ndarray | None = None,
                o_sd: np.ndarray | None = None,
                o_sce_true: np.ndarray | None = None,
            ) -> None:
                n_sc = len(picked_p)
                drop_ce_bag = rng.random() < self.ce_dropout
                trunc_bag = rng.random() < self.trunc_prob
                p_cursor = 0
                for s_i, p_row in enumerate(picked_p.tolist()):
                    o_s, e_s = int(sp_part.peak_off[p_row]), int(sp_part.peak_off[p_row + 1])
                    p_mz = np.asarray(sp_part.mz[o_s:e_s], dtype=np.float64)
                    p_in = np.asarray(sp_part.inten[o_s:e_s], dtype=np.float32)
                    p_an = np.asarray(sp_part.ann[o_s:e_s], dtype=np.uint8) if o_ann is not None else None
                    pmz_s = float(idx.sp_precursor_mz[p_row])
                    add_s = int(idx.sp_adduct_id[p_row])
                    pol_s = int(idx.sp_polarity[p_row])
                    chg_s = int(idx.sp_charge[p_row]) if idx.sp_charge is not None else (1 if pol_s == 1 else (-1 if pol_s == 0 else 1))
                    if chg_s == 0:
                        chg_s = 1
                    ce_raw = idx.sp_ce[p_row].copy()
                    # Treat CE <= 0.0 identically to missing CE (NaN)
                    ce_clean = np.where(np.isfinite(ce_raw) & (ce_raw > 0.0), ce_raw, np.nan).astype(np.float32)
                    ce_s = np.full_like(ce_clean, np.nan) if drop_ce_bag else ce_clean

                    if len(p_in) == 0:
                        continue
                    # `SpectrumPart.inten` ALREADY stores `sqrt(I / I_max)` (casmi/inverse/store.py:265,347)!
                    p_sqrt = np.maximum(p_in, 0.0)
                    if float(p_sqrt.sum()) <= 0.0:
                        continue

                    # Optional pure-physics SpecDenoise (A: ringing, B: >pmz+0.45, C: mass-defect |z|==1)
                    if self.denoise_cfg.enabled:
                        p_mz, p_sqrt, keep_dn = denoise_scan(p_mz, p_sqrt, pmz_s, self.denoise_cfg, charge=chg_s)
                        if p_an is not None:
                            p_an = p_an[keep_dn]

                    # Density-shift hardening at exact 1% linear floor (`0.10 * max(sqrt(I))`)!
                    if trunc_bag and len(p_sqrt) > 30:
                        top_idx = np.argpartition(p_sqrt, -30)[-30:]
                        keep = top_idx[p_sqrt[top_idx] >= 0.10 * p_sqrt.max()]
                        if len(keep) < 2:
                            keep = top_idx
                        keep.sort()
                        p_mz, p_sqrt = p_mz[keep], p_sqrt[keep]
                        if p_an is not None:
                            p_an = p_an[keep]

                    # Water-filling dynamic quota redistributes unused peak slots evenly across remaining scans
                    rem_scans = max(1, n_sc - s_i)
                    quota_i = (P - p_cursor) // rem_scans if s_i < n_sc - 1 else (P - p_cursor)
                    take = min(len(p_sqrt), quota_i)
                    if len(p_sqrt) > take:
                        sel = np.argpartition(p_sqrt, -take)[-take:]
                        sel.sort()
                        p_mz, p_sqrt = p_mz[sel], p_sqrt[sel]
                        if p_an is not None:
                            p_an = p_an[sel]
                    n_take = len(p_sqrt)
                    if n_take == 0 or p_cursor + n_take > P:
                        continue
                    # Normalize `sqrt(I)` AFTER `take` so every scan sums strictly to 1.0 (matches eval.py 100%!)
                    p_w = p_sqrt / max(float(p_sqrt.sum()), 1e-8)

                    o_sv[row_i, s_i] = True
                    o_sa[row_i, s_i] = max(add_s, 0)
                    o_sp[row_i, s_i] = pol_s
                    o_sce[row_i, s_i] = ce_s
                    if o_sce_true is not None:
                        o_sce_true[row_i, s_i] = ce_clean
                    o_se[row_i, s_i] = _scan_energy_features(p_mz, p_w, pmz_s)
                    if o_sd is not None and 0 <= add_s < len(idx.adduct_deltas):
                        o_sd[row_i, s_i] = idx.adduct_deltas[add_s]

                    sl = slice(p_cursor, p_cursor + n_take)
                    o_mz[row_i, sl] = p_mz
                    o_pmz[row_i, sl] = pmz_s
                    o_w[row_i, sl] = p_w
                    o_pv[row_i, sl] = True
                    o_si[row_i, sl] = s_i
                    o_add[row_i, sl] = max(add_s, 0)
                    o_pol[row_i, sl] = pol_s
                    o_ce[row_i, sl] = ce_s
                    if o_ann is not None and p_an is not None:
                        o_ann[row_i, sl] = p_an
                    p_cursor += n_take

            def _fill_query_scans(
                bq: int,
                picked_p: np.ndarray,
                _bufs=(
                    mz, pmz, w, peak_valid, scan_idx, adduct, polarity, ce,
                    s_valid, s_add, s_pol, s_ce, s_energy, ann_rec, s_deltas, s_ce_true,
                ),
            ) -> None:
                _fill_bag_into(bq, picked_p, *_bufs)

            so_view_disjoint = np.zeros((U_so,), dtype=np.bool_)

            # Optional DualPol-Bridge cross-view arrays for the first `U_cv` multi-owner groups (`B_cv = U_cv * K`)
            U_cv = min(self.cv_groups, U_mo) if (self.cv_groups > 0 and U_mo > 0) else 0
            B_cv = U_cv * K
            if B_cv > 0:
                cv_q_idx = np.zeros((B_cv,), dtype=np.int64)
                cv_valid = np.zeros((B_cv,), dtype=np.bool_)
                cv_mz = np.zeros((B_cv, P), dtype=np.float64)
                cv_pmz = np.zeros((B_cv, P), dtype=np.float32)
                cv_w = np.zeros((B_cv, P), dtype=np.float32)
                cv_peak_valid = np.zeros((B_cv, P), dtype=np.bool_)
                cv_scan_idx = np.zeros((B_cv, P), dtype=np.int64)
                cv_adduct = np.zeros((B_cv, P), dtype=np.int64)
                cv_polarity = np.zeros((B_cv, P), dtype=np.int64)
                cv_ce = np.full((B_cv, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
                cv_ann_rec = np.zeros((B_cv, P, ANN_BYTES), dtype=np.uint8)
                cv_bag_formula = np.zeros((B_cv, N_ELEMENTS), dtype=np.int16)
                cv_s_valid = np.zeros((B_cv, S), dtype=np.bool_)
                cv_s_add = np.zeros((B_cv, S), dtype=np.int64)
                cv_s_pol = np.zeros((B_cv, S), dtype=np.int64)
                cv_s_ce = np.full((B_cv, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
                cv_s_energy = np.zeros((B_cv, S, 4), dtype=np.float32)
                cv_s_deltas = np.full((B_cv, S, 2), np.nan, dtype=np.float64)

            # 1. Single-owner groups (`u = 0 .. U_so - 1`): 1 owner + switch1 + gen_far + DB decoys (+ optional 20ppm XF!), shared slate across K views!
            for u in range(U_so):
                sg = int(so_grps[u])
                m_id = int(idx.so_owners[sg])
                h_own = int(idx.owner_hash[m_id])
                fvec_u = idx.so_formula[sg]
                slate_src: list[int] = [0]
                slate_row: list[int] = [m_id]
                slate_h: list[int] = [h_own]
                slate_fid: list[int] = [0]
                seen_h: set[int] = {h_own}

                # Build full true-formula candidate pool up to C first so shared availability bound is exact!
                if self.n_switch_so > 0 and len(idx.owner_sw_rows) > 0 and len(slate_src) < C:
                    sw0, sw1 = int(idx.owner_sw_off[m_id]), int(idx.owner_sw_off[m_id + 1])
                    if sw1 > sw0:
                        sw_pool = idx.owner_sw_rows[sw0:sw1]
                        pick_sw = rng.choice(sw_pool, size=min(len(sw_pool), self.n_switch_so * 2), replace=False)
                        added = 0
                        for r_sw in pick_sw.tolist():
                            h = int(idx.sw_hash[r_sw])
                            if h not in seen_h:
                                slate_src.append(6)
                                slate_row.append(r_sw)
                                slate_h.append(h)
                                slate_fid.append(0)
                                seen_h.add(h)
                                added += 1
                                if added >= self.n_switch_so or len(slate_src) >= C:
                                    break

                if self.n_gen_so > 0 and len(idx.owner_gen_rows) > 0 and len(slate_src) < C:
                    gn0, gn1 = int(idx.owner_gen_off[m_id]), int(idx.owner_gen_off[m_id + 1])
                    if gn1 > gn0:
                        gn_pool = idx.owner_gen_rows[gn0:gn1]
                        pick_gn = rng.choice(gn_pool, size=min(len(gn_pool), self.n_gen_so * 2), replace=False)
                        added = 0
                        for r_gn in pick_gn.tolist():
                            h = int(idx.gen_hash[r_gn])
                            if h not in seen_h:
                                slate_src.append(5)
                                slate_row.append(r_gn)
                                slate_h.append(h)
                                slate_fid.append(0)
                                seen_h.add(h)
                                added += 1
                                if added >= self.n_gen_so or len(slate_src) >= C:
                                    break

                d0, d1 = int(idx.so_decoy_off[sg]), int(idx.so_decoy_off[sg + 1])
                decs_u = idx.so_decoys[d0:d1] if d1 > d0 else np.zeros(0, dtype=np.int64)
                _append_db_decoys(
                    [m_id], decs_u, C - len(slate_src),
                    slate_src, slate_row, slate_h, seen_h, slate_fid, 0,
                )

                # Optional strictly exchangeable-f_size 20ppm mixed-formula slate under shared availability bound!
                used_xf_fvecs: list[np.ndarray] = []
                if use_xf and rng.random() < self.xform_cand_prob:
                    n_wrong_req = F_mix - 1
                    cand_xf = _sample_xf_neighbors(fvec_u, n_wrong_req, min_pool=1)
                    if len(cand_xf) >= n_wrong_req:
                        pool_seen = set(seen_h)
                        xf_pools: list[list[tuple[int, int, int]]] = []
                        xf_fvecs: list[np.ndarray] = []
                        for ug in cand_xf:
                            picked_x = _sample_mols_from_xf_group(ug, C, pool_seen)
                            if len(picked_x) >= 1:
                                xf_pools.append(picked_x)
                                xf_fvecs.append(idx.xf_formula[ug])
                                if len(xf_pools) == n_wrong_req:
                                    break
                        if len(xf_pools) == n_wrong_req:
                            shared_max = min(len(slate_src), *(len(p) for p in xf_pools))
                            n_true_cap, xf_caps_u = _sample_exchangeable_formula_caps(
                                rng, C, n_wrong_req, min_per_formula=1, max_per_formula=shared_max
                            )
                            slate_src = slate_src[:n_true_cap]
                            slate_row = slate_row[:n_true_cap]
                            slate_h = slate_h[:n_true_cap]
                            slate_fid = slate_fid[:n_true_cap]
                            used_xf_fvecs = xf_fvecs
                            for x_i, (px, cap_x) in enumerate(zip(xf_pools, xf_caps_u, strict=True)):
                                fid_x = 1 + x_i
                                for xs, xr, xh in px[:cap_x]:
                                    slate_src.append(xs)
                                    slate_row.append(xr)
                                    slate_h.append(xh)
                                    slate_fid.append(fid_x)

                n_sl = len(slate_src)
                slot_perm = rng.permutation(n_sl)
                inv_slot = np.empty(n_sl, dtype=np.int64)
                inv_slot[slot_perm] = np.arange(n_sl, dtype=np.int64)
                m_indices = [add_mol(slate_src[p_i], slate_row[p_i], slate_h[p_i]) for p_i in slot_perm.tolist()]
                h_perm = [slate_h[p_i] for p_i in slot_perm.tolist()]
                fid_perm = [slate_fid[p_i] for p_i in slot_perm.tolist()]
                t_slot_u = int(inv_slot[0])

                sp0, sp1 = int(idx.owner_spec_off[m_id]), int(idx.owner_spec_off[m_id + 1])
                avail_p = idx.owner_spec_rows[sp0:sp1]
                # Draw disjoint scan partitions across K views (prioritizing cross-domain -> cross-polarity when enabled!)
                if self.smart_so_split and K == 2:
                    pa, pb, is_disj, _ = _split_disjoint_views(avail_p, idx.sp_domain_id, idx.sp_polarity, rng, mode="auto")
                    view_pools = [pa, pb]
                    so_view_disjoint[u] = is_disj
                elif len(avail_p) >= K:
                    perm_sp = _pick_scans(avail_p, min(len(avail_p), K * S))
                    view_pools = [perm_sp[k::K] for k in range(K)]
                    so_view_disjoint[u] = True
                else:
                    view_pools = [avail_p for _ in range(K)]
                    so_view_disjoint[u] = False

                for k in range(K):
                    bq = u * K + k
                    cand_mol[bq, :n_sl] = m_indices
                    cand_valid[bq, :n_sl] = True
                    cand_hash[bq, :n_sl] = h_perm
                    if cand_formula_id is not None and bag_f_vecs is not None and bag_n_f is not None:
                        cand_formula_id[bq, :n_sl] = fid_perm
                        bag_f_vecs[bq, 0] = fvec_u
                        for f_k, fv in enumerate(used_xf_fvecs, start=1):
                            bag_f_vecs[bq, f_k] = fv
                        bag_n_f[bq] = 1 + len(used_xf_fvecs)
                    truth_slot[bq] = t_slot_u
                    truth_hash[bq] = h_own
                    bag_formula[bq] = fvec_u
                    vp_k = view_pools[k]
                    if len(vp_k) == 1 or rng.random() < self.single_scan_prob:
                        n_sc = 1
                    else:
                        n_sc = int(rng.integers(2, min(S, len(vp_k)) + 1))
                    _fill_query_scans(bq, _pick_scans(vp_k, n_sc))

            # 2. Multi-owner groups (`u = U_so .. U - 1`): full symmetric `(K=2)` donor-centered + quartet contrast (+ optional 20ppm XF)!
            for i_mo, g in enumerate(mo_grps.tolist()):
                u = U_so + i_mo
                group_is_mo[u] = True
                fvec_u = idx.grp_formula[g]
                o0, o1 = int(idx.grp_owner_off[g]), int(idx.grp_owner_off[g + 1])
                owners = idx.grp_owners[o0:o1]
                if len(owners) > K:
                    ow = idx.owner_weight[owners]
                    ow_p = ow / ow.sum()
                    pick_idx = rng.choice(len(owners), size=K, replace=False, p=ow_p)
                    chosen = owners[pick_idx]
                    mask_rem = np.ones(len(owners), dtype=np.bool_)
                    mask_rem[pick_idx] = False
                    other_corpus = owners[mask_rem]
                    if len(other_corpus) > 1:
                        other_corpus = other_corpus[rng.permutation(len(other_corpus))]
                else:
                    perm_o = rng.permutation(len(owners))
                    chosen = owners[perm_o[:K]]
                    other_corpus = owners[perm_o[K:]]

                slate_src = []
                slate_row = []
                slate_h = []
                slate_fid = []
                seen_h = set()
                chosen_list = chosen.tolist()
                for m_id in chosen_list:
                    h = int(idx.owner_hash[m_id])
                    slate_src.append(0)
                    slate_row.append(m_id)
                    slate_h.append(h)
                    slate_fid.append(0)
                    seen_h.add(h)

                if self.n_switch_per_owner > 0 and len(idx.owner_sw_rows) > 0 and len(slate_src) < C:
                    for m_id in chosen_list:
                        sw0, sw1 = int(idx.owner_sw_off[m_id]), int(idx.owner_sw_off[m_id + 1])
                        if sw1 > sw0 and len(slate_src) < C:
                            sw_pool = idx.owner_sw_rows[sw0:sw1]
                            pick_sw = rng.choice(sw_pool, size=min(len(sw_pool), self.n_switch_per_owner * 2), replace=False)
                            added = 0
                            for r_sw in pick_sw.tolist():
                                h = int(idx.sw_hash[r_sw])
                                if h not in seen_h:
                                    slate_src.append(6)
                                    slate_row.append(r_sw)
                                    slate_h.append(h)
                                    slate_fid.append(0)
                                    seen_h.add(h)
                                    added += 1
                                    if added >= self.n_switch_per_owner or len(slate_src) >= C:
                                        break

                if self.n_gen_per_owner > 0 and len(idx.owner_gen_rows) > 0 and len(slate_src) < C:
                    for m_id in chosen_list:
                        gn0, gn1 = int(idx.owner_gen_off[m_id]), int(idx.owner_gen_off[m_id + 1])
                        if gn1 > gn0 and len(slate_src) < C:
                            gn_pool = idx.owner_gen_rows[gn0:gn1]
                            pick_gn = rng.choice(gn_pool, size=min(len(gn_pool), self.n_gen_per_owner * 2), replace=False)
                            added = 0
                            for r_gn in pick_gn.tolist():
                                h = int(idx.gen_hash[r_gn])
                                if h not in seen_h:
                                    slate_src.append(5)
                                    slate_row.append(r_gn)
                                    slate_h.append(h)
                                    slate_fid.append(0)
                                    seen_h.add(h)
                                    added += 1
                                    if added >= self.n_gen_per_owner or len(slate_src) >= C:
                                        break

                n_extra_c = min(len(other_corpus), self.max_corpus_rivals, max(0, C - len(slate_src)))
                for m_id in other_corpus[:n_extra_c].tolist():
                    h = int(idx.owner_hash[m_id])
                    if h not in seen_h:
                        slate_src.append(0)
                        slate_row.append(m_id)
                        slate_h.append(h)
                        slate_fid.append(0)
                        seen_h.add(h)
                d0, d1 = int(idx.grp_decoy_off[g]), int(idx.grp_decoy_off[g + 1])
                decs_u = idx.grp_decoys[d0:d1] if d1 > d0 else np.zeros(0, dtype=np.int64)
                _append_db_decoys(
                    chosen_list, decs_u, C - len(slate_src),
                    slate_src, slate_row, slate_h, seen_h, slate_fid, 0,
                )

                used_xf_fvecs = []
                if use_xf and len(slate_src) >= K and rng.random() < self.xform_cand_prob:
                    n_wrong_req = F_mix - 1
                    cand_xf = _sample_xf_neighbors(fvec_u, n_wrong_req, min_pool=K)
                    if len(cand_xf) >= n_wrong_req:
                        pool_seen = set(seen_h)
                        xf_pools = []
                        xf_fvecs = []
                        for ug in cand_xf:
                            picked_x = _sample_mols_from_xf_group(ug, C, pool_seen)
                            if len(picked_x) >= K:
                                xf_pools.append(picked_x)
                                xf_fvecs.append(idx.xf_formula[ug])
                                if len(xf_pools) == n_wrong_req:
                                    break
                        if len(xf_pools) == n_wrong_req:
                            shared_max = min(len(slate_src), *(len(p) for p in xf_pools))
                            n_true_cap, xf_caps_mo = _sample_exchangeable_formula_caps(
                                rng, C, n_wrong_req, min_per_formula=K, max_per_formula=shared_max
                            )
                            slate_src = slate_src[:n_true_cap]
                            slate_row = slate_row[:n_true_cap]
                            slate_h = slate_h[:n_true_cap]
                            slate_fid = slate_fid[:n_true_cap]
                            used_xf_fvecs = xf_fvecs
                            for x_i, (px, cap_x) in enumerate(zip(xf_pools, xf_caps_mo, strict=True)):
                                fid_x = 1 + x_i
                                for xs, xr, xh in px[:cap_x]:
                                    slate_src.append(xs)
                                    slate_row.append(xr)
                                    slate_h.append(xh)
                                    slate_fid.append(fid_x)

                n_sl = len(slate_src)
                slot_perm = rng.permutation(n_sl)
                inv_slot = np.empty(n_sl, dtype=np.int64)
                inv_slot[slot_perm] = np.arange(n_sl, dtype=np.int64)
                m_indices = [add_mol(slate_src[p_i], slate_row[p_i], slate_h[p_i]) for p_i in slot_perm.tolist()]
                h_perm = [slate_h[p_i] for p_i in slot_perm.tolist()]
                fid_perm = [slate_fid[p_i] for p_i in slot_perm.tolist()]

                for k in range(K):
                    bq = u * K + k
                    cand_mol[bq, :n_sl] = m_indices
                    cand_valid[bq, :n_sl] = True
                    cand_hash[bq, :n_sl] = h_perm
                    if cand_formula_id is not None and bag_f_vecs is not None and bag_n_f is not None:
                        cand_formula_id[bq, :n_sl] = fid_perm
                        bag_f_vecs[bq, 0] = fvec_u
                        for f_k, fv in enumerate(used_xf_fvecs, start=1):
                            bag_f_vecs[bq, f_k] = fv
                        bag_n_f[bq] = 1 + len(used_xf_fvecs)
                    truth_slot[bq] = int(inv_slot[k])
                    truth_hash[bq] = int(slate_h[k])
                    bag_formula[bq] = fvec_u

                    owner_id = int(chosen[k])
                    sp0, sp1 = int(idx.owner_spec_off[owner_id]), int(idx.owner_spec_off[owner_id + 1])
                    avail_p = idx.owner_spec_rows[sp0:sp1]
                    if i_mo < U_cv:
                        cv_i = i_mo * K + k
                        cv_q_idx[cv_i] = bq
                        cv_bag_formula[cv_i] = idx.grp_formula[g]
                        pa, pb, is_disj, _ = _split_disjoint_views(
                            avail_p, idx.sp_domain_id, idx.sp_polarity, rng, mode="auto"
                        )
                        n_sc_a = 1 if (len(pa) == 1 or rng.random() < self.single_scan_prob) else int(rng.integers(2, min(S, len(pa)) + 1))
                        _fill_query_scans(bq, _pick_scans(pa, n_sc_a))
                        n_sc_b = 1 if (len(pb) == 1 or rng.random() < self.single_scan_prob) else int(rng.integers(2, min(S, len(pb)) + 1))
                        _fill_bag_into(
                            cv_i, _pick_scans(pb, n_sc_b),
                            cv_mz, cv_pmz, cv_w, cv_peak_valid, cv_scan_idx, cv_adduct, cv_polarity, cv_ce,
                            cv_s_valid, cv_s_add, cv_s_pol, cv_s_ce, cv_s_energy, cv_ann_rec, cv_s_deltas,
                        )
                        cv_valid[cv_i] = bool(is_disj and s_valid[bq].any() and cv_s_valid[cv_i].any())
                    else:
                        if len(avail_p) == 1 or rng.random() < self.single_scan_prob:
                            n_sc = 1
                        else:
                            n_sc = int(rng.integers(2, min(S, len(avail_p)) + 1))
                        _fill_query_scans(bq, _pick_scans(avail_p, n_sc))

            # 2b. Optional dedicated cross-domain & cross-polarity bridge pairs (`2 * B_br` bags, `MultiScanBagEncoder` only!)
            B_br = 0
            if self.bridge_pairs > 0:
                dom_o = idx.bridge_dom_owners
                dom_w = idx.bridge_dom_weights
                pol_o = idx.bridge_pol_owners
                pol_w = idx.bridge_pol_weights
                n_dom_avail = len(dom_o) if dom_o is not None else 0
                n_pol_avail = len(pol_o) if pol_o is not None else 0
                if n_dom_avail > 0 or n_pol_avail > 0:
                    B_br = self.bridge_pairs
                    S_br = max(1, self.bridge_s_max)
                    if n_dom_avail > 0 and n_pol_avail > 0:
                        B_dom = B_br // 2
                        B_pol = B_br - B_dom
                    elif n_dom_avail > 0:
                        B_dom, B_pol = B_br, 0
                    else:
                        B_dom, B_pol = 0, B_br

                    br_owners = np.empty(B_br, dtype=np.int64)
                    br_is_dom = np.zeros(B_br, dtype=np.bool_)
                    if B_dom > 0:
                        pick_d = rng.choice(n_dom_avail, size=B_dom, replace=(B_dom > n_dom_avail), p=dom_w)
                        br_owners[:B_dom] = dom_o[pick_d]
                        br_is_dom[:B_dom] = True
                    if B_pol > 0:
                        pick_p = rng.choice(n_pol_avail, size=B_pol, replace=(B_pol > n_pol_avail), p=pol_w)
                        br_owners[B_dom:] = pol_o[pick_p]

                    br_hash = idx.owner_hash[br_owners].astype(np.int64)
                    br_mz = np.zeros((2 * B_br, P), dtype=np.float64)
                    br_pmz = np.zeros((2 * B_br, P), dtype=np.float32)
                    br_w = np.zeros((2 * B_br, P), dtype=np.float32)
                    br_peak_valid = np.zeros((2 * B_br, P), dtype=np.bool_)
                    br_scan_idx = np.zeros((2 * B_br, P), dtype=np.int64)
                    br_adduct = np.zeros((2 * B_br, P), dtype=np.int64)
                    br_polarity = np.zeros((2 * B_br, P), dtype=np.int64)
                    br_ce = np.full((2 * B_br, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
                    br_s_valid = np.zeros((2 * B_br, S_br), dtype=np.bool_)
                    br_s_add = np.zeros((2 * B_br, S_br), dtype=np.int64)
                    br_s_pol = np.zeros((2 * B_br, S_br), dtype=np.int64)
                    br_s_ce = np.full((2 * B_br, S_br, MAX_CE_VALUES), np.nan, dtype=np.float32)
                    br_s_energy = np.zeros((2 * B_br, S_br, 4), dtype=np.float32)

                    for bi in range(B_br):
                        m_id = int(br_owners[bi])
                        sp0, sp1 = int(idx.owner_spec_off[m_id]), int(idx.owner_spec_off[m_id + 1])
                        avail_p = idx.owner_spec_rows[sp0:sp1]
                        mode_bi = "dom" if br_is_dom[bi] else "pol"
                        pa, pb, _, _ = _split_disjoint_views(avail_p, idx.sp_domain_id, idx.sp_polarity, rng, mode=mode_bi)
                        n_sc_a = 1 if (len(pa) == 1 or rng.random() < self.single_scan_prob) else int(rng.integers(2, min(S_br, len(pa)) + 1))
                        n_sc_b = 1 if (len(pb) == 1 or rng.random() < self.single_scan_prob) else int(rng.integers(2, min(S_br, len(pb)) + 1))
                        _fill_bag_into(
                            bi, _pick_scans(pa, n_sc_a),
                            br_mz, br_pmz, br_w, br_peak_valid, br_scan_idx, br_adduct, br_polarity, br_ce,
                            br_s_valid, br_s_add, br_s_pol, br_s_ce, br_s_energy,
                        )
                        _fill_bag_into(
                            B_br + bi, _pick_scans(pb, n_sc_b),
                            br_mz, br_pmz, br_w, br_peak_valid, br_scan_idx, br_adduct, br_polarity, br_ce,
                            br_s_valid, br_s_add, br_s_pol, br_s_ce, br_s_energy,
                        )

            # Annotate extra wrong formulas (f_idx = 1..F_max-1) on mixed-formula bags (~0.2ms/batch on CPU!)
            bag_f_ann_xf = None
            cv_bag_f_ann_xf = None
            if use_xf and bag_f_vecs is not None and bag_n_f is not None:
                bag_f_ann_xf = np.zeros((B_q, F_max - 1, P, N_ANN), dtype=np.int16)
                for bq in range(B_q):
                    nf = int(bag_n_f[bq])
                    if nf <= 1:
                        continue
                    for s_i in range(S):
                        if not s_valid[bq, s_i]:
                            continue
                        dlt = s_deltas[bq, s_i]
                        if np.isnan(dlt[0]):
                            continue
                        pos = np.flatnonzero(peak_valid[bq] & (scan_idx[bq] == s_i))
                        if len(pos) == 0:
                            continue
                        mz_pos = mz[bq, pos]
                        for fk in range(1, nf):
                            fv = bag_f_vecs[bq, fk]
                            if fv.sum() <= 0:
                                continue
                            sub_ann = np.zeros((len(pos), N_ANN), dtype=np.int16)
                            annotate(fv, mz_pos, dlt, sub_ann)
                            bag_f_ann_xf[bq, fk - 1, pos] = sub_ann
                if B_cv > 0:
                    cv_bag_f_ann_xf = np.zeros((B_cv, F_max - 1, P, N_ANN), dtype=np.int16)
                    for cv_i in range(B_cv):
                        bq_ref = int(cv_q_idx[cv_i])
                        nf = int(bag_n_f[bq_ref])
                        if nf <= 1:
                            continue
                        for s_i in range(S):
                            if not cv_s_valid[cv_i, s_i]:
                                continue
                            dlt = cv_s_deltas[cv_i, s_i]
                            if np.isnan(dlt[0]):
                                continue
                            pos = np.flatnonzero(cv_peak_valid[cv_i] & (cv_scan_idx[cv_i] == s_i))
                            if len(pos) == 0:
                                continue
                            mz_pos = cv_mz[cv_i, pos]
                            for fk in range(1, nf):
                                fv = bag_f_vecs[bq_ref, fk]
                                if fv.sum() <= 0:
                                    continue
                                sub_ann = np.zeros((len(pos), N_ANN), dtype=np.int16)
                                annotate(fv, mz_pos, dlt, sub_ann)
                                cv_bag_f_ann_xf[cv_i, fk - 1, pos] = sub_ann

            # Build single-source-of-truth `perm_q_idx` for paired unbiased anti-prior (`src_1 = closest-pmz`, `src_2 = random`):
            # Excludes any donor whose truth key occurs ANYWHERE in the recipient slate (SwapGuard zero-collision!).
            B_p = min(self.perm_queries, B_q) if (self.perm_queries > 0 and B_q > K) else 0
            if K >= 2:
                B_p = (B_p // K) * K
            perm_q_idx = None
            perm_valid = None
            perm_ann = None
            perm_f_ann = None
            if B_p > 0:
                perm_q_idx = np.zeros((B_p,), dtype=np.int64)
                perm_valid = np.zeros((B_p,), dtype=np.bool_)
                q_pmz = np.where(peak_valid, pmz, 0.0).sum(axis=1) / np.maximum(peak_valid.sum(axis=1), 1)
                if K >= 2 and U >= 2:
                    grp_pmz = q_pmz.reshape(U, K).mean(axis=1)
                    U_p = B_p // K
                    for u in range(U_p):
                        slate_hs = set(cand_hash[u * K, cand_valid[u * K]].tolist())
                        elig_donors = [
                            q_j for q_j in range(B_q)
                            if (q_j // K) != u and int(truth_hash[q_j]) not in slate_hs
                        ]
                        if not elig_donors:
                            for kk in range(K):
                                perm_q_idx[u * K + kk] = ((u + 1) % U) * K + (kk % K)
                            continue
                        # Pick closest-pmz eligible donor for slot 0
                        src_q1 = min(elig_donors, key=lambda q_j: abs(float(q_pmz[q_j]) - float(grp_pmz[u])))
                        perm_q_idx[u * K + 0] = src_q1
                        perm_valid[u * K + 0] = True
                        # Pick random eligible donor from a different group (fallback: different query) for slot 1
                        g1 = src_q1 // K
                        other_g = [q_j for q_j in elig_donors if (q_j // K) != g1]
                        other_q = [q_j for q_j in elig_donors if q_j != src_q1]
                        pool2 = other_g if other_g else other_q
                        if pool2:
                            src_q2 = int(pool2[int(rng.integers(0, len(pool2)))])
                            perm_q_idx[u * K + 1] = src_q2
                            perm_valid[u * K + 1] = True
                        else:
                            perm_q_idx[u * K + 1] = src_q1
                            perm_valid[u * K + 1] = False
                        for kk in range(2, K):
                            src_qk = int(elig_donors[int(rng.integers(0, len(elig_donors)))])
                            perm_q_idx[u * K + kk] = src_qk
                            perm_valid[u * K + kk] = True
                else:
                    for bp in range(B_p):
                        slate_hs = set(cand_hash[bp, cand_valid[bp]].tolist())
                        elig_donors = [
                            q_j for q_j in range(B_q)
                            if q_j != bp and int(truth_hash[q_j]) not in slate_hs
                        ]
                        if elig_donors:
                            perm_q_idx[bp] = min(elig_donors, key=lambda q_j: abs(float(q_pmz[q_j]) - float(q_pmz[bp])))
                            perm_valid[bp] = True
                        else:
                            perm_q_idx[bp] = (bp + K) % B_q
                            perm_valid[bp] = False

                # Bit-exact `annotate(cand_formula[bp], mz[src_q], deltas[src_q])` matching `eval.py` `table_perm` 100%!
                if use_xf and bag_f_vecs is not None and bag_n_f is not None:
                    perm_f_ann = np.zeros((B_p, F_max, P, N_ANN), dtype=np.int16)
                    for bp in range(B_p):
                        src_q = int(perm_q_idx[bp])
                        nf = int(bag_n_f[bp])
                        for s_i in range(S):
                            if not s_valid[src_q, s_i]:
                                continue
                            dlt = s_deltas[src_q, s_i]
                            if np.isnan(dlt[0]):
                                continue
                            pos = np.flatnonzero(peak_valid[src_q] & (scan_idx[src_q] == s_i))
                            if len(pos) == 0:
                                continue
                            mz_pos = mz[src_q, pos]
                            for fk in range(nf):
                                fv = bag_f_vecs[bp, fk]
                                if fv.sum() <= 0:
                                    continue
                                sub_ann = np.zeros((len(pos), N_ANN), dtype=np.int16)
                                annotate(fv, mz_pos, dlt, sub_ann)
                                perm_f_ann[bp, fk, pos] = sub_ann
                    perm_ann = perm_f_ann[:, 0]
                else:
                    perm_ann = np.zeros((B_p, P, N_ANN), dtype=np.int16)
                    for bp in range(B_p):
                        src_q = int(perm_q_idx[bp])
                        fvec = bag_formula[bp]
                        if fvec.sum() <= 0:
                            continue
                        for s_i in range(S):
                            if not s_valid[src_q, s_i]:
                                continue
                            dlt = s_deltas[src_q, s_i]
                            if np.isnan(dlt[0]):
                                continue
                            m_s = peak_valid[src_q] & (scan_idx[src_q] == s_i)
                            pos = np.flatnonzero(m_s)
                            if len(pos) > 0:
                                sub_ann = np.zeros((len(pos), N_ANN), dtype=np.int16)
                                annotate(fvec, mz[src_q, pos], dlt, sub_ann)
                                perm_ann[bp, pos] = sub_ann

            # Emit lightweight molecule IDs only — GPU-resident GpuMoleculeStore gathers FP/graph/fragments on device!
            n_mols = len(mol_src_list)
            out_host = {
                "n_mols": n_mols,
                "mol_src": np.asarray(mol_src_list, dtype=np.int64),
                "mol_row": np.asarray(mol_row_list, dtype=np.int64),
                "mol_hash": np.asarray(mol_hash_list, dtype=np.int64),
                "cand_mol": cand_mol,
                "cand_valid": cand_valid,
                "cand_hash": cand_hash,
                "truth_slot": truth_slot,
                "truth_hash": truth_hash,
                "group_is_mo": group_is_mo,
                "mz": mz,
                "pmz": pmz,
                "w": w,
                "peak_valid": peak_valid,
                "scan_idx": scan_idx,
                "adduct": adduct,
                "polarity": polarity,
                "ce": ce,
                "ann_rec": ann_rec,
                "bag_formula": bag_formula,
                "s_valid": s_valid,
                "s_add": s_add,
                "s_pol": s_pol,
                "s_ce": s_ce,
                "s_ce_true": s_ce_true,
                "s_energy": s_energy,
                "s_deltas": s_deltas,
            }
            if cand_formula_id is not None:
                out_host["cand_formula_id"] = cand_formula_id
            if bag_f_ann_xf is not None:
                out_host["bag_f_ann_xf"] = bag_f_ann_xf
            if perm_q_idx is not None:
                out_host["perm_q_idx"] = perm_q_idx
            if perm_valid is not None:
                out_host["perm_valid"] = perm_valid
            if perm_ann is not None:
                out_host["perm_ann"] = perm_ann
            if perm_f_ann is not None:
                out_host["perm_f_ann"] = perm_f_ann
            if U_so > 0:
                out_host["so_view_disjoint"] = so_view_disjoint
            if B_cv > 0:
                out_host["cv_q_idx"] = cv_q_idx
                out_host["cv_valid"] = cv_valid
                out_host["cv_mz"] = cv_mz
                out_host["cv_pmz"] = cv_pmz
                out_host["cv_w"] = cv_w
                out_host["cv_peak_valid"] = cv_peak_valid
                out_host["cv_scan_idx"] = cv_scan_idx
                out_host["cv_adduct"] = cv_adduct
                out_host["cv_polarity"] = cv_polarity
                out_host["cv_ce"] = cv_ce
                out_host["cv_ann_rec"] = cv_ann_rec
                out_host["cv_bag_formula"] = cv_bag_formula
                out_host["cv_s_valid"] = cv_s_valid
                out_host["cv_s_add"] = cv_s_add
                out_host["cv_s_pol"] = cv_s_pol
                out_host["cv_s_ce"] = cv_s_ce
                out_host["cv_s_energy"] = cv_s_energy
                out_host["cv_s_deltas"] = cv_s_deltas
                if cv_bag_f_ann_xf is not None:
                    out_host["cv_bag_f_ann_xf"] = cv_bag_f_ann_xf
            if B_br > 0:
                out_host["br_hash"] = br_hash
                out_host["br_is_dom"] = br_is_dom
                out_host["br_mz"] = br_mz
                out_host["br_pmz"] = br_pmz
                out_host["br_w"] = br_w
                out_host["br_peak_valid"] = br_peak_valid
                out_host["br_scan_idx"] = br_scan_idx
                out_host["br_adduct"] = br_adduct
                out_host["br_polarity"] = br_polarity
                out_host["br_ce"] = br_ce
                out_host["br_s_valid"] = br_s_valid
                out_host["br_s_add"] = br_s_add
                out_host["br_s_pol"] = br_s_pol
                out_host["br_s_ce"] = br_s_ce
                out_host["br_s_energy"] = br_s_energy
            yield out_host


class GpuMoleculeStore:
    """Compact device-resident store holding ALL active clean MO + SO corpus + decoy molecules (~5.4 GiB VRAM, 0 disk seeks)."""

    def __init__(
        self,
        index: CorpusIndex,
        mols0_dir: Path,
        mols1_dir: Path,
        device: torch.device,
        *,
        mols5_dir: Path | None = None,
        mols6_dir: Path | None = None,
        chunk_mols: int = 128_000,
    ):
        self.device = device
        act0 = (
            np.concatenate([index.grp_owners.astype(np.int64), index.so_owners.astype(np.int64)])
            if index.so_owners is not None and len(index.so_owners) > 0
            else index.grp_owners.astype(np.int64)
        )
        act1 = (
            np.concatenate([index.grp_decoys.astype(np.int64), index.so_decoys.astype(np.int64)])
            if index.so_decoys is not None and len(index.so_decoys) > 0
            else index.grp_decoys.astype(np.int64)
        )
        active: dict[int, np.ndarray] = {
            0: np.unique(act0),
            1: np.unique(act1),
        }
        parts: dict[int, MoleculePart] = {
            0: MoleculePart.open(Path(mols0_dir)),
            1: MoleculePart.open(Path(mols1_dir)),
        }
        if mols5_dir is not None and Path(mols5_dir).is_dir() and len(index.owner_gen_rows) > 0:
            active[5] = np.unique(index.owner_gen_rows.astype(np.int64))
            parts[5] = MoleculePart.open(Path(mols5_dir))
        if mols6_dir is not None and Path(mols6_dir).is_dir() and len(index.owner_sw_rows) > 0:
            active[6] = np.unique(index.owner_sw_rows.astype(np.int64))
            parts[6] = MoleculePart.open(Path(mols6_dir))
        srcs = sorted(parts)

        # Map each (source, table_row) -> compact local position inside each part
        part_sel: dict[int, np.ndarray] = {}
        self.uid_map: dict[int, np.ndarray] = {}
        base = 0
        atoms_list, bonds_list = [], []
        fp_len_list, g_len_list, f_len_list, h_has_list = [], [], [], []

        for src in srcs:
            p = parts[src]
            rows = np.asarray(p.rows, dtype=np.int64)
            max_r = int(rows.max()) + 1 if len(rows) else 1
            row2pos = np.full(max_r, -1, dtype=np.int64)
            row2pos[rows] = np.arange(len(rows), dtype=np.int64)
            act_rows = active[src]
            act_rows = act_rows[(act_rows >= 0) & (act_rows < max_r)]
            pos = row2pos[act_rows]
            keep = pos >= 0
            act_rows = act_rows[keep]
            pos = pos[keep]
            # Sort by part position so chunked reads are strictly sequential on NVMe!
            ord_p = np.argsort(pos, kind="mergesort")
            pos = pos[ord_p]
            act_rows = act_rows[ord_p]
            part_sel[src] = pos

            u_map = np.full(max_r, -1, dtype=np.int64)
            u_map[act_rows] = base + np.arange(len(pos), dtype=np.int64)
            self.uid_map[src] = u_map
            base += len(pos)

            atoms_list.append(np.asarray(p.atoms, dtype=np.int64)[pos])
            bonds_list.append(np.asarray(p.bonds, dtype=np.int64)[pos])
            fp_off_p = np.asarray(p.fp_off, dtype=np.int64)
            g_off_p = np.asarray(p.g_off, dtype=np.int64)
            f_off_p = np.asarray(p.f_off, dtype=np.int64)
            hi_p = np.asarray(p.f_hi_off, dtype=np.int64)[pos]
            fp_len_list.append(fp_off_p[pos + 1] - fp_off_p[pos])
            g_len_list.append(g_off_p[pos + 1] - g_off_p[pos])
            f_len_list.append(f_off_p[pos + 1] - f_off_p[pos])
            h_has_list.append(hi_p >= 0)

        self.n = base
        self.atoms = np.concatenate(atoms_list) if atoms_list else np.zeros(0, dtype=np.int64)
        self.bonds = np.concatenate(bonds_list) if bonds_list else np.zeros(0, dtype=np.int64)
        fp_len_all = np.concatenate(fp_len_list) if fp_len_list else np.zeros(0, dtype=np.int64)
        g_len_all = np.concatenate(g_len_list) if g_len_list else np.zeros(0, dtype=np.int64)
        f_len_all = np.concatenate(f_len_list) if f_len_list else np.zeros(0, dtype=np.int64)
        h_has_all = np.concatenate(h_has_list) if h_has_list else np.zeros(0, dtype=np.bool_)
        h_len_all = np.where(h_has_all, f_len_all, 0)

        self.fp_off = np.r_[0, np.cumsum(fp_len_all)].astype(np.int64)
        self.g_off = np.r_[0, np.cumsum(g_len_all)].astype(np.int64)
        self.f_off = np.r_[0, np.cumsum(f_len_all)].astype(np.int64)
        h_cum = np.r_[0, np.cumsum(h_len_all)].astype(np.int64)
        self.f_hi_off = np.where(h_has_all, h_cum[:-1], -1).astype(np.int64)

        tot_fp = int(self.fp_off[-1])
        tot_g = int(self.g_off[-1])
        tot_f = int(self.f_off[-1])
        tot_h = max(1, int(h_cum[-1]))

        # Pre-allocate exact compact device buffers
        self.dev: dict[str, torch.Tensor] = {
            "fp_idx": torch.empty(tot_fp, dtype=torch.int16, device=device),
            "fp_val": torch.empty(tot_fp, dtype=torch.uint8, device=device),
            "g_data": torch.empty(tot_g, dtype=torch.uint8, device=device),
            "f_lo": torch.empty(tot_f, dtype=torch.int64, device=device),
            "f_cuts": torch.empty(tot_f, dtype=torch.uint8, device=device),
            "f_hi": torch.zeros(tot_h, dtype=torch.int64, device=device),
        }

        # Stream each part sequentially in chunks to keep host anon < 1.5 GiB during startup
        cur_fp = cur_g = cur_f = cur_h = 0
        for src in srcs:
            p = parts[src]
            pos = part_sel[src]
            if len(pos) == 0:
                continue
            fp_off_p = np.asarray(p.fp_off, dtype=np.int64)
            g_off_p = np.asarray(p.g_off, dtype=np.int64)
            f_off_p = np.asarray(p.f_off, dtype=np.int64)
            hi_off_p = np.asarray(p.f_hi_off, dtype=np.int64)

            for c0 in range(0, len(pos), chunk_mols):
                sub = pos[c0 : c0 + chunk_mols]
                # 1. FP
                cur_fp = self._copy_span(p.fp_idx, fp_off_p, sub, self.dev["fp_idx"], cur_fp, torch.int16)
                _ = self._copy_span(p.fp_val, fp_off_p, sub, self.dev["fp_val"], cur_fp - int((fp_off_p[sub + 1] - fp_off_p[sub]).sum()), torch.uint8)
                # 2. Graphs
                cur_g = self._copy_span(p.g_data, g_off_p, sub, self.dev["g_data"], cur_g, torch.uint8)
                # 3. Fragments (lo, cuts)
                n_f_c = int((f_off_p[sub + 1] - f_off_p[sub]).sum())
                self._copy_span(p.f_lo, f_off_p, sub, self.dev["f_lo"], cur_f, torch.int64)
                self._copy_span(p.f_cuts, f_off_p, sub, self.dev["f_cuts"], cur_f, torch.uint8)
                cur_f += n_f_c
                # 4. Fragment high words (only molecules with atoms > 64)
                h_st = hi_off_p[sub]
                h_ok = h_st >= 0
                if h_ok.any():
                    h_s = h_st[h_ok]
                    h_l = (f_off_p[sub[h_ok] + 1] - f_off_p[sub[h_ok]])
                    n_hc = int(h_l.sum())
                    if n_hc > 0:
                        lo_r, hi_r = int(h_s[0]), int(h_s[-1] + h_l[-1])
                        slab = np.asarray(p.f_hi[lo_r:hi_r])
                        loc_c = np.r_[0, np.cumsum(h_l)]
                        idx_c = np.repeat(h_s - lo_r - loc_c[:-1], h_l) + np.arange(n_hc)
                        self.dev["f_hi"][cur_h : cur_h + n_hc].copy_(
                            torch.from_numpy(np.ascontiguousarray(slab[idx_c].view(np.int64))), non_blocking=False
                        )
                        cur_h += n_hc

        # Release mmap references so page cache can be reclaimed immediately
        del parts

    @staticmethod
    def _copy_span(
        arr: np.ndarray,
        off: np.ndarray,
        sub: np.ndarray,
        dest: torch.Tensor,
        cursor: int,
        dtype: torch.dtype,
    ) -> int:
        starts = off[sub]
        lens = off[sub + 1] - starts
        n = int(lens.sum())
        if n == 0:
            return cursor
        lo, hi = int(starts[0]), int(starts[-1] + lens[-1])
        slab = np.asarray(arr[lo:hi])
        if n == (hi - lo):
            gathered = slab
        else:
            loc = np.r_[0, np.cumsum(lens)]
            idx = np.repeat(starts - lo - loc[:-1], lens) + np.arange(n)
            gathered = slab[idx]
        if dtype == torch.int64 and gathered.dtype == np.uint64:
            gathered = gathered.view(np.int64)
        dest[cursor : cursor + n].copy_(torch.from_numpy(np.ascontiguousarray(gathered)).to(dtype), non_blocking=False)
        return cursor + n

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.dev.values())

    def ids(self, src: np.ndarray, row: np.ndarray) -> np.ndarray:
        out = np.empty(len(src), dtype=np.int64)
        for s, umap in self.uid_map.items():
            m = src == s
            if m.any():
                out[m] = umap[row[m]]
        if (out < 0).any():
            bad = int(np.flatnonzero(out < 0)[0])
            raise KeyError(f"molecule (src={src[bad]}, row={row[bad]}) missing from GpuMoleculeStore")
        return out


class GpuFragmentAssembler:
    """Device-resident molecule gather + annotation expand + Triton `fragment_match` (< 1.5 ms/step on GPU)."""

    def __init__(
        self,
        device: torch.device,
        mol_store: GpuMoleculeStore | None = None,
        a_max: int = 96,
        row_len: int = 136,
        static_n_mols: int = 0,
        static_n_rows: int = 0,
        static_fp_cap: int = 0,
        perm_queries: int = 0,
        k_mem: int = 2,
    ):
        self.device = device
        self.mol_store = mol_store
        self.a_max = a_max
        self.row_len = row_len
        self.static_n_mols = static_n_mols
        self.static_n_rows = static_n_rows
        self.static_fp_cap = static_fp_cap
        self.perm_queries = int(perm_queries)
        self.k_mem = int(k_mem)
        self.elem_mass = torch.as_tensor(ELEMENT_MASSES, dtype=torch.float64, device=device)
        if device.type == "cuda":
            from casmi.kernels.fragment_match import log1p_table

            self.log1p = log1p_table(device)
        else:
            self.log1p = None

    def _assemble_molecules_from_store(self, out: dict[str, torch.Tensor], mol_src: np.ndarray, mol_row: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.mol_store is not None
        st = self.mol_store
        dev = self.device
        A = self.a_max
        row_len = self.row_len
        uid = st.ids(mol_src, mol_row)
        N = len(uid)
        M = max(N, self.static_n_mols) if self.static_n_mols > 0 else N

        atoms_np = st.atoms[uid]
        bonds_np = st.bonds[uid]
        fp_start_np = st.fp_off[uid]
        fp_len_np = st.fp_off[uid + 1] - fp_start_np
        g_rec_np = st.g_off[uid]
        f_start_np = st.f_off[uid]
        f_len_np = st.f_off[uid + 1] - f_start_np
        f_hi_off_np = st.f_hi_off[uid]

        # 1. First-fit graph packing on CPU (~0.1 ms for 512 ints), fixed row count for static torch.compile!
        sizes = 1 + np.minimum(atoms_np, row_len - 1)
        row_p, start_p = pack_first_fit(sizes, row_len, max(1, N))
        raw_rows = int(row_p.max()) + 1 if N > 0 and (row_p >= 0).any() else 1
        if self.static_n_rows > 0:
            n_rows = max(raw_rows, self.static_n_rows)
        else:
            n_rows = ((raw_rows + 31) // 32) * 32 if N >= 64 else raw_rows
        B_cap = BONDS_PER_TOKEN * row_len

        # Compute per-molecule bond destination slot inside its row (vectorized per row)
        bond_at_np = np.zeros(N, dtype=np.int64)
        bond_keep_np = np.zeros(N, dtype=np.int64)
        used_b = np.zeros(n_rows, dtype=np.int64)
        for i in range(N):
            r = int(row_p[i])
            b = int(bonds_np[i])
            if r >= 0 and b > 0 and used_b[r] + b <= B_cap:
                bond_at_np[i] = r * B_cap + used_b[r]
                bond_keep_np[i] = b
                used_b[r] += b

        # Upload small metadata vectors (a few KB)
        atoms_t = torch.from_numpy(atoms_np).to(dev)
        fp_start_t = torch.from_numpy(fp_start_np).to(dev)
        fp_len_t = torch.from_numpy(fp_len_np).to(dev)
        g_rec_t = torch.from_numpy(g_rec_np).to(dev)
        f_src_t = torch.from_numpy(f_start_np).to(dev)
        f_len_t = torch.from_numpy(f_len_np).to(dev)
        f_hi_t = torch.from_numpy(f_hi_off_np).to(dev)
        base_t = torch.from_numpy((np.maximum(row_p, 0) * row_len + np.maximum(start_p, 0)).astype(np.int64)).to(dev)
        off_t = torch.from_numpy(np.maximum(start_p, 0).astype(np.int64)).to(dev)
        bond_at_t = torch.from_numpy(bond_at_np).to(dev)
        bond_keep_t = torch.from_numpy(bond_keep_np).to(dev)

        # 2. Vectorized fingerprint gather on GPU (static-padded with fp_val=0 so torch.compile NEVER recompiles!)
        n_fp = int(fp_len_np.sum())
        fp_cap = max(n_fp, self.static_fp_cap) if self.static_fp_cap > 0 else n_fp
        fp_idx_o = torch.zeros(fp_cap, dtype=torch.int16, device=dev)
        fp_val_o = torch.zeros(fp_cap, dtype=torch.uint8, device=dev)
        fp_row_o = torch.zeros(fp_cap, dtype=torch.int32, device=dev)
        if n_fp > 0:
            fp_first = torch.cumsum(fp_len_t, 0) - fp_len_t
            fp_mol = torch.repeat_interleave(torch.arange(N, device=dev), fp_len_t, output_size=n_fp)
            fp_src = torch.arange(n_fp, device=dev) + (fp_start_t - fp_first)[fp_mol]
            fp_idx_o[:n_fp] = st.dev["fp_idx"][fp_src]
            fp_val_o[:n_fp] = st.dev["fp_val"][fp_src]
            fp_row_o[:n_fp] = fp_mol.to(torch.int32)
        out["fp_idx"] = fp_idx_o
        out["fp_val"] = fp_val_o
        out["fp_row"] = fp_row_o

        # 3. Vectorized graph + mol_bond_adj unpack on GPU (padded cleanly to static M molecules!)
        g_feat = torch.zeros((n_rows * row_len, N_ATOM_FEAT), dtype=torch.uint8, device=dev)
        g_kind = torch.zeros((n_rows * row_len,), dtype=torch.uint8, device=dev)
        g_mol = torch.zeros((n_rows * row_len,), dtype=torch.int16, device=dev)
        g_bond_pos = torch.zeros((n_rows, B_cap, 2), dtype=torch.uint8, device=dev)
        g_bond = torch.zeros((n_rows, B_cap), dtype=torch.uint8, device=dev)
        g_mol_tok = torch.zeros((M,), dtype=torch.int32, device=dev)
        g_len = torch.ones((M,), dtype=torch.int16, device=dev)
        g_tok = torch.zeros((M, A + 1), dtype=torch.int32, device=dev)
        g_mol_tok[:N] = base_t.to(torch.int32)
        g_len[:N] = (1 + atoms_t).to(torch.int16)
        t_ar = torch.arange(A + 1, device=dev)
        g_tok[:N] = (base_t[:, None] + torch.where(t_ar[None, :] <= atoms_t[:, None], t_ar[None, :], 0)).to(torch.int32)

        slot_ar = torch.arange(N, device=dev, dtype=torch.int16)
        g_kind[base_t] = 1
        g_mol[base_t] = slot_ar

        data = st.dev["g_data"]
        n_atoms_tot = int(atoms_np.sum())
        if n_atoms_tot > 0:
            mol_a = torch.repeat_interleave(torch.arange(N, device=dev), atoms_t, output_size=n_atoms_tot)
            a_loc = torch.arange(n_atoms_tot, device=dev) - (torch.cumsum(atoms_t, 0) - atoms_t)[mol_a]
            tok = base_t[mol_a] + 1 + a_loc
            g_kind[tok] = 2
            g_mol[tok] = mol_a.to(torch.int16)
            at = g_rec_t[mol_a] + HEADER + a_loc * N_ATOM_FEAT
            g_feat[tok] = data[at[:, None] + torch.arange(N_ATOM_FEAT, device=dev)]

        bond_adj = torch.zeros((M, A, A), dtype=torch.uint8, device=dev)
        ar_a = torch.arange(A, device=dev)
        bond_adj[:N, ar_a, ar_a] = torch.where(ar_a[None, :] < atoms_t[:, None], torch.tensor(5, dtype=torch.uint8, device=dev), torch.tensor(0, dtype=torch.uint8, device=dev))

        n_bonds_tot = int(bond_keep_np.sum())
        if n_bonds_tot > 0:
            mol_b = torch.repeat_interleave(torch.arange(N, device=dev), bond_keep_t, output_size=n_bonds_tot)
            b_loc = torch.arange(n_bonds_tot, device=dev) - (torch.cumsum(bond_keep_t, 0) - bond_keep_t)[mol_b]
            bd = g_rec_t[mol_b] + HEADER + atoms_t[mol_b] * N_ATOM_FEAT
            u_b = data[bd + 2 * b_loc]
            v_b = data[bd + 2 * b_loc + 1]
            bt_b = data[bd + 2 * bond_keep_t[mol_b] + b_loc * N_BOND_FEAT]
            o_b = (off_t[mol_b] + 1).to(torch.uint8)
            dest = bond_at_t[mol_b] + b_loc
            pos_flat = g_bond_pos.view(-1, 2)
            pos_flat[dest, 0] = o_b + u_b
            pos_flat[dest, 1] = o_b + v_b
            g_bond.view(-1)[dest] = bt_b

            in_a = (u_b < A) & (v_b < A)
            if in_a.any():
                m_ok = mol_b[in_a]
                uu = u_b[in_a].long()
                vv = v_b[in_a].long()
                tt = bt_b[in_a].clamp(1, 4)
                bond_adj[m_ok, uu, vv] = tt
                bond_adj[m_ok, vv, uu] = tt

        out["g_feat"] = g_feat
        out["g_kind"] = g_kind
        out["g_mol"] = g_mol
        out["g_bond_pos"] = g_bond_pos
        out["g_bond"] = g_bond
        out["g_mol_tok"] = g_mol_tok
        out["g_tok"] = g_tok
        out["g_len"] = g_len
        out["mol_bond_adj"] = bond_adj
        mol_n_frags = torch.zeros((M,), dtype=torch.float32, device=dev)
        mol_n_frags[:N] = f_len_t.float()
        out["mol_n_frags"] = mol_n_frags
        return atoms_t, g_rec_t, f_src_t, f_len_t, f_hi_t

    def assemble(self, host_batch: dict) -> dict[str, torch.Tensor]:
        dev = self.device
        out: dict[str, torch.Tensor] = {}
        n_mols = int(host_batch["n_mols"])
        for k, v in host_batch.items():
            if k in ("n_mols", "mol_src", "mol_row"):
                continue
            out[k] = torch.as_tensor(v, device=dev) if not torch.is_tensor(v) else v.to(dev, non_blocking=True)
        out["n_mols"] = n_mols

        if self.mol_store is not None and "mol_src" in host_batch:
            atoms_t, g_rec_t, f_src_t, f_len_t, f_hi_t = self._assemble_molecules_from_store(
                out, host_batch["mol_src"], host_batch["mol_row"]
            )
            g_data_ref = self.mol_store.dev["g_data"]
            f_lo_ref = self.mol_store.dev["f_lo"]
            f_hi_ref = self.mol_store.dev["f_hi"]
            f_cuts_ref = self.mol_store.dev["f_cuts"]
            f_start_local = torch.cumsum(f_len_t, 0) - f_len_t
        else:
            atoms_t = out["f_atoms"]
            g_rec_t = out["g_rec"]
            f_src_t = out["f_start"]
            f_start_local = out["f_start"]
            f_len_t = out["f_len"]
            f_hi_t = out["f_hi_off"]
            g_data_ref = out["g_data"]
            f_lo_ref = out["f_lo"]
            f_hi_ref = out["f_hi"]
            f_cuts_ref = out["f_cuts"]
            out["mol_n_frags"] = f_len_t.float()

        # 1. Expand compact `ann_rec (B_q, P, ANN_BYTES)` -> `ann (B_q, P, N_ANN)` int16 (plus optional `bag_f_ann` & `cv_ann`)
        B_q, P = out["mz"].shape
        ann = torch.empty((B_q, P, N_ANN), dtype=torch.int16, device=dev)
        _expand(out["ann_rec"], out["bag_formula"][:, None, :], ann)
        out["ann"] = ann
        if "bag_f_ann_xf" in out:
            out["bag_f_ann"] = torch.cat([ann.unsqueeze(1), out.pop("bag_f_ann_xf")], dim=1)

        has_cv = "cv_mz" in host_batch and "cv_q_idx" in host_batch
        B_cv = int(out["cv_mz"].shape[0]) if has_cv else 0
        if has_cv:
            cv_ann = torch.empty((B_cv, P, N_ANN), dtype=torch.int16, device=dev)
            _expand(out["cv_ann_rec"], out["cv_bag_formula"][:, None, :], cv_ann)
            out["cv_ann"] = cv_ann
            if "cv_bag_f_ann_xf" in out:
                out["cv_bag_f_ann"] = torch.cat([cv_ann.unsqueeze(1), out.pop("cv_bag_f_ann_xf")], dim=1)

        # 2. Zero-sync single-kernel multi-adduct multi-scan GPU fragment matching (real + perm + optional cv slice)
        C = out["cand_mol"].shape[1]
        A = self.a_max
        S = out["s_valid"].shape[1]
        B_p = min(self.perm_queries, B_q) if (self.perm_queries > 0 and B_q > self.k_mem) else 0

        frag_code = torch.zeros((B_q * C, P), dtype=torch.int32, device=dev)
        frag_stat = torch.zeros((B_q * C, P, N_FRAGMENT_STATS), dtype=torch.float32, device=dev)
        frag_atoms = torch.zeros((B_q * C, P, A), dtype=torch.uint8, device=dev)

        if B_p > 0:
            if "perm_q_idx" in host_batch:
                perm_q_np = np.asarray(host_batch["perm_q_idx"], dtype=np.int64)[:B_p]
                B_p = len(perm_q_np)
            else:
                perm_q_np = (np.arange(B_p, dtype=np.int64) + self.k_mem) % B_q
            out["perm_q_idx"] = torch.from_numpy(perm_q_np).to(dev)
            perm_frag_code = torch.zeros((B_p * C, P), dtype=torch.int32, device=dev)
            perm_frag_stat = torch.zeros((B_p * C, P, N_FRAGMENT_STATS), dtype=torch.float32, device=dev)
            perm_frag_atoms = torch.zeros((B_p * C, P, A), dtype=torch.uint8, device=dev)
        else:
            perm_q_np = None
            perm_frag_code = perm_frag_stat = perm_frag_atoms = None

        if has_cv:
            cv_q_np = np.asarray(host_batch["cv_q_idx"], dtype=np.int64)
            cv_frag_code = torch.zeros((B_cv * C, P), dtype=torch.int32, device=dev)
            cv_frag_stat = torch.zeros((B_cv * C, P, N_FRAGMENT_STATS), dtype=torch.float32, device=dev)
            cv_frag_atoms = torch.zeros((B_cv * C, P, A), dtype=torch.uint8, device=dev)
        else:
            cv_q_np = None
            cv_frag_code = cv_frag_stat = cv_frag_atoms = None

        n_frags = int(f_len_t.sum().item())
        if n_frags > 0 and dev.type == "cuda":
            from casmi.kernels.fragment_match import fragment_masses, match_fragments

            n_atoms_tot = int(atoms_t.sum().item())
            atom_mass = torch.zeros((n_mols, MAX_ATOMS), dtype=torch.float64, device=dev)
            if n_atoms_tot > 0:
                mol_a = torch.repeat_interleave(torch.arange(n_mols, device=dev), atoms_t, output_size=n_atoms_tot)
                a_loc = torch.arange(n_atoms_tot, device=dev) - (torch.cumsum(atoms_t, 0) - atoms_t)[mol_a]
                at = g_rec_t[mol_a] + HEADER + a_loc * N_ATOM_FEAT
                hs = g_data_ref[at + F_HS].double() * M_H
                atom_mass[mol_a, a_loc] = self.elem_mass[g_data_ref[at + F_ELEMENT].long()] + hs

            mol_f = torch.repeat_interleave(torch.arange(n_mols, device=dev), f_len_t, output_size=n_frags)
            loc_f = torch.arange(n_frags, device=dev) - f_start_local[mol_f]
            frag_src = f_src_t[mol_f] + loc_f
            hi_off = f_hi_t[mol_f]
            frag_hi = torch.where(hi_off >= 0, hi_off + loc_f, -1)
            masses = fragment_masses(f_lo_ref, f_hi_ref, frag_src, frag_hi, mol_f, atom_mass)

            # Build ALL (real + swapped perm + optional cv) active (pair, scan) indices on CPU -> ZERO GPU syncs!
            sv_np = np.asarray(host_batch["s_valid"], dtype=np.bool_)
            sd_np = np.asarray(host_batch["s_deltas"], dtype=np.float64)
            cv_np = np.asarray(host_batch["cand_valid"], dtype=np.bool_)
            cm_np = np.asarray(host_batch["cand_mol"], dtype=np.int64)
            s_ok_np = sv_np & (~np.isnan(sd_np[..., 0]))

            # Real active triples (b, c, s): (B_q, C, S)
            real_mask = cv_np[:, :, None] & s_ok_np[:, None, :]
            rb, rc, rs = np.nonzero(real_mask)
            n_real = len(rb)
            r_mol = cm_np[rb, rc].astype(np.int32)
            r_spec = (rb * S + rs).astype(np.int32)
            r_bc = (rb * C + rc).astype(np.int64)

            mol_parts = [r_mol]
            spec_parts = [r_spec]

            if B_p > 0 and perm_q_np is not None:
                p_s_ok = s_ok_np[perm_q_np]  # (B_p, S)
                perm_mask = cv_np[:B_p, :, None] & p_s_ok[:, None, :]
                pb, pc, ps = np.nonzero(perm_mask)
                n_perm = len(pb)
                p_src_b = perm_q_np[pb]
                pm_mol = cm_np[pb, pc].astype(np.int32)
                pm_spec = (p_src_b * S + ps).astype(np.int32)
                pm_bc = (pb * C + pc).astype(np.int64)
                mol_parts.append(pm_mol)
                spec_parts.append(pm_spec)
            else:
                n_perm = 0
                pm_bc = None

            if has_cv and cv_q_np is not None:
                cv_sv_np = np.asarray(host_batch["cv_s_valid"], dtype=np.bool_)
                cv_sd_np = np.asarray(host_batch["cv_s_deltas"], dtype=np.float64)
                cv_s_ok_np = cv_sv_np & (~np.isnan(cv_sd_np[..., 0]))
                cv_cvalid = cv_np[cv_q_np]
                cv_cmol = cm_np[cv_q_np]
                cv_mask = cv_cvalid[:, :, None] & cv_s_ok_np[:, None, :]
                cb, cc, cs = np.nonzero(cv_mask)
                n_cv = len(cb)
                c_mol = cv_cmol[cb, cc].astype(np.int32)
                c_spec = (B_q * S + cb * S + cs).astype(np.int32)
                c_bc = (cb * C + cc).astype(np.int64)
                mol_parts.append(c_mol)
                spec_parts.append(c_spec)
            else:
                n_cv = 0
                c_bc = None

            all_mol = np.concatenate(mol_parts) if len(mol_parts) > 1 else mol_parts[0]
            all_spec = np.concatenate(spec_parts) if len(spec_parts) > 1 else spec_parts[0]

            n_tot = len(all_mol)
            if n_tot > 0:
                ar_s = torch.arange(S, device=dev)[None, :, None]
                # (B_q, S, P) -> (B_q * S, P): mask peaks belonging to each scan slot
                is_s_all = out["peak_valid"][:, None, :] & (out["scan_idx"][:, None, :] == ar_s)
                q_mz_flat = torch.where(
                    is_s_all,
                    out["mz"][:, None, :].expand(B_q, S, P),
                    torch.full((B_q, S, P), -1e9, dtype=out["mz"].dtype, device=dev),
                ).reshape(B_q * S, P).contiguous()
                deltas_flat = out["s_deltas"].reshape(B_q * S, 2).contiguous()
                is_s_flat = is_s_all.reshape(B_q * S, P)

                if has_cv:
                    cv_is_s_all = out["cv_peak_valid"][:, None, :] & (out["cv_scan_idx"][:, None, :] == ar_s)
                    cv_q_mz_flat = torch.where(
                        cv_is_s_all,
                        out["cv_mz"][:, None, :].expand(B_cv, S, P),
                        torch.full((B_cv, S, P), -1e9, dtype=out["cv_mz"].dtype, device=dev),
                    ).reshape(B_cv * S, P)
                    q_mz_flat = torch.cat([q_mz_flat, cv_q_mz_flat], dim=0).contiguous()
                    deltas_flat = torch.cat([deltas_flat, out["cv_s_deltas"].reshape(B_cv * S, 2)], dim=0).contiguous()
                    is_s_flat = torch.cat([is_s_flat, cv_is_s_all.reshape(B_cv * S, P)], dim=0)

                n_q = torch.full((q_mz_flat.shape[0],), P, dtype=torch.int32, device=dev)

                p_mol_t = torch.from_numpy(all_mol).to(dev)
                p_spec_t = torch.from_numpy(all_spec).to(dev)
                p_dest_t = torch.arange(n_tot, dtype=torch.int32, device=dev)

                o_code = torch.zeros((n_tot, P), dtype=torch.uint8, device=dev)
                o_atoms = torch.zeros((n_tot, P, MAX_ATOMS), dtype=torch.uint8, device=dev)
                o_stat = torch.zeros((n_tot, P, N_FRAGMENT_STATS), dtype=torch.float32, device=dev)
                match_fragments(
                    p_mol_t, p_spec_t, p_dest_t, f_start_local, f_len_t, f_src_t, f_hi_t,
                    masses, f_cuts_ref, f_lo_ref, f_hi_ref, q_mz_flat, n_q, deltas_flat, self.log1p,
                    o_code, o_atoms, o_stat, TOL_PPM, TOL_ABS,
                )

                # Different scans of the same (b, c) own disjoint peak positions -> index_add_ is 100% exact!
                if n_real > 0:
                    m_r = is_s_flat[p_spec_t[:n_real].long()]
                    r_bc_t = torch.from_numpy(r_bc).to(dev)
                    frag_code.index_add_(0, r_bc_t, (o_code[:n_real].to(torch.int32) * m_r.to(torch.int32)))
                    frag_stat.index_add_(0, r_bc_t, o_stat[:n_real] * m_r[..., None].to(o_stat.dtype))
                    frag_atoms.index_add_(0, r_bc_t, o_atoms[:n_real, :, :A] * m_r[..., None].to(torch.uint8))

                off_p = n_real + n_perm
                if n_perm > 0 and perm_frag_code is not None and pm_bc is not None:
                    m_p = is_s_flat[p_spec_t[n_real:off_p].long()]
                    pm_bc_t = torch.from_numpy(pm_bc).to(dev)
                    perm_frag_code.index_add_(0, pm_bc_t, (o_code[n_real:off_p].to(torch.int32) * m_p.to(torch.int32)))
                    perm_frag_stat.index_add_(0, pm_bc_t, o_stat[n_real:off_p] * m_p[..., None].to(o_stat.dtype))
                    perm_frag_atoms.index_add_(0, pm_bc_t, o_atoms[n_real:off_p, :, :A] * m_p[..., None].to(torch.uint8))

                if n_cv > 0 and cv_frag_code is not None and c_bc is not None:
                    m_c = is_s_flat[p_spec_t[off_p:].long()]
                    c_bc_t = torch.from_numpy(c_bc).to(dev)
                    cv_frag_code.index_add_(0, c_bc_t, (o_code[off_p:].to(torch.int32) * m_c.to(torch.int32)))
                    cv_frag_stat.index_add_(0, c_bc_t, o_stat[off_p:] * m_c[..., None].to(o_stat.dtype))
                    cv_frag_atoms.index_add_(0, c_bc_t, o_atoms[off_p:, :, :A] * m_c[..., None].to(torch.uint8))

        out["frag_code"] = frag_code.to(torch.uint8).view(B_q, C, P)
        out["frag_stat"] = frag_stat.view(B_q, C, P, N_FRAGMENT_STATS)
        out["frag_atoms"] = frag_atoms.bool().view(B_q, C, P, A)
        if B_p > 0 and perm_frag_code is not None:
            out["perm_frag_code"] = perm_frag_code.to(torch.uint8).view(B_p, C, P)
            out["perm_frag_stat"] = perm_frag_stat.view(B_p, C, P, N_FRAGMENT_STATS)
            out["perm_frag_atoms"] = perm_frag_atoms.bool().view(B_p, C, P, A)
        if has_cv and cv_frag_code is not None:
            out["cv_frag_code"] = cv_frag_code.to(torch.uint8).view(B_cv, C, P)
            out["cv_frag_stat"] = cv_frag_stat.view(B_cv, C, P, N_FRAGMENT_STATS)
            out["cv_frag_atoms"] = cv_frag_atoms.bool().view(B_cv, C, P, A)
        return out
