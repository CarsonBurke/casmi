"""SpecDelta v1 — Fragment-Aligned Delta-Spectrum Analog Physics Engine.

Core physics:
  For a query spectrum `S_Q`, candidate molecule `C`, and query-only retrieved
  spectral analog `(S_A, A)` from V4+H2-embargoed `library_open_v2` (strictly
  masking `metric_key(A) == metric_key(C)` so exact-match lookup is impossible):

  1. Partition `S_Q` peaks against `S_A` peaks using `Delta_m = M(C) - M(A)`:
     - Conserved (`|mz_Q - mz_A| <= tol`)
     - Shifted (`|(mz_Q - mz_A) - Delta_m| <= tol`, when `|Delta_m| >= 0.5 Da`)
     - Novel (`S_Q` only) and Vanished (`S_A` only)
  2. Partition `C`'s atoms relative to `A` into conserved (`C ∩ A`) vs modified
     (`C \\ A`) using fast Numba Weisfeiler-Lehman / Morgan radius-0..3 multiset
     atom-environment hashes directly on `PackedStore` `(atom_feat, bonds, bond_feat)`.
     Zero RDKit MCS in inner loops, exact atom-index alignment with `frag_lo/hi`.
  3. Intersect (1) and (2) through `C`'s real fragment-atom bitmasks (`frag_lo/hi`,
     `formula_mass`, `frag_cuts`), using zero-centered per-`(C, A)` conservation
     `delta_cons(f) = frag_cons_frac(f) - mu_cons(C, A)`:
     - Conserved peaks must lie on conserved atoms (`delta_cons > 0`, neutral loss modified).
     - Shifted peaks (`+Delta_m`) must lie on modified atoms (`delta_cons < 0`, neutral loss conserved).
     Zero-centering guarantees SwapGuard permutation invariance (`E[score | perm] ~= 0`).

STRICT COMPLIANCE: ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `in_library`,
strict V4 + SHA-256-verified opaque-H2 embargo (`data/splits/h2_embargo_mask_library_open_v2.npy`),
NEVER touching sealed H2.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi.analogs_embed import (
    MAX_ADDUCT_ID,
    pack_scans_batch,
    pool_bag_embeddings,
)
from casmi.chem import metric_keys
from casmi.e2s.kpack import PackedSpectra
from casmi.generate.modular_np import load_v4_embargo_keys
from casmi.molstore import atom_features, bond_features
from casmi.specworld.data import check_unsealed

H_MASS = 1.00782503223
PROTON_MASS = 1.007276466621
EXPECTED_H2_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
EXPECTED_LIB_STRUCT_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"

N_PAIR_FEATURES = 26
PAIR_FEATURE_NAMES: tuple[str, ...] = (
    "sim_se3",
    "abs_delta_m_scaled",
    "is_shifted_analog",
    "mu_cons",
    "n_cons_peaks",
    "n_shift_peaks",
    "w_cons_total",
    "w_shift_total",
    "w_cons_explained",
    "w_shift_explained",
    "w_novel_explained",
    "cons_centered_mean",
    "shift_centered_mean",
    "cons_centered_sum",
    "shift_centered_sum",
    "novel_mod_centered_sum",
    "cons_raw_align",
    "shift_raw_align",
    "cons_contradiction",
    "shift_contradiction",
    "cons_cut_mean",
    "shift_cut_mean",
    "vanish_weight",
    "w_vanish_explained",
    "vanish_centered_contra",
    "exact_delta_score",
)

N_PAIR_FEATURES_V2 = 44
PAIR_FEATURE_NAMES_V2: tuple[str, ...] = PAIR_FEATURE_NAMES + (
    "n_nl_cons_peaks",
    "n_nl_shift_peaks",
    "w_nl_cons_explained",
    "w_nl_shift_explained",
    "nl_cons_comp_centered_sum",
    "nl_shift_comp_centered_sum",
    "nl_cons_comp_centered_mean",
    "nl_shift_comp_centered_mean",
    "nl_cons_comp_contra",
    "nl_shift_comp_contra",
    "vanish_strong_weight",
    "vanish_zero_contra_pos",
    "vanish_mod_support",
    "vanish_strong_contra",
    "vanish_shift_expl_w",
    "vanish_shift_contra",
    "cons_comp_mod_sum",
    "exact_delta_score_v2",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_v4_h2_embargo_keys(data_root: Path, *, verify_sha256: bool = True) -> tuple[set[str], dict[str, str]]:
    """Load strict V4 + SHA-256-verified opaque-H2 embargo key set (14-char metric keys).

    NEVER touches sealed H2.
    """
    mask_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.npy")
    meta_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.json")
    struct_path = check_unsealed(data_root / "library_open_v2/structures.parquet")

    mask_sha = _sha256_file(mask_path) if verify_sha256 else EXPECTED_H2_MASK_SHA256
    struct_sha = _sha256_file(struct_path) if verify_sha256 else EXPECTED_LIB_STRUCT_SHA256
    if verify_sha256:
        meta = json.loads(meta_path.read_text())
        if mask_sha != EXPECTED_H2_MASK_SHA256 or mask_sha != meta.get("mask_sha256"):
            raise RuntimeError(f"H2 embargo mask SHA-256 mismatch: got {mask_sha}")
        if struct_sha != EXPECTED_LIB_STRUCT_SHA256 or struct_sha != meta.get("library_structures_sha256"):
            raise RuntimeError(f"library_open_v2 structures SHA-256 mismatch: got {struct_sha}")

    forbid: set[str] = {str(k)[:14] for k in load_v4_embargo_keys(data_root) if k}
    h2_mask = np.load(mask_path, allow_pickle=False)
    lib_df = pl.read_parquet(struct_path, columns=["key", "train_ik14s"]).filter(pl.Series(h2_mask))
    for k, tiks in zip(lib_df["key"].to_list(), lib_df["train_ik14s"].to_list(), strict=True):
        if k:
            forbid.add(str(k)[:14])
        if tiks:
            for t in tiks:
                if t:
                    forbid.add(str(t)[:14])
    return forbid, {"mask_sha256": mask_sha, "structures_sha256": struct_sha}


def _decode_mkey(k: object) -> str:
    """Decode canonical 14-char metric key from `bytes`/`np.bytes_`/`str`/`None`."""
    if k is None:
        return ""
    if isinstance(k, (bytes, bytearray, np.bytes_)):
        return bytes(k).decode("ascii")[:14]
    return str(k)[:14]


def canonical_keys_for_candidates(cands_df: pl.DataFrame, *, workers: int = 1) -> list[str]:
    """Resolve canonical 14-char metric keys for candidate rows. Fail closed (NEVER fall back to raw ik14)."""
    if "metric_key" in cands_df.columns:
        return [_decode_mkey(k) for k in cands_df["metric_key"].to_list()]
    if "key" in cands_df.columns:
        return [_decode_mkey(k) for k in cands_df["key"].to_list()]
    if "smiles" in cands_df.columns:
        mks = metric_keys(cands_df["smiles"].to_list(), workers=workers)
        return [_decode_mkey(k) for k in mks.tolist()]
    raise ValueError(
        "Candidates table lacks canonical 'metric_key'/'key' and 'smiles'; refusing unsafe raw 'ik14' fallback."
    )


def select_query_only_top_m_analogs(
    top_indices: np.ndarray,
    top_sims: np.ndarray,
    bank_keys: list[str],
    pol_rows: np.ndarray,
    top_m: int,
) -> list[tuple[int, float]]:
    """Select top-`M` polarity-matched analogs strictly from query spectrum ONLY (never pre-excluding owner)."""
    sel_a: list[tuple[int, float]] = []
    seen_k: set[str] = set()
    for j in range(len(top_indices)):
        li = int(top_indices[j])
        sim = float(top_sims[j])
        if sim < -1e5:
            continue
        ak = bank_keys[li]
        if ak in seen_k:
            continue
        if int(pol_rows[li]) < 0:
            continue
        seen_k.add(ak)
        sel_a.append((li, sim))
        if len(sel_a) >= top_m:
            break
    return sel_a


def load_owner_scan_lists(
    spectra_parquet: Path,
    owner_mol_ids: np.ndarray,
    owner_is_neg: np.ndarray,
    fallback_rows: np.ndarray,
    *,
    max_scans: int = 8,
) -> list[list[int]]:
    """Select up to `max_scans` same-polarity HR `store_row`s per owner from `library_open_v2/spectra.parquet`.

    Guarantees training retrieval (`encode_query_bags_specembed`) and delta-spectrum scoring
    read the EXACT same scan list per owner (100% train/eval parity).
    """
    mol_list = sorted({int(m) for m in owner_mol_ids})
    spec_df = pl.read_parquet(
        spectra_parquet, columns=["mol_id", "store_row", "mode", "high_res"]
    ).filter(pl.col("high_res") & pl.col("mol_id").is_in(mol_list))

    by_mol_pol: dict[tuple[int, bool], list[int]] = {}
    for mid_v, sr_v, mode_v in spec_df.select("mol_id", "store_row", "mode").iter_rows():
        sr = int(sr_v)
        if sr < 0:
            continue
        k = (int(mid_v), str(mode_v) == "negative")
        lst = by_mol_pol.setdefault(k, [])
        if len(lst) < max_scans:
            lst.append(sr)

    out: list[list[int]] = []
    for mid, is_neg, fb in zip(owner_mol_ids, owner_is_neg, fallback_rows, strict=True):
        scans = list(by_mol_pol.get((int(mid), bool(is_neg)), ()))
        if not scans and int(fb) >= 0:
            scans = [int(fb)]
        out.append(scans)
    return out


def filter_embargoed_mc_rows(
    mc_rows_2d: np.ndarray,
    mc_row_to_mkey: dict[int, str],
    forbid_keys: set[str],
) -> tuple[np.ndarray, int]:
    """Mask out any cached hard-rival `mc_row` whose canonical metric_key is in `forbid_keys`.

    Returns `(filtered_mc_rows_2d, n_dropped)`.
    """
    out = np.array(mc_rows_2d, dtype=np.int64, copy=True)
    n_dropped = 0
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            mr = int(out[i, j])
            if mr < 0:
                continue
            mk = mc_row_to_mkey.get(mr, "")
            if (not mk) or (mk in forbid_keys):
                out[i, j] = -1
                n_dropped += 1
    return out, n_dropped


# ---------------------------------------------------------------------------
# Fast Numba Weisfeiler-Lehman / Morgan Atom-Environment Hashing (r = 0..3)
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _splitmix64(x: np.uint64) -> np.uint64:
    x = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True, nogil=True)
def wl_atom_hashes(
    atom_feat: np.ndarray,
    bonds: np.ndarray,
    bond_feat: np.ndarray,
) -> np.ndarray:
    """Compute exact permutation-invariant WL/Morgan atom-environment hashes at radii 0, 1, 2, 3.

    Args:
        atom_feat: (N, 9) int8 from MolStore / PackedStore
        bonds: (B, 2) int16
        bond_feat: (B, 3) int8

    Returns:
        (N, 4) uint64 hashes for radii 0, 1, 2, 3.
    """
    n = atom_feat.shape[0]
    out = np.zeros((n, 4), dtype=np.uint64)
    if n == 0:
        return out

    # Radius 0: hash atom_feat[i]
    for i in range(n):
        h = np.uint64(0x243F6A8885A308D3)
        for j in range(atom_feat.shape[1]):
            v = np.uint64(int(atom_feat[i, j]) + 16)
            h = _splitmix64(h ^ (v + np.uint64(j) * np.uint64(0x100000001B3)))
        out[i, 0] = h

    # Build CSR adjacency list with packed bond code
    b_cnt = bonds.shape[0]
    deg = np.zeros(n, dtype=np.int32)
    for e in range(b_cnt):
        u = int(bonds[e, 0])
        v = int(bonds[e, 1])
        if 0 <= u < n and 0 <= v < n:
            deg[u] += 1
            deg[v] += 1

    adj_off = np.zeros(n + 1, dtype=np.int32)
    for i in range(n):
        adj_off[i + 1] = adj_off[i] + deg[i]
    total_e = adj_off[n]
    adj_nbr = np.empty(total_e, dtype=np.int32)
    adj_bcode = np.empty(total_e, dtype=np.uint64)
    cur = adj_off[:-1].copy()
    for e in range(b_cnt):
        u = int(bonds[e, 0])
        v = int(bonds[e, 1])
        if 0 <= u < n and 0 <= v < n:
            bc = np.uint64(
                (int(bond_feat[e, 0]) & 7)
                | ((int(bond_feat[e, 1]) & 3) << 3)
                | ((int(bond_feat[e, 2]) & 3) << 5)
            )
            pu = cur[u]
            adj_nbr[pu] = v
            adj_bcode[pu] = bc
            cur[u] = pu + 1
            pv = cur[v]
            adj_nbr[pv] = u
            adj_bcode[pv] = bc
            cur[v] = pv + 1

    # Radii 1, 2, 3
    max_deg = 0
    for i in range(n):
        if deg[i] > max_deg:
            max_deg = deg[i]
    buf = np.empty(max(1, max_deg), dtype=np.uint64)

    for r in range(1, 4):
        for i in range(n):
            lo = adj_off[i]
            hi = adj_off[i + 1]
            d = hi - lo
            for k in range(d):
                nbr = adj_nbr[lo + k]
                bc = adj_bcode[lo + k]
                buf[k] = _splitmix64(out[nbr, r - 1] ^ (bc * np.uint64(0x9E3779B97F4A7C15)))
            # Insertion sort buf[:d] for exact neighbor-order invariance
            for k in range(1, d):
                key = buf[k]
                j = k - 1
                while j >= 0 and buf[j] > key:
                    buf[j + 1] = buf[j]
                    j -= 1
                buf[j + 1] = key
            h = _splitmix64(out[i, r - 1] ^ np.uint64(r * 0x517CC1B727220A95))
            for k in range(d):
                h = _splitmix64(h ^ (buf[k] + np.uint64(k + 1) * np.uint64(0x9E3779B97F4A7C15)))
            out[i, r] = h

    return out


def wl_hashes_from_smiles(smiles: str) -> tuple[np.ndarray, float] | None:
    """Compute WL hashes (N, 4) uint64 and exact monoisotopic neutral mass from SMILES via RDKit."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    af = atom_features(mol)
    b, bf = bond_features(mol)
    mass = float(Descriptors.ExactMolWt(mol))
    return wl_atom_hashes(af, b, bf), mass


@njit(cache=True, nogil=True)
def atom_conservation_scores(
    hashes_c: np.ndarray,
    hashes_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Multiset-aware atom conservation scores for candidate `C` relative to analog `A`.

    Returns:
        atom_cons: (N_C,) float32 in [0, 1]
        atom_mod:  (N_C,) float32 = 1.0 - atom_cons
    """
    nc = hashes_c.shape[0]
    na = hashes_a.shape[0]
    atom_cons = np.zeros(nc, dtype=np.float32)
    atom_mod = np.ones(nc, dtype=np.float32)
    if nc == 0 or na == 0:
        return atom_cons, atom_mod

    weights = np.array([0.05, 0.25, 0.35, 0.35], dtype=np.float32)
    for r in range(4):
        wr = weights[r]
        for i in range(nc):
            hc = hashes_c[i, r]
            cnt_c = 0
            for j in range(nc):
                if hashes_c[j, r] == hc:
                    cnt_c += 1
            cnt_a = 0
            for j in range(na):
                if hashes_a[j, r] == hc:
                    cnt_a += 1
            if cnt_a > 0 and cnt_c > 0:
                frac = float(cnt_a) / float(cnt_c)
                if frac > 1.0:
                    frac = 1.0
                atom_cons[i] += wr * np.float32(frac)

    for i in range(nc):
        c = atom_cons[i]
        if c < 0.0:
            c = 0.0
        elif c > 1.0:
            c = 1.0
        atom_cons[i] = c
        atom_mod[i] = np.float32(1.0) - c
    return atom_cons, atom_mod


# ---------------------------------------------------------------------------
# Consensus Spectrum Merging & Peak Partitioning
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def merge_peaks_sorted(
    mz_all: np.ndarray,
    w_all: np.ndarray,
    max_peaks: int = 64,
    ppm: float = 15.0,
    abs_tol: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge peaks from one or more scans into a sorted consensus peak list (top `max_peaks`, sum(w)=1)."""
    n = mz_all.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)

    order = np.argsort(mz_all)
    m_mz = np.empty(n, dtype=np.float64)
    m_w = np.empty(n, dtype=np.float32)
    k = 0
    for idx in range(n):
        p = order[idx]
        mz = float(mz_all[p])
        w = float(w_all[p])
        if mz <= 0.0 or w <= 0.0 or not np.isfinite(mz) or not np.isfinite(w):
            continue
        if k > 0:
            tol = abs_tol
            ppm_tol = mz * ppm * 1e-6
            if ppm_tol > tol:
                tol = ppm_tol
            if mz - m_mz[k - 1] <= tol:
                if w > m_w[k - 1]:
                    m_mz[k - 1] = mz
                    m_w[k - 1] = np.float32(w)
                continue
        m_mz[k] = mz
        m_w[k] = np.float32(w)
        k += 1

    if k == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)

    m_mz = m_mz[:k]
    m_w = m_w[:k]
    if k > max_peaks:
        top_idx = np.argsort(-m_w)[:max_peaks]
        top_idx = np.sort(top_idx)
        m_mz = m_mz[top_idx]
        m_w = m_w[top_idx]
        k = max_peaks

    s = np.float32(0.0)
    for i in range(k):
        s += m_w[i]
    if s > 0.0:
        for i in range(k):
            m_w[i] /= s
    return m_mz, m_w


def _effective_carrier_mass(carrier_mass: float, charge: int) -> float:
    """Resolve `PackedSpectra.carrier_mass` where NaN encodes standard `[M+H]+` / `[M-H]-`."""
    if np.isfinite(carrier_mass) and abs(carrier_mass) > 0.1:
        return float(carrier_mass)
    if charge < 0:
        return -PROTON_MASS
    return PROTON_MASS


def resolve_store_carrier_mass(adduct_id: int, add_off_lut: np.ndarray, is_neg: bool) -> float:
    """Resolve exact ion carrier mass (`+22.98922` for `[M+Na]+`, `+1.00728` for `[M+H]+`, etc.)
    from `adduct_neutral_offset_lut`, falling back to `±PROTON_MASS` only when unavailable/NaN.
    """
    if 0 <= adduct_id < len(add_off_lut):
        off = float(add_off_lut[adduct_id])
        if np.isfinite(off) and abs(off) > 0.1:
            return -off
    return -PROTON_MASS if is_neg else PROTON_MASS


def resolve_first_valid_precursor_and_carrier(
    precursor_mzs: list[float] | np.ndarray,
    adduct_ids: list[int] | np.ndarray,
    add_off_lut: np.ndarray,
    is_neg: bool,
) -> tuple[float, float]:
    """Select `(precursor_mz, carrier_mass)` from the FIRST scan with a valid finite positive precursor
    (exact parity with `build_consensus_from_packed`)."""
    pmz = 0.0
    c_mass = resolve_store_carrier_mass(-1, add_off_lut, is_neg)
    for p, aid in zip(precursor_mzs, adduct_ids, strict=True):
        pf = float(p)
        if np.isfinite(pf) and pf > 0.0:
            pmz = pf
            c_mass = resolve_store_carrier_mass(int(aid), add_off_lut, is_neg)
            break
    return pmz, c_mass


def build_consensus_from_packed(
    spectra: PackedSpectra,
    scan_ids: list[int] | np.ndarray,
    *,
    max_peaks: int = 64,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Build consensus (mz, w, pmz, carrier_mass, charge) from PackedSpectra scan IDs."""
    mzs = []
    ws = []
    pmz = 0.0
    c_mass = PROTON_MASS
    chg = 1
    got_chg = False
    for sid in scan_ids:
        s = int(sid)
        if s < 0 or s >= len(spectra.precursor_mz):
            continue
        lo = int(spectra.off[s])
        hi = int(spectra.off[s + 1])
        if hi <= lo:
            continue
        m = np.asarray(spectra.mz[lo:hi], dtype=np.float64)
        w = np.asarray(spectra.w[lo:hi], dtype=np.float32)
        ws_sum = float(w.sum())
        if ws_sum > 0:
            w = w / ws_sum
        mzs.append(m)
        ws.append(w)
        if not got_chg:
            chg = int(spectra.charge[s])
            c_mass = -PROTON_MASS if chg < 0 else PROTON_MASS
            got_chg = True
        if pmz <= 0.0 and np.isfinite(spectra.precursor_mz[s]) and float(spectra.precursor_mz[s]) > 0.0:
            pmz = float(spectra.precursor_mz[s])
            chg = int(spectra.charge[s])
            c_mass = _effective_carrier_mass(float(spectra.carrier_mass[s]), chg)
    if not mzs:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32), pmz, c_mass, chg
    mz_c, w_c = merge_peaks_sorted(np.concatenate(mzs), np.concatenate(ws), max_peaks=max_peaks)
    return mz_c, w_c, pmz, c_mass, chg


@njit(cache=True, nogil=True)
def _popcount64(x: np.uint64) -> int:
    # Fast SWAR popcount for uint64 in Numba
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, nogil=True)
def _find_nearest_peak(mz_arr: np.ndarray, target: float, tol: float) -> int:
    """Binary search sorted `mz_arr` for closest peak within `tol`; returns index or -1."""
    n = mz_arr.shape[0]
    if n == 0:
        return -1
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mz_arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    best_i = -1
    best_d = tol + 1.0
    if lo < n:
        d = abs(mz_arr[lo] - target)
        if d <= tol and d < best_d:
            best_d = d
            best_i = lo
    if lo > 0:
        d = abs(mz_arr[lo - 1] - target)
        if d <= tol and d < best_d:
            best_d = d
            best_i = lo - 1
    return best_i


@njit(cache=True, nogil=True)
def score_candidate_analog_pair(
    mz_q: np.ndarray,
    w_q: np.ndarray,
    pmz_q: float,
    c_mass: float,
    mz_a: np.ndarray,
    w_a: np.ndarray,
    delta_m: float,
    sim_se3: float,
    n_atoms: int,
    atom_cons: np.ndarray,
    atom_mod: np.ndarray,
    frag_lo: np.ndarray,
    frag_hi: np.ndarray,
    frag_cuts: np.ndarray,
    frag_formula: np.ndarray,
    formula_mass: np.ndarray,
    ppm: float = 15.0,
    abs_tol: float = 0.005,
    mu_cons_override: float = -1.0,
) -> np.ndarray:
    """Compute the 26-dim fragment-aligned delta-spectrum physics vector for one `(S_Q, C, S_A, A)` tuple.

    Requires `formula_mass` sorted in ascending order (standard in `PackedStore(sort_formulas=True)`).
    """
    feat = np.zeros(N_PAIR_FEATURES, dtype=np.float32)
    feat[0] = np.float32(sim_se3)
    feat[1] = np.float32(min(abs(delta_m), 500.0) / 100.0)
    is_shifted_analog = abs(delta_m) >= 0.5
    feat[2] = np.float32(1.0 if is_shifted_analog else 0.0)

    if n_atoms <= 0 or mz_q.shape[0] == 0 or mz_a.shape[0] == 0 or formula_mass.shape[0] == 0:
        return feat

    if mu_cons_override >= 0.0:
        mu_cons = float(mu_cons_override)
    else:
        mu_cons = 0.0
        for i in range(n_atoms):
            mu_cons += float(atom_cons[i])
        mu_cons /= float(n_atoms)
    mu_mod = 1.0 - mu_cons
    feat[3] = np.float32(mu_cons)

    # Precompute per-formula min-cut and average conservation across min-cut fragments of C
    u_cnt = formula_mass.shape[0]
    f_cnt = frag_lo.shape[0]
    u_min_cut = np.full(u_cnt, 127, dtype=np.int8)
    u_cons_sum = np.zeros(u_cnt, dtype=np.float64)
    u_cons_cnt = np.zeros(u_cnt, dtype=np.int32)

    for f in range(f_cnt):
        u = int(frag_formula[f])
        if u < 0 or u >= u_cnt:
            continue
        cuts = int(frag_cuts[f])
        if cuts > u_min_cut[u]:
            continue
        # Compute fragment atom conservation via bitmask scan
        lo_m = frag_lo[f]
        hi_m = frag_hi[f]
        cnt = 0
        csum = 0.0
        m = lo_m
        while m != np.uint64(0):
            lsb = m & (~m + np.uint64(1))
            idx = _popcount64(lsb - np.uint64(1))
            if idx < n_atoms:
                csum += float(atom_cons[idx])
                cnt += 1
            m ^= lsb
        m = hi_m
        while m != np.uint64(0):
            lsb = m & (~m + np.uint64(1))
            idx = 64 + _popcount64(lsb - np.uint64(1))
            if idx < n_atoms:
                csum += float(atom_cons[idx])
                cnt += 1
            m ^= lsb
        if cnt == 0:
            continue
        f_cons = csum / float(cnt)
        if cuts < u_min_cut[u]:
            u_min_cut[u] = np.int8(cuts)
            u_cons_sum[u] = f_cons
            u_cons_cnt[u] = 1
        else:
            u_cons_sum[u] += f_cons
            u_cons_cnt[u] += 1

    # Track which analog peaks are matched (for vanished weight)
    pa_cnt = mz_a.shape[0]
    a_matched = np.zeros(pa_cnt, dtype=np.uint8)

    n_cons_pk = 0
    n_shift_pk = 0
    w_cons_tot = 0.0
    w_shift_tot = 0.0
    w_cons_expl = 0.0
    w_shift_expl = 0.0
    w_novel_expl = 0.0

    cons_cent_sum = 0.0
    shift_cent_sum = 0.0
    novel_mod_cent_sum = 0.0
    cons_raw_sum = 0.0
    shift_raw_sum = 0.0
    cons_contra = 0.0
    shift_contra = 0.0
    cons_cut_sum = 0.0
    shift_cut_sum = 0.0

    pq_cnt = mz_q.shape[0]
    for p in range(pq_cnt):
        mz = float(mz_q[p])
        wq = float(w_q[p])
        # Skip intact precursor ion (0-cut whole molecule has delta_cons == 0 identically)
        if pmz_q > 0.0 and abs(mz - pmz_q) <= 0.5:
            continue

        tol = abs_tol
        ppm_tol = mz * ppm * 1e-6
        if ppm_tol > tol:
            tol = ppm_tol

        ic = _find_nearest_peak(mz_a, mz, tol)
        is_c = ic >= 0
        w_ac = float(w_a[ic]) if is_c else 0.0
        if is_c:
            a_matched[ic] = 1

        is_s = False
        w_as = 0.0
        if is_shifted_analog:
            ish = _find_nearest_peak(mz_a, mz - delta_m, tol)
            if ish >= 0:
                is_s = True
                w_as = float(w_a[ish])
                a_matched[ish] = 1

        is_n = (not is_c) and (not is_s)

        pw_c = np.sqrt(wq * w_ac) if is_c else 0.0
        pw_s = np.sqrt(wq * w_as) if is_s else 0.0
        if is_c:
            n_cons_pk += 1
            w_cons_tot += pw_c
        if is_s:
            n_shift_pk += 1
            w_shift_tot += pw_s

        # Match peak against candidate C's sorted formula_mass (dh in {-2, -1, 0, +1, +2})
        best_cut = 127
        best_cons_acc = 0.0
        best_cons_n = 0
        for dh in range(-2, 3):
            target_neutral = mz - c_mass - float(dh) * H_MASS
            if target_neutral <= 0.0:
                continue
            # Binary search lower bound for target_neutral - tol
            lo = 0
            hi = u_cnt
            t_lo = target_neutral - tol
            while lo < hi:
                mid = (lo + hi) >> 1
                if formula_mass[mid] < t_lo:
                    lo = mid + 1
                else:
                    hi = mid
            t_hi = target_neutral + tol
            while lo < u_cnt and formula_mass[lo] <= t_hi:
                cnt_u = u_cons_cnt[lo]
                if cnt_u > 0:
                    cu = int(u_min_cut[lo])
                    f_cons = u_cons_sum[lo] / float(cnt_u)
                    if cu < best_cut:
                        best_cut = cu
                        best_cons_acc = f_cons
                        best_cons_n = 1
                    elif cu == best_cut:
                        best_cons_acc += f_cons
                        best_cons_n += 1
                lo += 1

        if best_cons_n > 0:
            pk_cons = best_cons_acc / float(best_cons_n)
            pk_mod = 1.0 - pk_cons
            d_cons = pk_cons - mu_cons  # > 0 iff more conserved than C's average
            d_mod = pk_mod - mu_mod     # = -d_cons; > 0 iff more modified than C's average

            if is_c:
                w_cons_expl += pw_c
                cons_cent_sum += pw_c * d_cons
                cons_raw_sum += pw_c * pk_cons
                if d_mod > 0.0:
                    cons_contra += pw_c * d_mod
                cons_cut_sum += pw_c * float(best_cut)
            if is_s:
                w_shift_expl += pw_s
                shift_cent_sum += pw_s * d_mod
                shift_raw_sum += pw_s * pk_mod
                if d_cons > 0.0:
                    shift_contra += pw_s * d_cons
                shift_cut_sum += pw_s * float(best_cut)
            if is_n:
                w_novel_expl += wq
                novel_mod_cent_sum += wq * d_mod

    vanish_w = 0.0
    w_vanish_expl = 0.0
    vanish_cent_contra = 0.0
    for a in range(pa_cnt):
        if a_matched[a] == 0:
            wa = float(w_a[a])
            vanish_w += wa
            mza = float(mz_a[a])
            # Predicted-but-absent check: does C still have a conserved fragment at vanished peak mz_A?
            tol_a = abs_tol
            ppm_a = mza * ppm * 1e-6
            if ppm_a > tol_a:
                tol_a = ppm_a
            best_cut_a = 127
            best_cons_acc_a = 0.0
            best_cons_n_a = 0
            for dh in range(-2, 3):
                target_neutral = mza - c_mass - float(dh) * H_MASS
                if target_neutral <= 0.0:
                    continue
                lo = 0
                hi = u_cnt
                t_lo = target_neutral - tol_a
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if formula_mass[mid] < t_lo:
                        lo = mid + 1
                    else:
                        hi = mid
                t_hi = target_neutral + tol_a
                while lo < u_cnt and formula_mass[lo] <= t_hi:
                    cnt_u = u_cons_cnt[lo]
                    if cnt_u > 0:
                        cu = int(u_min_cut[lo])
                        f_cons = u_cons_sum[lo] / float(cnt_u)
                        if cu < best_cut_a:
                            best_cut_a = cu
                            best_cons_acc_a = f_cons
                            best_cons_n_a = 1
                        elif cu == best_cut_a:
                            best_cons_acc_a += f_cons
                            best_cons_n_a += 1
                    lo += 1
            if best_cons_n_a > 0:
                pk_cons_a = best_cons_acc_a / float(best_cons_n_a)
                w_vanish_expl += wa
                # Positive iff C predicts a MORE conserved fragment at a VANISHED peak (contradiction!)
                vanish_cent_contra += wa * (pk_cons_a - mu_cons)

    feat[4] = np.float32(n_cons_pk)
    feat[5] = np.float32(n_shift_pk)
    feat[6] = np.float32(w_cons_tot)
    feat[7] = np.float32(w_shift_tot)
    feat[8] = np.float32(w_cons_expl)
    feat[9] = np.float32(w_shift_expl)
    feat[10] = np.float32(w_novel_expl)
    feat[11] = np.float32(cons_cent_sum / (w_cons_expl + 1e-6))
    feat[12] = np.float32(shift_cent_sum / (w_shift_expl + 1e-6))
    feat[13] = np.float32(cons_cent_sum)
    feat[14] = np.float32(shift_cent_sum)
    feat[15] = np.float32(novel_mod_cent_sum)
    feat[16] = np.float32(cons_raw_sum / (w_cons_expl + 1e-6))
    feat[17] = np.float32(shift_raw_sum / (w_shift_expl + 1e-6))
    feat[18] = np.float32(cons_contra)
    feat[19] = np.float32(shift_contra)
    feat[20] = np.float32(cons_cut_sum / (w_cons_expl + 1e-6))
    feat[21] = np.float32(shift_cut_sum / (w_shift_expl + 1e-6))
    feat[22] = np.float32(vanish_w)
    feat[23] = np.float32(w_vanish_expl)
    feat[24] = np.float32(vanish_cent_contra)
    # Zero-parameter physical consistency score (all terms zero-centered -> SwapGuard neutral)
    feat[25] = np.float32(cons_cent_sum + shift_cent_sum + 0.25 * novel_mod_cent_sum - 0.50 * vanish_cent_contra)
    return feat


@njit(cache=True, nogil=True)
def score_candidate_against_analogs(
    mz_q: np.ndarray,
    w_q: np.ndarray,
    pmz_q: float,
    c_mass: float,
    cand_mass: float,
    cand_atom_feat: np.ndarray,
    cand_bonds: np.ndarray,
    cand_bond_feat: np.ndarray,
    cand_frag_lo: np.ndarray,
    cand_frag_hi: np.ndarray,
    cand_frag_cuts: np.ndarray,
    cand_frag_formula: np.ndarray,
    cand_formula_mass: np.ndarray,
    # M analogs packed in CSR-like arrays
    ana_valid: np.ndarray,       # (M,) uint8 (0 if masked e.g. metric_key(A) == metric_key(C))
    ana_sim: np.ndarray,         # (M,) float32
    ana_mass: np.ndarray,        # (M,) float64
    ana_mz: np.ndarray,          # (P_tot,) float64
    ana_w: np.ndarray,           # (P_tot,) float32
    ana_peak_off: np.ndarray,    # (M+1,) int32
    ana_hashes: np.ndarray,      # (A_tot, 4) uint64
    ana_atom_off: np.ndarray,    # (M+1,) int32
    mirror_shift: bool = False,
    shuffle_atoms_seed: int = 0,
) -> np.ndarray:
    """Compute (M, 26) physics features for candidate `C` across `M` retrieved analogs."""
    m_cnt = ana_valid.shape[0]
    out = np.zeros((m_cnt, N_PAIR_FEATURES), dtype=np.float32)
    n_atoms = cand_atom_feat.shape[0]
    if n_atoms == 0 or mz_q.shape[0] == 0:
        return out
    hashes_c = wl_atom_hashes(cand_atom_feat, cand_bonds, cand_bond_feat)
    for m in range(m_cnt):
        if ana_valid[m] == 0:
            continue
        p0 = ana_peak_off[m]
        p1 = ana_peak_off[m + 1]
        a0 = ana_atom_off[m]
        a1 = ana_atom_off[m + 1]
        if p1 <= p0 or a1 <= a0:
            continue
        atom_cons, atom_mod = atom_conservation_scores(hashes_c, ana_hashes[a0:a1])
        if shuffle_atoms_seed != 0 and n_atoms > 1:
            # Deterministic Fisher-Yates shuffle of atom_cons/atom_mod (control!)
            st = np.uint64(shuffle_atoms_seed + m * 1000003 + n_atoms * 97)
            for idx in range(n_atoms - 1, 0, -1):
                st = _splitmix64(st)
                j = int(st % np.uint64(idx + 1))
                tc = atom_cons[idx]
                atom_cons[idx] = atom_cons[j]
                atom_cons[j] = tc
                tm = atom_mod[idx]
                atom_mod[idx] = atom_mod[j]
                atom_mod[j] = tm
        delta_m = cand_mass - float(ana_mass[m])
        if mirror_shift:
            delta_m = -delta_m
        out[m] = score_candidate_analog_pair(
            mz_q,
            w_q,
            pmz_q,
            c_mass,
            ana_mz[p0:p1],
            ana_w[p0:p1],
            delta_m,
            float(ana_sim[m]),
            n_atoms,
            atom_cons,
            atom_mod,
            cand_frag_lo,
            cand_frag_hi,
            cand_frag_cuts,
            cand_frag_formula,
            cand_formula_mass,
        )
    return out


@njit(cache=True, nogil=True)
def score_unsorted_cand_against_analogs(
    mz_q: np.ndarray,
    w_q: np.ndarray,
    pmz_q: float,
    c_mass: float,
    cand_atom_feat: np.ndarray,
    cand_bonds: np.ndarray,
    cand_bond_feat: np.ndarray,
    cand_frag_lo: np.ndarray,
    cand_frag_hi: np.ndarray,
    cand_frag_cuts: np.ndarray,
    cand_frag_formula: np.ndarray,
    cand_formula_mass_unsorted: np.ndarray,
    ana_valid: np.ndarray,
    ana_sim: np.ndarray,
    ana_mass: np.ndarray,
    ana_mz: np.ndarray,
    ana_w: np.ndarray,
    ana_peak_off: np.ndarray,
    ana_hashes: np.ndarray,
    ana_atom_off: np.ndarray,
) -> np.ndarray:
    """Sort `cand_formula_mass_unsorted` (as in `mol_cache`), remap `cand_frag_formula`, and score."""
    u_cnt = cand_formula_mass_unsorted.shape[0]
    if u_cnt == 0:
        return np.zeros((ana_valid.shape[0], N_PAIR_FEATURES), dtype=np.float32)
    order = np.argsort(cand_formula_mass_unsorted)
    inv = np.empty(u_cnt, dtype=np.int32)
    f_mass = np.empty(u_cnt, dtype=np.float64)
    for i in range(u_cnt):
        o = int(order[i])
        inv[o] = np.int32(i)
        f_mass[i] = cand_formula_mass_unsorted[o]
    f_cnt = cand_frag_formula.shape[0]
    f_form = np.empty(f_cnt, dtype=np.int32)
    for f in range(f_cnt):
        u = int(cand_frag_formula[f])
        f_form[f] = inv[u] if (0 <= u < u_cnt) else np.int32(-1)
    cand_mass = float(f_mass[u_cnt - 1])
    return score_candidate_against_analogs(
        mz_q,
        w_q,
        pmz_q,
        c_mass,
        cand_mass,
        cand_atom_feat,
        cand_bonds,
        cand_bond_feat,
        cand_frag_lo,
        cand_frag_hi,
        cand_frag_cuts,
        f_form,
        f_mass,
        ana_valid,
        ana_sim,
        ana_mass,
        ana_mz,
        ana_w,
        ana_peak_off,
        ana_hashes,
        ana_atom_off,
        False,
        0,
    )


# ---------------------------------------------------------------------------
# SpecDelta v2 Physics Kernel (44-dim: Ion + Neutral-Loss Delta + Vanished Contradictions)
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def score_candidate_analog_pair_v2(
    mz_q: np.ndarray,
    w_q: np.ndarray,
    pmz_q: float,
    c_mass: float,
    mz_a: np.ndarray,
    w_a: np.ndarray,
    pmz_a: float,
    delta_m: float,
    sim_se3: float,
    n_atoms: int,
    atom_cons: np.ndarray,
    atom_mod: np.ndarray,
    frag_lo: np.ndarray,
    frag_hi: np.ndarray,
    frag_cuts: np.ndarray,
    frag_formula: np.ndarray,
    formula_mass: np.ndarray,
    ppm: float = 15.0,
    abs_tol: float = 0.005,
    mu_cons_override: float = -1.0,
) -> np.ndarray:
    """Compute the 44-dim SpecDelta v2 physics vector for one `(S_Q, C, S_A, A)` tuple.

    Extends v1's 26 ion-shift features with:
      - Neutral-loss delta alignment (`NL_Q == NL_A` & `NL_Q - NL_A == +Delta_m`)
        intersected with exact complementary neutral-loss atom conservation `comp_cons(C \\ F)`.
      - Strong & shifted vanished-peak / predicted-but-absent ion contradictions at
        both `mz_A` (`Delta_m=0`) and `mz_A + Delta_m`.
    """
    feat = np.zeros(N_PAIR_FEATURES_V2, dtype=np.float32)
    feat[0] = np.float32(sim_se3)
    feat[1] = np.float32(min(abs(delta_m), 500.0) / 100.0)
    is_shifted_analog = abs(delta_m) >= 0.5
    feat[2] = np.float32(1.0 if is_shifted_analog else 0.0)

    if n_atoms <= 0 or mz_q.shape[0] == 0 or mz_a.shape[0] == 0 or formula_mass.shape[0] == 0:
        return feat

    total_cons = 0.0
    for i in range(n_atoms):
        total_cons += float(atom_cons[i])
    mu_cons = float(mu_cons_override) if mu_cons_override >= 0.0 else total_cons / float(n_atoms)
    mu_mod = 1.0 - mu_cons
    feat[3] = np.float32(mu_cons)

    # Precompute per-formula min-cut, retained-ion conservation, and complementary neutral-loss conservation
    u_cnt = formula_mass.shape[0]
    f_cnt = frag_lo.shape[0]
    u_min_cut = np.full(u_cnt, 127, dtype=np.int8)
    u_cons_sum = np.zeros(u_cnt, dtype=np.float64)
    u_comp_sum = np.zeros(u_cnt, dtype=np.float64)
    u_cons_cnt = np.zeros(u_cnt, dtype=np.int32)

    for f in range(f_cnt):
        u = int(frag_formula[f])
        if u < 0 or u >= u_cnt:
            continue
        cuts = int(frag_cuts[f])
        if cuts > u_min_cut[u]:
            continue
        lo_m = frag_lo[f]
        hi_m = frag_hi[f]
        cnt = 0
        csum = 0.0
        m = lo_m
        while m != np.uint64(0):
            lsb = m & (~m + np.uint64(1))
            idx = _popcount64(lsb - np.uint64(1))
            if idx < n_atoms:
                csum += float(atom_cons[idx])
                cnt += 1
            m ^= lsb
        m = hi_m
        while m != np.uint64(0):
            lsb = m & (~m + np.uint64(1))
            idx = 64 + _popcount64(lsb - np.uint64(1))
            if idx < n_atoms:
                csum += float(atom_cons[idx])
                cnt += 1
            m ^= lsb
        if cnt == 0:
            continue
        f_cons = csum / float(cnt)
        rem = n_atoms - cnt
        f_comp = (total_cons - csum) / float(rem) if rem > 0 else mu_cons
        if cuts < u_min_cut[u]:
            u_min_cut[u] = np.int8(cuts)
            u_cons_sum[u] = f_cons
            u_comp_sum[u] = f_comp
            u_cons_cnt[u] = 1
        else:
            u_cons_sum[u] += f_cons
            u_comp_sum[u] += f_comp
            u_cons_cnt[u] += 1

    # Build ascending analog neutral-loss array in O(pa_cnt) (mz_a is sorted ascending)
    pa_cnt = mz_a.shape[0]
    has_nl = (pmz_q > 0.0) and (pmz_a > 0.0)
    nl_a_asc = np.empty(pa_cnt, dtype=np.float64)
    if has_nl:
        for i in range(pa_cnt):
            nl_a_asc[i] = pmz_a - float(mz_a[pa_cnt - 1 - i])

    a_matched = np.zeros(pa_cnt, dtype=np.uint8)

    n_cons_pk = 0
    n_shift_pk = 0
    w_cons_tot = 0.0
    w_shift_tot = 0.0
    w_cons_expl = 0.0
    w_shift_expl = 0.0
    w_novel_expl = 0.0

    cons_cent_sum = 0.0
    shift_cent_sum = 0.0
    novel_mod_cent_sum = 0.0
    cons_raw_sum = 0.0
    shift_raw_sum = 0.0
    cons_contra = 0.0
    shift_contra = 0.0
    cons_cut_sum = 0.0
    shift_cut_sum = 0.0

    # V2 neutral-loss & complementary accumulators
    n_nl_cons_pk = 0
    n_nl_shift_pk = 0
    w_nl_cons_expl = 0.0
    w_nl_shift_expl = 0.0
    nl_cons_comp_cent_sum = 0.0
    nl_shift_comp_cent_sum = 0.0
    nl_cons_comp_contra = 0.0
    nl_shift_comp_contra = 0.0
    cons_comp_mod_sum = 0.0

    pq_cnt = mz_q.shape[0]
    for p in range(pq_cnt):
        mz = float(mz_q[p])
        wq = float(w_q[p])
        if pmz_q > 0.0 and abs(mz - pmz_q) <= 0.5:
            continue

        tol = abs_tol
        ppm_tol = mz * ppm * 1e-6
        if ppm_tol > tol:
            tol = ppm_tol

        ic = _find_nearest_peak(mz_a, mz, tol)
        is_c = ic >= 0
        w_ac = float(w_a[ic]) if is_c else 0.0
        if is_c:
            a_matched[ic] = 1

        is_s = False
        w_as = 0.0
        if is_shifted_analog:
            ish = _find_nearest_peak(mz_a, mz - delta_m, tol)
            if ish >= 0:
                is_s = True
                w_as = float(w_a[ish])
                a_matched[ish] = 1

        is_n = (not is_c) and (not is_s)

        # Neutral-loss delta matching (`NL_Q == NL_A` and `NL_Q - NL_A == +Delta_m`)
        is_nlc = False
        w_anlc = 0.0
        is_nls = False
        w_anls = 0.0
        if has_nl:
            nl_q = pmz_q - mz
            if nl_q > 0.5:
                j_nlc = _find_nearest_peak(nl_a_asc, nl_q, tol)
                if j_nlc >= 0:
                    orig_a = pa_cnt - 1 - j_nlc
                    if pmz_a - float(mz_a[orig_a]) > 0.5:
                        is_nlc = True
                        w_anlc = float(w_a[orig_a])
                if is_shifted_analog:
                    j_nls = _find_nearest_peak(nl_a_asc, nl_q - delta_m, tol)
                    if j_nls >= 0:
                        orig_a = pa_cnt - 1 - j_nls
                        if pmz_a - float(mz_a[orig_a]) > 0.5:
                            is_nls = True
                            w_anls = float(w_a[orig_a])

        pw_c = np.sqrt(wq * w_ac) if is_c else 0.0
        pw_s = np.sqrt(wq * w_as) if is_s else 0.0
        pw_nlc = np.sqrt(wq * w_anlc) if is_nlc else 0.0
        pw_nls = np.sqrt(wq * w_anls) if is_nls else 0.0

        if is_c:
            n_cons_pk += 1
            w_cons_tot += pw_c
        if is_s:
            n_shift_pk += 1
            w_shift_tot += pw_s
        if is_nlc:
            n_nl_cons_pk += 1
        if is_nls:
            n_nl_shift_pk += 1

        # Match peak against candidate C's sorted formula_mass (dh in {-2, -1, 0, +1, +2})
        best_cut = 127
        best_cons_acc = 0.0
        best_comp_acc = 0.0
        best_cons_n = 0
        for dh in range(-2, 3):
            target_neutral = mz - c_mass - float(dh) * H_MASS
            if target_neutral <= 0.0:
                continue
            lo = 0
            hi = u_cnt
            t_lo = target_neutral - tol
            while lo < hi:
                mid = (lo + hi) >> 1
                if formula_mass[mid] < t_lo:
                    lo = mid + 1
                else:
                    hi = mid
            t_hi = target_neutral + tol
            while lo < u_cnt and formula_mass[lo] <= t_hi:
                cnt_u = u_cons_cnt[lo]
                if cnt_u > 0:
                    cu = int(u_min_cut[lo])
                    f_cons = u_cons_sum[lo] / float(cnt_u)
                    f_comp = u_comp_sum[lo] / float(cnt_u)
                    if cu < best_cut:
                        best_cut = cu
                        best_cons_acc = f_cons
                        best_comp_acc = f_comp
                        best_cons_n = 1
                    elif cu == best_cut:
                        best_cons_acc += f_cons
                        best_comp_acc += f_comp
                        best_cons_n += 1
                lo += 1

        if best_cons_n > 0:
            pk_cons = best_cons_acc / float(best_cons_n)
            pk_mod = 1.0 - pk_cons
            d_cons = pk_cons - mu_cons
            d_mod = pk_mod - mu_mod

            pk_comp_cons = best_comp_acc / float(best_cons_n)
            d_comp_cons = pk_comp_cons - mu_cons
            d_comp_mod = -d_comp_cons

            if is_c:
                w_cons_expl += pw_c
                cons_cent_sum += pw_c * d_cons
                cons_raw_sum += pw_c * pk_cons
                if d_mod > 0.0:
                    cons_contra += pw_c * d_mod
                cons_cut_sum += pw_c * float(best_cut)
                cons_comp_mod_sum += pw_c * d_comp_mod
            if is_s:
                w_shift_expl += pw_s
                shift_cent_sum += pw_s * d_mod
                shift_raw_sum += pw_s * pk_mod
                if d_cons > 0.0:
                    shift_contra += pw_s * d_cons
                shift_cut_sum += pw_s * float(best_cut)
            if is_n:
                w_novel_expl += wq
                novel_mod_cent_sum += wq * d_mod
            if is_nlc:
                w_nl_cons_expl += pw_nlc
                nl_cons_comp_cent_sum += pw_nlc * d_comp_cons
                if d_comp_mod > 0.0:
                    nl_cons_comp_contra += pw_nlc * d_comp_mod
            if is_nls:
                w_nl_shift_expl += pw_nls
                nl_shift_comp_cent_sum += pw_nls * d_comp_mod
                if d_comp_cons > 0.0:
                    nl_shift_comp_contra += pw_nls * d_comp_cons

    # Vanished-peak / predicted-but-absent ion contradictions at BOTH mz_A (Delta_m=0) and mz_A + Delta_m
    vanish_w = 0.0
    vanish_strong_w = 0.0
    w_vanish_expl = 0.0
    vanish_cent_contra = 0.0
    vanish_zero_contra_pos = 0.0
    vanish_mod_support = 0.0
    vanish_strong_contra = 0.0
    vanish_shift_expl_w = 0.0
    vanish_shift_contra = 0.0

    for a in range(pa_cnt):
        if a_matched[a] != 0:
            continue
        mza = float(mz_a[a])
        # Skip intact analog precursor ion
        if pmz_a > 0.0 and abs(mza - pmz_a) <= 0.5:
            continue
        wa = float(w_a[a])
        vanish_w += wa
        if wa >= 0.05:
            vanish_strong_w += wa

        # 1. Check at Delta_m = 0 (`mz_A`): does C predict a CONSERVED fragment here?
        tol_a = abs_tol
        ppm_a = mza * ppm * 1e-6
        if ppm_a > tol_a:
            tol_a = ppm_a
        best_cut_a = 127
        best_cons_acc_a = 0.0
        best_cons_n_a = 0
        for dh in range(-2, 3):
            target_neutral = mza - c_mass - float(dh) * H_MASS
            if target_neutral <= 0.0:
                continue
            lo = 0
            hi = u_cnt
            t_lo = target_neutral - tol_a
            while lo < hi:
                mid = (lo + hi) >> 1
                if formula_mass[mid] < t_lo:
                    lo = mid + 1
                else:
                    hi = mid
            t_hi = target_neutral + tol_a
            while lo < u_cnt and formula_mass[lo] <= t_hi:
                cnt_u = u_cons_cnt[lo]
                if cnt_u > 0:
                    cu = int(u_min_cut[lo])
                    f_cons = u_cons_sum[lo] / float(cnt_u)
                    if cu < best_cut_a:
                        best_cut_a = cu
                        best_cons_acc_a = f_cons
                        best_cons_n_a = 1
                    elif cu == best_cut_a:
                        best_cons_acc_a += f_cons
                        best_cons_n_a += 1
                lo += 1
        if best_cons_n_a > 0:
            pk_cons_a = best_cons_acc_a / float(best_cons_n_a)
            d_va = pk_cons_a - mu_cons
            w_vanish_expl += wa
            vanish_cent_contra += wa * d_va
            vanish_strong_contra += (wa * wa) * d_va
            if d_va > 0.0:
                vanish_zero_contra_pos += wa * d_va
            else:
                vanish_mod_support += wa * (-d_va)

        # 2. Check at +Delta_m (`mz_A + Delta_m`): does C predict a shifted fragment with conserved NL?
        if is_shifted_analog:
            mza_sh = mza + delta_m
            if mza_sh > 0.5 and (pmz_q <= 0.0 or abs(mza_sh - pmz_q) > 0.5):
                tol_sh = abs_tol
                ppm_sh = mza_sh * ppm * 1e-6
                if ppm_sh > tol_sh:
                    tol_sh = ppm_sh
                best_cut_sh = 127
                best_comp_acc_sh = 0.0
                best_n_sh = 0
                for dh in range(-2, 3):
                    target_neutral = mza_sh - c_mass - float(dh) * H_MASS
                    if target_neutral <= 0.0:
                        continue
                    lo = 0
                    hi = u_cnt
                    t_lo = target_neutral - tol_sh
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if formula_mass[mid] < t_lo:
                            lo = mid + 1
                        else:
                            hi = mid
                    t_hi = target_neutral + tol_sh
                    while lo < u_cnt and formula_mass[lo] <= t_hi:
                        cnt_u = u_cons_cnt[lo]
                        if cnt_u > 0:
                            cu = int(u_min_cut[lo])
                            f_comp = u_comp_sum[lo] / float(cnt_u)
                            if cu < best_cut_sh:
                                best_cut_sh = cu
                                best_comp_acc_sh = f_comp
                                best_n_sh = 1
                            elif cu == best_cut_sh:
                                best_comp_acc_sh += f_comp
                                best_n_sh += 1
                        lo += 1
                if best_n_sh > 0:
                    pk_comp_sh = best_comp_acc_sh / float(best_n_sh)
                    vanish_shift_expl_w += wa
                    vanish_shift_contra += wa * (pk_comp_sh - mu_cons)

    feat[4] = np.float32(n_cons_pk)
    feat[5] = np.float32(n_shift_pk)
    feat[6] = np.float32(w_cons_tot)
    feat[7] = np.float32(w_shift_tot)
    feat[8] = np.float32(w_cons_expl)
    feat[9] = np.float32(w_shift_expl)
    feat[10] = np.float32(w_novel_expl)
    feat[11] = np.float32(cons_cent_sum / (w_cons_expl + 1e-6))
    feat[12] = np.float32(shift_cent_sum / (w_shift_expl + 1e-6))
    feat[13] = np.float32(cons_cent_sum)
    feat[14] = np.float32(shift_cent_sum)
    feat[15] = np.float32(novel_mod_cent_sum)
    feat[16] = np.float32(cons_raw_sum / (w_cons_expl + 1e-6))
    feat[17] = np.float32(shift_raw_sum / (w_shift_expl + 1e-6))
    feat[18] = np.float32(cons_contra)
    feat[19] = np.float32(shift_contra)
    feat[20] = np.float32(cons_cut_sum / (w_cons_expl + 1e-6))
    feat[21] = np.float32(shift_cut_sum / (w_shift_expl + 1e-6))
    feat[22] = np.float32(vanish_w)
    feat[23] = np.float32(w_vanish_expl)
    feat[24] = np.float32(vanish_cent_contra)
    feat[25] = np.float32(cons_cent_sum + shift_cent_sum + 0.25 * novel_mod_cent_sum - 0.50 * vanish_cent_contra)

    # V2 features (26..43)
    feat[26] = np.float32(n_nl_cons_pk)
    feat[27] = np.float32(n_nl_shift_pk)
    feat[28] = np.float32(w_nl_cons_expl)
    feat[29] = np.float32(w_nl_shift_expl)
    feat[30] = np.float32(nl_cons_comp_cent_sum)
    feat[31] = np.float32(nl_shift_comp_cent_sum)
    feat[32] = np.float32(nl_cons_comp_cent_sum / (w_nl_cons_expl + 1e-6))
    feat[33] = np.float32(nl_shift_comp_cent_sum / (w_nl_shift_expl + 1e-6))
    feat[34] = np.float32(nl_cons_comp_contra)
    feat[35] = np.float32(nl_shift_comp_contra)
    feat[36] = np.float32(vanish_strong_w)
    feat[37] = np.float32(vanish_zero_contra_pos)
    feat[38] = np.float32(vanish_mod_support)
    feat[39] = np.float32(vanish_strong_contra)
    feat[40] = np.float32(vanish_shift_expl_w)
    feat[41] = np.float32(vanish_shift_contra)
    feat[42] = np.float32(cons_comp_mod_sum)
    feat[43] = np.float32(
        cons_cent_sum
        + shift_cent_sum
        + 0.50 * (nl_cons_comp_cent_sum + nl_shift_comp_cent_sum)
        + 0.25 * novel_mod_cent_sum
        + 0.25 * cons_comp_mod_sum
        - 0.50 * vanish_cent_contra
        - 0.25 * vanish_shift_contra
    )
    return feat


@njit(cache=True, nogil=True)
def score_candidate_against_analogs_v2(
    mz_q: np.ndarray,
    w_q: np.ndarray,
    pmz_q: float,
    c_mass: float,
    cand_mass: float,
    hashes_c: np.ndarray,
    cand_frag_lo: np.ndarray,
    cand_frag_hi: np.ndarray,
    cand_frag_cuts: np.ndarray,
    cand_frag_formula: np.ndarray,
    cand_formula_mass: np.ndarray,
    ana_valid: np.ndarray,
    ana_sim: np.ndarray,
    ana_mass: np.ndarray,
    ana_pmz: np.ndarray,
    ana_mz: np.ndarray,
    ana_w: np.ndarray,
    ana_peak_off: np.ndarray,
    ana_hashes: np.ndarray,
    ana_atom_off: np.ndarray,
    mirror_shift: bool = False,
    shuffle_atoms_seed: int = 0,
) -> np.ndarray:
    """Compute `(M, 44)` SpecDelta v2 physics features using precomputed `hashes_c`."""
    m_cnt = ana_valid.shape[0]
    out = np.zeros((m_cnt, N_PAIR_FEATURES_V2), dtype=np.float32)
    n_atoms = hashes_c.shape[0]
    if n_atoms == 0 or mz_q.shape[0] == 0:
        return out
    for m in range(m_cnt):
        if ana_valid[m] == 0:
            continue
        p0 = ana_peak_off[m]
        p1 = ana_peak_off[m + 1]
        a0 = ana_atom_off[m]
        a1 = ana_atom_off[m + 1]
        if p1 <= p0 or a1 <= a0:
            continue
        atom_cons, atom_mod = atom_conservation_scores(hashes_c, ana_hashes[a0:a1])
        if shuffle_atoms_seed != 0 and n_atoms > 1:
            st = np.uint64(shuffle_atoms_seed + m * 1000003 + n_atoms * 97)
            for idx in range(n_atoms - 1, 0, -1):
                st = _splitmix64(st)
                j = int(st % np.uint64(idx + 1))
                tc = atom_cons[idx]
                atom_cons[idx] = atom_cons[j]
                atom_cons[j] = tc
                tm = atom_mod[idx]
                atom_mod[idx] = atom_mod[j]
                atom_mod[j] = tm
        delta_m = cand_mass - float(ana_mass[m])
        if mirror_shift:
            delta_m = -delta_m
        pmz_a = float(ana_pmz[m])
        if pmz_a <= 0.0 and ana_mass[m] > 0.0:
            pmz_a = float(ana_mass[m]) + c_mass
        out[m] = score_candidate_analog_pair_v2(
            mz_q,
            w_q,
            pmz_q,
            c_mass,
            ana_mz[p0:p1],
            ana_w[p0:p1],
            pmz_a,
            delta_m,
            float(ana_sim[m]),
            n_atoms,
            atom_cons,
            atom_mod,
            cand_frag_lo,
            cand_frag_hi,
            cand_frag_cuts,
            cand_frag_formula,
            cand_formula_mass,
        )
    return out


@njit(cache=True, nogil=True)
def prepare_sorted_cand_formulas(
    cand_frag_formula: np.ndarray,
    cand_formula_mass_unsorted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sort `cand_formula_mass_unsorted` once and remap `cand_frag_formula`."""
    u_cnt = cand_formula_mass_unsorted.shape[0]
    if u_cnt == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0
    order = np.argsort(cand_formula_mass_unsorted)
    inv = np.empty(u_cnt, dtype=np.int32)
    f_mass = np.empty(u_cnt, dtype=np.float64)
    for i in range(u_cnt):
        o = int(order[i])
        inv[o] = np.int32(i)
        f_mass[i] = cand_formula_mass_unsorted[o]
    f_cnt = cand_frag_formula.shape[0]
    f_form = np.empty(f_cnt, dtype=np.int32)
    for f in range(f_cnt):
        u = int(cand_frag_formula[f])
        f_form[f] = inv[u] if (0 <= u < u_cnt) else np.int32(-1)
    return f_form, f_mass, float(f_mass[u_cnt - 1])


@torch.no_grad()
def encode_packed_spectra_specembed(
    model: torch.nn.Module,
    scan_lists: list[list[int]],
    spectra: PackedSpectra,
    device: torch.device,
    *,
    batch_size: int = 2048,
    use_fp16: bool = False,
) -> tuple[torch.Tensor, np.ndarray]:
    """Encode query bags directly from `PackedSpectra` using `SpecEmbed-ANN v3`.

    Returns `(z_q_fp16 (Q, D), q_is_neg_only (Q,) bool)`.
    """
    n_q = len(scan_lists)
    d = int(model.cfg.d_model)
    p_max = int(model.cfg.max_peaks)
    if n_q == 0:
        return torch.zeros((0, d), device=device, dtype=torch.float16), np.zeros(0, dtype=np.bool_)

    n_store = len(spectra.precursor_mz)
    q_rows: list[int] = []
    q_bidx: list[int] = []
    q_is_neg_only = np.zeros(n_q, dtype=np.bool_)

    for i, sl in enumerate(scan_lists):
        if not sl:
            continue
        has_pos = False
        has_neg = False
        for r in sl:
            ri = int(r)
            if 0 <= ri < n_store:
                q_rows.append(ri)
                q_bidx.append(i)
                chg = int(spectra.charge[ri])
                if chg > 0:
                    has_pos = True
                elif chg < 0:
                    has_neg = True
        if has_neg and not has_pos:
            q_is_neg_only[i] = True

    if not q_rows:
        return torch.zeros((n_q, d), device=device, dtype=torch.float16), q_is_neg_only

    n_scans = len(q_rows)
    z_scans = torch.empty((n_scans, d), dtype=torch.float32)
    g_scans = torch.empty(n_scans, dtype=torch.float32)
    accepts_ce = bool(getattr(model, "accepts_ce", False))
    amp_dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32

    for start in range(0, n_scans, batch_size):
        end = min(start + batch_size, n_scans)
        sl_rows = q_rows[start:end]
        b = len(sl_rows)
        mz_list: list[np.ndarray] = []
        int_list: list[np.ndarray] = []
        pmz_arr = np.zeros(b, dtype=np.float32)
        neu_arr = np.zeros(b, dtype=np.float32)
        aid_arr = np.zeros(b, dtype=np.int64)
        pol_arr = np.zeros(b, dtype=np.int64)
        chg_arr = np.ones(b, dtype=np.int32)
        ce_arr = np.zeros(b, dtype=np.float32)

        for j, ri in enumerate(sl_rows):
            lo, hi = int(spectra.off[ri]), int(spectra.off[ri + 1])
            mz_list.append(np.asarray(spectra.mz[lo:hi], dtype=np.float64))
            # PackedSpectra.w is already intensity**0.5 normalized; square to approximate relative intensity
            w = np.asarray(spectra.w[lo:hi], dtype=np.float32)
            int_list.append(w * w)
            pmz = float(spectra.precursor_mz[ri])
            if not np.isfinite(pmz) or pmz <= 0.0:
                pmz = 0.0
            chg = int(spectra.charge[ri])
            cm = _effective_carrier_mass(float(spectra.carrier_mass[ri]), chg)
            chg_arr[j] = abs(chg) if chg != 0 else 1
            pol = 1 if chg > 0 else (2 if chg < 0 else 0)
            aid = int(spectra.adduct_id[ri])
            aid_arr[j] = min(max(aid, 0), MAX_ADDUCT_ID)
            pol_arr[j] = pol
            pmz_arr[j] = np.float32(pmz)
            neu_arr[j] = np.float32(max(0.0, pmz - cm) if pmz > 0.0 else 0.0)
            if accepts_ce and hasattr(spectra, "ce"):
                ce_row = spectra.ce[ri]
                if np.ndim(ce_row) > 0:
                    fin = ce_row[np.isfinite(ce_row) & (ce_row > 0)]
                    ce_arr[j] = float(np.mean(fin)) if len(fin) > 0 else 0.0
                elif np.isfinite(ce_row) and ce_row > 0:
                    ce_arr[j] = float(ce_row)

        batch = pack_scans_batch(
            mz_list,
            int_list,
            pmz_arr,
            aid_arr,
            pol_arr,
            neu_arr,
            max_peaks=p_max,
            charge_arr=chg_arr,
        )
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and use_fp16)):
            fwd_args = (
                torch.from_numpy(batch["p_mz"]).to(device, non_blocking=True),
                torch.from_numpy(batch["p_nl"]).to(device, non_blocking=True),
                torch.from_numpy(batch["p_int"]).to(device, non_blocking=True),
                torch.from_numpy(batch["p_mask"]).to(device, non_blocking=True),
                torch.from_numpy(batch["pmz"]).to(device, non_blocking=True),
                torch.from_numpy(batch["neutral_mass"]).to(device, non_blocking=True),
                torch.from_numpy(batch["adduct_id"]).to(device, non_blocking=True),
                torch.from_numpy(batch["polarity_id"]).to(device, non_blocking=True),
            )
            if accepts_ce:
                z_b, g_b = model(*fwd_args, ce=torch.from_numpy(ce_arr).to(device, non_blocking=True))
            else:
                z_b, g_b = model(*fwd_args)
        z_scans[start:end] = torch.nan_to_num(z_b.float(), nan=0.0, posinf=0.0, neginf=0.0).cpu()
        g_scans[start:end] = torch.nan_to_num(g_b.float(), nan=0.0, posinf=0.0, neginf=0.0).cpu()

    z_q = pool_bag_embeddings(
        z_scans.to(device, dtype=torch.float32),
        g_scans.to(device, dtype=torch.float32),
        torch.tensor(q_bidx, device=device, dtype=torch.long),
        n_bags=n_q,
    )
    z_q = torch.nan_to_num(z_q, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float16)
    return z_q, q_is_neg_only


def expected_rr25_canonical(
    df: pl.DataFrame,
    q_col: str,
    t_col: str,
    sc_col: str,
    denom: int,
    *,
    key_col: str = "ik14",
) -> float:
    """Canonical-key expected RR@25 with exact expectation over tied ranks."""
    agg = df.group_by([q_col, key_col]).agg(
        pl.col(sc_col).max().alias("_sc"),
        pl.col(t_col).any().alias("_t"),
    )
    tot_rr = 0.0
    for _, grp in agg.group_by(q_col, maintain_order=False):
        tr = grp["_t"].to_numpy()
        if not tr.any():
            continue
        sc = grp["_sc"].to_numpy().astype(np.float64)
        t_sc = float(sc[tr].max())
        gt = int((sc > t_sc).sum())
        eq = int((sc == t_sc).sum())
        ranks = np.arange(gt + 1, gt + eq + 1, dtype=np.float64)
        tot_rr += float(np.where(ranks <= 25.0, 1.0 / ranks, 0.0).mean())
    return tot_rr / float(max(1, denom))


def build_matched_swapguard_perm(bags_df: pl.DataFrame, *, seed: int = 20261205) -> dict[int, list[int]]:
    """Build a strict closed 1-to-1 acquisition-matched disjoint-scan derangement over bags.

    Uses iterative 0-degree + single-lowest-degree pruning Kuhn matching so valid 2-cycles
    survive and `set(donors[S]) == set(S)` (closed bijection) holds strictly in every stratum:
      - Zero donor reuse (closed 1-to-1 bijection within each acquisition stratum)
      - Zero self-swaps (`donor_bag != target_bag`)
      - Zero cross-stratum swaps (matched by `(pool, adducts)` acquisition stratum when present)
      - Zero shared scan IDs (`set(scans_target).isdisjoint(set(scans_donor))`)
      - Strictly different formula (or `|mass_target - mass_donor| > 1.0` when formula unavailable)
    """
    bids = [int(x) for x in bags_df["bag_id"].to_list()]
    scans = [[int(s) for s in sl] for sl in bags_df["spectra"].to_list()]
    scan_sets = [frozenset(sl) for sl in scans]
    forms = [str(x or "") for x in bags_df["truth_formula"].to_list()] if "truth_formula" in bags_df.columns else [""] * len(bids)
    mass_col = "mass" if "mass" in bags_df.columns else ("precursor_mz" if "precursor_mz" in bags_df.columns else None)
    masses = [float(x) if (x is not None and np.isfinite(x)) else 0.0 for x in bags_df[mass_col].to_list()] if mass_col else [0.0] * len(bids)

    pools = [str(x or "") for x in bags_df["pool"].to_list()] if "pool" in bags_df.columns else [""] * len(bids)
    if "adducts" in bags_df.columns:
        adducts_k = [tuple(sorted(str(a) for a in (x or ()))) for x in bags_df["adducts"].to_list()]
    else:
        adducts_k = [() for _ in bids]

    strata: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    for i in range(len(bids)):
        if not scans[i]:
            continue
        sk = (pools[i], adducts_k[i])
        strata.setdefault(sk, []).append(i)

    def _valid_edge(ia: int, ib: int) -> bool:
        if ia == ib:
            return False
        fa, fb = forms[ia], forms[ib]
        if fa and fb:
            if fa == fb:
                return False
        elif abs(masses[ia] - masses[ib]) <= 1.0:
            return False
        return scan_sets[ia].isdisjoint(scan_sets[ib])

    def _dfs(u: int, visited: set[int], adj_map: dict[int, list[int]], m_right: dict[int, int]) -> bool:
        for v in adj_map[u]:
            if v in visited:
                continue
            visited.add(v)
            if v not in m_right or _dfs(m_right[v], visited, adj_map, m_right):
                m_right[v] = u
                return True
        return False

    rng = np.random.default_rng(seed)
    perm_map: dict[int, list[int]] = {}
    used_donors: set[int] = set()

    for _, idxs in sorted(strata.items(), key=lambda kv: str(kv[0])):
        active = list(idxs)
        rng.shuffle(active)
        while len(active) >= 2:
            # Step A: prune vertices with 0 valid in/out neighbors in `active`
            changed = True
            while changed and len(active) >= 2:
                adj: dict[int, list[int]] = {}
                in_deg: dict[int, int] = {i: 0 for i in active}
                for i in active:
                    nbrs = [j for j in active if _valid_edge(i, j)]
                    rng.shuffle(nbrs)
                    adj[i] = nbrs
                    for j in nbrs:
                        in_deg[j] += 1
                keep = [i for i in active if len(adj[i]) > 0 and in_deg[i] > 0]
                changed = len(keep) < len(active)
                active = keep
            if len(active) < 2:
                break

            match_right: dict[int, int] = {}
            for u in active:
                _dfs(u, set(), adj, match_right)

            left_matched = set(match_right.values())
            right_matched = set(match_right.keys())
            both = left_matched & right_matched
            if len(both) == len(active):
                # Closed bijection achieved: set(donors[S]) == set(S)!
                stratum_targets: set[int] = set()
                stratum_donors: set[int] = set()
                for v, u in match_right.items():
                    assert u != v
                    assert v not in used_donors, "Donor reuse detected in SwapGuard derangement!"
                    assert scan_sets[u].isdisjoint(scan_sets[v]), "Shared scan detected in SwapGuard derangement!"
                    if forms[u] and forms[v]:
                        assert forms[u] != forms[v], "Same-formula swap detected in SwapGuard derangement!"
                    used_donors.add(v)
                    stratum_targets.add(u)
                    stratum_donors.add(v)
                    perm_map[bids[u]] = list(scans[v])
                assert stratum_targets == stratum_donors, "Stratum derangement is not closed!"
                break

            # Drop only ONE unmatched vertex (lowest degree first) so valid 2-/3-cycles survive!
            unmatched = [x for x in active if x not in both]
            unmatched.sort(key=lambda x: len(adj[x]))
            drop_v = unmatched[0]
            active = [x for x in active if x != drop_v]

    return perm_map


def swapguard_metrics(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    col: str,
    id_col: str = "bag_id",
    *,
    n_panel_total: int,
) -> dict:
    """Strict matched-subset fail-closed SwapGuard evaluator.

    Computes `right_mrr` and `perm_mrr` on the EXACT same matched `id_col` subset,
    returns `float('nan')` when comparable sets are empty (never defaults to 0.0), and
    enforces `n_comparable_rho >= max(10, int(0.80 * n_panel_total))` using the REQUIRED
    explicit registered full-panel query count `n_panel_total` (never inferred from scored rows!).
    """
    from scipy.stats import spearmanr

    # Exclude non-primary / truth_masked bags (whose MRR is identically 0.0 and would halve perm_mrr!)
    if "variant" in right_df.columns:
        right_df = right_df.filter(pl.col("variant") == "primary")
    if "variant" in perm_df.columns:
        perm_df = perm_df.filter(pl.col("variant") == "primary")

    panel_total = int(n_panel_total)
    panel_with_truth = int(right_df.group_by(id_col).agg(pl.col("is_true").any().alias("_t"))["_t"].sum())
    matched_ids = right_df.select(id_col).unique().join(perm_df.select(id_col).unique(), on=id_col, how="inner")
    n_matched = int(matched_ids.height)
    if n_matched == 0 or panel_total == 0:
        return {
            "n_panel_total": panel_total,
            "n_total": n_matched,
            "n_with_truth": 0,
            "n_comparable_rho": 0,
            "n_comparable_z": 0,
            "right_mrr": float("nan"),
            "perm_mrr": float("nan"),
            "med_rho": float("nan"),
            "z_perm_true": float("nan"),
            "pass_strict": False,
        }

    r_sub = right_df.join(matched_ids, on=id_col, how="semi")
    p_sub = perm_df.join(matched_ids, on=id_col, how="semi")
    r_mrr = expected_rr25_canonical(r_sub, id_col, "is_true", col, n_matched)
    p_mrr = expected_rr25_canonical(p_sub, id_col, "is_true", col, n_matched)
    # Exact mathematical expected RR@25 under uniform random ranking on the exact same matched primary bags
    rand_mrr = expected_rr25_canonical(
        p_sub.with_columns(pl.lit(0.0).alias("_rand_const")), id_col, "is_true", "_rand_const", n_matched
    )

    j = r_sub.select(id_col, "ik14", "is_true", r=pl.col(col)).join(
        p_sub.select(id_col, "ik14", p=pl.col(col)), on=[id_col, "ik14"], how="inner"
    )
    rhos: list[float] = []
    z_trues: list[float] = []
    n_with_truth = 0
    for _, grp in j.group_by(id_col, maintain_order=False):
        rv = grp["r"].to_numpy()
        pv = grp["p"].to_numpy()
        if len(rv) >= 3 and np.std(rv) > 1e-8 and np.std(pv) > 1e-8:
            rho = float(spearmanr(rv, pv).statistic)
            if np.isfinite(rho):
                rhos.append(rho)
        tr = grp["is_true"].to_numpy()
        if tr.any():
            n_with_truth += 1
            if np.std(pv) > 1e-8:
                z = float((pv[tr].max() - pv.mean()) / pv.std())
                if np.isfinite(z):
                    z_trues.append(z)

    med_rho = float(np.median(rhos)) if rhos else float("nan")
    z_perm_true = float(np.mean(z_trues)) if z_trues else float("nan")
    min_comp_rho = max(10, int(0.80 * panel_total))
    min_comp_z = max(10, int(0.80 * panel_with_truth))
    perm_excess = p_mrr - rand_mrr
    passed = (
        np.isfinite(p_mrr)
        and np.isfinite(rand_mrr)
        and np.isfinite(med_rho)
        and np.isfinite(z_perm_true)
        and len(rhos) >= min_comp_rho
        and len(z_trues) >= min_comp_z
        and perm_excess <= 0.015
        and med_rho <= 0.100
        and z_perm_true <= 0.020
    )
    return {
        "n_panel_total": panel_total,
        "n_total": n_matched,
        "n_with_truth": n_with_truth,
        "n_comparable_rho": len(rhos),
        "n_comparable_z": len(z_trues),
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "rand_mrr": round(rand_mrr, 5),
        "perm_excess_over_rand": round(perm_excess, 5),
        "med_rho": round(med_rho, 5) if np.isfinite(med_rho) else float("nan"),
        "z_perm_true": round(z_perm_true, 5) if np.isfinite(z_perm_true) else float("nan"),
        "pass_strict": bool(passed),
    }


def issuer_swapguard_metrics(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    col: str,
    id_col: str = "qid",
    *,
    n_panel_total: int,
    expected_perm_keys: pl.DataFrame | None = None,
) -> dict:
    """Strict SwapGuard evaluator for the published permuted-formula Issuer `sg_perm` slate.

    Requires exact 100% finite `(id_col, ik14)` coverage against `expected_perm_keys`
    when provided (failing closed `pass_strict=False` if even 1 row is missing or non-finite),
    and gates on `perm_mrr - rand_mrr <= 0.015`, `med_rho <= 0.100`, `z_perm_true <= 0.020`,
    `n_comparable_rho >= 80% * n_panel_total`, and `n_comparable_z >= 80% * n_with_truth_in_perm`.
    """
    from scipy.stats import spearmanr

    panel_total = int(n_panel_total)
    p_fin = perm_df.filter(pl.col(col).is_finite())
    all_finite = p_fin.height == perm_df.height
    scored_key_set = {(int(q), str(ik)) for q, ik in p_fin.select(id_col, "ik14").unique().iter_rows()}
    if expected_perm_keys is not None:
        exp_key_set = {(int(q), str(ik)) for q, ik in expected_perm_keys.select(id_col, "ik14").unique().iter_rows()}
        roster_complete = all_finite and (scored_key_set == exp_key_set)
    else:
        exp_key_set = scored_key_set
        roster_complete = all_finite
    r_agg = right_df.group_by([id_col, "ik14"]).agg(
        pl.col(col).max().alias("r"),
        pl.col("is_true").any().alias("r_true"),
    )
    p_agg = p_fin.group_by([id_col, "ik14"]).agg(
        pl.col(col).max().alias("p"),
        pl.col("is_true").any().alias("is_true"),
    )
    matched_ids = r_agg.select(id_col).unique().join(p_agg.select(id_col).unique(), on=id_col, how="inner")
    n_matched = int(matched_ids.height)
    if n_matched == 0 or panel_total == 0:
        return {
            "n_panel_total": panel_total,
            "n_total": n_matched,
            "n_with_truth_in_perm": 0,
            "n_comparable_rho": 0,
            "n_comparable_z": 0,
            "right_mrr": float("nan"),
            "perm_mrr": float("nan"),
            "med_rho": float("nan"),
            "z_perm_true": float("nan"),
            "pass_strict": False,
        }

    r_sub = r_agg.join(matched_ids, on=id_col, how="semi")
    p_sub = p_agg.join(matched_ids, on=id_col, how="semi")
    r_mrr = expected_rr25_canonical(r_sub.rename({"r": col, "r_true": "is_true"}), id_col, "is_true", col, n_matched)
    p_mrr = expected_rr25_canonical(p_sub.rename({"p": col}), id_col, "is_true", col, n_matched)
    # Exact mathematical expected RR@25 under uniform random ranking on the published Issuer sg_perm slate
    rand_mrr = expected_rr25_canonical(
        p_sub.with_columns(pl.lit(0.0).alias("_rand_const")), id_col, "is_true", "_rand_const", n_matched
    )

    # Common-candidate Spearman rho between right and perm
    j = r_sub.select(id_col, "ik14", "r").join(p_sub.select(id_col, "ik14", "p"), on=[id_col, "ik14"], how="inner")
    rhos: list[float] = []
    for _, grp in j.group_by(id_col, maintain_order=False):
        rv = grp["r"].to_numpy()
        pv = grp["p"].to_numpy()
        if len(rv) >= 3 and np.std(rv) > 1e-8 and np.std(pv) > 1e-8:
            rho = float(spearmanr(rv, pv).statistic)
            if np.isfinite(rho):
                rhos.append(rho)

    # z_perm_true strictly over perm queries where truth is present in the permuted-formula slate
    z_trues: list[float] = []
    n_with_truth_in_perm = 0
    for _, grp in p_sub.group_by(id_col, maintain_order=False):
        tr = grp["is_true"].to_numpy()
        if not tr.any():
            continue
        n_with_truth_in_perm += 1
        pv = grp["p"].to_numpy()
        if len(pv) >= 2 and np.std(pv) > 1e-8:
            z = float((pv[tr].max() - pv.mean()) / pv.std())
            if np.isfinite(z):
                z_trues.append(z)

    med_rho = float(np.median(rhos)) if rhos else float("nan")
    z_perm_true = float(np.mean(z_trues)) if z_trues else float("nan")
    min_comp_rho = max(10, int(0.80 * panel_total))
    min_comp_z = max(10, int(0.80 * n_with_truth_in_perm))
    perm_excess = p_mrr - rand_mrr
    passed = (
        roster_complete
        and np.isfinite(p_mrr)
        and np.isfinite(rand_mrr)
        and np.isfinite(med_rho)
        and np.isfinite(z_perm_true)
        and len(rhos) >= min_comp_rho
        and len(z_trues) >= min_comp_z
        and perm_excess <= 0.015
        and med_rho <= 0.100
        and z_perm_true <= 0.020
    )
    return {
        "n_panel_total": panel_total,
        "n_total": n_matched,
        "n_expected_perm_keys": len(exp_key_set),
        "n_scored_finite_perm_keys": len(scored_key_set),
        "roster_complete": bool(roster_complete),
        "n_with_truth_in_perm": n_with_truth_in_perm,
        "n_comparable_rho": len(rhos),
        "n_comparable_z": len(z_trues),
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "rand_mrr": round(rand_mrr, 5),
        "perm_excess_over_rand": round(perm_excess, 5),
        "med_rho": round(med_rho, 5) if np.isfinite(med_rho) else float("nan"),
        "z_perm_true": round(z_perm_true, 5) if np.isfinite(z_perm_true) else float("nan"),
        "pass_strict": bool(passed),
    }


def promote_verified_artifacts(
    cand_ckpt_path: Path,
    out_dir: Path,
    export_tables: dict[str, pl.DataFrame],
    export_cols: list[str],
    report: dict,
    *,
    write_parquet_fn=None,
    replace_fn=None,
) -> Path:
    """Write all verified artifacts (`best.pt`, `eval_report.json`, and `export/*.parquet`) into ONE
    immutable versioned generation dir `out_dir/generations/gen_<ts_ns>/` on the same filesystem,
    then publish by flipping ONE atomic symlink `out_dir/current -> generations/gen_<ts_ns>`.

    On any error prior to the atomic symlink flip, cleans up the incomplete generation dir and
    leaves any previous `out_dir/current` generation completely untouched.
    """
    import os
    import shutil
    import time

    do_replace = replace_fn if replace_fn is not None else os.replace
    gen_name = f"gen_{time.time_ns()}_{os.getpid()}"
    gen_dir = out_dir / "generations" / gen_name
    gen_export = gen_dir / "export"
    gen_export.mkdir(parents=True, exist_ok=True)
    tmp_link = out_dir / f".current.tmp.{os.getpid()}"
    current_link = out_dir / "current"
    rel_target = Path("generations") / gen_name

    try:
        for name, df_in in export_tables.items():
            # Guard against leaking `truth_masked` / non-primary bag variants into qid-grouped exports!
            if "variant" in df_in.columns:
                df_in = df_in.filter(pl.col("variant") == "primary")
            out_df = df_in.group_by(["qid", "ik14"]).agg([pl.col(c).max().alias(c) for c in export_cols])
            dst = gen_export / name
            if write_parquet_fn is not None:
                write_parquet_fn(out_df, dst)
            else:
                out_df.write_parquet(dst)

        shutil.copy2(cand_ckpt_path, gen_dir / "best.pt")
        gen_report = dict(report)
        gen_report["generation"] = gen_name
        gen_report["generation_dir"] = str(gen_dir.resolve())
        gen_report["ckpt"] = str((gen_dir / "best.pt").resolve())
        gen_report["export_dir"] = str(gen_export.resolve())
        (gen_dir / "eval_report.json").write_text(json.dumps(gen_report, indent=2) + "\n")

        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(rel_target, tmp_link)
        # Single atomic POSIX symlink flip!
        do_replace(tmp_link, current_link)
        return gen_dir
    except Exception:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink(missing_ok=True)
        shutil.rmtree(gen_dir, ignore_errors=True)
        raise
