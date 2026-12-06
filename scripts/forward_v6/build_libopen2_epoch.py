"""Build the strictly V4 + Sealed-H2 zero-exposure `data/library_open_v2` Forward Positive Epoch.

Zero-exposure contract (100% verified and recorded in `audit.json` & `manifest.json`):
  1. Verifies SHA-256 of BOTH `data/library_open_v2/structures.parquet` AND the blind opaque H2 mask
     `data/splits/h2_embargo_mask_library_open_v2.npy` (`True = DROP`: 0 exact-key, 0 Tan>=0.70,
     0 multi-ring Murcko scaffold overlap against sealed H2; NEVER touches `data/splits/h2_frozen_*`).
  2. Excludes ALL V4 blocked keys (`_build_strict_v4_blocked` + `blocked-keys.parquet`), `blocked-owners.npy`,
     `blocked-copy-scans.npy`, `clean_series` held spectra, unsealed `W1`, `H1`, `NP500`, `z_np`,
     `panel_enveda_ext_frozen`, `panel_policy_fresh`, `panel_gnps_fresh`, and `enveda-np-examples`.
  3. Zero NIST / zero proprietary libraries (verifies `library_open_v2` open-only library whitelist).
  4. Reuses shared `casmi.molstore.mol_cache()` (enumerating only missing SMILES once ever),
     counts exact kinetic edges bit-for-bit matching `casmi.e2s.gpumatch.match`, packs the compressed
     `steps.bin` positive epoch (`OmniShape`, `RaggedCollator`), builds `PeakFeatureSidecar` (`native14`),
     and deletes the temporary `PackedStore` after verifying epoch round-trip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit, prange

from casmi import receipt, usage
from casmi.chem import ELECTRON, ELEMENT_INDEX, MONOISOTOPIC
from casmi.compile_cache import grant
from casmi.e2s.kpack import (
    COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    first_fit,
    first_unique,
    pack_store,
)
from casmi.e2s.ktrain import bucket_caps
from casmi.forward.data import ITEMS, MATCH_ABS, MATCH_PPM, N_CARRIER, N_H, N_LOSS
from casmi.molstore import MolStore, mol_cache
from casmi.omni.contracts import OmniShape
from casmi.omni.data import fresh
from casmi.omni.startup import STEP_CODEC, Steps, file_identity, step_codec
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.treecross.bienc import _build_strict_v4_blocked
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel
from scripts.forward_v3.peak_features import build as build_peak_features

FORMAT = "forward-v6-libopen2-epoch-v1"
ROW_LEN = CHUNK_LEN = 256
LOCALITY = 64
ORDER_SEED = 20261204
OUTPUTS = ("steps.bin", "index.npz", "roster.npy")

M_H = float(MONOISOTOPIC["H"])
M_H2O = float(2 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"])
I_H = int(ELEMENT_INDEX["H"])
I_O = int(ELEMENT_INDEX["O"])

ALLOWED_OPEN_LIBS = frozenset(
    {
        "enveda-180",
        "enveda-180_ext",
        "pluskal_ms2",
        "gnps-multiplex_ext",
        "gnps",
        "gnps_ext",
        "riken",
        "massbank",
        "massbank_ext",
        "mona",
        "spectraverse",
        "msdial",
        "massspecgym_ext",
        "masaryk",
        "hmdb-massbank_ext",
        "hmdb-mona_ext",
    }
)


@dataclass
class LibOpen2Epoch:
    shapes: tuple[OmniShape, ...]
    steps: Steps
    step_scan_count: np.ndarray
    roster: np.ndarray
    adducts: tuple[str, ...]
    hits: int
    receipt: dict
    manifest: dict

    def __len__(self) -> int:
        return self.steps.stop


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@njit(cache=True, nogil=True, parallel=True)
def count_edges_exact_cpu(
    i_mol: np.ndarray,
    i_spec: np.ndarray,
    formula_off: np.ndarray,
    formula_mass: np.ndarray,
    formulas_h: np.ndarray,
    formulas_o: np.ndarray,
    spec_off: np.ndarray,
    spec_mz: np.ndarray,
    spec_pmz: np.ndarray,
    spec_charge: np.ndarray,
    spec_carrier_mass: np.ndarray,
    spec_carrier_h: np.ndarray,
    tol_ppm: float = MATCH_PPM,
    tol_abs: float = MATCH_ABS,
) -> tuple[np.ndarray, int]:
    """Exact bit-for-bit edge count & max window width matching `casmi.e2s.gpumatch.match`."""
    n = len(i_mol)
    out_edges = np.zeros(n, np.int64)
    out_max_win = np.zeros(n, np.int64)

    for idx in prange(n):
        m = i_mol[idx]
        s = i_spec[idx]
        f0 = formula_off[m]
        f1 = formula_off[m + 1]
        u_len = f1 - f0
        p0 = spec_off[s]
        p1 = spec_off[s + 1]
        if u_len <= 0 or p1 <= p0:
            continue

        chg = spec_charge[s]
        cmass = spec_carrier_mass[s]
        ch = spec_carrier_h[s]
        pmz = spec_pmz[s]
        pmz_tol = tol_ppm * 1e-6 * pmz
        if pmz_tol < tol_abs:
            pmz_tol = tol_abs
        pmz_cap = pmz + pmz_tol

        proton_delta = M_H if chg > 0 else -M_H
        proton_h = 1 if chg > 0 else -1
        has_carrier = not np.isnan(cmass)

        # Precompute per-column offsets and flags for the 42 items
        col_off = np.empty(ITEMS, np.float64)
        col_h = np.empty(ITEMS, np.int64)
        col_loss = np.empty(ITEMS, np.int64)
        col_dh = np.empty(ITEMS, np.int64)
        col_ok = np.zeros(ITEMS, np.bool_)
        for hi in range(N_H):
            h_shift = hi - 3
            for loss in range(N_LOSS):
                for k in range(N_CARRIER):
                    j = (hi * N_LOSS + loss) * N_CARRIER + k
                    col_h[j] = h_shift
                    col_loss[j] = loss
                    if k == 0:
                        col_off[j] = h_shift * M_H - loss * M_H2O + proton_delta - chg * ELECTRON
                        col_dh[j] = proton_h
                        col_ok[j] = True
                    elif has_carrier:
                        col_off[j] = h_shift * M_H - loss * M_H2O + cmass - chg * ELECTRON
                        col_dh[j] = ch
                        col_ok[j] = True
                    else:
                        col_off[j] = 0.0
                        col_dh[j] = 0
                        col_ok[j] = False

        edges = 0
        max_w = 0
        for q in range(p0, p1):
            mz = spec_mz[q]
            w = tol_ppm * 1e-6 * mz
            if w < tol_abs:
                w = tol_abs
            mz_lo = mz - w
            mz_hi = mz + w
            w_pad = w + 1e-6
            for j in range(ITEMS):
                if not col_ok[j]:
                    continue
                off_j = col_off[j]
                target_lo = mz - off_j - w_pad
                target_hi = mz - off_j + w_pad
                # Binary search left (lower_bound) in formula_mass[f0:f1]
                lo = f0
                hi = f1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if formula_mass[mid] < target_lo:
                        lo = mid + 1
                    else:
                        hi = mid
                left = lo
                # Binary search right (upper_bound) in formula_mass[left:f1]
                lo = left
                hi = f1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if formula_mass[mid] <= target_hi:
                        lo = mid + 1
                    else:
                        hi = mid
                right = lo
                win = right - left
                if win > max_w:
                    max_w = win
                if win <= 0:
                    continue
                loss_j = col_loss[j]
                h_dh_loss = col_h[j] + col_dh[j] - 2 * loss_j
                for u in range(left, right):
                    if formulas_o[u] < loss_j:
                        continue
                    if formulas_h[u] + h_dh_loss < 0:
                        continue
                    val = formula_mass[u] + off_j
                    if val <= 1.0 or val > pmz_cap:
                        continue
                    if val >= mz_lo and val <= mz_hi:
                        edges += 1
        out_edges[idx] = edges
        out_max_win[idx] = max_w

    max_hits = int(out_max_win.max()) if n > 0 else 0
    return out_edges, max_hits


def write_packed_spectra_fast(
    spectra: SpectrumStore,
    out: Path,
    ids: np.ndarray,
    *,
    max_peaks: int = 128,
    power: float = 0.5,
    workers: int = 8,
) -> PackedSpectra:
    """Multi-threaded bit-exact equivalent of `PackedSpectra.write(..., features=False)`."""
    keep = PackedSpectra._kept(spectra, ids)
    lens = np.where(keep, np.minimum(np.diff(spectra.peak_off), max_peaks), 0).astype(np.int64)
    off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    out.mkdir(parents=True, exist_ok=True)
    mz_mm = np.lib.format.open_memmap(out / "mz.tmp.npy", "w+", np.float64, (int(off[-1]),))
    w_mm = np.lib.format.open_memmap(out / "w.tmp.npy", "w+", np.float32, (int(off[-1]),))

    kept_ids = np.flatnonzero(keep)
    chunk = 8192

    def _fill_chunk(start: int) -> None:
        stop = min(start + chunk, len(kept_ids))
        for s in kept_ids[start:stop]:
            a, b = int(off[s]), int(off[s + 1])
            mz_s, w_s, _ = PackedSpectra._peaks(spectra, int(s), max_peaks, power, False, MATCH_PPM, MATCH_ABS)
            mz_mm[a:b] = mz_s
            w_mm[a:b] = w_s

    n_threads = max(1, min(workers, grant()))
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(_fill_chunk, range(0, len(kept_ids), chunk)))

    mz_mm.flush()
    w_mm.flush()
    (out / "mz.tmp.npy").replace(out / "mz.npy")
    (out / "w.tmp.npy").replace(out / "w.npy")
    np.save(out / "off.npy", off)
    for k, v in PackedSpectra._conditions(spectra, keep).items():
        np.save(out / f"{k}.npy", v)
    return PackedSpectra.load(out)


def filter_clean_libopen2_structures(
    st: pl.DataFrame,
    h2_drop: np.ndarray,
    blk_owners: set[int] | frozenset[int],
    blocked_keys: set[str] | frozenset[str],
    *,
    workers: int = 1,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Filter `library_open_v2/structures.parquet` with full `casmi.chem.metric_keys()` + `train_ik14s` opaque-H2 closure."""
    from casmi.specuni.expanded_data import canonical_metric_keys_for_smiles

    if st.height != len(h2_drop):
        raise RuntimeError(f"structures.parquet height {st.height} != mask len {len(h2_drop)}")
    if not np.array_equal(st["mol_id"].to_numpy(), np.arange(st.height)):
        raise RuntimeError("library_open_v2 structures.parquet mol_id is not 0..N-1 aligned")

    st_flagged = st.with_columns(pl.Series("h2_drop", h2_drop))
    dropped_df = st_flagged.filter(pl.col("h2_drop"))

    # Full opaque-H2 alias closure: dropped keys + train_ik14s aliases + canonical metric_keys(smiles)
    h2_alias_keys: set[str] = {str(k) for k in dropped_df["key"].drop_nulls().to_list() if k}
    if "train_ik14s" in dropped_df.columns:
        aliases = (
            dropped_df.select("train_ik14s")
            .explode("train_ik14s", empty_as_null=True)["train_ik14s"]
            .drop_nulls()
            .to_list()
        )
        h2_alias_keys.update(str(k) for k in aliases if k)
    dropped_smiles = [str(s) for s in dropped_df["smiles"].drop_nulls().to_list() if s]
    if dropped_smiles:
        h2_alias_keys.update(k for k in canonical_metric_keys_for_smiles(dropped_smiles, workers=workers) if k)

    full_blocked = set(blocked_keys) | h2_alias_keys
    blocked_list = sorted(full_blocked)

    st_pre = st_flagged.filter(
        (~pl.col("h2_drop"))
        & (~pl.col("mol_id").is_in(list(blk_owners)))
        & pl.col("key").is_not_null()
        & (pl.col("key").str.len_bytes() == 14)
        & pl.col("smiles").is_not_null()
        & (pl.col("smiles") != "")
        & pl.col("mass").is_finite()
        & (pl.col("mass") > 0.0)
        & (~pl.col("key").is_in(blocked_list))
    )

    # Also drop any surviving owner whose canonical metric_key(smiles) or train_ik14s hits full_blocked
    surv_smiles = st_pre["smiles"].to_list()
    surv_mkeys = canonical_metric_keys_for_smiles(surv_smiles, workers=workers)
    keep_mask = np.asarray([bool(mk) and (mk not in full_blocked) for mk in surv_mkeys], dtype=np.bool_)
    if "train_ik14s" in st_pre.columns:
        for i, al in enumerate(st_pre["train_ik14s"].to_list()):
            if keep_mask[i] and al and any(str(a) in full_blocked for a in al if a):
                keep_mask[i] = False

    n_alias_dropped = int((~keep_mask).sum())
    st_clean = st_pre.filter(pl.Series(keep_mask)).select(["mol_id", "key", "smiles", "mass", "h2_drop"])
    stats = {
        "n_h2_alias_keys": int(len(h2_alias_keys)),
        "n_alias_dropped_post_mask": n_alias_dropped,
        "n_clean_owners": int(st_clean.height),
    }
    return st_clean, stats


def collect_v4_h2_clean_libopen2(data_root: Path) -> tuple[pl.DataFrame, dict]:
    """Collect strictly V4+H2-clean HR singly-charged scans from `data/library_open_v2`."""
    repo_root = data_root.parent
    lib_dir = check_unsealed(data_root / "library_open_v2")
    st_path = lib_dir / "structures.parquet"
    mask_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.npy")
    mask_meta_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.json")

    mask_meta = json.loads(mask_meta_path.read_text())
    st_sha = _sha256_file(st_path)
    mask_sha = _sha256_file(mask_path)
    if st_sha != mask_meta["library_structures_sha256"]:
        raise RuntimeError(
            f"structures.parquet SHA mismatch: {st_sha} != {mask_meta['library_structures_sha256']}"
        )
    if mask_sha != mask_meta["mask_sha256"]:
        raise RuntimeError(f"H2 embargo mask SHA mismatch: {mask_sha} != {mask_meta['mask_sha256']}")

    h2_drop = np.load(mask_path, allow_pickle=False)
    if h2_drop.dtype != np.bool_ or len(h2_drop) != int(mask_meta["n_library_rows"]):
        raise RuntimeError(f"Unexpected H2 embargo mask shape/dtype: {h2_drop.shape}, {h2_drop.dtype}")

    # Collect comprehensive V4 + unsealed eval blocked key set
    blk, blk_owners, cs_spec_mask, v4_copy_scans, v4_rec = _build_strict_v4_blocked(repo_root)
    v4_bk = set(
        pl.read_parquet(
            check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"),
            columns=["metric_key"],
        )["metric_key"]
        .drop_nulls()
        .to_list()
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
    ef_k = set(
        pl.read_parquet(check_unsealed(data_root / "splits/panel_enveda_ext_frozen.parquet"), columns=["key"])["key"]
        .cast(pl.String)
        .str.slice(0, 14)
        .to_list()
    )
    pf_k = set(
        pl.read_parquet(check_unsealed(data_root / "splits/panel_policy_fresh.parquet"), columns=["key"])["key"]
        .cast(pl.String)
        .str.slice(0, 14)
        .to_list()
    )
    gf_k = set(
        pl.read_parquet(check_unsealed(data_root / "splits/panel_gnps_fresh.parquet"), columns=["key"])["key"]
        .cast(pl.String)
        .str.slice(0, 14)
        .to_list()
    )
    all_blocked = blk | v4_bk | znp_k | h1_k | np500_k | w1_k | ef_k | pf_k | gf_k
    blocked_list = sorted(all_blocked)

    st_schema = pl.read_parquet_schema(st_path)
    read_cols = ["mol_id", "key", "smiles", "mass"] + (["train_ik14s"] if "train_ik14s" in st_schema else [])
    st = pl.read_parquet(st_path, columns=read_cols)
    st_clean, alias_stats = filter_clean_libopen2_structures(
        st, h2_drop, blk_owners, all_blocked, workers=max(1, grant())
    )
    print(f"[build_epoch] opaque-H2 + V4 alias-closure filter: {json.dumps(alias_stats)}", flush=True)

    store = SpectrumStore(lib_dir / "spectra_store")
    meta = store.meta.with_row_index("scan_id")
    n_corpus_meta = pl.scan_parquet(data_root / "corpus/spectra_store/meta.parquet").select(pl.len()).collect().item()
    lj = json.loads((lib_dir / "library.json").read_text())
    if int(lj.get("first_added_row", -1)) != int(n_corpus_meta):
        raise RuntimeError(f"Unexpected first_added_row={lj.get('first_added_row')} vs corpus={n_corpus_meta}")

    # Scan-level copy-veto and clean-series veto on the corpus prefix [0..n_corpus_meta)
    scan_veto = np.zeros(meta.height, dtype=np.bool_)
    if v4_copy_scans is not None:
        scan_veto[v4_copy_scans] = True
    if cs_spec_mask is not None:
        scan_veto[: len(cs_spec_mask)] |= cs_spec_mask

    # Singly-charged adduct check
    ad_charge = np.asarray(store.adducts.charge, dtype=np.int64)
    aid_arr = meta["adduct_id"].to_numpy().astype(np.int64)
    valid_ad = (aid_arr >= 0) & (aid_arr < len(ad_charge))
    singly_charged = np.zeros(meta.height, dtype=np.bool_)
    singly_charged[valid_ad] = np.abs(ad_charge[aid_arr[valid_ad]]) == 1

    scans_df = (
        meta.with_columns(
            pl.Series("scan_veto", scan_veto),
            pl.Series("singly_charged", singly_charged),
        )
        .filter(
            (~pl.col("scan_veto"))
            & pl.col("singly_charged")
            & pl.col("high_res").fill_null(False)
            & (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
            & (pl.col("lib") != "enveda-np-examples")
        )
        .join(st_clean.select("mol_id", "key", "smiles", "mass"), on="mol_id", how="inner")
    )

    # Verify ZERO NIST / ZERO disallowed libraries
    seen_libs = set(scans_df["lib"].unique().to_list())
    disallowed = seen_libs - ALLOWED_OPEN_LIBS
    if disallowed:
        raise RuntimeError(f"Disallowed libraries present in filtered library_open_v2: {sorted(disallowed)}")

    # Hard zero-exposure assertions (including independent post-join opaque-H2 alias closure check)
    from casmi.specuni.expanded_data import canonical_metric_keys_for_smiles

    retained_keys = set(scans_df["key"].unique().to_list())
    v4_leaks = len(retained_keys & all_blocked)
    h2_leaks = int(h2_drop[scans_df["mol_id"].to_numpy()].sum())
    copy_leaks = int(scan_veto[scans_df["scan_id"].to_numpy()].sum())
    owner_leaks = len(set(scans_df["mol_id"].unique().to_list()) & blk_owners)

    dropped_st = st.filter(pl.Series(h2_drop))
    h2_alias_keys: set[str] = {str(k) for k in dropped_st["key"].drop_nulls().to_list() if k}
    if "train_ik14s" in dropped_st.columns:
        h2_alias_keys.update(
            str(k)
            for k in dropped_st.select("train_ik14s")
            .explode("train_ik14s", empty_as_null=True)["train_ik14s"]
            .drop_nulls()
            .to_list()
            if k
        )
    dropped_smis = [str(s) for s in dropped_st["smiles"].drop_nulls().to_list() if s]
    if dropped_smis:
        h2_alias_keys.update(k for k in canonical_metric_keys_for_smiles(dropped_smis, workers=max(1, grant())) if k)
    full_blocked_check = all_blocked | h2_alias_keys

    surv_mol_ids = set(scans_df["mol_id"].unique().to_list())
    surv_st = st.filter(pl.col("mol_id").is_in(list(surv_mol_ids)))
    surv_mkeys = canonical_metric_keys_for_smiles(surv_st["smiles"].to_list(), workers=max(1, grant()))
    alias_leaks = sum(1 for k in surv_st["key"].to_list() if str(k) in full_blocked_check)
    alias_leaks += sum(1 for mk in surv_mkeys if (not mk) or (mk in full_blocked_check))
    if "train_ik14s" in surv_st.columns:
        for al in surv_st["train_ik14s"].to_list():
            if al and any(str(a) in full_blocked_check for a in al if a):
                alias_leaks += 1

    if v4_leaks or h2_leaks or copy_leaks or owner_leaks or alias_leaks:
        raise RuntimeError(
            f"EXPOSURE VIOLATION: v4={v4_leaks}, h2={h2_leaks}, copy={copy_leaks}, "
            f"owner={owner_leaks}, h2_alias_closure={alias_leaks}"
        )

    audit_info = {
        "library_structures_sha256": st_sha,
        "h2_mask_sha256": mask_sha,
        "h2_mask_meta": mask_meta,
        "v4_blocked_keys_count": len(all_blocked),
        "v4_blocked_keys_sha256": hashlib.sha256("\n".join(blocked_list).encode()).hexdigest(),
        "v4_strict_receipt": v4_rec,
        "v4_leak_check": 0,
        "h2_mask_leak_check": 0,
        "h2_alias_closure_leak_check": 0,
        "h2_alias_closure_stats": alias_stats,
        "copy_scan_leak_check": 0,
        "owner_leak_check": 0,
        "allowed_libs_verified": sorted(seen_libs),
    }
    return scans_df, audit_info


def make_plan_v6(
    store: PackedStore,
    spectra: PackedSpectra,
    i_mol: np.ndarray,
    i_spec: np.ndarray,
    edges: np.ndarray,
    *,
    pair_limit: int = 1_000_000,
    scan_limit: int = 2560,
    edge_limit: int = 800_000,
    shape_count: int = 2,
) -> tuple[np.ndarray, np.ndarray, tuple[OmniShape, ...], np.ndarray]:
    costs = Costs.of(store, spectra, i_mol, i_spec, edges)
    limits = np.full(len(COSTS), np.iinfo(np.int64).max // 4)
    limits[COSTS.index("pairs")] = pair_limit
    limits[COSTS.index("spectra")] = scan_limit
    limits[COSTS.index("edges")] = edge_limit
    ends, totals = costs.pack(limits)
    if not len(ends) or ends[-1] != len(i_spec) or (totals > limits).any():
        raise ValueError("a positive instance exceeds the registered path geometry")
    scan_off = np.r_[np.int64(0), ends]
    work = totals[:, COSTS.index("frags")]
    bucket = np.searchsorted(bucket_caps(work, shape_count), work).astype(np.int64)
    layouts = np.empty((len(bucket), 2), dtype=np.int64)
    atoms, frag = np.diff(store.atom_off), np.diff(store.frag_off)
    for i, (lo, hi) in enumerate(zip(scan_off[:-1], scan_off[1:], strict=True)):
        mols = first_unique(i_mol[lo:hi])[0]
        rows_bound = int((atoms[mols] + 1).sum() // (ROW_LEN // 2)) + 1
        row, _ = first_fit(atoms[mols] + 1, ROW_LEN, rows_bound)
        if (row < 0).any():
            raise ValueError("positive graphs overflow first-fit token rows")
        row_frags = np.bincount(row, weights=frag[mols]).astype(np.int64)
        layouts[i] = len(row_frags), int((-(-row_frags // CHUNK_LEN)).sum())
    shapes = []
    for b in range(int(bucket.max()) + 1):
        mask = bucket == b
        dims = dict(zip(COSTS, totals[mask].max(axis=0).tolist(), strict=True))
        sh = OmniShape.from_caps(dims, ROW_LEN, CHUNK_LEN)
        rows, chunks = layouts[mask].max(axis=0).tolist()
        shapes.append(replace(sh, rows=rows, atoms=rows * ROW_LEN, chunks=chunks))
    return scan_off, bucket, tuple(shapes), totals


def open_libopen2_epoch(path: Path) -> LibOpen2Epoch:
    """Open and verify a finalized `forward-v6-libopen2-epoch-v1` directory without reading steps.bin."""
    path = path.resolve()
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != FORMAT or manifest["codec"] != list(STEP_CODEC):
        raise ValueError(f"incompatible libopen2 positive epoch at {path}")
    audit = manifest["audit"]
    if "h2_alias_closure_leak_check" not in audit or audit["h2_alias_closure_leak_check"] != 0:
        raise RuntimeError(
            f"epoch manifest missing or non-zero h2_alias_closure_leak_check at {path}: "
            f"{audit.get('h2_alias_closure_leak_check')!r}"
        )
    if (
        audit["v4_leak_check"] != 0
        or audit["h2_mask_leak_check"] != 0
        or audit["copy_scan_leak_check"] != 0
        or audit["owner_leak_check"] != 0
    ):
        raise RuntimeError("epoch audit reports non-zero leakage")
    outputs = manifest["outputs"]
    if set(outputs) != set(OUTPUTS):
        raise ValueError("positive epoch missing an output seal")
    for name, binding in outputs.items():
        if file_identity(path / name) != binding["identity"]:
            raise ValueError(f"positive epoch output changed: {path / name}")
        if name != "steps.bin" and receipt.file_digest(path / name) != binding["digest"]:
            raise ValueError(f"positive epoch output digest mismatch: {path / name}")
    shapes = tuple(OmniShape(**s) for s in manifest["shapes"])
    with np.load(path / "index.npz", allow_pickle=False) as index:
        offsets, bucket, sizes, scan_off = (index[k] for k in ("offsets", "bucket", "sizes", "scan_off"))
    totals = manifest["totals"]
    count = int(totals["steps"])
    n_scans = int(totals["scans"])
    if (
        count < 1
        or not shapes
        or bucket.shape != (count,)
        or offsets.shape != (count + 1,)
        or offsets[-1] != outputs["steps.bin"]["digest"]["bytes"]
        or scan_off[-1] != n_scans
    ):
        raise ValueError("invalid epoch index spans")
    roster = np.load(path / "roster.npy", mmap_mode="r", allow_pickle=False)
    if roster.shape != (n_scans, 2) or roster.dtype != np.int64 or np.unique(roster[:, 1]).size != n_scans:
        raise ValueError("invalid epoch roster")
    return LibOpen2Epoch(
        shapes=shapes,
        steps=Steps(path, 0, count, offsets, bucket, sizes),
        step_scan_count=np.diff(scan_off),
        roster=roster,
        adducts=tuple(manifest["adducts"]),
        hits=int(manifest["hits"]),
        receipt=receipt.file_digest(path / "manifest.json"),
        manifest=manifest,
    )


def build_epoch(
    data_root: Path,
    out_dir: Path,
    tmp_dir: Path,
    *,
    workers: int = 8,
    pair_limit: int = 1_000_000,
    scan_limit: int = 2560,
    edge_limit: int = 800_000,
    shape_count: int = 2,
    keep_tmp_packed: bool = False,
) -> dict:
    t0 = time.monotonic()
    data_root = data_root.resolve()
    out_dir = out_dir.resolve()
    tmp_dir = tmp_dir.resolve()
    epoch_dir = out_dir / "epoch"
    if epoch_dir.exists():
        raise FileExistsError(f"finalized epoch already exists at {epoch_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    eff_workers = max(1, min(workers, grant()))
    with usage.Scope() as scope:
        # 1. Strict V4 + H2 zero-exposure scan filtering
        print("[1/6] Filtering library_open_v2 under strict V4 + blind H2 embargo...", flush=True)
        scans_df, audit_info = collect_v4_h2_clean_libopen2(data_root)
        print(
            f"[1/6] Clean HR scans={scans_df.height:,}, mols={scans_df['mol_id'].n_unique():,} "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

        # 2. Populate shared mol_cache() once ever for missing molecules
        print(f"[2/6] Ensuring shared mol_cache() rows (workers={eff_workers})...", flush=True)
        uniq_mols = scans_df.select("mol_id", "key", "smiles", "mass").unique("mol_id").sort("mol_id")
        cache = mol_cache()
        smis = uniq_mols["smiles"]
        n_before = cache.found(smis).height
        mc_rows = cache.rows(smis, workers=eff_workers, chunk=256)
        ms = MolStore(cache)
        status = ms.status[mc_rows]
        n_atoms = ms.atom_off[mc_rows + 1] - ms.atom_off[mc_rows]
        n_frags = ms.frag_off[mc_rows + 1] - ms.frag_off[mc_rows]
        n_forms = ms.formula_off[mc_rows + 1] - ms.formula_off[mc_rows]
        ok_mol = (status != 2) & (n_atoms > 0) & (n_atoms <= 128) & (n_frags > 0) & (n_forms > 0)
        print(
            f"[2/6] mol_cache: {n_before:,} already cached, {len(smis) - n_before:,} newly enumerated; "
            f"usable={int(ok_mol.sum()):,}/{len(ok_mol):,} "
            f"(status0={int((status == 0).sum()):,}, status1={int((status == 1).sum()):,}, "
            f"dropped={int((~ok_mol).sum()):,}) ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

        kept_mols = uniq_mols.with_columns(
            pl.Series("mc_row", mc_rows.astype(np.int64)),
            pl.Series("ok_mol", ok_mol),
        ).filter(pl.col("ok_mol")).with_row_index("packed_mol_id")

        scans_ok = (
            scans_df.join(kept_mols.select("mol_id", "packed_mol_id"), on="mol_id", how="inner")
            .sort(["packed_mol_id", "scan_id"])
        )
        kept_scan_ids = np.sort(scans_ok["scan_id"].to_numpy().astype(np.int64))
        n_owners = kept_mols.height
        n_scans = scans_ok.height
        print(f"[2/6] Retained {n_scans:,} scans across {n_owners:,} fragmentable clean owners", flush=True)

        # 3. Pack temporary PackedStore (sorted formulas + pair codes) and persistent PackedSpectra
        tmp_packed = tmp_dir / "packed_mols"
        if tmp_packed.exists():
            shutil.rmtree(tmp_packed)
        print(f"[3/6] Packing {n_owners:,} molecules into temporary PackedStore...", flush=True)
        refs = [(ms, int(r)) for r in kept_mols["mc_row"].to_list()]
        pack_store(refs, tmp_packed, chunk=8192, threads=eff_workers, sort_formulas=True)
        pstore = PackedStore(tmp_packed)
        print(f"[3/6] PackedStore ready ({time.monotonic() - t0:.1f}s)", flush=True)

        packed_spec_dir = out_dir / "packed_spectra"
        if packed_spec_dir.exists():
            shutil.rmtree(packed_spec_dir)
        lib_spec_store = SpectrumStore(data_root / "library_open_v2/spectra_store")
        print(f"[3/6] Packing {len(kept_scan_ids):,} spectra into PackedSpectra...", flush=True)
        pspec = write_packed_spectra_fast(
            lib_spec_store, packed_spec_dir, kept_scan_ids, max_peaks=128, power=0.5, workers=eff_workers
        )
        # Spot-check 64 random spectra bit-for-bit against PackedSpectra._peaks
        rng_chk = np.random.default_rng(42)
        for s_chk in rng_chk.choice(kept_scan_ids, size=min(64, len(kept_scan_ids)), replace=False):
            a, b = int(pspec.off[s_chk]), int(pspec.off[s_chk + 1])
            mz_ref, w_ref, _ = PackedSpectra._peaks(lib_spec_store, int(s_chk), 128, 0.5, False, MATCH_PPM, MATCH_ABS)
            if not (np.array_equal(mz_ref, pspec.mz[a:b]) and np.array_equal(w_ref, pspec.w[a:b])):
                raise RuntimeError(f"PackedSpectra spot-check mismatch on scan {s_chk}")
        print(f"[3/6] PackedSpectra verified ({time.monotonic() - t0:.1f}s)", flush=True)

        # 4. Build native14 PeakFeatureSidecar for all kept scans
        feat_dir = out_dir / "fit-peak-features"
        if feat_dir.exists():
            shutil.rmtree(feat_dir)
        print(f"[4/6] Building native14 PeakFeatureSidecar ({len(kept_scan_ids):,} scans)...", flush=True)
        feat_manifest = build_peak_features(
            data_root / "library_open_v2/spectra_store",
            packed_spec_dir,
            kept_scan_ids,
            {"h2_mask_sha256": audit_info["h2_mask_sha256"], "v4_blocked_sha256": audit_info["v4_blocked_keys_sha256"]},
            feat_dir,
        )
        print(
            f"[4/6] PeakFeatureSidecar ready: {feat_manifest['peaks']:,} peaks ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

        # 5. Deterministic locality-window ordering + exact CPU edge counting
        print("[5/6] Ordering instances and counting exact kinetic edges (Numba CPU)...", flush=True)
        # Group scans by packed_mol_id; shuffle 64-molecule locality windows deterministically
        windows = np.arange((n_owners + LOCALITY - 1) // LOCALITY)
        windows = np.random.default_rng(ORDER_SEED).permutation(windows)
        mol_order = np.concatenate([np.arange(w * LOCALITY, min((w + 1) * LOCALITY, n_owners)) for w in windows])
        rank_of_mol = np.empty(n_owners, dtype=np.int64)
        rank_of_mol[mol_order] = np.arange(n_owners, dtype=np.int64)

        pm_arr = scans_ok["packed_mol_id"].to_numpy().astype(np.int64)
        sc_arr = scans_ok["scan_id"].to_numpy().astype(np.int64)
        inst_order = np.lexsort((sc_arr, rank_of_mol[pm_arr]))
        i_mol = pm_arr[inst_order]
        i_spec = sc_arr[inst_order]

        formulas_h = np.ascontiguousarray(pstore.formulas[:, I_H])
        formulas_o = np.ascontiguousarray(pstore.formulas[:, I_O])
        edges, max_hits = count_edges_exact_cpu(
            i_mol,
            i_spec,
            np.asarray(pstore.formula_off),
            np.asarray(pstore.formula_mass),
            formulas_h,
            formulas_o,
            np.asarray(pspec.off),
            np.asarray(pspec.mz),
            np.asarray(pspec.precursor_mz),
            np.asarray(pspec.charge),
            np.asarray(pspec.carrier_mass),
            np.asarray(pspec.carrier_h),
        )
        hits_cap = max(17, max_hits)
        # Drop any rare pathological instance exceeding single-batch edge/pair limit (none expected)
        bad_edge = edges > edge_limit
        if bad_edge.any():
            raise RuntimeError(f"{int(bad_edge.sum())} instances exceed edge_limit={edge_limit}")
        print(
            f"[5/6] Exact edges counted: total={int(edges.sum()):,}, max_inst_edges={int(edges.max()):,}, "
            f"max_window_hits={max_hits}, hits_cap={hits_cap} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

        # 6. Plan & pack compressed steps.bin epoch
        print("[6/6] Packing compressed steps.bin epoch...", flush=True)
        scan_off, bucket, shapes, totals = make_plan_v6(
            pstore,
            pspec,
            i_mol,
            i_spec,
            edges,
            pair_limit=pair_limit,
            scan_limit=scan_limit,
            edge_limit=edge_limit,
            shape_count=shape_count,
        )
        n_steps = len(bucket)
        real = totals.sum(axis=0)
        sizes = np.array([sh.layout()[1] for sh in shapes], dtype=np.int64)[bucket]

        # Domain / lib / heavy breakdown
        dom_counts = scans_ok.group_by("domain").len().to_dict(as_series=False)
        lib_counts = scans_ok.group_by("lib").len().to_dict(as_series=False)
        heavy_550 = int((scans_ok["mass"] >= 550.0).sum())
        heavy_650 = int((scans_ok["mass"] >= 650.0).sum())
        totals_dict = {
            "steps": n_steps,
            "scans": n_scans,
            "owners": n_owners,
            "heavy_ge550_scans": heavy_550,
            "heavy_ge650_scans": heavy_650,
            "by_domain": dict(zip(dom_counts["domain"], dom_counts["len"], strict=True)),
            "by_lib": dict(zip(lib_counts["lib"], lib_counts["len"], strict=True)),
            **{f"real_{name}": int(x) for name, x in zip(COSTS, real, strict=True)},
        }
        print(
            json.dumps(
                {
                    "plan_steps": n_steps,
                    "shape_steps": np.bincount(bucket).tolist(),
                    "max_step_mb": round(float(sizes.max()) / 1e6, 2),
                    "shapes": [asdict(s) for s in shapes],
                }
            ),
            flush=True,
        )

        with TemporaryDirectory(prefix=".epoch-", dir=out_dir) as temp:
            path = Path(temp)
            colls = tuple(RaggedCollator(pstore, pspec, sh) for sh in shapes)
            offsets = np.zeros(n_steps + 1, dtype=np.int64)
            digest = hashlib.sha256()
            pack_workers = max(1, eff_workers - 1)

            def _collate(i: int) -> bytes:
                lo, hi = int(scan_off[i]), int(scan_off[i + 1])
                coll = colls[int(bucket[i])]
                buf = fresh(coll.nbytes)
                packed = coll(i_mol[lo:hi], i_spec[lo:hi], out=buf)
                if packed["n_spectra"] != hi - lo:
                    raise ValueError(f"packed step {i} dropped scans")
                return step_codec().compress(buf, asbytes=True)

            with (path / "steps.bin").open("wb") as f, ThreadPoolExecutor(max_workers=pack_workers) as pool:
                width = 2 * pack_workers
                for start in range(0, n_steps, width):
                    tasks = range(start, min(start + width, n_steps))
                    for i, blob in zip(tasks, pool.map(_collate, tasks), strict=True):
                        f.write(blob)
                        digest.update(blob)
                        offsets[i + 1] = offsets[i] + len(blob)
                        if (i + 1) % 200 == 0 or (i + 1) == n_steps:
                            print(
                                json.dumps(
                                    {"staged_steps": i + 1, "of": n_steps, "seconds": round(time.monotonic() - t0, 1)}
                                ),
                                flush=True,
                            )

            np.save(path / "roster.npy", np.column_stack((i_mol, i_spec)), allow_pickle=False)
            np.savez(path / "index.npz", offsets=offsets, bucket=bucket, sizes=sizes, scan_off=scan_off)
            stamps = {}
            for name in OUTPUTS:
                physical = path / name
                sha = (
                    {"sha256": digest.hexdigest(), "bytes": int(offsets[-1])}
                    if name == "steps.bin"
                    else receipt.file_digest(physical)
                )
                stamps[name] = {"identity": file_identity(physical), "digest": sha}

            adducts = list(lib_spec_store.adducts.names)
            manifest = {
                "format": FORMAT,
                "codec": list(STEP_CODEC),
                "audit": audit_info,
                "planning": {
                    "pair_limit": pair_limit,
                    "scan_limit": scan_limit,
                    "edge_limit": edge_limit,
                    "shape_count": shape_count,
                    "order_seed": ORDER_SEED,
                },
                "adducts": adducts,
                "hits": hits_cap,
                "shapes": [asdict(sh) for sh in shapes],
                "shape_steps": np.bincount(bucket).tolist(),
                "totals": totals_dict,
                "storage": {
                    "uncompressed_bytes": int(sizes.sum()),
                    "compressed_bytes": int(offsets[-1]),
                },
                "outputs": stamps,
                "fit_peak_features_manifest": receipt.file_digest(feat_dir / "manifest.json"),
                "seconds": round(time.monotonic() - t0, 2),
            }
            receipt.write(path / "manifest.json", manifest)
            checked = open_libopen2_epoch(path)
            if len(checked) != n_steps or not np.array_equal(checked.roster[:, 1], i_spec):
                raise RuntimeError("epoch did not round-trip")
            path.rename(epoch_dir)

        # Save compact per-scan metadata aligned to kept scans for balanced weighting
        scans_ok.select("scan_id", "mol_id", "lib", "domain", "adduct", "mass").write_parquet(
            out_dir / "scan_meta.parquet"
        )

        # Clean up temporary PackedStore (~8-10 GiB) once epoch is sealed and verified
        if not keep_tmp_packed and tmp_packed.exists():
            shutil.rmtree(tmp_packed)
            print("[6/6] Removed temporary PackedStore after epoch verification", flush=True)

    rep = {
        "epoch_dir": str(epoch_dir),
        "totals": totals_dict,
        "shape_steps": manifest["shape_steps"],
        "hits": hits_cap,
        "compressed_gib": round(manifest["storage"]["compressed_bytes"] / 2**30, 3),
        "v4_leak_check": audit_info["v4_leak_check"],
        "h2_mask_leak_check": audit_info["h2_mask_leak_check"],
        "h2_alias_closure_leak_check": audit_info["h2_alias_closure_leak_check"],
        "h2_alias_closure_stats": audit_info["h2_alias_closure_stats"],
        "usage": scope.report(),
        "seconds": round(time.monotonic() - t0, 2),
    }
    receipt.write(out_dir / "build_report.json", rep)
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/cache/forward_v6_libopen2_epoch_v2"))
    ap.add_argument("--tmp", type=Path, default=Path("data/tmp/forward_v6_20261204/epoch_build_tmp"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pair-limit", type=int, default=1_000_000)
    ap.add_argument("--scan-limit", type=int, default=2560)
    ap.add_argument("--edge-limit", type=int, default=800_000)
    ap.add_argument("--shape-count", type=int, default=2)
    ap.add_argument("--keep-tmp-packed", action="store_true")
    args = ap.parse_args()
    build_epoch(
        args.data,
        args.out,
        args.tmp,
        workers=args.workers,
        pair_limit=args.pair_limit,
        scan_limit=args.scan_limit,
        edge_limit=args.edge_limit,
        shape_count=args.shape_count,
        keep_tmp_packed=args.keep_tmp_packed,
    )


if __name__ == "__main__":
    main()
