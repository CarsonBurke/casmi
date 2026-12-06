"""V4+Blind-H2-Clean Training + Comprehensive Apples-to-Apples Eval for C1BagGraphMatcher (C1PeakFormer v4).

Key upgrades over `C1PeakFormer v3` (`1.33M` params):
  1. Multi-Scan Bag-to-Bag Cross-Encoder (`~4.46M` params, `< 1.0 GiB` FP16 infer VRAM, `< 5 s / 400q` T4):
     - Stratified `S_q <= 8` x `S_r <= 8` scan bags across `(polarity, adduct_kind, effective_CE)`,
     - 2D Axial `(S_q x S_r)` Scan-Pair Grid Transformer + Bag-Composite Unified Peak-Set Cross-Encoder
       (top-64 reproducible SpecDenoise ABC peaks per bag),
     - 50% CE-dropout during training (both scan-level & pair-level) + physical precursor survival proxies
       for seamless `0%-CE` Orbitrap / timsTOF operation.
  2. Zero-RDKit Candidate Graph & Fragment Verification:
     - Precomputed `MolStore` (`mol_cache()`) 1-cut/2-cut/3-cut connected graph-fragment binary search
       annotating EVERY query & reference peak + asymmetric Query-vs-Ref graph explanation gap features,
     - V4+H2-clean empirical `m/z` & neutral-loss IDF buffers (`160 KB`) stored inside the checkpoint,
     - 15% graph-fragment dropout during training for rock-solid formula-only fallback.
  3. Three-Tier Hard Same-Formula Regioisomer & `SpecEmbed-v3` Confuser Negative Mining (`>= 85%` hard negs):
     - Tier 1: Same-formula `Tan >= 0.70` regioisomers (Morgan2-2048 cache),
     - Tier 2: Same-formula `SpecEmbed-v3` top-K spectral confusers (`data/cache/specembed_ann_v3_library_open_v2/`),
     - Tier 3: Same-formula `n_matched >= 2` isobaric negatives,
     - Tier 4: SwapGuard unrelated-molecule foreign-spectrum negative controls (`0/2,736` FP!).
  4. Airtight V4 + Blind Opaque H2 Zero-Exposure:
     - Trains strictly on `data/library_open_v2` filtered by BOTH `v4_blocked` (full union) AND
       `data/splits/h2_embargo_mask_library_open_v2.npy` (SHA-256 verified, `341,849` clean molecules);
       explicitly asserts `v4_leak_check == 0` and `h2_mask_leak_check == 0` in the saved receipt!
     - ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO sealed H2 access.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from casmi.absent import slotfill
from casmi.compile_cache import grant
from casmi.isoformer.c1_bag_graph import (
    DEFAULT_P_MAX_V4,
    DEFAULT_S_Q_MAX,
    DEFAULT_S_R_MAX,
    SCAN_PEAK_DIM,
    C1BagGraphConfig,
    C1BagGraphMatcher,
    MolGraphFragTable,
    _compute_pair_idf_and_prec_extra_kernel,
    _compute_pair_v6_extra_kernel,
    build_adduct_kind_table,
    build_cand_bag_composites_and_verif_kernel,
    build_mol_graph_frag_table,
    compute_empirical_peak_idf,
    extract_scans_v4,
    score_candidate_pairs_bag_graph,
    select_stratified_scans,
)
from casmi.isoformer.c1_matcher import (
    ZERO_MATCH_FLOOR,
    build_adduct_carrier_table,
    compute_c1_fusion_boost,
    extract_scan_pair_features,
    scalar_ce_from_store,
)
from casmi.isoformer.c1_peakformer import (
    compute_compat_match_fracs_v2,
    compute_pair_carrier_deltas,
)
from casmi.isoformer.library_live import live_donors
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import LIB_ALIASES, SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.v8_unify.decision import load_bundle, score_bundle
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel
from casmi.v8_unify.serve_c1_matcher import (
    _infer_physical_high_res_kernel,
    build_live_c1_pairs,
    build_same_precursor_derangement,
    filter_compatible_precursor_pairs,
    filter_h2_alias_closure,
    load_c1_matcher_checkpoint,
    score_live_c1_pairs,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.c1_matcher.train_eval import (  # noqa: E402
    _build_group_morgan_fps,
    _compute_ece,
    _eval_w1_fusion,
    _load_v4_guard_and_components,
)
from scripts.c1_matcher.train_eval_peakformer import _mine_tanimoto_multi_neighbors  # noqa: E402
from scripts.iso_rag import c1_census as census  # noqa: E402
from scripts.w1_autopsy.inputs import load as load_w1_pack  # noqa: E402

MAIN_ROOT = ROOT if (ROOT / "data/library/spectra_store").exists() else ROOT.parents[1]
DATA = MAIN_ROOT / "data"
RUNS = MAIN_ROOT / "runs"


PINNED_LIB2_STRUCTURES_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
PINNED_H2_EMBARGO_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _filter_high_res_df(df: pl.DataFrame, store: SpectrumStore, allow_inferred_high_res: bool) -> pl.DataFrame:
    if df.is_empty():
        return df
    hr_meta = df["high_res"].fill_null(False).to_numpy().astype(np.bool_)
    if allow_inferred_high_res and not bool(hr_meta.all()):
        chk_idx = np.flatnonzero(~hr_meta)
        chk_rows = df["spec_row"].to_numpy().astype(np.int64)[chk_idx]
        inf_hr = _infer_physical_high_res_kernel(
            chk_rows,
            np.asarray(store.mz, dtype=np.float32),
            np.asarray(store.peak_off, dtype=np.int64),
        )
        hr_keep = hr_meta.copy()
        hr_keep[chk_idx] = inf_hr
    else:
        hr_keep = hr_meta
    return df.filter(pl.Series(hr_keep))


def _load_v4_h2_clean_library_open_v2(
    *,
    allow_inferred_high_res: bool = False,
) -> tuple[
    SpectrumStore,
    SpectrumStore,
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    np.ndarray,
    np.ndarray,
    set[str],
    set[str],
    set[str],
    dict[str, str],
    dict[str, str],
    dict[str, float],
    dict,
]:
    """Load strictly V4 + blind opaque H2 zero-exposure fit & selection pools from `data/library_open_v2`."""
    lib_dir = check_unsealed(DATA / "library_open_v2")
    st_path = lib_dir / "structures.parquet"
    mask_path = check_unsealed(DATA / "splits/h2_embargo_mask_library_open_v2.npy")
    mask_meta_path = check_unsealed(DATA / "splits/h2_embargo_mask_library_open_v2.json")

    mask_meta = json.loads(mask_meta_path.read_text())
    st_sha = _sha256_file(st_path)
    mask_sha = _sha256_file(mask_path)
    if st_sha != PINNED_LIB2_STRUCTURES_SHA256 or st_sha != mask_meta["library_structures_sha256"]:
        raise RuntimeError(
            f"structures.parquet SHA mismatch: {st_sha} != pinned {PINNED_LIB2_STRUCTURES_SHA256}"
        )
    if mask_sha != PINNED_H2_EMBARGO_MASK_SHA256 or mask_sha != mask_meta["mask_sha256"]:
        raise RuntimeError(
            f"H2 embargo mask SHA mismatch: {mask_sha} != pinned {PINNED_H2_EMBARGO_MASK_SHA256}"
        )

    h2_drop = np.load(mask_path, allow_pickle=False)
    if h2_drop.dtype != np.bool_ or len(h2_drop) != int(mask_meta["n_library_rows"]):
        raise RuntimeError(f"Unexpected H2 embargo mask shape/dtype: {h2_drop.shape}, {h2_drop.dtype}")

    st_schema_cols = pl.read_parquet_schema(st_path)
    read_cols = ["mol_id", "key", "smiles", "formula", "mass"]
    if "train_ik14s" in st_schema_cols:
        read_cols.append("train_ik14s")
    open_structs = pl.read_parquet(st_path, columns=read_cols)
    clean_open_structs, h2_blocked_keys, h2_blocked_mol_ids, h2_closure_stats = filter_h2_alias_closure(
        open_structs, h2_drop, workers=max(1, grant())
    )

    # Base V4 guard + comprehensive unsealed eval blocked key union
    lib_store = SpectrumStore(check_unsealed(DATA / census.LIBRARY))
    n_lib_base = len(lib_store.meta)
    meta, base_components, fit_scans, sel_scans, held_owners, (fit_blocked_base, eval_blocked_base), key_to_smiles = (
        _load_v4_guard_and_components(lib_store)
    )
    extra_eval_blocked: set[str] = set()
    for p_rel, col in (
        ("tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet", "key"),
        ("splits/queries.parquet", "key"),
        ("splits/panel_enveda_ext_frozen.parquet", "key"),
        ("splits/panel_policy_fresh.parquet", "key"),
        ("splits/panel_gnps_fresh.parquet", "key"),
    ):
        pp = check_unsealed(DATA / p_rel)
        if pp.is_file():
            extra_eval_blocked.update(
                pl.read_parquet(pp, columns=[col])[col].drop_nulls().cast(pl.String).str.slice(0, 14).to_list()
            )
    extra_eval_blocked.update(load_h1_panel(DATA, include_archived_plugins=False).owners["truth_key"].drop_nulls().to_list())
    extra_eval_blocked.update(load_np500_panel(DATA, include_archived_plugins=False).owners["truth_key"].drop_nulls().to_list())

    extra_fit_only: set[str] = set()
    omni_blk_p = check_unsealed(DATA / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet")
    if omni_blk_p.is_file():
        extra_fit_only.update(
            pl.read_parquet(omni_blk_p, columns=["metric_key"])["metric_key"].drop_nulls().cast(pl.String).str.slice(0, 14).to_list()
        )

    eval_blocked = eval_blocked_base | extra_eval_blocked
    fit_blocked = fit_blocked_base | extra_eval_blocked | extra_fit_only
    all_train_blocked = fit_blocked | h2_blocked_keys
    all_val_blocked = eval_blocked | h2_blocked_keys

    # Verify exact prefix match between data/library and data/library_open_v2
    store = SpectrumStore(lib_dir / "spectra_store")
    assert (store.meta.head(n_lib_base)["spec_id"] == lib_store.meta["spec_id"]).all(), (
        "library_open_v2 prefix mismatch against data/library!"
    )

    # Key -> smiles / formula / mass maps strictly across H2-alias-closure-clean structures
    key_to_formula: dict[str, str] = {}
    key_to_mass: dict[str, float] = {}
    uniq_st = clean_open_structs.drop_nulls(subset=["key"]).unique(subset=["key"], keep="first")
    for k_s, sm_s, fm_s, ms_v in zip(
        uniq_st["key"].to_list(),
        uniq_st["smiles"].to_list(),
        uniq_st["formula"].to_list(),
        uniq_st["mass"].to_list(),
        strict=True,
    ):
        ks = str(k_s)
        if ks not in key_to_smiles and sm_s:
            key_to_smiles[ks] = str(sm_s)
        if fm_s:
            key_to_formula[ks] = str(fm_s)
        if ms_v is not None and np.isfinite(ms_v):
            key_to_mass[ks] = float(ms_v)

    # Filter base fit & selection scans
    held_owner_s = pl.Series(held_owners).implode()
    h2_mid_s = pl.Series(sorted(h2_blocked_mol_ids), dtype=pl.UInt32).implode()
    tr_blk_s = pl.Series(sorted(all_train_blocked), dtype=pl.String).implode()
    va_blk_s = pl.Series(sorted(all_val_blocked), dtype=pl.String).implode()

    fit_base = _filter_high_res_df(
        meta.filter(
            pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(fit_scans, dtype=pl.Int64).implode())
            & (pl.col("key").str.len_bytes() == 14)
            & ~pl.col("key").is_in(tr_blk_s)
            & ~pl.col("mol_id").is_in(held_owner_s)
            & ~pl.col("mol_id").cast(pl.UInt32).is_in(h2_mid_s)
            & (pl.col("n_peaks") >= 2)
        ),
        lib_store,
        allow_inferred_high_res,
    ).with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))

    val_df = _filter_high_res_df(
        meta.filter(
            pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(sel_scans, dtype=pl.Int64).implode())
            & (pl.col("key").str.len_bytes() == 14)
            & ~pl.col("key").is_in(va_blk_s)
            & ~pl.col("mol_id").cast(pl.UInt32).is_in(h2_mid_s)
            & (pl.col("n_peaks") >= 2)
        ),
        lib_store,
        allow_inferred_high_res,
    ).with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))
    val_keys = set(val_df["key"].unique().to_list())

    # Append strictly V4+H2-clean library_open_v2 tail scans (gnps-multiplex_ext, enveda180_zenodo, MassSpecGym1.5, hmdb)
    tail_blk_s = pl.Series(sorted(all_train_blocked | val_keys), dtype=pl.String).implode()
    tail_raw = (
        store.meta.with_row_index("spec_row")
        .slice(n_lib_base)
        .join(clean_open_structs.select("mol_id", "key"), on="mol_id", how="inner")
        .filter(
            (pl.col("key").str.len_bytes() == 14)
            & ~pl.col("key").is_in(tail_blk_s)
            & ~pl.col("mol_id").is_in(held_owner_s)
            & ~pl.col("mol_id").cast(pl.UInt32).is_in(h2_mid_s)
            & (pl.col("n_peaks") >= 2)
        )
    )
    tail_df = (
        _filter_high_res_df(tail_raw, store, allow_inferred_high_res)
        .with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))
        .select(fit_base.columns)
    )

    # Copy-component isolation for tail: unique component ID per (key, adduct_id, lib_canon)
    n_tot = len(store.meta)
    components = np.empty(n_tot, dtype=base_components.dtype)
    components[:n_lib_base] = base_components
    next_comp = int(base_components.max()) + 1
    components[n_lib_base:] = np.arange(next_comp, next_comp + (n_tot - n_lib_base), dtype=components.dtype)
    tail_comp_base = next_comp + (n_tot - n_lib_base) + 1
    kal_to_comp: dict[tuple[str, int, str], int] = {}
    tail_rows = tail_df["spec_row"].to_numpy().astype(np.int64)
    tail_ads = store.adduct_id[tail_rows].tolist()
    for r_idx, k_str, ad_i, lc_str in zip(
        tail_rows, tail_df["key"].to_list(), tail_ads, tail_df["lib_canon"].to_list(), strict=True
    ):
        tup = (str(k_str), int(ad_i), str(lc_str))
        cid = kal_to_comp.get(tup)
        if cid is None:
            cid = tail_comp_base
            tail_comp_base += 1
            kal_to_comp[tup] = cid
        components[r_idx] = cid

    fit_df = pl.concat([fit_base, tail_df], how="vertical")

    # Strict airtight leak assertions!
    fit_keys = set(fit_df["key"].unique().to_list())
    v4_leak_fit = len(fit_keys & fit_blocked)
    v4_leak_val = len(val_keys & eval_blocked)
    h2_leak_fit = len(fit_keys & h2_blocked_keys)
    h2_leak_val = len(val_keys & h2_blocked_keys)
    fit_val_overlap = len(fit_keys & val_keys)
    assert v4_leak_fit == 0 and v4_leak_val == 0, f"V4 LEAK: fit={v4_leak_fit}, val={v4_leak_val}"
    assert h2_leak_fit == 0 and h2_leak_val == 0, f"H2 MASK LEAK: fit={h2_leak_fit}, val={h2_leak_val}"
    assert fit_val_overlap == 0, f"FIT/VAL OVERLAP: {fit_val_overlap}"

    prov = {
        "library_structures_sha256": st_sha,
        "h2_embargo_mask_sha256": mask_sha,
        "h2_embargo_n_drop": int(h2_drop.sum()),
        "h2_embargo_n_keep": int((~h2_drop).sum()),
        **h2_closure_stats,
        "v4_leak_check": int(v4_leak_fit + v4_leak_val),
        "h2_mask_leak_check": int(h2_leak_fit + h2_leak_val),
        "fit_val_overlap": int(fit_val_overlap),
        "n_fit_base_scans": int(fit_base.height),
        "n_fit_tail_scans": int(tail_df.height),
        "n_fit_total_scans": int(fit_df.height),
        "n_fit_keys": int(len(fit_keys)),
        "n_val_scans": int(val_df.height),
        "n_val_keys": int(len(val_keys)),
    }
    return (
        lib_store,
        store,
        clean_open_structs,
        fit_df,
        val_df,
        base_components,
        components,
        fit_blocked,
        eval_blocked,
        h2_blocked_keys,
        key_to_smiles,
        key_to_formula,
        key_to_mass,
        prov,
    )


def _mine_specembed_v3_same_formula_confusers(
    group_key: np.ndarray,
    group_key_id: np.ndarray,
    group_pol: np.ndarray,
    key_to_formula: dict[str, str],
    se_index_dir: Path,
    *,
    k_top: int = 4,
    min_cos: float = 0.35,
) -> np.ndarray:
    """Mine top-`k_top` highest-SpecEmbed-v3-cosine DIFFERENT-KEY SAME-FORMULA confuser groups (pure CPU, ~2s)."""
    n_g = len(group_key)
    out = np.full((n_g, k_top), -1, dtype=np.int32)
    emb_p = se_index_dir / "embeddings.npy"
    keys_p = se_index_dir / "keys.parquet"
    if not emb_p.is_file() or not keys_p.is_file():
        return out

    se_keys = pl.read_parquet(keys_p, columns=["key"])["key"].to_list()
    k_to_se = {str(k): i for i, k in enumerate(se_keys)}
    emb_mm = np.load(emb_p, mmap_mode="r")

    for pval in (1, -1):
        # Bucket groups by exact formula within each polarity
        buckets: dict[str, list[int]] = {}
        for gi in np.flatnonzero(group_pol == pval).tolist():
            f_s = key_to_formula.get(str(group_key[gi]), "")
            if f_s and str(group_key[gi]) in k_to_se:
                buckets.setdefault(f_s, []).append(gi)
        for _form, g_list in buckets.items():
            if len(g_list) < 2:
                continue
            # Cap extreme super-buckets (e.g. >400 isomers) into deterministic slices to keep O(B^2) tiny
            g_arr = np.asarray(g_list, dtype=np.int32)
            se_idx = np.array([k_to_se[str(group_key[g])] for g in g_list], dtype=np.int64)
            e_sub = np.asarray(emb_mm[se_idx], dtype=np.float32)
            # Chunked matmul if large bucket
            m = len(g_arr)
            if m <= 512:
                sims = e_sub @ e_sub.T
                np.fill_diagonal(sims, -2.0)
                k_cur = min(k_top, m - 1)
                top_pos = np.argpartition(-sims, kth=k_cur - 1, axis=1)[:, :k_cur]
                for i in range(m):
                    g1 = int(g_arr[i])
                    k1 = int(group_key_id[g1])
                    cand_j = top_pos[i]
                    cand_j = cand_j[np.argsort(-sims[i, cand_j])]
                    pos_o = 0
                    for j in cand_j.tolist():
                        if sims[i, j] < min_cos:
                            break
                        g2 = int(g_arr[j])
                        if int(group_key_id[g2]) != k1:
                            out[g1, pos_o] = g2
                            pos_o += 1
                            if pos_o >= k_top:
                                break
            else:
                for i0 in range(0, m, 256):
                    i1 = min(i0 + 256, m)
                    sims = e_sub[i0:i1] @ e_sub.T
                    for ii in range(i1 - i0):
                        sims[ii, i0 + ii] = -2.0
                    k_cur = min(k_top, m - 1)
                    top_pos = np.argpartition(-sims, kth=k_cur - 1, axis=1)[:, :k_cur]
                    for ii in range(i1 - i0):
                        g1 = int(g_arr[i0 + ii])
                        k1 = int(group_key_id[g1])
                        cand_j = top_pos[ii]
                        cand_j = cand_j[np.argsort(-sims[ii, cand_j])]
                        pos_o = 0
                        for j in cand_j.tolist():
                            if sims[ii, j] < min_cos:
                                break
                            g2 = int(g_arr[j])
                            if int(group_key_id[g2]) != k1:
                                out[g1, pos_o] = g2
                                pos_o += 1
                                if pos_o >= k_top:
                                    break
    return out


def _sample_query_bags_v4(
    pool_df: pl.DataFrame,
    store: SpectrumStore,
    components: np.ndarray,
    key_to_smiles: dict[str, str],
    key_to_formula: dict[str, str],
    morgan_root: Path,
    se_index_dir: Path,
    *,
    n_q_pos_multi: int,
    n_q_pos_solo: int,
    n_q_neg_iso: int,
    n_q_neg_sg: int,
    c_max: int = 8,
    s_q_max: int = DEFAULT_S_Q_MAX,
    s_r_max: int = DEFAULT_S_R_MAX,
    hard_neg_frac: float = 0.87,
    xpol_pos_frac: float = 0.08,
    xadduct_pos_frac: float = 0.20,
    xpol_neg_frac: float = 0.25,
    seed: int = 20261205,
) -> tuple[list[list[tuple[np.ndarray, np.ndarray, str, float, int]]], dict]:
    """Sample V4+H2-clean multi-scan competitive query-bags `[[(q_scans, r_scans, cand_key, y, kind), ...], ...]`.

    Candidate `kind` codes:
      - `1`: same-pol cross-library multi-scan positive
      - `2`: same-pol cross-CE / stepped-vs-single positive
      - `4`: same-pol explicit cross-adduct positive
      - `5`: pure cross-polarity positive (`[M+H]+` vs `[M-H]-`)
      - `6`: SpecEmbed-v3 top-K same-formula spectral confuser negative (ULTRA-HARD!)
      - `3`: Tan >= 0.70 / 0.55 same-formula regioisomer negative (ULTRA-HARD!)
      - `0`: general 20-mDa / same-formula isobaric negative
      - `-1`: SwapGuard unrelated-molecule foreign-spectrum negative
    """
    rng = np.random.default_rng(seed)
    car_tbl, pol_tbl = build_adduct_carrier_table(store.adducts.names)
    ak_tbl = build_adduct_kind_table(store.adducts.names)

    spec_rows = pool_df["spec_row"].to_numpy().astype(np.int64)
    keys = pool_df["key"].to_numpy()
    libs = pool_df["lib_canon"].to_numpy()
    ad_all_store = np.asarray(store.adduct_id, dtype=np.int64)
    ce_all_store = scalar_ce_from_store(store)
    adducts = ad_all_store[spec_rows]
    precs = store.precursor_mz[spec_rows]
    ces = ce_all_store[spec_rows]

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
    group_key = np.array([str(keys[s]) for s, _ in all_groups], dtype=object)

    xlib_gids: list[int] = []
    xadduct_gids: list[int] = []
    multi_gids: list[int] = []
    for gi, (s, e) in enumerate(all_groups):
        if e - s >= 2:
            multi_gids.append(gi)
            if np.any(libs[s:e] != libs[s]):
                xlib_gids.append(gi)
            if np.any(adducts[s:e] != adducts[s]) and np.any(comps[s:e] != comps[s]):
                xadduct_gids.append(gi)

    uniq_key_map = {str(k): i for i, k in enumerate(dict.fromkeys(str(x) for x in group_key))}
    group_key_id = np.array([uniq_key_map[str(k)] for k in group_key], dtype=np.int32)

    pos_by_kid: dict[int, int] = {}
    neg_by_kid: dict[int, int] = {}
    for gi in range(n_g):
        kid = int(group_key_id[gi])
        if group_pol[gi] == 1:
            pos_by_kid[kid] = gi
        elif group_pol[gi] == -1:
            neg_by_kid[kid] = gi
    xpol_pairs: list[tuple[int, int]] = [(gp, neg_by_kid[kid]) for kid, gp in pos_by_kid.items() if kid in neg_by_kid]

    # Same-formula buckets per polarity
    form_buckets: dict[tuple[int, str], np.ndarray] = {}
    tmp_fb: dict[tuple[int, str], list[int]] = {}
    for gi in range(n_g):
        f_s = key_to_formula.get(str(group_key[gi]), "")
        if f_s:
            tmp_fb.setdefault((int(group_pol[gi]), f_s), []).append(gi)
    for bk, gl in tmp_fb.items():
        if len(gl) >= 2:
            form_buckets[bk] = np.asarray(gl, dtype=np.int32)

    t_fp = time.monotonic()
    group_fp, group_pop = _build_group_morgan_fps(group_key, key_to_smiles, morgan_root)
    fp_cov = float((group_pop > 0).mean()) if len(group_pop) else 0.0
    fp_s = time.monotonic() - t_fp

    # Tier 1: High-Tanimoto regioisomer neighbors (prioritize Tan >= 0.70, allow >= 0.55)
    t_mine = time.monotonic()
    k_tan = 8
    group_win_ord: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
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
        group_win_ord[pval] = (ord_m, nm_sorted, lo, hi)
        group_pos_in_pol[ord_m] = np.arange(len(ord_m), dtype=np.int32)
        has_nbr = np.flatnonzero((hi - lo) >= 2).astype(np.int32)
        if len(has_nbr) > 0:
            has_iso_nbr[ord_m[has_nbr]] = True
            mg2, mtan = _mine_tanimoto_multi_neighbors(
                ord_m, lo, hi, group_fp, group_pop, group_key_id, has_nbr, k_tan, 0.55, 0.99
            )
            for idx_i, pos in enumerate(has_nbr):
                g1 = int(ord_m[pos])
                # Sort by Tanimoto descending so Tan >= 0.70 regioisomers are picked first!
                ord_t = np.argsort(-mtan[idx_i])
                group_tan_nbrs[g1] = mg2[idx_i, ord_t]
                for u in range(k_tan):
                    if mg2[idx_i, u] >= 0:
                        tan_vals_all.append(float(mtan[idx_i, u]))
    mine_s = time.monotonic() - t_mine

    # Tier 2: SpecEmbed-v3 top-K same-formula spectral confusers!
    t_se = time.monotonic()
    group_se_nbrs = _mine_specembed_v3_same_formula_confusers(
        group_key, group_key_id, group_pol, key_to_formula, se_index_dir, k_top=4, min_cos=0.35
    )
    se_mine_s = time.monotonic() - t_se

    has_tan_nbr = group_tan_nbrs[:, 0] >= 0
    has_se_nbr = group_se_nbrs[:, 0] >= 0
    has_hard_nbr = has_tan_nbr | has_se_nbr

    def _cap_scans(rows: np.ndarray, k_cap: int) -> np.ndarray:
        u = np.unique(rows)
        if len(u) <= k_cap:
            return u.astype(np.int64)
        ad_ids = ad_all_store[u]
        pols = np.zeros(len(u), dtype=np.int8)
        aks = np.full(len(u), 5, dtype=np.int8)
        if len(pol_tbl) > 0:
            valid_ad = (ad_ids >= 0) & (ad_ids < len(pol_tbl))
            if valid_ad.any():
                pols[valid_ad] = pol_tbl[ad_ids[valid_ad]]
                aks[valid_ad] = ak_tbl[ad_ids[valid_ad]]
        ce_u = ce_all_store[u]
        eff = np.where(np.isfinite(ce_u) & (ce_u > 0.0), ce_u, 50.0)
        return select_stratified_scans(u, pols, aks, eff, k_cap)

    def _maybe_mix_opp_pos(gi: int, q_comps: set[int], r_rows: np.ndarray) -> np.ndarray:
        if rng.random() >= 0.30:
            return r_rows
        kid = int(group_key_id[gi])
        opp_g = neg_by_kid.get(kid) if group_pol[gi] == 1 else pos_by_kid.get(kid)
        if opp_g is None:
            return r_rows
        so, eo = all_groups[opp_g]
        r_opp_ok = [int(idx) for idx in range(so, eo) if int(comps[idx]) not in q_comps]
        if not r_opp_ok:
            return r_rows
        sro = int(rng.integers(1, min(4, len(r_opp_ok)) + 1))
        opp_pick = rng.choice(np.asarray(r_opp_ok, dtype=np.int64), size=sro, replace=False)
        return _cap_scans(np.concatenate([r_rows, spec_rows[opp_pick]]), s_r_max)

    def _maybe_mix_opp_q(gi: int, q_rows: np.ndarray) -> tuple[np.ndarray, set[int]]:
        """Occasionally add 1..2 opposite-polarity query scans (simulating dual-pol queries!) symmetrically."""
        q_comps = set(components[q_rows].tolist())
        if rng.random() >= 0.20:
            return q_rows, q_comps
        kid = int(group_key_id[gi])
        opp_g = neg_by_kid.get(kid) if group_pol[gi] == 1 else pos_by_kid.get(kid)
        if opp_g is None:
            return q_rows, q_comps
        so, eo = all_groups[opp_g]
        sqo = int(rng.integers(1, min(3, eo - so) + 1))
        opp_pick = rng.choice(np.arange(so, eo), size=sqo, replace=False)
        out = _cap_scans(np.concatenate([q_rows, spec_rows[opp_pick]]), s_q_max)
        return out, set(components[out].tolist())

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
                sq = int(rng.integers(1, min(5, len(q_loc)) + 1))
                q_pick = rng.choice(q_loc, size=sq, replace=False)
                q_r, q_comps = _maybe_mix_opp_q(gi, _cap_scans(spec_rows[q_pick], s_q_max))
                r_ok = [idx for idx in r_loc if int(comps[idx]) not in q_comps]
                if r_ok:
                    if s_r_max >= 12:
                        # Exact train/calib/serve parity: deterministic stratified selection over all r_ok scans
                        r_sel = _cap_scans(spec_rows[np.asarray(r_ok, dtype=np.int64)], s_r_max)
                    else:
                        sr = int(rng.integers(1, min(s_r_max, len(r_ok)) + 1))
                        r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
                        r_sel = _cap_scans(spec_rows[r_pick], s_r_max)
                    return q_r, _maybe_mix_opp_pos(gi, q_comps, r_sel), 1

        idxs = np.arange(s, e)
        sq = int(rng.integers(1, min(5, len(idxs)) + 1))
        q_pick = rng.choice(idxs, size=sq, replace=False)
        q_r, q_comps = _maybe_mix_opp_q(gi, _cap_scans(spec_rows[q_pick], s_q_max))
        q_ads = set(adducts[q_pick].tolist())
        q_ce = float(np.nanmedian(ces[q_pick])) if np.any(np.isfinite(ces[q_pick])) else np.nan
        r_ok = [
            int(idx)
            for idx in idxs
            if (int(comps[idx]) not in q_comps)
            and (
                (int(adducts[idx]) not in q_ads)
                or (np.isfinite(q_ce) and np.isfinite(ces[idx]) and abs(float(ces[idx]) - q_ce) >= 10.0)
            )
        ]
        if not r_ok:
            r_ok = [int(idx) for idx in idxs if int(comps[idx]) not in q_comps]
        if not r_ok:
            return None
        sr = int(rng.integers(1, min(s_r_max, len(r_ok)) + 1))
        r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
        return q_r, _maybe_mix_opp_pos(gi, q_comps, _cap_scans(spec_rows[r_pick], s_r_max)), 2

    def _sample_pos_xadduct(gi: int) -> tuple[np.ndarray, np.ndarray, int] | None:
        s, e = all_groups[gi]
        uads = np.unique(adducts[s:e])
        if len(uads) < 2:
            return None
        q_ad = uads[int(rng.integers(0, len(uads)))]
        q_loc = np.flatnonzero(adducts[s:e] == q_ad) + s
        r_loc = np.flatnonzero(adducts[s:e] != q_ad) + s
        sq = int(rng.integers(1, min(4, len(q_loc)) + 1))
        q_pick = rng.choice(q_loc, size=sq, replace=False)
        q_r = _cap_scans(spec_rows[q_pick], s_q_max)
        q_comps = set(components[q_r].tolist())
        q_libs = set(libs[q_pick].tolist())
        r_ok = [int(idx) for idx in r_loc if int(comps[idx]) not in q_comps]
        if not r_ok:
            return None
        r_xlib = [idx for idx in r_ok if libs[idx] not in q_libs]
        pool_r = r_xlib if (r_xlib and rng.random() < 0.70) else r_ok
        sr = int(rng.integers(1, min(s_r_max, len(pool_r)) + 1))
        r_pick = rng.choice(np.asarray(pool_r, dtype=np.int64), size=sr, replace=False)
        return q_r, _maybe_mix_opp_pos(gi, q_comps, _cap_scans(spec_rows[r_pick], s_r_max)), 4

    def _sample_pos_xpol(g_q: int, g_r_opp: int) -> tuple[np.ndarray, np.ndarray, int] | None:
        sq0, eq0 = all_groups[g_q]
        sr0, er0 = all_groups[g_r_opp]
        q_idxs = np.arange(sq0, eq0)
        sq = int(rng.integers(1, min(4, len(q_idxs)) + 1))
        q_pick = rng.choice(q_idxs, size=sq, replace=False)
        q_r = _cap_scans(spec_rows[q_pick], s_q_max)
        q_comps = set(components[q_r].tolist())
        r_opp_ok = [int(idx) for idx in range(sr0, er0) if int(comps[idx]) not in q_comps]
        if not r_opp_ok:
            return None
        n_opp = int(rng.integers(1, min(s_r_max, len(r_opp_ok)) + 1))
        r_pick = rng.choice(np.asarray(r_opp_ok, dtype=np.int64), size=n_opp, replace=False)
        return q_r, _cap_scans(spec_rows[r_pick], s_r_max), 5

    def _sample_rivals_opp_pol(gi: int, n_want: int, used_keys: set[int]) -> list[tuple[int, int]]:
        opp_pval = -int(group_pol[gi])
        if n_want <= 0 or opp_pval not in group_win_ord:
            return []
        rivals: list[tuple[int, int]] = []
        # Prefer exact same-formula opposite-polarity isomers first!
        f_s = key_to_formula.get(str(group_key[gi]), "")
        fb = form_buckets.get((opp_pval, f_s)) if f_s else None
        if fb is not None and len(fb) > 0:
            picks = rng.choice(fb, size=min(len(fb), n_want * 2), replace=False)
            for g2 in picks.tolist():
                if len(rivals) >= n_want:
                    break
                k2 = int(group_key_id[g2])
                if k2 not in used_keys:
                    used_keys.add(k2)
                    rivals.append((g2, 0))
        if len(rivals) < n_want:
            ord_m, nm_sorted, _, _ = group_win_ord[opp_pval]
            nm = float(group_neutral[gi])
            l_i = int(np.searchsorted(nm_sorted, nm - 0.02, side="left"))
            r_i = int(np.searchsorted(nm_sorted, nm + 0.02, side="right"))
            if r_i > l_i:
                picks = rng.integers(l_i, r_i, size=min((n_want - len(rivals)) * 5, r_i - l_i))
                for j in picks:
                    if len(rivals) >= n_want:
                        break
                    g2 = int(ord_m[int(j)])
                    k2 = int(group_key_id[g2])
                    if k2 not in used_keys:
                        used_keys.add(k2)
                        rivals.append((g2, 0))
        return rivals

    def _sample_rivals(gi: int, n_want: int) -> list[tuple[int, int]]:
        """Sample up to `n_want` rivals: SpecEmbed-v3 same-formula confusers -> Tan regioisomers -> same-formula -> 20-mDa."""
        rivals: list[tuple[int, int]] = []
        used_keys = {int(group_key_id[gi])}

        # 1. SpecEmbed-v3 top-K same-formula spectral confusers (kind=6, balanced with Tan regioisomers)
        se_n = [int(x) for x in group_se_nbrs[gi] if x >= 0]
        if se_n and len(rivals) < n_want:
            rng.shuffle(se_n)
            se_cap = 1 if n_want <= 2 else max(1, n_want // 2)
            for g2 in se_n[:se_cap]:
                if len(rivals) >= n_want:
                    break
                k2 = int(group_key_id[g2])
                if k2 not in used_keys:
                    used_keys.add(k2)
                    rivals.append((g2, 6))

        # 2. High-Tanimoto structural regioisomers (kind=3)
        tn = [int(x) for x in group_tan_nbrs[gi] if x >= 0]
        if tn and len(rivals) < n_want:
            # Keep top-2 highest Tanimoto first, shuffle rest
            if len(tn) > 2:
                rest = tn[2:]
                rng.shuffle(rest)
                tn = tn[:2] + rest
            for g2 in tn:
                if len(rivals) >= n_want:
                    break
                k2 = int(group_key_id[g2])
                if k2 not in used_keys:
                    used_keys.add(k2)
                    rivals.append((g2, 3))

        # 3. Same-formula isomers (kind=0)
        pval = int(group_pol[gi])
        f_s = key_to_formula.get(str(group_key[gi]), "")
        fb = form_buckets.get((pval, f_s)) if f_s else None
        if fb is not None and len(fb) >= 2 and len(rivals) < n_want:
            n_pick = min(len(fb), (n_want - len(rivals)) * 3)
            for g2 in rng.choice(fb, size=n_pick, replace=False).tolist():
                if len(rivals) >= n_want:
                    break
                k2 = int(group_key_id[g2])
                if k2 not in used_keys:
                    used_keys.add(k2)
                    rivals.append((g2, 0))

        # 4. 20-mDa window fallback
        if len(rivals) < n_want and pval in group_win_ord:
            ord_m, _, lo, hi = group_win_ord[pval]
            pos = int(group_pos_in_pol[gi])
            if pos >= 0 and (hi[pos] - lo[pos]) >= 2:
                picks = rng.integers(int(lo[pos]), int(hi[pos]), size=min((n_want - len(rivals)) * 4, int(hi[pos] - lo[pos])))
                for j in picks:
                    if len(rivals) >= n_want:
                        break
                    g2 = int(ord_m[int(j)])
                    k2 = int(group_key_id[g2])
                    if k2 not in used_keys:
                        used_keys.add(k2)
                        rivals.append((g2, 0))
        return rivals

    def _pick_ref_scans(g2: int, *, allow_mix_opp: bool = True) -> np.ndarray:
        s2, e2 = all_groups[g2]
        sr = int(rng.integers(1, min(s_r_max, e2 - s2) + 1))
        out = spec_rows[rng.choice(np.arange(s2, e2), size=sr, replace=False)]
        if allow_mix_opp and rng.random() < 0.30:
            kid = int(group_key_id[g2])
            opp_g = neg_by_kid.get(kid) if group_pol[g2] == 1 else pos_by_kid.get(kid)
            if opp_g is not None:
                so, eo = all_groups[opp_g]
                sro = int(rng.integers(1, min(4, eo - so) + 1))
                out = np.concatenate([out, spec_rows[rng.choice(np.arange(so, eo), size=sro, replace=False)]])
        return _cap_scans(out, s_r_max)

    query_bags: list[list[tuple[np.ndarray, np.ndarray, str, float, int]]] = []
    counts = {
        "pos": 0, "xlib": 0, "xce": 0, "xadd": 0, "xpol": 0,
        "se_conf": 0, "tan": 0, "iso": 0, "sg": 0, "neg_xpol_bags": 0,
    }

    def _rec_pos(pk: int) -> None:
        counts["pos"] += 1
        if pk == 1:
            counts["xlib"] += 1
        elif pk == 2:
            counts["xce"] += 1
        elif pk == 4:
            counts["xadd"] += 1
        elif pk == 5:
            counts["xpol"] += 1

    def _rec_neg(rk: int) -> None:
        if rk == 6:
            counts["se_conf"] += 1
        elif rk == 3:
            counts["tan"] += 1
        elif rk == -1:
            counts["sg"] += 1
        else:
            counts["iso"] += 1

    xlib_arr = np.asarray(xlib_gids, dtype=np.int64)
    xadd_arr = np.asarray(xadduct_gids, dtype=np.int64)
    multi_arr = np.asarray(multi_gids, dtype=np.int64)
    xlib_h_arr = xlib_arr[has_hard_nbr[xlib_arr]] if len(xlib_arr) else np.empty(0, dtype=np.int64)
    xadd_h_arr = xadd_arr[has_hard_nbr[xadd_arr]] if len(xadd_arr) else np.empty(0, dtype=np.int64)
    multi_h_arr = multi_arr[has_hard_nbr[multi_arr]] if len(multi_arr) else np.empty(0, dtype=np.int64)

    # 1. Competitive positive query-bags (C = 2..c_max)
    n_want_xpol_m = int(round(xpol_pos_frac * n_q_pos_multi)) if len(xpol_pairs) > 0 else 0
    n_want_xadd_m = int(round(xadduct_pos_frac * n_q_pos_multi)) if len(xadd_arr) > 0 else 0
    n_want_rem_m = max(0, n_q_pos_multi - n_want_xpol_m - n_want_xadd_m)
    n_want_xlib_m = int(round(0.75 * n_want_rem_m))

    got_xp = 0
    for _ in range(n_want_xpol_m * 4):
        if got_xp >= n_want_xpol_m:
            break
        gp, gn = xpol_pairs[int(rng.integers(0, len(xpol_pairs)))]
        g_q, g_r = (gp, gn) if rng.random() < 0.5 else (gn, gp)
        rivals = _sample_rivals_opp_pol(g_q, int(rng.integers(2, c_max)), {int(group_key_id[g_q])})
        if not rivals:
            continue
        res = _sample_pos_xpol(g_q, g_r)
        if res is None:
            continue
        q_r, r_pos, pk = res
        cands = [(q_r, r_pos, str(group_key[g_q]), 1.0, pk)]
        _rec_pos(pk)
        for g2, rk in rivals:
            cands.append((q_r, _pick_ref_scans(g2, allow_mix_opp=False), str(group_key[g2]), 0.0, rk))
            _rec_neg(rk)
        rng.shuffle(cands)
        query_bags.append(cands)
        got_xp += 1

    got_xa = 0
    for _ in range(n_want_xadd_m * 4):
        if got_xa >= n_want_xadd_m:
            break
        gi = int(xadd_h_arr[rng.integers(0, len(xadd_h_arr))]) if (len(xadd_h_arr) and rng.random() < 0.55) else int(xadd_arr[rng.integers(0, len(xadd_arr))])
        rivals = _sample_rivals(gi, int(rng.integers(1, c_max)))
        if not rivals:
            continue
        res = _sample_pos_xadduct(gi)
        if res is None:
            continue
        q_r, r_pos, pk = res
        cands = [(q_r, r_pos, str(group_key[gi]), 1.0, pk)]
        _rec_pos(pk)
        for g2, rk in rivals:
            cands.append((q_r, _pick_ref_scans(g2), str(group_key[g2]), 0.0, rk))
            _rec_neg(rk)
        rng.shuffle(cands)
        query_bags.append(cands)
        got_xa += 1

    n_rem_target = n_q_pos_multi - got_xp - got_xa
    got = 0
    for _ in range(n_rem_target * 3):
        if got >= n_rem_target:
            break
        use_xlib = (got < n_want_xlib_m) and (len(xlib_arr) > 0)
        if use_xlib:
            gi = int(xlib_h_arr[rng.integers(0, len(xlib_h_arr))]) if (len(xlib_h_arr) and rng.random() < 0.55) else int(xlib_arr[rng.integers(0, len(xlib_arr))])
        else:
            gi = int(multi_h_arr[rng.integers(0, len(multi_h_arr))]) if (len(multi_h_arr) and rng.random() < 0.55) else int(multi_arr[rng.integers(0, len(multi_arr))])
        rivals = _sample_rivals(gi, int(rng.integers(1, c_max)))
        if not rivals:
            continue
        res = _sample_pos_qr(gi, prefer_xlib=use_xlib)
        if res is None:
            continue
        q_r, r_pos, pk = res
        cands = [(q_r, r_pos, str(group_key[gi]), 1.0, pk)]
        _rec_pos(pk)
        for g2, rk in rivals:
            cands.append((q_r, _pick_ref_scans(g2), str(group_key[g2]), 0.0, rk))
            _rec_neg(rk)
        rng.shuffle(cands)
        query_bags.append(cands)
        got += 1

    # 2. Solo positive bags (C = 1)
    n_solo_xp = int(round(xpol_pos_frac * n_q_pos_solo)) if len(xpol_pairs) > 0 else 0
    n_solo_xa = int(round(xadduct_pos_frac * n_q_pos_solo)) if len(xadd_arr) > 0 else 0
    n_solo_rem = max(0, n_q_pos_solo - n_solo_xp - n_solo_xa)
    n_solo_xlib = int(round(0.75 * n_solo_rem))

    for _ in range(n_solo_xp * 3):
        if counts["xpol"] >= got_xp + n_solo_xp:
            break
        gp, gn = xpol_pairs[int(rng.integers(0, len(xpol_pairs)))]
        g_q, g_r = (gp, gn) if rng.random() < 0.5 else (gn, gp)
        res = _sample_pos_xpol(g_q, g_r)
        if res is not None:
            q_r, r_pos, pk = res
            query_bags.append([(q_r, r_pos, str(group_key[g_q]), 1.0, pk)])
            _rec_pos(pk)

    got_s_xa = 0
    for _ in range(n_solo_xa * 3):
        if got_s_xa >= n_solo_xa:
            break
        gi = int(xadd_arr[rng.integers(0, len(xadd_arr))])
        res = _sample_pos_xadduct(gi)
        if res is not None:
            q_r, r_pos, pk = res
            query_bags.append([(q_r, r_pos, str(group_key[gi]), 1.0, pk)])
            _rec_pos(pk)
            got_s_xa += 1

    got_solo = 0
    for _ in range(n_solo_rem * 3):
        if got_solo >= n_solo_rem:
            break
        use_xlib = (got_solo < n_solo_xlib) and (len(xlib_arr) > 0)
        gi = int(xlib_arr[rng.integers(0, len(xlib_arr))]) if use_xlib else int(multi_arr[rng.integers(0, len(multi_arr))])
        res = _sample_pos_qr(gi, prefer_xlib=use_xlib)
        if res is not None:
            q_r, r_pos, pk = res
            query_bags.append([(q_r, r_pos, str(group_key[gi]), 1.0, pk)])
            _rec_pos(pk)
            got_solo += 1

    # 3. Hard same-formula pre-filtered all-negative isomer query-bags (>= 85% hard!)
    t_neg_flt = time.monotonic()
    hard_nbr_gids = np.flatnonzero(has_hard_nbr)
    iso_nbr_gids = np.flatnonzero(has_iso_nbr)
    raw_neg_bags: list[tuple[int, int, bool, list[tuple[np.ndarray, np.ndarray, str, float, int]]]] = []
    n_raw_neg_target = int(n_q_neg_iso * 2.5)
    if len(iso_nbr_gids) > 0 and n_q_neg_iso > 0:
        for _ in range(n_raw_neg_target * 2):
            if len(raw_neg_bags) >= n_raw_neg_target:
                break
            is_xp = (len(group_win_ord) == 2) and (rng.random() < xpol_neg_frac)
            if is_xp:
                gi = int(rng.integers(0, n_g))
                n_riv_want = 1 if rng.random() < 0.35 else int(rng.integers(2, min(7, c_max + 1)))
                rivals = _sample_rivals_opp_pol(gi, min(n_riv_want * 2 + 2, c_max), {int(group_key_id[gi])})
            else:
                gi = int(hard_nbr_gids[rng.integers(0, len(hard_nbr_gids))]) if (len(hard_nbr_gids) and rng.random() < 0.80) else int(iso_nbr_gids[rng.integers(0, len(iso_nbr_gids))])
                n_riv_want = 1 if rng.random() < 0.35 else int(rng.integers(2, min(7, c_max + 1)))
                rivals = _sample_rivals(gi, min(n_riv_want * 2 + 2, c_max))
            if not rivals:
                continue
            s1, e1 = all_groups[gi]
            sq = int(rng.integers(1, min(5, e1 - s1) + 1))
            q_r = _cap_scans(spec_rows[rng.choice(np.arange(s1, e1), size=sq, replace=False)], s_q_max)
            if not is_xp:
                q_r, _ = _maybe_mix_opp_q(gi, q_r)
            cands = [(q_r, _pick_ref_scans(g2, allow_mix_opp=not is_xp), str(group_key[g2]), 0.0, rk) for g2, rk in rivals]
            raw_neg_bags.append((len(raw_neg_bags), n_riv_want, is_xp, cands))

    neg_iso_hard_cands = 0
    neg_iso_tot_cands = 0
    if raw_neg_bags:
        # Fast pre-filter: check max n_matched using first q_scan x first 2 r_scans per candidate
        fq_parts, fr_parts, clens = [], [], []
        for _rid, _nw, _ixp, cands in raw_neg_bags:
            for q_r, r_r, _ck, _y, _k in cands:
                q_sub = q_r[:2]
                r_sub = r_r[:3]
                qa = np.repeat(q_sub, len(r_sub))
                rb = np.tile(r_sub, len(q_sub))
                fq_parts.append(qa)
                fr_parts.append(rb)
                clens.append(len(qa))
        all_nq = np.concatenate(fq_parts)
        all_nr = np.concatenate(fr_parts)
        npdf = pl.DataFrame({"q": all_nq, "r": all_nr})
        nuniq = npdf.unique().sort("q", "r").with_row_index("_pid")
        npids = npdf.join(nuniq, on=["q", "r"], how="left", validate="m:1")["_pid"].to_numpy()
        _, _, _, nu_nm = extract_scan_pair_features(
            nuniq["q"].to_numpy().astype(np.int64), nuniq["r"].to_numpy().astype(np.int64), store, store, t_max=1
        )
        all_nm = nu_nm[npids]

        hard_bags, easy_bags, mixed_easy = [], [], []
        p_cur = 0
        c_cur = 0
        for rid, nw, is_xp, cands in raw_neg_bags:
            hc, ec = [], []
            for cand in cands:
                plen = clens[c_cur]
                cm = int(all_nm[p_cur : p_cur + plen].max()) if plen > 0 else 0
                p_cur += plen
                c_cur += 1
                if cm >= 2 or cand[4] in (3, 6):
                    hc.append(cand)
                else:
                    ec.append(cand)
            if hc:
                hard_bags.append((rid, is_xp, hc[:nw]))
                if ec:
                    mixed_easy.append((rid, is_xp, ec[:nw]))
            elif ec:
                easy_bags.append((rid, is_xp, ec[:nw]))

        n_take_h = min(len(hard_bags), int(round(hard_neg_frac * n_q_neg_iso)))
        used_rids: set[int] = set()
        for idx in (rng.choice(len(hard_bags), size=n_take_h, replace=False) if n_take_h > 0 else []):
            rid, is_xp, bag = hard_bags[int(idx)]
            used_rids.add(rid)
            query_bags.append(bag)
            if is_xp:
                counts["neg_xpol_bags"] += 1
            neg_iso_hard_cands += len(bag)
            neg_iso_tot_cands += len(bag)
            for _qr, _rr, _ck, _y, rk in bag:
                _rec_neg(rk)

        avail_e = list(easy_bags) + [x for x in mixed_easy if x[0] not in used_rids]
        n_take_e = min(len(avail_e), n_q_neg_iso - n_take_h)
        for idx in (rng.choice(len(avail_e), size=n_take_e, replace=False) if n_take_e > 0 else []):
            _rid, is_xp, bag = avail_e[int(idx)]
            query_bags.append(bag)
            if is_xp:
                counts["neg_xpol_bags"] += 1
            neg_iso_tot_cands += len(bag)
            for _qr, _rr, _ck, _y, rk in bag:
                _rec_neg(rk)
    neg_flt_s = time.monotonic() - t_neg_flt

    # 4. SwapGuard unrelated-molecule foreign-spectrum controls
    for _ in range(n_q_neg_sg):
        gi = int(rng.integers(0, n_g))
        s1, e1 = all_groups[gi]
        sq = int(rng.integers(1, min(4, e1 - s1) + 1))
        q_r = _cap_scans(spec_rows[rng.choice(np.arange(s1, e1), size=sq, replace=False)], s_q_max)
        c_sg = int(rng.integers(1, 5))
        cands = []
        used_k = {int(group_key_id[gi])}
        for _c in range(c_sg):
            g2 = int(rng.integers(0, n_g))
            if int(group_key_id[g2]) in used_k:
                g2 = (g2 + 1) % n_g
            used_k.add(int(group_key_id[g2]))
            cands.append((q_r, _pick_ref_scans(g2), str(group_key[g2]), 0.0, -1))
            _rec_neg(-1)
        query_bags.append(cands)

    tot_neg_non_sg = counts["se_conf"] + counts["tan"] + counts["iso"]
    stats = {
        "fp_cov": round(fp_cov, 4),
        "fp_load_s": round(fp_s, 2),
        "tan_mine_s": round(mine_s, 2),
        "se_mine_s": round(se_mine_s, 2),
        "neg_flt_s": round(neg_flt_s, 2),
        "n_q_bags": len(query_bags),
        **counts,
        "hard_neg_share_of_iso": round(neg_iso_hard_cands / max(1, neg_iso_tot_cands), 4),
        "se_plus_tan_share_of_non_sg_neg": round((counts["se_conf"] + counts["tan"]) / max(1, tot_neg_non_sg), 4),
        "tan_median": round(float(np.median(tan_vals_all)), 3) if tan_vals_all else 0.0,
    }
    return query_bags, stats


class _GPUBagGraphDataset:
    """Compact GPU/pinned-CPU deduplicated scan + pair + bag-composite + graph dataset for fast RTX 5090 training."""

    def __init__(
        self,
        query_bags: list[list[tuple[np.ndarray, np.ndarray, str, float, int]]],
        store: SpectrumStore,
        mz_idf: np.ndarray,
        nl_idf: np.ndarray,
        key_to_smiles: dict[str, str],
        key_to_formula: dict[str, str],
        key_to_mass: dict[str, float],
        mol_store: MolStore | None,
        mol_cache_obj: object | None,
        device: torch.device,
        *,
        p_max: int = DEFAULT_P_MAX_V4,
        s_q_max: int = DEFAULT_S_Q_MAX,
        s_r_max: int = DEFAULT_S_R_MAX,
        c_max: int = 8,
        min_rel: float = 0.001,
        arch_version: int = 4,
        scan_peak_dim: int = SCAN_PEAK_DIM,
        gpu_resident_comp: bool = False,
    ) -> None:
        self.n_q = len(query_bags)
        self.c_max = c_max
        self.s_q_max = s_q_max
        self.s_r_max = s_r_max
        self.p_max = p_max
        self.device = device
        self.arch_version = int(arch_version)
        self.gpu_resident_comp = bool(gpu_resident_comp and device.type == "cuda")

        flat_q_scans: list[np.ndarray] = []
        flat_r_scans: list[np.ndarray] = []
        flat_keys: list[str] = []
        q_cand_idx = np.zeros((self.n_q, c_max), dtype=np.int32)
        q_cand_mask = np.zeros((self.n_q, c_max), dtype=np.bool_)
        q_y = np.zeros((self.n_q, c_max), dtype=np.float32)
        q_kind = np.zeros((self.n_q, c_max), dtype=np.int8)
        q_target = np.full(self.n_q, c_max, dtype=np.int64)

        cid = 0
        for qi, cands in enumerate(query_bags):
            k = min(len(cands), c_max)
            for ci in range(k):
                q_s, r_s, ck, y, kind = cands[ci]
                flat_q_scans.append(q_s[:s_q_max])
                flat_r_scans.append(r_s[:s_r_max])
                flat_keys.append(ck)
                q_cand_idx[qi, ci] = cid
                q_cand_mask[qi, ci] = True
                q_y[qi, ci] = y
                q_kind[qi, ci] = kind
                if y > 0.5:
                    q_target[qi] = ci
                cid += 1

        self.n_cands = cid

        # Build all cartesian pairs (q_s x r_s) per candidate
        all_qa_parts = []
        all_rb_parts = []
        cand_pair_off = np.zeros(self.n_cands + 1, dtype=np.int64)
        for i in range(self.n_cands):
            qs = flat_q_scans[i]
            rs = flat_r_scans[i]
            qa = np.repeat(qs, len(rs))
            rb = np.tile(rs, len(qs))
            all_qa_parts.append(qa)
            all_rb_parts.append(rb)
            cand_pair_off[i + 1] = cand_pair_off[i] + len(qa)
        all_qa = np.concatenate(all_qa_parts)
        all_rb = np.concatenate(all_rb_parts)

        pair_df = pl.DataFrame({"q": all_qa, "r": all_rb})
        uniq = pair_df.unique().sort("q", "r").with_row_index("_pid")
        raw_pids = pair_df.join(uniq, on=["q", "r"], how="left", validate="m:1")["_pid"].to_numpy().astype(np.int32)
        u_qa = uniq["q"].to_numpy().astype(np.int64)
        u_rb = uniq["r"].to_numpy().astype(np.int64)
        self.n_uniq_pairs = len(u_qa)

        # Deduplicate unique scans & extract v4/v6 features + scan_ctx
        u_scans = np.unique(np.concatenate([*flat_q_scans, *flat_r_scans]))
        self.n_uniq_scans = len(u_scans)
        s_feat, s_mz, s_nl, s_mask, s_ctx, s_pol, s_car, s_eff = extract_scans_v4(
            u_scans, store, mz_idf, nl_idf, p_max=p_max, min_rel=min_rel, scan_peak_dim=scan_peak_dim
        )
        qa_loc = np.searchsorted(u_scans, u_qa).astype(np.int32)
        rb_loc = np.searchsorted(u_scans, u_rb).astype(np.int32)

        # Extract 28 base pair_ctx + 6 (v4/v5) or 14 (v6) extra features
        _, _, pc28, nm = extract_scan_pair_features(u_qa, u_rb, store, store, t_max=1)
        dcar, hcar = compute_pair_carrier_deltas(u_qa, u_rb, store, store)
        if self.arch_version >= 6:
            extra_p = _compute_pair_v6_extra_kernel(
                qa_loc, rb_loc, dcar, hcar, s_mz, s_nl, s_feat, s_mask, s_ctx, s_mz, s_nl, s_feat, s_mask, s_ctx
            )
        else:
            extra_p = _compute_pair_idf_and_prec_extra_kernel(
                qa_loc, rb_loc, dcar, hcar, s_mz, s_nl, s_feat, s_mask, s_ctx, s_mz, s_nl, s_feat, s_mask, s_ctx
            )
        pc_full = np.concatenate([pc28, extra_p], axis=1)

        # Build zero-RDKit candidate MolGraphFragTable
        uniq_keys = list(dict.fromkeys(flat_keys))
        k_to_mi = {k: i for i, k in enumerate(uniq_keys)}
        cand_mol_idx = np.array([k_to_mi[k] for k in flat_keys], dtype=np.int32)
        forms = [key_to_formula.get(k, "") for k in uniq_keys]
        masses = np.array([key_to_mass.get(k, 0.0) for k in uniq_keys], dtype=np.float64)
        mol_rows: np.ndarray | None = None
        if mol_store is not None and mol_cache_obj is not None:
            sm_list = [key_to_smiles.get(k, "") for k in uniq_keys]
            valid_sm = list(dict.fromkeys(s for s in sm_list if s))
            if valid_sm:
                found = mol_cache_obj.found(pl.Series("smiles", valid_sm))
                if not found.is_empty():
                    s2r = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))
                    mol_rows = np.array([int(s2r.get(s, -1)) for s in sm_list], dtype=np.int64)
        mol_tbl: MolGraphFragTable = build_mol_graph_frag_table(
            forms, masses, mol_store=mol_store if mol_rows is not None else None, mol_rows=mol_rows
        )
        self.graph_cov = float(mol_tbl.has_graph.mean()) if len(mol_tbl.has_graph) else 0.0

        # Build per-candidate scan grid tables (Sq x Sr) + compat fracs
        cand_q_locs = np.zeros((self.n_cands, s_q_max), dtype=np.int32)
        cand_q_cnt = np.zeros(self.n_cands, dtype=np.int32)
        cand_r_locs = np.zeros((self.n_cands, s_r_max), dtype=np.int32)
        cand_r_cnt = np.zeros(self.n_cands, dtype=np.int32)
        cand_grid_pid = np.zeros((self.n_cands, s_q_max, s_r_max), dtype=np.int32)
        cand_grid_mask = np.zeros((self.n_cands, s_q_max, s_r_max), dtype=np.bool_)
        cand_has_pk = np.zeros(self.n_cands, dtype=np.bool_)
        cand_pol_mf = np.zeros(self.n_cands, dtype=np.float32)
        cand_add_mf = np.zeros(self.n_cands, dtype=np.float32)
        cand_ce_mf = np.zeros(self.n_cands, dtype=np.float32)
        cand_ex_gstat = np.zeros((self.n_cands, 6), dtype=np.float32) if self.arch_version >= 6 else None
        cand_ex_comp = np.zeros((self.n_cands, 3), dtype=np.float32) if self.arch_version >= 6 else None

        same_add_all = pc28[:, 21]
        same_pol_all = pc28[:, 22]
        ce_diff_all = pc28[:, 19]
        ce_known_all = pc28[:, 20]

        for i in range(self.n_cands):
            qs = flat_q_scans[i]
            rs = flat_r_scans[i]
            kq, kr = len(qs), len(rs)
            cand_q_locs[i, :kq] = np.searchsorted(u_scans, qs)
            cand_q_cnt[i] = kq
            cand_r_locs[i, :kr] = np.searchsorted(u_scans, rs)
            cand_r_cnt[i] = kr
            pids = raw_pids[cand_pair_off[i] : cand_pair_off[i + 1]]
            cand_grid_pid[i, :kq, :kr] = pids.reshape(kq, kr)
            cand_grid_mask[i, :kq, :kr] = True
            cand_has_pk[i] = bool(nm[pids].max() > 0)
            pmf, amf, cmf = compute_compat_match_fracs_v2(
                nm[pids], same_pol_all[pids], same_add_all[pids], ce_diff_all[pids], ce_known_all[pids]
            )
            cand_pol_mf[i] = pmf
            cand_add_mf[i] = amf
            cand_ce_mf[i] = cmf
            if cand_ex_gstat is not None and cand_ex_comp is not None and len(pids) > 0:
                ep_s = extra_p[pids]
                cand_ex_gstat[i, 0] = float(ep_s[:, 13].max())
                cand_ex_gstat[i, 1] = float(ep_s[:, 2].max())
                cand_ex_gstat[i, 2] = float(ep_s[:, 7].max())
                cand_ex_gstat[i, 3] = float(ep_s[:, 8].max())
                cand_ex_gstat[i, 4] = float(ep_s[:, 10].min())
                cand_ex_gstat[i, 5] = float(ep_s[:, 11].min())
                cand_ex_comp[i, 0] = cand_ex_gstat[i, 1]
                cand_ex_comp[i, 1] = cand_ex_gstat[i, 4]
                cand_ex_comp[i, 2] = cand_ex_gstat[i, 0]

        # Build bag-composite peaks + graph verification summary via Numba parallel kernel
        (
            qc_f, qc_mz, qc_me, qc_nl, qc_m,
            rc_f, rc_mz, rc_me, rc_nl, rc_m,
            verif_all,
        ) = build_cand_bag_composites_and_verif_kernel(
            cand_q_locs, cand_q_cnt, cand_r_locs, cand_r_cnt, cand_mol_idx,
            s_feat, s_mz, s_nl, s_mask, s_pol, s_car, s_eff,
            s_feat, s_mz, s_nl, s_mask, s_pol, s_car, s_eff,
            mol_tbl.exact_mass, mol_tbl.frag_off, mol_tbl.frag_mass, mol_tbl.frag_cuts, mol_tbl.has_graph,
            p_max,
        )

        # Keep scan & pair tables GPU-resident (~1.2 GB), and bag-composite peak arrays pinned CPU (~1.6 GB)
        # so VRAM stays lean (~5-7 GiB peak train VRAM) while DMA transfer is <0.3 ms/step!
        self.scan_feat = torch.from_numpy(s_feat.astype(np.float16)).to(device)
        self.scan_mz = torch.from_numpy(s_mz).to(device)
        self.scan_nl = torch.from_numpy(s_nl).to(device)
        self.scan_mask = torch.from_numpy(s_mask).to(device)
        self.scan_ctx = torch.from_numpy(s_ctx.astype(np.float16)).to(device)

        self.pair_qloc = torch.from_numpy(qa_loc).to(device)
        self.pair_rloc = torch.from_numpy(rb_loc).to(device)
        self.pair_ctx = torch.from_numpy(pc_full.astype(np.float16)).to(device)
        self.pair_dcar = torch.from_numpy(dcar).to(device)
        self.pair_hcar = torch.from_numpy(hcar).to(device)
        self.pair_same_pol = torch.from_numpy((same_pol_all > 0.5).astype(np.bool_)).to(device)
        self.pair_same_add = torch.from_numpy((same_add_all > 0.5).astype(np.bool_)).to(device)

        self.mol_feat = torch.from_numpy(mol_tbl.mol_feat.astype(np.float16)).to(device)
        self.cand_mol_idx = torch.from_numpy(cand_mol_idx).to(device)
        self.cand_q_locs = torch.from_numpy(cand_q_locs).to(device)
        self.cand_r_locs = torch.from_numpy(cand_r_locs).to(device)
        self.cand_grid_pid = torch.from_numpy(cand_grid_pid).to(device)
        self.cand_grid_mask = torch.from_numpy(cand_grid_mask).to(device)
        self.cand_has_pk = torch.from_numpy(cand_has_pk).to(device)
        self.cand_pol_mf = torch.from_numpy(cand_pol_mf).to(device)
        self.cand_add_mf = torch.from_numpy(cand_add_mf).to(device)
        self.cand_ce_mf = torch.from_numpy(cand_ce_mf).to(device)
        self.cand_verif = torch.from_numpy(verif_all.astype(np.float16)).to(device)
        self.cand_ex_gstat = (
            torch.from_numpy(cand_ex_gstat).to(device) if cand_ex_gstat is not None else None
        )
        self.cand_ex_comp = (
            torch.from_numpy(cand_ex_comp).to(device) if cand_ex_comp is not None else None
        )

        # Bag-composite peaks: GPU-resident in v6 (eliminates ALL CPU-GPU syncs & PCIe stalls!) or CPU in v4/v5
        comp_dev = device if self.gpu_resident_comp else torch.device("cpu")
        self.qc_f = torch.from_numpy(qc_f.astype(np.float16)).to(comp_dev)
        self.qc_mz = torch.from_numpy(qc_mz).to(comp_dev)
        self.qc_me = torch.from_numpy(qc_me).to(comp_dev)
        self.qc_nl = torch.from_numpy(qc_nl).to(comp_dev)
        self.qc_m = torch.from_numpy(qc_m).to(comp_dev)
        self.rc_f = torch.from_numpy(rc_f.astype(np.float16)).to(comp_dev)
        self.rc_mz = torch.from_numpy(rc_mz).to(comp_dev)
        self.rc_me = torch.from_numpy(rc_me).to(comp_dev)
        self.rc_nl = torch.from_numpy(rc_nl).to(comp_dev)
        self.rc_m = torch.from_numpy(rc_m).to(comp_dev)

        self.q_cand_idx = torch.from_numpy(q_cand_idx).to(device)
        self.q_cand_mask = torch.from_numpy(q_cand_mask).to(device)
        self.q_y = torch.from_numpy(q_y).to(device)
        self.q_kind = torch.from_numpy(q_kind).to(device)
        self.q_target = torch.from_numpy(q_target).to(device)

        self.q_cand_mask_np = q_cand_mask
        self.q_y_np = q_y
        self.q_kind_np = q_kind
        self.q_target_np = q_target


def _forward_query_batch_v4(
    model: C1BagGraphMatcher,
    enc_scans_fn,
    enc_pairs_fn,
    enc_comp_fn,
    ds: _GPUBagGraphDataset,
    q_idx: torch.Tensor,
    *,
    pool_grid_fn=None,
    ce_dropout_p: float = 0.0,
    graph_dropout_p: float = 0.0,
    int_jitter: float = 0.0,
    int_warp_p: float = 0.0,
    peak_dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched zero-sync forward over `B_q` query-bags with CE-dropout, graph-dropout, intensity warp & peak dropout."""
    bq = q_idx.shape[0]
    c_max = ds.c_max
    sq = ds.s_q_max
    sr = ds.s_r_max
    d = model.cfg.d_model
    dev = q_idx.device
    is_v6 = ds.arch_version >= 6

    c_idx = ds.q_cand_idx[q_idx]
    c_mask = ds.q_cand_mask[q_idx]
    y = ds.q_y[q_idx]
    kind = ds.q_kind[q_idx]
    target = ds.q_target[q_idx]

    valid_c = c_idx[c_mask].long()
    n_vc = valid_c.shape[0]
    g_pid = ds.cand_grid_pid[valid_c]     # (N_vc, Sq, Sr)
    g_mask = ds.cand_grid_mask[valid_c]   # (N_vc, Sq, Sr)
    q_locs_c = ds.cand_q_locs[valid_c]    # (N_vc, Sq)
    r_locs_c = ds.cand_r_locs[valid_c]    # (N_vc, Sr)

    flat_p = g_pid[g_mask].long()
    ql = ds.pair_qloc[flat_p].long()
    rl = ds.pair_rloc[flat_p].long()

    # Deduplicate unique scans within this batch with ZERO `.item()` host syncs!
    q_active_s = g_mask.any(dim=-1)
    r_active_s = g_mask.any(dim=-2)
    q_locs_flat = q_locs_c.reshape(-1).long()
    r_locs_flat = r_locs_c.reshape(-1).long()
    all_s = torch.cat([ql, rl, q_locs_flat, r_locs_flat], dim=0)
    u_scans, inv = torch.unique(all_s, return_inverse=True)
    n_vp = flat_p.shape[0]
    n_qf = n_vc * sq
    q_inv = inv[:n_vp]
    r_inv = inv[n_vp : 2 * n_vp]
    q_s_inv = inv[2 * n_vp : 2 * n_vp + n_qf].view(n_vc, sq)
    r_s_inv = inv[2 * n_vp + n_qf :].view(n_vc, sr)

    s_feat_b = ds.scan_feat[u_scans].float()
    s_mask_b = ds.scan_mask[u_scans]
    s_ctx_b = ds.scan_ctx[u_scans].float()
    p_ctx_b = ds.pair_ctx[flat_p].float()

    # Online training augmentations: 50% CE-dropout + realistic cross-instrument intensity warp + peak dropout
    if ce_dropout_p > 0.0:
        drop_s = (torch.rand(u_scans.shape[0], device=dev) < ce_dropout_p).unsqueeze(-1)
        s_ctx_b = s_ctx_b.clone()
        s_ctx_b[:, 7:9] = torch.where(drop_s, torch.zeros_like(s_ctx_b[:, 7:9]), s_ctx_b[:, 7:9])
        drop_p = (torch.rand(n_vp, device=dev) < ce_dropout_p).unsqueeze(-1)
        p_ctx_b = p_ctx_b.clone()
        p_ctx_b[:, 19:21] = torch.where(drop_p, torch.zeros_like(p_ctx_b[:, 19:21]), p_ctx_b[:, 19:21])
    if int_warp_p > 0.0:
        # Cross-instrument / cross-CE power-law intensity warp (v -> v^gamma, gamma in [0.55, 1.75]) + log-normal noise
        do_w = (torch.rand(s_feat_b.shape[0], 1, device=dev) < int_warp_p)
        gamma = 0.55 + 1.20 * torch.rand(s_feat_b.shape[0], 1, device=dev)
        noise = torch.exp(0.35 * torch.randn(s_feat_b.shape[0], s_feat_b.shape[1], device=dev)).clamp(0.35, 2.8)
        raw_rel = s_feat_b[:, :, 4].clamp_min(1e-5)
        warped = (raw_rel.pow(gamma) * noise) * s_mask_b.float()
        w_max = warped.max(dim=-1, keepdim=True).values.clamp_min(1e-5)
        warped_rel = (warped / w_max).clamp(0.0, 2.0)
        new_rel = torch.where(do_w, warped_rel, s_feat_b[:, :, 4])
        new_log = torch.log1p(100.0 * new_rel) / 4.61512051684126
        s_feat_b = s_feat_b.clone()
        s_feat_b[:, :, 3] = torch.where(do_w, new_log, s_feat_b[:, :, 3])
        s_feat_b[:, :, 4] = new_rel
        if s_feat_b.shape[-1] >= 14:
            is_frag = s_mask_b & (s_feat_b[:, :, 5] < 0.5)
            w_frag = new_rel * is_frag.float()
            l2_den = w_frag.sum(dim=-1, keepdim=True).clamp_min(1e-6).sqrt()
            s_feat_b[:, :, 10] = torch.where(
                do_w & is_frag, w_frag.clamp_min(0.0).sqrt() / l2_den, s_feat_b[:, :, 10]
            )
    elif int_jitter > 0.0:
        jit = (1.0 + int_jitter * torch.randn(s_feat_b.shape[0], s_feat_b.shape[1], 1, device=dev)).clamp(0.6, 1.4)
        s_feat_b = s_feat_b.clone()
        s_feat_b[:, :, 3:5] = (s_feat_b[:, :, 3:5] * jit).clamp(0.0, 2.0)
    if peak_dropout_p > 0.0:
        # Cross-instrument / sparse-peak augmentation: mask 30-70% of non-top-3 peaks in BOTH encode_scans & encode_scan_pairs!
        n_us, p_len = s_mask_b.shape
        if p_len > 4:
            do_drop = torch.rand(n_us, 1, device=dev) < peak_dropout_p
            drop_rate = 0.30 + 0.40 * torch.rand(n_us, 1, device=dev)
            pk_rand = torch.rand(n_us, p_len, device=dev)
            pos_idx = torch.arange(p_len, device=dev).unsqueeze(0)
            drop_pk = do_drop & (pos_idx >= 4) & (pk_rand < drop_rate)
            s_mask_b = s_mask_b & (~drop_pk)

    u_emb, u_z = enc_scans_fn(s_feat_b, s_mask_b, s_ctx_b)
    pe_flat, pl_flat = enc_pairs_fn(
        u_emb[q_inv],
        ds.scan_mz[ql],
        ds.scan_nl[ql],
        s_mask_b[q_inv],
        u_emb[r_inv],
        ds.scan_mz[rl],
        ds.scan_nl[rl],
        s_mask_b[r_inv],
        ds.pair_dcar[flat_p],
        ds.pair_hcar[flat_p],
        p_ctx_b,
    )

    # Scatter pair & scan embeddings into (N_vc, Sq, Sr, d) grid (zero host syncs!)
    g_emb = torch.zeros((n_vc, sq, sr, d), dtype=pe_flat.dtype, device=dev)
    g_log = torch.full((n_vc, sq, sr), ZERO_MATCH_FLOOR, dtype=pl_flat.dtype, device=dev)
    g_sp = torch.zeros((n_vc, sq, sr), dtype=torch.bool, device=dev)
    g_sa = torch.zeros((n_vc, sq, sr), dtype=torch.bool, device=dev)
    g_emb[g_mask] = pe_flat
    g_log[g_mask] = pl_flat
    g_sp[g_mask] = ds.pair_same_pol[flat_p]
    g_sa[g_mask] = ds.pair_same_add[flat_p]

    qz_g = u_z[q_s_inv] * q_active_s.unsqueeze(-1).to(u_z.dtype)
    rz_g = u_z[r_s_inv] * r_active_s.unsqueeze(-1).to(u_z.dtype)

    # Bag-composite + graph verification branch (Stage 1B; GPU-resident in v6 -> zero PCIe/CPU sync!)
    if ds.gpu_resident_comp:
        qcf = ds.qc_f[valid_c].float()
        qcmz = ds.qc_mz[valid_c]
        qcme = ds.qc_me[valid_c]
        qcnl = ds.qc_nl[valid_c]
        qcm = ds.qc_m[valid_c]
        rcf = ds.rc_f[valid_c].float()
        rcmz = ds.rc_mz[valid_c]
        rcme = ds.rc_me[valid_c]
        rcnl = ds.rc_nl[valid_c]
        rcm = ds.rc_m[valid_c]
    else:
        vc_cpu = valid_c.cpu()
        qcf = ds.qc_f[vc_cpu].to(dev, non_blocking=True).float()
        qcmz = ds.qc_mz[vc_cpu].to(dev, non_blocking=True)
        qcme = ds.qc_me[vc_cpu].to(dev, non_blocking=True)
        qcnl = ds.qc_nl[vc_cpu].to(dev, non_blocking=True)
        qcm = ds.qc_m[vc_cpu].to(dev, non_blocking=True)
        rcf = ds.rc_f[vc_cpu].to(dev, non_blocking=True).float()
        rcmz = ds.rc_mz[vc_cpu].to(dev, non_blocking=True)
        rcme = ds.rc_me[vc_cpu].to(dev, non_blocking=True)
        rcnl = ds.rc_nl[vc_cpu].to(dev, non_blocking=True)
        rcm = ds.rc_m[vc_cpu].to(dev, non_blocking=True)
    mol_f = ds.mol_feat[ds.cand_mol_idx[valid_c].long()].float()
    verif_f = ds.cand_verif[valid_c].float()

    if graph_dropout_p > 0.0:
        drop_g = torch.rand(n_vc, device=dev) < graph_dropout_p
        dg_1 = drop_g.unsqueeze(-1)
        dg_2 = drop_g.view(n_vc, 1, 1)
        g_off = qcf.shape[-1] - 5
        qcf = qcf.clone()
        rcf = rcf.clone()
        mol_f = mol_f.clone()
        verif_f = verif_f.clone()
        qcf[:, :, g_off:] = torch.where(dg_2, torch.zeros_like(qcf[:, :, g_off:]), qcf[:, :, g_off:])
        rcf[:, :, g_off:] = torch.where(dg_2, torch.zeros_like(rcf[:, :, g_off:]), rcf[:, :, g_off:])
        mol_f[:, 17:24] = torch.where(dg_1, torch.zeros_like(mol_f[:, 17:24]), mol_f[:, 17:24])
        verif_f[:, 0:10] = torch.where(dg_1, torch.zeros_like(verif_f[:, 0:10]), verif_f[:, 0:10])
        verif_f[:, 13:14] = torch.where(dg_1, torch.zeros_like(verif_f[:, 13:14]), verif_f[:, 13:14])

    cb_e, cb_l, gm_e = enc_comp_fn(qcf, qcmz, qcme, qcnl, qcm, rcf, rcmz, rcme, rcnl, rcm, mol_f, verif_f)

    # 2D Axial Scan-Grid Transformer + Bag-Composite Fusion (Stage 2)
    ex_gs = ds.cand_ex_gstat[valid_c] if (is_v6 and ds.cand_ex_gstat is not None) else None
    grid_fn = pool_grid_fn if pool_grid_fn is not None else model.pool_scan_grid
    ce_v, ml_v, mpl_v = grid_fn(
        g_emb, g_log, g_mask, qz_g, rz_g, g_sp, g_sa,
        cb_e, cb_l, gm_e,
        ds.cand_pol_mf[valid_c], ds.cand_add_mf[valid_c], ds.cand_ce_mf[valid_c],
        ds.cand_has_pk[valid_c],
        extra_grid_stats=ex_gs,
    )

    # Within-bag competitive set self-attention (Stage 3)
    ce_q = torch.zeros((bq, c_max, d), dtype=ce_v.dtype, device=dev)
    ml_q = torch.full((bq, c_max), ZERO_MATCH_FLOOR, dtype=ml_v.dtype, device=dev)
    mpl_q = torch.full((bq, c_max), ZERO_MATCH_FLOOR, dtype=mpl_v.dtype, device=dev)
    cbl_q = torch.full((bq, c_max), ZERO_MATCH_FLOOR, dtype=cb_l.dtype, device=dev)
    g1_q = torch.zeros((bq, c_max), dtype=verif_f.dtype, device=dev)
    hpk_q = torch.zeros((bq, c_max), dtype=torch.bool, device=dev)
    ce_q[c_mask] = ce_v
    ml_q[c_mask] = ml_v
    mpl_q[c_mask] = mpl_v
    cbl_q[c_mask] = cb_l
    g1_q[c_mask] = verif_f[:, 0]
    hpk_q[c_mask] = ds.cand_has_pk[valid_c]

    exc_q = None
    if is_v6 and ds.cand_ex_comp is not None:
        exc_q = torch.zeros((bq, c_max, 3), dtype=verif_f.dtype, device=dev)
        exc_q[c_mask] = ds.cand_ex_comp[valid_c].to(verif_f.dtype)

    comp_q = model.compete_query_bags(
        ce_q, ml_q, mpl_q, cbl_q, g1_q, c_mask, has_any_peak_match=hpk_q, extra_comp_feats=exc_q
    )
    return comp_q, ml_q, mpl_q, cbl_q, c_mask, y, kind, target


@torch.no_grad()
def _predict_val_v4(model: C1BagGraphMatcher, ds: _GPUBagGraphDataset, batch_size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    comp_all = np.full((ds.n_q, ds.c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
    marg_all = np.full((ds.n_q, ds.c_max), ZERO_MATCH_FLOOR, dtype=np.float32)
    amp = ds.device.type == "cuda"
    for i0 in range(0, ds.n_q, batch_size):
        i1 = min(i0 + batch_size, ds.n_q)
        q_idx = torch.arange(i0, i1, device=ds.device, dtype=torch.long)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            comp_q, ml_q, _, _, _, _, _, _ = _forward_query_batch_v4(
                model, model.encode_scans, model.encode_scan_pairs, model.encode_bag_composite, ds, q_idx
            )
        comp_all[i0:i1] = comp_q.float().cpu().numpy()
        marg_all[i0:i1] = ml_q.float().cpu().numpy()
    return comp_all, marg_all


def _eval_val_v4(model: C1BagGraphMatcher, ds: _GPUBagGraphDataset, batch_size: int = 96) -> dict:
    comp_q, marg_q = _predict_val_v4(model, ds, batch_size=batch_size)
    m = ds.q_cand_mask_np
    logits = comp_q[m]
    marg_l = marg_q[m]
    y = ds.q_y_np[m]
    kinds = ds.q_kind_np[m]

    auroc = float(roc_auc_score(y, logits))
    ap = float(average_precision_score(y, logits))
    marg_auroc = float(roc_auc_score(y, marg_l))

    pos_l = logits[y > 0.5]
    xadd_l = logits[kinds == 4]
    xpol_l = logits[kinds == 5]
    neg_l = logits[y < 0.5]
    se_l = logits[kinds == 6]
    tan_l = logits[kinds == 3]
    hard_l = logits[kinds == 0]
    sg_l = logits[kinds == -1]

    def _sub_auc(pl_s: np.ndarray) -> float:
        if len(pl_s) == 0 or len(neg_l) == 0:
            return 0.0
        return float(roc_auc_score(np.concatenate([np.ones(len(pl_s)), np.zeros(len(neg_l))]), np.concatenate([pl_s, neg_l])))

    tau_sg = float(np.quantile(sg_l, 0.999)) if len(sg_l) else 0.0
    tau_se = float(np.quantile(se_l, 0.995)) if len(se_l) else 0.0
    tau_tan = float(np.quantile(tan_l, 0.995)) if len(tan_l) else 0.0
    tau_hard = float(np.quantile(hard_l, 0.995)) if len(hard_l) else 0.0
    tau_cal = max(0.0, tau_sg, tau_se, tau_tan, tau_hard)

    multi_pos = (ds.q_target_np < ds.c_max) & (ds.q_cand_mask_np.sum(axis=1) >= 2)
    qbag_top1_comp = 0.0
    if multi_pos.any():
        sub_c = np.where(ds.q_cand_mask_np[multi_pos], comp_q[multi_pos], -1e9)
        qbag_top1_comp = float((sub_c.argmax(axis=1) == ds.q_target_np[multi_pos]).mean())

    return {
        "auroc": round(auroc, 5),
        "ap": round(ap, 5),
        "marg_auroc": round(marg_auroc, 5),
        "xadd_auroc": round(_sub_auc(xadd_l), 5),
        "xpol_auroc": round(_sub_auc(xpol_l), 5),
        "qbag_top1_comp": round(qbag_top1_comp, 5),
        "tau_cal": round(tau_cal, 3),
        "tpr_at_cal": round(float((pos_l > tau_cal).mean()), 4),
        "se_fp_at_cal": round(float((se_l > tau_cal).mean()), 4) if len(se_l) else 0.0,
        "tan_fp_at_cal": round(float((tan_l > tau_cal).mean()), 4) if len(tan_l) else 0.0,
        "sg_fp_at_cal": round(float((sg_l > tau_cal).mean()), 5) if len(sg_l) else 0.0,
    }


def _build_calib_compatible_pairs(
    val_groups: pl.DataFrame,
    clean_ref_df: pl.DataFrame,
    store: SpectrumStore,
    components: np.ndarray,
    absent_keys: set[str],
    *,
    precursor_da: float,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, dict[int, str]]:
    """Build live-parity calibration pairs using the EXACT shared `filter_compatible_precursor_pairs` rule.

    Preserves same-adduct dimers/multimers (where monomer neutral mass is NaN) identically to
    `serve_c1_matcher.build_live_c1_pairs` by indexing BOTH neutral-mass AND per-adduct precursor m/z
    and filtering candidate pairs through `filter_compatible_precursor_pairs`.
    """
    empty_schema = {
        "bag_id": pl.Int64,
        "row": pl.Int64,
        "key": pl.String,
        "query_row": pl.Int64,
        "lib_row": pl.Int64,
    }
    ad_names = list(store.adducts.names)
    car_tbl, _ = build_adduct_carrier_table(ad_names)
    ad_all_st = np.asarray(store.adduct_id, dtype=np.int64)
    pmz_all_st = np.asarray(store.precursor_mz, dtype=np.float64)

    ref_rows_all = clean_ref_df["spec_row"].to_numpy().astype(np.int64)
    ref_keys_all = clean_ref_df["key"].to_numpy()
    ref_libs_all = clean_ref_df["lib_canon"].to_numpy()
    ref_precs = pmz_all_st[ref_rows_all]
    ref_ads = ad_all_st[ref_rows_all]
    ref_valid = (ref_ads >= 0) & (ref_ads < len(ad_names)) & np.isfinite(ref_precs) & (ref_precs > 0.0)
    ref_rows_all = ref_rows_all[ref_valid]
    ref_keys_all = ref_keys_all[ref_valid]
    ref_libs_all = ref_libs_all[ref_valid]
    ref_precs = ref_precs[ref_valid]
    ref_ads = ref_ads[ref_valid]
    ref_comps = components[ref_rows_all]
    ref_car = np.where(ref_ads < len(car_tbl), car_tbl[np.minimum(ref_ads, len(car_tbl) - 1)], np.nan)
    ref_neu = ref_precs - ref_car

    # Index 1: finite monomer neutral mass (for cross-adduct + same-adduct neutral matching)
    neu_mask = np.isfinite(ref_neu)
    neu_idx = np.flatnonzero(neu_mask)
    neu_ord = neu_idx[np.argsort(ref_neu[neu_idx])]
    ref_neu_sorted = ref_neu[neu_ord]

    # Index 2: per-adduct precursor_mz (handles same-adduct dimers/multimers where neutral mass is NaN!)
    by_ad_idx: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ad_i in np.unique(ref_ads).tolist():
        loc = np.flatnonzero(ref_ads == ad_i)
        o_p = loc[np.argsort(ref_precs[loc])]
        by_ad_idx[int(ad_i)] = (o_p, ref_precs[o_p])

    raw_rows: list[tuple[int, str, int, int, str, str, float, float, float, float]] = []
    truth_by_bag: dict[int, str] = {}
    bag_id = 0
    for q_key, q_lib, q_sps in val_groups.iter_rows():
        q_sps_arr = np.unique(np.asarray(q_sps, dtype=np.int64))
        q_ads = ad_all_st[q_sps_arr]
        q_precs = pmz_all_st[q_sps_arr]
        q_ok = (q_ads >= 0) & (q_ads < len(ad_names)) & np.isfinite(q_precs) & (q_precs > 0.0)
        q_sps_arr = q_sps_arr[q_ok]
        q_ads = q_ads[q_ok]
        q_precs = q_precs[q_ok]
        if len(q_sps_arr) == 0:
            continue
        q_car = np.where(q_ads < len(car_tbl), car_tbl[np.minimum(q_ads, len(car_tbl) - 1)], np.nan)
        q_neu = q_precs - q_car

        # Gather union of candidate reference positions from BOTH per-scan neutral-mass AND same-adduct precursor windows
        cand_pos_set: set[int] = set()
        fin_q_neu = q_neu[np.isfinite(q_neu)]
        if len(fin_q_neu) > 0 and len(ref_neu_sorted) > 0:
            for qnm in fin_q_neu.tolist():
                lo = int(np.searchsorted(ref_neu_sorted, float(qnm) - precursor_da, side="left"))
                hi = int(np.searchsorted(ref_neu_sorted, float(qnm) + precursor_da, side="right"))
                if hi > lo:
                    cand_pos_set.update(int(x) for x in neu_ord[lo:hi].tolist())
        for qi_loc in range(len(q_sps_arr)):
            qa_i = int(q_ads[qi_loc])
            qp_v = float(q_precs[qi_loc])
            ad_entry = by_ad_idx.get(qa_i)
            if ad_entry is not None:
                o_p, p_sorted = ad_entry
                lo_p = int(np.searchsorted(p_sorted, qp_v - precursor_da, side="left"))
                hi_p = int(np.searchsorted(p_sorted, qp_v + precursor_da, side="right"))
                if hi_p > lo_p:
                    cand_pos_set.update(int(x) for x in o_p[lo_p:hi_p].tolist())
        if not cand_pos_set:
            continue

        q_comps = set(components[q_sps_arr].tolist())
        is_abs = str(q_key) in absent_keys
        by_k_pos: dict[str, list[int]] = {}
        for pos in sorted(cand_pos_set):
            rk = str(ref_keys_all[pos])
            if is_abs and rk == str(q_key):
                continue
            if str(ref_libs_all[pos]) == str(q_lib):
                continue
            if int(ref_comps[pos]) in q_comps:
                continue
            by_k_pos.setdefault(rk, []).append(pos)
        if not by_k_pos:
            continue

        bag_id += 1
        truth_by_bag[bag_id] = "" if is_abs else str(q_key)
        for ck, pos_list in by_k_pos.items():
            for pos in pos_list:
                rr = int(ref_rows_all[pos])
                r_ad_s = ad_names[int(ref_ads[pos])]
                r_pr = float(ref_precs[pos])
                r_nm = float(ref_neu[pos])
                for qi_loc in range(len(q_sps_arr)):
                    raw_rows.append(
                        (
                            bag_id,
                            ck,
                            int(q_sps_arr[qi_loc]),
                            rr,
                            ad_names[int(q_ads[qi_loc])],
                            r_ad_s,
                            float(q_precs[qi_loc]),
                            r_pr,
                            float(q_neu[qi_loc]),
                            r_nm,
                        )
                    )

    if not raw_rows:
        return pl.DataFrame(schema=empty_schema), truth_by_bag

    raw_df = pl.DataFrame(
        raw_rows,
        schema={
            "bag_id": pl.Int64,
            "key": pl.String,
            "query_row": pl.Int64,
            "lib_row": pl.Int64,
            "q_adduct": pl.String,
            "r_adduct": pl.String,
            "q_prec": pl.Float64,
            "r_prec": pl.Float64,
            "q_neu": pl.Float64,
            "r_neu": pl.Float64,
        },
        orient="row",
    )
    filt = filter_compatible_precursor_pairs(raw_df, precursor_da=precursor_da)
    if filt.is_empty():
        return pl.DataFrame(schema=empty_schema), truth_by_bag

    # Apply the 35-key cap AFTER compatibility filtering so incompatible rivals can never evict compatible keys
    keep_pairs: list[tuple[int, str]] = []
    for (bid,), grp in filt.select("bag_id", "key").unique().sort(["bag_id", "key"]).group_by(["bag_id"], maintain_order=True):
        bid_i = int(bid)
        ks = grp["key"].to_list()
        if len(ks) > 35:
            t_key = truth_by_bag.get(bid_i, "")
            has_t = bool(t_key) and (t_key in ks)
            others = [k for k in ks if k != t_key]
            pick_o = rng.choice(others, size=34 if has_t else 35, replace=False).tolist()
            ks = ([t_key] + pick_o) if has_t else pick_o
        for k in ks:
            keep_pairs.append((bid_i, str(k)))

    key_rows = (
        pl.DataFrame(keep_pairs, schema={"bag_id": pl.Int64, "key": pl.String}, orient="row")
        .sort(["bag_id", "key"])
        .with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
    )
    cal_pairs = (
        filt.select("bag_id", "key", "query_row", "lib_row")
        .unique()
        .join(key_rows, on=["bag_id", "key"], how="inner")
        .select("bag_id", "row", "key", "query_row", "lib_row")
    )
    return cal_pairs, truth_by_bag


def _fit_live_parity_calibration_v4(
    model: C1BagGraphMatcher,
    val_df: pl.DataFrame,
    fit_df: pl.DataFrame,
    store: SpectrumStore,
    open_structs: pl.DataFrame,
    components: np.ndarray,
    mol_store: MolStore | None,
    mol_cache_obj: object | None,
    device: torch.device,
    *,
    precursor_da: float = 0.02,
    seed: int = 20261205,
) -> dict:
    """Fit 2-param Platt/temperature calibration on LIVE-PARITY V4+H2-clean `selection-scans` vs full 311k clean library."""
    rng = np.random.default_rng(seed)
    val_groups = (
        val_df.group_by(["key", "lib_canon"])
        .agg(pl.col("spec_row").cast(pl.Int64).alias("spectra"))
        .sort(["key", "lib_canon"])
    )
    all_val_keys = sorted(val_df["key"].unique().to_list())
    rng.shuffle(all_val_keys)
    n_absent = len(all_val_keys) // 2
    absent_keys = set(all_val_keys[:n_absent])

    clean_ref_df = pl.concat([fit_df, val_df], how="vertical")
    ref_scan_set = set(clean_ref_df["spec_row"].to_list())
    ref_keys_allowed = set(clean_ref_df["key"].unique().to_list())

    cal_pairs, truth_by_bag = _build_calib_compatible_pairs(
        val_groups,
        clean_ref_df,
        store,
        components,
        absent_keys,
        precursor_da=precursor_da,
        rng=rng,
    )
    if cal_pairs.is_empty():
        return {"cal_temp": 1.0, "cal_bias": 0.0, "pre_ece": 0.0, "post_ece": 0.0, "n_cal_cands": 0}
    # Temporarily reset cal buffers while scoring raw logits
    with torch.no_grad():
        model.cal_temp.fill_(1.0)
        model.cal_bias.fill_(0.0)
    cal_df = score_candidate_pairs_bag_graph(
        cal_pairs, store, store, model, device,
        ref_structures=open_structs, mol_store=mol_store, mol_cache_obj=mol_cache_obj, use_fp16=True,
    )
    truth_df = pl.DataFrame(
        {"bag_id": list(truth_by_bag.keys()), "truth_key": list(truth_by_bag.values())},
        schema={"bag_id": pl.Int64, "truth_key": pl.String},
    )
    cal_df = cal_df.join(truth_df, on="bag_id", how="left").with_columns(
        (pl.col("key") == pl.col("truth_key")).alias("is_true")
    )
    logits_np = cal_df["c1_logit"].to_numpy().astype(np.float32)
    y_np = cal_df["is_true"].to_numpy().astype(np.float32)
    valid = logits_np > (ZERO_MATCH_FLOOR + 1e-3)

    raw_probs = np.where(valid, 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0))), 0.0)
    pre_ece = _compute_ece(raw_probs, y_np)
    l_t = torch.from_numpy(logits_np[valid]).float()
    y_t = torch.from_numpy(y_np[valid]).float()
    pre_nll = float(F.binary_cross_entropy_with_logits(l_t, y_t).item())

    log_temp = torch.nn.Parameter(torch.tensor(0.0))
    bias = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([log_temp, bias], lr=0.05)
    for _ in range(500):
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
        "mode": "live_parity_v4h2clean_selection",
        "n_cal_bags": int(len(truth_by_bag)),
        "n_cal_cands": int(cal_df.height),
        "n_cal_pos": int(y_np.sum()),
        "cal_pos_rate": round(float(y_np.mean()), 4),
        "cal_temp": round(cal_temp, 4),
        "cal_bias": round(cal_bias, 4),
        "pre_nll": round(pre_nll, 5),
        "post_nll": round(post_nll, 5),
        "pre_ece": round(pre_ece, 5),
        "post_ece": round(post_ece, 5),
        "n_ref_scans_used": len(ref_scan_set),
        "n_ref_keys_used": len(ref_keys_allowed),
    }


def _zero_ce_store_clone(store: SpectrumStore, tmp_dir: Path) -> SpectrumStore:
    """Create a lightweight symlinked SpectrumStore view with all CEs set to NaN (for 0%-CE parity eval)."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for item in store.path.iterdir():
        dst = tmp_dir / item.name
        if item.name == "ce.npy":
            continue
        if not dst.exists():
            dst.symlink_to(item.resolve())
    ce_arr = np.load(store.path / "ce.npy", mmap_mode="r")
    np.save(tmp_dir / "ce.npy", np.full(ce_arr.shape, np.nan, dtype=ce_arr.dtype))
    return SpectrumStore(tmp_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/c1_bag_graph_v4_20261205")
    ap.add_argument("--ckpt-dir", type=Path, default=RUNS / "c1_matcher/bag_graph_v4")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=9.0e-4)
    ap.add_argument("--n-q-pos-multi", type=int, default=32000)
    ap.add_argument("--n-q-pos-solo", type=int, default=10000)
    ap.add_argument("--n-q-neg-iso", type=int, default=26000)
    ap.add_argument("--n-q-neg-sg", type=int, default=6000)
    ap.add_argument("--hard-neg-frac", type=float, default=0.87)
    ap.add_argument("--ce-dropout", type=float, default=0.50)
    ap.add_argument("--graph-dropout", type=float, default=0.15)
    ap.add_argument("--peak-dropout", type=float, default=0.0)
    ap.add_argument("--v5-mode", action="store_true")
    ap.add_argument("--v6-mode", action="store_true")
    ap.add_argument("--precursor-da", type=float, default=0.02)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--eval-only-ckpt", type=Path, default=None)
    ap.add_argument("--recalibrate-live-parity", action="store_true")
    ap.add_argument("--seed", type=int, default=20261205)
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

    use_v5_or_v6 = bool(args.v5_mode or args.v6_mode)
    eff_prec_da = 0.05 if use_v5_or_v6 else args.precursor_da
    print(
        f"[C1BagGraphMatcher {'v6' if args.v6_mode else ('v5' if args.v5_mode else 'v4')}] device={device} "
        f"threads={n_threads} epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
        f"hard_neg={args.hard_neg_frac} ce_drop={args.ce_dropout} g_drop={args.graph_dropout}",
        flush=True,
    )

    # 1. Load airtight V4 + blind opaque H2 zero-exposure library_open_v2 pools
    (
        lib_store,
        store,
        open_structs,
        fit_df,
        val_df,
        base_components,
        components,
        _fit_blocked,
        eval_blocked,
        h2_blocked_keys,
        key_to_smiles,
        key_to_formula,
        key_to_mass,
        prov,
    ) = _load_v4_h2_clean_library_open_v2(allow_inferred_high_res=use_v5_or_v6)
    n_lib_base = len(lib_store.meta)
    print(f"[provenance] {prov}", flush=True)

    mc_obj = mol_cache()
    ms_obj = MolStore(mc_obj)
    morgan_root = check_unsealed(DATA / "cache/rdkit-2026.03.3/morgan2-2048")
    se_v3_dir = check_unsealed(DATA / "cache/specembed_ann_v3_library_open_v2")

    cfg = C1BagGraphConfig.v6() if args.v6_mode else C1BagGraphConfig()
    train_s = 0.0
    data_s = 0.0
    train_peak_gib = 0.0
    tr_stats: dict = {}
    va_stats: dict = {}
    best_val: dict = {}
    cal_info: dict = {}

    if args.eval_only_ckpt is not None:
        ck_raw = torch.load(check_unsealed(args.eval_only_ckpt), map_location="cpu", weights_only=False)
        ema, _ = load_c1_matcher_checkpoint(args.eval_only_ckpt, device)
        assert isinstance(ema, C1BagGraphMatcher)
        n_params = sum(p.numel() for p in ema.parameters())
        ckpt_path = args.eval_only_ckpt
        best_val = ck_raw.get("val_metrics", {})
        cal_info = ck_raw.get("calibration", {})
        if args.recalibrate_live_parity:
            cal_info = _fit_live_parity_calibration_v4(
                ema, val_df, fit_df, store, open_structs, components, ms_obj, mc_obj, device,
                precursor_da=eff_prec_da,
                seed=args.seed,
            )
            ck_raw["state_dict"] = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
            ck_raw["calibration"] = cal_info
            if "train_provenance" not in ck_raw and "provenance" in ck_raw:
                ck_raw["train_provenance"] = ck_raw["provenance"]
            ck_raw["calib_provenance"] = prov
            torch.save(ck_raw, ckpt_path)
            print(f"[recalibrate] updated {ckpt_path} | cal={cal_info}", flush=True)
    else:
        # 2. Compute empirical peak & NL IDF strictly on V4+H2-clean fit_df
        t_data = time.monotonic()
        mz_idf, nl_idf = compute_empirical_peak_idf(
            fit_df["spec_row"].to_numpy().astype(np.int64),
            fit_df["mol_id"].to_numpy().astype(np.int64),
            store,
        )
        print(
            f"[idf] built in {time.monotonic()-t_data:.2f}s | mz_idf median={float(np.median(mz_idf)):.3f} "
            f"nl_idf median={float(np.median(nl_idf)):.3f}",
            flush=True,
        )

        # 3. Sample competitive multi-scan query bags with SpecEmbed-v3 + Tan>=0.70 hard negatives
        tr_scale = 0.05 if args.profile_only else 1.0
        va_scale = 0.15 if args.profile_only else 1.0
        tr_qbags, tr_stats = _sample_query_bags_v4(
            fit_df, store, components, key_to_smiles, key_to_formula, morgan_root, se_v3_dir,
            n_q_pos_multi=max(200, int(args.n_q_pos_multi * tr_scale)),
            n_q_pos_solo=max(100, int(args.n_q_pos_solo * tr_scale)),
            n_q_neg_iso=max(200, int(args.n_q_neg_iso * tr_scale)),
            n_q_neg_sg=max(100, int(args.n_q_neg_sg * tr_scale)),
            s_q_max=cfg.s_q_max,
            s_r_max=cfg.s_r_max,
            hard_neg_frac=args.hard_neg_frac,
            seed=args.seed,
        )
        va_qbags, va_stats = _sample_query_bags_v4(
            val_df, store, components, key_to_smiles, key_to_formula, morgan_root, se_v3_dir,
            n_q_pos_multi=max(150, int(1200 * va_scale)),
            n_q_pos_solo=max(50, int(400 * va_scale)),
            n_q_neg_iso=max(300, int(2600 * va_scale)),
            n_q_neg_sg=max(100, int(800 * va_scale)),
            s_q_max=cfg.s_q_max,
            s_r_max=cfg.s_r_max,
            hard_neg_frac=args.hard_neg_frac,
            seed=args.seed + 1,
        )

        tr_ds = _GPUBagGraphDataset(
            tr_qbags, store, mz_idf, nl_idf, key_to_smiles, key_to_formula, key_to_mass, ms_obj, mc_obj, device,
            p_max=cfg.p_max, s_q_max=cfg.s_q_max, s_r_max=cfg.s_r_max,
            arch_version=cfg.arch_version, scan_peak_dim=cfg.scan_peak_dim,
            gpu_resident_comp=bool(args.v6_mode),
        )
        va_ds = _GPUBagGraphDataset(
            va_qbags, store, mz_idf, nl_idf, key_to_smiles, key_to_formula, key_to_mass, ms_obj, mc_obj, device,
            p_max=cfg.p_max, s_q_max=cfg.s_q_max, s_r_max=cfg.s_r_max,
            arch_version=cfg.arch_version, scan_peak_dim=cfg.scan_peak_dim,
            gpu_resident_comp=bool(args.v6_mode),
        )
        del tr_qbags, va_qbags
        gc.collect()
        data_s = time.monotonic() - t_data
        print(
            f"[data] built in {data_s:.1f}s | train={tr_ds.n_q:,} q-bags ({tr_ds.n_cands:,} cands, "
            f"{tr_ds.n_uniq_pairs:,} pairs, {tr_ds.n_uniq_scans:,} scans, gcov={tr_ds.graph_cov:.3f}) {tr_stats} | "
            f"val={va_ds.n_q:,} q-bags ({va_ds.n_cands:,} cands, gcov={va_ds.graph_cov:.3f})",
            flush=True,
        )

        # 4. Build model, compile heavy blocks, train with BF16 + EMA
        model = C1BagGraphMatcher(cfg).to(device)
        model.set_idf_tables(mz_idf, nl_idf)
        ema = copy.deepcopy(model).eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] C1BagGraphMatcher n_params={n_params:,}", flush=True)

        if device.type == "cuda" and not args.no_compile:
            enc_scans_fn = torch.compile(model.encode_scans, dynamic=True)
            enc_pairs_fn = torch.compile(model.encode_scan_pairs, dynamic=True)
            enc_comp_fn = torch.compile(model.encode_bag_composite, dynamic=True)
            pool_grid_fn = torch.compile(model.pool_scan_grid, dynamic=True) if args.v6_mode else None
        else:
            enc_scans_fn = model.encode_scans
            enc_pairs_fn = model.encode_scan_pairs
            enc_comp_fn = model.encode_bag_composite
            pool_grid_fn = None

        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=1e-2, fused=(device.type == "cuda")
        )
        steps_per_ep = max(1, (tr_ds.n_q + args.batch_size - 1) // args.batch_size)
        n_epochs = 1 if args.profile_only else args.epochs
        total_steps = n_epochs * steps_per_ep
        warmup_steps = min(300, max(10, total_steps // 10))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
        best_score = -1.0
        best_state = None
        amp = device.type == "cuda"

        t_tr = time.monotonic()
        for ep in range(1, n_epochs + 1):
            t_ep = time.monotonic()
            model.train()
            perm = torch.randperm(tr_ds.n_q, device=device)
            loss_accum = torch.zeros((), device=device)
            n_steps = 0
            step_times: list[float] = []

            for i0 in range(0, tr_ds.n_q, args.batch_size):
                ts = time.monotonic()
                q_idx = perm[i0 : i0 + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                    comp_q, ml_q, mpl_q, cbl_q, c_mask, y, kind, target = _forward_query_batch_v4(
                        model, enc_scans_fn, enc_pairs_fn, enc_comp_fn, tr_ds, q_idx,
                        pool_grid_fn=pool_grid_fn,
                        ce_dropout_p=args.ce_dropout,
                        graph_dropout_p=args.graph_dropout,
                        int_jitter=0.15 if args.v5_mode else 0.12,
                        int_warp_p=0.50 if args.v6_mode else 0.0,
                        peak_dropout_p=(0.25 if (use_v5_or_v6 and args.peak_dropout <= 0.0) else args.peak_dropout),
                    )
                    c_comp = comp_q[c_mask]
                    c_marg = ml_q[c_mask]
                    c_mpl = mpl_q[c_mask]
                    c_cbl = cbl_q[c_mask]
                    c_y = y[c_mask]
                    c_k = kind[c_mask]

                    if args.v6_mode:
                        fp_w = torch.where(
                            c_k == 6,
                            torch.full_like(c_comp, 1.65),
                            torch.where(
                                c_k == 3,
                                torch.full_like(c_comp, 1.50),
                                torch.where(c_k == -1, torch.full_like(c_comp, 2.50), torch.full_like(c_comp, 0.85)),
                            ),
                        )
                        loss_comp = (
                            F.binary_cross_entropy_with_logits(c_comp, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_comp + 0.45).pow(2)
                            + 0.35 * c_y * F.relu(1.00 - c_comp).pow(2)
                        ).mean()
                        loss_marg = (
                            F.binary_cross_entropy_with_logits(c_marg, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_marg + 0.45).pow(2)
                            + 0.35 * c_y * F.relu(1.00 - c_marg).pow(2)
                        ).mean()
                        loss_cbag = (
                            F.binary_cross_entropy_with_logits(c_cbl, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_cbl + 0.45).pow(2)
                            + 0.25 * c_y * F.relu(1.00 - c_cbl).pow(2)
                        ).mean()
                    elif args.v5_mode:
                        fp_w = torch.where(
                            c_k == 6,
                            torch.full_like(c_comp, 1.45),
                            torch.where(
                                c_k == 3,
                                torch.full_like(c_comp, 1.25),
                                torch.where(c_k == -1, torch.full_like(c_comp, 1.50), torch.full_like(c_comp, 0.65)),
                            ),
                        )
                        loss_comp = (
                            F.binary_cross_entropy_with_logits(c_comp, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_comp + 0.35).pow(2)
                            + 0.35 * c_y * F.relu(1.0 - c_comp).pow(2)
                        ).mean()
                        loss_marg = (
                            F.binary_cross_entropy_with_logits(c_marg, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_marg + 0.35).pow(2)
                            + 0.35 * c_y * F.relu(1.0 - c_marg).pow(2)
                        ).mean()
                        loss_cbag = (
                            F.binary_cross_entropy_with_logits(c_cbl, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_cbl + 0.35).pow(2)
                            + 0.25 * c_y * F.relu(1.0 - c_cbl).pow(2)
                        ).mean()
                    else:
                        fp_w = torch.where(
                            c_k == 6,
                            torch.full_like(c_comp, 1.25),
                            torch.where(
                                c_k == 3,
                                torch.full_like(c_comp, 1.00),
                                torch.where(c_k == -1, torch.full_like(c_comp, 1.40), torch.full_like(c_comp, 0.55)),
                            ),
                        )
                        loss_comp = (
                            F.binary_cross_entropy_with_logits(c_comp, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_comp + 0.5).pow(2)
                        ).mean()
                        loss_marg = (
                            F.binary_cross_entropy_with_logits(c_marg, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_marg + 0.5).pow(2)
                        ).mean()
                        loss_cbag = (
                            F.binary_cross_entropy_with_logits(c_cbl, c_y, reduction="none")
                            + (1.0 - c_y) * fp_w * F.relu(c_cbl + 0.5).pow(2)
                        ).mean()
                    loss_pair = F.binary_cross_entropy_with_logits(c_mpl, c_y)

                    masked_comp = torch.where(c_mask, comp_q.float(), torch.full_like(comp_q.float(), -1e4))
                    null_col = model.null_logit.float().view(1, 1).expand(comp_q.shape[0], 1)
                    loss_list = F.cross_entropy(torch.cat([masked_comp, null_col], dim=-1), target)

                    list_w = 0.65 if args.v6_mode else 0.50
                    loss = loss_comp + 0.50 * loss_marg + 0.35 * loss_cbag + list_w * loss_list + 0.20 * loss_pair

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for p_e, p_m in zip(ema.parameters(), model.parameters(), strict=True):
                        p_e.data.mul_(0.995).add_(p_m.data, alpha=0.005)
                loss_accum += loss.detach()
                n_steps += 1
                if args.profile_only:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    step_times.append(time.monotonic() - ts)
                    if n_steps >= 25:
                        break

            if args.profile_only:
                steady = step_times[5:] if len(step_times) > 5 else step_times
                peak_v = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"[PROFILE] n_steps={n_steps} median_step_s={np.median(steady):.4f}s "
                    f"est_full_ep_s={np.median(steady) * (74000 / args.batch_size):.1f}s "
                    f"peak_vram={peak_v:.3f} GiB data_s={data_s:.1f}s",
                    flush=True,
                )
                return

            val_m = _eval_val_v4(ema, va_ds)
            sel_metric = val_m["tpr_at_cal"] + 0.6 * val_m["ap"] + 0.4 * val_m["qbag_top1_comp"]
            if sel_metric > best_score:
                best_score = sel_metric
                best_val = val_m
                best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
            ep_s = time.monotonic() - t_ep
            print(
                f"[ep {ep:02d}/{n_epochs} {ep_s:.1f}s] loss={float(loss_accum.item())/n_steps:.4f} "
                f"| val_ap={val_m['ap']:.5f} auroc={val_m['auroc']:.5f} (marg={val_m['marg_auroc']:.5f}) "
                f"xadd={val_m['xadd_auroc']:.4f} xpol={val_m['xpol_auroc']:.4f} "
                f"qbagT1={val_m['qbag_top1_comp']*100:.2f}% tpr@cal={val_m['tpr_at_cal']:.4f} "
                f"(tau={val_m['tau_cal']:.2f} seFP={val_m['se_fp_at_cal']:.4f} tanFP={val_m['tan_fp_at_cal']:.4f} "
                f"sgFP={val_m['sg_fp_at_cal']:.5f})",
                flush=True,
            )

        train_s = time.monotonic() - t_tr
        assert best_state is not None
        ema.load_state_dict(best_state)
        ema.to(device).eval()

        cal_info = _fit_live_parity_calibration_v4(
            ema, val_df, fit_df, store, open_structs, components, ms_obj, mc_obj, device,
            precursor_da=eff_prec_da,
            seed=args.seed,
        )
        best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        ckpt_path = args.ckpt_dir / "best.pt"
        torch.save(
            {
                "cfg": cfg.to_dict(),
                "state_dict": best_state,
                "val_metrics": best_val,
                "calibration": cal_info,
                "provenance": prov,
                "train_provenance": prov,
                "n_params": n_params,
            },
            ckpt_path,
        )
        print(f"[train] done in {train_s:.1f}s | n_params={n_params:,} | cal={cal_info} | best_val={best_val}", flush=True)
        train_peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
        del tr_ds, va_ds, model, opt, sched, enc_scans_fn, enc_pairs_fn, enc_comp_fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    # -------------------------------------------------------------------------
    # 5. DECISIVE APPLES-TO-APPLES EVALUATION VS C1PeakFormer v3
    # -------------------------------------------------------------------------
    w1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/lists_s3.parquet", columns=["bag_id", "row", "ik14", "key"])
    w1_bags_df = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet", columns=["bag_id", "spectra"])
    pack = load_w1_pack(DATA, include_v3=True)
    strict_q = pack.queries.filter("guarded")
    strict_bag_set = set(strict_q["bag_id"].to_list())
    cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    cw_anti: pl.DataFrame | None = None
    if cont_path.exists():
        cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"])
        if cw.height:
            cw_anti = cw.rename({"reference_row": "lib_row"})

    # True same-precursor / within-precursor_da fixed-point-free SwapGuard derangement on W1 (2,736q)
    w1_truth_map = {int(r[0]): str(r[1]) for r in strict_q.select("bag_id", "truth_key").drop_nulls().iter_rows()}
    perm_bags, perm_derange_stats = build_same_precursor_derangement(
        w1_bags_df, lib_store, id_col="bag_id", precursor_da=eff_prec_da, truth_keys=w1_truth_map
    )
    print(f"[SwapGuard W1 derangement] {perm_derange_stats}", flush=True)

    def _eval_standalone_w1(c1_df: pl.DataFrame, key_col: str = "key") -> tuple[dict, dict]:
        strict_c = (
            c1_df.filter(pl.col("bag_id").is_in(list(strict_bag_set)))
            .join(strict_q.select("bag_id", "truth_key"), on="bag_id", how="left")
            .with_columns((pl.col(key_col) == pl.col("truth_key")).alias("is_true"))
        )
        y_arr = strict_c["is_true"].to_numpy()
        comp_auroc = float(roc_auc_score(y_arr, strict_c["c1_logit"].to_numpy()))
        comp_ap = float(average_precision_score(y_arr, strict_c["c1_logit"].to_numpy()))
        marg_auroc = float(roc_auc_score(y_arr, strict_c["c1_marg_logit"].to_numpy()))
        marg_ap = float(average_precision_score(y_arr, strict_c["c1_marg_logit"].to_numpy()))
        probs = strict_c["c1_prob"].to_numpy()
        ece = _compute_ece(probs, y_arr.astype(np.float32))

        def _wr(col: str) -> float:
            sb = (
                strict_c.group_by("bag_id")
                .agg(
                    pl.col(col).filter("is_true").max().alias("t_l"),
                    pl.col(col).filter(~pl.col("is_true")).max().fill_null(ZERO_MATCH_FLOOR - 1.0).alias("f_l"),
                )
                .filter(pl.col("t_l").is_not_null())
            )
            return float((sb["t_l"] > sb["f_l"]).mean()) if sb.height else 0.0

        bag_df = strict_c.group_by("bag_id").agg(
            pl.col("is_true").any().alias("has_true"),
            pl.when(pl.col("c1_max_n_matched") >= 2).then(pl.col("c1_prob")).otherwise(0.0).filter("is_true").max().fill_null(0.0).alias("true_p"),
            pl.when(pl.col("c1_max_n_matched") >= 2).then(pl.col("c1_prob")).otherwise(0.0).max().fill_null(0.0).alias("max_p"),
        )
        pos_b = bag_df.filter("has_true")
        neg_b = bag_df.filter(~pl.col("has_true"))
        diag = {"n_pos_bags": int(pos_b.height), "n_allneg_bags": int(neg_b.height), "by_thresh": {}}
        for thr in (0.20, 0.35, 0.50, 0.65, 0.80, 0.90):
            tp_b = int((pos_b["true_p"] >= thr).sum())
            fp_b = int((neg_b["max_p"] >= thr).sum())
            diag["by_thresh"][f"p>={thr:.2f}"] = {
                "tp_bags": tp_b,
                "allneg_fp_bags": fp_b,
                "allneg_fp_pct": round(100.0 * fp_b / max(1, neg_b.height), 2),
            }
        return (
            {
                "comp_auroc": round(comp_auroc, 5),
                "comp_ap": round(comp_ap, 5),
                "comp_win_rate": round(_wr("c1_logit"), 5),
                "marg_auroc": round(marg_auroc, 5),
                "marg_ap": round(marg_ap, 5),
                "marg_win_rate": round(_wr("c1_marg_logit"), 5),
                "w1_ece": round(ece, 5),
            },
            diag,
        )

    # 5A. Live-Parity W1 x library_open_v2 (406k, allow_cross_polarity=True) Head-to-Head vs C1PeakFormer v3!
    h2_blk_s = pl.Series(sorted(h2_blocked_keys), dtype=pl.String).implode()
    clean_open_structs = open_structs.filter(~pl.col("key").cast(pl.String).str.slice(0, 14).is_in(h2_blk_s))
    open2_pairs, open2_pair_stats = build_live_c1_pairs(
        w1_lists.rename({"bag_id": "qid"}),
        w1_bags_df.rename({"bag_id": "qid"}),
        lib_store,
        store,
        clean_open_structs,
        precursor_da=eff_prec_da,
        quarantine=True,
        quarantine_active_only=True,
        exclude_same_lib=True,
        exclude_keys=h2_blocked_keys,
        allow_cross_polarity=True,
    )
    if not open2_pairs.is_empty():
        q_arr = open2_pairs["query_row"].to_numpy()
        r_arr = open2_pairs["lib_row"].to_numpy()
        in_base = r_arr < n_lib_base
        same_comp = np.zeros(len(q_arr), dtype=bool)
        same_comp[in_base] = base_components[q_arr[in_base]] == base_components[r_arr[in_base]]
        if same_comp.any():
            open2_pairs = open2_pairs.filter(pl.Series(~same_comp))
        if cw_anti is not None:
            open2_pairs = open2_pairs.join(cw_anti, on=["query_row", "lib_row"], how="anti")

    # Classify cross-polarity-only & cross-adduct-only candidate bags
    q_modes = lib_store.meta["mode"].to_numpy()
    r_modes = store.meta["mode"].to_numpy()
    q_ads = lib_store.meta["adduct"].to_numpy()
    r_ads = store.meta["adduct"].to_numpy()
    gp_sp = q_modes[open2_pairs["query_row"].to_numpy()] == r_modes[open2_pairs["lib_row"].to_numpy()]
    gp_sa = q_ads[open2_pairs["query_row"].to_numpy()] == r_ads[open2_pairs["lib_row"].to_numpy()]
    cand_regime = (
        open2_pairs.select("bag_id", "row", "key")
        .with_columns(pl.Series("_sp", gp_sp), pl.Series("_sa", gp_sa))
        .group_by("bag_id", "row", "key")
        .agg(
            (~pl.col("_sp").any()).alias("is_xpol_only"),
            (pl.col("_sp").any() & (~pl.col("_sa").any())).alias("is_xadd_only"),
        )
    )
    open2_truth_ca = set(
        open2_pairs.select("bag_id", "key").unique()
        .join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")["bag_id"]
        .unique()
        .to_list()
    )

    # Zero-CE query store clone for direct 0%-CE AP parity evaluation
    qstore_zeroce = _zero_ce_store_clone(lib_store, args.out_dir / "_tmp_w1_zeroce_store")

    # Load base W1 rankers for fusion diagnostics
    d10_v1_w1 = pl.read_parquet(DATA / "tmp/specuni_data10x_v1_20261201/eval_full/w1.parquet")
    extra_pl = build_plugin_manifest(specuni={"w1": DATA / "tmp/specuni_v7_arch_20261130/eval_full/w1.parquet"})
    w1_unify = load_w1_held_panel(DATA, extra_plugins=extra_pl["w1"])
    v9_bundle = load_bundle(DATA / "tmp/v9_release_20261130/ablations/v9_clean_su234_s2anchor/model_bundle.json")
    sf_w = slotfill.Weights.load(DATA / v9_bundle.slot_fill_weights_rel)
    v9_sc, _ = score_bundle(w1_unify.slots, v9_bundle, sf_w, arm="arm2")
    v9_w1 = pl.DataFrame({"bag_id": w1_unify.slots["qid"].cast(pl.Int64), "ik14": w1_unify.slots["ik14"], "v9_clean": v9_sc.astype(np.float32)})

    sweeps = [
        ("add_p0.20_w15", 0.20, 15.0, 2, "none", 0.0, 0.20),
        ("add_p0.50_w20", 0.50, 20.0, 2, "none", 0.0, 0.20),
        ("add_p0.65_w25", 0.65, 25.0, 2, "none", 0.0, 0.20),
        ("add_p0.80_w35", 0.80, 35.0, 2, "none", 0.0, 0.20),
        ("add_p0.90_w40", 0.90, 40.0, 2, "none", 0.0, 0.20),
    ]

    # Head-to-head: C1BagGraphMatcher v4 vs C1PeakFormer v3 on library_open_v2 (406k) + 0%-CE W1!
    open2_models_out: dict = {}
    v3_ckpt = RUNS / "c1_matcher/peakformer_v3/best.pt"
    eval_specs: list[tuple[str, object | None, Path | None]] = [
        ("bag_graph_v4", ema, None),
        ("peakformer_v3", None, v3_ckpt),
    ]
    infer_peak_gib_v4 = 0.0
    v4_w1_score_s = 0.0

    for mname, mobj, mpath in eval_specs:
        if mobj is None:
            if mpath is None or not mpath.is_file():
                continue
            mobj, _ = load_c1_matcher_checkpoint(mpath, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        tm = time.monotonic()
        df_m = score_live_c1_pairs(
            open2_pairs, lib_store, store, mobj, device,
            use_fp16=True, ref_structures=open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj,
        )
        ms = time.monotonic() - tm
        pk_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
        if mname == "bag_graph_v4":
            infer_peak_gib_v4 = pk_vram
            v4_w1_score_s = ms
            df_m.write_parquet(args.out_dir / "w1_open2_xpol_v4_c1_scores.parquet")
        else:
            df_m.write_parquet(args.out_dir / "w1_open2_xpol_v3_c1_scores.parquet")

        # 0%-CE masked W1 parity score
        df_zce = score_live_c1_pairs(
            open2_pairs, qstore_zeroce, store, mobj, device,
            use_fp16=True, ref_structures=open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj,
        )
        stand_zce, _ = _eval_standalone_w1(df_zce, key_col="key")

        if mpath is not None:
            del mobj
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        stand_m, diag_m = _eval_standalone_w1(df_m, key_col="key")
        df_reg = (
            df_m.filter(pl.col("bag_id").is_in(list(strict_bag_set)))
            .join(cand_regime, on=["bag_id", "row", "key"], how="left")
            .join(strict_q.select("bag_id", "truth_key"), on="bag_id", how="left")
            .with_columns((pl.col("key") == pl.col("truth_key")).alias("is_true"))
        )

        def _slice_stats(col_flag: str, _df_reg: pl.DataFrame = df_reg) -> dict:
            sub = _df_reg.filter(pl.col(col_flag).fill_null(False))
            ys = sub["is_true"].to_numpy()
            return {
                "n_cands": int(sub.height),
                "n_pos": int(ys.sum()),
                "auroc": round(float(roc_auc_score(ys, sub["c1_logit"].to_numpy())), 5) if (ys.sum() > 0 and (~ys).sum() > 0) else 0.0,
                "ap": round(float(average_precision_score(ys, sub["c1_logit"].to_numpy())), 5) if ys.sum() > 0 else 0.0,
                "tp_at_p050": int(((sub["c1_prob"] >= 0.50) & (sub["c1_max_n_matched"] >= 2) & sub["is_true"]).sum()),
                "fp_at_p050": int(((sub["c1_prob"] >= 0.50) & (sub["c1_max_n_matched"] >= 2) & (~sub["is_true"])).sum()),
            }

        xpol_s = _slice_stats("is_xpol_only")
        xadd_s = _slice_stats("is_xadd_only")

        df_ik = df_m.with_columns(pl.col("key").alias("ik14"))
        v9_s = {nm_s: _eval_w1_fusion(pack, v9_w1, "v9_clean", df_ik, open2_truth_ca, prob_thresh=p_t, weight=w_t, min_peaks=mp) for nm_s, p_t, w_t, mp, _, _, _ in sweeps}
        d10_s = {nm_s: _eval_w1_fusion(pack, d10_v1_w1, "specuni_rag", df_ik, open2_truth_ca, prob_thresh=p_t, weight=w_t, min_peaks=mp) for nm_s, p_t, w_t, mp, _, _, _ in sweeps}
        open2_models_out[mname] = {
            "score_s": round(ms, 2),
            "est_kaggle_400q_s": round(ms * 400.0 / 2736.0, 2),
            "peak_vram_gib": round(pk_vram, 4),
            "standalone": stand_m,
            "zero_ce_standalone": stand_zce,
            "allneg_diag": diag_m,
            "xpol_only": xpol_s,
            "xadd_only": xadd_s,
            "v9_sweeps": v9_s,
            "d10v1_sweeps": d10_s,
        }
        print(
            f"[w1_open2_xpol {mname:13s} {ms:.1f}s (400q={ms*400/2736:.2f}s) VRAM={pk_vram:.3f}G] "
            f"AUROC={stand_m['comp_auroc']:.5f} AP={stand_m['comp_ap']:.5f} (margAP={stand_m['marg_ap']:.5f}, "
            f"win={stand_m['comp_win_rate']*100:.2f}%, ECE={stand_m['w1_ece']:.4f}) | "
            f"0%-CE AP={stand_zce['comp_ap']:.5f} | xpol AP={xpol_s['ap']:.5f} ({xpol_s['tp_at_p050']}/{xpol_s['fp_at_p050']}) | "
            f"xadd AP={xadd_s['ap']:.5f} ({xadd_s['tp_at_p050']}/{xadd_s['fp_at_p050']}) | "
            f"TP/FP@0.90={diag_m['by_thresh']['p>=0.90']['tp_bags']}/{diag_m['by_thresh']['p>=0.90']['allneg_fp_bags']} "
            f"({diag_m['by_thresh']['p>=0.90']['allneg_fp_pct']}%) | "
            f"TP/FP@0.65={diag_m['by_thresh']['p>=0.65']['tp_bags']}/{diag_m['by_thresh']['p>=0.65']['allneg_fp_bags']}",
            flush=True,
        )

    # Free heavy W1 ranker tables before SwapGuard / NP500 / H1 / Proxy-400q eval to keep peak RSS lean (<7 GB)!
    n_open2_pairs = int(open2_pairs.height)
    del v9_w1, d10_v1_w1, w1_unify, v9_bundle, pack, cand_regime, open2_pairs, fit_df, val_df
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5B. Hard SwapGuard Control: W1 Permuted (2,736q) + NP500-k64 Permuted (500q) -> MUST hit 0/2,736 & 0/500!
    sg_w1_pairs, _ = build_live_c1_pairs(
        w1_lists.rename({"bag_id": "qid"}),
        perm_bags.rename({"bag_id": "qid"}),
        lib_store,
        store,
        clean_open_structs,
        precursor_da=eff_prec_da,
        quarantine=True,
        quarantine_active_only=True,
        exclude_same_lib=True,
        exclude_keys=h2_blocked_keys,
        allow_cross_polarity=True,
    )
    if not sg_w1_pairs.is_empty():
        q_arr_sg = sg_w1_pairs["query_row"].to_numpy()
        r_arr_sg = sg_w1_pairs["lib_row"].to_numpy()
        in_base_sg = r_arr_sg < n_lib_base
        same_comp_sg = np.zeros(len(q_arr_sg), dtype=bool)
        same_comp_sg[in_base_sg] = base_components[q_arr_sg[in_base_sg]] == base_components[r_arr_sg[in_base_sg]]
        if same_comp_sg.any():
            sg_w1_pairs = sg_w1_pairs.filter(pl.Series(~same_comp_sg))
        if cw_anti is not None:
            sg_w1_pairs = sg_w1_pairs.join(cw_anti, on=["query_row", "lib_row"], how="anti")
    sg_w1_c1 = score_candidate_pairs_bag_graph(
        sg_w1_pairs, lib_store, store, ema, device,
        ref_structures=clean_open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    sg_w1_strict = sg_w1_c1.filter(pl.col("bag_id").is_in(list(strict_bag_set)))
    w1_matched_bids = set(perm_bags.filter(pl.col("sg_matched_precursor"))["bag_id"].to_list()) & strict_bag_set
    sg_w1_matched = sg_w1_strict.filter(pl.col("bag_id").is_in(list(w1_matched_bids)))
    sg_w1_fallback = sg_w1_strict.filter(~pl.col("bag_id").is_in(list(w1_matched_bids)))
    sg_w1_res = {
        "derangement": perm_derange_stats,
        "matched_only": {"n_bags": int(len(w1_matched_bids)), "sweeps": {}},
        "unmatched_fallback": {"n_bags": int(strict_q.height - len(w1_matched_bids)), "sweeps": {}},
    }
    for nm_s, p_t, w_t, mp, _, _, _ in sweeps:
        sb_m = compute_c1_fusion_boost(sg_w1_matched, prob_thresh=p_t, weight=w_t, min_peaks=mp, id_col="key")
        fp_m = sb_m.filter(pl.col("_boost") > 0.0)["bag_id"].n_unique() if not sb_m.is_empty() else 0
        sg_w1_res["matched_only"]["sweeps"][nm_s] = {
            "fp_bags": int(fp_m),
            "fp_pct": round(100.0 * fp_m / max(1, len(w1_matched_bids)), 4),
        }
        sb_f = compute_c1_fusion_boost(sg_w1_fallback, prob_thresh=p_t, weight=w_t, min_peaks=mp, id_col="key")
        fp_f = sb_f.filter(pl.col("_boost") > 0.0)["bag_id"].n_unique() if not sb_f.is_empty() else 0
        sg_w1_res["unmatched_fallback"]["sweeps"][nm_s] = {
            "fp_bags": int(fp_f),
            "fp_pct": round(100.0 * fp_f / max(1, strict_q.height - len(w1_matched_bids)), 4),
        }
    print(f"[SwapGuard W1 2,736q] {sg_w1_res}", flush=True)

    # NP500 + NP500-Permuted SwapGuard + H1 (0%-CE Orbitrap) zero-exposure audit (save parquets for full-stack v13 OOF!)
    np_qstore = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    np_bags = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"])
    np_perm_bags = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"])
    np_panel = load_np500_panel(DATA, include_archived_plugins=False)
    eval_blocked_full = set(eval_blocked) | set(h2_blocked_keys)
    np_pairs, _ = build_live_c1_pairs(
        np_panel.slots, np_bags, np_qstore, store, open_structs,
        precursor_da=0.02, quarantine=True, exclude_same_lib=True, exclude_keys=eval_blocked_full, allow_cross_polarity=True,
    )
    np_v4 = score_candidate_pairs_bag_graph(
        np_pairs, np_qstore, store, ema, device,
        ref_structures=open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    np_v4.write_parquet(args.out_dir / "np500_open2_v4_c1_scores.parquet")

    np_sg_pairs, _ = build_live_c1_pairs(
        np_panel.slots, np_perm_bags, np_qstore, store, open_structs,
        precursor_da=0.02, quarantine=True, exclude_same_lib=True, exclude_keys=eval_blocked_full, allow_cross_polarity=True,
    )
    np_sg_c1 = score_candidate_pairs_bag_graph(
        np_sg_pairs, np_qstore, store, ema, device,
        ref_structures=open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    sg_np_res = {}
    for nm_s, p_t, w_t, mp, _, _, _ in sweeps:
        sb = compute_c1_fusion_boost(np_sg_c1, prob_thresh=p_t, weight=w_t, min_peaks=mp, id_col="key")
        fp_b = sb.filter(pl.col("_boost") > 0.0)["bag_id"].n_unique() if not sb.is_empty() else 0
        sg_np_res[nm_s] = {"fp_bags": int(fp_b), "fp_pct": round(100.0 * fp_b / np_bags.height, 4)}
    print(f"[SwapGuard NP500 500q] {sg_np_res}", flush=True)

    # H1 (154q, 0%-CE Orbitrap, zero-exposure)
    h1_qstore = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
    h1_bags = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"])
    h1_panel = load_h1_panel(DATA, include_archived_plugins=False)
    h1_pairs, _ = build_live_c1_pairs(
        h1_panel.slots, h1_bags, h1_qstore, store, open_structs,
        precursor_da=0.02, quarantine=True, exclude_same_lib=True, exclude_keys=eval_blocked_full, allow_cross_polarity=True,
    )
    h1_v4 = score_candidate_pairs_bag_graph(
        h1_pairs, h1_qstore, store, ema, device,
        ref_structures=open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    h1_v4.write_parquet(args.out_dir / "h1_open2_v4_c1_scores.parquet")

    # Compare H1 & NP500 zero-exposure FP rates directly vs C1PeakFormer v3!
    zero_exp_audit: dict = {}
    if v3_ckpt.is_file():
        m_v3, _ = load_c1_matcher_checkpoint(v3_ckpt, device)
        h1_v3 = score_live_c1_pairs(h1_pairs, h1_qstore, store, m_v3, device, use_fp16=True)
        np_v3 = score_live_c1_pairs(np_pairs, np_qstore, store, m_v3, device, use_fp16=True)
        h1_v3.write_parquet(args.out_dir / "h1_open2_v3_c1_scores.parquet")
        np_v3.write_parquet(args.out_dir / "np500_open2_v3_c1_scores.parquet")
        del m_v3
        for pname, nq_tot, d_v4, d_v3 in (("h1_154q", h1_bags.height, h1_v4, h1_v3), ("np500_500q", np_bags.height, np_v4, np_v3)):
            zero_exp_audit[pname] = {}
            for thr in (0.50, 0.65, 0.70, 0.80, 0.90):
                fp4 = int(d_v4.filter((pl.col("c1_prob") >= thr) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
                fp3 = int(d_v3.filter((pl.col("c1_prob") >= thr) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
                zero_exp_audit[pname][f"p>={thr:.2f}"] = {
                    "v4_fp_q": fp4, "v4_fp_pct": round(100.0 * fp4 / nq_tot, 2),
                    "v3_fp_q": fp3, "v3_fp_pct": round(100.0 * fp3 / nq_tot, 2),
                }
        print(f"[Zero-Exposure H1/NP500 FP Audit] {zero_exp_audit}", flush=True)

    # 5C. Live Kaggle 400q-Style False-Decoy Stress Test (`enveda-180` proxy-lib `qlib != rlib` audit!)
    # Simulate Kaggle test: query spectra stamped lib="enveda-np-examples", top-4 hybrid donors from library_open_v2
    # (including 822k enveda-180 scans!) on 400 held-out W1 C2/C3 queries (where true molecule is NOT in library!).
    c23_qids = (
        strict_q.filter(pl.col("cls").is_in(["C2", "C3"]))["bag_id"].sort().head(400).to_list()
    )
    e180_audit: dict = {}
    if c23_qids:
        # Build proxy query store view with lib="enveda-np-examples"
        proxy_dir = args.out_dir / "_tmp_kaggle_proxy_qstore"
        proxy_dir.mkdir(parents=True, exist_ok=True)
        for item in lib_store.path.iterdir():
            dst = proxy_dir / item.name
            if item.name == "meta.parquet":
                continue
            if not dst.exists():
                dst.symlink_to(item.resolve())
        lib_store.meta.with_columns(pl.lit("enveda-np-examples").alias("lib")).write_parquet(proxy_dir / "meta.parquet")
        proxy_qstore = SpectrumStore(proxy_dir)

        # Build synthetic top-4 same-precursor hybrid donors from library_open_v2 (mirroring live Union RAG hits)
        sub_bags = w1_bags_df.filter(pl.col("bag_id").is_in(c23_qids)).rename({"bag_id": "qid"})
        sub_lists = w1_lists.filter(pl.col("bag_id").is_in(c23_qids)).rename({"bag_id": "qid"})
        proxy_pairs, _ = build_live_c1_pairs(
            sub_lists, sub_bags, proxy_qstore, store, open_structs,
            precursor_da=0.02, quarantine=True, quarantine_active_only=True, exclude_same_lib=True, allow_cross_polarity=False,
        )
        if not proxy_pairs.is_empty():
            # Create top-4 donor hits per qid (preferring enveda-180 donors to match Kaggle 400q regime!)
            rm_meta = store.meta.with_row_index("lib_row").select(
                pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64), "lib"
            )
            hits_df = (
                proxy_pairs.select(pl.col("bag_id").alias("qid"), "lib_row")
                .unique()
                .join(rm_meta, on="lib_row", how="inner")
                .with_columns(
                    sim=pl.when(pl.col("lib") == "enveda-180").then(0.85).otherwise(0.75)
                )
                .sort(["qid", "sim", "lib_row"], descending=[False, True, False])
                .unique(["qid", "mol_id"], keep="first", maintain_order=True)
                .group_by("qid", maintain_order=True)
                .head(4)
                .select("qid", "mol_id", "lib_row", "sim")
            )
            owners_live = open_structs.select(pl.col("mol_id").cast(pl.Int64), "formula", pl.col("key").alias("metric_key"))
            # Note: proxy_pairs already ran exact copy-quarantine on the 400 queries' scans; pass quarantine=False
            # to live_donors here so it does not scan all 2.18M rows of the symlinked lib_store!
            _, rep_raw = live_donors(sub_bags, sub_bags, hits_df, proxy_qstore, store, owners_live, quarantine=False)

            # Gate with C1BagGraphMatcher v4 vs C1PeakFormer v3 @ 0.80 & 0.70!
            p_v4 = score_candidate_pairs_bag_graph(
                proxy_pairs, proxy_qstore, store, ema, device,
                ref_structures=open_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
            )
            conf_v4_80 = set(
                (int(q), str(k))
                for q, k in p_v4.filter((pl.col("c1_prob") >= 0.80) & (pl.col("c1_max_n_matched") >= 2)).select("bag_id", "key").iter_rows()
            )
            conf_v4_70 = set(
                (int(q), str(k))
                for q, k in p_v4.filter((pl.col("c1_prob") >= 0.70) & (pl.col("c1_max_n_matched") >= 2)).select("bag_id", "key").iter_rows()
            )
            _, rep_v4_80 = live_donors(sub_bags, sub_bags, hits_df, proxy_qstore, store, owners_live, quarantine=False, c1_confirmed_keys=conf_v4_80)
            _, rep_v4_70 = live_donors(sub_bags, sub_bags, hits_df, proxy_qstore, store, owners_live, quarantine=False, c1_confirmed_keys=conf_v4_70)

            e180_audit = {
                "n_c23_queries": len(c23_qids),
                "raw_qlib_ne_rlib_exact_eligible_slots": rep_raw["exact_eligible_slots"],
                "v4_p080_exact_eligible_slots": rep_v4_80["exact_eligible_slots"],
                "v4_p080_rejected_decoys": rep_v4_80["exact_eligible_rejected_unconfirmed"],
                "v4_p070_exact_eligible_slots": rep_v4_70["exact_eligible_slots"],
            }
            if v3_ckpt.is_file():
                m_v3, _ = load_c1_matcher_checkpoint(v3_ckpt, device)
                p_v3 = score_live_c1_pairs(proxy_pairs, proxy_qstore, store, m_v3, device, use_fp16=True)
                del m_v3
                conf_v3_80 = set(
                    (int(q), str(k))
                    for q, k in p_v3.filter((pl.col("c1_prob") >= 0.80) & (pl.col("c1_max_n_matched") >= 2)).select("bag_id", "key").iter_rows()
                )
                conf_v3_70 = set(
                    (int(q), str(k))
                    for q, k in p_v3.filter((pl.col("c1_prob") >= 0.70) & (pl.col("c1_max_n_matched") >= 2)).select("bag_id", "key").iter_rows()
                )
                _, rep_v3_80 = live_donors(sub_bags, sub_bags, hits_df, proxy_qstore, store, owners_live, quarantine=False, c1_confirmed_keys=conf_v3_80)
                _, rep_v3_70 = live_donors(sub_bags, sub_bags, hits_df, proxy_qstore, store, owners_live, quarantine=False, c1_confirmed_keys=conf_v3_70)
                e180_audit["v3_p080_exact_eligible_slots"] = rep_v3_80["exact_eligible_slots"]
                e180_audit["v3_p070_exact_eligible_slots"] = rep_v3_70["exact_eligible_slots"]
            print(f"[Kaggle 400q Proxy False-Decoy Audit (0 true C1)] {e180_audit}", flush=True)

    # Save complete receipt
    report = {
        "n_params": n_params,
        "cfg": cfg.to_dict(),
        "provenance": prov,
        "train_sampling_stats": tr_stats,
        "val_sampling_stats": va_stats,
        "timing_s": {
            "data_build_s": round(data_s, 2),
            "train_s": round(train_s, 2),
            "w1_open2_score_s": round(v4_w1_score_s, 2),
            "est_kaggle_400q_s": round(v4_w1_score_s * 400.0 / 2736.0, 2),
            "total_s": round(time.monotonic() - t0, 2),
        },
        "vram_gib": {
            "train_peak": round(train_peak_gib, 3),
            "infer_peak_fp16": round(infer_peak_gib_v4, 4),
        },
        "v4_val_selection": best_val,
        "calibration": cal_info,
        "w1_library_open_v2_xpol": {
            "pair_stats": {**open2_pair_stats, "n_pairs_v4clean": n_open2_pairs},
            "truth_IN_ca_n": len(open2_truth_ca),
            "models": open2_models_out,
        },
        "swapguard_w1_2736": sg_w1_res,
        "swapguard_np500_500": sg_np_res,
        "zero_exposure_fp_audit": zero_exp_audit,
        "kaggle_400q_e180_decoy_audit": e180_audit,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"[DONE] Saved report to {args.out_dir / 'report.json'} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
