"""Single-job V4-clean training + in-process W1/v9_clean/NP500/SwapGuard eval for C1NeuralMatcher v3.

Upgrades over v2:
  1. Compatible-scan consistency (`compat_pol_match_frac`, `compat_add_match_frac`, plus
     polarity-compatible bag mean/consistency stats): never penalizes a query scan for failing
     to match opposite-polarity or incompatible cross-adduct library scans.
  2. Within-bag relative-margin fusion (`compute_c1_fusion_boost`: `gate`, `soft`, `excess`
     alongside additive `none` baseline) to eliminate close-isomer false boosts on `NP500-k128`
     while preserving full recall on clear true `C1` matches.
  3. Retains v2's Tanimoto-high structural isomer hard negatives (`0.55 <= Tan <= 0.98`),
     28-dim scan-pair context with unmatched intense-peak negative evidence, exact top-`m_max`
     pre-selection parity, and V4-clean selection Platt/temperature calibration.

Strict compliance:
  - ZERO NIST, ZERO third-party weights, ZERO pc_sids, ZERO catalog prior, NEVER touches sealed H2.
  - Training strictly uses V4-clean `guard-v2/fit-scans.npy` excluding ALL blocked keys
    (`outer`, `synthetic`, `omni_veto`, `s2`, `selection`, `W1`, `H1`, `NP500`) and
    `held-owners.npy`, enforcing `components[q] != components[r]`.
  - Validation, early stopping & temperature calibration strictly use V4-clean `selection-scans.npy`
    (disjoint from fit and all eval panels).
"""

from __future__ import annotations

import argparse
import copy
import json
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
from casmi.cache import FingerprintCache
from casmi.chem import _morgan_bits_chunk, pack_morgan
from casmi.compile_cache import grant
from casmi.isoformer.c1_matcher import (
    C1MatcherConfig,
    C1NeuralMatcher,
    DEFAULT_M_MAX,
    ZERO_MATCH_FLOOR,
    build_adduct_carrier_table,
    compute_c1_fusion_boost,
    compute_compat_match_fracs,
    extract_scan_pair_features,
    pre_rank_score,
    scalar_ce_from_store,
    score_candidate_pairs_neural,
)
from casmi.spectra import LIB_ALIASES, SpectrumStore
from casmi.v8_unify.decision import load_bundle, score_bundle
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import load_w1_held_panel
from scripts.iso_rag import c1_census as census
from scripts.iso_rag.reference_guard import copy_components
from scripts.w1_autopsy.inputs import load as load_w1_pack
from scripts.w1_autopsy.report import rank as rank_w1

ROOT = Path(__file__).resolve().parents[2]
MAIN_ROOT = ROOT if (ROOT / "data/library/spectra_store").exists() else ROOT.parents[1]
DATA = MAIN_ROOT / "data"
RUNS = MAIN_ROOT / "runs"


@njit(cache=True)
def _popcnt64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(parallel=True, cache=True)
def _mine_tanimoto_hard_neighbors(
    ord_m: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    group_fp: np.ndarray,
    group_pop: np.ndarray,
    group_key_id: np.ndarray,
    anchors: np.ndarray,
    tan_lo: float = 0.55,
    tan_hi: float = 0.98,
    max_scan: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each anchor position in `ord_m`, find a high-Tanimoto (`[tan_lo, tan_hi]`) different-key neighbor."""
    n = len(anchors)
    n_words = group_fp.shape[1]
    out_g1 = np.full(n, -1, dtype=np.int32)
    out_g2 = np.full(n, -1, dtype=np.int32)
    out_tan = np.zeros(n, dtype=np.float32)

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

        # Keep top-3 distinct high-Tanimoto neighbors for diversity
        best_g = np.full(3, -1, dtype=np.int32)
        best_t = np.zeros(3, dtype=np.float32)
        n_found = 0

        for j in range(l_idx + start_off, r_idx, stride):
            if j == pos:
                continue
            g2 = ord_m[j]
            if group_key_id[g2] == k1:
                continue
            p2 = group_pop[g2]
            if p2 <= 0:
                continue
            # Cheap popcount upper bound before scanning 32 words: min(p1, p2) / max(p1, p2) < tan_lo
            pmin = p1 if p1 < p2 else p2
            pmax = p2 if p1 < p2 else p1
            if float(pmin) < tan_lo * float(pmax):
                continue

            inter = np.int32(0)
            for w in range(n_words):
                inter += _popcnt64(group_fp[g1, w] & group_fp[g2, w])
            union = p1 + p2 - inter
            if union <= 0:
                continue
            tan = float(inter) / float(union)
            if tan >= tan_lo and tan <= tan_hi:
                if n_found < 3:
                    best_g[n_found] = g2
                    best_t[n_found] = tan
                    n_found += 1
                else:
                    # Replace smallest of top-3 if better
                    min_i = 0
                    if best_t[1] < best_t[min_i]:
                        min_i = 1
                    if best_t[2] < best_t[min_i]:
                        min_i = 2
                    if tan > best_t[min_i]:
                        best_g[min_i] = g2
                        best_t[min_i] = tan

        if n_found > 0:
            pick = t % n_found
            out_g1[t] = g1
            out_g2[t] = best_g[pick]
            out_tan[t] = best_t[pick]

    return out_g1, out_g2, out_tan


def _build_group_morgan_fps(
    group_key: np.ndarray,
    key_to_smiles: dict[str, str],
    morgan_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached Morgan2-2048 packed uint64 bitsets `(n_groups, 32)` + popcounts `(n_groups,)` with ZERO RDKit."""
    n_g = len(group_key)
    group_fp = np.zeros((n_g, 32), dtype=np.uint64)
    group_pop = np.zeros(n_g, dtype=np.int32)
    if n_g == 0:
        return group_fp, group_pop

    # Map unique keys -> smiles -> morgan cache row
    uniq_keys = list(dict.fromkeys(str(k) for k in group_key))
    key_smiles = [(k, key_to_smiles[k]) for k in uniq_keys if k in key_to_smiles and key_to_smiles[k]]
    if not key_smiles:
        return group_fp, group_pop

    ks_df = pl.DataFrame(
        {"key": [x[0] for x in key_smiles], "smiles": [x[1] for x in key_smiles]},
        schema={"key": pl.String, "smiles": pl.String},
    )
    mc = FingerprintCache(morgan_root, _morgan_bits_chunk, val_dtype=None)
    found = mc.found(ks_df["smiles"].unique())
    if found.is_empty():
        return group_fp, group_pop

    matched = ks_df.join(found, on="smiles", how="inner")
    if matched.is_empty():
        return group_fp, group_pop

    idx_arr, _, off_arr = mc.arrays()
    u_rows = matched["row"].to_numpy().astype(np.int64)
    u_keys = matched["key"].to_list()
    # Pack in chunks of 32,768 to keep peak RAM < 80 MB
    n_u = len(u_rows)
    u_fp = np.zeros((n_u, 32), dtype=np.uint64)
    u_pop = (off_arr[u_rows + 1] - off_arr[u_rows]).astype(np.int32)
    chunk = 32768
    for c0 in range(0, n_u, chunk):
        c1 = min(c0 + chunk, n_u)
        u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, u_rows[c0:c1])

    key_to_u = {k: i for i, k in enumerate(u_keys)}
    for gi, k in enumerate(group_key):
        ui = key_to_u.get(str(k))
        if ui is not None:
            group_fp[gi] = u_fp[ui]
            group_pop[gi] = u_pop[ui]
    return group_fp, group_pop


def _load_v4_guard_and_components(
    store: SpectrumStore,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[set[str], set[str]], dict[str, str]]:
    """Load library metadata with corrected metric keys, copy components, fit/selection scans, blocked keys, and key->smiles."""
    meta = store.meta.with_row_index("spec_row")
    atlas = pl.read_parquet(DATA / census.ATLAS, columns=["mol_id", "metric_key"])
    meta = meta.join(atlas, on="mol_id", how="left").rename({"metric_key": "key"})

    # key -> smiles mapping from library/structures.parquet joined via mol_id (for cached Morgan2 lookup)
    structs = pl.read_parquet(DATA / "library/structures.parquet", columns=["mol_id", "smiles"])
    ks = atlas.join(structs, on="mol_id", how="inner").drop_nulls().unique(subset=["metric_key"], keep="first")
    key_to_smiles = dict(zip(ks["metric_key"].to_list(), ks["smiles"].to_list(), strict=True))

    guard_dir = DATA / census.GUARD
    fit_scans = np.load(guard_dir / "fit-scans.npy")
    sel_scans = np.load(guard_dir / "selection-scans.npy")
    held_owners = np.load(guard_dir / "held-owners.npy")

    outer_keys = pl.read_parquet(guard_dir / "outer-keys.parquet")["metric_key"]
    synth_keys = pl.read_parquet(guard_dir / "synthetic-excluded-keys.parquet")["metric_key"]
    omni_veto = pl.read_parquet(DATA / census.OMNI_FIT / "blocked-keys.parquet")["metric_key"]
    s2_owners = pl.read_parquet(DATA / "e2s/ksel/s2.parquet", columns=["mol_id"])["mol_id"].unique()
    s2_keys = atlas.filter(pl.col("mol_id").cast(pl.Int64).is_in(s2_owners.implode()))["metric_key"]
    sel_owners = meta["mol_id"].gather(sel_scans).unique()
    sel_keys = atlas.filter(pl.col("mol_id").is_in(sel_owners.implode()))["metric_key"]
    w1_keys = pl.read_parquet(DATA / census.W1, columns=["key"])["key"]
    h1_schema = pl.read_parquet_schema(DATA / census.H1)
    h1_keys = pl.read_parquet(DATA / census.H1, columns=["key"])["key"] if "key" in h1_schema else pl.Series([], dtype=pl.String)
    np5_keys = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet", columns=["truth_key"])["truth_key"]

    eval_blocked = set(pl.concat([outer_keys, synth_keys, w1_keys, h1_keys, np5_keys]).drop_nulls().unique().to_list())
    fit_blocked = eval_blocked | set(pl.concat([omni_veto, s2_keys, sel_keys]).drop_nulls().unique().to_list())

    analog = census.read(DATA / census.ANALOG)["guard"]
    exact, proc_w, _ = census.source_snapshots(DATA, meta, analog["mirrors"])
    cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    if cont_path.exists():
        cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"]).to_numpy()
        if len(cw):
            proc_w = np.concatenate([proc_w, cw], axis=0)
    components = copy_components(exact, proc_w)
    return meta, components, fit_scans, sel_scans, held_owners, (fit_blocked, eval_blocked), key_to_smiles


def _sample_bags_from_pool(
    pool_df: pl.DataFrame,
    store: SpectrumStore,
    components: np.ndarray,
    key_to_smiles: dict[str, str],
    morgan_root: Path,
    *,
    n_pos: int,
    n_tan_neg: int,
    n_iso_neg: int,
    n_sg_neg: int,
    max_raw_pairs: int = 30,
    tan_lo: float = 0.55,
    tan_hi: float = 0.98,
    seed: int = 20261201,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray, dict]:
    """Sample multi-scan `(q_rows, r_rows)` bags: positives, Tanimoto-high isomer negs, isobaric negs, and SwapGuard negs.

    Returns
    -------
    bags: list of `(qa, rb)` 1D int64 arrays (up to `max_raw_pairs`; top-`m_max` selection happens in `_PackedBagDataset`
          AFTER computing pre-truncation `bag_match_frac` for exact train/eval parity)
    labels: (N,) float32 in {0.0, 1.0}
    kinds: (N,) int8 (1=pos_xlib, 2=pos_xce, 3=tan_hard_neg, 0=iso_hard_neg, -1=sg_neg)
    stats: dict of sampling diagnostics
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

    xlib_groups: list[tuple[int, int]] = []
    multi_groups: list[tuple[int, int]] = []
    all_groups: list[tuple[int, int]] = []
    group_neutral = np.empty(len(starts), dtype=np.float64)
    group_pol = np.empty(len(starts), dtype=np.int8)
    group_key = np.empty(len(starts), dtype=object)

    for gi, (s, e) in enumerate(zip(starts, ends, strict=True)):
        all_groups.append((int(s), int(e)))
        group_neutral[gi] = float(np.median(neutral[s:e]))
        group_pol[gi] = int(pol[s])
        group_key[gi] = keys[s]
        if e - s >= 2:
            multi_groups.append((int(s), int(e)))
            if np.any(libs[s:e] != libs[s]):
                xlib_groups.append((int(s), int(e)))

    # Integer key IDs for Numba equality check
    uniq_key_map = {str(k): i for i, k in enumerate(dict.fromkeys(str(x) for x in group_key))}
    group_key_id = np.array([uniq_key_map[str(k)] for k in group_key], dtype=np.int32)

    t_fp = time.monotonic()
    group_fp, group_pop = _build_group_morgan_fps(group_key, key_to_smiles, morgan_root)
    fp_cov = float((group_pop > 0).mean()) if len(group_pop) else 0.0
    fp_s = time.monotonic() - t_fp

    raw_bags: list[tuple[np.ndarray, np.ndarray]] = []
    raw_labels: list[float] = []
    raw_kinds: list[int] = []

    def _make_pairs(q_r: np.ndarray, r_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qa = np.repeat(q_r, len(r_r))
        rb = np.tile(r_r, len(q_r))
        if len(qa) > max_raw_pairs:
            sel = rng.choice(len(qa), size=max_raw_pairs, replace=False)
            qa, rb = qa[sel], rb[sel]
        return qa.astype(np.int64), rb.astype(np.int64)

    # 1. Positives: 65% cross-library, 35% cross-adduct/CE
    n_pos_xlib = int(0.65 * n_pos)
    n_pos_xce = n_pos - n_pos_xlib

    if xlib_groups:
        g_idx = rng.integers(0, len(xlib_groups), size=n_pos_xlib * 2)
        got = 0
        for gi in g_idx:
            if got >= n_pos_xlib:
                break
            s, e = xlib_groups[int(gi)]
            ulibs = np.unique(libs[s:e])
            if len(ulibs) < 2:
                continue
            qlib = ulibs[int(rng.integers(0, len(ulibs)))]
            q_loc = np.flatnonzero(libs[s:e] == qlib) + s
            r_loc = np.flatnonzero(libs[s:e] != qlib) + s
            sq = int(rng.integers(1, min(3, len(q_loc)) + 1))
            q_pick = rng.choice(q_loc, size=sq, replace=False)
            q_comps = set(comps[q_pick].tolist())
            r_ok = [idx for idx in r_loc if int(comps[idx]) not in q_comps]
            if not r_ok:
                continue
            sr = int(rng.integers(1, min(10, len(r_ok)) + 1))
            r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
            raw_bags.append(_make_pairs(spec_rows[q_pick], spec_rows[r_pick]))
            raw_labels.append(1.0)
            raw_kinds.append(1)
            got += 1

    if multi_groups:
        g_idx = rng.integers(0, len(multi_groups), size=n_pos_xce * 3)
        got = 0
        for gi in g_idx:
            if got >= n_pos_xce:
                break
            s, e = multi_groups[int(gi)]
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
                continue
            sr = int(rng.integers(1, min(8, len(r_ok)) + 1))
            r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
            raw_bags.append(_make_pairs(spec_rows[q_pick], spec_rows[r_pick]))
            raw_labels.append(1.0)
            raw_kinds.append(2)
            got += 1

    # 2. Tanimoto-high structural isomer hard negatives (0.55 <= Tan <= 0.98, |dM| <= 0.02 Da, key_q != key_r)
    #    AND general 20-mDa isobaric hard negatives
    cand_tan: list[tuple[np.ndarray, np.ndarray]] = []
    cand_tan_vals: list[float] = []
    cand_iso: list[tuple[np.ndarray, np.ndarray]] = []
    n_cand_iso = int(n_iso_neg * 2.2)

    t_mine = time.monotonic()
    for pval in (1, -1):
        g_sub = np.flatnonzero(group_pol == pval)
        if len(g_sub) < 2:
            continue
        ord_m = g_sub[np.argsort(group_neutral[g_sub])].astype(np.int32)
        nm_sorted = group_neutral[ord_m]
        lo = np.searchsorted(nm_sorted, nm_sorted - 0.02, side="left").astype(np.int32)
        hi = np.searchsorted(nm_sorted, nm_sorted + 0.02, side="right").astype(np.int32)
        has_nbr = np.flatnonzero((hi - lo) >= 2).astype(np.int32)
        if len(has_nbr) == 0:
            continue

        share = len(g_sub) / max(1, len(all_groups))

        # 2a. Tanimoto-high structural isomer mining in Numba
        if n_tan_neg > 0:
            # Oversample anchors by 3.5x since not every 20-mDa window has a Tan>=0.55 neighbor
            n_anchors = int(n_tan_neg * 3.5 * share) + 200
            anchors = rng.choice(has_nbr, size=n_anchors, replace=True).astype(np.int32)
            mg1, mg2, mtan = _mine_tanimoto_hard_neighbors(
                ord_m, lo, hi, group_fp, group_pop, group_key_id, anchors, tan_lo, tan_hi
            )
            valid_m = np.flatnonzero(mg1 >= 0)
            for idx in valid_m:
                g1 = int(mg1[idx])
                g2 = int(mg2[idx])
                s1, e1 = all_groups[g1]
                s2, e2 = all_groups[g2]
                q_pick = rng.choice(np.arange(s1, e1), size=int(rng.integers(1, min(3, e1 - s1) + 1)), replace=False)
                r_pick = rng.choice(np.arange(s2, e2), size=int(rng.integers(1, min(10, e2 - s2) + 1)), replace=False)
                cand_tan.append(_make_pairs(spec_rows[q_pick], spec_rows[r_pick]))
                cand_tan_vals.append(float(mtan[idx]))

        # 2b. Random 20-mDa isobaric hard negatives
        target_p = int(n_cand_iso * share) + 100
        picks = rng.choice(has_nbr, size=target_p, replace=True)
        for pos in picks:
            g1 = int(ord_m[pos])
            j = int(rng.integers(lo[pos], hi[pos]))
            if j == pos:
                j = lo[pos] + ((j - lo[pos] + 1) % (hi[pos] - lo[pos]))
            g2 = int(ord_m[j])
            if group_key_id[g1] == group_key_id[g2]:
                continue
            s1, e1 = all_groups[g1]
            s2, e2 = all_groups[g2]
            q_pick = rng.choice(np.arange(s1, e1), size=int(rng.integers(1, min(3, e1 - s1) + 1)), replace=False)
            r_pick = rng.choice(np.arange(s2, e2), size=int(rng.integers(1, min(10, e2 - s2) + 1)), replace=False)
            cand_iso.append(_make_pairs(spec_rows[q_pick], spec_rows[r_pick]))
    mine_s = time.monotonic() - t_mine

    def _filter_by_peaks(cands: list[tuple[np.ndarray, np.ndarray]], target: int, hard_frac: float) -> np.ndarray:
        if not cands or target <= 0:
            return np.empty(0, dtype=np.int64)
        h_qa = np.concatenate([b[0] for b in cands])
        h_rb = np.concatenate([b[1] for b in cands])
        h_off = np.zeros(len(cands) + 1, dtype=np.int64)
        for i, b in enumerate(cands):
            h_off[i + 1] = h_off[i] + len(b[0])
        _, _, _, h_nm = extract_scan_pair_features(h_qa, h_rb, store, store, t_max=1)
        bag_max_nm = np.array([int(h_nm[h_off[i] : h_off[i + 1]].max()) for i in range(len(cands))])
        hard_idx = np.flatnonzero(bag_max_nm >= 2)
        easy_idx = np.flatnonzero(bag_max_nm < 2)
        n_take_hard = min(len(hard_idx), int(hard_frac * target))
        n_take_easy = min(len(easy_idx), target - n_take_hard)
        # If easy_idx is short, top up from remaining hard_idx
        if n_take_hard + n_take_easy < target and len(hard_idx) > n_take_hard:
            n_take_hard = min(len(hard_idx), target - n_take_easy)
        return np.concatenate([
            rng.choice(hard_idx, size=n_take_hard, replace=False) if n_take_hard else np.empty(0, np.int64),
            rng.choice(easy_idx, size=n_take_easy, replace=False) if n_take_easy else np.empty(0, np.int64),
        ])

    chosen_tan = _filter_by_peaks(cand_tan, n_tan_neg, hard_frac=0.80)
    tan_taken_vals = [cand_tan_vals[int(i)] for i in chosen_tan]
    for idx in chosen_tan:
        raw_bags.append(cand_tan[int(idx)])
        raw_labels.append(0.0)
        raw_kinds.append(3)

    # Top up iso_neg if tan_neg came in slightly below target
    iso_target = n_iso_neg + max(0, n_tan_neg - len(chosen_tan))
    chosen_iso = _filter_by_peaks(cand_iso, iso_target, hard_frac=0.75)
    for idx in chosen_iso:
        raw_bags.append(cand_iso[int(idx)])
        raw_labels.append(0.0)
        raw_kinds.append(0)

    # 3. SwapGuard permuted-spectrum negatives (unrelated random pairs)
    n_g = len(all_groups)
    g1s = rng.integers(0, n_g, size=n_sg_neg)
    g2s = rng.integers(0, n_g, size=n_sg_neg)
    for g1, g2 in zip(g1s, g2s, strict=True):
        if group_key_id[int(g1)] == group_key_id[int(g2)]:
            g2 = (int(g2) + 1) % n_g
        s1, e1 = all_groups[int(g1)]
        s2, e2 = all_groups[int(g2)]
        q_pick = rng.choice(np.arange(s1, e1), size=int(rng.integers(1, min(3, e1 - s1) + 1)), replace=False)
        r_pick = rng.choice(np.arange(s2, e2), size=int(rng.integers(1, min(8, e2 - s2) + 1)), replace=False)
        raw_bags.append(_make_pairs(spec_rows[q_pick], spec_rows[r_pick]))
        raw_labels.append(0.0)
        raw_kinds.append(-1)

    stats = {
        "fp_cov": round(fp_cov, 4),
        "fp_load_s": round(fp_s, 2),
        "tan_mine_s": round(mine_s, 2),
        "tan_cand_n": len(cand_tan),
        "tan_taken_n": int(len(chosen_tan)),
        "tan_median": round(float(np.median(tan_taken_vals)), 3) if tan_taken_vals else 0.0,
        "iso_taken_n": int(len(chosen_iso)),
    }
    return raw_bags, np.asarray(raw_labels, dtype=np.float32), np.asarray(raw_kinds, dtype=np.int8), stats


class _PackedBagDataset:
    """Compact RAM-resident bag dataset with exact pre-truncation `bag_match_frac` and top-`m_max` selection."""

    def __init__(
        self,
        bags: list[tuple[np.ndarray, np.ndarray]],
        labels: np.ndarray,
        kinds: np.ndarray,
        store: SpectrumStore,
        t_max: int,
        m_max: int,
    ) -> None:
        self.labels = labels
        self.kinds = kinds
        self.n_bags = len(bags)
        all_qa = np.concatenate([b[0] for b in bags])
        all_rb = np.concatenate([b[1] for b in bags])
        raw_off = np.zeros(self.n_bags + 1, dtype=np.int64)
        for i, b in enumerate(bags):
            raw_off[i + 1] = raw_off[i] + len(b[0])

        # Deduplicate scan pairs before Numba extraction
        pair_df = pl.DataFrame({"q": all_qa, "r": all_rb})
        uniq = pair_df.unique().sort("q", "r").with_row_index("_pid")
        raw_pids = pair_df.join(uniq, on=["q", "r"], how="left", validate="m:1")["_pid"].to_numpy().astype(np.int32)
        u_qa = uniq["q"].to_numpy().astype(np.int64)
        u_rb = uniq["r"].to_numpy().astype(np.int64)

        pf, pm, pc, nm = extract_scan_pair_features(u_qa, u_rb, store, store, t_max=t_max)
        pre = pre_rank_score(pc)

        # Exact train/eval parity: compute pre-truncation compatible-scan consistency fractions,
        # then keep top `m_max` by `pre_rank_score`
        self.compat_pol_match_frac = np.zeros(self.n_bags, dtype=np.float32)
        self.compat_add_match_frac = np.zeros(self.n_bags, dtype=np.float32)
        self.bag_off = np.zeros(self.n_bags + 1, dtype=np.int64)
        kept_pids: list[np.ndarray] = []
        same_add_all = pc[:, 21]
        same_pol_all = pc[:, 22]
        for i in range(self.n_bags):
            s = raw_off[i]
            e = raw_off[i + 1]
            pids = raw_pids[s:e]
            pol_mf, add_mf = compute_compat_match_fracs(nm[pids], same_pol_all[pids], same_add_all[pids])
            self.compat_pol_match_frac[i] = pol_mf
            self.compat_add_match_frac[i] = add_mf
            if len(pids) > m_max:
                order = np.argsort(-pre[pids])[:m_max]
                pids = pids[order]
            kept_pids.append(pids)
            self.bag_off[i + 1] = self.bag_off[i] + len(pids)
        self.bag_pids = np.concatenate(kept_pids) if kept_pids else np.empty(0, dtype=np.int32)

        self.peak_feats = pf.astype(np.float16)
        self.peak_mask = pm
        self.pair_ctx = pc.astype(np.float16)
        self.n_matched = nm

    def get_batch(self, idxs: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        bs = len(idxs)
        lens = self.bag_off[idxs + 1] - self.bag_off[idxs]
        m_cur = int(lens.max())
        t_max = self.peak_feats.shape[1]
        fp = self.peak_feats.shape[2]
        fc = self.pair_ctx.shape[1]

        pf_b = np.zeros((bs, m_cur, t_max, fp), dtype=np.float16)
        pm_b = np.zeros((bs, m_cur, t_max), dtype=np.bool_)
        pc_b = np.zeros((bs, m_cur, fc), dtype=np.float16)
        msk_b = np.zeros((bs, m_cur), dtype=np.bool_)
        has_pk = np.zeros(bs, dtype=np.bool_)

        for i, bi in enumerate(idxs):
            s = self.bag_off[bi]
            e = self.bag_off[bi + 1]
            k = e - s
            pids = self.bag_pids[s:e]
            pf_b[i, :k] = self.peak_feats[pids]
            pm_b[i, :k] = self.peak_mask[pids]
            pc_b[i, :k] = self.pair_ctx[pids]
            msk_b[i, :k] = True
            has_pk[i] = bool(self.n_matched[pids].max() > 0)

        return (
            torch.from_numpy(pf_b).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(pm_b).to(device, non_blocking=True),
            torch.from_numpy(pc_b).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(msk_b).to(device, non_blocking=True),
            torch.from_numpy(has_pk).to(device, non_blocking=True),
            torch.from_numpy(self.compat_pol_match_frac[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.compat_add_match_frac[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.labels[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.kinds[idxs]).to(device, non_blocking=True),
        )


def _compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[m].mean()) - float(y[m].mean()))
    return float(ece)


@torch.no_grad()
def _predict_val_logits(model: C1NeuralMatcher, ds: _PackedBagDataset, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    logits = np.empty(ds.n_bags, dtype=np.float32)
    amp = device.type == "cuda"
    for i0 in range(0, ds.n_bags, batch_size):
        idxs = np.arange(i0, min(i0 + batch_size, ds.n_bags))
        pf, pm, pc, msk, hpk, pol_mf, add_mf, _, _ = ds.get_batch(idxs, device)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            bl, _ = model(
                pf,
                pm,
                pc,
                msk,
                has_any_peak_match=hpk,
                compat_pol_match_frac=pol_mf,
                compat_add_match_frac=add_mf,
            )
        logits[i0 : i0 + len(idxs)] = bl.float().cpu().numpy()
    return logits


def _eval_val_dataset(model: C1NeuralMatcher, ds: _PackedBagDataset, device: torch.device, batch_size: int = 512) -> dict:
    logits = _predict_val_logits(model, ds, device, batch_size=batch_size)
    y = ds.labels
    auroc = float(roc_auc_score(y, logits))
    ap = float(average_precision_score(y, logits))

    pos_l = logits[y > 0.5]
    tan_l = logits[ds.kinds == 3]
    hard_l = logits[ds.kinds == 0]
    sg_l = logits[ds.kinds == -1]

    tau_sg01 = float(np.quantile(sg_l, 0.999)) if len(sg_l) else 0.0
    tau_tan05 = float(np.quantile(tan_l, 0.995)) if len(tan_l) else 0.0
    tau_hard05 = float(np.quantile(hard_l, 0.995)) if len(hard_l) else 0.0
    tau_cal = max(0.0, tau_sg01, tau_tan05, tau_hard05)

    return {
        "auroc": round(auroc, 5),
        "ap": round(ap, 5),
        "tpr_at_0": round(float((pos_l > 0.0).mean()), 4),
        "tan_fp_at_0": round(float((tan_l > 0.0).mean()), 4) if len(tan_l) else 0.0,
        "hard_fp_at_0": round(float((hard_l > 0.0).mean()), 4),
        "sg_fp_at_0": round(float((sg_l > 0.0).mean()), 5),
        "tau_cal": round(tau_cal, 3),
        "tpr_at_cal": round(float((pos_l > tau_cal).mean()), 4),
        "tan_fp_at_cal": round(float((tan_l > tau_cal).mean()), 4) if len(tan_l) else 0.0,
        "hard_fp_at_cal": round(float((hard_l > tau_cal).mean()), 4),
        "sg_fp_at_cal": round(float((sg_l > tau_cal).mean()), 5),
    }


def _fit_temperature_calibration(model: C1NeuralMatcher, ds: _PackedBagDataset, device: torch.device) -> dict:
    """Fit 2-parameter Platt/temperature scaling `(cal_temp, cal_bias)` strictly on V4-clean selection validation."""
    logits_np = _predict_val_logits(model, ds, device)
    valid = logits_np > (ZERO_MATCH_FLOOR + 1e-3)
    y_np = ds.labels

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


def _eval_w1_fusion(
    pack,
    base_df: pl.DataFrame,
    base_col: str,
    c1_ik_df: pl.DataFrame,
    truth_in_ca_bags: set[int],
    *,
    prob_thresh: float,
    weight: float,
    min_peaks: int = 2,
    margin_mode: str = "none",
    margin_thresh: float = 0.0,
    margin_scale: float = 0.20,
) -> dict:
    """Evaluate zero-unmatched C1 fusion (additive or within-bag margin gated/soft) on W1."""
    base_agg = base_df.group_by(["bag_id", "ik14"]).agg(pl.col(base_col).max().alias("_base"))
    c1_agg = compute_c1_fusion_boost(
        c1_ik_df,
        prob_thresh=prob_thresh,
        weight=weight,
        min_peaks=min_peaks,
        margin_mode=margin_mode,
        margin_thresh=margin_thresh,
        margin_scale=margin_scale,
    )
    df = (
        pack.rows.join(base_agg, on=["bag_id", "ik14"], how="left")
        .join(c1_agg, on=["bag_id", "ik14"], how="left")
        .with_columns(
            (pl.col("_base").fill_null(-10.0) + pl.col("_boost").fill_null(0.0)).alias("_sc")
        )
    )
    per = rank_w1(pack.queries, df, ("_sc",)).filter("guarded")

    def _m(sub: pl.DataFrame) -> dict:
        return {
            "n": sub.height,
            "mrr": round(float(sub["_sc"].mean()), 5),
            "top1": round(float((sub["_sc"] == 1.0).mean()), 5),
        }

    return {
        "strict_2736": _m(per),
        "C1_175": _m(per.filter(pl.col("cls") == "C1")),
        "C2_1420": _m(per.filter(pl.col("cls") == "C2")),
        "C3_1141": _m(per.filter(pl.col("cls") == "C3")),
        "truth_IN_ca": _m(per.filter(pl.col("bag_id").is_in(list(truth_in_ca_bags)))),
        "disjoint_exact0": _m(per.filter(~pl.col("any_candidate_exact"))),
        "disjoint_1713": _m(per.filter(~pl.col("any_candidate_identity_donor"))),
        "e180": _m(per.filter(pl.col("pool") == "e180")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/c1_matcher_v3_20261201")
    ap.add_argument("--ckpt-dir", type=Path, default=RUNS / "c1_matcher/v3")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--n-pos", type=int, default=50000)
    ap.add_argument("--n-tan-neg", type=int, default=40000)
    ap.add_argument("--n-iso-neg", type=int, default=40000)
    ap.add_argument("--n-sg-neg", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[c1_matcher v3] device={device} threads={n_threads}", flush=True)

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

    # 2. Sample & extract train/val datasets (with Tanimoto-high isomer mining + exact top-m_max parity)
    t_data = time.monotonic()
    cfg = C1MatcherConfig(d_model=128, n_heads=4, n_layers=2, d_ff=256, dropout=0.10, t_max=32, m_max=DEFAULT_M_MAX)
    tr_bags, tr_y, tr_k, tr_stats = _sample_bags_from_pool(
        fit_df,
        store,
        components,
        key_to_smiles,
        morgan_root,
        n_pos=args.n_pos,
        n_tan_neg=args.n_tan_neg,
        n_iso_neg=args.n_iso_neg,
        n_sg_neg=args.n_sg_neg,
        seed=args.seed,
    )
    va_bags, va_y, va_k, va_stats = _sample_bags_from_pool(
        val_df,
        store,
        components,
        key_to_smiles,
        morgan_root,
        n_pos=4000,
        n_tan_neg=3200,
        n_iso_neg=3200,
        n_sg_neg=1600,
        seed=args.seed + 1,
    )
    tr_ds = _PackedBagDataset(tr_bags, tr_y, tr_k, store, t_max=cfg.t_max, m_max=cfg.m_max)
    va_ds = _PackedBagDataset(va_bags, va_y, va_k, store, t_max=cfg.t_max, m_max=cfg.m_max)
    data_s = time.monotonic() - t_data
    print(
        f"[data] built in {data_s:.1f}s | train={tr_ds.n_bags} bags ({len(tr_ds.n_matched)} uniq pairs) {tr_stats} "
        f"| val={va_ds.n_bags} bags ({len(va_ds.n_matched)} uniq pairs) {va_stats}",
        flush=True,
    )

    # 3. Train C1NeuralMatcher v2 with EMA + kind-aware hard-FP penalty
    model = C1NeuralMatcher(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = max(1, (tr_ds.n_bags + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=1e-5)

    best_score = -1.0
    best_val = {}
    best_state = None
    rng = np.random.default_rng(args.seed + 7)
    amp = device.type == "cuda"

    t_tr = time.monotonic()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_ds.n_bags)
        loss_sum = 0.0
        n_steps = 0
        for i0 in range(0, tr_ds.n_bags, args.batch_size):
            idxs = perm[i0 : i0 + args.batch_size]
            pf, pm, pc, msk, hpk, pol_mf, add_mf, y, kind = tr_ds.get_batch(idxs, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                bl, mpl = model(
                    pf,
                    pm,
                    pc,
                    msk,
                    has_any_peak_match=hpk,
                    compat_pol_match_frac=pol_mf,
                    compat_add_match_frac=add_mf,
                )
                bce_bag = F.binary_cross_entropy_with_logits(bl, y, reduction="none")
                # Kind-aware asymmetric hard-FP penalty: stronger on Tanimoto-high isomers & SwapGuard
                fp_w = torch.where(
                    kind == 3,
                    torch.full_like(bl, 0.75),
                    torch.where(kind == -1, torch.full_like(bl, 1.0), torch.full_like(bl, 0.50)),
                )
                fp_pen = (1.0 - y) * fp_w * F.relu(bl + 0.5).pow(2)
                bce_pair = F.binary_cross_entropy_with_logits(mpl, y)
                loss = (bce_bag + fp_pen).mean() + 0.25 * bce_pair
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_e, p_m in zip(ema.parameters(), model.parameters(), strict=True):
                    p_e.data.mul_(0.995).add_(p_m.data, alpha=0.005)
            loss_sum += float(loss.item())
            n_steps += 1

        val_m = _eval_val_dataset(ema, va_ds, device)
        sel_metric = val_m["tpr_at_cal"] + 0.5 * val_m["ap"]
        if sel_metric > best_score:
            best_score = sel_metric
            best_val = val_m
            best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        if ep in (1, 3, 6, 10, 15, args.epochs):
            print(
                f"[ep {ep:02d}/{args.epochs}] loss={loss_sum/n_steps:.4f} | val_ap={val_m['ap']:.5f} "
                f"auroc={val_m['auroc']:.5f} tpr@cal={val_m['tpr_at_cal']:.4f} "
                f"(tau={val_m['tau_cal']:.2f} tanFP={val_m['tan_fp_at_cal']:.4f} "
                f"hFP={val_m['hard_fp_at_cal']:.4f} sgFP={val_m['sg_fp_at_cal']:.5f})",
                flush=True,
            )
    train_s = time.monotonic() - t_tr
    assert best_state is not None
    ema.load_state_dict(best_state)
    ema.to(device).eval()

    # 3b. Fit V4-clean selection Platt/temperature calibration on `va_ds`
    cal_info = _fit_temperature_calibration(ema, va_ds, device)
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

    del tr_ds, va_ds, tr_bags, va_bags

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
    w1_c1 = score_candidate_pairs_neural(w1_pairs, store, store, ema, device, m_max=DEFAULT_M_MAX)
    w1_score_s = time.monotonic() - t_w1
    w1_c1.write_parquet(args.out_dir / "w1_c1_scores.parquet")

    w1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/lists_s3.parquet", columns=["bag_id", "row", "ik14", "key"])
    w1_c1_ik = w1_c1.join(w1_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left")

    # Exact SwapGuard permuted-spectrum control
    from scripts.iso_rag.reference_guard import c1_pairs as _c1_pairs
    w1_bags_df = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet", columns=["bag_id", "spectra"])
    bag_ids_sorted = w1_bags_df["bag_id"].sort().to_list()
    shift_map = {bag_ids_sorted[i]: bag_ids_sorted[(i + 137) % len(bag_ids_sorted)] for i in range(len(bag_ids_sorted))}
    perm_bags = w1_bags_df.with_columns(bag_id=pl.col("bag_id").replace_strict(shift_map))
    elig_ref = meta.filter(pl.col("spec_row").cast(pl.Int64).is_in(w1_pairs["lib_row"].unique().implode()))
    sg_pairs = _c1_pairs(
        perm_bags, w1_lists.select("bag_id", "row", "key"), meta, elig_ref, components, precursor_da=0.02, cross_adduct=True
    )
    sg_c1 = score_candidate_pairs_neural(sg_pairs, store, store, ema, device, m_max=DEFAULT_M_MAX)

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

    # Standalone W1 discrimination on strict candidate bags
    w1_strict_cands = w1_c1_ik.filter(pl.col("bag_id").is_in(list(strict_bag_set))).join(
        strict_q.select("bag_id", "truth_key"), on="bag_id", how="left"
    ).with_columns((pl.col("key") == pl.col("truth_key")).alias("is_true"))
    w1_stand_auroc = float(roc_auc_score(w1_strict_cands["is_true"].to_numpy(), w1_strict_cands["c1_logit"].to_numpy()))
    w1_stand_ap = float(average_precision_score(w1_strict_cands["is_true"].to_numpy(), w1_strict_cands["c1_logit"].to_numpy()))
    w1_stand_bag = (
        w1_strict_cands.group_by("bag_id")
        .agg(
            pl.col("c1_logit").filter("is_true").max().alias("t_logit"),
            pl.col("c1_logit").filter(~pl.col("is_true")).max().fill_null(ZERO_MATCH_FLOOR - 1.0).alias("f_logit"),
        )
        .filter(pl.col("t_logit").is_not_null())
    )
    w1_stand_win_rate = float((w1_stand_bag["t_logit"] > w1_stand_bag["f_logit"]).mean()) if w1_stand_bag.height else 0.0

    print(
        f"[w1] scored {w1_pairs.height:,} pairs ({w1_c1.height:,} cand-bags, {len(truth_in_ca_bags)} truth_IN_ca) "
        f"in {w1_score_s:.2f}s (est Kaggle 400q: {w1_score_s * 400 / 2736:.2f}s) | "
        f"standalone AUROC={w1_stand_auroc:.5f} AP={w1_stand_ap:.5f} win_rate={w1_stand_win_rate*100:.2f}%",
        flush=True,
    )

    # Evaluate on SpecUni v7-arch, SpecUni v8-recycle, and v9_clean (v8_unify)
    v7_w1 = pl.read_parquet(DATA / "tmp/specuni_v7_arch_20261130/eval_full/w1.parquet")
    v8_w1 = pl.read_parquet(DATA / "tmp/specuni_v8_recycle_20261130/eval_full/w1.parquet")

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

    # (name, prob_thresh, weight, min_peaks, margin_mode, margin_thresh, margin_scale)
    sweeps = [
        # Additive v2-compatible baselines
        ("add_p0.25_w15", 0.25, 15.0, 2, "none", 0.0, 0.20),
        ("add_p0.50_w20", 0.50, 20.0, 2, "none", 0.0, 0.20),
        ("add_p0.65_w25", 0.65, 25.0, 2, "none", 0.0, 0.20),
        ("add_p0.80_w35", 0.80, 35.0, 2, "none", 0.0, 0.20),
        # Hard within-bag relative-margin gated fusion
        ("gate_p0.35_m0.10_w25", 0.35, 25.0, 2, "gate", 0.10, 0.20),
        ("gate_p0.45_m0.10_w30", 0.45, 30.0, 2, "gate", 0.10, 0.20),
        ("gate_p0.50_m0.10_w30", 0.50, 30.0, 2, "gate", 0.10, 0.20),
        ("gate_p0.50_m0.15_w30", 0.50, 30.0, 2, "gate", 0.15, 0.20),
        ("gate_p0.60_m0.10_w35", 0.60, 35.0, 2, "gate", 0.10, 0.20),
        ("gate_p0.60_m0.15_w35", 0.60, 35.0, 2, "gate", 0.15, 0.20),
        ("gate_p0.65_m0.15_w40", 0.65, 40.0, 2, "gate", 0.15, 0.20),
        ("gate_p0.70_m0.15_w45", 0.70, 45.0, 2, "gate", 0.15, 0.20),
        # Soft within-bag relative-margin weighted fusion
        ("soft_p0.30_s0.20_w25", 0.30, 25.0, 2, "soft", 0.0, 0.20),
        ("soft_p0.40_s0.20_w30", 0.40, 30.0, 2, "soft", 0.0, 0.20),
        ("soft_p0.50_s0.20_w35", 0.50, 35.0, 2, "soft", 0.0, 0.20),
        ("soft_p0.60_s0.25_w40", 0.60, 40.0, 2, "soft", 0.0, 0.25),
        # Pure margin-excess fusion
        ("exc_p0.50_m0.10_w30", 0.50, 30.0, 2, "excess", 0.10, 0.20),
        ("exc_p0.60_m0.15_w40", 0.60, 40.0, 2, "excess", 0.15, 0.20),
    ]

    v7_results = {
        "baseline": _eval_w1_fusion(pack, v7_w1, "specuni_rag", w1_c1_ik.head(0), truth_in_ca_bags, prob_thresh=1.0, weight=0.0)
    }
    v8_results = {
        "baseline": _eval_w1_fusion(pack, v8_w1, "specuni_rag", w1_c1_ik.head(0), truth_in_ca_bags, prob_thresh=1.0, weight=0.0)
    }
    v9_results = {
        "baseline": _eval_w1_fusion(pack, v9_w1, "v9_clean", w1_c1_ik.head(0), truth_in_ca_bags, prob_thresh=1.0, weight=0.0)
    }
    sg_results = {}
    for name, p_thr, w, mp, mmode, mthr, mscale in sweeps:
        v7_results[name] = _eval_w1_fusion(
            pack, v7_w1, "specuni_rag", w1_c1_ik, truth_in_ca_bags,
            prob_thresh=p_thr, weight=w, min_peaks=mp, margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale,
        )
        v8_results[name] = _eval_w1_fusion(
            pack, v8_w1, "specuni_rag", w1_c1_ik, truth_in_ca_bags,
            prob_thresh=p_thr, weight=w, min_peaks=mp, margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale,
        )
        v9_results[name] = _eval_w1_fusion(
            pack, v9_w1, "v9_clean", w1_c1_ik, truth_in_ca_bags,
            prob_thresh=p_thr, weight=w, min_peaks=mp, margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale,
        )
        sg_boost = compute_c1_fusion_boost(
            sg_strict, prob_thresh=p_thr, weight=w, min_peaks=mp,
            margin_mode=mmode, margin_thresh=mthr, margin_scale=mscale, id_col="key",
        )
        fp_bags = sg_boost.filter(pl.col("_boost") > 0.0)["bag_id"].n_unique() if not sg_boost.is_empty() else 0
        sg_results[name] = {"fp_bags": int(fp_bags), "fp_pct": round(100.0 * fp_bags / strict_q.height, 4)}

    # 5. NP500-k128 zero-degradation check (V4-clean: eval_blocked keys excluded from reference library)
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
    np_c1 = score_candidate_pairs_neural(np_pairs, np_qstore, store, ema, device, m_max=DEFAULT_M_MAX)
    np_c1_ik = np_c1.join(np_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left")

    def _mrr_np500(
        base_df: pl.DataFrame,
        c1_ik_df: pl.DataFrame,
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
        mrr = float(t.filter(pl.col("_rk") <= 25).select((1.0 / pl.col("_rk")).sum()).item() or 0.0) / float(np_bags.height)
        top1 = float(t.filter(pl.col("_rk") == 1).height) / float(np_bags.height)
        return {"mrr": round(mrr, 5), "top1": round(top1, 5)}

    v7_np = pl.read_parquet(DATA / "tmp/specuni_v7_arch_20261130/eval_full/np500_k128.parquet")
    v8_np = pl.read_parquet(DATA / "tmp/specuni_v8_recycle_20261130/eval_full/np500_k128.parquet")
    np500_res = {
        "n_pairs": int(np_pairs.height),
        "n_cand_bags": int(np_c1.height),
        "v7_baseline": _mrr_np500(v7_np, np_c1_ik.head(0), 1.0, 0.0, 2),
        "v8_baseline": _mrr_np500(v8_np, np_c1_ik.head(0), 1.0, 0.0, 2),
    }
    for name, p_thr, w, mp, mmode, mthr, mscale in sweeps:
        np500_res[f"v7_{name}"] = _mrr_np500(v7_np, np_c1_ik, p_thr, w, mp, mmode, mthr, mscale)
        np500_res[f"v8_{name}"] = _mrr_np500(v8_np, np_c1_ik, p_thr, w, mp, mmode, mthr, mscale)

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
        "v4_val_selection": best_val,
        "calibration": cal_info,
        "w1_pairs": int(w1_pairs.height),
        "w1_cand_bags": int(w1_c1.height),
        "w1_standalone": {
            "auroc": round(w1_stand_auroc, 5),
            "ap": round(w1_stand_ap, 5),
            "truth_in_ca_win_rate": round(w1_stand_win_rate, 5),
        },
        "truth_IN_ca_n": len(truth_in_ca_bags),
        "swapguard_perm_fp": sg_results,
        "v7_arch": v7_results,
        "v8_recycle": v8_results,
        "v9_clean": v9_results,
        "np500_k128": np500_res,
        "gpu_peak_gib": round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))

    v7_np_base = np500_res["v7_baseline"]["mrr"]
    print("\n=== SUMMARY (SpecUni v7-arch W1 + NP500) ===", flush=True)
    for k, r in v7_results.items():
        sg = sg_results.get(k, {"fp_bags": 0, "fp_pct": 0.0})
        np_m = np500_res.get(f"v7_{k}", np500_res["v7_baseline"])["mrr"]
        print(
            f"  {k:22s} | strict={r['strict_2736']['mrr']:.5f} (T1 {r['strict_2736']['top1']*100:.2f}%) "
            f"| C1={r['C1_175']['mrr']:.5f} (T1 {r['C1_175']['top1']*100:.2f}%) "
            f"| IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%) "
            f"| disj0={r['disjoint_exact0']['mrr']:.5f} | e180={r['e180']['mrr']:.5f} "
            f"| NP500={np_m:.5f} ({np_m - v7_np_base:+.5f}) | SG_FP={sg['fp_bags']}/{strict_q.height}",
            flush=True,
        )
    print("\n=== SUMMARY (v9_clean / v8_unify W1) ===", flush=True)
    for k, r in v9_results.items():
        np_m = np500_res.get(f"v7_{k}", np500_res["v7_baseline"])["mrr"]
        print(
            f"  {k:22s} | strict={r['strict_2736']['mrr']:.5f} (T1 {r['strict_2736']['top1']*100:.2f}%) "
            f"| C1={r['C1_175']['mrr']:.5f} (T1 {r['C1_175']['top1']*100:.2f}%) "
            f"| IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%) "
            f"| disj0={r['disjoint_exact0']['mrr']:.5f} | e180={r['e180']['mrr']:.5f} "
            f"| NP500_d={np_m - v7_np_base:+.5f}",
            flush=True,
        )
    print("\n=== SUMMARY (SpecUni v8-recycle W1) ===", flush=True)
    for k, r in v8_results.items():
        print(
            f"  {k:22s} | strict={r['strict_2736']['mrr']:.5f} (T1 {r['strict_2736']['top1']*100:.2f}%) "
            f"| C1={r['C1_175']['mrr']:.5f} (T1 {r['C1_175']['top1']*100:.2f}%) "
            f"| IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%) "
            f"| disj0={r['disjoint_exact0']['mrr']:.5f} | e180={r['e180']['mrr']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
