"""Streaming V4-clean 235k-owner multi-scan bag generator for SpecUni-10xData.

Reuses existing precomputed `switch-pack/packed` (3.54M fragment graphs, ZERO RDKit!)
and `data/e2s/kmine2/spectra` (1.90M kept scans) under strictest V4 zero-exposure closure
(`casmi.treecross.bienc._build_strict_v4_blocked`: 77,019 blocked keys, 29,229 blocked owners,
477,600 blocked copy scans + CLEAN_SERIES).

Yields ~235k strictly V4-clean positive owners (~16.3x more structures than `lists-s3-strict`'s
14.4k positive bags) with 1.58M clean scans, hard same-formula (corpus-vs-corpus + DB universe)
and 10-ppm mass-matched cross-formula negatives, plus calibrated ABSENT bags for Head 4.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit, prange

from casmi.data.domains import DOMAINS
from casmi.e2s.kpack import PackedSpectra
from casmi.specuni.data import DOMAIN_REBALANCE_WEIGHTS, ROOT

TANIMOTO_HARD_K = 24
DEFAULT_TANIMOTO_HARD_DIR = Path("data/cache/specuni_tanimoto_hard_v4_k24")


@njit(cache=True)
def _popcnt64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(parallel=True, cache=True)
def _popcount_fp_matrix(fp: np.ndarray) -> np.ndarray:
    """Compute exact bit popcount for `(N, 32)` packed uint64 Morgan2-2048 fingerprints."""
    n = fp.shape[0]
    out = np.empty(n, dtype=np.int32)
    for i in prange(n):
        c = np.int32(0)
        for w in range(32):
            c += _popcnt64(fp[i, w])
        out[i] = c
    return out


@njit(parallel=True, cache=True)
def _mine_topk_tanimoto_same_formula(
    owner_row: np.ndarray,
    owner_kh: np.ndarray,
    owner_grp_idx: np.ndarray,
    owner_fp: np.ndarray,
    owner_pop: np.ndarray,
    cand_grp_off: np.ndarray,
    cand_row: np.ndarray,
    cand_kh: np.ndarray,
    cand_fp: np.ndarray,
    cand_pop: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Numba-parallel top-K highest-Tanimoto same-formula rivals per owner (deduped by key_hash & row)."""
    n_owners = owner_row.shape[0]
    out_rows = np.full((n_owners, k), -1, dtype=np.int32)
    out_tan = np.zeros((n_owners, k), dtype=np.float32)

    for i in prange(n_owners):
        g_idx = owner_grp_idx[i]
        if g_idx < 0:
            continue
        opop = owner_pop[i]
        if opop <= 0:
            continue
        lo = cand_grp_off[g_idx]
        hi = cand_grp_off[g_idx + 1]
        if hi <= lo:
            continue

        o_r = owner_row[i]
        o_k = owner_kh[i]
        top_r = np.full(k, -1, dtype=np.int32)
        top_k = np.zeros(k, dtype=np.int64)
        top_t = np.full(k, -1.0, dtype=np.float32)
        n_fill = 0
        min_pos = 0
        min_val = -1.0

        for j in range(lo, hi):
            cr = cand_row[j]
            ck = cand_kh[j]
            if cr == o_r or ck == o_k:
                continue
            cpop = cand_pop[j]
            if cpop <= 0:
                continue
            inter = np.int32(0)
            for w in range(32):
                inter += _popcnt64(owner_fp[i, w] & cand_fp[j, w])
            denom = opop + cpop - inter
            tan = np.float32(inter) / np.float32(denom) if denom > 0 else np.float32(0.0)

            # Check key_hash deduplication in current top-k buffer
            dup_pos = -1
            for t in range(n_fill):
                if top_k[t] == ck:
                    dup_pos = t
                    break
            if dup_pos >= 0:
                if tan > top_t[dup_pos]:
                    top_t[dup_pos] = tan
                    top_r[dup_pos] = cr
                    if n_fill == k and dup_pos == min_pos:
                        # Recompute minimum
                        mp = 0
                        mv = top_t[0]
                        for t in range(1, k):
                            if top_t[t] < mv:
                                mv = top_t[t]
                                mp = t
                        min_pos = mp
                        min_val = mv
                continue

            if n_fill < k:
                top_r[n_fill] = cr
                top_k[n_fill] = ck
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
                top_r[min_pos] = cr
                top_k[min_pos] = ck
                top_t[min_pos] = tan
                mp = 0
                mv = top_t[0]
                for t in range(1, k):
                    if top_t[t] < mv:
                        mv = top_t[t]
                        mp = t
                min_pos = mp
                min_val = mv

        # Insertion sort descending by Tanimoto (k <= 24)
        for a in range(1, n_fill):
            kr = top_r[a]
            kt = top_t[a]
            b = a - 1
            while b >= 0 and top_t[b] < kt:
                top_r[b + 1] = top_r[b]
                top_t[b + 1] = top_t[b]
                b -= 1
            top_r[b + 1] = kr
            top_t[b + 1] = kt

        for a in range(n_fill):
            out_rows[i, a] = top_r[a]
            out_tan[i, a] = top_t[a]

    return out_rows, out_tan


def build_tanimoto_hard_index(
    *,
    root: Path = ROOT,
    out_dir: Path | None = None,
    k: int = TANIMOTO_HARD_K,
    packed_dir: Path | None = None,
    spectra: PackedSpectra | None = None,
) -> dict:
    """Build & persist strictly V4-clean top-K Tanimoto same-formula rival index (~15s CPU, ZERO RDKit).

    Uses ONLY precomputed `data/e2s/isomers/fp.npy` (`prow >= 0`) and
    `data/cache/rdkit-2026.03.3/morgan2-2048` (`FingerprintCache`) under the exact same
    `_build_strict_v4_blocked` closure as `V4ExpandedBagSource.load`.
    """
    import polars as pl
    import pyarrow as pa
    import pyarrow.compute as pc

    from casmi.cache import FingerprintCache
    from casmi.inverse.catalogue import _morgan_chunk
    from casmi.isoformer.querynet import pack_morgan
    from casmi.treecross.bienc import _build_strict_v4_blocked

    t0 = time.monotonic()
    root = Path(root)
    if out_dir is None:
        out_dir = root / DEFAULT_TANIMOTO_HARD_DIR
    out_dir = Path(out_dir)
    if packed_dir is None:
        packed_dir = root / "data/tmp/iso_unified_20261124/switch-pack/packed"
    if spectra is None:
        spectra = PackedSpectra.load(root / "data/e2s/kmine2/spectra")

    status = np.load(packed_dir / "status.npy", mmap_mode="r")
    blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, blk_receipt = _build_strict_v4_blocked(root)
    n_spec = len(spectra.kept)
    scan_ok = np.asarray(spectra.kept, dtype=np.bool_).copy()
    if cs_spec_mask is not None:
        m_len = min(n_spec, len(cs_spec_mask))
        scan_ok[:m_len] &= ~np.asarray(cs_spec_mask[:m_len], dtype=np.bool_)
    if v4_copy_scans is not None and len(v4_copy_scans) > 0:
        vc = v4_copy_scans[(v4_copy_scans >= 0) & (v4_copy_scans < n_spec)]
        scan_ok[vc] = False

    # 1. Exact V4-clean owner list (identical order & filter to V4ExpandedBagSource.load)
    mols_pq = pq.read_table(root / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
    m_ids_all = mols_pq["mol_id"].to_numpy()
    mid_to_key = dict(zip(m_ids_all.tolist(), mols_pq["key"].to_pylist(), strict=True))
    mid_to_smi = dict(zip(m_ids_all.tolist(), mols_pq["smiles"].to_pylist(), strict=True))
    del mols_pq, m_ids_all

    v4_members = pq.read_table(
        root / "data/tmp/omni_np_v4_20261125/corpus/members.parquet",
        columns=["mol_id", "group", "row", "spectra"],
    )
    m_mids = v4_members["mol_id"].to_numpy()
    m_grps = v4_members["group"].to_numpy()
    m_rows = v4_members["row"].to_numpy()
    m_sp_list = v4_members["spectra"].to_pylist()
    del v4_members

    o_rows: list[int] = []
    o_grps: list[int] = []
    o_mids: list[int] = []
    o_keys: list[str] = []
    o_smis: list[str] = []
    for i in range(len(m_rows)):
        r = int(m_rows[i])
        if r < 0 or r >= len(status) or status[r] != 0:
            continue
        mid = int(m_mids[i])
        if mid in blocked_owners:
            continue
        key = mid_to_key.get(mid)
        if not key or key in blocked_keys:
            continue
        raw_ss = m_sp_list[i]
        if not raw_ss:
            continue
        if not any(0 <= int(s) < n_spec and scan_ok[int(s)] for s in raw_ss):
            continue
        o_rows.append(r)
        o_grps.append(int(m_grps[i]))
        o_mids.append(mid)
        o_keys.append(key)
        o_smis.append(str(mid_to_smi.get(mid, "") or ""))
    del m_sp_list, mid_to_key, mid_to_smi

    owner_row = np.asarray(o_rows, dtype=np.int32)
    owner_grp = np.asarray(o_grps, dtype=np.int32)
    owner_mol_id = np.asarray(o_mids, dtype=np.int64)
    owner_kh = _hash_keys_array(o_keys)
    del o_rows, o_grps, o_mids, o_keys

    # 2. Load owner Morgan2-2048 fingerprints from persistent cache (ZERO RDKit)
    morgan_root = root / "data/cache/rdkit-2026.03.3/morgan2-2048"
    mc = FingerprintCache(morgan_root, _morgan_chunk, val_dtype=None)
    idx_arr, _, off_arr = mc.arrays()

    def _lookup_morgan_for_smiles(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
        n = len(smis)
        fp_out = np.zeros((n, 32), dtype=np.uint64)
        pop_out = np.zeros(n, dtype=np.int32)
        uniq = list(dict.fromkeys(s for s in smis if s))
        if not uniq:
            return fp_out, pop_out
        found = mc.found(pl.Series("smiles", uniq, dtype=pl.String))
        if found.is_empty():
            return fp_out, pop_out
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        n_u = len(f_rows)
        u_fp = np.zeros((n_u, 32), dtype=np.uint64)
        u_pop = (off_arr[f_rows + 1] - off_arr[f_rows]).astype(np.int32)
        for c0 in range(0, n_u, 32768):
            c1 = min(c0 + 32768, n_u)
            u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, f_rows[c0:c1])
        s2u = {s: idx for idx, s in enumerate(f_smis)}
        for i, s in enumerate(smis):
            ui = s2u.get(s)
            if ui is not None:
                fp_out[i] = u_fp[ui]
                pop_out[i] = u_pop[ui]
        return fp_out, pop_out

    owner_fp, owner_pop = _lookup_morgan_for_smiles(o_smis)
    del o_smis

    # 3. Load unblocked kmine2/pool rows (exact same V4 blocked_keys + status==0 filter as universe.parquet)
    pool_pq = pq.read_table(root / "data/e2s/kmine2/pool.parquet", columns=["group", "row", "key", "prow", "smiles"])
    blk_pa = pa.array(list(blocked_keys), type=pa.string())
    not_blk = pc.invert(pc.is_in(pool_pq["key"], value_set=blk_pa)).to_numpy(zero_copy_only=False)
    p_rows_raw = pool_pq["row"].to_numpy()
    row_ok = (p_rows_raw >= 0) & (p_rows_raw < len(status))
    st_ok = np.zeros(len(p_rows_raw), dtype=np.bool_)
    st_ok[row_ok] = status[p_rows_raw[row_ok]] == 0
    # Only keep groups that contain at least one clean owner!
    owner_grp_set = set(owner_grp.tolist())
    p_grps_raw = pool_pq["group"].to_numpy()
    grp_pa = pa.array(sorted(owner_grp_set), type=pa.int64())
    in_ogrp = pc.is_in(pool_pq["group"], value_set=grp_pa).to_numpy(zero_copy_only=False)

    u_ok = np.asarray(not_blk, dtype=np.bool_) & st_ok & np.asarray(in_ogrp, dtype=np.bool_)
    u_idx = np.flatnonzero(u_ok)
    u_grps = p_grps_raw[u_idx].astype(np.int32)
    u_rows = p_rows_raw[u_idx].astype(np.int32)
    u_prows = pool_pq["prow"].to_numpy()[u_idx].astype(np.int64)
    u_key_col = pool_pq["key"].take(pa.array(u_idx, type=pa.int64()))
    u_smi_col = pool_pq["smiles"].take(pa.array(u_idx, type=pa.int64()))
    del pool_pq, blk_pa, not_blk, row_ok, st_ok, grp_pa, in_ogrp, u_ok, u_idx

    u_kh = np.empty(len(u_rows), dtype=np.int64)
    for c0 in range(0, len(u_rows), 65536):
        c1 = min(c0 + 65536, len(u_rows))
        u_kh[c0:c1] = _hash_keys_array(u_key_col.slice(c0, c1 - c0).to_pylist())
    del u_key_col

    # 3a. Direct packed uint64 lookup from isomers/fp.npy for prow >= 0 (sorted sequential read!)
    u_fp = np.zeros((len(u_rows), 32), dtype=np.uint64)
    u_pop = np.zeros(len(u_rows), dtype=np.int32)
    has_prow = np.flatnonzero(u_prows >= 0)
    if len(has_prow) > 0:
        iso_fp = np.load(root / "data/e2s/isomers/fp.npy", mmap_mode="r")
        pr_vals = u_prows[has_prow]
        ord_pr = np.argsort(pr_vals, kind="mergesort")
        sorted_idx = has_prow[ord_pr]
        sorted_pr = pr_vals[ord_pr]
        for c0 in range(0, len(sorted_pr), 65536):
            c1 = min(c0 + 65536, len(sorted_pr))
            blk_fp = np.asarray(iso_fp[sorted_pr[c0:c1]], dtype=np.uint64)
            u_fp[sorted_idx[c0:c1]] = blk_fp
            u_pop[sorted_idx[c0:c1]] = _popcount_fp_matrix(blk_fp)
        del iso_fp, pr_vals, ord_pr, sorted_idx, sorted_pr

    # 3b. Morgan2-2048 cache lookup for prow < 0
    no_prow = np.flatnonzero(u_prows < 0)
    if len(no_prow) > 0:
        np_smis = [str(s or "") for s in u_smi_col.take(pa.array(no_prow, type=pa.int64())).to_pylist()]
        np_fp, np_pop = _lookup_morgan_for_smiles(np_smis)
        u_fp[no_prow] = np_fp
        u_pop[no_prow] = np_pop
        del np_smis, np_fp, np_pop
    del u_smi_col, u_prows

    # Keep only universe rows with valid FP (pop > 0) and merge with clean corpus owners
    u_has_fp = u_pop > 0
    c_grp = np.concatenate([u_grps[u_has_fp], owner_grp])
    c_row = np.concatenate([u_rows[u_has_fp], owner_row])
    c_kh = np.concatenate([u_kh[u_has_fp], owner_kh])
    c_fp = np.concatenate([u_fp[u_has_fp], owner_fp], axis=0)
    c_pop = np.concatenate([u_pop[u_has_fp], owner_pop])
    del u_grps, u_rows, u_kh, u_fp, u_pop, u_has_fp

    # Deduplicate by (group, row) and sort by group for CSR
    order = np.lexsort((c_row, c_grp))
    c_grp = c_grp[order]
    c_row = c_row[order]
    c_kh = c_kh[order]
    c_fp = c_fp[order]
    c_pop = c_pop[order]
    keep = np.ones(len(c_row), dtype=np.bool_)
    if len(c_row) > 1:
        keep[1:] = (c_grp[1:] != c_grp[:-1]) | (c_row[1:] != c_row[:-1])
    c_grp = c_grp[keep]
    c_row = c_row[keep]
    c_kh = c_kh[keep]
    c_fp = np.ascontiguousarray(c_fp[keep])
    c_pop = np.ascontiguousarray(c_pop[keep])
    del order, keep

    uniq_g, counts = np.unique(c_grp, return_counts=True)
    cand_grp_off = np.zeros(len(uniq_g) + 1, dtype=np.int64)
    np.cumsum(counts, out=cand_grp_off[1:])
    grp_to_idx = {int(g): idx for idx, g in enumerate(uniq_g.tolist())}
    owner_grp_idx = np.asarray([grp_to_idx.get(int(g), -1) for g in owner_grp.tolist()], dtype=np.int64)

    # 4. Run Numba-parallel exact Top-K Tanimoto same-formula mining
    t_mine = time.monotonic()
    hard_rows, hard_tan_f32 = _mine_topk_tanimoto_same_formula(
        owner_row,
        owner_kh,
        owner_grp_idx,
        np.ascontiguousarray(owner_fp),
        np.ascontiguousarray(owner_pop),
        cand_grp_off,
        np.ascontiguousarray(c_row),
        np.ascontiguousarray(c_kh),
        c_fp,
        c_pop,
        int(k),
    )
    mine_s = time.monotonic() - t_mine
    hard_tan = hard_tan_f32.astype(np.float16)

    # 5. Persist compactly to disk
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "owner_row.npy", owner_row)
    np.save(out_dir / "owner_mol_id.npy", owner_mol_id)
    np.save(out_dir / "hard_rows.npy", hard_rows)
    np.save(out_dir / "hard_tan.npy", hard_tan)

    valid_mask = hard_rows >= 0
    n_valid_per_owner = valid_mask.sum(axis=1)
    top1_tan = hard_tan_f32[:, 0][n_valid_per_owner > 0]
    receipt_hash = hashlib.sha256(
        json.dumps(
            {
                "k": int(blk_receipt["total_blocked_keys"]),
                "o": int(blk_receipt["total_blocked_owners"]),
                "s": int(blk_receipt["v4_copy_scans_count"]),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    meta = {
        "version": "specuni_tanimoto_hard_v4_k24_v1",
        "k": int(k),
        "n_owners": int(len(owner_row)),
        "n_owners_with_fp": int(np.count_nonzero(owner_pop > 0)),
        "n_pool_with_fp": int(len(c_row)),
        "n_owners_ge1_hard": int(np.count_nonzero(n_valid_per_owner >= 1)),
        "n_owners_ge8_hard": int(np.count_nonzero(n_valid_per_owner >= 8)),
        "n_owners_ge24_hard": int(np.count_nonzero(n_valid_per_owner >= k)),
        "mean_hard_per_owner": round(float(n_valid_per_owner.mean()), 2) if len(owner_row) else 0.0,
        "mean_top1_tanimoto": round(float(top1_tan.mean()), 4) if len(top1_tan) else 0.0,
        "median_top1_tanimoto": round(float(np.median(top1_tan)), 4) if len(top1_tan) else 0.0,
        "n_blocked_keys": int(blk_receipt["total_blocked_keys"]),
        "n_blocked_owners": int(blk_receipt["total_blocked_owners"]),
        "n_blocked_copy_scans": int(blk_receipt["v4_copy_scans_count"]),
        "v4_receipt_sha256": receipt_hash,
        "mine_s": round(mine_s, 2),
        "total_build_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _hash_key64(key: str) -> int:
    """Deterministic 64-bit signed integer hash of a metric_key for fast in-bag deduplication."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def _hash_keys_array(keys: list[str]) -> np.ndarray:
    """Vectorized-friendly conversion of string keys to int64 hashes."""
    out = np.empty(len(keys), dtype=np.int64)
    h = hashlib.blake2b
    ib = int.from_bytes
    for i, k in enumerate(keys):
        out[i] = ib(h(k.encode("utf-8"), digest_size=8).digest(), "little", signed=True)
    return out


def compute_same_formula_weights(
    base_weights: np.ndarray,
    owner_n_sf: np.ndarray,
    *,
    min_same_formula: int = 0,
    same_formula_weight_target: int = 0,
) -> np.ndarray:
    """Apply same-formula-rich weighting and optional minimum isomer threshold, normalized to mean 1.0 over active owners."""
    w = np.asarray(base_weights, dtype=np.float64).copy()
    n_sf = np.asarray(owner_n_sf, dtype=np.int64)
    if same_formula_weight_target > 0:
        w *= np.minimum(n_sf, int(same_formula_weight_target)) / float(same_formula_weight_target)
    if min_same_formula > 0:
        w[n_sf < int(min_same_formula)] = 0.0
    active = w > 0.0
    if np.any(active):
        w /= float(w[active].mean())
    return w


def apply_min_mass_filter(
    base_weights: np.ndarray,
    owner_mass: np.ndarray,
    *,
    min_mass: float = 0.0,
) -> np.ndarray:
    """Zero out owners with neutral mass `< min_mass` and renormalize active weights to mean 1.0."""
    w = np.asarray(base_weights, dtype=np.float64).copy()
    if min_mass > 0.0:
        m = np.asarray(owner_mass, dtype=np.float64)
        w[m < float(min_mass)] = 0.0
        active = w > 0.0
        if np.any(active):
            w /= float(w[active].mean())
    return w


def _build_group_csr(
    groups: np.ndarray,
    rows: np.ndarray,
    key_hashes: np.ndarray,
) -> tuple[dict[int, int], np.ndarray, np.ndarray, np.ndarray]:
    """Build compact CSR arrays indexed by `grp_to_idx[group]` for O(1) same-formula rival lookup."""
    if len(groups) == 0:
        return {}, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
    order = np.argsort(groups, kind="mergesort")
    g_s = groups[order]
    r_s = rows[order].astype(np.int32, copy=False)
    kh_s = key_hashes[order].astype(np.int64, copy=False)
    uniq_g, counts = np.unique(g_s, return_counts=True)
    off = np.zeros(len(uniq_g) + 1, dtype=np.int64)
    np.cumsum(counts, out=off[1:])
    grp_to_idx = {int(g): idx for idx, g in enumerate(uniq_g.tolist())}
    return grp_to_idx, off, r_s, kh_s


class V4ExpandedBagSource:
    """In-memory (~130 MB) streaming bag generator over 235k strictly V4-clean owners + 3.0M unblocked rivals."""

    def __init__(
        self,
        *,
        owner_row: np.ndarray,
        owner_group: np.ndarray,
        owner_mass: np.ndarray,
        owner_kh: np.ndarray,
        owner_mol_id: np.ndarray,
        owner_scan_off: np.ndarray,
        owner_scans: np.ndarray,
        owner_scan_add: np.ndarray,
        owner_weights: np.ndarray,
        corp_grp_map: dict[int, int],
        corp_grp_off: np.ndarray,
        corp_grp_rows: np.ndarray,
        corp_grp_kh: np.ndarray,
        univ_grp_map: dict[int, int],
        univ_grp_off: np.ndarray,
        univ_grp_rows: np.ndarray,
        univ_grp_kh: np.ndarray,
        mass_sorted_mass: np.ndarray,
        mass_sorted_row: np.ndarray,
        mass_sorted_grp: np.ndarray,
        mass_sorted_kh: np.ndarray,
        hard_rows: np.ndarray | None = None,
        hard_kh: np.ndarray | None = None,
        audit_receipt: dict | None = None,
    ):
        self.owner_row = np.asarray(owner_row, dtype=np.int32)
        self.owner_group = np.asarray(owner_group, dtype=np.int32)
        self.owner_mass = np.asarray(owner_mass, dtype=np.float64)
        self.owner_kh = np.asarray(owner_kh, dtype=np.int64)
        self.owner_mol_id = np.asarray(owner_mol_id, dtype=np.int64)
        self.owner_scan_off = np.asarray(owner_scan_off, dtype=np.int64)
        self.owner_scans = np.asarray(owner_scans, dtype=np.int32)
        self.owner_scan_add = np.asarray(owner_scan_add, dtype=np.int32)
        self.owner_weights = np.asarray(owner_weights, dtype=np.float64)

        self.corp_grp_map = corp_grp_map
        self.corp_grp_off = np.asarray(corp_grp_off, dtype=np.int64)
        self.corp_grp_rows = np.asarray(corp_grp_rows, dtype=np.int32)
        self.corp_grp_kh = np.asarray(corp_grp_kh, dtype=np.int64)

        self.univ_grp_map = univ_grp_map
        self.univ_grp_off = np.asarray(univ_grp_off, dtype=np.int64)
        self.univ_grp_rows = np.asarray(univ_grp_rows, dtype=np.int32)
        self.univ_grp_kh = np.asarray(univ_grp_kh, dtype=np.int64)

        self.mass_sorted_mass = np.asarray(mass_sorted_mass, dtype=np.float64)
        self.mass_sorted_row = np.asarray(mass_sorted_row, dtype=np.int32)
        self.mass_sorted_grp = np.asarray(mass_sorted_grp, dtype=np.int32)
        self.mass_sorted_kh = np.asarray(mass_sorted_kh, dtype=np.int64)

        self.hard_rows = np.asarray(hard_rows, dtype=np.int32) if hard_rows is not None else None
        self.hard_kh = np.asarray(hard_kh, dtype=np.int64) if hard_kh is not None else None

        self.audit_receipt = dict(audit_receipt or {})

    def __len__(self) -> int:
        return int(len(self.owner_row))

    @classmethod
    def load(
        cls,
        *,
        root: Path = ROOT,
        packed_dir: Path | None = None,
        spectra: PackedSpectra | None = None,
        domain_rebalance: bool = True,
        domain_weights: dict[str, float] | None = None,
        min_same_formula: int = 0,
        same_formula_weight_target: int = 0,
        min_mass: float = 0.0,
        use_tanimoto_hard: bool = False,
        tanimoto_hard_dir: Path | None = None,
    ) -> V4ExpandedBagSource:
        """Load strictly V4-clean 235k owners + 3.0M unblocked candidates from existing disk stores (~4s, ~130 MB)."""
        import pyarrow as pa
        import pyarrow.compute as pc

        from casmi.chem import formula_mass as chem_formula_mass
        from casmi.chem import parse_formula as chem_parse_formula
        from casmi.treecross.bienc import _build_strict_v4_blocked

        t0 = time.monotonic()
        root = Path(root)
        if packed_dir is None:
            packed_dir = root / "data/tmp/iso_unified_20261124/switch-pack/packed"
        if spectra is None:
            spectra = PackedSpectra.load(root / "data/e2s/kmine2/spectra")

        status = np.load(packed_dir / "status.npy", mmap_mode="r")

        # 1. Strictest V4 zero-exposure closure (W1, NP500, H1, H2, z_np, CLEAN_SERIES, Omni-V4)
        blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, blk_receipt = _build_strict_v4_blocked(root)
        n_spec = len(spectra.kept)
        scan_ok = np.asarray(spectra.kept, dtype=np.bool_).copy()
        if cs_spec_mask is not None:
            m_len = min(n_spec, len(cs_spec_mask))
            scan_ok[:m_len] &= ~np.asarray(cs_spec_mask[:m_len], dtype=np.bool_)
        if v4_copy_scans is not None and len(v4_copy_scans) > 0:
            vc = v4_copy_scans[(v4_copy_scans >= 0) & (v4_copy_scans < n_spec)]
            scan_ok[vc] = False

        # 2. Load corpus structures (mol_id -> metric_key, exact mass) and V4 corpus members
        mols_pq = pq.read_table(root / "data/corpus/structures.parquet", columns=["mol_id", "key", "mass"])
        m_ids_all = mols_pq["mol_id"].to_numpy()
        mid_to_key = dict(zip(m_ids_all.tolist(), mols_pq["key"].to_pylist(), strict=True))
        mid_to_mass = dict(zip(m_ids_all.tolist(), mols_pq["mass"].to_numpy().tolist(), strict=True))
        del mols_pq, m_ids_all

        v4_members = pq.read_table(
            root / "data/tmp/omni_np_v4_20261125/corpus/members.parquet",
            columns=["mol_id", "group", "row", "spectra"],
        )
        m_mids = v4_members["mol_id"].to_numpy()
        m_grps = v4_members["group"].to_numpy()
        m_rows = v4_members["row"].to_numpy()
        m_sp_list = v4_members["spectra"].to_pylist()
        del v4_members

        dom_ids = np.asarray(spectra.domain_id, dtype=np.int64)
        add_ids = np.asarray(spectra.adduct_id, dtype=np.int32)
        w_map = dict(DOMAIN_REBALANCE_WEIGHTS if domain_weights is None else domain_weights)

        o_rows: list[int] = []
        o_grps: list[int] = []
        o_mids: list[int] = []
        o_mass: list[float] = []
        o_keys: list[str] = []
        o_scan_off: list[int] = [0]
        o_scans: list[int] = []
        o_scan_add: list[int] = []
        o_weights: list[float] = []
        raw_dom_counts: dict[str, int] = {}
        eff_dom_sums: dict[str, float] = {}

        for i in range(len(m_rows)):
            r = int(m_rows[i])
            if r < 0 or r >= len(status) or status[r] != 0:
                continue
            mid = int(m_mids[i])
            if mid in blocked_owners:
                continue
            key = mid_to_key.get(mid)
            if not key or key in blocked_keys:
                continue
            raw_ss = m_sp_list[i]
            if not raw_ss:
                continue
            clean_ss = [int(s) for s in raw_ss if 0 <= int(s) < n_spec and scan_ok[int(s)]]
            if not clean_ss:
                continue

            o_rows.append(r)
            o_grps.append(int(m_grps[i]))
            o_mids.append(mid)
            o_mass.append(float(mid_to_mass[mid]))
            o_keys.append(key)
            o_scans.extend(clean_ss)
            o_scan_add.extend(int(add_ids[s]) for s in clean_ss)
            o_scan_off.append(len(o_scans))

            # Sampling-only domain weight (never passed to model!)
            did = int(dom_ids[clean_ss[0]])
            dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
            wi = float(w_map.get(dom_name, 1.0)) if domain_rebalance else 1.0
            o_weights.append(wi)
            raw_dom_counts[dom_name] = raw_dom_counts.get(dom_name, 0) + 1
            eff_dom_sums[dom_name] = eff_dom_sums.get(dom_name, 0.0) + wi

        del m_sp_list, mid_to_key, mid_to_mass
        owner_row = np.asarray(o_rows, dtype=np.int32)
        owner_group = np.asarray(o_grps, dtype=np.int32)
        owner_mol_id = np.asarray(o_mids, dtype=np.int64)
        owner_mass = np.asarray(o_mass, dtype=np.float64)
        owner_kh = _hash_keys_array(o_keys)
        del o_keys
        owner_weights = np.asarray(o_weights, dtype=np.float64)
        if len(owner_weights) > 0 and owner_weights.mean() > 0:
            owner_weights /= float(owner_weights.mean())

        # 3. Build corpus-vs-corpus same-formula CSR (solely from strictly V4-clean owners)
        corp_grp_map, corp_grp_off, corp_grp_rows, corp_grp_kh = _build_group_csr(
            owner_group, owner_row, owner_kh
        )

        # 4. Load kmine2/groups exact formula masses (18k rows = 0.1 MB; avoids touching 7.3 GB formula_mass.npy!)
        grp_pq = pq.read_table(root / "data/e2s/kmine2/groups.parquet", columns=["group", "formula"])
        g_ids_t = grp_pq["group"].to_numpy()
        g_forms_t = grp_pq["formula"].to_pylist()
        max_gid = int(max(g_ids_t.max(), owner_group.max() if len(owner_group) else 0)) + 1
        grp_mass_lut = np.zeros(max_gid, dtype=np.float64)
        for gid, form in zip(g_ids_t.tolist(), g_forms_t, strict=True):
            grp_mass_lut[gid] = float(chem_formula_mass(chem_parse_formula(form)))
        del grp_pq, g_ids_t, g_forms_t

        # 5. Load kmine2/universe unblocked status==0 same-formula DB rivals via Arrow C++ filter (low RSS)
        univ_pq = pq.read_table(root / "data/e2s/kmine2/universe.parquet", columns=["group", "row", "key"])
        blk_pa = pa.array(list(blocked_keys), type=pa.string())
        not_blk_mask = pc.invert(pc.is_in(univ_pq["key"], value_set=blk_pa)).to_numpy(zero_copy_only=False)
        u_rows_raw = univ_pq["row"].to_numpy()
        row_ok = (u_rows_raw >= 0) & (u_rows_raw < len(status))
        st_ok = np.zeros(len(u_rows_raw), dtype=np.bool_)
        st_ok[row_ok] = status[u_rows_raw[row_ok]] == 0
        u_ok = np.asarray(not_blk_mask, dtype=np.bool_) & st_ok
        u_idx = np.flatnonzero(u_ok)
        u_grps = univ_pq["group"].to_numpy()[u_idx].astype(np.int32)
        u_rows = u_rows_raw[u_idx].astype(np.int32)
        u_key_col = univ_pq["key"].take(pa.array(u_idx, type=pa.int64()))
        del univ_pq, blk_pa, not_blk_mask, row_ok, st_ok, u_ok, u_idx
        # Hash keys in chunks to avoid materializing a 3.1M Python string list
        u_kh = np.empty(len(u_rows), dtype=np.int64)
        chunk = 65536
        for c0 in range(0, len(u_rows), chunk):
            c1 = min(c0 + chunk, len(u_rows))
            u_kh[c0:c1] = _hash_keys_array(u_key_col.slice(c0, c1 - c0).to_pylist())
        del u_key_col

        univ_grp_map, univ_grp_off, univ_grp_rows, univ_grp_kh = _build_group_csr(u_grps, u_rows, u_kh)

        # 6. Build 10-ppm mass-sorted pool across ALL unique unblocked (universe + clean corpus) rows
        u_mass = grp_mass_lut[u_grps]
        all_rows = np.concatenate([u_rows, owner_row])
        all_grps = np.concatenate([u_grps, owner_group])
        all_kh = np.concatenate([u_kh, owner_kh])
        all_mass = np.concatenate([u_mass, owner_mass])
        _, uniq_idx = np.unique(all_rows, return_index=True)
        p_rows = all_rows[uniq_idx]
        p_grps = all_grps[uniq_idx]
        p_kh = all_kh[uniq_idx]
        p_mass = all_mass[uniq_idx]
        del all_rows, all_grps, all_kh, all_mass, uniq_idx, u_mass, grp_mass_lut

        ord_m = np.argsort(p_mass, kind="mergesort")
        mass_sorted_mass = p_mass[ord_m]
        mass_sorted_row = p_rows[ord_m]
        mass_sorted_grp = p_grps[ord_m]
        mass_sorted_kh = p_kh[ord_m]

        # 7. Exact same-formula rival count per owner & optional same-formula-rich weighting/filtering
        max_p_grp = int(max(p_grps.max() if len(p_grps) else 0, owner_group.max() if len(owner_group) else 0)) + 1
        grp_uniq_counts = np.bincount(p_grps, minlength=max_p_grp)
        owner_n_sf = np.maximum(0, grp_uniq_counts[owner_group] - 1).astype(np.int32)

        if min_same_formula > 0 or same_formula_weight_target > 0 or min_mass > 0.0:
            if min_same_formula > 0 or same_formula_weight_target > 0:
                owner_weights = compute_same_formula_weights(
                    owner_weights,
                    owner_n_sf,
                    min_same_formula=min_same_formula,
                    same_formula_weight_target=same_formula_weight_target,
                )
            if min_mass > 0.0:
                owner_weights = apply_min_mass_filter(owner_weights, owner_mass, min_mass=min_mass)
            # Recompute effective domain share after same-formula / mass filtering
            eff_dom_sums = {d: 0.0 for d in raw_dom_counts}
            for i in range(len(owner_row)):
                wi = float(owner_weights[i])
                if wi <= 0.0:
                    continue
                s_first = int(o_scans[o_scan_off[i]])
                did = int(dom_ids[s_first])
                dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
                eff_dom_sums[dom_name] = eff_dom_sums.get(dom_name, 0.0) + wi

        n_active_owners = int(np.count_nonzero(owner_weights > 0.0))
        tot_n = max(1, len(owner_row))
        tot_w = max(1e-12, sum(eff_dom_sums.values()))
        eff_mean_sf = (
            float(np.dot(owner_weights, owner_n_sf) / max(1e-12, float(owner_weights.sum())))
            if len(owner_row) > 0
            else 0.0
        )
        eff_mean_mass = (
            float(np.dot(owner_weights, owner_mass) / max(1e-12, float(owner_weights.sum())))
            if len(owner_row) > 0
            else 0.0
        )
        dom_summary = {
            d: {
                "count": int(cnt),
                "raw_share": round(cnt / tot_n, 4),
                "eff_share": round(eff_dom_sums.get(d, 0.0) / tot_w, 4),
            }
            for d, cnt in sorted(raw_dom_counts.items())
        }
        hard_rows: np.ndarray | None = None
        hard_kh: np.ndarray | None = None
        th_meta: dict | None = None
        if use_tanimoto_hard:
            th_dir = Path(tanimoto_hard_dir) if tanimoto_hard_dir is not None else (root / DEFAULT_TANIMOTO_HARD_DIR)
            if not (th_dir / "hard_rows.npy").is_file() or not (th_dir / "meta.json").is_file():
                build_tanimoto_hard_index(
                    root=root,
                    out_dir=th_dir,
                    k=TANIMOTO_HARD_K,
                    packed_dir=packed_dir,
                    spectra=spectra,
                )
            th_meta = json.loads((th_dir / "meta.json").read_text())
            th_orow = np.load(th_dir / "owner_row.npy")
            if len(th_orow) != len(owner_row) or not np.array_equal(th_orow, owner_row):
                # Rebuild cleanly if owner ordering or V4 blocked closure changed
                th_meta = build_tanimoto_hard_index(
                    root=root,
                    out_dir=th_dir,
                    k=TANIMOTO_HARD_K,
                    packed_dir=packed_dir,
                    spectra=spectra,
                )
            raw_hr = np.load(th_dir / "hard_rows.npy").astype(np.int32, copy=True)
            # Defense-in-depth V4 guard + fast row -> key_hash map via unblocked mass_sorted_row
            max_row_id = int(max(mass_sorted_row.max() if len(mass_sorted_row) else 0, raw_hr.max() if raw_hr.size else 0)) + 1
            row_to_kh_lut = np.zeros(max_row_id, dtype=np.int64)
            row_unblocked = np.zeros(max_row_id, dtype=np.bool_)
            row_to_kh_lut[mass_sorted_row] = mass_sorted_kh
            row_unblocked[mass_sorted_row] = True
            valid_hr = (raw_hr >= 0) & (raw_hr < max_row_id)
            safe_hr = np.where(valid_hr, raw_hr, 0)
            ok_hr = valid_hr & row_unblocked[safe_hr]
            hard_rows = np.where(ok_hr, raw_hr, -1).astype(np.int32, copy=False)
            hard_kh = np.where(ok_hr, row_to_kh_lut[safe_hr], 0).astype(np.int64, copy=False)
            del th_orow, raw_hr, row_to_kh_lut, row_unblocked, valid_hr, safe_hr, ok_hr

        receipt = {
            "n_owners": int(len(owner_row)),
            "n_active_owners": n_active_owners,
            "n_owners_sf_ge10": int(np.count_nonzero(owner_n_sf >= 10)),
            "n_owners_sf_ge23": int(np.count_nonzero(owner_n_sf >= 23)),
            "min_same_formula": int(min_same_formula),
            "same_formula_weight_target": int(same_formula_weight_target),
            "min_mass": float(min_mass),
            "eff_mean_same_formula": round(eff_mean_sf, 2),
            "eff_mean_mass": round(eff_mean_mass, 2),
            "n_scans": int(len(o_scans)),
            "n_universe_rivals": int(len(u_rows)),
            "n_mass_pool_mols": int(len(mass_sorted_row)),
            "n_blocked_keys": int(blk_receipt["total_blocked_keys"]),
            "n_blocked_owners": int(blk_receipt["total_blocked_owners"]),
            "n_blocked_copy_scans": int(blk_receipt["v4_copy_scans_count"]),
            "use_tanimoto_hard": bool(use_tanimoto_hard),
            "tanimoto_hard_meta": th_meta,
            "domain_rebalance": bool(domain_rebalance),
            "domain_weights": {k: round(float(v), 4) for k, v in w_map.items()},
            "domain_summary": dom_summary,
            "load_s": round(time.monotonic() - t0, 2),
        }
        return cls(
            owner_row=owner_row,
            owner_group=owner_group,
            owner_mass=owner_mass,
            owner_kh=owner_kh,
            owner_mol_id=owner_mol_id,
            owner_scan_off=np.asarray(o_scan_off, dtype=np.int64),
            owner_scans=np.asarray(o_scans, dtype=np.int32),
            owner_scan_add=np.asarray(o_scan_add, dtype=np.int32),
            owner_weights=owner_weights,
            corp_grp_map=corp_grp_map,
            corp_grp_off=corp_grp_off,
            corp_grp_rows=corp_grp_rows,
            corp_grp_kh=corp_grp_kh,
            univ_grp_map=univ_grp_map,
            univ_grp_off=univ_grp_off,
            univ_grp_rows=univ_grp_rows,
            univ_grp_kh=univ_grp_kh,
            mass_sorted_mass=mass_sorted_mass,
            mass_sorted_row=mass_sorted_row,
            mass_sorted_grp=mass_sorted_grp,
            mass_sorted_kh=mass_sorted_kh,
            hard_rows=hard_rows,
            hard_kh=hard_kh,
            audit_receipt=receipt,
        )

    def _sample_from_group(
        self,
        grp_map: dict[int, int],
        off: np.ndarray,
        rows: np.ndarray,
        khs: np.ndarray,
        grp: int,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_grps: list[int],
    ) -> int:
        if n_want <= 0:
            return 0
        g_idx = grp_map.get(grp)
        if g_idx is None:
            return 0
        lo, hi = int(off[g_idx]), int(off[g_idx + 1])
        avail = hi - lo
        if avail <= 0:
            return 0
        # Over-sample slightly to absorb key_hash collisions without scanning huge groups
        n_draw = min(avail, n_want + 4)
        if avail <= n_draw:
            idxs = np.arange(lo, hi, dtype=np.int64)
            rng.shuffle(idxs)
        else:
            idxs = lo + rng.choice(avail, size=n_draw, replace=False)
        added = 0
        for idx in idxs.tolist():
            r = int(rows[idx])
            kh = int(khs[idx])
            if kh in seen_kh or r in seen_rows:
                continue
            seen_kh.add(kh)
            seen_rows.add(r)
            out_rows.append(r)
            out_grps.append(grp)
            added += 1
            if added >= n_want:
                break
        return added

    def _sample_mass_rivals(
        self,
        mass: float,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_grps: list[int],
        *,
        prefer_diff_group: int | None = None,
    ) -> int:
        if n_want <= 0 or len(self.mass_sorted_mass) == 0:
            return 0
        added = 0
        m_arr = self.mass_sorted_mass
        r_arr = self.mass_sorted_row
        g_arr = self.mass_sorted_grp
        k_arr = self.mass_sorted_kh

        # Progressive mass window: 10 ppm -> 25 ppm -> 50 ppm -> 200 ppm -> 1.0 Da fallback
        for tol in (
            max(mass * 10e-6, 0.002),
            max(mass * 25e-6, 0.005),
            max(mass * 50e-6, 0.010),
            max(mass * 200e-6, 0.050),
            1.0,
        ):
            lo = int(np.searchsorted(m_arr, mass - tol, side="left"))
            hi = int(np.searchsorted(m_arr, mass + tol, side="right"))
            avail = hi - lo
            if avail <= 0:
                continue
            need = n_want - added
            n_draw = min(avail, max(need * 3, need + 8))
            if avail <= n_draw:
                idxs = np.arange(lo, hi, dtype=np.int64)
                rng.shuffle(idxs)
            else:
                idxs = lo + rng.choice(avail, size=n_draw, replace=False)
            for idx in idxs.tolist():
                r = int(r_arr[idx])
                kh = int(k_arr[idx])
                if kh in seen_kh or r in seen_rows:
                    continue
                g = int(g_arr[idx])
                if prefer_diff_group is not None and g == prefer_diff_group and tol <= max(mass * 25e-6, 0.005):
                    continue
                seen_kh.add(kh)
                seen_rows.add(r)
                out_rows.append(r)
                out_grps.append(g)
                added += 1
                if added >= n_want:
                    return added
        return added

    def sample_bag(
        self,
        owner_idx: int,
        rng: np.random.Generator,
        *,
        c_max: int = 24,
        s_max: int = 6,
        absent_frac: float = 0.15,
        max_corpus_neg: int = 6,
        cross_formula_prob: float = 0.50,
        tanimoto_hard_frac: float = 0.50,
    ) -> dict:
        """Stream one V4-clean multi-scan bag ready for `FastBagPacker.pack(...)`."""
        oid = int(owner_idx)
        t_row = int(self.owner_row[oid])
        t_grp = int(self.owner_group[oid])
        t_mass = float(self.owner_mass[oid])
        t_kh = int(self.owner_kh[oid])

        # 1. Sample 1..s_max clean scans (50% single-adduct multi-CE, 50% multi-adduct across owner)
        s0, s1 = int(self.owner_scan_off[oid]), int(self.owner_scan_off[oid + 1])
        scans_all = self.owner_scans[s0:s1]
        adds_all = self.owner_scan_add[s0:s1]
        n_s = len(scans_all)
        if n_s <= s_max:
            if n_s > 1 and rng.random() < 0.30:
                pick_add = adds_all[int(rng.integers(0, n_s))]
                sub = scans_all[adds_all == pick_add]
                chosen_scans = sub.tolist() if len(sub) > 0 else scans_all.tolist()
            else:
                chosen_scans = scans_all.tolist()
        else:
            if rng.random() < 0.50:
                pick_add = adds_all[int(rng.integers(0, n_s))]
                sub = scans_all[adds_all == pick_add]
                if len(sub) > s_max:
                    chosen_scans = sub[rng.choice(len(sub), size=s_max, replace=False)].tolist()
                elif len(sub) > 0:
                    chosen_scans = sub.tolist()
                else:
                    chosen_scans = scans_all[rng.choice(n_s, size=s_max, replace=False)].tolist()
            else:
                chosen_scans = scans_all[rng.choice(n_s, size=s_max, replace=False)].tolist()

        # 2. Sample K=c_max candidates: truth + Tanimoto-hard & diverse same-formula + 10-ppm mass-matched rivals
        is_absent = bool(absent_frac > 0.0 and rng.random() < absent_frac)
        n_neg_want = c_max if is_absent else max(1, c_max - 1)
        n_cross_reserve = int(rng.integers(3, 8)) if (n_neg_want >= 8 and rng.random() < cross_formula_prob) else 0
        n_same_f_want = max(0, n_neg_want - n_cross_reserve)

        seen_kh: set[int] = {t_kh}
        seen_rows: set[int] = {t_row}
        neg_rows: list[int] = []
        neg_grps: list[int] = []

        # (a0) Tanimoto-hard near-isomer same-formula rivals (50% of same-formula slots by default)
        n_hard_got = 0
        if self.hard_rows is not None and tanimoto_hard_frac > 0.0 and n_same_f_want > 0:
            n_hard_want = max(1, int(round(float(tanimoto_hard_frac) * n_same_f_want)))
            hr_row = self.hard_rows[oid]
            valid_pos = np.flatnonzero(hr_row >= 0)
            if len(valid_pos) > 0:
                if len(valid_pos) > n_hard_want:
                    pick_pos = valid_pos[rng.choice(len(valid_pos), size=n_hard_want, replace=False)]
                else:
                    pick_pos = valid_pos
                hkh_row = self.hard_kh[oid] if self.hard_kh is not None else None
                for pos in pick_pos.tolist():
                    r = int(hr_row[pos])
                    kh = int(hkh_row[pos]) if hkh_row is not None else 0
                    if r in seen_rows or (hkh_row is not None and kh in seen_kh):
                        continue
                    seen_rows.add(r)
                    if hkh_row is not None:
                        seen_kh.add(kh)
                    neg_rows.append(r)
                    neg_grps.append(t_grp)
                    n_hard_got += 1
                    if n_hard_got >= n_hard_want:
                        break

        n_div_sf_want = max(0, n_same_f_want - n_hard_got)
        # (a) Corpus-vs-corpus same-formula hard negatives (eliminates corpus-vs-DB shortcut)
        n_corp = self._sample_from_group(
            self.corp_grp_map,
            self.corp_grp_off,
            self.corp_grp_rows,
            self.corp_grp_kh,
            t_grp,
            min(max_corpus_neg, n_div_sf_want),
            seen_kh,
            seen_rows,
            rng,
            neg_rows,
            neg_grps,
        )
        # (b) DB same-formula diverse negatives from kmine2/universe
        self._sample_from_group(
            self.univ_grp_map,
            self.univ_grp_off,
            self.univ_grp_rows,
            self.univ_grp_kh,
            t_grp,
            n_div_sf_want - n_corp,
            seen_kh,
            seen_rows,
            rng,
            neg_rows,
            neg_grps,
        )
        # (c) 10-ppm (and progressive fallback) mass-matched rivals to fill up to n_neg_want
        rem = n_neg_want - len(neg_rows)
        if rem > 0:
            self._sample_mass_rivals(
                t_mass,
                rem,
                seen_kh,
                seen_rows,
                rng,
                neg_rows,
                neg_grps,
                prefer_diff_group=(t_grp if n_cross_reserve > 0 else None),
            )

        # 3. Assemble candidate list and shuffle uniformly
        if is_absent and len(neg_rows) >= 2:
            cand_rows = neg_rows[:c_max]
            cand_grps = neg_grps[:c_max]
            t_orig = -1
            has_t = False
        else:
            cand_rows = [t_row] + neg_rows[: max(0, c_max - 1)]
            cand_grps = [t_grp] + neg_grps[: max(0, c_max - 1)]
            t_orig = 0
            has_t = True

        n_c = len(cand_rows)
        perm = rng.permutation(n_c)
        rows_s = [cand_rows[i] for i in perm]
        grps_s = [cand_grps[i] for i in perm]
        # Map true group IDs to compact 0..F-1 local formula IDs
        g_local: dict[int, int] = {}
        fids_s: list[int] = []
        for g in grps_s:
            fid = g_local.get(g)
            if fid is None:
                fid = len(g_local)
                g_local[g] = fid
            fids_s.append(fid)
        t_idx = int(np.where(perm == t_orig)[0][0]) if (has_t and t_orig >= 0) else -1

        return {
            "bag_id": -(oid + 1),  # negative ID distinguishes streamed V4 bags from S3 bag_ids
            "qid": int(self.owner_mol_id[oid]),
            "rows": rows_s,
            "formula_ids": fids_s,
            "spectra": chosen_scans,
            "truth_idx": t_idx,
            "bag_has_truth": has_t and (t_idx >= 0),
        }
