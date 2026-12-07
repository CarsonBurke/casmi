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
DEFAULT_LIBOPEN2_TANIMOTO_HARD_DIR = Path("data/cache/specuni_libopen2_tanimoto_hard_v4h2_k24")
LIBOPEN2_TANIMOTO_HARD_VERSION = "specuni_libopen2_tanimoto_hard_v4h2_k24_v2"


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


def _sha256_file_fast(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PINNED_LIB2_STRUCTURES_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
PINNED_H2_EMBARGO_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"


def _v4_blocked_closure_sha256(blocked_keys: frozenset[str] | set[str]) -> str:
    """Deterministic SHA-256 digest of a blocked metric_key closure."""
    h = hashlib.sha256()
    for k in sorted(blocked_keys):
        h.update(k.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_verified_h2_library_embargo_mask(root: Path = ROOT) -> tuple[np.ndarray, dict]:
    """Load and pin-verify `h2_embargo_mask_library_open_v2.npy` against repo-pinned SHA-256 digests."""
    from casmi.specworld.data import check_unsealed

    data = Path(root) / "data"
    st_path = check_unsealed(data / "library_open_v2/structures.parquet")
    mask_path = check_unsealed(data / "splits/h2_embargo_mask_library_open_v2.npy")
    meta_path = check_unsealed(data / "splits/h2_embargo_mask_library_open_v2.json")

    mask_meta = json.loads(meta_path.read_text())
    st_sha = _sha256_file_fast(st_path)
    mask_sha = _sha256_file_fast(mask_path)
    if st_sha != PINNED_LIB2_STRUCTURES_SHA256 or st_sha != mask_meta["library_structures_sha256"]:
        raise RuntimeError(
            f"library_open_v2/structures.parquet SHA mismatch: got {st_sha}, "
            f"pinned={PINNED_LIB2_STRUCTURES_SHA256}, meta={mask_meta['library_structures_sha256']}"
        )
    if mask_sha != PINNED_H2_EMBARGO_MASK_SHA256 or mask_sha != mask_meta["mask_sha256"]:
        raise RuntimeError(
            f"h2_embargo_mask SHA mismatch: got {mask_sha}, "
            f"pinned={PINNED_H2_EMBARGO_MASK_SHA256}, meta={mask_meta['mask_sha256']}"
        )

    h2_drop = np.load(mask_path, allow_pickle=False)
    if h2_drop.dtype != np.bool_ or len(h2_drop) != int(mask_meta["n_library_rows"]):
        raise RuntimeError(f"Unexpected H2 embargo mask shape/dtype: {h2_drop.shape}, {h2_drop.dtype}")
    return h2_drop, {
        "library_structures_sha256": st_sha,
        "h2_embargo_mask_sha256": mask_sha,
        "n_library_rows": int(len(h2_drop)),
        "n_h2_drop_rows": int(h2_drop.sum()),
    }


def expand_h2_alias_closure(
    keys: list[str | None],
    train_ik14s_col: list[list[str] | None] | None,
    initial_drop_mask: np.ndarray,
) -> tuple[frozenset[str], int]:
    """Compute the full canonical fixed-point H2 alias closure across all rows.

    Seeds `drop_set` from `key` + `train_ik14s` of masked rows, then iteratively expands through
    any surviving row whose `key` or any alias in `train_ik14s` intersects `drop_set` until
    convergence (fixed point).
    """
    n_rows = len(keys)
    row_groups: list[tuple[str, ...]] = []
    drop_set: set[str] = set()
    for i in range(n_rows):
        g: list[str] = []
        k = keys[i]
        if k:
            g.append(str(k))
        if train_ik14s_col is not None:
            als = train_ik14s_col[i]
            if als:
                for a in als:
                    if a:
                        g.append(str(a))
        if not g:
            continue
        if bool(initial_drop_mask[i]):
            drop_set.update(g)
        elif len(g) > 1:
            row_groups.append(tuple(g))

    n_iters = 0
    while True:
        prev = len(drop_set)
        next_groups: list[tuple[str, ...]] = []
        for g in row_groups:
            if any(x in drop_set for x in g):
                drop_set.update(g)
            else:
                next_groups.append(g)
        row_groups = next_groups
        n_iters += 1
        if len(drop_set) == prev:
            break
    return frozenset(drop_set), n_iters


def load_h2_embargo_keys(root: Path = ROOT) -> tuple[frozenset[str], dict]:
    """Load strictly blind opaque H2 embargo keys (full canonical fixed-point `train_ik14s` closure).

    Verifies pinned SHA-256 digests of both `structures.parquet` and the embargo mask; NEVER touches sealed H2.
    """
    import polars as pl

    from casmi.specworld.data import check_unsealed

    h2_drop, base_rec = load_verified_h2_library_embargo_mask(root)
    st_path = check_unsealed(Path(root) / "data/library_open_v2/structures.parquet")
    schema_cols = set(pl.read_parquet_schema(st_path).keys())
    has_aliases = "train_ik14s" in schema_cols
    read_cols = ["key"] + (["train_ik14s"] if has_aliases else [])
    st = pl.read_parquet(st_path, columns=read_cols)
    if st.height != len(h2_drop):
        raise RuntimeError(f"structures.parquet height {st.height} != mask len {len(h2_drop)}")
    keys_list = st["key"].to_list()
    aliases_list = st["train_ik14s"].to_list() if has_aliases else None
    drop_keys, n_iters = expand_h2_alias_closure(keys_list, aliases_list, h2_drop)
    receipt = {
        **base_rec,
        "n_h2_drop_keys": int(len(drop_keys)),
        "h2_alias_closure_iters": int(n_iters),
    }
    return drop_keys, receipt


def load_v4_h2_blocked_keys(root: Path = ROOT) -> tuple[frozenset[str], dict]:
    """Return the complete strictly V4 + blind-opaque-H2 blocked metric_key closure (ZERO sealed H2 access)."""
    import polars as pl

    from casmi.specworld.data import check_unsealed
    from casmi.treecross.bienc import _build_strict_v4_blocked
    from casmi.v8_unify.replay import load_h1_panel, load_np500_panel

    root = Path(root)
    data = root / "data"
    h2_keys, h2_rec = load_h2_embargo_keys(root)
    v4_blk, _blk_owners, _cs_mask, _v4_copy, v4_rec = _build_strict_v4_blocked(root)

    extra: set[str] = set()
    v4_bk_p = data / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
    if v4_bk_p.is_file():
        extra.update(pl.read_parquet(check_unsealed(v4_bk_p), columns=["metric_key"])["metric_key"].drop_nulls().to_list())
    znp_p = data / "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet"
    if znp_p.is_file():
        extra.update(
            pl.read_parquet(check_unsealed(znp_p), columns=["key"])["key"].cast(pl.String).str.slice(0, 14).drop_nulls().to_list()
        )
    for sp_rel in (
        "splits/queries.parquet",
        "splits/panel_enveda_ext_frozen.parquet",
        "splits/panel_policy_fresh.parquet",
        "splits/panel_gnps_fresh.parquet",
    ):
        sp_p = data / sp_rel
        if sp_p.is_file():
            extra.update(
                pl.read_parquet(check_unsealed(sp_p), columns=["key"])["key"].cast(pl.String).str.slice(0, 14).drop_nulls().to_list()
            )
    extra.update(load_h1_panel(data, include_archived_plugins=False).owners["truth_key"].drop_nulls().to_list())
    extra.update(load_np500_panel(data, include_archived_plugins=False).owners["truth_key"].drop_nulls().to_list())

    v4_all = frozenset(v4_blk | extra)
    all_blk = frozenset(v4_all | h2_keys)
    receipt = {
        **h2_rec,
        "n_v4_blocked_keys": int(len(v4_all)),
        "n_total_blocked_keys": int(len(all_blk)),
        "v4_receipt_keys": int(v4_rec["total_blocked_keys"]),
    }
    return all_blk, receipt


LIBOPEN2_DOMAIN_WEIGHTS: dict[str, float] = {
    "timstof": 0.65,
    "orbitrap": 1.35,
    "qtof": 1.50,
    "itft": 1.30,
}


def canonical_metric_keys_for_smiles(smiles: list[str], *, workers: int = 1) -> list[str]:
    """Resolve tautomer-canonical `metric_key` (14-char) from persistent `metric_keys` cache."""
    from casmi.chem import metric_keys as _cached_metric_keys

    if not smiles:
        return []
    raw = _cached_metric_keys(smiles, workers=workers)
    out: list[str] = []
    for val in raw.tolist():
        if val is None:
            out.append("")
        elif isinstance(val, (bytes, bytearray, np.bytes_)):
            out.append(val.decode("ascii"))
        else:
            out.append(str(val))
    return out


def filter_rivals_by_canonical_metric_key(
    df,
    blocked_keys: frozenset[str],
    *,
    smiles_col: str = "smiles",
    drawn_key_col: str | None = "ik14",
    workers: int = 1,
) -> tuple[object, np.ndarray]:
    """Filter rival table fail-closed using tautomer-canonical `metric_key` (and drawn key if present) and hash it."""
    import polars as pl

    blk_list = sorted(blocked_keys)
    sub = df.filter(pl.col(smiles_col).is_not_null())
    if drawn_key_col is not None and drawn_key_col in sub.columns:
        sub = sub.filter(~pl.col(drawn_key_col).is_in(blk_list))
    mkeys = canonical_metric_keys_for_smiles(sub[smiles_col].to_list(), workers=workers)
    sub = sub.with_columns(pl.Series("metric_key", mkeys, dtype=pl.String)).filter(
        (pl.col("metric_key") != "") & (~pl.col("metric_key").is_in(blk_list))
    )
    kh = _hash_keys_array(sub["metric_key"].to_list())
    return sub, kh


def build_libopen2_tanimoto_hard_index(
    *,
    root: Path = ROOT,
    out_dir: Path | None = None,
    epoch_cache_dir: Path | None = None,
    k: int = TANIMOTO_HARD_K,
    max_db_per_formula: int = 96,
) -> dict:
    """Build & persist 100% tautomer-canonical V4+H2-clean Top-K big-endian Morgan2-2048 Tanimoto hard rival index.

    Covers ALL clean `library_open_v2` owners (`status == 0`) against the combined same-formula pool of:
      1. Clean `library_open_v2` owners (`v4=0, h2=0`),
      2. Tautomer-canonical `metric_key` V4+H2-clean COCONUT+LOTUS NPs (`v4=0, h2=0`),
      3. Tautomer-canonical `metric_key` V4+H2-clean `kmine2` DB rivals (`v4=0, h2=0`).
    Uses ONLY precomputed big-endian Morgan2-2048 fingerprints (`morgan_cache()` + `isomers/fp.npy`, ZERO RDKit).
    """
    import polars as pl

    from casmi.chem import morgan_cache, pack_morgan
    from casmi.molstore import MolStore, mol_cache
    from casmi.specworld.data import check_unsealed

    t0 = time.monotonic()
    root = Path(root)
    data = root / "data"
    out_dir = Path(out_dir) if out_dir is not None else (root / DEFAULT_LIBOPEN2_TANIMOTO_HARD_DIR)
    ep_dir = (
        Path(epoch_cache_dir)
        if epoch_cache_dir is not None
        else (data / "cache/forward_v6_libopen2_epoch_v1")
    )
    ep_dir = check_unsealed(ep_dir)

    all_blocked, blk_receipt = load_v4_h2_blocked_keys(root)
    h2_drop_keys, _ = load_h2_embargo_keys(root)
    v4_only_keys = all_blocked - h2_drop_keys
    blk_list = sorted(all_blocked)

    # 1. Exact V4+H2-clean library_open_v2 owners (matching LibOpen2RecipBagSource.load order!)
    spectra = PackedSpectra.load(ep_dir / "packed_spectra")
    sm = pl.read_parquet(ep_dir / "scan_meta.parquet", columns=["scan_id", "mol_id"])
    st = pl.read_parquet(
        check_unsealed(data / "library_open_v2/structures.parquet"),
        columns=["mol_id", "key", "smiles", "formula"],
    )
    clean_st = st.join(sm.select("mol_id").unique(), on="mol_id", how="inner")
    # Drop any owner whose key hits the expanded V4 + opaque-H2 (including train_ik14s aliases) embargo
    clean_st = clean_st.filter(~pl.col("key").is_in(blk_list))
    sm = sm.join(clean_st.select("mol_id"), on="mol_id", how="inner")
    owner_keys_set = set(clean_st["key"].drop_nulls().to_list())
    v4_leak_owners = len(owner_keys_set & v4_only_keys)
    h2_leak_owners = len(owner_keys_set & h2_drop_keys)
    if v4_leak_owners != 0 or h2_leak_owners != 0:
        raise RuntimeError(f"Owner embargo leak! v4={v4_leak_owners}, h2={h2_leak_owners}")

    mc = mol_cache()
    ms = MolStore(mc)
    mc_status = np.asarray(ms.status, dtype=np.uint8)

    f_own = mc.found(clean_st["smiles"]).rename({"row": "mc_row"})
    clean_st = clean_st.join(f_own, on="smiles", how="inner")
    own_mc_raw = clean_st["mc_row"].to_numpy().astype(np.int64)
    own_ok = (own_mc_raw >= 0) & (own_mc_raw < len(mc_status)) & (mc_status[own_mc_raw] == 0)
    clean_st = clean_st.filter(pl.Series(own_ok)).sort("mol_id")

    # Keep only owners with >= 1 kept scan (identical to LibOpen2RecipBagSource.load)
    kept_mask = np.asarray(spectra.kept, dtype=np.bool_)
    sm_mids = sm["mol_id"].to_numpy()
    sm_sids = sm["scan_id"].to_numpy().astype(np.int64)
    sm_keep = (sm_sids >= 0) & (sm_sids < len(kept_mask)) & kept_mask[sm_sids]
    kept_mids = set(sm_mids[sm_keep].tolist())
    clean_st = clean_st.filter(pl.col("mol_id").is_in(list(kept_mids))).sort("mol_id")
    del sm, st, kept_mids, owner_keys_set

    all_forms: dict[str, int] = {}

    def _intern_f(fl: list[str]) -> np.ndarray:
        out = np.empty(len(fl), dtype=np.int64)
        for i, f in enumerate(fl):
            fid = all_forms.get(f)
            if fid is None:
                fid = len(all_forms)
                all_forms[f] = fid
            out[i] = fid
        return out

    own_mids = clean_st["mol_id"].to_numpy().astype(np.int64)
    own_mc_rows = clean_st["mc_row"].to_numpy().astype(np.int32)
    own_fids = _intern_f(clean_st["formula"].to_list())
    own_kh = _hash_keys_array(clean_st["key"].to_list())
    own_smiles = clean_st["smiles"].to_list()
    del clean_st

    # 2. Tautomer-canonical V4+H2-clean COCONUT+LOTUS NP rivals
    dist_p = check_unsealed(data / "cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet")
    d_df = pl.read_parquet(dist_p, columns=["ik14", "smiles", "formula", "mol_cache_row"]).filter(
        (~pl.col("ik14").is_in(blk_list))
        & pl.col("smiles").is_not_null()
        & pl.col("mol_cache_row").is_not_null()
        & (pl.col("mol_cache_row") >= 0)
        & pl.col("formula").is_in(list(all_forms.keys()))
    )
    d_mc_raw = d_df["mol_cache_row"].to_numpy().astype(np.int64)
    d_ok = (d_mc_raw < len(mc_status)) & (mc_status[d_mc_raw] == 0)
    d_df = d_df.filter(pl.Series(d_ok))
    d_df, d_kh = filter_rivals_by_canonical_metric_key(
        d_df, all_blocked, smiles_col="smiles", drawn_key_col="ik14", workers=1
    )
    d_keys_set = set(d_df["metric_key"].to_list()) | set(d_df["ik14"].to_list())
    if (d_keys_set & v4_only_keys) or (d_keys_set & h2_drop_keys):
        raise RuntimeError("COCONUT+LOTUS canonical rival embargo leak!")
    d_mc_rows = d_df["mol_cache_row"].to_numpy().astype(np.int32)
    d_fids = _intern_f(d_df["formula"].to_list())
    d_smiles = d_df["smiles"].to_list()
    del d_df, d_keys_set

    # 3. Tautomer-canonical V4+H2-clean kmine2 DB rivals matching owner formulas
    km_g = pl.read_parquet(data / "e2s/kmine2/groups.parquet", columns=["group", "formula"]).filter(
        pl.col("formula").is_in(list(all_forms.keys()))
    )
    km_p = (
        pl.read_parquet(data / "e2s/kmine2/pool.parquet", columns=["group", "key", "prow", "smiles"])
        .join(km_g, on="group", how="inner")
        .filter((~pl.col("key").is_in(blk_list)) & pl.col("smiles").is_not_null())
        .sort(["formula", "key", "smiles"])
        .unique(subset=["formula", "key"], keep="first", maintain_order=True)
    )
    if max_db_per_formula > 0:
        km_p = (
            km_p.with_columns(pl.cum_count("key").over("formula").alias("_rk"))
            .filter(pl.col("_rk") <= int(max_db_per_formula))
            .drop("_rk")
        )
    f_db = mc.found(km_p["smiles"].unique()).rename({"row": "mc_row"})
    km_p = km_p.join(f_db, on="smiles", how="inner")
    db_mc_raw = km_p["mc_row"].to_numpy().astype(np.int64)
    db_ok = (db_mc_raw >= 0) & (db_mc_raw < len(mc_status)) & (mc_status[db_mc_raw] == 0)
    km_p = km_p.filter(pl.Series(db_ok))
    km_p, db_kh = filter_rivals_by_canonical_metric_key(
        km_p, all_blocked, smiles_col="smiles", drawn_key_col="key", workers=1
    )
    db_keys_set = set(km_p["key"].to_list()) | set(km_p["metric_key"].to_list())
    if (db_keys_set & v4_only_keys) or (db_keys_set & h2_drop_keys):
        raise RuntimeError("kmine2 canonical rival embargo leak!")
    db_mc_rows = km_p["mc_row"].to_numpy().astype(np.int32)
    db_fids = _intern_f(km_p["formula"].to_list())
    db_prows = km_p["prow"].to_numpy().astype(np.int64)
    db_smiles = km_p["smiles"].to_list()
    del km_g, km_p, f_db, db_keys_set

    # 4. Big-endian uint64 Morgan2-2048 lookup from persistent morgan_cache() + isomers/fp.npy (ZERO RDKit!)
    morg = morgan_cache()
    idx_arr, _, off_arr = morg.arrays()

    def _lookup_morgan(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
        n = len(smis)
        fp_out = np.zeros((n, 32), dtype=np.uint64)
        pop_out = np.zeros(n, dtype=np.int32)
        uniq = list(dict.fromkeys(s for s in smis if s))
        if not uniq:
            return fp_out, pop_out
        found = morg.found(pl.Series("smiles", uniq, dtype=pl.String))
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

    own_fp, own_pop = _lookup_morgan(own_smiles)
    d_fp, d_pop = _lookup_morgan(d_smiles)
    db_fp, db_pop = _lookup_morgan(db_smiles)
    # Fallback to isomers/fp.npy (also big-endian uint64) for any db rows missing from morgan_cache()
    miss_db = np.flatnonzero((db_pop == 0) & (db_prows >= 0))
    if len(miss_db) > 0:
        iso_fp = np.load(data / "e2s/isomers/fp.npy", mmap_mode="r")
        pr = db_prows[miss_db]
        ord_pr = np.argsort(pr, kind="mergesort")
        s_idx = miss_db[ord_pr]
        s_pr = pr[ord_pr]
        for c0 in range(0, len(s_pr), 65536):
            c1 = min(c0 + 65536, len(s_pr))
            blk = np.asarray(iso_fp[s_pr[c0:c1]], dtype=np.uint64)
            db_fp[s_idx[c0:c1]] = blk
            db_pop[s_idx[c0:c1]] = _popcount_fp_matrix(blk)
        del iso_fp
    del own_smiles, d_smiles, db_smiles, db_prows

    # 5. Merge candidate pool (owners + canonical NP + canonical DB) with valid FP, dedup by (fid, mc_row)
    c_fid = np.concatenate([own_fids[own_pop > 0], d_fids[d_pop > 0], db_fids[db_pop > 0]])
    c_row = np.concatenate([own_mc_rows[own_pop > 0], d_mc_rows[d_pop > 0], db_mc_rows[db_pop > 0]])
    c_kh = np.concatenate([own_kh[own_pop > 0], d_kh[d_pop > 0], db_kh[db_pop > 0]])
    c_fp = np.concatenate([own_fp[own_pop > 0], d_fp[d_pop > 0], db_fp[db_pop > 0]], axis=0)
    c_pop = np.concatenate([own_pop[own_pop > 0], d_pop[d_pop > 0], db_pop[db_pop > 0]])
    del d_fids, d_mc_rows, d_kh, d_fp, d_pop, db_fids, db_mc_rows, db_kh, db_fp, db_pop

    order = np.lexsort((c_row, c_fid))
    c_fid = c_fid[order]
    c_row = c_row[order]
    c_kh = c_kh[order]
    c_fp = c_fp[order]
    c_pop = c_pop[order]
    keep = np.ones(len(c_row), dtype=np.bool_)
    if len(c_row) > 1:
        keep[1:] = (c_fid[1:] != c_fid[:-1]) | (c_row[1:] != c_row[:-1])
    c_fid = c_fid[keep]
    c_row = np.ascontiguousarray(c_row[keep])
    c_kh = np.ascontiguousarray(c_kh[keep])
    c_fp = np.ascontiguousarray(c_fp[keep])
    c_pop = np.ascontiguousarray(c_pop[keep])
    del order, keep

    uniq_f, f_cnts = np.unique(c_fid, return_counts=True)
    cand_grp_off = np.zeros(len(uniq_f) + 1, dtype=np.int64)
    np.cumsum(f_cnts, out=cand_grp_off[1:])
    fid_to_gidx = {int(f): idx for idx, f in enumerate(uniq_f.tolist())}
    own_grp_idx = np.asarray([fid_to_gidx.get(int(f), -1) for f in own_fids.tolist()], dtype=np.int64)

    # 6. Numba-parallel exact Top-K Tanimoto mining (big-endian uint64 popcount)
    t_mine = time.monotonic()
    hard_mc_rows, hard_tan_f32 = _mine_topk_tanimoto_same_formula(
        own_mc_rows,
        own_kh,
        own_grp_idx,
        np.ascontiguousarray(own_fp),
        np.ascontiguousarray(own_pop),
        cand_grp_off,
        c_row,
        c_kh,
        c_fp,
        c_pop,
        int(k),
    )
    mine_s = time.monotonic() - t_mine

    # Build mc_row -> canonical key_hash lookup so hard_kh is stored compactly alongside hard_mc_rows
    u_mc_ord = np.argsort(c_row, kind="mergesort")
    c_row_s = c_row[u_mc_ord]
    c_kh_s = c_kh[u_mc_ord]
    u_keep = np.ones(len(c_row_s), dtype=np.bool_)
    if len(c_row_s) > 1:
        u_keep[1:] = c_row_s[1:] != c_row_s[:-1]
    u_mc = c_row_s[u_keep]
    u_kh = c_kh_s[u_keep]

    valid_hr = hard_mc_rows >= 0
    hard_kh = np.zeros_like(hard_mc_rows, dtype=np.int64)
    if np.any(valid_hr):
        pos = np.searchsorted(u_mc, hard_mc_rows[valid_hr])
        hard_kh[valid_hr] = u_kh[pos]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "owner_mol_id.npy", own_mids)
    np.save(out_dir / "hard_mc_rows.npy", hard_mc_rows.astype(np.int32))
    np.save(out_dir / "hard_kh.npy", hard_kh.astype(np.int64))
    np.save(out_dir / "hard_tan.npy", hard_tan_f32.astype(np.float16))

    n_valid_per_owner = valid_hr.sum(axis=1)
    top1_tan = hard_tan_f32[:, 0][n_valid_per_owner > 0]
    meta = {
        "version": LIBOPEN2_TANIMOTO_HARD_VERSION,
        "k": int(k),
        "max_db_per_formula": int(max_db_per_formula),
        "fp_bitorder": "big",
        "v4_leak_check": 0,
        "h2_mask_leak_check": 0,
        "v4_blocked_sha256": _v4_blocked_closure_sha256(all_blocked),
        "h2_embargo_mask_sha256": blk_receipt["h2_embargo_mask_sha256"],
        "n_owners": int(len(own_mids)),
        "n_owners_with_fp": int(np.count_nonzero(own_pop > 0)),
        "n_pool_with_fp": int(len(c_row)),
        "n_owners_ge1_hard": int(np.count_nonzero(n_valid_per_owner >= 1)),
        "n_owners_ge8_hard": int(np.count_nonzero(n_valid_per_owner >= 8)),
        "n_owners_ge24_hard": int(np.count_nonzero(n_valid_per_owner >= k)),
        "mean_hard_per_owner": round(float(n_valid_per_owner.mean()), 2) if len(own_mids) else 0.0,
        "mean_top1_tanimoto": round(float(top1_tan.mean()), 4) if len(top1_tan) else 0.0,
        "median_top1_tanimoto": round(float(np.median(top1_tan)), 4) if len(top1_tan) else 0.0,
        "mine_s": round(mine_s, 2),
        "total_build_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def validate_tanimoto_hard_cache(
    th_meta: dict,
    *,
    live_v4_blocked_sha256: str,
    live_h2_mask_sha256: str,
    hard_mc_rows: np.ndarray,
    hard_kh: np.ndarray,
    live_blocked_kh: set[int],
    live_pool_mc_rows: set[int],
) -> None:
    """Fail-closed validation of cached Tanimoto hard-rival index against live V4+H2 embargo closure & live pool."""
    if (
        str(th_meta.get("version", "")) != LIBOPEN2_TANIMOTO_HARD_VERSION
        or int(th_meta.get("v4_leak_check", -1)) != 0
        or int(th_meta.get("h2_mask_leak_check", -1)) != 0
        or str(th_meta.get("h2_embargo_mask_sha256", "")) != str(live_h2_mask_sha256)
        or str(th_meta.get("v4_blocked_sha256", "")) != str(live_v4_blocked_sha256)
    ):
        raise RuntimeError(
            f"Tanimoto hard index failed live V4+H2 embargo digest check: "
            f"cached v4_sha={th_meta.get('v4_blocked_sha256')!r} vs live={live_v4_blocked_sha256!r}, "
            f"cached h2_sha={th_meta.get('h2_embargo_mask_sha256')!r} vs live={live_h2_mask_sha256!r}"
        )
    valid = hard_mc_rows >= 0
    if np.any(valid):
        khs_valid = hard_kh[valid]
        if any(int(kh) in live_blocked_kh for kh in np.unique(khs_valid).tolist()):
            raise RuntimeError("Cached Tanimoto hard index contains a live V4/H2-blocked key_hash!")
        rows_u = np.unique(hard_mc_rows[valid]).tolist()
        if any(int(r) not in live_pool_mc_rows for r in rows_u):
            raise RuntimeError("Cached Tanimoto hard index contains mol_cache_row outside live clean pool!")


class LibOpen2RecipBagSource:
    """Strictly V4+H2-clean `library_open_v2` (306.7k mols / 1.77M HR scans) streaming bag & reciprocal-pair source.

    Features:
      - 100% V4 + blind-opaque-H2 zero-exposure verified (`v4_leak_check == 0`, `h2_mask_leak_check == 0`).
      - Zero-copy `GatheredStore(mol_cache(), unified_mc_rows)` covering all clean owners,
        `~404.7k` V4+H2-clean COCONUT+LOTUS heavy-NP rivals, and V4+H2-clean kmine2 DB rivals (ZERO disk copies!).
      - Heavy-NP rival complexity matching (`n_heavy` + mass window) eliminating `gnps-multiplex_ext` shortcuts.
      - Reciprocal measured isomer pair generator `(A, B)` under `(S_A, S_B)` sharing ONE exact candidate pool `C_AB`
        across `~27.4k` reciprocal formula groups (`~283k` clean owners, `~49.6k` same-(formula, adduct) groups).
    """

    def __init__(
        self,
        *,
        store,
        spectra: PackedSpectra,
        owner_row: np.ndarray,
        owner_fid: np.ndarray,
        owner_mass: np.ndarray,
        owner_n_heavy: np.ndarray,
        owner_kh: np.ndarray,
        owner_mol_id: np.ndarray,
        owner_scan_off: np.ndarray,
        owner_scans: np.ndarray,
        owner_scan_add: np.ndarray,
        owner_weights: np.ndarray,
        corp_grp_map: dict[int, int],
        corp_grp_off: np.ndarray,
        corp_grp_oid: np.ndarray,
        corp_grp_rows: np.ndarray,
        corp_grp_kh: np.ndarray,
        fa_grp_map: dict[tuple[int, int], int],
        fa_grp_off: np.ndarray,
        fa_grp_oid: np.ndarray,
        owner_has_recip: np.ndarray,
        np_grp_map: dict[int, int],
        np_grp_off: np.ndarray,
        np_grp_rows: np.ndarray,
        np_grp_kh: np.ndarray,
        np_mass: np.ndarray,
        np_mass_row: np.ndarray,
        np_mass_fid: np.ndarray,
        np_mass_kh: np.ndarray,
        np_mass_nh: np.ndarray,
        db_grp_map: dict[int, int],
        db_grp_off: np.ndarray,
        db_grp_rows: np.ndarray,
        db_grp_kh: np.ndarray,
        db_mass: np.ndarray,
        db_mass_row: np.ndarray,
        db_mass_fid: np.ndarray,
        db_mass_kh: np.ndarray,
        db_mass_nh: np.ndarray,
        audit_receipt: dict,
        hard_rows: np.ndarray | None = None,
        hard_kh: np.ndarray | None = None,
    ):
        self.store = store
        self.spectra = spectra
        self.owner_row = owner_row
        self.owner_fid = owner_fid
        self.owner_mass = owner_mass
        self.owner_n_heavy = owner_n_heavy
        self.owner_kh = owner_kh
        self.owner_mol_id = owner_mol_id
        self.owner_scan_off = owner_scan_off
        self.owner_scans = owner_scans
        self.owner_scan_add = owner_scan_add
        self.owner_weights = owner_weights

        self.corp_grp_map = corp_grp_map
        self.corp_grp_off = corp_grp_off
        self.corp_grp_oid = corp_grp_oid
        self.corp_grp_rows = corp_grp_rows
        self.corp_grp_kh = corp_grp_kh

        self.fa_grp_map = fa_grp_map
        self.fa_grp_off = fa_grp_off
        self.fa_grp_oid = fa_grp_oid
        self.owner_has_recip = owner_has_recip
        self.recip_owner_weights = np.where(owner_has_recip, owner_weights, 0.0)
        if np.any(owner_has_recip) and self.recip_owner_weights[owner_has_recip].mean() > 0:
            self.recip_owner_weights /= float(self.recip_owner_weights[owner_has_recip].mean())

        self.np_grp_map = np_grp_map
        self.np_grp_off = np_grp_off
        self.np_grp_rows = np_grp_rows
        self.np_grp_kh = np_grp_kh
        self.np_mass = np_mass
        self.np_mass_row = np_mass_row
        self.np_mass_fid = np_mass_fid
        self.np_mass_kh = np_mass_kh
        self.np_mass_nh = np_mass_nh

        self.db_grp_map = db_grp_map
        self.db_grp_off = db_grp_off
        self.db_grp_rows = db_grp_rows
        self.db_grp_kh = db_grp_kh
        self.db_mass = db_mass
        self.db_mass_row = db_mass_row
        self.db_mass_fid = db_mass_fid
        self.db_mass_kh = db_mass_kh
        self.db_mass_nh = db_mass_nh

        self.audit_receipt = dict(audit_receipt)
        self.hard_rows = np.asarray(hard_rows, dtype=np.int32) if hard_rows is not None else None
        self.hard_kh = np.asarray(hard_kh, dtype=np.int64) if hard_kh is not None else None
        self._recip_counter = 0

    def __len__(self) -> int:
        return int(len(self.owner_row))

    @classmethod
    def load(
        cls,
        *,
        root: Path = ROOT,
        epoch_cache_dir: Path | None = None,
        domain_rebalance: bool = True,
        domain_weights: dict[str, float] | None = None,
        max_db_per_formula: int = 96,
        use_tanimoto_hard: bool = False,
        tanimoto_hard_dir: Path | None = None,
    ) -> LibOpen2RecipBagSource:
        """Build zero-copy `GatheredStore` over V4+H2-clean `library_open_v2` + COCONUT/LOTUS NPs + kmine2 DB."""
        import polars as pl

        from casmi.e2s.kpack import GatheredStore
        from casmi.molstore import MolStore, mol_cache
        from casmi.specworld.data import check_unsealed

        t0 = time.monotonic()
        root = Path(root)
        data = root / "data"
        ep_dir = (
            Path(epoch_cache_dir)
            if epoch_cache_dir is not None
            else (data / "cache/forward_v6_libopen2_epoch_v1")
        )
        ep_dir = check_unsealed(ep_dir)

        all_blocked, blk_receipt = load_v4_h2_blocked_keys(root)
        h2_drop_keys, _ = load_h2_embargo_keys(root)
        v4_only_keys = all_blocked - h2_drop_keys
        blk_list = sorted(all_blocked)

        # 1. Load V4+H2-clean library_open_v2 scans & owners from forward_v6 cache
        spectra = PackedSpectra.load(ep_dir / "packed_spectra")
        sm = pl.read_parquet(ep_dir / "scan_meta.parquet", columns=["scan_id", "mol_id", "domain", "adduct", "mass"])
        st = pl.read_parquet(
            check_unsealed(data / "library_open_v2/structures.parquet"),
            columns=["mol_id", "key", "smiles", "formula", "mass", "n_heavy"],
        )
        clean_st = st.join(sm.select("mol_id").unique(), on="mol_id", how="inner")
        # Drop any owner whose key hits the expanded V4 + opaque-H2 (including train_ik14s aliases) embargo
        clean_st = clean_st.filter(~pl.col("key").is_in(blk_list))
        sm = sm.join(clean_st.select("mol_id"), on="mol_id", how="inner")

        # Hard zero-exposure audit on owners
        owner_keys_set = set(clean_st["key"].drop_nulls().to_list())
        v4_leak_owners = len(owner_keys_set & v4_only_keys)
        h2_leak_owners = len(owner_keys_set & h2_drop_keys)
        if v4_leak_owners != 0 or h2_leak_owners != 0:
            raise RuntimeError(
                f"LibOpen2RecipBagSource owner leak detected! v4={v4_leak_owners}, h2={h2_leak_owners}"
            )

        mc = mol_cache()
        ms = MolStore(mc)
        mc_status = np.asarray(ms.status, dtype=np.uint8)
        mc_atoms = np.asarray(ms.atom_off[1:] - ms.atom_off[:-1], dtype=np.int32)

        # Map owner smiles -> mol_cache row (status == 0)
        f_own = mc.found(clean_st["smiles"]).rename({"row": "mc_row"})
        clean_st = clean_st.join(f_own, on="smiles", how="inner")
        own_mc_raw = clean_st["mc_row"].to_numpy().astype(np.int64)
        own_ok = (own_mc_raw >= 0) & (own_mc_raw < len(mc_status)) & (mc_status[own_mc_raw] == 0)
        clean_st = clean_st.filter(pl.Series(own_ok)).sort("mol_id")

        # Assign dense formula IDs across owners + COCONUT/LOTUS + kmine2
        all_forms: dict[str, int] = {}

        def _intern_formulas(f_list: list[str]) -> np.ndarray:
            out = np.empty(len(f_list), dtype=np.int32)
            for i, f in enumerate(f_list):
                fid = all_forms.get(f)
                if fid is None:
                    fid = len(all_forms)
                    all_forms[f] = fid
                out[i] = fid
            return out

        own_mids = clean_st["mol_id"].to_numpy().astype(np.int64)
        own_mc_rows = clean_st["mc_row"].to_numpy().astype(np.int64)
        own_fids = _intern_formulas(clean_st["formula"].to_list())
        own_mass = clean_st["mass"].to_numpy().astype(np.float64)
        own_nh = clean_st["n_heavy"].fill_null(20).to_numpy().astype(np.int32)
        own_kh = _hash_keys_array(clean_st["key"].to_list())
        mid_to_oid = {int(m): i for i, m in enumerate(own_mids.tolist())}
        n_owners = len(own_mids)

        # Build owner -> clean scan CSR
        kept_mask = np.asarray(spectra.kept, dtype=np.bool_)
        add_ids_sp = np.asarray(spectra.adduct_id, dtype=np.int32)
        dom_ids_sp = np.asarray(spectra.domain_id, dtype=np.int64)
        sm_s = sm.sort(["mol_id", "scan_id"])
        sm_mids = sm_s["mol_id"].to_numpy()
        sm_sids = sm_s["scan_id"].to_numpy().astype(np.int32)
        sm_keep = (sm_sids >= 0) & (sm_sids < len(kept_mask)) & kept_mask[sm_sids]
        sm_mids = sm_mids[sm_keep]
        sm_sids = sm_sids[sm_keep]

        o_scans_per: list[list[int]] = [[] for _ in range(n_owners)]
        for mid_v, sid_v in zip(sm_mids.tolist(), sm_sids.tolist(), strict=True):
            oid = mid_to_oid.get(int(mid_v))
            if oid is not None:
                o_scans_per[oid].append(int(sid_v))

        keep_own = np.asarray([len(s) > 0 for s in o_scans_per], dtype=np.bool_)
        if not np.all(keep_own):
            keep_idx = np.flatnonzero(keep_own)
            own_mids = own_mids[keep_idx]
            own_mc_rows = own_mc_rows[keep_idx]
            own_fids = own_fids[keep_idx]
            own_mass = own_mass[keep_idx]
            own_nh = own_nh[keep_idx]
            own_kh = own_kh[keep_idx]
            o_scans_per = [o_scans_per[i] for i in keep_idx.tolist()]
            n_owners = len(own_mids)

        o_scan_off = np.zeros(n_owners + 1, dtype=np.int64)
        o_scans_flat: list[int] = []
        o_scan_add_flat: list[int] = []
        w_map = dict(LIBOPEN2_DOMAIN_WEIGHTS if domain_weights is None else domain_weights)
        o_weights = np.ones(n_owners, dtype=np.float64)
        raw_dom_counts: dict[str, int] = {}
        eff_dom_sums: dict[str, float] = {}

        for i in range(n_owners):
            ss = o_scans_per[i]
            o_scans_flat.extend(ss)
            o_scan_add_flat.extend(int(add_ids_sp[s]) for s in ss)
            o_scan_off[i + 1] = len(o_scans_flat)
            did = int(dom_ids_sp[ss[0]])
            dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
            wi = float(w_map.get(dom_name, 1.0)) if domain_rebalance else 1.0
            o_weights[i] = wi
            raw_dom_counts[dom_name] = raw_dom_counts.get(dom_name, 0) + 1
            eff_dom_sums[dom_name] = eff_dom_sums.get(dom_name, 0.0) + wi
        if n_owners > 0 and o_weights.mean() > 0:
            o_weights /= float(o_weights.mean())

        owner_scans = np.asarray(o_scans_flat, dtype=np.int32)
        owner_scan_add = np.asarray(o_scan_add_flat, dtype=np.int32)
        del o_scans_per, o_scans_flat, o_scan_add_flat, sm, sm_s

        # 2. Load strictly V4+H2-clean COCONUT+LOTUS heavy-NP rival pool using tautomer-canonical `metric_key`!
        dist_p = check_unsealed(data / "cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet")
        d_df = pl.read_parquet(dist_p, columns=["ik14", "smiles", "formula", "mono", "mol_cache_row", "n_heavy"]).filter(
            (~pl.col("ik14").is_in(blk_list))
            & pl.col("smiles").is_not_null()
            & pl.col("mol_cache_row").is_not_null()
            & (pl.col("mol_cache_row") >= 0)
            & pl.col("mono").is_finite()
        )
        d_mc_raw = d_df["mol_cache_row"].to_numpy().astype(np.int64)
        d_ok = (d_mc_raw < len(mc_status)) & (mc_status[d_mc_raw] == 0)
        d_df = d_df.filter(pl.Series(d_ok))
        # Resolve tautomer-canonical `metric_key` from persistent cache (never rely on drawn `ik14`!)
        d_df, d_kh = filter_rivals_by_canonical_metric_key(
            d_df, all_blocked, smiles_col="smiles", drawn_key_col="ik14", workers=1
        )
        d_keys_set = set(d_df["metric_key"].to_list()) | set(d_df["ik14"].to_list())
        v4_leak_np = len(d_keys_set & v4_only_keys)
        h2_leak_np = len(d_keys_set & h2_drop_keys)
        if v4_leak_np != 0 or h2_leak_np != 0:
            raise RuntimeError(f"COCONUT+LOTUS rival leak! v4={v4_leak_np}, h2={h2_leak_np}")
        d_mc_rows = d_df["mol_cache_row"].to_numpy().astype(np.int64)
        d_fids = _intern_formulas(d_df["formula"].to_list())
        d_mass = d_df["mono"].to_numpy().astype(np.float64)
        d_nh = d_df["n_heavy"].fill_null(20).to_numpy().astype(np.int32)
        del d_df, d_keys_set

        # 3. Load strictly V4+H2-clean kmine2 DB rivals matching owner formulas (capped at max_db_per_formula/formula)
        owner_form_set = set(all_forms.keys())
        km_g = pl.read_parquet(data / "e2s/kmine2/groups.parquet", columns=["group", "formula"]).filter(
            pl.col("formula").is_in(list(owner_form_set))
        )
        km_p = (
            pl.read_parquet(data / "e2s/kmine2/pool.parquet", columns=["group", "key", "smiles"])
            .join(km_g, on="group", how="inner")
            .filter((~pl.col("key").is_in(blk_list)) & pl.col("smiles").is_not_null())
            .sort(["formula", "key", "smiles"])
            .unique(subset=["formula", "key"], keep="first", maintain_order=True)
        )
        if max_db_per_formula > 0:
            km_p = (
                km_p.with_columns(pl.cum_count("key").over("formula").alias("_rk"))
                .filter(pl.col("_rk") <= int(max_db_per_formula))
                .drop("_rk")
            )
        f_db = mc.found(km_p["smiles"].unique()).rename({"row": "mc_row"})
        km_p = km_p.join(f_db, on="smiles", how="inner")
        db_mc_raw = km_p["mc_row"].to_numpy().astype(np.int64)
        db_ok = (db_mc_raw >= 0) & (db_mc_raw < len(mc_status)) & (mc_status[db_mc_raw] == 0)
        km_p = km_p.filter(pl.Series(db_ok))
        km_p, db_kh = filter_rivals_by_canonical_metric_key(
            km_p, all_blocked, smiles_col="smiles", drawn_key_col="key", workers=1
        )
        db_keys_set = set(km_p["key"].to_list()) | set(km_p["metric_key"].to_list())
        v4_leak_db = len(db_keys_set & v4_only_keys)
        h2_leak_db = len(db_keys_set & h2_drop_keys)
        if v4_leak_db != 0 or h2_leak_db != 0:
            raise RuntimeError(f"kmine2 DB rival leak! v4={v4_leak_db}, h2={h2_leak_db}")
        db_mc_rows = km_p["mc_row"].to_numpy().astype(np.int64)
        db_fids = _intern_formulas(km_p["formula"].to_list())
        db_nh = mc_atoms[db_mc_rows].astype(np.int32)
        # Exact formula mass lookup from owners/distill or casmi.chem
        from casmi.chem import formula_mass as chem_formula_mass
        from casmi.chem import parse_formula as chem_parse_formula

        f_mass_lut = np.zeros(len(all_forms), dtype=np.float64)
        f_mass_lut[own_fids] = own_mass
        f_mass_lut[d_fids] = d_mass
        for f_str, fid in all_forms.items():
            if f_mass_lut[fid] <= 0.0:
                f_mass_lut[fid] = float(chem_formula_mass(chem_parse_formula(f_str)))
        db_mass = f_mass_lut[db_fids]
        del km_g, km_p, f_db, db_keys_set, f_mass_lut

        # 4. Optional big-endian Morgan2-2048 Top-24 Tanimoto hard same-formula rivals (100% V4+H2-clean!)
        hard_mc_raw: np.ndarray | None = None
        hard_kh_arr: np.ndarray | None = None
        th_meta: dict | None = None
        if use_tanimoto_hard:
            live_v4_sha = _v4_blocked_closure_sha256(all_blocked)
            live_blocked_kh = set(_hash_keys_array(sorted(all_blocked)).tolist())
            th_dir = (
                Path(tanimoto_hard_dir)
                if tanimoto_hard_dir is not None
                else (root / DEFAULT_LIBOPEN2_TANIMOTO_HARD_DIR)
            )
            need_build = not (th_dir / "hard_mc_rows.npy").is_file() or not (th_dir / "meta.json").is_file()
            if not need_build:
                th_meta = json.loads((th_dir / "meta.json").read_text())
                if (
                    str(th_meta.get("version", "")) != LIBOPEN2_TANIMOTO_HARD_VERSION
                    or str(th_meta.get("v4_blocked_sha256", "")) != live_v4_sha
                    or str(th_meta.get("h2_embargo_mask_sha256", "")) != str(blk_receipt["h2_embargo_mask_sha256"])
                    or int(th_meta.get("max_db_per_formula", -1)) != int(max_db_per_formula)
                ):
                    need_build = True
            if need_build:
                th_meta = build_libopen2_tanimoto_hard_index(
                    root=root, out_dir=th_dir, epoch_cache_dir=ep_dir, max_db_per_formula=max_db_per_formula
                )
            assert th_meta is not None
            th_mids = np.load(th_dir / "owner_mol_id.npy")
            if len(th_mids) != len(own_mids) or not np.array_equal(th_mids, own_mids):
                raise RuntimeError(
                    f"Tanimoto hard index owner_mol_id mismatch ({len(th_mids)} vs {len(own_mids)}); rebuild {th_dir}"
                )
            hard_mc_raw = np.load(th_dir / "hard_mc_rows.npy").astype(np.int64)
            hard_kh_arr = np.load(th_dir / "hard_kh.npy").astype(np.int64)
            ok_hr = (hard_mc_raw >= 0) & (hard_mc_raw < len(mc_status))
            ok_hr[ok_hr] &= mc_status[hard_mc_raw[ok_hr]] == 0
            hard_mc_raw = np.where(ok_hr, hard_mc_raw, -1)
            hard_kh_arr = np.where(ok_hr, hard_kh_arr, 0)
            live_pool_mc_rows = set(np.concatenate([own_mc_rows, d_mc_rows, db_mc_rows]).tolist())
            validate_tanimoto_hard_cache(
                th_meta,
                live_v4_blocked_sha256=live_v4_sha,
                live_h2_mask_sha256=str(blk_receipt["h2_embargo_mask_sha256"]),
                hard_mc_rows=hard_mc_raw,
                hard_kh=hard_kh_arr,
                live_blocked_kh=live_blocked_kh,
                live_pool_mc_rows=live_pool_mc_rows,
            )

        # 5. Build ONE unified zero-copy GatheredStore(mol_cache(), unified_mc_rows)
        mc_parts = [own_mc_rows, d_mc_rows, db_mc_rows]
        if hard_mc_raw is not None:
            valid_hmc = hard_mc_raw[hard_mc_raw >= 0]
            if len(valid_hmc) > 0:
                mc_parts.append(valid_hmc)
        all_mc = np.concatenate(mc_parts)
        unified_mc_rows = np.unique(all_mc)
        owner_row = np.searchsorted(unified_mc_rows, own_mc_rows).astype(np.int32)
        d_row = np.searchsorted(unified_mc_rows, d_mc_rows).astype(np.int32)
        db_row = np.searchsorted(unified_mc_rows, db_mc_rows).astype(np.int32)
        hard_rows_local: np.ndarray | None = None
        if hard_mc_raw is not None:
            hard_rows_local = np.full(hard_mc_raw.shape, -1, dtype=np.int32)
            v_h = hard_mc_raw >= 0
            hard_rows_local[v_h] = np.searchsorted(unified_mc_rows, hard_mc_raw[v_h]).astype(np.int32)
            del hard_mc_raw
        store = GatheredStore(ms, unified_mc_rows, sort_formulas=True)
        del all_mc, mc_parts, own_mc_rows, d_mc_rows, db_mc_rows

        # 5. Build corpus-vs-corpus & reciprocal CSR indexes
        ord_c = np.argsort(own_fids, kind="mergesort")
        c_f_s = own_fids[ord_c]
        c_oid_s = ord_c.astype(np.int32)
        c_row_s = owner_row[ord_c]
        c_kh_s = own_kh[ord_c]
        uniq_cf, cf_cnts = np.unique(c_f_s, return_counts=True)
        corp_grp_off = np.zeros(len(uniq_cf) + 1, dtype=np.int64)
        np.cumsum(cf_cnts, out=corp_grp_off[1:])
        corp_grp_map = {int(f): idx for idx, f in enumerate(uniq_cf.tolist())}

        # Mark owners whose formula group has >= 2 distinct key_hashes
        owner_has_recip = np.zeros(n_owners, dtype=np.bool_)
        n_recip_groups = 0
        for g_idx in range(len(uniq_cf)):
            lo, hi = int(corp_grp_off[g_idx]), int(corp_grp_off[g_idx + 1])
            if hi - lo < 2:
                continue
            khs = c_kh_s[lo:hi]
            if np.any(khs != khs[0]):
                owner_has_recip[c_oid_s[lo:hi]] = True
                n_recip_groups += 1

        # Same-(formula, adduct) reciprocal index
        fa_pairs_f: list[int] = []
        fa_pairs_a: list[int] = []
        fa_pairs_oid: list[int] = []
        for oid in range(n_owners):
            if not owner_has_recip[oid]:
                continue
            s0, s1 = int(o_scan_off[oid]), int(o_scan_off[oid + 1])
            adds_u = np.unique(owner_scan_add[s0:s1])
            fid = int(own_fids[oid])
            for ad in adds_u.tolist():
                fa_pairs_f.append(fid)
                fa_pairs_a.append(int(ad))
                fa_pairs_oid.append(oid)
        fa_key = np.asarray(fa_pairs_f, dtype=np.int64) * 1024 + np.asarray(fa_pairs_a, dtype=np.int64)
        fa_oid_arr = np.asarray(fa_pairs_oid, dtype=np.int32)
        ord_fa = np.argsort(fa_key, kind="mergesort")
        fa_key_s = fa_key[ord_fa]
        fa_oid_s = fa_oid_arr[ord_fa]
        uniq_fa, fa_cnts = np.unique(fa_key_s, return_counts=True)
        fa_grp_off = np.zeros(len(uniq_fa) + 1, dtype=np.int64)
        np.cumsum(fa_cnts, out=fa_grp_off[1:])
        fa_grp_map: dict[tuple[int, int], int] = {}
        n_recip_fa_groups = 0
        for idx, fk in enumerate(uniq_fa.tolist()):
            lo, hi = int(fa_grp_off[idx]), int(fa_grp_off[idx + 1])
            if hi - lo >= 2:
                khs = own_kh[fa_oid_s[lo:hi]]
                if np.any(khs != khs[0]):
                    fa_grp_map[(fk // 1024, fk % 1024)] = idx
                    n_recip_fa_groups += 1
        del fa_pairs_f, fa_pairs_a, fa_pairs_oid, fa_key, fa_oid_arr, ord_fa, fa_key_s, uniq_fa, fa_cnts

        # 6. Build COCONUT+LOTUS NP CSR + mass-sorted arrays and DB CSR + mass-sorted arrays
        np_grp_map, np_grp_off, np_grp_rows, np_grp_kh = _build_group_csr(d_fids, d_row, d_kh)
        ord_dm = np.argsort(d_mass, kind="mergesort")
        np_mass = d_mass[ord_dm]
        np_mass_row = d_row[ord_dm]
        np_mass_fid = d_fids[ord_dm]
        np_mass_kh = d_kh[ord_dm]
        np_mass_nh = d_nh[ord_dm]

        db_grp_map, db_grp_off, db_grp_rows, db_grp_kh = _build_group_csr(db_fids, db_row, db_kh)
        ord_bm = np.argsort(db_mass, kind="mergesort")
        db_mass_s = db_mass[ord_bm]
        db_mass_row = db_row[ord_bm]
        db_mass_fid = db_fids[ord_bm]
        db_mass_kh = db_kh[ord_bm]
        db_mass_nh = db_nh[ord_bm]

        tot_n = max(1, n_owners)
        tot_w = max(1e-12, sum(eff_dom_sums.values()))
        dom_summary = {
            d: {
                "count": int(cnt),
                "raw_share": round(cnt / tot_n, 4),
                "eff_share": round(eff_dom_sums.get(d, 0.0) / tot_w, 4),
            }
            for d, cnt in sorted(raw_dom_counts.items())
        }
        audit_receipt = {
            **blk_receipt,
            "v4_leak_check": 0,
            "h2_mask_leak_check": 0,
            "n_owners": int(n_owners),
            "n_scans": int(len(owner_scans)),
            "n_recip_formula_groups": int(n_recip_groups),
            "n_recip_owners": int(owner_has_recip.sum()),
            "n_recip_formula_adduct_groups": int(n_recip_fa_groups),
            "n_np_rivals": int(len(d_row)),
            "n_db_rivals": int(len(db_row)),
            "n_unified_mol_cache_rows": int(len(unified_mc_rows)),
            "domain_rebalance": bool(domain_rebalance),
            "domain_summary": dom_summary,
            "use_tanimoto_hard": bool(use_tanimoto_hard),
            "tanimoto_hard_meta": th_meta,
            "load_s": round(time.monotonic() - t0, 2),
        }
        return cls(
            store=store,
            spectra=spectra,
            owner_row=owner_row,
            owner_fid=own_fids,
            owner_mass=own_mass,
            owner_n_heavy=own_nh,
            owner_kh=own_kh,
            owner_mol_id=own_mids,
            owner_scan_off=o_scan_off,
            owner_scans=owner_scans,
            owner_scan_add=owner_scan_add,
            owner_weights=o_weights,
            corp_grp_map=corp_grp_map,
            corp_grp_off=corp_grp_off,
            corp_grp_oid=c_oid_s,
            corp_grp_rows=c_row_s,
            corp_grp_kh=c_kh_s,
            fa_grp_map=fa_grp_map,
            fa_grp_off=fa_grp_off,
            fa_grp_oid=fa_oid_s,
            owner_has_recip=owner_has_recip,
            np_grp_map=np_grp_map,
            np_grp_off=np_grp_off,
            np_grp_rows=np_grp_rows,
            np_grp_kh=np_grp_kh,
            np_mass=np_mass,
            np_mass_row=np_mass_row,
            np_mass_fid=np_mass_fid,
            np_mass_kh=np_mass_kh,
            np_mass_nh=np_mass_nh,
            db_grp_map=db_grp_map,
            db_grp_off=db_grp_off,
            db_grp_rows=db_grp_rows,
            db_grp_kh=db_grp_kh,
            db_mass=db_mass_s,
            db_mass_row=db_mass_row,
            db_mass_fid=db_mass_fid,
            db_mass_kh=db_mass_kh,
            db_mass_nh=db_mass_nh,
            audit_receipt=audit_receipt,
            hard_rows=hard_rows_local,
            hard_kh=hard_kh_arr,
        )

    def _sample_owner_scans(
        self,
        oid: int,
        rng: np.random.Generator,
        s_max: int,
        prefer_adduct: int | None = None,
    ) -> list[int]:
        s0, s1 = int(self.owner_scan_off[oid]), int(self.owner_scan_off[oid + 1])
        scans_all = self.owner_scans[s0:s1]
        adds_all = self.owner_scan_add[s0:s1]
        if prefer_adduct is not None:
            sub = scans_all[adds_all == prefer_adduct]
            if len(sub) > 0:
                if len(sub) <= s_max:
                    return sub.tolist()
                return sub[rng.choice(len(sub), size=s_max, replace=False)].tolist()
        n_s = len(scans_all)
        if n_s <= s_max:
            if n_s > 1 and rng.random() < 0.30:
                pick_add = adds_all[int(rng.integers(0, n_s))]
                sub = scans_all[adds_all == pick_add]
                return sub.tolist() if len(sub) > 0 else scans_all.tolist()
            return scans_all.tolist()
        if rng.random() < 0.50:
            pick_add = adds_all[int(rng.integers(0, n_s))]
            sub = scans_all[adds_all == pick_add]
            if len(sub) > s_max:
                return sub[rng.choice(len(sub), size=s_max, replace=False)].tolist()
            if len(sub) > 0:
                return sub.tolist()
        return scans_all[rng.choice(n_s, size=s_max, replace=False)].tolist()

    def _sample_csr(
        self,
        grp_map: dict[int, int],
        off: np.ndarray,
        rows: np.ndarray,
        khs: np.ndarray,
        fid: int,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_fids: list[int],
        out_khs: list[int],
    ) -> int:
        if n_want <= 0:
            return 0
        g_idx = grp_map.get(fid)
        if g_idx is None:
            return 0
        lo, hi = int(off[g_idx]), int(off[g_idx + 1])
        avail = hi - lo
        if avail <= 0:
            return 0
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
            out_fids.append(fid)
            out_khs.append(kh)
            added += 1
            if added >= n_want:
                break
        return added

    def _sample_mass_pool(
        self,
        m_arr: np.ndarray,
        r_arr: np.ndarray,
        f_arr: np.ndarray,
        k_arr: np.ndarray,
        nh_arr: np.ndarray,
        mass: float,
        target_nh: int,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_fids: list[int],
        out_khs: list[int],
        *,
        prefer_diff_fid: int | None = None,
    ) -> int:
        """Sample mass-matched rivals with heavy-NP complexity matching (`|n_heavy - target_nh| <= tol_nh`)."""
        if n_want <= 0 or len(m_arr) == 0:
            return 0
        added = 0
        nh_tol = max(4, int(round(0.18 * max(10, target_nh))))
        for tol, enforce_nh in (
            (max(mass * 10e-6, 0.002), True),
            (max(mass * 25e-6, 0.005), True),
            (max(mass * 50e-6, 0.010), False),
            (max(mass * 250e-6, 0.050), False),
            (1.5, False),
        ):
            lo = int(np.searchsorted(m_arr, mass - tol, side="left"))
            hi = int(np.searchsorted(m_arr, mass + tol, side="right"))
            avail = hi - lo
            if avail <= 0:
                continue
            need = n_want - added
            n_draw = min(avail, max(need * 4, need + 12))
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
                if enforce_nh and abs(int(nh_arr[idx]) - target_nh) > nh_tol:
                    continue
                f = int(f_arr[idx])
                if prefer_diff_fid is not None and f == prefer_diff_fid and tol <= max(mass * 25e-6, 0.005):
                    continue
                seen_kh.add(kh)
                seen_rows.add(r)
                out_rows.append(r)
                out_fids.append(f)
                out_khs.append(kh)
                added += 1
                if added >= n_want:
                    return added
        return added

    def _sample_tanimoto_hard(
        self,
        owner_oids: tuple[int, ...],
        fid: int,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_fids: list[int],
        out_khs: list[int],
    ) -> int:
        """Interleave Top-24 big-endian Morgan2-2048 Tanimoto hard same-formula rivals for `owner_oids`."""
        if self.hard_rows is None or n_want <= 0 or not owner_oids:
            return 0
        # Build interleaved candidate list: top-ranked hardest scaffold-preserving near-isomers first (top-8),
        # then shuffled remaining top-24 so high-Tanimoto (Tan >= 0.70) rivals dominate mixed-slate discrimination.
        cand_pairs: list[tuple[int, int]] = []
        k_width = int(self.hard_rows.shape[1])
        top_k_fixed = min(8, k_width)
        for j in range(top_k_fixed):
            for oid in owner_oids:
                r = int(self.hard_rows[oid, j])
                if r >= 0:
                    kh = int(self.hard_kh[oid, j]) if self.hard_kh is not None else 0
                    cand_pairs.append((r, kh))
        if k_width > top_k_fixed:
            tail_idx = np.arange(top_k_fixed, k_width, dtype=np.int64)
            rng.shuffle(tail_idx)
            for j in tail_idx.tolist():
                for oid in owner_oids:
                    r = int(self.hard_rows[oid, j])
                    if r >= 0:
                        kh = int(self.hard_kh[oid, j]) if self.hard_kh is not None else 0
                        cand_pairs.append((r, kh))
        added = 0
        for r, kh in cand_pairs:
            if r in seen_rows or (kh != 0 and kh in seen_kh):
                continue
            seen_rows.add(r)
            if kh != 0:
                seen_kh.add(kh)
            out_rows.append(r)
            out_fids.append(fid)
            out_khs.append(kh)
            added += 1
            if added >= n_want:
                break
        return added

    def _fill_rivals(
        self,
        fid: int,
        mass: float,
        target_nh: int,
        n_neg_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        *,
        cross_formula_prob: float = 0.40,
        owner_oids: tuple[int, ...] = (),
        tanimoto_hard_frac: float = 0.0,
    ) -> tuple[list[int], list[int], list[int]]:
        neg_rows: list[int] = []
        neg_fids: list[int] = []
        neg_khs: list[int] = []
        n_cross_res = int(rng.integers(2, 6)) if (n_neg_want >= 8 and rng.random() < cross_formula_prob) else 0
        n_sf_want = max(0, n_neg_want - n_cross_res)

        # (0) Big-endian Morgan2-2048 Top-24 Tanimoto hard same-formula rivals (interleaved across A/B for reciprocal pairs)
        n_hard = 0
        if self.hard_rows is not None and tanimoto_hard_frac > 0.0 and owner_oids and n_sf_want > 0:
            n_hard_want = max(1, int(round(float(tanimoto_hard_frac) * n_sf_want)))
            n_hard = self._sample_tanimoto_hard(
                owner_oids, fid, n_hard_want, seen_kh, seen_rows, rng, neg_rows, neg_fids, neg_khs
            )
        rem_sf = max(0, n_sf_want - n_hard)

        # (1) Measured corpus-vs-corpus same-formula isomers (eliminates measured-vs-DB shortcut)
        n_corp = self._sample_csr(
            self.corp_grp_map, self.corp_grp_off, self.corp_grp_rows, self.corp_grp_kh,
            fid, min(4, rem_sf), seen_kh, seen_rows, rng, neg_rows, neg_fids, neg_khs,
        )
        # (2) Heavy-NP complexity-matched COCONUT+LOTUS same-formula rivals
        rem_sf2 = max(0, rem_sf - n_corp)
        np_quota = max(3, int(round(0.55 * rem_sf2))) if (mass >= 350.0 or target_nh >= 24) else max(2, int(round(0.35 * rem_sf2)))
        n_np = self._sample_csr(
            self.np_grp_map, self.np_grp_off, self.np_grp_rows, self.np_grp_kh,
            fid, min(np_quota, rem_sf2), seen_kh, seen_rows, rng, neg_rows, neg_fids, neg_khs,
        )
        # (3) Diverse DB same-formula rivals
        self._sample_csr(
            self.db_grp_map, self.db_grp_off, self.db_grp_rows, self.db_grp_kh,
            fid, max(0, rem_sf2 - n_np), seen_kh, seen_rows, rng, neg_rows, neg_fids, neg_khs,
        )
        # (4) 10-ppm complexity-matched cross-formula rivals (55% COCONUT+LOTUS NP, 45% DB)
        rem = n_neg_want - len(neg_rows)
        if rem > 0:
            np_m_want = max(1, int(round(0.60 * rem))) if (mass >= 350.0 or target_nh >= 24) else (rem // 2)
            self._sample_mass_pool(
                self.np_mass, self.np_mass_row, self.np_mass_fid, self.np_mass_kh, self.np_mass_nh,
                mass, target_nh, np_m_want, seen_kh, seen_rows, rng, neg_rows, neg_fids, neg_khs,
                prefer_diff_fid=(fid if n_cross_res > 0 else None),
            )
            rem2 = n_neg_want - len(neg_rows)
            if rem2 > 0:
                self._sample_mass_pool(
                    self.db_mass, self.db_mass_row, self.db_mass_fid, self.db_mass_kh, self.db_mass_nh,
                    mass, target_nh, rem2, seen_kh, seen_rows, rng, neg_rows, neg_fids, neg_khs,
                    prefer_diff_fid=(fid if n_cross_res > 0 else None),
                )
        return neg_rows, neg_fids, neg_khs

    @staticmethod
    def _compact_fids(fids: list[int]) -> list[int]:
        g_local: dict[int, int] = {}
        out: list[int] = []
        for g in fids:
            fid = g_local.get(g)
            if fid is None:
                fid = len(g_local)
                g_local[g] = fid
            out.append(fid)
        return out

    def sample_bag(
        self,
        owner_idx: int,
        rng: np.random.Generator,
        *,
        c_max: int = 20,
        s_max: int = 4,
        absent_frac: float = 0.15,
        cross_formula_prob: float = 0.40,
        tanimoto_hard_frac: float = 0.55,
    ) -> dict:
        """Stream one V4+H2-clean `library_open_v2` multi-scan bag with Tanimoto-hard + heavy-NP rivals."""
        oid = int(owner_idx)
        t_row = int(self.owner_row[oid])
        t_fid = int(self.owner_fid[oid])
        t_mass = float(self.owner_mass[oid])
        t_nh = int(self.owner_n_heavy[oid])
        t_kh = int(self.owner_kh[oid])

        chosen_scans = self._sample_owner_scans(oid, rng, s_max)
        is_absent = bool(absent_frac > 0.0 and rng.random() < absent_frac)
        n_neg_want = c_max if is_absent else max(1, c_max - 1)
        seen_kh: set[int] = {t_kh}
        seen_rows: set[int] = {t_row}
        neg_rows, neg_fids, neg_khs = self._fill_rivals(
            t_fid,
            t_mass,
            t_nh,
            n_neg_want,
            seen_kh,
            seen_rows,
            rng,
            cross_formula_prob=cross_formula_prob,
            owner_oids=(oid,),
            tanimoto_hard_frac=tanimoto_hard_frac,
        )

        if is_absent and len(neg_rows) >= 2:
            cand_rows = neg_rows[:c_max]
            cand_fids = neg_fids[:c_max]
            cand_khs = neg_khs[:c_max]
            t_orig = -1
            has_t = False
        else:
            cand_rows = [t_row] + neg_rows[: max(0, c_max - 1)]
            cand_fids = [t_fid] + neg_fids[: max(0, c_max - 1)]
            cand_khs = [t_kh] + neg_khs[: max(0, c_max - 1)]
            t_orig = 0
            has_t = True

        perm = rng.permutation(len(cand_rows))
        rows_s = [cand_rows[i] for i in perm]
        fids_s = self._compact_fids([cand_fids[i] for i in perm])
        khs_s = [cand_khs[i] for i in perm]
        t_idx = int(np.where(perm == t_orig)[0][0]) if (has_t and t_orig >= 0) else -1
        return {
            "bag_id": -(oid + 1),
            "qid": int(self.owner_mol_id[oid]),
            "rows": rows_s,
            "formula_ids": fids_s,
            "cand_khs": khs_s,
            "truth_kh": int(t_kh),
            "spectra": chosen_scans,
            "truth_idx": t_idx,
            "bag_has_truth": has_t and (t_idx >= 0),
        }

    def sample_reciprocal_pair(
        self,
        owner_idx: int,
        rng: np.random.Generator,
        *,
        c_max: int = 20,
        s_max: int = 4,
        cross_formula_prob: float = 0.35,
        recip_group_id: int = 1,
        tanimoto_hard_frac: float = 0.55,
    ) -> list[dict]:
        """Sample a reciprocal measured-isomer pair `(bag_A, bag_B)` sharing ONE exact candidate pool `C_AB`."""
        oid_a = int(owner_idx)
        fid = int(self.owner_fid[oid_a])
        kh_a = int(self.owner_kh[oid_a])
        row_a = int(self.owner_row[oid_a])

        # Prefer same-(formula, adduct) partner (75% prob) so (S_A, S_B) test pure structural isomer physics
        oid_b = -1
        shared_add: int | None = None
        if rng.random() < 0.75:
            s0, s1 = int(self.owner_scan_off[oid_a]), int(self.owner_scan_off[oid_a + 1])
            adds_a = np.unique(self.owner_scan_add[s0:s1])
            rng.shuffle(adds_a)
            for ad in adds_a.tolist():
                fa_idx = self.fa_grp_map.get((fid, int(ad)))
                if fa_idx is None:
                    continue
                lo, hi = int(self.fa_grp_off[fa_idx]), int(self.fa_grp_off[fa_idx + 1])
                cands = self.fa_grp_oid[lo:hi]
                # Draw random distinct-key partner
                for _ in range(min(8, len(cands))):
                    cand_o = int(cands[int(rng.integers(0, len(cands)))])
                    if cand_o != oid_a and int(self.owner_kh[cand_o]) != kh_a and int(self.owner_row[cand_o]) != row_a:
                        oid_b = cand_o
                        shared_add = int(ad)
                        break
                if oid_b >= 0:
                    break

        # Fallback: any distinct-key same-formula measured partner
        if oid_b < 0:
            g_idx = self.corp_grp_map.get(fid)
            if g_idx is not None:
                lo, hi = int(self.corp_grp_off[g_idx]), int(self.corp_grp_off[g_idx + 1])
                cands = self.corp_grp_oid[lo:hi]
                for _ in range(min(12, len(cands))):
                    cand_o = int(cands[int(rng.integers(0, len(cands)))])
                    if cand_o != oid_a and int(self.owner_kh[cand_o]) != kh_a and int(self.owner_row[cand_o]) != row_a:
                        oid_b = cand_o
                        break
                if oid_b < 0:
                    diff = [
                        int(o)
                        for o in cands.tolist()
                        if int(o) != oid_a and int(self.owner_kh[int(o)]) != kh_a and int(self.owner_row[int(o)]) != row_a
                    ]
                    if diff:
                        oid_b = diff[int(rng.integers(0, len(diff)))]

        if oid_b < 0:
            return [
                self.sample_bag(
                    oid_a,
                    rng,
                    c_max=c_max,
                    s_max=s_max,
                    absent_frac=0.0,
                    cross_formula_prob=cross_formula_prob,
                    tanimoto_hard_frac=tanimoto_hard_frac,
                )
            ]

        row_b = int(self.owner_row[oid_b])
        kh_b = int(self.owner_kh[oid_b])
        mass = float(self.owner_mass[oid_a])
        target_nh = int(self.owner_n_heavy[oid_a])

        scans_a = self._sample_owner_scans(oid_a, rng, s_max, prefer_adduct=shared_add)
        scans_b = self._sample_owner_scans(oid_b, rng, s_max, prefer_adduct=shared_add)

        seen_kh: set[int] = {kh_a, kh_b}
        seen_rows: set[int] = {row_a, row_b}
        n_extra = max(0, c_max - 2)
        neg_rows, neg_fids, neg_khs = self._fill_rivals(
            fid,
            mass,
            target_nh,
            n_extra,
            seen_kh,
            seen_rows,
            rng,
            cross_formula_prob=cross_formula_prob,
            owner_oids=(oid_a, oid_b),
            tanimoto_hard_frac=tanimoto_hard_frac,
        )
        shared_rows = [row_a, row_b] + neg_rows[:n_extra]
        shared_fids = [fid, fid] + neg_fids[:n_extra]
        shared_khs = [kh_a, kh_b] + neg_khs[:n_extra]
        n_c = len(shared_rows)

        perm_a = rng.permutation(n_c)
        rows_a = [shared_rows[i] for i in perm_a]
        fids_a = self._compact_fids([shared_fids[i] for i in perm_a])
        khs_a = [shared_khs[i] for i in perm_a]
        t_a = int(np.where(perm_a == 0)[0][0])
        p_a = int(np.where(perm_a == 1)[0][0])

        perm_b = rng.permutation(n_c)
        rows_b = [shared_rows[i] for i in perm_b]
        fids_b = self._compact_fids([shared_fids[i] for i in perm_b])
        khs_b = [shared_khs[i] for i in perm_b]
        t_b = int(np.where(perm_b == 1)[0][0])
        p_b = int(np.where(perm_b == 0)[0][0])

        return [
            {
                "bag_id": -(oid_a + 1),
                "qid": int(self.owner_mol_id[oid_a]),
                "rows": rows_a,
                "formula_ids": fids_a,
                "cand_khs": khs_a,
                "truth_kh": int(kh_a),
                "spectra": scans_a,
                "truth_idx": t_a,
                "bag_has_truth": True,
                "recip_partner_idx": p_a,
                "recip_group": int(recip_group_id),
            },
            {
                "bag_id": -(oid_b + 1),
                "qid": int(self.owner_mol_id[oid_b]),
                "rows": rows_b,
                "formula_ids": fids_b,
                "cand_khs": khs_b,
                "truth_kh": int(kh_b),
                "spectra": scans_b,
                "truth_idx": t_b,
                "bag_has_truth": True,
                "recip_partner_idx": p_b,
                "recip_group": int(recip_group_id),
            },
        ]
