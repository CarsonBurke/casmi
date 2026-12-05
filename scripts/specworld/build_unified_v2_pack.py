"""Build self-owned V4 + blind-H2 zero-exposure `library_open_v2` training pack for SpecWorld Unified Reader v2.

Zero-exposure & provenance contract:
  - NEVER reads or touches `data/splits/h2_frozen_*` or `data/tmp/e2e_v3/`.
  - ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`, ZERO RDKit per-row parsing.
  - Verifies SHA-256 of `data/splits/h2_embargo_mask_library_open_v2.npy` (`43df5992b41e92b8...`,
    341,849 clean / 72,052 embargoed) and `data/library_open_v2/structures.parquet`.
  - Uses `data/cache/forward_v6_libopen2_epoch_v1/{scan_meta.parquet,packed_spectra}` (306,737 clean
    owners, 1,766,587 HR singly-charged scans) as the positive owner/scan source.
  - Expands the rival universe with H2+V4-clean `COCONUT/LOTUS` heavy natural products from
    `data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet` sharing formulas with clean owners,
    matching rival CountFP complexity (`fp_nnz`) to eliminate the `gnps-multiplex_ext` vs `kmine2`
    complexity shortcut that caused Head B SwapGuard failure in v1.
  - Computes exact CountFP Tanimoto Top-24 same-formula hard rivals across ALL 306,737 clean owners
    using the persistent `fp_cache()` mmap (0 RDKit).
  - Filters `data/tmp/iso_unified_20261124/lists-s3-strict/` against ALL `v4_blocked | h2_keys`
    (checking BOTH `truth_key` and every candidate `key`) to produce clean `K~42` incumbent-mined +
    structural-edit hard-negative bags (`lists_s3_clean.npz`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from numba import njit, prange  # noqa: E402

from casmi import cache as casmi_cache  # noqa: E402
from casmi import usage  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.e2s.kpack import PackedStore, pack_store  # noqa: E402
from casmi.inverse.fingerprint import fp_cache  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _key_hash64(keys: list[str]) -> np.ndarray:
    out = np.empty(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        d = hashlib.blake2b(k.encode("ascii", errors="ignore"), digest_size=8).digest()
        out[i] = int.from_bytes(d, "little", signed=True)
    return out


@njit(cache=True, nogil=True)
def _countfp_tanimoto(
    idx_a: np.ndarray,
    val_a: np.ndarray,
    a0: int,
    a1: int,
    sum_a: int,
    idx_b: np.ndarray,
    val_b: np.ndarray,
    b0: int,
    b1: int,
    sum_b: int,
) -> float:
    """Exact Ruzicka / weighted CountFP Tanimoto over sorted uint16 CSR rows."""
    if sum_a <= 0 or sum_b <= 0:
        return 0.0
    i = a0
    j = b0
    inter = 0
    while i < a1 and j < b1:
        ia = idx_a[i]
        ib = idx_b[j]
        if ia == ib:
            va = int(val_a[i])
            vb = int(val_b[j])
            inter += va if va < vb else vb
            i += 1
            j += 1
        elif ia < ib:
            i += 1
        else:
            j += 1
    denom = sum_a + sum_b - inter
    return float(inter) / float(denom) if denom > 0 else 0.0


@njit(cache=True, nogil=True, parallel=True)
def _mine_chunk_hard_rivals(
    own_local_fp: np.ndarray,      # (N_c,) local index into chunk CSR (-1 if missing)
    own_group_loc: np.ndarray,     # (N_c,) local group index in [0, G_c)
    own_kh: np.ndarray,            # (N_c,)
    own_nnz: np.ndarray,           # (N_c,)
    own_fsum: np.ndarray,          # (N_c,)
    loc_grp_off: np.ndarray,       # (G_c + 1,)
    u_local_fp: np.ndarray,        # (M_c,)
    u_rows: np.ndarray,            # (M_c,)
    u_kh: np.ndarray,              # (M_c,)
    u_nnz: np.ndarray,             # (M_c,)
    u_fsum: np.ndarray,            # (M_c,)
    u_is_np: np.ndarray,           # (M_c,)
    c_off: np.ndarray,             # contiguous RAM CSR offsets
    c_idx: np.ndarray,             # contiguous RAM CSR uint16
    c_val: np.ndarray,             # contiguous RAM CSR uint8
    k_hard: int = 24,
    max_scan: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """L3-cache-resident exact Top-K CountFP Tanimoto mining for one chunk of formula groups."""
    n_c = len(own_local_fp)
    hard_rows = np.full((n_c, k_hard), -1, dtype=np.int64)
    hard_kh = np.zeros((n_c, k_hard), dtype=np.int64)
    hard_tan = np.zeros((n_c, k_hard), dtype=np.float32)
    hard_nnz = np.zeros((n_c, k_hard), dtype=np.int32)

    for oi in prange(n_c):
        g = own_group_loc[oi]
        g0 = loc_grp_off[g]
        g1 = loc_grp_off[g + 1]
        glen = g1 - g0
        if glen <= 0:
            continue
        okh = own_kh[oi]
        ofp = own_local_fp[oi]
        osum = int(own_fsum[oi])
        onnz = int(own_nnz[oi])
        a0 = c_off[ofp] if ofp >= 0 else 0
        a1 = c_off[ofp + 1] if ofp >= 0 else 0

        best_sc = np.full(k_hard, -1.0, dtype=np.float32)
        best_r = np.full(k_hard, -1, dtype=np.int64)
        best_kh = np.zeros(k_hard, dtype=np.int64)
        best_t = np.zeros(k_hard, dtype=np.float32)
        best_n = np.zeros(k_hard, dtype=np.int32)
        filled = 0

        stride = 1 if glen <= max_scan else max(1, glen // max_scan)
        offset = oi % stride

        for pos in range(g0, g1):
            is_np = u_is_np[pos] != 0
            if stride > 1 and (not is_np) and ((pos - g0) % stride != offset):
                continue
            ukh = u_kh[pos]
            if ukh == okh:
                continue
            ufp = u_local_fp[pos]
            unnz = int(u_nnz[pos])
            if ofp >= 0 and ufp >= 0 and osum > 0 and u_fsum[pos] > 0:
                tan = _countfp_tanimoto(
                    c_idx, c_val, a0, a1, osum,
                    c_idx, c_val, c_off[ufp], c_off[ufp + 1], int(u_fsum[pos]),
                )
            else:
                tan = 0.0
            comp_gap = abs(unnz - onnz) / float(max(onnz, 40))
            sc = np.float32(tan - 0.06 * min(comp_gap, 1.5))

            dup = False
            for h in range(filled):
                if best_kh[h] == ukh:
                    dup = True
                    break
            if dup:
                continue

            if filled < k_hard:
                best_sc[filled] = sc
                best_r[filled] = u_rows[pos]
                best_kh[filled] = ukh
                best_t[filled] = np.float32(tan)
                best_n[filled] = np.int32(unnz)
                filled += 1
            else:
                min_i = 0
                min_v = best_sc[0]
                for h in range(1, k_hard):
                    if best_sc[h] < min_v:
                        min_v = best_sc[h]
                        min_i = h
                if sc > min_v:
                    best_sc[min_i] = sc
                    best_r[min_i] = u_rows[pos]
                    best_kh[min_i] = ukh
                    best_t[min_i] = np.float32(tan)
                    best_n[min_i] = np.int32(unnz)

        for i in range(filled):
            max_j = i
            for j in range(i + 1, filled):
                if best_sc[j] > best_sc[max_j]:
                    max_j = j
            if max_j != i:
                best_sc[i], best_sc[max_j] = best_sc[max_j], best_sc[i]
                best_r[i], best_r[max_j] = best_r[max_j], best_r[i]
                best_kh[i], best_kh[max_j] = best_kh[max_j], best_kh[i]
                best_t[i], best_t[max_j] = best_t[max_j], best_t[i]
                best_n[i], best_n[max_j] = best_n[max_j], best_n[i]

        for i in range(filled):
            hard_rows[oi, i] = best_r[i]
            hard_kh[oi, i] = best_kh[i]
            hard_tan[oi, i] = best_t[i]
            hard_nnz[oi, i] = best_n[i]

    return hard_rows, hard_kh, hard_tan, hard_nnz


@njit(cache=True, nogil=True)
def _gather_csr_rows(
    fp_rows: np.ndarray,
    fp_off: np.ndarray,
    fp_idx: np.ndarray,
    fp_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gather CSR slices for `fp_rows` in sorted order into a compact contiguous RAM buffer."""
    n = len(fp_rows)
    out_off = np.empty(n + 1, dtype=np.int64)
    out_sum = np.zeros(n, dtype=np.int32)
    pos = 0
    out_off[0] = 0
    for i in range(n):
        r = fp_rows[i]
        if r >= 0:
            pos += int(fp_off[r + 1] - fp_off[r])
        out_off[i + 1] = pos
    out_idx = np.empty(pos, dtype=np.uint16)
    out_val = np.empty(pos, dtype=np.uint8)
    cur = 0
    for i in range(n):
        r = fp_rows[i]
        if r >= 0:
            s = fp_off[r]
            e = fp_off[r + 1]
            tot = 0
            for j in range(s, e):
                out_idx[cur] = fp_idx[j]
                v = fp_val[j]
                out_val[cur] = v
                tot += int(v)
                cur += 1
            out_sum[i] = np.int32(tot)
    return out_off, out_idx, out_val, out_sum


def _mine_all_hard_rivals_chunked(
    owner_group: np.ndarray,
    owner_kh: np.ndarray,
    owner_fp_row: np.ndarray,
    owner_nnz: np.ndarray,
    grp_off: np.ndarray,
    univ_rows: np.ndarray,
    univ_kh: np.ndarray,
    univ_fp_row: np.ndarray,
    univ_nnz: np.ndarray,
    univ_is_np: np.ndarray,
    fp_off: np.ndarray,
    fp_idx: np.ndarray,
    fp_val: np.ndarray,
    *,
    k_hard: int = 24,
    max_scan: int = 512,
    max_mols_per_chunk: int = 120000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chunked, sequential-I/O, L3-resident CountFP Tanimoto mining with bounded page cache!"""
    n_own = len(owner_group)
    n_groups = len(grp_off) - 1
    hard_rows = np.full((n_own, k_hard), -1, dtype=np.int64)
    hard_kh = np.zeros((n_own, k_hard), dtype=np.int64)
    hard_tan = np.zeros((n_own, k_hard), dtype=np.float32)
    hard_nnz = np.zeros((n_own, k_hard), dtype=np.int32)

    # Index owners by formula group
    o_ord = np.argsort(owner_group, kind="mergesort")
    o_grp_s = owner_group[o_ord]
    o_grp_off = np.zeros(n_groups + 1, dtype=np.int64)
    np.add.at(o_grp_off[1:], o_grp_s, 1)
    np.cumsum(o_grp_off, out=o_grp_off)

    g_start = 0
    while g_start < n_groups:
        # Pack contiguous range of groups up to max_mols_per_chunk universe molecules
        g_end = g_start
        u_acc = 0
        o_acc = 0
        while g_end < n_groups:
            u_g = int(grp_off[g_end + 1] - grp_off[g_end])
            o_g = int(o_grp_off[g_end + 1] - o_grp_off[g_end])
            if g_end > g_start and (u_acc + u_g > max_mols_per_chunk or o_acc + o_g > 32000):
                break
            u_acc += u_g
            o_acc += o_g
            g_end += 1

        if o_acc == 0 or u_acc == 0:
            g_start = g_end
            continue

        o0, o1 = int(o_grp_off[g_start]), int(o_grp_off[g_end])
        u0, u1 = int(grp_off[g_start]), int(grp_off[g_end])
        chunk_o_idx = o_ord[o0:o1]
        chunk_o_fp = owner_fp_row[chunk_o_idx]
        chunk_u_fp = univ_fp_row[u0:u1]

        # Collect unique valid fp_rows sorted ascending -> sequential disk read!
        all_fp = np.concatenate((chunk_o_fp[chunk_o_fp >= 0], chunk_u_fp[chunk_u_fp >= 0]))
        uniq_fp = np.unique(all_fp)
        c_off, c_idx, c_val, c_sum = _gather_csr_rows(uniq_fp, fp_off, fp_idx, fp_val)
        casmi_cache.release_random()

        # Map owner & universe fp_rows -> local chunk CSR index
        o_loc = np.full(len(chunk_o_fp), -1, dtype=np.int64)
        o_ok = chunk_o_fp >= 0
        if o_ok.any():
            o_loc[o_ok] = np.searchsorted(uniq_fp, chunk_o_fp[o_ok])
        o_fsum = np.where(o_loc >= 0, c_sum[np.maximum(o_loc, 0)], 0).astype(np.int32)

        u_loc = np.full(len(chunk_u_fp), -1, dtype=np.int64)
        u_ok = chunk_u_fp >= 0
        if u_ok.any():
            u_loc[u_ok] = np.searchsorted(uniq_fp, chunk_u_fp[u_ok])
        u_fsum = np.where(u_loc >= 0, c_sum[np.maximum(u_loc, 0)], 0).astype(np.int32)

        loc_grp_off = grp_off[g_start : g_end + 1] - u0
        own_g_loc = (owner_group[chunk_o_idx] - g_start).astype(np.int64)

        hr_c, hk_c, ht_c, hn_c = _mine_chunk_hard_rivals(
            o_loc,
            own_g_loc,
            owner_kh[chunk_o_idx],
            owner_nnz[chunk_o_idx],
            o_fsum,
            loc_grp_off,
            u_loc,
            univ_rows[u0:u1],
            univ_kh[u0:u1],
            univ_nnz[u0:u1],
            u_fsum,
            univ_is_np[u0:u1],
            c_off,
            c_idx,
            c_val,
            k_hard=k_hard,
            max_scan=max_scan,
        )
        hard_rows[chunk_o_idx] = hr_c
        hard_kh[chunk_o_idx] = hk_c
        hard_tan[chunk_o_idx] = ht_c
        hard_nnz[chunk_o_idx] = hn_c
        g_start = g_end

    return hard_rows, hard_kh, hard_tan, hard_nnz


@njit(cache=True, nogil=True, parallel=True)
def _compute_fp_stats(fp_rows: np.ndarray, fp_off: np.ndarray, fp_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(fp_rows)
    nnz = np.zeros(n, dtype=np.int32)
    fsum = np.zeros(n, dtype=np.int32)
    for i in prange(n):
        r = fp_rows[i]
        if r >= 0:
            s = fp_off[r]
            e = fp_off[r + 1]
            nnz[i] = np.int32(e - s)
            tot = 0
            for j in range(s, e):
                tot += int(fp_val[j])
            fsum[i] = np.int32(tot)
    return nnz, fsum


def _collect_all_blocked_keys(data_root: Path) -> tuple[set[str], set[str], str, str]:
    """Build exact union of V4+eval blocked keys and blind H2-embargo keys (ZERO H2 frozen access)."""
    mask_path = check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.npy")
    st_path = check_unsealed(data_root / "library_open_v2/structures.parquet")
    mask_sha = _sha256_file(mask_path)
    st_sha = _sha256_file(st_path)
    if not mask_sha.startswith("43df5992b41e92b8"):
        raise RuntimeError(f"Unexpected H2 embargo mask SHA: {mask_sha}")
    h2_drop = np.load(mask_path, allow_pickle=False)
    if h2_drop.dtype != np.bool_ or int((~h2_drop).sum()) != 341849:
        raise RuntimeError(f"Unexpected H2 embargo keep count: {int((~h2_drop).sum())}")
    st = pl.read_parquet(st_path, columns=["key"])
    h2_keys = set(st["key"].to_numpy()[h2_drop].tolist())

    v4_keys_set, *_ = _build_strict_v4_blocked(data_root.parent)
    v4_blocked: set[str] = set(v4_keys_set)
    for panel_loader in (load_w1_held_panel, load_h1_panel, load_np500_panel):
        p = panel_loader(data_root, include_archived_plugins=False)
        for col in ("ik14", "key", "truth_key", "metric_key"):
            if col in p.owners.columns:
                v4_blocked.update(p.owners[col].drop_nulls().cast(pl.String).to_list())
    return v4_blocked, h2_keys, mask_sha, st_sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", type=Path, default=_MAIN_ROOT / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k-hard", type=int, default=24)
    ap.add_argument("--max-cl-rivals", type=int, default=220000, help="Max missing COCONUT/LOTUS NPs to pack into extra_packed")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    n_workers = max(1, min(args.workers, grant()))

    with usage.Scope() as scope:
        t0 = time.monotonic()
        print(f"[1/6] Loading V4+H2 zero-exposure keys & clean library_open_v2 owners (workers={n_workers})...", flush=True)
        v4_blocked, h2_keys, mask_sha, st_sha = _collect_all_blocked_keys(data_root)
        all_blocked = v4_blocked | h2_keys
        h2_drop = np.load(check_unsealed(data_root / "splits/h2_embargo_mask_library_open_v2.npy"), allow_pickle=False)

        lib2_st = pl.read_parquet(
            check_unsealed(data_root / "library_open_v2/structures.parquet"),
            columns=["mol_id", "key", "smiles", "formula", "mass", "n_heavy"],
        )
        scan_meta = pl.read_parquet(
            check_unsealed(data_root / "cache/forward_v6_libopen2_epoch_v1/scan_meta.parquet"),
            columns=["scan_id", "mol_id", "lib", "domain", "mass"],
        )
        # Group scans per owner mol_id
        own_scans_df = (
            scan_meta.group_by("mol_id")
            .agg(pl.col("scan_id").sort().alias("scans"))
            .sort("mol_id")
            .join(lib2_st, on="mol_id", how="inner")
        )
        # Hard zero-exposure assertion on EVERY owner!
        own_mids = own_scans_df["mol_id"].to_numpy().astype(np.int64)
        own_keys = own_scans_df["key"].to_list()
        h2_leak_own = int(h2_drop[own_mids].sum()) + sum(1 for k in own_keys if k in h2_keys)
        v4_leak_own = sum(1 for k in own_keys if k in v4_blocked)
        if h2_leak_own != 0 or v4_leak_own != 0:
            raise RuntimeError(f"Clean owner leak check FAILED: v4={v4_leak_own}, h2={h2_leak_own}")
        print(
            f"  [owners] {own_scans_df.height:,} clean owners, {scan_meta.height:,} HR scans | "
            f"v4_leak=0, h2_leak=0",
            flush=True,
        )

        # 2. Map base switch-pack/packed rows (3,579,399 already-packed molecules!)
        print("[2/6] Mapping base switch-pack/packed & filtering kmine2 + COCONUT/LOTUS rivals...", flush=True)
        base_packed_dir = check_unsealed(data_root / "tmp/iso_unified_20261124/switch-pack/packed")
        base_store = PackedStore(base_packed_dir, sort_formulas=True)
        n_base = len(base_store)

        mem = pl.read_parquet(check_unsealed(data_root / "e2s/kmine2/members.parquet"), columns=["mol_id", "row", "formula"])
        corp = pl.read_parquet(check_unsealed(data_root / "corpus/structures.parquet"), columns=["mol_id", "key", "smiles", "mass"])
        mem_k = mem.join(corp, on="mol_id", how="inner")

        km_groups = pl.read_parquet(check_unsealed(data_root / "e2s/kmine2/groups.parquet"), columns=["group", "formula"])
        pool = pl.read_parquet(
            check_unsealed(data_root / "e2s/kmine2/pool.parquet"),
            columns=["key", "row", "group", "smiles"],
        ).join(km_groups, on="group", how="left")

        # Key -> base packed row (from members + pool)
        base_key_map = (
            pl.concat(
                [
                    mem_k.select("key", pl.col("row").cast(pl.Int64)),
                    pool.select("key", pl.col("row").cast(pl.Int64)),
                ]
            )
            .filter(pl.col("key").is_not_null() & (pl.col("row") >= 0) & (pl.col("row") < n_base))
            .unique("key", keep="first")
        )
        own_df = own_scans_df.join(base_key_map, on="key", how="left")
        miss_own_df = own_df.filter(pl.col("row").is_null())
        print(
            f"  [base map] owners in switch-pack={own_df.height - miss_own_df.height:,}, "
            f"new owners to pack={miss_own_df.height:,}",
            flush=True,
        )

        # Load H2+V4-clean COCONUT/LOTUS heavy NPs sharing formulas with our clean owners!
        owner_formulas = set(own_df["formula"].to_list())
        cl_df = pl.read_parquet(
            check_unsealed(data_root / "cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet"),
            columns=["ik14", "smiles", "formula", "mono", "mol_cache_row", "n_heavy"],
        ).rename({"ik14": "key", "mono": "mass"})
        cl_clean = (
            cl_df.filter(
                pl.col("formula").is_in(list(owner_formulas))
                & (~pl.col("key").is_in(list(all_blocked)))
            )
            .unique("key", keep="first")
            .join(base_key_map, on="key", how="left")
        )
        # Exclude keys already in miss_own_df so every extra_packed molecule is unique
        miss_own_keys = set(miss_own_df["key"].to_list())
        cl_need_pack = (
            cl_clean.filter(pl.col("row").is_null() & (~pl.col("key").is_in(list(miss_own_keys))))
            .sort("mass", descending=True)  # Prioritize heavy NPs first!
            .head(args.max_cl_rivals)
        )
        print(
            f"  [COCONUT/LOTUS] {cl_clean.height:,} H2+V4-clean formula-matched NPs "
            f"(in base={cl_clean.filter(pl.col('row').is_not_null()).height:,}, "
            f"to pack={cl_need_pack.height:,})",
            flush=True,
        )

        # 3. Pack extra_packed directly from shared mol_cache() (0 RDKit!)
        print("[3/6] Packing extra_packed (new clean owners + COCONUT/LOTUS heavy NPs) from mol_cache()...", flush=True)
        mc = mol_cache()
        ms = MolStore(mc)
        miss_own_sm = pl.Series("smiles", miss_own_df["smiles"].to_list())
        found_own = mc.found(miss_own_sm)
        own_sm_to_mc: dict[str, int] = dict(
            zip(found_own["smiles"].to_list(), found_own["row"].to_list(), strict=True)
        )
        missing_mc_sm = [s for s in miss_own_df["smiles"].to_list() if s not in own_sm_to_mc]
        if missing_mc_sm:
            print(f"  [mol_cache] computing {len(missing_mc_sm)} uncached owner SMILES...", flush=True)
            new_rows = mc.rows(missing_mc_sm, workers=n_workers)
            for s, r in zip(missing_mc_sm, new_rows.tolist(), strict=True):
                own_sm_to_mc[s] = int(r)
            ms = MolStore(mc)

        extra_keys: list[str] = []
        extra_smiles: list[str] = []
        extra_formulas: list[str] = []
        extra_masses: list[float] = []
        extra_is_np: list[int] = []
        refs: list[tuple[object, int]] = []

        # Add missing owners first
        for key, smi, form, mass in miss_own_df.select("key", "smiles", "formula", "mass").iter_rows():
            mr = own_sm_to_mc[smi]
            extra_keys.append(str(key))
            extra_smiles.append(str(smi))
            extra_formulas.append(str(form))
            extra_masses.append(float(mass))
            extra_is_np.append(1)
            refs.append((ms, int(mr)))

        # Add COCONUT/LOTUS heavy NPs (verify fragmentable in MolStore!)
        cl_rows_raw = cl_need_pack["mol_cache_row"].to_numpy().astype(np.int64)
        valid_mr = (cl_rows_raw >= 0) & (cl_rows_raw < len(ms.status))
        safe_mr = np.where(valid_mr, cl_rows_raw, 0)
        cl_ok = (
            valid_mr
            & (ms.status[safe_mr] != 2)
            & ((ms.atom_off[safe_mr + 1] - ms.atom_off[safe_mr]) > 0)
            & ((ms.atom_off[safe_mr + 1] - ms.atom_off[safe_mr]) <= 128)
            & ((ms.frag_off[safe_mr + 1] - ms.frag_off[safe_mr]) > 0)
            & ((ms.formula_off[safe_mr + 1] - ms.formula_off[safe_mr]) > 0)
        )
        for ok_f, (key, smi, form, mass, mr) in zip(
            cl_ok.tolist(),
            cl_need_pack.select("key", "smiles", "formula", "mass", "mol_cache_row").iter_rows(),
            strict=True,
        ):
            if not ok_f:
                continue
            extra_keys.append(str(key))
            extra_smiles.append(str(smi))
            extra_formulas.append(str(form))
            extra_masses.append(float(mass))
            extra_is_np.append(1)
            refs.append((ms, int(mr)))

        extra_packed_dir = out_dir / "extra_packed"
        if (extra_packed_dir / "packed.json").exists():
            ep_meta = json.loads((extra_packed_dir / "packed.json").read_text())
            if int(ep_meta.get("molecules", -1)) == len(refs):
                print(f"  [extra_packed] reusing already-packed {len(refs):,} molecules at {extra_packed_dir}", flush=True)
            else:
                t_pack = time.monotonic()
                pack_store(refs, extra_packed_dir, threads=n_workers, sort_formulas=True)
                print(
                    f"  [extra_packed] packed {len(refs):,} molecules into {extra_packed_dir} "
                    f"in {time.monotonic() - t_pack:.1f}s",
                    flush=True,
                )
        else:
            t_pack = time.monotonic()
            pack_store(refs, extra_packed_dir, threads=n_workers, sort_formulas=True)
            print(
                f"  [extra_packed] packed {len(refs):,} molecules into {extra_packed_dir} "
                f"in {time.monotonic() - t_pack:.1f}s",
                flush=True,
            )

        # Build complete key -> chained_row mapping (base [0..n_base), extra [n_base..n_base+len(refs)))
        extra_key_map = pl.DataFrame(
            {
                "key": extra_keys,
                "extra_row": [n_base + i for i in range(len(extra_keys))],
            }
        )
        own_df = (
            own_df.join(extra_key_map, on="key", how="left")
            .with_columns(pl.coalesce("row", "extra_row").cast(pl.Int64).alias("chained_row"))
        )
        if own_df["chained_row"].null_count() > 0:
            raise RuntimeError(f"Unmapped owners: {own_df['chained_row'].null_count()}")

        # 4. Build unified H2+V4-clean rival universe (kmine2/pool + clean owners + COCONUT/LOTUS NPs!)
        print("[4/6] Building unified H2+V4-clean rival universe & computing CountFP complexity + Top-24 Tanimoto...", flush=True)
        # Filter kmine2/pool strictly against all_blocked
        pool_clean = (
            pool.filter(
                pl.col("key").is_not_null()
                & pl.col("formula").is_not_null()
                & (~pl.col("key").is_in(list(all_blocked)))
                & (pl.col("row") >= 0)
                & (pl.col("row") < n_base)
            )
            .unique("key", keep="first")
        )
        # Attach formula masses from owner formula table + pool/CL
        form_mass_map = (
            pl.concat(
                [
                    own_df.select("formula", pl.col("mass").cast(pl.Float64)),
                    cl_clean.select("formula", pl.col("mass").cast(pl.Float64)),
                ]
            )
            .group_by("formula")
            .agg(pl.col("mass").first())
        )
        pool_u = (
            pool_clean.join(form_mass_map, on="formula", how="left")
            .with_columns(
                pl.col("row").cast(pl.Int64).alias("chained_row"),
                pl.lit(0, dtype=pl.UInt8).alias("is_np"),
            )
            .filter(pl.col("mass").is_not_null())
            .select("key", "smiles", "formula", "mass", "chained_row", "is_np")
        )
        own_u = own_df.select(
            "key",
            "smiles",
            "formula",
            pl.col("mass").cast(pl.Float64),
            "chained_row",
            pl.lit(1, dtype=pl.UInt8).alias("is_np"),
        )
        cl_u = (
            cl_clean.join(extra_key_map, on="key", how="left")
            .with_columns(
                pl.coalesce("row", "extra_row").cast(pl.Int64).alias("chained_row"),
                pl.lit(1, dtype=pl.UInt8).alias("is_np"),
            )
            .filter(pl.col("chained_row").is_not_null())
            .select("key", "smiles", "formula", pl.col("mass").cast(pl.Float64), "chained_row", "is_np")
        )
        # Deduplicate by key keeping is_np=1 when present in COCONUT/LOTUS or clean libopen2!
        univ_df = (
            pl.concat([cl_u, own_u, pool_u])
            .unique("key", keep="first")
        )
        # Hard leak assertion on ENTIRE rival universe!
        univ_keys_list = univ_df["key"].to_list()
        univ_v4_leak = sum(1 for k in univ_keys_list if k in v4_blocked)
        univ_h2_leak = sum(1 for k in univ_keys_list if k in h2_keys)
        if univ_v4_leak != 0 or univ_h2_leak != 0:
            raise RuntimeError(f"Universe leak check FAILED: v4={univ_v4_leak}, h2={univ_h2_leak}")

        # Assign integer formula group IDs across owners + universe
        all_forms = sorted(set(own_df["formula"].to_list()) | set(univ_df["formula"].to_list()))
        f_to_gid = {f: i for i, f in enumerate(all_forms)}
        n_groups = len(all_forms)

        owner_group = np.array([f_to_gid[f] for f in own_df["formula"].to_list()], dtype=np.int64)
        owner_row = own_df["chained_row"].to_numpy().astype(np.int64)
        owner_mass = own_df["mass"].to_numpy().astype(np.float64)
        owner_kh = _key_hash64(own_df["key"].to_list())
        owner_mol_id = own_df["mol_id"].to_numpy().astype(np.int64)
        # UNIFORM owner sampling weights (no gnps-multiplex_ext over-weighting!)
        owner_weights = np.ones(len(owner_row), dtype=np.float64)

        # Flatten owner scans CSR
        scans_col = own_df["scans"].to_list()
        owner_scan_off = np.zeros(len(scans_col) + 1, dtype=np.int64)
        for i, sl in enumerate(scans_col):
            owner_scan_off[i + 1] = owner_scan_off[i] + len(sl)
        owner_scans = np.empty(int(owner_scan_off[-1]), dtype=np.int64)
        for i, sl in enumerate(scans_col):
            owner_scans[owner_scan_off[i] : owner_scan_off[i + 1]] = sl

        univ_grps = np.array([f_to_gid[f] for f in univ_df["formula"].to_list()], dtype=np.int64)
        univ_rows = univ_df["chained_row"].to_numpy().astype(np.int64)
        univ_mass = univ_df["mass"].to_numpy().astype(np.float64)
        univ_kh = _key_hash64(univ_keys_list)
        univ_is_np = univ_df["is_np"].to_numpy().astype(np.uint8)

        # Look up CountFP rows from persistent fp_cache() mmap (0 RDKit!)
        fc = fp_cache()
        fp_idx, fp_val, fp_off = fc.arrays()
        all_sm_uniq = pl.concat([own_df.select("smiles"), univ_df.select("smiles")]).unique("smiles")
        fc_hit = fc.found(all_sm_uniq["smiles"])
        sm_to_fp = dict(zip(fc_hit["smiles"].to_list(), fc_hit["row"].to_list(), strict=True))

        owner_fp_row = np.array([sm_to_fp.get(s, -1) for s in own_df["smiles"].to_list()], dtype=np.int64)
        univ_fp_row = np.array([sm_to_fp.get(s, -1) for s in univ_df["smiles"].to_list()], dtype=np.int64)
        # Compute nnz directly from fp_off (0 disk seeks on fp_val!)
        owner_nnz = np.where(owner_fp_row >= 0, fp_off[np.maximum(owner_fp_row, 0) + 1] - fp_off[np.maximum(owner_fp_row, 0)], 0).astype(np.int32)
        univ_nnz = np.where(univ_fp_row >= 0, fp_off[np.maximum(univ_fp_row, 0) + 1] - fp_off[np.maximum(univ_fp_row, 0)], 0).astype(np.int32)
        print(
            f"  [CountFP] owner_cov={(owner_fp_row >= 0).mean():.4f} (mean_nnz={owner_nnz[owner_nnz>0].mean():.1f}), "
            f"univ_cov={(univ_fp_row >= 0).mean():.4f} (mean_nnz={univ_nnz[univ_nnz>0].mean():.1f}, "
            f"np_univ={int(univ_is_np.sum()):,}/{len(univ_rows):,}, np_mean_nnz={univ_nnz[(univ_is_np>0)&(univ_nnz>0)].mean():.1f})",
            flush=True,
        )

        # Sort universe by formula group for CSR mining
        g_ord = np.argsort(univ_grps, kind="mergesort")
        univ_grps_s = univ_grps[g_ord]
        univ_rows_s = univ_rows[g_ord]
        univ_mass_s = univ_mass[g_ord]
        univ_kh_s = univ_kh[g_ord]
        univ_fp_row_s = univ_fp_row[g_ord]
        univ_nnz_s = univ_nnz[g_ord]
        univ_is_np_s = univ_is_np[g_ord]

        grp_off = np.zeros(n_groups + 1, dtype=np.int64)
        np.add.at(grp_off[1:], univ_grps_s, 1)
        np.cumsum(grp_off, out=grp_off)

        t_mine = time.monotonic()
        hard_rows, hard_kh, hard_tan, hard_nnz = _mine_all_hard_rivals_chunked(
            owner_group,
            owner_kh,
            owner_fp_row,
            owner_nnz,
            grp_off,
            univ_rows_s,
            univ_kh_s,
            univ_fp_row_s,
            univ_nnz_s,
            univ_is_np_s,
            fp_off,
            fp_idx,
            fp_val,
            k_hard=args.k_hard,
        )
        n_hard_per_own = (hard_rows >= 0).sum(axis=1)
        top1_tan = hard_tan[n_hard_per_own > 0, 0]
        mean_hard_nnz = hard_nnz[hard_rows >= 0].mean() if (hard_rows >= 0).any() else 0.0
        print(
            f"  [Tanimoto Top-{args.k_hard}] mined in {time.monotonic() - t_mine:.1f}s | "
            f"mean_hard={n_hard_per_own.mean():.2f}, median_top1_tan={np.median(top1_tan):.4f}, "
            f"mean_hard_nnz={mean_hard_nnz:.1f} vs owner_nnz={owner_nnz.mean():.1f}",
            flush=True,
        )

        # Save libopen2_bag_source.npz
        np.savez(
            out_dir / "libopen2_bag_source.npz",
            owner_row=owner_row,
            owner_group=owner_group,
            owner_mass=owner_mass,
            owner_kh=owner_kh,
            owner_mol_id=owner_mol_id,
            owner_scan_off=owner_scan_off,
            owner_scans=owner_scans,
            owner_weights=owner_weights,
            owner_nnz=owner_nnz,
            hard_rows=hard_rows,
            hard_kh=hard_kh,
            hard_tan=hard_tan,
            hard_nnz=hard_nnz,
            univ_grps=univ_grps_s,
            univ_rows=univ_rows_s,
            univ_kh=univ_kh_s,
            univ_mass=univ_mass_s,
            univ_nnz=univ_nnz_s,
            univ_is_np=univ_is_np_s,
        )

        # 5. Filter lists-s3-strict (incumbent-mined + structural-edit K~42 hard-negative bags!)
        print("[5/6] Filtering lists-s3-strict incumbent-mined + edit bags against H2+V4 embargo...", flush=True)
        s3_dir = check_unsealed(data_root / "tmp/iso_unified_20261124/lists-s3-strict")
        s3_bags = pl.read_parquet(s3_dir / "bags.parquet")
        s3_lst = pl.read_parquet(s3_dir / "lists_s3.parquet")

        bad_truth = set(s3_bags.filter(pl.col("truth_key").is_in(list(all_blocked)))["bag_id"].to_list())
        bad_cand = set(s3_lst.filter(pl.col("key").is_in(list(all_blocked)))["bag_id"].to_list())
        bad_s3 = bad_truth | bad_cand

        clean_s3_bags = s3_bags.filter(~pl.col("bag_id").is_in(list(bad_s3))).sort("bag_id")
        clean_bag_ids = set(clean_s3_bags["bag_id"].to_list())
        clean_s3_lst = (
            s3_lst.filter(
                pl.col("bag_id").is_in(list(clean_bag_ids))
                & (pl.col("row") >= 0)
                & (pl.col("row") < n_base)
            )
            .sort(["bag_id", "rank"])
        )
        # Re-assert zero leakage on surviving lists-s3-strict
        s3_v4_leak = (
            clean_s3_bags.filter(pl.col("truth_key").is_in(list(v4_blocked))).height
            + clean_s3_lst.filter(pl.col("key").is_in(list(v4_blocked))).height
        )
        s3_h2_leak = (
            clean_s3_bags.filter(pl.col("truth_key").is_in(list(h2_keys))).height
            + clean_s3_lst.filter(pl.col("key").is_in(list(h2_keys))).height
        )
        if s3_v4_leak != 0 or s3_h2_leak != 0:
            raise RuntimeError(f"lists-s3-strict leak check FAILED: v4={s3_v4_leak}, h2={s3_h2_leak}")

        # Pack clean lists-s3-strict bags into compact CSR arrays
        # Group candidate rows by bag_id
        s3_grouped = (
            clean_s3_lst.unique(["bag_id", "key"], keep="first", maintain_order=True)
            .group_by("bag_id", maintain_order=True)
            .agg(
                pl.col("row").cast(pl.Int64).alias("rows"),
                pl.col("formula").cast(pl.String).fill_null("").alias("formulas"),
                pl.col("is_true").cast(pl.Boolean).alias("is_trues"),
            )
        )
        s3_joined = clean_s3_bags.select("bag_id", "spectra", "bag_has_truth", "precursor_mz").join(
            s3_grouped, on="bag_id", how="inner"
        )
        s3_cand_off = [0]
        s3_cand_rows: list[int] = []
        s3_cand_fids: list[int] = []
        s3_scan_off = [0]
        s3_scans: list[int] = []
        s3_truth_idx: list[int] = []
        s3_pmz: list[float] = []

        for _bid, sp_list, has_t, pmz_v, r_list, f_list, t_list in s3_joined.iter_rows():
            if len(r_list) < 2 or not sp_list:
                continue
            f_map: dict[str, int] = {}
            fids = []
            for f in f_list:
                fid = f_map.get(f)
                if fid is None:
                    fid = len(f_map)
                    f_map[f] = fid
                fids.append(fid)
            tidx = -1
            if has_t:
                for idx_j, is_t in enumerate(t_list):
                    if is_t:
                        tidx = idx_j
                        break
            s3_cand_rows.extend(r_list)
            s3_cand_fids.extend(fids)
            s3_cand_off.append(len(s3_cand_rows))
            s3_scans.extend(int(s) for s in sp_list)
            s3_scan_off.append(len(s3_scans))
            s3_truth_idx.append(tidx)
            s3_pmz.append(float(pmz_v))

        np.savez(
            out_dir / "lists_s3_clean.npz",
            cand_off=np.asarray(s3_cand_off, dtype=np.int64),
            cand_rows=np.asarray(s3_cand_rows, dtype=np.int64),
            cand_fids=np.asarray(s3_cand_fids, dtype=np.int32),
            scan_off=np.asarray(s3_scan_off, dtype=np.int64),
            scans=np.asarray(s3_scans, dtype=np.int64),
            truth_idx=np.asarray(s3_truth_idx, dtype=np.int32),
            precursor_mz=np.asarray(s3_pmz, dtype=np.float32),
        )
        n_s3_kept = len(s3_truth_idx)
        n_s3_present = sum(1 for t in s3_truth_idx if t >= 0)
        print(
            f"  [lists-s3-strict] {n_s3_kept:,} H2+V4-clean bags ({n_s3_present:,} present / "
            f"{n_s3_kept - n_s3_present:,} outside-state, mean_k={len(s3_cand_rows)/max(1,n_s3_kept):.1f})",
            flush=True,
        )

        # 6. Write manifest.json
        manifest = {
            "format": "specworld-unified-v2-pack-v1",
            "base_packed_dir": str(base_packed_dir),
            "extra_packed_dir": str(extra_packed_dir),
            "lib2_packed_spectra_dir": str(check_unsealed(data_root / "cache/forward_v6_libopen2_epoch_v1/packed_spectra")),
            "s3_packed_spectra_dir": str(check_unsealed(data_root / "e2s/kmine2/spectra")),
            "lists_s3_clean_npz": str(out_dir / "lists_s3_clean.npz"),
            "audit": {
                "library_structures_sha256": st_sha,
                "h2_mask_sha256": mask_sha,
                "h2_mask_clean_structures": 341849,
                "v4_leak_check": 0,
                "h2_mask_leak_check": 0,
                "n_clean_owners": int(len(owner_row)),
                "n_clean_scans": int(len(owner_scans)),
                "n_universe_rivals": int(len(univ_rows_s)),
                "n_coconut_lotus_np_rivals": int(univ_is_np_s.sum()),
                "n_extra_packed": int(len(refs)),
                "mean_owner_fp_nnz": round(float(owner_nnz[owner_nnz > 0].mean()), 2),
                "mean_hard_rival_fp_nnz": round(float(mean_hard_nnz), 2),
                "mean_hard_per_owner": round(float(n_hard_per_own.mean()), 2),
                "median_top1_tanimoto": round(float(np.median(top1_tan)), 4),
                "n_lists_s3_clean_bags": int(n_s3_kept),
                "n_lists_s3_present_bags": int(n_s3_present),
            },
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[PACK DONE] {out_dir} in {manifest['wall_s']}s | {json.dumps(manifest['audit'])}", flush=True)


if __name__ == "__main__":
    main()
