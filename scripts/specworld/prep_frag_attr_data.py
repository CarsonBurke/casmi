"""Build V4 + blind-H2 zero-exposure 3-source hard-contrast dataset & held-out reciprocal/MCS-bond benchmark
for `FragAttrScorer v1`.

Sources (ALL strictly V4 + blind-H2 clean: `v4_leak_check == 0`, `h2_mask_leak_check == 0`, ZERO NIST, ZERO pc_sids):
  A. Measured Reciprocal Isomer Pairs (`library_open_v2` + `forward_v6_libopen2_epoch_v1/packed_spectra`):
     - `recip_train.parquet`: bidirectional `(A, B)` pairs + up to 6 hard same-formula rivals (98% formulas).
     - `recip_val.parquet` + `recip_val_mcs.npz`: 500 strictly formula-disjoint held-out reciprocal isomer pairs
       with exact RDKit `rdFMCS` ground-truth wrong-bond masks aligned bit-for-bit to `PackedStore` bonds.
  B. Clean S3 Incumbent Wrong-Winner + Structural-Edit Bags (`lists-s3-strict` filtered by V4 + H2 + val_formulas):
     - `s3_train.parquet`: truth + up to 11 hardest rivals (same-formula + generated edits + top incumbent blockers).
  C. Clean Writer / GC Sibling Hard-Negative Bags (`writer_hn_pack` filtered by V4 + H2 + val_formulas):
     - `writer_hn_train.parquet`: real writer/GC sibling decoys.

Zero RDKit on training molecules (reuses `data/e2s/kmine2/packed` + `casmi.molstore.mol_cache()`).
RDKit `rdFMCS` runs ONLY on the 500 held-out validation pairs for exact ground-truth wrong-bond localization AUC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from numba import njit  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdFMCS  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store  # noqa: E402
from casmi.inverse.fingerprint import fp_cache  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402

RDLogger.DisableLog("rdApp.*")

EXPECTED_H2_MASK_SHA_PREFIX = "43df5992b41e92b8"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_val_formula(formula: str) -> bool:
    d = hashlib.blake2b(formula.encode("ascii", errors="ignore"), digest_size=4).digest()
    return (int.from_bytes(d, "little") % 50) == 0


@njit(cache=True, nogil=True)
def _countfp_tan(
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
    if sum_a <= 0 or sum_b <= 0:
        return 0.0
    i, j, inter = a0, b0, 0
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


@njit(cache=True, nogil=True)
def _pair_formula_group(
    fp_off: np.ndarray,
    fp_idx: np.ndarray,
    fp_val: np.ndarray,
    fp_sum: np.ndarray,
    doms: np.ndarray,
    max_partners_per_owner: int = 2,
    max_scan: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Within one `(formula, polarity)` group of `n` distinct-key owners, pick up to `max_partners_per_owner`
    hardest reciprocal partners per owner (prioritizing same-domain and high CountFP Tanimoto)."""
    n = len(fp_sum)
    out_a = np.empty(n * max_partners_per_owner, dtype=np.int32)
    out_b = np.empty(n * max_partners_per_owner, dtype=np.int32)
    out_t = np.empty(n * max_partners_per_owner, dtype=np.float32)
    out_sd = np.empty(n * max_partners_per_owner, dtype=np.uint8)
    cnt = 0
    stride = 1 if n <= max_scan else max(1, n // max_scan)

    for i in range(n):
        a0, a1, sa = int(fp_off[i]), int(fp_off[i + 1]), int(fp_sum[i])
        di = int(doms[i])
        best_sc = np.full(max_partners_per_owner, -1e9, dtype=np.float32)
        best_j = np.full(max_partners_per_owner, -1, dtype=np.int32)
        best_t = np.zeros(max_partners_per_owner, dtype=np.float32)
        best_sd = np.zeros(max_partners_per_owner, dtype=np.uint8)
        off = i % stride
        for j in range(n):
            if j == i:
                continue
            if stride > 1 and (j % stride != off):
                continue
            b0, b1, sb = int(fp_off[j]), int(fp_off[j + 1]), int(fp_sum[j])
            tan = _countfp_tan(fp_idx, fp_val, a0, a1, sa, fp_idx, fp_val, b0, b1, sb)
            if tan >= 0.999:
                continue
            sd = np.uint8(1 if int(doms[j]) == di else 0)
            sc = np.float32(tan + (0.18 if sd == 1 else 0.0))
            # Insert into small top-k buffer
            min_p = 0
            min_v = best_sc[0]
            for k in range(1, max_partners_per_owner):
                if best_sc[k] < min_v:
                    min_v = best_sc[k]
                    min_p = k
            if sc > min_v:
                best_sc[min_p] = sc
                best_j[min_p] = j
                best_t[min_p] = np.float32(tan)
                best_sd[min_p] = sd
        for k in range(max_partners_per_owner):
            if best_j[k] >= 0:
                out_a[cnt] = i
                out_b[cnt] = best_j[k]
                out_t[cnt] = best_t[k]
                out_sd[cnt] = best_sd[k]
                cnt += 1
    return out_a[:cnt], out_b[:cnt], out_t[:cnt], out_sd[:cnt]


def _select_diverse_scans_fast(
    sids: list[int],
    ce_arr: np.ndarray,
    adduct_arr: np.ndarray,
    npk_arr: np.ndarray,
    max_scans: int = 6,
) -> list[int]:
    if len(sids) <= max_scans:
        return sids
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for s in sids:
        aid = int(adduct_arr[s])
        ce_row = ce_arr[s]
        fin = ce_row[np.isfinite(ce_row) & (ce_row > 0.0)]
        ce_b = int(round(float(fin.mean()) / 15.0)) if len(fin) else -1
        buckets[(aid, ce_b)].append((int(npk_arr[s]), int(s)))
    ordered = []
    for k in sorted(buckets.keys()):
        items = sorted(buckets[k], reverse=True)
        ordered.append([x[1] for x in items])
    out: list[int] = []
    pos = [0] * len(ordered)
    while len(out) < max_scans:
        progressed = False
        for i, lst in enumerate(ordered):
            if pos[i] < len(lst):
                out.append(lst[pos[i]])
                pos[i] += 1
                progressed = True
                if len(out) >= max_scans:
                    break
        if not progressed:
            break
    return out


def _compute_mcs_wrong_bond_masks(
    smi_a: str,
    smi_b: str,
    bonds_a: np.ndarray,
    bonds_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute exact RDKit `rdFMCS` ground-truth wrong-bond masks aligned bit-for-bit to `PackedStore` bonds.

    `wrong_a[e] == True` iff bond `e` in `mol_a` is NOT matched by the MCS with `mol_b` (`mol_a \\ mol_b`).
    Returns `(wrong_a, wrong_b, mcs_bond_frac)` or None if alignment fails.
    """
    mol_a = Chem.MolFromSmiles(smi_a)
    mol_b = Chem.MolFromSmiles(smi_b)
    if mol_a is None or mol_b is None:
        return None
    nb_a = len(bonds_a)
    nb_b = len(bonds_b)
    if nb_a == 0 or nb_b == 0 or mol_a.GetNumBonds() != nb_a or mol_b.GetNumBonds() != nb_b:
        return None
    # Verify exact edge-set parity with PackedStore
    rd_ea = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol_a.GetBonds()}
    ps_ea = {(int(min(u, v)), int(max(u, v))) for u, v in bonds_a}
    rd_eb = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol_b.GetBonds()}
    ps_eb = {(int(min(u, v)), int(max(u, v))) for u, v in bonds_b}
    if rd_ea != ps_ea or rd_eb != ps_eb:
        return None

    res = rdFMCS.FindMCS(
        [mol_a, mol_b],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
        timeout=2,
    )
    if getattr(res, "canceled", False) or res.numBonds <= 0 or not res.smartsString:
        return None
    qmol = Chem.MolFromSmarts(res.smartsString)
    if qmol is None:
        return None
    matches_a = mol_a.GetSubstructMatches(qmol, uniquify=False, maxMatches=64)
    matches_b = mol_b.GetSubstructMatches(qmol, uniquify=False, maxMatches=64)
    if not matches_a or not matches_b:
        return None

    # Symmetry-orbit-aware conserved bond set: union over MCS embeddings + automorphism-equivalent bond orbits!
    ranks_a = list(Chem.CanonicalRankAtoms(mol_a, breakTies=False))
    ranks_b = list(Chem.CanonicalRankAtoms(mol_b, breakTies=False))

    def _orbit_conserved(mol_x, ranks_x, matches_x) -> set[tuple[int, int]]:
        orb_keys: set[tuple[int, int, int]] = set()
        direct: set[tuple[int, int]] = set()
        for m in matches_x:
            for qb in qmol.GetBonds():
                u, v = m[qb.GetBeginAtomIdx()], m[qb.GetEndAtomIdx()]
                edge = (min(u, v), max(u, v))
                direct.add(edge)
                rb = mol_x.GetBondBetweenAtoms(u, v)
                bt = int(rb.GetBondTypeAsDouble() * 10) if rb is not None else 0
                ru, rv = ranks_x[u], ranks_x[v]
                orb_keys.add((min(ru, rv), max(ru, rv), bt))
        conserved = set(direct)
        for b in mol_x.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bt = int(b.GetBondTypeAsDouble() * 10)
            ru, rv = ranks_x[u], ranks_x[v]
            if (min(ru, rv), max(ru, rv), bt) in orb_keys:
                conserved.add((min(u, v), max(u, v)))
        return conserved

    shared_a = _orbit_conserved(mol_a, ranks_a, matches_a)
    shared_b = _orbit_conserved(mol_b, ranks_b, matches_b)

    wrong_a = np.array([(int(min(u, v)), int(max(u, v))) not in shared_a for u, v in bonds_a], dtype=np.bool_)
    wrong_b = np.array([(int(min(u, v)), int(max(u, v))) not in shared_b for u, v in bonds_b], dtype=np.bool_)
    mcs_frac = float(min(len(shared_a), len(shared_b))) / float(max(nb_a, nb_b))
    return wrong_a, wrong_b, mcs_frac


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=_DATA_ROOT / "data/tmp/frag_attr_scorer_v1_20261205/prep",
    )
    ap.add_argument("--val-pairs", type=int, default=500)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _DATA_ROOT / "data"
    n_threads = args.threads if args.threads > 0 else grant()

    with usage.Scope():
        # 1. Strict V4 + blind-H2 zero-exposure filter
        print("[1/5] Loading strict V4 + blind-H2 embargo closure...", flush=True)
        h2_mask_path = data / "splits/h2_embargo_mask_library_open_v2.npy"
        h2_mask_sha = _sha256_file(h2_mask_path)
        if not h2_mask_sha.startswith(EXPECTED_H2_MASK_SHA_PREFIX):
            raise RuntimeError(f"Unexpected h2_embargo_mask SHA-256: {h2_mask_sha}")
        h2_mask = np.load(h2_mask_path)
        lib_st = pl.read_parquet(data / "library_open_v2/structures.parquet")
        if lib_st.height != len(h2_mask):
            raise RuntimeError(f"lib_open2 height {lib_st.height} != h2_mask len {len(h2_mask)}")
        h2_embargo_keys = set(lib_st.filter(pl.Series(h2_mask))["key"].to_list())

        v4_blocked_keys, v4_blocked_owners, _cs_mask, v4_blocked_copy_scans, _v4_rec = _build_strict_v4_blocked(
            _DATA_ROOT
        )
        if len(v4_blocked_keys) < 50_000 or len(v4_blocked_owners) < 10_000:
            raise RuntimeError(
                f"_build_strict_v4_blocked returned unexpectedly small closure: "
                f"keys={len(v4_blocked_keys)}, owners={len(v4_blocked_owners)}"
            )
        # Load all blocked-fit-bags.parquet files unconditionally!
        blocked_fit_bag_ids: set[int] = set()
        for bfb_p in (
            data / "tmp/iso_rag_20261124/fit-input/blocked-fit-bags.parquet",
            data / "tmp/iso_rag_20261125/v4-preflight/blocked-fit-bags.parquet",
            data / "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet",
        ):
            if bfb_p.is_file():
                bfb_df = pl.read_parquet(bfb_p)
                if "bag_id" in bfb_df.columns:
                    blocked_fit_bag_ids |= set(int(x) for x in bfb_df["bag_id"].drop_nulls().to_list())
        # Belt-and-suspenders: explicitly ensure H1, NP500, W1 truth keys are in v4_blocked_keys
        for bp in (
            data / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet",
            data / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet",
            data / "tmp/iso_unified_20261124/eval/w1/bags.parquet",
        ):
            if bp.exists():
                bdf = pl.read_parquet(bp, columns=["truth_key"])
                v4_blocked_keys |= set(bdf["truth_key"].drop_nulls().to_list())
        bk_pq = data / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
        if bk_pq.exists():
            bk_df = pl.read_parquet(bk_pq)
            col_k = "metric_key" if "metric_key" in bk_df.columns else ("key" if "key" in bk_df.columns else bk_df.columns[0])
            v4_blocked_keys |= set(bk_df[col_k].drop_nulls().to_list())
        forbidden_keys = v4_blocked_keys | h2_embargo_keys
        blocked_owners_set = set(int(x) for x in v4_blocked_owners)
        blocked_copy_set = set(int(x) for x in (v4_blocked_copy_scans.tolist() if v4_blocked_copy_scans is not None else ()))
        print(
            f"  forbidden_keys={len(forbidden_keys):,} "
            f"(v4={len(v4_blocked_keys):,}, h2_embargo={len(h2_embargo_keys):,}, "
            f"v4_owners={len(blocked_owners_set):,}, copy_scans={len(blocked_copy_set):,}, "
            f"blocked_fit_bags={len(blocked_fit_bag_ids):,})",
            flush=True,
        )

        # 2. Map V4+H2-clean library_open_v2 reciprocal-formula owners to ChainedMolStore
        print("[2/5] Mapping library_open_v2 clean reciprocal owners & packing missing from mol_cache()...", flush=True)
        epoch_dir = data / "cache/forward_v6_libopen2_epoch_v1"
        scan_meta = pl.read_parquet(epoch_dir / "scan_meta.parquet")
        ps_lib = PackedSpectra.load(epoch_dir / "packed_spectra")
        npk_lib = np.diff(ps_lib.off)

        clean_mids = scan_meta.select("mol_id").unique()
        clean_st = (
            lib_st.with_columns(pl.Series("h2_drop", h2_mask))
            .join(clean_mids, on="mol_id", how="inner")
            .filter(
                (~pl.col("h2_drop"))
                & (~pl.col("key").is_in(list(forbidden_keys)))
                & (~pl.col("mol_id").is_in(list(blocked_owners_set)))
            )
        )
        # Keep formulas with >= 2 distinct metric keys (measured reciprocal isomer groups!)
        fg = (
            clean_st.group_by("formula")
            .agg(pl.col("key").n_unique().alias("nk"))
            .filter(pl.col("nk") >= 2)
        )
        recip_owners = clean_st.join(fg.select("formula"), on="formula", how="inner").unique("key", keep="first")
        print(
            f"  clean_st={clean_st.height:,}, recip_formulas={fg.height:,}, recip_owners={recip_owners.height:,}",
            flush=True,
        )

        km_packed_dir = data / "e2s/kmine2/packed"
        km_store = PackedStore(km_packed_dir)
        n_base = len(km_store)
        km_members = pl.read_parquet(data / "e2s/kmine2/members.parquet", columns=["mol_id", "row"]).unique(
            "mol_id", keep="first"
        )
        recip_owners = recip_owners.join(km_members, on="mol_id", how="left")
        # Also match by key in kmine2/universe.parquet for any extra hits
        km_univ = pl.read_parquet(data / "e2s/kmine2/universe.parquet", columns=["key", "row"]).unique(
            "key", keep="first"
        ).rename({"row": "u_row"})
        recip_owners = (
            recip_owners.join(km_univ, on="key", how="left")
            .with_columns(pl.coalesce("row", "u_row").cast(pl.Int64).alias("base_row"))
            .drop("row", "u_row")
        )
        need_extra = recip_owners.filter(pl.col("base_row").is_null())
        print(
            f"  in kmine2/packed: {recip_owners.height - need_extra.height:,}, "
            f"need extra_packed from mol_cache(): {need_extra.height:,}",
            flush=True,
        )

        extra_packed_dir = out_dir / "libopen2_extra_packed"
        mc = mol_cache()
        ms = MolStore(mc)
        mc_found_df = mc.found(need_extra["smiles"]).unique("smiles", keep="first")
        need_extra_j = need_extra.join(mc_found_df.rename({"row": "mc_row"}), on="smiles", how="left")
        mc_arr = need_extra_j["mc_row"].fill_null(-1).to_numpy().astype(np.int64)
        valid_mr = (mc_arr >= 0) & (mc_arr < len(ms.status))
        safe_mr = np.where(valid_mr, mc_arr, 0)
        ok_extra = (
            valid_mr
            & (ms.status[safe_mr] != 2)
            & ((ms.atom_off[safe_mr + 1] - ms.atom_off[safe_mr]) > 0)
            & ((ms.atom_off[safe_mr + 1] - ms.atom_off[safe_mr]) <= 128)
            & ((ms.frag_off[safe_mr + 1] - ms.frag_off[safe_mr]) > 0)
            & ((ms.formula_off[safe_mr + 1] - ms.formula_off[safe_mr]) > 0)
        )
        refs = []
        extra_keys = []
        for ok_f, k, mr in zip(ok_extra.tolist(), need_extra["key"].to_list(), mc_arr.tolist(), strict=True):
            if ok_f:
                refs.append((ms, int(mr)))
                extra_keys.append(str(k))
        if (extra_packed_dir / "packed.json").exists():
            ep_meta = json.loads((extra_packed_dir / "packed.json").read_text())
            if int(ep_meta.get("molecules", -1)) == len(refs):
                print(f"  reusing existing extra_packed ({len(refs):,} mols)", flush=True)
            else:
                pack_store(refs, extra_packed_dir, threads=n_threads, sort_formulas=True)
        else:
            t_pk = time.monotonic()
            pack_store(refs, extra_packed_dir, threads=n_threads, sort_formulas=True)
            print(f"  packed {len(refs):,} extra mols in {time.monotonic() - t_pk:.1f}s", flush=True)

        extra_map = pl.DataFrame(
            {"key": extra_keys, "extra_row": [n_base + i for i in range(len(extra_keys))]}
        )
        recip_owners = (
            recip_owners.join(extra_map, on="key", how="left")
            .with_columns(pl.coalesce("base_row", "extra_row").cast(pl.Int64).alias("chained_row"))
            .filter(pl.col("chained_row").is_not_null())
            .drop("base_row", "extra_row")
        )
        extra_store = PackedStore(extra_packed_dir)

        # 3. Group scans per (mol_id, polarity) and mine reciprocal isomer pairs
        print("[3/5] Mining measured reciprocal isomer pairs + CountFP Tanimoto + hard rivals...", flush=True)
        # Join scan_meta to recip_owners mol_id
        own_mids = set(recip_owners["mol_id"].to_list())
        sm_sub = scan_meta.filter(pl.col("mol_id").is_in(list(own_mids)))
        sids_all = sm_sub["scan_id"].to_numpy().astype(np.int64)
        mids_all = sm_sub["mol_id"].to_numpy().astype(np.int64)
        chg_all = ps_lib.charge[sids_all]
        dom_all = ps_lib.domain_id[sids_all]
        kept_all = ps_lib.kept[sids_all]

        scans_by_mp: dict[tuple[int, int], list[int]] = defaultdict(list)
        dom_counts_mp: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for sid, mid, chg, dom, kp in zip(
            sids_all.tolist(), mids_all.tolist(), chg_all.tolist(), dom_all.tolist(), kept_all.tolist(), strict=True
        ):
            if not kp or chg == 0:
                continue
            pol = 1 if chg > 0 else -1
            scans_by_mp[(mid, pol)].append(sid)
            dom_counts_mp[(mid, pol)][dom] += 1

        # Load CountFP for recip_owners in sequential disk order (zero RDKit, sequential mmap!)
        fc = fp_cache()
        fp_found_df = fc.found(recip_owners["smiles"]).unique("smiles", keep="first")
        fp_rows_all = (
            recip_owners.select("smiles")
            .join(fp_found_df.rename({"row": "fp_row"}), on="smiles", how="left")["fp_row"]
            .fill_null(-1)
            .to_numpy()
            .astype(np.int64)
        )
        fp_idx_src, fp_val_src, fp_off_src = fc.arrays()
        n_ro = len(fp_rows_all)
        fp_ord = np.argsort(fp_rows_all, kind="mergesort")
        valid_ord = fp_ord[fp_rows_all[fp_ord] >= 0]
        # Copy compactly into contiguous RAM (~150 MB for ~280k molecules)
        r_lens = np.zeros(n_ro, dtype=np.int64)
        if len(valid_ord):
            vr = fp_rows_all[valid_ord]
            r_lens[valid_ord] = fp_off_src[vr + 1] - fp_off_src[vr]
        loc_fp_off = np.zeros(n_ro + 1, dtype=np.int64)
        np.cumsum(r_lens, out=loc_fp_off[1:])
        tot_nnz = int(loc_fp_off[-1])
        loc_fp_idx = np.empty(tot_nnz, dtype=np.uint16)
        loc_fp_val = np.empty(tot_nnz, dtype=np.uint8)
        loc_fp_sum = np.zeros(n_ro, dtype=np.int32)
        for oi in valid_ord.tolist():
            fr = int(fp_rows_all[oi])
            s0, s1 = int(fp_off_src[fr]), int(fp_off_src[fr + 1])
            d0, d1 = int(loc_fp_off[oi]), int(loc_fp_off[oi + 1])
            loc_fp_idx[d0:d1] = fp_idx_src[s0:s1]
            v_slice = fp_val_src[s0:s1]
            loc_fp_val[d0:d1] = v_slice
            loc_fp_sum[oi] = int(v_slice.sum())
        del fp_idx_src, fp_val_src, fp_off_src

        # Load precomputed kmine2 Top-24 same-formula Tanimoto rivals (filtered strictly against forbidden_keys!)
        tan_dir = data / "cache/specuni_tanimoto_hard_v4_k24"
        tan_own_mids = np.load(tan_dir / "owner_mol_id.npy")
        tan_hard_rows = np.load(tan_dir / "hard_rows.npy")
        # Build clean lookup row -> key on kmine2 universe/members to filter out any H2-embargoed rivals
        km_row_to_key = {}
        km_pool_df = pl.read_parquet(data / "e2s/kmine2/pool.parquet", columns=["row", "key"])
        for r_i, k_s in zip(km_pool_df["row"].to_list(), km_pool_df["key"].to_list(), strict=True):
            if k_s is not None:
                km_row_to_key[int(r_i)] = str(k_s)
        for r_i, k_s in zip(km_univ["u_row"].to_list(), km_univ["key"].to_list(), strict=True):
            if k_s is not None:
                km_row_to_key.setdefault(int(r_i), str(k_s))
        tan_by_mid: dict[int, np.ndarray] = {int(m): tan_hard_rows[i] for i, m in enumerate(tan_own_mids.tolist())}

        # Build per-(formula, pol) groups
        own_mids_list = recip_owners["mol_id"].to_list()
        own_keys_list = recip_owners["key"].to_list()
        own_smis_list = recip_owners["smiles"].to_list()
        own_forms_list = recip_owners["formula"].to_list()
        own_crows_list = recip_owners["chained_row"].to_list()

        fp_groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        for idx_o, (mid, form) in enumerate(zip(own_mids_list, own_forms_list, strict=True)):
            for pol in (1, -1):
                if (mid, pol) in scans_by_mp:
                    fp_groups[(form, pol)].append(idx_o)

        train_rows = []
        val_candidates = []
        seen_unordered: set[tuple[str, str, int]] = set()
        rng = np.random.default_rng(20261205)

        for (form, pol), idxs in fp_groups.items():
            if len(idxs) < 2:
                continue
            is_val = _is_val_formula(form)
            n_g = len(idxs)
            # Gather compact CountFP CSR for this group
            g_off = np.zeros(n_g + 1, dtype=np.int64)
            g_sum = np.zeros(n_g, dtype=np.int32)
            g_dom = np.zeros(n_g, dtype=np.int32)
            chunks_idx = []
            chunks_val = []
            pos = 0
            for gi, oi in enumerate(idxs):
                mid = own_mids_list[oi]
                dc = dom_counts_mp[(mid, pol)]
                g_dom[gi] = max(dc.items(), key=lambda x: x[1])[0]
                s0, s1 = int(loc_fp_off[oi]), int(loc_fp_off[oi + 1])
                if s1 > s0:
                    chunks_idx.append(loc_fp_idx[s0:s1])
                    chunks_val.append(loc_fp_val[s0:s1])
                    pos += s1 - s0
                    g_sum[gi] = int(loc_fp_sum[oi])
                g_off[gi + 1] = pos
            g_idx = np.concatenate(chunks_idx) if chunks_idx else np.empty(0, dtype=np.uint16)
            g_val = np.concatenate(chunks_val) if chunks_val else np.empty(0, dtype=np.uint8)

            pa, pb, pt, psd = _pair_formula_group(g_off, g_idx, g_val, g_sum, g_dom, max_partners_per_owner=2)
            group_crows = [own_crows_list[oi] for oi in idxs]
            group_keys = [own_keys_list[oi] for oi in idxs]

            for a_loc, b_loc, tan_v, sd_v in zip(pa.tolist(), pb.tolist(), pt.tolist(), psd.tolist(), strict=True):
                oa, ob = idxs[a_loc], idxs[b_loc]
                ka, kb = own_keys_list[oa], own_keys_list[ob]
                if ka == kb:
                    continue
                pair_k = (ka, kb, pol) if ka < kb else (kb, ka, pol)
                if pair_k in seen_unordered:
                    continue
                seen_unordered.add(pair_k)

                mid_a, mid_b = own_mids_list[oa], own_mids_list[ob]
                sc_a = _select_diverse_scans_fast(
                    scans_by_mp[(mid_a, pol)], ps_lib.ce, ps_lib.adduct_id, npk_lib, max_scans=6
                )
                sc_b = _select_diverse_scans_fast(
                    scans_by_mp[(mid_b, pol)], ps_lib.ce, ps_lib.adduct_id, npk_lib, max_scans=6
                )
                # Gather up to 6 additional same-formula hard rivals (from Tanimoto-k24 + same formula group)
                rivals: list[int] = []
                rkeys: set[str] = {ka, kb}
                for m_src in (mid_a, mid_b):
                    th = tan_by_mid.get(m_src)
                    if th is not None:
                        for rr in th.tolist():
                            if rr < 0 or len(rivals) >= 6:
                                break
                            rk = km_row_to_key.get(rr)
                            if rk is None or rk in rkeys or rk in forbidden_keys:
                                continue
                            rkeys.add(rk)
                            rivals.append(int(rr))
                if len(rivals) < 6 and n_g > 2:
                    order_g = rng.permutation(n_g) if n_g > 8 else np.arange(n_g)
                    for gl in order_g.tolist():
                        if len(rivals) >= 6:
                            break
                        gk = group_keys[gl]
                        if gk in rkeys or gk in forbidden_keys:
                            continue
                        rkeys.add(gk)
                        rivals.append(int(group_crows[gl]))

                rec = {
                    "formula": form,
                    "pol": int(pol),
                    "key_a": ka,
                    "key_b": kb,
                    "row_a": int(own_crows_list[oa]),
                    "row_b": int(own_crows_list[ob]),
                    "smi_a": own_smis_list[oa],
                    "smi_b": own_smis_list[ob],
                    "scans_a": sc_a,
                    "scans_b": sc_b,
                    "rivals": rivals,
                    "tanimoto": float(tan_v),
                    "same_domain": bool(sd_v == 1),
                    "dom_a": int(g_dom[a_loc]),
                    "dom_b": int(g_dom[b_loc]),
                }
                if is_val:
                    val_candidates.append(rec)
                else:
                    train_rows.append(rec)

        print(
            f"  Mined reciprocal pairs: train={len(train_rows):,}, val_pool={len(val_candidates):,}",
            flush=True,
        )

        # Select 500 stratified held-out reciprocal pairs & compute EXACT RDKit rdFMCS wrong-bond masks!
        # Prioritize same-domain + high-Tanimoto regioisomers with >= 1 shared and >= 1 wrong bond
        val_candidates.sort(key=lambda r: (int(r["same_domain"]), r["tanimoto"]), reverse=True)
        # Stratify across domains (0=timstof, 1=orbitrap, 2=qtof, 3=itft, etc.)
        by_dom_val: dict[int, list[dict]] = defaultdict(list)
        for r in val_candidates:
            by_dom_val[r["dom_a"]].append(r)

        def _get_bonds(crow: int) -> np.ndarray:
            if crow < n_base:
                b, _ = km_store.bond_arrays(crow)
            else:
                b, _ = extra_store.bond_arrays(crow - n_base)
            return b

        val_selected: list[dict] = []
        mcs_wrong_a: list[np.ndarray] = []
        mcs_wrong_b: list[np.ndarray] = []
        mcs_fracs: list[float] = []
        dom_keys = sorted(by_dom_val.keys(), key=lambda d: len(by_dom_val[d]), reverse=True)
        dom_pos = {d: 0 for d in dom_keys}
        while len(val_selected) < args.val_pairs:
            progressed = False
            for d in dom_keys:
                lst = by_dom_val[d]
                while dom_pos[d] < len(lst):
                    cand = lst[dom_pos[d]]
                    dom_pos[d] += 1
                    ba = _get_bonds(cand["row_a"])
                    bb = _get_bonds(cand["row_b"])
                    mcs = _compute_mcs_wrong_bond_masks(cand["smi_a"], cand["smi_b"], ba, bb)
                    if mcs is None:
                        continue
                    wa, wb, mfrac = mcs
                    # Require both shared AND wrong bonds on both sides so bond AUC is well-defined!
                    if (not wa.any()) or wa.all() or (not wb.any()) or wb.all():
                        continue
                    cand["mcs_bond_frac"] = float(mfrac)
                    cand["n_bonds_a"] = int(len(wa))
                    cand["n_wrong_a"] = int(wa.sum())
                    cand["n_bonds_b"] = int(len(wb))
                    cand["n_wrong_b"] = int(wb.sum())
                    val_selected.append(cand)
                    mcs_wrong_a.append(wa)
                    mcs_wrong_b.append(wb)
                    mcs_fracs.append(mfrac)
                    progressed = True
                    break
                if len(val_selected) >= args.val_pairs:
                    break
            if not progressed:
                break

        # Pack variable-length exact MCS wrong-bond masks into CSR .npz
        off_a = np.zeros(len(mcs_wrong_a) + 1, dtype=np.int64)
        off_b = np.zeros(len(mcs_wrong_b) + 1, dtype=np.int64)
        for i, (wa, wb) in enumerate(zip(mcs_wrong_a, mcs_wrong_b, strict=True)):
            off_a[i + 1] = off_a[i] + len(wa)
            off_b[i + 1] = off_b[i] + len(wb)
        flat_a = np.concatenate(mcs_wrong_a) if mcs_wrong_a else np.empty(0, dtype=np.bool_)
        flat_b = np.concatenate(mcs_wrong_b) if mcs_wrong_b else np.empty(0, dtype=np.bool_)
        np.savez_compressed(
            out_dir / "recip_val_mcs.npz",
            off_a=off_a,
            wrong_a=flat_a,
            off_b=off_b,
            wrong_b=flat_b,
            mcs_frac=np.asarray(mcs_fracs, dtype=np.float32),
        )

        # Save train & val reciprocal tables (dropping smi strings from train to keep compact)
        recip_train_df = pl.DataFrame(
            [
                {k: v for k, v in r.items() if k not in ("smi_a", "smi_b")}
                for r in train_rows
            ]
        )
        recip_val_df = pl.DataFrame(val_selected)
        recip_train_df.write_parquet(out_dir / "recip_train.parquet")
        recip_val_df.write_parquet(out_dir / "recip_val.parquet")
        print(
            f"  Saved recip_train ({recip_train_df.height:,}) & recip_val ({recip_val_df.height:,}, "
            f"mean MCS bond frac={float(np.mean(mcs_fracs)):.3f})",
            flush=True,
        )

        # 4. Source B: Strictly V4+H2-clean S3 incumbent wrong-winner + structural-edit bags
        print("[4/5] Filtering S3 lists-s3-strict against V4 + H2 + val_formulas...", flush=True)
        s3_dir = data / "tmp/iso_unified_20261124/lists-s3-strict"
        s3_bags = pl.read_parquet(s3_dir / "bags.parquet")
        s3_cands = pl.read_parquet(s3_dir / "lists_s3.parquet")
        # Identify bags with ANY forbidden candidate key
        bad_bag_ids = set(
            s3_cands.filter(pl.col("key").is_in(list(forbidden_keys)))["bag_id"].unique().to_list()
        ) | blocked_fit_bag_ids
        s3_bags_clean = s3_bags.filter(
            pl.col("bag_has_truth")
            & (~pl.col("truth_key").is_in(list(forbidden_keys)))
            & (~pl.col("bag_id").is_in(list(bad_bag_ids)))
            & (~pl.col("mol_id").is_in(list(blocked_owners_set)))
        )
        # Drop val_formulas so zero formula overlap with held-out val
        val_forms_set = set(recip_val_df["formula"].unique().to_list())
        s3_bags_clean = s3_bags_clean.filter(~pl.col("truth_formula").is_in(list(val_forms_set)))
        clean_bid_set = set(s3_bags_clean["bag_id"].to_list())

        s3_c_clean = (
            s3_cands.filter(pl.col("bag_id").is_in(list(clean_bid_set)))
            .with_columns((~pl.col("is_wrong_formula")).alias("same_formula"))
            .sort(["bag_id", "is_true", "same_formula", "is_generated", "rank"], descending=[False, True, True, True, False])
        )
        # Group into compact rows (truth at slot 0 + up to 11 hardest rivals!)
        ps_km = PackedSpectra.load(data / "e2s/kmine2/spectra")
        npk_km = np.diff(ps_km.off)
        bag_spec_map = {
            int(r["bag_id"]): (
                [int(s) for s in r["spectra"] if int(s) not in blocked_copy_set and ps_km.kept[int(s)]],
                str(r["truth_formula"]),
                str(r["truth_key"]),
            )
            for r in s3_bags_clean.select("bag_id", "spectra", "truth_formula", "truth_key").iter_rows(named=True)
        }
        s3_out_rows = []
        for (bid,), g in s3_c_clean.group_by("bag_id", maintain_order=True):
            info = bag_spec_map.get(int(bid))
            if info is None or not info[0]:
                continue
            sids_ok = _select_diverse_scans_fast(info[0], ps_km.ce, ps_km.adduct_id, npk_km, max_scans=6)
            rows_l = g["row"].to_list()
            is_t_l = g["is_true"].to_list()
            keys_l = g["key"].to_list()
            is_g_l = g["is_generated"].to_list()
            if not is_t_l or not is_t_l[0]:
                continue
            cand_rows = [int(rows_l[0])]
            cand_is_gen = [False]
            seen_k = {str(keys_l[0])}
            for rr, kk, ig in zip(rows_l[1:], keys_l[1:], is_g_l[1:], strict=True):
                ks = str(kk)
                if ks in seen_k or ks in forbidden_keys or int(rr) < 0 or int(rr) >= n_base:
                    continue
                seen_k.add(ks)
                cand_rows.append(int(rr))
                cand_is_gen.append(bool(ig))
                if len(cand_rows) >= 12:
                    break
            if len(cand_rows) < 2:
                continue
            s3_out_rows.append(
                {
                    "bag_id": int(bid),
                    "formula": info[1],
                    "truth_key": info[2],
                    "rows": cand_rows,
                    "is_gen": cand_is_gen,
                    "scans": sids_ok,
                }
            )
        s3_train_df = pl.DataFrame(s3_out_rows)
        s3_train_df.write_parquet(out_dir / "s3_train.parquet")
        print(f"  Saved s3_train ({s3_train_df.height:,} clean S3 hard-blocker/edit bags)", flush=True)

        # 5. Source C: Strictly V4+H2-clean Writer / GC sibling hard-negative bags
        print("[5/5] Filtering writer_hn_pack against V4 + H2 + val_formulas...", flush=True)
        whn_dir = data / "tmp/specuni_v5_20261130/writer_hn_pack"
        whn_bags = pl.read_parquet(whn_dir / "bags.parquet")
        lib_mid_info = lib_st.with_columns(pl.Series("h2_drop", h2_mask)).select(
            "mol_id", "key", "formula", "h2_drop"
        )
        whn_clean = (
            whn_bags.join(lib_mid_info, left_on="qid", right_on="mol_id", how="inner")
            .filter(
                pl.col("bag_has_truth")
                & (~pl.col("h2_drop"))
                & (~pl.col("key").is_in(list(forbidden_keys)))
                & (~pl.col("qid").is_in(list(blocked_owners_set)))
                & (~pl.col("bag_id").is_in(list(blocked_fit_bag_ids)))
                & (~pl.col("formula").is_in(list(val_forms_set)))
                & (pl.col("truth_idx") >= 0)
            )
        )
        # Filter blocked copy scans inside writer_hn_train spectra lists too!
        whn_rows_ok = []
        for r in whn_clean.select("bag_id", "qid", "key", "formula", "rows", "spectra", "truth_idx").iter_rows(named=True):
            sp_ok = [int(s) for s in r["spectra"] if int(s) not in blocked_copy_set]
            if sp_ok:
                r["spectra"] = sp_ok
                whn_rows_ok.append(r)
        whn_clean = pl.DataFrame(whn_rows_ok)
        whn_clean.write_parquet(out_dir / "writer_hn_train.parquet")
        print(f"  Saved writer_hn_train ({whn_clean.height:,} clean writer/GC sibling bags)", flush=True)

        # Final zero-exposure audit assertions
        all_train_keys = (
            set(recip_train_df["key_a"].to_list())
            | set(recip_train_df["key_b"].to_list())
            | set(s3_train_df["truth_key"].to_list())
            | set(whn_clean["key"].to_list())
        )
        all_val_keys = set(recip_val_df["key_a"].to_list()) | set(recip_val_df["key_b"].to_list())
        v4_leak = len((all_train_keys | all_val_keys) & v4_blocked_keys)
        h2_leak = len((all_train_keys | all_val_keys) & h2_embargo_keys)
        tv_form_overlap = len(
            (set(recip_train_df["formula"].to_list()) | set(s3_train_df["formula"].to_list()) | set(whn_clean["formula"].to_list()))
            & val_forms_set
        )
        assert v4_leak == 0, f"V4 leak detected: {v4_leak}"
        assert h2_leak == 0, f"H2 embargo leak detected: {h2_leak}"
        assert tv_form_overlap == 0, f"Train/Val formula overlap: {tv_form_overlap}"

        audit = {
            "h2_mask_sha256": h2_mask_sha,
            "v4_leak_check": v4_leak,
            "h2_mask_leak_check": h2_leak,
            "train_val_formula_overlap": tv_form_overlap,
            "n_base_kmine2": n_base,
            "n_extra_libopen2": len(extra_keys),
            "recip_train_pairs": recip_train_df.height,
            "recip_train_same_domain": int(recip_train_df["same_domain"].sum()),
            "recip_val_pairs": recip_val_df.height,
            "recip_val_mean_mcs_frac": round(float(np.mean(mcs_fracs)), 4) if mcs_fracs else 0.0,
            "s3_train_bags": s3_train_df.height,
            "writer_hn_train_bags": whn_clean.height,
            "wall_s": round(time.monotonic() - t0, 2),
        }
        (out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(f"DONE: {json.dumps(audit, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
