"""Build V4+H2-clean `s3_fit` sidecar (P1-1), audit old sidecar H2 donor overlap, and build authentic `np500_perm` sidecar (P1-6).

100% CPU (`scripts/host/cpujob --mem 14G --threads 4`). Reads `ann_dir/{s3_fit,np500}.npz` from `build_sev2_union_sidecars.py ann`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.chem import morgan_cache  # noqa: E402
from casmi.isoformer.library_copy import quarantine_donors  # noqa: E402
from casmi.isoformer.library_live import _same_ion  # noqa: E402
from casmi.spectra import LIB_ALIASES, SpectrumStore  # noqa: E402
from casmi.specuni.expanded_data import load_h2_embargo_keys  # noqa: E402
from casmi.specuni.train import verify_sidecar_embargo_manifest  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.rag import LibrarySidecar  # noqa: E402
from scripts.specuni.build_sev2_union_sidecars import (  # noqa: E402
    DONOR_WIDTH,
    PEAK_WIDTH,
    build_lib_key_row_index,
    build_sidecar_v3_parallel,
    build_valid_adduct_mask,
    cmd_pack,
    copy_component_maps,
    merge_bag_union_donors,
    panel_specs,
    write_sidecar_v3,
)


def audit_s3fit_old_sidecar_h2_overlap(
    data_root: Path,
    lib_dir: Path,
    se_idx_dir: Path,
    ann_dir: Path,
    workers: int,
) -> dict:
    """Measure exact H2 donor-slot & donor-owner overlap of the old V4-only (pre-H2-embargo) s3_fit sidecar."""
    t0 = time.monotonic()
    h2_fs, h2_rec = load_h2_embargo_keys(data_root.parent)
    h2_drop = set(h2_fs)
    v4_blocked = set(
        pl.read_parquet(
            check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"),
            columns=["metric_key"],
        )["metric_key"].to_list()
    )
    sp = panel_specs(data_root)["s3_fit"]
    ref_store = SpectrumStore(lib_dir / "spectra_store")
    ref_struct = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
    keys_df = pl.read_parquet(se_idx_dir / "keys.parquet")

    all_lib_smis_s = ref_struct.join(keys_df.select("mol_id"), on="mol_id", how="semi")["smiles"].unique()
    mc = morgan_cache()
    m_rows = mc.rows(all_lib_smis_s, workers=workers)
    valid_smiles = {s for s, r in zip(all_lib_smis_s.to_list(), m_rows, strict=True) if r >= 0}

    adduct_ok = build_valid_adduct_mask(ref_store)
    aids = ref_store.adduct_id
    pmz = ref_store.precursor_mz
    valid_row_mask = (
        ref_store.high_res
        & (aids >= 0)
        & np.where(aids >= 0, adduct_ok[np.clip(aids, 0, len(adduct_ok) - 1)], False)
        & np.isfinite(pmz)
        & (pmz > 0.0)
    )
    key_meta, key_lib_rows, row_canon_lib = build_lib_key_row_index(ref_store, ref_struct, keys_df, valid_smiles)
    lib_keys = keys_df["key"].to_list()
    lib_pos_rows = keys_df["pos_lib_row"].to_numpy().astype(np.int64)
    lib_neg_rows = keys_df["neg_lib_row"].to_numpy().astype(np.int64)
    lib_rep_rows = keys_df["rep_lib_row"].to_numpy().astype(np.int64)
    key_to_idx = {k: i for i, k in enumerate(lib_keys) if k in key_meta}

    q_store = SpectrumStore(check_unsealed(sp.query_store_dir))
    q_canon_lib = q_store.meta["lib"].replace(LIB_ALIASES).fill_null("").to_numpy()
    bags_df = pl.read_parquet(check_unsealed(sp.bags_dir / "bags.parquet"), columns=["bag_id", "spectra"]).sort("bag_id")
    truth_df = pl.read_parquet(check_unsealed(sp.truth_bags_path)).filter(pl.col("split") == "fit")
    blk_p = data_root / "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet"
    blk_ids = set(pl.read_parquet(blk_p)["bag_id"].to_list())
    clean_fit_bids = {
        int(b)
        for b, tk in truth_df.select("bag_id", "truth_key").iter_rows()
        if int(b) not in blk_ids and str(tk) not in h2_drop
    }
    bag_truth_map = {
        int(b): str(tk)
        for b, tk in truth_df.select(pl.col("bag_id").cast(pl.Int64), pl.col("truth_key").cast(pl.String)).iter_rows()
        if tk is not None and len(str(tk)) == 14
    }

    old_flash = pl.read_parquet(check_unsealed(sp.flash_donors_path), columns=["bag_id", "key", "sim"]).with_columns(
        pl.col("bag_id").cast(pl.Int64), pl.col("key").cast(pl.String), pl.col("sim").cast(pl.Float64)
    )
    fl_by_bag: dict[int, tuple[list[str], list[float]]] = {}
    for bt, grp in old_flash.sort(["bag_id", "sim"], descending=[False, True]).group_by("bag_id", maintain_order=True):
        fl_by_bag[int(bt[0])] = (grp["key"].to_list(), [float(x) for x in grp["sim"].to_list()])

    ann_npz = np.load(ann_dir / "s3_fit.npz")
    ann_bids = ann_npz["bag_ids"].astype(np.int64)
    bag_to_uniq = ann_npz["bag_to_uniq"].astype(np.int32)
    q_is_neg_only = ann_npz["q_is_neg_only"].astype(bool)
    se_idx_all = ann_npz["se_idx"]
    se_sims_all = ann_npz["se_sims"].astype(np.float32)
    spectra_lists = bags_df["spectra"].to_list()

    uniq_donors: dict[int, list[tuple[str, int, float, str]]] = {}
    for i, bid in enumerate(ann_bids.tolist()):
        uid = int(bag_to_uniq[i])
        if uid in uniq_donors:
            continue
        sl = [int(x) for x in spectra_lists[i] if x is not None]
        flibs = {str(q_canon_lib[r]) for r in sl if 0 <= r < len(q_canon_lib) and str(q_canon_lib[r])}
        fk, fs = fl_by_bag.get(bid, ([], []))
        merged, _ = merge_bag_union_donors(
            se_idx_all[uid],
            se_sims_all[uid],
            lib_keys,
            fk,
            fs,
            global_excl=v4_blocked,  # exact pre-embargo V4-only exclusion!
            se_bag_excl_key=bag_truth_map.get(bid),
            neg_only=bool(q_is_neg_only[uid]),
            forbidden_libs=flibs,
            key_to_idx=key_to_idx,
            lib_pos_rows=lib_pos_rows,
            lib_neg_rows=lib_neg_rows,
            lib_rep_rows=lib_rep_rows,
            row_canon_lib=row_canon_lib,
            valid_row_mask=valid_row_mask,
            key_lib_rows=key_lib_rows,
        )
        uniq_donors[uid] = merged

    all_q_scans = bags_df["spectra"].explode(empty_as_null=False).drop_nulls().unique().to_numpy().astype(np.int64)
    all_prop_rows = sorted({lrow for lst in uniq_donors.values() for _, lrow, _, _ in lst})
    q_comp_map, r_comp_map = copy_component_maps(
        q_store, ref_store, all_q_scans, np.asarray(all_prop_rows, dtype=np.int64)
    )

    total_slots = 0
    h2_slots = 0
    h2_bags = 0
    h2_keys_hit: set[str] = set()
    h2_scans_hit: set[int] = set()
    for i, bid in enumerate(ann_bids.tolist()):
        if bid not in clean_fit_bids:
            continue
        uid = int(bag_to_uniq[i])
        sl = [int(x) for x in spectra_lists[i] if x is not None]
        b_comps = {q_comp_map[s] for s in sl if s in q_comp_map}
        kept = []
        for item in uniq_donors[uid]:
            if r_comp_map.get(item[1], -1) in b_comps:
                continue
            kept.append(item)
            if len(kept) >= DONOR_WIDTH:
                break
        bag_hit = False
        for k, lrow, _sim, _src in kept:
            total_slots += 1
            if k in h2_drop:
                h2_slots += 1
                h2_keys_hit.add(k)
                h2_scans_hit.add(int(lrow))
                bag_hit = True
        if bag_hit:
            h2_bags += 1

    return {
        "n_clean_fit_bags_audited": len(clean_fit_bids),
        "old_sidecar_total_donor_slots": total_slots,
        "old_sidecar_h2_donor_slots": h2_slots,
        "old_sidecar_h2_donor_slot_pct": round(100.0 * h2_slots / max(1, total_slots), 3),
        "old_sidecar_bags_with_ge1_h2_donor": h2_bags,
        "old_sidecar_distinct_h2_donor_keys": len(h2_keys_hit),
        "old_sidecar_distinct_h2_donor_scans": len(h2_scans_hit),
        "h2_embargo_mask_sha256": h2_rec["h2_embargo_mask_sha256"],
        "audit_wall_s": round(time.monotonic() - t0, 2),
    }


def build_np500_perm_sidecar(
    data_root: Path,
    lib_dir: Path,
    se_idx_dir: Path,
    ann_dir: Path,
    out_parent: Path,
    workers: int,
) -> dict:
    """Build authentic shifted-spectrum `np500_perm` sidecar with REAL candidate-by-shifted-donor pair features."""
    t0 = time.monotonic()
    out_parent.mkdir(parents=True, exist_ok=True)
    perm_bags_dir = out_parent / "np500_perm_bags"
    perm_bags_dir.mkdir(parents=True, exist_ok=True)
    out_sc_dir = out_parent / "np500_perm"

    sp = panel_specs(data_root)["np500"]
    np_ev = check_unsealed(data_root / "tmp/iso_unified_20261124/eval/np500-k128")
    p_ids_df = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary").select("bag_id")
    p_ids = p_ids_df["bag_id"].implode()

    orig_bags = (
        pl.read_parquet(check_unsealed(sp.bags_dir / "bags.parquet"))
        .filter(pl.col("bag_id").is_in(p_ids))
        .sort("bag_id")
    )
    orig_cands = pl.read_parquet(check_unsealed(sp.bags_dir / "lists_s3.parquet")).filter(pl.col("bag_id").is_in(p_ids))
    # Exact circular shift matching `_eval_rag_swapguard`: bag[i] receives bag[(i+1)%N]'s spectra & donors!
    sp_col = orig_bags["spectra"].to_list()
    perm_bags = orig_bags.with_columns(pl.Series("spectra", sp_col[1:] + sp_col[:1]))
    perm_bags.write_parquet(perm_bags_dir / "bags.parquet")
    orig_cands.write_parquet(perm_bags_dir / "lists_s3.parquet")

    v4_blocked = set(
        pl.read_parquet(
            check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"),
            columns=["metric_key"],
        )["metric_key"].to_list()
    )
    truth_df = pl.read_parquet(check_unsealed(sp.truth_bags_path)).filter(pl.col("variant") == "primary")
    panel_truth_keys = set(truth_df["truth_key"].drop_nulls().to_list())
    global_excl = v4_blocked | panel_truth_keys

    ref_store = SpectrumStore(lib_dir / "spectra_store")
    ref_struct = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
    keys_df = pl.read_parquet(se_idx_dir / "keys.parquet")
    all_lib_smis_s = ref_struct.join(keys_df.select("mol_id"), on="mol_id", how="semi")["smiles"].unique()
    mc = morgan_cache()
    m_rows = mc.rows(all_lib_smis_s, workers=workers)
    valid_smiles = {s for s, r in zip(all_lib_smis_s.to_list(), m_rows, strict=True) if r >= 0}
    adduct_ok = build_valid_adduct_mask(ref_store)
    aids = ref_store.adduct_id
    pmz = ref_store.precursor_mz
    valid_row_mask = (
        ref_store.high_res
        & (aids >= 0)
        & np.where(aids >= 0, adduct_ok[np.clip(aids, 0, len(adduct_ok) - 1)], False)
        & np.isfinite(pmz)
        & (pmz > 0.0)
    )
    key_meta, key_lib_rows, row_canon_lib = build_lib_key_row_index(ref_store, ref_struct, keys_df, valid_smiles)
    lib_keys = keys_df["key"].to_list()
    lib_pos_rows = keys_df["pos_lib_row"].to_numpy().astype(np.int64)
    lib_neg_rows = keys_df["neg_lib_row"].to_numpy().astype(np.int64)
    lib_rep_rows = keys_df["rep_lib_row"].to_numpy().astype(np.int64)
    key_to_idx = {k: i for i, k in enumerate(lib_keys) if k in key_meta}

    # Map original np500 bag_id -> ANN index and FlashHybrid donors
    ann_npz = np.load(ann_dir / "np500.npz")
    ann_bids = ann_npz["bag_ids"].astype(np.int64)
    bag_to_uniq = ann_npz["bag_to_uniq"].astype(np.int32)
    q_is_neg_only = ann_npz["q_is_neg_only"].astype(bool)
    se_idx_all = ann_npz["se_idx"]
    se_sims_all = ann_npz["se_sims"].astype(np.float32)
    bid_to_ann_i = {int(b): i for i, b in enumerate(ann_bids.tolist())}

    old_flash = pl.read_parquet(check_unsealed(sp.flash_donors_path), columns=["bag_id", "key", "sim"]).with_columns(
        pl.col("bag_id").cast(pl.Int64), pl.col("key").cast(pl.String), pl.col("sim").cast(pl.Float64)
    )
    fl_by_bag: dict[int, tuple[list[str], list[float]]] = {}
    for bt, grp in old_flash.sort(["bag_id", "sim"], descending=[False, True]).group_by("bag_id", maintain_order=True):
        fl_by_bag[int(bt[0])] = (grp["key"].to_list(), [float(x) for x in grp["sim"].to_list()])

    q_store = SpectrumStore(check_unsealed(sp.query_store_dir))
    q_canon_lib = q_store.meta["lib"].replace(LIB_ALIASES).fill_null("").to_numpy()
    p_bids = perm_bags["bag_id"].cast(pl.Int64).to_list()
    p_sp_lists = perm_bags["spectra"].to_list()
    N = len(p_bids)

    bag_donors: dict[int, list[tuple[str, int, float, str]]] = {}
    bag_forb_libs: dict[int, set[str]] = {}
    for i in range(N):
        bid = p_bids[i]
        src_bid = p_bids[(i + 1) % N]  # shifted spectrum donor bag!
        ann_i = bid_to_ann_i[src_bid]
        uid = int(bag_to_uniq[ann_i])
        sl = [int(x) for x in p_sp_lists[i] if x is not None]
        flibs = {str(q_canon_lib[r]) for r in sl if 0 <= r < len(q_canon_lib) and str(q_canon_lib[r])}
        bag_forb_libs[bid] = flibs
        fk, fs = fl_by_bag.get(src_bid, ([], []))
        merged, _ = merge_bag_union_donors(
            se_idx_all[uid],
            se_sims_all[uid],
            lib_keys,
            fk,
            fs,
            global_excl=global_excl,
            se_bag_excl_key=None,
            neg_only=bool(q_is_neg_only[uid]),
            forbidden_libs=flibs,
            key_to_idx=key_to_idx,
            lib_pos_rows=lib_pos_rows,
            lib_neg_rows=lib_neg_rows,
            lib_rep_rows=lib_rep_rows,
            row_canon_lib=row_canon_lib,
            valid_row_mask=valid_row_mask,
            key_lib_rows=key_lib_rows,
        )
        bag_donors[bid] = merged

    all_q_scans = perm_bags["spectra"].explode(empty_as_null=False).drop_nulls().unique().to_numpy().astype(np.int64)
    all_prop_rows = sorted({lrow for lst in bag_donors.values() for _, lrow, _, _ in lst})
    veto_rows = set(
        quarantine_donors(q_store, ref_store, all_q_scans, np.asarray(all_prop_rows, dtype=np.int64)).tolist()
    )

    d_bids_l, d_lrows_l, d_keys_l, d_fmls_l, d_smis_l, d_ranks_l, d_sims_l, d_srcs_l = [], [], [], [], [], [], [], []
    for bid in p_bids:
        kept = [item for item in bag_donors[bid] if item[1] not in veto_rows][:DONOR_WIDTH]
        for rk, (k, lrow, sim_v, src) in enumerate(kept):
            _mid, smi, fml, _k = key_meta[k]
            d_bids_l.append(bid)
            d_lrows_l.append(lrow)
            d_keys_l.append(k)
            d_fmls_l.append(fml)
            d_smis_l.append(smi)
            d_ranks_l.append(rk)
            d_sims_l.append(sim_v)
            d_srcs_l.append(src)

    donors_df = pl.DataFrame(
        {
            "bag_id": pl.Series(d_bids_l, dtype=pl.Int64),
            "lib_row": pl.Series(d_lrows_l, dtype=pl.Int64),
            "key": pl.Series(d_keys_l, dtype=pl.String),
            "formula": pl.Series(d_fmls_l, dtype=pl.String),
            "smiles": pl.Series(d_smis_l, dtype=pl.String),
            "rank": pl.Series(d_ranks_l, dtype=pl.Int64),
            "sim": pl.Series(d_sims_l, dtype=pl.Float32),
            "src": pl.Series(d_srcs_l, dtype=pl.String),
        }
    )
    exact_arr = np.zeros(donors_df.height, dtype=bool)
    if donors_df.height:
        aligned_mask = (donors_df["rank"] < PEAK_WIDTH).to_numpy()
        aligned_df = (
            donors_df.filter(pl.col("rank") < PEAK_WIDTH)
            .rename({"bag_id": "qid"})
            .join(perm_bags.select(pl.col("bag_id").cast(pl.Int64).alias("qid"), "spectra"), on="qid", how="left")
        )
        exact_arr[aligned_mask] = _same_ion(aligned_df, q_store, ref_store)
        full_bag_indep = np.fromiter(
            (
                str(row_canon_lib[int(lr)]) not in bag_forb_libs.get(int(b), set())
                for b, lr in donors_df.select("bag_id", "lib_row").iter_rows()
            ),
            dtype=bool,
            count=donors_df.height,
        )
        exact_arr &= full_bag_indep
    donors_df = donors_df.with_columns(pl.Series("exact_eligible", exact_arr, dtype=pl.Boolean))

    drawings_df = pl.read_parquet(check_unsealed(sp.drawings_path), columns=["row", "smiles"])
    sidecar = build_sidecar_v3_parallel(
        perm_bags.select("bag_id", "spectra"),
        orig_cands.select("bag_id", "row", "key", "formula"),
        drawings_df,
        donors_df,
        ref_struct,
        check_unsealed(sp.query_store_dir),
        lib_dir / "spectra_store",
        check_unsealed(sp.spectra_dir),
        width=DONOR_WIDTH,
        peak_width=PEAK_WIDTH,
        workers=workers,
    )
    if out_sc_dir.exists():
        import shutil

        shutil.rmtree(out_sc_dir)
    write_sidecar_v3(
        out_sc_dir,
        sidecar,
        perm_bags_dir,
        check_unsealed(sp.spectra_dir),
        check_unsealed(sp.graph_dir),
        {
            "split": "np500_perm",
            "library_dir": str(lib_dir),
            "specembed_index_dir": str(se_idx_dir),
            "v4_leak_check": 0,
            "perm_shift": "+1 circular on primary bag_id order",
        },
    )
    opened = LibrarySidecar.open(
        out_sc_dir, perm_bags_dir, check_unsealed(sp.spectra_dir), check_unsealed(sp.graph_dir),
        donor_readout=True, flash_analog=True,
    )
    return {
        "bags": int(len(opened.bag_ids)),
        "candidates": int(len(opened.candidate_keys)),
        "donor_slots": int(donors_df.height),
        "same_key_pairs": int(opened.same_key.sum()),
        "same_metric_key_pairs": int(opened.same_metric_key.sum()) if opened.same_metric_key is not None else 0,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--library-dir", type=Path, default=_REPO_ROOT / "data/library_open_v2")
    ap.add_argument("--specembed-index-dir", type=Path, default=_REPO_ROOT / "data/cache/specembed_ann_v2_library_open_v2")
    ap.add_argument("--ann-dir", type=Path, required=True)
    ap.add_argument("--out-work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    workers = compile_cache.pool_size(args.workers)
    with usage.Scope() as scope:
        # 1. Exact H2 donor overlap audit of pre-embargo 2026-12-02 s3_fit sidecar
        old_audit = audit_s3fit_old_sidecar_h2_overlap(
            args.data_root, args.library_dir, args.specembed_index_dir, args.ann_dir, workers
        )
        print("[AUDIT old 2026-12-02 s3_fit sidecar]", json.dumps(old_audit, indent=2), flush=True)

        # 2. Build V4+H2-clean s3_fit sidecar
        h2clean_root = args.out_work / "sidecars_h2clean"
        pk_args = argparse.Namespace(
            data_root=args.data_root,
            library_dir=args.library_dir,
            specembed_index_dir=args.specembed_index_dir,
            ann_dir=args.ann_dir,
            out_dir=h2clean_root,
            splits="s3_fit",
            workers=workers,
            h2_embargo_filter=True,
            overwrite=True,
        )
        cmd_pack(pk_args)
        _, h2_rec = load_h2_embargo_keys(args.data_root.parent)
        sc_meta = verify_sidecar_embargo_manifest(
            h2clean_root / "s3_fit",
            require_v4_clean=True,
            require_h2_mask_sha256=h2_rec["h2_embargo_mask_sha256"],
        )
        print("[VERIFIED h2clean s3_fit sidecar]", json.dumps(sc_meta, indent=2), flush=True)

        # 3. Build authentic shifted-spectrum np500_perm sidecar for P1-6 RAG SwapGuard
        perm_rep = build_np500_perm_sidecar(
            args.data_root, args.library_dir, args.specembed_index_dir, args.ann_dir,
            args.out_work / "sidecars_perm", workers,
        )
        print("[BUILT np500_perm sidecar]", json.dumps(perm_rep, indent=2), flush=True)

        rep = {
            "old_sidecar_h2_audit": old_audit,
            "h2clean_s3fit_manifest": sc_meta,
            "np500_perm_sidecar": perm_rep,
            "usage": scope.report(),
        }
        out_p = args.out_work / "sidecar_h2_audit_and_perm_report.json"
        out_p.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"[DONE] wrote {out_p}", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
