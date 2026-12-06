#!/usr/bin/env python3
"""Score full canonical mixed slates (W1, H1, NP500, SwapGuard right/perm, W1 perm 2,736q)
with upgraded `build_live_c1_pairs` (canonical key + inferred high-res + precursor_da=0.05)
and `C1BagGraphMatcher` (v4 or v5) strictly against V4+H2-embargoed `library_open_v2`.

Strict compliance:
  - ZERO NIST, ZERO third-party weights, ZERO pc_sids, ZERO in_library.
  - Verifies SHA-256 of `data/splits/h2_embargo_mask_library_open_v2.npy` (`43df5992...`)
    and excludes ALL V4-blocked keys (`eval_blocked`) on H1/NP500/SwapGuard and same-lib +
    same-component + contained-copy witnesses on W1. NEVER touches sealed H2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch

from casmi.compile_cache import grant
from casmi.isoformer.c1_bag_graph import C1BagGraphMatcher, score_candidate_pairs_bag_graph
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.v8_unify.serve_c1_matcher import (
    build_live_c1_pairs,
    build_same_precursor_derangement,
    filter_h2_alias_closure,
    load_c1_matcher_checkpoint,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.c1_matcher.train_eval import _load_v4_guard_and_components  # noqa: E402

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


def _load_v4_h2_clean_ref() -> tuple[SpectrumStore, SpectrumStore, pl.DataFrame, np.ndarray, set[str], set[str], dict]:
    lib_store = SpectrumStore(check_unsealed(DATA / "library/spectra_store"))
    _, base_components, _, _, _, (_fit_blocked, eval_blocked), _ = _load_v4_guard_and_components(lib_store)
    open_root = check_unsealed(DATA / "library_open_v2")
    ref_store = SpectrumStore(open_root / "spectra_store")
    st_path = open_root / "structures.parquet"
    open_structs = pl.read_parquet(st_path)

    mask_p = check_unsealed(DATA / "splits/h2_embargo_mask_library_open_v2.npy")
    st_sha = _sha256_file(st_path)
    mask_sha = _sha256_file(mask_p)
    if st_sha != PINNED_LIB2_STRUCTURES_SHA256:
        raise RuntimeError(f"structures.parquet SHA-256 mismatch: {st_sha} != {PINNED_LIB2_STRUCTURES_SHA256}")
    if mask_sha != PINNED_H2_EMBARGO_MASK_SHA256:
        raise RuntimeError(f"H2 embargo mask SHA-256 mismatch: {mask_sha} != {PINNED_H2_EMBARGO_MASK_SHA256}")
    h2_mask = np.load(mask_p, allow_pickle=False).astype(np.bool_)
    if len(h2_mask) != open_structs.height:
        raise RuntimeError(f"H2 mask len {len(h2_mask)} != structures {open_structs.height}")

    # Strictly enforce full `casmi.chem.metric_keys()` + `train_ik14s` H2 alias-closure embargo
    clean_structs, h2_keys, _h2_mids, closure_stats = filter_h2_alias_closure(
        open_structs, h2_mask, workers=max(1, grant())
    )
    eval_blocked_full = set(eval_blocked) | h2_keys
    prov = {
        "library_structures_sha256": st_sha,
        "h2_mask_sha256": mask_sha,
        **closure_stats,
        "n_eval_blocked_keys": int(len(eval_blocked_full)),
    }
    return lib_store, ref_store, clean_structs, base_components, eval_blocked_full, h2_keys, prov


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=RUNS / "c1_matcher/bag_graph_v4/best.pt")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/c1_v5_near100_20261205/scores_v4_fixed_ret")
    ap.add_argument("--precursor-da", type=float, default=0.05)
    ap.add_argument("--no-inferred-high-res", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    numba.set_num_threads(max(1, grant()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    allow_inf_hr = not args.no_inferred_high_res

    print(
        f"[score_v5_slates] ckpt={args.ckpt} device={device} precursor_da={args.precursor_da} "
        f"allow_inferred_high_res={allow_inf_hr}",
        flush=True,
    )

    lib_store, ref_store, clean_structs, base_components, eval_blocked, h2_blocked_keys, prov = _load_v4_h2_clean_ref()
    n_lib_base = len(lib_store.meta)
    print(f"[provenance] {prov}", flush=True)

    model, meta = load_c1_matcher_checkpoint(args.ckpt, device)
    assert isinstance(model, C1BagGraphMatcher)
    mc_obj = mol_cache()
    ms_obj = MolStore(mc_obj)

    ENRICHED = check_unsealed(DATA / "tmp/specmaster_zero_lgbm_issuer_20261205/slates")
    CLEAN = check_unsealed(DATA / "tmp/v15_mixed_slate_20261205/clean_r2/slates")

    summary: dict = {"ckpt": str(args.ckpt), "meta": meta, "provenance": prov, "precursor_da": args.precursor_da, "allow_inferred_high_res": allow_inf_hr}

    # 1. W1 Full Mixed Slate (all candidates in w1_enriched.parquet, strictly V4+H2 clean)
    w1_df = pl.read_parquet(ENRICHED / "w1_enriched.parquet", columns=["qid", "metric_key", "ik14"])
    w1_own = pl.read_parquet(CLEAN / "w1_owners.parquet")
    w1_bags = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet"), columns=["bag_id", "spectra"]).rename({"bag_id": "qid"})

    cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    cw_anti = pl.read_parquet(cont_path, columns=["query_row", "reference_row"]).rename({"reference_row": "lib_row"}) if cont_path.exists() else None

    w1_pairs, w1_pstats = build_live_c1_pairs(
        w1_df,
        w1_bags,
        lib_store,
        ref_store,
        clean_structs,
        precursor_da=args.precursor_da,
        quarantine=True,
        quarantine_active_only=True,
        exclude_same_lib=True,
        exclude_keys=h2_blocked_keys,
        allow_cross_polarity=True,
        allow_inferred_high_res=allow_inf_hr,
    )
    if not w1_pairs.is_empty():
        q_arr = w1_pairs["query_row"].to_numpy()
        r_arr = w1_pairs["lib_row"].to_numpy()
        in_base = r_arr < n_lib_base
        same_comp = np.zeros(len(q_arr), dtype=bool)
        same_comp[in_base] = base_components[q_arr[in_base]] == base_components[r_arr[in_base]]
        if same_comp.any():
            w1_pairs = w1_pairs.filter(pl.Series(~same_comp))
        if cw_anti is not None:
            w1_pairs = w1_pairs.join(cw_anti, on=["query_row", "lib_row"], how="anti")

    w1_scores = score_candidate_pairs_bag_graph(
        w1_pairs, lib_store, ref_store, model, device,
        ref_structures=clean_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    w1_scores.write_parquet(args.out_dir / "w1_c1_scores.parquet")

    # Report W1 C1 recall & W1 C2 FP breakdown immediately
    w1_j = w1_scores.join(w1_own.select(pl.col("qid").alias("bag_id"), "cls", "pool", "truth_key"), on="bag_id", how="inner")
    c1_t = w1_j.filter((pl.col("cls") == "C1") & (pl.col("key") == pl.col("truth_key")))
    c2_fp = w1_j.filter((pl.col("cls") == "C2") & (pl.col("key") != pl.col("truth_key")) & (pl.col("c1_max_n_matched") >= 2))
    env_fp = w1_j.filter((pl.col("pool") == "np") & pl.col("cls").is_in(["C1", "C2"]) & (pl.col("key") != pl.col("truth_key")) & (pl.col("c1_max_n_matched") >= 2))
    summary["w1"] = {
        "pair_stats": w1_pstats,
        "n_scored_rows": int(w1_scores.height),
        "c1_truths_scored": int(c1_t.height),
        "c1_truths_p_gt_0": int((c1_t["c1_prob"] > 0).sum()),
        "c1_truths_p_ge_050": int((c1_t["c1_prob"] >= 0.50).sum()),
        "c1_truths_p_ge_065": int((c1_t["c1_prob"] >= 0.65).sum()),
        "c1_truths_p_ge_080": int((c1_t["c1_prob"] >= 0.80).sum()),
        "c1_truths_p_ge_085": int((c1_t["c1_prob"] >= 0.85).sum()),
        "c2_fp_q_ge_050": int(c2_fp.filter(pl.col("c1_prob") >= 0.50)["bag_id"].n_unique()),
        "c2_fp_q_ge_065": int(c2_fp.filter(pl.col("c1_prob") >= 0.65)["bag_id"].n_unique()),
        "c2_fp_q_ge_085": int(c2_fp.filter(pl.col("c1_prob") >= 0.85)["bag_id"].n_unique()),
        "envnp_db_fp_q_ge_050": int(env_fp.filter(pl.col("c1_prob") >= 0.50)["bag_id"].n_unique()),
        "envnp_db_fp_q_ge_085": int(env_fp.filter(pl.col("c1_prob") >= 0.85)["bag_id"].n_unique()),
    }
    print(f"[W1] {summary['w1']}", flush=True)

    # 2. W1 Same-Precursor Derangement SwapGuard (2,736q, identical same-component & contained-copy exclusions!)
    truth_map = {int(r[0]): str(r[1]) for r in w1_own.select("qid", "truth_key").drop_nulls().iter_rows()}
    w1_perm_bags, w1_perm_stats = build_same_precursor_derangement(
        w1_bags, lib_store, id_col="qid", precursor_da=args.precursor_da, truth_keys=truth_map
    )
    w1_sg_pairs, w1_sg_pstats = build_live_c1_pairs(
        w1_df, w1_perm_bags, lib_store, ref_store, clean_structs,
        precursor_da=args.precursor_da, quarantine=True, quarantine_active_only=True, exclude_same_lib=True,
        exclude_keys=h2_blocked_keys, allow_cross_polarity=True, allow_inferred_high_res=allow_inf_hr,
    )
    if not w1_sg_pairs.is_empty():
        q_arr_sg = w1_sg_pairs["query_row"].to_numpy()
        r_arr_sg = w1_sg_pairs["lib_row"].to_numpy()
        in_base_sg = r_arr_sg < n_lib_base
        same_comp_sg = np.zeros(len(q_arr_sg), dtype=bool)
        same_comp_sg[in_base_sg] = base_components[q_arr_sg[in_base_sg]] == base_components[r_arr_sg[in_base_sg]]
        if same_comp_sg.any():
            w1_sg_pairs = w1_sg_pairs.filter(pl.Series(~same_comp_sg))
        if cw_anti is not None:
            w1_sg_pairs = w1_sg_pairs.join(cw_anti, on=["query_row", "lib_row"], how="anti")
    w1_sg_sc = score_candidate_pairs_bag_graph(
        w1_sg_pairs, lib_store, ref_store, model, device,
        ref_structures=clean_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    matched_qids = set(
        w1_perm_bags.filter(pl.col("sg_matched_precursor"))["qid"].to_list()
    )
    w1_sg_matched_pairs = w1_sg_pairs.filter(pl.col("bag_id").is_in(list(matched_qids)))
    w1_sg_matched_sc = w1_sg_sc.filter(pl.col("bag_id").is_in(list(matched_qids)))
    w1_sg_unmatched_sc = w1_sg_sc.filter(~pl.col("bag_id").is_in(list(matched_qids)))
    summary["w1_perm_2736q"] = {
        "derangement": w1_perm_stats,
        "matched_only": {
            "n_matched_bags": int(len(matched_qids)),
            "n_perm_pairs": int(w1_sg_matched_pairs.height),
            "n_perm_bags_scored": int(w1_sg_matched_sc["bag_id"].n_unique()) if not w1_sg_matched_sc.is_empty() else 0,
            **{
                f"fp_ge_{int(t*100)}": int(w1_sg_matched_sc.filter((pl.col("c1_prob") >= t) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
                for t in (0.50, 0.65, 0.80, 0.85)
            },
        },
        "unmatched_fallback": {
            "n_fallback_bags": int(w1_perm_bags.height - len(matched_qids)),
            "n_perm_bags_scored": int(w1_sg_unmatched_sc["bag_id"].n_unique()) if not w1_sg_unmatched_sc.is_empty() else 0,
            **{
                f"fp_ge_{int(t*100)}": int(w1_sg_unmatched_sc.filter((pl.col("c1_prob") >= t) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
                for t in (0.50, 0.65, 0.80, 0.85)
            },
        },
    }
    print(f"[W1 Perm SG 2736q] {summary['w1_perm_2736q']}", flush=True)

    # 3. NP500 (500q, zero-exposure) + NP500 Permuted SwapGuard
    np_df = pl.read_parquet(ENRICHED / "np500_enriched.parquet", columns=["qid", "metric_key", "ik14"])
    np_qstore = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    np_bags = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"])
    np_perm_bags = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"])
    np_pairs, np_pstats = build_live_c1_pairs(
        np_df, np_bags, np_qstore, ref_store, clean_structs,
        precursor_da=args.precursor_da, quarantine=True, exclude_same_lib=True,
        exclude_keys=eval_blocked, allow_cross_polarity=True, allow_inferred_high_res=allow_inf_hr,
    )
    np_scores = score_candidate_pairs_bag_graph(
        np_pairs, np_qstore, ref_store, model, device,
        ref_structures=clean_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    np_scores.write_parquet(args.out_dir / "np500_c1_scores.parquet")

    np_sg_pairs, _ = build_live_c1_pairs(
        np_df, np_perm_bags, np_qstore, ref_store, clean_structs,
        precursor_da=args.precursor_da, quarantine=True, exclude_same_lib=True,
        exclude_keys=eval_blocked, allow_cross_polarity=True, allow_inferred_high_res=allow_inf_hr,
    )
    np_sg_sc = score_candidate_pairs_bag_graph(
        np_sg_pairs, np_qstore, ref_store, model, device,
        ref_structures=clean_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    np_sg_sc.write_parquet(args.out_dir / "sg_c1_perm.parquet")
    np_scores.write_parquet(args.out_dir / "sg_c1_right.parquet")
    summary["np500"] = {
        "pair_stats": np_pstats,
        **{
            f"fp_ge_{int(t*100)}": int(np_scores.filter((pl.col("c1_prob") >= t) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
            for t in (0.50, 0.65, 0.80, 0.85)
        },
        "perm_sg": {
            f"fp_ge_{int(t*100)}": int(np_sg_sc.filter((pl.col("c1_prob") >= t) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
            for t in (0.50, 0.65, 0.80, 0.85)
        },
    }
    print(f"[NP500] {summary['np500']}", flush=True)

    # 4. H1 (154q, 0%-CE Orbitrap, zero-exposure)
    h1_df = pl.read_parquet(ENRICHED / "h1_enriched.parquet", columns=["qid", "metric_key", "ik14"])
    h1_qstore = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
    h1_bags = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"])
    h1_pairs, h1_pstats = build_live_c1_pairs(
        h1_df, h1_bags, h1_qstore, ref_store, clean_structs,
        precursor_da=args.precursor_da, quarantine=True, exclude_same_lib=True,
        exclude_keys=eval_blocked, allow_cross_polarity=True, allow_inferred_high_res=allow_inf_hr,
    )
    h1_scores = score_candidate_pairs_bag_graph(
        h1_pairs, h1_qstore, ref_store, model, device,
        ref_structures=clean_structs, mol_store=ms_obj, mol_cache_obj=mc_obj, use_fp16=True,
    )
    h1_scores.write_parquet(args.out_dir / "h1_c1_scores.parquet")
    summary["h1"] = {
        "pair_stats": h1_pstats,
        **{
            f"fp_ge_{int(t*100)}": int(h1_scores.filter((pl.col("c1_prob") >= t) & (pl.col("c1_max_n_matched") >= 2))["bag_id"].n_unique())
            for t in (0.50, 0.65, 0.80, 0.85)
        },
    }
    print(f"[H1] {summary['h1']}", flush=True)

    summary["wall_s"] = round(time.monotonic() - t0, 2)
    summary["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    (args.out_dir / "score_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] wall={summary['wall_s']}s peak_vram={summary['peak_vram_gib']} GiB -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
