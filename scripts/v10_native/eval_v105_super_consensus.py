"""Live FP16 verification of `v10.5 Clean-Physics Super-Consensus` on unsealed H1, NP500, & SwapGuard.

Reuses cached per-model `SpecUni` arrays (`data/tmp/v10_rc2_final_sel_20261202/unsealed_eval/`) —
ZERO redundant SpecUni scoring — and scores **100.0%** of every slate (DB members + edits +
written hypotheses) with our production `score_v10_native_orthogonal_physics` path:
  1. `E2E-TTA fast_v1` (live LibrarySidecar v3 on H1/NP500; pure-physics `norag` on SwapGuard)
  2. `TreeCross-TTA (norag)` (explicitly `library_sidecar=None` everywhere)
  3. `Forward-v4.0 TTA + bilat` (`with_bilat=True`, `alpha_bilat=1.0`, zero-FLOP 15ppm `unmatched_sum`)

Evaluates `Alt4-V23-D10x1-V7-D10x3`, `Alt5-NoV21`, `RC2-5m-V19`, and `RC1+Calib-orig` solo vs
`v10.5` (`0.30*E2E + 0.15*TC + 0.30*Fwd40`) with 5,000-draw paired family-cluster bootstrap,
leave-one-engine-out ablations, `preserve_specuni_cross_channel` ablation, `cap5` & `wc2=0`
diagnostics, exact coverage / 0-NaN / 0-dup invariants, peak FP16 VRAM, and projected 2xT4 400q runtime.

Strict compliance: NEVER touches sealed `H2`, ZERO NIST, ZERO `pc_sids`, ZERO `s2`/LightGBM/`slot_fill`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_REPO_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.analogs_embed import build_union_rag_hits  # noqa: E402
from casmi.e2s.kpack import rows_id as _kpack_rows_id  # noqa: E402
from casmi.isoformer.library_live import build_live_library, hybrid_binding  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    paired_family_bootstrap,
)
from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack, upgrade_live_library_to_v3  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_ORTHO_PACKAGE_V7,
    OrthogonalPhysicsCheckpoints,
    OrthogonalPhysicsConfig,
    V10NativeDecisionParams,
    _align_hybrid_queries_to_capped,
    _ensure_nonnull_formulas,
    _filter_readable_pack_queries,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    fuse_orthogonal_physics_consensus,
    pack_v10_native_candidates,
    score_v10_native_orthogonal_physics,
)

TARGET_ARMS: list[tuple[str, list[str]]] = [
    (
        "Alt4-V23-D10x1-V7-D10x3",
        [
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "Alt5-NoV21",
        [
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "RC2-5m",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "data10x_v3_c1rag",
        ],
    ),
    (
        "RC2-5m-V19",
        [
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "v19_peakduel_s3_c1rag",
        ],
    ),
    (
        "RC1+Calib-orig",
        [
            "v19_peakduel_s3_c1rag",
            "data10x_v3_c1rag",
            "data10x_v1_c1rag",
            "v7_arch_c1_unified_v3",
        ],
    ),
]


def _proj_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    if n_queries <= 0:
        return 0.0
    return round((wall_s / float(n_queries)) * 400.0 * 3.0 / 60.0, 2)


def _load_per_model_npz(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    data = np.load(check_unsealed(npz_path), allow_pickle=False)
    names = [str(x) for x in data["ckpt_names"].tolist()]
    return {
        name: {
            field: np.asarray(data[f"m{idx}__{field}"], dtype=np.float64)
            for field in ("rag", "norag", "fwd", "p_absent")
        }
        for idx, name in enumerate(names)
    }


def _load_v4_blocked_keys(data_root: Path) -> set[str]:
    p = check_unsealed(data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet")
    return set(pl.read_parquet(p, columns=["metric_key"])["metric_key"].to_list())


def _build_v4_clean_np500_hits(
    data_root: Path,
    np_truth_keys: set[str],
    out_path: Path,
) -> tuple[Path, set[str], dict]:
    """Build strictly V4-embargoed NP500 hybrid_hits (ZERO overlap with V4 blocked or NP500 truth keys)."""
    v4_blocked = _load_v4_blocked_keys(data_root)
    exclude_keys = v4_blocked | set(np_truth_keys)

    donors_p = check_unsealed(data_root / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/donors.parquet")
    bags_p = check_unsealed(data_root / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet")
    lib_store = SpectrumStore(check_unsealed(data_root / "library/spectra_store"))
    lib_struct = pl.read_parquet(check_unsealed(data_root / "library/structures.parquet"), columns=["mol_id", "key"])

    bags = pl.read_parquet(bags_p).filter(pl.col("variant") == "primary").select("bag_id", pl.col("qid").cast(pl.Int64))
    donors = pl.read_parquet(donors_p).join(bags, on="bag_id", how="inner")

    mol_ids = lib_store.mol_id[donors["lib_row"].to_numpy()]
    enriched = donors.with_columns(pl.Series("mol_id", mol_ids, dtype=pl.Int64)).join(
        lib_struct.select(pl.col("mol_id").cast(pl.Int64), pl.col("key").alias("lib_key")),
        on="mol_id",
        how="left",
    )
    excl_series = pl.Series(sorted(exclude_keys), dtype=pl.String).implode()
    clean = (
        enriched.filter(
            ~pl.col("key").is_in(excl_series)
            & ~pl.col("lib_key").is_in(excl_series)
            & pl.col("sim").is_finite()
            & (pl.col("sim") > 0.0)
        )
        .sort(["qid", "sim", "lib_row"], descending=[False, True, False])
        .unique(["qid", "mol_id"], keep="first", maintain_order=True)
        .select(
            pl.col("qid").cast(pl.Int64),
            pl.col("mol_id").cast(pl.Int64),
            pl.col("lib_row").cast(pl.Int64),
            pl.col("sim").cast(pl.Float64),
        )
    )
    check_keys = clean.join(lib_struct.select(pl.col("mol_id").cast(pl.Int64), "key"), on="mol_id", how="left")
    n_leak = check_keys.filter(pl.col("key").is_in(excl_series)).height
    if n_leak > 0:
        raise RuntimeError(f"V4 embargo violation in NP500 hits: {n_leak} leaked rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(out_path)
    return out_path, exclude_keys, {
        "v4_clean_hits": clean.height,
        "qids_with_hits": int(clean["qid"].n_unique()),
        "v4_leak_check": n_leak,
    }


def _score_panel_ortho_live(
    *,
    panel_name: str,
    slate_df: pl.DataFrame,
    pack_queries: pl.DataFrame,
    spectra_dir: Path,
    query_store_dir: Path,
    ortho_cfg: OrthogonalPhysicsConfig,
    ortho_ckpts: OrthogonalPhysicsCheckpoints,
    device: torch.device,
    workers: int,
    out_dir: Path,
    reference_root: Path | None = None,
    hybrid_hits: Path | None = None,
    hybrid_queries: Path | None = None,
    specembed_ckpt: Path | None = None,
    specembed_index_dir: Path | None = None,
    flash_reference_root: Path | None = None,
    rag_exclude_keys: set[str] | None = None,
    resume: bool = False,
) -> tuple[pl.DataFrame, dict]:
    """Score 100.0% of `slate_df` with the 3 orthogonal physics engines and cache to parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_pq = out_dir / f"{panel_name}_ortho_scores.parquet"
    cache_tel = out_dir / f"{panel_name}_ortho_telemetry.json"
    if resume and cache_pq.is_file() and cache_tel.is_file():
        df_c = pl.read_parquet(cache_pq)
        if df_c.height == slate_df.height:
            print(f"[{panel_name.upper()}] Reusing cached ortho scores ({df_c.height} rows)", flush=True)
            return df_c, json.loads(cache_tel.read_text())

    t0 = time.monotonic()
    with TemporaryDirectory(prefix=f"v105-{panel_name}-", dir=out_dir) as tmp:
        tmp_p = Path(tmp)
        mat_dir = tmp_p / "mat"
        mat_dir.mkdir(parents=True, exist_ok=True)
        packed_dir = mat_dir / "packed"

        # Pack 100.0% of unique SMILES in the exact cached slate (reuses mol_cache, zero RDKit on cached mols)
        work_in = slate_df.drop("row") if "row" in slate_df.columns else slate_df
        mat_slate, pack_stats = pack_v10_native_candidates(work_in, packed_dir, workers=workers)
        if mat_slate.height != slate_df.height:
            raise RuntimeError(
                f"{panel_name}: expected 100.0% packing ({slate_df.height} rows), got {mat_slate.height}"
            )
        mat_slate = _ensure_nonnull_formulas(mat_slate)

        sel_qids = sorted(mat_slate["qid"].unique().to_list())
        q_sub = _filter_readable_pack_queries(pack_queries, sel_qids, spectra_dir, query_store_dir)
        q_sub_was_capped = False
        if int(ortho_cfg.max_scans) > 0 and q_sub.height > 0 and int(q_sub["spectra"].list.len().max() or 0) > int(ortho_cfg.max_scans):
            q_sub = cap_query_spectra_for_pack(
                q_sub, SpectrumStore(check_unsealed(query_store_dir)), max_scans=int(ortho_cfg.max_scans)
            )
            q_sub_was_capped = True

        (mat_dir / "spectra").symlink_to(check_unsealed(spectra_dir).resolve())
        (mat_dir / "build.json").write_text(
            json.dumps(
                {
                    "rows_id": _kpack_rows_id(packed_dir),
                    "store": str(check_unsealed(query_store_dir).resolve()),
                }
            )
        )
        lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
            pl.format("R{}", pl.col("row")).alias("_lib_ik14")
        )
        lib_rows.select(
            "qid",
            pl.col("_lib_ik14").alias("ik14"),
            "formula",
            "row",
            pl.lit(True).alias("ok"),
        ).write_parquet(mat_dir / "table.parquet")
        q_sub.write_parquet(mat_dir / "queries.parquet")

        lib_opts: dict | None = None
        lib_s = 0.0
        union_rag_tel: dict | None = None
        use_live_lib = reference_root is not None and (
            (specembed_ckpt is not None and specembed_index_dir is not None) or hybrid_hits is not None
        )
        if use_live_lib:
            t_lib = time.monotonic()
            slate_p = tmp_p / "slate_keys.parquet"
            lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(slate_p)
            ref_r = check_unsealed(reference_root)
            if specembed_ckpt is not None and specembed_index_dir is not None:
                q_store_rag = SpectrumStore(check_unsealed(query_store_dir))
                h_hits, union_rag_tel = build_union_rag_hits(
                    q_sub.select("qid", "spectra"),
                    q_store_rag,
                    check_unsealed(specembed_ckpt),
                    check_unsealed(specembed_index_dir),
                    ref_r,
                    tmp_p / "union_rag_hits.parquet",
                    device,
                    flash_hits=check_unsealed(hybrid_hits) if hybrid_hits is not None else None,
                    flash_reference_root=(
                        check_unsealed(flash_reference_root) if flash_reference_root is not None else None
                    ),
                    exclude_keys=rag_exclude_keys,
                    se_top=32,
                    fl_top=16,
                    out_top=32,
                    use_fp16=True,
                )
                h_q = (
                    _align_hybrid_queries_to_capped(hybrid_queries, q_sub, tmp_p / "hybrid_queries_capped.parquet")
                    if q_sub_was_capped
                    else (check_unsealed(hybrid_queries) if hybrid_queries is not None else (mat_dir / "queries.parquet"))
                )
            else:
                assert hybrid_hits is not None
                h_hits = check_unsealed(hybrid_hits)
                h_q = (
                    _align_hybrid_queries_to_capped(hybrid_queries, q_sub, tmp_p / "hybrid_queries_capped.parquet")
                    if q_sub_was_capped
                    else (check_unsealed(hybrid_queries) if hybrid_queries is not None else (mat_dir / "queries.parquet"))
                )
            h_manifest = tmp_p / "hybrid_manifest.json"
            receipt.write(h_manifest, hybrid_binding(check_unsealed(query_store_dir), ref_r / "spectra_store", h_hits, h_q))
            lib_opts, _ = build_live_library(
                mat_dir,
                slate_p,
                lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14"), "smiles"),
                check_unsealed(query_store_dir),
                ref_r,
                h_hits,
                h_q,
                tmp_p / "live_library",
                workers,
                hybrid_manifest=h_manifest,
                donor_width=25,
            )
            v3_sha, topo_sha = upgrade_live_library_to_v3(
                lib_opts["library_sidecar"], lib_opts["library_inputs"], workers
            )
            lib_opts["library_sha"] = v3_sha
            lib_opts["library_topology_sha"] = topo_sha
            lib_s = round(time.monotonic() - t_lib, 2)

        ortho_scores, ortho_tel = score_v10_native_orthogonal_physics(
            ortho_cfg=ortho_cfg,
            ortho_ckpts=ortho_ckpts,
            mat_dir=mat_dir,
            packed_dir=packed_dir,
            spectra_dir=check_unsealed(spectra_dir),
            mat_slate=mat_slate,
            q_sub=q_sub,
            device=device,
            workers=workers,
            query_store_dir=query_store_dir,
            lib_opts=lib_opts,
            force_fp16=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_cols = [pl.Series(k, v, dtype=pl.Float64) for k, v in ortho_scores.items()]
    key_cols = [c for c in ("qid", "ik14", "metric_key", "hyp", "written") if c in slate_df.columns]
    ortho_df = slate_df.select(key_cols).with_columns(out_cols)
    ortho_df.write_parquet(cache_pq)
    tel = {
        "panel": panel_name,
        "rows": slate_df.height,
        "queries": int(slate_df["qid"].n_unique()),
        "pack": pack_stats,
        "live_library_s": lib_s,
        "union_rag": union_rag_tel,
        "ortho": ortho_tel,
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    cache_tel.write_text(json.dumps(tel, indent=2))
    print(f"[{panel_name.upper()}][ORTHO] {json.dumps(tel['ortho'])}", flush=True)
    return ortho_df, tel


def _compute_swapguard_metrics(rt: pl.DataFrame, pm: pl.DataFrame, col: str) -> dict:
    rp = rt.select("qid", "ik14", "is_true", pl.col(col).alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col(col).alias("sc_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", col, 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", col, 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _eval_panel_consensus(
    *,
    panel_name: str,
    scored_slate: pl.DataFrame,
    ortho_df: pl.DataFrame,
    per_model: dict[str, dict[str, np.ndarray]],
    owners: pl.DataFrame,
    ortho_cfg: OrthogonalPhysicsConfig,
    workers: int,
    draws: int,
) -> dict:
    assert scored_slate.height == ortho_df.height
    ortho_cols = [c for c in ortho_df.columns if c.startswith("phys_")]
    base_df = scored_slate.with_columns([ortho_df[c] for c in ortho_cols])

    # Verify strict 100.0% coverage & 0 NaNs across members, edits, and written
    cov_check: dict[str, dict] = {}
    for c in ortho_cols:
        arr = base_df[c].to_numpy().astype(np.float64, copy=False)
        hyp_m = base_df["hyp"].to_numpy().astype(bool)
        wr_m = base_df["written"].to_numpy().astype(bool)
        cov_check[c] = {
            "total": int(len(arr)),
            "finite": int(np.isfinite(arr).sum()),
            "nan_count": int((~np.isfinite(arr)).sum()),
            "member_cov": round(float(np.isfinite(arr[~hyp_m]).mean()), 6),
            "hyp_cov": round(float(np.isfinite(arr[hyp_m]).mean()), 6),
            "written_cov": round(float(np.isfinite(arr[wr_m]).mean()), 6),
        }

    grp_ids = base_df["qid"].to_numpy()
    fams = owners["family"].to_numpy()
    dec_default = V10NativeDecisionParams()
    dec_wc2_0 = replace(dec_default, w_c2_lo=0.0, w_c2_hi=0.0)
    dec_no_ana = replace(dec_default, w_ana_tan=0.0)

    key_map: dict[str, str] | None = None
    arms_out: dict[str, dict] = {}

    def _run_alloc(df_in: pl.DataFrame, params: V10NativeDecisionParams, preserve_cc: bool = True) -> tuple[np.ndarray, dict]:
        nonlocal key_map
        _, top25, key_map, diag = allocate_v10_native_slots(
            df_in,
            params=params,
            top_slots=25,
            key_map=key_map,
            workers=workers,
            preserve_specuni_cross_channel=preserve_cc,
        )
        rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
        return rr, {
            "mrr25": round(float(rr.mean()), 5),
            "top1": round(float((ranks == 1).mean()), 5),
            "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
            "recall25": round(float((ranks >= 1).mean()), 5),
            "dup_metric_key_qids": diag["dup_metric_key_qids"],
            "pi_p50": diag["pi_p50"],
        }

    for arm_name, models in TARGET_ARMS:
        su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
            [per_model[m]["rag"] for m in models],
            [per_model[m]["norag"] for m in models],
            [per_model[m]["fwd"] for m in models],
            [per_model[m]["p_absent"] for m in models],
            grp_ids,
        )
        arm_df = base_df.with_columns(
            pl.Series("specuni_rag", su_rag),
            pl.Series("specuni_norag", su_norag),
            pl.Series("specuni_fwd", su_fwd),
            pl.Series("specuni_p_absent", su_pabs),
        )
        rr_solo, solo_m = _run_alloc(arm_df, dec_default, preserve_cc=True)
        rr_solo_wc2_0, solo_wc2_0 = _run_alloc(arm_df, dec_wc2_0, preserve_cc=True)

        # v10.5 full 3-engine super-consensus (0.30 E2E + 0.15 TC + 0.30 Fwd40) & 2-engine (E2E + TC)
        cons_df, cons_tel = fuse_orthogonal_physics_consensus(arm_df, ortho_cfg)
        rr_v105, v105_m = _run_alloc(cons_df, dec_default, preserve_cc=True)
        rr_v105_rep, v105_rep_m = _run_alloc(cons_df, dec_default, preserve_cc=False)
        rr_v105_wc2_0, v105_wc2_0 = _run_alloc(cons_df, dec_wc2_0, preserve_cc=True)
        _, v105_no_ana = _run_alloc(cons_df, dec_no_ana, preserve_cc=True)

        cfg_2eng = replace(ortho_cfg, w_fwd40=0.0)
        cons_2eng, _ = fuse_orthogonal_physics_consensus(arm_df, cfg_2eng)
        rr_2eng, v105_2eng_m = _run_alloc(cons_2eng, dec_default, preserve_cc=True)

        # paired_family_bootstrap(base, arm) returns delta = arm - base
        boot_main = paired_family_bootstrap(rr_solo, rr_v105, fams, draws=draws)
        boot_rep = paired_family_bootstrap(rr_solo, rr_v105_rep, fams, draws=draws)
        boot_2eng = paired_family_bootstrap(rr_solo, rr_2eng, fams, draws=draws)
        boot_wc2_0 = paired_family_bootstrap(rr_solo_wc2_0, rr_v105_wc2_0, fams, draws=draws)

        # cap5 diagnostic
        su_rag_c5, _, _, _ = combine_specuni_ensemble(
            [per_model[m]["rag"] for m in models],
            [per_model[m]["norag"] for m in models],
            [per_model[m]["fwd"] for m in models],
            [per_model[m]["p_absent"] for m in models],
            grp_ids,
            rag_delta_cap=5.0,
        )
        arm_c5 = arm_df.with_columns(pl.Series("specuni_rag", su_rag_c5))
        rr_solo_c5, solo_c5_m = _run_alloc(arm_c5, dec_default, preserve_cc=True)
        cons_c5, _ = fuse_orthogonal_physics_consensus(arm_c5, ortho_cfg)
        rr_v105_c5, v105_c5_m = _run_alloc(cons_c5, dec_default, preserve_cc=True)
        boot_c5 = paired_family_bootstrap(rr_solo_c5, rr_v105_c5, fams, draws=draws)

        # Leave-one-engine-out / single-engine ablations on default
        ablations: dict[str, dict] = {}
        for ab_name, we, wt, wf in (
            ("plus_e2e_only", ortho_cfg.w_e2e, 0.0, 0.0),
            ("plus_tc_only", 0.0, ortho_cfg.w_tc, 0.0),
            ("plus_fwd40_only", 0.0, 0.0, ortho_cfg.w_fwd40),
            ("plus_e2e_fwd40", ortho_cfg.w_e2e, 0.0, ortho_cfg.w_fwd40),
            ("plus_e2e_tc", ortho_cfg.w_e2e, ortho_cfg.w_tc, 0.0),
            ("plus_tc_fwd40", 0.0, ortho_cfg.w_tc, ortho_cfg.w_fwd40),
        ):
            ab_cfg = replace(ortho_cfg, w_e2e=we, w_tc=wt, w_fwd40=wf)
            ab_df, _ = fuse_orthogonal_physics_consensus(arm_df, ab_cfg)
            rr_ab, ab_m = _run_alloc(ab_df, dec_default, preserve_cc=True)
            ablations[ab_name] = {
                "mrr25": ab_m["mrr25"],
                "delta_vs_solo": round(float((rr_ab - rr_solo).mean()), 5),
                "top1": ab_m["top1"],
            }

        arms_out[arm_name] = {
            "solo": solo_m,
            "solo_wc2_0": solo_wc2_0,
            "v105_preserve_cc": v105_m,
            "v105_replace_cc": v105_rep_m,
            "v105_2eng_e2e_tc": v105_2eng_m,
            "v105_wc2_0": v105_wc2_0,
            "v105_no_ana": v105_no_ana,
            "solo_cap5": solo_c5_m,
            "v105_cap5": v105_c5_m,
            "bootstrap_v105_vs_solo": boot_main,
            "bootstrap_v105_rep_vs_solo": boot_rep,
            "bootstrap_v105_2eng_vs_solo": boot_2eng,
            "bootstrap_v105_wc2_0_vs_solo_wc2_0": boot_wc2_0,
            "bootstrap_v105_cap5_vs_solo_cap5": boot_c5,
            "ablations": ablations,
            "consensus_tel": cons_tel,
        }
        print(
            f"[{panel_name.upper()}][{arm_name}] solo={solo_m['mrr25']:.5f} (T1={solo_m['top1']:.4f}) "
            f"-> v10.5={v105_m['mrr25']:.5f} (T1={v105_m['top1']:.4f}, "
            f"d={boot_main['delta']:+.5f} [{boot_main['ci95'][0]:+.5f}, {boot_main['ci95'][1]:+.5f}]) "
            f"| 2eng={v105_2eng_m['mrr25']:.5f} ({boot_2eng['delta']:+.5f}) "
            f"| rep_cc={v105_rep_m['mrr25']:.5f} "
            f"| wc2=0: {solo_wc2_0['mrr25']:.5f}->{v105_wc2_0['mrr25']:.5f} ({boot_wc2_0['delta']:+.5f})",
            flush=True,
        )

    return {"coverage_check": cov_check, "arms": arms_out}


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_DATA_REPO_ROOT / "data")
    ap.add_argument(
        "--rc2-eval-dir",
        type=Path,
        default=_DATA_REPO_ROOT / "data/tmp/v10_rc2_final_sel_20261202/unsealed_eval",
    )
    ap.add_argument("--package-v7", type=Path, default=_DATA_REPO_ROOT / DEFAULT_ORTHO_PACKAGE_V7)
    ap.add_argument("--out", type=Path, default=_DATA_REPO_ROOT / "data/tmp/v105_super_consensus_20261202")
    ap.add_argument("--w-e2e", type=float, default=0.30)
    ap.add_argument("--w-tc", type=float, default=0.15)
    ap.add_argument("--w-fwd40", type=float, default=0.30)
    ap.add_argument("--e2e-tta-mode", choices=("fast_v1", "prod_v1"), default="fast_v1")
    ap.add_argument("--e2e-max-candidates", type=int, default=96)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("eval_v105_super_consensus.py requires CUDA")
    device = torch.device("cuda")
    workers = compile_cache.pool_size(args.workers)
    args.out.mkdir(parents=True, exist_ok=True)

    ortho_cfg = OrthogonalPhysicsConfig(
        enabled=True,
        w_e2e=float(args.w_e2e),
        w_tc=float(args.w_tc),
        w_fwd40=float(args.w_fwd40),
        alpha_bilat=1.0,
        e2e_tta_mode=str(args.e2e_tta_mode),
        e2e_max_candidates=int(args.e2e_max_candidates),
    )
    ortho_ckpts = OrthogonalPhysicsCheckpoints.from_package_v7(args.package_v7)

    # 1. H1 (154q, Zero-CE, 100.0% of 14,784 rows, Flash-only RAG + max_scans=16 matching v10-rc2-c1gate!)
    h1_panel = load_h1_panel(args.data_root, include_archived_plugins=False)
    h1_slate = pl.read_parquet(check_unsealed(args.rc2_eval_dir / "h1/scored_slate.parquet"))
    h1_pm = _load_per_model_npz(args.rc2_eval_dir / "h1/per_model.npz")
    h1_pack_dir = check_unsealed(args.data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
    h1_q = pl.read_parquet(h1_pack_dir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    h1_ortho, h1_tel = _score_panel_ortho_live(
        panel_name="h1_cap16",
        slate_df=h1_slate,
        pack_queries=h1_q,
        spectra_dir=h1_pack_dir / "spectra",
        query_store_dir=args.data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        ortho_cfg=ortho_cfg,
        ortho_ckpts=ortho_ckpts,
        device=device,
        workers=workers,
        out_dir=args.out / "h1",
        reference_root=args.data_root / "tmp/lead/h1e2e/run/tree/data/corpus",
        hybrid_hits=args.data_root / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
        hybrid_queries=h1_pack_dir / "queries.parquet",
        resume=args.resume,
    )

    # 2. NP500 (500q, strictly V4-embargoed, 100.0% of 48,000 rows, Flash-only RAG + max_scans=16)
    np_panel = load_np500_panel(args.data_root, include_archived_plugins=False)
    np_slate = pl.read_parquet(check_unsealed(args.rc2_eval_dir / "np500/scored_slate.parquet"))
    np_pm = _load_per_model_npz(args.rc2_eval_dir / "np500/per_model.npz")
    np_tdir = check_unsealed(args.data_root / "tmp/verifier_20261122/np500/table")
    np_q = pl.read_parquet(np_tdir / "queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    np_truth_keys = set(np_panel.owners["truth_key"].to_list())
    v4_hits_p, v4_excl, v4_stats = _build_v4_clean_np500_hits(
        args.data_root, np_truth_keys, args.out / "np500/np500_v4_clean_hits.parquet"
    )
    print(f"[NP500][V4-CLEAN] {json.dumps(v4_stats)}", flush=True)
    np_ortho, np_tel = _score_panel_ortho_live(
        panel_name="np500",
        slate_df=np_slate,
        pack_queries=np_q,
        spectra_dir=np_tdir / "spectra",
        query_store_dir=args.data_root / "bench/np-series/input-v1/input/spectra_store",
        ortho_cfg=ortho_cfg,
        ortho_ckpts=ortho_ckpts,
        device=device,
        workers=workers,
        out_dir=args.out / "np500",
        reference_root=args.data_root / "library",
        hybrid_hits=v4_hits_p,
        hybrid_queries=np_tdir / "queries.parquet",
        rag_exclude_keys=v4_excl,
        resume=args.resume,
    )

    # 3. SwapGuard (NP500-k64 table + table_perm, 24,787 rows each, pure-physics norag!)
    sg_arch = check_unsealed(args.data_root / "tmp/verifier_20261122/np500")
    sg_rows_sm = (
        pl.read_parquet(sg_arch / "rows.parquet", columns=["qid", "ik14", "smiles", "formula"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .unique(["qid", "ik14"], keep="first")
    )
    sg_ortho: dict[str, pl.DataFrame] = {}
    sg_tel: dict[str, dict] = {}
    sg_base: dict[str, pl.DataFrame] = {}
    sg_pm: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for split_name in ("table", "table_perm"):
        df_s = pl.read_parquet(check_unsealed(args.rc2_eval_dir / f"swapguard/np500_{split_name}_k64.parquet"))
        sg_base[split_name] = df_s
        sg_pm[split_name] = _load_per_model_npz(args.rc2_eval_dir / f"swapguard/per_model_{split_name}.npz")
        enriched_s = df_s.join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
        if enriched_s["smiles"].is_null().any():
            raise RuntimeError(f"SwapGuard {split_name}: missing SMILES on {int(enriched_s['smiles'].is_null().sum())} rows")
        tdir_s = sg_arch / split_name
        q_s = pl.read_parquet(tdir_s / "queries.parquet", columns=["qid", "spectra"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        odf_s, otel_s = _score_panel_ortho_live(
            panel_name=f"sg_{split_name}",
            slate_df=enriched_s,
            pack_queries=q_s,
            spectra_dir=tdir_s / "spectra",
            query_store_dir=args.data_root / "bench/np-series/input-v1/input/spectra_store",
            ortho_cfg=ortho_cfg,
            ortho_ckpts=ortho_ckpts,
            device=device,
            workers=workers,
            out_dir=args.out / "swapguard",
            reference_root=None,  # Pure-physics norag for SwapGuard!
            resume=args.resume,
        )
        sg_ortho[split_name] = odf_s
        sg_tel[split_name] = otel_s

    # 4. Full Post-Hoc Analysis (H1, NP500, SwapGuard, 5k paired family-cluster bootstrap)
    h1_res = _eval_panel_consensus(
        panel_name="h1",
        scored_slate=h1_slate,
        ortho_df=h1_ortho,
        per_model=h1_pm,
        owners=h1_panel.owners,
        ortho_cfg=ortho_cfg,
        workers=workers,
        draws=args.draws,
    )
    np_res = _eval_panel_consensus(
        panel_name="np500",
        scored_slate=np_slate,
        ortho_df=np_ortho,
        per_model=np_pm,
        owners=np_panel.owners,
        ortho_cfg=ortho_cfg,
        workers=workers,
        draws=args.draws,
    )

    # SwapGuard standalone engines + all 4 arms solo vs v10.5
    rt_full = sg_base["table"].with_columns(
        [sg_ortho["table"][c] for c in sg_ortho["table"].columns if c.startswith("phys_")]
    )
    pm_full = sg_base["table_perm"].with_columns(
        [sg_ortho["table_perm"][c] for c in sg_ortho["table_perm"].columns if c.startswith("phys_")]
    )
    sg_res: dict[str, dict] = {"standalone_engines": {}, "arms": {}}
    for col in ("phys_e2e_tta", "phys_tc_tta_norag", "phys_fwd40_bilat"):
        sg_res["standalone_engines"][col] = _compute_swapguard_metrics(rt_full, pm_full, col)
        print(f"[SwapGuard][standalone:{col}] {json.dumps(sg_res['standalone_engines'][col])}", flush=True)

    rt_q = rt_full["qid"].to_numpy()
    pm_q = pm_full["qid"].to_numpy()
    for arm_name, models in TARGET_ARMS:
        _, rt_nr, _, _ = combine_specuni_ensemble(
            [sg_pm["table"][m]["rag"] for m in models],
            [sg_pm["table"][m]["norag"] for m in models],
            [sg_pm["table"][m]["fwd"] for m in models],
            [sg_pm["table"][m]["p_absent"] for m in models],
            rt_q,
        )
        _, pm_nr, _, _ = combine_specuni_ensemble(
            [sg_pm["table_perm"][m]["rag"] for m in models],
            [sg_pm["table_perm"][m]["norag"] for m in models],
            [sg_pm["table_perm"][m]["fwd"] for m in models],
            [sg_pm["table_perm"][m]["p_absent"] for m in models],
            pm_q,
        )
        rt_a = rt_full.with_columns(pl.Series("specuni_norag", rt_nr))
        pm_a = pm_full.with_columns(pl.Series("specuni_norag", pm_nr))
        solo_sg = _compute_swapguard_metrics(rt_a, pm_a, "specuni_norag")

        rt_c, _ = fuse_orthogonal_physics_consensus(rt_a, ortho_cfg, specuni_col="specuni_norag", group=("qid",))
        pm_c, _ = fuse_orthogonal_physics_consensus(pm_a, ortho_cfg, specuni_col="specuni_norag", group=("qid",))
        v105_sg = _compute_swapguard_metrics(rt_c, pm_c, "phys_consensus")
        cfg_2e = replace(ortho_cfg, w_fwd40=0.0)
        rt_2e, _ = fuse_orthogonal_physics_consensus(rt_a, cfg_2e, specuni_col="specuni_norag", group=("qid",))
        pm_2e, _ = fuse_orthogonal_physics_consensus(pm_a, cfg_2e, specuni_col="specuni_norag", group=("qid",))
        v105_2e_sg = _compute_swapguard_metrics(rt_2e, pm_2e, "phys_consensus")
        sg_res["arms"][arm_name] = {
            "solo": solo_sg,
            "v105": v105_sg,
            "v105_2eng_e2e_tc": v105_2e_sg,
            "delta_right": round(v105_sg["right"] - solo_sg["right"], 5),
            "delta_right_2eng": round(v105_2e_sg["right"] - solo_sg["right"], 5),
        }
        print(
            f"[SwapGuard][{arm_name}] solo={solo_sg['right']:.5f}/{solo_sg['perm']:.5f}/rho={solo_sg['median_rho']:.4f} "
            f"-> v10.5(3e)={v105_sg['right']:.5f}/{v105_sg['perm']:.5f}/rho={v105_sg['median_rho']:.4f} "
            f"(d={v105_sg['right'] - solo_sg['right']:+.5f}, PASS={v105_sg['gate_pass']}) "
            f"| 2e={v105_2e_sg['right']:.5f}/{v105_2e_sg['perm']:.5f}/rho={v105_2e_sg['median_rho']:.4f} "
            f"(d={v105_2e_sg['right'] - solo_sg['right']:+.5f}, PASS={v105_2e_sg['gate_pass']})",
            flush=True,
        )

    # Projected Kaggle 2xT4 400q extra wall time from NP500 500q (uncontended reference) & H1 154q
    np_eng = np_tel["ortho"]["engines"]
    h1_eng = h1_tel["ortho"]["engines"]
    proj_2xt4 = {
        "from_np500_500q": {
            "total_ortho_min": _proj_2xt4_400q_min(float(np_tel["ortho"]["wall_s"]), 500),
            "e2e_tta_min": _proj_2xt4_400q_min(float(np_eng["e2e_tta"]["wall_s"]), 500),
            "tc_norag_min": _proj_2xt4_400q_min(float(np_eng["treecross_tta_norag"]["wall_s"]), 500),
            "fwd40_bilat_min": _proj_2xt4_400q_min(float(np_eng["forward_v4_0_tta_bilat"]["wall_s"]), 500),
            "fp_sidecar_min": _proj_2xt4_400q_min(float(np_tel["ortho"]["fp_sidecar_s"]), 500),
            "peak_vram_gib": float(np_tel["ortho"]["peak_vram_gib"]),
        },
        "from_h1_154q": {
            "total_ortho_min": _proj_2xt4_400q_min(float(h1_tel["ortho"]["wall_s"]), 154),
            "e2e_tta_min": _proj_2xt4_400q_min(float(h1_eng["e2e_tta"]["wall_s"]), 154),
            "tc_norag_min": _proj_2xt4_400q_min(float(h1_eng["treecross_tta_norag"]["wall_s"]), 154),
            "fwd40_bilat_min": _proj_2xt4_400q_min(float(h1_eng["forward_v4_0_tta_bilat"]["wall_s"]), 154),
            "peak_vram_gib": float(h1_tel["ortho"]["peak_vram_gib"]),
        },
    }

    proc_u = usage.process()
    report = {
        "format": "casmi-v105-super-consensus-eval-v1",
        "ortho_cfg": ortho_cfg.to_dict(),
        "v4_np500_stats": v4_stats,
        "telemetry": {"h1": h1_tel, "np500": np_tel, "swapguard": sg_tel},
        "proj_2xt4_400q": proj_2xt4,
        "h1": h1_res,
        "np500": np_res,
        "swapguard": sg_res,
        "process_usage": proc_u,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    rep_p = args.out / "v105_super_consensus_report.json"
    rep_p.write_text(json.dumps(report, indent=2))
    print(f"[DONE] Report written to {rep_p} in {report['wall_s']}s; peak_vram(NP500)={proj_2xt4['from_np500_500q']['peak_vram_gib']}G; proj_2xT4_extra={proj_2xt4['from_np500_500q']['total_ortho_min']}m", flush=True)


if __name__ == "__main__":
    main()
