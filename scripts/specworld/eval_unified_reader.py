"""Full standalone & fusion benchmark for SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter.

Subcommands:
  score    : GPU (`mlq --priority 2` + `gpuscope`): FP16 (`<= 8 GiB` VRAM, 0 NaNs) scoring on:
               - W1 K=96 (2,735q, branch-ON & branch-OFF)
               - H1 (154q, 0%-CE, branch-ON, branch-OFF, & crossed-instrument QTOF intervention)
               - NP500 (500q, branch-ON, branch-OFF, & crossed-instrument Orbitrap/timsTOF interventions)
               - Live SwapGuard NP500-k64 right + perm (branch-ON & branch-OFF)
  evaluate : CPU (`cpujob`): exact standalone + paired-CI + SwapGuard + crossed-instrument +
             rearrangement branch-masked ablation + head-to-head vs Fwd5-LCE, E2E-v2, TreeCross-v3,
             SpecUni-NoRAG, v13 PurePhys_NR, and v13_hyb_ep1 (both standalone AND OOF-fused).

STRICT COMPLIANCE: ZERO sealed H2 access (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.unified_serve import (  # noqa: E402
    load_unified_reader_checkpoint,
    score_unified_reader_slate,
)
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    compute_board_w1_weights,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    IsoDiffArbitrationConfig,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
    extract_query_acquisition_features,
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    paired_family_bootstrap,
    resolve_metric_keys,
)
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    pack_v10_native_candidates,
    select_v10_native_slate,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    _build_truth_mask,
    _load_np500_strata,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _np500_strata_mrr,
    _splice_e2e_stepped,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _exact_k96_w1_plugins,
    _forensic_slice_scores,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    ENGINES_4,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
)
from scripts.v13_gate.fit_eval_v13_tc42_bundle import (  # noqa: E402
    GRID_STD,
    WEIGHTS_W10,
    _fit_ck_oof_and_full,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import FWD6B_DIR  # noqa: E402
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)

E2E_STEP_DIR = check_unsealed(DATA / "tmp/v12_grand_20261204/e2ev2_stepped")


def _resolve_df_metric_key(
    df: pl.DataFrame,
    km: dict[str, str],
    *,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Attach canonical tautomer-aware `metric_key` resolved from `smiles` (fallback `ik14`)."""
    if "smiles" in df.columns:
        sm_list = df["smiles"].drop_nulls().unique().to_list()
        km = resolve_metric_keys(sm_list, km, workers=workers)
        mk_series = [
            km.get(s, "") if isinstance(s, str) and s else ""
            for s in df["smiles"].to_list()
        ]
        out = df.with_columns(pl.Series("__mk_smi", mk_series, dtype=pl.String)).with_columns(
            pl.when(pl.col("__mk_smi").is_not_null() & (pl.col("__mk_smi") != "") & (~pl.col("__mk_smi").str.starts_with("~")))
            .then(pl.col("__mk_smi"))
            .otherwise(pl.col("ik14").cast(pl.String))
            .alias("metric_key")
        ).drop("__mk_smi")
        return out, km
    if "metric_key" in df.columns:
        return df.with_columns(pl.col("metric_key").cast(pl.String)), km
    return df.with_columns(pl.col("ik14").cast(pl.String).alias("metric_key")), km


def _score_panel_pack(
    model,
    pack_dir: Path,
    out_path: Path,
    *,
    device: torch.device,
    batch_queries: int,
    max_instances_per_batch: int = 1024,
    rearrangement_branch: bool,
    override_domain_id: int | None = None,
    zero_ce: bool = False,
    roster_parquet: Path | None = None,
    km: dict[str, str] | None = None,
    workers: int = 2,
) -> dict:
    t0 = time.monotonic()
    km_use = {} if km is None else km
    if roster_parquet is not None:
        mat_slate = pl.read_parquet(check_unsealed(roster_parquet))
    else:
        mat_slate = pl.read_parquet(check_unsealed(pack_dir / "mat_slate.parquet"))
    n_raw = mat_slate.height
    if "metric_key" not in mat_slate.columns:
        mat_slate, _ = _resolve_df_metric_key(mat_slate, km_use, workers=workers)
    # Deduplicate strictly by canonical (qid, metric_key) BEFORE candidate attention & softmax!
    mat_slate = mat_slate.unique(["qid", "metric_key"], keep="first", maintain_order=True)
    n_dedup = mat_slate.height

    q_sub = pl.read_parquet(check_unsealed(pack_dir / "queries.parquet"))
    mol_store = PackedStore(check_unsealed(pack_dir / "packed"), sort_formulas=True)
    spectra = PackedSpectra.load(check_unsealed(pack_dir / "spectra"))

    df, stats = score_unified_reader_slate(
        model,
        mat_slate,
        q_sub,
        mol_store,
        spectra,
        device=device,
        batch_queries=batch_queries,
        max_instances_per_batch=max_instances_per_batch,
        max_scans=16,
        max_peaks_per_scan=128,
        max_bag_peaks=384,
        fp16=True,
        rearrangement_branch=rearrangement_branch,
        override_domain_id=override_domain_id,
        zero_ce=zero_ce,
        key_col="metric_key",
        row_col="row",
        formula_col="formula",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    wall = round(time.monotonic() - t0, 2)
    stats["n_raw_rows"] = int(n_raw)
    stats["n_dedup_metric_keys"] = int(n_dedup)
    stats["n_tautomer_merges"] = int(n_raw - n_dedup)
    stats["wall_s"] = wall
    stats["proj_2xt4_400q_min"] = round((wall / max(1, stats["n_queries"])) * 400.0 * 2.0 / 60.0, 2)
    return stats


def _score_swapguard_table(
    model,
    table_dir: Path,
    k64_path: Path,
    out_path: Path,
    *,
    device: torch.device,
    batch_queries: int,
    max_instances_per_batch: int = 1024,
    rearrangement_branch: bool,
    override_domain_id: int | None = None,
    zero_ce: bool = False,
) -> dict:
    t0 = time.monotonic()
    tbl = pl.read_parquet(check_unsealed(table_dir / "table.parquet"))
    k64 = pl.read_parquet(check_unsealed(k64_path))
    q_sub = pl.read_parquet(check_unsealed(table_dir / "queries.parquet"))
    mol_store = PackedStore(check_unsealed(table_dir / "packed"), sort_formulas=True)
    spectra = PackedSpectra.load(check_unsealed(table_dir / "spectra"))

    # Align k64 keys onto table rows (exact row + formula from table.parquet)
    key_cols = [pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)]
    if "is_true" in k64.columns:
        key_cols.append(pl.col("is_true"))
    tbl_sub = tbl.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("row").cast(pl.Int64),
        pl.col("formula").cast(pl.String) if "formula" in tbl.columns else pl.lit("").alias("formula"),
    ).unique(["qid", "ik14"], keep="first")
    slate = k64.select(key_cols).unique(["qid", "ik14"], keep="first", maintain_order=True).join(
        tbl_sub, on=["qid", "ik14"], how="left", maintain_order="left"
    )
    df, stats = score_unified_reader_slate(
        model,
        slate,
        q_sub,
        mol_store,
        spectra,
        device=device,
        batch_queries=batch_queries,
        max_instances_per_batch=max_instances_per_batch,
        max_scans=16,
        max_peaks_per_scan=128,
        max_bag_peaks=384,
        fp16=True,
        rearrangement_branch=rearrangement_branch,
        override_domain_id=override_domain_id,
        zero_ce=zero_ce,
        key_col="ik14",
        row_col="row",
        formula_col="formula",
    )
    df = df.rename({"metric_key": "ik14"})
    if "is_true" in k64.columns:
        df = df.join(
            k64.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "is_true").unique(["qid", "ik14"], keep="first"),
            on=["qid", "ik14"],
            how="left",
            maintain_order="left",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    stats["wall_s"] = round(time.monotonic() - t0, 2)
    return stats


def _prep_one_eval_pack(
    pdir: Path,
    slate: pl.DataFrame,
    q_sub: pl.DataFrame,
    spec_src: Path,
    workers: int,
) -> dict:
    t0 = time.monotonic()
    pdir.mkdir(parents=True, exist_ok=True)
    sl = _fill_missing_formulas_by_smiles(slate)
    sl = sl.filter(
        pl.col("smiles").is_not_null()
        & (pl.col("smiles").str.len_chars() > 0)
        & pl.col("formula").is_not_null()
        & (pl.col("formula").str.len_chars() > 0)
    )
    packed_dir = pdir / "packed"
    mat_slate, pack_stats = pack_v10_native_candidates(sl, packed_dir, workers=workers)
    mat_slate.write_parquet(pdir / "mat_slate.parquet")
    q_sub.write_parquet(pdir / "queries.parquet")
    spec_dst = pdir / "spectra"
    if spec_dst.is_symlink() or spec_dst.exists():
        spec_dst.unlink()
    spec_dst.symlink_to(check_unsealed(spec_src).resolve())
    return {
        "rows": int(mat_slate.height),
        "queries": int(q_sub["qid"].n_unique()),
        "pack_stats": pack_stats,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def cmd_prep_eval(args: argparse.Namespace) -> None:
    """Build self-owned permanent eval packs (W1 K=96, H1, NP500) directly from casmi.cache MolStore."""
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.workers, compile_cache.grant()))
    meta: dict[str, dict] = {}

    # 1. H1 (154q)
    print("[prep-eval 1/3] Packing H1 (154q)...", flush=True)
    h1_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_h1/h1/scored_slate.parquet"))
    h1_qdf = (
        pl.read_parquet(
            check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        )
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(h1_slate["qid"].unique().implode()))
        .sort("qid")
    )
    meta["h1"] = _prep_one_eval_pack(
        out_dir / "h1",
        h1_slate,
        h1_qdf,
        DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/spectra",
        workers,
    )
    print(f"  [h1] {json.dumps(meta['h1'])}", flush=True)

    # 2. NP500 (500q)
    print("[prep-eval 2/3] Packing NP500 (500q)...", flush=True)
    np_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_np500/np500/scored_slate.parquet"))
    np_qdf = (
        pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
            columns=["qid", "spectra"],
        )
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(np_slate["qid"].unique().implode()))
        .sort("qid")
    )
    meta["np500"] = _prep_one_eval_pack(
        out_dir / "np500",
        np_slate,
        np_qdf,
        DATA / "tmp/verifier_20261122/np500/table/spectra",
        workers,
    )
    print(f"  [np500] {json.dumps(meta['np500'])}", flush=True)

    # 3. W1 K=96 (2,735q)
    print("[prep-eval 3/3] Packing W1 K=96 (2,735q)...", flush=True)
    w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
    w1_qdf = (
        pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"])
        .with_columns(pl.col("qid").cast(pl.Int64))
        .filter(pl.col("qid").is_in(w1.owners["qid"].cast(pl.Int64).implode()))
        .sort("qid")
    )
    w1_slate, _ = select_v10_native_slate(
        w1.slots, k=96, k_member=64, k_edit=16, k_written=16, workers=workers, keep_s2=True
    )
    meta["w1_k96"] = _prep_one_eval_pack(
        out_dir / "w1_k96",
        w1_slate,
        w1_qdf,
        DATA / "tmp/iso_unified_20261124/w1-packed/spectra",
        workers,
    )
    print(f"  [w1_k96] {json.dumps(meta['w1_k96'])}", flush=True)
    (out_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[PREP-EVAL DONE] {out_dir}", flush=True)


def cmd_score(args: argparse.Namespace) -> None:
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir: Path = args.pack_dir.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = check_unsealed(args.ckpt.resolve())

    with Scope() as scope:
        t0 = time.monotonic()
        model, payload = load_unified_reader_checkpoint(ckpt, device=device, use_ema=True)
        print(f"[score] loaded {ckpt} (use_ema=True) on {device}", flush=True)
        stats: dict[str, dict] = {}
        km_cache: dict[str, str] = {}

        primary_rearr = not bool(args.rearr_off_only)
        branch_list = (("rearr_off", False),) if args.rearr_off_only else (("rearr_on", True), ("rearr_off", False))

        # 1. SwapGuard NP500-k64 (right + perm)
        sg_r_dir = check_unsealed(DATA / "tmp/verifier_20261122/np500/table")
        sg_p_dir = check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm")
        sg_r_k64 = check_unsealed(V11_CACHE / "su3m_sg/swapguard/np500_table_k64.parquet")
        sg_p_k64 = check_unsealed(V11_CACHE / "su3m_sg/swapguard/np500_table_perm_k64.parquet")

        for tag, r_on in branch_list:
            for split, tdir, k64p in (("sg_right", sg_r_dir, sg_r_k64), ("sg_perm", sg_p_dir, sg_p_k64)):
                key = f"{split}_{tag}"
                p = out_dir / f"{key}.parquet"
                if args.skip_existing and p.exists():
                    stats[key] = {"skipped_existing": True}
                    continue
                stats[key] = _score_swapguard_table(
                    model, tdir, k64p, p, device=device, batch_queries=args.batch_queries,
                    max_instances_per_batch=args.max_instances, rearrangement_branch=r_on
                )
                print(f"[{key}] {json.dumps(stats[key])}", flush=True)

        # 2. H1 (154q, 0%-CE): primary branch, optional branch-OFF, & crossed-instrument QTOF intervention
        h1_runs = [(f"h1_{t}", r, None) for t, r in branch_list] + [("h1_xdom_qtof", primary_rearr, DOMAIN_INDEX["qtof"])]
        for tag, r_on, dom_ov in h1_runs:
            p = out_dir / f"{tag}.parquet"
            if args.skip_existing and p.exists():
                stats[tag] = {"skipped_existing": True}
                continue
            stats[tag] = _score_panel_pack(
                model,
                pack_dir / "h1",
                p,
                device=device,
                batch_queries=args.batch_queries,
                max_instances_per_batch=args.max_instances,
                rearrangement_branch=r_on,
                override_domain_id=dom_ov,
                km=km_cache,
            )
            print(f"[{tag}] {json.dumps(stats[tag])}", flush=True)

        # 3. NP500 (500q, QTOF): primary branch, optional branch-OFF, zero-CE, & crossed-instrument Orbitrap/timsTOF
        np_runs = [(f"np500_{t}", r, None, False) for t, r in branch_list] + [
            ("np500_zeroce", primary_rearr, None, True),
            ("np500_xdom_orbitrap", primary_rearr, DOMAIN_INDEX["orbitrap"], False),
            ("np500_xdom_timstof", primary_rearr, DOMAIN_INDEX["timstof"], False),
        ]
        for tag, r_on, dom_ov, zce in np_runs:
            p = out_dir / f"{tag}.parquet"
            if args.skip_existing and p.exists():
                stats[tag] = {"skipped_existing": True}
                continue
            stats[tag] = _score_panel_pack(
                model,
                pack_dir / "np500",
                p,
                device=device,
                batch_queries=args.batch_queries,
                max_instances_per_batch=args.max_instances,
                rearrangement_branch=r_on,
                override_domain_id=dom_ov,
                zero_ce=zce,
                km=km_cache,
            )
            print(f"[{tag}] {json.dumps(stats[tag])}", flush=True)

        # 4. W1 K=96 (2,735q)
        for tag, r_on in [(f"w1_k96_{t}", r) for t, r in branch_list]:
            p = out_dir / f"{tag}.parquet"
            if args.skip_existing and p.exists():
                stats[tag] = {"skipped_existing": True}
                continue
            stats[tag] = _score_panel_pack(
                model,
                pack_dir / "w1_k96",
                p,
                device=device,
                batch_queries=args.batch_queries,
                max_instances_per_batch=args.max_instances,
                rearrangement_branch=r_on,
                km=km_cache,
            )
            print(f"[{tag}] {json.dumps(stats[tag])}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 5. Optional Admission Rosters: Top-16 vs Additive-Union (Top-16 base + Top-4 NoRAG-Phys + Top-2 Writers)
        if args.rosters_dir is not None and args.rosters_dir.exists():
            for panel_tag, pdir_name in (("w1", "w1_k96"), ("h1", "h1"), ("np500", "np500")):
                for r_tag in ("top16", "addunion"):
                    rp = args.rosters_dir / f"{panel_tag}_{r_tag}.parquet"
                    if not rp.exists():
                        continue
                    key = f"{panel_tag}_roster_{r_tag}"
                    p = out_dir / f"{key}.parquet"
                    stats[key] = _score_panel_pack(
                        model,
                        pack_dir / pdir_name,
                        p,
                        device=device,
                        batch_queries=max(args.batch_queries, 4),
                        max_instances_per_batch=args.max_instances,
                        rearrangement_branch=primary_rearr,
                        roster_parquet=rp,
                        km=km_cache,
                    )
                    print(f"[{key}] {json.dumps(stats[key])}", flush=True)

        peak_vram = max((float(v.get("peak_vram_gib", 0.0)) for v in stats.values()), default=0.0)
        summary = {
            "ckpt": str(ckpt),
            "ckpt_meta": payload.get("meta", {}),
            "total_wall_s": round(time.monotonic() - t0, 2),
            "max_fp16_vram_gib": peak_vram,
            "vram_le_8gib_pass": bool(peak_vram <= 8.0),
            "panels": stats,
            "usage": scope.report(),
        }
        (out_dir / "score_telemetry.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[SCORE DONE] wall={summary['total_wall_s']}s max_fp16_vram={peak_vram}G", flush=True)


def _sg_metrics(df_r: pl.DataFrame, df_p: pl.DataFrame, col: str) -> dict:
    rr_r = float(mrr25_denom(df_r, "qid", "is_true", col, 500))
    rr_p = float(mrr25_denom(df_p, "qid", "is_true", col, 500))
    rhos: list[float] = []
    z_perm_trues: list[float] = []
    for (q,), gr in df_r.group_by("qid", maintain_order=True):
        gp = df_p.filter(pl.col("qid") == q)
        j = gr.select("ik14", pl.col(col).alias("r")).join(gp.select("ik14", pl.col(col).alias("p")), on="ik14")
        if j.height >= 3:
            ra = j["r"].to_numpy().astype(np.float64)
            pa = j["p"].to_numpy().astype(np.float64)
            ok = np.isfinite(ra) & np.isfinite(pa)
            if int(ok.sum()) >= 3 and np.std(ra[ok]) > 1e-12 and np.std(pa[ok]) > 1e-12:
                val = spearmanr(ra[ok], pa[ok]).statistic
                if np.isfinite(val):
                    rhos.append(float(val))
        # Compute z_perm_true: within-query z-score of the true candidate under permuted spectra
        if "is_true" in gp.columns and gp.height >= 2:
            pv = gp[col].to_numpy().astype(np.float64)
            tv = gp["is_true"].to_numpy().astype(bool)
            ok_p = np.isfinite(pv)
            if int(ok_p.sum()) >= 2 and bool((tv & ok_p).any()):
                sd_p = float(np.std(pv[ok_p]))
                if sd_p > 1e-12:
                    mu_p = float(np.mean(pv[ok_p]))
                    z_perm_trues.append(float(np.mean((pv[tv & ok_p] - mu_p) / sd_p)))
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    z_perm_true = float(np.mean(z_perm_trues)) if z_perm_trues else float("nan")
    return {
        "right": round(rr_r, 5),
        "perm": round(rr_p, 5),
        "med_rho": round(med_rho, 4),
        "z_perm_true": round(z_perm_true, 5),
        "pass": bool(rr_p <= 0.100 and med_rho <= 0.250),
    }


def _standalone_rr(df: pl.DataFrame, owners: pl.DataFrame, col: str, km: dict[str, str], workers: int):
    sc = df[col].fill_null(-1e9).to_numpy().astype(np.float64)
    sc = np.where(np.isfinite(sc), sc, -1e9)
    top25, km = issue_top25_from_scores(df, sc, km, workers=workers)
    rr, _, km = eval_issued_rr(top25, owners, km, workers=workers)
    return rr, km


def _attach_ura_scores(base_df: pl.DataFrame, pq_path: Path, prefix: str) -> pl.DataFrame:
    src = pl.read_parquet(check_unsealed(pq_path))
    cols = ["likelihood_score", "arbiter_logit", "p_outside_db", "p_outside_absent", "observed_support", "rearr_delta", "rearr_share"]
    join_key = "metric_key" if ("metric_key" in src.columns and "metric_key" in base_df.columns) else "ik14"
    keep = [pl.col("qid").cast(pl.Int64), pl.col(join_key).cast(pl.String)] + [
        pl.col(c).cast(pl.Float64).alias(f"{prefix}_{c}") for c in cols if c in src.columns
    ]
    sub = src.select(keep).unique(["qid", join_key], keep="first")
    return base_df.join(sub, on=["qid", join_key], how="left", maintain_order="left")


def _outside_ce_toggle_stats(native_pq: Path, zeroce_pq: Path) -> dict:
    """Measure exact per-query movement of BOTH p_outside_db & p_outside_absent under CE -> NaN."""
    dn = pl.read_parquet(check_unsealed(native_pq)).group_by("qid").agg(
        pl.col("p_outside_db").first().alias("db_nat"),
        pl.col("p_outside_absent").first().alias("abs_nat"),
    )
    dz = pl.read_parquet(check_unsealed(zeroce_pq)).group_by("qid").agg(
        pl.col("p_outside_db").first().alias("db_zce"),
        pl.col("p_outside_absent").first().alias("abs_zce"),
    )
    j = dn.join(dz, on="qid", how="inner")
    out: dict[str, object] = {"n_queries": int(j.height)}
    for name, c_nat, c_zce in (
        ("p_outside_db", "db_nat", "db_zce"),
        ("p_outside_absent", "abs_nat", "abs_zce"),
    ):
        a = j[c_nat].to_numpy().astype(np.float64)
        b = j[c_zce].to_numpy().astype(np.float64)
        d = b - a
        ad = np.abs(d)
        out[name] = {
            "mean_native": round(float(np.mean(a)), 6),
            "mean_zeroce": round(float(np.mean(b)), 6),
            "mean_signed_delta": round(float(np.mean(d)), 6),
            "mean_abs_delta": round(float(np.mean(ad)), 6),
            "p95_abs_delta": round(float(np.percentile(ad, 95)), 6),
            "max_abs_delta": round(float(np.max(ad)), 6),
        }
    return out


def _select_rosters_for_panel(
    c_df: pl.DataFrame,
    base_scores: np.ndarray,
    phys_scores: np.ndarray,
    mat_slate: pl.DataFrame,
    km: dict[str, str],
    workers: int,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str]]:
    """Build exact canonical-metric_key Top-16 and Additive-Union (Top-16 base + Top-4 NoRAG-Phys + Top-2 Writers)."""
    ms, km = _resolve_df_metric_key(mat_slate, km, workers=workers)
    ms_u = ms.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("metric_key").cast(pl.String),
        pl.col("row").cast(pl.Int64),
        pl.col("formula").cast(pl.String),
    ).unique(["qid", "metric_key"], keep="first")

    work = c_df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("metric_key").cast(pl.String),
        (pl.col("written").fill_null(False).cast(pl.Boolean) if "written" in c_df.columns else pl.lit(False)).alias("is_written"),
    ).with_columns(
        pl.Series("__base", np.asarray(base_scores, dtype=np.float64)),
        pl.Series("__phys", np.asarray(phys_scores, dtype=np.float64)),
    ).join(ms_u, on=["qid", "metric_key"], how="inner")

    work = work.with_columns(
        pl.col("__base").rank("ordinal", descending=True).over("qid").alias("__r_base"),
        pl.col("__phys").rank("ordinal", descending=True).over("qid").alias("__r_phys"),
        pl.when(pl.col("is_written")).then(pl.col("__phys")).otherwise(-1e12).rank("ordinal", descending=True).over("qid").alias("__r_writ"),
    )
    top16 = work.filter(pl.col("__r_base") <= 16).select("qid", "metric_key", "row", "formula")
    addunion = work.filter(
        (pl.col("__r_base") <= 16)
        | (pl.col("__r_phys") <= 4)
        | (pl.col("is_written") & (pl.col("__r_writ") <= 2))
    ).select("qid", "metric_key", "row", "formula")
    return top16, addunion, km


def cmd_rosters(args: argparse.Namespace) -> None:
    """Build exact canonical-metric_key Top-16 and Additive-Union (Top-16 base + Top-4 NoRAG-Phys + Top-2 Writers) rosters."""
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir: Path = args.pack_dir.resolve()
    workers = max(1, min(args.workers, compile_cache.grant()))
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
    h1_base = load_h1_panel(DATA, include_archived_plugins=False)
    np_base = load_np500_panel(DATA, include_archived_plugins=False)
    w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

    w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
    np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
    h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
    np_acq = extract_query_acquisition_features(np_qdf, np_st)
    w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
    h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
    np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

    w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
    h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
    np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
    su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
    su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
    su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)

    w1_df = _attach_fwd5_lce(
        _attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1),
        V12_CACHE / "fwd5_lce_w1_k96.parquet",
    ).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
    w1_df, _ = _splice_e2e_stepped(w1_df, E2E_STEP_DIR / "e2ev2_step_w1_k96.parquet")
    h1_df = _attach_fwd5_lce(
        _attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1),
        V12_CACHE / "fwd5_lce_h1.parquet",
    ).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
    np_df = _attach_fwd5_lce(
        _attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np),
        V12_CACHE / "fwd5_lce_np500.parquet",
    ).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))

    km: dict[str, str] = {}
    w1_c, km = dedupe_to_common_keys(w1_df, km, workers=workers)
    h1_c, km = dedupe_to_common_keys(h1_df, km, workers=workers)
    np_c, km = dedupe_to_common_keys(np_df, km, workers=workers)
    w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, workers)
    row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)
    v12_bnd, v12_lps, _, _ = _fit_ck_oof_and_full(
        w1_c, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
        h1_c, h1_qmeta, np_c, np_qmeta, sf_w, proto, bcfg,
        engine_cols=ENGINES_4, weights=WEIGHTS_W10, version="v12-grand-roster",
    )

    stats = {}
    for tag, pdir_name, c_df, lp_key in (
        ("w1", "w1_k96", w1_c, "w1"),
        ("h1", "h1", h1_c, "h1"),
        ("np500", "np500", np_c, "np500"),
    ):
        ms = pl.read_parquet(check_unsealed(pack_dir / pdir_name / "mat_slate.parquet"))
        phys_sc = v12_bnd.pure_physics.score(c_df)
        t16, au, km = _select_rosters_for_panel(c_df, v12_lps[lp_key], phys_sc, ms, km, workers)
        t16.write_parquet(out_dir / f"{tag}_top16.parquet")
        au.write_parquet(out_dir / f"{tag}_addunion.parquet")
        stats[tag] = {
            "top16_rows": int(t16.height),
            "top16_mean_k": round(float(t16.height / max(1, t16["qid"].n_unique())), 2),
            "addunion_rows": int(au.height),
            "addunion_mean_k": round(float(au.height / max(1, au["qid"].n_unique())), 2),
        }
    (out_dir / "roster_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[ROSTERS DONE] {json.dumps(stats, indent=2)}", flush=True)


def _z_within_q(df: pl.DataFrame, col: str, out_col: str) -> pl.DataFrame:
    sd = pl.col(col).std().over("qid")
    mu = pl.col(col).mean().over("qid")
    z = pl.when(sd > 1e-12).then((pl.col(col) - mu) / sd).otherwise(0.0).clip(-5.0, 5.0).fill_null(0.0)
    return df.with_columns(z.alias(out_col))


def cmd_evaluate(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    score_dir: Path = args.scores.resolve()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.workers, compile_cache.grant()))

    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/4] Loading unsealed W1/H1/NP500 panels & multi-engine comparators...", flush=True)
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        w1_fam = w1_base.owners["family"].to_numpy()
        w1_bw = compute_board_w1_weights(w1_base.owners, proto, cfg=bcfg)

        # Load acquisition & baseline engine columns
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        w1_keys, w1_pm_su = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm_su = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm_su = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm_su, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm_su, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm_su, SEV2_5M_V28_NAMES)

        w1_df = _attach_fwd5_lce(
            _attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1),
            V12_CACHE / "fwd5_lce_w1_k96.parquet",
        ).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
        w1_df, _ = _splice_e2e_stepped(w1_df, E2E_STEP_DIR / "e2ev2_step_w1_k96.parquet")

        h1_df = _attach_fwd5_lce(
            _attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1),
            V12_CACHE / "fwd5_lce_h1.parquet",
        ).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))

        np_df = _attach_fwd5_lce(
            _attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np),
            V12_CACHE / "fwd5_lce_np500.parquet",
        ).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))

        # Resolve canonical metric_key BEFORE joining URA scores so tautomer drawings match cleanly
        w1_df, km = _resolve_df_metric_key(w1_df, km, workers=workers)
        h1_df, km = _resolve_df_metric_key(h1_df, km, workers=workers)
        np_df, km = _resolve_df_metric_key(np_df, km, workers=workers)

        # Attach SpecWorld Unified Reader & Arbiter scores (supports both 2-stage rearr_on+off AND stage3a rearr_off-only!)
        has_rearr_on = (score_dir / "w1_k96_rearr_on.parquet").exists()
        prim_tag = "ura_on" if has_rearr_on else "ura_off"
        prim_arb_name = "SpecWorld_URA_Arbiter_ON" if has_rearr_on else "SpecWorld_URA_Arbiter_OFF"
        prim_np_pq = score_dir / ("np500_rearr_on.parquet" if has_rearr_on else "np500_rearr_off.parquet")

        if has_rearr_on:
            w1_df = _attach_ura_scores(w1_df, score_dir / "w1_k96_rearr_on.parquet", "ura_on")
            h1_df = _attach_ura_scores(h1_df, score_dir / "h1_rearr_on.parquet", "ura_on")
            np_df = _attach_ura_scores(np_df, score_dir / "np500_rearr_on.parquet", "ura_on")
        w1_df = _attach_ura_scores(w1_df, score_dir / "w1_k96_rearr_off.parquet", "ura_off")
        h1_df = _attach_ura_scores(h1_df, score_dir / "h1_rearr_off.parquet", "ura_off")
        h1_df = _attach_ura_scores(h1_df, score_dir / "h1_xdom_qtof.parquet", "ura_xqtof")
        np_df = _attach_ura_scores(np_df, score_dir / "np500_rearr_off.parquet", "ura_off")
        np_df = _attach_ura_scores(np_df, score_dir / "np500_zeroce.parquet", "ura_zce")
        np_df = _attach_ura_scores(np_df, score_dir / "np500_xdom_orbitrap.parquet", "ura_xorb")
        np_df = _attach_ura_scores(np_df, score_dir / "np500_xdom_timstof.parquet", "ura_xtims")

        # 1. Live SwapGuard (NP500-k64)
        print("[2/4] Evaluating live SwapGuard & standalone engines...", flush=True)
        swapguard: dict[str, dict] = {}
        if has_rearr_on:
            sg_r_on = pl.read_parquet(score_dir / "sg_right_rearr_on.parquet")
            sg_p_on = pl.read_parquet(score_dir / "sg_perm_rearr_on.parquet")
            swapguard["ura_on_likelihood"] = _sg_metrics(sg_r_on, sg_p_on, "likelihood_score")
            swapguard["ura_on_arbiter"] = _sg_metrics(sg_r_on, sg_p_on, "arbiter_logit")
        sg_r_off = pl.read_parquet(score_dir / "sg_right_rearr_off.parquet")
        sg_p_off = pl.read_parquet(score_dir / "sg_perm_rearr_off.parquet")
        swapguard["ura_off_likelihood"] = _sg_metrics(sg_r_off, sg_p_off, "likelihood_score")
        swapguard["ura_off_arbiter"] = _sg_metrics(sg_r_off, sg_p_off, "arbiter_logit")

        # 2. Standalone head-to-head on W1 K=96, H1, NP500
        standalone_cols = [
            ("SpecWorld_URA_Arbiter_ON", "ura_on_arbiter_logit"),
            ("SpecWorld_URA_Arbiter_OFF", "ura_off_arbiter_logit"),
            ("SpecWorld_URA_Lik_ON", "ura_on_likelihood_score"),
            ("SpecWorld_URA_Lik_OFF", "ura_off_likelihood_score"),
            ("Fwd5_LCE", "fwd5_lce_bilat"),
            ("E2E_v2", "e2e_score"),
            ("TreeCross_v3_NoRAG", "tc_v3_norag"),
            ("TreeCross_v3_RAG", "tc_v3_rag"),
            ("SpecUni_NoRAG", "specuni_norag"),
            ("SpecUni_RAG", "specuni_rag"),
        ]
        standalone: dict[str, dict] = {}
        rr_cache_w1: dict[str, np.ndarray] = {}
        rr_cache_h1: dict[str, np.ndarray] = {}
        rr_cache_np: dict[str, np.ndarray] = {}

        for name, col in standalone_cols:
            if col not in w1_df.columns:
                continue
            rw, km = _standalone_rr(w1_df, w1_base.owners, col, km, workers)
            rh, km = _standalone_rr(h1_df, h1_base.owners, col, km, workers)
            rn, km = _standalone_rr(np_df, np_base.owners, col, km, workers)
            rr_cache_w1[name] = rw
            rr_cache_h1[name] = rh
            rr_cache_np[name] = rn
            w1_sl = _detailed_w1_slices(rw, w1_base.owners)
            w1_for = _forensic_slice_scores(rw, f_masks)
            standalone[name] = {
                "w1": w1_sl,
                "w1_forensic": w1_for,
                "h1_mrr25": round(float(rh.mean()), 5),
                "np500_mrr25": round(float(rn.mean()), 5),
                "np500_strata": _np500_strata_mrr(rn, np_strata),
                "bmg": compute_bmg_scalar(
                    w1_rr=rw,
                    w1_owners=w1_base.owners,
                    h1_rr=rh,
                    np500_rr=rn,
                    protocol_meta=proto,
                    cfg=bcfg,
                ),
            }

        # Crossed instrument-token intervention & Zero-CE on NP500 / H1
        rr_h1_xq, km = _standalone_rr(h1_df, h1_base.owners, "ura_xqtof_arbiter_logit", km, workers)
        rr_np_xo, km = _standalone_rr(np_df, np_base.owners, "ura_xorb_arbiter_logit", km, workers)
        rr_np_xt, km = _standalone_rr(np_df, np_base.owners, "ura_xtims_arbiter_logit", km, workers)
        rr_np_zc, km = _standalone_rr(np_df, np_base.owners, "ura_zce_arbiter_logit", km, workers)
        interventions = {
            "h1_native_orbitrap": round(float(rr_cache_h1[prim_arb_name].mean()), 5),
            "h1_crossed_qtof": round(float(rr_h1_xq.mean()), 5),
            "h1_xdom_delta": round(float((rr_h1_xq - rr_cache_h1[prim_arb_name]).mean()), 5),
            "np500_native_qtof": round(float(rr_cache_np[prim_arb_name].mean()), 5),
            "np500_crossed_orbitrap": round(float(rr_np_xo.mean()), 5),
            "np500_crossed_timstof": round(float(rr_np_xt.mean()), 5),
            "np500_xdom_orb_delta": round(float((rr_np_xo - rr_cache_np[prim_arb_name]).mean()), 5),
            "np500_xdom_tims_delta": round(float((rr_np_xt - rr_cache_np[prim_arb_name]).mean()), 5),
            "np500_zeroce": round(float(rr_np_zc.mean()), 5),
            "np500_zeroce_delta": round(float((rr_np_zc - rr_cache_np[prim_arb_name]).mean()), 5),
            "np500_ce_toggle_outside_probs": _outside_ce_toggle_stats(
                prim_np_pq, score_dir / "np500_zeroce.parquet"
            ),
        }

        # Optional Admission Roster comparison: Full K=96 vs Top-16 vs Additive-Union (Top-16 + Top-4 PurePhys + Top-2 Writers)
        roster_eval: dict[str, object] = {}
        for panel_tag, p_df, p_owners in (
            ("w1", w1_df, w1_base.owners),
            ("h1", h1_df, h1_base.owners),
            ("np500", np_df, np_base.owners),
        ):
            p_res: dict[str, object] = {}
            rr_r: dict[str, np.ndarray] = {}
            for r_tag in ("top16", "addunion"):
                pq = score_dir / f"{panel_tag}_roster_{r_tag}.parquet"
                if not pq.exists():
                    continue
                rdf = pl.read_parquet(pq)
                # Keep only candidates in this roster (canonical metric_key) and evaluate URA arbiter
                sub_p = p_df.select("qid", "metric_key", "ik14", "smiles").unique(["qid", "metric_key"], keep="first").join(
                    rdf.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), pl.col("arbiter_logit").cast(pl.Float64)),
                    on=["qid", "metric_key"],
                    how="inner",
                )
                rr_k, km = _standalone_rr(sub_p, p_owners, "arbiter_logit", km, workers)
                rr_r[r_tag] = rr_k
                truth_in_roster = float((rr_k > 0.0).mean())
                entry: dict[str, object] = {
                    "mean_k": round(float(rdf.height / max(1, rdf["qid"].n_unique())), 2),
                    "truth_admitted_rate": round(truth_in_roster, 5),
                    "arbiter_mrr25": round(float(rr_k.mean()), 5),
                }
                if panel_tag == "w1":
                    entry["w1_slices"] = _detailed_w1_slices(rr_k, w1_base.owners)
                    entry["w1_forensic"] = _forensic_slice_scores(rr_k, f_masks)
                p_res[r_tag] = entry
            if "top16" in rr_r and "addunion" in rr_r:
                if panel_tag == "w1":
                    p_res["addunion_minus_top16"] = paired_family_bootstrap(rr_r["addunion"], rr_r["top16"], w1_fam)
                else:
                    p_res["addunion_minus_top16_delta"] = round(float((rr_r["addunion"] - rr_r["top16"]).mean()), 5)
            if p_res:
                roster_eval[panel_tag] = p_res

        # Paired branch-masked rearrangement ablation (ON - OFF) when both branches scored
        rearr_ablation = (
            {
                "w1_arbiter_on_minus_off": paired_family_bootstrap(
                    rr_cache_w1["SpecWorld_URA_Arbiter_ON"], rr_cache_w1["SpecWorld_URA_Arbiter_OFF"], w1_fam
                ),
                "w1_lik_on_minus_off": paired_family_bootstrap(
                    rr_cache_w1["SpecWorld_URA_Lik_ON"], rr_cache_w1["SpecWorld_URA_Lik_OFF"], w1_fam
                ),
                "h1_arbiter_on_minus_off": round(
                    float((rr_cache_h1["SpecWorld_URA_Arbiter_ON"] - rr_cache_h1["SpecWorld_URA_Arbiter_OFF"]).mean()), 5
                ),
                "np500_arbiter_on_minus_off": round(
                    float((rr_cache_np["SpecWorld_URA_Arbiter_ON"] - rr_cache_np["SpecWorld_URA_Arbiter_OFF"]).mean()), 5
                ),
            }
            if has_rearr_on
            else {"note": "Stage 3a rearr_off-only checkpoint evaluated"}
        )

        # 3. Head-to-head vs v13 PurePhys_NR & v13_hyb_ep1 (standalone AND OOF-fused!)
        print("[3/4] Running v13 PurePhys_NR, v13_hyb_ep1 incumbent baseline & OOF fusion...", flush=True)
        w1_c_raw, km = dedupe_to_common_keys(w1_df, km, workers=workers)
        h1_c_raw, km = dedupe_to_common_keys(h1_df, km, workers=workers)
        np_c_raw, km = dedupe_to_common_keys(np_df, km, workers=workers)
        ev_ep1_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        w1_c, _ = _attach_isodiff_scores(w1_c_raw, ev_ep1_dir / "w1_isodiff.parquet")
        h1_c, _ = _attach_isodiff_scores(h1_c_raw, ev_ep1_dir / "h1_isodiff.parquet")
        np_c, _ = _attach_isodiff_scores(np_c_raw, ev_ep1_dir / "np500_isodiff.parquet")

        w1_truth, km = _build_truth_mask(w1_c, w1_base.owners, km, workers)
        row_folds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)

        v12_bnd, v12_lps, v12_qpreds, _ = _fit_ck_oof_and_full(
            w1_c, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
            h1_c, h1_qmeta, np_c, np_qmeta, sf_w, proto, bcfg,
            engine_cols=ENGINES_4, weights=WEIGHTS_W10, version="v12-grand-ref",
        )

        # Standalone v13 PurePhys_NR (4-engine consensus, zero s2/CommonKey!)
        pp_w1_sc = v12_bnd.pure_physics.score(w1_c)
        pp_h1_sc = v12_bnd.pure_physics.score(h1_c)
        pp_np_sc = v12_bnd.pure_physics.score(np_c)
        top_pp_w1, km = issue_top25_from_scores(w1_c, pp_w1_sc, km, workers=workers)
        top_pp_h1, km = issue_top25_from_scores(h1_c, pp_h1_sc, km, workers=workers)
        top_pp_np, km = issue_top25_from_scores(np_c, pp_np_sc, km, workers=workers)
        rr_pp_w1, _, km = eval_issued_rr(top_pp_w1, w1_base.owners, km, workers=workers)
        rr_pp_h1, _, km = eval_issued_rr(top_pp_h1, h1_base.owners, km, workers=workers)
        rr_pp_np, _, km = eval_issued_rr(top_pp_np, np_base.owners, km, workers=workers)
        standalone["v13_PurePhys_NR"] = {
            "w1": _detailed_w1_slices(rr_pp_w1, w1_base.owners),
            "w1_forensic": _forensic_slice_scores(rr_pp_w1, f_masks),
            "h1_mrr25": round(float(rr_pp_h1.mean()), 5),
            "np500_mrr25": round(float(rr_pp_np.mean()), 5),
            "np500_strata": _np500_strata_mrr(rr_pp_np, np_strata),
            "bmg": compute_bmg_scalar(
                w1_rr=rr_pp_w1,
                w1_owners=w1_base.owners,
                h1_rr=rr_pp_h1,
                np500_rr=rr_pp_np,
                protocol_meta=proto,
                cfg=bcfg,
            ),
        }

        # Exact v13_hyb_ep1 OOF per-row logits + RR (matching fit_eval_v13_tc42_bundle.py exactly)
        lp_by_a: dict[float, np.ndarray] = {}
        rr_by_a: dict[float, np.ndarray] = {}
        for a in GRID_STD:
            cfg_a = IsoDiffArbitrationConfig(
                enabled=(a > 0.0),
                alpha=float(a),
                mode="bayes_renorm",
                score_col="iso_gate_delta",
                top_k=8,
                protect_c1=True,
                c1_min_prob=0.35,
                ckpt_tag="ep1_v4clean",
                within_channel=True,
                cross_channel_min_pi=0.50,
                cross_channel_min_gate=0.85,
                ce0_scale=0.33,
            )
            lp_a, _ = apply_isodiff_v2_arbitration(w1_c, v12_lps["w1"], cfg_a, q_pred=v12_qpreds["w1"])
            top_a, km = issue_top25_from_scores(w1_c, lp_a, km, workers=workers)
            rr_a, _, km = eval_issued_rr(top_a, w1_base.owners, km, workers=workers)
            lp_by_a[a] = lp_a
            rr_by_a[a] = rr_a

        base_w1_sc = np.zeros(w1_c.height, dtype=np.float64)
        rr_w1_hyb = np.zeros(w1_base.owners.height, dtype=np.float64)
        for fold in range(5):
            tr_q, va_q = w1_folds != fold, w1_folds == fold
            va_r = row_folds == fold
            best_a = max(GRID_STD, key=lambda a: float(np.sum(w1_bw[tr_q] * rr_by_a[a][tr_q])))
            base_w1_sc[va_r] = lp_by_a[best_a][va_r]
            rr_w1_hyb[va_q] = rr_by_a[best_a][va_q]

        full_alpha = max(GRID_STD, key=lambda a: float(np.sum(w1_bw * rr_by_a[a])))
        cfg_full = IsoDiffArbitrationConfig(
            enabled=(full_alpha > 0.0),
            alpha=float(full_alpha),
            mode="bayes_renorm",
            score_col="iso_gate_delta",
            top_k=8,
            protect_c1=True,
            c1_min_prob=0.35,
            ckpt_tag="ep1_v4clean",
            within_channel=True,
            cross_channel_min_pi=0.50,
            cross_channel_min_gate=0.85,
            ce0_scale=0.33,
        )
        base_h1_sc, _ = apply_isodiff_v2_arbitration(h1_c, v12_lps["h1"], cfg_full, q_pred=v12_qpreds["h1"])
        base_np_sc, _ = apply_isodiff_v2_arbitration(np_c, v12_lps["np500"], cfg_full, q_pred=v12_qpreds["np500"])
        top_h1_hyb, km = issue_top25_from_scores(h1_c, base_h1_sc, km, workers=workers)
        top_np_hyb, km = issue_top25_from_scores(np_c, base_np_sc, km, workers=workers)
        rr_h1_hyb, _, km = eval_issued_rr(top_h1_hyb, h1_base.owners, km, workers=workers)
        rr_np_hyb, _, km = eval_issued_rr(top_np_hyb, np_base.owners, km, workers=workers)

        # Fuse SpecWorld Unified Reader & Arbiter into v13_hyb_ep1 via 5-fold OOF linear blend
        prim_arb_col = f"{prim_tag}_arbiter_logit"
        w1_f = _z_within_q(w1_c, prim_arb_col, "__z_ura")
        h1_f = _z_within_q(h1_c, prim_arb_col, "__z_ura")
        np_f = _z_within_q(np_c, prim_arb_col, "__z_ura")

        def _std_q(df_in: pl.DataFrame, arr: np.ndarray) -> np.ndarray:
            tmp = df_in.select("qid").with_columns(pl.Series("__s", arr))
            sd = pl.col("__s").std().over("qid")
            mu = pl.col("__s").mean().over("qid")
            return tmp.select(pl.when(sd > 1e-12).then((pl.col("__s") - mu) / sd).otherwise(0.0).fill_null(0.0))["__s"].to_numpy()

        zb_w1 = _std_q(w1_f, base_w1_sc)
        zb_h1 = _std_q(h1_f, base_h1_sc)
        zb_np = _std_q(np_f, base_np_sc)
        zu_w1 = w1_f["__z_ura"].to_numpy().astype(np.float64)
        zu_h1 = h1_f["__z_ura"].to_numpy().astype(np.float64)
        zu_np = np_f["__z_ura"].to_numpy().astype(np.float64)

        oof_fused_w1 = np.zeros_like(zb_w1)
        fold_betas = []
        beta_grid = (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)
        for fold in range(5):
            tr_m = row_folds != fold
            va_m = row_folds == fold
            tr_q_mask = w1_folds != fold
            tr_df = w1_f.filter(pl.Series(tr_m))
            tr_owners = w1_base.owners.filter(pl.Series(tr_q_mask))
            best_b = 0.0
            best_mrr = -1.0
            for beta in beta_grid:
                sc_tr = zb_w1[tr_m] + beta * zu_w1[tr_m]
                top_tr, km = issue_top25_from_scores(tr_df, sc_tr, km, workers=workers)
                rr_tr, _, km = eval_issued_rr(top_tr, tr_owners, km, workers=workers)
                m = float(np.sum(w1_bw[tr_q_mask] * rr_tr))
                if m > best_mrr:
                    best_mrr = m
                    best_b = beta
            fold_betas.append(best_b)
            oof_fused_w1[va_m] = zb_w1[va_m] + best_b * zu_w1[va_m]

        mean_beta = float(np.mean(fold_betas))
        top_w1_fus, km = issue_top25_from_scores(w1_f, oof_fused_w1, km, workers=workers)
        rr_w1_fus, _, km = eval_issued_rr(top_w1_fus, w1_base.owners, km, workers=workers)
        top_h1_fus, km = issue_top25_from_scores(h1_f, zb_h1 + mean_beta * zu_h1, km, workers=workers)
        rr_h1_fus, _, km = eval_issued_rr(top_h1_fus, h1_base.owners, km, workers=workers)
        top_np_fus, km = issue_top25_from_scores(np_f, zb_np + mean_beta * zu_np, km, workers=workers)
        rr_np_fus, _, km = eval_issued_rr(top_np_fus, np_base.owners, km, workers=workers)

        # 3b. Exact 5-fold W1 OOF fusion check against `v13_v8contract_cleanlib` (ZeroSU champion!)
        print("[3b/4] Running v13_v8contract_cleanlib baseline & 5-fold W1 OOF fusion...", flush=True)
        v13_cl_bnd = load_bundle(check_unsealed(_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"))
        w1_cl_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
        h1_cl_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_cl_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (w1_cl_p, h1_cl_p, np_cl_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        w1_cl_sl = _attach_extra_upgraded(
            w1_cl_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_w1_k96.parquet",
            e2ev2_step_path=E2E_STEP_DIR / "e2ev2_step_w1_k96.parquet",
            tcv3_path=V11_CACHE / "tcv3_w1_k96.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_w1_k96.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_w1_k96.parquet",
            iso_path=ev_ep1_dir / "w1_isodiff.parquet",
        )
        h1_cl_sl = _attach_extra_upgraded(
            h1_cl_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_h1.parquet",
            e2ev2_step_path=None,
            tcv3_path=V11_CACHE / "tcv3_h1.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_h1.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_h1.parquet",
            iso_path=ev_ep1_dir / "h1_isodiff.parquet",
        )
        np_cl_sl = _attach_extra_upgraded(
            np_cl_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_np500.parquet",
            e2ev2_step_path=E2E_STEP_DIR / "e2ev2_step_np500.parquet",
            tcv3_path=V11_CACHE / "tcv3_np500.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_np500.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_np500.parquet",
            iso_path=ev_ep1_dir / "np500_isodiff.parquet",
        )
        w1_cl_sl, km = _resolve_df_metric_key(w1_cl_sl, km, workers=workers)
        h1_cl_sl, km = _resolve_df_metric_key(h1_cl_sl, km, workers=workers)
        np_cl_sl, km = _resolve_df_metric_key(np_cl_sl, km, workers=workers)
        prim_w1_pq = score_dir / ("w1_k96_rearr_on.parquet" if has_rearr_on else "w1_k96_rearr_off.parquet")
        prim_h1_pq = score_dir / ("h1_rearr_on.parquet" if has_rearr_on else "h1_rearr_off.parquet")
        w1_cl_sl = _attach_ura_scores(w1_cl_sl, prim_w1_pq, prim_tag)
        h1_cl_sl = _attach_ura_scores(h1_cl_sl, prim_h1_pq, prim_tag)
        np_cl_sl = _attach_ura_scores(np_cl_sl, prim_np_pq, prim_tag)

        sc_w1_cl, _ = score_bundle(w1_cl_sl, v13_cl_bnd, sf_w, arm="arm2")
        sc_h1_cl, _ = score_bundle(h1_cl_sl, v13_cl_bnd, sf_w, arm="arm2")
        sc_np_cl, _ = score_bundle(np_cl_sl, v13_cl_bnd, sf_w, arm="arm2")
        top_w1_cl, km = issue_top25_from_scores(w1_cl_sl, sc_w1_cl, km, workers=workers)
        top_h1_cl, km = issue_top25_from_scores(h1_cl_sl, sc_h1_cl, km, workers=workers)
        top_np_cl, km = issue_top25_from_scores(np_cl_sl, sc_np_cl, km, workers=workers)
        rr_w1_cl, _, km = eval_issued_rr(top_w1_cl, w1_cl_p.owners, km, workers=workers)
        rr_h1_cl, _, km = eval_issued_rr(top_h1_cl, h1_cl_p.owners, km, workers=workers)
        rr_np_cl, _, km = eval_issued_rr(top_np_cl, np_cl_p.owners, km, workers=workers)

        w1_cl_f = _z_within_q(w1_cl_sl, prim_arb_col, "__z_ura")
        h1_cl_f = _z_within_q(h1_cl_sl, prim_arb_col, "__z_ura")
        np_cl_f = _z_within_q(np_cl_sl, prim_arb_col, "__z_ura")
        zb_w1_cl = _std_q(w1_cl_f, sc_w1_cl)
        zb_h1_cl = _std_q(h1_cl_f, sc_h1_cl)
        zb_np_cl = _std_q(np_cl_f, sc_np_cl)
        zu_w1_cl = w1_cl_f["__z_ura"].to_numpy().astype(np.float64)
        zu_h1_cl = h1_cl_f["__z_ura"].to_numpy().astype(np.float64)
        zu_np_cl = np_cl_f["__z_ura"].to_numpy().astype(np.float64)
        cl_row_folds = np.array([q_to_fold[int(q)] for q in w1_cl_f["qid"].to_list()], dtype=np.int32)

        oof_fused_cl = np.zeros_like(zb_w1_cl)
        cl_fold_betas = []
        for fold in range(5):
            tr_m = cl_row_folds != fold
            va_m = cl_row_folds == fold
            tr_q_mask = w1_folds != fold
            tr_df = w1_cl_f.filter(pl.Series(tr_m))
            tr_owners = w1_cl_p.owners.filter(pl.Series(tr_q_mask))
            best_b = 0.0
            best_mrr = -1.0
            for beta in beta_grid:
                sc_tr = zb_w1_cl[tr_m] + beta * zu_w1_cl[tr_m]
                top_tr, km = issue_top25_from_scores(tr_df, sc_tr, km, workers=workers)
                rr_tr, _, km = eval_issued_rr(top_tr, tr_owners, km, workers=workers)
                m = float(np.sum(w1_bw[tr_q_mask] * rr_tr))
                if m > best_mrr:
                    best_mrr = m
                    best_b = beta
            cl_fold_betas.append(best_b)
            oof_fused_cl[va_m] = zb_w1_cl[va_m] + best_b * zu_w1_cl[va_m]

        cl_mean_beta = float(np.mean(cl_fold_betas))
        top_w1_cl_fus, km = issue_top25_from_scores(w1_cl_f, oof_fused_cl, km, workers=workers)
        rr_w1_cl_fus, _, km = eval_issued_rr(top_w1_cl_fus, w1_cl_p.owners, km, workers=workers)
        top_h1_cl_fus, km = issue_top25_from_scores(h1_cl_f, zb_h1_cl + cl_mean_beta * zu_h1_cl, km, workers=workers)
        rr_h1_cl_fus, _, km = eval_issued_rr(top_h1_cl_fus, h1_cl_p.owners, km, workers=workers)
        top_np_cl_fus, km = issue_top25_from_scores(np_cl_f, zb_np_cl + cl_mean_beta * zu_np_cl, km, workers=workers)
        rr_np_cl_fus, _, km = eval_issued_rr(top_np_cl_fus, np_cl_p.owners, km, workers=workers)

        v13_comparison = {
            "v13_v8contract_cleanlib_base": {
                "w1": _detailed_w1_slices(rr_w1_cl, w1_cl_p.owners),
                "w1_forensic": _forensic_slice_scores(rr_w1_cl, f_masks),
                "h1_mrr25": round(float(rr_h1_cl.mean()), 5),
                "np500_mrr25": round(float(rr_np_cl.mean()), 5),
                "bmg": compute_bmg_scalar(
                    w1_rr=rr_w1_cl,
                    w1_owners=w1_cl_p.owners,
                    h1_rr=rr_h1_cl,
                    np500_rr=rr_np_cl,
                    protocol_meta=proto,
                    cfg=bcfg,
                ),
            },
            "v13_v8contract_cleanlib_plus_ura_oof": {
                "fold_betas": cl_fold_betas,
                "mean_beta": round(cl_mean_beta, 4),
                "w1": _detailed_w1_slices(rr_w1_cl_fus, w1_cl_p.owners),
                "w1_forensic": _forensic_slice_scores(rr_w1_cl_fus, f_masks),
                "h1_mrr25": round(float(rr_h1_cl_fus.mean()), 5),
                "np500_mrr25": round(float(rr_np_cl_fus.mean()), 5),
                "bmg": compute_bmg_scalar(
                    w1_rr=rr_w1_cl_fus,
                    w1_owners=w1_cl_p.owners,
                    h1_rr=rr_h1_cl_fus,
                    np500_rr=rr_np_cl_fus,
                    protocol_meta=proto,
                    cfg=bcfg,
                ),
                "w1_paired_delta_vs_v13_cleanlib": paired_family_bootstrap(rr_w1_cl_fus, rr_w1_cl, w1_fam),
                "h1_delta_vs_v13_cleanlib": round(float((rr_h1_cl_fus - rr_h1_cl).mean()), 5),
                "np500_delta_vs_v13_cleanlib": round(float((rr_np_cl_fus - rr_np_cl).mean()), 5),
            },
            "v13_hyb_ep1_base": {
                "w1": _detailed_w1_slices(rr_w1_hyb, w1_base.owners),
                "w1_forensic": _forensic_slice_scores(rr_w1_hyb, f_masks),
                "h1_mrr25": round(float(rr_h1_hyb.mean()), 5),
                "np500_mrr25": round(float(rr_np_hyb.mean()), 5),
                "bmg": compute_bmg_scalar(
                    w1_rr=rr_w1_hyb,
                    w1_owners=w1_base.owners,
                    h1_rr=rr_h1_hyb,
                    np500_rr=rr_np_hyb,
                    protocol_meta=proto,
                    cfg=bcfg,
                ),
            },
            "v13_hyb_ep1_plus_ura_oof": {
                "fold_betas": fold_betas,
                "mean_beta": round(mean_beta, 4),
                "w1": _detailed_w1_slices(rr_w1_fus, w1_base.owners),
                "w1_forensic": _forensic_slice_scores(rr_w1_fus, f_masks),
                "h1_mrr25": round(float(rr_h1_fus.mean()), 5),
                "np500_mrr25": round(float(rr_np_fus.mean()), 5),
                "bmg": compute_bmg_scalar(
                    w1_rr=rr_w1_fus,
                    w1_owners=w1_base.owners,
                    h1_rr=rr_h1_fus,
                    np500_rr=rr_np_fus,
                    protocol_meta=proto,
                    cfg=bcfg,
                ),
                "w1_paired_delta_vs_v13": paired_family_bootstrap(rr_w1_fus, rr_w1_hyb, w1_fam),
                "h1_delta_vs_v13": round(float((rr_h1_fus - rr_h1_hyb).mean()), 5),
                "np500_delta_vs_v13": round(float((rr_np_fus - rr_np_hyb).mean()), 5),
            },
            "ura_standalone_vs_purephys_w1": paired_family_bootstrap(
                rr_cache_w1[prim_arb_name], rr_pp_w1, w1_fam
            ),
            "ura_standalone_vs_v13_w1": paired_family_bootstrap(
                rr_cache_w1[prim_arb_name], rr_w1_hyb, w1_fam
            ),
        }

        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "swapguard": swapguard,
            "standalone": standalone,
            "interventions": interventions,
            "rearrangement_ablation": rearr_ablation,
            "roster_comparison": roster_eval,
            "v13_comparison": v13_comparison,
            "usage": scope.report(),
        }
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[EVAL DONE] {json.dumps(report, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prep-eval")
    pp.add_argument("--out", type=Path, required=True)
    pp.add_argument("--workers", type=int, default=4)
    pp.set_defaults(func=cmd_prep_eval)

    rp = sub.add_parser("rosters")
    rp.add_argument("--pack-dir", type=Path, default=DATA / "tmp/specworld_unified_reader_20261204/eval_pack")
    rp.add_argument("--out", type=Path, required=True)
    rp.add_argument("--workers", type=int, default=4)
    rp.set_defaults(func=cmd_rosters)

    sp = sub.add_parser("score")
    sp.add_argument("--ckpt", type=Path, required=True)
    sp.add_argument("--pack-dir", type=Path, default=DATA / "tmp/specworld_unified_reader_20261204/eval_pack")
    sp.add_argument("--rosters-dir", type=Path, default=None)
    sp.add_argument("--rearr-off-only", action="store_true")
    sp.add_argument("--skip-existing", action="store_true")
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--batch-queries", type=int, default=4)
    sp.add_argument("--max-instances", type=int, default=512)
    sp.set_defaults(func=cmd_score)

    ep = sub.add_parser("evaluate")
    ep.add_argument("--scores", type=Path, required=True)
    ep.add_argument("--out", type=Path, required=True)
    ep.add_argument("--workers", type=int, default=4)
    ep.set_defaults(func=cmd_evaluate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
