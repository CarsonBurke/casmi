"""ONE-SHOT zero-shot sealed H2 milestone evaluation for `v10-release` (`v10.5-PureOrtho` / `v10-Native`).

Requires explicit ``--lead-go`` authorization. Executes ONE single live FP16 pass over
``data/tmp/h2_zeroshot_eval_20261127/`` (407 queries / 406 readable across H2-EnvedaExt,
H2-ExtZeroCE, H2-MultiplexHeavy) using the exact same `v7fix/slot_fill.parquet` candidate
pool and exact competition distinct-`metric_key` MRR@25 metric as `v8-release`, comparing
directly against `v7-fix` and `v8-release` (`e0_all3_fast_lean`, 0.526 LB).

When `v10.5` orthogonal physics is enabled (`--ortho-package-v7`), also scores `Alt4` solo
from the EXACT SAME pass (`scored_slate.drop("phys_consensus")`, zero extra GPU compute).

Zero tuning, zero per-query error inspection, zero iteration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/library").exists() and (_REPO_ROOT / "runs").exists() else _MAIN_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.v10_native.formula_v11 import (  # noqa: E402
    FormulaHeadV11Config,
    _fill_missing_formulas_by_smiles,
    run_v11_formula_head_and_rescue,
)
from casmi.v10_native.serve import (  # noqa: E402
    DEFAULT_C1_CKPT,
    DEFAULT_LIBRARY_OPEN,
    DEFAULT_SPECEMBED_CKPT,
    DEFAULT_SPECEMBED_INDEX,
    DEFAULT_SPECEMBED_V2_CKPT,
    DEFAULT_SPECEMBED_V2_INDEX,
    DEFAULT_SPECUNI_CKPTS,
    OrthogonalPhysicsCheckpoints,
    OrthogonalPhysicsConfig,
    V10NativeConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    select_v10_native_slate,
    serve_v10_native,
)

H2_EVAL_DIR = _MAIN_ROOT / "data/tmp/h2_zeroshot_eval_20261127"
V8_H2_DIR = _MAIN_ROOT / "data/tmp/v8_release_20261129/h2_milestone"
V106_H2_REPORT = _MAIN_ROOT / "data/tmp/v106_clean_fusion_20261203/h2_gate/h2_v10_milestone_report.json"
V110_H2_REPORT = _MAIN_ROOT / "data/tmp/v11_release_gate_20261203/h2_gate/h2_v10_milestone_report.json"
OUT_DEFAULT = _MAIN_ROOT / "data/tmp/v11_unify_ship_20261203/h2_gate"


def _paired_family_bootstrap(
    df: pl.DataFrame, col_a: str, col_b: str, *, n_boot: int = 5000, seed: int = 20261201
) -> dict:
    a = df[col_a].to_numpy().astype(np.float64)
    b = df[col_b].to_numpy().astype(np.float64)
    d = a - b
    fams = df["family"].to_numpy()
    uniq_fams = np.unique(fams)
    n_f = len(uniq_fams)
    fam_idx = [np.flatnonzero(fams == f) for f in uniq_fams]
    fam_sums = np.array([d[ix].sum() for ix in fam_idx], dtype=np.float64)
    fam_cnts = np.array([len(ix) for ix in fam_idx], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_f, size=(n_boot, n_f))
    boots = fam_sums[draw].sum(axis=1) / fam_cnts[draw].sum(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "queries": int(len(a)),
        "families": int(n_f),
        "base": round(float(b.mean()), 5),
        "arm": round(float(a.mean()), 5),
        "delta": round(float(d.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig": bool(lo > 0 or hi < 0),
        "rescues": int((d > 1e-12).sum()),
        "harms": int((d < -1e-12).sum()),
        "head_gained": int(((a >= 1.0 - 1e-12) & (b < 1.0 - 1e-12)).sum()),
        "head_lost": int(((b >= 1.0 - 1e-12) & (a < 1.0 - 1e-12)).sum()),
    }


def _metrics_from_rr(rr: np.ndarray) -> dict:
    return {
        "mrr25": round(float(rr.mean()), 5),
        "top1": round(float((rr >= 1.0 - 1e-12).mean()), 5),
        "top5": round(float((rr >= 0.2 - 1e-12).mean()), 5),
        "recall25": round(float((rr > 0.0).mean()), 5),
    }


def _filter_flash_hits_zero_exposure(
    raw_hits_path: Path,
    corpus_dir: Path,
    exclude_keys: set[str],
    out_path: Path,
) -> tuple[Path, dict]:
    """Filter H2 FlashHybrid `analogs.parquet` against `exclude_keys` (`v4_blocked | h2_truth_keys`)."""
    raw = pl.read_parquet(raw_hits_path)
    struct = pl.read_parquet(corpus_dir / "structures.parquet", columns=["mol_id", "key"]).with_columns(
        pl.col("mol_id").cast(raw.schema["mol_id"])
    )
    excl = pl.Series(sorted(exclude_keys), dtype=pl.String).implode()
    joined = raw.join(struct, on="mol_id", how="left")
    clean = joined.filter(~pl.col("key").is_in(excl).fill_null(False)).select(raw.columns)
    # Hard leak verification
    verify_leak = (
        clean.join(struct, on="mol_id", how="left")
        .filter(pl.col("key").is_in(excl).fill_null(False))
        .height
    )
    if verify_leak != 0:
        raise RuntimeError(f"H2 Flash RAG zero-exposure violation: {verify_leak} leaked rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(out_path)
    return out_path, {
        "raw_hits": int(raw.height),
        "clean_hits": int(clean.height),
        "dropped_hits": int(raw.height - clean.height),
        "v4_leak_check": int(verify_leak),
    }


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lead-go", action="store_true", help="Required explicit authorization for ONE sealed H2 read")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--arm-name", type=str, required=True)
    ap.add_argument("--specuni-ckpt", action="append", default=None)
    ap.add_argument("--c1-ckpt", type=Path, default=None)
    ap.add_argument("--c1-min-prob", type=float, default=V10NativeConfig().c1_min_prob)
    ap.add_argument("--use-specembed", action="store_true", help="Enable SpecEmbed Union RAG (default: Flash-only RAG)")
    ap.add_argument("--specembed-v2", action="store_true", help="Use SpecEmbed-ANN v2 defaults (implies --use-specembed)")
    ap.add_argument("--specembed-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-index", type=Path, default=None)
    ap.add_argument("--library-gnps", "--library", dest="library_gnps", type=Path, default=None)
    ap.add_argument("--flash-corpus-dir", type=Path, default=None)
    ap.add_argument("--batch-queries", type=int, default=2)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--k-member", type=int, default=80)
    ap.add_argument("--k-written", type=int, default=8)
    ap.add_argument("--k-edit", type=int, default=8)
    ap.add_argument("--rag-delta-cap", type=float, default=None)
    ap.add_argument("--ortho-package-v7", type=Path, default=None)
    ap.add_argument("--ortho-e2e-ckpt", type=Path, default=None)
    ap.add_argument("--ortho-tc-ckpt", type=Path, default=None)
    ap.add_argument("--ortho-tc-use-rag", action="store_true")
    ap.add_argument("--ortho-tc-no-tta", action="store_true")
    ap.add_argument("--ortho-tcv2-ckpt", type=Path, default=None)
    ap.add_argument("--ortho-fwd5-ckpt", type=Path, default=None)
    ap.add_argument("--ortho-fwd5-latent-ce", action="store_true")
    ap.add_argument("--ortho-fwd45-ckpt", type=Path, default=None)
    ap.add_argument("--ortho-w-e2e", type=float, default=0.20)
    ap.add_argument("--ortho-w-tc", type=float, default=0.15)
    ap.add_argument("--ortho-w-tcv2", type=float, default=0.0)
    ap.add_argument("--ortho-w-fwd40", type=float, default=0.20)
    ap.add_argument("--ortho-w-fwd45", type=float, default=0.0)
    ap.add_argument("--ortho-alpha-bilat", type=float, default=1.0)
    ap.add_argument("--ortho-e2e-tta-mode", choices=("fast_v1", "prod_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan"), default="fast_v1")
    ap.add_argument("--ortho-e2e-max-candidates", type=int, default=64)
    ap.add_argument("--consensus-mode", choices=("v10_linear", "v11_b4", "v11_hybrid50"), default="v10_linear")
    ap.add_argument("--v11-pl-config", type=Path, default=None)
    ap.add_argument("--v11-pl-weight", type=float, default=0.50)
    ap.add_argument("--v11-unify-bundle", type=Path, default=None)
    ap.add_argument("--slot-fill-weights", type=Path, default=None)
    ap.add_argument("--fh-writer-ckpt", type=Path, default=None)
    ap.add_argument("--fh-index-dir", type=Path, default=None)
    ap.add_argument("--fh-db-structures", type=Path, default=None)
    ap.add_argument("--fh-inverse-ckpt", type=Path, default=None)
    ap.add_argument("--fh-disable-db-rescue", action="store_true")
    ap.add_argument("--fh-rescue-top-k", type=int, default=3)
    ap.add_argument("--fh-rescue-min-prob", type=float, default=0.05)
    ap.add_argument("--fh-max-rescue-per-query", type=int, default=24)
    ap.add_argument("--fh-max-total-k", type=int, default=112)
    ap.add_argument("--w-fh", type=float, default=0.35)
    ap.add_argument("--w-fh-hm", type=float, default=0.20)
    ap.add_argument("--w-s2", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not args.lead_go:
        raise SystemExit("Refusing to touch sealed H2 without explicit --lead-go flag.")

    workers = compile_cache.pool_size(args.workers)
    if args.specuni_ckpt:
        ckpt_paths = [
            Path(part.strip())
            for item in args.specuni_ckpt
            for part in str(item).split(",")
            if part.strip()
        ]
    else:
        ckpt_paths = [_DATA_ROOT / rel for rel in DEFAULT_SPECUNI_CKPTS]

    c1_ckpt = args.c1_ckpt if args.c1_ckpt is not None else (_DATA_ROOT / DEFAULT_C1_CKPT)
    lib_dir = args.library_gnps if args.library_gnps is not None else (_DATA_ROOT / DEFAULT_LIBRARY_OPEN)
    flash_corpus = args.flash_corpus_dir if args.flash_corpus_dir is not None else (_DATA_ROOT / "data/library")
    use_specembed = bool(
        args.use_specembed or args.specembed_v2 or args.specembed_ckpt is not None or args.specembed_index is not None
    )
    if use_specembed:
        def_se_ckpt = DEFAULT_SPECEMBED_V2_CKPT if args.specembed_v2 else DEFAULT_SPECEMBED_CKPT
        def_se_idx = DEFAULT_SPECEMBED_V2_INDEX if args.specembed_v2 else DEFAULT_SPECEMBED_INDEX
        se_ckpt: Path | None = args.specembed_ckpt if args.specembed_ckpt is not None else (_DATA_ROOT / def_se_ckpt)
        se_idx: Path | None = args.specembed_index if args.specembed_index is not None else (_DATA_ROOT / def_se_idx)
    else:
        se_ckpt = None
        se_idx = None

    ortho_pkg = args.ortho_package_v7
    ortho_enabled = any(
        p is not None
        for p in (
            ortho_pkg,
            args.ortho_e2e_ckpt,
            args.ortho_tc_ckpt,
            args.ortho_tcv2_ckpt,
            args.ortho_fwd5_ckpt,
            args.ortho_fwd45_ckpt,
        )
    )
    ortho_cfg = OrthogonalPhysicsConfig(
        enabled=ortho_enabled,
        w_e2e=float(args.ortho_w_e2e),
        w_tc=float(args.ortho_w_tc),
        tc_tta_enabled=not bool(args.ortho_tc_no_tta),
        tc_use_rag=bool(args.ortho_tc_use_rag),
        w_tcv2=float(args.ortho_w_tcv2),
        tcv2_tta_enabled=False,
        w_fwd40=float(args.ortho_w_fwd40),
        w_fwd45=float(args.ortho_w_fwd45),
        fwd5_latent_ce=bool(args.ortho_fwd5_latent_ce),
        alpha_bilat=float(args.ortho_alpha_bilat),
        e2e_tta_mode=str(args.ortho_e2e_tta_mode),
        e2e_max_candidates=int(args.ortho_e2e_max_candidates),
        max_scans=int(args.max_scans),
        preserve_specuni_cross_channel=True,
        consensus_mode=str(args.consensus_mode),
        v11_pl_weight=float(args.v11_pl_weight),
    )
    ortho_ckpts_resolved: OrthogonalPhysicsCheckpoints | None = None
    if ortho_enabled:
        if ortho_pkg is not None:
            ortho_ckpts_resolved = OrthogonalPhysicsCheckpoints.from_package_v7(
                ortho_pkg,
                e2e_ckpt=args.ortho_e2e_ckpt,
                tc_ckpt=args.ortho_tc_ckpt,
                tcv2_ckpt=args.ortho_tcv2_ckpt,
                fwd40_ckpt=args.ortho_fwd5_ckpt,
                fwd45_ckpt=args.ortho_fwd45_ckpt,
            )
        else:
            exp_engs = frozenset(
                k
                for k, v in (
                    ("e2e", args.ortho_e2e_ckpt),
                    ("tc", args.ortho_tc_ckpt),
                    ("tcv2", args.ortho_tcv2_ckpt),
                    ("fwd40", args.ortho_fwd5_ckpt),
                    ("fwd45", args.ortho_fwd45_ckpt),
                )
                if v is not None
            )
            ortho_ckpts_resolved = OrthogonalPhysicsCheckpoints(
                e2e_ckpt=args.ortho_e2e_ckpt,
                tc_ckpt=args.ortho_tc_ckpt,
                tcv2_ckpt=args.ortho_tcv2_ckpt,
                fwd40_ckpt=args.ortho_fwd5_ckpt,
                fwd45_ckpt=args.ortho_fwd45_ckpt,
                explicit_engines=exp_engs,
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Strict Dev H2 zero-exposure contract: ALWAYS keep quarantine=True!
    cfg = V10NativeConfig(
        top_k=int(args.top_k),
        k_member=int(args.k_member),
        k_written=int(args.k_written),
        k_edit=int(args.k_edit),
        chunk_k=32,
        batch_queries=int(args.batch_queries),
        s_max=int(args.max_scans),
        c1_min_prob=float(args.c1_min_prob),
        rag_delta_cap=args.rag_delta_cap,
        quarantine=True,
        decision=V10NativeDecisionParams(
            w_s2=float(args.w_s2),
            w_fh=float(args.w_fh),
            w_fh_hm=float(args.w_fh_hm),
        ),
        orthogonal_physics=ortho_cfg,
    )
    assert cfg.quarantine is True, "Sealed H2 dev gate MUST keep quarantine=True!"

    # Load exact same slot_fill.parquet used by v8-release on H2
    slots_raw = pl.read_parquet(V8_H2_DIR / "v7fix/slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    # Attach formula (and pre-writer s2 when opt-in w_s2 > 0 or v11-Unify bundle enabled) from ranked.parquet
    need_s2 = float(args.w_s2) > 0.0 or args.v11_unify_bundle is not None
    r_cols = ["qid", "ik14", "formula"] + (["score"] if need_s2 else [])
    ranked_meta = (
        pl.read_parquet(V8_H2_DIR / "v7fix/ranked.parquet", columns=r_cols)
        .with_columns(pl.col("qid").cast(pl.Int64))
        .unique(["qid", "ik14"], keep="first")
    )
    if need_s2:
        ranked_meta = ranked_meta.with_columns(pl.col("score").cast(pl.Float64).alias("s2")).drop("score")
    join_cols = [c for c in ("formula", "s2") if c in ranked_meta.columns and c not in slots_raw.columns]
    if join_cols:
        slots = slots_raw.join(ranked_meta.select("qid", "ik14", *join_cols), on=["qid", "ik14"], how="left", validate="m:1")
    else:
        slots = slots_raw
    if "smiles" in slots.columns:
        slots = _fill_missing_formulas_by_smiles(slots)

    pack_queries = pl.read_parquet(H2_EVAL_DIR / "iso_pack/queries.parquet", columns=["qid", "spectra"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )

    # Load strict V4 zero-exposure embargo + all H2 truth keys so BOTH Flash RAG and C1 library have ZERO H2 leakage!
    v4_blocked_p = _DATA_ROOT / "data/tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
    v4_blocked = set(pl.read_parquet(v4_blocked_p, columns=["metric_key"])["metric_key"].drop_nulls().to_list())
    h2_truth_keys = set(
        pl.read_parquet(H2_EVAL_DIR / "queries.parquet", columns=["key"])["key"].drop_nulls().to_list()
    )
    h2_exclude_keys = v4_blocked | h2_truth_keys

    args.out.mkdir(parents=True, exist_ok=True)
    clean_flash_p, flash_filter_tel = _filter_flash_hits_zero_exposure(
        H2_EVAL_DIR / "s1_work/analogs.parquet",
        flash_corpus,
        h2_exclude_keys,
        args.out / "h2_v4_clean_flash_analogs.parquet",
    )

    serve_out = args.out / "v10_serve"
    t0 = time.monotonic()
    fh_tel: dict | None = None
    km_pre: dict[str, str] | None = None
    with usage.Scope() as scope:
        pre_slate: pl.DataFrame | None = None
        if args.fh_writer_ckpt is not None and args.fh_index_dir is not None:
            from casmi.spectra import SpectrumStore
            from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack

            fh_queries = (
                cap_query_spectra_for_pack(
                    pack_queries,
                    SpectrumStore(H2_EVAL_DIR / "test_store/spectra_store"),
                    max_scans=int(args.max_scans),
                )
                if int(args.max_scans) > 0
                else pack_queries
            )
            pre_slate, km_pre = select_v10_native_slate(
                slots,
                k=cfg.top_k,
                k_member=cfg.k_member,
                k_written=cfg.k_written,
                k_edit=cfg.k_edit,
                workers=workers,
                keep_s2=(float(cfg.decision.w_s2) > 0.0),
            )
            fh_cfg = FormulaHeadV11Config(
                enabled=True,
                enable_db_rescue=not bool(args.fh_disable_db_rescue),
                rescue_top_k=int(args.fh_rescue_top_k),
                rescue_min_prob=float(args.fh_rescue_min_prob),
                max_rescue_per_query=int(args.fh_max_rescue_per_query),
                max_total_k_after_rescue=int(args.fh_max_total_k),
            )
            pre_slate, _, km_pre, fh_tel = run_v11_formula_head_and_rescue(
                pre_slate=pre_slate,
                slots_df=slots,
                pack_queries=fh_queries,
                query_store_dir=H2_EVAL_DIR / "test_store/spectra_store",
                writer_v5_ckpt=args.fh_writer_ckpt,
                formula_index_dir=args.fh_index_dir,
                device=device,
                db_structures_path=args.fh_db_structures,
                inverse_ckpt=args.fh_inverse_ckpt,
                key_map=km_pre,
                workers=workers,
                cfg=fh_cfg,
                force_fp16=True,
            )

        summary = serve_v10_native(
            slots=slots,
            preselected_slate=pre_slate,
            pack_queries=pack_queries,
            spectra_dir=H2_EVAL_DIR / "iso_pack/spectra",
            ckpt_paths=ckpt_paths,
            device=device,
            out_dir=serve_out,
            config=cfg,
            workers=workers,
            query_store_dir=H2_EVAL_DIR / "test_store/spectra_store",
            reference_root=lib_dir if use_specembed else flash_corpus,
            hybrid_hits=clean_flash_p,
            hybrid_queries=H2_EVAL_DIR / "analog_queries.parquet",
            specembed_ckpt=se_ckpt,
            specembed_index_dir=se_idx,
            flash_reference_root=flash_corpus if use_specembed else None,
            rag_exclude_keys=h2_exclude_keys,
            c1_ckpt=c1_ckpt,
            c1_corpus_dir=lib_dir,
            c1_exclude_keys=h2_exclude_keys,
            c1_allow_cross_polarity=True,
            force_fp16=True,
            ortho_ckpts=ortho_ckpts_resolved,
            ortho_package_v7=ortho_pkg,
            ortho_tcv2_ckpt=args.ortho_tcv2_ckpt,
            v11_pl_config=args.v11_pl_config,
        )

    # Verify 0 NaNs & 100% coverage on every scored column
    scored_slate = pl.read_parquet(serve_out / "scored_slate.parquet")
    check_cols = ["specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "v10_score"]
    if "c1_prob" in scored_slate.columns:
        check_cols.append("c1_prob")
    if ortho_enabled:
        check_cols.append("phys_consensus")
        if ortho_cfg.w_e2e > 0.0:
            check_cols.append("phys_e2e_tta")
        if ortho_cfg.w_tc > 0.0:
            check_cols.append("phys_tc_tta_norag")
            if ortho_cfg.tc_use_rag:
                check_cols.append("phys_tc_v3_rag")
        if ortho_cfg.w_tcv2 > 0.0 or (ortho_cfg.consensus_mode in ("v11_b4", "v11_hybrid50") and args.ortho_tcv2_ckpt is not None):
            check_cols.append("phys_tcv2_norag")
        if ortho_cfg.w_fwd40 > 0.0:
            check_cols.append("phys_fwd40_bilat")
        if ortho_cfg.w_fwd45 > 0.0 or args.ortho_fwd45_ckpt is not None:
            check_cols.append("phys_fwd45_tta_ll")
    nonfinite_counts = {
        c: int((~np.isfinite(scored_slate[c].to_numpy().astype(np.float64))).sum())
        for c in check_cols
        if c in scored_slate.columns
    }
    if any(v > 0 for v in nonfinite_counts.values()):
        raise RuntimeError(f"H2 nonfinite values detected: {nonfinite_counts}")

    # Optional v11-Unify / v12-CommonKey full-slot_fill issuance (primary arm when enabled)
    v11_unify_top25_p: Path | None = None
    v11_unify_diag: dict | None = None
    if args.v11_unify_bundle is not None:
        from casmi.absent import slotfill
        from casmi.spectra import SpectrumStore
        from casmi.v8_unify.common_key import (
            CommonKeyBundle,
            extract_query_meta_from_store,
            is_common_key_bundle_path,
            score_common_key_on_slot_fill,
        )
        from casmi.v8_unify.decision import load_bundle, score_v11_unify_on_slot_fill

        sf_p = args.slot_fill_weights or (_DATA_ROOT / "data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json")
        sf_weights = slotfill.Weights.load(sf_p)
        if is_common_key_bundle_path(args.v11_unify_bundle):
            ck_bundle = CommonKeyBundle.load(args.v11_unify_bundle)
            active_qids = scored_slate["qid"].unique().to_list()
            q_meta_h2 = extract_query_meta_from_store(
                pack_queries.filter(pl.col("qid").is_in(active_qids)),
                SpectrumStore(H2_EVAL_DIR / "test_store/spectra_store"),
            )
            v11_top25, v11_sc, _, v11_unify_diag, _ = score_common_key_on_slot_fill(
                slots,
                scored_slate,
                ck_bundle,
                sf_weights,
                query_meta=q_meta_h2,
                key_map=km_pre,
                k=cfg.top_slots,
                workers=workers,
                strict_required_engines=True,
            )
        else:
            v11_bundle = load_bundle(args.v11_unify_bundle)
            v11_top25, v11_sc, v11_unify_diag = score_v11_unify_on_slot_fill(
                slots,
                scored_slate,
                v11_bundle,
                sf_weights,
                key_map=km_pre,
                k=cfg.top_slots,
                workers=workers,
            )
        nonfinite_counts["v11_unify_score"] = int((~np.isfinite(v11_sc)).sum())
        if nonfinite_counts["v11_unify_score"] > 0:
            raise RuntimeError(f"H2 v11-Unify nonfinite values: {nonfinite_counts['v11_unify_score']}")
        v11_unify_top25_p = serve_out / "v11_unify_top25.parquet"
        v11_top25.write_parquet(v11_unify_top25_p)

    # Also evaluate Alt4 solo from the EXACT SAME pass (zero extra GPU compute!) when ortho is enabled
    solo_top25_p: Path | None = None
    solo_diag: dict | None = None
    if ortho_enabled and "phys_consensus" in scored_slate.columns:
        solo_slate = scored_slate.drop("phys_consensus")
        _, solo_top25, _, solo_diag = allocate_v10_native_slots(
            solo_slate,
            params=cfg.decision,
            top_slots=cfg.top_slots,
            workers=workers,
            preserve_specuni_cross_channel=True,
        )
        solo_top25_p = serve_out / "alt4_solo_top25.parquet"
        solo_top25.write_parquet(solo_top25_p)

    # Apples-to-apples distinct metric_key MRR@25 on ALL 407 H2 queries (406 readable + 1 unreadable at RR=0)
    q_all = pl.read_parquet(H2_EVAL_DIR / "queries.parquet", columns=["qid", "key", "stratum", "family"]).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    arm_top25: dict[str, Path] = {
        "v7fix": V8_H2_DIR / "v7fix/v7fix_top25.parquet",
        "v8_e0": V8_H2_DIR / "eval/e0_all3_fast_lean_top25.parquet",
        "v10_winner": v11_unify_top25_p if v11_unify_top25_p is not None else (serve_out / "top25.parquet"),
    }
    if v11_unify_top25_p is not None:
        arm_top25["v10_base"] = serve_out / "top25.parquet"
    if solo_top25_p is not None:
        arm_top25["alt4_solo"] = solo_top25_p

    mk_cache: dict[str, str | None] = {}

    def rr_per_query(t25_p: Path) -> tuple[pl.DataFrame, int]:
        t25 = pl.read_parquet(t25_p).with_columns(pl.col("qid").cast(pl.Int64)).explode("smiles")
        t25 = t25.with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
        for s in t25["smiles"].unique().to_list():
            if s is not None and s not in mk_cache:
                mk_cache[s] = metric_key(s)
        t25 = t25.with_columns(mk=pl.col("smiles").replace_strict(mk_cache, default=None))
        dup = int(t25.group_by("qid").agg((pl.col("mk").n_unique() < pl.len()).alias("d"))["d"].sum())
        j = t25.join(q_all.select("qid", "key"), on="qid", how="left")
        rr = (
            j.with_columns(hit=(pl.col("mk") == pl.col("key")))
            .group_by("qid")
            .agg(
                pl.when(pl.col("hit").any())
                .then(1.0 / pl.col("rank").filter(pl.col("hit")).min())
                .otherwise(0.0)
                .alias("rr")
            )
        )
        return rr, dup

    qdf = q_all.clone()
    dup_counts: dict[str, int] = {}
    for name, p_t25 in arm_top25.items():
        rr, dup = rr_per_query(p_t25)
        dup_counts[name] = dup
        qdf = qdf.join(rr.rename({"rr": f"rr_{name}"}), on="qid", how="left").with_columns(
            pl.col(f"rr_{name}").fill_null(0.0)
        )

    readable_qids = set(pack_queries["qid"].to_list())
    qdf_read = qdf.filter(pl.col("qid").is_in(sorted(readable_qids)))

    if use_specembed:
        v4_leak = int((summary.get("union_rag") or {}).get("v4_leak_check", -1)) + int(flash_filter_tel["v4_leak_check"])
    else:
        v4_leak = int(flash_filter_tel["v4_leak_check"])
    if v4_leak != 0:
        raise RuntimeError(f"H2 zero-exposure violation: v4_leak_check={v4_leak}")

    comparisons: dict[str, dict] = {
        "v10_vs_v8_e0": {
            "all_407": _paired_family_bootstrap(qdf, "rr_v10_winner", "rr_v8_e0"),
            "readable_406": _paired_family_bootstrap(qdf_read, "rr_v10_winner", "rr_v8_e0"),
            "by_stratum": {
                st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_v10_winner", "rr_v8_e0")
                for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
            },
        },
        "v10_vs_v7fix": {
            "all_407": _paired_family_bootstrap(qdf, "rr_v10_winner", "rr_v7fix"),
            "readable_406": _paired_family_bootstrap(qdf_read, "rr_v10_winner", "rr_v7fix"),
            "by_stratum": {
                st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_v10_winner", "rr_v7fix")
                for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
            },
        },
    }
    if solo_top25_p is not None:
        comparisons["alt4_solo_vs_v8_e0"] = {
            "all_407": _paired_family_bootstrap(qdf, "rr_alt4_solo", "rr_v8_e0"),
            "readable_406": _paired_family_bootstrap(qdf_read, "rr_alt4_solo", "rr_v8_e0"),
            "by_stratum": {
                st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_alt4_solo", "rr_v8_e0")
                for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
            },
        }
        comparisons["v10_vs_alt4_solo"] = {
            "all_407": _paired_family_bootstrap(qdf, "rr_v10_winner", "rr_alt4_solo"),
            "readable_406": _paired_family_bootstrap(qdf_read, "rr_v10_winner", "rr_alt4_solo"),
            "by_stratum": {
                st: _paired_family_bootstrap(qdf.filter(pl.col("stratum") == st), "rr_v10_winner", "rr_alt4_solo")
                for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
            },
        }

    # Aggregate-only delta vs v10.6 (0.64631) and v11.0 (0.65060 / 0.65867) from saved aggregate reports
    def _agg_delta_vs(rep_path: Path, key_label: str) -> dict | None:
        if not rep_path.is_file():
            return None
        ref_rep = json.loads(rep_path.read_text())
        ref_all = float(ref_rep["metrics_all_407"]["v10_winner"]["mrr25"])
        ref_read = float(ref_rep["metrics_readable_406"]["v10_winner"]["mrr25"])
        cur_all = float(qdf["rr_v10_winner"].mean())
        cur_read = float(qdf_read["rr_v10_winner"].mean())
        ref_strata = {
            st: float(ref_rep["comparisons"]["v10_vs_v8_e0"]["by_stratum"][st]["arm"])
            for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
        }
        cur_strata = {
            st: round(float(qdf.filter(pl.col("stratum") == st)["rr_v10_winner"].mean()), 5)
            for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
        }
        return {
            "all_407": {key_label: ref_all, "arm": round(cur_all, 5), "delta": round(cur_all - ref_all, 5)},
            "readable_406": {key_label: ref_read, "arm": round(cur_read, 5), "delta": round(cur_read - ref_read, 5)},
            "by_stratum": {
                st: {key_label: ref_strata[st], "arm": cur_strata[st], "delta": round(cur_strata[st] - ref_strata[st], 5)}
                for st in ("H2-EnvedaExt", "H2-ExtZeroCE", "H2-MultiplexHeavy")
            },
        }

    vs_v106_agg = _agg_delta_vs(V106_H2_REPORT, "v106")
    vs_v110_agg = _agg_delta_vs(V110_H2_REPORT, "v110")

    # Extract key runtime / RAG / quarantine / VRAM telemetry directly at top-level
    su_tel = summary.get("specuni") or {}
    c1_tel = summary.get("c1_live") or {}
    lib_tel = summary.get("library_live") or {}
    ortho_tel = summary.get("orthogonal_physics") or {}
    ortho_engs = ortho_tel.get("engines") or {}
    e2e_tel = ortho_engs.get("e2e_tta") or {}
    tc_tel = ortho_engs.get("treecross_tta_norag") or {}
    peak_vram_gib = max(
        [
            float(su_tel.get("peak_vram_gib", 0.0) or 0.0),
            float(c1_tel.get("peak_vram_gib", 0.0) or 0.0),
            float(ortho_tel.get("peak_vram_gib", 0.0) or 0.0),
            float((fh_tel or {}).get("peak_vram_gib", 0.0) or 0.0),
            float((summary.get("union_rag") or {}).get("peak_vram_gib", 0.0) or 0.0),
        ]
    )
    wall_s = round(time.monotonic() - t0, 2)

    results = {
        "format": "casmi-v10-release-h2-oneshot-milestone-v4",
        "policy": "ONE-SHOT zero-shot sealed H2 milestone read; zero tuning / zero error inspection / zero iteration",
        "arm_name": args.arm_name,
        "rag_mode": "union_specembed" if use_specembed else "flash_only",
        "h2_exclude_keys_count": len(h2_exclude_keys),
        "flash_filter": flash_filter_tel,
        "v4_leak_check": v4_leak,
        "nonfinite_counts": nonfinite_counts,
        "n_nans": int(sum(nonfinite_counts.values())),
        "scored_rows": int(scored_slate.height),
        "ckpts": [str(p) for p in ckpt_paths],
        "c1_ckpt": str(c1_ckpt),
        "c1_min_prob": float(args.c1_min_prob),
        "quarantine": bool(cfg.quarantine),
        "n_quarantined": int(c1_tel.get("n_quarantined", 0) or 0),
        "n_vetoed_rag": int(lib_tel.get("vetoed_rows", 0) or 0),
        "has_library_sidecar": {
            "specuni": bool(su_tel.get("has_library_sidecar", False)),
            "e2e_tta": bool(e2e_tel.get("has_library_sidecar", False)) if e2e_tel else None,
        },
        "tc_rag_enabled": bool(tc_tel.get("rag_enabled", False)) if tc_tel else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "w_s2": float(args.w_s2),
        "w_fh": float(args.w_fh),
        "w_fh_hm": float(args.w_fh_hm),
        "specembed_ckpt": str(se_ckpt) if se_ckpt is not None else None,
        "ortho_e2e_ckpt": str(args.ortho_e2e_ckpt) if args.ortho_e2e_ckpt is not None else None,
        "ortho_tc_ckpt": str(args.ortho_tc_ckpt) if args.ortho_tc_ckpt is not None else None,
        "ortho_tcv2_ckpt": str(args.ortho_tcv2_ckpt) if args.ortho_tcv2_ckpt is not None else None,
        "ortho_fwd5_ckpt": str(args.ortho_fwd5_ckpt) if args.ortho_fwd5_ckpt is not None else None,
        "ortho_fwd45_ckpt": str(args.ortho_fwd45_ckpt) if args.ortho_fwd45_ckpt is not None else None,
        "v11_pl_config": str(args.v11_pl_config) if args.v11_pl_config is not None else None,
        "v11_unify_bundle": str(args.v11_unify_bundle) if args.v11_unify_bundle is not None else None,
        "formula_head": fh_tel,
        "library_root": str(lib_dir),
        "flash_corpus_dir": str(flash_corpus),
        "orthogonal_physics": ortho_cfg.to_dict(),
        "dup_metric_keys": dup_counts,
        "dup_metric_key_qids": int((v11_unify_diag or {}).get("dup_metric_key_qids", dup_counts.get("v10_winner", 0))),
        "metrics_all_407": {
            name: _metrics_from_rr(qdf[f"rr_{name}"].to_numpy()) for name in arm_top25
        },
        "metrics_readable_406": {
            name: _metrics_from_rr(qdf_read[f"rr_{name}"].to_numpy()) for name in arm_top25
        },
        "vs_v106_aggregate": vs_v106_agg,
        "vs_v110_aggregate": vs_v110_agg,
        "comparisons": comparisons,
        "v11_unify_decision": v11_unify_diag,
        "alt4_solo_decision": solo_diag,
        "serve_summary": summary,
        "wall_s": wall_s,
        "usage": scope.report(),
    }
    receipt.write(args.out / "h2_v10_milestone_report.json", results)
    # Also emit a verify_release_invariants.py --dev-eval compatible stage receipt (aggregate-only)
    h2_stage_receipt = {
        "format": "casmi-v10-stage-v1",
        "zero_lgbm": float(cfg.decision.w_s2) == 0.0 and args.v11_unify_bundle is None,
        "w_s2": float(cfg.decision.w_s2),
        "v11_unify_bundle": str(args.v11_unify_bundle) if args.v11_unify_bundle is not None else None,
        "zero_legacy_engines": not cfg.orthogonal_physics.enabled,
        "orthogonal_physics": cfg.orthogonal_physics.to_dict(),
        "formula_head": fh_tel,
        "v4_leak_check": v4_leak,
        "decision": {"v11_unify": v11_unify_diag, "v10_base": summary.get("decision")} if v11_unify_diag else summary.get("decision"),
        "shards": [summary],
        "wall_s": wall_s,
    }
    receipt.write(args.out / "h2_dev_stage_receipt.json", h2_stage_receipt)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
