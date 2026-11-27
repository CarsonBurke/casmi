"""Full-scale timed `active-v7` 7-engine + `Stage2V5Ranker` + 3-engine C3 T4-FP16 benchmark (`N=160` S2, `N=64` C3).

Runs strictly from staged `package-v7/` in isolated `python -I -B` subprocesses under T4 SM75 FP16 emulation
(`--force-fp16`, `_can_flex_cascade=False`, `compile_iso=False`, Flash/CuDNN SDP disabled) on real stratified W1
queries (`K=128` Stage-2 rows; `40%` C3 admission rate at `equal_48`), separating fixed startup/compile overhead
from marginal CPU and GPU per-query cost to project the 2,000-query Kaggle T4 (9h / 15 GiB VRAM / 30 GiB RAM) budget.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.c3_issuance import acquire, head  # noqa: E402
from casmi.metric import MAX_RANK  # noqa: E402
from casmi.omni.serve import readable_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.kaggle.c3_v7_full_rehearsal import (  # noqa: E402
    _ensure_stage2_bundle,
    _isolated_runner,
    _load_bundle_pipeline,
)

DEFAULT_BUNDLE = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v7"
DEFAULT_OUT = ROOT / "data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-scale-160q-t4"
DEFAULT_W1_PACK = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
DEFAULT_W1_DRAWINGS = ROOT / "data/tmp/iso_rag_20261124/eval-w1-input/drawings.parquet"
DEFAULT_W1_LIB_SIDECAR = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars/w1-r25"
DEFAULT_W1_LIB_INPUTS = ROOT / "data/tmp/iso_rag_20261124/eval-w1-input"
DEFAULT_W1_LIB_TOPO = ROOT / "data/tmp/iso_rag_20261125/e2e-topology-w1-full/w1-r25/topology"
DEFAULT_CORPUS_SPECTRA = ROOT / "data/corpus/spectra_store"

KAGGLE_LIMIT_S = 9 * 3600  # 32,400 s
# Empirical cold-start/compile floors measured on N=4 (mlq 27718) for ListReader & Omni V4 Inductor warmup
FIXED_WRITERS_DB_S = 46.0
FIXED_C3_RESCORE_S = 46.0
FIXED_OMNI_COMPILE_S = 35.0


def _extrapolate_budget(
    *,
    n_s2: int,
    n_c3: int,
    s2: dict,
    c3_w: dict,
    c3_v: dict,
    target_queries: int = 2000,
) -> dict:
    """Compute hardware-separated (fixed + CPU marginal + GPU marginal) 2,000-query Kaggle T4 projections."""
    # Stage-2 decomposition (measured on n_s2 queries x K=128)
    s2_cpu_s = (
        float(s2.get("prep_pack_cpu_s", 0.0))
        + float(s2.get("fp_sidecar_cpu_s", 0.0))
        + float(s2.get("library_prep_cpu_s", 0.0))
        + float(s2["e2e_norag"].get("prep_s", 0.0))
        + float(s2["e2e_norag"].get("loader_wait_s", 0.0))
        + (float(s2["e2e_rag"].get("prep_s", 0.0)) + float(s2["e2e_rag"].get("loader_wait_s", 0.0)) if s2.get("e2e_rag") else 0.0)
        + float(s2["forward"].get("cand_store_cpu_s", 0.0))
        + float(s2["writers_db"].get("analog_cpu_s", 0.0))
        + float(s2["writers_db"].get("write_cands_cpu_s", 0.0))
        + float(s2["stage2_v5_ranker"].get("wall_s", 0.0))
    )
    wdb_v5_v4_s = float(s2["writers_db"].get("v5_s", 0.0)) + float(s2["writers_db"].get("v4_s", 0.0))
    s2_fixed_s = (
        min(FIXED_WRITERS_DB_S, wdb_v5_v4_s)
        + float(s2["forward"].get("load_s", 0.0))
        + float(s2["treecross"].get("load_s", 0.0))
    )
    s2_gpu_s = (
        max(0.0, float(s2["e2e_norag"]["wall_s"]) - float(s2["e2e_norag"].get("prep_s", 0.0)) - float(s2["e2e_norag"].get("loader_wait_s", 0.0)))
        + (
            max(0.0, float(s2["e2e_rag"]["wall_s"]) - float(s2["e2e_rag"].get("prep_s", 0.0)) - float(s2["e2e_rag"].get("loader_wait_s", 0.0)))
            if s2.get("e2e_rag")
            else 0.0
        )
        + float(s2["forward"].get("gpu_infer_s", 0.0))
        + float(s2["treecross"].get("infer_s", 0.0))
        + max(0.0, wdb_v5_v4_s - min(FIXED_WRITERS_DB_S, wdb_v5_v4_s))
    )
    # Catch any small unattributed Stage-2 overhead conservatively as CPU
    s2_unattr = max(0.0, float(s2["wall_s"]) - (s2_fixed_s + s2_cpu_s + s2_gpu_s))
    s2_cpu_s += s2_unattr

    # C3 decomposition (measured on n_c3 queries)
    tm = c3_w.get("timings", {})
    c3_cpu_s = (
        float(tm.get("setup_analog_cpu_s", 0.0))
        + float(tm.get("seed_bank_s", 0.0)) * 0.5
        + float(tm.get("cd2_prep_cpu_s", 0.0))
        + float(tm.get("cd2_canon_cpu_s", 0.0))
        + float(tm.get("dedup_canon_cpu_s", 0.0))
        + float(tm.get("rescore_write_cpu_s", 0.0))
    )
    c3_rs_tot = float(tm.get("rescore_v5_gpu_s", 0.0)) + float(tm.get("rescore_v4_gpu_s", 0.0))
    omni_wall = float(c3_v.get("wall_s", 0.0))
    omni_fixed = min(FIXED_OMNI_COMPILE_S, omni_wall)
    c3_fixed_s = min(FIXED_C3_RESCORE_S, c3_rs_tot) + omni_fixed
    c3_gpu_s = (
        float(tm.get("formula_head_gpu_s", 0.0))
        + float(tm.get("seed_bank_s", 0.0)) * 0.5
        + float(tm.get("v5_decode_gpu_s", 0.0))
        + float(tm.get("v4_decode_gpu_s", 0.0))
        + float(tm.get("cd2_decode_gpu_s", 0.0))
        + max(0.0, c3_rs_tot - min(FIXED_C3_RESCORE_S, c3_rs_tot))
        + max(0.0, omni_wall - omni_fixed)
    )
    c3_unattr = max(0.0, (float(c3_w.get("wall_s", 0.0)) + omni_wall) - (c3_fixed_s + c3_cpu_s + c3_gpu_s))
    c3_cpu_s += c3_unattr

    s2_cpu_per_q = s2_cpu_s / max(1, n_s2)
    s2_gpu_per_q = s2_gpu_s / max(1, n_s2)
    c3_cpu_per_q = c3_cpu_s / max(1, n_c3)
    c3_gpu_per_q = c3_gpu_s / max(1, n_c3)
    fixed_total_s = s2_fixed_s + c3_fixed_s

    scenarios = {}
    for label, c3_frac in (("c3_20pct_400q", 0.20), ("c3_35pct_700q", 0.35), ("c3_50pct_1000q", 0.50)):
        q_c3 = int(round(target_queries * c3_frac))
        cpu_2k = target_queries * s2_cpu_per_q + q_c3 * c3_cpu_per_q
        gpu_2k = target_queries * s2_gpu_per_q + q_c3 * c3_gpu_per_q
        proj = {}
        for mode, cpu_mult, gpu_mult, fix_mult in (
            ("rtx5090_fp16_measured", 1.0, 1.0, 1.0),
            ("kaggle_1xT4_optimistic_4xGPU_1.25xCPU", 1.25, 4.0, 2.0),
            ("kaggle_1xT4_conservative_6xGPU_1.5xCPU", 1.5, 6.0, 2.5),
            ("kaggle_2xT4_conservative_sharded", 1.5, 3.2, 2.5),
        ):
            tot_s = fixed_total_s * fix_mult + cpu_2k * cpu_mult + gpu_2k * gpu_mult
            proj[mode] = {
                "total_s": round(tot_s, 1),
                "total_hours": round(tot_s / 3600.0, 2),
                "pct_of_9h_limit": round(100.0 * tot_s / KAGGLE_LIMIT_S, 1),
                "fits_9h": bool(tot_s <= KAGGLE_LIMIT_S),
            }
        scenarios[label] = {
            "target_s2_queries": target_queries,
            "target_c3_queries": q_c3,
            "rtx5090_cpu_2k_s": round(cpu_2k, 1),
            "rtx5090_gpu_2k_s": round(gpu_2k, 1),
            "projections": proj,
        }

    return {
        "measured_decomposition_s": {
            "stage2": {
                "n_queries": n_s2,
                "fixed_s": round(s2_fixed_s, 2),
                "cpu_s": round(s2_cpu_s, 2),
                "gpu_s": round(s2_gpu_s, 2),
                "cpu_per_query_s": round(s2_cpu_per_q, 4),
                "gpu_per_query_s": round(s2_gpu_per_q, 4),
            },
            "c3_lane": {
                "n_queries": n_c3,
                "fixed_s": round(c3_fixed_s, 2),
                "cpu_s": round(c3_cpu_s, 2),
                "gpu_s": round(c3_gpu_s, 2),
                "cpu_per_query_s": round(c3_cpu_per_q, 4),
                "gpu_per_query_s": round(c3_gpu_per_q, 4),
            },
        },
        "kaggle_2000q_scenarios": scenarios,
    }


def run_scale_bench(
    *,
    bundle: Path = DEFAULT_BUNDLE,
    out_dir: Path = DEFAULT_OUT,
    w1_pack: Path = DEFAULT_W1_PACK,
    w1_drawings: Path = DEFAULT_W1_DRAWINGS,
    w1_lib_sidecar: Path = DEFAULT_W1_LIB_SIDECAR,
    w1_lib_inputs: Path = DEFAULT_W1_LIB_INPUTS,
    w1_lib_topo: Path = DEFAULT_W1_LIB_TOPO,
    corpus_spectra: Path = DEFAULT_CORPUS_SPECTRA,
    stage2_bundle: Path | None = None,
    reuse_stage2: Path | None = None,
    n_queries: int = 160,
    n_c3_queries: int = 64,
    k_limit: int = 128,
    workers: int = 4,
    force_fp16: bool = True,
) -> dict:
    t0 = time.monotonic()
    reusing = reuse_stage2 is not None
    if out_dir.exists() and not reusing:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v7_pipe = _load_bundle_pipeline(bundle)
    manifest = v7_pipe.verify_v7_bundle(bundle)
    s2_bundle = _ensure_stage2_bundle(bundle, out_dir, stage2_bundle)
    runner = _isolated_runner(out_dir / ".casmi-cache", out_dir / ".numba-cache")

    with usage.Scope() as scope:
        # Phase 1: Full 4-engine Stage-2 + Stage2V5Ranker on N stratified W1 queries x K=128 (or reuse verified pass)
        s2_out = reuse_stage2 if reuse_stage2 is not None else (out_dir / "stage2-7eng")
        if reuse_stage2 is None:
            fp16_args = () if force_fp16 else ("--native-bf16",)
            runner(
                bundle,
                (str(bundle / "kaggle/writer/v7_stage2_infer.py"),),
                "--bundle", bundle,
                "--iso-pack", w1_pack,
                "--query-store", corpus_spectra,
                "--out", s2_out,
                "--stage2-bundle", s2_bundle,
                "--prebuilt-pack",
                "--drawings", w1_drawings,
                "--library-sidecar", w1_lib_sidecar,
                "--library-inputs", w1_lib_inputs,
                "--library-topology", w1_lib_topo,
                "--stratified",
                "--n-queries", n_queries,
                "--k-limit", k_limit,
                "--workers", workers,
                *fp16_args,
                timeout=2400,
            )
        s2_proof = json.loads((s2_out / "stage2-inference.json").read_text())
        s2_ranked_path = s2_out / "stage2_ranked.parquet"
        if receipt.file_digest(s2_ranked_path) != s2_proof["outputs"]["stage2_ranked.parquet"]:
            raise ValueError("Stage2-v5.2 output digest mismatch")
        s2_ranked = pl.read_parquet(s2_ranked_path)

        # Phase 2: Route top n_c3_queries by live e2e_p_absent into 3-engine C3 + Omni V4 + V7Placement!
        q_pabs = (
            s2_ranked.group_by("qid")
            .agg(pl.col("e2e_p_absent").first().cast(pl.Float64).alias("p_absent"))
            .sort(["p_absent", "qid"], descending=[True, False])
            .head(n_c3_queries)
        )
        c3_qids = q_pabs["qid"].cast(pl.UInt32).to_list()
        pabs_map = dict(zip(q_pabs["qid"].cast(pl.UInt32).to_list(), q_pabs["p_absent"].to_list(), strict=True))

        q_raw = pl.read_parquet(w1_pack / "queries.parquet").select(pl.col("qid").cast(pl.UInt32), "spectra")
        queries_c3 = q_raw.filter(pl.col("qid").is_in(c3_qids)).sort("qid")
        store = SpectrumStore(corpus_spectra)
        domains = pl.read_parquet(corpus_spectra / "meta.parquet", columns=["domain"]).to_series().to_numpy()
        ce = np.load(corpus_spectra / "ce.npy", mmap_mode="r", allow_pickle=False)
        readable = readable_queries(queries_c3.select("qid", pl.col("spectra").cast(pl.List(pl.Int64))), store, pl.UInt32)
        route_df = readable.select("qid", "spectra").with_columns(
            pl.col("qid").replace_strict(pabs_map, default=0.80, return_dtype=pl.Float64).clip(0.01, 0.99).alias("p_absent")
        )
        route_path = out_dir / "route.parquet"
        route_df.write_parquet(route_path)
        admitted = acquire(route_df, readable, domains, ce).with_columns(pl.lit(True).alias("admit"))

        parent_cols = [
            pl.col("qid").cast(pl.UInt32), "ik14", "smiles", "formula", pl.col("score").cast(pl.Float64),
            *(pl.col(c).cast(pl.Float64) for c in ("writer_v5", "writer") if c in s2_ranked.columns),
        ]
        parent_for_c3 = s2_ranked.filter(pl.col("qid").cast(pl.UInt32).is_in(c3_qids)).select(parent_cols)
        parent_c3_path = out_dir / "stage2_parent_for_c3.parquet"
        parent_for_c3.write_parquet(parent_c3_path)
        incumbent = head(parent_for_c3, admitted, workers)
        baseline = incumbent.group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK)).sort("qid")

        q_view = out_dir / "test_view"
        if q_view.exists():
            shutil.rmtree(q_view)
        q_view.mkdir(parents=True, exist_ok=True)
        queries_c3.write_parquet(q_view / "queries.parquet")
        (q_view / "spectra_store").symlink_to(corpus_spectra.resolve())
        c3_out_dir = out_dir / "c3-lane"
        if c3_out_dir.exists():
            shutil.rmtree(c3_out_dir)

        def _read_json(p: Path) -> dict:
            return json.loads(p.read_text())

        def _checked(p: Path, expected: dict) -> None:
            if receipt.file_digest(p) != expected:
                raise ValueError(f"artifact digest mismatch for {p}")

        t_c3 = time.monotonic()
        ordered, c3_summary, c3_proofs = v7_pipe.run_v7_c3(
            bundle=bundle,
            test=q_view,
            parent_path=parent_c3_path,
            parent=parent_for_c3,
            baseline=baseline,
            route=route_path,
            admitted=admitted,
            out=out_dir / "c3-lane",
            workers=workers,
            subprocess_read=runner,
            read=_read_json,
            checked=_checked,
            force_fp16=force_fp16,
        )
        c3_total_wall_s = round(time.monotonic() - t_c3, 2)
        v7_pipe.verify_v7_bundle(bundle)

    c3_writer_proof = _read_json(c3_proofs["v7_writer"])
    c3_ver_proof = _read_json(c3_proofs["v7_verifier"])
    s2_cfg = s2_proof["config"]
    c3_w_cfg = c3_writer_proof["config"]
    c3_v_cfg = c3_ver_proof["config"]
    extrap = _extrapolate_budget(
        n_s2=int(s2_cfg["n_queries"]),
        n_c3=int(c3_w_cfg["queries"]),
        s2=s2_cfg,
        c3_w=c3_w_cfg,
        c3_v=c3_v_cfg,
        target_queries=2000,
    )
    peak_vram_all = max(
        float(s2_cfg["e2e_norag"]["reserved_gib"]),
        float(s2_cfg["e2e_rag"]["reserved_gib"]) if s2_cfg.get("e2e_rag") else 0.0,
        float(s2_cfg["forward"]["peak_vram_gib"]),
        float(s2_cfg["treecross"]["peak_vram_gib"]),
        float(s2_cfg["writers_db"]["peak_vram_gib"]),
        float(c3_w_cfg["allocator_peak_gib"]),
        float(c3_v_cfg["reserved_gib"]),
    )
    report = {
        "format": "casmi-v7-scale-bench-t4-v1",
        "bundle": str(bundle),
        "bundle_mib": manifest["total_mib"],
        "bundle_status": manifest.get("status"),
        "e2e_table_perm_gate": manifest.get("e2e_table_perm_gate"),
        "force_fp16": force_fp16,
        "n_stage2_queries": int(s2_cfg["n_queries"]),
        "n_stage2_rows": int(s2_cfg["n_rows"]),
        "k_limit": k_limit,
        "n_c3_queries": int(c3_w_cfg["queries"]),
        "c3_pool": manifest["c3"]["pool"],
        "total_wall_s": round(time.monotonic() - t0, 2),
        "max_engine_vram_gib": round(peak_vram_all, 3),
        "bundle_pristine_after_run": True,
        "usage": scope.report(),
        "stage2_7eng": s2_cfg,
        "c3_lane": {
            "total_wall_s": c3_total_wall_s,
            "summary": c3_summary,
            "reused_stage2_db_scores": bool(c3_w_cfg.get("reused_stage2_db_scores")),
            "rescore_rows": int(c3_w_cfg.get("rescore_rows", 0)),
            "writer_wall_s": round(float(c3_w_cfg["wall_s"]), 2),
            "writer_timings": c3_w_cfg.get("timings", {}),
            "writer_peak_vram_gib": round(float(c3_w_cfg["allocator_peak_gib"]), 3),
            "omni_wall_s": round(float(c3_v_cfg["wall_s"]), 2),
            "omni_reserved_gib": round(float(c3_v_cfg["reserved_gib"]), 3),
            "ordered_queries": ordered.height,
        },
        "extrapolation_2000q": extrap,
    }
    (out_dir / "scale_bench_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stage2-bundle", type=Path, default=None)
    ap.add_argument("--reuse-stage2", type=Path, default=None)
    ap.add_argument("--n-queries", type=int, default=160)
    ap.add_argument("--n-c3-queries", type=int, default=64)
    ap.add_argument("--k-limit", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--native-bf16", action="store_true")
    args = ap.parse_args()
    run_scale_bench(
        bundle=args.bundle,
        out_dir=args.out,
        stage2_bundle=args.stage2_bundle,
        reuse_stage2=args.reuse_stage2,
        n_queries=args.n_queries,
        n_c3_queries=args.n_c3_queries,
        k_limit=args.k_limit,
        workers=args.workers,
        force_fp16=not args.native_bf16,
    )


if __name__ == "__main__":
    main()
