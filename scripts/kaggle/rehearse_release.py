from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST = ROOT / "data/raw/competition/test.parquet"
DEFAULT_SAMPLE = ROOT / "data/raw/competition/sample_submission.csv"


def _load_submit():
    spec = importlib.util.spec_from_file_location("casmi_unified_submit", ROOT / "kaggle/submit.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _subset_inputs(test_path: Path, sample_csv: Path, max_queries: int, tmp_dir: Path) -> tuple[Path, Path]:
    with sample_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"empty sample submission: {sample_csv}")
    header = rows[0]
    body = [r for r in rows[1:] if r][:max_queries]
    ids = [r[0] for r in body]
    sub_sample = tmp_dir / "sample_submission.csv"
    with sub_sample.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(body)
    sub_test = tmp_dir / "test.parquet"
    pl.read_parquet(test_path).filter(pl.col("molecule_id").cast(pl.String).is_in(ids)).write_parquet(sub_test)
    return sub_test, sub_sample


def _clone_bundle_c3_stress(bundle: Path, tmp_dir: Path, c3_stress_c1_max: float) -> Path:
    dst = tmp_dir / "bundle_c3_stress"
    dst.mkdir(parents=True, exist_ok=True)
    for item in bundle.iterdir():
        if item.name in ("artifacts", "casmi-release.json"):
            continue
        (dst / item.name).symlink_to(item.resolve())
    src_art = bundle / "artifacts"
    dst_art = dst / "artifacts"
    dst_art.mkdir(parents=True, exist_ok=True)
    for item in src_art.iterdir():
        if item.name == "pipeline_config.json":
            continue
        (dst_art / item.name).symlink_to(item.resolve())
    cfg_src = src_art / "pipeline_config.json"
    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    cfg["c3_gate_c1_max"] = float(c3_stress_c1_max)
    if "c3_gate_trigger_min" in cfg:
        cfg["c3_gate_trigger_min"] = 0.0
    cfg_dst = dst_art / "pipeline_config.json"
    cfg_bytes = (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")
    cfg_dst.write_bytes(cfg_bytes)
    manifest = json.loads((bundle / "casmi-release.json").read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    rel = "artifacts/pipeline_config.json"
    if rel in files:
        files[rel] = {"bytes": len(cfg_bytes), "sha256": hashlib.sha256(cfg_bytes).hexdigest()}
    (dst / "casmi-release.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dst


def rehearse(
    *,
    input_root: Path,
    bundle: Path,
    test_path: Path = DEFAULT_TEST,
    sample_csv: Path = DEFAULT_SAMPLE,
    work_dir: Path | None = None,
    shards: int = 2,
    gpus: int | None = None,
    force_fp16: bool = True,
    force_stage_gpu: bool = True,
    cpus: int | None = 4,
    max_queries: int | None = None,
    t4_gpu_factor: float = 3.0,
    target_queries: int = 10000,
    max_projected_hours: float = 6.5,
    min_projection_queries: int = 64,
    max_rss_gb: float = 22.0,
    max_vram_mb: float = 14000.0,
    c3_stress_c1_max: float | None = None,
    min_c3_triggered: int = 0,
) -> dict:
    submit = _load_submit()
    prev_affinity = None
    if cpus is not None and cpus > 0 and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        avail = sorted(os.sched_getaffinity(0))
        if len(avail) > cpus:
            prev_affinity = avail
            os.sched_setaffinity(0, avail[:cpus])

    own_tmp = work_dir is None
    base_dir: Path | None = None
    try:
        if own_tmp:
            cache_root = ROOT / ".cache/rehearse"
            cache_root.mkdir(parents=True, exist_ok=True)
            base_dir = Path(tempfile.mkdtemp(prefix="casmi_rehearse_", dir=cache_root))
        else:
            base_dir = work_dir
            assert base_dir is not None
            base_dir.mkdir(parents=True, exist_ok=True)
        use_test, use_sample = test_path, sample_csv
        if max_queries is not None and max_queries > 0:
            use_test, use_sample = _subset_inputs(test_path, sample_csv, max_queries, base_dir)
        use_bundle = bundle
        if c3_stress_c1_max is not None:
            use_bundle = _clone_bundle_c3_stress(bundle, base_dir, c3_stress_c1_max)
        out_csv = base_dir / "submission.csv"
        rep = submit.run(
            input_root=input_root,
            bundle=use_bundle,
            test_path=use_test,
            sample_csv=use_sample,
            out_csv=out_csv,
            work_dir=base_dir / "work",
            full_rerun=True,
            gpus=gpus,
            shards=shards,
            force_fp16=force_fp16,
            force_stage_gpu=force_stage_gpu,
        )

        expected_ids = submit._read_sample_ids(use_sample)
        got_preds = submit._read_pred_csv(out_csv)
        with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
            got_ids = [r[0] for r in list(csv.reader(f))[1:] if r]
        if got_ids != expected_ids:
            raise RuntimeError("rehearsal output ID order does not match sample_submission.csv")
        if len(got_preds) != len(expected_ids):
            raise RuntimeError(f"rehearsal output count mismatch: {len(got_preds)} != {len(expected_ids)}")

        setup_s = float(rep["setup_s"])
        max_shard_s = float(rep["max_shard_elapsed_s"])
        scored_raw = int(rep["scored_queries"])
        scored_n = max(scored_raw, 1)
        actual_shards = max(int(rep["shards"]), 1)
        visible_gpus = int(rep.get("visible_gpus", len(submit._visible_gpus(gpus))))
        gpu_contention = (actual_shards / visible_gpus) if (visible_gpus > 0 and actual_shards > visible_gpus) else 1.0
        effective_t4_factor = t4_gpu_factor / gpu_contention
        shard_reports = rep.get("shard_reports") or []
        has_predict = bool(shard_reports) and all(
            isinstance(sr, dict)
            and sr.get("predict_elapsed_s") is not None
            and sr.get("elapsed_s") is not None
            for sr in shard_reports
        )
        if has_predict:
            load_s: float | None = max(
                max(
                    float(sr.get("load_elapsed_s") or 0.0),
                    max(0.0, float(sr["elapsed_s"]) - float(sr["predict_elapsed_s"])),
                )
                for sr in shard_reports
            )
            max_predict_s: float | None = max(float(sr["predict_elapsed_s"]) for sr in shard_reports)
            startup_s = setup_s + load_s
            steady_state_s_per_query = max_predict_s / scored_n
            projected_target_s = startup_s + max_predict_s * effective_t4_factor * (target_queries / scored_n)
        else:
            load_s = None
            max_predict_s = None
            startup_s = setup_s
            steady_state_s_per_query = max_shard_s / scored_n
            projected_target_s = setup_s + max_shard_s * effective_t4_factor * (target_queries / scored_n)
        projected_hours = projected_target_s / 3600.0
        c3_stress_mode = c3_stress_c1_max is not None
        projection_skip_reasons: list[str] = []
        if c3_stress_mode:
            projection_skip_reasons.append("c3_stress_mode")
        if max_queries is not None and min_projection_queries > 0 and scored_raw < min_projection_queries:
            projection_skip_reasons.append(f"cold_smoke_n={scored_raw}<{min_projection_queries}")
        projection_valid = not projection_skip_reasons
        projection_skip_reason = "; ".join(projection_skip_reasons) if projection_skip_reasons else None
        peak_shard_rss_mb = float(rep.get("peak_shard_rss_mb", 0.0))
        est_total_rss_gb = (float(rep["parent_rss_mb"]) + peak_shard_rss_mb * actual_shards) / 1024.0
        shard_vrams = [
            float(sr["peak_cuda_reserved_mb"])
            for sr in shard_reports
            if isinstance(sr, dict) and sr.get("peak_cuda_reserved_mb") is not None
        ]
        peak_cuda_reserved_mb = (
            max(shard_vrams) if shard_vrams else float(rep.get("peak_cuda_reserved_mb", 0.0) or 0.0)
        )
        shard_allocs = [
            float(sr["peak_cuda_allocated_mb"])
            for sr in shard_reports
            if isinstance(sr, dict) and sr.get("peak_cuda_allocated_mb") is not None
        ]
        peak_cuda_allocated_mb = (
            max(shard_allocs) if shard_allocs else float(rep.get("peak_cuda_allocated_mb", 0.0) or 0.0)
        )
        c3_triggered = sum(
            int((sr.get("c3_online_stats") or {}).get("n_gated", 0))
            for sr in shard_reports
            if isinstance(sr, dict) and isinstance(sr.get("c3_online_stats"), dict)
        )
        c3_elapsed_s = max(
            (
                float((sr.get("c3_online_stats") or {}).get("elapsed_s", 0.0))
                for sr in shard_reports
                if isinstance(sr, dict) and isinstance(sr.get("c3_online_stats"), dict)
            ),
            default=0.0,
        )

        failures: list[str] = []
        if scored_raw <= 0:
            failures.append("no queries were scored")
        elif peak_shard_rss_mb <= 0.0:
            failures.append("peak_shard_rss_mb was not measured (<= 0.0)")
        if min_c3_triggered > 0 and c3_triggered < min_c3_triggered:
            failures.append(f"c3_triggered {c3_triggered} is below required minimum {min_c3_triggered}")
        if projection_valid and projected_hours > max_projected_hours:
            failures.append(
                f"projected {target_queries}-query time {projected_hours:.2f}h (factor={effective_t4_factor:.2f}x) "
                f"exceeds limit {max_projected_hours:.2f}h"
            )
        if est_total_rss_gb > max_rss_gb:
            failures.append(f"estimated peak RSS {est_total_rss_gb:.2f} GB exceeds limit {max_rss_gb:.2f} GB")
        if max_vram_mb > 0.0 and peak_cuda_reserved_mb > max_vram_mb:
            failures.append(
                f"peak CUDA reserved VRAM {peak_cuda_reserved_mb:.1f} MB exceeds T4 limit {max_vram_mb:.1f} MB"
            )

        summary = {
            "passed": not failures,
            "failures": failures,
            "shards": rep["shards"],
            "visible_gpus": visible_gpus,
            "force_stage_gpu": force_stage_gpu,
            "scored_queries": rep["scored_queries"],
            "fallback_rate": rep["fallback_rate"],
            "degraded_queries": rep["degraded_queries"],
            "c3_triggered": c3_triggered,
            "c3_elapsed_s": round(c3_elapsed_s, 3),
            "c3_stress_mode": c3_stress_mode,
            "setup_s": setup_s,
            "load_s": round(load_s, 3) if load_s is not None else None,
            "startup_s": round(startup_s, 3),
            "max_predict_elapsed_s": round(max_predict_s, 3) if max_predict_s is not None else None,
            "steady_state_s_per_query": round(steady_state_s_per_query, 4),
            "steady_state_t4_s_per_query": round(steady_state_s_per_query * effective_t4_factor, 4),
            "max_shard_elapsed_s": max_shard_s,
            "t4_gpu_factor": t4_gpu_factor,
            "gpu_contention_factor": round(gpu_contention, 3),
            "effective_t4_factor": round(effective_t4_factor, 3),
            "target_queries": target_queries,
            "min_projection_queries": min_projection_queries,
            "projection_valid": projection_valid,
            "projection_skip_reason": projection_skip_reason,
            "raw_projected_target_hours": round(projected_hours, 3),
            "projected_target_hours": round(projected_hours, 3) if projection_valid else None,
            "est_total_rss_gb": round(est_total_rss_gb, 3),
            "peak_cuda_allocated_mb": round(peak_cuda_allocated_mb, 1),
            "peak_cuda_reserved_mb": round(peak_cuda_reserved_mb, 1),
            "max_vram_mb": max_vram_mb,
            "report": rep,
        }
        if failures:
            raise RuntimeError("rehearsal gate FAILED: " + "; ".join(failures))
        return summary
    finally:
        if own_tmp and base_dir is not None:
            shutil.rmtree(base_dir, ignore_errors=True)
        if prev_affinity is not None:
            os.sched_setaffinity(0, prev_affinity)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--no-force-fp16", action="store_true")
    ap.add_argument("--no-force-stage-gpu", action="store_true")
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--t4-gpu-factor", type=float, default=3.0)
    ap.add_argument("--target-queries", type=int, default=10000)
    ap.add_argument("--max-projected-hours", type=float, default=6.5)
    ap.add_argument("--min-projection-queries", type=int, default=64)
    ap.add_argument("--max-rss-gb", type=float, default=22.0)
    ap.add_argument("--max-vram-mb", type=float, default=14000.0)
    ap.add_argument("--c3-stress-c1-max", type=float, default=None)
    ap.add_argument("--min-c3-triggered", type=int, default=0)
    a = ap.parse_args()

    summary = rehearse(
        input_root=a.input_root,
        bundle=a.bundle,
        test_path=a.test,
        sample_csv=a.sample,
        work_dir=a.work,
        shards=a.shards,
        gpus=a.gpus,
        force_fp16=not a.no_force_fp16,
        force_stage_gpu=not a.no_force_stage_gpu,
        cpus=a.cpus if a.cpus > 0 else None,
        max_queries=a.max_queries,
        t4_gpu_factor=a.t4_gpu_factor,
        target_queries=a.target_queries,
        max_projected_hours=a.max_projected_hours,
        min_projection_queries=a.min_projection_queries,
        max_rss_gb=a.max_rss_gb,
        max_vram_mb=a.max_vram_mb,
        c3_stress_c1_max=a.c3_stress_c1_max,
        min_c3_triggered=a.min_c3_triggered,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
