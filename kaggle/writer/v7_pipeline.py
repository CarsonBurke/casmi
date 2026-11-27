"""End-to-end `active-v7` Kaggle submission pipeline: 7-engine Stage-2 + `Stage2-v5.3` + 3-engine C3 (`k16_3eng`).

Runs strictly from a verified `package-v7/` bundle in isolated child subprocesses so GPU memory is cleanly
reclaimed between Stage-2, the C3 absent-truth router, the 3-engine C3 writers, and the Omni V4 verifier:
  1. `v7_stage2_infer.py` (all queries, `K=128`, T4-FP16): `E2E v10.2` (`also_norag=True` + live v3 RAG),
     `Forward-v4.0`, `TreeCross-v7b-rag`, `writer_v5` + `writer_v4` DB, and `Stage2-v5.3 capped_prior_shelf_s1`.
  2. Merges reranked K=128 rows strictly above any tail candidates in `v7-all-cands.parquet` (preserving
     legacy answers for any query with 0 readable K=128 rows) and writes an interim `stage2_candidate.csv`
     so a C3 fault never loses Stage-2-v7's gains.
  3. Runs `casmi.isoformer.c3_router` (`--budget-pct 20`, matching `V7Placement`'s exact training calibration
     and acquisition guard) -> `c3_v7_pipeline.run_v7_c3` (`k16_3eng` + `Omni V4` + `V7Placement`) ->
     `answers.parquet`, `candidate.csv`, and SHA-256 `pipeline.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt


def read_json(p: Path) -> dict:
    return json.loads(p.read_text())


def checked(path: Path, expected: dict) -> None:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"active-v7 artifact changed: {path.name}")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def subprocess_read(bundle: Path, entry: tuple[str, ...], *args, timeout: int) -> None:
    """Run a child stage strictly from `bundle/src` + `bundle` without mutating `bundle`."""
    bundle_s = str(bundle.resolve())
    src_s = str((bundle / "src").resolve())
    env = {
        **os.environ,
        "CASMI_SRC": src_s,
        "PYTHONPATH": f"{src_s}:{bundle_s}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    command = [sys.executable, "-B", *entry, *map(str, args)]
    subprocess.run(command, cwd=bundle, env=env, timeout=timeout, check=True)


def _merge_stage2_parent(stage2_df: pl.DataFrame, all_cands: pl.DataFrame) -> pl.DataFrame:
    """Place Stage2-v5.3 reranked K=128 rows strictly above any remaining tail rows in `all_cands`,
    retaining `writer_v5` & `writer` columns on K=128 rows so `c3_v7_infer.py` reuses Stage-2 DB scores."""
    qid_dtype = all_cands.schema["qid"]
    s2 = stage2_df.select(
        pl.col("qid").cast(qid_dtype),
        "ik14",
        "smiles",
        "formula",
        pl.col("score").cast(pl.Float64),
        pl.col("writer_v5").cast(pl.Float64) if "writer_v5" in stage2_df.columns else pl.lit(np.nan, dtype=pl.Float64).alias("writer_v5"),
        pl.col("writer").cast(pl.Float64) if "writer" in stage2_df.columns else pl.lit(np.nan, dtype=pl.Float64).alias("writer"),
    ).filter(pl.col("score").is_finite())
    base = all_cands.select(
        pl.col("qid").cast(qid_dtype),
        "ik14",
        "smiles",
        "formula",
        pl.col("score").cast(pl.Float64),
    )
    if s2.is_empty():
        return base.with_columns(
            pl.lit(np.nan, dtype=pl.Float64).alias("writer_v5"),
            pl.lit(np.nan, dtype=pl.Float64).alias("writer"),
        )
    s2_min = s2.group_by("qid").agg(pl.col("score").min().alias("__s2_min__"))
    tail = (
        base.join(s2.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
        .join(s2_min, on="qid", how="left")
    )
    tail_max = tail.group_by("qid").agg(
        pl.col("score").filter(pl.col("score").is_finite()).max().alias("__tail_max__")
    )
    tail_shifted = (
        tail.join(tail_max, on="qid", how="left")
        .with_columns(
            pl.when(pl.col("__s2_min__").is_not_null())
            .then(
                pl.col("__s2_min__")
                - 1.0
                - (pl.col("__tail_max__").fill_null(0.0) - pl.col("score").fill_null(0.0))
            )
            .otherwise(pl.col("score"))
            .cast(pl.Float64)
            .alias("score"),
            pl.lit(np.nan, dtype=pl.Float64).alias("writer_v5"),
            pl.lit(np.nan, dtype=pl.Float64).alias("writer"),
        )
        .select("qid", "ik14", "smiles", "formula", "score", "writer_v5", "writer")
    )
    return pl.concat([s2, tail_shifted], how="vertical").sort(["qid", "score", "ik14"], descending=[False, True, False])


def run_v7_pipeline(
    *,
    bundle: Path,
    capture: Path,
    test: Path,
    proposals: Path,
    all_cands: Path,
    reference_root: Path,
    sample: Path,
    out: Path,
    workers: int = 4,
    k_limit: int = 128,
    c3_budget_pct: int = 20,
    force_fp16: bool = True,
) -> dict:
    from casmi.aligned.c3_issuance import acquire
    from casmi.omni.serve import readable_queries
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.submit import top_answers, write_submission

    t0 = time.monotonic()
    c3_v7_pipe = _load_module(bundle / "kaggle/writer/c3_v7_pipeline.py", "_v7_c3_pipe")
    manifest = c3_v7_pipe.verify_v7_bundle(bundle)
    record = read_json(capture / "capture.json")
    if record.get("format") != "casmi-c3-producer-v1":
        raise ValueError("active-v7 requires a live casmi-c3-producer-v1 capture")
    pack = Path(record["pack"])
    router_proposals = capture / "proposals.parquet"
    checked(pack / "build.json", record["build"])
    checked(router_proposals, record["proposals"])

    out.mkdir(parents=True, exist_ok=True)
    queries_path = test / "queries.parquet"
    spectra_dir = test / "spectra_store"
    analogs_path = test / "work/analogs.parquet"
    full_queries = read_queries(queries_path)
    n_queries = full_queries.height

    # 1) Full 7-engine Stage-2 + Stage2-v5.3 ranker (isolated subprocess -> releases 100% VRAM!)
    s2_out = out / "stage2-7eng"
    s2_timeout = max(3600, 1200 + 18 * n_queries)
    s2_args: list[object] = [
        "--bundle", bundle,
        "--iso-pack", pack,
        "--proposals", proposals,
        "--query-store", spectra_dir,
        "--out", s2_out,
        "--n-queries", 0,
        "--k-limit", k_limit,
        "--workers", workers,
    ]
    if analogs_path.is_file() and (reference_root / "spectra_store").is_dir():
        s2_args.extend([
            "--reference-root", reference_root,
            "--hybrid-hits", analogs_path,
            "--hybrid-queries", pack / "queries.parquet",
        ])
    if not force_fp16:
        s2_args.append("--native-bf16")
    subprocess_read(bundle, (str(bundle / "kaggle/writer/v7_stage2_infer.py"),), *s2_args, timeout=s2_timeout)
    s2_proof_path = s2_out / "stage2-inference.json"
    s2_ranked_path = s2_out / "stage2_ranked.parquet"
    checked(s2_ranked_path, read_json(s2_proof_path)["outputs"]["stage2_ranked.parquet"])

    s2_df = pl.read_parquet(s2_ranked_path)
    all_df = pl.read_parquet(all_cands)
    v7_parent = _merge_stage2_parent(s2_df, all_df)
    v7_parent_path = out / "v7-parent.parquet"
    v7_parent.write_parquet(v7_parent_path)
    v7_baseline = top_answers(v7_parent, "score", workers)
    v7_baseline.write_parquet(out / "v7-stage2-answers.parquet")
    stage2_csv = out / "stage2_candidate.csv"
    write_submission(v7_baseline, full_queries, sample, stage2_csv)

    # 2) 3-engine C3 lane (`c3_router` at budget_pct=20 matching V7Placement + `run_v7_c3` k16_3eng)
    c3_artifacts: dict[str, Path] = {}
    c3_stats: dict = {"stage": "skipped", "requests": 0, "issued": 0}
    c3_error: str | None = None
    result = v7_baseline
    try:
        if "c3" in os.environ.get("CASMI_FAULT", "").split(","):
            raise RuntimeError("c3: injected fault")
        route_path = out / "route.parquet"
        router_timeout = max(1800, 600 + 9 * n_queries)
        subprocess_read(
            bundle,
            ("-m", "casmi.isoformer.c3_router"),
            "--pack", pack,
            "--proposals", router_proposals,
            "--queries", queries_path,
            "--spectra", spectra_dir,
            "--release", bundle / "router",
            "--out", route_path,
            "--workers", workers,
            "--budget-pct", c3_budget_pct,
            timeout=router_timeout,
        )
        route_proof = read_json(route_path.with_suffix(".json"))
        checked(route_path, route_proof["output"])
        requests = pl.read_parquet(route_path)
        domains = pl.read_parquet(spectra_dir / "meta.parquet", columns=["domain"]).to_series().to_numpy()
        ce = np.load(spectra_dir / "ce.npy", mmap_mode="r", allow_pickle=False)
        measured = readable_queries(full_queries.select("qid", "spectra"), SpectrumStore(spectra_dir), full_queries.schema["qid"])
        validated = acquire(requests, measured, domains, ce)
        if not validated["admit"].all():
            raise ValueError("an unsafe acquisition reached the active-v7 C3 writer")
        if requests.is_empty():
            c3_stats = {"requests": 0, "issued": 0, "stage": "acquisition bypass"}
        else:
            result, c3_stats, c3_artifacts = c3_v7_pipe.run_v7_c3(
                bundle,
                test,
                v7_parent_path,
                v7_parent,
                v7_baseline,
                route_path,
                validated,
                out / "c3-v7",
                workers,
                subprocess_read,
                read_json,
                checked,
                force_fp16=force_fp16,
            )
            c3_artifacts["route"] = route_path.with_suffix(".json")
    except Exception as error:  # noqa: BLE001 - preserve Stage-2-v7 submission if C3 raises on hidden rerun
        c3_error = f"{type(error).__name__}: {str(error)[:2000]}"
        c3_stats = {"requests": 0, "issued": 0, "stage": "c3_fallback_to_stage2_v7", "error": c3_error}
        result = v7_baseline

    if not result.select("qid").sort("qid").equals(v7_baseline.select("qid").sort("qid")):
        raise ValueError("active-v7 C3 changed the final query roster")

    answers_path = out / "answers.parquet"
    candidate_csv = out / "candidate.csv"
    result.write_parquet(answers_path)
    write_submission(result, full_queries, sample, candidate_csv)

    summary = {
        "format": "casmi-active-v7-pipeline-v1",
        "variant": manifest.get("variant", "active-v7"),
        "bundle_status": manifest.get("status"),
        "n_queries": n_queries,
        "stage2_rows": s2_df.height,
        "c3_budget_pct": c3_budget_pct,
        "c3": c3_stats,
        "c3_fell_back": c3_error is not None,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    proof = receipt.receipt(
        {
            "bundle": bundle / "casmi-c3-v7.json",
            "capture": capture / "capture.json",
            "stage2": s2_proof_path,
            "stage2_candidate": stage2_csv,
            "answers": answers_path,
            "candidate": candidate_csv,
            **c3_artifacts,
        },
        summary,
    )
    receipt.write(out / "pipeline.json", proof)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--proposals", type=Path, required=True)
    ap.add_argument("--all-cands", type=Path, required=True)
    ap.add_argument("--reference-root", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k-limit", type=int, default=128)
    ap.add_argument("--c3-budget-pct", type=int, default=20)
    ap.add_argument("--native-bf16", action="store_true")
    args = ap.parse_args()
    run_v7_pipeline(
        bundle=args.bundle.resolve(),
        capture=args.capture.resolve(),
        test=args.test.resolve(),
        proposals=args.proposals.resolve(),
        all_cands=args.all_cands.resolve(),
        reference_root=args.reference_root.resolve(),
        sample=args.sample.resolve(),
        out=args.out.resolve(),
        workers=args.workers,
        k_limit=args.k_limit,
        c3_budget_pct=args.c3_budget_pct,
        force_fp16=not args.native_bf16,
    )


if __name__ == "__main__":
    main()
