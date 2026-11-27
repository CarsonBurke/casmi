"""Serve the `active-v7` 3-engine C3 pipeline (BF16 v5_24k+FH / v4_24k / CoreDec-v2 + V7Placement)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.aligned.c3_issuance import issue
from casmi.aligned.c3_v7_placement import V7Placement

V7_MANIFEST_FORMAT = "casmi-c3-v7-bundle-v1"


def verify_v7_bundle(bundle: Path) -> dict:
    """Verify full SHA-256 custody of the active-v7 bundle and its configurable engine registry."""
    from casmi.stage2_v5.serve import verify_engine_registry

    manifest = json.loads((bundle / "casmi-c3-v7.json").read_text())
    if manifest.get("format") != V7_MANIFEST_FORMAT:
        raise ValueError(f"unsupported active-v7 manifest format: {manifest.get('format')}")
    for rel, expected in manifest["files"].items():
        if receipt.file_digest(bundle / rel) != expected:
            raise ValueError(f"active-v7 bundle file changed: {rel}")
    verify_engine_registry(bundle)
    V7Placement.load(bundle / manifest["c3"]["placement"])
    return manifest


def run_v7_c3(
    bundle: Path,
    test: Path,
    parent_path: Path,
    parent: pl.DataFrame,
    baseline: pl.DataFrame,
    route: Path,
    admitted: pl.DataFrame,
    out: Path,
    workers: int,
    subprocess_read,
    read,
    checked,
    *,
    force_fp16: bool = True,
) -> tuple[pl.DataFrame, dict, dict]:
    """Execute the 3-engine C3 generation, Omni V4 verification, and `V7Placement` issuance."""
    manifest = verify_v7_bundle(bundle)
    c3_cfg = manifest["c3"]
    engines = json.loads((bundle / "engines.json").read_text())["engines"]
    v5_path = bundle / engines["writer_v5"]["bundle_relpath"]
    v4_path = bundle / engines["writer_v4"]["bundle_relpath"]
    cd2_path = bundle / engines["core_decorator"]["bundle_relpath"]
    omni_path = bundle / engines["verifier_omni"]["bundle_relpath"]
    omni_sha = engines["verifier_omni"]["sha256"]

    gen_out = out / "v7-writer"
    fp16_flag = ("--force-fp16",) if force_fp16 else ()
    subprocess_read(
        bundle,
        (str(bundle / "kaggle/writer/c3_v7_infer.py"),),
        "--test", test,
        "--route", route,
        "--ranked", parent_path,
        "--v5-ckpt", v5_path,
        "--v4-ckpt", v4_path,
        "--cd2-ckpt", cd2_path,
        "--bank", bundle / "writer/bank",
        "--teacher", bundle / c3_cfg["teacher"],
        "--formula-index-dir", bundle / "formula/index",
        "--out", gen_out,
        "--pool-name", c3_cfg["pool"],
        "--workers", workers,
        *fp16_flag,
        timeout=2400,
    )
    gen_proof = gen_out / "writer-inference.json"
    feat_path = gen_out / "features.parquet"
    checked(feat_path, read(gen_proof)["outputs"]["features.parquet"])
    features = pl.read_parquet(feat_path)
    if features.is_empty():
        return baseline, {"requests": admitted.height, "issued": 0, "stage": "v7 no candidates"}, {"v7_writer": gen_proof}

    nominees = features.select("qid", "key", "smiles", "formula", "rank")
    nominee_path = out / "v7_nominees.parquet"
    nominees.write_parquet(nominee_path)
    verify_out = out / "v7-verifier"
    verify_timeout = max(1200, 360 + 14 * nominees["qid"].n_unique())
    subprocess_read(
        bundle,
        ("-m", "casmi.omni.c3_live"),
        "--nominees", nominee_path,
        "--queries", test / "queries.parquet",
        "--spectra", test / "spectra_store",
        "--route", route,
        "--checkpoint", omni_path,
        "--sha256", omni_sha,
        "--out", verify_out,
        "--workers", workers,
        "--max-width", str(c3_cfg["width"]),
        timeout=verify_timeout,
    )
    v_proof = verify_out / "scores.json"
    v_scores_path = verify_out / "scores.parquet"
    checked(v_scores_path, read(v_proof)["outputs"]["scores.parquet"])
    scores = pl.read_parquet(v_scores_path).select(
        pl.col("qid").cast(features.schema["qid"]), "key", pl.col("omni_score").cast(pl.Float64).alias("omni")
    )
    candidates = features.join(scores, on=["qid", "key"], validate="1:1")
    placement = V7Placement.load(bundle / c3_cfg["placement"])
    ordered, actions = issue(baseline, parent, candidates, admitted, placement, workers)
    actions.write_parquet(out / "v7-actions.parquet")
    return ordered, {
        "requests": admitted.height,
        "pool": c3_cfg["pool"],
        "verified": candidates.height,
        "issued": int(actions["keys"].list.len().sum()),
        "stage": "v7 3-engine issued",
    }, {"v7_writer": gen_proof, "v7_verifier": v_proof, "v7_nominees": nominee_path}
