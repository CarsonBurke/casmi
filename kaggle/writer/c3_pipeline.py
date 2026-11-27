"""Run the C3 local qualification from live captured evidence and archived model weights."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.c3_issuance import acquire, issue
from casmi.aligned.c3_placement import Placement


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def checked(path: Path, expected: dict) -> None:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"C3 artifact changed: {path.name}")


def verify(bundle: Path) -> dict:
    manifest = read(bundle / "casmi-c3-local.json")
    if manifest.get("format") != "casmi-c3-local-v1":
        raise ValueError("unknown C3 package")
    files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if files - {"casmi-c3-local.json"} != set(manifest["files"]):
        raise ValueError("local C3 package contains unbound files")
    for rel, digest in manifest["files"].items():
        checked(bundle / rel, digest)
    release = read(bundle / "writer/lineage.json")
    ckpt = manifest["files"]["writer/run/best.pt"]
    if release["format"] != "c3-writer-v4-24k-release-v1" or release["inputs"]["checkpoint"] != ckpt:
        raise ValueError("invalid independent v4 checkpoint release binding")
    return manifest


def subprocess_read(bundle: Path, entry: tuple[str, ...], *args, timeout: int) -> None:
    command = [sys.executable, *entry, *map(str, args)]
    env = {**os.environ, "PYTHONPATH": f"{bundle / 'src'}:{bundle}", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run(command, cwd=bundle, env=env, timeout=timeout, check=True)


def run(bundle: Path, capture: Path, test: Path, parent: Path, legacy_answers: Path, sample: Path, out: Path,
        mode: str, workers: int) -> None:
    """Run the C3 branch after an explicitly supplied pure legacy +2q ranking."""
    from casmi.isoformer.c3_router_formula import predict
    from casmi.omni.serve import readable_queries
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.submit import top_answers, write_submission

    manifest = verify(bundle)
    config = None
    if "widened" in manifest:
        if __package__:
            from .c3_wide_pipeline import partition, run_wide, wide_manifest
        else:
            from c3_wide_pipeline import partition, run_wide, wide_manifest
        config = wide_manifest(manifest)
    record = read(capture / "capture.json")
    if record["format"] != "casmi-c3-producer-v1":
        raise ValueError("C3 requires a live producer capture")
    pack = Path(record["pack"])
    proposals = capture / "proposals.parquet"
    checked(pack / "build.json", record["build"])
    checked(proposals, record["proposals"])
    out.mkdir(parents=True)
    ranked = pl.read_parquet(parent)
    baseline = top_answers(ranked, "score", workers)
    if not baseline.sort("qid").equals(pl.read_parquet(legacy_answers).sort("qid")):
        raise ValueError("C3 parent answers differ from the frozen incumbent")
    baseline.write_parquet(out / "baseline.parquet")
    queries = test / "queries.parquet"
    spectra = test / "spectra_store"
    full = read_queries(queries).select("qid", "spectra")

    route = out / "route.parquet"
    scope = () if config is None else ("--budget-pct", config["budget_pct"])
    # The full-width ABSENT pass needs room for T4's slower cold and per-query reads.
    router_timeout = 1800 if config is None else max(1800, 600 + 9 * len(full))
    subprocess_read(bundle, ("-m", "casmi.isoformer.c3_router"), "--pack", pack, "--proposals", proposals,
                    "--queries", queries, "--spectra", spectra, "--release", bundle / "router", "--out", route,
                    "--workers", workers, *scope, timeout=router_timeout)
    route_proof = read(route.with_suffix(".json"))
    checked(route, route_proof["output"])
    requests = pl.read_parquet(route)
    domains = pl.read_parquet(spectra / "meta.parquet", columns=["domain"]).to_series().to_numpy()
    ce = np.load(spectra / "ce.npy", mmap_mode="r", allow_pickle=False)
    measured = readable_queries(full, SpectrumStore(spectra), full.schema["qid"])
    validated = acquire(requests, measured, domains, ce)
    if not validated["admit"].all():
        raise ValueError("an unsafe acquisition reached the C3 writer")
    artifacts = {}
    if requests.is_empty():
        result, stats = baseline, {"requests": 0, "issued": 0, "stage": "acquisition bypass"}
    else:
        if config is None:
            prefix, legacy_route = requests, route
        else:
            if route_proof["config"]["budget_pct"] != config["budget_pct"]:
                raise ValueError("C3 routing budget differs from its release")
            prefix, suffix = partition(requests, len(full), config["budget_pct"])
            legacy_route = out / "prefix-route.parquet"
            prefix.write_parquet(legacy_route)
            suffix.write_parquet(out / "suffix-route.parquet")
        output = pl.DataFrame()
        if prefix.height:
            formulas = predict(prefix, spectra, bundle / "formula/fit", bundle / "formula/features",
                               bundle / "formula/index")
            formula_path = out / "formula.parquet"
            formulas.write_parquet(formula_path)
            writer_out = out / "writer"
            subprocess_read(bundle, (str(bundle / "kaggle/writer/c3_infer.py"),), "--test", test, "--route", legacy_route,
                            "--formulas", formula_path, "--ranked", parent, "--run", bundle / "writer/run", "--bank",
                            bundle / "writer/bank", "--out", writer_out, "--mode", mode, "--workers", workers,
                            "--force-fp16", timeout=1800)
            inferred = writer_out / "features.parquet"
            checked(inferred, read(writer_out / "writer-inference.json")["outputs"][inferred.name])
            output = pl.read_parquet(inferred)
        if config is None:
            result, actions = issue(baseline, ranked, output, validated, Placement.load(bundle / "placement.json"), workers)
            actions.write_parquet(out / "actions.parquet")
            stats = {"requests": len(requests), "issued": int(actions["keys"].list.len().sum()), "stage": "issued"}
        else:
            result, stats, artifacts = run_wide(bundle, config, test, parent, ranked, baseline, route, validated,
                                                route_proof, output, out, workers, subprocess_read, read, checked)
    if not result.select("qid").sort("qid").equals(baseline.select("qid").sort("qid")):
        raise ValueError("C3 changed the final query roster")
    result.write_parquet(out / "answers.parquet")
    write_submission(result, read_queries(queries), sample, out / "candidate.csv")
    proof = receipt.receipt({
        "bundle": bundle / "casmi-c3-local.json", "capture": capture / "capture.json",
        "parent": parent, "legacy_answers": legacy_answers, "route": route.with_suffix(".json"),
        "output": out / "answers.parquet", "candidate": out / "candidate.csv",
    } | artifacts, stats | {"legacy_policy": manifest["legacy_policy"], "context": mode})
    receipt.write(out / "pipeline.json", proof)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "capture", "test", "parent", "legacy-answers", "sample", "out"):
        cli.add_argument(f"--{k}", type=Path, required=True)
    cli.add_argument("--mode", choices=("blind", "mixed"), default="mixed")
    cli.add_argument("--workers", type=int, default=4)
    run(**{k: v.resolve() if isinstance(v, Path) else v for k, v in vars(cli.parse_args()).items()})


if __name__ == "__main__":
    main()
