"""Isolated live T4-FP16 end-to-end rehearsal of the staged `active-v7` bundle (`package-v7`).

Runs `verify_v7_bundle` + `run_v7_c3` (`c3_v7_infer.py --force-fp16` -> `casmi.omni.c3_live` -> `V7Placement` + `issue`)
using isolated `python -I` subprocesses whose `sys.path` contains ONLY the staged bundle (`bundle`, `bundle/src`),
matching Kaggle offline execution.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402
from casmi.aligned.c3_issuance import acquire, head  # noqa: E402
from casmi.metric import MAX_RANK  # noqa: E402
from casmi.omni.serve import readable_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402


def _load_bundle_pipeline(bundle: Path):
    """Load `c3_v7_pipeline.py` directly from the staged bundle (independent of repo `kaggle/` or PyPI `kaggle`)."""
    mod_path = bundle / "kaggle/writer/c3_v7_pipeline.py"
    spec = importlib.util.spec_from_file_location("_staged_c3_v7_pipeline", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load c3_v7_pipeline from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

DEFAULT_BUNDLE = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v7"
DEFAULT_TEST = ROOT / "data/tmp/kaggle_c3_live_20261126/rehearsal/active-v6-r5-warm/tree/data/test"
DEFAULT_PARENT = ROOT / "data/tmp/kaggle_c3_live_20261126/rehearsal/active-v6-r5-warm/tree/writer/work/c3-parent.parquet"
DEFAULT_OUT = ROOT / "data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-t4-fp16"


def _isolated_subprocess_read(cache_root: Path, numba_root: Path):
    def _runner(bundle: Path, target: tuple[str, ...], *args, timeout: int = 1800) -> None:
        """Execute a bundle script or `-m` module in isolated `python -I` with ONLY the bundle on sys.path."""
        bundle_s = str(bundle.resolve())
        src_s = str((bundle / "src").resolve())
        cache_root.mkdir(parents=True, exist_ok=True)
        numba_root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{bundle_s}:{src_s}"
        env["CASMI_SRC"] = src_s
        env["CASMI_CACHE_ROOT"] = str(cache_root.resolve())
        env["NUMBA_CACHE_DIR"] = str(numba_root.resolve())
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        # `python -I` ignores PYTHONPATH, so bootstrap sys.path via a one-line runner when invoking scripts or -m.
        if target[0] == "-m":
            mod = target[1]
            code = (
                f"import runpy, sys; sys.path[:0] = [{bundle_s!r}, {src_s!r}]; "
                f"sys.argv = [{mod!r}] + sys.argv[1:]; runpy.run_module({mod!r}, run_name='__main__', alter_sys=True)"
            )
            cmd = [sys.executable, "-I", "-B", "-c", code, *(str(a) for a in args)]
        else:
            script = target[0]
            code = (
                f"import runpy, sys; sys.path[:0] = [{bundle_s!r}, {src_s!r}, {str(Path(script).parent)!r}]; "
                f"sys.argv = [{script!r}] + sys.argv[1:]; runpy.run_path({script!r}, run_name='__main__')"
            )
            cmd = [sys.executable, "-I", "-B", "-c", code, *(str(a) for a in args)]
        print(f"[rehearsal] running: {' '.join(target)} ({len(args)//2} args)", flush=True)
        proc = subprocess.run(cmd, env=env, timeout=timeout, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"bundle subprocess failed ({proc.returncode}): {' '.join(target)}")

    return _runner


def run_rehearsal(
    *,
    bundle: Path = DEFAULT_BUNDLE,
    test_dir: Path = DEFAULT_TEST,
    parent_path: Path = DEFAULT_PARENT,
    out_dir: Path = DEFAULT_OUT,
    n_queries: int = 4,
    workers: int = 4,
    force_fp16: bool = True,
    dry_run_setup: bool = False,
) -> dict:
    t0 = time.monotonic()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v7_pipe = _load_bundle_pipeline(bundle)
    manifest = v7_pipe.verify_v7_bundle(bundle)

    queries = pl.read_parquet(test_dir / "queries.parquet")
    if "qid" not in queries.columns and "mol_id" in queries.columns:
        queries = queries.rename({"mol_id": "qid"})
    queries = queries.with_columns(pl.col("qid").cast(pl.UInt32)).sort("qid").head(n_queries)

    sp_dir = test_dir / "spectra_store"
    store = SpectrumStore(sp_dir)
    domains = pl.read_parquet(sp_dir / "meta.parquet", columns=["domain"]).to_series().to_numpy()
    ce = np.load(sp_dir / "ce.npy", mmap_mode="r", allow_pickle=False)
    readable = readable_queries(queries.select("qid", pl.col("spectra").cast(pl.List(pl.Int64))), store, pl.UInt32)
    # Admit all selected queries with high p_absent (0.85) so generation, Omni verification, and V7Placement execute fully.
    route_df = readable.select("qid", "spectra").with_columns(pl.lit(0.85, dtype=pl.Float64).alias("p_absent"))
    route_path = out_dir / "route.parquet"
    route_df.write_parquet(route_path)

    admitted = acquire(route_df, readable, domains, ce)
    admitted = admitted.with_columns(pl.lit(True).alias("admit"))

    parent = (
        pl.scan_parquet(parent_path)
        .filter(pl.col("qid").cast(pl.UInt32).is_in(queries["qid"].to_list()))
        .with_columns(pl.col("qid").cast(pl.UInt32))
        .collect()
    )
    incumbent = head(parent, admitted, workers)
    baseline = (
        incumbent.group_by("qid", maintain_order=True)
        .agg(pl.col("smiles").head(MAX_RANK))
        .sort("qid")
    )
    if dry_run_setup:
        return {"setup_ok": True, "queries": queries.height, "parent_rows": parent.height, "baseline_rows": baseline.height}

    def _read_json(p: Path) -> dict:
        return json.loads(p.read_text())

    def _checked(p: Path, expected: dict) -> None:
        got = receipt.file_digest(p)
        if got != expected:
            raise ValueError(f"artifact digest mismatch for {p}")

    # `casmi.omni.c3_live` expects `queries.parquet` with `qid` column if `mol_id` is used.
    q_fixed_dir = out_dir / "test_view"
    q_fixed_dir.mkdir(parents=True, exist_ok=True)
    queries.write_parquet(q_fixed_dir / "queries.parquet")
    sp_link = q_fixed_dir / "spectra_store"
    if not sp_link.exists():
        sp_link.symlink_to((test_dir / "spectra_store").resolve())

    ordered, summary, proofs = v7_pipe.run_v7_c3(
        bundle=bundle,
        test=q_fixed_dir,
        parent_path=parent_path,
        parent=parent,
        baseline=baseline,
        route=route_path,
        admitted=admitted,
        out=out_dir,
        workers=workers,
        subprocess_read=_isolated_subprocess_read(out_dir / ".casmi-cache", out_dir / ".numba-cache"),
        read=_read_json,
        checked=_checked,
        force_fp16=force_fp16,
    )

    feats = pl.read_parquet(out_dir / "v7-writer/features.parquet")
    v_scores = pl.read_parquet(out_dir / "v7-verifier/scores.parquet")
    infer_proof = _read_json(proofs["v7_writer"])
    actions = pl.read_parquet(out_dir / "v7-actions.parquet")

    finite_required = {}
    for col in ("v5_canon", "v5_pmi", "v4_canon"):
        arr = feats[col].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        finite_required[col] = bool(np.isfinite(arr).all()) if len(arr) else True
    gap_finite_frac = {}
    for col in ("v5_gap", "v4_gap"):
        arr = feats[col].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        gap_finite_frac[col] = float(np.isfinite(arr).mean()) if len(arr) else 1.0
    omni_finite = bool(np.isfinite(v_scores["omni_score"].to_numpy()).all()) if len(v_scores) else True

    report = {
        "bundle": str(bundle),
        "bundle_mib": manifest["total_mib"],
        "c3_pool": manifest["c3"]["pool"],
        "force_fp16": force_fp16,
        "n_queries": n_queries,
        "wall_s": round(time.monotonic() - t0, 2),
        "writer_wall_s": round(float(infer_proof["config"]["wall_s"]), 2),
        "writer_peak_vram_gib": round(float(infer_proof["config"]["allocator_peak_gib"]), 3),
        "generated_rows": feats.height,
        "rows_with_v5": int((feats["r_v5"] < 999).sum()),
        "rows_with_v4": int((feats["r_v4"] < 999).sum()),
        "rows_with_cd2": int((feats["r_cd2"] < 999).sum()),
        "verified_rows": v_scores.height,
        "all_writer_scores_finite": all(finite_required.values()),
        "finite_by_col": finite_required,
        "gap_finite_frac": gap_finite_frac,
        "all_omni_scores_finite": omni_finite,
        "issued_inserts": int(actions["keys"].list.len().sum()),
        "ordered_queries": ordered.height,
        "summary": summary,
    }
    (out_dir / "rehearsal_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not report["all_writer_scores_finite"] or not report["all_omni_scores_finite"]:
        raise RuntimeError("non-finite scores detected during active-v7 T4-FP16 rehearsal!")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-queries", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--native-bf16", action="store_true")
    ap.add_argument("--dry-run-setup", action="store_true")
    args = ap.parse_args()
    res = run_rehearsal(
        bundle=args.bundle,
        test_dir=args.test,
        parent_path=args.parent,
        out_dir=args.out,
        n_queries=args.n_queries,
        workers=args.workers,
        force_fp16=not args.native_bf16,
        dry_run_setup=args.dry_run_setup,
    )
    if args.dry_run_setup:
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
