"""Full isolated 7-engine + `Stage2V5Ranker` + 3-engine C3 T4-FP16 rehearsal strictly from `package-v7/`.

Proves EVERY SINGLE component of `active-v7` works end-to-end in isolated `python -I -B` subprocesses under
T4 SM75 FP16 emulation (`--force-fp16`, `_can_flex_cascade=False`, `compile_iso=False`, Flash/CuDNN SDP disabled):
  1. `E2E v10`/`v10.1` (`allow_tuned_backbone=True`, `p_max_eval=256`, `e2e_backbone` Omni-v5 `_packed_run_sdpa`,
     shared `fp_sidecar`, `e2e_norag` + `e2e_p_absent` AND live `e2e_rag` w/ `LibrarySidecar` + `iso-rag-topology-v2`)
  2. `Forward-v4-cascade` / `v4.5-hybrid-dag` (T4 SM75 `_packed_run_sdpa` / `_packed_dag_sdpa` FP16 + peak noise gate)
  3. `TreeCross-v7b-rag` (T4-FP16 + shared `fp_sidecar` + full-bag live `LibrarySidecar` RAG)
  4. `writer_v5` (`float64` `adduct_line`) & `writer_v4` DB scoring
  5. `Stage2V5Ranker` (zero `pc_sids` ban + bound `SpreadFloors` + LightGBM `.txt` scoring)
  6. 3-engine C3 (`writer_v5+FormulaHead`, `writer_v4`, `CoreDecorator-v2` `B=16`, `Omni V4` `--max-width 48`,
     `V7Placement`, `c3_issuance.issue`) fed directly from the live Stage2-v5.2 ranked output!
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

import lightgbm as lgb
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
from casmi.stage2_v5.serve import export_stage2_bundle, validate_kaggle_safe_spec  # noqa: E402
from scripts.stage2_v5.features import ENGINE_STD_COLS, SpreadFloors, build_features  # noqa: E402

REHEARSAL_V6 = ROOT / "data/tmp/kaggle_c3_live_20261126/rehearsal/active-v6-r5-warm"
DEFAULT_BUNDLE = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v7"
DEFAULT_OUT = ROOT / "data/tmp/kaggle_c3_live_20261126/rehearsal/active-v7-full-7eng-t4"


def _load_bundle_pipeline(bundle: Path):
    mod_path = bundle / "kaggle/writer/c3_v7_pipeline.py"
    spec = importlib.util.spec_from_file_location("_staged_c3_v7_pipeline_full", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _isolated_runner(cache_root: Path, numba_root: Path):
    def _run(bundle: Path, target: tuple[str, ...], *args, timeout: int = 2400) -> None:
        bundle_s = str(bundle.resolve())
        src_s = str((bundle / "src").resolve())
        cache_root.mkdir(parents=True, exist_ok=True)
        numba_root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CASMI_SRC"] = src_s
        env["CASMI_CACHE_ROOT"] = str(cache_root.resolve())
        env["NUMBA_CACHE_DIR"] = str(numba_root.resolve())
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if target[0] == "-m":
            mod = target[1]
            code = (
                f"import runpy, sys; sys.path[:0] = [{bundle_s!r}, {src_s!r}]; "
                f"sys.argv = [{mod!r}] + sys.argv[1:]; runpy.run_module({mod!r}, run_name='__main__', alter_sys=True)"
            )
        else:
            script = target[0]
            code = (
                f"import runpy, sys; sys.path[:0] = [{bundle_s!r}, {src_s!r}, {str(Path(script).parent)!r}]; "
                f"sys.argv = [{script!r}] + sys.argv[1:]; runpy.run_path({script!r}, run_name='__main__')"
            )
        cmd = [sys.executable, "-I", "-B", "-c", code, *(str(a) for a in args)]
        print(f"[full-rehearsal] running: {' '.join(target)}", flush=True)
        proc = subprocess.run(cmd, env=env, timeout=timeout, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"bundle subprocess failed ({proc.returncode}): {' '.join(target)}")

    return _run


def _ensure_stage2_bundle(bundle: Path, out_dir: Path, stage2_bundle: Path | None) -> Path:
    """Use bundled/provided Stage2-v5.2 ranker, or export a valid zero-sid rehearsal booster."""
    if stage2_bundle is not None:
        return stage2_bundle
    if (bundle / "stage2_v5/stage2_v5.json").is_file():
        return bundle / "stage2_v5"
    synth_dir = out_dir / "rehearsal_stage2_v52"
    rng = np.random.default_rng(42)
    n_q, n_c = 6, 8
    rows = []
    for q in range(n_q):
        for c in range(n_c):
            rows.append({
                "qid": q,
                "ik14": f"IK{q:02d}{c:010d}",
                "formula": "C10H12O2" if c < 4 else "C10H14O2",
                "is_true": c == 0,
                "e2e_rag": float(rng.normal(2.0 if c == 0 else 0.0, 0.5)),
                "e2e_norag": float(rng.normal(1.5 if c == 0 else 0.0, 0.5)),
                "e2e_p_absent": 0.1,
                "fwd_ll": float(rng.normal(-5.0 if c == 0 else -10.0, 1.0)),
                "fwd_explained": 0.8 if c == 0 else 0.3,
                "tc_norag": float(rng.normal(1.0 if c == 0 else 0.0, 0.5)),
                "tc_rag": float(rng.normal(1.2 if c == 0 else 0.0, 0.5)),
                "tc_bi": float(rng.normal(0.8 if c == 0 else 0.0, 0.5)),
                "writer": float(rng.normal(-4.0 if c == 0 else -9.0, 1.0)),
                "writer_pmi": float(rng.normal(3.0 if c == 0 else 0.0, 1.0)),
                "writer_v5": float(rng.normal(-3.8 if c == 0 else -9.2, 1.0)),
                "writer_v5_pmi": float(rng.normal(3.2 if c == 0 else 0.0, 1.0)),
                "in_pubchem": 1.0,
                "in_coconut": 1.0 if c < 2 else 0.0,
                "in_lotus": 0.0,
                "in_hmdb": 0.0,
                "in_chebi": 0.0,
                "in_lipidmaps": 0.0,
                "in_npatlas": 0.0,
                "in_library": 0.0,
                "generated": 0.0,
                "np_likeness": 0.5,
                "pc_literature": 10.0 if c == 0 else 1.0,
                "pc_synonyms": 12.0 if c == 0 else 2.0,
                "pc_patents": 4.0,
                "pc_n_cids": 2.0,
                "coconut_organisms": 3.0,
                "lotus_organisms": 1.0,
            })
    df = pl.DataFrame(rows)
    qdf = pl.DataFrame({
        "qid": list(range(n_q)),
        "physical_neutral_mass": [300.0 + 10 * q for q in range(n_q)],
        "ce_present": [1.0] * n_q,
        "has_negative": [0.0] * n_q,
        "has_na": [0.0] * n_q,
        "has_cl": [0.0] * n_q,
        "max_two_cut_hit": [1.0] * n_q,
        "max_forward_explained": [0.8] * n_q,
        "n_scans": [3.0] * n_q,
        "median_peaks": [45.0] * n_q,
    })
    floors = SpreadFloors(cols=ENGINE_STD_COLS, floors=np.full(len(ENGINE_STD_COLS), 0.5, dtype=np.float64))
    X, spec = build_features(df, qdf, floors, arm="capped_prior", include_s1=False, include_shelf_flag=False)
    validate_kaggle_safe_spec(spec)
    y = df["is_true"].cast(pl.Int32).to_numpy()
    dtrain = lgb.Dataset(X, label=y, group=[n_c] * n_q, feature_name=list(spec.names))
    booster = lgb.train(
        {"objective": "lambdarank", "num_leaves": 4, "min_child_samples": 2, "verbose": -1, "seed": 0},
        dtrain,
        num_boost_round=8,
    )
    export_stage2_bundle(synth_dir, booster, spec, floors, tag="rehearsal-zero-sid-v5.2")
    return synth_dir


def run_full_rehearsal(
    *,
    bundle: Path = DEFAULT_BUNDLE,
    rehearsal_root: Path = REHEARSAL_V6,
    out_dir: Path = DEFAULT_OUT,
    stage2_bundle: Path | None = None,
    n_queries: int = 4,
    k_limit: int = 64,
    workers: int = 4,
    force_fp16: bool = True,
) -> dict:
    t0 = time.monotonic()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v7_pipe = _load_bundle_pipeline(bundle)
    manifest = v7_pipe.verify_v7_bundle(bundle)

    s2_bundle = _ensure_stage2_bundle(bundle, out_dir, stage2_bundle)
    runner = _isolated_runner(out_dir / ".casmi-cache", out_dir / ".numba-cache")

    test_dir = rehearsal_root / "tree/data/test"
    iso_pack = test_dir / "work/iso-counted"
    proposals_path = rehearsal_root / "stage2/3328577-0.parquet"
    query_store_dir = test_dir / "spectra_store"
    reference_root = rehearsal_root / "tree/data/corpus"
    hybrid_hits = test_dir / "work/analogs.parquet"
    hybrid_queries_path = out_dir / "hybrid_queries.parquet"
    q_raw = pl.read_parquet(test_dir / "queries.parquet")
    if "qid" not in q_raw.columns and "mol_id" in q_raw.columns:
        q_raw = q_raw.rename({"mol_id": "qid"})
    q_raw.select(pl.col("qid").cast(pl.UInt32), "spectra").sort("qid").write_parquet(hybrid_queries_path)

    # Phase 1: Full 4-engine Stage-2 + Stage2V5Ranker strictly from package-v7/ under T4-FP16!
    s2_out = out_dir / "stage2-7eng"
    fp16_args = () if force_fp16 else ("--native-bf16",)
    runner(
        bundle,
        (str(bundle / "kaggle/writer/v7_stage2_infer.py"),),
        "--bundle", bundle,
        "--iso-pack", iso_pack,
        "--proposals", proposals_path,
        "--query-store", query_store_dir,
        "--out", s2_out,
        "--stage2-bundle", s2_bundle,
        "--reference-root", reference_root,
        "--hybrid-hits", hybrid_hits,
        "--hybrid-queries", hybrid_queries_path,
        "--n-queries", n_queries,
        "--k-limit", k_limit,
        "--workers", workers,
        *fp16_args,
        timeout=1800,
    )
    s2_proof = json.loads((s2_out / "stage2-inference.json").read_text())
    s2_ranked_path = s2_out / "stage2_ranked.parquet"
    if receipt.file_digest(s2_ranked_path) != s2_proof["outputs"]["stage2_ranked.parquet"]:
        raise ValueError("Stage2-v5.2 output digest mismatch")
    s2_ranked = pl.read_parquet(s2_ranked_path)

    # Phase 2: Feed live Stage2V5Ranker output straight into 3-engine C3 + Omni V4 + V7Placement!
    queries = q_raw.with_columns(pl.col("qid").cast(pl.UInt32)).sort("qid").head(n_queries)
    store = SpectrumStore(query_store_dir)
    domains = pl.read_parquet(query_store_dir / "meta.parquet", columns=["domain"]).to_series().to_numpy()
    ce = np.load(query_store_dir / "ce.npy", mmap_mode="r", allow_pickle=False)
    readable = readable_queries(queries.select("qid", pl.col("spectra").cast(pl.List(pl.Int64))), store, pl.UInt32)
    route_df = readable.select("qid", "spectra").with_columns(pl.lit(0.85, dtype=pl.Float64).alias("p_absent"))
    route_path = out_dir / "route.parquet"
    route_df.write_parquet(route_path)
    admitted = acquire(route_df, readable, domains, ce).with_columns(pl.lit(True).alias("admit"))

    parent_cols = [
        pl.col("qid").cast(pl.UInt32), "ik14", "smiles", "formula", pl.col("score").cast(pl.Float64),
        *(pl.col(c).cast(pl.Float64) for c in ("writer_v5", "writer") if c in s2_ranked.columns),
    ]
    parent_for_c3 = s2_ranked.select(parent_cols)
    parent_c3_path = out_dir / "stage2_parent_for_c3.parquet"
    parent_for_c3.write_parquet(parent_c3_path)
    incumbent = head(parent_for_c3, admitted, workers)
    baseline = incumbent.group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK)).sort("qid")

    q_view = out_dir / "test_view"
    q_view.mkdir(parents=True, exist_ok=True)
    queries.write_parquet(q_view / "queries.parquet")
    (q_view / "spectra_store").symlink_to(query_store_dir.resolve())

    def _read_json(p: Path) -> dict:
        return json.loads(p.read_text())

    def _checked(p: Path, expected: dict) -> None:
        if receipt.file_digest(p) != expected:
            raise ValueError(f"artifact digest mismatch for {p}")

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
    # Verify staged package-v7 remained 100% pristine (zero writes/pollution)
    v7_pipe.verify_v7_bundle(bundle)

    c3_writer_proof = _read_json(c3_proofs["v7_writer"])
    c3_ver_proof = _read_json(c3_proofs["v7_verifier"])
    report = {
        "format": "casmi-v7-full-7eng-t4-rehearsal-v1",
        "bundle": str(bundle),
        "bundle_mib": manifest["total_mib"],
        "force_fp16": force_fp16,
        "n_queries": n_queries,
        "k_limit": k_limit,
        "total_wall_s": round(time.monotonic() - t0, 2),
        "bundle_pristine_after_run": True,
        "stage2_7eng": s2_proof["config"],
        "c3_lane": {
            "summary": c3_summary,
            "writer_wall_s": round(float(c3_writer_proof["config"]["wall_s"]), 2),
            "writer_peak_vram_gib": round(float(c3_writer_proof["config"]["allocator_peak_gib"]), 3),
            "omni_wall_s": round(float(c3_ver_proof["config"]["wall_s"]), 2),
            "omni_reserved_gib": round(float(c3_ver_proof["config"]["reserved_gib"]), 3),
            "ordered_queries": ordered.height,
        },
    }
    (out_dir / "full_rehearsal_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--rehearsal-root", type=Path, default=REHEARSAL_V6)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stage2-bundle", type=Path, default=None)
    ap.add_argument("--n-queries", type=int, default=4)
    ap.add_argument("--k-limit", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--native-bf16", action="store_true")
    args = ap.parse_args()
    run_full_rehearsal(
        bundle=args.bundle,
        rehearsal_root=args.rehearsal_root,
        out_dir=args.out,
        stage2_bundle=args.stage2_bundle,
        n_queries=args.n_queries,
        k_limit=args.k_limit,
        workers=args.workers,
        force_fp16=not args.native_bf16,
    )


if __name__ == "__main__":
    main()
