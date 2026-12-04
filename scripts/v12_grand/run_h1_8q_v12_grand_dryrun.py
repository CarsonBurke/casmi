"""Live 2-shard FP16 dry-run & offline-vs-live feature parity audit on H1 (8q, ZERO sealed H2!)
exercising the EXACT staged `v12-Grand` Kaggle dataset.

Verifies:
  1. Live 2-shard (`--devices 0,0`) `run_v10_stage.py` execution of every active `v12-Grand` component:
     - `v12-CommonKey` Bayesian posterior issuer (`bundle_format == "v12_common_key_v1"`)
     - Live `RegimeTrust` `q_*` acquisition columns + `su_basin_std`
     - Live `Forward-v5 Anchored Latent-CE` (`fwd5_lce_bilat`, `fwd5_stock_bilat`, `fwd5_explained`, `fwd5_unmatched`)
     - Live `E2E-v2` (`fast_v2_step_e3_nan`)
     - Live `IsoDiff-v2` Top-8 2-shard arbitrator (`iso_delta`, `iso_gate`, `iso_score`, `iso_bilat`)
  2. `verify_release_invariants.py`: 0 Tier-1 hard fails, 0 NaNs, `dup_metric_key_qids == 0`, peak VRAM <= 6.0 GiB.
  3. Offline-vs-live feature parity on `q_*`, `su_basin_std`, `fwd5_lce_bilat`, and `iso_delta`/`iso_gate`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import polars as pl
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import REGIME_ACQ_COLS, extract_query_acquisition_features  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import SEV2_5M_V28_NAMES  # noqa: E402
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    SEV2_6M_V29_SWAP_NAMES,
    SEV2_7M_V29_NAMES,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
)

MAIN = Path("/home/marvin/Documents/repositories/casmi")
DRYRUN_H1 = check_unsealed(MAIN / "data/tmp/v8_release_20261129/dryrun_h1")
TEST_DIR = check_unsealed(MAIN / "data/tmp/lead/h1e2e/run/tree/data/test")
PKG_V7 = check_unsealed(MAIN / "data/tmp/kaggle_c3_live_20261126/package-v7")
V11_CACHE = check_unsealed(MAIN / "data/tmp/v11_unify_20261203/caches")
V12_CACHE = check_unsealed(MAIN / "data/tmp/v12_engines_20261203")
ISODIFF_DIR = check_unsealed(MAIN / "data/tmp/isodiff_v2_20261203/run_v1")


def _prep_8q_inputs(prep_dir: Path, stage_dir: Path) -> tuple[Path, Path, list[int]]:
    prep_dir.mkdir(parents=True, exist_ok=True)
    qids = sorted(int(q) for q in json.loads((DRYRUN_H1 / "qids8.json").read_text()))
    w_dir = prep_dir / "writer_work"
    w_dir.mkdir(parents=True, exist_ok=True)

    sf = pl.read_parquet(DRYRUN_H1 / "writer_work/slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    rk = pl.read_parquet(DRYRUN_H1 / "writer_work/ranked.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    sf.filter(pl.col("qid").is_in(qids)).write_parquet(w_dir / "slot_fill.parquet")
    rk.filter(pl.col("qid").is_in(qids)).write_parquet(w_dir / "ranked.parquet")

    sys.path.insert(0, str(stage_dir / "src"))
    from casmi.queries import read_queries

    q_meta = read_queries(TEST_DIR / "queries.parquet").select(
        pl.col("qid").cast(pl.Int64), pl.col("molecule_id").cast(pl.String)
    )
    q_to_mid = dict(q_meta.iter_rows())
    sample_p = prep_dir / "sample_submission.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for q in qids:
            w.writerow([q_to_mid[q], "CCO"])
    return w_dir, sample_p, qids


def _run_stage_from_staged(
    stage_dir: Path,
    devices: str,
    work_dir: Path,
    writer_work: Path,
    sample_p: Path,
    workers: int,
) -> dict:
    hdr = json.loads((stage_dir / "casmi-v10-release.json").read_text())
    ortho = hdr["orthogonal_physics"]
    fh = hdr["formula_head"]
    iso = hdr.get("isodiff_v2") or {}
    specuni_paths = [str(stage_dir / rel) for rel in hdr["specuni_relpaths"]]
    cmd = [
        sys.executable,
        "-B",
        str(stage_dir / "scripts/v10_release/run_v10_stage.py"),
        "--writer-work", str(writer_work),
        "--test-dir", str(TEST_DIR),
        "--flash-corpus-dir", str(MAIN / "data/library"),
        "--library-gnps", str(stage_dir / hdr["library_gnps_relpath"]),
        "--specuni-ckpt", ",".join(specuni_paths),
        "--c1-ckpt", str(stage_dir / hdr["c1_relpath"]),
        "--c1-min-prob", str(hdr["c1_min_prob"]),
        "--no-quarantine",
        "--specembed-ckpt", str(stage_dir / hdr["specembed_relpath"]),
        "--specembed-index", str(stage_dir / hdr["specembed_index_relpath"]),
        "--sample", str(sample_p),
        "--work", str(work_dir),
        "--workers", str(workers),
        "--top-k", str(hdr["top_k"]),
        "--k-member", str(hdr["k_member"]),
        "--k-written", str(hdr["k_written"]),
        "--k-edit", str(hdr["k_edit"]),
        "--chunk-k", str(hdr["chunk_k"]),
        "--batch-queries", str(hdr["batch_queries"]),
        "--max-scans", str(hdr["max_scans"]),
        "--devices", devices,
        "--w-s2", str(hdr["w_s2"]),
        "--v11-unify-bundle", str(stage_dir / hdr["v11_unify_bundle_relpath"]),
        "--slot-fill-weights", str(stage_dir / hdr["slot_fill_weights_relpath"]),
        "--ortho-package-v7", str(PKG_V7),
        "--ortho-e2e-ckpt", str(stage_dir / ortho["e2e_relpath"]),
        "--ortho-w-e2e", str(ortho["w_e2e"]),
        "--ortho-e2e-tta-mode", str(ortho["e2e_tta_mode"]),
        "--ortho-e2e-max-candidates", str(ortho["e2e_max_candidates"]),
        "--ortho-tc-ckpt", str(stage_dir / ortho["tcv3_relpath"]),
        "--ortho-w-tc", str(ortho["w_tc"]),
        "--ortho-tc-use-rag",
        "--ortho-tc-no-tta",
        "--ortho-fwd5-ckpt", str(stage_dir / ortho["fwd5_relpath"]),
        "--ortho-w-fwd40", str(ortho["w_fwd40"]),
        "--ortho-fwd45-ckpt", str(stage_dir / ortho["fwd45_relpath"]),
        "--ortho-w-fwd45", str(ortho["w_fwd45"]),
        "--consensus-mode", str(ortho["consensus_mode"]),
        "--fh-writer-ckpt", str(PKG_V7 / fh["writer_relpath"]),
        "--fh-index-dir", str(PKG_V7 / fh["index_relpath"]),
        "--fh-db-structures", str(MAIN / "data/db/structures.parquet"),
        "--fh-inverse-ckpt", str(MAIN / "data/kaggle/casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix/data/models/inverse.pt"),
        "--fh-rescue-top-k", str(fh["rescue_top_k"]),
        "--fh-rescue-min-prob", str(fh["rescue_min_prob"]),
        "--fh-max-rescue-per-query", str(fh["max_rescue_per_query"]),
        "--fh-max-total-k", str(fh["max_total_k"]),
    ]
    if ortho.get("fwd5_latent_ce"):
        cmd.append("--ortho-fwd5-latent-ce")
    if iso.get("enabled") and iso.get("ckpt_relpath"):
        cmd.extend(["--isodiff-v2-ckpt", str(stage_dir / iso["ckpt_relpath"])])
        cmd.extend(["--isodiff-v2-top-k", str(iso.get("top_k", 8))])

    cache_dir = work_dir / "casmi_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "CASMI_SRC": str(stage_dir / "src"),
        "CASMI_CACHE_ROOT": str(cache_dir),
        "PYTHONPATH": str(stage_dir / "src"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True)
    rec = json.loads((work_dir / "v10_stage_receipt.json").read_text())
    rec["_outer_wall_s"] = round(time.monotonic() - t0, 2)
    return rec


def _audit_offline_vs_live_parity(
    live_slate: pl.DataFrame,
    qids: list[int],
    hdr: dict,
    packed_queries_path: Path | None = None,
) -> dict:
    """Compare live `scored_slate` features vs offline H1 caches on overlapping `(qid, ik14)` / `qid`."""
    parity: dict[str, dict] = {}

    # 1. Exact query acquisition features (`q_*`, REGIME_ACQ_COLS): must be 0.0 max abs diff on matched scan cap!
    ref_q_path = (
        packed_queries_path
        if (packed_queries_path is not None and packed_queries_path.is_file())
        else check_unsealed(MAIN / "data/tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet")
    )
    h1_qdf = pl.read_parquet(
        ref_q_path,
        columns=["qid", "spectra"],
    ).with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(qids))
    off_acq = extract_query_acquisition_features(h1_qdf, SpectrumStore(TEST_DIR / "spectra_store"))
    live_acq = (
        live_slate.select(["qid", *[c for c in REGIME_ACQ_COLS if c in live_slate.columns]])
        .unique("qid", keep="first")
        .sort("qid")
    )
    j_acq = off_acq.sort("qid").join(live_acq, on="qid", how="inner", suffix="_live")
    q_diffs = {}
    for col in REGIME_ACQ_COLS:
        if f"{col}_live" not in j_acq.columns:
            q_diffs[col] = {"missing": True}
            continue
        a = j_acq[col].to_numpy().astype(np.float64)
        b = j_acq[f"{col}_live"].to_numpy().astype(np.float64)
        q_diffs[col] = {"max_abs": float(np.max(np.abs(a - b))), "n_q": int(j_acq.height)}
    parity["q_regime_acq"] = {
        "n_q_matched": int(j_acq.height),
        "all_exact_zero": all(v.get("max_abs", 1.0) == 0.0 for v in q_diffs.values()),
        "per_col": q_diffs,
    }

    # 2. `su_basin_std` parity vs offline SpecUni per_model cache
    n_su = len(hdr.get("specuni_relpaths") or [])
    has_v29 = any("v29" in p for p in (hdr.get("specuni_relpaths") or []))
    su_names = SEV2_7M_V29_NAMES if (n_su == 7 and has_v29) else (SEV2_6M_V29_SWAP_NAMES if has_v29 else SEV2_5M_V28_NAMES)
    h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
    off_su = _build_specuni_df_with_basin_std(h1_keys, h1_pm, su_names).filter(pl.col("qid").is_in(qids))
    if "su_basin_std" in live_slate.columns:
        j_su = live_slate.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("su_basin_std").cast(pl.Float64).alias("live"),
        ).group_by(["qid", "ik14"]).agg(pl.col("live").mean()).join(
            off_su.select("qid", "ik14", pl.col("su_basin_std").alias("off")), on=["qid", "ik14"], how="inner"
        )
        a, b = j_su["live"].to_numpy(), j_su["off"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        d = np.abs(a[ok] - b[ok])
        rho = float(spearmanr(a[ok], b[ok]).statistic) if int(ok.sum()) >= 5 else float("nan")
        parity["su_basin_std"] = {
            "n_matched": int(ok.sum()),
            "med_abs": round(float(np.median(d)), 6) if d.size else float("nan"),
            "p95_abs": round(float(np.percentile(d, 95)), 6) if d.size else float("nan"),
            "spearman_rho": round(rho, 6),
        }

    # 3. `fwd5_lce_bilat` parity vs offline `fwd5_lce_h1.parquet`
    if "fwd5_lce_bilat" in live_slate.columns:
        off_lce = (
            pl.read_parquet(V12_CACHE / "fwd5_lce_h1.parquet")
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .filter(pl.col("qid").is_in(qids))
            .group_by(["qid", "ik14"])
            .agg(pl.col("fwd5_lce_bilat").cast(pl.Float64).max().alias("off"))
        )
        j_lce = live_slate.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("fwd5_lce_bilat").cast(pl.Float64).alias("live"),
        ).group_by(["qid", "ik14"]).agg(pl.col("live").max()).join(off_lce, on=["qid", "ik14"], how="inner")
        a, b = j_lce["live"].to_numpy(), j_lce["off"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        d = np.abs(a[ok] - b[ok])
        rho = float(spearmanr(a[ok], b[ok]).statistic) if int(ok.sum()) >= 5 else float("nan")
        parity["fwd5_lce_bilat"] = {
            "n_matched": int(ok.sum()),
            "med_abs": round(float(np.median(d)), 6) if d.size else float("nan"),
            "p95_abs": round(float(np.percentile(d, 95)), 6) if d.size else float("nan"),
            "spearman_rho": round(rho, 6),
        }

    # 4. `iso_delta` / `iso_gate` live telemetry & overlap parity with offline IsoDiff-v2 cache
    iso_hdr = hdr.get("isodiff_v2") or {}
    if iso_hdr.get("enabled") and "iso_delta" in live_slate.columns:
        ckpt_rel = str(iso_hdr.get("ckpt_relpath") or "")
        ep_tag = "ep3" if "epoch3" in ckpt_rel else "ep1"
        off_iso_p = ISODIFF_DIR / f"eval_{ep_tag}_full/h1_isodiff.parquet"
        live_iso = live_slate.filter(pl.col("iso_delta").is_finite())
        entry: dict = {
            "live_rows_scored": int(live_iso.height),
            "live_qids_scored": int(live_iso["qid"].n_unique()),
            "live_nan_delta": int(live_iso["iso_delta"].is_nan().sum()),
            "live_nan_gate": int(live_iso["iso_gate"].is_nan().sum()),
        }
        if off_iso_p.is_file():
            off_iso = (
                pl.read_parquet(off_iso_p)
                .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
                .filter(pl.col("qid").is_in(qids))
                .group_by(["qid", "ik14"])
                .agg(
                    pl.col("iso_delta").cast(pl.Float64).mean().alias("off_d"),
                    pl.col("iso_gate").cast(pl.Float64).mean().alias("off_g"),
                )
            )
            j_iso = live_iso.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("iso_delta").cast(pl.Float64).alias("live_d"),
                pl.col("iso_gate").cast(pl.Float64).alias("live_g"),
            ).group_by(["qid", "ik14"]).agg(pl.col("live_d").mean(), pl.col("live_g").mean()).join(
                off_iso, on=["qid", "ik14"], how="inner"
            )
            if j_iso.height >= 3:
                dd = np.abs(j_iso["live_d"].to_numpy() - j_iso["off_d"].to_numpy())
                dg = np.abs(j_iso["live_g"].to_numpy() - j_iso["off_g"].to_numpy())
                entry["n_overlap_vs_offline_top8"] = int(j_iso.height)
                entry["delta_med_abs"] = round(float(np.median(dd)), 5)
                entry["gate_med_abs"] = round(float(np.median(dg)), 5)
                entry["delta_spearman"] = round(
                    float(spearmanr(j_iso["live_d"].to_numpy(), j_iso["off_d"].to_numpy()).statistic), 5
                )
        parity["isodiff_v2"] = entry
    return parity


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--devices", type=str, default="0,0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-vram-gib", type=float, default=6.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hdr = json.loads((args.stage_dir / "casmi-v10-release.json").read_text())

    with Scope() as scope:
        writer_work, sample_p, qids = _prep_8q_inputs(args.out_dir / "prep", args.stage_dir)
        run_dir = args.out_dir / "run_2shard"
        print(f"=== Running live 2-shard H1 (8q) dry-run from {args.stage_dir} (devices={args.devices}) ===", flush=True)
        rec = _run_stage_from_staged(args.stage_dir, args.devices, run_dir, writer_work, sample_p, args.workers)

        # Verify release invariants (0 Tier-1 hard fails, peak VRAM <= 6.0 GiB, 0 NaNs, 0 dup mkeys)
        inv_json = args.out_dir / "h1_2shard_invariants.json"
        v_cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts/v10_release/verify_release_invariants.py"),
            "--dataset-dir", str(args.stage_dir),
            "--receipt", str(run_dir / "v10_stage_receipt.json"),
            "--submission", str(run_dir / "out/submission.csv"),
            "--sample", str(sample_p),
            "--scored-slate", str(run_dir / "serve/scored_slate.parquet"),
            "--queries", str(TEST_DIR / "queries.parquet"),
            "--expected-rows", "8",
            "--max-vram-gib", str(args.max_vram_gib),
            "--json-out", str(inv_json),
        ]
        subprocess.run(v_cmd, check=True)

        # Offline-vs-live feature parity audit
        live_slate = pl.read_parquet(run_dir / "serve/scored_slate.parquet")
        parity = _audit_offline_vs_live_parity(
            live_slate, qids, hdr, packed_queries_path=run_dir / "packed_queries.parquet"
        )

        shards = rec.get("shards") or []
        vram_vals = [
            float(v)
            for sh in shards
            for v in (
                (sh.get("specuni") or {}).get("peak_vram_gib", 0.0),
                (sh.get("c1_live") or {}).get("peak_vram_gib", 0.0),
                (sh.get("orthogonal_physics") or {}).get("peak_vram_gib", 0.0),
            )
        ]
        if isinstance(rec.get("isodiff_v2"), dict):
            vram_vals.append(float(rec["isodiff_v2"].get("peak_vram_gib", 0.0)))
        peak_vram = max(vram_vals, default=0.0)

        summary = {
            "stage_dir": str(args.stage_dir),
            "devices": args.devices,
            "bundle_format": rec.get("bundle_format"),
            "wall_s": rec.get("wall_s"),
            "outer_wall_s": rec.get("_outer_wall_s"),
            "peak_vram_gib_per_shard": round(peak_vram, 3),
            "max_vram_cap_gib": args.max_vram_gib,
            "isodiff_v2": rec.get("isodiff_v2"),
            "decision": (rec.get("decision") or {}).get("v12_common_key"),
            "submission": rec.get("submission"),
            "write_stats": rec.get("write_stats"),
            "invariants_report": json.loads(inv_json.read_text()),
            "offline_vs_live_parity": parity,
            "usage": scope.report(),
        }
        out_p = args.out_dir / "v12_grand_h1_8q_dryrun_report.json"
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
        print("=== V12-GRAND H1 8q 2-SHARD DRY-RUN SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        assert parity["q_regime_acq"]["all_exact_zero"], f"q_* parity failed: {parity['q_regime_acq']}"
        assert peak_vram <= args.max_vram_gib, f"peak VRAM {peak_vram} > {args.max_vram_gib}"


if __name__ == "__main__":
    main()
