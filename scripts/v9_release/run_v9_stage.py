"""Standalone `v9-release` Stage-B Kaggle serving runner (invoked after proven `fsi-fix` `w1.py`).

Supports two 100%-live-servable `v9` modes on Kaggle 2xT4 (<= 5 GiB FP16 VRAM):
  1. `clean_su234`: 3-model `SpecUni v2+v3+v4` + `c2` (ZERO legacy Forward/E2E/TreeCross/SpecDuel/W5,
     skips `omni.count`, ~7 min on 400q / ~35 min on 2,000q 2xT4, SwapGuard `.6434/.0842/.119 PASS`,
     all-time W1 `disjoint_class_mix .7226*`, EnvNP250 `.8805*`).
  2. `hybrid_e0_fwd5_su23`: Full live-servable hybrid (`Forward-v4.0 + v4.5 + v5-physics-v3` +
     `E2E-TTA fast_v1` + `TreeCross-TTA` + `SpecUni v2+v3`, SwapGuard `.6780/.0996/.113 PASS`,
     EnvNP250 `.8797*`, H1 `.5533*`).

Both modes run `serve_v8_on_v7fix.py` with sequential FP16 `SpecUni` loading (`K_chunk=32`,
`max_frags_per_unit=120_000` heavy-NP VRAM guard) across all visible GPUs (`--devices 0,1` on 2xT4)
and strictly verify zero NaNs, exact sample IDs/order, and zero duplicate `metric_key`s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import compile_cache, receipt
from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack, select_top64_union

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.v8_release.run_v8_stage import collect_slot_fill, verify_submission_csv  # noqa: E402


def build_compact_iso_pack_v9(
    *,
    slots_path: Path,
    ranked_path: Path,
    queries_path: Path,
    spectra_store_dir: Path,
    package_v7: Path,
    pack_dir: Path,
    drawings_path: Path,
    top_k: int = 64,
    max_scans: int = 16,
    workers: int = 4,
    force_fp16: bool = True,
    need_e2e_edges: bool = True,
) -> dict:
    """Build compact top-K union `iso_pack` (`omni.pack` + optional `omni.count`) and `drawings.parquet`."""
    import torch

    from casmi.config import apply_overrides
    from casmi.e2s.ktrain import keys_of
    from casmi.forward.train import TrainConfig
    from casmi.isoformer.kaggle_serve import configure_fp16
    from casmi.omni import evaluate as omni
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    slots = pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64))
    ranked = pl.scan_parquet(ranked_path).with_columns(pl.col("qid").cast(pl.Int64))
    r_cols = ranked.collect_schema().names()
    score_col = "score" if "score" in r_cols else ("stage2_score" if "stage2_score" in r_cols else "s2")

    listed_keys = slots.filter(~pl.col("written")).select("qid", "ik14").unique(["qid", "ik14"]).lazy()
    listed_meta = (
        ranked.select("qid", "ik14", "formula", pl.col(score_col).cast(pl.Float64).alias("s2"))
        .join(listed_keys, on=["qid", "ik14"], how="semi")
        .collect(engine="streaming")
    )
    slots_s2 = slots.join(listed_meta, on=["qid", "ik14"], how="left", validate="m:1")
    union_keys = select_top64_union(slots_s2, k=top_k)

    listed_smiles = (
        slots_s2.filter(~pl.col("written"))
        .select("qid", "ik14", "smiles", pl.col("formula").fill_null("").alias("formula"))
        .unique(["qid", "ik14"])
    )
    nominees = (
        union_keys.join(listed_smiles, on=["qid", "ik14"], how="left", validate="1:1")
        .sort("qid", "ik14")
        .with_columns(is_true=pl.lit(False))
    )
    pack_dir.parent.mkdir(parents=True, exist_ok=True)
    nominees_path = pack_dir.parent / "union_nominees.parquet"
    nominees.write_parquet(nominees_path)

    store = SpectrumStore(spectra_store_dir)
    raw_queries = read_queries(queries_path).select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    capped_queries = cap_query_spectra_for_pack(raw_queries, store, max_scans=max_scans)
    n_capped = int((raw_queries["spectra"].list.len() > capped_queries["spectra"].list.len()).sum())

    eng_cfg = json.loads((package_v7 / "engines.json").read_text())["engines"]
    fwd_ckpt = package_v7 / eng_cfg["forward"]["bundle_relpath"]
    state = torch.load(fwd_ckpt, map_location="cpu", mmap=True, weights_only=False)
    fwd_cfg = TrainConfig()
    apply_overrides(fwd_cfg, state["config"], ignore_unknown=True)
    del state

    workers = compile_cache.pool_size(workers)
    omni.pack(
        pack_dir,
        nominees.select("qid", "ik14", "smiles", "formula", "is_true"),
        capped_queries,
        store,
        fwd_cfg,
        {"nominees": nominees_path, "queries": queries_path},
        workers=workers,
    )
    row_id = hashlib.sha256((pack_dir / "table.parquet").read_bytes()).hexdigest()
    for entry in ("build.json", "packed/packed.json"):
        p = pack_dir / entry
        if p.is_file():
            receipt.write(p, json.loads(p.read_text()) | {"rows_id": row_id})
    table = pl.read_parquet(pack_dir / "table.parquet")
    table_with_sm = table.join(
        nominees.select(pl.col("qid").cast(table.schema["qid"]), "ik14", "smiles"),
        on=["qid", "ik14"],
        how="left",
        validate="1:1",
    )
    unique_drawings = table_with_sm.filter("ok").select("row", "smiles").unique("row").sort("row")
    drawings_path.parent.mkdir(parents=True, exist_ok=True)
    unique_drawings.write_parquet(drawings_path)

    if need_e2e_edges:
        bb_ckpt = package_v7 / eng_cfg["e2e_backbone"]["bundle_relpath"]
        bb_cfg = omni.network_config(bb_ckpt, None)
        adducts = tuple(torch.load(bb_ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
        rows = (
            table.filter("ok")
            .select("qid", "row")
            .join(pl.read_parquet(pack_dir / "queries.parquet"), on="qid", validate="m:1")
            .explode("spectra", empty_as_null=False)
        )
        if force_fp16:
            configure_fp16()
        omni.count(pack_dir, bb_cfg, adducts, np.unique(keys_of(rows["row"], rows["spectra"])), print)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "wall_s": round(time.monotonic() - t0, 2),
        "queries_total": raw_queries.height,
        "queries_scan_capped": n_capped,
        "max_scans": max_scans,
        "union_rows": nominees.height,
        "ok_rows": int(table["ok"].sum()),
        "unique_drawings": unique_drawings.height,
        "need_e2e_edges": bool(need_e2e_edges),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--writer-work", type=Path, required=True, help="TREE/writer/work (ranked.parquet + slot_fill.parquet)")
    ap.add_argument("--test-dir", type=Path, required=True, help="TREE/data/test (queries.parquet, spectra_store, work/analogs.parquet)")
    ap.add_argument("--corpus-dir", type=Path, required=True, help="TREE/data/corpus (spectra_store, structures.parquet)")
    ap.add_argument("--package-v7", type=Path, required=True, help="Localized casmi-package-v7 root")
    ap.add_argument("--bundle-json", type=Path, required=True, help="v9 model_bundle.json")
    ap.add_argument("--slot-fill-weights", type=Path, required=True, help="writer/slot_fill.json")
    ap.add_argument(
        "--serve-mode",
        choices=("clean_su234", "clean_su3467", "hybrid_e0_fwd5_su23", "hybrid_e0_fwd5_su3467"),
        default="clean_su3467",
    )
    ap.add_argument(
        "--specuni-ckpt",
        action="append",
        required=True,
        help="SpecUni EMA checkpoint path (repeatable or comma-separated for v3+v4+v6+v7-arch)",
    )
    ap.add_argument("--specuni-tta", action="store_true")
    ap.add_argument("--specuni-chunk-k", type=int, default=32)
    ap.add_argument("--c1-ckpt", type=Path, default=None, help="Optional C1NeuralMatcher v2 checkpoint")
    ap.add_argument("--c1-prob-thresh", type=float, default=0.80)
    ap.add_argument("--c1-weight", type=float, default=35.0)
    ap.add_argument("--c1-min-peaks", type=int, default=2)
    ap.add_argument("--fwd45-ckpt", type=Path, default=None, help="Forward-v4.5 ema_fixed.pt (required for hybrid mode)")
    ap.add_argument("--fwd5-ckpt", type=Path, default=None, help="Forward-v5-Physics-v3 ema_fixed.pt (optional for hybrid mode)")
    ap.add_argument("--sample", type=Path, required=True, help="sample_submission.csv")
    ap.add_argument("--work", type=Path, required=True, help="Working directory (TREE/v9)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--e2e-max-candidates", type=int, default=64)
    ap.add_argument("--e2e-anchor", type=int, default=16)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument("--e2e-tta-mode", choices=("prod_v1", "fast_v1", "none"), default="fast_v1")
    ap.add_argument("--devices", type=str, default=None)
    ap.add_argument("--native-bf16", action="store_true")
    ap.add_argument("--qids-json", type=Path, default=None)
    ap.add_argument("--pack-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    specuni_ckpts = [
        part.strip()
        for item in args.specuni_ckpt
        for part in str(item).split(",")
        if part.strip()
    ]
    if not specuni_ckpts:
        raise ValueError("At least one --specuni-ckpt is required")
    is_clean = args.serve_mode.startswith("clean_")
    if not is_clean and args.fwd45_ckpt is None:
        raise ValueError(f"{args.serve_mode} mode requires --fwd45-ckpt")

    t0 = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    ranked_path = args.writer_work / "ranked.parquet"
    if not ranked_path.is_file():
        raise FileNotFoundError(f"Missing ranked.parquet: {ranked_path}")
    slots_path = collect_slot_fill(args.writer_work, args.work / "slot_fill.parquet")
    queries_path = args.test_dir / "queries.parquet"
    spectra_store_dir = args.test_dir / "spectra_store"

    if args.qids_json is not None:
        keep_q = set(json.loads(args.qids_json.read_text()))
        sub_slots = args.work / "sub_slot_fill.parquet"
        pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64)).filter(
            pl.col("qid").is_in(sorted(keep_q))
        ).write_parquet(sub_slots)
        slots_path = sub_slots

    pack_dir = args.work / "iso_pack"
    drawings_path = args.work / "drawings.parquet"
    pack_rep_path = args.work / "pack_report.json"

    if args.pack_only:
        pack_rep = build_compact_iso_pack_v9(
            slots_path=slots_path,
            ranked_path=ranked_path,
            queries_path=queries_path,
            spectra_store_dir=spectra_store_dir,
            package_v7=args.package_v7,
            pack_dir=pack_dir,
            drawings_path=drawings_path,
            top_k=args.top_k,
            max_scans=args.max_scans,
            workers=args.workers,
            force_fp16=not args.native_bf16,
            need_e2e_edges=not is_clean,
        )
        receipt.write(pack_rep_path, pack_rep)
        print(f"[v9-stage] compact iso_pack ready: {json.dumps(pack_rep)}", flush=True)
        return

    # Run omni.pack (+ optional omni.count) in a short child subprocess so 100% of GPU-0 CUDA context is freed
    pack_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--writer-work", str(args.writer_work),
        "--test-dir", str(args.test_dir),
        "--corpus-dir", str(args.corpus_dir),
        "--package-v7", str(args.package_v7),
        "--bundle-json", str(args.bundle_json),
        "--slot-fill-weights", str(args.slot_fill_weights),
        "--serve-mode", args.serve_mode,
        "--specuni-ckpt", ",".join(specuni_ckpts),
        "--sample", str(args.sample),
        "--work", str(args.work),
        "--workers", str(args.workers),
        "--top-k", str(args.top_k),
        "--max-scans", str(args.max_scans),
        "--pack-only",
    ]
    if args.fwd45_ckpt is not None:
        pack_cmd.extend(["--fwd45-ckpt", str(args.fwd45_ckpt)])
    if args.native_bf16:
        pack_cmd.append("--native-bf16")
    if args.qids_json is not None:
        pack_cmd.extend(["--qids-json", str(args.qids_json)])
    print("+", *pack_cmd, flush=True)
    subprocess.run(pack_cmd, check=True)
    pack_rep = json.loads(pack_rep_path.read_text())

    import torch

    devices_arg = args.devices
    if devices_arg is None:
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 2:
            devices_arg = ",".join(str(i) for i in range(n_gpu))
    print(f"[v9-stage] launching serve_v8_on_v7fix.py (mode={args.serve_mode}, devices={devices_arg!r}, specuni={len(specuni_ckpts)})", flush=True)

    out_dir = args.work / "out"
    serve_script = Path(__file__).resolve().parents[1] / "v8_release/serve_v8_on_v7fix.py"
    cmd = [
        sys.executable,
        str(serve_script),
        "--slots", str(slots_path),
        "--ranked", str(ranked_path),
        "--bundle-json", str(args.bundle_json),
        "--slot-fill-weights", str(args.slot_fill_weights),
        "--arm", "arm2",
        "--top-k", str(args.top_k),
        "--workers", str(args.workers),
        "--out", str(out_dir),
        "--live-engines",
        "--prebuilt-pack",
        "--drawings", str(drawings_path),
        "--package-v7", str(args.package_v7),
        "--iso-pack", str(pack_dir),
        "--query-store", str(spectra_store_dir),
        "--specuni-ckpt", ",".join(specuni_ckpts),
        "--specuni-chunk-k", str(args.specuni_chunk_k),
        "--queries", str(queries_path),
        "--sample", str(args.sample),
    ]
    if args.specuni_tta:
        cmd.append("--specuni-tta")
    if args.c1_ckpt is not None:
        cmd.extend([
            "--c1-ckpt", str(args.c1_ckpt),
            "--c1-corpus-dir", str(args.corpus_dir),
            "--c1-prob-thresh", str(args.c1_prob_thresh),
            "--c1-weight", str(args.c1_weight),
            "--c1-min-peaks", str(args.c1_min_peaks),
        ])
    if is_clean:
        cmd.extend(["--no-fwd40", "--no-e2e", "--no-tc"])
    else:
        eng_cfg = json.loads((args.package_v7 / "engines.json").read_text())["engines"]
        fwd40_ckpt = args.package_v7 / eng_cfg["forward"]["bundle_relpath"]
        cmd.extend([
            "--fwd40-ckpt", str(fwd40_ckpt),
            "--fwd45-ckpt", str(args.fwd45_ckpt),
            "--e2e-tta-mode", args.e2e_tta_mode,
            "--e2e-max-candidates", str(args.e2e_max_candidates),
            "--e2e-anchor", str(args.e2e_anchor),
        ])
        if args.fwd5_ckpt is not None:
            cmd.extend(["--fwd5-ckpt", str(args.fwd5_ckpt)])
    if args.native_bf16:
        cmd.append("--native-bf16")
    if devices_arg:
        cmd.extend(["--devices", devices_arg])

    analogs_path = args.test_dir / "work/analogs.parquet"
    if analogs_path.is_file() and (args.corpus_dir / "spectra_store").is_dir():
        pack_qids = pl.read_parquet(pack_dir / "queries.parquet", columns=["qid"]).with_columns(pl.col("qid").cast(pl.Int64))
        ana_df = pl.read_parquet(analogs_path).with_columns(pl.col("qid").cast(pl.Int64))
        ana_clean = ana_df.join(pack_qids, on="qid", how="semi")
        clean_ana_p = args.work / "analogs_clean.parquet"
        ana_clean.write_parquet(clean_ana_p)
        cmd.extend([
            "--reference-root", str(args.corpus_dir),
            "--hybrid-hits", str(clean_ana_p),
            "--hybrid-queries", str(pack_dir / "queries.parquet"),
        ])

    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True)

    rec_p = out_dir / "v8_release_receipt.json"
    rec = json.loads(rec_p.read_text())
    if int(rec.get("nan_scores", -1)) != 0:
        raise RuntimeError(f"v9-release produced nan_scores={rec.get('nan_scores')}")
    sub_p = out_dir / "submission.csv"
    sub_check = verify_submission_csv(sub_p, args.sample, workers=args.workers)
    stage_summary = {
        "format": "casmi-v9-stage-v1",
        "serve_mode": args.serve_mode,
        "specuni_ckpts": [Path(p).name for p in specuni_ckpts],
        "wall_s": round(time.monotonic() - t0, 2),
        "devices": devices_arg or "0",
        "pack": pack_rep,
        "submission": sub_check,
        "receipt": rec,
    }
    receipt.write(args.work / "v9_stage_receipt.json", stage_summary)
    print(f"[v9-stage] COMPLETE ({stage_summary['wall_s']}s): {json.dumps(sub_check)}", flush=True)


if __name__ == "__main__":
    main()
