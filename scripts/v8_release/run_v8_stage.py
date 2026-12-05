"""Standalone `v8-release` Stage-B Kaggle serving runner (invoked after proven `fsi-fix` `w1.py`).

Given the directory layout left on disk by `casmi-arm-fsi-fix` (`w1.py`):
  1. Locates (or concatenates across 2xT4 `part*/` shards) `slot_fill.parquet` + `ranked.parquet`.
  2. Selects exact top-64 union (`release` U `s2`) and builds a compact `iso_pack` (`omni.pack` +
     `omni.count`) with extreme multi-scan bags (>32 scans) deterministically stratified for
     E2E/TreeCross VRAM safety while keeping 100% of all scans for Forward-TTA v4.0/v4.5!
  3. Runs `serve_v8_on_v7fix.py` (`--live-engines --prebuilt-pack --e2e-tta-mode fast_v1
     --e2e-max-candidates 64 --e2e-anchor 16`) across all visible GPUs (`--devices 0,1` on 2xT4).
  4. Validates `v8_release_receipt.json` + `submission.csv` (zero NaNs, exact sample IDs/count,
     zero duplicate `metric_key`s per row) before returning exit 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl

from casmi import compile_cache, receipt
from casmi.specworld.data import check_unsealed
from casmi.v8_unify.release_contract import (
    resolve_pinned_c1_corpus_name,
    resolve_pinned_c1_corpus_spectra_meta_sha256,
    resolve_pinned_c1_corpus_spectra_store_sha256,
    resolve_pinned_c1_corpus_structures_sha256,
    validate_c1_corpus_dir,
)
from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack, select_top64_union


def resolve_c1_corpus_dir(
    *,
    c1_ckpt: Path | None,
    c1_corpus_dir: Path | None,
    stage_a_corpus_dir: Path | None,
    c1_gate_exact_eligible: bool,
    bundle_raw: Mapping[str, object] | None = None,
) -> Path | None:
    """Resolve the C1 corpus directory fail-closed when a pinned corpus (e.g. `library_open_v2`) is configured.

    NEVER silently substitutes the Stage-A `--corpus-dir` when C1 gating pins a dedicated corpus!
    """
    if c1_ckpt is None:
        return None
    pinned = resolve_pinned_c1_corpus_name(
        bundle_raw,
        c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
    )
    if pinned is not None:
        if c1_corpus_dir is None:
            raise ValueError(
                f"C1 gating configured for pinned corpus {pinned!r} requires explicit --c1-corpus-dir; "
                "refusing to silently substitute Stage-A --corpus-dir"
            )
        p = check_unsealed(c1_corpus_dir)
        exp_sha = resolve_pinned_c1_corpus_structures_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            pinned_corpus_name=pinned,
            context="run_v8_stage:c1_corpus_dir",
        )
        exp_meta_sha = resolve_pinned_c1_corpus_spectra_meta_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            pinned_corpus_name=pinned,
            context="run_v8_stage:c1_corpus_dir",
        )
        exp_store_sha = resolve_pinned_c1_corpus_spectra_store_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(c1_gate_exact_eligible),
            pinned_corpus_name=pinned,
            context="run_v8_stage:c1_corpus_dir",
        )
        validate_c1_corpus_dir(
            p,
            expected_structures_sha256=exp_sha,
            expected_spectra_meta_sha256=exp_meta_sha,
            expected_spectra_store_sha256=exp_store_sha,
            pinned_corpus_name=pinned,
            verify_payload_hashes=True,
            context="run_v8_stage:c1_corpus_dir",
        )
        return p
    return c1_corpus_dir if c1_corpus_dir is not None else stage_a_corpus_dir


def collect_slot_fill(writer_work: Path, out_path: Path) -> Path:
    """Locate single-GPU `slot_fill.parquet` or concat 2xT4 `part*/slot_fill.parquet` shards."""
    direct = writer_work / "slot_fill.parquet"
    if direct.is_file():
        return direct
    parts = sorted(writer_work.glob("part*/slot_fill.parquet"))
    if not parts:
        raise FileNotFoundError(f"No slot_fill.parquet found under {writer_work} or {writer_work}/part*/")
    dfs = [pl.read_parquet(p) for p in parts]
    combined = pl.concat(dfs, how="vertical_relaxed")
    if combined.select("qid", "ik14").is_duplicated().any():
        raise ValueError("Concatenated part*/slot_fill.parquet contains duplicate (qid, ik14) rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(out_path)
    return out_path


def build_compact_iso_pack(
    *,
    slots_path: Path,
    ranked_path: Path,
    queries_path: Path,
    spectra_store_dir: Path,
    package_v7: Path,
    pack_dir: Path,
    drawings_path: Path,
    top_k: int = 64,
    max_scans: int = 32,
    workers: int = 4,
    force_fp16: bool = True,
) -> dict:
    """Build compact top-K union `iso_pack` (`omni.pack` + `omni.count`) and `drawings.parquet`."""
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
    n_capped = int(
        (raw_queries["spectra"].list.len() > capped_queries["spectra"].list.len()).sum()
    )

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
    # Preserve smiles for drawings.parquet & rewrite table digest if needed (table already has qid, ik14, formula, row, ok)
    table_with_sm = table.join(
        nominees.select(pl.col("qid").cast(table.schema["qid"]), "ik14", "smiles"),
        on=["qid", "ik14"],
        how="left",
        validate="1:1",
    )
    unique_drawings = table_with_sm.filter("ok").select("row", "smiles").unique("row").sort("row")
    drawings_path.parent.mkdir(parents=True, exist_ok=True)
    unique_drawings.write_parquet(drawings_path)

    # Edge count on GPU (FP16-safe on T4)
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
    }


def verify_submission_csv(sub_path: Path, sample_path: Path, *, workers: int = 4) -> dict:
    """Strictly verify submission CSV: exact sample IDs & order, 1..25 valid SMILES, 0 duplicate metric_keys.

    Resolves unique SMILES once through the cached parallel `casmi.eval.candidates.metric_keys` helper
    (<1s cache hit instead of single-threaded RDKit tautomer enumeration across 50k+ rows).
    """
    from casmi.eval.candidates import metric_keys

    with sample_path.open(newline="") as f:
        s_reader = csv.reader(f)
        s_hdr = next(s_reader)
        s_idx = s_hdr.index("molecule_id")
        expected_ids = [r[s_idx] for r in s_reader]

    got_ids: list[str] = []
    parsed_rows: list[tuple[str, list[str]]] = []
    uniq_smiles: set[str] = set()
    min_k = 10**9
    max_k = 0
    with sub_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["molecule_id", "smiles"]:
            raise ValueError(f"Unexpected submission header: {reader.fieldnames}")
        for row in reader:
            mid = row["molecule_id"]
            sm_str = (row["smiles"] or "").strip()
            if not sm_str:
                raise ValueError(f"Empty SMILES for molecule_id={mid}")
            parts = [p.strip() for p in sm_str.split(";") if p.strip()]
            if not (1 <= len(parts) <= 25):
                raise ValueError(f"Invalid prediction count {len(parts)} for molecule_id={mid}")
            uniq_smiles.update(parts)
            parsed_rows.append((mid, parts))
            min_k = min(min_k, len(parts))
            max_k = max(max_k, len(parts))
            got_ids.append(mid)

    if got_ids != expected_ids:
        raise ValueError(f"Submission molecule_id mismatch: got {len(got_ids)}, expected {len(expected_ids)}")

    mk_df = metric_keys(sorted(uniq_smiles), workers=compile_cache.pool_size(workers))
    mk_map = dict(mk_df.select("smiles", "key").iter_rows())
    total_dups = 0
    const_cco_rows = 0
    for mid, parts in parsed_rows:
        if parts == ["CCO"]:
            const_cco_rows += 1
        mkeys = [mk_map.get(p) for p in parts]
        if any(mk is None for mk in mkeys):
            raise ValueError(f"Unparseable SMILES in submission for molecule_id={mid}")
        if len(set(mkeys)) != len(mkeys):
            total_dups += len(mkeys) - len(set(mkeys))
    if total_dups > 0:
        raise ValueError(f"Submission contains {total_dups} duplicate metric_keys within top-25 lists")
    return {
        "rows": len(got_ids),
        "min_answers": min_k,
        "max_answers": max_k,
        "const_cco_rows": const_cco_rows,
        "duplicate_metric_keys": total_dups,
        "sha256": hashlib.sha256(sub_path.read_bytes()).hexdigest(),
        "bytes": sub_path.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--writer-work", type=Path, required=True, help="TREE/writer/work (ranked.parquet + slot_fill.parquet)")
    ap.add_argument("--test-dir", type=Path, required=True, help="TREE/data/test (queries.parquet, spectra_store, work/analogs.parquet)")
    ap.add_argument("--corpus-dir", type=Path, required=True, help="TREE/data/corpus (spectra_store, structures.parquet)")
    ap.add_argument("--package-v7", type=Path, required=True, help="Localized casmi-package-v7 root")
    ap.add_argument("--bundle-json", type=Path, required=True, help="e0_all3_fast_lean model_bundle.json")
    ap.add_argument("--slot-fill-weights", type=Path, required=True, help="writer/slot_fill.json")
    ap.add_argument("--fwd45-ckpt", type=Path, required=True, help="Forward-v4.5 ema_fixed.pt")
    ap.add_argument("--no-fwd40", action="store_true", help="Skip Forward-v4.0 scoring (used by v13-v8contract-cleanlib)")
    ap.add_argument("--fwd5-ckpt", type=Path, default=None, help="Optional Forward-v5-10xData-ZeroCE ema_best.pt")
    ap.add_argument("--fwd5-latent-ce", action="store_true", help="Run Forward-v5 with anchored trunk-once Latent-CE")
    ap.add_argument("--fwd6-ckpt", type=Path, default=None, help="Optional Forward-v6b 9.61M ema_best.pt (anchored Latent-CE)")
    ap.add_argument("--e2e-v2-ckpt", type=Path, default=None, help="Optional E2E-v2-10xData-ZeroCE best.pt")
    ap.add_argument(
        "--e2e-v2-tta-mode",
        choices=("prod_v1", "fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan", "none"),
        default="fast_v2_step_e3_nan",
    )
    ap.add_argument("--tc-v3-ckpt", type=Path, default=None, help="Optional TreeCross-v3 ema_best.pt (100%% library-free NoRAG)")
    ap.add_argument("--c1-ckpt", type=Path, default=None, help="Optional C1BagGraphMatcher v4 checkpoint")
    ap.add_argument("--c1-corpus-dir", type=Path, default=None, help="Optional open library dir for C1BagGraphMatcher v4")
    ap.add_argument("--c1-prob-thresh", type=float, default=0.80)
    ap.add_argument("--c1-min-peaks", type=int, default=2)
    ap.add_argument("--c1-gate-exact-eligible", action="store_true", help="Gate LibrarySidecar exact_eligible strictly on C1-confirmed matches")
    ap.add_argument("--gc-v2-ckpt", type=Path, default=None, help="Optional SpecWorld GraphCompletionDecoder v2/v3 checkpoint")
    ap.add_argument("--specuni-v29-ckpt", type=Path, default=None, help="Optional SpecUni v29 checkpoint for RAG-free Pass-2 pure-physics scoring")
    ap.add_argument("--distill-se3-cache", type=Path, default=None, help="Optional 404.6k DistillStore SpecEmbed-v3 donor cache")
    ap.add_argument("--fh-writer-ckpt", type=Path, default=None)
    ap.add_argument("--fh-index-dir", type=Path, default=None)
    ap.add_argument("--specembed-v3-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-v3-cache", type=Path, default=None)
    ap.add_argument("--lib-open-structures", type=Path, default=None)
    ap.add_argument("--isorefine-v2-ckpt", type=Path, default=None)
    ap.add_argument("--specgen-v4-ckpt", type=Path, default=None)
    ap.add_argument("--specgen-donor-store", type=Path, default=None)
    ap.add_argument("--specuni-trunk-ckpt", type=Path, default=None)
    ap.add_argument("--specembed-v2-ckpt", type=Path, default=None)
    ap.add_argument("--modular-np-ckpt", type=Path, default=None)
    ap.add_argument("--modular-np-bank", type=Path, default=None)
    ap.add_argument("--db-structures", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--exclude-keys-global", type=Path, default=None)
    ap.add_argument("--per-qid-exclude-keys", type=Path, default=None)
    ap.add_argument("--sample", type=Path, required=True, help="sample_submission.csv")
    ap.add_argument("--work", type=Path, required=True, help="Working directory (TREE/v8)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--e2e-max-candidates", type=int, default=96)
    ap.add_argument("--e2e-anchor", type=int, default=16)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument(
        "--e2e-tta-mode",
        choices=("prod_v1", "fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan", "none"),
        default="fast_v1",
    )
    ap.add_argument("--devices", type=str, default=None, help="Explicit CUDA devices (default: auto-detect all GPUs)")
    ap.add_argument("--native-bf16", action="store_true")
    ap.add_argument("--qids-json", type=Path, default=None, help="Optional subset of qids for local dry runs")
    ap.add_argument("--pack-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    t0 = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    bundle_bytes = args.bundle_json.read_bytes()
    bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
    bundle_obj = json.loads(bundle_bytes.decode("utf-8"))
    bundle_version = str(bundle_obj.get("version", ""))

    # Fail fast BEFORE packing if C1 gating requires a pinned corpus and `--c1-corpus-dir` is omitted/missing!
    c1_dir_eff = resolve_c1_corpus_dir(
        c1_ckpt=args.c1_ckpt,
        c1_corpus_dir=args.c1_corpus_dir,
        stage_a_corpus_dir=args.corpus_dir,
        c1_gate_exact_eligible=bool(args.c1_gate_exact_eligible),
        bundle_raw=bundle_obj,
    )

    ranked_path = args.writer_work / "ranked.parquet"
    if not ranked_path.is_file():
        raise FileNotFoundError(f"Missing ranked.parquet: {ranked_path}")
    slots_path = collect_slot_fill(args.writer_work, args.work / "slot_fill.parquet")
    queries_path = args.test_dir / "queries.parquet"
    spectra_store_dir = args.test_dir / "spectra_store"

    # Optional qids subsetting for fast local dry runs: filter BOTH slots AND queries to exact active_qids!
    active_qids: list[int] | None = None
    if args.qids_json is not None:
        from casmi.queries import read_queries as _read_sub_queries

        active_qids = sorted({int(q) for q in json.loads(args.qids_json.read_text())})
        sub_slots = args.work / "sub_slot_fill.parquet"
        pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64)).filter(
            pl.col("qid").is_in(active_qids)
        ).write_parquet(sub_slots)
        slots_path = sub_slots
        sub_queries = args.work / "sub_queries.parquet"
        _read_sub_queries(queries_path).with_columns(pl.col("qid").cast(pl.Int64)).filter(
            pl.col("qid").is_in(active_qids)
        ).write_parquet(sub_queries)
        queries_path = sub_queries

    pack_dir = args.work / "iso_pack"
    drawings_path = args.work / "drawings.parquet"
    pack_rep_path = args.work / "pack_report.json"

    if args.pack_only:
        pack_rep = build_compact_iso_pack(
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
        )
        receipt.write(pack_rep_path, pack_rep)
        print(f"[v8-stage] compact iso_pack ready: {json.dumps(pack_rep)}", flush=True)
        return

    # Run omni.pack + omni.count in a short child subprocess so 100% of GPU-0 CUDA context is freed
    # before launching serve_v8_on_v7fix.py (critical for 15 GiB T4 headroom!).
    pack_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--writer-work", str(args.writer_work),
        "--test-dir", str(args.test_dir),
        "--corpus-dir", str(args.corpus_dir),
        "--package-v7", str(args.package_v7),
        "--bundle-json", str(args.bundle_json),
        "--slot-fill-weights", str(args.slot_fill_weights),
        "--fwd45-ckpt", str(args.fwd45_ckpt),
        "--sample", str(args.sample),
        "--work", str(args.work),
        "--workers", str(args.workers),
        "--top-k", str(args.top_k),
        "--max-scans", str(args.max_scans),
        "--pack-only",
    ]
    if args.native_bf16:
        pack_cmd.append("--native-bf16")
    if args.qids_json is not None:
        pack_cmd.extend(["--qids-json", str(args.qids_json)])
    print("+", *pack_cmd, flush=True)
    subprocess.run(pack_cmd, check=True)
    pack_rep = json.loads(pack_rep_path.read_text())

    # Auto-detect devices (2xT4 -> "0,1", 1 GPU -> None)
    import torch

    devices_arg = args.devices
    if devices_arg is None:
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 2:
            devices_arg = ",".join(str(i) for i in range(n_gpu))
    print(f"[v8-stage] launching serve_v8_on_v7fix.py (devices={devices_arg!r}, e2e_tta={args.e2e_tta_mode})", flush=True)

    eng_cfg = json.loads((args.package_v7 / "engines.json").read_text())["engines"]
    fwd40_ckpt = args.package_v7 / eng_cfg["forward"]["bundle_relpath"]

    out_dir = args.work / "out"
    serve_script = Path(__file__).resolve().with_name("serve_v8_on_v7fix.py")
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
        "--fwd45-ckpt", str(args.fwd45_ckpt),
        "--e2e-tta-mode", args.e2e_tta_mode,
        "--e2e-max-candidates", str(args.e2e_max_candidates),
        "--e2e-anchor", str(args.e2e_anchor),
        "--queries", str(queries_path),
        "--sample", str(args.sample),
    ]
    if args.no_fwd40:
        cmd.append("--no-fwd40")
    else:
        cmd.extend(["--fwd40-ckpt", str(fwd40_ckpt)])
    if args.fwd5_ckpt is not None:
        cmd.extend(["--fwd5-ckpt", str(args.fwd5_ckpt)])
    if args.fwd5_latent_ce:
        cmd.append("--fwd5-latent-ce")
    if args.fwd6_ckpt is not None:
        cmd.extend(["--fwd6-ckpt", str(args.fwd6_ckpt)])
    if args.e2e_v2_ckpt is not None:
        cmd.extend(["--e2e-v2-ckpt", str(args.e2e_v2_ckpt), "--e2e-v2-tta-mode", args.e2e_v2_tta_mode])
    if args.tc_v3_ckpt is not None:
        cmd.extend(["--tc-v3-ckpt", str(args.tc_v3_ckpt)])
    if args.c1_gate_exact_eligible:
        cmd.append("--c1-gate-exact-eligible")
    if args.c1_ckpt is not None:
        cmd.extend(["--c1-ckpt", str(args.c1_ckpt), "--c1-prob-thresh", str(args.c1_prob_thresh), "--c1-min-peaks", str(args.c1_min_peaks)])
        if c1_dir_eff is not None:
            cmd.extend(["--c1-corpus-dir", str(c1_dir_eff)])
    for flag, val in (
        ("--gc-v2-ckpt", args.gc_v2_ckpt),
        ("--specuni-v29-ckpt", args.specuni_v29_ckpt),
        ("--distill-se3-cache", args.distill_se3_cache),
        ("--fh-writer-ckpt", args.fh_writer_ckpt),
        ("--fh-index-dir", args.fh_index_dir),
        ("--specembed-v3-ckpt", args.specembed_v3_ckpt),
        ("--specembed-v3-cache", args.specembed_v3_cache),
        ("--lib-open-structures", args.lib_open_structures),
        ("--isorefine-v2-ckpt", args.isorefine_v2_ckpt),
        ("--specgen-v4-ckpt", args.specgen_v4_ckpt),
        ("--specgen-donor-store", args.specgen_donor_store),
        ("--specuni-trunk-ckpt", args.specuni_trunk_ckpt),
        ("--specembed-v2-ckpt", args.specembed_v2_ckpt),
        ("--modular-np-ckpt", args.modular_np_ckpt),
        ("--modular-np-bank", args.modular_np_bank),
        ("--db-structures", args.db_structures),
        ("--data-root", args.data_root),
        ("--exclude-keys-global", args.exclude_keys_global),
        ("--per-qid-exclude-keys", args.per_qid_exclude_keys),
        ("--qids-json", args.qids_json),
    ):
        if val is not None:
            cmd.extend([flag, str(val)])
    if args.native_bf16:
        cmd.append("--native-bf16")
    if devices_arg:
        cmd.extend(["--devices", devices_arg])

    # Attach live hybrid analogs for Iso-RAG + TreeCross-RAG if present (filtering to pack_queries qids)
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
        raise RuntimeError(f"v8-release produced nan_scores={rec.get('nan_scores')}")
    from casmi.queries import read_queries as _read_final_queries

    sub_p = out_dir / "submission.csv"
    sub_check = verify_submission_csv(sub_p, args.sample, workers=args.workers)
    slot_fill_qids_list = sorted(
        int(q)
        for q in pl.scan_parquet(slots_path)
        .select(pl.col("qid").cast(pl.Int64).unique())
        .collect()["qid"]
        .to_list()
    )
    active_qids_list = (
        sorted(int(q) for q in active_qids)
        if active_qids is not None
        else sorted(
            int(q)
            for q in _read_final_queries(queries_path)["qid"].cast(pl.Int64).unique().to_list()
        )
    )
    stage_summary = {
        "format": "casmi-v8-stage-v1",
        "bundle_version": bundle_version,
        "bundle_sha256": bundle_sha256,
        "wall_s": round(time.monotonic() - t0, 2),
        "devices": devices_arg or "0",
        "active_queries": len(active_qids_list),
        "active_qids": active_qids_list,
        "slot_fill_queries": len(slot_fill_qids_list),
        "slot_fill_qids": slot_fill_qids_list,
        "upstream_processed_qids": rec.get("upstream_processed_qids"),
        "upstream_empty_qids": rec.get("upstream_empty_qids"),
        "dropped_queries": rec.get("dropped_queries"),
        "dropped_qids": rec.get("dropped_qids"),
        "processed_queries": rec.get("processed_queries"),
        "processed_qids": rec.get("processed_qids"),
        "nonempty_issued_queries": rec.get("nonempty_issued_queries"),
        "processed_empty_queries": rec.get("processed_empty_queries"),
        "processed_empty_qids": rec.get("processed_empty_qids"),
        "pack": pack_rep,
        "submission": sub_check,
        "receipt": rec,
    }
    receipt.write(args.work / "v8_stage_receipt.json", stage_summary)
    print(f"[v8-stage] COMPLETE ({stage_summary['wall_s']}s): {json.dumps(sub_check)}", flush=True)


if __name__ == "__main__":
    main()
