"""Standalone `v10-release` Stage-B Kaggle serving runner (Pure `v10-Native`).

Drops ALL legacy Stage-B engines (`e2e_tta`, `fwd40`, `fwd45`, `fwd5`, `TreeCross`,
LightGBM `s2`/`s`, `model_bundle.json`, `package-v7`) completely.

Runs ONLY `casmi.v10_native.serve.serve_v10_native`:
  - 4x `SpecUni` All-C1 FP16 ensemble (`<= 4.0 GiB` peak VRAM @ `bq=1`, `K_chunk=32`,
    `max_frags_per_unit=120_000`)
  - Live `SpecEmbed-ANN v1` Union RAG (`top-32` SpecEmbed + `top-16` FlashHybrid ->
    `top-25` V4-clean donors) on `library_gnps` (403,932 Zero-NIST high-res keys)
  - Live `C1PeakFormer v2` (`allow_cross_polarity=True`) on `library_gnps`
  - Low-DOF shift-invariant posterior + calibrated `p_absent` 25-slot allocator

Supports 2xT4 multi-GPU sharding (`--devices 0,1`), strictly verifies zero NaNs,
exact sample IDs & order, exact 1..25 valid SMILES per row, and zero duplicate
`metric_key`s.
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
from pathlib import Path

import polars as pl

from casmi import compile_cache, receipt
from casmi.v10_native.serve import V10NativeConfig, V10NativeDecisionParams, serve_v10_native

FALLBACK_SMILES = "CCO"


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


def verify_submission_csv(sub_path: Path, sample_path: Path, *, workers: int = 4) -> dict:
    """Strictly verify submission CSV: exact sample IDs & order, 1..25 valid SMILES, 0 duplicate metric_keys."""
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
    for mid, parts in parsed_rows:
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
        "duplicate_metric_keys": total_dups,
        "sha256": hashlib.sha256(sub_path.read_bytes()).hexdigest(),
        "bytes": sub_path.stat().st_size,
    }


def write_submission_from_top25(
    top25: pl.DataFrame,
    queries_path: Path,
    sample_path: Path,
    out_csv: Path,
    *,
    fallback_csv: Path | None = None,
) -> dict:
    """Write exact Kaggle `submission.csv` from `top25` (`qid`, `smiles: List[String]`).

    Any molecule_id absent from `top25` (e.g. unreadable/0-peak/0-candidate query) falls back
    to `fallback_csv` (Stage-A submission) if provided, else `FALLBACK_SMILES`.
    """
    q_meta = pl.read_parquet(queries_path, columns=["qid", "molecule_id"]).with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("molecule_id").cast(pl.String),
    )
    qid_to_mid = dict(q_meta.iter_rows())

    mid_to_smiles: dict[str, str] = {}
    for qid, sm_list in top25.select("qid", "smiles").iter_rows():
        mid = qid_to_mid.get(int(qid))
        if mid is None or not sm_list:
            continue
        cleaned = [str(s).strip() for s in sm_list if s and str(s).strip()]
        if cleaned:
            mid_to_smiles[mid] = ";".join(cleaned[:25])

    fb_map: dict[str, str] = {}
    if fallback_csv is not None and fallback_csv.is_file():
        with fallback_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                sm_str = (row.get("smiles") or "").strip()
                if sm_str:
                    fb_map[row["molecule_id"]] = sm_str

    with sample_path.open(newline="") as f:
        s_reader = csv.reader(f)
        s_hdr = next(s_reader)
        s_idx = s_hdr.index("molecule_id")
        sample_ids = [r[s_idx] for r in s_reader]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_v10 = 0
    n_fb = 0
    n_const = 0
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in sample_ids:
            if mid in mid_to_smiles:
                w.writerow([mid, mid_to_smiles[mid]])
                n_v10 += 1
            elif mid in fb_map:
                w.writerow([mid, fb_map[mid]])
                n_fb += 1
            else:
                w.writerow([mid, FALLBACK_SMILES])
                n_const += 1
    return {
        "total_rows": len(sample_ids),
        "v10_rows": n_v10,
        "stage_a_fallback_rows": n_fb,
        "const_fallback_rows": n_const,
    }


def _pack_query_spectra_for_v10(
    queries_path: Path,
    spectra_store_dir: Path,
    out_spectra_dir: Path,
    *,
    max_scans: int = 16,
) -> pl.DataFrame:
    """Pack query spectra into `PackedSpectra` (`out_spectra_dir`) with per-query scan cap."""
    from casmi.e2s.kpack import pack_spectra
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack

    store = SpectrumStore(spectra_store_dir)
    raw_queries = read_queries(queries_path).select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    capped_queries = cap_query_spectra_for_pack(raw_queries, store, max_scans=max_scans)
    out_spectra_dir.mkdir(parents=True, exist_ok=True)
    pack_spectra(store, out_spectra_dir)
    return capped_queries


def _run_single_shard(
    *,
    slots_df: pl.DataFrame,
    pack_queries: pl.DataFrame,
    spectra_dir: Path,
    ckpt_paths: list[Path],
    c1_ckpt: Path,
    specembed_ckpt: Path,
    specembed_index: Path,
    library_gnps: Path,
    test_dir: Path,
    flash_corpus_dir: Path | None,
    work_dir: Path,
    cfg: V10NativeConfig,
    workers: int,
    force_fp16: bool,
) -> dict:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hybrid_hits = test_dir / "work/analogs.parquet"
    hybrid_queries = test_dir / "queries.parquet"
    return serve_v10_native(
        slots=slots_df,
        pack_queries=pack_queries,
        spectra_dir=spectra_dir,
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=work_dir,
        config=cfg,
        workers=workers,
        query_store_dir=test_dir / "spectra_store",
        reference_root=library_gnps,
        hybrid_hits=hybrid_hits if hybrid_hits.is_file() else None,
        hybrid_queries=hybrid_queries if hybrid_queries.is_file() else None,
        specembed_ckpt=specembed_ckpt,
        specembed_index_dir=specembed_index,
        flash_reference_root=flash_corpus_dir,
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=library_gnps,
        c1_allow_cross_polarity=True,
        force_fp16=force_fp16,
    )


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--writer-work", type=Path, required=True, help="TREE/writer/work (ranked.parquet + slot_fill.parquet)")
    ap.add_argument("--test-dir", type=Path, required=True, help="TREE/data/test (queries.parquet, spectra_store, work/analogs.parquet)")
    ap.add_argument("--flash-corpus-dir", type=Path, default=None, help="TREE/data/corpus (corpus indexed by Stage-A analogs.parquet)")
    ap.add_argument("--library-gnps", type=Path, required=True, help="Localized library_gnps (404k Zero-NIST spectra_store + structures.parquet)")
    ap.add_argument("--specuni-ckpt", action="append", required=True, help="SpecUni EMA checkpoint paths (repeatable or comma-separated)")
    ap.add_argument("--c1-ckpt", type=Path, required=True, help="C1PeakFormer v2 checkpoint")
    ap.add_argument("--specembed-ckpt", type=Path, required=True, help="SpecEmbed-ANN v1 checkpoint")
    ap.add_argument("--specembed-index", type=Path, required=True, help="Precomputed SpecEmbed-ANN v1 library_gnps cache dir")
    ap.add_argument("--sample", type=Path, required=True, help="sample_submission.csv")
    ap.add_argument("--fallback-csv", type=Path, default=None, help="Optional Stage-A submission.csv for unreadable query fallback")
    ap.add_argument("--work", type=Path, required=True, help="Working directory (TREE/v10)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--k-member", type=int, default=80)
    ap.add_argument("--k-written", type=int, default=8)
    ap.add_argument("--k-edit", type=int, default=8)
    ap.add_argument("--chunk-k", type=int, default=32)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument("--devices", type=str, default=None, help="Comma-separated CUDA device indices (e.g. 0,1)")
    ap.add_argument("--native-bf16", action="store_true")
    ap.add_argument("--qids-json", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--packed-spectra-dir", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--packed-queries-parquet", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    t0 = time.monotonic()
    workers = compile_cache.pool_size(args.workers)
    ckpt_paths = [
        Path(part.strip())
        for item in args.specuni_ckpt
        for part in str(item).split(",")
        if part.strip()
    ]
    if not ckpt_paths:
        raise ValueError("At least one --specuni-ckpt is required")

    args.work.mkdir(parents=True, exist_ok=True)
    slots_path = collect_slot_fill(args.writer_work, args.work / "slot_fill.parquet")
    slots_df = pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64))

    # Attach formula metadata only from ranked.parquet (ZERO s2 / stage2_score!)
    ranked_path = args.writer_work / "ranked.parquet"
    if "formula" not in slots_df.columns and ranked_path.is_file():
        r_meta = (
            pl.scan_parquet(ranked_path)
            .select(pl.col("qid").cast(pl.Int64), "ik14", "formula")
            .unique(["qid", "ik14"], keep="first")
            .collect(engine="streaming")
        )
        slots_df = slots_df.join(r_meta, on=["qid", "ik14"], how="left", validate="m:1")

    cfg = V10NativeConfig(
        top_k=args.top_k,
        k_member=args.k_member,
        k_written=args.k_written,
        k_edit=args.k_edit,
        chunk_k=args.chunk_k,
        batch_queries=1,
        decision=V10NativeDecisionParams(),
    )

    # Worker shard mode (invoked by multi-GPU orchestrator below)
    if args.qids_json is not None:
        keep_q = set(json.loads(args.qids_json.read_text()))
        sub_slots = slots_df.filter(pl.col("qid").is_in(sorted(keep_q)))
        pack_q = pl.read_parquet(args.packed_queries_parquet)
        summary = _run_single_shard(
            slots_df=sub_slots,
            pack_queries=pack_q,
            spectra_dir=args.packed_spectra_dir,
            ckpt_paths=ckpt_paths,
            c1_ckpt=args.c1_ckpt,
            specembed_ckpt=args.specembed_ckpt,
            specembed_index=args.specembed_index,
            library_gnps=args.library_gnps,
            test_dir=args.test_dir,
            flash_corpus_dir=args.flash_corpus_dir,
            work_dir=args.work,
            cfg=cfg,
            workers=workers,
            force_fp16=not args.native_bf16,
        )
        print(json.dumps({"shard": args.work.name, "wall_s": summary["wall_s"]}), flush=True)
        return

    # Pack query spectra once (shared read-only across all GPU shards)
    spectra_dir = args.work / "packed_spectra"
    pack_queries = _pack_query_spectra_for_v10(
        args.test_dir / "queries.parquet",
        args.test_dir / "spectra_store",
        spectra_dir,
        max_scans=args.max_scans,
    )
    pack_q_path = args.work / "packed_queries.parquet"
    pack_queries.write_parquet(pack_q_path)

    # Detect visible GPUs
    if args.devices is not None:
        devs = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        import torch

        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        devs = [str(i) for i in range(n_gpu)] if n_gpu > 0 else ["cpu"]

    all_qids = sorted(slots_df["qid"].unique().to_list())
    shard_summaries: list[dict] = []
    if len(devs) > 1 and len(all_qids) >= len(devs) * 4:
        # Interleaved sharding balances heavy queries evenly across 2xT4
        shards = [all_qids[i :: len(devs)] for i in range(len(devs))]
        procs: list[tuple[str, Path, subprocess.Popen]] = []
        sub_workers = max(1, workers // len(devs))
        for idx, (dev, q_shard) in enumerate(zip(devs, shards, strict=True)):
            sh_dir = args.work / f"shard_{idx}"
            sh_dir.mkdir(parents=True, exist_ok=True)
            q_json = sh_dir / "qids.json"
            q_json.write_text(json.dumps(q_shard))
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--writer-work", str(args.writer_work),
                "--test-dir", str(args.test_dir),
                "--library-gnps", str(args.library_gnps),
                "--specuni-ckpt", ",".join(str(p) for p in ckpt_paths),
                "--c1-ckpt", str(args.c1_ckpt),
                "--specembed-ckpt", str(args.specembed_ckpt),
                "--specembed-index", str(args.specembed_index),
                "--sample", str(args.sample),
                "--work", str(sh_dir),
                "--workers", str(sub_workers),
                "--top-k", str(args.top_k),
                "--k-member", str(args.k_member),
                "--k-written", str(args.k_written),
                "--k-edit", str(args.k_edit),
                "--chunk-k", str(args.chunk_k),
                "--max-scans", str(args.max_scans),
                "--qids-json", str(q_json),
                "--packed-spectra-dir", str(spectra_dir),
                "--packed-queries-parquet", str(pack_q_path),
            ]
            if args.flash_corpus_dir is not None:
                cmd.extend(["--flash-corpus-dir", str(args.flash_corpus_dir)])
            if args.native_bf16:
                cmd.append("--native-bf16")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev}
            procs.append((dev, sh_dir, subprocess.Popen(cmd, env=env)))
        failed = []
        for dev, sh_dir, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((dev, rc))
            else:
                shard_summaries.append(json.loads((sh_dir / "v10_native_receipt.json").read_text()))
        if failed:
            raise RuntimeError(f"v10-stage GPU shard(s) failed: {failed}")
        top25 = pl.concat([pl.read_parquet(sh_dir / "top25.parquet") for _, sh_dir, _ in procs], how="vertical_relaxed")
    else:
        summary = _run_single_shard(
            slots_df=slots_df,
            pack_queries=pack_queries,
            spectra_dir=spectra_dir,
            ckpt_paths=ckpt_paths,
            c1_ckpt=args.c1_ckpt,
            specembed_ckpt=args.specembed_ckpt,
            specembed_index=args.specembed_index,
            library_gnps=args.library_gnps,
            test_dir=args.test_dir,
            flash_corpus_dir=args.flash_corpus_dir,
            work_dir=args.work / "serve",
            cfg=cfg,
            workers=workers,
            force_fp16=not args.native_bf16,
        )
        shard_summaries.append(summary)
        top25 = pl.read_parquet(args.work / "serve/top25.parquet")

    out_dir = args.work / "out"
    out_csv = out_dir / "submission.csv"
    write_stats = write_submission_from_top25(
        top25,
        args.test_dir / "queries.parquet",
        args.sample,
        out_csv,
        fallback_csv=args.fallback_csv,
    )
    sub_info = verify_submission_csv(out_csv, args.sample, workers=workers)

    stage_receipt = {
        "format": "casmi-v10-stage-v1",
        "zero_lgbm": True,
        "zero_legacy_engines": True,
        "devices": devs,
        "write_stats": write_stats,
        "submission": sub_info,
        "shards": shard_summaries,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    receipt.write(args.work / "v10_stage_receipt.json", stage_receipt)
    print(json.dumps(stage_receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
