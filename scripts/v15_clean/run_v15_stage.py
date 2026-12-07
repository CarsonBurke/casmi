#!/usr/bin/env python3
"""Standalone `v15-clean-5eng` Stage-B Kaggle 2xT4 serving runner.

Invoked after proven Stage-A (`fsi-fix` `w1.py`):
  1. Collects `slot_fill.parquet` (single-GPU or 2xT4 `part*/slot_fill.parquet`), builds clean
     Stage-A slate (`DB<=64 + SA_edit<=16 + SA_wri<=16`) with ZERO `s2`/`pc_sids`/`in_library`.
  2. Verifies pinned SHA-256 provenance of all 5 flagship engines + aux sensors + Issuer v3.2.
  3. Shards queries evenly across visible GPUs (`--devices 0,1` on 2xT4) and runs all 5 engines
     sequentially in FP16 with `torch.cuda.empty_cache()` between engines (`<= 6 GiB` peak VRAM).
  4. Merges scored shards on CPU, runs `UnifiedExactKeyIssuer v3.2`, verifies `0` NaNs and `0`
     duplicate `metric_key`s per query, and emits `submission.csv` + `v15_stage_receipt.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _bootstrap_casmi_cache_root(argv: list[str] | None = None) -> str:
    """Ensure `CASMI_CACHE_ROOT` is set to a writable path BEFORE any `casmi.*` import freezes `casmi.cache.CACHE`."""
    existing = os.environ.get("CASMI_CACHE_ROOT")
    if existing:
        return existing
    args_list = sys.argv[1:] if argv is None else list(argv)
    work_dir: str | None = None
    for idx, tok in enumerate(args_list):
        if tok == "--work-dir" and idx + 1 < len(args_list):
            work_dir = args_list[idx + 1]
            break
        if tok.startswith("--work-dir="):
            work_dir = tok.split("=", 1)[1]
            break
    cache_dir = (Path(work_dir) / "casmi_cache") if work_dir else (Path(tempfile.gettempdir()) / "casmi_cache")
    os.environ.setdefault("CASMI_CACHE_ROOT", str(cache_dir))
    return os.environ["CASMI_CACHE_ROOT"]


_bootstrap_casmi_cache_root()

# Must precede `import torch` / CUDA initialisation so `casmi.cuda_graph.use_expandable_segments()` succeeds.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import polars as pl  # noqa: E402
import torch  # noqa: E402

_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from casmi.queries import read_queries  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.release_contract import (  # noqa: E402
    parse_exclude_keys_global_file,
    parse_per_qid_exclude_keys_file,
)
from casmi.v15_clean.serve import (  # noqa: E402
    V15ServingConfig,
    issue_v15_top25_and_submission,
    load_h2_embargo_alias_closure_keys,
    prepare_v15_stagea_slate,
    score_v15_shard_live,
    verify_v15_checkpoint_provenance,
)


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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--writer-work", type=Path, required=True, help="Stage-A writer_work dir containing slot_fill.parquet")
    ap.add_argument("--ranked", type=Path, default=None, help="Optional Stage-A ranked.parquet (only formula read; s2 ignored)")
    ap.add_argument("--queries", type=Path, required=True, help="Stage-A queries.parquet")
    ap.add_argument("--spectra-store", type=Path, required=True, help="Stage-A spectra_store directory")
    ap.add_argument("--sample-submission", type=Path, required=True, help="Competition sample_submission.csv")
    ap.add_argument("--out-csv", type=Path, required=True, help="Output submission.csv path")
    ap.add_argument("--out-receipt", type=Path, required=True, help="Output v15_stage_receipt.json path")
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch working directory for packs & shards")

    # 5 Flagship engines + aux + Issuer v3.2
    ap.add_argument("--fwd6b-v2-ckpt", type=Path, required=True)
    ap.add_argument(
        "--specuni-v33-ckpt",
        "--specuni-v34-ckpt",
        "--specuni-v36-ckpt",
        dest="specuni_v33_ckpt",
        type=Path,
        required=True,
    )
    ap.add_argument("--specdelta-v2-ckpt", type=Path, required=True)
    ap.add_argument("--e2e-v10-ckpt", type=Path, required=True)
    ap.add_argument("--e2e-v2-ckpt", type=Path, required=True)
    ap.add_argument("--e2e-backbone-ckpt", type=Path, required=True)
    ap.add_argument("--c1-v6-ckpt", "--c1-v5-ckpt", dest="c1_v6_ckpt", type=Path, required=True)
    ap.add_argument("--s1u-v5-ckpt", type=Path, required=True)
    ap.add_argument("--s1u-adducts-path", type=Path, default=None)
    ap.add_argument("--se3-ckpt", type=Path, required=True)
    ap.add_argument("--se3-cache-dir", type=Path, required=True)
    ap.add_argument("--c1-corpus-dir", type=Path, required=True)
    ap.add_argument("--fh-writer-ckpt", type=Path, required=True)
    ap.add_argument("--fh-index-dir", type=Path, required=True)
    ap.add_argument("--issuer-model-dir", type=Path, required=True)
    ap.add_argument("--specuni-v35p1-ckpt", type=Path, default=None)
    ap.add_argument("--c1-v7-ckpt", type=Path, default=None)
    ap.add_argument("--secondary-issuer-model-dir", type=Path, default=None)
    ap.add_argument("--secondary-issuer-weight", type=float, default=0.5)
    ap.add_argument("--isodiff-v3-ckpt", "--isodiff-v3", dest="isodiff_v3_ckpt", type=Path, default=None)
    ap.add_argument("--isodiff-top-k", type=int, default=16)
    ap.add_argument("--db-structures", type=Path, default=None)
    ap.add_argument("--curated-flags", type=Path, default=None)

    # Serving knobs
    ap.add_argument("--devices", type=str, default="0", help="Comma-separated CUDA device indices (e.g. '0,1' on 2xT4)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k-db", type=int, default=64)
    ap.add_argument("--k-edit", type=int, default=16)
    ap.add_argument("--k-wri", type=int, default=16)
    ap.add_argument("--e2e-max-scans", type=int, default=16)
    ap.add_argument("--specuni-max-frags", type=int, default=120_000)
    ap.add_argument("--specuni-chunk-k", type=int, default=24)
    ap.add_argument("--specuni-batch-queries", type=int, default=4)
    ap.add_argument("--specuni-top-k-duel", type=int, default=32)
    ap.add_argument("--fwd6b-pair-budget", type=int, default=256_000)
    ap.add_argument("--sdelta-top-m", type=int, default=8)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--skip-pinned-sha256", action="store_true")
    ap.add_argument("--limit-queries", type=int, default=0, help="If >0, score only the first N queries (rehearsal mode)")
    ap.add_argument("--exclude-keys-global", type=Path, default=None)
    ap.add_argument("--per-qid-exclude-keys", type=Path, default=None)
    ap.add_argument(
        "--h2-embargo-mask",
        type=Path,
        default=None,
        help="Optional pinned opaque H2 embargo mask (.npy); fail-closed SHA-256 verified and expanded to full alias closure",
    )

    # Internal shard-worker flags (for 2xT4 multi-GPU dispatch)
    ap.add_argument("--_shard-slate", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_shard-out", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_shard-tel", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_shard-device", type=str, default=None, help=argparse.SUPPRESS)
    return ap


def _make_cfg(args: argparse.Namespace) -> V15ServingConfig:
    return V15ServingConfig(
        fwd6b_v2_ckpt=args.fwd6b_v2_ckpt,
        specuni_v33_ckpt=args.specuni_v33_ckpt,
        specdelta_v2_ckpt=args.specdelta_v2_ckpt,
        e2e_v10_ckpt=args.e2e_v10_ckpt,
        e2e_v2_ckpt=args.e2e_v2_ckpt,
        e2e_backbone_ckpt=args.e2e_backbone_ckpt,
        c1_v6_ckpt=args.c1_v6_ckpt,
        s1u_v5_ckpt=args.s1u_v5_ckpt,
        s1u_adducts_path=args.s1u_adducts_path,
        se3_ckpt=args.se3_ckpt,
        se3_cache_dir=args.se3_cache_dir,
        c1_corpus_dir=args.c1_corpus_dir,
        fh_writer_ckpt=args.fh_writer_ckpt,
        fh_index_dir=args.fh_index_dir,
        issuer_model_dir=args.issuer_model_dir,
        specuni_v35p1_ckpt=args.specuni_v35p1_ckpt,
        c1_v7_ckpt=args.c1_v7_ckpt,
        secondary_issuer_model_dir=args.secondary_issuer_model_dir,
        secondary_issuer_weight=float(args.secondary_issuer_weight),
        isodiff_v3_ckpt=args.isodiff_v3_ckpt,
        isodiff_top_k=int(args.isodiff_top_k),
        db_structures_path=args.db_structures,
        curated_flags_path=args.curated_flags,
        k_db=int(args.k_db),
        k_edit=int(args.k_edit),
        k_wri=int(args.k_wri),
        e2e_max_scans=int(args.e2e_max_scans),
        specuni_max_frags_per_unit=int(args.specuni_max_frags),
        specuni_chunk_k=int(args.specuni_chunk_k),
        specuni_batch_queries=int(args.specuni_batch_queries),
        specuni_top_k_duel=int(args.specuni_top_k_duel),
        fwd6b_pair_budget=int(args.fwd6b_pair_budget),
        sdelta_top_m=int(args.sdelta_top_m),
        use_fp16=not bool(args.no_fp16),
        workers=int(args.workers),
        verify_pinned_sha256=not bool(args.skip_pinned_sha256),
        pass2_enabled=False,
    )


def _run_shard_worker(args: argparse.Namespace) -> None:
    cfg = _make_cfg(args)
    slate = pl.read_parquet(args._shard_slate)
    qdf = read_queries(check_unsealed(args.queries)).with_columns(pl.col("qid").cast(pl.Int64))
    excl_g = parse_exclude_keys_global_file(args.exclude_keys_global) if args.exclude_keys_global else None
    if args.h2_embargo_mask is not None:
        h2_keys, _ = load_h2_embargo_alias_closure_keys(args.h2_embargo_mask, args.c1_corpus_dir, workers=cfg.workers)
        excl_g = set(excl_g or ()) | h2_keys
    excl_q = parse_per_qid_exclude_keys_file(args.per_qid_exclude_keys) if args.per_qid_exclude_keys else None
    dev_str = str(args._shard_device or "0")
    device = torch.device(f"cuda:{dev_str}" if torch.cuda.is_available() and dev_str != "cpu" else "cpu")
    scored, tel = score_v15_shard_live(
        cfg,
        slate,
        qdf,
        args.spectra_store,
        args.work_dir,
        device,
        exclude_keys=excl_g,
        per_qid_exclude_keys=excl_q,
    )
    args._shard_out.parent.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(args._shard_out)
    args._shard_tel.write_text(json.dumps(tel, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args._shard_slate is not None:
        _run_shard_worker(args)
        return 0

    t0 = time.monotonic()
    cfg = _make_cfg(args)
    prov = verify_v15_checkpoint_provenance(cfg)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    slots_path = collect_slot_fill(check_unsealed(args.writer_work), args.work_dir / "slot_fill_combined.parquet")
    slots_df = pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64))

    qdf = read_queries(check_unsealed(args.queries)).with_columns(pl.col("qid").cast(pl.Int64))
    if args.limit_queries > 0:
        keep_qids = sorted(int(q) for q in qdf["qid"].unique().to_list())[: int(args.limit_queries)]
        qdf = qdf.filter(pl.col("qid").is_in(keep_qids))
        slots_df = slots_df.filter(pl.col("qid").is_in(keep_qids))

    # Build qid -> molecule_id map
    id_col = "molecule_id" if "molecule_id" in qdf.columns else ("name" if "name" in qdf.columns else None)
    if id_col is None:
        qid_to_mid = {int(q): str(int(q)) for q in qdf["qid"].to_list()}
    else:
        qid_to_mid = {int(q): str(m) for q, m in qdf.select("qid", id_col).iter_rows()}

    slate = prepare_v15_stagea_slate(
        slots_df,
        ranked_path=args.ranked,
        db_structures_path=args.db_structures,
        curated_flags_path=args.curated_flags,
        k_db=cfg.k_db,
        k_edit=cfg.k_edit,
        k_wri=cfg.k_wri,
        workers=cfg.workers,
    )

    devices = [d.strip() for d in str(args.devices).split(",") if d.strip()]
    if not devices:
        devices = ["0"]

    excl_g = parse_exclude_keys_global_file(args.exclude_keys_global) if args.exclude_keys_global else None
    h2_mask_sha: str | None = None
    if args.h2_embargo_mask is not None:
        h2_keys, h2_mask_sha = load_h2_embargo_alias_closure_keys(
            args.h2_embargo_mask, args.c1_corpus_dir, workers=cfg.workers
        )
        excl_g = set(excl_g or ()) | h2_keys
    excl_q = parse_per_qid_exclude_keys_file(args.per_qid_exclude_keys) if args.per_qid_exclude_keys else None
    embargo_mode = (
        "h2_alias_closure_verified"
        if h2_mask_sha is not None
        else ("offline_embargoed" if (excl_g or excl_q) else "kaggle_live_open_library")
    )
    prov["reference_library"] = {
        "c1_corpus_dir": str(check_unsealed(args.c1_corpus_dir).resolve()),
        "embargo_mode": embargo_mode,
        "h2_embargo_mask_sha256": h2_mask_sha,
        "exclude_keys_global_count": len(excl_g) if excl_g else 0,
        "per_qid_exclude_keys_count": len(excl_q) if excl_q else 0,
    }

    shard_tels: dict[str, Any] = {}
    if len(devices) == 1:
        dev_s = devices[0]
        device = torch.device(f"cuda:{dev_s}" if torch.cuda.is_available() and dev_s != "cpu" else "cpu")
        scored_all, tel0 = score_v15_shard_live(
            cfg,
            slate,
            qdf,
            args.spectra_store,
            args.work_dir / "shard_0",
            device,
            exclude_keys=excl_g,
            per_qid_exclude_keys=excl_q,
        )
        shard_tels["shard_0"] = tel0
    else:
        uniq_q = sorted(int(q) for q in slate["qid"].unique().to_list())
        n_sh = len(devices)
        procs: list[tuple[int, subprocess.Popen, Path, Path]] = []
        for si, dev_s in enumerate(devices):
            sh_q = uniq_q[si::n_sh]
            sh_dir = args.work_dir / f"shard_{si}"
            sh_dir.mkdir(parents=True, exist_ok=True)
            sh_slate_p = sh_dir / "slate.parquet"
            sh_out_p = sh_dir / "scored.parquet"
            sh_tel_p = sh_dir / "telemetry.json"
            slate.filter(pl.col("qid").is_in(sh_q)).write_parquet(sh_slate_p)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--writer-work", str(args.writer_work),
                "--queries", str(args.queries),
                "--spectra-store", str(args.spectra_store),
                "--sample-submission", str(args.sample_submission),
                "--out-csv", str(args.out_csv),
                "--out-receipt", str(args.out_receipt),
                "--work-dir", str(sh_dir),
                "--fwd6b-v2-ckpt", str(args.fwd6b_v2_ckpt),
                "--specuni-v33-ckpt", str(args.specuni_v33_ckpt),
                "--specdelta-v2-ckpt", str(args.specdelta_v2_ckpt),
                "--e2e-v10-ckpt", str(args.e2e_v10_ckpt),
                "--e2e-v2-ckpt", str(args.e2e_v2_ckpt),
                "--e2e-backbone-ckpt", str(args.e2e_backbone_ckpt),
                "--c1-v6-ckpt", str(args.c1_v6_ckpt),
                "--s1u-v5-ckpt", str(args.s1u_v5_ckpt),
                "--se3-ckpt", str(args.se3_ckpt),
                "--se3-cache-dir", str(args.se3_cache_dir),
                "--c1-corpus-dir", str(args.c1_corpus_dir),
                "--fh-writer-ckpt", str(args.fh_writer_ckpt),
                "--fh-index-dir", str(args.fh_index_dir),
                "--issuer-model-dir", str(args.issuer_model_dir),
                "--workers", str(max(1, cfg.workers // n_sh)),
                "--k-db", str(cfg.k_db),
                "--k-edit", str(cfg.k_edit),
                "--k-wri", str(cfg.k_wri),
                "--e2e-max-scans", str(cfg.e2e_max_scans),
                "--specuni-max-frags", str(cfg.specuni_max_frags_per_unit),
                "--specuni-chunk-k", str(cfg.specuni_chunk_k),
                "--specuni-batch-queries", str(cfg.specuni_batch_queries),
                "--specuni-top-k-duel", str(cfg.specuni_top_k_duel),
                "--fwd6b-pair-budget", str(cfg.fwd6b_pair_budget),
                "--sdelta-top-m", str(cfg.sdelta_top_m),
                "--_shard-slate", str(sh_slate_p),
                "--_shard-out", str(sh_out_p),
                "--_shard-tel", str(sh_tel_p),
                "--_shard-device", "0",
            ]
            if args.s1u_adducts_path:
                cmd.extend(["--s1u-adducts-path", str(args.s1u_adducts_path)])
            if args.curated_flags:
                cmd.extend(["--curated-flags", str(args.curated_flags)])
            if args.no_fp16:
                cmd.append("--no-fp16")
            if args.skip_pinned_sha256:
                cmd.append("--skip-pinned-sha256")
            if args.exclude_keys_global:
                cmd.extend(["--exclude-keys-global", str(args.exclude_keys_global)])
            if args.per_qid_exclude_keys:
                cmd.extend(["--per-qid-exclude-keys", str(args.per_qid_exclude_keys)])
            if args.h2_embargo_mask:
                cmd.extend(["--h2-embargo-mask", str(args.h2_embargo_mask)])
            if args.isodiff_v3_ckpt:
                cmd.extend(["--isodiff-v3-ckpt", str(args.isodiff_v3_ckpt), "--isodiff-top-k", str(cfg.isodiff_top_k)])
            if args.specuni_v35p1_ckpt:
                cmd.extend(["--specuni-v35p1-ckpt", str(args.specuni_v35p1_ckpt)])
            if args.c1_v7_ckpt:
                cmd.extend(["--c1-v7-ckpt", str(args.c1_v7_ckpt)])
            if args.secondary_issuer_model_dir:
                cmd.extend(
                    [
                        "--secondary-issuer-model-dir",
                        str(args.secondary_issuer_model_dir),
                        "--secondary-issuer-weight",
                        str(cfg.secondary_issuer_weight),
                    ]
                )
            sh_numba = sh_dir / "numba"
            sh_numba.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = dev_s
            env["CASMI_NUMBA_CACHE"] = str(sh_numba)
            env["NUMBA_CACHE_DIR"] = str(sh_numba)
            procs.append((si, subprocess.Popen(cmd, env=env), sh_out_p, sh_tel_p))

        del slots_df, slate
        gc.collect()

        scored_parts: list[pl.DataFrame] = []
        for si, proc, sh_out_p, sh_tel_p in procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"[run_v15_stage] Shard {si} failed with exit code {rc}")
            scored_parts.append(pl.read_parquet(sh_out_p))
            shard_tels[f"shard_{si}"] = json.loads(sh_tel_p.read_text())
        scored_all = pl.concat(scored_parts, how="vertical_relaxed").sort(["qid", "ik14"])

    # Issue Top-25 and write submission.csv + v15_stage_receipt.json.
    rec = issue_v15_top25_and_submission(
        scored_all,
        issuer_model_dir=cfg.issuer_model_dir,
        sample_submission_path=args.sample_submission,
        out_csv=args.out_csv,
        qid_to_molecule_id=qid_to_mid,
        provenance=prov,
        shard_telemetry=shard_tels,
        out_receipt=args.out_receipt,
        secondary_issuer_model_dir=cfg.secondary_issuer_model_dir,
        secondary_issuer_weight=cfg.secondary_issuer_weight,
        require_c1_blend=(cfg.c1_v7_ckpt is not None),
    )
    total_wall = round(time.monotonic() - t0, 2)
    rec["total_stage_b_wall_s"] = total_wall
    nq = max(1, int(rec["n_scored_qids"]))
    rec["wall_s_per_query"] = round(total_wall / nq, 3)
    rec["peak_vram_gib"] = max(
        (float(v.get("peak_vram_gib", 0.0)) for v in shard_tels.values()),
        default=0.0,
    )
    args.out_receipt.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "ok",
                "n_scored_qids": rec["n_scored_qids"],
                "total_stage_b_wall_s": total_wall,
                "wall_s_per_query": rec["wall_s_per_query"],
                "peak_vram_gib": rec["peak_vram_gib"],
                "nan_scores": rec["nan_scores"],
                "duplicate_metric_keys": rec["duplicate_metric_keys"],
                "submission_sha256": rec["submission_sha256"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
