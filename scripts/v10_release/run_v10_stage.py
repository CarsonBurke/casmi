"""Standalone `v10-release` Stage-B Kaggle serving runner (Pure `v10-Native`).

Drops ALL legacy Stage-B engines (`e2e_tta`, `fwd40`, `fwd45`, `fwd5`, `TreeCross`,
LightGBM `s2`/`s`, `model_bundle.json`, `package-v7`) completely.

Runs ONLY `casmi.v10_native.serve.serve_v10_native`:
  - 4x `SpecUni` All-C1 FP16 ensemble (`<= 5.0 GiB` peak VRAM @ `bq=2` normal / `bq=1` heavy,
    `K_chunk=32`, `max_frags_per_unit=120_000`)
  - Live `SpecEmbed-ANN v1/v2` Union RAG (`top-32` SpecEmbed + `top-16` FlashHybrid ->
    `top-25` V4-clean donors) on `library_open_v2` (Zero-NIST high-res keys)
  - Live `C1PeakFormer v3` (`allow_cross_polarity=True`) on `library_open_v2`
  - Low-DOF shift-invariant posterior + calibrated `p_absent` 25-slot allocator

Supports 2xT4 multi-GPU sharding (`--devices 0,1`) with parent-side pre-selection and
parent-side `global_sd` ensemble combination + slot allocation (100% bit-identical to 1-GPU),
strictly verifies zero NaNs, exact sample IDs & order, exact 1..25 valid SMILES per row,
and zero duplicate `metric_key`s.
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

import numpy as np
import polars as pl

from casmi import compile_cache, receipt
from casmi.v10_native.formula_v11 import (
    FormulaHeadV11Config,
    _fill_missing_formulas_by_smiles,
    run_v11_formula_head_and_rescue,
)
from casmi.v10_native.serve import (
    OrthogonalPhysicsCheckpoints,
    OrthogonalPhysicsConfig,
    V10NativeConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    fuse_v10_or_v11_consensus,
    select_v10_native_slate,
    serve_v10_native,
)

FALLBACK_SMILES = "CCO"
DEFAULT_C1_MIN_PROB = 0.80  # matches V10NativeConfig.c1_min_prob


def build_parser(*, c1_min_prob_default: float = DEFAULT_C1_MIN_PROB) -> argparse.ArgumentParser:
    """Build the pure-stdlib CLI parser for `run_v10_stage.py` (used by both `main()` and `--commit-stub` preflight)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--writer-work", type=Path, required=True, help="TREE/writer/work (ranked.parquet + slot_fill.parquet)")
    ap.add_argument("--test-dir", type=Path, required=True, help="TREE/data/test (queries.parquet, spectra_store, work/analogs.parquet)")
    ap.add_argument("--flash-corpus-dir", type=Path, default=None, help="TREE/data/corpus (corpus indexed by Stage-A analogs.parquet)")
    ap.add_argument("--library-gnps", type=Path, required=True, help="Localized open spectral library (spectra_store + structures.parquet)")
    ap.add_argument("--specuni-ckpt", action="append", required=True, help="SpecUni EMA checkpoint paths (repeatable or comma-separated)")
    ap.add_argument("--c1-ckpt", type=Path, required=True, help="C1PeakFormer v3 checkpoint")
    ap.add_argument("--specembed-ckpt", type=Path, default=None, help="Optional SpecEmbed-ANN v1/v2/v3 checkpoint (omit for Flash-only RAG)")
    ap.add_argument("--specembed-index", type=Path, default=None, help="Optional precomputed SpecEmbed-ANN library cache dir")
    ap.add_argument("--c1-min-prob", type=float, default=c1_min_prob_default, help="Min C1 probability gate for Stage-2b")
    ap.add_argument(
        "--quarantine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Copy-quarantine open-library donors against query scans (default False on Kaggle production; True for offline dev eval)",
    )
    ap.add_argument("--sample", type=Path, required=True, help="sample_submission.csv")
    ap.add_argument("--fallback-csv", type=Path, default=None, help="Optional Stage-A submission.csv for unreadable query fallback")
    ap.add_argument("--work", type=Path, required=True, help="Working directory (TREE/v10)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--k-member", type=int, default=80)
    ap.add_argument("--k-written", type=int, default=8)
    ap.add_argument("--k-edit", type=int, default=8)
    ap.add_argument(
        "--member-rank-col",
        choices=("release", "s2"),
        default="release",
        help="Stage-B DB-member quota ordering column ('release' default, or 's2' for 48/24/24 s2-ranked DB members)",
    )
    ap.add_argument(
        "--c1-se-inject",
        action="store_true",
        help="Enable opt-in V4-clean SpecEmbed-v2 ±20ppm C1 library candidate injection into Pass-1 slate",
    )
    ap.add_argument("--c1-se-max-inject", type=int, default=5)
    ap.add_argument("--c1-se-min-cos", type=float, default=0.55)
    ap.add_argument(
        "--rag-c1-exclude-keys-json",
        type=Path,
        default=None,
        help="Optional offline-eval JSON list of 14-char keys excluded from RAG, C1, c1_se_inject, and Pass-2 donors (V4 embargo)",
    )
    ap.add_argument("--chunk-k", type=int, default=32)
    ap.add_argument("--batch-queries", type=int, default=2)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument("--devices", type=str, default=None, help="Comma-separated CUDA device indices (e.g. 0,1 or cpu,cpu)")
    ap.add_argument("--native-bf16", action="store_true")
    ap.add_argument("--rag-delta-cap", type=float, default=None, help="Optional upper cap on per-model SpecUni RAG delta")
    ap.add_argument(
        "--ortho-package-v7",
        type=Path,
        default=None,
        help="Optional localized casmi-package-v7 root enabling v10.5 100%%-coverage orthogonal physics consensus",
    )
    ap.add_argument("--ortho-w-e2e", type=float, default=0.0, help="v10.5/v11 E2E-TTA fast_v1 z-score weight")
    ap.add_argument("--ortho-e2e-ckpt", type=Path, default=None, help="v11 E2E-v2-10xData-ZeroCE checkpoint override")
    ap.add_argument("--ortho-w-tc", type=float, default=0.20, help="v10.5/v11 TreeCross z-score weight")
    ap.add_argument("--ortho-tc-ckpt", type=Path, default=None, help="v11 TreeCross-v3-SEv2-RAG checkpoint override")
    ap.add_argument("--ortho-tc-use-rag", action="store_true", help="Enable single-pass TreeCross-v3 RAG readout")
    ap.add_argument("--ortho-tc-no-tta", action="store_true", help="Disable TreeCross TTA (used for stock TreeCross-v3)")
    ap.add_argument("--ortho-tcv2-ckpt", type=Path, default=None, help="v11 TreeCross-v2-10xData-ZeroCE checkpoint")
    ap.add_argument("--ortho-w-tcv2", type=float, default=0.0, help="v11 TreeCross-v2 formula-local weight")
    ap.add_argument("--ortho-tcv2-tta", action="store_true", help="Enable TTA on TreeCross-v2 (default: stock NoRAG)")
    ap.add_argument("--ortho-w-fwd40", type=float, default=0.25, help="v10.5 Forward-v4.0 or v11 Forward-v5 z-score weight")
    ap.add_argument("--ortho-fwd5-ckpt", type=Path, default=None, help="v11 Forward-v5-10xData-ZeroCE checkpoint override")
    ap.add_argument(
        "--ortho-fwd5-latent-ce",
        action="store_true",
        help="Enable Forward-v5 trunk-once Anchored Latent-CE (`with_latent_ce=True`, emits `fwd5_lce_bilat`)",
    )
    ap.add_argument(
        "--fwd5-ce-posteriors-in",
        type=Path,
        default=None,
        help="Internal: frozen Pass-1 per-query Forward-v5 Latent-CE posteriors (.npz) reused by SpecGen Pass 2",
    )
    ap.add_argument("--ortho-fwd45-ckpt", type=Path, default=None, help="v11 Forward-v4.5 ([M+Na]+ coverage) checkpoint")
    ap.add_argument("--ortho-w-fwd45", type=float, default=0.0, help="v11 Forward-v4.5 z-score weight")
    ap.add_argument("--ortho-alpha-bilat", type=float, default=1.0, help="v10.5 Forward-v4.0 bilat_log weight")
    ap.add_argument(
        "--ortho-e2e-tta-mode",
        choices=("fast_v1", "prod_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan"),
        default="fast_v1",
    )
    ap.add_argument("--ortho-e2e-max-candidates", type=int, default=64)
    ap.add_argument(
        "--consensus-mode",
        choices=("v10_linear", "v11_b4", "v11_hybrid50"),
        default="v10_linear",
        help="Tier-1 physics consensus mode ('v10_linear' for v10.6; 'v11_hybrid50' for v11.0)",
    )
    ap.add_argument("--v11-pl-config", type=Path, default=None, help="v11 Plackett-Luce JSON calibrator path")
    ap.add_argument("--v11-pl-weight", type=float, default=0.50, help="v11 Hybrid50 Plackett-Luce blend weight")
    ap.add_argument("--fh-writer-ckpt", type=Path, default=None, help="v11 FormulaHead writer_v5 checkpoint")
    ap.add_argument("--fh-index-dir", type=Path, default=None, help="v11 FormulaHead 2.93M formula/index dir")
    ap.add_argument("--fh-db-structures", type=Path, default=None, help="DB structures.parquet for ±20ppm window rescue")
    ap.add_argument("--fh-inverse-ckpt", type=Path, default=None, help="Optional Stage-A inverse.pt to rank ±20ppm rescues")
    ap.add_argument("--fh-disable-db-rescue", action="store_true", help="Disable live ±20ppm DB rescue (keep in-slate fh_logp)")
    ap.add_argument("--fh-rescue-top-k", type=int, default=3)
    ap.add_argument("--fh-rescue-min-prob", type=float, default=0.05)
    ap.add_argument("--fh-max-rescue-per-query", type=int, default=24)
    ap.add_argument("--fh-max-total-k", type=int, default=112)
    ap.add_argument("--w-fh", type=float, default=0.35, help="In-slate FormulaHead ±20ppm gap weight")
    ap.add_argument("--w-fh-hm", type=float, default=0.20, help="Cross-channel FormulaHead hyp-vs-member gap weight")
    ap.add_argument(
        "--w-s2",
        type=float,
        default=0.0,
        help="v10.6/v11.0 bounded member-only Stage-A pre-writer s2 weight (unit-SD fused on ~hyp rows, 0.0 on hyp rows)",
    )
    ap.add_argument(
        "--v11-unify-bundle",
        type=Path,
        default=None,
        help="Optional v11-Unify UnifiedBundle JSON (scores full slot_fill via Arm1 + Arm2CrossChannelInterleave)",
    )
    ap.add_argument(
        "--slot-fill-weights",
        type=Path,
        default=None,
        help="Stage-A writer slot_fill.json weights (required with --v11-unify-bundle)",
    )
    ap.add_argument(
        "--isodiff-v2-ckpt",
        type=Path,
        default=None,
        help="Opt-in v12 IsoDiff-v2 Top-8 differential finalist arbitrator checkpoint (reuses --ortho-fwd5-ckpt)",
    )
    ap.add_argument("--isodiff-v2-top-k", type=int, default=8, help="Max same-formula finalists per query for IsoDiff-v2")
    ap.add_argument(
        "--specgen-v4-ckpt",
        type=Path,
        default=None,
        help="Opt-in v12 SpecGen v4 checkpoint for Pass-1-anchored C3-gated blind de novo writing (default: disabled)",
    )
    ap.add_argument(
        "--specgen-v4-donor-store",
        type=Path,
        default=None,
        help="Opt-in v12 SpecGen v4 strictly V4-clean SpecEmbedDonorStore dir (required with --specgen-v4-ckpt)",
    )
    ap.add_argument(
        "--specgen-v4-trunk-ckpt",
        type=Path,
        default=None,
        help="Optional explicit SpecUni trunk checkpoint for SpecGen v4 (default: first --specuni-ckpt)",
    )
    ap.add_argument(
        "--specgen-v4-specembed-ckpt",
        type=Path,
        default=None,
        help="Optional SpecEmbed-ANN v2 checkpoint for SpecGen v4 donor retrieval (default: --specembed-ckpt)",
    )
    ap.add_argument("--specgen-v4-c3-gate-frac", type=float, default=0.25)
    ap.add_argument("--specgen-v4-k-written", type=int, default=16)
    ap.add_argument("--specgen-v4-k-written-empty-db", type=int, default=48)
    ap.add_argument("--specgen-v4-split-mode", choices=("iso", "expand", "top1_only"), default="iso")
    ap.add_argument("--specgen-v4-keep-legacy-ungated", action="store_true")
    ap.add_argument(
        "--isorefine-v2-ckpt",
        type=Path,
        default=None,
        help="Opt-in v13 IsoRefine v2 checkpoint for Pass-1-seeded C3-gated Pass-2 writing (default: disabled)",
    )
    ap.add_argument(
        "--isorefine-v2-trunk-ckpt",
        type=Path,
        default=None,
        help="Optional explicit SpecUni trunk checkpoint for IsoRefine v2 (default: first --specuni-ckpt)",
    )
    ap.add_argument("--isorefine-v2-c3-gate-frac", type=float, default=0.25)
    ap.add_argument("--isorefine-v2-k-written", type=int, default=32)
    ap.add_argument("--isorefine-v2-split-mode", choices=("iso", "expand", "top1_only"), default="iso")
    ap.add_argument(
        "--modular-np-retriever-ckpt",
        type=Path,
        default=None,
        help="Opt-in v13 Modular NP v2 donor_retriever_v1 checkpoint for Pass-2 C3 free-donor assembly (default: disabled)",
    )
    ap.add_argument(
        "--modular-np-donor-bank",
        type=Path,
        default=None,
        help="Opt-in v13 Modular NP v2 precomputed FP16 DonorEmbeddingBank directory (required with --modular-np-retriever-ckpt)",
    )
    ap.add_argument("--modular-np-db-structures", type=Path, default=None, help="Optional DB structures.parquet for Modular NP v2")
    ap.add_argument("--modular-np-hydrolysis-dir", type=Path, default=None, help="Optional hydrolysis parts cache dir for Modular NP v2")
    ap.add_argument("--modular-np-k-written", type=int, default=16)
    ap.add_argument("--modular-np-v4-clean", action="store_true", help="Enforce V4 embargo inside Modular NP v2 index (for offline evals)")
    ap.add_argument(
        "--commit-subset-queries",
        type=int,
        default=0,
        help="Non-rerun fast-commit live molecule count (>0 emits commit_subset telemetry and tracks live vs padded rows).",
    )
    ap.add_argument("--qids-json", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--preselected-slate-parquet", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--packed-spectra-dir", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--packed-queries-parquet", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--shard-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--union-rag-hits-in", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--pass2-anchored-new-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--isodiff-shard-top8-parquet", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--isodiff-shard-out-parquet", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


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
    dup_cols = [c for c in ("qid", "ik14", "smiles") if c in combined.columns]
    if dup_cols and combined.select(dup_cols).is_duplicated().any():
        raise ValueError(f"Concatenated part*/slot_fill.parquet contains duplicate {tuple(dup_cols)} rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(out_path)
    return out_path


def verify_submission_csv(sub_path: Path, sample_path: Path, *, workers: int = 4) -> dict:
    """Strictly verify submission CSV: exact sample IDs & order, 1..25 valid SMILES, 0 duplicate metric_keys."""
    from rdkit import Chem, RDLogger

    from casmi.chem import key_duplicates

    RDLogger.DisableLog("rdApp.*")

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

    # 1. Verify every distinct SMILES parses cleanly and yields a valid InChIKey
    bad_smiles: set[str] = set()
    for sm in uniq_smiles:
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            bad_smiles.add(sm)
            continue
        try:
            if not Chem.MolToInchiKey(mol):
                bad_smiles.add(sm)
        except (ValueError, RuntimeError):
            bad_smiles.add(sm)
    if bad_smiles:
        for mid, parts in parsed_rows:
            if any(p in bad_smiles for p in parts):
                raise ValueError(f"Unparseable SMILES in submission for molecule_id={mid}")

    # 2. Exact zero duplicate metric_keys within every query's top-25 list (skeleton-gated via key_duplicates)
    flat_smiles: list[str] = []
    flat_groups: list[int] = []
    for q_idx, (_, parts) in enumerate(parsed_rows):
        flat_smiles.extend(parts)
        flat_groups.extend([q_idx] * len(parts))
    dups = key_duplicates(flat_smiles, np.asarray(flat_groups, dtype=np.int64), workers=compile_cache.pool_size(workers))
    total_dups = int(dups.sum())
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


def _sanitize_fallback_rows(
    raw_fb_map: dict[str, str],
    needed_ids: list[str],
    *,
    workers: int = 1,
) -> dict[str, str]:
    """Validate, deduplicate by `metric_key`, and cap Stage-A fallback rows to `<= 25` valid RDKit SMILES."""
    from casmi.eval.candidates import metric_keys

    parsed: dict[str, list[str]] = {}
    uniq_smiles: set[str] = set()
    for mid in needed_ids:
        raw = raw_fb_map.get(mid)
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        if parts:
            parsed[mid] = parts
            uniq_smiles.update(parts)
    if not uniq_smiles:
        return {}

    mk_df = metric_keys(sorted(uniq_smiles), workers=compile_cache.pool_size(workers))
    mk_map = {str(s): str(k) for s, k in mk_df.select("smiles", "key").iter_rows() if k is not None and str(k)}

    cleaned: dict[str, str] = {}
    for mid, parts in parsed.items():
        seen_mk: set[str] = set()
        kept: list[str] = []
        for smi in parts:
            mk = mk_map.get(smi)
            if not mk or mk in seen_mk:
                continue
            seen_mk.add(mk)
            kept.append(smi)
            if len(kept) >= 25:
                break
        if kept:
            cleaned[mid] = ";".join(kept)
    return cleaned


def write_submission_from_top25(
    top25: pl.DataFrame,
    queries_path: Path,
    sample_path: Path,
    out_csv: Path,
    *,
    fallback_csv: Path | None = None,
    workers: int = 1,
    commit_subset_queries: int = 0,
) -> dict:
    """Write exact Kaggle `submission.csv` from `top25` (`qid`, `smiles: List[String]`).

    Uses `casmi.queries.read_queries` so Kaggle's `queries.parquet` without an explicit `qid`
    column maps cleanly via row index. Any molecule_id absent from `top25` (e.g. unreadable /
    0-peak / 0-candidate query) falls back to sanitized `fallback_csv` (deduped & capped to
    `<= 25` valid RDKit SMILES) if provided, else `FALLBACK_SMILES`.

    When `commit_subset_queries > 0` (non-rerun Kaggle fast-commit mode), distinguishes live
    commit-subset queries (`mid in qid_to_mid.values()`) from the padded remainder rows so
    `verify_release_invariants` can enforce strict 0-fallback Tier-1 invariants on every live query
    while keeping a valid full-row `submission.csv`.
    """
    from casmi.queries import read_queries

    q_meta = read_queries(queries_path).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("molecule_id").cast(pl.String),
    )
    qid_to_mid = dict(q_meta.iter_rows())
    live_mids = set(qid_to_mid.values())

    mid_to_smiles: dict[str, str] = {}
    for qid, sm_list in top25.select("qid", "smiles").iter_rows():
        mid = qid_to_mid.get(int(qid))
        if mid is None or not sm_list:
            continue
        cleaned = [str(s).strip() for s in sm_list if s and str(s).strip()]
        if cleaned:
            mid_to_smiles[mid] = ";".join(cleaned[:25])

    raw_fb_map: dict[str, str] = {}
    if fallback_csv is not None and fallback_csv.is_file():
        with fallback_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                sm_str = (row.get("smiles") or "").strip()
                if sm_str:
                    raw_fb_map[row["molecule_id"]] = sm_str

    with sample_path.open(newline="") as f:
        s_reader = csv.reader(f)
        s_hdr = next(s_reader)
        s_idx = s_hdr.index("molecule_id")
        sample_ids = [r[s_idx] for r in s_reader]

    needed_fb_ids = [mid for mid in sample_ids if mid not in mid_to_smiles and mid in raw_fb_map]
    fb_map = _sanitize_fallback_rows(raw_fb_map, needed_fb_ids, workers=workers) if needed_fb_ids else {}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    subset_active = int(commit_subset_queries) > 0
    n_v10 = 0
    n_fb = 0
    n_const = 0
    n_live_v10 = 0
    n_live_fb = 0
    n_live_const = 0
    n_pad = 0
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in sample_ids:
            is_live = (not subset_active) or (mid in live_mids)
            if mid in mid_to_smiles:
                w.writerow([mid, mid_to_smiles[mid]])
                n_v10 += 1
                if is_live:
                    n_live_v10 += 1
            elif mid in fb_map:
                w.writerow([mid, fb_map[mid]])
                n_fb += 1
                if is_live:
                    n_live_fb += 1
                else:
                    n_pad += 1
            else:
                w.writerow([mid, FALLBACK_SMILES])
                n_const += 1
                if is_live:
                    n_live_const += 1
                else:
                    n_pad += 1
    out_stats = {
        "total_rows": len(sample_ids),
        "v10_rows": n_v10,
        "stage_a_fallback_rows": n_fb,
        "const_fallback_rows": n_const,
    }
    if subset_active:
        n_live_total = sum(1 for mid in sample_ids if mid in live_mids)
        out_stats.update(
            {
                "live_queries": n_live_total,
                "live_v10_rows": n_live_v10,
                "live_stage_a_fallback_rows": n_live_fb,
                "live_const_fallback_rows": n_live_const,
                "commit_subset_pad_rows": n_pad,
            }
        )
    return out_stats


def _pack_query_spectra_for_v10(
    queries_path: Path,
    spectra_store_dir: Path,
    out_spectra_dir: Path,
    *,
    max_scans: int = 16,
) -> pl.DataFrame:
    """Pack readable query spectra into `PackedSpectra` (`out_spectra_dir`) with per-query scan cap."""
    from casmi.e2s.kpack import PackedSpectra
    from casmi.omni.evaluate import readable_spectra
    from casmi.omni.serve import readable_queries
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack

    store = SpectrumStore(spectra_store_dir)
    n_peaks = np.diff(store.peak_off)
    precursor_ok = np.isfinite(store.precursor_mz) & (store.precursor_mz > 0)
    readable_mask = readable_spectra(store, high_res_only=True) & (n_peaks > 0) & precursor_ok
    readable_ids = np.flatnonzero(readable_mask).astype(np.int64)

    raw_queries = read_queries(queries_path).select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid")
    # Filter through readable_queries + n_peaks > 0 + positive finite precursor BEFORE capping to max_scans
    rq = readable_queries(raw_queries, store, pl.Int64)
    n_mask = len(readable_mask)
    filtered_scans = [
        [int(s) for s in sp if 0 <= int(s) < n_mask and bool(readable_mask[int(s)])]
        for sp in rq["spectra"].to_list()
    ]
    rq = rq.with_columns(pl.Series("spectra", filtered_scans, dtype=pl.List(pl.Int64)))
    capped_queries = cap_query_spectra_for_pack(rq, store, max_scans=max_scans)
    used_scan_ids = sorted(
        {
            int(s)
            for sp in capped_queries["spectra"].to_list()
            if sp
            for s in sp
            if 0 <= int(s) < n_mask and bool(readable_mask[int(s)])
        }
    )
    pack_ids = np.asarray(used_scan_ids, dtype=np.int64) if used_scan_ids else readable_ids[:0]
    out_spectra_dir.mkdir(parents=True, exist_ok=True)
    PackedSpectra.build(store, ids=pack_ids, max_peaks=128, power=0.5).save(out_spectra_dir)
    return capped_queries


def _build_balanced_shards(
    slate: pl.DataFrame,
    n_shards: int,
    *,
    batch_queries: int = 2,
) -> list[list[int]]:
    """Assign queries across `n_shards` in `batch_queries`-aligned blocks sorted by candidate count.

    Balances light/heavy bags evenly across GPUs while preserving exact `sort_by_cands=True`
    batch pairing so 2-GPU sharding matches 1-GPU chunking bit-for-bit.
    """
    if slate.is_empty():
        return [[] for _ in range(n_shards)]
    q_counts = (
        slate.group_by("qid")
        .agg(pl.len().alias("_nc"))
        .sort(["_nc", "qid"])
    )
    ordered_qids = [int(q) for q in q_counts["qid"].to_list()]
    blk = max(1, int(batch_queries))
    blocks = [ordered_qids[i : i + blk] for i in range(0, len(ordered_qids), blk)]
    shards: list[list[int]] = [[] for _ in range(n_shards)]
    for b_idx, block in enumerate(blocks):
        shards[b_idx % n_shards].extend(block)
    return shards


def _run_single_shard(
    *,
    slots_df: pl.DataFrame,
    preselected_slate: pl.DataFrame | None,
    pack_queries: pl.DataFrame,
    spectra_dir: Path,
    ckpt_paths: list[Path],
    c1_ckpt: Path | None,
    specembed_ckpt: Path | None,
    specembed_index: Path | None,
    library_gnps: Path | None,
    test_dir: Path,
    flash_corpus_dir: Path | None,
    work_dir: Path,
    cfg: V10NativeConfig,
    workers: int,
    force_fp16: bool,
    skip_allocation: bool = False,
    device_str: str | None = None,
    ortho_package_v7: Path | None = None,
    ortho_e2e_ckpt: Path | None = None,
    ortho_tc_ckpt: Path | None = None,
    ortho_tcv2_ckpt: Path | None = None,
    ortho_fwd5_ckpt: Path | None = None,
    ortho_fwd45_ckpt: Path | None = None,
    v11_pl_config: Path | None = None,
    fwd5_ce_posteriors_in: Path | None = None,
    union_rag_hits_in: Path | None = None,
    pass2_anchored_new_only: bool = False,
    skip_post_allocation: bool = False,
    rag_c1_exclude_keys: set[str] | None = None,
) -> dict:
    import torch

    if device_str is not None and device_str.lower() == "cpu":
        device = torch.device("cpu")
    elif device_str is not None and device_str.isdigit() and torch.cuda.is_available():
        device = torch.device(f"cuda:{device_str}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hybrid_hits = test_dir / "work/analogs.parquet"
    use_union = bool(specembed_ckpt is not None and specembed_index is not None)
    rag_ref_root = library_gnps if use_union else (flash_corpus_dir if flash_corpus_dir is not None else library_gnps)
    c1_ref_root = library_gnps if library_gnps is not None else flash_corpus_dir
    # Pass hybrid_queries=None so serve_v10_native uses mat_dir/queries.parquet (exact qid + capped readable scans)
    ortho_ckpts_resolved: OrthogonalPhysicsCheckpoints | None = None
    if cfg.orthogonal_physics.enabled:
        if ortho_package_v7 is not None:
            ortho_ckpts_resolved = OrthogonalPhysicsCheckpoints.from_package_v7(
                ortho_package_v7,
                e2e_ckpt=ortho_e2e_ckpt,
                tc_ckpt=ortho_tc_ckpt,
                tcv2_ckpt=ortho_tcv2_ckpt,
                fwd40_ckpt=ortho_fwd5_ckpt,
                fwd45_ckpt=ortho_fwd45_ckpt,
            )
        else:
            exp_engs = frozenset(
                k
                for k, v in (
                    ("e2e", ortho_e2e_ckpt),
                    ("tc", ortho_tc_ckpt),
                    ("tcv2", ortho_tcv2_ckpt),
                    ("fwd40", ortho_fwd5_ckpt),
                    ("fwd45", ortho_fwd45_ckpt),
                )
                if v is not None
            )
            ortho_ckpts_resolved = OrthogonalPhysicsCheckpoints(
                e2e_ckpt=ortho_e2e_ckpt,
                tc_ckpt=ortho_tc_ckpt,
                tcv2_ckpt=ortho_tcv2_ckpt,
                fwd40_ckpt=ortho_fwd5_ckpt,
                fwd45_ckpt=ortho_fwd45_ckpt,
                explicit_engines=exp_engs,
            )
    return serve_v10_native(
        slots=slots_df,
        preselected_slate=preselected_slate,
        pack_queries=pack_queries,
        spectra_dir=spectra_dir,
        ckpt_paths=ckpt_paths,
        device=device,
        out_dir=work_dir,
        config=cfg,
        workers=workers,
        query_store_dir=test_dir / "spectra_store",
        reference_root=rag_ref_root,
        hybrid_hits=hybrid_hits if hybrid_hits.is_file() else None,
        hybrid_queries=None,
        specembed_ckpt=specembed_ckpt if use_union else None,
        specembed_index_dir=specembed_index if use_union else None,
        flash_reference_root=flash_corpus_dir if use_union else None,
        c1_ckpt=c1_ckpt,
        c1_corpus_dir=c1_ref_root,
        c1_allow_cross_polarity=True,
        rag_exclude_keys=rag_c1_exclude_keys,
        c1_exclude_keys=rag_c1_exclude_keys,
        force_fp16=force_fp16,
        skip_allocation=skip_allocation,
        ortho_ckpts=ortho_ckpts_resolved,
        ortho_package_v7=ortho_package_v7,
        ortho_tcv2_ckpt=ortho_tcv2_ckpt,
        v11_pl_config=v11_pl_config,
        fwd5_ce_posteriors_in=fwd5_ce_posteriors_in,
        union_rag_hits_in=union_rag_hits_in,
        pass2_anchored_new_only=pass2_anchored_new_only,
        skip_post_allocation=skip_post_allocation,
    )


def _merge_shards_and_allocate(
    shard_dirs: list[Path],
    n_models: int,
    *,
    cfg: V10NativeConfig,
    key_map: dict[str, str],
    out_serve_dir: Path,
    workers: int,
    v11_pl_config: Path | None = None,
    ckpt_paths: list[Path] | None = None,
    skip_post_allocation: bool = False,
) -> tuple[pl.DataFrame, dict]:
    """Merge raw per-model shard arrays and run `global_sd` combination + slot allocation ONCE in parent."""
    out_serve_dir.mkdir(parents=True, exist_ok=True)
    shard_dfs = [pl.read_parquet(sh_dir / "shard_scores.parquet") for sh_dir in shard_dirs]
    non_empty = [df for df in shard_dfs if df.height > 0]
    if not non_empty:
        base_empty = (
            shard_dfs[0].head(0)
            if shard_dfs
            else pl.DataFrame(
                schema={
                    "qid": pl.Int64,
                    "ik14": pl.String,
                    "smiles": pl.String,
                    "metric_key": pl.String,
                    "formula": pl.String,
                    "member": pl.Boolean,
                    "written": pl.Boolean,
                    "hyp": pl.Boolean,
                }
            )
        )
        pm_drop = [
            f"__m{i}_{s}"
            for i in range(n_models)
            for s in ("rag", "norag", "fwd", "pabs")
            if f"__m{i}_{s}" in base_empty.columns
        ]
        if pm_drop:
            base_empty = base_empty.drop(pm_drop)
        req_float_cols = ["specuni_rag", "specuni_norag", "specuni_fwd", "specuni_p_absent", "v10_score"]
        if n_models >= 2:
            req_float_cols.extend(f"specuni_trunk_norag_{i}" for i in range(n_models))
        if cfg.orthogonal_physics.enabled:
            req_float_cols.append("phys_consensus")
        add_cols = [pl.Series(c, [], dtype=pl.Float64) for c in req_float_cols if c not in base_empty.columns]
        empty_slate = base_empty.with_columns(add_cols) if add_cols else base_empty
        empty_slate.write_parquet(out_serve_dir / "scored_slate.parquet")
        empty_slate.select("qid", "ik14", "smiles", pl.col("v10_score").alias("score")).write_parquet(
            out_serve_dir / "answers.parquet"
        )
        empty_top25 = pl.DataFrame(
            {"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))}
        )
        empty_top25.write_parquet(out_serve_dir / "top25.parquet")
        return empty_top25, {"rows": 0, "queries": 0, "merged_shards": len(shard_dirs)}

    merged = pl.concat(non_empty, how="diagonal_relaxed").sort(["qid", "ik14", "metric_key"])
    grp_ids = merged["qid"].to_numpy()
    per_rag = [merged[f"__m{i}_rag"].to_numpy().astype(np.float64, copy=False) for i in range(n_models)]
    per_norag = [merged[f"__m{i}_norag"].to_numpy().astype(np.float64, copy=False) for i in range(n_models)]
    per_fwd = [merged[f"__m{i}_fwd"].to_numpy().astype(np.float64, copy=False) for i in range(n_models)]
    per_pabs = [merged[f"__m{i}_pabs"].to_numpy().astype(np.float64, copy=False) for i in range(n_models)]

    out_rag, out_norag, out_fwd, out_pabs = combine_specuni_ensemble(
        per_rag,
        per_norag,
        per_fwd,
        per_pabs,
        grp_ids,
        mode="global_sd",
        rag_delta_cap=cfg.rag_delta_cap,
        rag_delta_floor=cfg.rag_delta_floor,
    )
    pm_drop = [
        f"__m{i}_{s}" for i in range(n_models) for s in ("rag", "norag", "fwd", "pabs") if f"__m{i}_{s}" in merged.columns
    ]
    trunk_series = (
        [pl.Series(f"specuni_trunk_norag_{i}", per_norag[i], dtype=pl.Float64) for i in range(n_models)]
        if len(per_norag) >= 2
        else []
    )
    if ckpt_paths is not None and len(ckpt_paths) == len(per_norag) and len(per_norag) >= 2:
        from casmi.v8_unify.decision import compute_specuni_basin_std_from_ckpts

        basin_sd = compute_specuni_basin_std_from_ckpts(ckpt_paths, per_norag, grp_ids)
        trunk_series.append(pl.Series("su_basin_std", basin_sd, dtype=pl.Float64))
    scored_slate = merged.drop(pm_drop).with_columns(
        pl.Series("specuni_rag", out_rag, dtype=pl.Float64),
        pl.Series("specuni_norag", out_norag, dtype=pl.Float64),
        pl.Series("specuni_fwd", out_fwd, dtype=pl.Float64),
        pl.Series("specuni_p_absent", out_pabs, dtype=pl.Float64),
        *trunk_series,
    )

    if skip_post_allocation:
        scored_slate.write_parquet(out_serve_dir / "scored_slate.parquet")
        empty_top25 = pl.DataFrame(
            {"qid": pl.Series([], dtype=pl.Int64), "smiles": pl.Series([], dtype=pl.List(pl.String))}
        )
        return empty_top25, {"rows": int(scored_slate.height), "queries": int(scored_slate["qid"].n_unique()), "skip_post_allocation": True}

    cons_tel: dict | None = None
    if cfg.orthogonal_physics.enabled:
        scored_slate, cons_tel = fuse_v10_or_v11_consensus(
            scored_slate,
            cfg.orthogonal_physics,
            v11_pl_config=v11_pl_config,
            per_trunk_norag=per_norag if len(per_norag) >= 2 else None,
        )

    final_scores, top25, _, dec_diag = allocate_v10_native_slots(
        scored_slate,
        params=cfg.decision,
        top_slots=cfg.top_slots,
        key_map=key_map,
        workers=workers,
        preserve_specuni_cross_channel=cfg.orthogonal_physics.preserve_specuni_cross_channel,
    )
    if cons_tel is not None:
        dec_diag = {**dec_diag, "consensus": cons_tel}
    scored_slate = scored_slate.with_columns(pl.Series("v10_score", final_scores))
    scored_slate.write_parquet(out_serve_dir / "scored_slate.parquet")
    scored_slate.select("qid", "ik14", "smiles", pl.col("v10_score").alias("score")).write_parquet(
        out_serve_dir / "answers.parquet"
    )
    top25.write_parquet(out_serve_dir / "top25.parquet")
    merged_ce_post: dict[str, np.ndarray] = {}
    for sd in shard_dirs:
        for ce_p in (sd / "fwd5_ce_posteriors.npz", sd / "serve/fwd5_ce_posteriors.npz"):
            if ce_p.is_file():
                with np.load(ce_p) as npz_s:
                    for k in npz_s.files:
                        merged_ce_post[k] = np.asarray(npz_s[k], dtype=np.float64)
                break
    if merged_ce_post:
        np.savez(out_serve_dir / "fwd5_ce_posteriors.npz", **merged_ce_post)
    ur_parts: list[pl.DataFrame] = []
    ur_qids: set[int] = set()
    ur_metas: list[dict] = []
    ur_meta_ok = True
    for sd in shard_dirs:
        for ur_p in (sd / "union_rag_hits.parquet", sd / "serve/union_rag_hits.parquet"):
            q_p = ur_p.with_name("union_rag_qids.json")
            if ur_p.is_file() and q_p.is_file():
                ur_parts.append(pl.read_parquet(ur_p))
                ur_qids.update(int(q) for q in json.loads(q_p.read_text()))
                m_p = ur_p.with_name("union_rag_meta.json")
                if m_p.is_file():
                    ur_metas.append(json.loads(m_p.read_text()))
                else:
                    ur_meta_ok = False
                break
    if ur_parts and ur_qids:
        ur_cat = pl.concat(ur_parts, how="vertical_relaxed") if len(ur_parts) > 1 else ur_parts[0]
        ur_cat.write_parquet(out_serve_dir / "union_rag_hits.parquet")
        (out_serve_dir / "union_rag_qids.json").write_text(json.dumps(sorted(ur_qids)))
        if ur_meta_ok and len(ur_metas) == len(ur_parts):
            first_m = ur_metas[0]
            same_binding = all(
                m.get("format") == first_m.get("format")
                and m.get("donor_index_identity") == first_m.get("donor_index_identity")
                and m.get("exclude_keys_digest") == first_m.get("exclude_keys_digest")
                for m in ur_metas[1:]
            )
            if same_binding:
                merged_scans: dict[str, str] = {}
                for m in ur_metas:
                    for qk, sv in (m.get("query_scans_by_qid") or {}).items():
                        prev = merged_scans.get(str(qk))
                        if prev is not None and prev != sv:
                            same_binding = False
                            break
                        merged_scans[str(qk)] = str(sv)
                if same_binding:
                    from casmi.v10_native.serve import _sha256_canonical_json

                    merged_meta = {
                        "format": first_m["format"],
                        "donor_index_identity": first_m["donor_index_identity"],
                        "exclude_keys_digest": first_m["exclude_keys_digest"],
                        "query_scans_identity": _sha256_canonical_json(sorted(merged_scans.items())),
                        "query_scans_by_qid": merged_scans,
                    }
                    (out_serve_dir / "union_rag_meta.json").write_text(
                        json.dumps(merged_meta, sort_keys=True, indent=2)
                    )
    return top25, dec_diag


def _extract_fallback_formulas_from_slots(slots_df: pl.DataFrame) -> dict[int, str]:
    """Return top `f0`-ranked (fallback `release`-ranked) non-empty formula per `qid` for blind `SpecGen v4`."""
    if slots_df.is_empty() or "formula" not in slots_df.columns:
        return {}
    sub = slots_df.filter(pl.col("formula").is_not_null() & (pl.col("formula").cast(pl.String).str.len_bytes() > 0))
    if sub.is_empty():
        return {}
    sort_cols: list[str] = ["qid"]
    sort_desc: list[bool] = [False]
    if "f0" in sub.columns:
        sort_cols.append("f0")
        sort_desc.append(True)
    if "release" in sub.columns:
        sort_cols.append("release")
        sort_desc.append(True)
    top_f = sub.sort(sort_cols, descending=sort_desc, nulls_last=True).unique("qid", keep="first")
    return {int(q): str(f) for q, f in top_f.select(pl.col("qid").cast(pl.Int64), "formula").iter_rows()}


def _resolve_writer_trunk_ckpt(ckpt_paths: list[Path], explicit_ckpt: Path | None) -> Path:
    """Resolve the matching frozen SpecUni trunk checkpoint for `SpecGen v4` / `IsoRefine v2`.

    Both checkpoints were trained against the `data10x_v1` trunk (`data10x_v1_c1rag` / `data10x_v1_sev2_pf3`,
    0.0 max state-dict diff across all 113 trunk tensors). Prefer explicit override -> `data10x_v1` path match
    -> `c1rag` path match -> first checkpoint.
    """
    if explicit_ckpt is not None:
        return explicit_ckpt
    for needle in ("data10x_v1", "c1rag"):
        match = [p for p in ckpt_paths if needle in str(p).lower()]
        if match:
            return match[0]
    return ckpt_paths[0]


def _c3_pass2_flags(args: argparse.Namespace) -> tuple[bool, bool, bool]:
    """Return `(use_specgen_v4, use_isorefine_v2, use_modular_np_v2)` from parsed CLI args."""
    use_sg = getattr(args, "specgen_v4_ckpt", None) is not None or getattr(args, "specgen_v4_donor_store", None) is not None
    use_ir = getattr(args, "isorefine_v2_ckpt", None) is not None
    use_mn = (
        getattr(args, "modular_np_retriever_ckpt", None) is not None
        or getattr(args, "modular_np_donor_bank", None) is not None
    )
    return use_sg, use_ir, use_mn


def _validate_specgen_v4_cli_args(args: argparse.Namespace) -> None:
    """Fail fast before any GPU work if Pass-2 C3 writers (`SpecGen v4` / `IsoRefine v2` / `Modular NP v2`) have incomplete args."""
    use_sg, use_ir, use_mn = _c3_pass2_flags(args)
    if not (use_sg or use_ir or use_mn):
        return
    if use_sg and (args.specgen_v4_ckpt is None or args.specgen_v4_donor_store is None):
        raise ValueError("Both --specgen-v4-ckpt and --specgen-v4-donor-store must be set together")
    if use_ir and not Path(args.isorefine_v2_ckpt).is_file():
        raise FileNotFoundError(f"--isorefine-v2-ckpt not found: {args.isorefine_v2_ckpt}")
    if use_mn:
        if args.modular_np_retriever_ckpt is None or args.modular_np_donor_bank is None:
            raise ValueError("Both --modular-np-retriever-ckpt and --modular-np-donor-bank must be set together")
        if not Path(args.modular_np_retriever_ckpt).is_file():
            raise FileNotFoundError(f"--modular-np-retriever-ckpt not found: {args.modular_np_retriever_ckpt}")
        if not Path(args.modular_np_donor_bank).is_dir():
            raise FileNotFoundError(f"--modular-np-donor-bank dir not found: {args.modular_np_donor_bank}")
    if args.fh_writer_ckpt is None or args.fh_index_dir is None:
        raise ValueError(
            "Pass-2 C3 writers (SpecGen v4 / IsoRefine v2 / Modular NP v2) require FormulaHead enabled "
            "(--fh-writer-ckpt and --fh-index-dir) for blind formula prediction!"
        )
    if not Path(args.fh_writer_ckpt).is_file():
        raise FileNotFoundError(f"--fh-writer-ckpt not found: {args.fh_writer_ckpt}")
    if not Path(args.fh_index_dir).is_dir():
        raise FileNotFoundError(f"--fh-index-dir not found: {args.fh_index_dir}")


def _run_specgen_v4_c3_pass2(
    *,
    pass1_scored: pl.DataFrame,
    pre_slate: pl.DataFrame,
    slots_df: pl.DataFrame,
    fh_preds: pl.DataFrame | None,
    pack_queries: pl.DataFrame,
    query_store_dir: Path,
    spectra_dir: Path,
    pack_q_path: Path,
    devs: list[str],
    args: argparse.Namespace,
    ckpt_paths: list[Path],
    cfg: V10NativeConfig,
    ortho_enabled_any: bool,
    km: dict[str, str],
    workers: int,
    rag_c1_exclude_keys: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], dict]:
    """Run opt-in Pass-1-anchored `C3`-gated Pass-2 writing (`SpecGen v4`, `IsoRefine v2`, and/or `Modular NP v2`).

    Default OFF (100% backward compatible with `v12-Grand` and existing `SpecGen v4`).
    Reuses Pass-1 frozen `fwd5_ce_posteriors.npz` in Pass 2 and merges via
    `merge_c3_pass2_scores(..., anchor_pass1_nonwritten=True)` so Pass-1 non-written
    DB members and edits stay 0.0 ULP bit-identical.
    """
    import gc
    import shutil

    import torch

    from casmi.analogs_embed import encode_query_bags_specembed, load_specembed_checkpoint
    from casmi.spectra import SpectrumStore
    from casmi.v10_native.specgen_serve import (
        BlindFormulaPlanConfig,
        C3GateConfig,
        IsoRefineServeConfig,
        ModularNPServeConfig,
        SpecGenServeConfig,
        assemble_modular_np_v2_blind,
        build_specgen_acquired_from_store,
        can_reuse_specgen_acquired,
        decode_isorefine_v2_blind,
        decode_specgen_v4_blind,
        extract_isorefine_pass1_seeds,
        inject_c3_gated_written,
        load_isorefine_v2_bundle,
        load_specgen_v4_bundle,
        merge_c3_pass2_scores,
        plan_blind_formula_targets,
        select_c3_gate_queries,
        union_pass2_written_candidates,
        validate_specgen_specembed_compatibility,
    )

    t_sg = time.monotonic()
    use_sg, use_ir, use_mn = _c3_pass2_flags(args)
    if fh_preds is None:
        raise ValueError(
            "Pass-2 C3 writers require FormulaHead predictions (enable --fh-writer-ckpt and --fh-index-dir)"
        )

    sg_ckpt = getattr(args, "specgen_v4_ckpt", None)
    sg_donor = getattr(args, "specgen_v4_donor_store", None)
    se_ckpt = (
        args.specgen_v4_specembed_ckpt
        if getattr(args, "specgen_v4_specembed_ckpt", None) is not None
        else args.specembed_ckpt
    )
    if use_sg:
        if sg_ckpt is None or sg_donor is None:
            raise ValueError("Both --specgen-v4-ckpt and --specgen-v4-donor-store must be set together")
        if se_ckpt is None:
            raise ValueError("SpecGen v4 requires --specgen-v4-specembed-ckpt or --specembed-ckpt for blind donor retrieval")
        donor_meta_path = Path(sg_donor) / "meta.json"
        if not donor_meta_path.is_file():
            raise FileNotFoundError(f"SpecGen v4 donor store meta.json not found: {donor_meta_path}")
        validate_specgen_specembed_compatibility(json.loads(donor_meta_path.read_text()), se_ckpt_path=Path(se_ckpt))
    elif use_ir and sg_donor is not None and se_ckpt is not None:
        donor_meta_path = Path(sg_donor) / "meta.json"
        if not donor_meta_path.is_file():
            raise FileNotFoundError(f"IsoRefine v2 donor store meta.json not found: {donor_meta_path}")
        validate_specgen_specembed_compatibility(json.loads(donor_meta_path.read_text()), se_ckpt_path=Path(se_ckpt))

    explicit_trunk = (
        args.specgen_v4_trunk_ckpt
        if getattr(args, "specgen_v4_trunk_ckpt", None) is not None
        else getattr(args, "isorefine_v2_trunk_ckpt", None)
    )
    trunk_ckpt = _resolve_writer_trunk_ckpt(ckpt_paths, explicit_trunk)

    drop_legacy = not bool(args.specgen_v4_keep_legacy_ungated)
    eff_gate_frac = (
        float(args.isorefine_v2_c3_gate_frac)
        if (use_ir and not use_sg)
        else float(args.specgen_v4_c3_gate_frac)
    )
    readable_pq = (
        pack_queries.filter(pl.col("spectra").list.len() > 0)
        if (not pack_queries.is_empty() and "spectra" in pack_queries.columns)
        else pack_queries
    )
    pq_qids = set(readable_pq["qid"].cast(pl.Int64).unique().to_list()) if not readable_pq.is_empty() else set()
    p1_qids = set(pass1_scored["qid"].cast(pl.Int64).unique().to_list()) if not pass1_scored.is_empty() else set()
    all_pack_qids = sorted(pq_qids | p1_qids) or None

    # Opt-in strictly RAG-free Pass-1 DB-only C3 gate when CommonKeyBundle carries `c3_gate_db_model`
    gate_input = pass1_scored
    db_prob_col: str | None = None
    c1_prob_col: str | None = None
    min_db_prob = 0.25
    c1_excl_prob = 0.80
    if (
        getattr(args, "v11_unify_bundle", None) is not None
        and getattr(args, "slot_fill_weights", None) is not None
        and not pass1_scored.is_empty()
    ):
        from casmi.absent import slotfill as _sf_gate
        from casmi.v8_unify.common_key import (
            CommonKeyBundle,
            extract_query_meta_from_store,
            is_common_key_bundle_path,
            score_pass1_c3_gate_db_prob,
        )

        if is_common_key_bundle_path(args.v11_unify_bundle):
            _ck_gate = CommonKeyBundle.load(args.v11_unify_bundle)
            if _ck_gate.c3_gate_db_model is not None:
                _sf_w_gate = _sf_gate.Weights.load(args.slot_fill_weights)
                _qmeta_gate = extract_query_meta_from_store(
                    pack_queries.filter(pl.col("qid").is_in(all_pack_qids)) if all_pack_qids else pack_queries,
                    SpectrumStore(query_store_dir),
                )
                _db_gate_df = score_pass1_c3_gate_db_prob(
                    slots_df,
                    pass1_scored,
                    _ck_gate,
                    _sf_w_gate,
                    query_meta=_qmeta_gate,
                    key_map=km,
                    workers=workers,
                )
                if not _db_gate_df.is_empty():
                    drop_g = [c for c in ("p_absent_db", "c1_m1_prob") if c in gate_input.columns]
                    if drop_g:
                        gate_input = gate_input.drop(drop_g)
                    gate_input = gate_input.with_columns(pl.col("qid").cast(pl.Int64)).join(
                        _db_gate_df.select("qid", "p_absent_db", "c1_m1_prob"),
                        on="qid",
                        how="left",
                        maintain_order="left",
                    )
                    db_prob_col = "p_absent_db"
                    c1_prob_col = "c1_m1_prob"
                    min_db_prob = float(_ck_gate.c3_gate_db_model.min_prob)
                    c1_excl_prob = float(_ck_gate.c3_gate_db_model.c1_exclude_prob)

    gate_cfg = C3GateConfig(
        enabled=True,
        max_frac=eff_gate_frac,
        drop_legacy_written_ungated=drop_legacy,
        min_db_prob=min_db_prob,
        c1_exclude_prob=c1_excl_prob,
    )
    gated_qids, _gate_df, gate_stats = select_c3_gate_queries(
        gate_input,
        gate_cfg,
        all_qids=all_pack_qids,
        pi_col="pi_slate" if "pi_slate" in gate_input.columns else None,
        db_prob_col=db_prob_col,
        c1_prob_col=c1_prob_col,
    )

    def _prune_legacy_written(df_slots: pl.DataFrame) -> pl.DataFrame:
        if df_slots.is_empty() or "written" not in df_slots.columns:
            return df_slots
        is_w = pl.col("written").fill_null(False)
        if drop_legacy:
            return df_slots.filter(~is_w)
        if gated_qids:
            return df_slots.filter(~(pl.col("qid").is_in(gated_qids) & is_w))
        return df_slots

    def _early_empty(plan_s: dict, extra: dict | None = None) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], dict]:
        merged = merge_c3_pass2_scores(
            pass1_scored,
            pass1_scored.head(0),
            gated_qids,
            drop_legacy_written_ungated=drop_legacy,
            anchor_pass1_nonwritten=True,
        )
        return merged, _prune_legacy_written(slots_df), km, {
            "enabled": True,
            "writers": {"specgen_v4": use_sg, "isorefine_v2": use_ir, "modular_np_v2": use_mn},
            "gate": gate_stats,
            "plan": plan_s,
            "decode": {"n_queries": 0, "n_targets": 0},
            "inject": {"written_injected": 0},
            **(extra or {}),
            "wall_s": round(time.monotonic() - t_sg, 2),
        }

    if not gated_qids:
        return _early_empty({"n_targets": 0})

    # Plan strictly blind 2-formula targets from FormulaHead (fallback Stage-A f0)
    fh_in = (
        fh_preds
        if fh_preds is not None
        else pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "formula": pl.String,
                "fh_rank": pl.Int32,
                "fh_prob": pl.Float64,
                "fh_logp": pl.Float64,
            }
        )
    )
    fb_formulas = _extract_fallback_formulas_from_slots(slots_df)
    split_mode = str(args.isorefine_v2_split_mode) if (use_ir and not use_sg) else str(args.specgen_v4_split_mode)
    plan_cfg = BlindFormulaPlanConfig(split_mode=split_mode)
    targets, plan_stats = plan_blind_formula_targets(
        gated_qids,
        fh_in,
        fallback_formulas=fb_formulas,
        cfg=plan_cfg,
    )
    if not targets and not use_mn:
        return _early_empty(plan_stats)

    sg_dev = (
        torch.device("cpu")
        if devs[0].lower() == "cpu" or not torch.cuda.is_available()
        else (torch.device(f"cuda:{devs[0]}") if devs[0].isdigit() else torch.device("cuda"))
    )

    q_store = SpectrumStore(query_store_dir)
    gated_pq = pack_queries.filter(pl.col("qid").is_in(gated_qids)).sort("qid")
    if gated_pq.is_empty():
        return _early_empty(plan_stats)

    repo_root = Path(__file__).resolve().parents[2]
    # Overlap independent CPU Modular NP v2 asset prep (DonorEmbeddingBank + ModularNPIndex) with
    # GPU SpecEmbed / IsoRefine v2 / SpecGen v4 execution while keeping 0.0 ULP identical inputs & order!
    from concurrent.futures import Future, ThreadPoolExecutor

    mn_prep_pool: ThreadPoolExecutor | None = None
    mn_prep_fut: Future | None = None
    overlapped_mn_prep = False

    def _load_modular_np_cpu_assets():
        from casmi.generate.donor_retriever import DonorEmbeddingBank
        from casmi.generate.modular_np import ModularNPIndex

        dbank = DonorEmbeddingBank.load(args.modular_np_donor_bank)
        db_st_p = (
            args.modular_np_db_structures
            if getattr(args, "modular_np_db_structures", None) is not None
            else args.fh_db_structures
        )
        mn_data_dir = (
            args.library_gnps.parent
            if (args.library_gnps is not None and (args.library_gnps.parent / "splits").is_dir())
            else (repo_root / "data")
        )
        mn_v4_clean = bool(getattr(args, "modular_np_v4_clean", False))
        mn_has_v4_assets = (mn_data_dir / "splits/queries.parquet").is_file()
        midx = ModularNPIndex.load_default(
            mn_data_dir,
            include_hydro_parts=getattr(args, "modular_np_hydrolysis_dir", None) is not None,
            v4_clean=mn_v4_clean,
            v4_embargo_keys=(rag_c1_exclude_keys if (mn_v4_clean and not mn_has_v4_assets and rag_c1_exclude_keys) else None),
            global_exclude_keys=rag_c1_exclude_keys if rag_c1_exclude_keys else None,
            allow_degraded=True,
            donor_store_dir=sg_donor if (sg_donor is not None and Path(sg_donor).is_dir()) else None,
            library_structures_path=args.library_gnps / "structures.parquet",
            db_structures_path=db_st_p,
            hydrolysis_dir=getattr(args, "modular_np_hydrolysis_dir", None),
        )
        midx.donor_bank = dbank
        return dbank, midx

    if use_mn and (use_ir or use_sg or se_ckpt is not None):
        mn_prep_pool = ThreadPoolExecutor(max_workers=1)
        mn_prep_fut = mn_prep_pool.submit(_load_modular_np_cpu_assets)
        overlapped_mn_prep = True

    ir_df: pl.DataFrame | None = None
    mn_df: pl.DataFrame | None = None
    sg_df: pl.DataFrame | None = None
    seed_excl_by_qid: dict[int, set[str]] = {}
    sg_meta: dict | None = None
    decode_stats: dict = {}
    ir_meta: dict | None = None
    ir_stats: dict | None = None
    mn_stats: dict | None = None
    shared_trunk_reused = False
    shared_donor_reused = False
    shared_acq_reused = False

    try:
        # Encode gated query bags with SpecEmbed-ANN v2 when needed (SpecGen v4 or IsoRefine v2 w/ donor store)
        q_emb_by_qid: dict[int, np.ndarray] = {}
        se_meta: dict | None = None
        if se_ckpt is not None and (use_sg or (use_ir and sg_donor is not None)):
            se_model, se_meta = load_specembed_checkpoint(se_ckpt, sg_dev)
            z_q_t, z_qids, _ = encode_query_bags_specembed(
                se_model,
                gated_pq,
                q_store,
                sg_dev,
                use_fp16=(sg_dev.type == "cuda" and not args.native_bf16),
            )
            q_embs_np = z_q_t.float().cpu().numpy()
            q_emb_by_qid = {int(q): q_embs_np[i] for i, q in enumerate(z_qids.tolist())}
            del se_model, z_q_t
            gc.collect()
            if sg_dev.type == "cuda":
                torch.cuda.empty_cache()

        # Run IsoRefine v2 and SpecGen v4 back-to-back so they share ONE frozen SpecUni trunk,
        # ONE SpecEmbedDonorStore, and ONE Acquired pack (0.0 ULP identical; canonical [ir, mn, sg] union order!).
        shared_trunk = None
        shared_donor_store = None
        shared_acq_tuple = None
        ir_model_for_acq_check = None
        try:
            # 1. Opt-in IsoRefine v2 (Pass-1 same-formula DB + optional SpecEmbed donor seeded, pure FP16, <= 32 keys, 0 seed repeats)
            if use_ir and targets:
                ir_model, ir_trunk, ir_meta = load_isorefine_v2_bundle(
                    repo_root,
                    sg_dev,
                    ckpt_path=args.isorefine_v2_ckpt,
                    specuni_ckpt_path=trunk_ckpt,
                )
                shared_trunk = ir_trunk
                if sg_donor is not None and Path(sg_donor).is_dir():
                    from casmi.writer.specgen_v4 import SpecEmbedDonorStore

                    shared_donor_store = SpecEmbedDonorStore(Path(sg_donor))
                try:
                    raw_scans_ir = [
                        np.asarray(sp, dtype=np.int64)[: int(ir_model.config.spectra)] for sp in gated_pq["spectra"].to_list()
                    ]
                    acq_ir, mapped_ir = build_specgen_acquired_from_store(
                        q_store, raw_scans_ir, ir_model.vocab, peaks=int(ir_model.config.peaks)
                    )
                    if use_sg:
                        shared_acq_tuple = (acq_ir, mapped_ir)
                        ir_model_for_acq_check = type(
                            "_AcqSig", (), {"config": ir_model.config, "vocab": ir_model.vocab}
                        )()
                    spec_by_q_ir = {int(q): mapped_ir[i] for i, q in enumerate(gated_pq["qid"].to_list())}
                    valid_t_ir = [t for t in targets if len(spec_by_q_ir.get(t.qid, ())) > 0]
                    if valid_t_ir:
                        seed_smis, seed_comps, seed_excl_by_qid = extract_isorefine_pass1_seeds(
                            pass1_scored,
                            valid_t_ir,
                            donor_store=shared_donor_store,
                            vocab=ir_model.vocab,
                            q_emb_by_qid=q_emb_by_qid if q_emb_by_qid else None,
                            exclude_keys=rag_c1_exclude_keys,
                            k_seeds=4,
                            key_map=km,
                            workers=workers,
                        )
                        ir_cfg = IsoRefineServeConfig(
                            force_fp16=(sg_dev.type == "cuda" and not args.native_bf16),
                            max_written_extract=min(32, max(1, int(args.isorefine_v2_k_written))),
                        )
                        ir_df, ir_stats = decode_isorefine_v2_blind(
                            ir_model,
                            ir_trunk,
                            acq_ir,
                            valid_t_ir,
                            spec_by_q_ir,
                            seed_smis,
                            seed_excl_by_qid,
                            seed_compat_per_target=seed_comps,
                            cfg=ir_cfg,
                            workers=workers,
                            source_tag="isorefine_v2",
                            key_map=km,
                        )
                finally:
                    del ir_model
                    gc.collect()
                    if sg_dev.type == "cuda":
                        torch.cuda.empty_cache()

            # 2. Opt-in SpecGen v4 (reuses shared frozen SpecUni trunk, donor_store, and Acquired when compatible!)
            if use_sg and targets:
                can_share_trunk = shared_trunk is not None
                can_share_donor = shared_donor_store is not None
                sg_model, sg_trunk, donor_store, sg_meta = load_specgen_v4_bundle(
                    repo_root,
                    sg_dev,
                    ckpt_path=sg_ckpt,
                    donor_store_path=sg_donor,
                    specuni_ckpt_path=trunk_ckpt,
                    preloaded_trunk=shared_trunk if can_share_trunk else None,
                    preloaded_donor_store=shared_donor_store if can_share_donor else None,
                )
                shared_trunk_reused = bool(can_share_trunk)
                shared_donor_reused = bool(can_share_donor)
                try:
                    if (
                        shared_acq_tuple is not None
                        and ir_model_for_acq_check is not None
                        and can_reuse_specgen_acquired(ir_model_for_acq_check, sg_model)
                    ):
                        acq, mapped_scans = shared_acq_tuple
                        shared_acq_reused = True
                    else:
                        raw_scans = [
                            np.asarray(sp, dtype=np.int64)[: int(sg_model.config.spectra)] for sp in gated_pq["spectra"].to_list()
                        ]
                        acq, mapped_scans = build_specgen_acquired_from_store(
                            q_store,
                            raw_scans,
                            sg_model.vocab,
                            peaks=int(sg_model.config.peaks),
                        )
                    spectra_by_qid = {int(q): mapped_scans[i] for i, q in enumerate(gated_pq["qid"].to_list())}
                    valid_targets = [t for t in targets if len(spectra_by_qid.get(t.qid, ())) > 0]
                    if valid_targets:
                        serve_cfg = SpecGenServeConfig(
                            force_fp16=(sg_dev.type == "cuda" and not args.native_bf16),
                            max_written_extract=max(int(args.specgen_v4_k_written), int(args.specgen_v4_k_written_empty_db)),
                            k_written_with_db=int(args.specgen_v4_k_written),
                            k_written_empty_db=int(args.specgen_v4_k_written_empty_db),
                        )
                        sg_df, decode_stats = decode_specgen_v4_blind(
                            sg_model,
                            sg_trunk,
                            acq,
                            donor_store,
                            valid_targets,
                            spectra_by_qid,
                            q_emb_by_qid,
                            cfg=serve_cfg,
                            exclude_keys=rag_c1_exclude_keys,
                            workers=workers,
                            source_tag="specgen_v4",
                            se_model_meta=se_meta,
                            se_ckpt_path=Path(se_ckpt),
                        )
                finally:
                    del sg_model, sg_trunk, donor_store
                    gc.collect()
                    if sg_dev.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            del shared_trunk, shared_donor_store, shared_acq_tuple, ir_model_for_acq_check
            gc.collect()
            if sg_dev.type == "cuda":
                torch.cuda.empty_cache()

        # 3. Opt-in Modular NP v2 (donor_retriever_v1 conjugate-MS2 -> free-donor assembly, <= 16 keys, FH ±20ppm filtered)
        if use_mn:
            from casmi.generate.donor_retriever import load_donor_retriever

            donor_bank, mod_index = mn_prep_fut.result() if mn_prep_fut is not None else _load_modular_np_cpu_assets()
            ret_model = load_donor_retriever(args.modular_np_retriever_ckpt, device=sg_dev, use_ema=True)
            try:
                raw_scans_map = {
                    int(q): [int(x) for x in sp] for q, sp in gated_pq.select("qid", "spectra").iter_rows()
                }
                mn_cfg = ModularNPServeConfig(
                    max_candidates=min(16, max(1, int(args.modular_np_k_written))),
                    force_fp16=(sg_dev.type == "cuda" and not args.native_bf16),
                )
                mn_df, mn_stats = assemble_modular_np_v2_blind(
                    ret_model,
                    donor_bank,
                    mod_index,
                    gated_qids,
                    raw_scans_map,
                    q_store,
                    fh_in,
                    sg_dev,
                    cfg=mn_cfg,
                    per_qid_exclude_keys=seed_excl_by_qid if seed_excl_by_qid else None,
                    workers=workers,
                    source_tag="modular_np_v2",
                    key_map=km,
                )
            finally:
                del ret_model, donor_bank, mod_index
                gc.collect()
                if sg_dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        if mn_prep_pool is not None:
            mn_prep_pool.shutdown(wait=True)

    # Assemble written_parts in EXACT canonical priority order [IsoRefine v2, Modular NP v2, SpecGen v4]
    written_parts: list[pl.DataFrame] = [df for df in (ir_df, mn_df, sg_df) if df is not None and not df.is_empty()]

    if not written_parts:
        return _early_empty(
            plan_stats,
            {"meta": sg_meta, "isorefine_v2": {"meta": ir_meta, "stats": ir_stats}, "modular_np_v2": mn_stats},
        )

    # Tautomer-canonical union across all enabled Pass-2 writers (0 dup metric_keys, 0 seed repeats)
    eff_k_db = (
        int(args.specgen_v4_k_written)
        if (use_sg and not use_ir and not use_mn)
        else min(
            48,
            (int(args.isorefine_v2_k_written) if use_ir else 0)
            + (int(args.modular_np_k_written) if use_mn else 0)
            + (int(args.specgen_v4_k_written) if use_sg else 0),
        )
    )
    eff_k_empty = max(int(args.specgen_v4_k_written_empty_db), eff_k_db)
    written_df, union_stats = union_pass2_written_candidates(
        written_parts,
        max_per_qid=eff_k_empty,
        seed_exclude_by_qid=seed_excl_by_qid if seed_excl_by_qid else None,
        key_map=km,
        workers=workers,
    )

    # Keep metric_key cache up to date with all Pass-2 written SMILES
    if not written_df.is_empty():
        for sm, mk in written_df.select("smiles", "metric_key").iter_rows():
            if sm and mk:
                km[str(sm)] = str(mk)

    # Inject Pass-2 written candidates ONLY on gated_qids & score Pass-2 subset cleanly.
    # Always promote any unselected `full_slots` row matched by a generated tautomer into Pass 2
    # so Pass-2 neural engines score it instead of dropping the match while leaving the full_slots row unscored!
    pruned_slots = _prune_legacy_written(slots_df)
    inj_slate, inj_stats = inject_c3_gated_written(
        pre_slate,
        written_df,
        gated_qids,
        k_written_with_db=eff_k_db,
        k_written_empty_db=eff_k_empty,
        drop_legacy_written_ungated=drop_legacy,
        full_slots=pruned_slots,
        promote_matched_full_slots=True,
        key_map=km,
        workers=workers,
    )
    if inj_stats.get("written_injected", 0) == 0 and inj_stats.get("db_promoted", 0) == 0:
        merged = merge_c3_pass2_scores(
            pass1_scored,
            pass1_scored.head(0),
            gated_qids,
            drop_legacy_written_ungated=drop_legacy,
            anchor_pass1_nonwritten=True,
        )
        return merged, _prune_legacy_written(slots_df), km, {
            "enabled": True,
            "meta": sg_meta,
            "gate": gate_stats,
            "plan": plan_stats,
            "decode": decode_stats,
            "inject": inj_stats,
            "wall_s": round(time.monotonic() - t_sg, 2),
        }

    p2_dir = args.work / "specgen_pass2"
    p2_dir.mkdir(parents=True, exist_ok=True)
    p2_pre_slate = inj_slate.filter(pl.col("qid").is_in(gated_qids))
    p2_pre_path = p2_dir / "preselected_slate.parquet"
    p2_pre_slate.write_parquet(p2_pre_path)
    p1_ce_post = args.work / "serve/fwd5_ce_posteriors.npz"
    p1_ce_post_arg = p1_ce_post if p1_ce_post.is_file() else None
    p1_union_rag = args.work / "serve/union_rag_hits.parquet"
    p1_union_rag_arg = (
        p1_union_rag if (p1_union_rag.is_file() and p1_union_rag.with_name("union_rag_qids.json").is_file()) else None
    )

    from dataclasses import replace as dc_replace

    p2_cfg = dc_replace(cfg, c1_se_inject=False)
    p2_qids = sorted(p2_pre_slate["qid"].unique().to_list())
    if len(devs) > 1 and len(p2_qids) >= len(devs):
        if not p2_pre_slate.is_empty():
            # Pre-populate mol_cache() and fp_cache() ONCE in parent on ONLY newly introduced SMILES
            # before spawning Pass-2 shards (zero shard lock contention, zero duplicate RDKit work!).
            p1_smis = set(pre_slate["smiles"].drop_nulls().unique().to_list()) if not pre_slate.is_empty() else set()
            p2_new_smis = [s for s in p2_pre_slate["smiles"].drop_nulls().unique().to_list() if s not in p1_smis]
            if p2_new_smis:
                from casmi.e2s.kgroups import records as _kg_records

                _kg_records(pl.Series(p2_new_smis, dtype=pl.String), workers, lambda _m: None)
            if p2_cfg.orthogonal_physics.enabled:
                from casmi.inverse.fingerprint import fp_cache

                fc_parent = fp_cache()
                uniq_p2 = pl.Series(p2_new_smis, dtype=pl.String) if p2_new_smis else p2_pre_slate["smiles"].drop_nulls().unique()
                if uniq_p2.len() > 0 and fc_parent.found(uniq_p2).height < uniq_p2.len():
                    fc_parent.rows(uniq_p2, workers=workers)
        shards = _build_balanced_shards(p2_pre_slate, len(devs), batch_queries=p2_cfg.batch_queries)
        procs: list[tuple[str, Path, subprocess.Popen]] = []
        sub_workers = max(1, workers // len(devs))
        parent_numba_dir = Path(os.environ["NUMBA_CACHE_DIR"])
        for idx, (dev, q_shard) in enumerate(zip(devs, shards, strict=True)):
            sh_dir = p2_dir / f"shard_{idx}"
            sh_dir.mkdir(parents=True, exist_ok=True)
            shard_numba = sh_dir / "numba"
            if parent_numba_dir.is_dir() and any(parent_numba_dir.iterdir()):
                shutil.copytree(parent_numba_dir, shard_numba, dirs_exist_ok=True)
            else:
                shard_numba.mkdir(parents=True, exist_ok=True)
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
                "--c1-min-prob", str(args.c1_min_prob),
                "--quarantine" if args.quarantine else "--no-quarantine",
                "--sample", str(args.sample),
                "--work", str(sh_dir),
                "--workers", str(sub_workers),
                "--top-k", str(args.top_k),
                "--k-member", str(args.k_member),
                "--k-written", str(args.k_written),
                "--k-edit", str(args.k_edit),
                "--member-rank-col", str(args.member_rank_col),
                "--chunk-k", str(args.chunk_k),
                "--batch-queries", str(args.batch_queries),
                "--max-scans", str(args.max_scans),
                "--qids-json", str(q_json),
                "--preselected-slate-parquet", str(p2_pre_path),
                "--packed-spectra-dir", str(spectra_dir),
                "--packed-queries-parquet", str(pack_q_path),
                "--w-s2", str(args.w_s2),
                "--shard-only",
                "--pass2-anchored-new-only",
            ]
            if p1_union_rag_arg is not None:
                cmd.extend(["--union-rag-hits-in", str(p1_union_rag_arg)])
            if args.specembed_ckpt is not None:
                cmd.extend(["--specembed-ckpt", str(args.specembed_ckpt)])
            if args.specembed_index is not None:
                cmd.extend(["--specembed-index", str(args.specembed_index)])
            if args.rag_c1_exclude_keys_json is not None:
                cmd.extend(["--rag-c1-exclude-keys-json", str(args.rag_c1_exclude_keys_json)])
            if args.flash_corpus_dir is not None:
                cmd.extend(["--flash-corpus-dir", str(args.flash_corpus_dir)])
            if args.native_bf16:
                cmd.append("--native-bf16")
            if args.rag_delta_cap is not None:
                cmd.extend(["--rag-delta-cap", str(args.rag_delta_cap)])
            if ortho_enabled_any:
                cmd.extend(
                    [
                        "--ortho-w-e2e", str(args.ortho_w_e2e),
                        "--ortho-w-tc", str(args.ortho_w_tc),
                        "--ortho-w-tcv2", str(args.ortho_w_tcv2),
                        "--ortho-w-fwd40", str(args.ortho_w_fwd40),
                        "--ortho-w-fwd45", str(args.ortho_w_fwd45),
                        "--ortho-alpha-bilat", str(args.ortho_alpha_bilat),
                        "--ortho-e2e-tta-mode", str(args.ortho_e2e_tta_mode),
                        "--ortho-e2e-max-candidates", str(args.ortho_e2e_max_candidates),
                        "--consensus-mode", str(args.consensus_mode),
                        "--v11-pl-weight", str(args.v11_pl_weight),
                    ]
                )
                if args.ortho_package_v7 is not None:
                    cmd.extend(["--ortho-package-v7", str(args.ortho_package_v7)])
                if args.ortho_e2e_ckpt is not None:
                    cmd.extend(["--ortho-e2e-ckpt", str(args.ortho_e2e_ckpt)])
                if args.ortho_tc_ckpt is not None:
                    cmd.extend(["--ortho-tc-ckpt", str(args.ortho_tc_ckpt)])
                if args.ortho_tc_use_rag:
                    cmd.append("--ortho-tc-use-rag")
                if args.ortho_tc_no_tta:
                    cmd.append("--ortho-tc-no-tta")
                if args.ortho_tcv2_ckpt is not None:
                    cmd.extend(["--ortho-tcv2-ckpt", str(args.ortho_tcv2_ckpt)])
                if args.ortho_tcv2_tta:
                    cmd.append("--ortho-tcv2-tta")
                if args.ortho_fwd5_ckpt is not None:
                    cmd.extend(["--ortho-fwd5-ckpt", str(args.ortho_fwd5_ckpt)])
                if args.ortho_fwd5_latent_ce:
                    cmd.append("--ortho-fwd5-latent-ce")
                if p1_ce_post_arg is not None:
                    cmd.extend(["--fwd5-ce-posteriors-in", str(p1_ce_post_arg)])
                if args.ortho_fwd45_ckpt is not None:
                    cmd.extend(["--ortho-fwd45-ckpt", str(args.ortho_fwd45_ckpt)])
                if args.v11_pl_config is not None:
                    cmd.extend(["--v11-pl-config", str(args.v11_pl_config)])
            cmd.extend(["--w-fh", str(args.w_fh), "--w-fh-hm", str(args.w_fh_hm)])
            cuda_vis = "" if dev.lower() == "cpu" else dev
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": cuda_vis,
                "NUMBA_CACHE_DIR": str(shard_numba),
                "NUMBA_NUM_THREADS": str(sub_workers),
                "OMP_NUM_THREADS": str(sub_workers),
            }
            procs.append((dev, sh_dir, subprocess.Popen(cmd, env=env)))
        failed = []
        for dev, _sh_dir, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((dev, rc))
        if failed:
            raise RuntimeError(f"SpecGen v4 Pass-2 GPU shard(s) failed: {failed}")
        _merge_shards_and_allocate(
            [sh_dir for _, sh_dir, _ in procs],
            len(ckpt_paths),
            cfg=p2_cfg,
            key_map=km,
            out_serve_dir=p2_dir / "serve",
            workers=workers,
            v11_pl_config=args.v11_pl_config,
            ckpt_paths=ckpt_paths,
            skip_post_allocation=True,
        )
    else:
        _run_single_shard(
            slots_df=slots_df,
            preselected_slate=p2_pre_slate,
            pack_queries=pack_queries,
            spectra_dir=spectra_dir,
            ckpt_paths=ckpt_paths,
            c1_ckpt=args.c1_ckpt,
            specembed_ckpt=args.specembed_ckpt,
            specembed_index=args.specembed_index,
            library_gnps=args.library_gnps,
            test_dir=args.test_dir,
            flash_corpus_dir=args.flash_corpus_dir,
            work_dir=p2_dir / "serve",
            cfg=p2_cfg,
            workers=workers,
            force_fp16=not args.native_bf16,
            skip_allocation=False,
            device_str=devs[0] if devs else None,
            ortho_package_v7=args.ortho_package_v7,
            ortho_e2e_ckpt=args.ortho_e2e_ckpt,
            ortho_tc_ckpt=args.ortho_tc_ckpt,
            ortho_tcv2_ckpt=args.ortho_tcv2_ckpt,
            ortho_fwd5_ckpt=args.ortho_fwd5_ckpt,
            ortho_fwd45_ckpt=args.ortho_fwd45_ckpt,
            v11_pl_config=args.v11_pl_config,
            fwd5_ce_posteriors_in=p1_ce_post_arg,
            union_rag_hits_in=p1_union_rag_arg,
            pass2_anchored_new_only=True,
            skip_post_allocation=True,
            rag_c1_exclude_keys=rag_c1_exclude_keys,
        )

    pass2_scored = pl.read_parquet(p2_dir / "serve/scored_slate.parquet")
    merged_scored = merge_c3_pass2_scores(
        pass1_scored,
        pass2_scored,
        gated_qids,
        drop_legacy_written_ungated=drop_legacy,
        anchor_pass1_nonwritten=True,
    )
    tel = {
        "enabled": True,
        "writers": {"specgen_v4": use_sg, "isorefine_v2": use_ir, "modular_np_v2": use_mn},
        "meta": sg_meta,
        "isorefine_v2": {"meta": ir_meta, "stats": ir_stats} if use_ir else None,
        "modular_np_v2": mn_stats if use_mn else None,
        "union": union_stats,
        "gate": gate_stats,
        "plan": plan_stats,
        "decode": decode_stats,
        "inject": inj_stats,
        "pass2_scored_rows": int(pass2_scored.height),
        "merged_scored_rows": int(merged_scored.height),
        "reused_pass1_fwd5_ce_posteriors": p1_ce_post_arg is not None,
        "reused_pass1_union_rag": p1_union_rag_arg is not None,
        "shared_writer_trunk": shared_trunk_reused,
        "shared_donor_store": shared_donor_reused,
        "shared_acquired": shared_acq_reused,
        "overlapped_modular_np_prep": overlapped_mn_prep,
        "wall_s": round(time.monotonic() - t_sg, 2),
    }
    return merged_scored, _prune_legacy_written(slots_df), km, tel


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    ap = build_parser(c1_min_prob_default=V10NativeConfig().c1_min_prob)
    args = ap.parse_args()

    # Dedicated lightweight GPU shard mode for IsoDiff-v2 Top-8 arbitration (2xT4 parallel!)
    if args.isodiff_shard_top8_parquet is not None:
        import torch

        from casmi.isodiff_v2.infer import score_isodiff_v2_top8_live

        if args.isodiff_v2_ckpt is None or args.ortho_fwd5_ckpt is None:
            raise ValueError("IsoDiff-v2 shard mode requires --isodiff-v2-ckpt and --ortho-fwd5-ckpt")
        if args.isodiff_shard_out_parquet is None or args.packed_queries_parquet is None:
            raise ValueError("IsoDiff-v2 shard mode requires --isodiff-shard-out-parquet and --packed-queries-parquet")
        dev_iso = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t8_df = pl.read_parquet(args.isodiff_shard_top8_parquet)
        pq_df = pl.read_parquet(args.packed_queries_parquet)
        iso_scored, iso_tel_sh = score_isodiff_v2_top8_live(
            t8_df,
            pq_df,
            args.test_dir / "spectra_store",
            args.isodiff_v2_ckpt,
            args.ortho_fwd5_ckpt,
            dev_iso,
            args.work,
            workers=compile_cache.pool_size(args.workers),
            max_scans=int(args.max_scans),
            max_width=int(args.isodiff_v2_top_k),
            force_fp16=not bool(args.native_bf16),
        )
        args.isodiff_shard_out_parquet.parent.mkdir(parents=True, exist_ok=True)
        iso_scored.write_parquet(args.isodiff_shard_out_parquet)
        (args.work / "isodiff_shard_receipt.json").write_text(json.dumps(iso_tel_sh, indent=2) + "\n")
        print(json.dumps({"isodiff_shard": args.work.name, **iso_tel_sh}), flush=True)
        return

    # Fail-fast before any GPU work if v11-Unify / v12-CommonKey bundle, slot_fill.json, or IsoDiff-v2 is missing
    if args.v11_unify_bundle is not None:
        if not args.v11_unify_bundle.is_file():
            raise FileNotFoundError(f"--v11-unify-bundle not found: {args.v11_unify_bundle}")
        if args.slot_fill_weights is None or not args.slot_fill_weights.is_file():
            raise FileNotFoundError(
                f"--slot-fill-weights is required and must exist when --v11-unify-bundle is set; got {args.slot_fill_weights!r}"
            )
    if args.isodiff_v2_ckpt is not None:
        if not args.isodiff_v2_ckpt.is_file():
            raise FileNotFoundError(f"--isodiff-v2-ckpt not found: {args.isodiff_v2_ckpt}")
        if args.ortho_fwd5_ckpt is None or not args.ortho_fwd5_ckpt.is_file():
            raise FileNotFoundError(
                f"--isodiff-v2-ckpt requires --ortho-fwd5-ckpt (Forward-v5); got {args.ortho_fwd5_ckpt!r}"
            )
    _validate_specgen_v4_cli_args(args)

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
    # Ensure NUMBA_CACHE_DIR exists before any numba-jitted function compiles (prevents read-only __pycache__ fallback)
    numba_dir_env = os.environ.get("NUMBA_CACHE_DIR")
    if numba_dir_env:
        Path(numba_dir_env).mkdir(parents=True, exist_ok=True)
    else:
        default_numba = args.work / "numba"
        default_numba.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(default_numba)

    ortho_enabled_any = any(
        p is not None
        for p in (
            args.ortho_package_v7,
            args.ortho_e2e_ckpt,
            args.ortho_tc_ckpt,
            args.ortho_tcv2_ckpt,
            args.ortho_fwd5_ckpt,
            args.ortho_fwd45_ckpt,
        )
    )
    ortho_cfg = OrthogonalPhysicsConfig(
        enabled=ortho_enabled_any,
        w_e2e=float(args.ortho_w_e2e),
        w_tc=float(args.ortho_w_tc),
        tc_tta_enabled=not bool(args.ortho_tc_no_tta),
        tc_use_rag=bool(args.ortho_tc_use_rag),
        w_tcv2=float(args.ortho_w_tcv2),
        tcv2_tta_enabled=bool(args.ortho_tcv2_tta),
        w_fwd40=float(args.ortho_w_fwd40),
        w_fwd45=float(args.ortho_w_fwd45),
        fwd5_latent_ce=bool(args.ortho_fwd5_latent_ce),
        alpha_bilat=float(args.ortho_alpha_bilat),
        e2e_tta_mode=str(args.ortho_e2e_tta_mode),
        e2e_max_candidates=int(args.ortho_e2e_max_candidates),
        max_scans=int(args.max_scans),
        consensus_mode=str(args.consensus_mode),
        v11_pl_weight=float(args.v11_pl_weight),
    )
    rag_c1_exclude_keys: set[str] | None = None
    if args.rag_c1_exclude_keys_json is not None:
        if not args.rag_c1_exclude_keys_json.is_file():
            raise FileNotFoundError(f"--rag-c1-exclude-keys-json not found: {args.rag_c1_exclude_keys_json}")
        rag_c1_exclude_keys = {str(k)[:14] for k in json.loads(args.rag_c1_exclude_keys_json.read_text()) if k}

    cfg = V10NativeConfig(
        top_k=args.top_k,
        k_member=args.k_member,
        k_written=args.k_written,
        k_edit=args.k_edit,
        member_rank_col=str(args.member_rank_col),
        chunk_k=args.chunk_k,
        batch_queries=args.batch_queries,
        s_max=int(args.max_scans),
        c1_min_prob=args.c1_min_prob,
        c1_se_inject=bool(args.c1_se_inject),
        c1_se_max_inject=int(args.c1_se_max_inject),
        c1_se_min_cos=float(args.c1_se_min_cos),
        rag_delta_cap=args.rag_delta_cap,
        quarantine=bool(args.quarantine),
        decision=V10NativeDecisionParams(
            w_s2=float(args.w_s2),
            w_fh=float(args.w_fh),
            w_fh_hm=float(args.w_fh_hm),
        ),
        orthogonal_physics=ortho_cfg,
    )

    # Worker shard mode (invoked by multi-GPU orchestrator below)
    if args.qids_json is not None:
        keep_q = sorted(int(q) for q in json.loads(args.qids_json.read_text()))
        if args.preselected_slate_parquet is not None and args.preselected_slate_parquet.is_file():
            pre_slate = pl.read_parquet(args.preselected_slate_parquet).with_columns(pl.col("qid").cast(pl.Int64))
            sub_slate = pre_slate.filter(pl.col("qid").is_in(keep_q))
            sub_slots = sub_slate
        else:
            slots_path = collect_slot_fill(args.writer_work, args.work / "slot_fill.parquet")
            sub_slots = pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64)).filter(
                pl.col("qid").is_in(keep_q)
            )
            sub_slate = None
        pack_q = pl.read_parquet(args.packed_queries_parquet)
        summary = _run_single_shard(
            slots_df=sub_slots,
            preselected_slate=sub_slate,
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
            skip_allocation=bool(args.shard_only),
            ortho_package_v7=args.ortho_package_v7,
            ortho_e2e_ckpt=args.ortho_e2e_ckpt,
            ortho_tc_ckpt=args.ortho_tc_ckpt,
            ortho_tcv2_ckpt=args.ortho_tcv2_ckpt,
            ortho_fwd5_ckpt=args.ortho_fwd5_ckpt,
            ortho_fwd45_ckpt=args.ortho_fwd45_ckpt,
            v11_pl_config=args.v11_pl_config,
            fwd5_ce_posteriors_in=args.fwd5_ce_posteriors_in,
            union_rag_hits_in=args.union_rag_hits_in,
            pass2_anchored_new_only=bool(args.pass2_anchored_new_only),
            rag_c1_exclude_keys=rag_c1_exclude_keys,
        )
        print(json.dumps({"shard": args.work.name, "wall_s": summary["wall_s"]}), flush=True)
        return

    slots_path = collect_slot_fill(args.writer_work, args.work / "slot_fill.parquet")
    slots_df = pl.read_parquet(slots_path).with_columns(pl.col("qid").cast(pl.Int64))

    # Attach formula metadata (and pre-writer s2 when opt-in w_s2 > 0, member_rank_col=='s2', or v11-Unify bundle enabled) from ranked.parquet
    ranked_path = args.writer_work / "ranked.parquet"
    need_formula = "formula" not in slots_df.columns
    need_s2 = (
        float(args.w_s2) > 0.0
        or str(args.member_rank_col) == "s2"
        or args.v11_unify_bundle is not None
    ) and "s2" not in slots_df.columns
    if (need_formula or need_s2) and ranked_path.is_file():
        r_lf = pl.scan_parquet(ranked_path)
        r_cols = r_lf.collect_schema().names()
        sel_exprs: list[pl.Expr] = [pl.col("qid").cast(pl.Int64), pl.col("ik14")]
        if need_formula and "formula" in r_cols:
            sel_exprs.append(pl.col("formula"))
        if need_s2:
            sc_col = "score" if "score" in r_cols else ("stage2_score" if "stage2_score" in r_cols else ("s2" if "s2" in r_cols else None))
            if sc_col is not None:
                sel_exprs.append(pl.col(sc_col).cast(pl.Float64).alias("s2"))
        if len(sel_exprs) > 2:
            r_meta = (
                r_lf.select(sel_exprs)
                .unique(["qid", "ik14"], keep="first")
                .collect(engine="streaming")
            )
            slots_df = slots_df.join(r_meta, on=["qid", "ik14"], how="left", validate="m:1")
    # Compute true molecular formula from SMILES for any rows (esp. written C3 hypotheses) lacking formula!
    if "smiles" in slots_df.columns:
        slots_df = _fill_missing_formulas_by_smiles(slots_df, workers=workers)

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

    # Pre-run select_v10_native_slate + skeleton-gated metric_keys ONCE in parent (zero duplicate RDKit across shards).
    # Pass `c1_ref_structures` so TautomerEnumerator only runs on within-query collisions & library-matching skeletons!
    c1_ref_struct_df: pl.DataFrame | None = None
    c1_ref_root = args.library_gnps if args.library_gnps is not None else args.flash_corpus_dir
    if c1_ref_root is not None and (c1_ref_root / "structures.parquet").is_file():
        c1_cols = pl.scan_parquet(c1_ref_root / "structures.parquet").collect_schema().names()
        keep_cols = [c for c in ("smiles", "key", "metric_key") if c in c1_cols]
        if keep_cols:
            c1_ref_struct_df = pl.read_parquet(c1_ref_root / "structures.parquet", columns=keep_cols)
    pre_slate, km = select_v10_native_slate(
        slots_df,
        k=cfg.top_k,
        k_member=cfg.k_member,
        k_written=cfg.k_written,
        k_edit=cfg.k_edit,
        member_rank_col=cfg.member_rank_col,
        workers=workers,
        keep_s2=(float(cfg.decision.w_s2) > 0.0),
        c1_ref_structures=c1_ref_struct_df,
    )
    # Detect visible GPUs before FormulaHead parent preprocessing
    if args.devices is not None:
        devs = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        import torch

        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        devs = [str(i) for i in range(n_gpu)] if n_gpu > 0 else ["cpu"]

    # Optional v11 Batched FormulaHead ±20ppm scoring + live Stage-A DB window rescue (ONCE in parent for exact 2-shard parity!)
    fh_tel: dict | None = None
    fh_preds: pl.DataFrame | None = None
    if args.fh_writer_ckpt is not None and args.fh_index_dir is not None:
        import torch

        fh_dev = (
            torch.device("cpu")
            if devs[0].lower() == "cpu" or not torch.cuda.is_available()
            else (torch.device(f"cuda:{devs[0]}") if devs[0].isdigit() else torch.device("cuda"))
        )
        fh_cfg = FormulaHeadV11Config(
            enabled=True,
            enable_db_rescue=not bool(args.fh_disable_db_rescue),
            rescue_top_k=int(args.fh_rescue_top_k),
            rescue_min_prob=float(args.fh_rescue_min_prob),
            max_rescue_per_query=int(args.fh_max_rescue_per_query),
            max_total_k_after_rescue=int(args.fh_max_total_k),
        )
        specgen_enabled = any(_c3_pass2_flags(args))
        pre_slate, fh_preds, km, fh_tel = run_v11_formula_head_and_rescue(
            pre_slate=pre_slate,
            slots_df=slots_df,
            pack_queries=pack_queries,
            query_store_dir=args.test_dir / "spectra_store",
            writer_v5_ckpt=args.fh_writer_ckpt,
            formula_index_dir=args.fh_index_dir,
            device=fh_dev,
            db_structures_path=args.fh_db_structures,
            inverse_ckpt=args.fh_inverse_ckpt,
            key_map=km,
            workers=workers,
            cfg=fh_cfg,
            force_fp16=not args.native_bf16,
            include_no_slate_queries=specgen_enabled,
        )

    pre_slate_path = args.work / "preselected_slate.parquet"
    pre_slate.write_parquet(pre_slate_path)

    all_qids = sorted(pre_slate["qid"].unique().to_list())
    shard_summaries: list[dict] = []
    decision_diag: dict | None = None
    if len(devs) > 1 and len(all_qids) >= len(devs):
        # Pre-populate missing fp_cache() rows (e.g. writer-generated SMILES) ONCE in parent with all CPUs
        # before spawning shards so shards never contend on fp_cache lock or cold-compile pickled.py twice!
        if cfg.orthogonal_physics.enabled and not pre_slate.is_empty():
            from casmi.inverse.fingerprint import fp_cache
            from casmi.isoformer.fp_sidecar import _count_nnz, _gather_csr

            fc_parent = fp_cache()
            uniq_pre_smi = pre_slate["smiles"].drop_nulls().unique()
            if fc_parent.found(uniq_pre_smi).height < uniq_pre_smi.len():
                fc_parent.rows(uniq_pre_smi, workers=workers)
            # Warm fp_sidecar Numba kernels (both int32 FpSidecar.gather and int64 build_fp_sidecar!)
            # into parent NUMBA_CACHE_DIR before seeding shard caches.
            _z64 = np.zeros(1, dtype=np.int64)
            for _row_dt in (np.int32, np.int64):
                _zr = np.zeros(0, dtype=_row_dt)
                _count_nnz(_zr, _z64)
                _gather_csr(
                    _zr,
                    _z64,
                    np.zeros(0, dtype=np.uint16),
                    np.zeros(0, dtype=np.uint8),
                    _z64,
                    np.zeros(0, dtype=np.uint16),
                    np.zeros(0, dtype=np.uint8),
                )

        # Batch-aligned balanced sharding + parent-side global_sd combination => 100% bit-identical to 1-GPU
        shards = _build_balanced_shards(pre_slate, len(devs), batch_queries=cfg.batch_queries)
        procs: list[tuple[str, Path, subprocess.Popen]] = []
        sub_workers = max(1, workers // len(devs))
        parent_numba_dir = Path(os.environ["NUMBA_CACHE_DIR"])
        import shutil

        for idx, (dev, q_shard) in enumerate(zip(devs, shards, strict=True)):
            sh_dir = args.work / f"shard_{idx}"
            sh_dir.mkdir(parents=True, exist_ok=True)
            shard_numba = sh_dir / "numba"
            if parent_numba_dir.is_dir() and any(parent_numba_dir.iterdir()):
                shutil.copytree(parent_numba_dir, shard_numba, dirs_exist_ok=True)
            else:
                shard_numba.mkdir(parents=True, exist_ok=True)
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
                "--c1-min-prob", str(args.c1_min_prob),
                "--quarantine" if args.quarantine else "--no-quarantine",
                "--sample", str(args.sample),
                "--work", str(sh_dir),
                "--workers", str(sub_workers),
                "--top-k", str(args.top_k),
                "--k-member", str(args.k_member),
                "--k-written", str(args.k_written),
                "--k-edit", str(args.k_edit),
                "--member-rank-col", str(args.member_rank_col),
                "--chunk-k", str(args.chunk_k),
                "--batch-queries", str(args.batch_queries),
                "--max-scans", str(args.max_scans),
                "--qids-json", str(q_json),
                "--preselected-slate-parquet", str(pre_slate_path),
                "--packed-spectra-dir", str(spectra_dir),
                "--packed-queries-parquet", str(pack_q_path),
                "--w-s2", str(args.w_s2),
                "--shard-only",
            ]
            if args.specembed_ckpt is not None:
                cmd.extend(["--specembed-ckpt", str(args.specembed_ckpt)])
            if args.specembed_index is not None:
                cmd.extend(["--specembed-index", str(args.specembed_index)])
            if args.c1_se_inject:
                cmd.extend(
                    [
                        "--c1-se-inject",
                        "--c1-se-max-inject", str(args.c1_se_max_inject),
                        "--c1-se-min-cos", str(args.c1_se_min_cos),
                    ]
                )
            if args.rag_c1_exclude_keys_json is not None:
                cmd.extend(["--rag-c1-exclude-keys-json", str(args.rag_c1_exclude_keys_json)])
            if args.flash_corpus_dir is not None:
                cmd.extend(["--flash-corpus-dir", str(args.flash_corpus_dir)])
            if args.native_bf16:
                cmd.append("--native-bf16")
            if args.rag_delta_cap is not None:
                cmd.extend(["--rag-delta-cap", str(args.rag_delta_cap)])
            if ortho_enabled_any:
                cmd.extend(
                    [
                        "--ortho-w-e2e", str(args.ortho_w_e2e),
                        "--ortho-w-tc", str(args.ortho_w_tc),
                        "--ortho-w-tcv2", str(args.ortho_w_tcv2),
                        "--ortho-w-fwd40", str(args.ortho_w_fwd40),
                        "--ortho-w-fwd45", str(args.ortho_w_fwd45),
                        "--ortho-alpha-bilat", str(args.ortho_alpha_bilat),
                        "--ortho-e2e-tta-mode", str(args.ortho_e2e_tta_mode),
                        "--ortho-e2e-max-candidates", str(args.ortho_e2e_max_candidates),
                        "--consensus-mode", str(args.consensus_mode),
                        "--v11-pl-weight", str(args.v11_pl_weight),
                    ]
                )
                if args.ortho_package_v7 is not None:
                    cmd.extend(["--ortho-package-v7", str(args.ortho_package_v7)])
                if args.ortho_e2e_ckpt is not None:
                    cmd.extend(["--ortho-e2e-ckpt", str(args.ortho_e2e_ckpt)])
                if args.ortho_tc_ckpt is not None:
                    cmd.extend(["--ortho-tc-ckpt", str(args.ortho_tc_ckpt)])
                if args.ortho_tc_use_rag:
                    cmd.append("--ortho-tc-use-rag")
                if args.ortho_tc_no_tta:
                    cmd.append("--ortho-tc-no-tta")
                if args.ortho_tcv2_ckpt is not None:
                    cmd.extend(["--ortho-tcv2-ckpt", str(args.ortho_tcv2_ckpt)])
                if args.ortho_tcv2_tta:
                    cmd.append("--ortho-tcv2-tta")
                if args.ortho_fwd5_ckpt is not None:
                    cmd.extend(["--ortho-fwd5-ckpt", str(args.ortho_fwd5_ckpt)])
                if args.ortho_fwd5_latent_ce:
                    cmd.append("--ortho-fwd5-latent-ce")
                if args.ortho_fwd45_ckpt is not None:
                    cmd.extend(["--ortho-fwd45-ckpt", str(args.ortho_fwd45_ckpt)])
                if args.v11_pl_config is not None:
                    cmd.extend(["--v11-pl-config", str(args.v11_pl_config)])
            cmd.extend(["--w-fh", str(args.w_fh), "--w-fh-hm", str(args.w_fh_hm)])
            cuda_vis = "" if dev.lower() == "cpu" else dev
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": cuda_vis,
                "NUMBA_CACHE_DIR": str(shard_numba),
                "NUMBA_NUM_THREADS": str(sub_workers),
                "OMP_NUM_THREADS": str(sub_workers),
            }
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
        top25, decision_diag = _merge_shards_and_allocate(
            [sh_dir for _, sh_dir, _ in procs],
            len(ckpt_paths),
            cfg=cfg,
            key_map=km,
            out_serve_dir=args.work / "serve",
            workers=workers,
            v11_pl_config=args.v11_pl_config,
            ckpt_paths=ckpt_paths,
        )
    else:
        summary = _run_single_shard(
            slots_df=slots_df,
            preselected_slate=pre_slate,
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
            skip_allocation=False,
            device_str=devs[0] if devs else None,
            ortho_package_v7=args.ortho_package_v7,
            ortho_e2e_ckpt=args.ortho_e2e_ckpt,
            ortho_tc_ckpt=args.ortho_tc_ckpt,
            ortho_tcv2_ckpt=args.ortho_tcv2_ckpt,
            ortho_fwd5_ckpt=args.ortho_fwd5_ckpt,
            ortho_fwd45_ckpt=args.ortho_fwd45_ckpt,
            v11_pl_config=args.v11_pl_config,
            rag_c1_exclude_keys=rag_c1_exclude_keys,
        )
        shard_summaries.append(summary)
        decision_diag = summary.get("decision")
        top25 = pl.read_parquet(args.work / "serve/top25.parquet")

    # Optional v12/v13 Pass-1-anchored C3-gated Pass-2 writing (SpecGen v4 / IsoRefine v2 / Modular NP v2; default OFF!)
    specgen_tel: dict | None = None
    if any(_c3_pass2_flags(args)):
        pass1_scored = pl.read_parquet(args.work / "serve/scored_slate.parquet")
        pass1_scored.write_parquet(args.work / "serve/pass1_scored_slate.parquet")
        merged_scored, slots_df, km, specgen_tel = _run_specgen_v4_c3_pass2(
            pass1_scored=pass1_scored,
            pre_slate=pre_slate,
            slots_df=slots_df,
            fh_preds=fh_preds,
            pack_queries=pack_queries,
            query_store_dir=args.test_dir / "spectra_store",
            spectra_dir=spectra_dir,
            pack_q_path=pack_q_path,
            devs=devs,
            args=args,
            ckpt_paths=ckpt_paths,
            cfg=cfg,
            ortho_enabled_any=ortho_enabled_any,
            km=km,
            workers=workers,
            rag_c1_exclude_keys=rag_c1_exclude_keys,
        )
        merged_scored.write_parquet(args.work / "serve/scored_slate.parquet")
        if args.v11_unify_bundle is None:
            from casmi.v10_native.specgen_serve import recompute_consensus_for_specgen_affected_queries

            merged_scored, cons_tel = recompute_consensus_for_specgen_affected_queries(
                pass1_scored,
                merged_scored,
                cfg.orthogonal_physics,
                v11_pl_config=args.v11_pl_config,
            )
            final_scores, top25, km, sg_dec_diag = allocate_v10_native_slots(
                merged_scored,
                params=cfg.decision,
                top_slots=cfg.top_slots,
                key_map=km,
                workers=workers,
                preserve_specuni_cross_channel=cfg.orthogonal_physics.preserve_specuni_cross_channel,
            )
            if cons_tel is not None:
                sg_dec_diag = {**sg_dec_diag, "consensus": cons_tel}
            merged_scored = merged_scored.with_columns(pl.Series("v10_score", final_scores))
            merged_scored.write_parquet(args.work / "serve/scored_slate.parquet")
            merged_scored.select("qid", "ik14", "smiles", pl.col("v10_score").alias("score")).write_parquet(
                args.work / "serve/answers.parquet"
            )
            top25.write_parquet(args.work / "serve/top25.parquet")
            decision_diag = sg_dec_diag

    # Optional v12 IsoDiff-v2 Top-8 same-formula finalist arbitration (reuses localized Forward-v5 & spectra_store!)
    isodiff_tel: dict | None = None
    bundle_format_used: str | None = None
    if args.isodiff_v2_ckpt is not None:
        from casmi.spectra import SpectrumStore
        from casmi.v8_unify.common_key import (
            CommonKeyBundle,
            dedupe_to_common_keys,
            extract_query_meta_from_store,
            is_common_key_bundle_path,
            select_top_k_same_formula_finalists,
        )
        from casmi.v8_unify.decision import prepare_slot_fill_with_scored_slate

        if args.v11_unify_bundle is not None and is_common_key_bundle_path(args.v11_unify_bundle):
            _ck_iso_check = CommonKeyBundle.load(args.v11_unify_bundle)
            _iso_cfg = _ck_iso_check.isodiff_arbitration
            if _iso_cfg is None or not _iso_cfg.enabled:
                raise ValueError(
                    f"--isodiff-v2-ckpt={args.isodiff_v2_ckpt} was provided but bundle {args.v11_unify_bundle} "
                    "does not enable isodiff_arbitration (refusing wasted GPU inference)"
                )
            if int(_iso_cfg.top_k) != int(args.isodiff_v2_top_k):
                raise ValueError(
                    f"--isodiff-v2-top-k={args.isodiff_v2_top_k} != bundle isodiff_arbitration.top_k={_iso_cfg.top_k}"
                )

        t_iso0 = time.monotonic()
        scored_slate_cur = pl.read_parquet(args.work / "serve/scored_slate.parquet")
        iso_top_k = int(args.isodiff_v2_top_k)

        # Select exact Top-8 same-formula finalists using the active ranker's pre-IsoDiff scores
        if args.v11_unify_bundle is not None and is_common_key_bundle_path(args.v11_unify_bundle):
            from casmi.absent import slotfill

            ck_pre = CommonKeyBundle.load(args.v11_unify_bundle)
            sf_w_pre = slotfill.Weights.load(args.slot_fill_weights)
            work_pre, km, _, _, _ = prepare_slot_fill_with_scored_slate(
                slots_df,
                scored_slate_cur,
                pure_physics=ck_pre.pure_physics,
                key_map=km,
                workers=workers,
                strict_required_engines=True,
                context="v12-isodiff-top8-select",
            )
            common_pre, km = dedupe_to_common_keys(work_pre, key_map=km, workers=workers)
            active_qids_pre = common_pre["qid"].unique().to_list()
            qmeta_pre = extract_query_meta_from_store(
                pack_queries.filter(pl.col("qid").is_in(active_qids_pre)),
                SpectrumStore(args.test_dir / "spectra_store"),
            )
            base_lp, _, _ = ck_pre.common_key_posterior.score(
                common_pre, ck_pre.arm1_within_formula, sf_w_pre, ck_pre.novelty_model, query_meta=qmeta_pre
            )
            top8_df = select_top_k_same_formula_finalists(common_pre, base_lp, top_roster=25, top_k=iso_top_k)
        else:
            sc_base = (
                scored_slate_cur["v10_score"].to_numpy()
                if "v10_score" in scored_slate_cur.columns
                else np.zeros(scored_slate_cur.height, dtype=np.float64)
            )
            top8_df = select_top_k_same_formula_finalists(scored_slate_cur, sc_base, top_roster=25, top_k=iso_top_k)

        iso_work = args.work / "isodiff_v2"
        iso_work.mkdir(parents=True, exist_ok=True)
        top8_qids = sorted(int(q) for q in top8_df["qid"].unique().to_list()) if not top8_df.is_empty() else []
        if len(devs) > 1 and len(top8_qids) >= len(devs):
            iso_shards: list[list[int]] = [[] for _ in range(len(devs))]
            for qi_idx, qv in enumerate(top8_qids):
                iso_shards[qi_idx % len(devs)].append(qv)
            iso_procs: list[tuple[str, Path, Path, subprocess.Popen]] = []
            sub_workers = max(1, workers // len(devs))
            for idx, (dev, q_sh) in enumerate(zip(devs, iso_shards, strict=True)):
                sh_dir = iso_work / f"shard_{idx}"
                sh_dir.mkdir(parents=True, exist_ok=True)
                in_p = sh_dir / "top8_in.parquet"
                out_p = sh_dir / "top8_out.parquet"
                top8_df.filter(pl.col("qid").is_in(q_sh)).write_parquet(in_p)
                icmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--writer-work", str(args.writer_work),
                    "--test-dir", str(args.test_dir),
                    "--library-gnps", str(args.library_gnps),
                    "--specuni-ckpt", ",".join(str(p) for p in ckpt_paths),
                    "--c1-ckpt", str(args.c1_ckpt),
                    "--sample", str(args.sample),
                    "--work", str(sh_dir),
                    "--workers", str(sub_workers),
                    "--max-scans", str(args.max_scans),
                    "--ortho-fwd5-ckpt", str(args.ortho_fwd5_ckpt),
                    "--isodiff-v2-ckpt", str(args.isodiff_v2_ckpt),
                    "--isodiff-v2-top-k", str(iso_top_k),
                    "--packed-queries-parquet", str(pack_q_path),
                    "--isodiff-shard-top8-parquet", str(in_p),
                    "--isodiff-shard-out-parquet", str(out_p),
                ]
                if args.native_bf16:
                    icmd.append("--native-bf16")
                cuda_vis = "" if dev.lower() == "cpu" else dev
                ienv = {**os.environ, "CUDA_VISIBLE_DEVICES": cuda_vis, "OMP_NUM_THREADS": str(sub_workers)}
                iso_procs.append((dev, sh_dir, out_p, subprocess.Popen(icmd, env=ienv)))
            iso_failed = []
            iso_parts: list[pl.DataFrame] = []
            sh_tels: list[dict] = []
            for dev, sh_dir, out_p, proc in iso_procs:
                rc = proc.wait()
                if rc != 0:
                    iso_failed.append((dev, rc))
                else:
                    iso_parts.append(pl.read_parquet(out_p))
                    sh_tels.append(json.loads((sh_dir / "isodiff_shard_receipt.json").read_text()))
            if iso_failed:
                raise RuntimeError(f"IsoDiff-v2 GPU shard(s) failed: {iso_failed}")
            iso_scored = pl.concat(iso_parts, how="vertical_relaxed") if iso_parts else pl.DataFrame()
            isodiff_tel = {
                "enabled": True,
                "ckpt": str(args.isodiff_v2_ckpt),
                "top_k": iso_top_k,
                "bags_scored": sum(int(d.get("bags_scored", 0)) for d in sh_tels),
                "rows_scored": sum(int(d.get("rows_scored", 0)) for d in sh_tels),
                "nan_count": sum(int(d.get("nan_count", 0)) for d in sh_tels),
                "peak_vram_gib": max((float(d.get("peak_vram_gib", 0.0)) for d in sh_tels), default=0.0),
                "mean_gate": round(
                    float(iso_scored["iso_gate"].mean()) if (not iso_scored.is_empty() and "iso_gate" in iso_scored.columns) else 0.0,
                    4,
                ),
                "wall_s": round(time.monotonic() - t_iso0, 2),
                "shards": sh_tels,
            }
        else:
            import torch

            from casmi.isodiff_v2.infer import score_isodiff_v2_top8_live

            iso_dev = (
                torch.device("cpu")
                if devs[0].lower() == "cpu" or not torch.cuda.is_available()
                else (torch.device(f"cuda:{devs[0]}") if devs[0].isdigit() else torch.device("cuda"))
            )
            iso_scored, isodiff_tel = score_isodiff_v2_top8_live(
                top8_df,
                pack_queries,
                args.test_dir / "spectra_store",
                args.isodiff_v2_ckpt,
                args.ortho_fwd5_ckpt,
                iso_dev,
                iso_work,
                workers=workers,
                max_scans=int(args.max_scans),
                max_width=iso_top_k,
                force_fp16=not bool(args.native_bf16),
            )
            isodiff_tel["top_k"] = iso_top_k
            isodiff_tel["wall_s"] = round(time.monotonic() - t_iso0, 2)

        # Attach iso_delta, iso_gate, iso_score, iso_bilat cleanly onto scored_slate (and slots_df for non-slate Top-8 rows!)
        if not iso_scored.is_empty():
            iso_join_tbl = (
                iso_scored.select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("metric_key").cast(pl.String),
                    pl.col("iso_delta").cast(pl.Float64),
                    pl.col("iso_gate").cast(pl.Float64),
                    pl.col("iso_score").cast(pl.Float64),
                    pl.col("iso_bilat").cast(pl.Float64),
                )
                .group_by(["qid", "metric_key"])
                .agg(
                    pl.col("iso_delta").mean(),
                    pl.col("iso_gate").mean(),
                    pl.col("iso_score").mean(),
                    pl.col("iso_bilat").mean(),
                )
            )
            drop_iso = [c for c in ("iso_delta", "iso_gate", "iso_score", "iso_bilat") if c in scored_slate_cur.columns]
            if drop_iso:
                scored_slate_cur = scored_slate_cur.drop(drop_iso)
            if "smiles" in scored_slate_cur.columns:
                # Ensure scored_slate_cur carries exact RDKit metric_key (replacing any ~hash placeholders from merge)
                # so IsoDiff-v2's exact-metric_key rows join 100% cleanly!
                miss_sm = [
                    str(s)
                    for s in scored_slate_cur["smiles"].drop_nulls().unique().to_list()
                    if isinstance(s, str) and s and s not in km
                ]
                if miss_sm:
                    from casmi.chem import metric_keys as chem_metric_keys

                    for sm_v, mk_v in zip(miss_sm, chem_metric_keys(miss_sm, workers=workers), strict=True):
                        if isinstance(mk_v, str) and mk_v:
                            km[sm_v] = mk_v
                mk_fallback = (
                    pl.col("metric_key").cast(pl.String)
                    if "metric_key" in scored_slate_cur.columns
                    else pl.col("ik14").cast(pl.String)
                )
                scored_slate_cur = (
                    scored_slate_cur.with_columns(pl.col("smiles").replace_strict(km, default="").alias("__tmp_mk"))
                    .with_columns(
                        pl.when((pl.col("__tmp_mk").str.len_bytes() > 0) & (~pl.col("__tmp_mk").str.starts_with("~")))
                        .then(pl.col("__tmp_mk"))
                        .otherwise(mk_fallback)
                        .alias("metric_key")
                    )
                    .drop("__tmp_mk")
                    .join(iso_join_tbl, on=["qid", "metric_key"], how="left", maintain_order="left")
                )
            elif "metric_key" in scored_slate_cur.columns:
                scored_slate_cur = scored_slate_cur.join(iso_join_tbl, on=["qid", "metric_key"], how="left", maintain_order="left")
            else:
                scored_slate_cur = scored_slate_cur.join(
                    iso_join_tbl.rename({"metric_key": "ik14"}), on=["qid", "ik14"], how="left", maintain_order="left"
                )
            scored_slate_cur.write_parquet(args.work / "serve/scored_slate.parquet")
            # Also carry iso_* directly onto any Top-8 rows in slots_df that weren't in K=96 scored_slate
            iso_top8_on_slots = top8_df.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String)).join(
                iso_join_tbl, on=["qid", "metric_key"], how="inner"
            )
            if not iso_top8_on_slots.is_empty():
                if "smiles" in slots_df.columns:
                    mk_fb_s = (
                        pl.col("metric_key").cast(pl.String)
                        if "metric_key" in slots_df.columns
                        else pl.col("ik14").cast(pl.String)
                    )
                    slots_df = (
                        slots_df.with_columns(pl.col("smiles").replace_strict(km, default="").alias("__tmp_mk"))
                        .with_columns(
                            pl.when((pl.col("__tmp_mk").str.len_bytes() > 0) & (~pl.col("__tmp_mk").str.starts_with("~")))
                            .then(pl.col("__tmp_mk"))
                            .otherwise(mk_fb_s)
                            .alias("metric_key")
                        )
                        .drop("__tmp_mk")
                    )
                if "metric_key" in slots_df.columns:
                    drop_iso_s = [c for c in ("iso_delta", "iso_gate", "iso_score", "iso_bilat") if c in slots_df.columns]
                    if drop_iso_s:
                        slots_df = slots_df.drop(drop_iso_s)
                    slots_df = slots_df.join(iso_join_tbl, on=["qid", "metric_key"], how="left", maintain_order="left")

    # Optional v12-CommonKey / v12-Grand OR v11-Unify full-slot_fill issuance (100% backward compatible!)
    if args.v11_unify_bundle is not None:
        from casmi.absent import slotfill
        from casmi.v8_unify.common_key import (
            CommonKeyBundle,
            extract_query_meta_from_store,
            is_common_key_bundle_path,
            score_common_key_on_slot_fill,
        )

        if args.slot_fill_weights is None:
            raise ValueError("--slot-fill-weights is required when --v11-unify-bundle is set")
        sf_weights = slotfill.Weights.load(args.slot_fill_weights)
        scored_slate_full = pl.read_parquet(args.work / "serve/scored_slate.parquet")
        if is_common_key_bundle_path(args.v11_unify_bundle):
            from casmi.spectra import SpectrumStore

            bundle_format_used = "v12_common_key_v1"
            ck_bundle = CommonKeyBundle.load(args.v11_unify_bundle)
            active_qids_ck = sorted(
                set(int(q) for q in slots_df["qid"].unique().to_list())
                | set(int(q) for q in scored_slate_full["qid"].unique().to_list())
            )
            qmeta_live = extract_query_meta_from_store(
                pack_queries.filter(pl.col("qid").is_in(active_qids_ck)),
                SpectrumStore(args.test_dir / "spectra_store"),
            )
            top25, _, _, ck_diag, km = score_common_key_on_slot_fill(
                slots_df,
                scored_slate_full,
                ck_bundle,
                sf_weights,
                query_meta=qmeta_live,
                key_map=km,
                k=cfg.top_slots,
                workers=workers,
                strict_required_engines=True,
            )
            if int(ck_diag.get("dup_metric_key_qids", 0)) != 0 or int(ck_diag.get("nan_count", 0)) != 0:
                raise RuntimeError(f"v12-CommonKey failed post-score invariants: {ck_diag}")
            top25.write_parquet(args.work / "serve/top25.parquet")
            decision_diag = {"v12_common_key": ck_diag, "v10_base": decision_diag}
        else:
            from casmi.v8_unify.decision import load_bundle, score_v11_unify_on_slot_fill

            bundle_format_used = "v11_unify_v1"
            v11_bundle = load_bundle(args.v11_unify_bundle)
            top25, _, v11_diag = score_v11_unify_on_slot_fill(
                slots_df,
                scored_slate_full,
                v11_bundle,
                sf_weights,
                key_map=km,
                k=cfg.top_slots,
                workers=workers,
            )
            top25.write_parquet(args.work / "serve/top25.parquet")
            decision_diag = {"v11_unify": v11_diag, "v10_base": decision_diag}

    out_dir = args.work / "out"
    out_csv = out_dir / "submission.csv"
    write_stats = write_submission_from_top25(
        top25,
        args.test_dir / "queries.parquet",
        args.sample,
        out_csv,
        fallback_csv=args.fallback_csv,
        workers=workers,
        commit_subset_queries=int(args.commit_subset_queries),
    )
    sub_info = verify_submission_csv(out_csv, args.sample, workers=workers)

    commit_subset_info = (
        {
            "active": True,
            "requested_molecules": int(args.commit_subset_queries),
            "live_queries": int(write_stats["live_queries"]),
            "pad_rows": int(write_stats["commit_subset_pad_rows"]),
        }
        if int(args.commit_subset_queries) > 0
        else {"active": False, "requested_molecules": 0, "live_queries": int(write_stats["total_rows"]), "pad_rows": 0}
    )

    stage_receipt = {
        "format": "casmi-v10-stage-v1",
        "zero_lgbm": float(cfg.decision.w_s2) == 0.0 and args.v11_unify_bundle is None,
        "w_s2": float(cfg.decision.w_s2),
        "v11_unify_bundle": str(args.v11_unify_bundle) if args.v11_unify_bundle is not None else None,
        "bundle_format": bundle_format_used,
        "zero_legacy_engines": not cfg.orthogonal_physics.enabled,
        "orthogonal_physics": cfg.orthogonal_physics.to_dict(),
        "formula_head": fh_tel,
        "specgen_v4": specgen_tel,
        "isodiff_v2": isodiff_tel,
        "commit_subset": commit_subset_info,
        "devices": devs,
        "write_stats": write_stats,
        "decision": decision_diag,
        "submission": sub_info,
        "shards": shard_summaries,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    receipt.write(args.work / "v10_stage_receipt.json", stage_receipt)
    print(json.dumps(stage_receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
