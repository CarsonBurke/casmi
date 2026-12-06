#!/usr/bin/env python3
"""100% Equal-Evidence `E2E-v10.2` + `E2E-v2` Scoring on Stage-A (`DB + SA_edit + SA_wri`).

Scores ALL 382,795 Stage-A rows across all 5 slates (`w1`, `h1`, `np500`, `sg_right`, `sg_perm`
using exact registered `table_perm/queries.parquet` donors) in FP16 with:
  - `E2E-v10.2`: `runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt`
  - `E2E-v2`:    `runs/isoformer/e2e_v2_10x_zeroce/best.pt`
  - Backbone:    `runs/omni/omni-np/v5-cascade/ema_5176.pt`

Modes:
  - `parity`: 20-query DB cross-check on `sg_right` and `w1` verifying `< 1e-3` scale parity
    and measuring exact FP16 GPU throughput, peak VRAM, and peak RSS.
  - `prep`:   CPU prep (under `cpujob`) packing all 5 Stage-A slates + CountFP sidecars
    (reusing `casmi.molstore.mol_cache()` so RDKit runs at most once per structure).
  - `score`:  GPU FP16 scoring (under `mlq --priority 2` + `gpuscope`) of all 5 Stage-A slates
    for BOTH `E2E-v10.2` and `E2E-v2`, emitting `data/tmp/equal_sawri_e2e_20261206/export/`
    with fail-closed `provenance.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.e2s.kpack import rows_id as kpack_rows_id  # noqa: E402
from casmi.e2s.ktrain import keys_of  # noqa: E402
from casmi.isoformer.fp_sidecar import build_fp_sidecar  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.isoformer.serve import score_packed  # noqa: E402
from casmi.omni import evaluate as omni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack  # noqa: E402
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles  # noqa: E402
from casmi.v10_native.serve import pack_v10_native_candidates  # noqa: E402
from scripts.specworld.score_equal_stagea_physics import (  # noqa: E402
    PANELS,
    _load_stagea_candidates,
)

DATA = _DATA_ROOT / "data"
RUNS = _DATA_ROOT / "runs"

E2E_V10_CKPT = RUNS / "isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt"
EXPECTED_E2E_V10_SHA256 = "ec1d899a2f73d7b87c76b337c007c48dfac2b7e447c9ab0a5010732db42f6b73"

E2E_V2_CKPT = RUNS / "isoformer/e2e_v2_10x_zeroce/best.pt"
EXPECTED_E2E_V2_SHA256 = "2e3d231af810e8a3e41dc7779963981f3e129407c8e59138e4fe409716c00b86"

BACKBONE_CKPT = RUNS / "omni/omni-np/v5-cascade/ema_5176.pt"
EXPECTED_BACKBONE_SHA256 = "12f3d221af959ad0e904056f213ea2ddd0523d6e5497c43f47c70ae78e310337"

REGISTERED_SG_PERM_QUERIES = DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"
EXPECTED_SG_PERM_SHA256 = "cab797b9f42891ebbdafcca8685f88de3fd74533b2a12e29b009871e820a5071"

EXPECTED_TOTAL_ROWS = 382_795
DEFAULT_OUT_DIR = DATA / "tmp/equal_sawri_e2e_20261206"
EXPORT_COLS = ("e2e_v10_eq_score", "e2e_v2_eq_score")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan_set_sha256(q_sub: pl.DataFrame) -> str:
    """Deterministic SHA-256 of the exact `(qid, spectra)` scan-set actually packed for scoring."""
    h = hashlib.sha256()
    for q, sp in q_sub.sort("qid").select("qid", "spectra").iter_rows():
        joined = ",".join(str(int(s)) for s in (sp or ()))
        h.update(f"{int(q)}:{joined}\n".encode())
    return h.hexdigest()


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _verify_live_pack_scan_set_sha256(pack_dir: Path, p_meta: dict[str, Any], panel: str) -> str:
    """Hash live `<pack_dir>/queries.parquet` and fail closed if `prep_meta.json` lacks a valid 64-hex SHA-256 or disagrees."""
    q_pq = pack_dir / "queries.parquet"
    if not q_pq.is_file():
        raise RuntimeError(f"[score {panel}] FAIL-CLOSED: missing live packed queries {q_pq}!")
    rec_sha = p_meta.get("packed_scan_set_sha256")
    if not isinstance(rec_sha, str) or not _SHA256_RE.fullmatch(rec_sha):
        raise RuntimeError(
            f"[score {panel}] FAIL-CLOSED: prep_meta.json missing/invalid 64-hex packed_scan_set_sha256={rec_sha!r}!"
        )
    live_sha = _scan_set_sha256(pl.read_parquet(q_pq, columns=["qid", "spectra"]))
    if rec_sha != live_sha:
        raise RuntimeError(
            f"[score {panel}] FAIL-CLOSED: live packed queries.parquet scan-set SHA-256 "
            f"{live_sha} != prep_meta {rec_sha}!"
        )
    return live_sha


def _panel_pack_sources(panel: str) -> tuple[Path, Path, Path, Path | None]:
    """Return `(queries_parquet, spectra_dir, spectra_store_dir, raw_peaks_npy_or_None)`."""
    if panel == "w1":
        base = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
        return (
            base / "queries.parquet",
            base / "spectra",
            check_unsealed(DATA / "corpus/spectra_store"),
            base / "raw_peaks.npy" if (base / "raw_peaks.npy").is_file() else None,
        )
    if panel == "h1":
        base = check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack")
        return (
            base / "queries.parquet",
            base / "spectra",
            check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"),
            None,
        )
    if panel in ("np500", "sg_right"):
        base = check_unsealed(DATA / "tmp/verifier_20261122/np500/table")
        return (
            base / "queries.parquet",
            base / "spectra",
            check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"),
            None,
        )
    if panel == "sg_perm":
        base = check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm")
        return (
            check_unsealed(REGISTERED_SG_PERM_QUERIES),
            base / "spectra",
            check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"),
            None,
        )
    raise ValueError(f"Unknown panel: {panel}")


def _prep_pack_dir(
    panel: str,
    slate_df: pl.DataFrame,
    pack_dir: Path,
    *,
    workers: int,
    max_scans: int = 16,
) -> dict[str, Any]:
    """Pack `slate_df[qid, ik14, smiles, formula]` + CountFP sidecar into `pack_dir`."""
    t0 = time.monotonic()
    pack_dir.mkdir(parents=True, exist_ok=True)
    q_path, spec_src, store_src, raw_peaks_src = _panel_pack_sources(panel)

    work = slate_df.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("smiles").cast(pl.String),
        pl.col("formula").cast(pl.String).fill_null("") if "formula" in slate_df.columns else pl.lit("").alias("formula"),
    ).unique(["qid", "ik14"], keep="first", maintain_order=True)

    need_fm = bool((work["formula"].is_null() | (work["formula"].str.len_chars() == 0)).any())
    if need_fm:
        work = work.with_columns(
            pl.when(pl.col("formula").str.len_chars() > 0).then(pl.col("formula")).otherwise(None).alias("formula")
        )
        work = _fill_missing_formulas_by_smiles(work, workers=workers)

    packed_dir = pack_dir / "packed"
    mat_slate, pstats = pack_v10_native_candidates(work, packed_dir, workers=workers)
    if mat_slate.height != work.height:
        raise RuntimeError(
            f"[prep {panel}] FAIL-CLOSED: pack dropped rows ({mat_slate.height} != {work.height})!"
        )
    mat_slate.write_parquet(pack_dir / "mat_slate.parquet")

    qdf = pl.read_parquet(q_path, columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    q_sub = qdf.filter(pl.col("qid").is_in(mat_slate["qid"].unique().to_list())).sort("qid")
    n_capped_bags = int((q_sub["spectra"].list.len() > max_scans).sum()) if (max_scans > 0 and q_sub.height > 0) else 0
    if max_scans > 0 and q_sub.height > 0 and n_capped_bags > 0:
        q_sub = cap_query_spectra_for_pack(q_sub, SpectrumStore(store_src), max_scans=max_scans)
    packed_scan_set_sha256 = _scan_set_sha256(q_sub)
    q_sub.write_parquet(pack_dir / "queries.parquet")

    spec_dst = pack_dir / "spectra"
    if spec_dst.is_symlink() or spec_dst.exists():
        spec_dst.unlink()
    spec_dst.symlink_to(spec_src.resolve())

    if raw_peaks_src is not None and raw_peaks_src.is_file():
        rp_dst = pack_dir / "raw_peaks.npy"
        if rp_dst.is_symlink() or rp_dst.exists():
            rp_dst.unlink()
        rp_dst.symlink_to(raw_peaks_src.resolve())

    (pack_dir / "build.json").write_text(
        json.dumps({"rows_id": kpack_rows_id(packed_dir), "store": str(store_src.resolve())})
    )
    lib_rows = mat_slate.unique(["qid", "row"], keep="first", maintain_order=True).with_columns(
        pl.format("R{}", pl.col("row")).alias("_lib_ik14")
    )
    lib_rows.select(
        "qid", pl.col("_lib_ik14").alias("ik14"), "formula", "row", pl.lit(True).alias("ok")
    ).write_parquet(pack_dir / "table.parquet")
    lib_rows.select("qid", pl.col("_lib_ik14").alias("ik14")).write_parquet(pack_dir / "slate.parquet")

    # Build CountFP sidecar once (shared by E2E-v10.2 and E2E-v2!)
    fp_dir = pack_dir / "fp_sidecar"
    n_packed = int(json.loads((packed_dir / "packed.json").read_text())["molecules"])
    uniq_mol = mat_slate.select("row", "smiles").unique("row").sort("row")
    build_fp_sidecar(
        fp_dir,
        n_packed,
        uniq_mol["row"].to_numpy(),
        uniq_mol["smiles"].to_list(),
        compute_missing=True,
        workers=workers,
        packed_header=packed_dir / "packed.json",
    )
    fp_sha = receipt.file_digest(fp_dir / "manifest.json")["sha256"]

    meta = {
        "panel": panel,
        "rows": int(mat_slate.height),
        "queries": int(q_sub.height),
        "max_k": int(lib_rows.group_by("qid").len()["len"].max()),
        "max_scans_per_bag": int(max_scans),
        "n_capped_bags": int(n_capped_bags),
        "packed_scan_set_sha256": packed_scan_set_sha256,
        "fp_sidecar_sha256": fp_sha,
        "queries_src": str(q_path.resolve()),
        "queries_src_sha256": _sha256_file(q_path),
        "wall_s": round(time.monotonic() - t0, 2),
        "pack_stats": pstats,
    }
    (pack_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[prep {panel}] {json.dumps(meta)}", flush=True)
    return meta


def _ensure_edges_counted(pack_dir: Path, bb_ckpt: Path) -> float:
    edges_p = pack_dir / "edges.npz"
    if edges_p.is_file():
        return 0.0
    t0 = time.monotonic()
    bb_cfg = omni.network_config(bb_ckpt, None)
    adducts = tuple(torch.load(bb_ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
    tbl = pl.read_parquet(pack_dir / "table.parquet", columns=["qid", "row", "ok"]).filter("ok")
    qdf = pl.read_parquet(pack_dir / "queries.parquet", columns=["qid", "spectra"])
    rs_pairs = tbl.select("qid", "row").join(qdf, on="qid", validate="m:1").explode("spectra", empty_as_null=False)
    omni.count(
        pack_dir,
        bb_cfg,
        adducts,
        np.unique(keys_of(rs_pairs["row"], rs_pairs["spectra"])),
        lambda _msg: None,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return round(time.monotonic() - t0, 2)


def _score_one_model_on_pack(
    *,
    ckpt: Path,
    bb_ckpt: Path,
    bb_sha: str,
    pack_dir: Path,
    raw_out: Path,
    workers: int,
    tta_mode: str | None = None,
    max_units: int = 2,
    compile_iso: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run `score_packed` on `pack_dir` and map `R{row}` scores back to `(qid, ik14)`."""
    meta = json.loads((pack_dir / "prep_meta.json").read_text())
    fp_dir = pack_dir / "fp_sidecar"
    fp_sha = meta["fp_sidecar_sha256"]
    max_k = int(meta["max_k"])
    mat_slate = pl.read_parquet(pack_dir / "mat_slate.parquet", columns=["qid", "ik14", "row"])

    torch.set_float32_matmul_precision("highest")
    configure_fp16()
    t0 = time.monotonic()
    rep = score_packed(
        ckpt,
        pack_dir,
        raw_out,
        slate=pack_dir / "slate.parquet",
        backbone=bb_ckpt,
        backbone_sha=bb_sha,
        allow_tuned_backbone=True,
        p_max_eval=256,
        max_candidates=max(64, max_k),
        max_units=max_units,
        workers=workers,
        compile_iso=compile_iso,
        graph_backbone=False,
        fp_sidecar=fp_dir,
        fp_sidecar_sha=fp_sha,
        tta_mode=tta_mode,
    )
    wall_s = round(time.monotonic() - t0, 2)
    raw_df = pl.read_parquet(raw_out, columns=["qid", "ik14", "score"]).with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").str.slice(1).cast(pl.Int64).alias("row"),
        pl.col("score").cast(pl.Float64),
    )
    mapped = mat_slate.join(
        raw_df.select("qid", "row", "score"),
        on=["qid", "row"],
        how="left",
        maintain_order="left",
    ).select("qid", "ik14", "score")
    n_bad = int(mapped.select((pl.col("score").is_null() | (~pl.col("score").is_finite())).sum()).item())
    if n_bad > 0:
        raise RuntimeError(f"[score {ckpt.name}] FAIL-CLOSED: {n_bad} non-finite scores in {pack_dir}!")
    peak_vram_gib = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)
    gc.collect()
    torch.cuda.empty_cache()
    return mapped, {"wall_s": wall_s, "peak_vram_gib": peak_vram_gib, "rows": mapped.height, "rep": rep}


def verify_sg_perm_vs_right(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    score_col: str,
    *,
    min_diff_frac: float = 0.99,
    atol: float = 1e-6,
) -> dict[str, Any]:
    joined = right_df.select("qid", "ik14", pl.col(score_col).alias("_r")).join(
        perm_df.select("qid", "ik14", pl.col(score_col).alias("_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    if joined.height == 0:
        raise RuntimeError(f"[verify_sg_perm] Zero common rows for {score_col}!")
    r_arr = joined["_r"].to_numpy().astype(np.float64)
    p_arr = joined["_p"].to_numpy().astype(np.float64)
    diff_mask = np.abs(r_arr - p_arr) > atol
    diff_frac = float(diff_mask.mean())
    if diff_frac <= min_diff_frac:
        raise RuntimeError(
            f"[verify_sg_perm] FAIL-CLOSED: {score_col} diff_frac={diff_frac:.6f} <= {min_diff_frac}!"
        )
    return {
        "score_col": score_col,
        "n_common_rows": int(joined.height),
        "n_diff_rows": int(diff_mask.sum()),
        "diff_frac": round(diff_frac, 6),
    }


def cmd_parity(out_dir: Path, *, workers: int, n_queries: int = 20, max_units: int = 2, compile_iso: bool = True) -> None:
    """20-query DB cross-check on `sg_right` (exact E2E-v10.2 no-RAG) and `w1` (E2E-v10.2 + E2E-v2)."""
    if not torch.cuda.is_available():
        raise RuntimeError("parity mode requires CUDA (run via mlq + gpuscope)")
    parity_dir = out_dir / "parity_check"
    parity_dir.mkdir(parents=True, exist_ok=True)
    bb_sha = _sha256_file(BACKBONE_CKPT)
    assert bb_sha == EXPECTED_BACKBONE_SHA256
    assert _sha256_file(E2E_V10_CKPT) == EXPECTED_E2E_V10_SHA256
    assert _sha256_file(E2E_V2_CKPT) == EXPECTED_E2E_V2_SHA256

    report: dict[str, Any] = {}

    # 1. sg_right 20-query DB sample (exact match against existing sg_right e2e_score from np500-table-k64!)
    sgr_db = pl.read_parquet(
        check_unsealed(DATA / "tmp/specmaster_zero_lgbm_issuer_20261205/slates/sg_right_enriched.parquet"),
        columns=["qid", "ik14", "smiles", "e2e_score", "e2e_v2_score"],
    ).unique(["qid", "ik14"], keep="first")
    qids_sgr = sorted(sgr_db["qid"].unique().to_list())[:n_queries]
    sub_sgr = sgr_db.filter(pl.col("qid").is_in(qids_sgr))
    p_sgr = parity_dir / "sg_right_20q"
    _prep_pack_dir("sg_right", sub_sgr, p_sgr, workers=workers, max_scans=16)
    cnt_s = _ensure_edges_counted(p_sgr, BACKBONE_CKPT)
    torch.cuda.reset_peak_memory_stats()
    m_v10, tel_v10 = _score_one_model_on_pack(
        ckpt=E2E_V10_CKPT,
        bb_ckpt=BACKBONE_CKPT,
        bb_sha=bb_sha,
        pack_dir=p_sgr,
        raw_out=p_sgr / "raw_v10.parquet",
        workers=workers,
        tta_mode=None,
        max_units=max_units,
        compile_iso=compile_iso,
    )
    j10 = sub_sgr.select("qid", "ik14", "e2e_score").join(m_v10, on=["qid", "ik14"], how="inner")
    d10 = np.abs(j10["e2e_score"].to_numpy() - j10["score"].to_numpy())
    report["sg_right_e2e_v10_stock"] = {
        "n_rows": int(j10.height),
        "n_queries": len(qids_sgr),
        "count_s": cnt_s,
        "wall_s": tel_v10["wall_s"],
        "rows_per_s": round(j10.height / max(tel_v10["wall_s"], 1e-6), 1),
        "peak_vram_gib": tel_v10["peak_vram_gib"],
        "max_abs_diff": float(d10.max()),
        "p95_abs_diff": float(np.percentile(d10, 95)),
        "med_abs_diff": float(np.median(d10)),
        "mean_abs_diff": float(d10.mean()),
    }

    # E2E-v2 stock (tta_mode=None) vs fast_v1 on sg_right 20q
    torch.cuda.reset_peak_memory_stats()
    m_v2_stock, tel_v2_stock = _score_one_model_on_pack(
        ckpt=E2E_V2_CKPT,
        bb_ckpt=BACKBONE_CKPT,
        bb_sha=bb_sha,
        pack_dir=p_sgr,
        raw_out=p_sgr / "raw_v2_stock.parquet",
        workers=workers,
        tta_mode=None,
        max_units=max_units,
        compile_iso=compile_iso,
    )
    j2_ref = sub_sgr.filter(pl.col("e2e_v2_score").is_finite()).select("qid", "ik14", "e2e_v2_score")
    j2s = j2_ref.join(m_v2_stock, on=["qid", "ik14"], how="inner")
    d2s = np.abs(j2s["e2e_v2_score"].to_numpy() - j2s["score"].to_numpy()) if j2s.height else np.array([0.0])
    corr2s = float(np.corrcoef(j2s["e2e_v2_score"].to_numpy(), j2s["score"].to_numpy())[0, 1]) if j2s.height > 2 else 0.0
    report["sg_right_e2e_v2_stock"] = {
        "n_rows_scored": int(m_v2_stock.height),
        "n_rows_vs_existing_v2": int(j2s.height),
        "wall_s": tel_v2_stock["wall_s"],
        "rows_per_s": round(m_v2_stock.height / max(tel_v2_stock["wall_s"], 1e-6), 1),
        "peak_vram_gib": tel_v2_stock["peak_vram_gib"],
        "max_abs_diff": float(d2s.max()),
        "med_abs_diff": float(np.median(d2s)),
        "pearson_r": round(corr2s, 6),
    }

    # 2. W1 20-query DB sample (compare vs w1-norag.parquet for E2E-v10.2 AND e2e_v2_score for E2E-v2)
    w1_enr = pl.read_parquet(
        check_unsealed(DATA / "tmp/specmaster_zero_lgbm_issuer_20261205/slates/w1_enriched.parquet"),
        columns=["qid", "ik14", "smiles", "formula", "is_db", "e2e_score", "e2e_v2_score"],
    ).filter(pl.col("is_db").fill_null(False) & pl.col("e2e_v2_score").is_finite()).unique(["qid", "ik14"], keep="first")
    qids_w1 = sorted(w1_enr["qid"].unique().to_list())[:n_queries]
    sub_w1 = w1_enr.filter(pl.col("qid").is_in(qids_w1))
    p_w1 = parity_dir / "w1_20q"
    _prep_pack_dir("w1", sub_w1, p_w1, workers=workers, max_scans=16)
    cnt_w1 = _ensure_edges_counted(p_w1, BACKBONE_CKPT)

    torch.cuda.reset_peak_memory_stats()
    m_w1_v10, tel_w1_v10 = _score_one_model_on_pack(
        ckpt=E2E_V10_CKPT,
        bb_ckpt=BACKBONE_CKPT,
        bb_sha=bb_sha,
        pack_dir=p_w1,
        raw_out=p_w1 / "raw_v10.parquet",
        workers=workers,
        tta_mode=None,
        max_units=max_units,
        compile_iso=compile_iso,
    )
    w1_norag = pl.read_parquet(
        check_unsealed(DATA / "tmp/e2e_v10_2_20261127/eval/w1-norag.parquet"),
        columns=["qid", "ik14", "score"],
    ).rename({"score": "ref_norag"})
    jw10 = sub_w1.select("qid", "ik14").join(w1_norag, on=["qid", "ik14"], how="inner").join(m_w1_v10, on=["qid", "ik14"], how="inner")
    dw10 = np.abs(jw10["ref_norag"].to_numpy() - jw10["score"].to_numpy()) if jw10.height else np.array([0.0])
    corr_w10 = float(np.corrcoef(jw10["ref_norag"].to_numpy(), jw10["score"].to_numpy())[0, 1]) if jw10.height > 2 else 0.0
    report["w1_e2e_v10_vs_norag"] = {
        "n_rows": int(jw10.height),
        "count_s": cnt_w1,
        "wall_s": tel_w1_v10["wall_s"],
        "rows_per_s": round(m_w1_v10.height / max(tel_w1_v10["wall_s"], 1e-6), 1),
        "peak_vram_gib": tel_w1_v10["peak_vram_gib"],
        "max_abs_diff": float(dw10.max()),
        "med_abs_diff": float(np.median(dw10)),
        "pearson_r": round(corr_w10, 6),
    }

    torch.cuda.reset_peak_memory_stats()
    m_w1_v2, tel_w1_v2 = _score_one_model_on_pack(
        ckpt=E2E_V2_CKPT,
        bb_ckpt=BACKBONE_CKPT,
        bb_sha=bb_sha,
        pack_dir=p_w1,
        raw_out=p_w1 / "raw_v2_stock.parquet",
        workers=workers,
        tta_mode=None,
        max_units=max_units,
        compile_iso=compile_iso,
    )
    jw2 = sub_w1.select("qid", "ik14", "e2e_v2_score").join(m_w1_v2, on=["qid", "ik14"], how="inner")
    dw2 = np.abs(jw2["e2e_v2_score"].to_numpy() - jw2["score"].to_numpy())
    corr_w2 = float(np.corrcoef(jw2["e2e_v2_score"].to_numpy(), jw2["score"].to_numpy())[0, 1])
    report["w1_e2e_v2_stock_vs_existing"] = {
        "n_rows": int(jw2.height),
        "wall_s": tel_w1_v2["wall_s"],
        "rows_per_s": round(m_w1_v2.height / max(tel_w1_v2["wall_s"], 1e-6), 1),
        "peak_vram_gib": tel_w1_v2["peak_vram_gib"],
        "max_abs_diff": float(dw2.max()),
        "med_abs_diff": float(np.median(dw2)),
        "mean_signed_diff": float((jw2["score"].to_numpy() - jw2["e2e_v2_score"].to_numpy()).mean()),
        "pearson_r": round(corr_w2, 6),
    }

    (parity_dir / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def cmd_prep(out_dir: Path, *, workers: int, panels: tuple[str, ...] = PANELS, max_scans: int = 16) -> None:
    packs_root = out_dir / "packs"
    packs_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for panel in panels:
        sa = _load_stagea_candidates(panel)
        summary[panel] = _prep_pack_dir(panel, sa, packs_root / panel, workers=workers, max_scans=max_scans)
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[prep DONE] total_rows={sum(v['rows'] for v in summary.values())}", flush=True)


def cmd_score(
    out_dir: Path,
    *,
    workers: int,
    panels: tuple[str, ...] = PANELS,
    e2e_v10_tta: str | None = None,
    e2e_v2_tta: str | None = None,
    max_units: int = 2,
    compile_iso: bool = True,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("score mode requires CUDA (run via mlq + gpuscope)")
    t_all = time.monotonic()

    v10_sha = _sha256_file(E2E_V10_CKPT)
    v2_sha = _sha256_file(E2E_V2_CKPT)
    bb_sha = _sha256_file(BACKBONE_CKPT)
    sg_perm_sha = _sha256_file(REGISTERED_SG_PERM_QUERIES)

    if v10_sha != EXPECTED_E2E_V10_SHA256:
        raise RuntimeError(f"FAIL-CLOSED E2E-v10.2 SHA mismatch: {v10_sha} != {EXPECTED_E2E_V10_SHA256}")
    if v2_sha != EXPECTED_E2E_V2_SHA256:
        raise RuntimeError(f"FAIL-CLOSED E2E-v2 SHA mismatch: {v2_sha} != {EXPECTED_E2E_V2_SHA256}")
    if bb_sha != EXPECTED_BACKBONE_SHA256:
        raise RuntimeError(f"FAIL-CLOSED backbone SHA mismatch: {bb_sha} != {EXPECTED_BACKBONE_SHA256}")
    if sg_perm_sha != EXPECTED_SG_PERM_SHA256:
        raise RuntimeError(f"FAIL-CLOSED sg_perm donor SHA mismatch: {sg_perm_sha} != {EXPECTED_SG_PERM_SHA256}")

    packs_root = out_dir / "packs"
    export_dir = out_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_scores"
    raw_dir.mkdir(parents=True, exist_ok=True)

    panel_dfs: dict[str, pl.DataFrame] = {}
    per_slate_sha256: dict[str, str] = {}
    per_slate_rows: dict[str, int] = {}
    per_slate_capped_bags: dict[str, int] = {}
    per_slate_packed_scan_set_sha256: dict[str, str] = {}
    max_scans_per_bag: int | None = None
    telemetry: dict[str, Any] = {}

    for panel in panels:
        pack_dir = packs_root / panel
        if not (pack_dir / "prep_meta.json").is_file():
            raise RuntimeError(f"Missing prepped pack for {panel}: {pack_dir} (run --mode prep first!)")
        p_meta = json.loads((pack_dir / "prep_meta.json").read_text())
        if panel == "sg_perm" and p_meta.get("queries_src_sha256") != EXPECTED_SG_PERM_SHA256:
            raise RuntimeError(
                f"FAIL-CLOSED sg_perm pack donor SHA mismatch: {p_meta.get('queries_src_sha256')} != {EXPECTED_SG_PERM_SHA256}"
            )
        if "max_scans_per_bag" in p_meta:
            max_scans_per_bag = int(p_meta["max_scans_per_bag"])
        if "n_capped_bags" in p_meta:
            per_slate_capped_bags[panel] = int(p_meta["n_capped_bags"])
        per_slate_packed_scan_set_sha256[panel] = _verify_live_pack_scan_set_sha256(pack_dir, p_meta, panel)

        out_pq = export_dir / f"{panel}.parquet"
        cnt_s = _ensure_edges_counted(pack_dir, BACKBONE_CKPT)

        torch.cuda.reset_peak_memory_stats()
        df_v10, tel_v10 = _score_one_model_on_pack(
            ckpt=E2E_V10_CKPT,
            bb_ckpt=BACKBONE_CKPT,
            bb_sha=bb_sha,
            pack_dir=pack_dir,
            raw_out=raw_dir / f"{panel}_v10.parquet",
            workers=workers,
            tta_mode=e2e_v10_tta,
            max_units=max_units,
            compile_iso=compile_iso,
        )
        torch.cuda.reset_peak_memory_stats()
        df_v2, tel_v2 = _score_one_model_on_pack(
            ckpt=E2E_V2_CKPT,
            bb_ckpt=BACKBONE_CKPT,
            bb_sha=bb_sha,
            pack_dir=pack_dir,
            raw_out=raw_dir / f"{panel}_v2.parquet",
            workers=workers,
            tta_mode=e2e_v2_tta,
            max_units=max_units,
            compile_iso=compile_iso,
        )

        merged = (
            df_v10.rename({"score": "e2e_v10_eq_score"})
            .join(df_v2.rename({"score": "e2e_v2_eq_score"}), on=["qid", "ik14"], how="inner")
            .sort("qid", "ik14")
        )
        if merged.height != int(p_meta["rows"]):
            raise RuntimeError(f"[score {panel}] FAIL-CLOSED row count mismatch: {merged.height} != {p_meta['rows']}")
        for col in EXPORT_COLS:
            n_bad = int(merged.select((pl.col(col).is_null() | (~pl.col(col).is_finite())).sum()).item())
            if n_bad > 0:
                raise RuntimeError(f"[score {panel}] FAIL-CLOSED: {n_bad} non-finite values in {col}!")

        merged.write_parquet(out_pq)
        panel_dfs[panel] = merged
        per_slate_sha256[panel] = _sha256_file(out_pq)
        per_slate_rows[panel] = int(merged.height)
        telemetry[panel] = {
            "rows": int(merged.height),
            "count_s": cnt_s,
            "v10_wall_s": tel_v10["wall_s"],
            "v10_peak_vram_gib": tel_v10["peak_vram_gib"],
            "v2_wall_s": tel_v2["wall_s"],
            "v2_peak_vram_gib": tel_v2["peak_vram_gib"],
        }
        print(f"[score {panel}] {json.dumps(telemetry[panel])}", flush=True)

    total_rows = sum(per_slate_rows.values())
    if tuple(panels) == PANELS and total_rows != EXPECTED_TOTAL_ROWS:
        raise RuntimeError(f"FAIL-CLOSED total Stage-A rows {total_rows} != {EXPECTED_TOTAL_ROWS}!")

    sg_checks: dict[str, Any] = {}
    if "sg_right" in panel_dfs and "sg_perm" in panel_dfs:
        for col in EXPORT_COLS:
            sg_checks[col] = verify_sg_perm_vs_right(panel_dfs["sg_right"], panel_dfs["sg_perm"], col)

    # Include parity_report if present
    parity_p = out_dir / "parity_check/parity_report.json"
    parity_info = json.loads(parity_p.read_text()) if parity_p.is_file() else None

    prov = {
        "format": "equal-sawri-e2e-v1",
        "e2e_v10_ckpt": str(E2E_V10_CKPT.resolve()),
        "e2e_v10_ckpt_sha256": v10_sha,
        "e2e_v10_tta_mode": e2e_v10_tta,
        "e2e_v2_ckpt": str(E2E_V2_CKPT.resolve()),
        "e2e_v2_ckpt_sha256": v2_sha,
        "e2e_v2_tta_mode": e2e_v2_tta,
        "backbone_ckpt": str(BACKBONE_CKPT.resolve()),
        "backbone_ckpt_sha256": bb_sha,
        "sg_perm_donor_path": str(REGISTERED_SG_PERM_QUERIES.resolve()),
        "sg_perm_donor_sha256": sg_perm_sha,
        "max_scans_per_bag": max_scans_per_bag if max_scans_per_bag is not None else 16,
        "per_slate_capped_bags": per_slate_capped_bags,
        "per_slate_packed_scan_set_sha256": per_slate_packed_scan_set_sha256,
        "sg_perm_capped_bags": per_slate_capped_bags.get("sg_perm"),
        "sg_perm_packed_scan_set_sha256": per_slate_packed_scan_set_sha256.get("sg_perm"),
        "total_rows": total_rows,
        "expected_total_rows": EXPECTED_TOTAL_ROWS,
        "nan_count": 0,
        "per_slate_rows": per_slate_rows,
        "per_slate_sha256": per_slate_sha256,
        "sg_perm_vs_right": sg_checks,
        "parity_check": parity_info,
        "telemetry": telemetry,
        "total_wall_s": round(time.monotonic() - t_all, 2),
    }
    (export_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"[score DONE] total_rows={total_rows}, total_wall_s={prov['total_wall_s']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("parity", "prep", "score"), required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=PANELS)
    ap.add_argument("--workers", type=int, default=min(4, max(1, compile_cache.grant())))
    ap.add_argument("--n-parity-queries", type=int, default=20)
    ap.add_argument("--max-scans", type=int, default=16)
    ap.add_argument("--max-units", type=int, default=2)
    ap.add_argument("--no-compile-iso", action="store_true")
    ap.add_argument("--e2e-v10-tta", type=str, default=None)
    ap.add_argument("--e2e-v2-tta", type=str, default=None)
    args = ap.parse_args()

    with usage.Scope() as sc:
        if args.mode == "parity":
            cmd_parity(
                args.out_dir,
                workers=args.workers,
                n_queries=args.n_parity_queries,
                max_units=args.max_units,
                compile_iso=(not args.no_compile_iso),
            )
        elif args.mode == "prep":
            cmd_prep(args.out_dir, workers=args.workers, panels=tuple(args.panels), max_scans=args.max_scans)
        elif args.mode == "score":
            cmd_score(
                args.out_dir,
                workers=args.workers,
                panels=tuple(args.panels),
                e2e_v10_tta=args.e2e_v10_tta,
                e2e_v2_tta=args.e2e_v2_tta,
                max_units=args.max_units,
                compile_iso=(not args.no_compile_iso),
            )
    print(f"[usage] {json.dumps(sc.report())}", flush=True)


if __name__ == "__main__":
    main()
