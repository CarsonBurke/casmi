#!/usr/bin/env python3
"""100.000% Embargo-Clean Equal-Evidence `Forward-v6b-v2-AliasClean` Stage-A Scoring + Triple-Engine Export.

Scores `Forward-v6b-v2-AliasClean` (`runs/forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt`,
`sha256: e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5`) in FP16 across all
382,795 Stage-A (`DB + SA_edit + SA_wri`) rows on all 5 slates (`w1`, `h1`, `np500`, `sg_right`,
`sg_perm` using exact registered `table_perm/queries.parquet` donors).

Outputs:
  1. `data/tmp/equal_stagea_fwd6v2_20261206/fwd6v2_scores/{w1,h1,np500,sg_right,sg_perm}.parquet`
     with columns `qid`, `ik14`, `fwd6v2_lce_bilat`, `fwd6v2_explained`, `fwd6v2_lce_stock`,
     plus fail-closed `provenance.json` (checkpoint SHA-256, `table_perm/queries.parquet` SHA-256,
     per-slate parquet SHA-256s, 100% finite check, SwapGuard donor permutation check).
  2. Unified Triple-Engine Export in `data/tmp/equal_stagea_clean_triple_20261206/export/`
     merging `fwd6v2_*` + `su33_*` + `sdelta_score` on `(qid, ik14)` with fail-closed `provenance.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/db").is_dir() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))

from casmi import compile_cache, usage  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.serve_engines import score_forward_v5_tta_live  # noqa: E402
from scripts.specworld.score_equal_stagea_physics import (  # noqa: E402
    PANELS,
    _load_stagea_candidates,
)

DATA = _DATA_ROOT / "data"
RUNS = _DATA_ROOT / "runs"

DEFAULT_CKPT = RUNS / "forward/v6b_9p6m_libopen2_zeroce_v2_clean/ema_best.pt"
EXPECTED_CKPT_SHA256 = "e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5"
REGISTERED_SG_PERM_QUERIES = DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"
EXPECTED_SG_PERM_SHA256 = "cab797b9f42891ebbdafcca8685f88de3fd74533b2a12e29b009871e820a5071"
EXPECTED_TOTAL_ROWS = 382_795

DEFAULT_OUT_DIR = DATA / "tmp/equal_stagea_fwd6v2_20261206"
DEFAULT_SU33_SDELTA_DIR = DATA / "tmp/equal_stagea_su33_sdelta_v2_20261206"
DEFAULT_TRIPLE_OUT_DIR = DATA / "tmp/equal_stagea_clean_triple_20261206"

FWD6V2_COLS = ("fwd6v2_lce_bilat", "fwd6v2_explained", "fwd6v2_lce_stock")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_panel_spectrum_store(panel: str) -> tuple[dict[int, list[int]], SpectrumStore, Path]:
    """Return `(q_to_spectra, SpectrumStore, queries_parquet_path)` for each of the 5 Stage-A panels."""
    if panel == "w1":
        q_path = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")
        s_path = check_unsealed(DATA / "corpus/spectra_store")
    elif panel == "h1":
        q_path = check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet")
        s_path = check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
    elif panel in ("np500", "sg_right"):
        q_path = check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")
        s_path = check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store")
    elif panel == "sg_perm":
        q_path = check_unsealed(REGISTERED_SG_PERM_QUERIES)
        s_path = check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store")
    else:
        raise ValueError(f"Unknown panel: {panel}")

    qdf = pl.read_parquet(q_path, columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    q_to_sp = {int(q): [int(s) for s in sp] for q, sp in qdf.select("qid", "spectra").iter_rows()}
    return q_to_sp, SpectrumStore(s_path), q_path


def verify_sg_perm_vs_right(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    score_col: str,
    *,
    min_diff_frac: float = 0.99,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Fail-closed check that `sg_perm` scores differ from `sg_right` on >99% of common `(qid, ik14)` rows."""
    joined = right_df.select("qid", "ik14", pl.col(score_col).alias("_r")).join(
        perm_df.select("qid", "ik14", pl.col(score_col).alias("_p")),
        on=["qid", "ik14"],
        how="inner",
    )
    if joined.height == 0:
        raise RuntimeError(f"[verify_sg_perm] Zero common (qid, ik14) rows between sg_right and sg_perm for {score_col}!")
    r_arr = joined["_r"].to_numpy().astype(np.float64)
    p_arr = joined["_p"].to_numpy().astype(np.float64)
    diff_mask = np.abs(r_arr - p_arr) > atol
    diff_frac = float(diff_mask.mean())
    if diff_frac <= min_diff_frac:
        raise RuntimeError(
            f"[verify_sg_perm] FAIL-CLOSED: {score_col} sg_perm vs sg_right diff_frac={diff_frac:.6f} <= {min_diff_frac}!"
        )
    return {
        "score_col": score_col,
        "n_common_rows": int(joined.height),
        "n_diff_rows": int(diff_mask.sum()),
        "diff_frac": round(diff_frac, 6),
    }


def _can_reuse_existing_slate(
    out_dir: Path,
    panel: str,
    out_path: Path,
    *,
    ckpt_sha: str,
    sg_perm_sha: str,
    reuse_existing: bool = False,
) -> bool:
    """Fail-closed cache reuse check: only reuse `out_path` if `provenance.json` matches
    current `ckpt_sha256`, `sg_perm_donor_sha256`, and the live parquet SHA-256 on disk.
    If `reuse_existing=True`, any missing or mismatched provenance raises RuntimeError."""
    if not out_path.is_file():
        if reuse_existing:
            raise RuntimeError(f"[score_fwd6v2] FAIL-CLOSED --reuse-existing: missing slate parquet {out_path}")
        return False
    prov_path = out_dir / "provenance.json"
    if not prov_path.is_file():
        if reuse_existing:
            raise RuntimeError(f"[score_fwd6v2] FAIL-CLOSED --reuse-existing: missing {prov_path}")
        return False
    try:
        prov = json.loads(prov_path.read_text())
    except Exception as exc:
        if reuse_existing:
            raise RuntimeError(f"[score_fwd6v2] FAIL-CLOSED --reuse-existing: unreadable {prov_path}: {exc}") from exc
        return False

    rec_ckpt = prov.get("ckpt_sha256")
    rec_donor = prov.get("sg_perm_donor_sha256")
    rec_slate = (prov.get("per_slate_sha256") or {}).get(panel)
    live_slate = _sha256_file(out_path)
    mismatches: list[str] = []
    if rec_ckpt != ckpt_sha:
        mismatches.append(f"ckpt_sha256 ({rec_ckpt} != {ckpt_sha})")
    if rec_donor != sg_perm_sha:
        mismatches.append(f"sg_perm_donor_sha256 ({rec_donor} != {sg_perm_sha})")
    if rec_slate != live_slate:
        mismatches.append(f"per_slate_sha256[{panel}] ({rec_slate} != {live_slate})")
    if mismatches:
        if reuse_existing:
            raise RuntimeError(
                f"[score_fwd6v2] FAIL-CLOSED --reuse-existing provenance mismatch for {panel}: {', '.join(mismatches)}"
            )
        return False
    return True


def _verify_triple_input_provenance(
    fwd6v2_dir: Path,
    su33_sdelta_dir: Path,
    panels: tuple[str, ...] = PANELS,
) -> tuple[dict[str, Any], dict[str, Any], Path, dict[str, Any]]:
    """Fail-closed SHA-256 verification of ALL input parquets before building the triple export."""
    fwd_prov_path = fwd6v2_dir / "provenance.json"
    if not fwd_prov_path.is_file():
        raise RuntimeError(f"[merge_triple] FAIL-CLOSED: missing {fwd_prov_path}")
    fwd_prov = json.loads(fwd_prov_path.read_text())
    if fwd_prov.get("sg_perm_donor_sha256") != EXPECTED_SG_PERM_SHA256:
        raise RuntimeError(
            f"[merge_triple] FAIL-CLOSED fwd6v2 sg_perm_donor_sha256 mismatch: "
            f"{fwd_prov.get('sg_perm_donor_sha256')} != {EXPECTED_SG_PERM_SHA256}"
        )
    fwd_hashes = fwd_prov.get("per_slate_sha256") or {}
    fwd_scores_dir = fwd6v2_dir / "fwd6v2_scores"
    for panel in panels:
        p_path = fwd_scores_dir / f"{panel}.parquet"
        if not p_path.is_file():
            raise RuntimeError(f"[merge_triple] FAIL-CLOSED: missing fwd6v2 input {p_path}")
        exp_h = fwd_hashes.get(panel)
        live_h = _sha256_file(p_path)
        if not exp_h or live_h != exp_h:
            raise RuntimeError(
                f"[merge_triple] FAIL-CLOSED fwd6v2_scores/{panel}.parquet SHA-256 mismatch: {live_h} != {exp_h}"
            )

    su_prov_path = su33_sdelta_dir / "provenance.json"
    su33_sidecar_path = su33_sdelta_dir / "su33_provenance.json"
    if not su_prov_path.is_file() or not su33_sidecar_path.is_file():
        raise RuntimeError(
            f"[merge_triple] FAIL-CLOSED: missing provenance in {su33_sdelta_dir} "
            f"(need provenance.json & su33_provenance.json)"
        )
    su_prov = json.loads(su_prov_path.read_text())
    su33_sidecar = json.loads(su33_sidecar_path.read_text())
    su_spec = su_prov.get("specuni_provenance") or {}
    if su_spec.get("specuni_ckpt_sha256") != su33_sidecar.get("specuni_ckpt_sha256"):
        raise RuntimeError("[merge_triple] FAIL-CLOSED: su33 provenance ckpt SHA-256 mismatch vs sidecar!")
    su33_hashes = su33_sidecar.get("parquet_sha256") or {}
    su33_scores_dir = su33_sdelta_dir / "su33_scores"
    for panel in panels:
        p_path = su33_scores_dir / f"{panel}.parquet"
        if not p_path.is_file():
            raise RuntimeError(f"[merge_triple] FAIL-CLOSED: missing su33 input {p_path}")
        exp_h = su33_hashes.get(panel)
        live_h = _sha256_file(p_path)
        if not exp_h or live_h != exp_h:
            raise RuntimeError(
                f"[merge_triple] FAIL-CLOSED su33_scores/{panel}.parquet SHA-256 mismatch: {live_h} != {exp_h}"
            )

    sd_meta = su_prov.get("sdelta_sg_perm_provenance") or {}
    sdelta_scores_dir = Path(sd_meta["sdelta_scores_dir"])
    sd_prov_path = sdelta_scores_dir / "sdelta_provenance.json"
    if not sd_prov_path.is_file():
        raise RuntimeError(f"[merge_triple] FAIL-CLOSED: missing {sd_prov_path}")
    sd_prov = json.loads(sd_prov_path.read_text())
    if sd_meta.get("sg_perm_donor_sha256") != EXPECTED_SG_PERM_SHA256 or sd_prov.get("sg_perm_donor_sha256") != EXPECTED_SG_PERM_SHA256:
        raise RuntimeError("[merge_triple] FAIL-CLOSED: sdelta sg_perm_donor_sha256 mismatch!")
    sd_perm_path = sdelta_scores_dir / "sg_perm.parquet"
    if not sd_perm_path.is_file():
        raise RuntimeError(f"[merge_triple] FAIL-CLOSED: missing {sd_perm_path}")
    live_sd_perm = _sha256_file(sd_perm_path)
    if live_sd_perm != sd_prov.get("sg_perm_parquet_sha256") or live_sd_perm != sd_meta.get("sg_perm_parquet_sha256"):
        raise RuntimeError(
            f"[merge_triple] FAIL-CLOSED sdelta sg_perm.parquet SHA-256 mismatch: "
            f"live={live_sd_perm}, sidecar={sd_prov.get('sg_perm_parquet_sha256')}, prov={sd_meta.get('sg_perm_parquet_sha256')}"
        )
    if "sg_right_parquet_sha256" in sd_prov:
        sd_right_path = sdelta_scores_dir / "sg_right.parquet"
        live_sd_right = _sha256_file(sd_right_path)
        if live_sd_right != sd_prov["sg_right_parquet_sha256"]:
            raise RuntimeError(
                f"[merge_triple] FAIL-CLOSED sdelta sg_right.parquet SHA-256 mismatch: "
                f"{live_sd_right} != {sd_prov['sg_right_parquet_sha256']}"
            )
    sd_hashes = sd_prov.get("parquet_sha256")
    if not isinstance(sd_hashes, dict):
        raise RuntimeError(
            f"[merge_triple] FAIL-CLOSED: {sd_prov_path} missing required per-slate parquet_sha256 map!"
        )
    for panel in panels:
        sd_p = sdelta_scores_dir / f"{panel}.parquet"
        if not sd_p.is_file():
            raise RuntimeError(f"[merge_triple] FAIL-CLOSED: missing sdelta input {sd_p}")
        exp_h = sd_hashes.get(panel)
        live_h = _sha256_file(sd_p)
        if not exp_h or live_h != exp_h:
            raise RuntimeError(
                f"[merge_triple] FAIL-CLOSED sdelta_scores/{panel}.parquet SHA-256 mismatch: {live_h} != {exp_h}"
            )
    return fwd_prov, su_prov, sdelta_scores_dir, sd_prov


def run_score_fwd6v2(
    out_dir: Path,
    ckpt_path: Path = DEFAULT_CKPT,
    *,
    expected_ckpt_sha256: str = EXPECTED_CKPT_SHA256,
    workers: int = 4,
    pair_budget: int = 512_000,
    force: bool = False,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Score Forward-v6b-v2-AliasClean in FP16 across all 5 Stage-A panels with fail-closed provenance."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ckpt = check_unsealed(ckpt_path.resolve())
    ckpt_sha = _sha256_file(ckpt)
    if expected_ckpt_sha256 and ckpt_sha != expected_ckpt_sha256:
        raise RuntimeError(
            f"[score_fwd6v2] FAIL-CLOSED checkpoint SHA-256 mismatch: got {ckpt_sha}, expected {expected_ckpt_sha256}"
        )

    sg_perm_q_path = check_unsealed(REGISTERED_SG_PERM_QUERIES.resolve())
    sg_perm_sha = _sha256_file(sg_perm_q_path)
    if sg_perm_sha != EXPECTED_SG_PERM_SHA256:
        raise RuntimeError(
            f"[score_fwd6v2] FAIL-CLOSED table_perm/queries.parquet SHA-256 mismatch: "
            f"got {sg_perm_sha}, expected {EXPECTED_SG_PERM_SHA256}"
        )
    reg_sg_perm_qids = set(
        pl.read_parquet(sg_perm_q_path, columns=["qid"])["qid"].cast(pl.Int64).unique().to_list()
    )
    if len(reg_sg_perm_qids) != 500:
        raise RuntimeError(f"[score_fwd6v2] Expected 500 registered sg_perm qids, got {len(reg_sg_perm_qids)}")

    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        configure_fp16()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.float16 if device.type == "cuda" else None

    scores_dir = out_dir / "fwd6v2_scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    preloaded_state = torch.load(ckpt, map_location="cpu", weights_only=False)
    per_slate_stats: dict[str, dict[str, Any]] = {}
    per_slate_sha256: dict[str, str] = {}
    total_rows = 0

    for panel in PANELS:
        tp = time.monotonic()
        cands = _load_stagea_candidates(panel)
        out_path = scores_dir / f"{panel}.parquet"

        if panel == "sg_perm":
            panel_qids = set(cands["qid"].cast(pl.Int64).unique().to_list())
            if panel_qids != reg_sg_perm_qids:
                raise RuntimeError(
                    f"[score_fwd6v2] FAIL-CLOSED sg_perm qid set mismatch: "
                    f"got {len(panel_qids)}, diff={len(panel_qids ^ reg_sg_perm_qids)}"
                )

        can_reuse = (not force) and _can_reuse_existing_slate(
            out_dir,
            panel,
            out_path,
            ckpt_sha=ckpt_sha,
            sg_perm_sha=sg_perm_sha,
            reuse_existing=reuse_existing,
        )
        if can_reuse:
            out_df = pl.read_parquet(out_path)
            rep: dict[str, Any] = {"skipped": True, "provenance_verified": True}
            wall_p = round(time.monotonic() - tp, 2)
        else:
            q_to_sp, q_store, _ = _load_panel_spectrum_store(panel)
            lce_sc, stock_sc, unm_sc, rep = score_forward_v5_tta_live(
                ckpt,
                cands.select("qid", "smiles"),
                q_to_sp,
                q_store,
                device,
                amp_dt,
                workers,
                with_ppm_tta=False,
                with_latent_ce=True,
                pair_budget=pair_budget,
                preloaded_state=preloaded_state,
            )
            lce_arr = np.asarray(lce_sc, dtype=np.float64)
            stk_arr = np.asarray(stock_sc, dtype=np.float64)
            unm_arr = np.asarray(unm_sc, dtype=np.float64)
            expl_arr = np.where(np.isfinite(unm_arr), np.clip(1.0 - unm_arr, 0.0, 1.0), np.nan)

            out_df = pl.DataFrame(
                {
                    "qid": cands["qid"].cast(pl.Int64),
                    "ik14": cands["ik14"].cast(pl.String),
                    "fwd6v2_lce_bilat": lce_arr,
                    "fwd6v2_explained": expl_arr,
                    "fwd6v2_lce_stock": stk_arr,
                }
            )
            out_df.write_parquet(out_path)
            wall_p = round(time.monotonic() - tp, 2)
            del q_store, q_to_sp
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Fail-closed assertions per slate & per bucket
        if out_df.height != cands.height:
            raise RuntimeError(f"[score_fwd6v2] {panel} row count mismatch: {out_df.height} != {cands.height}")
        chk = cands.select("qid", "ik14", "bucket").join(out_df, on=["qid", "ik14"], how="left")
        bucket_stats: dict[str, dict[str, Any]] = {}
        for b in ("DB", "SA_edit", "SA_wri"):
            sub = chk.filter(pl.col("bucket") == b)
            if sub.height == 0:
                continue
            n_fin = int(
                sub.select(
                    pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in FWD6V2_COLS]).sum()
                ).item()
            )
            if n_fin != sub.height:
                raise RuntimeError(
                    f"[score_fwd6v2] FAIL-CLOSED: {panel}/{b} finite coverage {n_fin}/{sub.height} < 100%!"
                )
            bucket_stats[b] = {"n_rows": int(sub.height), "n_finite": n_fin, "pct": 100.0}

        per_slate_sha256[panel] = _sha256_file(out_path)
        total_rows += int(out_df.height)
        per_slate_stats[panel] = {
            "n_qids": int(out_df["qid"].n_unique()),
            "n_rows": int(out_df.height),
            "wall_s": wall_p,
            "mean_lce_bilat": round(float(out_df["fwd6v2_lce_bilat"].mean()), 5),
            "mean_explained": round(float(out_df["fwd6v2_explained"].mean()), 5),
            "mean_lce_stock": round(float(out_df["fwd6v2_lce_stock"].mean()), 5),
            "buckets": bucket_stats,
            "rep": rep,
        }
        print(
            f"[score_fwd6v2] {panel:8s}: rows={out_df.height:,} qids={out_df['qid'].n_unique()} "
            f"wall={wall_p:.1f}s mean_expl={per_slate_stats[panel]['mean_explained']:.4f} "
            f"vram={rep.get('peak_vram_gib', 0.0)} GiB PASS 100.0%",
            flush=True,
        )

    del preloaded_state
    if total_rows != EXPECTED_TOTAL_ROWS:
        raise RuntimeError(f"[score_fwd6v2] FAIL-CLOSED total rows={total_rows} != {EXPECTED_TOTAL_ROWS}!")

    sg_r_df = pl.read_parquet(scores_dir / "sg_right.parquet")
    sg_p_df = pl.read_parquet(scores_dir / "sg_perm.parquet")
    sg_perm_check = verify_sg_perm_vs_right(sg_r_df, sg_p_df, "fwd6v2_lce_bilat", min_diff_frac=0.99)
    print(f"[score_fwd6v2] SwapGuard sg_perm vs sg_right check: {json.dumps(sg_perm_check)}", flush=True)

    provenance = {
        "engine": "Forward-v6b-v2-AliasClean",
        "ckpt": str(ckpt),
        "ckpt_sha256": ckpt_sha,
        "amp_dtype": str(amp_dt),
        "pair_budget": int(pair_budget),
        "sg_perm_donor_path": str(sg_perm_q_path),
        "sg_perm_donor_sha256": sg_perm_sha,
        "sg_perm_n_qids": len(reg_sg_perm_qids),
        "sg_perm_vs_right": sg_perm_check,
        "total_rows": total_rows,
        "all_finite_100pct": True,
        "per_slate_sha256": per_slate_sha256,
        "per_slate_stats": per_slate_stats,
        "total_wall_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def run_merge_triple_export(
    fwd6v2_dir: Path,
    su33_sdelta_dir: Path = DEFAULT_SU33_SDELTA_DIR,
    triple_out_dir: Path = DEFAULT_TRIPLE_OUT_DIR,
) -> dict[str, Any]:
    """Build unified 100.000% Embargo-Clean Triple-Engine Export (`fwd6v2_*` + `su33_*` + `sdelta_score`)."""
    fwd_prov, su_prov, sdelta_scores_dir, sd_prov = _verify_triple_input_provenance(
        fwd6v2_dir, su33_sdelta_dir, panels=PANELS
    )
    fwd_scores_dir = fwd6v2_dir / "fwd6v2_scores"
    su33_scores_dir = su33_sdelta_dir / "su33_scores"
    out_exp_dir = triple_out_dir / "export"
    out_exp_dir.mkdir(parents=True, exist_ok=True)

    core_cols = (
        "su33_score",
        "su33_ll_fwd",
        "su33_r_cross",
        "sdelta_score",
        "fwd6v2_lce_bilat",
        "fwd6v2_explained",
        "fwd6v2_lce_stock",
    )

    per_slate_sha256: dict[str, str] = {}
    per_slate_summary: dict[str, dict[str, Any]] = {}
    total_rows = 0

    for panel in PANELS:
        cands = _load_stagea_candidates(panel)
        f_df = pl.read_parquet(fwd_scores_dir / f"{panel}.parquet").unique(["qid", "ik14"], keep="first")
        su_df = pl.read_parquet(su33_scores_dir / f"{panel}.parquet").unique(["qid", "ik14"], keep="first")
        sd_df = pl.read_parquet(sdelta_scores_dir / f"{panel}.parquet").unique(["qid", "ik14"], keep="first")
        merged = su_df.join(sd_df, on=["qid", "ik14"], how="inner").join(f_df, on=["qid", "ik14"], how="inner")

        if merged.height != cands.height:
            raise RuntimeError(
                f"[merge_triple] FAIL-CLOSED {panel}: merged={merged.height} != cands={cands.height} "
                f"(su33={su_df.height}, sdelta={sd_df.height}, fwd6v2={f_df.height})"
            )

        chk = cands.select("qid", "ik14", "bucket").join(merged, on=["qid", "ik14"], how="left")
        bucket_stats: dict[str, dict[str, Any]] = {}
        for b in ("DB", "SA_edit", "SA_wri"):
            sub = chk.filter(pl.col("bucket") == b)
            if sub.height == 0:
                continue
            n_fin = int(
                sub.select(
                    pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in core_cols]).sum()
                ).item()
            )
            if n_fin != sub.height:
                raise RuntimeError(
                    f"[merge_triple] FAIL-CLOSED: {panel}/{b} triple finite coverage {n_fin}/{sub.height} < 100%!"
                )
            bucket_stats[b] = {"n_rows": int(sub.height), "n_finite": n_fin, "pct": 100.0}

        out_p = out_exp_dir / f"{panel}.parquet"
        merged.write_parquet(out_p)
        per_slate_sha256[panel] = _sha256_file(out_p)
        total_rows += int(merged.height)
        per_slate_summary[panel] = {
            "n_export_rows": int(merged.height),
            "n_qids": int(merged["qid"].n_unique()),
            "columns": list(merged.columns),
            "buckets": bucket_stats,
        }
        print(f"[merge_triple] {panel:8s}: rows={merged.height:,} PASS 100.0% {json.dumps(bucket_stats)}", flush=True)

    if total_rows != EXPECTED_TOTAL_ROWS:
        raise RuntimeError(f"[merge_triple] FAIL-CLOSED total_rows={total_rows} != {EXPECTED_TOTAL_ROWS}")

    sg_r = pl.read_parquet(out_exp_dir / "sg_right.parquet")
    sg_p = pl.read_parquet(out_exp_dir / "sg_perm.parquet")
    sg_checks = {
        col: verify_sg_perm_vs_right(sg_r, sg_p, col, min_diff_frac=0.99)
        for col in ("fwd6v2_lce_bilat", "su33_score", "sdelta_score")
    }

    triple_prov = {
        "name": "100pct_EmbargoClean_TripleEngine_EqualStageA",
        "total_rows": total_rows,
        "all_core_finite_100pct": True,
        "fwd6v2_provenance": {
            "ckpt": fwd_prov["ckpt"],
            "ckpt_sha256": fwd_prov["ckpt_sha256"],
            "sg_perm_donor_sha256": fwd_prov["sg_perm_donor_sha256"],
        },
        "su33_sdelta_provenance": su_prov,
        "sdelta_sidecar_provenance": sd_prov,
        "input_hashes_verified": True,
        "sg_perm_vs_right_checks": sg_checks,
        "per_slate_sha256": per_slate_sha256,
        "per_slate_summary": per_slate_summary,
    }
    (triple_out_dir / "provenance.json").write_text(json.dumps(triple_prov, indent=2) + "\n")
    (triple_out_dir / "export_verify_report.json").write_text(json.dumps(per_slate_summary, indent=2) + "\n")
    print(f"[merge_triple] DONE: {triple_out_dir / 'export'} ({total_rows:,} rows, 100.0% finite)", flush=True)
    return triple_prov


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("score", "merge_triple", "all"), default="all")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--su33-sdelta-dir", type=Path, default=DEFAULT_SU33_SDELTA_DIR)
    ap.add_argument("--triple-out-dir", type=Path, default=DEFAULT_TRIPLE_OUT_DIR)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--pair-budget", type=int, default=512_000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Fail-closed reuse of existing fwd6v2 parquets only if provenance.json hashes match",
    )
    args = ap.parse_args()

    workers = int(args.workers) if args.workers > 0 else max(1, int(compile_cache.grant()))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope:
        if args.stage in ("score", "all"):
            run_score_fwd6v2(
                args.out_dir,
                ckpt_path=args.ckpt,
                workers=workers,
                pair_budget=args.pair_budget,
                force=args.force,
                reuse_existing=args.reuse_existing,
            )
        if args.stage in ("merge_triple", "all"):
            run_merge_triple_export(
                args.out_dir,
                su33_sdelta_dir=args.su33_sdelta_dir,
                triple_out_dir=args.triple_out_dir,
            )
    print(f"[usage] {scope.report()}", flush=True)


if __name__ == "__main__":
    main()
