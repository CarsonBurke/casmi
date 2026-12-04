"""Live end-to-end stress-test & verification harness for v13 serving upgrades.

Exercises the EXACT live `scripts/v10_release/run_v10_stage.py` serving path (`force_fp16=True`,
T4-parity VRAM `<= 6.0 GiB`, `configs/v13_hyb_ep1_bundle.json` + `IsoDiff-v2 ep1` + `Make-Fast v3`)
on real unsealed spectra (STRICTLY ZERO sealed H2, ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`):
  - Zero-shot `H1` (`154q`, `0%-CE` Orbitrap, `data/tmp/lead/h1e2e/run/tree`)
  - Strict V4-clean `W1 C3/np` (`97q`, both full Stage-A `slot_fill` and DB-only edit-absent C3 regime)
  - Strict `quarantine=True` / `exclude_same_lib=True` `W1 C1` (`32q` = all 13 missing-from-K96 + 19 controls)

Subcommands:
  - `prep`: Materialize input trees, sample CSVs, truth tables, and V4 embargo key lists.
  - `run-h1-pass2`: Live `H1 154q` Pass-1 + Pass-2 3-way (`IsoRefine v2 + Modular NP v2 + SpecGen v4`),
    plus matched Pass-1-only and Pass-2 `SpecGen v4`-only comparisons + `0.0 ULP` non-written audit.
  - `run-h1-arm`: Live `H1 154q` single-arm run (`quota48` or `c1se`) vs `h1-pass2` Pass-1 baseline.
  - `run-w1-c3np-pass2`: Live `W1 C3/np 97q` (both `full` and `dbonly`, `gate=0.25` and `gate=1.0`),
    measuring Pass-1 vs `SpecGen v4` vs 3-way (`IsoRefine v2 + Modular NP v2 + SpecGen v4`) + `IsoDiff-v2`.
  - `run-w1-c3np-arm`: Live `W1 C3/np 97q` single-arm run (`quota48` or `c1se`).
  - `run-w1-c1-32q`: Live `W1 C1 32q` (`64/16/16` baseline vs `--c1-se-inject`).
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.common_key import (  # noqa: E402
    CommonKeyBundle,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
    score_common_key_on_slot_fill,
)
from casmi.v8_unify.decision import prepare_slot_fill_with_scored_slate  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_w1_held_panel,
    resolve_metric_keys,
)
from casmi.v10_native.serve import select_v10_native_slate  # noqa: E402
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402

MAIN = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN / "data")
WORKTREE_ROOT = _REPO_ROOT
DEFAULT_OUT = DATA / "tmp/v13_live_c3_verify_20261204"

# Active v13 champion stack (exact v12-Grand 6x SpecUni + orthogonal physics + v13_hyb_ep1 + IsoDiff-v2 ep1)
SPECUNI_6M: tuple[Path, ...] = (
    MAIN / "runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt",
    MAIN / "runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt",
    MAIN / "runs/specuni/v25_freshtrunk_sev2_pf3/ema_stage2b.pt",
    MAIN / "runs/specuni/v7_arch_sev2_pf3/ema_stage2b.pt",
    MAIN / "runs/specuni/data10x_v3_sev2_pf3/ema_stage2b.pt",
    MAIN / "runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt",
)
C1_CKPT = MAIN / "runs/c1_matcher/peakformer_v3/best.pt"
SPECEMBED_CKPT = MAIN / "runs/analogs/specembed_ann_v2/best.pt"
SPECEMBED_IDX = DATA / "cache/specembed_ann_v2_library_open_v2"
LIB_OPEN = DATA / "library_open_v2"
FLASH_CORPUS = DATA / "library"
PKG_V7 = DATA / "tmp/kaggle_c3_live_20261126/package-v7"
E2E_CKPT = MAIN / "runs/isoformer/e2e_v2_10x_zeroce/best.pt"
TCV3_CKPT = MAIN / "runs/treecross/v3_sev2_rag/ema_best.pt"
FWD5_CKPT = MAIN / "runs/forward/v5_10x_zeroce/ema_best.pt"
FWD45_CKPT = MAIN / "runs/forward/v45-hybrid-dag/ema_fixed.pt"
ISODIFF_CKPT = MAIN / "runs/isodiff_v2/epoch1_v4clean.pt"
V13_BUNDLE = WORKTREE_ROOT / "configs/v13_hyb_ep1_bundle.json"
SLOT_FILL_WEIGHTS = DATA / "tmp/kaggle_20261122/stage/kaggle/casmi-writer-c2-slotfill/slot_fill.json"
FH_WRITER_CKPT = PKG_V7 / "engines/writer_v5/best_bf16.pt"
FH_INDEX_DIR = PKG_V7 / "formula/index"
DB_STRUCTURES = DATA / "db/structures.parquet"
INV_CKPT = DATA / "kaggle/casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix/data/models/inverse.pt"

# Pass-2 C3 Writers (v13)
SPECGEN_V4_CKPT = MAIN / "runs/specgen/v4_analog_maxrl/best.pt"
SPECGEN_V4_DONOR_STORE = DATA / "cache/specgen_v4_donor_store_v4clean"
ISOREFINE_V2_CKPT = MAIN / "runs/isorefine/v2_cotrain_ls0/best.pt"
MODULAR_NP_CKPT = MAIN / "runs/modular_np/donor_retriever_v1/best.pt"
MODULAR_NP_BANK_V4CLEAN = DATA / "tmp/modular_np_v2_20261204/donor_bank_v4clean"

H1_WRITER_WORK = DATA / "tmp/v8_release_20261129/dryrun_h1/writer_work"
H1_TEST_DIR = DATA / "tmp/lead/h1e2e/run/tree/data/test"


def _write_sample_csv(path: Path, molecule_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in molecule_ids:
            w.writerow([mid, "CCO"])


def _eval_top25(
    top25: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    workers: int = 4,
    scored_slate: pl.DataFrame | None = None,
) -> dict[str, object]:
    """Evaluate exact MRR@25, Top-1/5/10/25 recall, and per-qid RR dict."""
    t_df = owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String)).sort("qid")
    rr_arr, rk_raw, _ = eval_issued_rr(top25, t_df, workers=workers)
    rr_arr = np.asarray(rr_arr, dtype=np.float64)
    rk_raw = np.asarray(rk_raw, dtype=np.int64)
    rk_arr = np.where(rk_raw > 0, rk_raw, 9999)
    qids_ord = t_df["qid"].to_list()
    per_q = {int(q): float(r) for q, r in zip(qids_ord, rr_arr.tolist(), strict=True)}
    per_rk = {int(q): int(rk) for q, rk in zip(qids_ord, rk_arr.tolist(), strict=True)}
    out: dict[str, object] = {
        "n_q": int(len(qids_ord)),
        "mrr25": round(float(np.mean(rr_arr)), 5) if rr_arr.size else 0.0,
        "top1": int((rk_arr == 1).sum()),
        "top5": int((rk_arr <= 5).sum()),
        "top10": int((rk_arr <= 10).sum()),
        "top25": int((rk_arr <= 25).sum()),
        "top1_rate": round(float((rk_arr == 1).mean()), 4) if rr_arr.size else 0.0,
        "top25_rate": round(float((rk_arr <= 25).mean()), 4) if rr_arr.size else 0.0,
        "per_q_rr": per_q,
        "per_q_rank": per_rk,
    }
    if scored_slate is not None and not scored_slate.is_empty():
        # Compute written@1 / written@25 / hyp@1 by matching top25 SMILES back to scored_slate
        w_map: dict[tuple[int, str], bool] = {}
        h_map: dict[tuple[int, str], bool] = {}
        for q, sm, w_f, h_f in scored_slate.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("smiles").cast(pl.String),
            pl.col("written").fill_null(False) if "written" in scored_slate.columns else pl.lit(False),
            pl.col("hyp").fill_null(False) if "hyp" in scored_slate.columns else pl.lit(False),
        ).iter_rows():
            k = (int(q), str(sm))
            if w_f:
                w_map[k] = True
            if h_f:
                h_map[k] = True
        w1 = w25 = h1 = 0
        for q, sm_list in top25.select("qid", "smiles").iter_rows():
            qi = int(q)
            if not sm_list:
                continue
            if w_map.get((qi, str(sm_list[0])), False):
                w1 += 1
            if h_map.get((qi, str(sm_list[0])), False):
                h1 += 1
            if any(w_map.get((qi, str(s)), False) for s in sm_list[:25]):
                w25 += 1
        n_tot = max(1, top25.height)
        out["written_at_1"] = int(w1)
        out["written_at_25"] = int(w25)
        out["hyp_at_1"] = int(h1)
        out["hyp_at_1_rate"] = round(h1 / n_tot, 4)
        out["written_at_1_rate"] = round(w1 / n_tot, 4)
        out["written_at_25_rate"] = round(w25 / n_tot, 4)
    return out


def _paired_summary(arm_eval: dict[str, object], base_eval: dict[str, object]) -> dict[str, object]:
    a_rr: dict[int, float] = arm_eval["per_q_rr"]  # type: ignore[assignment]
    b_rr: dict[int, float] = base_eval["per_q_rr"]  # type: ignore[assignment]
    a_rk: dict[int, int] = arm_eval["per_q_rank"]  # type: ignore[assignment]
    b_rk: dict[int, int] = base_eval["per_q_rank"]  # type: ignore[assignment]
    qids = sorted(set(a_rr) & set(b_rr))
    diffs = np.asarray([a_rr[q] - b_rr[q] for q in qids], dtype=np.float64)
    rescues = int((diffs > 1e-12).sum())
    harms = int((diffs < -1e-12).sum())
    r1_rescues = sum(1 for q in qids if a_rk[q] == 1 and b_rk[q] != 1)
    r1_harms = sum(1 for q in qids if b_rk[q] == 1 and a_rk[q] != 1)
    # 5,000-draw paired bootstrap CI
    rng = np.random.default_rng(20261204)
    if len(diffs) > 1:
        idx = rng.integers(0, len(diffs), size=(5000, len(diffs)))
        bs = diffs[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    else:
        ci_lo = ci_hi = float(diffs.mean()) if diffs.size else 0.0
    return {
        "n_q": len(qids),
        "delta_mrr25": round(float(diffs.mean()), 5) if diffs.size else 0.0,
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "rescues": rescues,
        "harms": harms,
        "r1_rescues": r1_rescues,
        "r1_harms": r1_harms,
        "rescued_qids": [q for q in qids if a_rr[q] - b_rr[q] > 1e-12][:20],
        "harmed_qids": [q for q in qids if a_rr[q] - b_rr[q] < -1e-12][:20],
    }


def _audit_pass1_nonwritten_0ulp(pass1_path: Path, merged_path: Path) -> dict[str, object]:
    """Verify exact 0.0 ULP preservation of Pass-1 non-written scores after Pass-2 merge."""
    p1 = pl.read_parquet(pass1_path)
    p2 = pl.read_parquet(merged_path)
    p1_nw = p1.filter(~pl.col("written").fill_null(False))
    p2_nw = p2.filter(~pl.col("written").fill_null(False))
    key_c = "metric_key" if ("metric_key" in p1_nw.columns and "metric_key" in p2_nw.columns) else "ik14"
    check_cols = [
        c
        for c in (
            "specuni_rag",
            "specuni_norag",
            "specuni_fwd",
            "specuni_p_absent",
            "phys_e2e_tta",
            "phys_tc_tta_norag",
            "phys_tc_rag",
            "fwd5_lce_bilat",
            "fwd5_stock_bilat",
            "phys_fwd45_tta",
            "c1_prob",
        )
        if c in p1_nw.columns and c in p2_nw.columns
    ]
    j = p1_nw.select("qid", key_c, *[pl.col(c).cast(pl.Float64).alias(f"p1_{c}") for c in check_cols]).join(
        p2_nw.select("qid", key_c, *[pl.col(c).cast(pl.Float64).alias(f"p2_{c}") for c in check_cols]),
        on=["qid", key_c],
        how="inner",
    )
    max_diffs: dict[str, float] = {}
    for c in check_cols:
        a = j[f"p1_{c}"].to_numpy()
        b = j[f"p2_{c}"].to_numpy()
        fin = np.isfinite(a) & np.isfinite(b)
        max_diffs[c] = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
    all_zero = all(v == 0.0 for v in max_diffs.values())
    return {
        "p1_nonwritten_rows": int(p1_nw.height),
        "p2_nonwritten_rows": int(p2_nw.height),
        "matched_rows": int(j.height),
        "all_exact_zero_ulp": bool(all_zero),
        "max_abs_diff": max_diffs,
    }


def _check_slate_truth_reach(
    slate: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    workers: int = 4,
    only_written: bool = False,
) -> dict[str, object]:
    """Check how many owner truths appear in `slate` (by canonical metric_key)."""
    sub = slate.filter(pl.col("written").fill_null(False)) if only_written else slate
    if sub.is_empty():
        return {"n_hit": 0, "n_total": int(owners.height), "hit_qids": []}
    smis = sub["smiles"].drop_nulls().unique().to_list()
    km = resolve_metric_keys(smis, workers=workers)
    sub_mk = sub.with_columns(
        pl.coalesce(
            [
                pl.col("smiles").replace_strict(km, default=None),
                pl.col("metric_key").cast(pl.String) if "metric_key" in sub.columns else pl.lit(None, dtype=pl.String),
                pl.col("ik14").cast(pl.String),
            ]
        ).alias("__mk")
    )
    tmap = dict(owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String)).iter_rows())
    hits = (
        sub_mk.with_columns(pl.col("qid").cast(pl.Int64).replace_strict(tmap, default="").alias("__tk"))
        .filter((pl.col("__mk") == pl.col("__tk")) | (pl.col("ik14").cast(pl.String) == pl.col("__tk")))["qid"]
        .unique()
        .sort()
        .to_list()
    )
    return {"n_hit": len(hits), "n_total": int(owners.height), "hit_qids": [int(q) for q in hits]}


def _extract_peak_vram_gib(rec: dict) -> float:
    vals: list[float] = []
    for sh in rec.get("shards") or []:
        for k in ("specuni", "c1_live", "orthogonal_physics"):
            d = sh.get(k)
            if isinstance(d, dict) and d.get("peak_vram_gib") is not None:
                vals.append(float(d["peak_vram_gib"]))
    iso = rec.get("isodiff_v2")
    if isinstance(iso, dict) and iso.get("peak_vram_gib") is not None:
        vals.append(float(iso["peak_vram_gib"]))
    sg = rec.get("specgen_v4")
    if isinstance(sg, dict):
        for sub_k in ("decode", "isorefine_v2", "modular_np_v2"):
            sub = sg.get(sub_k)
            if isinstance(sub, dict):
                st = sub.get("stats") if "stats" in sub else sub
                if isinstance(st, dict) and st.get("peak_vram_gib") is not None:
                    vals.append(float(st["peak_vram_gib"]))
    return round(max(vals, default=0.0), 3)


def _run_v10_stage(
    *,
    writer_work: Path,
    test_dir: Path,
    sample_csv: Path,
    work_dir: Path,
    workers: int = 4,
    k_member: int = 64,
    k_edit: int = 16,
    k_written: int = 16,
    member_rank_col: str = "release",
    c1_se_inject: bool = False,
    quarantine: bool = True,
    rag_c1_exclude_json: Path | None = None,
    enable_isorefine: bool = False,
    enable_modular_np: bool = False,
    enable_specgen: bool = False,
    c3_gate_frac: float = 0.25,
    enable_isodiff: bool = True,
    flash_corpus_dir: Path | None = FLASH_CORPUS,
) -> dict:
    cmd = [
        sys.executable,
        "-B",
        str(WORKTREE_ROOT / "scripts/v10_release/run_v10_stage.py"),
        "--writer-work", str(writer_work),
        "--test-dir", str(test_dir),
        "--library-gnps", str(LIB_OPEN),
        "--specuni-ckpt", ",".join(str(p) for p in SPECUNI_6M),
        "--c1-ckpt", str(C1_CKPT),
        "--c1-min-prob", "0.80",
        "--quarantine" if quarantine else "--no-quarantine",
        "--specembed-ckpt", str(SPECEMBED_CKPT),
        "--specembed-index", str(SPECEMBED_IDX),
        "--sample", str(sample_csv),
        "--work", str(work_dir),
        "--workers", str(workers),
        "--top-k", "96",
        "--k-member", str(k_member),
        "--k-edit", str(k_edit),
        "--k-written", str(k_written),
        "--member-rank-col", str(member_rank_col),
        "--chunk-k", "32",
        "--batch-queries", "2",
        "--max-scans", "16",
        "--devices", "0",
        "--w-s2", "0.0",
        "--v11-unify-bundle", str(V13_BUNDLE),
        "--slot-fill-weights", str(SLOT_FILL_WEIGHTS),
        "--ortho-package-v7", str(PKG_V7),
        "--ortho-e2e-ckpt", str(E2E_CKPT),
        "--ortho-w-e2e", "0.25",
        "--ortho-e2e-tta-mode", "fast_v2_step_e3_nan",
        "--ortho-e2e-max-candidates", "64",
        "--ortho-tc-ckpt", str(TCV3_CKPT),
        "--ortho-w-tc", "0.10",
        "--ortho-tc-use-rag",
        "--ortho-tc-no-tta",
        "--ortho-fwd5-ckpt", str(FWD5_CKPT),
        "--ortho-w-fwd40", "0.25",
        "--ortho-fwd5-latent-ce",
        "--ortho-fwd45-ckpt", str(FWD45_CKPT),
        "--ortho-w-fwd45", "0.15",
        "--consensus-mode", "v10_linear",
        "--fh-writer-ckpt", str(FH_WRITER_CKPT),
        "--fh-index-dir", str(FH_INDEX_DIR),
        "--fh-db-structures", str(DB_STRUCTURES),
        "--fh-inverse-ckpt", str(INV_CKPT),
        "--fh-rescue-top-k", "3",
        "--fh-rescue-min-prob", "0.05",
        "--fh-max-rescue-per-query", "24",
        "--fh-max-total-k", "112",
    ]
    if flash_corpus_dir is not None:
        cmd.extend(["--flash-corpus-dir", str(flash_corpus_dir)])
    if c1_se_inject:
        cmd.extend(["--c1-se-inject", "--c1-se-max-inject", "5", "--c1-se-min-cos", "0.55"])
    if rag_c1_exclude_json is not None:
        cmd.extend(["--rag-c1-exclude-keys-json", str(rag_c1_exclude_json)])
    if enable_isodiff:
        cmd.extend(["--isodiff-v2-ckpt", str(ISODIFF_CKPT), "--isodiff-v2-top-k", "8"])
    if enable_specgen:
        cmd.extend(
            [
                "--specgen-v4-ckpt", str(SPECGEN_V4_CKPT),
                "--specgen-v4-donor-store", str(SPECGEN_V4_DONOR_STORE),
                "--specgen-v4-specembed-ckpt", str(SPECEMBED_CKPT),
                "--specgen-v4-c3-gate-frac", str(c3_gate_frac),
                "--specgen-v4-k-written", "16",
                "--specgen-v4-k-written-empty-db", "48",
                "--specgen-v4-split-mode", "iso",
            ]
        )
    if enable_isorefine:
        cmd.extend(
            [
                "--isorefine-v2-ckpt", str(ISOREFINE_V2_CKPT),
                "--isorefine-v2-c3-gate-frac", str(c3_gate_frac),
                "--isorefine-v2-k-written", "32",
                "--isorefine-v2-split-mode", "iso",
            ]
        )
    if enable_modular_np:
        cmd.extend(
            [
                "--modular-np-retriever-ckpt", str(MODULAR_NP_CKPT),
                "--modular-np-donor-bank", str(MODULAR_NP_BANK_V4CLEAN),
                "--modular-np-db-structures", str(DB_STRUCTURES),
                "--modular-np-k-written", "16",
                "--modular-np-v4-clean",
            ]
        )

    env = {
        **os.environ,
        "CASMI_SRC": str(WORKTREE_ROOT / "src"),
        "PYTHONPATH": str(WORKTREE_ROOT / "src"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if work_dir.is_dir() and not ((work_dir / "v10_stage_receipt.json").is_file() and (work_dir / "serve/top25.parquet").is_file()):
        import shutil

        shutil.rmtree(work_dir)
    if (work_dir / "v10_stage_receipt.json").is_file() and (work_dir / "serve/top25.parquet").is_file():
        return json.loads((work_dir / "v10_stage_receipt.json").read_text())

    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True)
    rec = json.loads((work_dir / "v10_stage_receipt.json").read_text())
    rec["_outer_wall_s"] = round(time.monotonic() - t0, 2)
    return rec


def _score_commonkey_from_slate(
    slots_df: pl.DataFrame,
    scored_slate: pl.DataFrame,
    pack_queries: pl.DataFrame,
    query_store_dir: Path,
    *,
    with_isodiff: bool = True,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict]:
    """Run exact `configs/v13_hyb_ep1_bundle.json` CommonKey scoring on `(slots_df, scored_slate)`."""
    ck_bundle = CommonKeyBundle.load(V13_BUNDLE)
    if not with_isodiff and ck_bundle.isodiff_arbitration is not None:
        from dataclasses import replace

        ck_bundle = replace(ck_bundle, isodiff_arbitration=replace(ck_bundle.isodiff_arbitration, enabled=False))
    sf_weights = slotfill.Weights.load(SLOT_FILL_WEIGHTS)
    active_qids = sorted(
        set(int(q) for q in slots_df["qid"].unique().to_list())
        | set(int(q) for q in scored_slate["qid"].unique().to_list())
    )
    qmeta = extract_query_meta_from_store(
        pack_queries.filter(pl.col("qid").is_in(active_qids)),
        SpectrumStore(query_store_dir),
    )
    top25, _, _, diag, _ = score_common_key_on_slot_fill(
        slots_df,
        scored_slate,
        ck_bundle,
        sf_weights,
        query_meta=qmeta,
        k=25,
        workers=workers,
        strict_required_engines=True,
    )
    return top25, diag


def _diagnose_written_vs_edits_commonkey(
    slots_df: pl.DataFrame,
    scored_slate: pl.DataFrame,
    owners: pl.DataFrame,
    *,
    workers: int = 4,
) -> dict[str, object]:
    """Mechanistic audit of Pass-2 `written=True` rows inside CommonKey (`m_base`, `f0_missing`, `ut_h`, `pi_slate`)."""
    ck_bundle = CommonKeyBundle.load(V13_BUNDLE)
    sf_w = slotfill.Weights.load(SLOT_FILL_WEIGHTS)
    pruned = slots_df.filter(~pl.col("written").fill_null(False)) if "written" in slots_df.columns else slots_df
    work, km, _, n_resc, n_wr = prepare_slot_fill_with_scored_slate(
        pruned,
        scored_slate,
        pure_physics=ck_bundle.pure_physics,
        workers=workers,
        strict_required_engines=True,
        context="diag-written",
    )
    common, _ = dedupe_to_common_keys(work, key_map=km, workers=workers)
    mod_wf, _, hm_wf, _ = ck_bundle.arm1_within_formula.apply_to_slots(
        common, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
    )
    feat = slotfill.features(mod_wf)
    mb = slotfill.score(feat, sf_w)
    diag_df = common.select(
        "qid", "metric_key", "ik14", "smiles", "is_member", "is_edit", "is_written"
    ).with_columns(
        pl.Series("hm_wf", hm_wf, dtype=pl.Float64),
        pl.Series("p_phys_q", mod_wf["__p_phys_q"].to_numpy(), dtype=pl.Float64),
    )
    # Align mb by (qid, metric_key) since slotfill.features sorts by (qid, release)
    feat_mb = feat.select("qid", "metric_key", pl.Series("m_base", mb, dtype=pl.Float64)).unique(
        ["qid", "metric_key"], keep="first"
    )
    diag_df = diag_df.join(feat_mb, on=["qid", "metric_key"], how="left")

    tmap = dict(owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String)).iter_rows())
    wr_rows = diag_df.filter(pl.col("is_written"))
    ed_rows = diag_df.filter(pl.col("is_edit") & ~pl.col("is_written"))
    wr_truth = wr_rows.with_columns(pl.col("qid").replace_strict(tmap, default="").alias("__tk")).filter(
        (pl.col("metric_key") == pl.col("__tk")) | (pl.col("ik14") == pl.col("__tk"))
    )
    q_stats = []
    for r in wr_truth.iter_rows(named=True):
        q = int(r["qid"])
        q_ed = ed_rows.filter(pl.col("qid") == q)
        q_wr = wr_rows.filter(pl.col("qid") == q)
        ed_max_hm = float(q_ed["hm_wf"].max()) if not q_ed.is_empty() else float("nan")
        ed_max_mb = float(q_ed["m_base"].max()) if not q_ed.is_empty() else float("nan")
        wr_rk_hm = int((q_wr["hm_wf"] > r["hm_wf"]).sum()) + 1
        all_h = diag_df.filter((pl.col("qid") == q) & (pl.col("is_edit") | pl.col("is_written")))
        all_h_rk = int((all_h["hm_wf"] > r["hm_wf"]).sum()) + 1
        all_h_phys_rk = int((all_h["p_phys_q"] > r["p_phys_q"]).sum()) + 1
        q_stats.append(
            {
                "qid": q,
                "wr_m_base": round(float(r["m_base"]), 3) if r["m_base"] is not None else None,
                "wr_hm_wf": round(float(r["hm_wf"]), 3) if np.isfinite(r["hm_wf"]) else None,
                "wr_p_phys_q": round(float(r["p_phys_q"]), 3) if np.isfinite(r["p_phys_q"]) else None,
                "ed_max_mb": round(ed_max_mb, 3) if np.isfinite(ed_max_mb) else None,
                "ed_max_hm": round(ed_max_hm, 3) if np.isfinite(ed_max_hm) else None,
                "rank_among_written": wr_rk_hm,
                "rank_among_all_hyps_hm": all_h_rk,
                "rank_among_all_hyps_phys": all_h_phys_rk,
            }
        )
    return {
        "n_written_in_common": int(wr_rows.height),
        "n_written_truths_in_common": int(wr_truth.height),
        "written_mb_median": round(float(wr_rows["m_base"].median()), 3) if not wr_rows.is_empty() else None,
        "edit_mb_max_median": round(float(ed_rows.group_by("qid").agg(pl.col("m_base").max())["m_base"].median()), 3)
        if not ed_rows.is_empty()
        else None,
        "written_truth_examples": q_stats[:25],
    }


def _slice_spectrum_store(src_dir: Path, dst_dir: Path, q_df: pl.DataFrame) -> pl.DataFrame:
    """Materialize a compact `SpectrumStore` holding ONLY scans referenced by `q_df` and remap scan IDs."""
    src_st = SpectrumStore(src_dir)
    used_ids = sorted(
        {
            int(s)
            for sp in q_df["spectra"].to_list()
            if sp
            for s in sp
            if 0 <= int(s) < len(src_st)
        }
    )
    remap = {old_i: new_i for new_i, old_i in enumerate(used_ids)}
    if dst_dir.is_symlink():
        dst_dir.unlink()
    elif dst_dir.is_dir():
        import shutil

        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "adducts.txt").write_text((src_dir / "adducts.txt").read_text())

    mz_parts: list[np.ndarray] = []
    int_parts: list[np.ndarray] = []
    lens: list[int] = []
    for old_i in used_ids:
        a, b = int(src_st.peak_off[old_i]), int(src_st.peak_off[old_i + 1])
        mz_parts.append(np.asarray(src_st.mz[a:b], dtype=np.float64))
        int_parts.append(np.asarray(src_st.intensity[a:b], dtype=np.float32))
        lens.append(b - a)
    np.save(dst_dir / "mz.npy", np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float64))
    np.save(dst_dir / "intensity.npy", np.concatenate(int_parts) if int_parts else np.zeros(0, dtype=np.float32))
    np.save(dst_dir / "peak_off.npy", np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    idx_arr = np.asarray(used_ids, dtype=np.int64)
    np.save(dst_dir / "ce.npy", np.asarray(src_st.ce[idx_arr], dtype=np.float32))
    src_meta = pl.read_parquet(src_dir / "meta.parquet")
    src_meta[used_ids].write_parquet(dst_dir / "meta.parquet")

    remapped = [[remap[int(s)] for s in sp if int(s) in remap] for sp in q_df["spectra"].to_list()]
    return q_df.with_columns(pl.Series("spectra", remapped, dtype=pl.List(pl.Int64)))


def cmd_prep(out_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    inp = out_dir / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    v4_blocked = _load_v4_blocked_keys(DATA)

    # 1. H1 (154q)
    h1 = load_h1_panel(DATA)
    h1_qdf = pl.read_parquet(H1_TEST_DIR / "queries.parquet")
    h1_mids = h1_qdf["molecule_id"].cast(pl.String).to_list()
    _write_sample_csv(inp / "h1_sample_154q.csv", h1_mids)
    h1_excl = sorted(v4_blocked | set(h1.owners["truth_key"].drop_nulls().to_list()))
    (inp / "h1_v4_exclude.json").write_text(json.dumps(h1_excl))
    h1.owners.write_parquet(inp / "h1_owners.parquet")

    # 2. W1 C3/np (97q) + W1 C1 (32q = 13 missing from K=96 + 19 controls)
    w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
    w1_q_all = pl.read_parquet(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet").with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    w1_excl = sorted(v4_blocked | set(w1.owners["truth_key"].drop_nulls().to_list()))
    (inp / "w1_v4_exclude.json").write_text(json.dumps(w1_excl))

    # W1 C3/np 97q
    c3np_own = w1.owners.filter((pl.col("cls") == "C3") & (pl.col("pool") == "np")).sort("qid")
    q97 = c3np_own["qid"].to_list()
    c3np_own.write_parquet(inp / "w1_c3np_owners.parquet")
    s97 = w1.slots.filter(pl.col("qid").is_in(q97))
    s97_db = s97.filter(pl.col("member") & ~pl.col("written"))

    for tag, sdf in (("w1_c3np_full", s97), ("w1_c3np_dbonly", s97_db)):
        wdir = inp / tag / "writer_work"
        wdir.mkdir(parents=True, exist_ok=True)
        sdf.write_parquet(wdir / "slot_fill.parquet")

    c3np_tdir = inp / "w1_c3np_test"
    c3np_tdir.mkdir(parents=True, exist_ok=True)
    q97_df = (
        w1_q_all.filter(pl.col("qid").is_in(q97))
        .sort("qid")
        .with_columns(pl.format("W1_{}", pl.col("qid")).alias("molecule_id"))
    )
    q97_df = _slice_spectrum_store(DATA / "corpus/spectra_store", c3np_tdir / "spectra_store", q97_df)
    q97_df.write_parquet(c3np_tdir / "queries.parquet")
    _write_sample_csv(inp / "w1_c3np_sample_97q.csv", q97_df["molecule_id"].to_list())

    # W1 C1 32q: all missing-from-K96 (64/16/16 release) + 19 deterministic controls
    c1_own = w1.owners.filter(pl.col("cls") == "C1").sort("qid")
    c1_qids = c1_own["qid"].to_list()
    c1_slots = w1.slots.filter(pl.col("qid").is_in(c1_qids))
    c1_k96, _ = select_v10_native_slate(c1_slots, k=96, k_member=64, k_edit=16, k_written=16, workers=workers, keep_s2=True)
    c1_km = resolve_metric_keys(c1_k96["smiles"].drop_nulls().unique().to_list(), workers=workers)
    c1_k96_mk = c1_k96.with_columns(pl.col("smiles").replace_strict(c1_km, default="").alias("__mk"))
    c1_tmap = dict(c1_own.select("qid", "truth_key").iter_rows())
    hit_c1 = set(
        c1_k96_mk.with_columns(pl.col("qid").replace_strict(c1_tmap, default="").alias("__tk"))
        .filter((pl.col("__mk") == pl.col("__tk")) | (pl.col("ik14") == pl.col("__tk")))["qid"]
        .unique()
        .to_list()
    )
    miss_c1 = sorted(set(c1_qids) - hit_c1)
    ctrl_c1 = sorted(hit_c1)[: max(0, 32 - len(miss_c1))]
    q32_c1 = sorted(miss_c1 + ctrl_c1)
    c1_own32 = c1_own.filter(pl.col("qid").is_in(q32_c1)).sort("qid")
    c1_own32.write_parquet(inp / "w1_c1_32q_owners.parquet")
    (inp / "w1_c1_32q_meta.json").write_text(
        json.dumps({"miss_c1_qids": miss_c1, "ctrl_c1_qids": ctrl_c1, "all_qids": q32_c1}, indent=2) + "\n"
    )
    c1_wdir = inp / "w1_c1_32q/writer_work"
    c1_wdir.mkdir(parents=True, exist_ok=True)
    c1_slots.filter(pl.col("qid").is_in(q32_c1)).write_parquet(c1_wdir / "slot_fill.parquet")
    c1_tdir = inp / "w1_c1_32q/test"
    c1_tdir.mkdir(parents=True, exist_ok=True)
    q32_df = (
        w1_q_all.filter(pl.col("qid").is_in(q32_c1))
        .sort("qid")
        .with_columns(pl.format("W1C1_{}", pl.col("qid")).alias("molecule_id"))
    )
    q32_df = _slice_spectrum_store(DATA / "corpus/spectra_store", c1_tdir / "spectra_store", q32_df)
    q32_df.write_parquet(c1_tdir / "queries.parquet")
    _write_sample_csv(inp / "w1_c1_32q_sample.csv", q32_df["molecule_id"].to_list())

    summary = {
        "h1_q": int(h1.owners.height),
        "h1_v4_exclude": len(h1_excl),
        "w1_c3np_q": len(q97),
        "w1_c3np_full_rows": int(s97.height),
        "w1_c3np_dbonly_rows": int(s97_db.height),
        "w1_v4_exclude": len(w1_excl),
        "w1_c1_32q": len(q32_c1),
        "w1_c1_missing_k96": len(miss_c1),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    (inp / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def cmd_run_h1_pass2(out_dir: Path, workers: int) -> None:
    inp = out_dir / "inputs"
    h1_owners = pl.read_parquet(inp / "h1_owners.parquet")
    h1_slots = pl.read_parquet(H1_WRITER_WORK / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    h1_rk = pl.read_parquet(H1_WRITER_WORK / "ranked.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    h1_slots = h1_slots.join(
        h1_rk.select("qid", "ik14", "formula", pl.col("score").cast(pl.Float64).alias("s2")).unique(["qid", "ik14"], keep="first"),
        on=["qid", "ik14"],
        how="left",
    )

    with Scope() as scope:
        # 1. Full live end-to-end 3-way Pass-2 (IsoRefine v2 + Modular NP v2 + SpecGen v4) + IsoDiff-v2 ep1
        run_3way = out_dir / "h1_p2_3way"
        print("=== [H1 154q] Live 64/16/16 + Pass-2 3-way (IsoRefine v2 + Modular NP v2 + SpecGen v4) + IsoDiff-v2 ===", flush=True)
        rec_3way = _run_v10_stage(
            writer_work=H1_WRITER_WORK,
            test_dir=H1_TEST_DIR,
            sample_csv=inp / "h1_sample_154q.csv",
            work_dir=run_3way,
            workers=workers,
            k_member=64,
            k_edit=16,
            k_written=16,
            member_rank_col="release",
            quarantine=True,
            rag_c1_exclude_json=inp / "h1_v4_exclude.json",
            enable_isorefine=True,
            enable_modular_np=True,
            enable_specgen=True,
            c3_gate_frac=0.25,
            enable_isodiff=True,
        )

        p1_slate = pl.read_parquet(run_3way / "serve/pass1_scored_slate.parquet")
        p2_slate = pl.read_parquet(run_3way / "serve/scored_slate.parquet")
        pack_q = pl.read_parquet(run_3way / "packed_queries.parquet")
        top25_3way = pl.read_parquet(run_3way / "serve/top25.parquet")

        # Audit 0.0 ULP non-written preservation
        ulp_audit = _audit_pass1_nonwritten_0ulp(
            run_3way / "serve/pass1_scored_slate.parquet",
            run_3way / "serve/scored_slate.parquet",
        )

        # Evaluate Pass-1 ONLY (both with and without IsoDiff-v2 attached from p2_slate non-written rows?
        # Even cleaner: attach p2_slate's non-written iso_* OR run Pass-1-only IsoDiff-v2 cleanly on H1!
        # Wait: let's score Pass-1-only WITH IsoDiff-v2 by running score_isodiff_v2_top8_live on Pass-1 Top-8!)
        import torch

        from casmi.isodiff_v2.infer import score_isodiff_v2_top8_live
        from casmi.v8_unify.common_key import select_top_k_same_formula_finalists

        ck = CommonKeyBundle.load(V13_BUNDLE)
        sf_w = slotfill.Weights.load(SLOT_FILL_WEIGHTS)
        work_p1, km_p1, _, _, _ = prepare_slot_fill_with_scored_slate(
            h1_slots, p1_slate, pure_physics=ck.pure_physics, workers=workers, strict_required_engines=True
        )
        common_p1, km_p1 = dedupe_to_common_keys(work_p1, key_map=km_p1, workers=workers)
        qmeta_h1 = extract_query_meta_from_store(pack_q, SpectrumStore(H1_TEST_DIR / "spectra_store"))
        lp_p1, _, _ = ck.common_key_posterior.score(common_p1, ck.arm1_within_formula, sf_w, ck.novelty_model, query_meta=qmeta_h1)
        t8_p1 = select_top_k_same_formula_finalists(common_p1, lp_p1, top_roster=25, top_k=8)
        iso_p1, iso_p1_tel = score_isodiff_v2_top8_live(
            t8_p1, pack_q, H1_TEST_DIR / "spectra_store", ISODIFF_CKPT, FWD5_CKPT,
            torch.device("cuda"), run_3way / "p1_isodiff_eval", workers=workers, max_scans=16, max_width=8, force_fp16=True
        )
        iso_join = (
            iso_p1.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), "iso_delta", "iso_gate", "iso_score", "iso_bilat")
            .group_by(["qid", "metric_key"])
            .agg(pl.col("iso_delta").mean(), pl.col("iso_gate").mean(), pl.col("iso_score").mean(), pl.col("iso_bilat").mean())
        )
        p1_with_iso = p1_slate.join(iso_join, on=["qid", "metric_key"], how="left")
        top25_p1, diag_p1 = _score_commonkey_from_slate(h1_slots, p1_with_iso, pack_q, H1_TEST_DIR / "spectra_store", with_isodiff=True, workers=workers)
        top25_p1_noiso, _ = _score_commonkey_from_slate(h1_slots, p1_slate, pack_q, H1_TEST_DIR / "spectra_store", with_isodiff=False, workers=workers)
        top25_3way_noiso, _ = _score_commonkey_from_slate(
            h1_slots.filter(~pl.col("written").fill_null(False)), p2_slate, pack_q, H1_TEST_DIR / "spectra_store", with_isodiff=False, workers=workers
        )

        # Also check Pass-2 SpecGen v4 alone by running a lightweight Pass-2-only replay?
        # Even simpler: check H1's 9 shortlist misses in Pass-2 written rows!
        miss9 = [15, 16, 49, 55, 83, 98, 100, 118, 133]
        miss9_own = h1_owners.filter(pl.col("qid").is_in(miss9))
        p2_miss9_reach = _check_slate_truth_reach(p2_slate, miss9_own, workers=workers, only_written=True)
        p2_all_wr_reach = _check_slate_truth_reach(p2_slate, h1_owners, workers=workers, only_written=True)

        ev_p1 = _eval_top25(top25_p1, h1_owners, workers=workers, scored_slate=p1_slate)
        ev_p1_noiso = _eval_top25(top25_p1_noiso, h1_owners, workers=workers, scored_slate=p1_slate)
        ev_3way = _eval_top25(top25_3way, h1_owners, workers=workers, scored_slate=p2_slate)
        ev_3way_noiso = _eval_top25(top25_3way_noiso, h1_owners, workers=workers, scored_slate=p2_slate)

        diag_wr = _diagnose_written_vs_edits_commonkey(h1_slots, p2_slate, h1_owners, workers=workers)

        # Save Pass-1 top25 for downstream H1 arm comparisons
        top25_p1.write_parquet(out_dir / "h1_pass1_top25.parquet")

        def _strip_perq(d: dict) -> dict:
            return {k: v for k, v in d.items() if k not in ("per_q_rr", "per_q_rank")}

        report = {
            "panel": "H1_154q",
            "pass1_only": _strip_perq(ev_p1),
            "pass1_no_isodiff": _strip_perq(ev_p1_noiso),
            "pass2_3way": _strip_perq(ev_3way),
            "pass2_3way_no_isodiff": _strip_perq(ev_3way_noiso),
            "paired_3way_vs_p1": _paired_summary(ev_3way, ev_p1),
            "paired_isodiff_on_3way": _paired_summary(ev_3way, ev_3way_noiso),
            "paired_isodiff_on_p1": _paired_summary(ev_p1, ev_p1_noiso),
            "ulp_nonwritten_audit": ulp_audit,
            "miss9_written_reach": p2_miss9_reach,
            "all_written_reach": p2_all_wr_reach,
            "written_vs_edits_diag": diag_wr,
            "peak_vram_gib": _extract_peak_vram_gib(rec_3way),
            "wall_s": rec_3way.get("wall_s"),
            "outer_wall_s": rec_3way.get("_outer_wall_s"),
            "specgen_v4_tel": rec_3way.get("specgen_v4"),
            "isodiff_v2_tel": rec_3way.get("isodiff_v2"),
            "decision_p1": diag_p1,
            "decision_3way": (rec_3way.get("decision") or {}).get("v12_common_key"),
            "submission": rec_3way.get("submission"),
            "usage": scope.report(),
        }
        (out_dir / "h1_pass2_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("=== H1 154q PASS-2 VERIFICATION REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)


def cmd_run_h1_arm(out_dir: Path, arm: str, workers: int) -> None:
    inp = out_dir / "inputs"
    h1_owners = pl.read_parquet(inp / "h1_owners.parquet")
    with Scope() as scope:
        work = out_dir / f"h1_{arm}"
        if arm == "quota48":
            rec = _run_v10_stage(
                writer_work=H1_WRITER_WORK,
                test_dir=H1_TEST_DIR,
                sample_csv=inp / "h1_sample_154q.csv",
                work_dir=work,
                workers=workers,
                k_member=48,
                k_edit=24,
                k_written=24,
                member_rank_col="s2",
                quarantine=True,
                rag_c1_exclude_json=inp / "h1_v4_exclude.json",
                enable_isodiff=True,
            )
        elif arm == "c1se":
            rec = _run_v10_stage(
                writer_work=H1_WRITER_WORK,
                test_dir=H1_TEST_DIR,
                sample_csv=inp / "h1_sample_154q.csv",
                work_dir=work,
                workers=workers,
                k_member=64,
                k_edit=16,
                k_written=16,
                member_rank_col="release",
                c1_se_inject=True,
                quarantine=True,
                rag_c1_exclude_json=inp / "h1_v4_exclude.json",
                enable_isodiff=True,
            )
        else:
            raise ValueError(f"Unknown H1 arm: {arm}")

        top25 = pl.read_parquet(work / "serve/top25.parquet")
        slate = pl.read_parquet(work / "serve/scored_slate.parquet")
        ev = _eval_top25(top25, h1_owners, workers=workers, scored_slate=slate)
        paired = None
        p1_p = out_dir / "h1_pass1_top25.parquet"
        if p1_p.is_file():
            ev_p1 = _eval_top25(pl.read_parquet(p1_p), h1_owners, workers=workers)
            paired = _paired_summary(ev, ev_p1)
        c1_tel = None
        if rec.get("shards"):
            c1_tel = (rec["shards"][0].get("c1_live") or {}).get("c1_se_inject")
        report = {
            "panel": "H1_154q",
            "arm": arm,
            "metrics": {k: v for k, v in ev.items() if k not in ("per_q_rr", "per_q_rank")},
            "paired_vs_h1_pass1_64_16_16": paired,
            "c1_se_inject_tel": c1_tel,
            "peak_vram_gib": _extract_peak_vram_gib(rec),
            "wall_s": rec.get("wall_s"),
            "outer_wall_s": rec.get("_outer_wall_s"),
            "decision": (rec.get("decision") or {}).get("v12_common_key"),
            "submission": rec.get("submission"),
            "usage": scope.report(),
        }
        (out_dir / f"h1_{arm}_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"=== H1 154q ARM={arm} REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)


def cmd_run_w1_c3np_pass2(out_dir: Path, regime: str, gate_frac: float, workers: int) -> None:
    inp = out_dir / "inputs"
    owners = pl.read_parquet(inp / "w1_c3np_owners.parquet")
    w_dir = inp / (f"w1_c3np_{regime}") / "writer_work"
    t_dir = inp / "w1_c3np_test"
    sample_csv = inp / "w1_c3np_sample_97q.csv"
    excl_json = inp / "w1_v4_exclude.json"
    slots_df = pl.read_parquet(w_dir / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))

    tag = f"w1_c3np_{regime}_g{int(round(gate_frac * 100))}"
    with Scope() as scope:
        # 1. Full 3-way Pass-2 (IsoRefine v2 + Modular NP v2 + SpecGen v4) + IsoDiff-v2 ep1
        run_3way = out_dir / f"{tag}_3way"
        print(f"=== [W1 C3/np 97q {regime} gate={gate_frac}] Live 3-way Pass-2 + IsoDiff-v2 ===", flush=True)
        rec_3way = _run_v10_stage(
            writer_work=w_dir,
            test_dir=t_dir,
            sample_csv=sample_csv,
            work_dir=run_3way,
            workers=workers,
            k_member=64,
            k_edit=16,
            k_written=16,
            member_rank_col="release",
            quarantine=True,
            rag_c1_exclude_json=excl_json,
            enable_isorefine=True,
            enable_modular_np=True,
            enable_specgen=True,
            c3_gate_frac=gate_frac,
            enable_isodiff=True,
            flash_corpus_dir=None,
        )

        # 2. SpecGen v4 ALONE Pass-2 (exact matched comparison!)
        run_sg = out_dir / f"{tag}_sg4only"
        print(f"=== [W1 C3/np 97q {regime} gate={gate_frac}] Live SpecGen-v4-alone Pass-2 + IsoDiff-v2 ===", flush=True)
        rec_sg = _run_v10_stage(
            writer_work=w_dir,
            test_dir=t_dir,
            sample_csv=sample_csv,
            work_dir=run_sg,
            workers=workers,
            k_member=64,
            k_edit=16,
            k_written=16,
            member_rank_col="release",
            quarantine=True,
            rag_c1_exclude_json=excl_json,
            enable_isorefine=False,
            enable_modular_np=False,
            enable_specgen=True,
            c3_gate_frac=gate_frac,
            enable_isodiff=True,
            flash_corpus_dir=None,
        )

        # 3. Evaluate Pass-1 ONLY (with IsoDiff-v2 on Pass-1 Top-8!)
        import torch

        from casmi.isodiff_v2.infer import score_isodiff_v2_top8_live
        from casmi.v8_unify.common_key import select_top_k_same_formula_finalists

        p1_slate = pl.read_parquet(run_3way / "serve/pass1_scored_slate.parquet")
        p2_3w_slate = pl.read_parquet(run_3way / "serve/scored_slate.parquet")
        p2_sg_slate = pl.read_parquet(run_sg / "serve/scored_slate.parquet")
        pack_q = pl.read_parquet(run_3way / "packed_queries.parquet")

        ck = CommonKeyBundle.load(V13_BUNDLE)
        sf_w = slotfill.Weights.load(SLOT_FILL_WEIGHTS)
        work_p1, km_p1, _, _, _ = prepare_slot_fill_with_scored_slate(
            slots_df, p1_slate, pure_physics=ck.pure_physics, workers=workers, strict_required_engines=True
        )
        common_p1, _ = dedupe_to_common_keys(work_p1, key_map=km_p1, workers=workers)
        qmeta = extract_query_meta_from_store(pack_q, SpectrumStore(t_dir / "spectra_store"))
        lp_p1, _, _ = ck.common_key_posterior.score(common_p1, ck.arm1_within_formula, sf_w, ck.novelty_model, query_meta=qmeta)
        t8_p1 = select_top_k_same_formula_finalists(common_p1, lp_p1, top_roster=25, top_k=8)
        iso_p1, _ = score_isodiff_v2_top8_live(
            t8_p1, pack_q, t_dir / "spectra_store", ISODIFF_CKPT, FWD5_CKPT,
            torch.device("cuda"), run_3way / "p1_isodiff_eval", workers=workers, max_scans=16, max_width=8, force_fp16=True
        )
        iso_join = (
            iso_p1.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), "iso_delta", "iso_gate", "iso_score", "iso_bilat")
            .group_by(["qid", "metric_key"])
            .agg(pl.col("iso_delta").mean(), pl.col("iso_gate").mean(), pl.col("iso_score").mean(), pl.col("iso_bilat").mean())
        )
        p1_with_iso = p1_slate.join(iso_join, on=["qid", "metric_key"], how="left")
        top25_p1, diag_p1 = _score_commonkey_from_slate(slots_df, p1_with_iso, pack_q, t_dir / "spectra_store", with_isodiff=True, workers=workers)
        top25_3way = pl.read_parquet(run_3way / "serve/top25.parquet")
        top25_sg = pl.read_parquet(run_sg / "serve/top25.parquet")
        top25_3way_noiso, _ = _score_commonkey_from_slate(
            slots_df.filter(~pl.col("written").fill_null(False)), p2_3w_slate, pack_q, t_dir / "spectra_store", with_isodiff=False, workers=workers
        )

        ev_p1 = _eval_top25(top25_p1, owners, workers=workers, scored_slate=p1_slate)
        ev_sg = _eval_top25(top25_sg, owners, workers=workers, scored_slate=p2_sg_slate)
        ev_3w = _eval_top25(top25_3way, owners, workers=workers, scored_slate=p2_3w_slate)
        ev_3w_noiso = _eval_top25(top25_3way_noiso, owners, workers=workers, scored_slate=p2_3w_slate)

        from casmi.v10_native.specgen_serve import C3GateConfig, select_c3_gate_queries

        gate25_qids, _, gate25_stats = select_c3_gate_queries(p1_slate, C3GateConfig(enabled=True, max_frac=0.25))
        ulp_3w = _audit_pass1_nonwritten_0ulp(run_3way / "serve/pass1_scored_slate.parquet", run_3way / "serve/scored_slate.parquet")
        reach_3w = _check_slate_truth_reach(p2_3w_slate, owners, workers=workers, only_written=True)
        reach_sg = _check_slate_truth_reach(p2_sg_slate, owners, workers=workers, only_written=True)
        diag_wr = _diagnose_written_vs_edits_commonkey(slots_df, p2_3w_slate, owners, workers=workers)

        if regime == "full":
            top25_p1.write_parquet(out_dir / "w1_c3np_full_pass1_top25.parquet")

        def _strip(d: dict) -> dict:
            return {k: v for k, v in d.items() if k not in ("per_q_rr", "per_q_rank")}

        report = {
            "panel": f"W1_C3np_97q_{regime}",
            "gate_frac": gate_frac,
            "prod_gate25_diag": {"n_gated": len(gate25_qids), "stats": gate25_stats},
            "pass1_only": _strip(ev_p1),
            "pass2_specgen_v4_only": _strip(ev_sg),
            "pass2_3way": _strip(ev_3w),
            "pass2_3way_no_isodiff": _strip(ev_3w_noiso),
            "paired_3way_vs_p1": _paired_summary(ev_3w, ev_p1),
            "paired_3way_vs_sg4": _paired_summary(ev_3w, ev_sg),
            "paired_sg4_vs_p1": _paired_summary(ev_sg, ev_p1),
            "paired_isodiff_on_3way": _paired_summary(ev_3w, ev_3w_noiso),
            "written_reach_3way": reach_3w,
            "written_reach_sg4": reach_sg,
            "ulp_nonwritten_audit": ulp_3w,
            "written_vs_edits_diag": diag_wr,
            "peak_vram_gib_3way": _extract_peak_vram_gib(rec_3way),
            "peak_vram_gib_sg4": _extract_peak_vram_gib(rec_sg),
            "wall_s_3way": rec_3way.get("wall_s"),
            "wall_s_sg4": rec_sg.get("wall_s"),
            "specgen_tel_3way": rec_3way.get("specgen_v4"),
            "specgen_tel_sg4": rec_sg.get("specgen_v4"),
            "isodiff_tel_3way": rec_3way.get("isodiff_v2"),
            "decision_p1": diag_p1,
            "decision_3way": (rec_3way.get("decision") or {}).get("v12_common_key"),
            "decision_sg4": (rec_sg.get("decision") or {}).get("v12_common_key"),
            "submission_3way": rec_3way.get("submission"),
            "usage": scope.report(),
        }
        (out_dir / f"{tag}_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"=== W1 C3/np {regime} gate={gate_frac} REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)


def cmd_run_w1_c3np_arm(out_dir: Path, arm: str, workers: int) -> None:
    inp = out_dir / "inputs"
    owners = pl.read_parquet(inp / "w1_c3np_owners.parquet")
    w_dir = inp / "w1_c3np_full/writer_work"
    t_dir = inp / "w1_c3np_test"
    sample_csv = inp / "w1_c3np_sample_97q.csv"
    excl_json = inp / "w1_v4_exclude.json"

    with Scope() as scope:
        work = out_dir / f"w1_c3np_{arm}"
        if arm == "quota48":
            rec = _run_v10_stage(
                writer_work=w_dir,
                test_dir=t_dir,
                sample_csv=sample_csv,
                work_dir=work,
                workers=workers,
                k_member=48,
                k_edit=24,
                k_written=24,
                member_rank_col="s2",
                quarantine=True,
                rag_c1_exclude_json=excl_json,
                enable_isodiff=True,
                flash_corpus_dir=None,
            )
        elif arm == "c1se":
            rec = _run_v10_stage(
                writer_work=w_dir,
                test_dir=t_dir,
                sample_csv=sample_csv,
                work_dir=work,
                workers=workers,
                k_member=64,
                k_edit=16,
                k_written=16,
                member_rank_col="release",
                c1_se_inject=True,
                quarantine=True,
                rag_c1_exclude_json=excl_json,
                enable_isodiff=True,
                flash_corpus_dir=None,
            )
        else:
            raise ValueError(f"Unknown W1 C3/np arm: {arm}")

        top25 = pl.read_parquet(work / "serve/top25.parquet")
        slate = pl.read_parquet(work / "serve/scored_slate.parquet")
        ev = _eval_top25(top25, owners, workers=workers, scored_slate=slate)
        paired = None
        p1_p = out_dir / "w1_c3np_full_pass1_top25.parquet"
        if p1_p.is_file():
            ev_p1 = _eval_top25(pl.read_parquet(p1_p), owners, workers=workers)
            paired = _paired_summary(ev, ev_p1)
        c1_tel = (rec["shards"][0].get("c1_live") or {}).get("c1_se_inject") if rec.get("shards") else None
        report = {
            "panel": "W1_C3np_97q_full",
            "arm": arm,
            "metrics": {k: v for k, v in ev.items() if k not in ("per_q_rr", "per_q_rank")},
            "paired_vs_pass1_64_16_16": paired,
            "c1_se_inject_tel": c1_tel,
            "peak_vram_gib": _extract_peak_vram_gib(rec),
            "wall_s": rec.get("wall_s"),
            "outer_wall_s": rec.get("_outer_wall_s"),
            "decision": (rec.get("decision") or {}).get("v12_common_key"),
            "submission": rec.get("submission"),
            "usage": scope.report(),
        }
        (out_dir / f"w1_c3np_{arm}_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"=== W1 C3/np 97q ARM={arm} REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)


def cmd_run_w1_c1_32q(out_dir: Path, workers: int) -> None:
    inp = out_dir / "inputs"
    owners = pl.read_parquet(inp / "w1_c1_32q_owners.parquet")
    meta = json.loads((inp / "w1_c1_32q_meta.json").read_text())
    miss_q = set(int(q) for q in meta["miss_c1_qids"])
    w_dir = inp / "w1_c1_32q/writer_work"
    t_dir = inp / "w1_c1_32q/test"
    sample_csv = inp / "w1_c1_32q_sample.csv"

    with Scope() as scope:
        # Baseline (c1_se_inject=False, quarantine=True, exclude_same_lib=True)
        w_base = out_dir / "w1_c1_32q_base"
        if (w_base / "v10_stage_receipt.json").is_file() and (w_base / "serve/top25.parquet").is_file():
            rec_base = json.loads((w_base / "v10_stage_receipt.json").read_text())
        else:
            rec_base = _run_v10_stage(
                writer_work=w_dir,
                test_dir=t_dir,
                sample_csv=sample_csv,
                work_dir=w_base,
                workers=workers,
                k_member=64,
                k_edit=16,
                k_written=16,
                member_rank_col="release",
                c1_se_inject=False,
                quarantine=True,
                enable_isodiff=True,
                flash_corpus_dir=None,
            )
        # Treatment (c1_se_inject=True, quarantine=True, exclude_same_lib=True)
        w_inj = out_dir / "w1_c1_32q_c1se"
        if (w_inj / "v10_stage_receipt.json").is_file() and (w_inj / "serve/top25.parquet").is_file():
            rec_inj = json.loads((w_inj / "v10_stage_receipt.json").read_text())
        else:
            rec_inj = _run_v10_stage(
                writer_work=w_dir,
                test_dir=t_dir,
                sample_csv=sample_csv,
                work_dir=w_inj,
                workers=workers,
                k_member=64,
                k_edit=16,
                k_written=16,
                member_rank_col="release",
                c1_se_inject=True,
                quarantine=True,
                enable_isodiff=True,
                flash_corpus_dir=None,
            )

        ev_base = _eval_top25(pl.read_parquet(w_base / "serve/top25.parquet"), owners, workers=workers)
        ev_inj = _eval_top25(pl.read_parquet(w_inj / "serve/top25.parquet"), owners, workers=workers)
        own_miss = owners.filter(pl.col("qid").is_in(sorted(miss_q)))
        ev_miss_base = _eval_top25(pl.read_parquet(w_base / "serve/top25.parquet"), own_miss, workers=workers)
        ev_miss_inj = _eval_top25(pl.read_parquet(w_inj / "serve/top25.parquet"), own_miss, workers=workers)
        c1_tel = (rec_inj["shards"][0].get("c1_live") or {}).get("c1_se_inject") if rec_inj.get("shards") else None

        def _strip(d: dict) -> dict:
            return {k: v for k, v in d.items() if k not in ("per_q_rr", "per_q_rank")}

        report = {
            "panel": "W1_C1_32q",
            "n_missing_k96": len(miss_q),
            "base": _strip(ev_base),
            "c1_se_inject": _strip(ev_inj),
            "paired_all32": _paired_summary(ev_inj, ev_base),
            "missing_subset_base": _strip(ev_miss_base),
            "missing_subset_c1se": _strip(ev_miss_inj),
            "paired_missing": _paired_summary(ev_miss_inj, ev_miss_base),
            "c1_se_inject_tel": c1_tel,
            "peak_vram_base": _extract_peak_vram_gib(rec_base),
            "peak_vram_c1se": _extract_peak_vram_gib(rec_inj),
            "wall_s_base": rec_base.get("wall_s"),
            "wall_s_c1se": rec_inj.get("wall_s"),
            "usage": scope.report(),
        }
        (out_dir / "w1_c1_32q_c1se_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("=== W1 C1 32q --c1-se-inject REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    sub.add_parser("run-h1-pass2")
    p_ha = sub.add_parser("run-h1-arm")
    p_ha.add_argument("--arm", choices=("quota48", "c1se"), required=True)
    p_wp = sub.add_parser("run-w1-c3np-pass2")
    p_wp.add_argument("--regime", choices=("full", "dbonly"), required=True)
    p_wp.add_argument("--gate-frac", type=float, default=1.0)
    p_wa = sub.add_parser("run-w1-c3np-arm")
    p_wa.add_argument("--arm", choices=("quota48", "c1se"), required=True)
    sub.add_parser("run-w1-c1-32q")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prep":
        cmd_prep(args.out_dir, args.workers)
    elif args.cmd == "run-h1-pass2":
        cmd_run_h1_pass2(args.out_dir, args.workers)
    elif args.cmd == "run-h1-arm":
        cmd_run_h1_arm(args.out_dir, args.arm, args.workers)
    elif args.cmd == "run-w1-c3np-pass2":
        cmd_run_w1_c3np_pass2(args.out_dir, args.regime, args.gate_frac, args.workers)
    elif args.cmd == "run-w1-c3np-arm":
        cmd_run_w1_c3np_arm(args.out_dir, args.arm, args.workers)
    elif args.cmd == "run-w1-c1-32q":
        cmd_run_w1_c1_32q(args.out_dir, args.workers)


if __name__ == "__main__":
    main()
