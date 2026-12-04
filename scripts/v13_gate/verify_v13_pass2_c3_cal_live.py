"""Live end-to-end GPU verification of `v13` Pass-2 C3 calibration & RAG-free DB-only C3 gate.

Runs exact `scripts/v10_release/run_v10_stage.py` (`force_fp16=True`, T4-safe `<= 6.0 GiB` VRAM,
`configs/v13_hyb_ep1_pass2cal_bundle.json`, 3-way Pass-2 `IsoRefine v2 + Modular NP v2 + SpecGen v4`,
`IsoDiff-v2 ep1`, `Make-Fast v3`) on 4 unsealed panels (ZERO H2, ZERO NIST, ZERO `pc_sids`, `v4_leak_check == 0`):
  1. `w1-c3np-dbonly`: Novel DB-absent `W1 C3/np` (`97q` DB-only, `c3_gate_frac=1.0`)
  2. `w1-c3np-full`: Full `W1 C3/np` (`97q` w/ Stage-A edits, `c3_gate_frac=0.40`)
  3. `h1-154q`: Zero-shot `H1` (`154q`, `0%-CE` Orbitrap, `c3_gate_frac=0.40`)
  4. `np500-100q`: Zero-shot `NP500` (`100q` stratified, `c3_gate_frac=0.40`, C3-theft verification)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402
from scripts.v10_native.eval_h1_np500_w1 import _load_v4_blocked_keys  # noqa: E402
from scripts.v13_gate.verify_v13_live_c3 import (  # noqa: E402
    C1_CKPT,
    DATA,
    DB_STRUCTURES,
    E2E_CKPT,
    FH_INDEX_DIR,
    FH_WRITER_CKPT,
    FLASH_CORPUS,
    FWD5_CKPT,
    FWD45_CKPT,
    H1_TEST_DIR,
    H1_WRITER_WORK,
    INV_CKPT,
    ISODIFF_CKPT,
    ISOREFINE_V2_CKPT,
    LIB_OPEN,
    MODULAR_NP_BANK_V4CLEAN,
    MODULAR_NP_CKPT,
    PKG_V7,
    SLOT_FILL_WEIGHTS,
    SPECEMBED_CKPT,
    SPECEMBED_IDX,
    SPECGEN_V4_CKPT,
    SPECGEN_V4_DONOR_STORE,
    SPECUNI_6M,
    TCV3_CKPT,
    WORKTREE_ROOT,
    _audit_pass1_nonwritten_0ulp,
    _check_slate_truth_reach,
    _eval_top25,
    _extract_peak_vram_gib,
    _paired_summary,
    _slice_spectrum_store,
    _write_sample_csv,
)

BASE_BUNDLE = WORKTREE_ROOT / "configs/v13_hyb_ep1_bundle.json"
CAL_BUNDLE = WORKTREE_ROOT / "configs/v13_hyb_ep1_pass2cal_bundle.json"
DEFAULT_OUT = DATA / "tmp/v13_pass2_c3_cal_20261204/live"


def _run_stage_with_bundle(
    *,
    bundle_path: Path,
    writer_work: Path,
    test_dir: Path,
    sample_csv: Path,
    work_dir: Path,
    workers: int = 4,
    quarantine: bool = True,
    rag_c1_exclude_json: Path | None = None,
    c3_gate_frac: float = 0.40,
    enable_pass2_3way: bool = True,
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
        "--k-member", "64",
        "--k-edit", "16",
        "--k-written", "16",
        "--member-rank-col", "release",
        "--chunk-k", "32",
        "--batch-queries", "2",
        "--max-scans", "16",
        "--devices", "0",
        "--w-s2", "0.0",
        "--v11-unify-bundle", str(bundle_path),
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
    if rag_c1_exclude_json is not None:
        cmd.extend(["--rag-c1-exclude-keys-json", str(rag_c1_exclude_json)])
    if enable_isodiff:
        cmd.extend(["--isodiff-v2-ckpt", str(ISODIFF_CKPT), "--isodiff-v2-top-k", "8"])
    if enable_pass2_3way:
        cmd.extend(
            [
                "--specgen-v4-ckpt", str(SPECGEN_V4_CKPT),
                "--specgen-v4-donor-store", str(SPECGEN_V4_DONOR_STORE),
                "--specgen-v4-specembed-ckpt", str(SPECEMBED_CKPT),
                "--specgen-v4-c3-gate-frac", str(c3_gate_frac),
                "--specgen-v4-k-written", "16",
                "--specgen-v4-k-written-empty-db", "48",
                "--specgen-v4-split-mode", "iso",
                "--isorefine-v2-ckpt", str(ISOREFINE_V2_CKPT),
                "--isorefine-v2-c3-gate-frac", str(c3_gate_frac),
                "--isorefine-v2-k-written", "32",
                "--isorefine-v2-split-mode", "iso",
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


def _score_bundle_on_live_slate(
    slots_df: pl.DataFrame,
    scored_slate: pl.DataFrame,
    pack_q: pl.DataFrame,
    store_dir: Path,
    ck_bundle: CommonKeyBundle,
    *,
    workers: int = 4,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    sf_w = slotfill.Weights.load(SLOT_FILL_WEIGHTS)
    active_q = sorted(
        set(int(q) for q in slots_df["qid"].unique().to_list())
        | set(int(q) for q in scored_slate["qid"].unique().to_list())
    )
    qmeta = extract_query_meta_from_store(pack_q.filter(pl.col("qid").is_in(active_q)), SpectrumStore(store_dir))
    top25, _, q_pred, diag, _ = score_common_key_on_slot_fill(
        slots_df,
        scored_slate,
        ck_bundle,
        sf_w,
        query_meta=qmeta,
        k=25,
        workers=workers,
        strict_required_engines=True,
    )
    return top25, q_pred, diag


def _eval_pass1_with_isodiff(
    slots_df: pl.DataFrame,
    p1_slate: pl.DataFrame,
    pack_q: pl.DataFrame,
    store_dir: Path,
    work_dir: Path,
    ck_bundle: CommonKeyBundle,
    *,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict]:
    import torch

    from casmi.isodiff_v2.infer import score_isodiff_v2_top8_live
    from casmi.v8_unify.common_key import select_top_k_same_formula_finalists

    sf_w = slotfill.Weights.load(SLOT_FILL_WEIGHTS)
    work_p1, km_p1, _, _, _ = prepare_slot_fill_with_scored_slate(
        slots_df, p1_slate, pure_physics=ck_bundle.pure_physics, workers=workers, strict_required_engines=True
    )
    common_p1, _ = dedupe_to_common_keys(work_p1, key_map=km_p1, workers=workers)
    qmeta = extract_query_meta_from_store(pack_q, SpectrumStore(store_dir))
    lp_p1, _, _ = ck_bundle.common_key_posterior.score(
        common_p1, ck_bundle.arm1_within_formula, sf_w, ck_bundle.novelty_model, query_meta=qmeta
    )
    t8_p1 = select_top_k_same_formula_finalists(common_p1, lp_p1, top_roster=25, top_k=8)
    iso_p1, _ = score_isodiff_v2_top8_live(
        t8_p1,
        pack_q,
        store_dir,
        ISODIFF_CKPT,
        FWD5_CKPT,
        torch.device("cuda"),
        work_dir / "p1_isodiff_eval",
        workers=workers,
        max_scans=16,
        max_width=8,
        force_fp16=True,
    )
    iso_join = (
        iso_p1.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("metric_key").cast(pl.String),
            "iso_delta",
            "iso_gate",
            "iso_score",
            "iso_bilat",
        )
        .group_by(["qid", "metric_key"])
        .agg(
            pl.col("iso_delta").mean(),
            pl.col("iso_gate").mean(),
            pl.col("iso_score").mean(),
            pl.col("iso_bilat").mean(),
        )
    )
    p1_with_iso = p1_slate.join(iso_join, on=["qid", "metric_key"], how="left")
    top25_p1, _, diag_p1 = _score_bundle_on_live_slate(slots_df, p1_with_iso, pack_q, store_dir, ck_bundle, workers=workers)
    return top25_p1, diag_p1


def cmd_prep(out_dir: Path, workers: int) -> None:
    t0 = time.monotonic()
    inp = out_dir / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    v4_blocked = _load_v4_blocked_keys(DATA)

    # 1. H1 (154q)
    h1 = load_h1_panel(DATA, include_archived_plugins=False)
    h1_qdf = pl.read_parquet(H1_TEST_DIR / "queries.parquet")
    _write_sample_csv(inp / "h1_sample_154q.csv", h1_qdf["molecule_id"].cast(pl.String).to_list())
    h1_excl = sorted(v4_blocked | set(h1.owners["truth_key"].drop_nulls().to_list()))
    (inp / "h1_v4_exclude.json").write_text(json.dumps(h1_excl))
    h1.owners.write_parquet(inp / "h1_owners.parquet")

    # 2. W1 C3/np (97q full + dbonly)
    w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
    w1_q_all = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    w1_excl = sorted(v4_blocked | set(w1.owners["truth_key"].drop_nulls().to_list()))
    (inp / "w1_v4_exclude.json").write_text(json.dumps(w1_excl))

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
    q97_df = w1_q_all.filter(pl.col("qid").is_in(q97)).sort("qid").with_columns(pl.format("W1_{}", pl.col("qid")).alias("molecule_id"))
    q97_df = _slice_spectrum_store(check_unsealed(DATA / "corpus/spectra_store"), c3np_tdir / "spectra_store", q97_df)
    q97_df.write_parquet(c3np_tdir / "queries.parquet")
    _write_sample_csv(inp / "w1_c3np_sample_97q.csv", q97_df["molecule_id"].to_list())

    # 3. NP500 100q stratified (deterministic every-5th query sorted by qid = exact 20% slice across all strata)
    np_panel = load_np500_panel(DATA, include_archived_plugins=False)
    np_q_all = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).sort("qid")
    np_own_all = np_panel.owners.sort("qid")
    q100 = np_own_all["qid"].to_list()[::5][:100]
    np_own100 = np_own_all.filter(pl.col("qid").is_in(q100)).sort("qid")
    np_own100.write_parquet(inp / "np500_100q_owners.parquet")
    np_excl = sorted(v4_blocked | set(np_own_all["truth_key"].drop_nulls().to_list()))
    (inp / "np500_v4_exclude.json").write_text(json.dumps(np_excl))

    np_wdir = inp / "np500_100q/writer_work"
    np_wdir.mkdir(parents=True, exist_ok=True)
    np_panel.slots.filter(pl.col("qid").is_in(q100)).write_parquet(np_wdir / "slot_fill.parquet")
    np_tdir = inp / "np500_100q/test"
    np_tdir.mkdir(parents=True, exist_ok=True)
    # Match molecule_id from owners so submission CSV aligns 1:1
    mid_map = dict(np_own100.select("qid", "molecule_id").iter_rows())
    q100_df = (
        np_q_all.filter(pl.col("qid").is_in(q100))
        .sort("qid")
        .with_columns(pl.col("qid").replace_strict(mid_map, default="").alias("molecule_id"))
    )
    q100_df = _slice_spectrum_store(
        check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"),
        np_tdir / "spectra_store",
        q100_df,
    )
    q100_df.write_parquet(np_tdir / "queries.parquet")
    _write_sample_csv(inp / "np500_100q_sample.csv", q100_df["molecule_id"].to_list())

    summary = {
        "h1_q": int(h1.owners.height),
        "w1_c3np_q": len(q97),
        "np500_100q": len(q100),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    (inp / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def _strip_perq(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("per_q_rr", "per_q_rank")}


def cmd_run_panel(out_dir: Path, panel: str, workers: int) -> None:
    inp = out_dir / "inputs"
    if panel == "w1-c3np-dbonly":
        owners = pl.read_parquet(inp / "w1_c3np_owners.parquet")
        w_dir = inp / "w1_c3np_dbonly/writer_work"
        t_dir = inp / "w1_c3np_test"
        sample_csv = inp / "w1_c3np_sample_97q.csv"
        excl_json = inp / "w1_v4_exclude.json"
        slots_df = pl.read_parquet(w_dir / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        gate_frac = 1.0
        flash_dir = None
    elif panel == "w1-c3np-full":
        owners = pl.read_parquet(inp / "w1_c3np_owners.parquet")
        w_dir = inp / "w1_c3np_full/writer_work"
        t_dir = inp / "w1_c3np_test"
        sample_csv = inp / "w1_c3np_sample_97q.csv"
        excl_json = inp / "w1_v4_exclude.json"
        slots_df = pl.read_parquet(w_dir / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        gate_frac = 0.40
        flash_dir = None
    elif panel == "h1-154q":
        owners = pl.read_parquet(inp / "h1_owners.parquet")
        w_dir = H1_WRITER_WORK
        t_dir = H1_TEST_DIR
        sample_csv = inp / "h1_sample_154q.csv"
        excl_json = inp / "h1_v4_exclude.json"
        h1_sl = pl.read_parquet(H1_WRITER_WORK / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        h1_rk = pl.read_parquet(H1_WRITER_WORK / "ranked.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        slots_df = h1_sl.join(
            h1_rk.select("qid", "ik14", "formula", pl.col("score").cast(pl.Float64).alias("s2")).unique(["qid", "ik14"], keep="first"),
            on=["qid", "ik14"],
            how="left",
        )
        gate_frac = 0.40
        flash_dir = FLASH_CORPUS
    elif panel == "np500-100q":
        owners = pl.read_parquet(inp / "np500_100q_owners.parquet")
        w_dir = inp / "np500_100q/writer_work"
        t_dir = inp / "np500_100q/test"
        sample_csv = inp / "np500_100q_sample.csv"
        excl_json = inp / "np500_v4_exclude.json"
        slots_df = pl.read_parquet(w_dir / "slot_fill.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        gate_frac = 0.40
        flash_dir = None
    else:
        raise ValueError(f"Unknown panel: {panel}")

    run_dir = out_dir / f"run_{panel.replace('-', '_')}"
    with Scope() as scope:
        print(f"=== [{panel}] Live Pass-1 + RAG-Free C3-Gate ({gate_frac}) + Pass-2 3-Way + Pass2Cal + IsoDiff-v2 ===", flush=True)
        rec = _run_stage_with_bundle(
            bundle_path=CAL_BUNDLE,
            writer_work=w_dir,
            test_dir=t_dir,
            sample_csv=sample_csv,
            work_dir=run_dir,
            workers=workers,
            quarantine=True,
            rag_c1_exclude_json=excl_json,
            c3_gate_frac=gate_frac,
            enable_pass2_3way=True,
            enable_isodiff=True,
            flash_corpus_dir=flash_dir,
        )

        p1_slate = pl.read_parquet(run_dir / "serve/pass1_scored_slate.parquet")
        p2_slate = pl.read_parquet(run_dir / "serve/scored_slate.parquet")
        pack_q = pl.read_parquet(run_dir / "packed_queries.parquet")
        top25_cal = pl.read_parquet(run_dir / "serve/top25.parquet")
        pruned_slots = slots_df.filter(~pl.col("written").fill_null(False)) if "written" in slots_df.columns else slots_df

        ck_cal = CommonKeyBundle.load(CAL_BUNDLE)
        ck_old = CommonKeyBundle.load(BASE_BUNDLE)

        # 1. Pass-1 ONLY baseline (with IsoDiff-v2 on Pass-1 Top-8!)
        top25_p1, diag_p1 = _eval_pass1_with_isodiff(slots_df, p1_slate, pack_q, t_dir / "spectra_store", run_dir, ck_cal, workers=workers)
        # 2. Old uncalibrated bundle on exact SAME live Pass-2 slate (isolates Pass2WrittenCalibration!)
        top25_old_on_p2, qp_old_p2, diag_old_p2 = _score_bundle_on_live_slate(pruned_slots, p2_slate, pack_q, t_dir / "spectra_store", ck_old, workers=workers)
        # 3. IsoDiff-v2 ablations on exact SAME live Pass-2 slate: no IsoDiff vs within-channel only vs hybrid
        ck_cal_noiso = replace(ck_cal, isodiff_arbitration=replace(ck_cal.isodiff_arbitration, enabled=False))
        ck_cal_wc = replace(ck_cal, isodiff_arbitration=replace(ck_cal.isodiff_arbitration, cross_channel_min_pi=None))
        top25_cal_noiso, qp_cal_p2, _ = _score_bundle_on_live_slate(pruned_slots, p2_slate, pack_q, t_dir / "spectra_store", ck_cal_noiso, workers=workers)
        top25_cal_wc, _, diag_cal_wc = _score_bundle_on_live_slate(pruned_slots, p2_slate, pack_q, t_dir / "spectra_store", ck_cal_wc, workers=workers)

        ev_p1 = _eval_top25(top25_p1, owners, workers=workers, scored_slate=p1_slate)
        ev_old_p2 = _eval_top25(top25_old_on_p2, owners, workers=workers, scored_slate=p2_slate)
        ev_cal = _eval_top25(top25_cal, owners, workers=workers, scored_slate=p2_slate)
        ev_cal_noiso = _eval_top25(top25_cal_noiso, owners, workers=workers, scored_slate=p2_slate)
        ev_cal_wc = _eval_top25(top25_cal_wc, owners, workers=workers, scored_slate=p2_slate)

        ulp_audit = _audit_pass1_nonwritten_0ulp(
            run_dir / "serve/pass1_scored_slate.parquet",
            run_dir / "serve/scored_slate.parquet",
        )
        wr_reach = _check_slate_truth_reach(p2_slate, owners, workers=workers, only_written=True)

        # Diagnostic pi_slate comparison on Pass-2-h1 queries
        p2_h1_q = qp_cal_p2.filter(pl.col("h1_is_pass2_written")) if "h1_is_pass2_written" in qp_cal_p2.columns else qp_cal_p2.head(0)
        pi_diag = {
            "n_pass2_h1_queries": int(p2_h1_q.height),
            "cal_pi_p50": round(float(p2_h1_q["pi_slate"].median()), 4) if not p2_h1_q.is_empty() else None,
            "cal_pi_p90": round(float(p2_h1_q["pi_slate"].quantile(0.90)), 4) if not p2_h1_q.is_empty() else None,
            "cal_pi_max": round(float(p2_h1_q["pi_slate"].max()), 4) if not p2_h1_q.is_empty() else None,
            "old_pi_p50_same_q": round(float(qp_old_p2.filter(pl.col("qid").is_in(p2_h1_q["qid"].to_list()))["pi_slate"].median()), 4)
            if not p2_h1_q.is_empty()
            else None,
        }

        report = {
            "panel": panel,
            "bundle": str(CAL_BUNDLE),
            "gate_frac": gate_frac,
            "pass1_only": _strip_perq(ev_p1),
            "pass2_old_uncal_bundle": _strip_perq(ev_old_p2),
            "pass2_cal_hybrid_isodiff": _strip_perq(ev_cal),
            "pass2_cal_within_channel_isodiff": _strip_perq(ev_cal_wc),
            "pass2_cal_no_isodiff": _strip_perq(ev_cal_noiso),
            "paired_cal_vs_p1": _paired_summary(ev_cal, ev_p1),
            "paired_cal_vs_old_uncal": _paired_summary(ev_cal, ev_old_p2),
            "paired_isodiff_hybrid_vs_noiso": _paired_summary(ev_cal, ev_cal_noiso),
            "paired_isodiff_hybrid_vs_wc": _paired_summary(ev_cal, ev_cal_wc),
            "written_reach": wr_reach,
            "pi_slate_pass2_diag": pi_diag,
            "ulp_nonwritten_audit": ulp_audit,
            "peak_vram_gib": _extract_peak_vram_gib(rec),
            "wall_s": rec.get("wall_s"),
            "outer_wall_s": rec.get("_outer_wall_s"),
            "specgen_v4_tel": rec.get("specgen_v4"),
            "isodiff_v2_tel": rec.get("isodiff_v2"),
            "decision_cal": (rec.get("decision") or {}).get("v12_common_key"),
            "decision_old_on_p2": diag_old_p2,
            "decision_cal_wc": diag_cal_wc,
            "submission": rec.get("submission"),
            "usage": scope.report(),
        }
        rep_p = out_dir / f"{panel.replace('-', '_')}_report.json"
        rep_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"=== [{panel}] LIVE VERIFICATION REPORT ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    p_run = sub.add_parser("run")
    p_run.add_argument("--panel", choices=("w1-c3np-dbonly", "w1-c3np-full", "h1-154q", "np500-100q"), required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prep":
        cmd_prep(args.out_dir, args.workers)
    elif args.cmd == "run":
        cmd_run_panel(args.out_dir, args.panel, args.workers)


if __name__ == "__main__":
    main()
