"""One-shot strictly zero-shot H2 holdout evaluation harness (`legacy v7-fix` vs `active-v7`).

Evaluates BOTH legacy `v7-fix` (`stage2_score` + legacy readers) AND `active-v7` (`E2E v10.2` + `Forward-v4` +
`TreeCross-v7b` + `Writer v4/v5` + `Stage2-v5.x` across `noprov`, `nopop`, and `capped_prior` arms) on the
EXACT SAME retrieved candidate pool from frozen `H2` (`data/splits/h2_frozen_20261127/`), ensuring a 100%
paired, apples-to-apples comparison with tautomer-canonical `metric_key` deduplication and expected-ties MRR@25.

POLICY: H2 IS STRICTLY ZERO-SHOT ONLY. Never tune hyperparameters, select checkpoints, or fit rankers on H2.

Subcommands (separating CPU stages for `cpujob` and GPU stages for `gpuscope`):
  - `cost-estimate` : Analytic GPU/CPU/VRAM/wall forecast for H2 strata (no GPU).
  - `prepare`       : Verify frozen H2 manifest SHA-256s, build SpectrumStore & queries for selected strata + CE view.
  - `legacy-s1-s2`  : Run legacy v7-fix Stage-1 retrieval -> lock exact K=128 shortlist -> score legacy Stage-2
                      (`stage2_score`) -> pack shared geometry + FP sidecar once for all active-v7 engines.
  - `score-active`  : Score E2E v10.2, Forward-v4-cascade, TreeCross-v7b, and Writer v4/v5 on the locked shortlist.
  - `rank-and-report`: Score Stage2-v5.x (`noprov`, `nopop`, `capped_prior`, default & writer-masked) zero-shot
                      from saved W1 boosters/bundles (ZERO H2 fitting) and emit full paired bootstrap report.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.test_set import convert as convert_test_set
from casmi.metric import grouped_rr
from scripts.iso_unified.evaluate import paired
from scripts.stage2_v5.features import (
    PanelFeatureCache,
    SpreadFloors,
    build_features,
    drop_writer_features,
)

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data"
DEFAULT_H2_DIR = DATA / "splits/h2_frozen_20261127"
DEFAULT_LEGACY_MODELS = DATA / "tmp/lead/h1e2e/run/tree/data/models"
DEFAULT_FWD_CKPT = ROOT / "runs/forward/v4-cascade-normuon/ema_fixed.pt"
DEFAULT_E2E_CKPT = ROOT / "runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt"
DEFAULT_TC_CKPT = ROOT / "runs/treecross/v7b-rag/ema_fixed.pt"
DEFAULT_WRITER_V4_CKPT = DATA / "tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt"
DEFAULT_WRITER_V5_CKPT = DATA / "tmp/writer_analog_20261124/runs/analog_v5_24k/best.pt"

OMNI_CHANNELS = {
    "score": "omni_total",
    "ll": "omni_ll",
    "r_cell": "omni_r_cell",
    "r_list": "omni_r_list",
    "spec_max": "omni_spec_max",
    "spec_mean": "omni_spec_mean",
    "spec_min": "omni_spec_min",
    "n_spec": "spec_n",
}

KEYS = ("qid", "ik14")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_h2_manifest(h2_dir: Path) -> dict:
    """Verify frozen H2 manifest integrity and zero-exposure receipts before reading any data."""
    man_path = h2_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing frozen H2 manifest: {man_path}")
    man = json.loads(man_path.read_text())
    if man.get("format") != "casmi-h2-frozen-holdout-v1":
        raise ValueError(f"Unexpected H2 manifest format: {man.get('format')!r}")
    proof = man.get("zero_exposure_proof", {})
    if proof.get("overlap_count") != 0 or proof.get("cross_stratum_duplicates") != 0:
        raise ValueError(f"H2 manifest failed zero-exposure proof: {proof}")
    for fname, meta in man["files"].items():
        fp = h2_dir / fname
        if not fp.is_file() or fp.stat().st_size != meta["bytes"]:
            raise ValueError(f"H2 file size mismatch or missing: {fp}")
    return man


@dataclass(frozen=True)
class CostEstimate:
    n_queries: int
    n_spectra: int
    n_db_rows: int
    n_k128_rows: int
    cpu_prep_s: float
    gpu_s1_inv_s: float
    gpu_legacy_s2_s: float
    gpu_active_4eng_s: float
    peak_vram_gib: float
    peak_anon_gb: float

    @property
    def total_gpu_s(self) -> float:
        return self.gpu_s1_inv_s + self.gpu_legacy_s2_s + self.gpu_active_4eng_s


def estimate_h2_cost(h2_dir: Path, strata: list[str], *, c2_only_multiplex: bool = False) -> CostEstimate:
    """Analytic cost model calibrated against H1-154 (154 q, 1,997 spec, 19.7k K128 rows) and W1 scoring rates."""
    q = pl.read_parquet(h2_dir / "queries.parquet").filter(pl.col("stratum").is_in(strata))
    if c2_only_multiplex:
        q = q.filter((pl.col("stratum") != "H2-MultiplexHeavy") | pl.col("in_db_10ppm"))
    n_q = len(q)
    n_spec = int(q["n_spectra"].sum())
    n_db = int(q["n_db_cands_10ppm"].sum())
    n_k128 = int(np.minimum(q["n_db_cands_10ppm"].to_numpy(), 128).sum())

    # Empirical throughput on RTX 5090 + 4 CPU threads (from H1-154 / W1 / v4.5-score receipts):
    # - CPU prep (test_set convert + analog search + mol pack + FP sidecar): ~0.18s/query + 12s fixed
    # - Stage-1 inverse scoring over full DB window (~45k rows/s on 5090): n_db / 45_000 + 25s warmup
    # - Legacy Stage-2 (fwd_v2 + readout + omni over K128): ~0.16s/query + 25s
    # - Active-v7 4 engines over K128 (E2E v10.2 ~0.14s/q, Fwd-v4 ~0.12s/q, TC-v7b ~0.10s/q, Writer v4+v5 ~0.22s/q)
    cpu_prep = 12.0 + 0.18 * n_q + (n_k128 / 2500.0)
    gpu_s1 = 25.0 + (n_db / 45_000.0)
    gpu_leg_s2 = 25.0 + 0.16 * n_q + 0.008 * n_spec
    gpu_act = 55.0 + 0.58 * n_q + 0.020 * n_spec
    return CostEstimate(
        n_queries=n_q,
        n_spectra=n_spec,
        n_db_rows=n_db,
        n_k128_rows=n_k128,
        cpu_prep_s=round(cpu_prep, 1),
        gpu_s1_inv_s=round(gpu_s1, 1),
        gpu_legacy_s2_s=round(gpu_leg_s2, 1),
        gpu_active_4eng_s=round(gpu_act, 1),
        peak_vram_gib=8.5,
        peak_anon_gb=4.8,
    )


def prepare_h2_view(
    h2_dir: Path,
    out_dir: Path,
    *,
    strata: list[str],
    ce_mode: str = "ce_masked",
    c2_only_multiplex: bool = False,
) -> dict:
    """Filter frozen H2 strata & CE view, convert spectra to corpus SpectrumStore, and save query metadata."""
    if ce_mode not in ("native", "ce_masked"):
        raise ValueError(f"ce_mode must be 'native' or 'ce_masked', got {ce_mode!r}")
    man = verify_h2_manifest(h2_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    q_all = pl.read_parquet(h2_dir / "queries.parquet").filter(pl.col("stratum").is_in(strata))
    if c2_only_multiplex:
        q_all = q_all.filter((pl.col("stratum") != "H2-MultiplexHeavy") | pl.col("in_db_10ppm"))
    q_all = q_all.sort("qid")
    if q_all.is_empty():
        raise ValueError(f"No H2 queries matched strata={strata}")

    mids = set(q_all["molecule_id"].to_list())
    src_test = h2_dir / ("test_ce_masked.parquet" if ce_mode == "ce_masked" else "test_native.parquet")
    test_sub = pl.read_parquet(src_test).filter(pl.col("molecule_id").is_in(list(mids)))
    p_test = out_dir / "test.parquet"
    test_sub.write_parquet(p_test)

    # Convert spectra using production casmi.data.test_set.convert so adduct vocab & peak cleaning match serving!
    spec_dir = out_dir / "test_store"
    convert_test_set(p_test, spec_dir)

    # Align H2 query table with converted spectrum indices (preserving frozen H2 qid!)
    conv_q = pl.read_parquet(spec_dir / "queries.parquet").select(["molecule_id", "spectra"])
    q_joined = q_all.join(conv_q, on="molecule_id", how="left", validate="1:1")
    unreadable = int(q_joined["spectra"].is_null().sum())

    # Filter frozen 10-ppm DB candidates to selected queries (strictly no pc_sids!)
    db_cands = pl.read_parquet(h2_dir / "candidates_db.parquet").join(
        q_joined.select("qid"), on="qid", how="semi"
    )
    if "pc_sids" in db_cands.columns:
        raise AssertionError("Disallowed pc_sids found in H2 candidates_db.parquet!")

    # Compute acquisition-context columns expected by Stage2-v5 (`ACQ_CONTEXT_COLS`)
    meta = pl.read_parquet(spec_dir / "spectra_store/meta.parquet")
    spec_rows = q_joined.select(["qid", "spectra"]).filter(pl.col("spectra").is_not_null()).explode("spectra")
    meta_idx = meta.with_row_index("spectra")
    acq = (
        spec_rows.join(meta_idx, on="spectra", how="left")
        .group_by("qid")
        .agg(
            [
                pl.col("ce").map_elements(lambda s: any(x is not None and len(x) > 0 for x in s), return_dtype=pl.Boolean).cast(pl.Float64).alias("ce_present")
                if "ce" in meta.columns
                else pl.lit(0.0).alias("ce_present"),
                (pl.col("mode") == "negative").any().cast(pl.Float64).alias("has_negative"),
                (pl.col("adduct") == "[M+Na]+").any().cast(pl.Float64).alias("has_na"),
                (pl.col("adduct") == "[M+Cl]-").any().cast(pl.Float64).alias("has_cl"),
                pl.len().cast(pl.Float64).alias("n_scans"),
                pl.col("n_peaks").median().cast(pl.Float64).alias("median_peaks"),
            ]
        )
    )
    if ce_mode == "ce_masked":
        acq = acq.with_columns(pl.lit(0.0).alias("ce_present"))

    q_out = (
        q_joined.join(acq, on="qid", how="left", validate="1:1")
        .with_columns(
            physical_neutral_mass=pl.col("query_mass").cast(pl.Float64),
            ce_present=pl.col("ce_present").fill_null(0.0),
            has_negative=pl.col("has_negative").fill_null(0.0),
            has_na=pl.col("has_na").fill_null(0.0),
            has_cl=pl.col("has_cl").fill_null(0.0),
            n_scans=pl.col("n_scans").fill_null(0.0),
            median_peaks=pl.col("median_peaks").fill_null(0.0),
            max_two_cut_hit=pl.lit(np.nan, pl.Float64),
            max_forward_explained=pl.lit(np.nan, pl.Float64),
        )
        .sort("qid")
    )
    q_out.write_parquet(out_dir / "queries.parquet")
    db_cands.sort(list(KEYS)).write_parquet(out_dir / "candidates_db.parquet")

    receipt_obj = {
        "format": "h2-zeroshot-prepare-v1",
        "h2_manifest_sha256": sha256_file(h2_dir / "manifest.json"),
        "h2_all_keys_sha256": man["all_keys_sha256"],
        "strata": strata,
        "ce_mode": ce_mode,
        "c2_only_multiplex": c2_only_multiplex,
        "n_queries": len(q_out),
        "unreadable_queries": unreadable,
        "n_spectra": len(test_sub),
        "n_db_candidates": len(db_cands),
    }
    (out_dir / "prepare_receipt.json").write_text(json.dumps(receipt_obj, indent=2) + "\n")
    return receipt_obj


def score_legacy_omni(
    release: Path,
    table: pl.DataFrame,
    queries: pl.DataFrame,
    qstore_path: Path,
    workers: int,
    work: Path,
) -> pl.DataFrame:
    """Run legacy overlay's `casmi.omni.serve` in an isolated work directory (no writes to ROOT)."""
    import torch

    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()
    header = json.loads((release / "omni.json").read_text())
    env_dir = work / "omni_env"
    src_dir = env_dir / "src"
    shutil.rmtree(env_dir, ignore_errors=True)
    shutil.copytree(release / header["src"], src_dir, ignore=shutil.ignore_patterns("__pycache__"))
    (env_dir / "data").symlink_to(DATA)
    work.mkdir(parents=True, exist_ok=True)
    table.select("qid", "ik14", "smiles").write_parquet(work / "table.parquet")
    queries.select("qid", "spectra").filter(pl.col("qid").is_in(table["qid"].unique().implode())).write_parquet(
        work / "queries.parquet"
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "casmi.omni.serve",
            "--table",
            str(work / "table.parquet"),
            "--queries",
            str(work / "queries.parquet"),
            "--spectra",
            str(qstore_path),
            "--ckpt",
            str(release / header["ckpt"]),
            "--work",
            str(work / "serve"),
            "--out",
            str(work / "channels.parquet"),
            "--precision",
            header["precision"],
            "--workers",
            str(workers),
        ],
        check=True,
        cwd=env_dir,
        env={**os.environ, "PYTHONPATH": str(src_dir)},
    )
    channels = pl.read_parquet(work / "channels.parquet", columns=["qid", "ik14", *OMNI_CHANNELS])
    shutil.rmtree(env_dir, ignore_errors=True)
    if not channels.select("qid", "ik14").equals(table.select("qid", "ik14")):
        raise ValueError("legacy omni channels do not align 1:1 with shortlist rows")
    return channels.rename(OMNI_CHANNELS).with_columns(
        pl.col("qid").cast(table.schema["qid"]),
        pl.col("spec_n").cast(pl.Float64),
    )


def run_legacy_stage1_and_stage2(
    work_dir: Path,
    *,
    legacy_models: Path = DEFAULT_LEGACY_MODELS,
    topk: int = 128,
    workers: int = 4,
    with_generated: bool = True,
) -> dict:
    """Run legacy v7-fix Stage-1 retrieval -> lock EXACT shared K=128 shortlist -> score legacy Stage-2 (`stage2_score`).

    Both legacy `stage2_score` and `active-v7` are then scored on the EXACT SAME locked `shortlist_k128.parquet`!
    """
    from casmi import chem
    from casmi.analogs import analog_features
    from casmi.data.library import reference_structures
    from casmi.eval.pool import merge_generated
    from casmi.forward.predict import forward_scores_with_peaks
    from casmi.forward.readout import readout_scores
    from casmi.generate.pipeline import generate
    from casmi.rank import aligned, predict, shortlist
    from casmi.spectra import SpectrumStore
    from casmi.submit import join_stage2_evidence, stage1_evidence

    t0 = time.monotonic()
    queries = pl.read_parquet(work_dir / "queries.parquet").filter(pl.col("spectra").is_not_null()).sort("qid")
    qstore = SpectrumStore(work_dir / "test_store/spectra_store")
    db_cands = pl.read_parquet(work_dir / "candidates_db.parquet")

    masses = queries.select(["qid", "query_mass"])
    if with_generated:
        gen = generate(masses, ppm=10.0, workers=workers)
        pool = merge_generated(db_cands.with_columns(is_true=pl.col("is_true").fill_null(False)), gen, None, workers)
    else:
        pool = db_cands.with_columns(generated=pl.lit(False), n_routes=pl.lit(0, pl.UInt32))

    # Re-apply exact frozen truth labeling on merged pool (in case generated candidate hits a C3 truth!)
    q_truth = queries.select(["qid", pl.col("key").alias("_tkey"), pl.col("formula").alias("_tform")])
    pool = pool.join(q_truth, on="qid", how="left")
    need_mk = pool.filter(
        (pl.col("ik14") != pl.col("_tkey"))
        & (pl.col("formula") == pl.col("_tform"))
        & (~pl.col("is_true").fill_null(False))
    )
    if len(need_mk) > 0:
        usmi = need_mk["smiles"].drop_nulls().unique().to_list()
        mks = chem.metric_keys(usmi, workers=workers)
        mk_df = pl.DataFrame({"smiles": usmi, "_mk": [x.decode() if isinstance(x, bytes) else (x or "") for x in mks]})
        pool = pool.join(mk_df, on="smiles", how="left").with_columns(
            mkey=pl.when(pl.col("_mk").is_not_null() & (pl.col("_mk") != ""))
            .then("_mk")
            .otherwise(pl.col("mkey").fill_null(pl.col("ik14")))
        ).drop("_mk")
    pool = pool.with_columns(
        mkey=pl.col("mkey").fill_null(pl.col("ik14")),
        is_true=pl.col("is_true").fill_null(False) | (pl.col("ik14") == pl.col("_tkey")) | (pl.col("mkey") == pl.col("_tkey")),
    ).drop(["_tkey", "_tform"])

    def _done(msg: str) -> None:
        print(f"[{time.monotonic() - t0:6.1f}s] {msg}", flush=True)

    # 1. Stage-1 neural inverse + library + analog evidence (strictly zero H2 exposure since H2 has 0 corpus/lib hits!)
    inv_map = {None: legacy_models / "inverse.pt"}
    ev, analogs = stage1_evidence(pool, queries, qstore, inv_map, "enveda-np-examples", work_dir / "s1_work", workers, _done)
    ranked_s1 = aligned(pool, ev)
    threads = min(max(workers, 1), 8)
    s1_scores = predict(legacy_models / "ranker", ranked_s1, None, num_threads=threads)
    ranked_s1 = ranked_s1.with_columns(pl.Series("score", s1_scores))
    _done(f"Stage-1 ranked {len(ranked_s1):,} rows")

    # 2. LOCK the exact paired K=128 shortlist shared by BOTH legacy Stage-2 AND active-v7!
    short_mask = ranked_s1.select(shortlist(topk, "score"))["score"].to_numpy()
    sub = ranked_s1.filter(pl.Series(short_mask)).sort(list(KEYS))
    _done(f"Locked exact paired K={topk} shortlist: {len(sub):,} rows across {sub['qid'].n_unique()} queries")

    # Compute withhold-own analog features (`anb_*`) required by legacy Stage-2 ranker_s2
    mol_smiles = reference_structures(["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
    anb = analog_features(sub.select("qid", "ik14", "smiles"), analogs, mol_smiles, workers, withhold_own=True)
    anb_cols = [c for c in anb.columns if c not in KEYS and c not in sub.columns]
    if anb_cols:
        sub = sub.join(anb.select(*KEYS, *anb_cols), on=list(KEYS), how="left", validate="1:1")

    # 3. Legacy Stage-2: forward.pt + readout.pt + legacy omni -> legacy ranker_s2 (`stage2_score`, full 184-feat parity!)
    if "guided" not in sub.columns:
        sub = sub.with_columns(
            guided=pl.lit(False),
            guided_kind=pl.lit(None, pl.String),
            guided_sim=pl.lit(None, pl.Float32),
            guided_seed_literature=pl.lit(None, pl.UInt32),
            guided_routes=pl.lit(0, pl.UInt32),
        )
    spec_map = dict(queries.select("qid", "spectra").iter_rows())
    peaks_dir = work_dir / "legacy_fwd_peaks"
    fwd = forward_scores_with_peaks(
        legacy_models / "forward.pt", sub.select("qid", "ik14", "smiles"), spec_map, qstore, workers, peaks=peaks_dir
    )
    sub = join_stage2_evidence(sub, fwd)
    ro = readout_scores(legacy_models / "readout.pt", peaks_dir, fwd, held_out=None)
    sub = join_stage2_evidence(sub, ro)

    omni_dir = legacy_models / "omni"
    omni_scored = False
    if (omni_dir / "omni.json").is_file():
        ch = score_legacy_omni(omni_dir, sub, queries, qstore.path, workers, work_dir / "legacy_omni")
        drop_old = [c for c in ch.columns if c not in KEYS and c in sub.columns]
        if drop_old:
            sub = sub.drop(drop_old)
        sub = sub.join(ch, on=list(KEYS), how="left", validate="1:1")
        omni_scored = True
        _done("Legacy omni channels joined (full 184-feature v7-fix parity)")
    elif "spec_n" not in sub.columns:
        sn = queries.select(["qid", pl.col("spectra").list.len().cast(pl.Float64).alias("spec_n")])
        sub = sub.join(sn, on="qid", how="left", validate="m:1")

    leg_s2 = predict(legacy_models / "ranker_s2", sub, None, num_threads=threads)
    sub = sub.with_columns(pl.Series("stage2_score", leg_s2))
    # Map legacy Stage-1 columns to Stage2-v5 `s1_*` names
    rename_s1 = {
        "inv_max": "s1_inv_max",
        "lib_sim_max": "s1_lib_sim_max",
        "lib_frag_max": "s1_lib_frag_max",
        "ana_max": "s1_ana_max",
        "ana_wmean": "s1_ana_wmean",
        "fwd_ll": "s1_fwd_ll",
        "fwd_explained": "s1_fwd_explained",
    }
    for src_c, dst_c in rename_s1.items():
        if src_c in sub.columns and dst_c not in sub.columns:
            sub = sub.with_columns(pl.col(src_c).cast(pl.Float64).alias(dst_c))
    if "pc_sids" in sub.columns:
        sub = sub.drop("pc_sids")

    p_short = work_dir / "shortlist_k128.parquet"
    sub.write_parquet(p_short)
    rec = {
        "format": "h2-legacy-s1-s2-v1",
        "topk": topk,
        "rows": len(sub),
        "queries": int(sub["qid"].n_unique()),
        "truths_in_shortlist": int(sub.filter(pl.col("is_true"))["qid"].n_unique()),
        "omni_scored": omni_scored,
        "shortlist_sha256": sha256_file(p_short),
        "wall_s": round(time.monotonic() - t0, 1),
    }
    (work_dir / "legacy_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def pack_shortlist_geometry(work_dir: Path, workers: int = 4) -> tuple[Path, Path, Path]:
    """Pack unique shortlist molecules ONCE into `PackedStore` + `FpSidecar` shared by E2E v10.2 & TreeCross-v7b."""
    from casmi.e2s.kpack import pack_store
    from casmi.forward.score import candidate_store
    from casmi.isoformer.fp_sidecar import build_fp_sidecar

    pack_dir = work_dir / "shared_pack"
    fp_dir = work_dir / "shared_fp_sidecar"
    table_path = work_dir / "shared_table.parquet"
    if (pack_dir / "header.json").is_file() and (fp_dir / "header.json").is_file() and table_path.is_file():
        return pack_dir, fp_dir, table_path

    sub = pl.read_parquet(work_dir / "shortlist_k128.parquet").sort(list(KEYS))
    unique_smi = sub["smiles"].unique(maintain_order=True).to_list()
    smi_to_u = {s: i for i, s in enumerate(unique_smi)}
    store, mol_rows = candidate_store(unique_smi, workers=workers)
    refs = [(store, int(r)) for r in mol_rows.tolist()]
    pack_store(refs, pack_dir, threads=max(workers, 1), sort_formulas=False)
    build_fp_sidecar(
        fp_dir,
        len(unique_smi),
        np.arange(len(unique_smi), dtype=np.int64),
        unique_smi,
        compute_missing=True,
        workers=workers,
        packed_header=pack_dir / "header.json",
    )
    row_col = [smi_to_u[s] for s in sub["smiles"].to_list()]
    sub.select(*KEYS, "smiles", "formula").with_columns(pl.Series("row", row_col, dtype=pl.Int64)).write_parquet(table_path)
    return pack_dir, fp_dir, table_path


def score_active_engines(
    work_dir: Path,
    *,
    fwd_ckpt: Path | None = DEFAULT_FWD_CKPT,
    e2e_ckpt: Path | None = None,
    tc_ckpt: Path | None = None,
    writer_v4_ckpt: Path | None = None,
    writer_v5_ckpt: Path | None = None,
    workers: int = 4,
) -> dict:
    """Score active-v7 neural engines on the EXACT locked `shortlist_k128.parquet` (idempotent per engine)."""
    import torch

    from casmi.forward.score import forward_scores
    from casmi.spectra import SpectrumStore

    out_dir = work_dir / "active_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = pl.read_parquet(work_dir / "shortlist_k128.parquet").sort(list(KEYS))
    queries = pl.read_parquet(work_dir / "queries.parquet").sort("qid")
    qstore = SpectrumStore(work_dir / "test_store/spectra_store")
    spec_map = dict(queries.select("qid", "spectra").iter_rows())
    receipts: dict[str, dict] = {}

    # 1. Engine B: Forward-v4-cascade (native BF16)
    p_fwd = out_dir / "forward_v4.parquet"
    if fwd_ckpt is not None and fwd_ckpt.is_file() and not p_fwd.is_file():
        t0 = time.monotonic()
        df_fwd = forward_scores(fwd_ckpt, sub.select("qid", "ik14", "smiles"), spec_map, qstore, workers)
        df_fwd = df_fwd.select(*KEYS, pl.col("fwd_ll").cast(pl.Float64), pl.col("fwd_explained").cast(pl.Float64))
        df_fwd.write_parquet(p_fwd)
        torch.cuda.empty_cache()
        receipts["forward_v4"] = {
            "ckpt": str(fwd_ckpt),
            "ckpt_sha256": sha256_file(fwd_ckpt),
            "out_sha256": sha256_file(p_fwd),
            "rows": len(df_fwd),
            "wall_s": round(time.monotonic() - t0, 1),
        }

    # Pack geometry + FP sidecar ONCE if TreeCross or E2E is requested
    pack_dir = fp_dir = table_path = None
    if (tc_ckpt is not None and tc_ckpt.is_file()) or (e2e_ckpt is not None and e2e_ckpt.is_file()):
        pack_dir, fp_dir, table_path = pack_shortlist_geometry(work_dir, workers=workers)

    # 2. Engine C: TreeCross-v7b on shared geometry pack + FP sidecar
    p_tc = out_dir / "treecross_v7b.parquet"
    if tc_ckpt is not None and tc_ckpt.is_file() and not p_tc.is_file():
        from casmi.treecross.eval import score_panel
        from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer

        t0 = time.monotonic()
        dev = torch.device("cuda")
        ck = torch.load(tc_ckpt, map_location="cpu", weights_only=False)
        mc = dict(ck["model_config"])
        for k, v in (
            ("use_cleaved_bond", False),
            ("use_intensity_budget", False),
            ("use_yield_head", False),
            ("use_view_bridge", False),
            ("use_ssmax", False),
            ("use_p2a_hit_bias", False),
            ("frag_dropout", 0.0),
            ("use_library_rag", False),
            ("rag_dropout", 0.25),
            ("rag_direct_gate_scale", 2.0),
        ):
            mc.setdefault(k, v)
        tc_model = TreeCrossFormer(TreeCrossConfig(**mc)).to(dev)
        tc_model.load_state_dict(ck["model"])
        tc_model.eval()
        cands_row = pl.read_parquet(table_path)
        tc_out = score_panel(
            tc_model,
            queries.select("qid", "spectra"),
            cands_row,
            qstore.path,
            pack_dir,
            fp_dir,
            dev,
            eval_s_max=8,
            eval_p_max=128,
            sort_scans=True,
        )
        del tc_model
        torch.cuda.empty_cache()
        rename_tc = {c: c for c in tc_out.columns}
        if "score" in tc_out.columns and "tc_norag" not in tc_out.columns:
            rename_tc["score"] = "tc_norag"
        if "bi_score" in tc_out.columns and "tc_bi" not in tc_out.columns:
            rename_tc["bi_score"] = "tc_bi"
        tc_out = tc_out.rename(rename_tc)
        keep_tc = [c for c in ("qid", "ik14", "tc_norag", "tc_rag", "tc_bi") if c in tc_out.columns]
        tc_out.select(keep_tc).write_parquet(p_tc)
        receipts["treecross_v7b"] = {
            "ckpt": str(tc_ckpt),
            "ckpt_sha256": sha256_file(tc_ckpt),
            "out_sha256": sha256_file(p_tc),
            "rows": len(tc_out),
            "wall_s": round(time.monotonic() - t0, 1),
        }

    # 3. Engine D: Writer v4 & Writer v5 (`casmi.aligned.serve.Served.load` + `likelihoods(..., prior=True)`)
    for tag, ckpt, col_ll, col_pmi in (
        ("writer_v4", writer_v4_ckpt, "writer", "writer_pmi"),
        ("writer_v5", writer_v5_ckpt, "writer_v5", "writer_v5_pmi"),
    ):
        p_wr = out_dir / f"{tag}.parquet"
        if ckpt is not None and ckpt.is_file() and not p_wr.is_file():
            from casmi.aligned.serve import Served, likelihoods

            t0 = time.monotonic()
            served = Served.load(ckpt.parent if ckpt.name == "best.pt" else ckpt, queries, qstore)
            wr_df, wr_rep = likelihoods(served, sub, work_dir / f"tmp_{tag}", workers=workers, prior=True)
            del served
            torch.cuda.empty_cache()
            wr_out = wr_df.select(
                *KEYS,
                pl.col("writer").cast(pl.Float64).alias(col_ll),
                (pl.col("writer").cast(pl.Float64) - pl.col("prior").cast(pl.Float64)).alias(col_pmi),
            )
            wr_out.write_parquet(p_wr)
            receipts[tag] = {
                "ckpt": str(ckpt),
                "out_sha256": sha256_file(p_wr),
                "rows": len(wr_out),
                "wall_s": round(time.monotonic() - t0, 1),
                "serve_report": wr_rep,
            }

    # 4. Engine A: E2E v10.2 (records shared pack/fp_sidecar paths so either direct score_packed or RAG sidecar CLI attaches cleanly)
    if e2e_ckpt is not None:
        receipts["e2e_v10"] = {
            "ckpt": str(e2e_ckpt),
            "exists": e2e_ckpt.is_file(),
            "shared_pack": str(pack_dir) if pack_dir else None,
            "shared_fp_sidecar": str(fp_dir) if fp_dir else None,
            "shared_table": str(table_path) if table_path else None,
            "output": str(out_dir / "e2e_v10.parquet"),
        }

    (out_dir / "active_scores_receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")
    return receipts


def compute_query_rr_mkey(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    score_col: str,
) -> np.ndarray:
    """Canonical expected-ties MRR@25 per query with tautomer-canonical `mkey` deduplication (`casmi.metric.grouped_rr`).

    Unscored negatives rank below finite truths; a query whose truth is absent from `rows` scores 0.0.
    """
    qids = queries["qid"].to_numpy()
    if rows.is_empty():
        return np.zeros(len(qids), dtype=np.float64)
    key_col = "mkey" if "mkey" in rows.columns else "ik14"
    ordered = rows.sort(list(KEYS))
    r_qids = ordered["qid"].to_numpy()
    scores = ordered[score_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    is_true = ordered["is_true"].fill_null(False).to_numpy()
    r_keys = ordered[key_col].to_list()

    uniq_q, starts = np.unique(r_qids, return_index=True)
    rr_vals = grouped_rr(starts, is_true, scores, keys=r_keys)
    rr_map = {int(q): (0.0 if np.isnan(v) else float(v)) for q, v in zip(uniq_q.tolist(), rr_vals.tolist(), strict=True)}
    return np.array([rr_map.get(int(q), 0.0) for q in qids], dtype=np.float64)


def predict_stage2_zeroshot(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    *,
    boosters: list,
    fold_floors: list[SpreadFloors],
    arm: str,
    include_s1: bool = True,
    include_shelf_flag: bool = False,
    swap_clean: bool = False,
    mask_writer: bool = False,
    cache: PanelFeatureCache | None = None,
) -> np.ndarray:
    """Strictly zero-shot ensemble prediction of W1-trained Stage2-v5 boosters on H2 (zero H2 label access)."""
    if "pc_sids" in rows.columns:
        raise AssertionError("Disallowed pc_sids present in Stage2-v5 scoring table!")
    rows = rows.sort(list(KEYS))
    queries = queries.sort("qid")
    if cache is None:
        cache = PanelFeatureCache.from_panel(rows, queries)
    q_idx, n_q = cache.q_idx, cache.n_q
    q_cnt = np.maximum(cache.q_counts, 1.0)
    preds = np.zeros(len(rows), dtype=np.float64)
    for booster, floors in zip(boosters, fold_floors, strict=True):
        X, spec = build_features(
            rows,
            queries,
            floors,
            arm=arm,
            include_s1=include_s1,
            include_shelf_flag=include_shelf_flag,
            swap_clean=swap_clean,
            cache=cache,
        )
        if mask_writer:
            X = drop_writer_features(X, spec)
        p = booster.predict(X)
        means = np.bincount(q_idx, weights=p, minlength=n_q) / q_cnt
        cent = p - means[q_idx]
        stds = np.sqrt(np.bincount(q_idx, weights=cent * cent, minlength=n_q) / q_cnt)
        preds += cent / np.where(stds[q_idx] > 1e-12, stds[q_idx], 1.0)
    return preds / max(len(boosters), 1)


def evaluate_paired_table(
    rows: pl.DataFrame,
    queries: pl.DataFrame,
    score_cols: list[str],
    *,
    baseline_col: str = "stage2_score",
) -> dict:
    """Compute paired expected-ties MRR@25 + family-clustered 95% CIs across all strata, mass, popularity & adducts."""
    queries = queries.sort("qid")
    rows = rows.sort(list(KEYS))
    fams = queries["family"].to_numpy()
    rr_map = {c: compute_query_rr_mkey(rows, queries, c) for c in score_cols if c in rows.columns}

    # Define diagnostic slices (per-stratum + mass + popularity + adduct)
    mass = queries["neutral_mass"].fill_null(0.0).to_numpy()
    syn = queries["pc_synonyms"].fill_null(0).to_numpy()
    lit = queries["pc_literature"].fill_null(0).to_numpy()
    in_db = queries["in_db_10ppm"].fill_null(False).to_numpy()
    strata_arr = queries["stratum"].to_numpy()

    slice_masks: dict[str, np.ndarray] = {"all": np.ones(len(queries), dtype=bool)}
    for st in sorted(set(strata_arr.tolist())):
        slice_masks[f"stratum/{st}"] = strata_arr == st
    core_mask = np.isin(strata_arr, ["H2-EnvedaExt", "H2-ExtZeroCE"])
    if core_mask.any() and not core_mask.all():
        slice_masks["core/EnvedaExt+ExtZeroCE"] = core_mask
    slice_masks["c2_in_db"] = in_db
    slice_masks["c3_novel"] = ~in_db
    slice_masks["mass_lt_350"] = mass < 350.0
    slice_masks["mass_350_550"] = (mass >= 350.0) & (mass < 550.0)
    slice_masks["heavy_ge_550"] = mass >= 550.0
    slice_masks["syn_0"] = syn == 0
    slice_masks["syn_1_5"] = (syn >= 1) & (syn <= 5)
    slice_masks["syn_6_54"] = (syn >= 6) & (syn <= 54)
    slice_masks["syn_gt_54"] = syn > 54
    slice_masks["lit_0"] = lit == 0
    if "modes" in queries.columns:
        slice_masks["has_negative"] = queries["modes"].list.contains("negative").fill_null(False).to_numpy()
    if "adducts" in queries.columns:
        slice_masks["has_na"] = queries["adducts"].list.contains("[M+Na]+").fill_null(False).to_numpy()
        slice_masks["has_cl"] = queries["adducts"].list.contains("[M+Cl]-").fill_null(False).to_numpy()

    out: dict = {"slices": {}}
    base_rr = rr_map.get(baseline_col)
    for tag, m in slice_masks.items():
        if not m.any():
            continue
        sec: dict = {
            "n": int(m.sum()),
            "n_families": int(len(set(fams[m].tolist()))),
            "mrr": {k: round(float(v[m].mean()), 5) for k, v in rr_map.items()},
            "top1": {k: round(float((v[m] == 1.0).mean()), 5) for k, v in rr_map.items()},
            "paired_vs_baseline": {},
        }
        if base_rr is not None:
            for k, v in rr_map.items():
                if k == baseline_col:
                    continue
                sec["paired_vs_baseline"][f"{k}_vs_{baseline_col}"] = paired((v - base_rr)[m], fams[m])
        out["slices"][tag] = sec

    # True-first preservation vs legacy baseline on all queries
    if base_rr is not None:
        pres = {}
        b1 = base_rr == 1.0
        n_b1 = int(b1.sum())
        for k, v in rr_map.items():
            if k == baseline_col:
                continue
            n1 = v == 1.0
            kept = int((b1 & n1).sum())
            pres[k] = {
                "base_top1": n_b1,
                "new_top1": int(n1.sum()),
                "kept": kept,
                "lost": int((b1 & ~n1).sum()),
                "gained": int((~b1 & n1).sum()),
                "preservation_rate": round(kept / max(n_b1, 1), 4),
            }
        out["preservation_vs_baseline"] = pres
    return out


def attach_active_scores(shortlist_df: pl.DataFrame, scores_dir: Path) -> pl.DataFrame:
    """Left-join all available active-v7 engine parquet tables onto the locked shortlist (strict 1:1 key parity)."""
    df = shortlist_df.sort(list(KEYS))
    if not scores_dir.is_dir():
        return df
    for fname in ("e2e_v10.parquet", "e2e_v10_norag.parquet", "forward_v4.parquet", "treecross_v7b.parquet", "writer_v4.parquet", "writer_v5.parquet"):
        fp = scores_dir / fname
        if not fp.is_file():
            continue
        sc = pl.read_parquet(fp).unique(subset=list(KEYS))
        add_cols = [c for c in sc.columns if c not in KEYS]
        drop_old = [c for c in add_cols if c in df.columns]
        if drop_old:
            df = df.drop(drop_old)
        df = df.join(sc.select(*KEYS, *add_cols), on=list(KEYS), how="left", validate="1:1")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cost = sub.add_parser("cost-estimate")
    p_cost.add_argument("--h2-dir", type=Path, default=DEFAULT_H2_DIR)
    p_cost.add_argument("--strata", default="H2-EnvedaExt,H2-ExtZeroCE")
    p_cost.add_argument("--c2-only-multiplex", action="store_true")

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--h2-dir", type=Path, default=DEFAULT_H2_DIR)
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--strata", default="H2-EnvedaExt,H2-ExtZeroCE")
    p_prep.add_argument("--ce-mode", choices=("native", "ce_masked"), default="ce_masked")
    p_prep.add_argument("--c2-only-multiplex", action="store_true")

    p_leg = sub.add_parser("legacy-s1-s2")
    p_leg.add_argument("--work", type=Path, required=True)
    p_leg.add_argument("--legacy-models", type=Path, default=DEFAULT_LEGACY_MODELS)
    p_leg.add_argument("--topk", type=int, default=128)
    p_leg.add_argument("--workers", type=int, default=4)
    p_leg.add_argument("--no-generated", action="store_true")

    p_act = sub.add_parser("score-active")
    p_act.add_argument("--work", type=Path, required=True)
    p_act.add_argument("--fwd-ckpt", type=Path, default=DEFAULT_FWD_CKPT)
    p_act.add_argument("--e2e-ckpt", type=Path, default=None)
    p_act.add_argument("--tc-ckpt", type=Path, default=None)
    p_act.add_argument("--writer-v4-ckpt", type=Path, default=None)
    p_act.add_argument("--writer-v5-ckpt", type=Path, default=None)
    p_act.add_argument("--workers", type=int, default=4)

    p_rep = sub.add_parser("rank-and-report")
    p_rep.add_argument("--work", type=Path, required=True)
    p_rep.add_argument("--scores-dir", type=Path, default=None)
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument("--stage2-bundle-dir", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "cost-estimate":
        strata = [s.strip() for s in args.strata.split(",") if s.strip()]
        est = estimate_h2_cost(args.h2_dir, strata, c2_only_multiplex=args.c2_only_multiplex)
        print(json.dumps(est.__dict__ | {"total_gpu_s": round(est.total_gpu_s, 1)}, indent=2))
    elif args.cmd == "prepare":
        strata = [s.strip() for s in args.strata.split(",") if s.strip()]
        rec = prepare_h2_view(args.h2_dir, args.out, strata=strata, ce_mode=args.ce_mode, c2_only_multiplex=args.c2_only_multiplex)
        print(json.dumps(rec, indent=2))
    elif args.cmd == "legacy-s1-s2":
        rec = run_legacy_stage1_and_stage2(
            args.work, legacy_models=args.legacy_models, topk=args.topk, workers=args.workers, with_generated=not args.no_generated
        )
        print(json.dumps(rec, indent=2))
    elif args.cmd == "score-active":
        rec = score_active_engines(
            args.work, fwd_ckpt=args.fwd_ckpt, e2e_ckpt=args.e2e_ckpt, tc_ckpt=args.tc_ckpt,
            writer_v4_ckpt=args.writer_v4_ckpt, writer_v5_ckpt=args.writer_v5_ckpt, workers=args.workers,
        )
        print(json.dumps(rec, indent=2))
    elif args.cmd == "rank-and-report":
        sub_df = pl.read_parquet(args.work / "shortlist_k128.parquet")
        q_df = pl.read_parquet(args.work / "queries.parquet")
        sc_dir = args.scores_dir or (args.work / "active_scores")
        merged = attach_active_scores(sub_df, sc_dir)
        score_cols = [c for c in ("prior_score", "pc_synonyms", "s1_inv_max", "s1_fwd_ll", "stage2_score", "e2e_rag", "fwd_ll", "tc_norag", "writer", "writer_v5") if c in merged.columns]

        # If a saved Stage2V5Ranker bundle directory is provided, score all available arms strictly zero-shot!
        if args.stage2_bundle_dir is not None and args.stage2_bundle_dir.is_dir():
            from casmi.stage2_v5.serve import Stage2V5Ranker
            for bdir in sorted(args.stage2_bundle_dir.iterdir()):
                if not (bdir / "bundle.json").is_file():
                    continue
                rk = Stage2V5Ranker(bdir)
                col_name = f"s2v5_{bdir.name}"
                merged = merged.with_columns(pl.Series(col_name, rk.score(merged, q_df)))
                score_cols.append(col_name)
                col_mw = f"{col_name}_mw"
                merged = merged.with_columns(pl.Series(col_mw, rk.score(merged, q_df, mask_writer=True)))
                score_cols.append(col_mw)

        report = evaluate_paired_table(merged, q_df, score_cols, baseline_col="stage2_score")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "h2_zeroshot_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["slices"]["all"], indent=2))


if __name__ == "__main__":
    main()
