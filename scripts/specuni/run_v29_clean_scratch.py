"""End-to-end pipeline for `SpecUni v29-CleanScratch`: 2nd independent 100%-scratch Head-1 + clean Head-1 math (`clean_head1_math=True`) + `10xData` + `ZeroCE`.

Builds a third genuinely orthogonal, full-strength `SpecUni` basin (independent of BOTH `v26`/`V5_CKPT`
`seed=2603` AND `v28` `seed=7777`) with all 3 Head-1 math fixes enabled (`--clean-head1-math`):
  1. Exact `item_valid` (`iv`) energy combination BEFORE `match_likelihood` (eliminates `all_bits`
     mixture-weight warp on stepped-CE and Zero-CE quadrature scans, and halves combine_energies work).
  2. Per-row `(spec, formula)` emission-weighted `row_emb` pooling over strictly real pairs, live
     energies, and valid items (eliminates `slot_max_logit` cross-bag/perm leak and padding/dead-slot
     pollution).
  3. Trainable `duel_frag_proj` kept outside `freeze_head1()`'s `torch.no_grad()`.

Stages (idempotent — reuses existing artifacts when present):
  1. `stage1_fwd`: Train a brand-new `ForwardPhysicsV5` (`runs/forward/v5-scratch-v29/ema_fixed.pt`)
     100% FROM SCRATCH (`seed=202629`, independent 12-epoch shuffle = 19.2M V4-clean scan views,
     Orbitrap/H1-balanced `absence_weight=0.20`, `grass_tau=0.001`,
     `domain_weights=timstof=0.60,orbitrap=1.50,qtof=1.50,itft=1.40`).
  2. `stage1_specuni`: Adapt scratch Head-1 jointly with `LatentCEEstimator` (`ce_drop_prob=0.45`,
     `ce_aux_weight=0.10`) + `SpecDenoise ABC` + `use_bilat_unmatched=True` + `--clean-head1-math`
     on `10xData` (`5,000` steps `B=6, K=20, S=4`, `80%` V4Expanded `min_same_formula=0` / `20%` S3,
     `d_cross=256`, `--v5-run-dir runs/forward/v5-scratch-v29`, `seed=202629`)
     -> `runs/specuni/v29_clean_stage1/ema_stage2a.pt`.
  3. `check_head1`: Score `v29_clean_stage1` Head-1 `ll_fwd` ONCE on `H1-k128` & `NP500-k128` vs BOTH
     `v26_physics_sev2_pf3` and `v28_scratch_v26_sev2_pf3`.
  4. `stage2a`: `8,000` steps `100%` S3 with frozen scratch Head-1 (`217/217` bit-identical
     `forward_v5` + `10/10` warm `latent_ce_est`) + winning `v26` physics + `--clean-head1-math`
     (`use_zeroce_multice_head1=False`, `ce_drop_prob=0.45`, `SpecDenoise ABC`, `seed=202629`)
     -> `runs/specuni/v29_clean_v26_stage2a/ema_stage2a.pt`.
  5. `stage2b`: `6` epochs `SpecEmbed-ANN v2` 406k Stage-2b (`PF3 g8`, `--c1-min-prob 0.70`,
     `--sg-perm-weight 0.0`, `--analog-zero-mean-weight 0.01`, `seed=202629`, reusing
     `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/` and `data/tmp/specuni_stage2b_pf3_cache/`)
     -> `runs/specuni/v29_clean_v26_sev2_pf3/ema_stage2b.pt`.
  6. `eval`: Full 5-panel eager eval (`W1`, `NP500`, `H1`, `SwapGuard`, `TTA`), Zero-CE diagnostic
     (`H1-ZeroCE`, `NP500-ZeroCE`), RAG+C1 SwapGuard, paired 5,000-draw family-cluster bootstraps,
     and 2/3/4/5-model blends with `v28_scratch_v26_sev2_pf3`, `v26_physics_sev2_pf3`,
     `data10x_v1_sev2_pf3`, and `v7_arch_sev2_pf3`.

NEVER touches sealed `H2` (`data/splits/h2_frozen_20261127/`). ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import ROOT  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    _eval_rag_swapguard,
    _resolve_panel_sidecar,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.eval import main as eval_main  # noqa: E402
from casmi.specuni.model import SpecUni  # noqa: E402
from casmi.specuni.train import main as train_main  # noqa: E402
from casmi.treecross.rag import LibrarySidecar  # noqa: E402
from scripts.specuni.run_v27_physics12k import (  # noqa: E402
    DEFAULT_PF3_CACHE_DIR,
    DEFAULT_SEV2_SIDECAR_ROOT,
    _assert_inputs_present,
    _drift_and_spike_audit,
    _inspect_stage2a_diagnostics,
    _paired_comparison,
    _per_head_breakdown,
    _score_sev2_ref_panels,
)
from scripts.specuni.run_v28_scratch import _pairwise_corr_stats  # noqa: E402

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _check_head1_orthogonality_v29(
    s1_ckpt: Path,
    ref_ckpts: dict[str, Path],
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Score `v29_s1` Head-1 ONCE on H1-k128 and NP500-k128 and compare against all available refs (`v26_sev2`, `v28_sev2`)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = (
        ("h1", DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input", DATA / "tmp/iso_unified_20261124/eval/h1-k128"),
        ("np500", DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input", DATA / "tmp/iso_unified_20261124/eval/np500-k128"),
    )
    all_ckpts: dict[str, Path] = {"v29_s1": s1_ckpt, **{k: v for k, v in ref_ckpts.items() if v.is_file()}}
    scored: dict[str, dict[str, pl.DataFrame]] = {k: {} for k in all_ckpts}
    panel_meta: dict[str, tuple[int, pl.DataFrame]] = {}

    for pname, p_in, p_ev in panels:
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        fam_col = "truth_key" if "truth_key" in lbl_b.columns else "bag_id"
        q_order = lbl_b.select("bag_id", pl.col(fam_col).alias("_fam"))
        panel_meta[pname] = (lbl_b.height, q_order)

        for tag, ck_path in all_ckpts.items():
            pq = out_dir / f"{tag}_{pname}.parquet"
            if pq.is_file():
                scored[tag][pname] = pl.read_parquet(pq)
                continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = SpecUniConfig(**ck["config"])
            m = SpecUni(cfg)
            m.load_state_dict(ck["model"], strict=True)
            m.to(device).eval()
            dmode = str(getattr(cfg, "denoise_mode", "raw"))
            df = score_specuni_panel(
                m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=1, library_sidecar=None, c1_store=None,
                use_tta=False, denoise_mode=dmode,
            )
            df.write_parquet(pq)
            scored[tag][pname] = df
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rep: dict = {"s1_ckpt": str(s1_ckpt), "refs": {k: str(v) for k, v in all_ckpts.items() if k != "v29_s1"}, "panels": {}}
    for pname, (n_q, q_order) in panel_meta.items():
        da = scored["v29_s1"][pname]
        fams = q_order["_fam"].to_numpy()

        def _align(df_: pl.DataFrame, c_: str, qo_: pl.DataFrame = q_order) -> np.ndarray:
            pq_ = mrr25_per_query(df_, "bag_id", "is_true", c_)
            return qo_.join(pq_, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

        p_out: dict = {
            "n_queries": n_q,
            "v29_s1_ll_fwd_mrr25": round(mrr25_denom(da, "bag_id", "is_true", "specuni_ll_fwd", n_q), 5),
            "n_nan_v29": int(da["specuni_ll_fwd"].is_nan().sum()),
            "vs": {},
        }
        for rname in all_ckpts:
            if rname == "v29_s1":
                continue
            db = scored[rname][pname]
            j = da.select("bag_id", "row", "is_true", pl.col("specuni_ll_fwd").alias("_a")).join(
                db.select("bag_id", "row", pl.col("specuni_ll_fwd").alias("_b")), on=["bag_id", "row"], how="inner"
            )
            jb = j.with_columns(
                (0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_blend_raw"),
                (
                    0.5 * (pl.col("_a") - pl.col("_a").mean().over("bag_id")) / pl.col("_a").std().over("bag_id").clip(lower_bound=1e-6)
                    + 0.5 * (pl.col("_b") - pl.col("_b").mean().over("bag_id")) / pl.col("_b").std().over("bag_id").clip(lower_bound=1e-6)
                ).alias("_blend_z"),
            )
            p_out["vs"][rname] = {
                "ref_ll_fwd_mrr25": round(mrr25_denom(jb, "bag_id", "is_true", "_b", n_q), 5),
                "blend_50_50_raw_mrr25": round(mrr25_denom(jb, "bag_id", "is_true", "_blend_raw", n_q), 5),
                "blend_50_50_zscore_mrr25": round(mrr25_denom(jb, "bag_id", "is_true", "_blend_z", n_q), 5),
                "corr_ll_fwd": _pairwise_corr_stats(da, db, "specuni_ll_fwd"),
                "bootstrap_v29_vs_ref": paired_family_bootstrap(_align(jb, "_a"), _align(jb, "_b"), fams),
                "bootstrap_blend_z_vs_ref": paired_family_bootstrap(_align(jb, "_blend_z"), _align(jb, "_b"), fams),
            }
        rep["panels"][pname] = p_out
    rep["elapsed_s"] = round(time.monotonic() - t0, 1)
    return rep


def _diversity_and_blends_v29(eval_dir: Path, refs: dict[str, Path], c1_cache_dir: Path) -> dict:
    """Compute v29 equal-weight & z-scored blends across H1, NP500, and W1, paired bootstraps, and correlations."""
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"blends": {}, "paired_blend_bootstraps": {}, "pairwise_corr": {}}
    np_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    np_q_order = np_ev_b.select("bag_id", pl.col("truth_key" if "truth_key" in np_ev_b.columns else "bag_id").alias("_fam"))
    h1_q_order = h1_ev_b.select("bag_id", pl.col("truth_key" if "truth_key" in h1_ev_b.columns else "bag_id").alias("_fam"))

    pack = load_w1(DATA, include_v3=True)
    w1_c1_df = pl.read_parquet(c1_cache_dir / "w1_c1_scores.parquet")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()["bag_id"]
        .to_list()
    )

    def _blend_df(fname: str, dirs: list[Path], col: str = "specuni_rag", *, zscore: bool = False) -> pl.DataFrame | None:
        dfs = []
        for d in dirs:
            fp = d / fname
            if not fp.is_file():
                return None
            df = pl.read_parquet(fp)
            if col not in df.columns:
                return None
            dfs.append(df)
        key_cols = ["bag_id", "row"]
        keep0 = key_cols + (["is_true"] if "is_true" in dfs[0].columns else []) + (["ik14"] if "ik14" in dfs[0].columns else [])
        s0 = pl.col(col)
        if zscore:
            s0 = (s0 - pl.col(col).mean().over("bag_id")) / pl.col(col).std().over("bag_id").clip(lower_bound=1e-6)
        base = dfs[0].select(*keep0, s0.alias("_s0"))
        for i, df in enumerate(dfs[1:], start=1):
            si = pl.col(col)
            if zscore:
                si = (si - pl.col(col).mean().over("bag_id")) / pl.col(col).std().over("bag_id").clip(lower_bound=1e-6)
            base = base.join(df.select(*key_cols, si.alias(f"_s{i}")), on=key_cols, how="inner")
        expr = sum(pl.col(f"_s{i}") for i in range(len(dfs))) / float(len(dfs))
        return base.with_columns(expr.alias("_ens"))

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    def _w1_slices(df_sc: pl.DataFrame, col: str) -> tuple[dict, pl.DataFrame]:
        agg = df_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        per = rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")
        masks = {
            "strict_2736": np.ones(per.height, dtype=bool),
            "disj_1713": (~per["any_candidate_identity_donor"]).to_numpy(),
            "envnp": (per["pool"] == "np").to_numpy(),
            "C1_175": (per["cls"] == "C1").to_numpy(),
            "C2_1420": (per["cls"] == "C2").to_numpy(),
            "C3_1141": (per["cls"] == "C3").to_numpy(),
            "truth_in_ca": np.array([int(b) in truth_in_ca_bags for b in per["bag_id"].to_list()], dtype=bool),
            "e180": (per["pool"] == "e180").to_numpy(),
        }
        scores = {}
        for k, m in masks.items():
            arr = per["_sc"].to_numpy()[m]
            scores[k] = round(float(arr.mean()), 5)
            if k in ("strict_2736", "envnp", "truth_in_ca"):
                scores[f"{k}_t1"] = round(float((arr == 1.0).mean()), 5)
        return scores, per

    all_dirs: dict[str, Path] = {"v29_sev2": eval_dir, **refs}
    assert "v29_sev2" not in refs, "refs must not contain v29_sev2"

    combos: list[tuple[str, list[str]]] = [
        ("v29_solo", ["v29_sev2"]),
        ("v28_solo", ["v28_sev2"]),
        ("v26_solo", ["v26_sev2"]),
        ("v29_v28", ["v29_sev2", "v28_sev2"]),
        ("v29_v26", ["v29_sev2", "v26_sev2"]),
        ("v29_d10x1", ["v29_sev2", "d10x1_sev2"]),
        ("v29_v7", ["v29_sev2", "v7_sev2"]),
        ("v28_v26", ["v28_sev2", "v26_sev2"]),
        ("v29_v28_v26", ["v29_sev2", "v28_sev2", "v26_sev2"]),
        ("v29_v28_d10x1", ["v29_sev2", "v28_sev2", "d10x1_sev2"]),
        ("v28_v26_d10x1", ["v28_sev2", "v26_sev2", "d10x1_sev2"]),
        ("v29_v28_v26_d10x1", ["v29_sev2", "v28_sev2", "v26_sev2", "d10x1_sev2"]),
        ("v29_v28_v26_d10x1_v7", ["v29_sev2", "v28_sev2", "v26_sev2", "d10x1_sev2", "v7_sev2"]),
        ("v28_v26_d10x1_v7", ["v28_sev2", "v26_sev2", "d10x1_sev2", "v7_sev2"]),
    ]

    cached_arrays: dict[str, dict[str, np.ndarray]] = {}
    cached_w1: dict[str, pl.DataFrame] = {}
    for cname, keys in combos:
        if not all(k in all_dirs for k in keys):
            continue
        dirs = [all_dirs[k] for k in keys]
        entry: dict = {"models": keys}
        cached_arrays[cname] = {}
        for pname, fname, qo in (("h1", "h1_k128.parquet", h1_q_order), ("np500", "np500_k128.parquet", np_q_order)):
            b_rag = _blend_df(fname, dirs, "specuni_rag", zscore=False)
            b_rag_z = _blend_df(fname, dirs, "specuni_rag", zscore=True)
            b_nr = _blend_df(fname, dirs, "specuni_score", zscore=False)
            b_fwd_z = _blend_df(fname, dirs, "specuni_ll_fwd", zscore=True)
            if b_rag is not None:
                arr = _align_mrr(b_rag, "_ens", qo)
                cached_arrays[cname][pname] = arr
                entry[f"{pname}_rag"] = round(float(arr.mean()), 5)
            if b_rag_z is not None:
                entry[f"{pname}_rag_z"] = round(float(_align_mrr(b_rag_z, "_ens", qo).mean()), 5)
            if b_nr is not None:
                entry[f"{pname}_norag"] = round(float(_align_mrr(b_nr, "_ens", qo).mean()), 5)
            if b_fwd_z is not None:
                entry[f"{pname}_ll_fwd_z"] = round(float(_align_mrr(b_fwd_z, "_ens", qo).mean()), 5)
        b_w1 = _blend_df("w1.parquet", dirs, "specuni_rag", zscore=False)
        if b_w1 is not None:
            w1_sc, w1_per = _w1_slices(b_w1, "_ens")
            entry["w1"] = w1_sc
            cached_w1[cname] = w1_per
        out["blends"][cname] = entry

    boot_pairs = [
        ("v29_v28_vs_v28_solo", "v29_v28", "v28_solo"),
        ("v29_v26_vs_v26_solo", "v29_v26", "v26_solo"),
        ("v29_v28_v26_vs_v28_v26", "v29_v28_v26", "v28_v26"),
        ("v29_v28_v26_d10x1_vs_v28_v26_d10x1", "v29_v28_v26_d10x1", "v28_v26_d10x1"),
        ("v29_v28_v26_d10x1_v7_vs_v28_v26_d10x1_v7", "v29_v28_v26_d10x1_v7", "v28_v26_d10x1_v7"),
    ]
    h1_fams = h1_q_order["_fam"].to_numpy()
    np_fams = np_q_order["_fam"].to_numpy()
    for bname, ca, cb in boot_pairs:
        if ca not in cached_arrays or cb not in cached_arrays:
            continue
        rec: dict = {}
        if "h1" in cached_arrays[ca] and "h1" in cached_arrays[cb]:
            rec["h1"] = paired_family_bootstrap(cached_arrays[ca]["h1"], cached_arrays[cb]["h1"], h1_fams)
        if "np500" in cached_arrays[ca] and "np500" in cached_arrays[cb]:
            rec["np500"] = paired_family_bootstrap(cached_arrays[ca]["np500"], cached_arrays[cb]["np500"], np_fams)
        if ca in cached_w1 and cb in cached_w1:
            pa, pb = cached_w1[ca], cached_w1[cb]
            fams_w1 = pa["truth_key"].to_numpy()
            rec["w1_strict"] = paired_family_bootstrap(pa["_sc"].to_numpy(), pb["_sc"].to_numpy(), fams_w1)
            disj_m = (~pa["any_candidate_identity_donor"]).to_numpy()
            rec["w1_disj"] = paired_family_bootstrap(pa["_sc"].to_numpy()[disj_m], pb["_sc"].to_numpy()[disj_m], fams_w1[disj_m])
            np_m = (pa["pool"] == "np").to_numpy()
            rec["w1_envnp"] = paired_family_bootstrap(pa["_sc"].to_numpy()[np_m], pb["_sc"].to_numpy()[np_m], fams_w1[np_m])
        out["paired_blend_bootstraps"][bname] = rec

    corr_pairs = [
        ("v29_vs_v28", "v29_sev2", "v28_sev2"),
        ("v29_vs_v26", "v29_sev2", "v26_sev2"),
        ("v29_vs_d10x1", "v29_sev2", "d10x1_sev2"),
        ("v29_vs_v7", "v29_sev2", "v7_sev2"),
        ("v28_vs_v26", "v28_sev2", "v26_sev2"),
    ]
    for pname, fname in (("h1", "h1_k128.parquet"), ("np500", "np500_k128.parquet")):
        out["pairwise_corr"][pname] = {}
        for label, ka, kb in corr_pairs:
            if ka not in all_dirs or kb not in all_dirs:
                continue
            fa, fb = all_dirs[ka] / fname, all_dirs[kb] / fname
            if not (fa.is_file() and fb.is_file()):
                continue
            dfa, dfb = pl.read_parquet(fa), pl.read_parquet(fb)
            out["pairwise_corr"][pname][label] = {
                col: _pairwise_corr_stats(dfa, dfb, col)
                for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score", "specuni_rag")
            }
    return out


def _run_zeroce_diagnostic_v29(
    v29_ckpt: Path,
    v29_eval_dir: Path,
    ref_specs: list[tuple[str, Path, Path]],
    sidecar_root: Path,
    c1_cache_dir: Path,
    c1_min_prob: float,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Evaluate v29 + reference checkpoints on Zero-CE masked H1-k128 and NP500-k128 with distinct `v29_sev2` key."""
    t_z0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = {}
    for pname, p_in_rel, p_ev_rel, sc_name, c1_name in (
        ("h1_zeroce", "wide-donors/h1-k128-input", "eval/h1-k128", "h1_k128", "h1_c1_scores.parquet"),
        ("np500_zeroce", "wide-donors/np500-k128-input", "eval/np500-k128", "np500_k128", "np500_c1_scores.parquet"),
    ):
        p_in = DATA / "tmp/iso_rag_20261125" / p_in_rel
        p_ev = DATA / "tmp/iso_unified_20261124" / p_ev_rel
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        sc_dir = _resolve_panel_sidecar(sidecar_root, sc_name)
        lib = LibrarySidecar.open(
            sc_dir, p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
            donor_readout=True, flash_analog=True,
        )
        fams = lbl_b["truth_key"].to_list() if "truth_key" in lbl_b.columns else [str(x) for x in lbl_b["bag_id"].to_list()]
        panels[pname] = {
            "in_dir": p_in,
            "qdf": qdf,
            "cdf": cdf,
            "ids": lbl_b["bag_id"].to_list(),
            "fams": fams,
            "lib": lib,
            "c1": C1CandidateStore.load(c1_cache_dir / c1_name, min_prob=c1_min_prob),
            "norm_fname": "h1_k128.parquet" if pname == "h1_zeroce" else "np500_k128.parquet",
        }

    scored: dict[str, dict[str, pl.DataFrame]] = {}
    all_specs = [("v29_sev2", v29_ckpt, v29_eval_dir)] + ref_specs
    seen_names: set[str] = set()
    for mname, ckpt, _edir in all_specs:
        assert mname not in seen_names, f"Duplicate Zero-CE model name: {mname}"
        seen_names.add(mname)
        scored[mname] = {}
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg)
        m.load_state_dict(ck["model"], strict=True)
        m.to(device).eval()
        dmode = str(getattr(cfg, "denoise_mode", "raw"))
        for pname, pd in panels.items():
            out_pq = out_dir / f"{mname}_{pname}.parquet"
            if out_pq.is_file():
                df_z = pl.read_parquet(out_pq)
            else:
                df_z = score_specuni_panel(
                    m, pd["qdf"], pd["cdf"],
                    pd["in_dir"] / "read-table/spectra", pd["in_dir"] / "read-table/packed",
                    device, id_col="bag_id", batch_queries=1,
                    library_sidecar=pd["lib"], c1_store=pd["c1"],
                    use_tta=False, denoise_mode=dmode, mask_zero_ce=True,
                )
                df_z.write_parquet(out_pq)
            scored[mname][pname] = df_z
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _align_mrr(df: pl.DataFrame, ids: list[int], col: str) -> np.ndarray:
        mp = dict(mrr25_per_query(df, "bag_id", "is_true", col).iter_rows())
        return np.array([float(mp.get(i, 0.0)) for i in ids], dtype=np.float64)

    diag: dict = {"elapsed_s": round(time.monotonic() - t_z0, 1), "panels": {}}
    for pname, pd in panels.items():
        ids = pd["ids"]
        fams = pd["fams"]
        norm_v29 = pl.read_parquet(v29_eval_dir / pd["norm_fname"])
        z_v29 = scored["v29_sev2"][pname]
        p_res: dict = {"n_queries": len(ids)}
        for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
            if col not in z_v29.columns:
                continue
            m_z = _align_mrr(z_v29, ids, col)
            m_n = _align_mrr(norm_v29, ids, col)
            col_rec: dict = {
                "v29_zeroce": round(float(m_z.mean()), 5),
                "v29_normal": round(float(m_n.mean()), 5),
                "v29_drop_zeroce_vs_normal": paired_family_bootstrap(m_z, m_n, fams),
                "n_nan_v29": int(z_v29[col].is_nan().sum()),
            }
            for rname, _rckpt, redir in ref_specs:
                z_r = scored[rname][pname]
                m_rz = _align_mrr(z_r, ids, col)
                col_rec[f"{rname}_zeroce"] = round(float(m_rz.mean()), 5)
                col_rec[f"v29_vs_{rname}_zeroce"] = paired_family_bootstrap(m_z, m_rz, fams)
                if (redir / pd["norm_fname"]).is_file():
                    m_rn = _align_mrr(pl.read_parquet(redir / pd["norm_fname"]), ids, col)
                    col_rec[f"{rname}_normal"] = round(float(m_rn.mean()), 5)
                if col in ("specuni_rag", "specuni_score"):
                    jb = z_v29.select("bag_id", "row", "is_true", pl.col(col).alias("_a")).join(
                        z_r.select("bag_id", "row", pl.col(col).alias("_b")), on=["bag_id", "row"], how="inner"
                    ).with_columns((0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_ens"))
                    m_b = _align_mrr(jb, ids, "_ens")
                    col_rec[f"blend_v29_{rname}_zeroce"] = round(float(m_b.mean()), 5)
                    col_rec[f"blend_v29_{rname}_vs_{rname}_zeroce"] = paired_family_bootstrap(m_b, m_rz, fams)
            p_res[col] = col_rec
        diag["panels"][pname] = p_res
    return diag


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SpecUni v29-CleanScratch end-to-end runner")
    ap.add_argument("--stages", type=str, default="stage1_fwd,stage1_specuni,check_head1,stage2a,stage2b,eval")
    ap.add_argument("--fwd-dir", type=Path, default=RUNS / "forward/v5-scratch-v29")
    ap.add_argument("--fwd-epochs", type=int, default=12)
    ap.add_argument("--fwd-absence-weight", type=float, default=0.20)
    ap.add_argument("--fwd-grass-tau", type=float, default=0.001)
    ap.add_argument("--fwd-domain-weights", type=str, default="timstof=0.60,orbitrap=1.50,qtof=1.50,itft=1.40")
    ap.add_argument("--s1-steps", type=int, default=5000)
    ap.add_argument("--s1-batch-bags", type=int, default=6)
    ap.add_argument("--s2a-steps", type=int, default=8000)
    ap.add_argument("--s2a-batch-bags", type=int, default=8)
    ap.add_argument("--s3-perm-weight", type=float, default=0.25)
    ap.add_argument("--s2b-epochs", type=int, default=6)
    ap.add_argument("--c1-gate-scale", type=float, default=8.0)
    ap.add_argument("--c1-lr-scale", type=float, default=1.5)
    ap.add_argument("--c1-min-prob", type=float, default=0.70)
    ap.add_argument("--analog-zero-mean-weight", type=float, default=0.01)
    ap.add_argument("--cache-batch-bags", type=int, default=10)
    ap.add_argument("--sidecar-root", type=Path, default=DEFAULT_SEV2_SIDECAR_ROOT)
    ap.add_argument("--pf3-cache-dir", type=Path, default=DEFAULT_PF3_CACHE_DIR)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v29_clean_scratch_20261203")
    ap.add_argument("--seed", type=int, default=202629)
    args = ap.parse_args(argv)

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    args.out_work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fwd_ckpt = args.fwd_dir / "ema_fixed.pt"
    s1_dir = RUNS / "specuni/v29_clean_stage1"
    s2a_dir = RUNS / "specuni/v29_clean_v26_stage2a"
    s2b_dir = RUNS / "specuni/v29_clean_v26_sev2_pf3"
    s1_ckpt = s1_dir / "ema_stage2a.pt"
    s2a_ckpt = s2a_dir / "ema_stage2a.pt"
    s2b_ckpt = s2b_dir / "ema_stage2b.pt"

    if "stage1_fwd" in stages:
        if fwd_ckpt.is_file():
            print(f"[v29] Scratch ForwardPhysicsV5 already exists: {fwd_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            cmd = [
                sys.executable,
                str(_HERE / "scripts/forward_v5/train.py"),
                "--audit", str(DATA / "tmp/path_ion_full_20261126/audit.json"),
                "--epoch", str(DATA / "tmp/path_ion_full_20261126/epoch"),
                "--features", str(DATA / "tmp/forward_v3_20261126/fit-peak-features"),
                "--admission", str(DATA / "tmp/forward_v3_20261126/admission/receipt.json"),
                "--data", str(DATA),
                "--out", str(args.fwd_dir),
                "--epochs", str(args.fwd_epochs),
                "--seed", str(args.seed),
                "--cascade-dag", "none",
                "--grass-tau", str(args.fwd_grass_tau),
                "--no-censored-floor",
                "--absence-weight", str(args.fwd_absence_weight),
                "--energy-before-hidden",
                "--ce-noise-summary",
                "--ce-param-temp", "4.0",
                "--no-ce-quadrature",
                "--learned-stepped-weights",
                "--domain-weights", args.fwd_domain_weights,
                "--workers", "2",
            ]
            print(f"[v29] Launching 100%-scratch ForwardPhysicsV5 (seed={args.seed}, ZERO V5_CKPT): {' '.join(cmd)}", flush=True)
            env = os.environ.copy()
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{_HERE}:{prev_pp}" if prev_pp else str(_HERE)
            env["CASMI_SRC"] = str(_HERE / "src")
            env.setdefault("CASMI_FILE_IDENTITY_REBIND", "")
            subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)
            print(f"[v29] Scratch ForwardPhysicsV5 done in {time.monotonic() - t0:.1f}s -> {fwd_ckpt}", flush=True)

    if "stage1_specuni" in stages:
        if not fwd_ckpt.is_file():
            raise FileNotFoundError(f"Missing scratch ForwardPhysicsV5 ckpt: {fwd_ckpt}")
        if s1_ckpt.is_file():
            print(f"[v29] Stage-1 SpecUni checkpoint already exists: {s1_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v29] Starting Stage-1 SpecUni (clean_head1_math=True + 10xData + LatentCE ce_drop=0.45 + ABC, "
                f"{args.s1_steps} steps B={args.s1_batch_bags}, seed={args.seed}, v5_run_dir={args.fwd_dir})",
                flush=True,
            )
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(s1_dir),
                    "--v5-run-dir", str(args.fwd_dir),
                    "--v7-arch",
                    "--clean-head1-math",
                    "--d-cross", "256",
                    "--cross-layers", "4",
                    "--duel-axial-layers", "3",
                    "--layerscale-init", "0.28",
                    "--freeze-bottom-gnn", "0",
                    "--bottom-gnn-lr-scale", "0.08",
                    "--backbone-lr-scale", "0.15",
                    "--cascade-lr-scale", "0.10",
                    "--bottom-gnn-layers", "3",
                    "--domain-rebalance",
                    "--expanded-v4-data",
                    "--expanded-v4-frac", "0.80",
                    "--expanded-absent-frac", "0.15",
                    "--expanded-min-same-formula", "0",
                    "--denoise-mode", "ABC",
                    "--use-atom-peak",
                    "--atom-peak-gate-init", "0.05",
                    "--use-peak-duel",
                    "--use-bilat-unmatched",
                    "--use-latent-ce",
                    "--ce-drop-prob", "0.45",
                    "--ce-aux-weight", "0.10",
                    "--use-mass-self-cal",
                    "--batch-bags", str(args.s1_batch_bags),
                    "--cands", "20",
                    "--train-s-max", "4",
                    "--total-steps", str(args.s1_steps),
                    "--wall-budget-s", "0",
                    "--lr", "3e-4",
                    "--min-lr", "2e-5",
                    "--warmup-steps", "250",
                    "--s3-perm-weight", "0.25",
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "800",
                    "--l2sp-weight", "5e-3",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v29] Stage-1 SpecUni done in {time.monotonic() - t0:.1f}s -> {s1_ckpt}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "check_head1" in stages:
        if not s1_ckpt.is_file():
            raise FileNotFoundError(f"Missing v29 Stage-1 checkpoint: {s1_ckpt}")
        rep = _check_head1_orthogonality_v29(
            s1_ckpt,
            {
                "v26_sev2": RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt",
                "v28_sev2": RUNS / "specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt",
            },
            args.out_work / "head1_check",
            device,
        )
        (args.out_work / "head1_orthogonality.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(f"[v29] Head-1 orthogonality check: {json.dumps(rep, indent=2)}", flush=True)

    if "stage2a" in stages:
        if not s1_ckpt.is_file():
            raise FileNotFoundError(f"Missing v29 Stage-1 checkpoint required for Stage-2a: {s1_ckpt}")
        if s2a_ckpt.is_file():
            print(f"[v29] Stage-2a checkpoint already exists: {s2a_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v29] Starting Stage-2a ({args.s2a_steps} steps 100% S3, clean_head1_math=True, frozen scratch Head-1 + v26 physics, "
                f"seed={args.seed}, v5_run_dir={args.fwd_dir}, head1={s1_ckpt})",
                flush=True,
            )
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(s2a_dir),
                    "--v5-run-dir", str(args.fwd_dir),
                    "--init-ckpt", str(s1_ckpt),
                    "--init-head1-only",
                    "--init-latent-ce",
                    "--freeze-head1",
                    "--l2sp-weight", "0.0",
                    "--v7-arch",
                    "--clean-head1-math",
                    "--d-cross", "256",
                    "--cross-layers", "4",
                    "--duel-axial-layers", "3",
                    "--layerscale-init", "0.28",
                    "--domain-rebalance",
                    "--denoise-mode", "ABC",
                    "--use-atom-peak",
                    "--atom-peak-gate-init", "0.05",
                    "--use-latent-ce",
                    "--ce-drop-prob", "0.45",
                    "--ce-aux-weight", "0.10",
                    "--use-mass-self-cal",
                    "--use-bilat-unmatched",
                    "--use-frag-tree-pair-bias",
                    "--use-peak-residual-duel",
                    "--batch-bags", str(args.s2a_batch_bags),
                    "--cands", "20",
                    "--train-s-max", "4",
                    "--total-steps", str(args.s2a_steps),
                    "--lr", "3e-4",
                    "--min-lr", "2e-5",
                    "--warmup-steps", "300",
                    "--s3-perm-weight", str(args.s3_perm_weight),
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "800",
                    "--wall-budget-s", "0",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v29] Stage-2a done in {time.monotonic() - t0:.1f}s -> {s2a_ckpt}", flush=True)
        diag_info = _inspect_stage2a_diagnostics(s2a_ckpt, s1_ckpt)
        ck_cfg = torch.load(s2a_ckpt, map_location="cpu", weights_only=False)["config"]
        diag_info["absence_weight"] = ck_cfg.get("absence_weight")
        diag_info["fwd_grass_tau"] = ck_cfg.get("fwd_grass_tau")
        diag_info["use_zeroce_multice_head1"] = ck_cfg.get("use_zeroce_multice_head1")
        diag_info["clean_head1_math"] = ck_cfg.get("clean_head1_math")
        (args.out_work / "stage2a_diagnostics.json").write_text(json.dumps(diag_info, indent=2) + "\n")
        print(f"[v29] Stage-2a diagnostics: {json.dumps(diag_info)}", flush=True)
        if not diag_info["head1_exact_match"]:
            raise RuntimeError(f"Head-1 bit-identical check FAILED: {diag_info['head1_bit_identical']}")
        if not bool(diag_info["clean_head1_math"]):
            raise RuntimeError("clean_head1_math must be True in v29 Stage-2a checkpoint!")
        if bool(diag_info["use_zeroce_multice_head1"]):
            raise RuntimeError("use_zeroce_multice_head1 must be False!")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "stage2b" in stages:
        _assert_inputs_present(args.sidecar_root, args.pf3_cache_dir)
        if not s2a_ckpt.is_file():
            raise FileNotFoundError(f"Missing v29 Stage-2a checkpoint required for Stage-2b: {s2a_ckpt}")
        if s2b_ckpt.is_file():
            print(f"[v29] Stage-2b checkpoint already exists: {s2b_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v29] Starting Stage-2b ({args.s2b_epochs} ep, SEv2-406k, PF3 g={args.c1_gate_scale}, "
                f"c1_min_prob={args.c1_min_prob}, sg_perm=0.0, azm={args.analog_zero_mean_weight}, seed={args.seed})",
                flush=True,
            )
            train_main(
                [
                    "stage2b",
                    "--out-dir", str(s2b_dir),
                    "--init-ckpt", str(s2a_ckpt),
                    "--fit-sidecar", str(args.sidecar_root / "s3_fit"),
                    "--cache-batch-bags", str(args.cache_batch_bags),
                    "--rag-batch-bags", "32",
                    "--cands", "24",
                    "--epochs", str(args.s2b_epochs),
                    "--lr", "3e-4",
                    "--weight-decay", "0.03",
                    "--rag-dropout", "0.35",
                    "--use-exact-flash-feat",
                    "--use-c1-readout",
                    "--c1-dropout", "0.45",
                    "--c1-gate-scale", str(args.c1_gate_scale),
                    "--c1-lr-scale", str(args.c1_lr_scale),
                    "--c1-oos-weight", "1.0",
                    "--c1-scores-path", str(args.pf3_cache_dir / "s3_fit_c1_scores.parquet"),
                    "--c1-min-prob", str(args.c1_min_prob),
                    "--sg-perm-bags", "0",
                    "--sg-perm-weight", "0.0",
                    "--analog-zero-mean-weight", str(args.analog_zero_mean_weight),
                    "--no-compile",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v29] Stage-2b done in {time.monotonic() - t0:.1f}s -> {s2b_ckpt}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "eval" in stages:
        _assert_inputs_present(args.sidecar_root, args.pf3_cache_dir)
        if not s2b_ckpt.is_file():
            raise FileNotFoundError(f"Missing v29 Stage-2b checkpoint required for eval: {s2b_ckpt}")
        eval_dir = args.out_work / "eval_full"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if not (eval_dir / "eval_report.json").is_file():
            t0 = time.monotonic()
            print("[v29] Starting Full 5-Panel Eager Eval on SEv2-406k (bq=1, TTA ON)", flush=True)
            eval_main(
                [
                    "--ckpt", str(s2b_ckpt),
                    "--out-dir", str(eval_dir),
                    "--mode", "full",
                    "--batch-queries", "1",
                    "--no-compile",
                    "--rag-eval",
                    "--tta",
                    "--sidecar-root", str(args.sidecar_root),
                    "--c1-cache-dir", str(args.pf3_cache_dir),
                    "--c1-min-prob", str(args.c1_min_prob),
                ]
            )
            print(f"[v29] Full 5-panel eval done in {time.monotonic() - t0:.1f}s", flush=True)

        sg_rag_path = args.out_work / "rag_swapguard.json"
        if not sg_rag_path.is_file():
            ck = torch.load(s2b_ckpt, map_location="cpu", weights_only=False)
            cfg = SpecUniConfig(**ck["config"])
            assert cfg.clean_head1_math is True
            m = SpecUni(cfg)
            m.load_state_dict(ck["model"], strict=True)
            m.to(device).eval()
            dmode = str(getattr(cfg, "denoise_mode", "raw"))
            c1_np = C1CandidateStore.load(args.pf3_cache_dir / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)
            sg_rag = _eval_rag_swapguard(
                m, args.out_work / "rag_swapguard", device,
                batch_queries=1, c1_store=c1_np, denoise_mode=dmode, sidecar_root=args.sidecar_root,
            )
            sg_rag_path.write_text(json.dumps(sg_rag, indent=2) + "\n")
            print(f"[v29] RAG+C1 SwapGuard: {json.dumps(sg_rag)}", flush=True)
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ref_root = args.out_work / "ref_sev2_panels"
        ref_ckpts = {
            "v28_sev2": RUNS / "specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt",
            "v26_sev2": RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt",
            "d10x1_sev2": RUNS / "specuni/data10x_v1_sev2_pf3/ema_stage2b.pt",
            "v7_sev2": RUNS / "specuni/v7_arch_sev2_pf3/ema_stage2b.pt",
        }
        refs: dict[str, Path] = {}
        for rname, rckpt in ref_ckpts.items():
            if rckpt.is_file():
                rdir = ref_root / rname
                _score_sev2_ref_panels(rckpt, args.sidecar_root, args.pf3_cache_dir, args.c1_min_prob, rdir, device)
                refs[rname] = rdir

        summary: dict = {
            "stage2a_diagnostics": _inspect_stage2a_diagnostics(s2a_ckpt, s1_ckpt),
            "drift_and_spikes": {
                "v29_h1": _drift_and_spike_audit(pl.read_parquet(eval_dir / "h1_k128.parquet")),
                "v29_np500": _drift_and_spike_audit(pl.read_parquet(eval_dir / "np500_k128.parquet")),
            },
            "per_head": {
                "v29_h1": _per_head_breakdown(eval_dir, "h1_k128.parquet"),
                "v29_np500": _per_head_breakdown(eval_dir, "np500_k128.parquet"),
            },
            "paired_vs": {},
        }
        for rname, rdir in refs.items():
            summary["drift_and_spikes"][f"{rname}_h1"] = _drift_and_spike_audit(pl.read_parquet(rdir / "h1_k128.parquet"))
            summary["drift_and_spikes"][f"{rname}_np500"] = _drift_and_spike_audit(pl.read_parquet(rdir / "np500_k128.parquet"))
            summary["per_head"][f"{rname}_h1"] = _per_head_breakdown(rdir, "h1_k128.parquet")
            summary["per_head"][f"{rname}_np500"] = _per_head_breakdown(rdir, "np500_k128.parquet")
            summary["paired_vs"][rname] = _paired_comparison(eval_dir, rdir, args.pf3_cache_dir, rname)

        summary["diversity_and_blends"] = _diversity_and_blends_v29(eval_dir, refs, args.pf3_cache_dir)
        (args.out_work / "comparison_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[v29] saved comparison_report.json", flush=True)

        z_refs = []
        for rname in ("v28_sev2", "v26_sev2"):
            if rname in refs:
                z_refs.append((rname, ref_ckpts[rname], refs[rname]))
        z_diag = _run_zeroce_diagnostic_v29(
            s2b_ckpt, eval_dir, z_refs,
            args.sidecar_root, args.pf3_cache_dir, args.c1_min_prob,
            args.out_work / "zeroce_diag", device,
        )
        (args.out_work / "zeroce_diagnostic.json").write_text(json.dumps(z_diag, indent=2) + "\n")
        print(f"[v29] saved zeroce_diagnostic.json (elapsed {z_diag['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
