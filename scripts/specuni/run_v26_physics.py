"""End-to-end pipeline for SpecUni v26-PhysicsUpgrade.

Upgrades `d_cross=256` `SpecUni` on top of our all-time Zero-CE Head-1 trunk
(`runs/specuni/v23_scale384_stage1/ema_stage2a.pt`: 217/217 bit-identical `forward_v5.*`
+ 10/10 `latent_ce_est.*`) with the 3 missing physical inductive biases from Autopsy `a88c8be7`:
  1. Explicit Unexplained-Peak Bilateral Penalty (`--use-bilat-unmatched`,
     `log(1 - unmatched_obs + eps)` over linear/sqrt/hard/bright observed peaks)
     + Eval-Only Multi-CE `{10,20,40,60}` eV Zero-CE Head-1 Bayesian TTA (`--use-zeroce-multice-head1`).
  2. Candidate-Specific Fragmentation-Tree Parent-Child + Chemical Neutral-Loss Cascade
     Pairwise Peak Edges (`--use-frag-tree-pair-bias` + `--v7-arch` `NeutralLossPairBias`).
  3. PeakDuel v2 (`--use-peak-residual-duel`): `O(K x P)` per-peak explanation-residual
     cross-candidate comparative attention (`CandidateAxisBlock` along `K` at each peak `p`).

Stages (idempotent — reuses existing artifacts when present):
  - `stage2a`: Frozen Head-1 + 8k steps 100% model-mined S3 (`B=8, K=20, S=4`, `ce_drop_prob=0.45`,
    `SpecDenoise ABC`, `AtomPeak(0.05)`, `use_mass_self_cal`, all 3 v26 physics upgrades)
    -> `runs/specuni/v26_physics_stage2a/ema_stage2a.pt`.
  - `stage2b`: 6 epochs calibrated `C1PeakFormer v3` (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`),
    reusing `data/tmp/specuni_stage2b_pf3_cache/` directly
    -> `runs/specuni/v26_physics_pf3_g8/ema_stage2b.pt`.
  - `eval`: Full 5-panel eager eval (`--no-compile`, `--batch-queries 1`, TTA ON), RAG+C1 SwapGuard,
    spike audit, Zero-CE diagnostic (`H1-ZeroCE`, `NP500-ZeroCE` — BOTH with & without Multi-CE
    Head-1 TTA — vs `v21_zeroce_peakduel_pf3_g8`), paired 5,000-draw family-cluster bootstrap vs
    `v21_zeroce_peakduel_pf3_g8`, `v7_arch_pf3_g8`, and `v25_freshtrunk_d256_pf3` (when available),
    plus 2/3-model diversity blends.

NEVER touches sealed `H2` (`data/splits/h2_frozen_20261127/`). ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.isoformer.c1_sidecar import C1CandidateStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT
from casmi.specuni.eval import (
    _eval_rag_swapguard,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.eval import main as eval_main
from casmi.specuni.model import SpecUni
from casmi.specuni.train import main as train_main
from casmi.treecross.rag import LibrarySidecar

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _assert_pf3_cache_present(cache_dir: Path) -> dict:
    needed = [
        cache_dir / "s3_fit_c1_scores.parquet",
        cache_dir / "w1_c1_scores.parquet",
        cache_dir / "np500_c1_scores.parquet",
        cache_dir / "h1_c1_scores.parquet",
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Expected prebuilt PF3 C1 caches missing: {missing}")
    stats = {p.stem: int(pl.read_parquet(p, columns=["bag_id"]).height) for p in needed}
    print(f"[v26] reusing existing PF3 C1 caches from {cache_dir}: {stats}", flush=True)
    return stats


def _spike_audit(df: pl.DataFrame) -> dict:
    if "specuni_rag" not in df.columns or "specuni_score" not in df.columns:
        return {}
    d = (df["specuni_rag"] - df["specuni_score"]).to_numpy().astype(np.float64)
    y = df["is_true"].to_numpy().astype(bool)
    n_nan = int(np.isnan(d).sum())
    finite = np.isfinite(d)
    df_f = d[finite]
    yf = y[finite]
    out: dict = {
        "n_rows": int(len(d)),
        "n_nan": n_nan,
        "max_delta": round(float(df_f.max()), 4) if len(df_f) else None,
        "min_delta": round(float(df_f.min()), 4) if len(df_f) else None,
        "mean_delta": round(float(df_f.mean()), 4) if len(df_f) else None,
        "sd_delta": round(float(df_f.std()), 4) if len(df_f) else None,
    }
    for thr in (3.0, 5.0, 10.0):
        m = df_f > thr
        out[f"gt_{int(thr)}"] = {
            "total": int(m.sum()),
            "true": int((m & yf).sum()),
            "fp": int((m & ~yf).sum()),
        }
    return out


def _per_head_breakdown(eval_dir: Path, fname: str) -> dict:
    p = eval_dir / fname
    if not p.is_file():
        return {}
    df = pl.read_parquet(p)
    out: dict = {}
    for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score", "specuni_rag", "specuni_tta_score", "specuni_tta_rag"):
        if col in df.columns:
            mrr = float(mrr25_per_query(df, "bag_id", "is_true", col)["mrr25"].mean())
            std = float(df[col].std() or 0.0)
            out[col] = {"mrr25": round(mrr, 5), "std": round(std, 4)}
    return out


def _score_ref_panels(ckpt: Path, c1_cache_dir: Path, out_dir: Path, device: torch.device) -> None:
    """Score H1-k128, NP500-k128, and W1 for a reference PF3 checkpoint (idempotent)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    need_h1 = not (out_dir / "h1_k128.parquet").is_file()
    need_np = not (out_dir / "np500_k128.parquet").is_file()
    need_w1 = not (out_dir / "w1.parquet").is_file()
    if not (need_h1 or need_np or need_w1):
        print(f"[v26] reusing cached reference panel scores in {out_dir}", flush=True)
        return

    t0 = time.monotonic()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    m = SpecUni(cfg)
    m.load_state_dict(ck["model"], strict=True)
    m.to(device).eval()
    dmode = str(getattr(cfg, "denoise_mode", "raw"))
    flash_root = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars"

    if need_np:
        p_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
        p_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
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
        lib = LibrarySidecar.open(
            flash_root / "np500-k128-r25", p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
            donor_readout=True, flash_analog=True,
        )
        c1 = C1CandidateStore.load(c1_cache_dir / "np500_c1_scores.parquet")
        df = score_specuni_panel(
            m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=1, library_sidecar=lib, c1_store=c1,
            use_tta=False, denoise_mode=dmode,
        )
        df.write_parquet(out_dir / "np500_k128.parquet")

    if need_h1:
        p_in = DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        p_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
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
        lib = LibrarySidecar.open(
            flash_root / "h1-k128-r25", p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
            donor_readout=True, flash_analog=True,
        )
        c1 = C1CandidateStore.load(c1_cache_dir / "h1_c1_scores.parquet")
        df = score_specuni_panel(
            m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
            device, id_col="bag_id", batch_queries=1, library_sidecar=lib, c1_store=c1,
            use_tta=False, denoise_mode=dmode,
        )
        df.write_parquet(out_dir / "h1_k128.parquet")

    if need_w1:
        w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
        w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
        w1_b = pl.read_parquet(w1_in / "bags.parquet")
        w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
        w1_lib = LibrarySidecar.open(
            flash_root / "w1-r25", w1_in, w1_pk / "spectra", w1_pk / "packed",
            donor_readout=True, flash_analog=True,
        )
        w1_c1 = C1CandidateStore.load(c1_cache_dir / "w1_c1_scores.parquet")
        df = score_specuni_panel(
            m, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
            device, id_col="bag_id", batch_queries=1, library_sidecar=w1_lib, c1_store=w1_c1,
            use_tta=False, denoise_mode=dmode,
        )
        df.write_parquet(out_dir / "w1.parquet")

    del m
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[v26] scored ref panels for {ckpt.parent.name} in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)


def _paired_comparison(eval_dir: Path, ref_eval_dir: Path, c1_cache_dir: Path, label: str) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"vs": label, "ref_eval_dir": str(ref_eval_dir)}

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    np_new = pl.read_parquet(eval_dir / "np500_k128.parquet")
    np_ref = pl.read_parquet(ref_eval_dir / "np500_k128.parquet")
    np_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    fam_col = "truth_key" if "truth_key" in np_ev_b.columns else "bag_id"
    np_q_order = np_ev_b.select("bag_id", pl.col(fam_col).alias("_fam"))
    for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
        if col in np_new.columns and col in np_ref.columns:
            out[f"np500_{col}"] = paired_family_bootstrap(
                _align_mrr(np_new, col, np_q_order),
                _align_mrr(np_ref, col, np_q_order),
                np_q_order["_fam"].to_numpy(),
            )

    h1_new = pl.read_parquet(eval_dir / "h1_k128.parquet")
    h1_ref = pl.read_parquet(ref_eval_dir / "h1_k128.parquet")
    h1_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_fam = "truth_key" if "truth_key" in h1_ev_b.columns else "bag_id"
    h1_q_order = h1_ev_b.select("bag_id", pl.col(h1_fam).alias("_fam"))
    for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
        if col in h1_new.columns and col in h1_ref.columns:
            out[f"h1_{col}"] = paired_family_bootstrap(
                _align_mrr(h1_new, col, h1_q_order),
                _align_mrr(h1_ref, col, h1_q_order),
                h1_q_order["_fam"].to_numpy(),
            )

    if (eval_dir / "w1.parquet").is_file() and (ref_eval_dir / "w1.parquet").is_file():
        pack = load_w1(DATA, include_v3=True)
        w1_new = pl.read_parquet(eval_dir / "w1.parquet")
        w1_ref = pl.read_parquet(ref_eval_dir / "w1.parquet")
        w1_c1_df = pl.read_parquet(c1_cache_dir / "w1_c1_scores.parquet")
        strict_q = pack.queries.filter("guarded")
        truth_in_ca_bags = set(
            w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
            .select("bag_id")
            .unique()["bag_id"]
            .to_list()
        )

        def _w1_per_query(df_sc: pl.DataFrame, col: str) -> pl.DataFrame:
            agg = df_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
            df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
            return rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")

        per_new = _w1_per_query(w1_new, "specuni_rag")
        per_ref = _w1_per_query(w1_ref, "specuni_rag")
        fams = per_new["truth_key"].to_numpy()
        masks = {
            "strict_2736": np.ones(per_new.height, dtype=bool),
            "disj_1713": (~per_new["any_candidate_identity_donor"]).to_numpy(),
            "envnp": (per_new["pool"] == "np").to_numpy(),
            "C1_175": (per_new["cls"] == "C1").to_numpy(),
            "C2_1420": (per_new["cls"] == "C2").to_numpy(),
            "C3_1141": (per_new["cls"] == "C3").to_numpy(),
            "truth_in_ca": np.array([int(b) in truth_in_ca_bags for b in per_new["bag_id"].to_list()], dtype=bool),
            "e180": (per_new["pool"] == "e180").to_numpy(),
        }
        w1_out: dict = {}
        for sname, m in masks.items():
            if not m.any():
                continue
            an = per_new["_sc"].to_numpy()[m]
            ar = per_ref["_sc"].to_numpy()[m]
            res = paired_family_bootstrap(an, ar, fams[m])
            res["t1_new"] = round(float((an == 1.0).mean()), 5)
            res["t1_ref"] = round(float((ar == 1.0).mean()), 5)
            res["n"] = int(m.sum())
            w1_out[sname] = res
        out["w1_rag"] = w1_out
    return out


def _diversity_and_blends(eval_dir: Path, refs: dict[str, Path], c1_cache_dir: Path) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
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
            sd0 = float(dfs[0][col].std() or 1.0)
            s0 = (s0 - float(dfs[0][col].mean() or 0.0)) / sd0
        base = dfs[0].select(*keep0, s0.alias("_s0"))
        for i, df in enumerate(dfs[1:], start=1):
            si = pl.col(col)
            if zscore:
                sdi = float(df[col].std() or 1.0)
                si = (si - float(df[col].mean() or 0.0)) / sdi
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

    all_dirs = {"v26_pf3_g8": eval_dir, **refs}
    combos: list[tuple[str, list[str]]] = [
        ("v26_pf3_g8", ["v26_pf3_g8"]),
        ("v21_pf3_g8", ["v21_pf3_g8"]),
        ("v7_pf3_g8", ["v7_pf3_g8"]),
        ("v26_pf3_g8+v21_pf3_g8", ["v26_pf3_g8", "v21_pf3_g8"]),
        ("v26_pf3_g8+v7_pf3_g8", ["v26_pf3_g8", "v7_pf3_g8"]),
        ("v21_pf3_g8+v7_pf3_g8", ["v21_pf3_g8", "v7_pf3_g8"]),
        ("v26_pf3_g8+v21_pf3_g8+v7_pf3_g8", ["v26_pf3_g8", "v21_pf3_g8", "v7_pf3_g8"]),
    ]
    if "v25_pf3_g8" in refs and refs["v25_pf3_g8"].is_dir():
        combos.append(("v26_pf3_g8+v25_pf3_g8", ["v26_pf3_g8", "v25_pf3_g8"]))

    per_cache: dict[str, dict[str, np.ndarray]] = {}
    w1_per_cache: dict[str, pl.DataFrame] = {}

    for cname, keys in combos:
        dirs = [all_dirs[k] for k in keys if k in all_dirs and all_dirs[k].is_dir()]
        if len(dirs) != len(keys):
            continue
        rec: dict = {}
        per_cache[cname] = {}
        for pname, fname, q_ord in (
            ("h1_rag", "h1_k128.parquet", h1_q_order),
            ("np500_rag", "np500_k128.parquet", np_q_order),
        ):
            bdf = _blend_df(fname, dirs, "specuni_rag", zscore=False)
            if bdf is not None:
                arr = _align_mrr(bdf, "_ens", q_ord)
                rec[pname] = round(float(arr.mean()), 5)
                per_cache[cname][pname] = arr
            bdf_z = _blend_df(fname, dirs, "specuni_rag", zscore=True)
            if bdf_z is not None and len(dirs) > 1:
                rec[f"{pname}_zscore"] = round(float(_align_mrr(bdf_z, "_ens", q_ord).mean()), 5)
            bdf_nr = _blend_df(fname, dirs, "specuni_score", zscore=False)
            if bdf_nr is not None:
                rec[pname.replace("_rag", "_norag")] = round(float(_align_mrr(bdf_nr, "_ens", q_ord).mean()), 5)
        w1_b = _blend_df("w1.parquet", dirs, "specuni_rag", zscore=False)
        if w1_b is not None:
            w1_sc, w1_per = _w1_slices(w1_b, "_ens")
            rec["w1_rag"] = w1_sc
            w1_per_cache[cname] = w1_per
        out["blends"][cname] = rec

    boot_pairs = [
        ("v26+v21_vs_v21_solo", "v26_pf3_g8+v21_pf3_g8", "v21_pf3_g8"),
        ("v26+v7_vs_v21+v7", "v26_pf3_g8+v7_pf3_g8", "v21_pf3_g8+v7_pf3_g8"),
        ("v26+v21+v7_vs_v21+v7", "v26_pf3_g8+v21_pf3_g8+v7_pf3_g8", "v21_pf3_g8+v7_pf3_g8"),
    ]
    for label, a_k, b_k in boot_pairs:
        if a_k not in per_cache or b_k not in per_cache:
            continue
        bp: dict = {}
        for pname, q_ord in (("h1_rag", h1_q_order), ("np500_rag", np_q_order)):
            if pname in per_cache[a_k] and pname in per_cache[b_k]:
                bp[pname] = paired_family_bootstrap(per_cache[a_k][pname], per_cache[b_k][pname], q_ord["_fam"].to_numpy())
        if a_k in w1_per_cache and b_k in w1_per_cache:
            pa, pb = w1_per_cache[a_k], w1_per_cache[b_k]
            fams = pa["truth_key"].to_numpy()
            bp["w1_strict_2736"] = paired_family_bootstrap(pa["_sc"].to_numpy(), pb["_sc"].to_numpy(), fams)
            disj = (~pa["any_candidate_identity_donor"]).to_numpy()
            bp["w1_disj_1713"] = paired_family_bootstrap(pa["_sc"].to_numpy()[disj], pb["_sc"].to_numpy()[disj], fams[disj])
            envnp = (pa["pool"] == "np").to_numpy()
            bp["w1_envnp"] = paired_family_bootstrap(pa["_sc"].to_numpy()[envnp], pb["_sc"].to_numpy()[envnp], fams[envnp])
        out["paired_blend_bootstraps"][label] = bp

    for label, ka, kb in (("v26_vs_v21", "v26_pf3_g8", "v21_pf3_g8"), ("v26_vs_v7", "v26_pf3_g8", "v7_pf3_g8")):
        if ka not in all_dirs or kb not in all_dirs:
            continue
        da, db = all_dirs[ka], all_dirs[kb]
        if not (da.is_dir() and db.is_dir()):
            continue
        crec: dict = {}
        for pname, fname in (("h1", "h1_k128.parquet"), ("np500", "np500_k128.parquet")):
            fa, fb = da / fname, db / fname
            if not (fa.is_file() and fb.is_file()):
                continue
            dfa, dfb = pl.read_parquet(fa), pl.read_parquet(fb)
            p_corr: dict = {}
            for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                if col in dfa.columns and col in dfb.columns:
                    j = dfa.select("bag_id", "row", pl.col(col).alias("_a")).join(
                        dfb.select("bag_id", "row", pl.col(col).alias("_b")), on=["bag_id", "row"], how="inner"
                    )
                    a = j["_a"].to_numpy().astype(np.float64)
                    b = j["_b"].to_numpy().astype(np.float64)
                    m = np.isfinite(a) & np.isfinite(b)
                    if m.sum() > 2:
                        p_corr[col] = round(float(np.corrcoef(a[m], b[m])[0, 1]), 5)
            crec[pname] = p_corr
        out["pairwise_corr"][label] = crec
    return out


def _run_zeroce_diagnostic(
    new_ckpt: Path,
    new_eval_dir: Path,
    ref_ckpt: Path,
    ref_eval_dir: Path,
    c1_cache_dir: Path,
    out_dir: Path,
) -> dict:
    """Evaluate H1-ZeroCE and NP500-ZeroCE (query CE=NaN) for v26 (Multi-CE ON + OFF ablation) vs v21_pf3_g8."""
    t_z0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flash_root = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars"

    panels: dict[str, dict] = {}
    for pname, in_sub, ev_sub, sc_name, c1_name in (
        ("h1_zeroce", "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input", "data/tmp/iso_unified_20261124/eval/h1-k128", "h1-k128-r25", "h1_c1_scores.parquet"),
        ("np500_zeroce", "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input", "data/tmp/iso_unified_20261124/eval/np500-k128", "np500-k128-r25", "np500_c1_scores.parquet"),
    ):
        p_in = ROOT / in_sub
        p_ev = ROOT / ev_sub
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
        lib = LibrarySidecar.open(
            flash_root / sc_name, p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
            donor_readout=True, flash_analog=True,
        )
        fams = lbl_b["truth_key"].to_list() if "truth_key" in lbl_b.columns else [str(x) for x in lbl_b["bag_id"].to_list()]
        panels[pname] = {
            "in_dir": p_in,
            "qdf": qdf,
            "cdf": cdf,
            "lbl_b": lbl_b,
            "ids": lbl_b["bag_id"].to_list(),
            "fams": fams,
            "lib": lib,
            "c1": C1CandidateStore.load(c1_cache_dir / c1_name),
            "norm_fname": "h1_k128.parquet" if pname == "h1_zeroce" else "np500_k128.parquet",
        }

    scored: dict[str, dict[str, pl.DataFrame]] = {}
    run_specs: list[tuple[str, Path, bool | None]] = [
        ("v26_pf3_g8_multice", new_ckpt, True),
        ("v26_pf3_g8_nomultice", new_ckpt, False),
        ("v21_pf3_g8", ref_ckpt, None),
    ]
    for mname, ckpt, multice_override in run_specs:
        scored[mname] = {}
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        if multice_override is not None:
            cfg.use_zeroce_multice_head1 = multice_override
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
                    pd["in_dir"] / "read-table/spectra",
                    pd["in_dir"] / "read-table/packed",
                    device,
                    id_col="bag_id",
                    batch_queries=1,
                    library_sidecar=pd["lib"],
                    c1_store=pd["c1"],
                    use_tta=False,
                    denoise_mode=dmode,
                    mask_zero_ce=True,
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
        norm_new = pl.read_parquet(new_eval_dir / pd["norm_fname"])
        norm_ref = pl.read_parquet(ref_eval_dir / pd["norm_fname"])
        z_mc = scored["v26_pf3_g8_multice"][pname]
        z_no = scored["v26_pf3_g8_nomultice"][pname]
        z_ref = scored["v21_pf3_g8"][pname]

        p_res: dict = {"n_queries": len(ids)}
        for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
            if col not in z_mc.columns or col not in z_ref.columns:
                continue
            nan_mc = int(z_mc[col].is_nan().sum())
            nan_ref = int(z_ref[col].is_nan().sum())
            m_mc = _align_mrr(z_mc, ids, col)
            m_no = _align_mrr(z_no, ids, col)
            m_ref = _align_mrr(z_ref, ids, col)
            m_norm_new = _align_mrr(norm_new, ids, col)
            m_norm_ref = _align_mrr(norm_ref, ids, col)
            p_res[col] = {
                "v26_multice_zeroce": round(float(m_mc.mean()), 5),
                "v26_nomultice_zeroce": round(float(m_no.mean()), 5),
                "v26_normal": round(float(m_norm_new.mean()), 5),
                "v21_zeroce": round(float(m_ref.mean()), 5),
                "v21_normal": round(float(m_norm_ref.mean()), 5),
                "v26_multice_vs_v21_zeroce": paired_family_bootstrap(m_mc, m_ref, fams),
                "v26_multice_vs_nomultice": paired_family_bootstrap(m_mc, m_no, fams),
                "v26_drop_zeroce_vs_normal": paired_family_bootstrap(m_mc, m_norm_new, fams),
                "v21_drop_zeroce_vs_normal": paired_family_bootstrap(m_ref, m_norm_ref, fams),
                "n_nan_v26": nan_mc,
                "n_nan_v21": nan_ref,
            }
        # 2-model Zero-CE blend (v26_multice + v21)
        blend_df = z_mc.select("bag_id", "row", "is_true", pl.col("specuni_rag").alias("_a")).join(
            z_ref.select("bag_id", "row", pl.col("specuni_rag").alias("_b")),
            on=["bag_id", "row"],
            how="inner",
        ).with_columns((0.5 * (pl.col("_a") + pl.col("_b"))).alias("_ens"))
        m_blend = _align_mrr(blend_df, ids, "_ens")
        p_res["blend_v26_plus_v21_rag"] = {
            "mrr25": round(float(m_blend.mean()), 5),
            "vs_v21_zeroce": paired_family_bootstrap(m_blend, _align_mrr(z_ref, ids, "specuni_rag"), fams),
            "vs_v26_zeroce": paired_family_bootstrap(m_blend, _align_mrr(z_mc, ids, "specuni_rag"), fams),
        }
        diag["panels"][pname] = p_res

    return diag


def _inspect_v26_diagnostics(stage2a_ckpt: Path, head1_src: Path) -> dict:
    """Verify bit-identical 217/217 forward_v5 lock and report learned physics module weights/gates."""
    ck_new = torch.load(stage2a_ckpt, map_location="cpu", weights_only=False)["model"]
    ck_src = torch.load(head1_src, map_location="cpu", weights_only=False)["model"]

    def _strip(sd: dict, prefix: str) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in sd.items():
            if k.startswith(prefix):
                sk = k[len(prefix) :]
                if sk.startswith("_orig_mod."):
                    sk = sk[len("_orig_mod.") :]
                out[sk] = v
        return out

    f_new = _strip(ck_new, "forward_v5.")
    f_src = _strip(ck_src, "forward_v5.")
    n_eq = sum(1 for k, v in f_new.items() if k in f_src and torch.equal(v, f_src[k]))

    info: dict = {
        "head1_bit_identical": f"{n_eq}/{len(f_new)}",
        "head1_exact_match": bool(n_eq == len(f_new) and len(f_new) == len(f_src)),
    }
    if "bilat_w_raw" in ck_new:
        bw = F.softplus(ck_new["bilat_w_raw"].float()).tolist()
        info["bilat_w_softplus"] = [round(float(x), 5) for x in bw]
    for gname in ("atom_peak.res_gate", "duel_head.peak_residual_duel.res_gate", "frag_tree_bias.out_proj.weight", "bilat_bag_in.2.weight", "duel_head.scan_bilat_in.2.weight"):
        k_match = next((k for k in ck_new if k.replace("_orig_mod.", "") == gname), None)
        if k_match is not None:
            t = ck_new[k_match].float()
            info[gname] = {
                "norm": round(float(t.norm().item()), 5),
                "abs_mean": round(float(t.abs().mean().item()), 5),
                "abs_max": round(float(t.abs().max().item()), 5),
            }
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SpecUni v26-PhysicsUpgrade end-to-end runner")
    ap.add_argument("--stages", type=str, default="stage2a,stage2b,eval")
    ap.add_argument("--head1-src", type=Path, default=RUNS / "specuni/v23_scale384_stage1/ema_stage2a.pt")
    ap.add_argument("--s2a-steps", type=int, default=8000)
    ap.add_argument("--s2a-batch-bags", type=int, default=8)
    ap.add_argument("--s2b-epochs", type=int, default=6)
    ap.add_argument("--c1-gate-scale", type=float, default=8.0)
    ap.add_argument("--c1-lr-scale", type=float, default=1.5)
    ap.add_argument("--pf3-cache-dir", type=Path, default=DATA / "tmp/specuni_stage2b_pf3_cache")
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v26_physics_20261202")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    args.out_work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s2a_dir = RUNS / "specuni/v26_physics_stage2a"
    s2b_dir = RUNS / "specuni/v26_physics_pf3_g8"
    s2a_ckpt = s2a_dir / "ema_stage2a.pt"
    s2b_ckpt = s2b_dir / "ema_stage2b.pt"

    if "stage2a" in stages:
        if s2a_ckpt.is_file():
            print(f"[v26] Stage-2a checkpoint already exists: {s2a_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(f"[v26] Starting Stage-2a ({args.s2a_steps} steps, B={args.s2a_batch_bags}, Head-1={args.head1_src})", flush=True)
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(s2a_dir),
                    "--init-ckpt", str(args.head1_src),
                    "--init-head1-only",
                    "--init-latent-ce",
                    "--freeze-head1",
                    "--l2sp-weight", "0.0",
                    "--v7-arch",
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
                    "--use-zeroce-multice-head1",
                    "--use-frag-tree-pair-bias",
                    "--use-peak-residual-duel",
                    "--batch-bags", str(args.s2a_batch_bags),
                    "--cands", "20",
                    "--train-s-max", "4",
                    "--total-steps", str(args.s2a_steps),
                    "--lr", "3e-4",
                    "--min-lr", "2e-5",
                    "--warmup-steps", "300",
                    "--s3-perm-weight", "0.25",
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "800",
                    "--wall-budget-s", "3600.0",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v26] Stage-2a done in {time.monotonic() - t0:.1f}s -> {s2a_ckpt}", flush=True)
        diag_info = _inspect_v26_diagnostics(s2a_ckpt, args.head1_src)
        (args.out_work / "stage2a_diagnostics.json").write_text(json.dumps(diag_info, indent=2) + "\n")
        print(f"[v26] Stage-2a diagnostics: {json.dumps(diag_info)}", flush=True)
        if not diag_info["head1_exact_match"]:
            raise RuntimeError(f"Head-1 bit-identical check FAILED: {diag_info['head1_bit_identical']}")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "stage2b" in stages:
        _assert_pf3_cache_present(args.pf3_cache_dir)
        if s2b_ckpt.is_file():
            print(f"[v26] Stage-2b checkpoint already exists: {s2b_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(f"[v26] Starting Stage-2b ({args.s2b_epochs} ep, PF3 g={args.c1_gate_scale}, lr_scale={args.c1_lr_scale})", flush=True)
            train_main(
                [
                    "stage2b",
                    "--out-dir", str(s2b_dir),
                    "--init-ckpt", str(s2a_ckpt),
                    "--cache-batch-bags", "16",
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
                    "--no-compile",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v26] Stage-2b done in {time.monotonic() - t0:.1f}s -> {s2b_ckpt}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "eval" in stages:
        _assert_pf3_cache_present(args.pf3_cache_dir)
        eval_dir = args.out_work / "eval_full"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if not (eval_dir / "eval_report.json").is_file():
            t0 = time.monotonic()
            print("[v26] Starting Full 5-Panel Eager Eval (bq=1, TTA ON)", flush=True)
            eval_main(
                [
                    "--ckpt", str(s2b_ckpt),
                    "--out-dir", str(eval_dir),
                    "--mode", "full",
                    "--batch-queries", "1",
                    "--no-compile",
                    "--rag-eval",
                    "--tta",
                    "--c1-cache-dir", str(args.pf3_cache_dir),
                ]
            )
            print(f"[v26] Full 5-panel eval done in {time.monotonic() - t0:.1f}s", flush=True)

        # RAG+C1 SwapGuard (NP500-k128) + H1 normal-CE nomultice ablation (~30s)
        sg_rag_path = args.out_work / "rag_swapguard.json"
        if not sg_rag_path.is_file():
            ck = torch.load(s2b_ckpt, map_location="cpu", weights_only=False)
            cfg = SpecUniConfig(**ck["config"])
            m = SpecUni(cfg)
            m.load_state_dict(ck["model"], strict=True)
            m.to(device).eval()
            dmode = str(getattr(cfg, "denoise_mode", "raw"))
            c1_np = C1CandidateStore.load(args.pf3_cache_dir / "np500_c1_scores.parquet")
            sg_rag = _eval_rag_swapguard(
                m, args.out_work / "rag_swapguard", device, batch_queries=1, c1_store=c1_np, denoise_mode=dmode
            )
            sg_rag_path.write_text(json.dumps(sg_rag, indent=2) + "\n")
            print(f"[v26] RAG+C1 SwapGuard: {json.dumps(sg_rag)}", flush=True)

            # Fast H1-k128 normal-CE ablation with use_zeroce_multice_head1=False
            h1_no_mc_pq = eval_dir / "h1_k128_nomultice.parquet"
            if not h1_no_mc_pq.is_file():
                m.cfg.use_zeroce_multice_head1 = False
                t_nm = time.monotonic()
                flash_root = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars"
                p_in = DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
                p_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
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
                lib_h1 = LibrarySidecar.open(
                    flash_root / "h1-k128-r25", p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
                    donor_readout=True, flash_analog=True,
                )
                c1_h1 = C1CandidateStore.load(args.pf3_cache_dir / "h1_c1_scores.parquet")
                df_h1_nm = score_specuni_panel(
                    m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                    device, id_col="bag_id", batch_queries=1, library_sidecar=lib_h1, c1_store=c1_h1,
                    use_tta=False, denoise_mode=dmode,
                )
                df_h1_nm.write_parquet(h1_no_mc_pq)
                nm_s = time.monotonic() - t_nm
                nm_res = {
                    col: round(float(mrr25_per_query(df_h1_nm, "bag_id", "is_true", col)["mrr25"].mean()), 5)
                    for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score", "specuni_rag")
                    if col in df_h1_nm.columns
                }
                nm_res["wall_s"] = round(nm_s, 2)
                nm_res["ms_per_q"] = round(1000.0 * nm_s / max(1, lbl_b.height), 1)
                (args.out_work / "h1_nomultice_ablation.json").write_text(json.dumps(nm_res, indent=2) + "\n")
                print(f"[v26] H1-k128 nomultice ablation: {json.dumps(nm_res)}", flush=True)
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Reference panels for head-to-head paired bootstrap & ensembles (reuse v25 cache if available!)
        v25_refs = DATA / "tmp/specuni_v25_freshtrunk_20261202/ref_evals"
        ref_root = args.out_work / "ref_panels"
        v21_ref_dir = v25_refs / "v21_pf3_g8" if (v25_refs / "v21_pf3_g8/w1.parquet").is_file() else (ref_root / "v21_pf3_g8")
        v7_ref_dir = v25_refs / "v7_pf3_g8" if (v25_refs / "v7_pf3_g8/w1.parquet").is_file() else (ref_root / "v7_pf3_g8")
        _score_ref_panels(RUNS / "specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt", args.pf3_cache_dir, v21_ref_dir, device)
        _score_ref_panels(RUNS / "specuni/v7_arch_pf3_g8/ema_stage2b.pt", args.pf3_cache_dir, v7_ref_dir, device)

        refs: dict[str, Path] = {"v21_pf3_g8": v21_ref_dir, "v7_pf3_g8": v7_ref_dir}
        v25_eval = DATA / "tmp/specuni_v25_freshtrunk_20261202/eval_full"
        if (v25_eval / "h1_k128.parquet").is_file() and (v25_eval / "np500_k128.parquet").is_file():
            refs["v25_pf3_g8"] = v25_eval

        # Spike audit + Per-head breakdown + Paired bootstraps + Blends
        summary: dict = {
            "stage2a_diagnostics": _inspect_v26_diagnostics(s2a_ckpt, args.head1_src),
            "spikes": {
                "h1_k128": _spike_audit(pl.read_parquet(eval_dir / "h1_k128.parquet")),
                "np500_k128": _spike_audit(pl.read_parquet(eval_dir / "np500_k128.parquet")),
            },
            "per_head": {
                "h1_k128": _per_head_breakdown(eval_dir, "h1_k128.parquet"),
                "np500_k128": _per_head_breakdown(eval_dir, "np500_k128.parquet"),
            },
            "paired_vs": {},
        }
        for rname, rdir in refs.items():
            summary["paired_vs"][rname] = _paired_comparison(eval_dir, rdir, args.pf3_cache_dir, rname)
        summary["diversity_and_blends"] = _diversity_and_blends(eval_dir, refs, args.pf3_cache_dir)
        (args.out_work / "comparison_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[v26] saved comparison_report.json", flush=True)

        # Zero-CE Diagnostic (with Multi-CE Head-1 ON + OFF ablation vs v21_pf3_g8)
        z_diag = _run_zeroce_diagnostic(
            s2b_ckpt,
            eval_dir,
            RUNS / "specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt",
            v21_ref_dir,
            args.pf3_cache_dir,
            args.out_work / "zeroce_diag",
        )
        (args.out_work / "zeroce_diagnostic.json").write_text(json.dumps(z_diag, indent=2) + "\n")
        print(f"[v26] saved zeroce_diagnostic.json (elapsed {z_diag['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
