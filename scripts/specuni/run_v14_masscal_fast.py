"""Single-job fast-decision runner for SpecUni v14-masscal.

Runs all 3 phases inside ONE GPU job with clean subprocess isolation between phases:
  Phase 0 (diag):  Zero-retrain diagnostic on frozen v7-arch (H1-k128 + NP500-k128 + SwapGuard NP500-k64),
                   measuring how strongly `ppm_mad` / `ppm_cal_gain` / `|delta_s_hat|` separates truth vs rival #1,
                   and caching v7-arch baseline predictions.
  Phase 1 (train): Warm-start `SpecUni v14-masscal` from `runs/specuni/v7_arch/ema_stage2a.pt` with
                   `--use-mass-self-cal --domain-rebalance --adduct-rebalance --head-lr-scale 0.25` for 4,000 steps.
  Phase 2 (eval):  Clean eval of `v14-masscal` EMA on SwapGuard NP500-k64 + NP500-k128 + H1-k128 (NoRAG) with
                   paired 5,000-draw family-bootstrap CIs vs v7-arch + adduct slice breakdown.

NEVER touches sealed H2.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, FastBagPacker, run_unified_step_from_raw
from casmi.specuni.eval import (
    _eval_swapguard,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map, _enable_cuda_fast_math, _move_to_dev


def _top1_denom(df: pl.DataFrame, q_col: str, t_col: str, sc_col: str, denom: int) -> float:
    pq = mrr25_per_query(df, q_col, t_col, sc_col)
    return float((pq["mrr25"] >= 0.9999).sum()) / float(max(1, denom))


def _load_np500_k128():
    np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    return np_lbl_b, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed"


def _load_h1_k128():
    h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    h1_ids = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
    h1_c = (
        pl.read_parquet(h1_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(h1_ids))
        .join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    return h1_lbl_b, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed"


def _score_panel_with_masscal(
    model: SpecUni,
    bags_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    batch_queries: int = 2,
) -> pl.DataFrame:
    """Score panel with SpecUni and also record bag-averaged (delta_s_hat, ppm_mad, ppm_cal_gain) in ppm."""
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    adduct_map = _build_adduct_map(spectra, model.cfg.adducts)
    s_max = int(model.cfg.s_max)

    c_df = cands_df
    if "formula" in c_df.columns:
        fv = c_df.select("formula").unique(maintain_order=True).with_row_index("_fid")
        c_df = c_df.join(fv, on="formula", how="left")
    else:
        c_df = c_df.with_columns(pl.lit(0, dtype=pl.UInt32).alias("_fid"))

    c_grp = (
        c_df.group_by("bag_id", maintain_order=True)
        .agg(
            pl.col("row").alias("rows"),
            pl.col("_fid").alias("fids"),
            pl.col("ik14").alias("ik14s"),
            pl.col("qid").first().alias("qid"),
            pl.col("is_true").alias("is_true") if "is_true" in c_df.columns else pl.lit(False).alias("is_true"),
        )
        .join(bags_df.select("bag_id", "spectra"), on="bag_id", how="inner")
    )
    bags_meta: list[dict] = []
    for r in c_grp.iter_rows(named=True):
        scans = list(r["spectra"])[:s_max]
        if not scans:
            continue
        rows_l = list(r["rows"])
        bags_meta.append(
            {
                "id": int(r["bag_id"]),
                "qid": int(r["qid"]),
                "rows": rows_l,
                "formula_ids": list(r["fids"]),
                "ik14s": list(r["ik14s"]),
                "is_true": list(r["is_true"]) if isinstance(r["is_true"], list) else [False] * len(rows_l),
                "spectra": scans,
            }
        )

    out_rows: dict[str, list] = {
        "bag_id": [],
        "qid": [],
        "ik14": [],
        "row": [],
        "is_true": [],
        "specuni_score": [],
        "specuni_ll_fwd": [],
        "delta_s_hat_ppm": [],
        "ppm_mad": [],
        "ppm_cal_gain": [],
    }
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=model.cfg.p_max)
    use_fp16 = device.type == "cuda"
    chunks = [bags_meta[i0 : i0 + batch_queries] for i0 in range(0, len(bags_meta), batch_queries)]

    def _pack_chunk(ch: list[dict]):
        c_max = max(len(b["rows"]) for b in ch)
        return packer.pack(ch, c_max=c_max, s_max=s_max, perm_b=0, pin=use_fp16)

    with torch.no_grad(), ThreadPoolExecutor(max_workers=1) as pack_pool:
        next_fut = pack_pool.submit(_pack_chunk, chunks[0]) if chunks else None
        for step_idx, chunk in enumerate(chunks):
            if use_fp16 and step_idx > 0 and step_idx % 20 == 0:
                torch.cuda.empty_cache()
            assert next_fut is not None
            raw_cpu, shape, meta_cpu = next_fut.result()
            if step_idx + 1 < len(chunks):
                next_fut = pack_pool.submit(_pack_chunk, chunks[step_idx + 1])
            raw = _move_to_dev(raw_cpu, device)
            meta = _move_to_dev(meta_cpu, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                out_nr, _ = run_unified_step_from_raw(model, raw, shape, meta, chunk_k=32, library=None, compute_perm=False)
            sc_np = out_nr.score.float().cpu().numpy()
            ll_np = out_nr.ll_fwd.float().cpu().numpy()
            mc_np = (
                (out_nr.mass_cal_bag.float().cpu().numpy() * 10.0)
                if out_nr.mass_cal_bag is not None
                else np.zeros((len(chunk), sc_np.shape[1], 3), dtype=np.float32)
            )
            for bi, b in enumerate(chunk):
                nc = len(b["rows"])
                out_rows["bag_id"].extend([b["id"]] * nc)
                out_rows["qid"].extend([b["qid"]] * nc)
                out_rows["ik14"].extend(b["ik14s"])
                out_rows["row"].extend(b["rows"])
                out_rows["is_true"].extend(b["is_true"])
                out_rows["specuni_score"].extend(sc_np[bi, :nc].tolist())
                out_rows["specuni_ll_fwd"].extend(ll_np[bi, :nc].tolist())
                out_rows["delta_s_hat_ppm"].extend(mc_np[bi, :nc, 0].tolist())
                out_rows["ppm_mad"].extend(mc_np[bi, :nc, 1].tolist())
                out_rows["ppm_cal_gain"].extend(mc_np[bi, :nc, 2].tolist())
    return pl.DataFrame(out_rows)


def _masscal_truth_vs_rival_stats(df: pl.DataFrame, rank_col: str = "specuni_score") -> dict:
    """Measure how strongly ppm_mad / ppm_cal_gain / |delta_s_hat| separates truth vs top-1 decoy."""
    t_mads, r_mads = [], []
    t_gains, r_gains = [], []
    t_deltas, r_deltas = [], []
    for _, grp in df.group_by("bag_id", maintain_order=True):
        t_rows = grp.filter(pl.col("is_true"))
        d_rows = grp.filter(~pl.col("is_true")).sort(rank_col, descending=True)
        if t_rows.height == 0 or d_rows.height == 0:
            continue
        t0 = t_rows.row(0, named=True)
        r0 = d_rows.row(0, named=True)
        # Skip bags where neither truth nor rival has >=2 calibrated peaks (ppm_mad == 0 for both and delta == 0)
        if t0["ppm_mad"] == 0.0 and r0["ppm_mad"] == 0.0 and t0["delta_s_hat_ppm"] == 0.0 and r0["delta_s_hat_ppm"] == 0.0:
            continue
        t_mads.append(float(t0["ppm_mad"]))
        r_mads.append(float(r0["ppm_mad"]))
        t_gains.append(float(t0["ppm_cal_gain"]))
        r_gains.append(float(r0["ppm_cal_gain"]))
        t_deltas.append(abs(float(t0["delta_s_hat_ppm"])))
        r_deltas.append(abs(float(r0["delta_s_hat_ppm"])))
    if not t_mads:
        return {"n_pairs": 0}
    tm, rm = np.asarray(t_mads), np.asarray(r_mads)
    tg, rg = np.asarray(t_gains), np.asarray(r_gains)
    td, rd = np.asarray(t_deltas), np.asarray(r_deltas)
    return {
        "rank_col": rank_col,
        "n_pairs": int(len(tm)),
        "truth_ppm_mad_mean": round(float(tm.mean()), 4),
        "rival1_ppm_mad_mean": round(float(rm.mean()), 4),
        "mad_diff_mean_t_minus_r": round(float((tm - rm).mean()), 4),
        "mad_diff_med_t_minus_r": round(float(np.median(tm - rm)), 4),
        "truth_lower_mad_rate": round(float((tm < rm).mean()), 4),
        "truth_cal_gain_mean": round(float(tg.mean()), 4),
        "rival1_cal_gain_mean": round(float(rg.mean()), 4),
        "truth_higher_gain_rate": round(float((tg > rg).mean()), 4),
        "truth_abs_delta_mean": round(float(td.mean()), 4),
        "rival1_abs_delta_mean": round(float(rd.mean()), 4),
        "frac_truth_shift_gt_3ppm": round(float((td > 3.0).mean()), 4),
    }


def _adduct_slice_breakdown(
    new_df: pl.DataFrame,
    ref_df: pl.DataFrame,
    lbl_b: pl.DataFrame,
    sc_col: str = "specuni_score",
) -> dict[str, dict]:
    """MRR@25 & Top-1 breakdown by adduct slice ([M+H]+, [M-H]-, [M+Na]+, [M+NH4]+, minor_adduct)."""
    slices = {
        "all": lbl_b["bag_id"].to_list(),
        "[M+H]+": lbl_b.filter(pl.col("adducts").list.contains("[M+H]+"))["bag_id"].to_list(),
        "[M-H]-": lbl_b.filter(pl.col("adducts").list.contains("[M-H]-"))["bag_id"].to_list(),
        "[M+Na]+": lbl_b.filter(pl.col("adducts").list.contains("[M+Na]+"))["bag_id"].to_list(),
        "[M+NH4]+": lbl_b.filter(pl.col("adducts").list.contains("[M+NH4]+"))["bag_id"].to_list(),
        "minor_adduct": lbl_b.filter(pl.col("minor_adduct"))["bag_id"].to_list(),
    }
    out: dict[str, dict] = {}
    for name, ids in slices.items():
        if not ids:
            continue
        id_s = pl.Series(ids)
        n_sub = new_df.filter(pl.col("bag_id").is_in(id_s))
        r_sub = ref_df.filter(pl.col("bag_id").is_in(id_s))
        n_mrr = mrr25_denom(n_sub, "bag_id", "is_true", sc_col, len(ids))
        r_mrr = mrr25_denom(r_sub, "bag_id", "is_true", sc_col, len(ids))
        n_t1 = _top1_denom(n_sub, "bag_id", "is_true", sc_col, len(ids))
        r_t1 = _top1_denom(r_sub, "bag_id", "is_true", sc_col, len(ids))
        out[name] = {
            "n": len(ids),
            "v14_mrr25": round(n_mrr, 5),
            "v7_mrr25": round(r_mrr, 5),
            "delta_mrr25": round(n_mrr - r_mrr, 5),
            "v14_top1": round(n_t1, 5),
            "v7_top1": round(r_t1, 5),
            "delta_top1": round(n_t1 - r_t1, 5),
        }
    return out


def _bootstrap_pair(new_df: pl.DataFrame, ref_df: pl.DataFrame, lbl_b: pl.DataFrame, sc_col: str) -> dict:
    pq_new = mrr25_per_query(new_df, "bag_id", "is_true", sc_col).rename({"mrr25": "new"})
    pq_ref = mrr25_per_query(ref_df, "bag_id", "is_true", sc_col).rename({"mrr25": "ref"})
    fam_col = "family" if "family" in lbl_b.columns else ("qid" if "qid" in lbl_b.columns else "bag_id")
    j = (
        lbl_b.select("bag_id", pl.col(fam_col).alias("_fam"))
        .join(pq_new, on="bag_id", how="left")
        .join(pq_ref, on="bag_id", how="left")
        .with_columns(pl.col("new").fill_null(0.0), pl.col("ref").fill_null(0.0))
    )
    return paired_family_bootstrap(j["new"].to_numpy(), j["ref"].to_numpy(), j["_fam"].to_numpy())


def _run_phase0_diag(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 0: Zero-retrain masscal diagnostic + v7-arch baseline ===", flush=True)
    ck_v7 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck_v7["config"])
    cfg.use_mass_self_cal = True  # Zero-init -> bit-exact v7-arch scores, exposes mass_cal_bag!
    model = SpecUni(cfg).to(device)
    missing, unexpected = model.load_state_dict(ck_v7["model"], strict=False)
    assert unexpected == [], f"Unexpected keys: {unexpected}"
    model.eval()
    print(f"[phase0] loaded v7-arch with zero-init masscal ({len(missing)} new zero-init tensors)", flush=True)

    (args.report_dir / "v7_sg").mkdir(parents=True, exist_ok=True)
    sg_v7 = _eval_swapguard(model, args.report_dir / "v7_sg", device, batch_queries=2, use_tta=False)
    sg_v7_clean = {k: v for k, v in sg_v7.items() if not k.endswith("_df")}
    print("v7-arch SG(k64):", json.dumps(sg_v7_clean), flush=True)

    h1_lbl_b, h1_b, h1_c, h1_sp, h1_pk = _load_h1_k128()
    np_lbl_b, np_b, np_c, np_sp, np_pk = _load_np500_k128()

    h1_df = _score_panel_with_masscal(model, h1_b, h1_c, h1_sp, h1_pk, device, batch_queries=1)
    np_df = _score_panel_with_masscal(model, np_b, np_c, np_sp, np_pk, device, batch_queries=2)
    h1_df.write_parquet(args.report_dir / "v7_h1.parquet")
    np_df.write_parquet(args.report_dir / "v7_np500.parquet")

    diag = {
        "v7_swapguard_k64": sg_v7_clean,
        "v7_h1_k128": {
            "norag_mrr25": round(mrr25_denom(h1_df, "bag_id", "is_true", "specuni_score", h1_lbl_b.height), 5),
            "norag_top1": round(_top1_denom(h1_df, "bag_id", "is_true", "specuni_score", h1_lbl_b.height), 5),
            "head1_fwd_mrr25": round(mrr25_denom(h1_df, "bag_id", "is_true", "specuni_ll_fwd", h1_lbl_b.height), 5),
        },
        "v7_np500_k128": {
            "norag_mrr25": round(mrr25_denom(np_df, "bag_id", "is_true", "specuni_score", np_lbl_b.height), 5),
            "norag_top1": round(_top1_denom(np_df, "bag_id", "is_true", "specuni_score", np_lbl_b.height), 5),
            "head1_fwd_mrr25": round(mrr25_denom(np_df, "bag_id", "is_true", "specuni_ll_fwd", np_lbl_b.height), 5),
        },
        "zero_retrain_masscal_h1_vs_score_rival1": _masscal_truth_vs_rival_stats(h1_df, "specuni_score"),
        "zero_retrain_masscal_h1_vs_fwd_rival1": _masscal_truth_vs_rival_stats(h1_df, "specuni_ll_fwd"),
        "zero_retrain_masscal_np500_vs_score_rival1": _masscal_truth_vs_rival_stats(np_df, "specuni_score"),
        "zero_retrain_masscal_np500_vs_fwd_rival1": _masscal_truth_vs_rival_stats(np_df, "specuni_ll_fwd"),
    }
    (args.report_dir / "phase0_diag.json").write_text(json.dumps(diag, indent=2))
    print("PHASE 0 DIAG:", json.dumps(diag, indent=2), flush=True)


def _run_phase2_eval(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)

    print("=== PHASE 2: Clean eval of SpecUni v14-masscal EMA vs v7-arch ===", flush=True)
    ema_path = args.run_dir / "ema_stage2a.pt"
    ck = torch.load(ema_path, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    print(f"[phase2] loaded {ema_path} (step={ck.get('step')}, use_mass_self_cal={cfg.use_mass_self_cal})", flush=True)

    (args.report_dir / "v14_sg").mkdir(parents=True, exist_ok=True)
    sg_v14 = _eval_swapguard(model, args.report_dir / "v14_sg", device, batch_queries=2, use_tta=False)
    sg_v14_clean = {k: v for k, v in sg_v14.items() if not k.endswith("_df")}
    print("v14-masscal SG(k64):", json.dumps(sg_v14_clean), flush=True)

    h1_lbl_b, h1_b, h1_c, h1_sp, h1_pk = _load_h1_k128()
    np_lbl_b, np_b, np_c, np_sp, np_pk = _load_np500_k128()

    t0 = time.monotonic()
    h1_df = score_specuni_panel(model, h1_b, h1_c, h1_sp, h1_pk, device, id_col="bag_id", batch_queries=1, library_sidecar=None)
    h1_s = time.monotonic() - t0
    t0 = time.monotonic()
    np_df = score_specuni_panel(model, np_b, np_c, np_sp, np_pk, device, id_col="bag_id", batch_queries=2, library_sidecar=None)
    np_s = time.monotonic() - t0

    h1_df.write_parquet(args.report_dir / "v14_h1.parquet")
    np_df.write_parquet(args.report_dir / "v14_np500.parquet")

    v7_h1 = pl.read_parquet(args.report_dir / "v7_h1.parquet")
    v7_np = pl.read_parquet(args.report_dir / "v7_np500.parquet")
    diag = json.loads((args.report_dir / "phase0_diag.json").read_text())

    # 50/50 ensemble diagnostic
    ens_h1 = h1_df.select("bag_id", "ik14", "is_true", "specuni_score").join(
        v7_h1.select("bag_id", "ik14", pl.col("specuni_score").alias("v7_sc")), on=["bag_id", "ik14"], how="inner"
    ).with_columns((0.5 * pl.col("specuni_score") + 0.5 * pl.col("v7_sc")).alias("ens_sc"))
    ens_np = np_df.select("bag_id", "ik14", "is_true", "specuni_score").join(
        v7_np.select("bag_id", "ik14", pl.col("specuni_score").alias("v7_sc")), on=["bag_id", "ik14"], how="inner"
    ).with_columns((0.5 * pl.col("specuni_score") + 0.5 * pl.col("v7_sc")).alias("ens_sc"))

    report = {
        "phase0_diag": diag,
        "v14_swapguard_k64": sg_v14_clean,
        "v14_h1_k128": {
            "norag_mrr25": round(mrr25_denom(h1_df, "bag_id", "is_true", "specuni_score", h1_lbl_b.height), 5),
            "norag_top1": round(_top1_denom(h1_df, "bag_id", "is_true", "specuni_score", h1_lbl_b.height), 5),
            "head1_fwd_mrr25": round(mrr25_denom(h1_df, "bag_id", "is_true", "specuni_ll_fwd", h1_lbl_b.height), 5),
            "ens50_mrr25": round(mrr25_denom(ens_h1, "bag_id", "is_true", "ens_sc", h1_lbl_b.height), 5),
            "wall_s": round(h1_s, 2),
        },
        "v14_np500_k128": {
            "norag_mrr25": round(mrr25_denom(np_df, "bag_id", "is_true", "specuni_score", np_lbl_b.height), 5),
            "norag_top1": round(_top1_denom(np_df, "bag_id", "is_true", "specuni_score", np_lbl_b.height), 5),
            "head1_fwd_mrr25": round(mrr25_denom(np_df, "bag_id", "is_true", "specuni_ll_fwd", np_lbl_b.height), 5),
            "ens50_mrr25": round(mrr25_denom(ens_np, "bag_id", "is_true", "ens_sc", np_lbl_b.height), 5),
            "wall_s": round(np_s, 2),
        },
        "bootstrap_vs_v7": {
            "h1_score": _bootstrap_pair(h1_df, v7_h1, h1_lbl_b, "specuni_score"),
            "h1_ll_fwd": _bootstrap_pair(h1_df, v7_h1, h1_lbl_b, "specuni_ll_fwd"),
            "np500_score": _bootstrap_pair(np_df, v7_np, np_lbl_b, "specuni_score"),
            "np500_ll_fwd": _bootstrap_pair(np_df, v7_np, np_lbl_b, "specuni_ll_fwd"),
        },
        "adduct_slices_h1_k128": _adduct_slice_breakdown(h1_df, v7_h1, h1_lbl_b, "specuni_score"),
        "adduct_slices_np500_k128": _adduct_slice_breakdown(np_df, v7_np, np_lbl_b, "specuni_score"),
    }
    (args.report_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("FINAL REPORT:", json.dumps(report, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Single-job fast-decision runner for SpecUni v14-masscal")
    p.add_argument("--phase", choices=["all", "diag", "eval"], default="all")
    p.add_argument("--init-ckpt", type=Path, default=ROOT / "runs/specuni/v7_arch/ema_stage2a.pt")
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/specuni/v14_masscal")
    p.add_argument("--report-dir", type=Path, default=ROOT / "data/tmp/specuni_v14_masscal_20261201")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-bags", type=int, default=6)
    p.add_argument("--cands", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head-lr-scale", type=float, default=0.25)
    p.add_argument("--minor-adduct-weight", type=float, default=2.0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if args.phase == "diag":
        _run_phase0_diag(args)
        return
    if args.phase == "eval":
        _run_phase2_eval(args)
        return

    t0 = time.monotonic()
    py = sys.executable
    this_script = str(Path(__file__).resolve())

    # Phase 0: clean subprocess for zero-retrain diagnostic + v7 baseline (skip if cached)
    if not (
        (args.report_dir / "phase0_diag.json").is_file()
        and (args.report_dir / "v7_h1.parquet").is_file()
        and (args.report_dir / "v7_np500.parquet").is_file()
    ):
        subprocess.run(
            [py, this_script, "--phase", "diag", "--init-ckpt", str(args.init_ckpt), "--report-dir", str(args.report_dir)],
            check=True,
        )
    else:
        print(f"[all] reusing cached Phase 0 baseline in {args.report_dir}", flush=True)

    # Read exact architecture geometry from init_ckpt so warm-start has unexpected==0!
    ck_meta = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)["config"]
    cross_layers = int(ck_meta.get("cross_layers", 3))
    duel_layers = int(ck_meta.get("duel_axial_layers", 2))
    ls_init = float(ck_meta.get("layerscale_init", 0.0))

    # Phase 1: clean subprocess for 4,000-step warm-start training
    train_cmd = [
        py, "-m", "casmi.specuni.train", "stage2a",
        "--out-dir", str(args.run_dir),
        "--init-ckpt", str(args.init_ckpt),
        "--cross-layers", str(cross_layers),
        "--duel-axial-layers", str(duel_layers),
        "--layerscale-init", str(ls_init),
        "--v7-arch",
        "--use-mass-self-cal",
        "--domain-rebalance",
        "--adduct-rebalance",
        "--minor-adduct-weight", str(args.minor_adduct_weight),
        "--head-lr-scale", str(args.head_lr_scale),
        "--lr", str(args.lr),
        "--backbone-lr-scale", "0.10",
        "--bottom-gnn-lr-scale", "0.05",
        "--batch-bags", str(args.batch_bags),
        "--cands", str(args.cands),
        "--train-s-max", "6",
        "--total-steps", str(args.steps),
        "--wall-budget-s", "1600",
        "--s3-perm-weight", "0.25",
    ]
    if not args.resume:
        train_cmd.append("--fresh")
    subprocess.run(train_cmd, check=True)

    # Phase 2: clean subprocess for final eval + adduct slice breakdown + bootstrap CIs
    subprocess.run(
        [py, this_script, "--phase", "eval", "--run-dir", str(args.run_dir), "--report-dir", str(args.report_dir)],
        check=True,
    )
    print(f"[all] total wall time: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
