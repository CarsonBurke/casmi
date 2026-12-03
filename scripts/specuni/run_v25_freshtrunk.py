"""End-to-end pipeline for SpecUni v25-FreshTrunk-d256-ZeroCE-PF3.

Harvests the independent all-time Zero-CE Head-1 trunk (`forward_v5.*` + shape-matching
`latent_ce_est.*`) from `runs/specuni/v23_scale384_stage1/ema_stage2a.pt` into a fresh
`d_cross=256` `v21`-config SpecUni model:
  1. Stage-2a (`stage2a`): Strict transfer of 217/217 `forward_v5.*` (+ 10/10 `latent_ce_est.*`)
     tensors + `freeze_head1()` + 8k steps 100% model-mined S3 polish (`AtomPeak(0.05)`,
     `PeakDuel`, `LatentCEEstimator`, `ce_drop_prob=0.45`, `ce_aux_weight=0.10`,
     `use_mass_self_cal`, `SpecDenoise ABC`) -> `runs/specuni/v25_freshtrunk_d256_stage2a/ema_stage2a.pt`.
  2. Stage-2b (`stage2b`): Calibrated `C1PeakFormer v3` RAG readout (`--c1-gate-scale 8.0
     --c1-lr-scale 1.5`), reusing `data/tmp/specuni_stage2b_pf3_cache/` directly (ZERO cache
     recomputation) -> `runs/specuni/v25_freshtrunk_d256_pf3/ema_stage2b.pt`.
  3. Eval (`eval`): Full 5-panel eager eval (`--no-compile`, `--batch-queries 1`), RAG+C1
     SwapGuard, spike audit, Zero-CE diagnostic (`H1-ZeroCE`, `NP500-ZeroCE` vs `v21_pf3_g8`),
     paired 5,000-draw family-cluster bootstrap vs `v21_pf3_g8`, `v7_pf3_g8`, `v23_pf3`, and
     `v21_pf2`, plus 2-model (`v25+v21`) and 3-model (`v25+v21+v7`) diversity blends & rank
     correlations.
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

from casmi.isoformer.c1_sidecar import C1CandidateStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT
from casmi.specuni.eval import (
    _eval_rag_swapguard,
    mrr25_denom,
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
    print(f"[v25] reusing existing PF3 C1 caches from {cache_dir}: {stats}", flush=True)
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
    for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score", "specuni_rag"):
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
        print(f"[v25] reusing cached reference panel scores in {out_dir}", flush=True)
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
    print(f"[v25] scored ref panels for {ckpt.parent.name} in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)


def _paired_comparison(eval_dir: Path, ref_eval_dir: Path, c1_cache_dir: Path, label: str) -> dict:
    """5,000-draw paired family-cluster bootstrap across NP500, H1, and W1 slices."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"vs": label, "ref_eval_dir": str(ref_eval_dir)}

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    # 1. NP500-k128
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

    # 2. H1-k128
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

    # 3. W1 slices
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
    """Compute equal-weight blends across H1, NP500, and W1, paired bootstraps, and pairwise score correlations."""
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

    all_dirs = {"v25_pf3_g8": eval_dir, **refs}
    combos: list[tuple[str, list[str]]] = [
        ("v25_pf3_g8", ["v25_pf3_g8"]),
        ("v21_pf3_g8", ["v21_pf3_g8"]),
        ("v7_pf3_g8", ["v7_pf3_g8"]),
        ("v25_pf3_g8+v21_pf3_g8", ["v25_pf3_g8", "v21_pf3_g8"]),
        ("v25_pf3_g8+v7_pf3_g8", ["v25_pf3_g8", "v7_pf3_g8"]),
        ("v21_pf3_g8+v7_pf3_g8", ["v21_pf3_g8", "v7_pf3_g8"]),
        ("v25_pf3_g8+v21_pf3_g8+v7_pf3_g8", ["v25_pf3_g8", "v21_pf3_g8", "v7_pf3_g8"]),
    ]
    if "v21_pf2" in refs and refs["v21_pf2"].is_dir():
        combos.append(("v25_pf3_g8+v21_pf2", ["v25_pf3_g8", "v21_pf2"]))
    if "d10x_v1_pf2" in refs and refs["d10x_v1_pf2"].is_dir():
        combos.append(("v25_pf3_g8+v21_pf3_g8+v7_pf3_g8+d10x_v1_pf2", ["v25_pf3_g8", "v21_pf3_g8", "v7_pf3_g8", "d10x_v1_pf2"]))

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

    # Paired bootstraps for key diversity questions
    boot_pairs = [
        ("v25+v21_vs_v21_solo", "v25_pf3_g8+v21_pf3_g8", "v21_pf3_g8"),
        ("v25+v21_vs_v25_solo", "v25_pf3_g8+v21_pf3_g8", "v25_pf3_g8"),
        ("v25+v21+v7_vs_v21+v7", "v25_pf3_g8+v21_pf3_g8+v7_pf3_g8", "v21_pf3_g8+v7_pf3_g8"),
        ("v25+v7_vs_v21+v7", "v25_pf3_g8+v7_pf3_g8", "v21_pf3_g8+v7_pf3_g8"),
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

    # Pairwise candidate-score Pearson correlation to measure genuine basin diversity
    corr_pairs = [
        ("v25_vs_v21", "v25_pf3_g8", "v21_pf3_g8"),
        ("v25_vs_v7", "v25_pf3_g8", "v7_pf3_g8"),
        ("v21_vs_v7", "v21_pf3_g8", "v7_pf3_g8"),
    ]
    for label, ka, kb in corr_pairs:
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
    """Evaluate H1-ZeroCE and NP500-ZeroCE (query CE=NaN) for v25_pf3_g8 vs v21_pf3_g8 + 2-model blend."""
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

    def _align_mrr(df: pl.DataFrame, ids: list[int], col: str) -> list[float]:
        mp = dict(mrr25_per_query(df, "bag_id", "is_true", col).iter_rows())
        return [float(mp.get(i, 0.0)) for i in ids]

    scored: dict[str, dict[str, pl.DataFrame]] = {"v25_pf3_g8": {}, "v21_pf3_g8": {}}
    report: dict = {"models": {}}
    for tag, ck_p, norm_dir in (
        ("v25_pf3_g8", new_ckpt, new_eval_dir),
        ("v21_pf3_g8", ref_ckpt, ref_eval_dir),
    ):
        if not ck_p.is_file():
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg)
        m.load_state_dict(ck["model"], strict=True)
        m.to(device).eval()
        dmode = str(getattr(cfg, "denoise_mode", "raw"))
        m_rep: dict = {"ckpt": str(ck_p), "d_cross": int(cfg.d_cross), "denoise_mode": dmode, "use_latent_ce": bool(cfg.use_latent_ce)}
        for pname, pinfo in panels.items():
            out_pq = out_dir / f"{tag}_{pname}.parquet"
            if out_pq.is_file():
                df_z = pl.read_parquet(out_pq)
            else:
                df_z = score_specuni_panel(
                    m,
                    pinfo["qdf"],
                    pinfo["cdf"],
                    pinfo["in_dir"] / "read-table/spectra",
                    pinfo["in_dir"] / "read-table/packed",
                    device,
                    id_col="bag_id",
                    batch_queries=1,
                    library_sidecar=pinfo["lib"],
                    c1_store=pinfo["c1"],
                    use_tta=False,
                    denoise_mode=dmode,
                    mask_zero_ce=True,
                )
                df_z.write_parquet(out_pq)
            scored[tag][pname] = df_z
            n_nan = sum(
                int(df_z[c].is_nan().sum() + df_z[c].is_null().sum())
                for c in ("specuni_score", "specuni_rag", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel")
                if c in df_z.columns
            )
            n_q = pinfo["lbl_b"].height
            p_rep: dict = {"n_nan": n_nan}
            for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                if col in df_z.columns:
                    p_rep[col] = round(mrr25_denom(df_z, "bag_id", "is_true", col, n_q), 5)
            norm_fp = norm_dir / pinfo["norm_fname"]
            if norm_fp.is_file():
                df_norm = pl.read_parquet(norm_fp)
                p_rep["delta_vs_normal_ce"] = {}
                for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd"):
                    if col in df_z.columns and col in df_norm.columns:
                        p_rep["delta_vs_normal_ce"][col] = paired_family_bootstrap(
                            _align_mrr(df_z, pinfo["ids"], col),
                            _align_mrr(df_norm, pinfo["ids"], col),
                            pinfo["fams"],
                        )
            m_rep[pname] = p_rep
        report["models"][tag] = m_rep
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if scored["v25_pf3_g8"] and scored["v21_pf3_g8"]:
        report["v25_vs_v21_zeroce"] = {}
        report["blend_v25_plus_v21_zeroce"] = {}
        for pname, pinfo in panels.items():
            if pname in scored["v25_pf3_g8"] and pname in scored["v21_pf3_g8"]:
                dn = scored["v25_pf3_g8"][pname]
                dr = scored["v21_pf3_g8"][pname]
                comp_p: dict = {}
                for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                    if col in dn.columns and col in dr.columns:
                        comp_p[col] = paired_family_bootstrap(
                            _align_mrr(dn, pinfo["ids"], col),
                            _align_mrr(dr, pinfo["ids"], col),
                            pinfo["fams"],
                        )
                report["v25_vs_v21_zeroce"][pname] = comp_p
                # 2-model Zero-CE blend
                j = dn.select("bag_id", "row", "is_true", pl.col("specuni_rag").alias("_a"), pl.col("specuni_score").alias("_an")).join(
                    dr.select("bag_id", "row", pl.col("specuni_rag").alias("_b"), pl.col("specuni_score").alias("_bn")),
                    on=["bag_id", "row"],
                    how="inner",
                ).with_columns(((pl.col("_a") + pl.col("_b")) * 0.5).alias("_ens_rag"), ((pl.col("_an") + pl.col("_bn")) * 0.5).alias("_ens_norag"))
                ens_rag = _align_mrr(j, pinfo["ids"], "_ens_rag")
                v21_rag = _align_mrr(dr, pinfo["ids"], "specuni_rag")
                v25_rag = _align_mrr(dn, pinfo["ids"], "specuni_rag")
                report["blend_v25_plus_v21_zeroce"][pname] = {
                    "rag": round(float(np.mean(ens_rag)), 5),
                    "norag": round(float(np.mean(_align_mrr(j, pinfo["ids"], "_ens_norag"))), 5),
                    "vs_v21_solo": paired_family_bootstrap(ens_rag, v21_rag, pinfo["fams"]),
                    "vs_v25_solo": paired_family_bootstrap(ens_rag, v25_rag, pinfo["fams"]),
                }
    report["elapsed_s"] = round(time.monotonic() - t_z0, 1)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SpecUni v25-FreshTrunk-d256-ZeroCE-PF3 pipeline")
    p.add_argument("--stages", type=str, default="stage2a,stage2b,eval", help="Comma-separated stages to run")
    p.add_argument("--src-stage1-ckpt", type=Path, default=RUNS / "specuni/v23_scale384_stage1/ema_stage2a.pt")
    p.add_argument("--out-s2a", type=Path, default=RUNS / "specuni/v25_freshtrunk_d256_stage2a")
    p.add_argument("--out-s2b", type=Path, default=RUNS / "specuni/v25_freshtrunk_d256_pf3")
    p.add_argument("--c1-cache-dir", type=Path, default=DATA / "tmp/specuni_stage2b_pf3_cache")
    p.add_argument("--work-dir", type=Path, default=DATA / "tmp/specuni_v25_freshtrunk_20261202")
    p.add_argument("--s2a-steps", type=int, default=8000)
    p.add_argument("--s2a-batch-bags", type=int, default=8)
    p.add_argument("--cands", type=int, default=20)
    p.add_argument("--train-s-max", type=int, default=4)
    p.add_argument("--cache-batch-bags", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    t0 = time.monotonic()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    eval_dir = work / "eval_full"
    export_dir = work / "v8_export"
    ckpt_s1 = Path(args.src_stage1_ckpt)
    ckpt_s2a = Path(args.out_s2a) / "ema_stage2a.pt"
    ckpt_s2b = Path(args.out_s2b) / "ema_stage2b.pt"
    c1_cache_dir = Path(args.c1_cache_dir)

    if "stage2a" in stages:
        if not ckpt_s1.is_file():
            raise FileNotFoundError(f"Source Stage-1 trunk not found: {ckpt_s1}")
        if not ckpt_s2a.is_file():
            print(
                f"[v25] === Stage-2a: Frozen Head-1 (from {ckpt_s1}) + init LatentCE + 100% S3 d_cross=256 "
                f"({args.s2a_steps} steps, B={args.s2a_batch_bags}, K={args.cands}, S={args.train_s_max}) ===",
                flush=True,
            )
            train_main([
                "stage2a",
                "--out-dir", str(args.out_s2a),
                "--init-ckpt", str(ckpt_s1),
                "--init-head1-only",
                "--init-latent-ce",
                "--freeze-head1",
                "--l2sp-weight", "0.0",
                "--v7-arch",
                "--d-cross", "256",
                "--cross-layers", "4",
                "--duel-axial-layers", "3",
                "--layerscale-init", "0.28",
                "--freeze-bottom-gnn", "0",
                "--bottom-gnn-lr-scale", "0.05",
                "--backbone-lr-scale", "0.10",
                "--bottom-gnn-layers", "3",
                "--domain-rebalance",
                "--expanded-v4-data",
                "--expanded-v4-frac", "0.0",
                "--denoise-mode", "ABC",
                "--use-atom-peak",
                "--atom-peak-gate-init", "0.05",
                "--use-peak-duel",
                "--use-latent-ce",
                "--ce-drop-prob", "0.45",
                "--ce-aux-weight", "0.10",
                "--use-mass-self-cal",
                "--batch-bags", str(args.s2a_batch_bags),
                "--cands", str(args.cands),
                "--train-s-max", str(args.train_s_max),
                "--total-steps", str(args.s2a_steps),
                "--wall-budget-s", "0",
                "--lr", "3e-4",
                "--min-lr", "2e-5",
                "--warmup-steps", "300",
                "--s3-perm-weight", "0.25",
                "--perm-ramp-start", "400",
                "--perm-ramp-steps", "800",
                "--seed", str(args.seed),
            ])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[v25] reusing existing Stage-2a ckpt: {ckpt_s2a}", flush=True)

        # Verify 217/217 bit-identical Head-1 lock
        sd1 = torch.load(ckpt_s1, map_location="cpu", weights_only=False)["model"]
        sd2 = torch.load(ckpt_s2a, map_location="cpu", weights_only=False)["model"]
        fwd_keys = [k for k in sd1 if k.startswith("forward_v5.")]
        n_eq = sum(1 for k in fwd_keys if torch.equal(sd1[k], sd2[k]))
        print(f"[v25] Head-1 bit-identical check: {n_eq}/{len(fwd_keys)} forward_v5 tensors match v23_scale384_stage1", flush=True)
        assert n_eq == len(fwd_keys) == 217, f"Head-1 drift detected: {n_eq}/{len(fwd_keys)}"

    if "stage2b" in stages:
        _assert_pf3_cache_present(c1_cache_dir)
        if not ckpt_s2b.is_file():
            print(f"[v25] === Stage-2b: Calibrated PF3 g8 RAG readout -> {ckpt_s2b} ===", flush=True)
            train_main([
                "stage2b",
                "--out-dir", str(args.out_s2b),
                "--init-ckpt", str(ckpt_s2a),
                "--cache-batch-bags", str(args.cache_batch_bags),
                "--rag-batch-bags", "32",
                "--cands", "24",
                "--epochs", "6",
                "--lr", "3e-4",
                "--weight-decay", "0.03",
                "--rag-dropout", "0.35",
                "--use-exact-flash-feat",
                "--use-c1-readout",
                "--c1-dropout", "0.45",
                "--c1-gate-scale", "8.0",
                "--c1-lr-scale", "1.5",
                "--c1-oos-weight", "1.0",
                "--sg-perm-bags", "0",
                "--sg-perm-weight", "0.0",
                "--c1-scores-path", str(c1_cache_dir / "s3_fit_c1_scores.parquet"),
                "--seed", str(args.seed),
            ])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[v25] reusing existing Stage-2b ckpt: {ckpt_s2b}", flush=True)

    if "eval" in stages:
        _assert_pf3_cache_present(c1_cache_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not (eval_dir / "eval_report.json").is_file():
            print(f"[v25] === Full 5-Panel Eval (eager, batch_queries=1) -> {eval_dir} ===", flush=True)
            eval_main([
                "--ckpt", str(ckpt_s2b),
                "--out-dir", str(eval_dir),
                "--mode", "full",
                "--batch-queries", "1",
                "--rag-eval",
                "--no-compile",
                "--c1-cache-dir", str(c1_cache_dir),
                "--export-dir", str(export_dir),
            ])
        else:
            print(f"[v25] reusing existing 5-panel eval in {eval_dir}", flush=True)

        # RAG+C1 SwapGuard on NP500-k128
        ck = torch.load(ckpt_s2b, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg).to(device)
        m.load_state_dict(ck["model"], strict=True)
        m.eval()
        rag_sg = _eval_rag_swapguard(
            m,
            eval_dir,
            device,
            c1_store=C1CandidateStore.load(c1_cache_dir / "np500_c1_scores.parquet"),
            batch_queries=1,
            denoise_mode=str(getattr(cfg, "denoise_mode", "raw")),
        )
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Score v21_pf3_g8 & v7_pf3_g8 on H1, NP500, W1 using the same PF3 cache for exact apples-to-apples blends
        ref_v21_pf3 = work / "ref_evals/v21_pf3_g8"
        ref_v7_pf3 = work / "ref_evals/v7_pf3_g8"
        v21_pf3_ckpt = RUNS / "specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt"
        v7_pf3_ckpt = RUNS / "specuni/v7_arch_pf3_g8/ema_stage2b.pt"
        if v21_pf3_ckpt.is_file():
            _score_ref_panels(v21_pf3_ckpt, c1_cache_dir, ref_v21_pf3, device)
        if v7_pf3_ckpt.is_file():
            _score_ref_panels(v7_pf3_ckpt, c1_cache_dir, ref_v7_pf3, device)

        v21_pf2_eval = DATA / "tmp/specuni_stage2b_pf2_20261202/v21_zeroce_peakduel_pf2/eval_full"
        d10x_pf2_eval = DATA / "tmp/specuni_stage2b_pf2_20261202/data10x_v1_pf2/eval_full"
        v23_pf3_eval = DATA / "tmp/specuni_v23_scale384_20261202/eval_full"

        comp: dict = {
            "elapsed_total_s": round(time.monotonic() - t0, 1),
            "rag_swapguard_np500_k128": rag_sg,
            "h1_per_head": _per_head_breakdown(eval_dir, "h1_k128.parquet"),
            "np500_per_head": _per_head_breakdown(eval_dir, "np500_k128.parquet"),
            "spike_audit": {
                "h1_k128": _spike_audit(pl.read_parquet(eval_dir / "h1_k128.parquet")),
                "np500_k128": _spike_audit(pl.read_parquet(eval_dir / "np500_k128.parquet")),
            },
        }
        if ref_v21_pf3.is_dir():
            comp["vs_v21_pf3_g8"] = _paired_comparison(eval_dir, ref_v21_pf3, c1_cache_dir, "v21_zeroce_peakduel_pf3_g8")
        if ref_v7_pf3.is_dir():
            comp["vs_v7_pf3_g8"] = _paired_comparison(eval_dir, ref_v7_pf3, c1_cache_dir, "v7_arch_pf3_g8")
        if v23_pf3_eval.is_dir():
            comp["vs_v23_scale384_pf3"] = _paired_comparison(eval_dir, v23_pf3_eval, c1_cache_dir, "v23_scale384_zeroce_pf3")
        if v21_pf2_eval.is_dir():
            comp["vs_v21_pf2"] = _paired_comparison(eval_dir, v21_pf2_eval, c1_cache_dir, "v21_zeroce_peakduel_pf2")

        refs_map = {
            "v21_pf3_g8": ref_v21_pf3,
            "v7_pf3_g8": ref_v7_pf3,
            "v21_pf2": v21_pf2_eval,
            "d10x_v1_pf2": d10x_pf2_eval,
        }
        comp["diversity_and_blends"] = _diversity_and_blends(eval_dir, refs_map, c1_cache_dir)

        sd2a = torch.load(ckpt_s2a, map_location="cpu", weights_only=False)["model"]
        gates: dict = {}
        for gkey in ("atom_peak.res_gate", "duel_head.peak_duel.res_gate"):
            if gkey in sd2a:
                t = sd2a[gkey].float()
                gates[gkey] = {
                    "norm": round(float(t.norm().item()), 5),
                    "abs_mean": round(float(t.abs().mean().item()), 5),
                    "abs_max": round(float(t.abs().max().item()), 5),
                }
        if gates:
            comp["gate_norms"] = gates
        (work / "comparison_report.json").write_text(json.dumps(comp, indent=2) + "\n")
        print("COMPARISON REPORT:", json.dumps(comp, indent=2), flush=True)

        # Zero-CE diagnostic vs v21_pf3_g8 (+ 2-model Zero-CE blend)
        print("[v25] === Zero-CE Diagnostic (H1-ZeroCE & NP500-ZeroCE vs v21_pf3_g8) ===", flush=True)
        z_rep = _run_zeroce_diagnostic(
            new_ckpt=ckpt_s2b,
            new_eval_dir=eval_dir,
            ref_ckpt=v21_pf3_ckpt,
            ref_eval_dir=ref_v21_pf3,
            c1_cache_dir=c1_cache_dir,
            out_dir=work / "zeroce_diag",
        )
        (work / "zeroce_diagnostic.json").write_text(json.dumps(z_rep, indent=2) + "\n")
        print("ZEROCE DIAGNOSTIC:", json.dumps(z_rep, indent=2), flush=True)

    if "zeroce" in stages and "eval" not in stages:
        _assert_pf3_cache_present(c1_cache_dir)
        v21_pf3_ckpt = RUNS / "specuni/v21_zeroce_peakduel_pf3_g8/ema_stage2b.pt"
        ref_v21_pf3 = work / "ref_evals/v21_pf3_g8"
        print("[v25] === Zero-CE Diagnostic (H1-ZeroCE & NP500-ZeroCE vs v21_pf3_g8) ===", flush=True)
        z_rep = _run_zeroce_diagnostic(
            new_ckpt=ckpt_s2b,
            new_eval_dir=eval_dir,
            ref_ckpt=v21_pf3_ckpt,
            ref_eval_dir=ref_v21_pf3,
            c1_cache_dir=c1_cache_dir,
            out_dir=work / "zeroce_diag",
        )
        (work / "zeroce_diagnostic.json").write_text(json.dumps(z_rep, indent=2) + "\n")
        print("ZEROCE DIAGNOSTIC:", json.dumps(z_rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
