"""End-to-end pipeline for SpecUni v27 (`12k` Stage-2a + `SpecEmbed-v2` 406k Centered/SwapGuard Stage-2b).

Combines our two biggest breakthroughs on top of our all-time Zero-CE Head-1 trunk
(`runs/specuni/v23_scale384_stage1/ema_stage2a.pt`, 217/217 bit-identical `forward_v5.*` +
10/10 warm `latent_ce_est.*`):
  1. `v26` Physics Upgrades (`use_bilat_unmatched=True`, `use_frag_tree_pair_bias=True`,
     `use_peak_residual_duel=True`, serving `use_zeroce_multice_head1=False`) trained for
     **12,000 Stage-2a steps** (`B=8, K=20, S=4`, 100% S3, `ce_drop_prob=0.45`, `--s3-perm-weight 0.28`)
     to close `v26`'s `-0.020` `H1 r_cross` gap vs `v21` while tightening SwapGuard `median_rho`.
  2. V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG + `C1PeakFormer v3` Stage-2b
     (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70`) with:
       - Zero-mean `r_lib_analog` centering (`--analog-mean-weight 0.02`, eliminating the
         `+9.5..+15.0` query-constant drift diagnosed in `stage2b-sev2-406k`), and
       - Leak-free cross-bag SwapGuard regularization (`--sg-perm-bags 8 --sg-perm-weight 0.10
         --sg-perm-var-weight 0.0`).
  3. Full 5-panel eager eval on `SEv2-406k` sidecars (`--no-compile --batch-queries 1`, TTA ON),
     Zero-CE diagnostic (`H1-ZeroCE` & `NP500-ZeroCE` vs `v21_sev2_pf3` & `v26_physics_sev2_pf3`),
     RAG+C1 SwapGuard, drift/spike forensics, paired 5,000-draw family-cluster bootstraps, and blends.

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
    _resolve_panel_sidecar,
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

DEFAULT_SEV2_SIDECAR_ROOT = DATA / "tmp/specuni_stage2b_sev2_406k_20261202/sidecars"
DEFAULT_PF3_CACHE_DIR = DATA / "tmp/specuni_stage2b_pf3_cache"


def _assert_inputs_present(sidecar_root: Path, c1_cache_dir: Path) -> None:
    for sub in ("s3_fit", "w1", "np500", "h1"):
        if not (sidecar_root / sub / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing SEv2-406k sidecar: {sidecar_root / sub}")
    for fname in ("s3_fit_c1_scores.parquet", "w1_c1_scores.parquet", "np500_c1_scores.parquet", "h1_c1_scores.parquet"):
        if not (c1_cache_dir / fname).is_file():
            raise FileNotFoundError(f"Missing PF3 C1 cache: {c1_cache_dir / fname}")


def _drift_and_spike_audit(df: pl.DataFrame) -> dict:
    """Measure rag-norag drift (mean, q_mean_sd, q_d_sd, std_ratio) and spike counts."""
    if "specuni_rag" not in df.columns or "specuni_score" not in df.columns:
        return {}
    d = (df["specuni_rag"] - df["specuni_score"]).to_numpy().astype(np.float64)
    y = df["is_true"].to_numpy().astype(bool)
    n_nan = int(np.isnan(d).sum())
    finite = np.isfinite(d)
    df_f = d[finite]
    yf = y[finite]

    # Per-query drift vs within-query signal spread
    q_stats = (
        df.with_columns((pl.col("specuni_rag") - pl.col("specuni_score")).alias("_d"))
        .group_by("bag_id")
        .agg(
            pl.col("_d").mean().alias("q_mean"),
            pl.col("_d").std().alias("q_d_sd"),
            pl.col("specuni_rag").std().alias("sd_rag"),
            pl.col("specuni_score").std().alias("sd_nr"),
        )
        .with_columns((pl.col("sd_rag") / pl.col("sd_nr").clip(lower_bound=1e-6)).alias("std_ratio"))
    )
    out: dict = {
        "n_rows": int(len(d)),
        "n_nan": n_nan,
        "max_delta": round(float(df_f.max()), 4) if len(df_f) else None,
        "min_delta": round(float(df_f.min()), 4) if len(df_f) else None,
        "mean_delta": round(float(df_f.mean()), 4) if len(df_f) else None,
        "sd_delta": round(float(df_f.std()), 4) if len(df_f) else None,
        "q_mean_sd": round(float(q_stats["q_mean"].std() or 0.0), 4),
        "q_d_sd_mean": round(float(q_stats["q_d_sd"].mean() or 0.0), 4),
        "std_ratio_p50": round(float(q_stats["std_ratio"].median() or 0.0), 4),
        "std_ratio_p90": round(float(q_stats["std_ratio"].quantile(0.90) or 0.0), 4),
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
    for col in (
        "specuni_ll_fwd",
        "specuni_r_cross",
        "specuni_s_duel",
        "specuni_score",
        "specuni_rag",
        "specuni_tta_score",
        "specuni_tta_rag",
    ):
        if col in df.columns:
            mrr = float(mrr25_per_query(df, "bag_id", "is_true", col)["mrr25"].mean())
            std = float(df[col].std() or 0.0)
            out[col] = {"mrr25": round(mrr, 5), "std": round(std, 4)}
    return out


def _inspect_stage2a_diagnostics(stage2a_ckpt: Path, head1_src: Path) -> dict:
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
    for gname in (
        "atom_peak.res_gate",
        "duel_head.peak_residual_duel.res_gate",
        "frag_tree_bias.out_proj.weight",
        "bilat_bag_in.2.weight",
        "duel_head.scan_bilat_in.2.weight",
    ):
        k_match = next((k for k in ck_new if k.replace("_orig_mod.", "") == gname), None)
        if k_match is not None:
            t = ck_new[k_match].float()
            info[gname] = {
                "norm": round(float(t.norm().item()), 5),
                "abs_mean": round(float(t.abs().mean().item()), 5),
                "abs_max": round(float(t.abs().max().item()), 5),
            }
    return info


def _score_sev2_ref_panels(
    ckpt: Path,
    sidecar_root: Path,
    c1_cache_dir: Path,
    c1_min_prob: float,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Score H1-k128, NP500-k128, and W1 on SEv2-406k sidecars for a reference checkpoint (idempotent)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    need_h1 = not (out_dir / "h1_k128.parquet").is_file()
    need_np = not (out_dir / "np500_k128.parquet").is_file()
    need_w1 = not (out_dir / "w1.parquet").is_file()
    if not (need_h1 or need_np or need_w1):
        print(f"[v27] reusing cached SEv2 ref panel scores in {out_dir}", flush=True)
        return

    t0 = time.monotonic()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    m = SpecUni(cfg)
    m.load_state_dict(ck["model"], strict=True)
    m.to(device).eval()
    dmode = str(getattr(cfg, "denoise_mode", "raw"))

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
            _resolve_panel_sidecar(sidecar_root, "np500", "r25"),
            p_in,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            donor_readout=True,
            flash_analog=True,
        )
        c1 = C1CandidateStore.load(c1_cache_dir / "np500_c1_scores.parquet", min_prob=c1_min_prob)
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
            _resolve_panel_sidecar(sidecar_root, "h1", "r25"),
            p_in,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            donor_readout=True,
            flash_analog=True,
        )
        c1 = C1CandidateStore.load(c1_cache_dir / "h1_c1_scores.parquet", min_prob=c1_min_prob)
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
            _resolve_panel_sidecar(sidecar_root, "w1", "r25"),
            w1_in,
            w1_pk / "spectra",
            w1_pk / "packed",
            donor_readout=True,
            flash_analog=True,
        )
        w1_c1 = C1CandidateStore.load(c1_cache_dir / "w1_c1_scores.parquet", min_prob=c1_min_prob)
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
    print(f"[v27] scored SEv2 ref panels for {ckpt.parent.name} in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)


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

    all_dirs = {"v27_sev2": eval_dir, **refs}
    combos: list[tuple[str, list[str]]] = [
        ("v27_sev2", ["v27_sev2"]),
        ("v26_sev2", ["v26_sev2"]),
        ("v21_sev2", ["v21_sev2"]),
        ("d10x1_sev2", ["d10x1_sev2"]),
        ("v27_sev2+v21_sev2", ["v27_sev2", "v21_sev2"]),
        ("v27_sev2+d10x1_sev2", ["v27_sev2", "d10x1_sev2"]),
        ("v26_sev2+v21_sev2", ["v26_sev2", "v21_sev2"]),
        ("v26_sev2+d10x1_sev2", ["v26_sev2", "d10x1_sev2"]),
        ("v21_sev2+d10x1_sev2", ["v21_sev2", "d10x1_sev2"]),
        ("v27_sev2+v21_sev2+d10x1_sev2", ["v27_sev2", "v21_sev2", "d10x1_sev2"]),
        ("v26_sev2+v21_sev2+d10x1_sev2", ["v26_sev2", "v21_sev2", "d10x1_sev2"]),
    ]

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

    for label, a_k, b_k in (
        ("v27+v21+d10x1_vs_v21+d10x1", "v27_sev2+v21_sev2+d10x1_sev2", "v21_sev2+d10x1_sev2"),
        ("v26+v21+d10x1_vs_v21+d10x1", "v26_sev2+v21_sev2+d10x1_sev2", "v21_sev2+d10x1_sev2"),
    ):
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

    for label, ka, kb in (
        ("v27_vs_v26", "v27_sev2", "v26_sev2"),
        ("v27_vs_v21", "v27_sev2", "v21_sev2"),
        ("v27_vs_d10x1", "v27_sev2", "d10x1_sev2"),
    ):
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
    v27_ckpt: Path,
    v27_eval_dir: Path,
    ref_specs: list[tuple[str, Path, Path]],
    sidecar_root: Path,
    c1_cache_dir: Path,
    c1_min_prob: float,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Evaluate H1-ZeroCE and NP500-ZeroCE (query CE=NaN) on SEv2-406k sidecars."""
    t_z0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels: dict[str, dict] = {}
    for pname, in_sub, ev_sub, sc_panel, c1_name in (
        ("h1_zeroce", "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input", "data/tmp/iso_unified_20261124/eval/h1-k128", "h1", "h1_c1_scores.parquet"),
        ("np500_zeroce", "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input", "data/tmp/iso_unified_20261124/eval/np500-k128", "np500", "np500_c1_scores.parquet"),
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
            _resolve_panel_sidecar(sidecar_root, sc_panel, "r25"),
            p_in,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            donor_readout=True,
            flash_analog=True,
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
    all_specs = [("v27_sev2", v27_ckpt, v27_eval_dir)] + ref_specs
    for mname, ckpt, _edir in all_specs:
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
                    m,
                    pd["qdf"],
                    pd["cdf"],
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
        norm_v27 = pl.read_parquet(v27_eval_dir / pd["norm_fname"])
        z_v27 = scored["v27_sev2"][pname]
        p_res: dict = {"n_queries": len(ids)}
        for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
            if col not in z_v27.columns:
                continue
            m_z = _align_mrr(z_v27, ids, col)
            m_n = _align_mrr(norm_v27, ids, col)
            col_rec: dict = {
                "v27_zeroce": round(float(m_z.mean()), 5),
                "v27_normal": round(float(m_n.mean()), 5),
                "v27_drop_zeroce_vs_normal": paired_family_bootstrap(m_z, m_n, fams),
                "n_nan_v27": int(z_v27[col].is_nan().sum()),
            }
            for rname, _rckpt, redir in ref_specs:
                z_r = scored[rname][pname]
                m_rz = _align_mrr(z_r, ids, col)
                col_rec[f"{rname}_zeroce"] = round(float(m_rz.mean()), 5)
                col_rec[f"v27_vs_{rname}_zeroce"] = paired_family_bootstrap(m_z, m_rz, fams)
                if (redir / pd["norm_fname"]).is_file():
                    m_rn = _align_mrr(pl.read_parquet(redir / pd["norm_fname"]), ids, col)
                    col_rec[f"{rname}_normal"] = round(float(m_rn.mean()), 5)
            p_res[col] = col_rec
        diag["panels"][pname] = p_res
    return diag


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SpecUni v27-Physics12k-SEv2 end-to-end runner")
    ap.add_argument("--stages", type=str, default="stage2a,stage2b,eval")
    ap.add_argument("--head1-src", type=Path, default=RUNS / "specuni/v23_scale384_stage1/ema_stage2a.pt")
    ap.add_argument("--s2a-steps", type=int, default=12000)
    ap.add_argument("--s2a-batch-bags", type=int, default=8)
    ap.add_argument("--s3-perm-weight", type=float, default=0.28)
    ap.add_argument("--s2b-epochs", type=int, default=6)
    ap.add_argument("--c1-gate-scale", type=float, default=8.0)
    ap.add_argument("--c1-lr-scale", type=float, default=1.5)
    ap.add_argument("--c1-min-prob", type=float, default=0.70)
    ap.add_argument("--sg-perm-bags", type=int, default=8)
    ap.add_argument("--sg-perm-weight", type=float, default=0.10)
    ap.add_argument("--sg-perm-var-weight", type=float, default=0.0)
    ap.add_argument("--analog-mean-weight", type=float, default=0.02)
    ap.add_argument("--cache-batch-bags", type=int, default=10)
    ap.add_argument("--sidecar-root", type=Path, default=DEFAULT_SEV2_SIDECAR_ROOT)
    ap.add_argument("--pf3-cache-dir", type=Path, default=DEFAULT_PF3_CACHE_DIR)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v27_physics12k_sev2_20261202/v27")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    args.out_work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s2a_dir = RUNS / "specuni/v27_physics12k_stage2a"
    s2b_dir = RUNS / "specuni/v27_physics12k_sev2_pf3"
    s2a_ckpt = s2a_dir / "ema_stage2a.pt"
    s2b_ckpt = s2b_dir / "ema_stage2b.pt"

    if "stage2a" in stages:
        if s2a_ckpt.is_file():
            print(f"[v27] Stage-2a checkpoint already exists: {s2a_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v27] Starting Stage-2a ({args.s2a_steps} steps, B={args.s2a_batch_bags}, "
                f"s3_perm={args.s3_perm_weight}, Head-1={args.head1_src})",
                flush=True,
            )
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
                    "--use-frag-tree-pair-bias",
                    "--use-peak-residual-duel",
                    "--batch-bags", str(args.s2a_batch_bags),
                    "--cands", "20",
                    "--train-s-max", "4",
                    "--total-steps", str(args.s2a_steps),
                    "--lr", "3e-4",
                    "--min-lr", "2e-5",
                    "--warmup-steps", "400",
                    "--s3-perm-weight", str(args.s3_perm_weight),
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "800",
                    "--wall-budget-s", "5400.0",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v27] Stage-2a done in {time.monotonic() - t0:.1f}s -> {s2a_ckpt}", flush=True)
        diag_info = _inspect_stage2a_diagnostics(s2a_ckpt, args.head1_src)
        (args.out_work / "stage2a_diagnostics.json").write_text(json.dumps(diag_info, indent=2) + "\n")
        print(f"[v27] Stage-2a diagnostics: {json.dumps(diag_info)}", flush=True)
        if not diag_info["head1_exact_match"]:
            raise RuntimeError(f"Head-1 bit-identical check FAILED: {diag_info['head1_bit_identical']}")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "stage2b" in stages:
        _assert_inputs_present(args.sidecar_root, args.pf3_cache_dir)
        if s2b_ckpt.is_file():
            print(f"[v27] Stage-2b checkpoint already exists: {s2b_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v27] Starting Stage-2b ({args.s2b_epochs} ep, SEv2-406k, PF3 g={args.c1_gate_scale}, "
                f"c1_min_prob={args.c1_min_prob}, sg_perm={args.sg_perm_bags}/{args.sg_perm_weight}, "
                f"analog_mean_w={args.analog_mean_weight})",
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
                    "--sg-perm-bags", str(args.sg_perm_bags),
                    "--sg-perm-weight", str(args.sg_perm_weight),
                    "--sg-perm-var-weight", str(args.sg_perm_var_weight),
                    "--analog-mean-weight", str(args.analog_mean_weight),
                    "--no-compile",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v27] Stage-2b done in {time.monotonic() - t0:.1f}s -> {s2b_ckpt}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "eval" in stages:
        _assert_inputs_present(args.sidecar_root, args.pf3_cache_dir)
        eval_dir = args.out_work / "eval_full"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if not (eval_dir / "eval_report.json").is_file():
            t0 = time.monotonic()
            print("[v27] Starting Full 5-Panel Eager Eval on SEv2-406k (bq=1, TTA ON)", flush=True)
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
            print(f"[v27] Full 5-panel eval done in {time.monotonic() - t0:.1f}s", flush=True)

        # RAG+C1 SwapGuard (NP500-k128 on SEv2-406k)
        sg_rag_path = args.out_work / "rag_swapguard.json"
        if not sg_rag_path.is_file():
            ck = torch.load(s2b_ckpt, map_location="cpu", weights_only=False)
            cfg = SpecUniConfig(**ck["config"])
            m = SpecUni(cfg)
            m.load_state_dict(ck["model"], strict=True)
            m.to(device).eval()
            dmode = str(getattr(cfg, "denoise_mode", "raw"))
            c1_np = C1CandidateStore.load(args.pf3_cache_dir / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)
            sg_rag = _eval_rag_swapguard(
                m,
                args.out_work / "rag_swapguard",
                device,
                batch_queries=1,
                c1_store=c1_np,
                denoise_mode=dmode,
                sidecar_root=args.sidecar_root,
            )
            sg_rag_path.write_text(json.dumps(sg_rag, indent=2) + "\n")
            print(f"[v27] RAG+C1 SwapGuard: {json.dumps(sg_rag)}", flush=True)
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Reference SEv2-406k panel scores (reuse v26_sev2 if already evaluated!)
        ref_root = args.out_work.parent / "ref_sev2_panels"
        v26_sev2_dir = args.out_work.parent / "v26_physics_sev2_pf3/eval_full"
        v21_sev2_dir = ref_root / "v21_sev2"
        d10x1_sev2_dir = ref_root / "d10x1_sev2"

        if not (v26_sev2_dir / "w1.parquet").is_file() and (RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt").is_file():
            _score_sev2_ref_panels(
                RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt",
                args.sidecar_root,
                args.pf3_cache_dir,
                args.c1_min_prob,
                v26_sev2_dir,
                device,
            )
        _score_sev2_ref_panels(
            RUNS / "specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt",
            args.sidecar_root,
            args.pf3_cache_dir,
            args.c1_min_prob,
            v21_sev2_dir,
            device,
        )
        _score_sev2_ref_panels(
            RUNS / "specuni/data10x_v1_sev2_pf3/ema_stage2b.pt",
            args.sidecar_root,
            args.pf3_cache_dir,
            args.c1_min_prob,
            d10x1_sev2_dir,
            device,
        )

        refs: dict[str, Path] = {"v21_sev2": v21_sev2_dir, "d10x1_sev2": d10x1_sev2_dir}
        if (v26_sev2_dir / "w1.parquet").is_file():
            refs["v26_sev2"] = v26_sev2_dir

        summary: dict = {
            "stage2a_diagnostics": _inspect_stage2a_diagnostics(s2a_ckpt, args.head1_src),
            "drift_and_spikes": {
                "v27_h1": _drift_and_spike_audit(pl.read_parquet(eval_dir / "h1_k128.parquet")),
                "v27_np500": _drift_and_spike_audit(pl.read_parquet(eval_dir / "np500_k128.parquet")),
                "v21_sev2_h1": _drift_and_spike_audit(pl.read_parquet(v21_sev2_dir / "h1_k128.parquet")),
                "v21_sev2_np500": _drift_and_spike_audit(pl.read_parquet(v21_sev2_dir / "np500_k128.parquet")),
            },
            "per_head": {
                "v27_h1": _per_head_breakdown(eval_dir, "h1_k128.parquet"),
                "v27_np500": _per_head_breakdown(eval_dir, "np500_k128.parquet"),
                "v21_sev2_h1": _per_head_breakdown(v21_sev2_dir, "h1_k128.parquet"),
                "d10x1_sev2_h1": _per_head_breakdown(d10x1_sev2_dir, "h1_k128.parquet"),
            },
            "paired_vs": {},
        }
        if "v26_sev2" in refs:
            summary["drift_and_spikes"]["v26_sev2_h1"] = _drift_and_spike_audit(pl.read_parquet(v26_sev2_dir / "h1_k128.parquet"))
            summary["drift_and_spikes"]["v26_sev2_np500"] = _drift_and_spike_audit(pl.read_parquet(v26_sev2_dir / "np500_k128.parquet"))
            summary["per_head"]["v26_sev2_h1"] = _per_head_breakdown(v26_sev2_dir, "h1_k128.parquet")
            summary["per_head"]["v26_sev2_np500"] = _per_head_breakdown(v26_sev2_dir, "np500_k128.parquet")

        for rname, rdir in refs.items():
            summary["paired_vs"][rname] = _paired_comparison(eval_dir, rdir, args.pf3_cache_dir, rname)
        summary["diversity_and_blends"] = _diversity_and_blends(eval_dir, refs, args.pf3_cache_dir)
        (args.out_work / "comparison_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[v27] saved comparison_report.json", flush=True)

        # Zero-CE Diagnostic on SEv2-406k sidecars
        z_refs: list[tuple[str, Path, Path]] = [
            ("v21_sev2", RUNS / "specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt", v21_sev2_dir),
        ]
        if (RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt").is_file() and "v26_sev2" in refs:
            z_refs.append(("v26_sev2", RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt", v26_sev2_dir))
        z_diag = _run_zeroce_diagnostic(
            s2b_ckpt,
            eval_dir,
            z_refs,
            args.sidecar_root,
            args.pf3_cache_dir,
            args.c1_min_prob,
            args.out_work / "zeroce_diag",
            device,
        )
        (args.out_work / "zeroce_diagnostic.json").write_text(json.dumps(z_diag, indent=2) + "\n")
        print(f"[v27] saved zeroce_diagnostic.json (elapsed {z_diag['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
