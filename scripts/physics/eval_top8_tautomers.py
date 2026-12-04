"""Part 1 (GPU + CPU Analysis): Top-8 Protomer / Tautomer Physical-Form Marginalization
on Forward-v5-10xData-ZeroCE (`ema_fixed.pt`) AND SpecUni v29 (`ema_stage2b.pt`).

Panels: W1 EnvNP_250 (250q), H1 (154q), NP500 (500q), and SwapGuard NP500-K64 (500q right + perm).
Design:
  - Forward-v5: candidate-independent `score_forward_v5_live` (exact `bilateral_ll`) on all verified
    exact-metric_key tautomers (`max_tautomers=4`), plus SwapGuard Top-8 union for exact perturbed-row rho.
  - SpecUni v29: lane-isolated `K=8` bags (`t in {0,1,2,3}`), keeping bag size fixed at K=8 so
    tautomer multiplicity NEVER leaks into comparative candidate normalization!
  - Evaluates tautomer score spread (`max_t - min_t`, truth vs rival `max_t - s_0`), standalone Top-8
    reranking, v11-Unify Top-8 delta injection, and strict SwapGuard (`perm <= 0.100`, `med_rho <= 0.250`).

Strict compliance: ZERO sealed H2, ZERO NIST, ZERO pc_sids, strict V4 zero-exposure.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.compile_cache import grant  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import score_specuni_panel  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.replay import SWAPGUARD_PERM_CAP, SWAPGUARD_RHO_CAP  # noqa: E402
from casmi.v8_unify.serve_engines import score_forward_v5_live  # noqa: E402
from casmi.v8_unify.serve_specuni import load_specuni_checkpoint  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = check_unsealed(MAIN_ROOT / "data")
OUT_DIR = check_unsealed(DATA / "tmp/top8_tautomer_stepped_ce_20261203")
FWD5_CKPT = check_unsealed(MAIN_ROOT / "runs/forward/v5_10x_zeroce/ema_fixed.pt")
V29_CKPT = check_unsealed(MAIN_ROOT / "runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt")
V11_BUNDLE_PATH = check_unsealed(DATA / "tmp/v11_unify_20261203/fit_eval/bundle_cf_e2ev2_v28_hyb_d90.json")

PANEL_SPEC = {
    "w1_envnp": {
        "q_path": DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet",
        "spec_dir": DATA / "tmp/iso_unified_20261124/w1-packed/spectra",
        "store_dir": DATA / "corpus/spectra_store",
        "top8_file": "w1_envnp_top8.parquet",
        "top25_file": "w1_envnp_top25.parquet",
    },
    "h1": {
        "q_path": DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
        "spec_dir": DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/spectra",
        "store_dir": DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        "top8_file": "h1_top8.parquet",
        "top25_file": "h1_top25.parquet",
    },
    "np500": {
        "q_path": DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
        "spec_dir": DATA / "tmp/verifier_20261122/np500/table/spectra",
        "store_dir": DATA / "bench/np-series/input-v1/input/spectra_store",
        "top8_file": "np500_top8.parquet",
        "top25_file": "np500_top25.parquet",
    },
    "sg_right": {
        "q_path": DATA / "tmp/verifier_20261122/np500/table/queries.parquet",
        "spec_dir": DATA / "tmp/verifier_20261122/np500/table/spectra",
        "store_dir": DATA / "bench/np-series/input-v1/input/spectra_store",
        "top8_file": "sg_right_top8.parquet",
        "top25_file": None,
    },
    "sg_perm": {
        "q_path": DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet",
        "spec_dir": DATA / "tmp/verifier_20261122/np500/table_perm/spectra",
        "store_dir": DATA / "bench/np-series/input-v1/input/spectra_store",
        "top8_file": "sg_perm_top8.parquet",
        "top25_file": None,
    },
}


def _agg_tautomer_scores(
    scores: np.ndarray,
    rdkit_scores: np.ndarray,
) -> dict[str, float]:
    """Compute candidate-level aggregates across verified tautomers t=0..N_t-1 (s[0] is original)."""
    ok = np.isfinite(scores)
    if not ok.any():
        return {k: float("nan") for k in ("canonical", "mean", "lse_norm_t05", "lse_norm_t10", "lse_norm_t20", "rdkit_prior_t10", "max", "spread", "best_minus_orig")}
    s0 = float(scores[0]) if np.isfinite(scores[0]) else float(scores[ok][0])
    s = scores[ok].astype(np.float64)
    r = rdkit_scores[ok].astype(np.float64)

    def _lse_norm(tau: float) -> float:
        x = s / tau
        m = float(np.max(x))
        return float(tau * (m + math.log(float(np.mean(np.exp(x - m))))))

    # RDKit stability prior: softmax(rdkit_score / 2.0)
    rw = r / 2.0
    rw = rw - float(np.max(rw))
    log_p = rw - math.log(float(np.sum(np.exp(rw))))
    x_rp = s + log_p
    m_rp = float(np.max(x_rp))
    rdkit_lse = float(m_rp + math.log(float(np.sum(np.exp(x_rp - m_rp)))))

    return {
        "canonical": s0,
        "mean": float(np.mean(s)),
        "lse_norm_t05": _lse_norm(0.5),
        "lse_norm_t10": _lse_norm(1.0),
        "lse_norm_t20": _lse_norm(2.0),
        "rdkit_prior_t10": rdkit_lse,
        "max": float(np.max(s)),
        "spread": float(np.max(s) - np.min(s)),
        "best_minus_orig": float(np.max(s) - s0),
    }


def _paired_boot(rr_a: np.ndarray, rr_b: np.ndarray, n_boot: int = 5000, seed: int = 20261203) -> dict:
    diff = np.asarray(rr_a, dtype=np.float64) - np.asarray(rr_b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mrr_a": round(float(np.mean(rr_a)), 5),
        "mrr_b": round(float(np.mean(rr_b)), 5),
        "delta": round(float(np.mean(diff)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig": bool(lo > 0.0 or hi < 0.0),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def _per_query_rr_top8(df: pl.DataFrame, score_col: str, all_qids: list[int]) -> np.ndarray:
    """Compute per-query RR@8 (or RR@25 if df has 25 rows/q) ordered by all_qids."""
    ranked = (
        df.select("qid", "ik14", "is_true", pl.col(score_col).cast(pl.Float64).fill_nan(None).alias("__sc"))
        .sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rk"))
        .filter("is_true")
        .group_by("qid")
        .agg(pl.col("rk").min().alias("rk"))
    )
    rk_map = {int(q): int(r) for q, r in ranked.select("qid", "rk").iter_rows()}
    return np.array([1.0 / rk_map[q] if q in rk_map else 0.0 for q in all_qids], dtype=np.float64)


def _score_forward_v5_panels(
    out_dir: Path,
    taut_df: pl.DataFrame,
    device: torch.device,
    workers: int,
) -> dict[str, pl.DataFrame]:
    """Score all verified Top-8 tautomers on Forward-v5 across all 5 panels (+ SG Top-8 union)."""
    results: dict[str, pl.DataFrame] = {}
    t_all = time.monotonic()

    # Build SG Top-8 union (for exact perturbed-row Spearman rho on SwapGuard)
    sg_r_top8 = pl.read_parquet(out_dir / "sg_right_top8.parquet")
    sg_p_top8 = pl.read_parquet(out_dir / "sg_perm_top8.parquet")
    sg_union_keys = (
        pl.concat(
            [
                sg_r_top8.select("qid", "ik14", "smiles", "mkey", "is_true"),
                sg_p_top8.select("qid", "ik14", "smiles", "mkey", "is_true"),
            ]
        )
        .unique(["qid", "ik14"], keep="first")
        .sort(["qid", "ik14"])
    )

    for pname, spec in PANEL_SPEC.items():
        cache_p = out_dir / f"fwd5_taut_{pname}.parquet"
        if cache_p.is_file():
            results[pname] = pl.read_parquet(cache_p)
            print(f"[fwd5 {pname}] Loaded cached {cache_p.name} ({results[pname].height} rows)", flush=True)
            continue

        tp = time.monotonic()
        if pname in ("sg_right", "sg_perm"):
            base_df = sg_union_keys
        else:
            base_df = pl.read_parquet(out_dir / spec["top8_file"]).select("qid", "ik14", "smiles", "mkey", "is_true")

        exp_df = base_df.join(
            taut_df.select("orig_smiles", "taut_idx", "taut_smiles", "rdkit_taut_score", "n_tautomers"),
            left_on="smiles",
            right_on="orig_smiles",
            how="inner",
        )
        q_df = pl.read_parquet(check_unsealed(spec["q_path"]), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        q_set = set(exp_df["qid"].unique().to_list())
        q_df = q_df.filter(pl.col("qid").is_in(list(q_set)))
        q_to_sp = {int(q): [int(x) for x in sp] for q, sp in q_df.select("qid", "spectra").iter_rows()}
        store = SpectrumStore(check_unsealed(spec["store_dir"]))

        scores, rep = score_forward_v5_live(
            FWD5_CKPT,
            exp_df.select("qid", pl.col("taut_smiles").alias("smiles")),
            q_to_sp,
            store,
            device,
            torch.float16,
            workers=workers,
            pair_budget=512_000,
        )
        out_df = exp_df.with_columns(pl.Series("fwd5_score", np.asarray(scores, dtype=np.float64)))
        out_df.write_parquet(cache_p)
        results[pname] = out_df
        print(
            f"[fwd5 {pname}] wall={time.monotonic()-tp:.1f}s rows={out_df.height} "
            f"nan={int(np.isnan(scores).sum())} pairs={rep.get('pairs', '?')}",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[fwd5] All panels done in {time.monotonic()-t_all:.1f}s", flush=True)
    return results


def _score_specuni_v29_panels(
    out_dir: Path,
    taut_df: pl.DataFrame,
    device: torch.device,
) -> dict[str, pl.DataFrame]:
    """Score lane-isolated K=8 bags (lanes t=0,1,2,3) on SpecUni v29 across all 5 panels."""
    smi_to_row = pl.read_parquet(out_dir / "taut_smiles_to_row.parquet")
    taut_with_row = taut_df.join(smi_to_row, left_on="taut_smiles", right_on="smiles", how="left")
    assert taut_with_row["row"].null_count() == 0, "Missing packed row for tautomer SMILES!"

    # Check if all cached
    results: dict[str, pl.DataFrame] = {}
    missing = [p for p in PANEL_SPEC if not (out_dir / f"v29_taut_{p}.parquet").is_file()]
    if not missing:
        for p in PANEL_SPEC:
            results[p] = pl.read_parquet(out_dir / f"v29_taut_{p}.parquet")
        print("[v29] Loaded all cached SpecUni v29 tautomer scores.", flush=True)
        return results

    t_all = time.monotonic()
    model, _ = load_specuni_checkpoint(V29_CKPT, device)
    dmode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")
    packed_dir = out_dir / "packed_taut"

    for pname, spec in PANEL_SPEC.items():
        cache_p = out_dir / f"v29_taut_{pname}.parquet"
        if cache_p.is_file():
            results[pname] = pl.read_parquet(cache_p)
            print(f"[v29 {pname}] Loaded cached {cache_p.name}", flush=True)
            continue

        tp = time.monotonic()
        top8 = pl.read_parquet(out_dir / spec["top8_file"]).select(
            "qid", "ik14", "smiles", "formula", "mkey", "is_true", "v11_rank"
        )
        q_df = pl.read_parquet(check_unsealed(spec["q_path"]), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        q_set = set(top8["qid"].unique().to_list())
        q_df = q_df.filter(pl.col("qid").is_in(list(q_set))).sort("qid")

        # Expand top8 with all available tautomers
        exp_all = top8.join(
            taut_with_row.select("orig_smiles", "taut_idx", "taut_smiles", "rdkit_taut_score", "n_tautomers", "row"),
            left_on="smiles",
            right_on="orig_smiles",
            how="inner",
        )
        max_t = int(exp_all["taut_idx"].max())

        lane_dfs: list[pl.DataFrame] = []
        for lane in range(max_t + 1):
            # In lane t, each finalist uses taut_idx = min(lane, n_tautomers - 1) if we want fixed K=8;
            # even better: use taut_idx = lane when available, else taut_idx = 0 (keeping all non-changed finalists at canonical!)
            lane_pick = (
                exp_all.filter((pl.col("taut_idx") == lane) | ((pl.col("taut_idx") == 0) & (pl.col("n_tautomers") <= lane)))
                .sort(["qid", "v11_rank"])
            )
            # Only need to score queries that actually have >=1 finalist with taut_idx == lane (for lane > 0)
            if lane > 0:
                active_qids = set(lane_pick.filter(pl.col("taut_idx") == lane)["qid"].unique().to_list())
                if not active_qids:
                    continue
                lane_pick = lane_pick.filter(pl.col("qid").is_in(list(active_qids)))
                q_lane = q_df.filter(pl.col("qid").is_in(list(active_qids)))
            else:
                q_lane = q_df

            cdf = lane_pick.select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("row").cast(pl.Int64),
                pl.col("formula").fill_null("C").cast(pl.String),
                pl.col("is_true").cast(pl.Boolean),
            )
            scored = score_specuni_panel(
                model,
                q_lane,
                cdf,
                check_unsealed(spec["spec_dir"]),
                packed_dir,
                device,
                id_col="qid",
                batch_queries=8,
                chunk_k=8,
                s_max=12,
                use_tta=False,
                denoise_mode=dmode,
            )
            # Join back by (qid, ik14) and keep ONLY rows where taut_idx == lane (for lane==0 keeps all!)
            j = lane_pick.join(
                scored.select("qid", "ik14", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"),
                on=["qid", "ik14"],
                how="left",
                maintain_order="left",
            ).filter(pl.col("taut_idx") == lane)
            lane_dfs.append(j)

        out_df = pl.concat(lane_dfs).sort(["qid", "v11_rank", "taut_idx"])
        out_df.write_parquet(cache_p)
        results[pname] = out_df
        print(
            f"[v29 {pname}] wall={time.monotonic()-tp:.1f}s rows={out_df.height} "
            f"nan={int(out_df['specuni_score'].is_nan().sum())}",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[v29] All panels done in {time.monotonic()-t_all:.1f}s", flush=True)
    return results


def _aggregate_panel_df(df: pl.DataFrame, score_col: str) -> tuple[pl.DataFrame, dict]:
    """Aggregate tautomer scores per (qid, ik14) and compute spread diagnostics."""
    rows_out: list[dict] = []
    spreads_all: list[float] = []
    bmo_truth: list[float] = []
    bmo_rival: list[float] = []

    for (qid, ik14), grp in df.sort(["qid", "ik14", "taut_idx"]).group_by(["qid", "ik14"], maintain_order=True):
        sc = grp[score_col].to_numpy()
        rk = grp["rdkit_taut_score"].to_numpy()
        is_t = bool(grp["is_true"][0])
        nt = int(grp["n_tautomers"][0])
        agg = _agg_tautomer_scores(sc, rk)
        agg["qid"] = int(qid)
        agg["ik14"] = str(ik14)
        agg["is_true"] = is_t
        agg["n_tautomers"] = nt
        rows_out.append(agg)
        if nt >= 2 and np.isfinite(agg["spread"]):
            spreads_all.append(agg["spread"])
            if is_t:
                bmo_truth.append(agg["best_minus_orig"])
            else:
                bmo_rival.append(agg["best_minus_orig"])

    agg_df = pl.DataFrame(rows_out)
    sp = np.asarray(spreads_all, dtype=np.float64)
    bt = np.asarray(bmo_truth, dtype=np.float64)
    br = np.asarray(bmo_rival, dtype=np.float64)
    diag = {
        "n_multistate": int(len(sp)),
        "spread_median": round(float(np.median(sp)), 4) if len(sp) else 0.0,
        "spread_p75": round(float(np.quantile(sp, 0.75)), 4) if len(sp) else 0.0,
        "spread_p90": round(float(np.quantile(sp, 0.90)), 4) if len(sp) else 0.0,
        "spread_mean": round(float(np.mean(sp)), 4) if len(sp) else 0.0,
        "spread_gt_010_frac": round(float((sp > 0.10).mean()), 4) if len(sp) else 0.0,
        "spread_gt_050_frac": round(float((sp > 0.50).mean()), 4) if len(sp) else 0.0,
        "truth_alt_beats_orig_frac": round(float((bt > 1e-6).mean()), 4) if len(bt) else 0.0,
        "truth_mean_bmo": round(float(np.mean(bt)), 4) if len(bt) else 0.0,
        "rival_alt_beats_orig_frac": round(float((br > 1e-6).mean()), 4) if len(br) else 0.0,
        "rival_mean_bmo": round(float(np.mean(br)), 4) if len(br) else 0.0,
    }
    return agg_df, diag


def _eval_swapguard_table(sg_r: pl.DataFrame, sc_r: np.ndarray, sg_p: pl.DataFrame, sc_p: np.ndarray) -> dict:
    def _mrr(df: pl.DataFrame, sc: np.ndarray) -> float:
        sub = df.select("qid", "ik14", "is_true").with_columns(pl.Series("__sc", sc).fill_nan(None))
        ranked = (
            sub.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rk"))
            .filter("is_true")
            .group_by("qid")
            .agg(pl.col("rk").min().alias("rk"))
        )
        return float((1.0 / ranked["rk"].to_numpy()).sum() / max(1, int(df["qid"].n_unique())))

    r_mrr = _mrr(sg_r, sc_r)
    p_mrr = _mrr(sg_p, sc_p)
    j = (
        sg_r.select("qid", "ik14")
        .with_columns(pl.Series("sr", sc_r))
        .join(sg_p.select("qid", "ik14").with_columns(pl.Series("sp", sc_p)), on=["qid", "ik14"], how="inner")
    )
    rhos = []
    for _, grp in j.group_by("qid"):
        a, b = grp["sr"].to_numpy(), grp["sp"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(p_mrr <= SWAPGUARD_PERM_CAP and med_rho <= SWAPGUARD_RHO_CAP),
    }


def analyze_part1(out_dir: Path, fwd5_res: dict[str, pl.DataFrame], v29_res: dict[str, pl.DataFrame]) -> dict:
    """Full standalone Top-8 rerank, v11-Unify Top-8 delta injection, spread, and SwapGuard report."""
    aggs = ("canonical", "mean", "lse_norm_t05", "lse_norm_t10", "lse_norm_t20", "rdkit_prior_t10", "max")
    report: dict = {"engines": {}}

    sg_r_k64 = pl.read_parquet(out_dir / "sg_right_k64.parquet")
    sg_p_k64 = pl.read_parquet(out_dir / "sg_perm_k64.parquet")
    sg_r_top8_keys = pl.read_parquet(out_dir / "sg_right_top8.parquet").select("qid", "ik14")
    sg_p_top8_keys = pl.read_parquet(out_dir / "sg_perm_top8.parquet").select("qid", "ik14")

    for eng_name, res_map, sc_col, k64_col in [
        ("forward_v5", fwd5_res, "fwd5_score", "fwd5_bilat"),
        ("specuni_v29_full", v29_res, "specuni_score", "specuni_norag"),
        ("specuni_v29_head1", v29_res, "specuni_ll_fwd", "specuni_norag"),
    ]:
        eng_rep: dict = {"panels": {}, "swapguard_k64_top8_patch": {}, "swapguard_union_standalone": {}}
        agg_maps: dict[str, pl.DataFrame] = {}

        for pname in ("w1_envnp", "h1", "np500"):
            agg_df, diag = _aggregate_panel_df(res_map[pname], sc_col)
            agg_maps[pname] = agg_df
            top25 = pl.read_parquet(out_dir / PANEL_SPEC[pname]["top25_file"])
            all_qids = sorted(top25["qid"].unique().to_list())

            # 1. Standalone Top-8 reranking (reranking Top-8 purely by this engine)
            rr_base_sa = _per_query_rr_top8(agg_df, "canonical", all_qids)
            sa_rep = {}
            for a in aggs:
                if a == "canonical":
                    sa_rep[a] = {"mrr8": round(float(np.mean(rr_base_sa)), 5)}
                else:
                    rr_a = _per_query_rr_top8(agg_df, a, all_qids)
                    sa_rep[a] = _paired_boot(rr_a, rr_base_sa)

            # 2. v11-Unify Top-8 delta injection (add z-normalized delta_taut onto v11_score on Top-8, keep ranks 9..25 fixed)
            # Scale delta by alpha in {0.15, 0.30} * within-Top-8 SD of v11_score / within-Top-8 SD of canonical engine score
            t8_join = top25.join(
                agg_df.select("qid", "ik14", *aggs), on=["qid", "ik14"], how="left", maintain_order="left"
            )
            rr_v11 = _per_query_rr_top8(t8_join, "v11_score", all_qids)
            # Compute per-query scale = sd(v11_score on top8) / max(sd(canonical on top8), 1e-6)
            q_scales = (
                t8_join.filter(pl.col("v11_rank") <= 8)
                .group_by("qid")
                .agg(
                    sd_v11=pl.col("v11_score").std().fill_null(1.0),
                    sd_eng=pl.col("canonical").std().fill_null(1.0),
                )
                .with_columns(
                    (pl.col("sd_v11").clip(lower_bound=1e-4) / pl.col("sd_eng").clip(lower_bound=1e-4)).alias("q_scale")
                )
            )
            t8_s = t8_join.join(q_scales.select("qid", "q_scale"), on="qid", how="left", maintain_order="left")
            v11_inj_rep = {"v11_baseline_mrr25": round(float(np.mean(rr_v11)), 5)}
            for a in aggs:
                if a == "canonical":
                    continue
                for alpha in (0.15, 0.30):
                    # Preserve Top-8 boundary: clamp patched Top-8 score strictly above rank-9 score if needed?
                    # No — let's test pure additive delta on Top-8 ONLY, preserving Top-8 set by ranking Top-8 among themselves!
                    mod = t8_s.with_columns(
                        pl.when(pl.col("v11_rank") <= 8)
                        .then(
                            pl.col("v11_score")
                            + float(alpha) * pl.col("q_scale") * (pl.col(a) - pl.col("canonical")).fill_null(0.0)
                        )
                        .otherwise(pl.col("v11_score") - 1e6)  # strictly keep Top-8 in slots 1..8, 9..25 in 9..25
                        .alias("__patched")
                    )
                    # Wait: for ranks 9..25 preserve exact order by using v11_score - 1e6 (since v11_score >> -1e6)
                    rr_p = _per_query_rr_top8(mod, "__patched", all_qids)
                    v11_inj_rep[f"{a}_a{int(alpha*100)}"] = _paired_boot(rr_p, rr_v11)

            eng_rep["panels"][pname] = {
                "spread": diag,
                "standalone_top8": sa_rep,
                "v11_top8_delta_inject": v11_inj_rep,
            }

        # 3. SwapGuard (both K64 Top-8 patch AND standalone Top-8 union for Forward-v5!)
        sgr_agg, sgr_diag = _aggregate_panel_df(res_map["sg_right"], sc_col)
        sgp_agg, sgp_diag = _aggregate_panel_df(res_map["sg_perm"], sc_col)
        eng_rep["sg_spread"] = {"right": sgr_diag, "perm": sgp_diag}

        # Patch Top-8 of sg_right_k64 and Top-8 of sg_perm_k64 with delta = agg - canonical (in engine's native units)
        sgr_t8_agg = sg_r_top8_keys.join(sgr_agg, on=["qid", "ik14"], how="left")
        sgp_t8_agg = sg_p_top8_keys.join(sgp_agg, on=["qid", "ik14"], how="left")
        for a in aggs:
            jr = sg_r_k64.join(
                sgr_t8_agg.select("qid", "ik14", (pl.col(a) - pl.col("canonical")).alias("__d")),
                on=["qid", "ik14"],
                how="left",
                maintain_order="left",
            )
            jp = sg_p_k64.join(
                sgp_t8_agg.select("qid", "ik14", (pl.col(a) - pl.col("canonical")).alias("__d")),
                on=["qid", "ik14"],
                how="left",
                maintain_order="left",
            )
            sc_r = jr[k64_col].to_numpy() + jr["__d"].fill_null(0.0).to_numpy()
            sc_p = jp[k64_col].to_numpy() + jp["__d"].fill_null(0.0).to_numpy()
            eng_rep["swapguard_k64_top8_patch"][a] = _eval_swapguard_table(sg_r_k64, sc_r, sg_p_k64, sc_p)

            # Standalone on scored SG rows (union for fwd5, Top-8 for v29)
            eng_rep["swapguard_union_standalone"][a] = _eval_swapguard_table(
                sgr_agg, sgr_agg[a].to_numpy(), sgp_agg, sgp_agg[a].to_numpy()
            )

        report["engines"][eng_name] = eng_rep
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(4, grant())))
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_fp16()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(False)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.monotonic()
    with Scope() as scope:
        taut_df = pl.read_parquet(out_dir / "tautomer_map.parquet")
        fwd5_res = _score_forward_v5_panels(out_dir, taut_df, device, args.workers)
        v29_res = _score_specuni_v29_panels(out_dir, taut_df, device)
        report = analyze_part1(out_dir, fwd5_res, v29_res)

    peak_vram = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    report["wall_s"] = round(time.monotonic() - t0, 2)
    report["peak_vram_gib"] = peak_vram
    report["usage"] = scope.report()
    (out_dir / "part1_tautomer_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # Compact console summary
    print(f"\n=== PART 1 SUMMARY (wall={report['wall_s']}s, peak_vram={peak_vram} GiB) ===", flush=True)
    for eng, er in report["engines"].items():
        print(f"\n--- Engine: {eng} ---", flush=True)
        for pname in ("w1_envnp", "h1", "np500"):
            pr = er["panels"][pname]
            sp = pr["spread"]
            sa = pr["standalone_top8"]
            print(
                f"  [{pname:8s}] spread med={sp['spread_median']:.3f} p90={sp['spread_p90']:.3f} "
                f"(truth alt>orig {sp['truth_alt_beats_orig_frac']*100:.1f}% vs rival {sp['rival_alt_beats_orig_frac']*100:.1f}%)",
                flush=True,
            )
            print(
                f"    SA MRR@8: canon={sa['canonical']['mrr8']:.5f} | "
                f"mean={sa['mean']['delta']:+.5f} | lse0.5={sa['lse_norm_t05']['delta']:+.5f} | "
                f"lse1.0={sa['lse_norm_t10']['delta']:+.5f} | lse2.0={sa['lse_norm_t20']['delta']:+.5f} | "
                f"rdkit={sa['rdkit_prior_t10']['delta']:+.5f} | max={sa['max']['delta']:+.5f}",
                flush=True,
            )
            v11 = pr["v11_top8_delta_inject"]
            print(
                f"    v11 inj (base {v11['v11_baseline_mrr25']:.5f}): "
                f"lse0.5_a15={v11['lse_norm_t05_a15']['delta']:+.5f} | "
                f"lse1.0_a15={v11['lse_norm_t10_a15']['delta']:+.5f} | "
                f"mean_a15={v11['mean_a15']['delta']:+.5f} | "
                f"max_a15={v11['max_a15']['delta']:+.5f}",
                flush=True,
            )
        sg = er["swapguard_k64_top8_patch"]
        print(
            f"  [SwapGuard K64 patch] canon={sg['canonical']} | lse0.5={sg['lse_norm_t05']} | "
            f"lse1.0={sg['lse_norm_t10']} | mean={sg['mean']} | max={sg['max']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
