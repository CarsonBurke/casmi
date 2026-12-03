"""Comprehensive unsealed evaluation of `Forward-v5-10xData-ZeroCE` vs `Forward-v4.0b` & `Forward-v5-Physics-v3`.

Evaluates (STRICTLY ZERO sealed `H2` access; ZERO NIST; ZERO `pc_sids`; strict V4 zero-exposure):
  1. Static sealed 5-panel comparison (via `scripts/forward_v5/evaluate.py` `score_panel_v5`):
     - Full W1 (`strict_2736`, `disjoint_1713`, `EnvNP`, `e180`), `H1-k128`, `NP500-k128`, `SwapGuard NP500-k64`.
  2. Live FP16 Kaggle-parity serving (`score_forward_v5_tta_live`, `torch.float16`, `max_scans=16`):
     - Exact `v11` materialized slates (`H1_CAP16`, `NP500`, `SwapGuard table & table_perm`),
     - Both `stock_bilat` AND zero-NN-FLOP `delta_ppm` EM `tta_bilat`,
     - Exact FP16 peak VRAM, wall latency, projected 2xT4 400q runtime, 0 NaNs, 100.0% coverage.
  3. Zero-CE Stress & `CE<=0.0 == CE=NaN` Parity (`H1-ZeroCE`, `NP500-ZeroCE` on `NP500-k64` & `H1` slates):
     - Runs live FP16 with `CE=0.0` AND `CE=NaN` to prove zero-CE invariance & sentinel parity.
  4. Orthogonal Ensemble Lift Inside `v11` (`SEv2-5m-V25` + `E2E` + `TreeCross` using cached scores):
     - Replaces or blends with incumbent `Forward-v4.0b` on `H1`, `NP500`, and `SwapGuard` (`w_s2=0.0` pure-physics
       AND `w_s2=1.0` `v10.6` Clean-Fusion), with 5,000-draw paired family-cluster bootstrap CIs and
       within-query correlation diagnostics vs `SEv2-5m-V25` and `Forward-v4.0b`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_REPO_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache, receipt, usage  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    paired_family_bootstrap,
)
from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack, score_forward_v5_tta_live  # noqa: E402
from casmi.v10_native.serve import (  # noqa: E402
    OrthogonalPhysicsConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    fuse_orthogonal_physics_consensus,
)


class _MaskedCEStoreView:
    """Zero-copy wrapper around `SpectrumStore` overriding `.ce` with constant `fill_val` (0.0 or NaN)."""

    def __init__(self, base: SpectrumStore, fill_val: float):
        self._base = base
        self.ce = np.full_like(base.ce, fill_val, dtype=np.float32)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def _proj_2xt4_400q_min(wall_s: float, n_queries: int) -> float:
    if n_queries <= 0:
        return 0.0
    # Conservative 3.0x 5090->2xT4 scaling factor matching v10.5/TreeCross-v2 reporting
    return round((wall_s / float(n_queries)) * 400.0 * 3.0 / 60.0, 2)


def _sg_metrics(df_r: pl.DataFrame, df_p: pl.DataFrame, col: str) -> dict:
    rr_r = float(mrr25_denom(df_r, "qid", "is_true", col, 500))
    rr_p = float(mrr25_denom(df_p, "qid", "is_true", col, 500))
    rhos: list[float] = []
    for (q,), gr in df_r.group_by("qid", maintain_order=True):
        gp = df_p.filter(pl.col("qid") == q)
        j = gr.select("ik14", pl.col(col).alias("r")).join(gp.select("ik14", pl.col(col).alias("p")), on="ik14")
        if j.height >= 3:
            r_arr, p_arr = j["r"].to_numpy(), j["p"].to_numpy()
            if np.std(r_arr) > 1e-12 and np.std(p_arr) > 1e-12:
                val = spearmanr(r_arr, p_arr).statistic
                if np.isfinite(val):
                    rhos.append(float(val))
    med_rho = float(np.median(rhos)) if rhos else float("nan")
    return {
        "right": round(rr_r, 5),
        "perm": round(rr_p, 5),
        "med_rho": round(med_rho, 4),
        "pass": bool(rr_p <= 0.100 and med_rho <= 0.250),
    }


def _within_q_corr(df: pl.DataFrame, c1: str, c2: str) -> float:
    cs: list[float] = []
    for (_,), g in df.group_by("qid"):
        x, y = g[c1].to_numpy().astype(np.float64), g[c2].to_numpy().astype(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if int(ok.sum()) >= 3 and np.std(x[ok]) > 1e-12 and np.std(y[ok]) > 1e-12:
            cs.append(float(np.corrcoef(x[ok], y[ok])[0, 1]))
    return round(float(np.mean(cs)), 4) if cs else float("nan")


def _z_qid(df: pl.DataFrame, col: str) -> np.ndarray:
    x = pl.col(col).cast(pl.Float64)
    sd = x.std().over("qid")
    return (
        df.select(pl.when(sd > 1e-12).then((x - x.mean().over("qid")) / sd).otherwise(0.0).clip(-5.0, 5.0))
        .to_series()
        .to_numpy()
    )


def _eval_v11_panel_fusion(
    *,
    panel_name: str,
    slate_df: pl.DataFrame,
    ortho_v105: pl.DataFrame,
    fwd5_df: pl.DataFrame,
    owners: pl.DataFrame,
    workers: int,
    draws: int = 5000,
) -> dict:
    """Evaluate `v11 SEv2-5m-V25` solo vs `+ Fwd4.0b` vs `+ Fwd5-10x` vs `50/50` blend (both pure & w_s2=1.0)."""
    joined = (
        slate_df.join(
            ortho_v105.select(
                "qid", "ik14", "phys_e2e_tta", "phys_tc_tta_norag", "phys_fwd40_bilat", "phys_fwd40_tta_ll"
            ),
            on=["qid", "ik14"],
            how="left",
            maintain_order="left",
        )
        .join(
            fwd5_df.select("qid", "ik14", "fwd5_tta", "fwd5_stock", "fwd5_unm"),
            on=["qid", "ik14"],
            how="left",
            maintain_order="left",
        )
    )
    if joined["fwd5_tta"].is_null().any() or joined["phys_fwd40_bilat"].is_null().any():
        raise RuntimeError(f"{panel_name}: incomplete join between v11 slate, v10.5 ortho, and fwd5 scores")

    # Add 50/50 within-(qid, hyp) z-blend of Fwd4.0b + Fwd5-10x (tta & stock)
    def _blend_two(df: pl.DataFrame, c1: str, c2: str, alias: str) -> pl.DataFrame:
        z1 = (
            pl.when(pl.col(c1).std().over(["qid", "hyp"]) > 1e-12)
            .then((pl.col(c1) - pl.col(c1).mean().over(["qid", "hyp"])) / pl.col(c1).std().over(["qid", "hyp"]))
            .otherwise(0.0)
            .clip(-5.0, 5.0)
        )
        z2 = (
            pl.when(pl.col(c2).std().over(["qid", "hyp"]) > 1e-12)
            .then((pl.col(c2) - pl.col(c2).mean().over(["qid", "hyp"])) / pl.col(c2).std().over(["qid", "hyp"]))
            .otherwise(0.0)
            .clip(-5.0, 5.0)
        )
        return df.with_columns((0.5 * z1 + 0.5 * z2).alias(alias))

    joined = _blend_two(joined, "phys_fwd40_bilat", "fwd5_tta", "fwd_blend50_tta")
    joined = _blend_two(joined, "phys_fwd40_bilat", "fwd5_stock", "fwd_blend50_stock")

    fams = owners["family"].to_numpy()
    key_map: dict[str, str] = {}

    def _run_alloc(df: pl.DataFrame, params: V10NativeDecisionParams):
        nonlocal key_map
        _, top25, _, _ = allocate_v10_native_slots(
            df, params, workers=workers, preserve_specuni_cross_channel=True
        )
        rr, ranks, key_map = eval_issued_rr(top25, owners, key_map, workers=workers)
        metrics = {
            "mrr25": round(float(rr.mean()), 5),
            "top1": round(float((ranks == 1).mean()), 5),
            "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
            "top25": round(float(((ranks >= 1) & (ranks <= 25)).mean()), 5),
        }
        return rr, metrics

    # Pure v10-Native (`w_s2=0.0`, `w_ana_tan=0.0`) AND `v10.6 Clean-Fusion` (`w_s2=1.0`, if `s2` present)
    has_s2 = "s2" in joined.columns and joined["s2"].is_finite().any()
    modes = [("pure_ws2_0", V10NativeDecisionParams(w_ana_tan=0.0, w_s2=0.0))]
    if has_s2:
        modes.append(("clean_fusion_ws2_1", V10NativeDecisionParams(w_ana_tan=0.0, w_s2=1.0)))

    corrs = {
        "corr_sev2_fwd40b": _within_q_corr(joined, "specuni_rag", "phys_fwd40_bilat"),
        "corr_sev2_fwd5_tta": _within_q_corr(joined, "specuni_rag", "fwd5_tta"),
        "corr_sev2_fwd5_stock": _within_q_corr(joined, "specuni_rag", "fwd5_stock"),
        "corr_fwd40b_fwd5_tta": _within_q_corr(joined, "phys_fwd40_bilat", "fwd5_tta"),
        "corr_fwd40b_fwd5_stock": _within_q_corr(joined, "phys_fwd40_bilat", "fwd5_stock"),
    }

    out_modes: dict[str, dict] = {}
    for mname, dec_p in modes:
        rr_solo, m_solo = _run_alloc(joined, dec_p)
        arms: dict[str, dict] = {"solo": m_solo}
        rr_map: dict[str, np.ndarray] = {"solo": rr_solo}

        configs = [
            # Forward-only lift (w_fwd=0.25)
            ("fwd_only_v40b", 0.0, 0.0, 0.25, "phys_fwd40_bilat"),
            ("fwd_only_v5_tta", 0.0, 0.0, 0.25, "fwd5_tta"),
            ("fwd_only_v5_stock", 0.0, 0.0, 0.25, "fwd5_stock"),
            ("fwd_only_blend50_tta", 0.0, 0.0, 0.25, "fwd_blend50_tta"),
            # 2-engine TC+Fwd (0 / 0.20 / 0.25)
            ("tc_fwd_v40b", 0.0, 0.20, 0.25, "phys_fwd40_bilat"),
            ("tc_fwd_v5_tta", 0.0, 0.20, 0.25, "fwd5_tta"),
            ("tc_fwd_v5_stock", 0.0, 0.20, 0.25, "fwd5_stock"),
            ("tc_fwd_blend50_tta", 0.0, 0.20, 0.25, "fwd_blend50_tta"),
            # 3-engine v10.6 balanced (0.20 / 0.15 / 0.20)
            ("3eng_v40b", 0.20, 0.15, 0.20, "phys_fwd40_bilat"),
            ("3eng_v5_tta", 0.20, 0.15, 0.20, "fwd5_tta"),
            ("3eng_v5_stock", 0.20, 0.15, 0.20, "fwd5_stock"),
            ("3eng_blend50_tta", 0.20, 0.15, 0.20, "fwd_blend50_tta"),
            ("3eng_blend50_stock", 0.20, 0.15, 0.20, "fwd_blend50_stock"),
        ]
        for cname, we, wt, wf, fcol in configs:
            df_c = joined.with_columns(pl.col(fcol).alias("phys_fwd40_bilat"))
            ocfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=we, w_tc=wt, w_fwd40=wf)
            cons_df, _ = fuse_orthogonal_physics_consensus(df_c, ocfg)
            rr_c, m_c = _run_alloc(cons_df, dec_p)
            rr_map[cname] = rr_c
            arms[cname] = {
                **m_c,
                "delta_vs_solo": round(float((rr_c - rr_solo).mean()), 5),
            }

        boot = {
            "fwd_only_v5_tta_vs_v40b": paired_family_bootstrap(rr_map["fwd_only_v40b"], rr_map["fwd_only_v5_tta"], fams, draws=draws),
            "fwd_only_v5_stock_vs_v40b": paired_family_bootstrap(rr_map["fwd_only_v40b"], rr_map["fwd_only_v5_stock"], fams, draws=draws),
            "3eng_v5_tta_vs_v40b": paired_family_bootstrap(rr_map["3eng_v40b"], rr_map["3eng_v5_tta"], fams, draws=draws),
            "3eng_v5_stock_vs_v40b": paired_family_bootstrap(rr_map["3eng_v40b"], rr_map["3eng_v5_stock"], fams, draws=draws),
            "3eng_blend50_tta_vs_v40b": paired_family_bootstrap(rr_map["3eng_v40b"], rr_map["3eng_blend50_tta"], fams, draws=draws),
            "3eng_v5_tta_vs_solo": paired_family_bootstrap(rr_solo, rr_map["3eng_v5_tta"], fams, draws=draws),
            "3eng_blend50_tta_vs_solo": paired_family_bootstrap(rr_solo, rr_map["3eng_blend50_tta"], fams, draws=draws),
        }
        out_modes[mname] = {"arms": arms, "bootstraps": boot}
        print(
            f"[{panel_name.upper()}][{mname}] solo={m_solo['mrr25']:.5f} | "
            f"fwd_only: v40b={arms['fwd_only_v40b']['mrr25']:.5f}, v5_tta={arms['fwd_only_v5_tta']['mrr25']:.5f}, "
            f"v5_stk={arms['fwd_only_v5_stock']['mrr25']:.5f} | "
            f"3eng: v40b={arms['3eng_v40b']['mrr25']:.5f}, v5_tta={arms['3eng_v5_tta']['mrr25']:.5f}, "
            f"v5_stk={arms['3eng_v5_stock']['mrr25']:.5f}, b50={arms['3eng_blend50_tta']['mrr25']:.5f}",
            flush=True,
        )

    return {"corrs": corrs, "modes": out_modes}


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=_DATA_REPO_ROOT / "data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--skip-static", action="store_true")
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda")
    workers = compile_cache.pool_size(args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.run_dir / "ema_best.pt"
    if not ckpt_path.is_file():
        ckpt_path = args.run_dir / "ema_fixed.pt"

    report: dict = {"run_dir": str(args.run_dir), "checkpoint": str(ckpt_path)}

    with usage.Scope() as scope:
        # 1. Static sealed 5-panel evaluation (full W1 + H1-k128 + NP500-k128 + SwapGuard NP500-k64)
        # Run in clean subprocesses so `scripts/forward_v5/evaluate.py` pins `_SIGNED_DATA` cleanly
        # without colliding with `Collator.cache_scans` in Stage 2 live FP16 serving.
        if not args.skip_static:
            static_scores_dir = args.out / "static_scores"
            static_report_p = args.out / "static_report.json"
            v8_export_dir = args.out / "v8_export"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.forward_v5.evaluate",
                    "score",
                    "--data",
                    str(args.data_root),
                    "--run",
                    str(args.run_dir),
                    "--out",
                    str(static_scores_dir),
                    "--workers",
                    str(workers),
                    "--full-w1",
                ],
                check=True,
                cwd=str(_REPO_ROOT),
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.forward_v5.evaluate",
                    "report",
                    "--data",
                    str(args.data_root),
                    "--run",
                    str(args.run_dir),
                    "--scores",
                    str(static_scores_dir),
                    "--out",
                    str(static_report_p),
                    "--export-v8",
                    str(v8_export_dir),
                ],
                check=True,
                cwd=str(_REPO_ROOT),
            )
            static_rep = json.loads(static_report_p.read_text())
            report["static_5panel"] = static_rep
            print("[STATIC-5PANEL] Completed full W1 + H1 + NP500 + SwapGuard static evaluation", flush=True)

        # 2. Live FP16 serving on exact v11 slates + Zero-CE stress + v11 orthogonal ensemble fusion
        if not args.skip_live:
            live_dir = args.out / "live_fp16"
            live_dir.mkdir(parents=True, exist_ok=True)
            v11_root = check_unsealed(args.data_root / "tmp/specuni_stage2b_sev2_all4_20261202")
            v105_root = check_unsealed(args.data_root / "tmp/v105_super_consensus_20261202")

            # --- A. H1_CAP16 (154q, 100% Zero-CE Orbitrap, 14,784 rows) ---
            h1_panel = load_h1_panel(args.data_root, include_archived_plugins=False)
            h1_slate = pl.read_parquet(check_unsealed(v11_root / "live_h1_sg/h1/scored_slate.parquet"))
            h1_v105 = pl.read_parquet(check_unsealed(v105_root / "h1/h1_cap16_ortho_scores.parquet"))
            h1_q_raw = pl.read_parquet(
                check_unsealed(args.data_root / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
                columns=["qid", "spectra"],
            ).with_columns(pl.col("qid").cast(pl.Int64))
            h1_store = SpectrumStore(check_unsealed(args.data_root / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
            h1_q = cap_query_spectra_for_pack(h1_q_raw, h1_store, max_scans=16)
            h1_q_map = {int(q): [int(s) for s in sp] for q, sp in h1_q.iter_rows()}

            h1_tta, h1_stk, h1_unm, h1_tel = score_forward_v5_tta_live(
                ckpt_path, h1_slate.select("qid", "smiles"), h1_q_map, h1_store, device, torch.float16, workers, with_ppm_tta=True
            )
            h1_tel["proj_2xt4_400q_min"] = _proj_2xt4_400q_min(h1_tel["wall_s"], 154)
            h1_fwd5 = h1_slate.select("qid", "ik14").with_columns(
                pl.Series("fwd5_tta", h1_tta),
                pl.Series("fwd5_stock", h1_stk),
                pl.Series("fwd5_unm", h1_unm),
            )
            h1_fwd5.write_parquet(live_dir / "h1_fwd5.parquet")
            print(f"[LIVE-FP16][H1] {json.dumps(h1_tel)}", flush=True)

            # H1 Zero-CE sentinel check (CE=0.0 vs CE=NaN vs stock H1)
            h1_z0_tta, h1_z0_stk, _, h1_z0_tel = score_forward_v5_tta_live(
                ckpt_path, h1_slate.select("qid", "smiles"), h1_q_map, _MaskedCEStoreView(h1_store, 0.0),
                device, torch.float16, workers, with_ppm_tta=True,
            )
            h1_zn_tta, h1_zn_stk, _, _ = score_forward_v5_tta_live(
                ckpt_path, h1_slate.select("qid", "smiles"), h1_q_map, _MaskedCEStoreView(h1_store, float("nan")),
                device, torch.float16, workers, with_ppm_tta=True,
            )
            h1_zeroce_parity = {
                "max_abs_diff_ce0_vs_nan_stock": float(np.max(np.abs(h1_z0_stk - h1_zn_stk))),
                "max_abs_diff_ce0_vs_nan_tta": float(np.max(np.abs(h1_z0_tta - h1_zn_tta))),
                "max_abs_diff_ce0_vs_orig_stock": float(np.max(np.abs(h1_z0_stk - h1_stk))),
                "nan_count": int(np.isnan(h1_z0_tta).sum() + np.isnan(h1_zn_tta).sum()),
            }
            print(f"[LIVE-FP16][H1-ZeroCE] {json.dumps(h1_zeroce_parity)}", flush=True)

            # --- B. NP500 (500q, 48,000 rows, max_scans=16) ---
            np_panel = load_np500_panel(args.data_root, include_archived_plugins=False)
            np_slate = pl.read_parquet(check_unsealed(v11_root / "live_np500/np500/scored_slate.parquet"))
            np_v105 = pl.read_parquet(check_unsealed(v105_root / "np500/np500_ortho_scores.parquet"))
            np_q_raw = pl.read_parquet(
                check_unsealed(args.data_root / "tmp/verifier_20261122/np500/table/queries.parquet"),
                columns=["qid", "spectra"],
            ).with_columns(pl.col("qid").cast(pl.Int64))
            np_store = SpectrumStore(check_unsealed(args.data_root / "bench/np-series/input-v1/input/spectra_store"))
            np_q = cap_query_spectra_for_pack(np_q_raw, np_store, max_scans=16)
            np_q_map = {int(q): [int(s) for s in sp] for q, sp in np_q.iter_rows()}

            np_tta, np_stk, np_unm, np_tel = score_forward_v5_tta_live(
                ckpt_path, np_slate.select("qid", "smiles"), np_q_map, np_store, device, torch.float16, workers, with_ppm_tta=True
            )
            np_tel["proj_2xt4_400q_min"] = _proj_2xt4_400q_min(np_tel["wall_s"], 500)
            np_fwd5 = np_slate.select("qid", "ik14").with_columns(
                pl.Series("fwd5_tta", np_tta),
                pl.Series("fwd5_stock", np_stk),
                pl.Series("fwd5_unm", np_unm),
            )
            np_fwd5.write_parquet(live_dir / "np500_fwd5.parquet")
            print(f"[LIVE-FP16][NP500] {json.dumps(np_tel)}", flush=True)

            # --- C. SwapGuard NP500-k64 (table + table_perm, 24,787 rows x 2) + NP500-ZeroCE stress ---
            sg_arch = check_unsealed(args.data_root / "tmp/verifier_20261122/np500")
            sg_rows_sm = (
                pl.read_parquet(sg_arch / "rows.parquet", columns=["qid", "ik14", "smiles"])
                .with_columns(pl.col("qid").cast(pl.Int64))
                .unique(["qid", "ik14"], keep="first")
            )
            sg_dfs: dict[str, pl.DataFrame] = {}
            sg_tels: dict[str, dict] = {}
            for split_name in ("table", "table_perm"):
                df_base = pl.read_parquet(check_unsealed(v11_root / f"live_sg/swapguard/np500_{split_name}_k64.parquet"))
                df_o = pl.read_parquet(check_unsealed(v105_root / f"swapguard/sg_{split_name}_ortho_scores.parquet"))
                df_sm = df_base.join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
                q_s_raw = pl.read_parquet(sg_arch / f"{split_name}/queries.parquet", columns=["qid", "spectra"]).with_columns(
                    pl.col("qid").cast(pl.Int64)
                )
                q_s = cap_query_spectra_for_pack(q_s_raw, np_store, max_scans=16)
                q_s_map = {int(q): [int(s) for s in sp] for q, sp in q_s.iter_rows()}

                s_tta, s_stk, s_unm, s_tel = score_forward_v5_tta_live(
                    ckpt_path, df_sm.select("qid", "smiles"), q_s_map, np_store, device, torch.float16, workers, with_ppm_tta=True
                )
                s_tel["proj_2xt4_400q_min"] = _proj_2xt4_400q_min(s_tel["wall_s"], 500)
                sg_tels[split_name] = s_tel
                sg_dfs[split_name] = (
                    df_base.join(df_o, on=["qid", "ik14"], how="left", maintain_order="left")
                    .with_columns(
                        pl.Series("fwd5_tta", s_tta),
                        pl.Series("fwd5_stock", s_stk),
                        pl.Series("fwd5_unm", s_unm),
                    )
                )
                print(f"[LIVE-FP16][SG-{split_name}] {json.dumps(s_tel)}", flush=True)

            # NP500-ZeroCE stress on exact SwapGuard table_k64 (CE=0.0 AND CE=NaN)
            df_sm_r = sg_dfs["table"].join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
            q_r = cap_query_spectra_for_pack(
                pl.read_parquet(sg_arch / "table/queries.parquet", columns=["qid", "spectra"]).with_columns(
                    pl.col("qid").cast(pl.Int64)
                ),
                np_store,
                max_scans=16,
            )
            q_r_map = {int(q): [int(s) for s in sp] for q, sp in q_r.iter_rows()}
            z0_tta, z0_stk, _, _ = score_forward_v5_tta_live(
                ckpt_path, df_sm_r.select("qid", "smiles"), q_r_map, _MaskedCEStoreView(np_store, 0.0),
                device, torch.float16, workers, with_ppm_tta=True,
            )
            zn_tta, zn_stk, _, _ = score_forward_v5_tta_live(
                ckpt_path, df_sm_r.select("qid", "smiles"), q_r_map, _MaskedCEStoreView(np_store, float("nan")),
                device, torch.float16, workers, with_ppm_tta=True,
            )
            np_zeroce_res = {
                "normal_stock_mrr25": round(float(mrr25_denom(sg_dfs["table"], "qid", "is_true", "fwd5_stock", 500)), 5),
                "normal_tta_mrr25": round(float(mrr25_denom(sg_dfs["table"], "qid", "is_true", "fwd5_tta", 500)), 5),
                "zeroce_ce0_stock_mrr25": round(float(mrr25_denom(sg_dfs["table"].with_columns(pl.Series("__z", z0_stk)), "qid", "is_true", "__z", 500)), 5),
                "zeroce_ce0_tta_mrr25": round(float(mrr25_denom(sg_dfs["table"].with_columns(pl.Series("__z", z0_tta)), "qid", "is_true", "__z", 500)), 5),
                "zeroce_nan_stock_mrr25": round(float(mrr25_denom(sg_dfs["table"].with_columns(pl.Series("__z", zn_stk)), "qid", "is_true", "__z", 500)), 5),
                "zeroce_nan_tta_mrr25": round(float(mrr25_denom(sg_dfs["table"].with_columns(pl.Series("__z", zn_tta)), "qid", "is_true", "__z", 500)), 5),
                "max_abs_diff_ce0_vs_nan_stock": float(np.max(np.abs(z0_stk - zn_stk))),
                "max_abs_diff_ce0_vs_nan_tta": float(np.max(np.abs(z0_tta - zn_tta))),
                "nan_count": int(np.isnan(z0_tta).sum() + np.isnan(zn_tta).sum()),
            }
            print(f"[LIVE-FP16][NP500-ZeroCE] {json.dumps(np_zeroce_res)}", flush=True)

            # --- D. SwapGuard Standalone + v11 SEv2-5m-V25 Fusion ---
            mr, mp = sg_dfs["table"], sg_dfs["table_perm"]
            sg_report: dict[str, dict] = {
                "standalone": {
                    col: _sg_metrics(mr, mp, col)
                    for col in ("specuni_norag", "phys_fwd40_bilat", "fwd5_stock", "fwd5_tta", "phys_tc_tta_norag", "phys_e2e_tta")
                },
                "corrs": {
                    "corr_sev2_fwd40b": _within_q_corr(mr, "specuni_norag", "phys_fwd40_bilat"),
                    "corr_sev2_fwd5_tta": _within_q_corr(mr, "specuni_norag", "fwd5_tta"),
                    "corr_sev2_fwd5_stock": _within_q_corr(mr, "specuni_norag", "fwd5_stock"),
                    "corr_fwd40b_fwd5_tta": _within_q_corr(mr, "phys_fwd40_bilat", "fwd5_tta"),
                },
                "blends": {},
            }
            for bname, expr_r, expr_p in [
                ("sev2_solo", _z_qid(mr, "specuni_norag"), _z_qid(mp, "specuni_norag")),
                ("sev2_plus25_fwd40b", _z_qid(mr, "specuni_norag") + 0.25 * _z_qid(mr, "phys_fwd40_bilat"), _z_qid(mp, "specuni_norag") + 0.25 * _z_qid(mp, "phys_fwd40_bilat")),
                ("sev2_plus25_fwd5_tta", _z_qid(mr, "specuni_norag") + 0.25 * _z_qid(mr, "fwd5_tta"), _z_qid(mp, "specuni_norag") + 0.25 * _z_qid(mp, "fwd5_tta")),
                ("sev2_plus25_fwd5_stock", _z_qid(mr, "specuni_norag") + 0.25 * _z_qid(mr, "fwd5_stock"), _z_qid(mp, "specuni_norag") + 0.25 * _z_qid(mp, "fwd5_stock")),
                ("sev2_3eng_fwd40b", _z_qid(mr, "specuni_norag") + 0.20 * _z_qid(mr, "phys_e2e_tta") + 0.15 * _z_qid(mr, "phys_tc_tta_norag") + 0.20 * _z_qid(mr, "phys_fwd40_bilat"), _z_qid(mp, "specuni_norag") + 0.20 * _z_qid(mp, "phys_e2e_tta") + 0.15 * _z_qid(mp, "phys_tc_tta_norag") + 0.20 * _z_qid(mp, "phys_fwd40_bilat")),
                ("sev2_3eng_fwd5_tta", _z_qid(mr, "specuni_norag") + 0.20 * _z_qid(mr, "phys_e2e_tta") + 0.15 * _z_qid(mr, "phys_tc_tta_norag") + 0.20 * _z_qid(mr, "fwd5_tta"), _z_qid(mp, "specuni_norag") + 0.20 * _z_qid(mp, "phys_e2e_tta") + 0.15 * _z_qid(mp, "phys_tc_tta_norag") + 0.20 * _z_qid(mp, "fwd5_tta")),
                ("sev2_3eng_fwd5_stock", _z_qid(mr, "specuni_norag") + 0.20 * _z_qid(mr, "phys_e2e_tta") + 0.15 * _z_qid(mr, "phys_tc_tta_norag") + 0.20 * _z_qid(mr, "fwd5_stock"), _z_qid(mp, "specuni_norag") + 0.20 * _z_qid(mp, "phys_e2e_tta") + 0.15 * _z_qid(mp, "phys_tc_tta_norag") + 0.20 * _z_qid(mp, "fwd5_stock")),
                ("sev2_3eng_blend50_tta", _z_qid(mr, "specuni_norag") + 0.20 * _z_qid(mr, "phys_e2e_tta") + 0.15 * _z_qid(mr, "phys_tc_tta_norag") + 0.10 * _z_qid(mr, "phys_fwd40_bilat") + 0.10 * _z_qid(mr, "fwd5_tta"), _z_qid(mp, "specuni_norag") + 0.20 * _z_qid(mp, "phys_e2e_tta") + 0.15 * _z_qid(mp, "phys_tc_tta_norag") + 0.10 * _z_qid(mp, "phys_fwd40_bilat") + 0.10 * _z_qid(mp, "fwd5_tta")),
            ]:
                sg_report["blends"][bname] = _sg_metrics(
                    mr.with_columns(pl.Series("__s", expr_r)),
                    mp.with_columns(pl.Series("__s", expr_p)),
                    "__s",
                )
            print(f"[SWAPGUARD-LIVE] {json.dumps(sg_report)}", flush=True)

            # --- E. v11 SEv2-5m-V25 Fusion on H1 & NP500 (both pure w_s2=0 and v10.6 Clean-Fusion w_s2=1) ---
            if "s2" not in h1_slate.columns and "s2" in h1_panel.slots.columns:
                h1_s2 = (
                    h1_panel.slots.select(pl.col("qid").cast(pl.Int64), "ik14", pl.col("s2").cast(pl.Float64))
                    .group_by(["qid", "ik14"])
                    .agg(pl.col("s2").max())
                )
                h1_slate = h1_slate.join(h1_s2, on=["qid", "ik14"], how="left", maintain_order="left")
            if "s2" not in np_slate.columns and "s2" in np_panel.slots.columns:
                np_s2 = (
                    np_panel.slots.select(pl.col("qid").cast(pl.Int64), "ik14", pl.col("s2").cast(pl.Float64))
                    .group_by(["qid", "ik14"])
                    .agg(pl.col("s2").max())
                )
                np_slate = np_slate.join(np_s2, on=["qid", "ik14"], how="left", maintain_order="left")
            h1_fusion = _eval_v11_panel_fusion(
                panel_name="h1_v11",
                slate_df=h1_slate,
                ortho_v105=h1_v105,
                fwd5_df=h1_fwd5,
                owners=h1_panel.owners,
                workers=workers,
                draws=args.draws,
            )
            np_fusion = _eval_v11_panel_fusion(
                panel_name="np500_v11",
                slate_df=np_slate,
                ortho_v105=np_v105,
                fwd5_df=np_fwd5,
                owners=np_panel.owners,
                workers=workers,
                draws=args.draws,
            )

            report["live_fp16"] = {
                "telemetry": {"h1": h1_tel, "np500": np_tel, "sg": sg_tels},
                "zeroce": {"h1": h1_zeroce_parity, "np500": np_zeroce_res},
                "swapguard": sg_report,
                "v11_h1_fusion": h1_fusion,
                "v11_np500_fusion": np_fusion,
            }

    report["usage"] = scope.report()
    report["wall_s"] = round(time.monotonic() - t0, 2)
    out_name = (
        "static_eval_report.json"
        if args.skip_live and not args.skip_static
        else ("live_eval_report.json" if args.skip_static and not args.skip_live else "full_eval_report.json")
    )
    receipt.write(args.out / out_name, report)
    print(f"[DONE] Saved {args.out / out_name} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
