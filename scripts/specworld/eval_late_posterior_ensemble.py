#!/usr/bin/env python3
"""Evaluate zero-retraining Late Issuer-Level Posterior Ensembles (Arm 9A 2-way & Arm 9B 3-way)
strictly OOF on W1 (fold f only on val-fold f) and full 5-fold on blind H1, blind NP500,
official protocol_panel vs .526 v8, and 3/3 SwapGuard.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.exact_key_issuer import UnifiedExactKeyIssuer  # noqa: E402
from casmi.v8_unify.decision import make_family_folds  # noqa: E402
from casmi.v15_clean.serve import blend_multi_issuer_log_posteriors  # noqa: E402
from scripts.specworld.train_eval_clean_slim_issuer import (  # noqa: E402
    CLEAN_SLATES_DIR,
    ENRICHED_SLATES_DIR,
    _compute_bmg,
    _count_r1_theft,
    _eval_scores_mrr_at_25,
    _override_c1_scores,
    _run_terminal_swapguard,
    _w1_slices,
)
from scripts.specworld.train_eval_exact_key_issuer import (  # noqa: E402
    _compute_critical_slices,
    _run_protocol_panel_vs_v8,
)

DATA = ROOT / "data" if (ROOT / "data/db").is_dir() else ROOT.parents[1] / "data"


@dataclass(frozen=True)
class MemberSpec:
    name: str
    model_dir: Path
    extra_physics_dir: Path
    e2e_eq_dir: Path
    c1_scores_dir: Path


def _panel_df_with_c1(base_df: pl.DataFrame, c1_dir: Path, panel: str) -> pl.DataFrame:
    fname = {
        "w1": "w1_c1_scores.parquet",
        "h1": "h1_c1_scores.parquet",
        "np500": "np500_c1_scores.parquet",
        "sg_right": "sg_c1_right.parquet",
        "sg_perm": "sg_c1_perm.parquet",
    }[panel]
    return _override_c1_scores(base_df, c1_dir / fname)


def _panel_plugs(spec: MemberSpec, panel: str) -> list[Path]:
    return [spec.extra_physics_dir / f"{panel}.parquet", spec.e2e_eq_dir / f"{panel}.parquet"]


def _score_member_w1_oof(
    model: Any,
    spec: MemberSpec,
    w1_base: pl.DataFrame,
    w1_owners: pl.DataFrame,
    folds: dict[int, int],
) -> np.ndarray:
    """Strict 100% OOF W1 log-posteriors: fold f scores ONLY val-fold f queries."""
    w1_c1 = _panel_df_with_c1(w1_base, spec.c1_scores_dir, "w1")
    plugs = _panel_plugs(spec, "w1")
    qids_arr = w1_c1["qid"].to_numpy()
    oof_scores = np.full(w1_c1.height, -1e9, dtype=np.float64)
    model_cls = type(model)
    for vf in range(len(model.folds)):
        val_qids = {int(q) for q, f in folds.items() if int(f) == vf}
        mask = np.array([int(q) in val_qids for q in qids_arr], dtype=bool)
        sub_df = w1_c1.filter(pl.Series(mask))
        sub_issuer = model_cls(model.cfg, [model.folds[vf]])
        _, _, sc, _ = sub_issuer.issue_top25(sub_df, k=25, extra_physics_parquets=plugs)
        oof_scores[mask] = sc
    return oof_scores


def _score_member_panel(
    model: Any,
    spec: MemberSpec,
    base_df: pl.DataFrame,
    panel: str,
    *,
    physics_only: bool = False,
) -> np.ndarray:
    df_c1 = _panel_df_with_c1(base_df, spec.c1_scores_dir, panel)
    plugs = _panel_plugs(spec, panel)
    _, _, sc, _ = model.issue_top25(df_c1, k=25, physics_only=physics_only, extra_physics_parquets=plugs)
    return sc


def _blend_log_posteriors(
    log_ps: list[np.ndarray],
    weights: list[float],
    df: pl.DataFrame,
    *,
    mode: str = "linear_prob",
) -> np.ndarray:
    """Exact per-query canonical-`metric_key`-deduplicated `log_softmax` late posterior ensemble."""
    return blend_multi_issuer_log_posteriors(
        log_ps,
        weights,
        qids=df["qid"].to_numpy(),
        metric_keys=df["metric_key"].to_list(),
        mode=mode,
    )


def _is_c1_counterfactual_zeroed(df: pl.DataFrame) -> bool:
    """Detect when `_count_c1_counterfactual_r1_flips` has zeroed C1 columns so we never reload C1 sidecars."""
    if df.is_empty() or "c1_prob" not in df.columns:
        return False
    max_p = float(df["c1_prob"].cast(pl.Float64).fill_null(0.0).max() or 0.0)
    max_nm = (
        int(df["c1_max_n_matched"].cast(pl.Int64).fill_null(0).max() or 0)
        if "c1_max_n_matched" in df.columns
        else 0
    )
    return max_p == 0.0 and max_nm == 0


class _LateEnsembleSwapGuardAdapter:
    """Minimal adapter exposing `.issue_top25()` so official `_run_terminal_swapguard` runs unmodified."""

    def __init__(
        self,
        models: list[Any],
        specs: list[MemberSpec],
        weights: list[float],
        panel_by_height: dict[int, str],
        *,
        mode: str = "linear_prob",
    ) -> None:
        self.models = models
        self.specs = specs
        self.weights = weights
        self.panel_by_height = panel_by_height
        self.mode = mode

    def issue_top25(
        self,
        df: pl.DataFrame,
        *,
        k: int = 25,
        physics_only: bool = False,
        extra_physics_parquets: Any = None,
        isodiff_parquets: Any = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict[str, Any]]:
        # Determine whether this is sg_right or sg_perm from the caller's extra_physics_parquets tag
        panel = "sg_right"
        if extra_physics_parquets:
            for p in extra_physics_parquets:
                if "sg_perm" in str(p):
                    panel = "sg_perm"
                    break
        elif df.height in self.panel_by_height:
            panel = self.panel_by_height[df.height]

        c1_zeroed_cf = _is_c1_counterfactual_zeroed(df)
        lps: list[np.ndarray] = []
        auds: list[dict[str, Any]] = []
        for m, sp in zip(self.models, self.specs, strict=True):
            # Genuine SwapGuard counterfactual: NEVER reload C1 sidecars when caller zeroed C1!
            df_c1 = df if c1_zeroed_cf else _panel_df_with_c1(df, sp.c1_scores_dir, panel)
            plugs = _panel_plugs(sp, panel)
            _, _, sc, aud = m.issue_top25(df_c1, k=25, physics_only=physics_only, extra_physics_parquets=plugs)
            lps.append(sc)
            auds.append(aud)
        blended = _blend_log_posteriors(lps, self.weights, df, mode=self.mode)
        ws = np.asarray(self.weights, dtype=np.float64)
        ws = ws / ws.sum()
        agg_aud = {
            "c1_promoted_queries": max(int(a.get("c1_promoted_queries", 0)) for a in auds),
            "c1_boosted_r1_queries": max(int(a.get("c1_boosted_r1_queries", a.get("c1_promoted_queries", 0))) for a in auds),
            "mean_fit_gate": float(sum(float(w) * float(a.get("mean_fit_gate", 0.0)) for w, a in zip(ws, auds, strict=True))),
            "mean_fg_eff": float(sum(float(w) * float(a.get("mean_fg_eff", 0.0)) for w, a in zip(ws, auds, strict=True))),
        }
        iss_df = (
            df.select("qid", "metric_key", "is_db")
            .with_columns(pl.Series("score", blended, dtype=pl.Float64))
            .filter(pl.col("score") > -5e5)
            .sort(["qid", "score", "metric_key"], descending=[False, True, False])
            .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32).alias("rank"))
            .filter(pl.col("rank") <= int(k))
        )
        return iss_df, pl.DataFrame(), blended, agg_aud


def _eval_and_save(
    name: str,
    out_dir: Path,
    s_w1: np.ndarray,
    s_h1: np.ndarray,
    s_np: np.ndarray,
    w1_df: pl.DataFrame,
    h1_df: pl.DataFrame,
    np_df: pl.DataFrame,
    w1_owners: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_owners: pl.DataFrame,
    sg_adapter: _LateEnsembleSwapGuardAdapter,
    sg_r_df: pl.DataFrame,
    sg_p_df: pl.DataFrame,
    sg_queries: pl.DataFrame,
    sg_c1_r: pl.DataFrame,
    sg_c1_p: pl.DataFrame,
    sg_p2_r: pl.DataFrame,
    sg_p2_p: pl.DataFrame,
    sg_wri_r: pl.DataFrame,
    sg_wri_p: pl.DataFrame,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rr_w1, _ = _eval_scores_mrr_at_25(w1_df, s_w1, w1_owners)
    rr_h1, _ = _eval_scores_mrr_at_25(h1_df, s_h1, h1_owners)
    rr_np, _ = _eval_scores_mrr_at_25(np_df, s_np, np_owners)
    sl = _w1_slices(rr_w1, w1_owners)
    h1_m = round(float(rr_h1.mean()), 5)
    np_m = round(float(rr_np.mean()), 5)
    bmg = _compute_bmg(sl["all"], sl["envnp"], h1_m, np_m)
    h1_top1 = (
        h1_df.select("qid", "metric_key", "is_db")
        .with_columns(pl.Series("_s", s_h1))
        .sort(["qid", "_s"], descending=[False, True])
        .group_by("qid", maintain_order=True)
        .first()
        .with_columns(pl.lit(1).alias("rank"))
    )
    np_top1 = (
        np_df.select("qid", "metric_key", "is_db")
        .with_columns(pl.Series("_s", s_np))
        .sort(["qid", "_s"], descending=[False, True])
        .group_by("qid", maintain_order=True)
        .first()
        .with_columns(pl.lit(1).alias("rank"))
    )
    h1_theft = _count_r1_theft(h1_top1, h1_owners)
    np_theft = _count_r1_theft(np_top1, np_owners)

    pl.DataFrame({"qid": w1_owners["qid"].cast(pl.Int64), "rr": pl.Series(rr_w1, dtype=pl.Float64)}).write_parquet(
        out_dir / "w1_oof_rr.parquet"
    )
    pl.DataFrame({"qid": h1_owners["qid"].cast(pl.Int64), "rr": pl.Series(rr_h1, dtype=pl.Float64)}).write_parquet(
        out_dir / "h1_rr.parquet"
    )
    pl.DataFrame({"qid": np_owners["qid"].cast(pl.Int64), "rr": pl.Series(rr_np, dtype=pl.Float64)}).write_parquet(
        out_dir / "np500_rr.parquet"
    )

    crit = _compute_critical_slices(w1_owners, rr_w1, np_owners, rr_np)
    pp = _run_protocol_panel_vs_v8(w1_owners, rr_w1, out_dir)
    sg = _run_terminal_swapguard(
        sg_adapter,  # type: ignore[arg-type]
        sg_r_df,
        sg_p_df,
        sg_queries,
        sg_c1_r,
        sg_c1_p,
        sg_p2_r,
        sg_p2_p,
        sg_wri_r,
        sg_wri_p,
        extra_r=[Path("sg_right.parquet")],
        extra_p=[Path("sg_perm.parquet")],
    )

    summary = {
        "BMG": bmg,
        "W1_All": sl["all"],
        "W1_EnvNP": sl["envnp"],
        "W1_EnvNP_DB": sl["envnp_db"],
        "W1_C1": sl["C1"],
        "W1_C2": sl["C2"],
        "W1_C3": sl["C3"],
        "W1_C3_np_full": sl["C3_np"],
        "H1": h1_m,
        "NP500": np_m,
    }
    report = {
        "name": name,
        "summary": summary,
        "critical_slices": crit,
        "r1_theft": {"h1": h1_theft, "np500": np_theft},
        "protocol_panel_vs_v8_526": pp,
        "swapguard": sg,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")

    ts = pp["timstof_only"] if pp else {}
    al = pp["all_instruments"] if pp else {}
    print(f"\n=== {name} ===", flush=True)
    print(
        f"  BMG={bmg:.5f} | EnvNP_DB={sl['envnp_db']:.5f} C2={sl['C2']:.5f} C1={sl['C1']:.5f} "
        f"W1={sl['all']:.5f} C3={sl['C3']:.5f} | H1={h1_m:.5f} NP500={np_m:.5f} "
        f"| R1_theft H1={h1_theft}/154 NP500={np_theft}/500",
        flush=True,
    )
    print(
        "  [critical] " + " | ".join(f"{k}={v['mrr']:.5f}" for k, v in crit.items()),
        flush=True,
    )
    if pp:
        ts_ci = ts["host_median_scenario_ci95"]
        al_ci = al["host_median_scenario_ci95"]
        print(
            f"  [protocol_panel] timsTOF={ts['host_median_scenario_delta']:+.5f} [{ts_ci[0]:+.5f}, {ts_ci[1]:+.5f}] "
            f"| ALL={al['host_median_scenario_delta']:+.5f} [{al_ci[0]:+.5f}, {al_ci[1]:+.5f}]",
            flush=True,
        )
    print(
        f"  [SwapGuard] passed={sg['passed']} | term_right={sg['terminal_right_mrr']:.5f} "
        f"term_perm={sg['terminal_perm_mrr']:.5f} term_rho_common={sg['terminal_med_rho_common']:.5f} "
        f"({sg['terminal_common_comparable_queries']}/500) perm_c1_fp={sg['perm_c1_fp']} "
        f"| db_perm={sg['db_roster_swapguard']['perm']:.5f} | u_phys_perm={sg['u_phys_only_swapguard']['perm']:.5f}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--suite",
        choices=("v17", "v18", "v18_champions"),
        default="v17",
        help="Ensemble suite to run: v17 (Arm 9A/9B), v18 (Arm C: 50/50 v18 Arm B + v17 Arm 4), or v18_champions (Arm C2 2-way ArmA+Arm4 & Arm D 3-way v16+Arm4+ArmA).",
    )
    args = ap.parse_args()
    t0 = time.monotonic()
    enr = check_unsealed(ENRICHED_SLATES_DIR)
    src = check_unsealed(CLEAN_SLATES_DIR)

    w1_df = pl.read_parquet(enr / "w1_enriched.parquet")
    h1_df = pl.read_parquet(enr / "h1_enriched.parquet")
    np_df = pl.read_parquet(enr / "np500_enriched.parquet")
    sg_r_df = pl.read_parquet(enr / "sg_right_enriched.parquet")
    sg_p_df = pl.read_parquet(enr / "sg_perm_enriched.parquet")

    w1_owners = pl.read_parquet(src / "w1_owners.parquet")
    h1_owners = pl.read_parquet(src / "h1_owners.parquet")
    np_owners = pl.read_parquet(src / "np500_owners.parquet")
    sg_queries = pl.read_parquet(src / "sg_queries.parquet")
    sg_p2_r = pl.read_parquet(src / "sg_p2_right.parquet")
    sg_p2_p = pl.read_parquet(src / "sg_p2_perm.parquet")
    sg_wri_r = pl.read_parquet(src / "sg_wri_right.parquet")
    sg_wri_p = pl.read_parquet(src / "sg_wri_perm.parquet")

    w1_folds = make_family_folds(w1_owners["family"].to_numpy(), n_folds=5, seed=20261129)
    folds = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    e2e_dir = DATA / "tmp/equal_sawri_e2e_20261206/export"

    spec_v15 = MemberSpec(
        name="v15_33648_su33",
        model_dir=DATA / "tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/model",
        extra_physics_dir=DATA / "tmp/equal_stagea_su33_sdelta_v2_20261206/export",
        e2e_eq_dir=e2e_dir,
        c1_scores_dir=DATA / "tmp/c1_v5_near100_20261205/scores_v5_full",
    )
    spec_v16 = MemberSpec(
        name="v16_33825_su34",
        model_dir=DATA / "tmp/issuer_v34_v16_fusion_20261206/su34_33815_armB_noc1ufull/model",
        extra_physics_dir=DATA / "tmp/equal_stagea_su34_zeroce_peakdiff_20261206/export",
        e2e_eq_dir=e2e_dir,
        c1_scores_dir=DATA / "tmp/c1_v6_final_20261206/scores_v6_full",
    )
    spec_arm4 = MemberSpec(
        name="v17_arm4_33980_su35p1",
        model_dir=DATA / "tmp/issuer_v17_fusion_20261207/arm4_su35p1_c1v6v7blend/model",
        extra_physics_dir=DATA / "tmp/equal_stagea_su35p1_full_20261207/export",
        e2e_eq_dir=e2e_dir,
        c1_scores_dir=DATA / "tmp/c1_v6v7_blend_20261207",
    )
    spec_v18_arma = MemberSpec(
        name="v18_armA_su36_c1v6",
        model_dir=DATA / "tmp/issuer_v18_su36_fusion_20261207/armA_su36_c1v6/model",
        extra_physics_dir=DATA / "tmp/equal_stagea_su36_regime_full_20261207/export",
        e2e_eq_dir=e2e_dir,
        c1_scores_dir=DATA / "tmp/c1_v6_final_20261206/scores_v6_full",
    )
    spec_v18_armb = MemberSpec(
        name="v18_armB_su36_c1v6v7",
        model_dir=DATA / "tmp/issuer_v18_su36_fusion_20261207/armB_su36_c1v6v7blend/model",
        extra_physics_dir=DATA / "tmp/equal_stagea_su36_regime_full_20261207/export",
        e2e_eq_dir=e2e_dir,
        c1_scores_dir=DATA / "tmp/c1_v6v7_blend_20261207",
    )

    specs = (
        [spec_v16, spec_arm4, spec_v18_armb, spec_v18_arma]
        if args.suite in ("v18", "v18_champions")
        else [spec_v15, spec_v16, spec_arm4]
    )
    models = [UnifiedExactKeyIssuer.load(sp.model_dir) for sp in specs]
    print(f"[load] Loaded {len(specs)} saved 5-fold issuers (suite={args.suite}) in {time.monotonic() - t0:.1f}s", flush=True)

    # Score each member strictly OOF on W1, and full 5-fold on H1 / NP500
    w1_lps, h1_lps, np_lps = [], [], []
    for sp, mdl in zip(specs, models, strict=True):
        t_m = time.monotonic()
        lp_w1 = _score_member_w1_oof(mdl, sp, w1_df, w1_owners, folds)
        lp_h1 = _score_member_panel(mdl, sp, h1_df, "h1")
        lp_np = _score_member_panel(mdl, sp, np_df, "np500")
        w1_lps.append(lp_w1)
        h1_lps.append(lp_h1)
        np_lps.append(lp_np)
        rr_w1, _ = _eval_scores_mrr_at_25(w1_df, lp_w1, w1_owners)
        rr_h1, _ = _eval_scores_mrr_at_25(h1_df, lp_h1, h1_owners)
        rr_np, _ = _eval_scores_mrr_at_25(np_df, lp_np, np_owners)
        sl = _w1_slices(rr_w1, w1_owners)
        bmg = _compute_bmg(sl["all"], sl["envnp"], round(float(rr_h1.mean()), 5), round(float(rr_np.mean()), 5))
        print(
            f"  [verify {sp.name:22s}] BMG={bmg:.5f} W1={sl['all']:.5f} EnvNP_DB={sl['envnp_db']:.5f} "
            f"H1={rr_h1.mean():.5f} NP500={rr_np.mean():.5f} ({time.monotonic() - t_m:.1f}s)",
            flush=True,
        )

    # Use C1 v6+v7 sg_c1 parquets for perm_c1_fp accounting (strictest check)
    sg_c1_r = pl.read_parquet(spec_arm4.c1_scores_dir / "sg_c1_right.parquet")
    sg_c1_p = pl.read_parquet(spec_arm4.c1_scores_dir / "sg_c1_perm.parquet")
    panel_by_h = {sg_r_df.height: "sg_right", sg_p_df.height: "sg_perm"}

    if args.suite == "v18_champions":
        out_base = DATA / "tmp/issuer_v18_su36_fusion_20261207"
        # Arm C2: 2-way 50/50 (v18 Arm A [SU36-Full + C1 v6] + v17 Arm 4 [SU35.1-Full + C1 v6+v7])
        w_2 = [0.5, 0.5]
        s_w1_c2 = _blend_log_posteriors([w1_lps[3], w1_lps[1]], w_2, w1_df, mode="linear_prob")
        s_h1_c2 = _blend_log_posteriors([h1_lps[3], h1_lps[1]], w_2, h1_df, mode="linear_prob")
        s_np_c2 = _blend_log_posteriors([np_lps[3], np_lps[1]], w_2, np_df, mode="linear_prob")
        ad_c2 = _LateEnsembleSwapGuardAdapter(
            [models[3], models[1]], [specs[3], specs[1]], w_2, panel_by_h, mode="linear_prob"
        )
        _eval_and_save(
            "v18 Arm C2 (2-way 50/50 Linear Posterior: v18 Arm A [SU36+C1v6] + v17 Arm 4 [SU35.1+C1v6v7])",
            out_base / "armC2_late2way_su36A_su35p1",
            s_w1_c2, s_h1_c2, s_np_c2,
            w1_df, h1_df, np_df, w1_owners, h1_owners, np_owners,
            ad_c2, sg_r_df, sg_p_df, sg_queries, sg_c1_r, sg_c1_p, sg_p2_r, sg_p2_p, sg_wri_r, sg_wri_p,
        )

        # Arm D: 3-way 1/3 (v16 [SU34+C1v6] + v17 Arm 4 [SU35.1+C1v6v7] + v18 Arm A [SU36+C1v6])
        w_3 = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        s_w1_d = _blend_log_posteriors([w1_lps[0], w1_lps[1], w1_lps[3]], w_3, w1_df, mode="linear_prob")
        s_h1_d = _blend_log_posteriors([h1_lps[0], h1_lps[1], h1_lps[3]], w_3, h1_df, mode="linear_prob")
        s_np_d = _blend_log_posteriors([np_lps[0], np_lps[1], np_lps[3]], w_3, np_df, mode="linear_prob")
        ad_d = _LateEnsembleSwapGuardAdapter(
            [models[0], models[1], models[3]], [specs[0], specs[1], specs[3]], w_3, panel_by_h, mode="linear_prob"
        )
        _eval_and_save(
            "v18 Arm D (3-way 1/3 Linear Posterior: v16 [SU34] + v17 Arm 4 [SU35.1] + v18 Arm A [SU36])",
            out_base / "armD_late3way_su34_su35p1_su36A",
            s_w1_d, s_h1_d, s_np_d,
            w1_df, h1_df, np_df, w1_owners, h1_owners, np_owners,
            ad_d, sg_r_df, sg_p_df, sg_queries, sg_c1_r, sg_c1_p, sg_p2_r, sg_p2_p, sg_wri_r, sg_wri_p,
        )
        print(f"\n[DONE] Total wall={time.monotonic() - t0:.1f}s", flush=True)
        return

    if args.suite == "v18":
        out_base = DATA / "tmp/issuer_v18_su36_fusion_20261207"
        # Arm C: 2-way 50/50 Late Linear Posterior Ensemble (v18 Arm B [SU36-Full + C1 v6+v7] + v17 Arm 4 [SU35.1-Full + C1 v6+v7])
        w_armc = [0.5, 0.5]
        s_w1_c = _blend_log_posteriors([w1_lps[2], w1_lps[1]], w_armc, w1_df, mode="linear_prob")
        s_h1_c = _blend_log_posteriors([h1_lps[2], h1_lps[1]], w_armc, h1_df, mode="linear_prob")
        s_np_c = _blend_log_posteriors([np_lps[2], np_lps[1]], w_armc, np_df, mode="linear_prob")
        ad_c = _LateEnsembleSwapGuardAdapter(
            [models[2], models[1]], [specs[2], specs[1]], w_armc, panel_by_h, mode="linear_prob"
        )
        _eval_and_save(
            "v18 Arm C (2-way 50/50 Linear Posterior: v18 Arm B [SU36-Full] + v17 Arm 4 [SU35.1-Full])",
            out_base / "armC_late2way_su36_su35p1",
            s_w1_c, s_h1_c, s_np_c,
            w1_df, h1_df, np_df, w1_owners, h1_owners, np_owners,
            ad_c, sg_r_df, sg_p_df, sg_queries, sg_c1_r, sg_c1_p, sg_p2_r, sg_p2_p, sg_wri_r, sg_wri_p,
        )

        # Quick diagnostics: log-pool, Arm A+Arm 4, v16+Arm B, and 3-way (SU34+SU35.1+SU36)
        for lbl, idx_list, ws, md in [
            ("Diag ArmC-logpool (50/50 SU36+SU35.1)", [2, 1], [0.5, 0.5], "log_pool"),
            ("Diag 2-way (50/50 v18 ArmA + v17 Arm4)", [3, 1], [0.5, 0.5], "linear_prob"),
            ("Diag 2-way (50/50 v16 SU34 + v18 ArmB SU36)", [0, 2], [0.5, 0.5], "linear_prob"),
            ("Diag 2-way (50/50 v16 SU34 + v18 ArmA SU36)", [0, 3], [0.5, 0.5], "linear_prob"),
            ("Diag 3-way (1/3 SU34 + SU35.1 + SU36 ArmB)", [0, 1, 2], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], "linear_prob"),
            ("Diag 3-way (1/3 SU34 + SU35.1 + SU36 ArmA)", [0, 1, 3], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], "linear_prob"),
        ]:
            sw = _blend_log_posteriors([w1_lps[i] for i in idx_list], ws, w1_df, mode=md)
            sh = _blend_log_posteriors([h1_lps[i] for i in idx_list], ws, h1_df, mode=md)
            sn = _blend_log_posteriors([np_lps[i] for i in idx_list], ws, np_df, mode=md)
            rw, _ = _eval_scores_mrr_at_25(w1_df, sw, w1_owners)
            rh, _ = _eval_scores_mrr_at_25(h1_df, sh, h1_owners)
            rn, _ = _eval_scores_mrr_at_25(np_df, sn, np_owners)
            sl = _w1_slices(rw, w1_owners)
            bmg = _compute_bmg(sl["all"], sl["envnp"], round(float(rh.mean()), 5), round(float(rn.mean()), 5))
            print(
                f"  [{lbl:46s}] BMG={bmg:.5f} | EnvNP_DB={sl['envnp_db']:.5f} C2={sl['C2']:.5f} C1={sl['C1']:.5f} "
                f"W1={sl['all']:.5f} C3={sl['C3']:.5f} | H1={rh.mean():.5f} NP500={rn.mean():.5f}",
                flush=True,
            )

        print(f"\n[DONE] Total wall={time.monotonic() - t0:.1f}s", flush=True)
        return

    out_base = DATA / "tmp/issuer_v17_fusion_20261207"

    # Arm 9A: 2-way 50/50 Late Posterior Ensemble (v16 + v17 Arm 4)
    w_9a = [0.5, 0.5]
    s_w1_9a = _blend_log_posteriors([w1_lps[1], w1_lps[2]], w_9a, w1_df, mode="linear_prob")
    s_h1_9a = _blend_log_posteriors([h1_lps[1], h1_lps[2]], w_9a, h1_df, mode="linear_prob")
    s_np_9a = _blend_log_posteriors([np_lps[1], np_lps[2]], w_9a, np_df, mode="linear_prob")
    ad_9a = _LateEnsembleSwapGuardAdapter([models[1], models[2]], [specs[1], specs[2]], w_9a, panel_by_h, mode="linear_prob")
    _eval_and_save(
        "Arm 9A (2-way 50/50 Linear Posterior: v16 SU34 + v17 Arm4 SU35.1)",
        out_base / "arm9a_late2way_v16_arm4",
        s_w1_9a, s_h1_9a, s_np_9a,
        w1_df, h1_df, np_df, w1_owners, h1_owners, np_owners,
        ad_9a, sg_r_df, sg_p_df, sg_queries, sg_c1_r, sg_c1_p, sg_p2_r, sg_p2_p, sg_wri_r, sg_wri_p,
    )

    # Arm 9B: 3-way 1/3 Late Posterior Ensemble (v15 + v16 + v17 Arm 4)
    w_9b = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    s_w1_9b = _blend_log_posteriors(w1_lps, w_9b, w1_df, mode="linear_prob")
    s_h1_9b = _blend_log_posteriors(h1_lps, w_9b, h1_df, mode="linear_prob")
    s_np_9b = _blend_log_posteriors(np_lps, w_9b, np_df, mode="linear_prob")
    ad_9b = _LateEnsembleSwapGuardAdapter(models, specs, w_9b, panel_by_h, mode="linear_prob")
    _eval_and_save(
        "Arm 9B (3-way 1/3 Linear Posterior: v15 SU33 + v16 SU34 + v17 Arm4 SU35.1)",
        out_base / "arm9b_late3way_v15_v16_arm4",
        s_w1_9b, s_h1_9b, s_np_9b,
        w1_df, h1_df, np_df, w1_owners, h1_owners, np_owners,
        ad_9b, sg_r_df, sg_p_df, sg_queries, sg_c1_r, sg_c1_p, sg_p2_r, sg_p2_p, sg_wri_r, sg_wri_p,
    )

    # Quick diagnostic: log-opinion pool for 9A and 9B (no extra SwapGuard needed unless better)
    for lbl, idx_list, ws in [
        ("Diag 9A-logpool (50/50 v16+Arm4)", [1, 2], w_9a),
        ("Diag 9B-logpool (1/3 v15+v16+Arm4)", [0, 1, 2], w_9b),
    ]:
        sw = _blend_log_posteriors([w1_lps[i] for i in idx_list], ws, w1_df, mode="log_pool")
        sh = _blend_log_posteriors([h1_lps[i] for i in idx_list], ws, h1_df, mode="log_pool")
        sn = _blend_log_posteriors([np_lps[i] for i in idx_list], ws, np_df, mode="log_pool")
        rw, _ = _eval_scores_mrr_at_25(w1_df, sw, w1_owners)
        rh, _ = _eval_scores_mrr_at_25(h1_df, sh, h1_owners)
        rn, _ = _eval_scores_mrr_at_25(np_df, sn, np_owners)
        sl = _w1_slices(rw, w1_owners)
        bmg = _compute_bmg(sl["all"], sl["envnp"], round(float(rh.mean()), 5), round(float(rn.mean()), 5))
        print(
            f"  [{lbl:36s}] BMG={bmg:.5f} | EnvNP_DB={sl['envnp_db']:.5f} C2={sl['C2']:.5f} C1={sl['C1']:.5f} "
            f"W1={sl['all']:.5f} C3={sl['C3']:.5f} | H1={rh.mean():.5f} NP500={rn.mean():.5f}",
            flush=True,
        )

    print(f"\n[DONE] Total wall={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
