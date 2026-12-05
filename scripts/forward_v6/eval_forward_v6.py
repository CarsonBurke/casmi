"""Head-to-head standalone & full-stack OOF evaluation of `Forward-v6` vs `Forward-v5-10xData-ZeroCE`.

Subcommands:
  score    : GPU FP16 live scoring (`force_fp16=True`, `with_latent_ce=True`, `pair_budget=512_000`) on
             exact V12/V13 candidate rosters (`H1`, `NP500`, `SwapGuard right/perm`, `W1 K=96`) plus
             bit-exact `CE=0.0 == CE=NaN` Zero-CE stress check on `H1` and `NP500-k64`.
  evaluate : CPU standalone head-to-head (native `stock` & Anchored `LCE` + `50/50` blend) AND full-stack
             integration inside BOTH `configs/v12_zerosu_bundle.json` and `configs/v13_hyb_ep1_bundle.json`
             (both zero-refit drop-in AND strict 5-fold family-grouped OOF refit, `BMG`, `H1`, `NP500`,
             `W1 C1/C2/C3/EnvNP/0%-CE`, `SwapGuard`, 5,000-draw paired family-cluster CIs).

STRICT COMPLIANCE: ZERO sealed H2 access (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = _REPO_ROOT.parents[1] if _REPO_ROOT.parent.name == ".worktrees" else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import compile_cache  # noqa: E402
from casmi.absent import slotfill  # noqa: E402
from casmi.isoformer.kaggle_serve import configure_fp16  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    compute_board_w1_weights,
    evaluate_board_matched_gate,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
    CommonKeyBundle,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
    score_common_key_bundle,
)
from casmi.v8_unify.decision import (  # noqa: E402
    extract_query_acquisition_features,
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from casmi.v8_unify.serve_engines import score_forward_v5_tta_live  # noqa: E402
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    V8_E0_DIR,
    _build_truth_mask,
    _load_np500_strata,
    _v8_e0_plugins,
    _v11_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import (  # noqa: E402
    ENGINES_NOSU_3,
    WEIGHTS_NOSU_3,
    _detailed_w1_slices,
)
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ENGINES_4,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _eval_swapguard_with_isodiff,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _exact_k96_w1_plugins,
    _forensic_slice_scores,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)
from scripts.v13_gate.fit_eval_v13_tc42_bundle import (  # noqa: E402
    WEIGHTS_W10,
    _apply_hyb_ep1_oof,
    _fit_ck_oof_and_full,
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
    return round((wall_s / float(n_queries)) * 400.0 * 3.0 / 60.0, 2)


def _score_panel(
    ckpt: Path,
    name: str,
    cands_df: pl.DataFrame,
    q_to_sp: dict[int, list[int]],
    q_store: SpectrumStore,
    out_path: Path,
    device: torch.device,
    amp_dt: torch.dtype | None,
    workers: int,
    *,
    force: bool = False,
) -> dict:
    if out_path.is_file() and not force:
        return {"skipped": True, "path": str(out_path)}
    tp = time.monotonic()
    lce_sc, stock_sc, unm_sc, rep = score_forward_v5_tta_live(
        check_unsealed(ckpt),
        cands_df.select("qid", "smiles"),
        q_to_sp,
        q_store,
        device,
        amp_dt,
        workers,
        with_ppm_tta=False,
        with_latent_ce=True,
        pair_budget=512_000,
    )
    lce_arr = np.asarray(lce_sc, dtype=np.float64)
    stk_arr = np.asarray(stock_sc, dtype=np.float64)
    unm_arr = np.asarray(unm_sc, dtype=np.float64)
    expl_arr = np.where(np.isfinite(unm_arr), np.clip(1.0 - unm_arr, 0.0, 1.0), np.nan)
    pl.DataFrame(
        {
            "qid": cands_df["qid"].cast(pl.Int64),
            "ik14": cands_df["ik14"].cast(pl.String),
            "fwd5_lce_bilat": lce_arr,
            "fwd5_stock_bilat": stk_arr,
            "fwd5_unmatched": unm_arr,
            "fwd5_explained": expl_arr,
        }
    ).write_parquet(out_path)
    n_q = int(cands_df["qid"].n_unique())
    out = {
        "panel": name,
        "wall_s": round(time.monotonic() - tp, 2),
        "n_queries": n_q,
        "proj_2xt4_400q_min": _proj_2xt4_400q_min(time.monotonic() - tp, n_q),
        "rows": int(cands_df.height),
        "nan_lce": int(np.isnan(lce_arr).sum()),
        "nan_stock": int(np.isnan(stk_arr).sum()),
        "nan_unm": int(np.isnan(unm_arr).sum()),
        "mean_explained": round(float(np.nanmean(expl_arr)), 4),
        "rep": rep,
    }
    print(f"[fwd6_lce {name}] {json.dumps(out)}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def cmd_score(args: argparse.Namespace) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = compile_cache.pool_size(args.workers)
    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        configure_fp16()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.float16 if device.type == "cuda" else None
    ckpt = check_unsealed(args.ckpt.resolve())
    t0 = time.monotonic()
    stats: dict[str, dict] = {}

    with Scope() as scope:
        # 1. H1 (154q, 0%-CE Orbitrap, 14,784 rows)
        h1_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_h1/h1/scored_slate.parquet")).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles"
        )
        h1_q = pl.read_parquet(
            check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        h1_store = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        h1_q2sp = {int(q): [int(s) for s in sp] for q, sp in h1_q.select("qid", "spectra").iter_rows()}
        stats["h1"] = _score_panel(
            ckpt, "h1", h1_slate, h1_q2sp, h1_store, out_dir / "fwd6_lce_h1.parquet", device, amp_dt, workers, force=args.force
        )

        # 2. NP500 (500q, QTOF, 48,000 rows)
        np_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_np500/np500/scored_slate.parquet")).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles"
        )
        np_q = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        np_store = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        np_q2sp = {int(q): [int(s) for s in sp] for q, sp in np_q.select("qid", "spectra").iter_rows()}
        stats["np500"] = _score_panel(
            ckpt, "np500", np_slate, np_q2sp, np_store, out_dir / "fwd6_lce_np500.parquet", device, amp_dt, workers, force=args.force
        )

        # 3. SwapGuard (right + perm, 24,787 rows each)
        sg_rows_sm = (
            pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/rows.parquet"), columns=["qid", "ik14", "smiles"])
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .unique(["qid", "ik14"])
        )
        sg_right_df = None
        sg_right_q2sp = None
        for split, pq_name, out_name in (
            ("table", "np500_table_k64.parquet", "fwd6_lce_sg_right.parquet"),
            ("table_perm", "np500_table_perm_k64.parquet", "fwd6_lce_sg_perm.parquet"),
        ):
            sg_keys = pl.read_parquet(check_unsealed(V11_CACHE / "su3m_sg/swapguard" / pq_name)).select(
                pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
            )
            sg_df = sg_keys.join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
            sg_q = pl.read_parquet(
                check_unsealed(DATA / f"tmp/verifier_20261122/np500/{split}/queries.parquet"),
                columns=["qid", "spectra"],
            ).with_columns(pl.col("qid").cast(pl.Int64))
            sg_q2sp = {int(q): [int(s) for s in sp] for q, sp in sg_q.select("qid", "spectra").iter_rows()}
            if split == "table":
                sg_right_df, sg_right_q2sp = sg_df, sg_q2sp
            stats[f"sg_{split}"] = _score_panel(
                ckpt, f"sg_{split}", sg_df, sg_q2sp, np_store, out_dir / out_name, device, amp_dt, workers, force=args.force
            )

        # 4. Zero-CE Parity & Stress (`CE=0.0` vs `CE=NaN` bit-exact 0.0 ULP on H1 & SwapGuard NP500-k64)
        zeroce_out = out_dir / "fwd6_zeroce_sg_right.parquet"
        if zeroce_out.is_file() and not args.force:
            stats["zero_ce_parity"] = {"skipped": True, "path": str(zeroce_out)}
            print(f"[Zero-CE Parity] skipped (already exists: {zeroce_out})", flush=True)
        else:
            print("[Zero-CE Parity] Testing CE=0.0 vs CE=NaN bit-exact invariance on H1 and NP500-k64...", flush=True)
            h1_ce0_lce, h1_ce0_stk, _, rep_h1_0 = score_forward_v5_tta_live(
                ckpt, h1_slate.select("qid", "smiles"), h1_q2sp, _MaskedCEStoreView(h1_store, 0.0), device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=512_000,
            )
            h1_cen_lce, h1_cen_stk, _, rep_h1_n = score_forward_v5_tta_live(
                ckpt, h1_slate.select("qid", "smiles"), h1_q2sp, _MaskedCEStoreView(h1_store, float("nan")), device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=512_000,
            )
            assert sg_right_df is not None and sg_right_q2sp is not None
            sg_ce0_lce, sg_ce0_stk, _, rep_sg_0 = score_forward_v5_tta_live(
                ckpt, sg_right_df.select("qid", "smiles"), sg_right_q2sp, _MaskedCEStoreView(np_store, 0.0), device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=512_000,
            )
            sg_cen_lce, sg_cen_stk, _, rep_sg_n = score_forward_v5_tta_live(
                ckpt, sg_right_df.select("qid", "smiles"), sg_right_q2sp, _MaskedCEStoreView(np_store, float("nan")), device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=512_000,
            )
            h1_diff_lce = float(np.max(np.abs(h1_ce0_lce - h1_cen_lce)))
            h1_diff_stk = float(np.max(np.abs(h1_ce0_stk - h1_cen_stk)))
            sg_diff_lce = float(np.max(np.abs(sg_ce0_lce - sg_cen_lce)))
            sg_diff_stk = float(np.max(np.abs(sg_ce0_stk - sg_cen_stk)))
            pl.DataFrame(
                {
                    "qid": sg_right_df["qid"].cast(pl.Int64),
                    "ik14": sg_right_df["ik14"].cast(pl.String),
                    "fwd6_zeroce_lce": np.asarray(sg_ce0_lce, dtype=np.float64),
                    "fwd6_zeroce_stock": np.asarray(sg_ce0_stk, dtype=np.float64),
                }
            ).write_parquet(zeroce_out)
            stats["zero_ce_parity"] = {
                "h1_max_abs_diff_lce": h1_diff_lce,
                "h1_max_abs_diff_stock": h1_diff_stk,
                "sg_max_abs_diff_lce": sg_diff_lce,
                "sg_max_abs_diff_stock": sg_diff_stk,
                "bit_exact_pass": bool(h1_diff_lce == 0.0 and h1_diff_stk == 0.0 and sg_diff_lce == 0.0 and sg_diff_stk == 0.0),
                "vram_gib": max(rep_h1_0["peak_vram_gib"], rep_h1_n["peak_vram_gib"], rep_sg_0["peak_vram_gib"], rep_sg_n["peak_vram_gib"]),
            }
            print(f"[Zero-CE Parity] {json.dumps(stats['zero_ce_parity'])}", flush=True)

        # 5. W1 K=96 (262,473 rows across 2,736 queries)
        w1_k96_keys = pl.read_parquet(check_unsealed(V11_CACHE / "su7m_w1_k96/cands_keys.parquet")).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        w1_panel = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1_sm = w1_panel.slots.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles").unique(
            ["qid", "ik14"]
        )
        w1_df = w1_k96_keys.join(w1_sm, on=["qid", "ik14"], how="left", maintain_order="left")
        w1_q = pl.read_parquet(
            check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        w1_store = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        w1_q2sp = {int(q): [int(s) for s in sp] for q, sp in w1_q.select("qid", "spectra").iter_rows()}
        del w1_panel
        gc.collect()
        stats["w1_k96"] = _score_panel(
            ckpt, "w1_k96", w1_df, w1_q2sp, w1_store, out_dir / "fwd6_lce_w1_k96.parquet", device, amp_dt, workers, force=args.force
        )

    peak_vrams = [v["rep"]["peak_vram_gib"] for v in stats.values() if isinstance(v, dict) and "rep" in v]
    report = {
        "ckpt": str(ckpt),
        "amp_dtype": str(amp_dt),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "max_fp16_vram_gib": max(peak_vrams) if peak_vrams else 0.0,
        "vram_le_2p8_pass": bool((max(peak_vrams) if peak_vrams else 0.0) <= 2.8),
        "panels": stats,
        "usage": scope.report(),
    }
    (out_dir / "score_telemetry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[SCORE DONE] {json.dumps({k: report[k] for k in ('total_wall_s', 'max_fp16_vram_gib', 'vram_le_2p8_pass')})}", flush=True)


def _blend_fwd_parquet(p5: Path, p6: Path, out_p: Path, *, w6: float = 0.5) -> Path:
    """Create a 50/50 within-query z-standardized blend of Fwd5 and Fwd6 in exact `fwd5_lce_*` schema."""
    d5 = pl.read_parquet(p5)
    d6 = pl.read_parquet(p6).rename(
        {
            "fwd5_lce_bilat": "_lce6",
            "fwd5_stock_bilat": "_stk6",
            "fwd5_unmatched": "_unm6",
            "fwd5_explained": "_exp6",
        }
    )
    j = d5.join(d6, on=["qid", "ik14"], how="left", maintain_order="left")
    if j["_lce6"].null_count() > 0:
        raise RuntimeError(f"Blend join null_count={j['_lce6'].null_count()} for {p6}")

    def _z_blend(c5: str, c6: str, alias: str) -> pl.Expr:
        sd5 = pl.col(c5).std().over("qid")
        sd6 = pl.col(c6).std().over("qid")
        z5 = pl.when(sd5 > 1e-12).then((pl.col(c5) - pl.col(c5).mean().over("qid")) / sd5).otherwise(0.0).clip(-5.0, 5.0)
        z6 = pl.when(sd6 > 1e-12).then((pl.col(c6) - pl.col(c6).mean().over("qid")) / sd6).otherwise(0.0).clip(-5.0, 5.0)
        # Preserve Fwd5's query mean & scale so zero-refit conformal novelty thresholds stay calibrated!
        bl_z = (1.0 - w6) * z5 + w6 * z6
        return (pl.col(c5).mean().over("qid") + bl_z * sd5.fill_null(1.0)).alias(alias)

    out = j.select(
        "qid",
        "ik14",
        _z_blend("fwd5_lce_bilat", "_lce6", "fwd5_lce_bilat"),
        _z_blend("fwd5_stock_bilat", "_stk6", "fwd5_stock_bilat"),
        ((1.0 - w6) * pl.col("fwd5_unmatched") + w6 * pl.col("_unm6")).alias("fwd5_unmatched"),
        ((1.0 - w6) * pl.col("fwd5_explained") + w6 * pl.col("_exp6")).alias("fwd5_explained"),
    )
    out.write_parquet(out_p)
    return out_p


def _within_q_corr(df: pl.DataFrame, c1: str, c2: str) -> float:
    cs: list[float] = []
    for (_,), g in df.group_by("qid"):
        x, y = g[c1].to_numpy().astype(np.float64), g[c2].to_numpy().astype(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if int(ok.sum()) >= 3 and np.std(x[ok]) > 1e-12 and np.std(y[ok]) > 1e-12:
            cs.append(float(np.corrcoef(x[ok], y[ok])[0, 1]))
    return round(float(np.mean(cs)), 4) if cs else float("nan")


def _sg_standalone(df_r: pl.DataFrame, df_p: pl.DataFrame, col: str) -> dict:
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


def _standalone_panel_rr(
    df: pl.DataFrame,
    owners: pl.DataFrame,
    score_col: str,
    km: dict[str, str],
    workers: int,
) -> tuple[np.ndarray, dict[str, str]]:
    sc = df[score_col].fill_null(-1e9).to_numpy().astype(np.float64)
    top25, km = issue_top25_from_scores(df, sc, km, workers=workers)
    rr, _, km = eval_issued_rr(top25, owners, km, workers=workers)
    return rr, km


def cmd_evaluate(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    score_dir: Path = args.scores.resolve()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_dir = out_dir / "blend50"
    blend_dir.mkdir(parents=True, exist_ok=True)

    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    # Build 50/50 blend parquets
    panels = ("h1", "np500", "sg_right", "sg_perm", "w1_k96")
    paths_v5 = {k: check_unsealed(V12_CACHE / f"fwd5_lce_{k}.parquet") for k in panels}
    paths_v6 = {k: check_unsealed(score_dir / f"fwd6_lce_{k}.parquet") for k in panels}
    paths_b50 = {
        k: _blend_fwd_parquet(paths_v5[k], paths_v6[k], blend_dir / f"fwd56_blend50_{k}.parquet", w6=0.5) for k in panels
    }

    with Scope() as scope:
        print("[1/4] Loading unsealed panels & cached multi-engine scores...", flush=True)
        lib_keys = set(
            pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
            .drop_nulls()
            .to_list()
        )
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        w1_bw = compute_board_w1_weights(w1_base.owners, proto, cfg=bcfg)

        # v8-release baseline
        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        w1_v8_df = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_base.owners.select("qid")
            .join(w1_v8_df, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        h1_v8_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_v8_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (h1_v8_p, np_v8_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)
        top_h1_v8, km = issue_top25_from_scores(
            h1_v8_p.slots, score_bundle(h1_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers
        )
        top_np_v8, km = issue_top25_from_scores(
            np_v8_p.slots, score_bundle(np_v8_p.slots, v8_bundle, sf_w, arm="arm2")[0], km, workers=args.workers
        )
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_v8_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_v8_p.owners, km, workers=args.workers)
        del h1_v8_p, np_v8_p
        gc.collect()

        # Acquisition features & metadata
        w1_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        sgp_qdf = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"]
        ).with_columns(pl.col("qid").cast(pl.Int64))
        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        sgp_acq = extract_query_acquisition_features(sgp_qdf, np_st)
        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        # SpecUni 5m+v28
        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)

        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_f_r = (
            pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"])
        )
        sg_f_p = (
            pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"])
        )

        # Prebuild base plugin frames (before attaching fwd5_lce)
        w1_pre = _attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1)
        h1_pre = _attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1)
        np_pre = _attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np)

        sgr_base, sgp_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tc", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tc", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sgr_pre = _attach_acq_features(sgr_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq).join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sgp_pre = _attach_acq_features(sgp_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq).join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left")

        # =========================================================================
        # PART A: STANDALONE HEAD-TO-HEAD (Fwd5 vs Fwd6 vs 50/50 Blend)
        # =========================================================================
        print("\n[2/4] Part A — Standalone Head-to-Head (Forward-v6 vs Forward-v5-10xData-ZeroCE)...", flush=True)
        standalone: dict[str, dict] = {}
        ev_ep1_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")

        # Helper to build common-key tables for a given forward variant
        def _build_variant_tables(pmap: dict[str, Path]):
            nonlocal km
            w1_s = _attach_fwd5_lce(w1_pre, pmap["w1_k96"])
            h1_s = _attach_fwd5_lce(h1_pre, pmap["h1"])
            np_s = _attach_fwd5_lce(np_pre, pmap["np500"])
            # Also overwrite fwd5_bilat so any direct references see the new variant
            w1_s = w1_s.with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
            h1_s = h1_s.with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
            np_s = np_s.with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
            w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
            h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
            np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
            sgr_v = _attach_fwd5_lce(sgr_pre, pmap["sg_right"]).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
            sgp_v = _attach_fwd5_lce(sgp_pre, pmap["sg_perm"]).with_columns(pl.col("fwd5_lce_bilat").alias("fwd5_bilat"))
            return w1_c, h1_c, np_c, sgr_v, sgp_v

        tabs = {
            "fwd5": _build_variant_tables(paths_v5),
            "fwd6": _build_variant_tables(paths_v6),
            "blend50": _build_variant_tables(paths_b50),
        }

        # Standalone SwapGuard (native stock & LCE + ZeroCE)
        sg_sa: dict[str, dict] = {}
        for vname in ("fwd5", "fwd6", "blend50"):
            _, _, _, sgr_v, sgp_v = tabs[vname]
            sg_sa[f"{vname}_stock"] = _sg_standalone(sgr_v, sgp_v, "fwd5_stock_bilat")
            sg_sa[f"{vname}_lce"] = _sg_standalone(sgr_v, sgp_v, "fwd5_lce_bilat")
        zce_p = score_dir / "fwd6_zeroce_sg_right.parquet"
        if zce_p.is_file():
            zdf = pl.read_parquet(zce_p)
            sgr_z = tabs["fwd6"][3].join(zdf, on=["qid", "ik14"], how="left", maintain_order="left")
            sg_sa["fwd6_zeroce_stock_mrr"] = round(float(mrr25_denom(sgr_z, "qid", "is_true", "fwd6_zeroce_stock", 500)), 5)
            sg_sa["fwd6_zeroce_lce_mrr"] = round(float(mrr25_denom(sgr_z, "qid", "is_true", "fwd6_zeroce_lce", 500)), 5)
        standalone["swapguard"] = sg_sa
        print(f"  SwapGuard standalone: {json.dumps(sg_sa)}", flush=True)

        # Standalone H1, NP500, W1 (stock & LCE) + paired family CIs vs Fwd5
        w1_fams = w1_base.owners["family"].to_numpy()
        h1_fams = h1_base.owners["family"].to_numpy()
        np_fams = np_base.owners["family"].to_numpy()

        # W1 >=550 Da and 350-550 Da masks aligned to w1_base.owners
        w1_pm = w1_base.owners.select("qid").join(proto.select("qid", "query_mass"), on="qid", how="left")["query_mass"].to_numpy()
        w1_m_ge550 = np.isfinite(w1_pm) & (w1_pm >= 550.0)
        w1_m_mid = np.isfinite(w1_pm) & (w1_pm >= 350.0) & (w1_pm < 550.0)

        sa_rr: dict[str, dict[str, np.ndarray]] = {}
        for mode_col, mode_tag in (("fwd5_stock_bilat", "stock"), ("fwd5_lce_bilat", "lce")):
            for vname in ("fwd5", "fwd6", "blend50"):
                key_t = f"{vname}_{mode_tag}"
                w1_c, h1_c, np_c, _, _ = tabs[vname]
                rr_w1, km = _standalone_panel_rr(w1_c, w1_base.owners, mode_col, km, args.workers)
                rr_h1, km = _standalone_panel_rr(h1_c, h1_base.owners, mode_col, km, args.workers)
                rr_np, km = _standalone_panel_rr(np_c, np_base.owners, mode_col, km, args.workers)
                sa_rr[key_t] = {"w1": rr_w1, "h1": rr_h1, "np500": rr_np}
                w1_sl = _detailed_w1_slices(rr_w1, w1_base.owners)
                w1_fsc = _forensic_slice_scores(rr_w1, f_masks)
                np_st_r = _np500_strata_mrr(rr_np, np_strata)
                standalone[key_t] = {
                    "h1": round(float(rr_h1.mean()), 5),
                    "np500": np_st_r,
                    "w1_all": round(float(rr_w1.mean()), 5),
                    "w1_ge550": round(float(rr_w1[w1_m_ge550].mean()), 5),
                    "w1_350_550": round(float(rr_w1[w1_m_mid].mean()), 5),
                    "w1_slices": w1_sl,
                    "w1_forensic": w1_fsc,
                }
                print(
                    f"  [SA {key_t:12s}] H1={rr_h1.mean():.5f} | NP500={np_st_r['all']:.5f} "
                    f"(>=500:{np_st_r.get('heavy_500', 0):.5f}, Na+:{np_st_r.get('na', 0):.5f}) | "
                    f"W1={rr_w1.mean():.5f} (C2:{w1_sl['C2']:.5f} C3:{w1_sl['C3']:.5f} EnvNP:{w1_sl.get('envnp', 0):.5f} "
                    f"0%-CE:{w1_fsc.get('ce0', 0):.5f} >=550:{rr_w1[w1_m_ge550].mean():.5f})",
                    flush=True,
                )

        # Paired bootstraps for Fwd6 & Blend50 vs Fwd5
        sa_boots: dict[str, dict] = {}
        for mode_tag in ("stock", "lce"):
            for arm_v in ("fwd6", "blend50"):
                a_k, b_k = f"{arm_v}_{mode_tag}", f"fwd5_{mode_tag}"
                sa_boots[f"{a_k}_vs_{b_k}"] = {
                    "h1": paired_family_bootstrap(sa_rr[b_k]["h1"], sa_rr[a_k]["h1"], h1_fams, draws=args.n_boot),
                    "np500": paired_family_bootstrap(sa_rr[b_k]["np500"], sa_rr[a_k]["np500"], np_fams, draws=args.n_boot),
                    "w1_all": paired_family_bootstrap(sa_rr[b_k]["w1"], sa_rr[a_k]["w1"], w1_fams, draws=args.n_boot),
                    "w1_ge550": paired_family_bootstrap(
                        sa_rr[b_k]["w1"][w1_m_ge550], sa_rr[a_k]["w1"][w1_m_ge550], w1_fams[w1_m_ge550], draws=args.n_boot
                    ),
                }
        standalone["bootstraps"] = sa_boots

        # Within-query correlations: r(Fwd5, Fwd6) and r(SpecUni, Fwd5/Fwd6)
        corrs = {}
        for p_idx, pname in ((0, "w1"), (1, "h1"), (2, "np500"), (3, "sg_right")):
            su_col = "specuni_rag" if "specuni_rag" in tabs["fwd5"][p_idx].columns else "specuni_norag"
            d5 = tabs["fwd5"][p_idx].select("qid", "ik14", pl.col("fwd5_lce_bilat").alias("f5"), pl.col(su_col).alias("su"))
            d6 = tabs["fwd6"][p_idx].select("qid", "ik14", pl.col("fwd5_lce_bilat").alias("f6"))
            jj = d5.join(d6, on=["qid", "ik14"], how="inner")
            corrs[pname] = {
                "r_fwd5_fwd6": _within_q_corr(jj, "f5", "f6"),
                "r_su_fwd5": _within_q_corr(jj, "su", "f5"),
                "r_su_fwd6": _within_q_corr(jj, "su", "f6"),
            }
        standalone["correlations"] = corrs
        print(f"  Correlations: {json.dumps(corrs)}", flush=True)

        # =========================================================================
        # PART B1: ZERO-REFIT DROP-IN ON FROZEN `v12_zerosu_bundle.json` & `v13_hyb_ep1_bundle.json`
        # =========================================================================
        print("\n[3/4] Part B1 — Zero-Refit Drop-In on Frozen v12_zerosu & v13_hyb_ep1 Bundles...", flush=True)
        bnd_v12_zsu = CommonKeyBundle.load(check_unsealed(_MAIN_ROOT / "configs/v12_zerosu_bundle.json"))
        bnd_v13_hyb = CommonKeyBundle.load(check_unsealed(_MAIN_ROOT / "configs/v13_hyb_ep1_bundle.json"))

        frozen_results: dict[str, dict] = {}
        frozen_rr: dict[str, dict[str, np.ndarray]] = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
        }
        for bname, bnd in (("frozen_v12_zerosu", bnd_v12_zsu), ("frozen_v13_hyb_ep1", bnd_v13_hyb)):
            for vname in ("fwd5", "fwd6", "blend50"):
                arm = f"{bname}__{vname}"
                w1_c, h1_c, np_c, sgr_v, sgp_v = tabs[vname]
                if bnd.isodiff_arbitration is not None and bnd.isodiff_arbitration.enabled:
                    w1_in, _ = _attach_isodiff_scores(w1_c, ev_ep1_dir / "w1_isodiff.parquet")
                    h1_in, _ = _attach_isodiff_scores(h1_c, ev_ep1_dir / "h1_isodiff.parquet")
                    np_in, _ = _attach_isodiff_scores(np_c, ev_ep1_dir / "np500_isodiff.parquet")
                    iso_alpha = float(bnd.isodiff_arbitration.alpha)
                else:
                    w1_in, h1_in, np_in = w1_c, h1_c, np_c
                    iso_alpha = 0.0

                top_w1, _, _, _, km = score_common_key_bundle(
                    w1_in, bnd, sf_w, query_meta=w1_qmeta, key_map=km, workers=args.workers
                )
                top_h1, _, _, _, km = score_common_key_bundle(
                    h1_in, bnd, sf_w, query_meta=h1_qmeta, key_map=km, workers=args.workers
                )
                top_np, _, _, _, km = score_common_key_bundle(
                    np_in, bnd, sf_w, query_meta=np_qmeta, key_map=km, workers=args.workers
                )
                rr_w1, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
                rr_h1, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
                rr_np, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
                sg_res = _eval_swapguard_with_isodiff(
                    bnd.pure_physics,
                    sgr_v,
                    sgp_v,
                    ev_ep1_dir / "sg_right_isodiff.parquet",
                    ev_ep1_dir / "sg_perm_isodiff.parquet",
                    alpha=iso_alpha,
                    score_col="iso_gate_delta",
                )
                frozen_rr[arm] = {"w1": rr_w1, "h1": rr_h1, "np500": rr_np}
                bmg = compute_bmg_scalar(
                    w1_rr=rr_w1, h1_rr=rr_h1, np500_rr=rr_np, w1_owners=w1_base.owners, protocol_meta=proto, cfg=bcfg
                )
                sl = _detailed_w1_slices(rr_w1, w1_base.owners)
                fsc = _forensic_slice_scores(rr_w1, f_masks)
                np_st_r = _np500_strata_mrr(rr_np, np_strata)
                base_k = f"{bname}__fwd5"
                g_base = (
                    evaluate_board_matched_gate(
                        w1_rr=rr_w1, h1_rr=rr_h1, np500_rr=rr_np,
                        w1_owners=w1_base.owners, h1_owners=h1_base.owners, np500_owners=np_base.owners,
                        swapguard=sg_res, baseline=frozen_rr[base_k], protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
                    )
                    if vname != "fwd5"
                    else None
                )
                frozen_results[arm] = {
                    "bmg": bmg,
                    "h1_mrr": round(float(rr_h1.mean()), 5),
                    "np500_strata": np_st_r,
                    "w1_slices": sl,
                    "w1_forensic": fsc,
                    "swapguard": sg_res,
                    "vs_fwd5": g_base["paired_vs_base"] if g_base else None,
                }
                d_str = ""
                if g_base is not None:
                    pb = g_base["paired_vs_base"]
                    d_str = (
                        f" | dBMG={pb['bmg']['delta']:+.5f} [{pb['bmg']['ci95'][0]:+.5f},{pb['bmg']['ci95'][1]:+.5f}]"
                        f" dH1={pb['h1']['delta']:+.5f} dNP={pb['np500']['delta']:+.5f}"
                    )
                print(
                    f"  {arm:28s} | BMG={bmg['bmg']:.5f} H1={rr_h1.mean():.5f} NP={np_st_r['all']:.5f} "
                    f"C1={sl['C1']:.5f} C2={sl['C2']:.5f} C3={sl['C3']:.5f} EnvNP={sl.get('envnp', 0):.5f} "
                    f"SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f}){d_str}",
                    flush=True,
                )

        # =========================================================================
        # PART B2: STRICT 5-FOLD OOF REFIT (`v12-ZeroSU` & `v13_hyb_ep1`)
        # =========================================================================
        print("\n[4/4] Part B2 — Strict 5-Fold Family-Grouped OOF Refit (v12-ZeroSU & v13_hyb_ep1)...", flush=True)
        oof_results: dict[str, dict] = {}
        oof_rr: dict[str, dict[str, np.ndarray]] = {
            "v8_release": {"w1": rr_w1_v8, "h1": rr_h1_v8, "np500": rr_np_v8},
        }
        w1_truth, km = _build_truth_mask(tabs["fwd5"][0], w1_base.owners, km, args.workers)
        row_folds = np.array([q_to_fold[int(q)] for q in tabs["fwd5"][0]["qid"].to_list()], dtype=np.int32)

        for fam_name, engs, wts, is_zsu, use_iso in (
            ("oof_v12_zerosu", ENGINES_NOSU_3, WEIGHTS_NOSU_3, True, False),
            ("oof_v13_hyb_ep1", ENGINES_4, WEIGHTS_W10, False, True),
        ):
            for vname in ("fwd5", "fwd6", "blend50"):
                arm = f"{fam_name}__{vname}"
                w1_c, h1_c, np_c, sgr_v, sgp_v = tabs[vname]
                bnd_b, lps_b, qpreds_b, _ = _fit_ck_oof_and_full(
                    w1_c, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
                    h1_c, h1_qmeta, np_c, np_qmeta, sf_w, proto, bcfg,
                    engine_cols=engs, weights=wts, w_su_inv_ortho=0.0 if is_zsu else 0.05,
                    zero_specuni=is_zsu, version=f"fwd6-{arm}",
                )
                if use_iso:
                    w1_iso, _ = _attach_isodiff_scores(w1_c, ev_ep1_dir / "w1_isodiff.parquet")
                    h1_iso, _ = _attach_isodiff_scores(h1_c, ev_ep1_dir / "h1_isodiff.parquet")
                    np_iso, _ = _attach_isodiff_scores(np_c, ev_ep1_dir / "np500_isodiff.parquet")
                    bnd_f, rr_w1, rr_h1, rr_np, _, sg_res, iso_ex = _apply_hyb_ep1_oof(
                        bnd_b, lps_b, qpreds_b, w1_iso, h1_iso, np_iso,
                        w1_base.owners, h1_base.owners, np_base.owners, w1_folds, w1_bw, sgr_v, sgp_v, km, args.workers,
                        version=f"fwd6-{arm}",
                    )
                else:
                    iso_ex = {}
                    top_w1, km = issue_top25_from_scores(w1_c, lps_b["w1"], km, workers=args.workers)
                    top_h1, km = issue_top25_from_scores(h1_c, lps_b["h1"], km, workers=args.workers)
                    top_np, km = issue_top25_from_scores(np_c, lps_b["np500"], km, workers=args.workers)
                    rr_w1, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
                    rr_h1, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
                    rr_np, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
                    sg_res = _eval_swapguard_with_isodiff(
                        bnd_b.pure_physics, sgr_v, sgp_v,
                        ev_ep1_dir / "sg_right_isodiff.parquet", ev_ep1_dir / "sg_perm_isodiff.parquet",
                        alpha=0.0, score_col="iso_gate_delta",
                    )

                oof_rr[arm] = {"w1": rr_w1, "h1": rr_h1, "np500": rr_np}
                bmg = compute_bmg_scalar(
                    w1_rr=rr_w1, h1_rr=rr_h1, np500_rr=rr_np, w1_owners=w1_base.owners, protocol_meta=proto, cfg=bcfg
                )
                sl = _detailed_w1_slices(rr_w1, w1_base.owners)
                fsc = _forensic_slice_scores(rr_w1, f_masks)
                np_st_r = _np500_strata_mrr(rr_np, np_strata)
                base_k = f"{fam_name}__fwd5"
                g_base = (
                    evaluate_board_matched_gate(
                        w1_rr=rr_w1, h1_rr=rr_h1, np500_rr=rr_np,
                        w1_owners=w1_base.owners, h1_owners=h1_base.owners, np500_owners=np_base.owners,
                        swapguard=sg_res, baseline=oof_rr[base_k], protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
                    )
                    if vname != "fwd5"
                    else None
                )
                g_v8 = evaluate_board_matched_gate(
                    w1_rr=rr_w1, h1_rr=rr_h1, np500_rr=rr_np,
                    w1_owners=w1_base.owners, h1_owners=h1_base.owners, np500_owners=np_base.owners,
                    swapguard=sg_res, baseline=oof_rr["v8_release"], protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
                )
                oof_results[arm] = {
                    "bmg": bmg,
                    "h1_mrr": round(float(rr_h1.mean()), 5),
                    "np500_strata": np_st_r,
                    "w1_slices": sl,
                    "w1_forensic": fsc,
                    "swapguard": sg_res,
                    "vs_fwd5": g_base["paired_vs_base"] if g_base else None,
                    "vs_v8": g_v8["paired_vs_base"],
                    "iso_extra": iso_ex,
                }
                d_str = ""
                if g_base is not None:
                    pb = g_base["paired_vs_base"]
                    d_str = (
                        f" | dBMG={pb['bmg']['delta']:+.5f} [{pb['bmg']['ci95'][0]:+.5f},{pb['bmg']['ci95'][1]:+.5f}]"
                        f" dH1={pb['h1']['delta']:+.5f} dNP={pb['np500']['delta']:+.5f}"
                    )
                print(
                    f"  {arm:28s} | BMG={bmg['bmg']:.5f} H1={rr_h1.mean():.5f} NP={np_st_r['all']:.5f} "
                    f"C1={sl['C1']:.5f} C2={sl['C2']:.5f} C3={sl['C3']:.5f} EnvNP={sl.get('envnp', 0):.5f} "
                    f"SG={'PASS' if sg_res['gate_pass'] else 'FAIL'} ({sg_res['perm_mrr']:.4f}/{sg_res['median_rho']:.4f}){d_str}",
                    flush=True,
                )

    full_report = {
        "scores_dir": str(score_dir),
        "standalone": standalone,
        "frozen_dropin": frozen_results,
        "oof_refit": oof_results,
        "wall_s": round(time.monotonic() - t0, 2),
        "usage": scope.report(),
    }
    (out_dir / "forward_v6_eval_report.json").write_text(json.dumps(full_report, indent=2) + "\n")
    print(f"\n[EVALUATE DONE] Report written to {out_dir / 'forward_v6_eval_report.json'} ({full_report['wall_s']}s)", flush=True)


def cmd_diag(args: argparse.Namespace) -> None:
    """Fast GPU diagnostic: T4-parity Triton-DAG FP16 VRAM/speed + epoch curve (`ema_ep6`, `ema_ep9`, `ema_best`)."""
    import casmi.forward.cascade as _cascade

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = compile_cache.pool_size(args.workers)
    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        configure_fp16()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.float16 if device.type == "cuda" else None
    run_dir: Path = args.run_dir.resolve()

    # Force exact Kaggle SM75 T4 serving path (Triton Flash DAG + eager trunk + compiled energy step)
    _orig_flex = _cascade._can_flex_cascade
    _cascade._can_flex_cascade = lambda _dev: False

    try:
        h1_panel = load_h1_panel(DATA)
        h1_slate = pl.read_parquet(check_unsealed(V11_CACHE / "su6m_h1/h1/scored_slate.parquet")).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles"
        )
        h1_q = pl.read_parquet(
            check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        h1_store = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        h1_q2sp = {int(q): [int(s) for s in sp] for q, sp in h1_q.select("qid", "spectra").iter_rows()}

        sg_right, _, _ = load_swapguard_tables(DATA)
        sg_rows_sm = (
            pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/rows.parquet"), columns=["qid", "ik14", "smiles"])
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .unique(["qid", "ik14"])
        )
        sg_keys = pl.read_parquet(check_unsealed(V11_CACHE / "su3m_sg/swapguard/np500_table_k64.parquet")).select(
            pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String)
        )
        sg_df = sg_keys.join(sg_rows_sm, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_q = pl.read_parquet(
            check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"),
            columns=["qid", "spectra"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        np_store = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        sg_q2sp = {int(q): [int(s) for s in sp] for q, sp in sg_q.select("qid", "spectra").iter_rows()}

        km: dict = {}
        h1_truth_df = h1_panel.slots.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), "smiles")
        h1_tmask, km = _build_truth_mask(h1_truth_df, h1_panel.owners, km, workers)
        h1_truth_keys = h1_truth_df.with_columns(pl.Series("is_true", h1_tmask)).select("qid", "ik14", "is_true")
        sg_truth_keys = sg_right.select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("is_true").cast(pl.Boolean))

        def _mrr(keys_df: pl.DataFrame, scores: np.ndarray, truth_df: pl.DataFrame, n_q: int) -> float:
            df = keys_df.select("qid", "ik14").with_columns(pl.Series("sc", scores)).join(truth_df, on=["qid", "ik14"], how="inner")
            s = 0.0
            for part in df.partition_by("qid"):
                y = part["is_true"].to_numpy().astype(bool)
                if not y.any():
                    continue
                v = np.where(np.isfinite(part["sc"].to_numpy()), part["sc"].to_numpy(), -1e18)
                r = int(np.where(y[np.argsort(-v, kind="mergesort")])[0][0]) + 1
                if r <= 25:
                    s += 1.0 / r
            return round(s / float(n_q), 5)

        report: dict = {"t4_parity": {}, "epoch_curve": {}}

        # 1. Exact T4-parity Triton-DAG FP16 VRAM & speed at pair_budget=512k and 256k on H1 (ep12)
        ep12_ckpt = check_unsealed(run_dir / "ema_best.pt")
        ref_h1_path = args.ref_h1
        ref_h1 = pl.read_parquet(ref_h1_path) if (ref_h1_path is not None and ref_h1_path.is_file()) else None
        for pb in (512_000, 256_000):
            t0 = time.monotonic()
            lce_s, stk_s, _, rep = score_forward_v5_tta_live(
                ep12_ckpt, h1_slate.select("qid", "smiles"), h1_q2sp, h1_store, device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=pb,
            )
            entry = {
                "pair_budget": pb,
                "wall_s": round(time.monotonic() - t0, 2),
                "h1_lce_mrr": _mrr(h1_slate, lce_s, h1_truth_keys, len(h1_panel.owners)),
                "h1_stock_mrr": _mrr(h1_slate, stk_s, h1_truth_keys, len(h1_panel.owners)),
                "nan_lce": int(np.isnan(lce_s).sum()),
                "rep": rep,
            }
            if ref_h1 is not None:
                entry["max_abs_diff_vs_flex_lce"] = round(float(np.max(np.abs(lce_s - ref_h1["fwd5_lce_bilat"].to_numpy()))), 6)
                entry["med_abs_diff_vs_flex_lce"] = round(float(np.median(np.abs(lce_s - ref_h1["fwd5_lce_bilat"].to_numpy()))), 6)
            report["t4_parity"][str(pb)] = entry
            print(f"[T4-parity pb={pb}] {json.dumps(entry)}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 2. Epoch curve on H1 & SwapGuard right (ema_ep6, ema_ep9, ema_best) via fast Triton-DAG path
        for ep_name in ("ema_ep6.pt", "ema_ep9.pt", "ema_best.pt"):
            cp = run_dir / ep_name
            if not cp.is_file():
                continue
            lce_h, stk_h, _, rep_h = score_forward_v5_tta_live(
                check_unsealed(cp), h1_slate.select("qid", "smiles"), h1_q2sp, h1_store, device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=256_000,
            )
            lce_s, stk_s, _, rep_s = score_forward_v5_tta_live(
                check_unsealed(cp), sg_df.select("qid", "smiles"), sg_q2sp, np_store, device, amp_dt, workers,
                with_ppm_tta=False, with_latent_ce=True, pair_budget=256_000,
            )
            ep_entry = {
                "h1_stock_mrr": _mrr(h1_slate, stk_h, h1_truth_keys, len(h1_panel.owners)),
                "h1_lce_mrr": _mrr(h1_slate, lce_h, h1_truth_keys, len(h1_panel.owners)),
                "sg_right_stock_mrr": _mrr(sg_df, stk_s, sg_truth_keys, 500),
                "sg_right_lce_mrr": _mrr(sg_df, lce_s, sg_truth_keys, 500),
                "h1_vram_gib": rep_h["peak_vram_gib"],
                "sg_vram_gib": rep_s["peak_vram_gib"],
                "h1_wall_s": rep_h["wall_s"],
                "sg_wall_s": rep_s["wall_s"],
            }
            report["epoch_curve"][ep_name] = ep_entry
            print(f"[Epoch {ep_name}] {json.dumps(ep_entry)}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        (out_dir / "diag_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[DIAG DONE] {out_dir / 'diag_report.json'}", flush=True)
    finally:
        _cascade._can_flex_cascade = _orig_flex


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--ckpt", type=Path, required=True)
    p_sc.add_argument("--out", type=Path, required=True)
    p_sc.add_argument("--workers", type=int, default=4)
    p_sc.add_argument("--force", action="store_true")

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--scores", type=Path, required=True)
    p_ev.add_argument("--out", type=Path, required=True)
    p_ev.add_argument("--workers", type=int, default=4)
    p_ev.add_argument("--n-boot", type=int, default=5000)

    p_dg = sub.add_parser("diag")
    p_dg.add_argument("--run-dir", type=Path, required=True)
    p_dg.add_argument("--out", type=Path, required=True)
    p_dg.add_argument("--ref-h1", type=Path, default=None)
    p_dg.add_argument("--workers", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "score":
        cmd_score(args)
    elif args.cmd == "diag":
        cmd_diag(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
