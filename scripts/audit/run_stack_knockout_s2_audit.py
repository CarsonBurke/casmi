"""Ruthless Stack Knockout, `s2` Feature Dissection, Board-Calibration & Writer Redundancy Audit.

Pure CPU via `scripts/host/cpujob`, ZERO GPU, ZERO sealed H2 access (`check_unsealed`), ZERO NIST,
ZERO edits to production serving code.

Deliverables (`--part d1|d2|d3|d4|all`):
  - d1: Exact Leave-One-Out Stage-B Engine Knockout inside `v13-v8contract` (+ `v14` `C1v4`/`slot_phys_z` parity)
        across W1 (All/EnvNP/EnvNP_DB/C1/C2/C3/C3_np), H1, NP500 (All/Heavy>=500Da/[M+Na]+/0%-CE), SwapGuard,
        plus 5,000-draw paired family-cluster bootstraps, Rank-1 R:H, and exact 2xT4 runtime/VRAM savings.
  - d2: Exact `s2` LightGBM feature-group anatomy (184 features, 5 folds) + cached `w1_autopsy` OOF refits +
        cross-panel (`W1`, `H1`, `NP500`) feature-group ablation closing the `-0.054 NP500` / `-0.033 W1 C2`
        Zero-LightGBM gap using pure clean non-`pc_sids` groups in BOTH LightGBM and Zero-LightGBM neural
        (Linear ListNet & 2-Layer Residual MLP ListNet) models.
  - d3: Historical Panel-vs-Board Calibration Audit (`v2` through `v12-Grand`) with Spearman/Pearson/Kendall
        and Leave-One-Out linear fit MAE/RMSE across all scored Kaggle Public LB submissions.
  - d4: Writer-Source Unique-Truth & Redundancy Audit (`IsoRefine v2`, `SpecGen v4`, `Modular NP v2`, `GC v4`
        `gc_serve_v4_unified`) on `W1 C3/np` and `z_np` (`v4clean` and `masked`), including exact 4-way Venn
        matrix, `2xT4` compute costs, and RDKit molecular edit anatomy of non-GC unique hits.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

_WT_ROOT = Path(__file__).resolve().parents[2]
_MAIN_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))
if str(_MAIN_ROOT) not in sys.path:
    sys.path.append(str(_MAIN_ROOT))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from scipy.stats import kendalltau, pearsonr, spearmanr  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import (  # noqa: E402
    BoardGateConfig,
    compute_bmg_scalar,
    load_w1_protocol_meta,
)
from casmi.v8_unify.decision import (  # noqa: E402
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    load_bundle,
    make_family_folds,
    save_artifact,
    score_bundle,
)
from casmi.v8_unify.displacement import (  # noqa: E402
    Top25DisplacementConfig,
    apply_top25_displacement_policy,
)
from casmi.v8_unify.pass2_clean import anchor_pass2_pure_physics  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    EnginePlugin,
    eval_issued_rr,
    evaluate_swapguard,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    V8_E0_DIR,
    _build_truth_mask,
    _load_np500_strata,
    _v8_e0_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _splice_e2e_stepped,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _forensic_slice_scores,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    V8_PI_FEATURES,
    _attach_fwd_lce_col,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r3 import _avg_bundle_r3  # noqa: E402

DATA = check_unsealed(_MAIN_ROOT / "data")
OUT_DIR = DATA / "tmp/stack_knockout_s2_audit_20261205"

_MONO_MASS: dict[str, float] = {
    "H": 1.007825032,
    "C": 12.0,
    "N": 14.003074005,
    "O": 15.994914620,
    "F": 18.998403163,
    "P": 30.973761998,
    "S": 31.972071174,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "I": 126.9044719,
    "Si": 27.976926535,
    "B": 11.00930536,
    "Se": 79.9165218,
    "Na": 22.989769282,
    "K": 38.963706486,
}
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _formula_exact_mass(formula: str | None) -> float:
    if not formula:
        return 0.0
    tot = 0.0
    for elem, cnt in _FORMULA_RE.findall(str(formula)):
        tot += _MONO_MASS.get(elem, 0.0) * (int(cnt) if cnt else 1)
    return tot


def _rank1_rh(base_rr: np.ndarray, cand_rr: np.ndarray) -> dict[str, int]:
    """Count Rank-1 rescues (base < 1, cand == 1) and harms (base == 1, cand < 1)."""
    b1 = np.asarray(base_rr, dtype=np.float64) >= 0.999999
    c1 = np.asarray(cand_rr, dtype=np.float64) >= 0.999999
    return {
        "r1_rescues": int((~b1 & c1).sum()),
        "r1_harms": int((b1 & ~c1).sum()),
        "rr_rescues": int((cand_rr > base_rr + 1e-9).sum()),
        "rr_harms": int((cand_rr < base_rr - 1e-9).sum()),
    }


def _np500_full_strata(rr: np.ndarray, np_strata: dict[str, np.ndarray], heavy_mask: np.ndarray) -> dict[str, float]:
    return {
        "all": round(float(rr.mean()), 5),
        "heavy_500": round(float(rr[heavy_mask].mean()), 5),
        "has_na": round(float(rr[np_strata["has_na"]].mean()), 5),
        "has_neg": round(float(rr[np_strata["has_negative"]].mean()), 5),
        "ce_absent": round(float(rr[np_strata["ce_absent"]].mean()), 5),
        "ce_present": round(float(rr[np_strata["ce_present"]].mean()), 5),
    }


# Measured per-engine 2xT4 Stage-B FP16 runtime (min / 400q, post-MakeFast v3) & peak FP16 VRAM (GiB)
# Grounded in docs/experiments/2026-12-04_speed_make-fast-v3-stageb.md, 2026-12-04_v13_v8contract-cleanlib.md,
# 2026-12-04_forward-v6_libopen2-zeroce.md, 2026-11-29_v8-release_v1.md.
STAGEB_ENGINE_COSTS_400Q: dict[str, dict[str, float]] = {
    "e2e_v10": {"min_400q": 5.5, "vram_gib": 1.80, "ckpt_mb": 62.2},
    "e2e_v2": {"min_400q": 4.5, "vram_gib": 2.40, "ckpt_mb": 63.0},
    "tc_v7b": {"min_400q": 1.8, "vram_gib": 1.37, "ckpt_mb": 120.5},
    "tc_v3": {"min_400q": 2.0, "vram_gib": 1.45, "ckpt_mb": 127.0},
    "fwd45": {"min_400q": 4.2, "vram_gib": 1.69, "ckpt_mb": 30.0},
    "fwd5": {"min_400q": 2.5, "vram_gib": 1.50, "ckpt_mb": 38.0},
    "fwd6b": {"min_400q": 1.0, "vram_gib": 1.36, "ckpt_mb": 38.0},
    "specuni_v29": {"min_400q": 3.5, "vram_gib": 2.57, "ckpt_mb": 95.0},
}


@dataclass(frozen=True)
class KnockoutSpec:
    name: str
    desc: str
    engine_cols: tuple[str, ...]
    weights: tuple[float, ...]
    drop_cols: tuple[str, ...]
    active_engines: tuple[str, ...]
    use_e2e_p_absent: bool = True
    refit_arm2_no_pabs: bool = False
    check_v14: bool = False


def _renorm(ws: tuple[float, ...]) -> tuple[float, ...]:
    s = sum(ws)
    return tuple(float(w / s) for w in ws)


def _strip_cols(df: pl.DataFrame, drop_cols: tuple[str, ...]) -> pl.DataFrame:
    present = [c for c in drop_cols if c in df.columns]
    return df.drop(present) if present else df


def run_d1_stageb_knockout(out_dir: Path, *, workers: int = 4, n_boot: int = 5000) -> dict[str, Any]:
    """Deliverable 1: Exact Leave-One-Out & Slim Combined Stage-B Engine Knockout."""
    print("\n=== DELIVERABLE 1: Exact Leave-One-Out Stage-B Engine Knockout ===", flush=True)
    t0 = time.monotonic()
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    lib_keys = set(
        pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"]
        .drop_nulls()
        .to_list()
    )
    w1_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
    h1_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
    np_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
    for _p in (w1_p, h1_p, np_p):
        drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
        if drop_v8:
            _p.slots = _p.slots.drop(drop_v8)
    np_strata = _load_np500_strata(np_p.owners)
    np_ans = pl.read_parquet(check_unsealed(DATA / "bench/np-series/input-v1/answers.parquet"))
    np_q_mass = {int(q): _formula_exact_mass(f) for q, f in np_ans.select("qid", "formula").iter_rows()}
    np_heavy_mask = np.array([np_q_mass.get(int(q), 0.0) >= 500.0 for q in np_p.owners["qid"].to_list()], dtype=bool)
    print(f"  NP500 Heavy (>=500Da): {int(np_heavy_mask.sum())}/{len(np_heavy_mask)}", flush=True)

    km: dict[str, str] = {}
    f_masks, km = _compute_forensic_masks(w1_p.owners, w1_p.slots, lib_keys, km, workers)
    w1_truth, km = _build_truth_mask(w1_p.slots, w1_p.owners, km, workers=workers)
    w1_folds = make_family_folds(w1_p.owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_p.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_p.slots["qid"].to_list()], dtype=np.int32)
    w1_fams = w1_p.owners["family"].to_numpy()
    h1_fams = h1_p.owners["family"].to_numpy()
    np_fams = np_p.owners["family"].to_numpy()

    v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
    v8_arm2_clean = replace(v8_bundle.arm2_cross_channel, e2e_only_p_absent=True)
    v8_pi_no_pabs = tuple(f for f in V8_PI_FEATURES if f != "e2e_p_absent_c")

    ev_ep1 = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
    w1_sl = _attach_extra_upgraded(
        w1_p.slots,
        e2ev2_path=V11_CACHE / "e2ev2_w1_k96.parquet",
        e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet",
        tcv3_path=V11_CACHE / "tcv3_w1_k96.parquet",
        fwd5_path=V12_CACHE / "fwd5_lce_w1_k96.parquet",
        fwd6_path=FWD6B_DIR / "fwd6_lce_w1_k96.parquet",
        iso_path=ev_ep1 / "w1_isodiff.parquet",
    )
    h1_sl = _attach_extra_upgraded(
        h1_p.slots,
        e2ev2_path=V11_CACHE / "e2ev2_h1.parquet",
        e2ev2_step_path=None,
        tcv3_path=V11_CACHE / "tcv3_h1.parquet",
        fwd5_path=V12_CACHE / "fwd5_lce_h1.parquet",
        fwd6_path=FWD6B_DIR / "fwd6_lce_h1.parquet",
        iso_path=ev_ep1 / "h1_isodiff.parquet",
    )
    np_sl = _attach_extra_upgraded(
        np_p.slots,
        e2ev2_path=V11_CACHE / "e2ev2_np500.parquet",
        e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet",
        tcv3_path=V11_CACHE / "tcv3_np500.parquet",
        fwd5_path=V12_CACHE / "fwd5_lce_np500.parquet",
        fwd6_path=FWD6B_DIR / "fwd6_lce_np500.parquet",
        iso_path=ev_ep1 / "np500_isodiff.parquet",
    )

    stage_b_cols = [
        "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
        "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
        "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
        "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
        "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
    ]
    w1_u64 = _mask_scores_to_union64(w1_sl, stage_b_cols)
    h1_u64 = _mask_scores_to_union64(h1_sl, stage_b_cols)
    np_u64 = _mask_scores_to_union64(np_sl, stage_b_cols)

    # Load SwapGuard tables identically to select_v13_v8contract_champion.py
    e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
    e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
    sg_r, sg_p, sg_q = load_swapguard_tables(
        DATA,
        extra_right_plugins=[
            EnginePlugin("fwd40_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/np500-table.parquet",), {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"}, replace_existing=True),
            EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
            EnginePlugin("e2e_tta", (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table-k64.parquet",), {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock"}, replace_existing=True),
            EnginePlugin("tc_tta", (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/np500-table-k64.parquet",), {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"}, replace_existing=True),
            EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_v2_score", "score_fast": "e2e_v2_score"}, replace_existing=True),
            EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag"}, replace_existing=True),
        ],
        extra_perm_plugins=[
            EnginePlugin("fwd40_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/np500-table_perm.parquet",), {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"}, replace_existing=True),
            EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
            EnginePlugin("e2e_tta", (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/np500-table_perm-k64.parquet",), {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock"}, replace_existing=True),
            EnginePlugin("tc_tta", (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/np500-table_perm-k64.parquet",), {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"}, replace_existing=True),
            EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_v2_score", "score_fast": "e2e_v2_score"}, replace_existing=True),
            EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag"}, replace_existing=True),
        ],
    )
    sg_r, _ = _splice_e2e_stepped(sg_r, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_right.parquet", target_col="e2e_v2_score")
    sg_p, _ = _splice_e2e_stepped(sg_p, DEFAULT_STEPPED_DIR / "e2ev2_step_sg_perm.parquet", target_col="e2e_v2_score")
    sg_r = _attach_fwd_lce_col(sg_r, V12_CACHE / "fwd5_lce_sg_right.parquet", dst_prefix="fwd5")
    sg_p = _attach_fwd_lce_col(sg_p, V12_CACHE / "fwd5_lce_sg_perm.parquet", dst_prefix="fwd5")
    sg_r = _attach_fwd_lce_col(sg_r, FWD6B_DIR / "fwd6_lce_sg_right.parquet", dst_prefix="fwd6")
    sg_p = _attach_fwd_lce_col(sg_p, FWD6B_DIR / "fwd6_lce_sg_perm.parquet", dst_prefix="fwd6")
    for c in ("fwd44_ll",):
        if c in sg_r.columns:
            sg_r = sg_r.drop(c)
        if c in sg_p.columns:
            sg_p = sg_p.drop(c)

    # Load v14 C1v4 open2 displacement policy & scores for fresh slot_phys_z parity check (serve_v8_on_v7fix.py:1855)
    v14_raw = json.loads(check_unsealed(_WT_ROOT / "configs/v14_specworld_clean_issuer_bundle.json").read_text())
    v14_policy_c1 = Top25DisplacementConfig.from_dict(v14_raw["displacement_policy"])
    v14_policy_c1 = replace(v14_policy_c1, pass2_enabled=False)
    c1_dir = DATA / "tmp/c1_bag_graph_v4_20261205"
    c1_w1 = pl.read_parquet(check_unsealed(c1_dir / "w1_open2_xpol_v4_c1_scores.parquet"))
    c1_h1 = pl.read_parquet(check_unsealed(c1_dir / "h1_open2_v4_c1_scores.parquet"))
    c1_np = pl.read_parquet(check_unsealed(c1_dir / "np500_open2_v4_c1_scores.parquet"))

    base_engines = ("e2e_v10", "e2e_v2", "tc_v7b", "tc_v3", "fwd45", "fwd5", "fwd6b")
    base_min_400q = sum(STAGEB_ENGINE_COSTS_400Q[e]["min_400q"] for e in base_engines)
    base_peak_vram = max(STAGEB_ENGINE_COSTS_400Q[e]["vram_gib"] for e in base_engines)

    drop_e2ev2 = ("e2e_v2_score",)
    drop_e2ev10_rank = ("e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_ll", "e2e_r_iso", "e2e_norag")
    drop_e2e_pabs = ("e2e_p_absent",)
    drop_fwd45 = ("fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll", "fwd45_expl")
    drop_fwd6b = ("fwd6_lce_bilat", "fwd6_stock_bilat", "fwd6_bilat", "fwd6_ll", "fwd6_eff")
    drop_fwd5 = ("fwd5_lce_bilat", "fwd5_stock_bilat", "fwd5_bilat", "fwd5_ll", "fwd5_eff")
    drop_tcv3 = ("tc_v3_norag", "tc_v3_rag", "tc_v3_rag_eff")
    drop_tcv7b = ("tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_norag", "tc_bi")
    drop_su = ("specuni_rag", "specuni_norag", "specuni_fwd", "specuni_eff", "su29_norag", "su29_fwd")

    specs: list[KnockoutSpec] = [
        KnockoutSpec(
            name="baseline_v13_v8contract",
            desc="Exact v13-v8contract baseline (full5_22_18_12_8_40_v8arm2, ZeroSU)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=(),
            active_engines=base_engines,
            check_v14=True,
        ),
        KnockoutSpec(
            name="verify_no_specuni_v29",
            desc="Strip all SpecUni columns (verify exact 0.00000 invariance in v13)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=drop_su,
            active_engines=base_engines,
        ),
        KnockoutSpec(
            name="ko_e2e_v2",
            desc="- E2E-v2 stepped-CE rank score (keep legacy E2E-v10.2 & e2e_p_absent)",
            engine_cols=("e2e_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=_renorm((0.22, 0.12, 0.08, 0.40)),
            drop_cols=drop_e2ev2,
            active_engines=("e2e_v10", "tc_v7b", "tc_v3", "fwd45", "fwd5", "fwd6b"),
            check_v14=True,
        ),
        KnockoutSpec(
            name="ko_e2e_p_absent_frozen",
            desc="- legacy e2e_p_absent ONLY (frozen v8 Arm2 zero-centered; keep all rank engines)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=drop_e2e_pabs,
            active_engines=base_engines,
            use_e2e_p_absent=False,
        ),
        KnockoutSpec(
            name="ko_e2e_p_absent_refit",
            desc="- legacy e2e_p_absent ONLY (5-fold OOF refit Arm2 w/o e2e_p_absent)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=drop_e2e_pabs,
            active_engines=base_engines,
            use_e2e_p_absent=False,
            refit_arm2_no_pabs=True,
        ),
        KnockoutSpec(
            name="ko_e2e_v10_rank_only",
            desc="- legacy E2E-v10.2 rank score (keep e2e_p_absent)",
            engine_cols=("e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=_renorm((0.18, 0.12, 0.08, 0.40)),
            drop_cols=drop_e2ev10_rank,
            active_engines=("e2e_v2", "tc_v7b", "tc_v3", "fwd45", "fwd5", "fwd6b"),
        ),
        KnockoutSpec(
            name="ko_e2e_v10_full",
            desc="- legacy E2E-v10.2 FULL (rank score AND e2e_p_absent)",
            engine_cols=("e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=_renorm((0.18, 0.12, 0.08, 0.40)),
            drop_cols=drop_e2ev10_rank + drop_e2e_pabs,
            active_engines=("e2e_v2", "tc_v7b", "tc_v3", "fwd45", "fwd5", "fwd6b"),
            use_e2e_p_absent=False,
        ),
        KnockoutSpec(
            name="ko_fwd45",
            desc="- Forward-v4.5 (fwd_v13_family becomes pure 50/50 Fwd5+Fwd6b)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=drop_fwd45,
            active_engines=("e2e_v10", "e2e_v2", "tc_v7b", "tc_v3", "fwd5", "fwd6b"),
            check_v14=True,
        ),
        KnockoutSpec(
            name="ko_tcv3",
            desc="- TreeCross-v3 NoRAG",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
            weights=_renorm((0.22, 0.18, 0.12, 0.40)),
            drop_cols=drop_tcv3,
            active_engines=("e2e_v10", "e2e_v2", "tc_v7b", "fwd45", "fwd5", "fwd6b"),
            check_v14=True,
        ),
        KnockoutSpec(
            name="ko_tcv7b",
            desc="- TreeCross-v7b TTA",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_v3_norag", "fwd_v13_family"),
            weights=_renorm((0.22, 0.18, 0.08, 0.40)),
            drop_cols=drop_tcv7b,
            active_engines=("e2e_v10", "e2e_v2", "tc_v3", "fwd45", "fwd5", "fwd6b"),
        ),
        KnockoutSpec(
            name="ko_fwd6b",
            desc="- Forward-v6b (fwd_v11_family = 0.65 Fwd5 + 0.35 Fwd4.5)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v11_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=drop_fwd6b,
            active_engines=("e2e_v10", "e2e_v2", "tc_v7b", "tc_v3", "fwd45", "fwd5"),
            check_v14=True,
        ),
        KnockoutSpec(
            name="ko_fwd5",
            desc="- Forward-v5 (fwd_v13_family = 0.481 Fwd6b + 0.519 Fwd4.5)",
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            drop_cols=drop_fwd5,
            active_engines=("e2e_v10", "e2e_v2", "tc_v7b", "tc_v3", "fwd45", "fwd6b"),
            check_v14=True,
        ),
        # Combined slim stacks
        KnockoutSpec(
            name="slim_fwd5_fwd6b_only_nopabs",
            desc="SLIM: Fwd5 + Fwd6b ONLY (drop Fwd4.5, E2E-v10.2+pabs, E2E-v2, TC-v7b, TC-v3)",
            engine_cols=("fwd_v13_family",),
            weights=(1.0,),
            drop_cols=drop_fwd45 + drop_e2ev10_rank + drop_e2e_pabs + drop_e2ev2 + drop_tcv7b + drop_tcv3,
            active_engines=("fwd5", "fwd6b"),
            use_e2e_p_absent=False,
            check_v14=True,
        ),
        KnockoutSpec(
            name="slim_fwd5_fwd6b_e2ev2_only",
            desc="SLIM: Fwd5 + Fwd6b + E2E-v2 ONLY (drop Fwd4.5, E2E-v10.2+pabs, TC-v7b, TC-v3)",
            engine_cols=("e2e_v2_score", "fwd_v13_family"),
            weights=(0.35, 0.65),
            drop_cols=drop_fwd45 + drop_e2ev10_rank + drop_e2e_pabs + drop_tcv7b + drop_tcv3,
            active_engines=("fwd5", "fwd6b", "e2e_v2"),
            use_e2e_p_absent=False,
            check_v14=True,
        ),
        KnockoutSpec(
            name="slim_fwd5_fwd6b_tcv3_only",
            desc="SLIM: Fwd5 + Fwd6b + TC-v3 ONLY (drop Fwd4.5, E2E-v10.2+pabs, E2E-v2, TC-v7b)",
            engine_cols=("tc_v3_norag", "fwd_v13_family"),
            weights=(0.25, 0.75),
            drop_cols=drop_fwd45 + drop_e2ev10_rank + drop_e2e_pabs + drop_e2ev2 + drop_tcv7b,
            active_engines=("fwd5", "fwd6b", "tc_v3"),
            use_e2e_p_absent=False,
        ),
        KnockoutSpec(
            name="slim_modern4_fwd5_fwd6b_e2ev2_tcv3",
            desc="SLIM MODERN-4: Fwd5 + Fwd6b + E2E-v2 + TC-v3 (ZERO legacy v7/v8 Stage-B!)",
            engine_cols=("e2e_v2_score", "tc_v3_norag", "fwd_v13_family"),
            weights=(0.30, 0.15, 0.55),
            drop_cols=drop_fwd45 + drop_e2ev10_rank + drop_e2e_pabs + drop_tcv7b,
            active_engines=("fwd5", "fwd6b", "e2e_v2", "tc_v3"),
            use_e2e_p_absent=False,
        ),
        KnockoutSpec(
            name="slim_fwd5_fwd6b_legacy_e2e_tc",
            desc="SLIM: Fwd5 + Fwd6b + E2E-v10.2 + TC-v7b (drop Fwd4.5 + E2E-v2 + TC-v3)",
            engine_cols=("e2e_score", "tc_rag", "fwd_v13_family"),
            weights=(0.30, 0.18, 0.52),
            drop_cols=drop_fwd45 + drop_e2ev2 + drop_tcv3,
            active_engines=("fwd5", "fwd6b", "e2e_v10", "tc_v7b"),
        ),
        KnockoutSpec(
            name="slim_all3_fwd_only",
            desc="SLIM: Fwd5 + Fwd6b + Fwd4.5 ONLY (drop ALL E2E & TC)",
            engine_cols=("fwd_v13_family",),
            weights=(1.0,),
            drop_cols=drop_e2ev10_rank + drop_e2e_pabs + drop_e2ev2 + drop_tcv7b + drop_tcv3,
            active_engines=("fwd5", "fwd6b", "fwd45"),
            use_e2e_p_absent=False,
        ),
    ]

    def _w1_slices(rr: np.ndarray) -> dict[str, float]:
        sl = _detailed_w1_slices(rr, w1_p.owners)
        fsc = _forensic_slice_scores(rr, f_masks)
        return {
            "all": sl["all"],
            "envnp": sl["envnp"],
            "envnp_db": sl["envnp_db"],
            "C1": sl["C1"],
            "C2": sl["C2"],
            "C3": sl["C3"],
            "C3_np": sl["C3_np"],
            "C3_lib": fsc["c3_top_mem_in_lib"],
        }

    np_pool_m = w1_p.owners["pool"].to_numpy() == "np"
    c1_m = w1_p.owners["cls"].to_numpy() == "C1"
    c2_m = w1_p.owners["cls"].to_numpy() == "C2"
    c3_m = w1_p.owners["cls"].to_numpy() == "C3"

    results: dict[str, Any] = {}
    base_rr: dict[str, np.ndarray] = {}
    base_v14_rr: dict[str, np.ndarray] = {}

    for spec in specs:
        ta = time.monotonic()
        w1_cur = _strip_cols(w1_u64, spec.drop_cols)
        h1_cur = _strip_cols(h1_u64, spec.drop_cols)
        np_cur = _strip_cols(np_u64, spec.drop_cols)
        sgr_cur = _strip_cols(sg_r, spec.drop_cols)
        sgp_cur = _strip_cols(sg_p, spec.drop_cols)

        oof_sc = np.full(w1_cur.height, np.nan, dtype=np.float64)
        oof_umem = np.full(w1_cur.height, np.nan, dtype=np.float64)
        fold_phys: list[PurePhysicsModel] = []
        fold_a1: list[Arm1WithinFormulaModel] = []
        fold_a2: list[Arm2CrossChannelInterleave] = []
        for f in range(5):
            tr_r = (row_folds != f) & (row_folds >= 0)
            va_r = row_folds == f
            tr_ow = w1_p.owners.filter(pl.Series(w1_folds != f))
            tr_sl = w1_cur.filter(pl.Series(tr_r))
            va_sl = w1_cur.filter(pl.Series(va_r))
            pm = PurePhysicsModel(
                engine_cols=spec.engine_cols,
                weights=spec.weights,
                alpha_bilat=1.0,
                w_su_inv_ortho=0.0,
                align_partial_coverage=True,
            )
            fold_phys.append(pm)
            a1 = Arm1WithinFormulaModel.fit(
                tr_sl,
                w1_truth[tr_r],
                tr_ow,
                physics_model=pm,
                slotfill_weights=sf_w,
                extra_plugin_cols=(),
                l2=0.05,
                l2_gate=0.10,
                hyp_l2=0.03,
                use_class_weights=True,
                fit_hyp_upgrade=True,
                cross_formula_member=False,
                additive_phys=True,
                centered_hyp_phys=True,
                score_written_hyp_phys=False,
                null_safe_f0=False,
                fit_hyp_fh=False,
            )
            fold_a1.append(a1)
            if spec.refit_arm2_no_pabs:
                tr_mod, tr_1b, tr_m, _ = a1.apply_to_slots(
                    tr_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                )
                a2 = Arm2CrossChannelInterleave.fit(
                    tr_mod,
                    tr_1b,
                    tr_m,
                    w1_truth[tr_r],
                    tr_ow,
                    c3_absence_damping=1.05,
                    pi_feature_names=v8_pi_no_pabs,
                    e2e_only_p_absent=True,
                )
            else:
                a2 = v8_arm2_clean
            fold_a2.append(a2)
            va_mod, va_1b, va_m, _ = a1.apply_to_slots(
                va_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
            )
            va_mod_a2 = va_mod if spec.use_e2e_p_absent else (
                va_mod.drop("e2e_p_absent") if "e2e_p_absent" in va_mod.columns else va_mod
            )
            va_sc, _ = a2.score(va_mod_a2, va_1b, va_m)
            oof_sc[va_r] = va_sc
            oof_umem[va_r] = va_m

        bundle = _avg_bundle_r3(fold_phys, fold_a1, fold_a2, version=f"audit-{spec.name}")
        top_w1, km = issue_top25_from_scores(w1_cur, oof_sc, km, workers=workers)
        rr_w1, _, km = eval_issued_rr(top_w1, w1_p.owners, km, workers=workers)

        sc_h1, diag_h1 = score_bundle(h1_cur, bundle, sf_w, arm="arm2")
        sc_np, diag_np = score_bundle(np_cur, bundle, sf_w, arm="arm2")
        top_h1, km = issue_top25_from_scores(h1_cur, sc_h1, km, workers=workers)
        top_np, km = issue_top25_from_scores(np_cur, sc_np, km, workers=workers)
        rr_h1, _, km = eval_issued_rr(top_h1, h1_p.owners, km, workers=workers)
        rr_np, _, km = eval_issued_rr(top_np, np_p.owners, km, workers=workers)

        w1_sl_res = _w1_slices(rr_w1)
        np_st_res = _np500_full_strata(rr_np, np_strata, np_heavy_mask)
        bmg = compute_bmg_scalar(
            w1_rr=rr_w1, w1_owners=w1_p.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
        )["bmg"]
        sg = evaluate_swapguard(
            sgr_cur, sgp_cur, sg_q, bundle.pure_physics.score(sgr_cur), bundle.pure_physics.score(sgp_cur)
        )
        sg_clean = {
            "right_mrr": round(float(sg["right_mrr"]), 5),
            "perm_mrr": round(float(sg["perm_mrr"]), 5),
            "median_rho": round(float(sg["median_rho"]), 5),
            "passed": bool(sg["passed"]),
        }

        if spec.name == "baseline_v13_v8contract":
            base_rr = {"w1": rr_w1.copy(), "h1": rr_h1.copy(), "np": rr_np.copy(), "bmg": float(bmg)}

        # Paired bootstraps & Rank-1 rescues:harms vs v13 baseline
        def _pair(b_arr: np.ndarray, c_arr: np.ndarray, fams: np.ndarray) -> dict[str, Any]:
            boot = paired_family_bootstrap(b_arr, c_arr, fams, draws=n_boot)
            rh = _rank1_rh(b_arr, c_arr)
            return {
                "delta": round(float(c_arr.mean() - b_arr.mean()), 5),
                "ci95": [round(float(boot["ci95"][0]), 5), round(float(boot["ci95"][1]), 5)],
                "sig": bool(boot["ci95"][0] > 0.0 or boot["ci95"][1] < 0.0),
                **rh,
            }

        paired = {
            "bmg_delta": round(float(bmg - base_rr["bmg"]), 5),
            "w1_all": _pair(base_rr["w1"], rr_w1, w1_fams),
            "w1_envnp": _pair(base_rr["w1"][np_pool_m], rr_w1[np_pool_m], w1_fams[np_pool_m]),
            "w1_C1": _pair(base_rr["w1"][c1_m], rr_w1[c1_m], w1_fams[c1_m]),
            "w1_C2": _pair(base_rr["w1"][c2_m], rr_w1[c2_m], w1_fams[c2_m]),
            "w1_C3": _pair(base_rr["w1"][c3_m], rr_w1[c3_m], w1_fams[c3_m]),
            "h1": _pair(base_rr["h1"], rr_h1, h1_fams),
            "np500": _pair(base_rr["np"], rr_np, np_fams),
            "np500_heavy500": _pair(base_rr["np"][np_heavy_mask], rr_np[np_heavy_mask], np_fams[np_heavy_mask]),
            "np500_na": _pair(base_rr["np"][np_strata["has_na"]], rr_np[np_strata["has_na"]], np_fams[np_strata["has_na"]]),
            "np500_ce0": _pair(base_rr["np"][np_strata["ce_absent"]], rr_np[np_strata["ce_absent"]], np_fams[np_strata["ce_absent"]]),
        }

        # v14 fresh incumbent anchor `slot_phys_z` + C1v4 displacement parity check (serve_v8_on_v7fix.py:1855)
        v14_check: dict[str, Any] | None = None
        if spec.check_v14:
            v14_res: dict[str, Any] = {}
            for pname, p_sl, p_sc, p_c1, p_ow in (
                ("w1", w1_cur, oof_sc, c1_w1, w1_p.owners),
                ("h1", h1_cur, sc_h1, c1_h1, h1_p.owners),
                ("np", np_cur, sc_np, c1_np, np_p.owners),
            ):
                db_sub = p_sl.filter(pl.col("member").fill_null(False))
                if any(c in p_sl.columns for c in ("fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll", "su29_norag")):
                    _, slots_anc = anchor_pass2_pure_physics(db_sub, p_sl)
                    p_phys = slots_anc["p2_phys_score"].to_numpy()
                else:
                    slots_anc = None
                    p_phys = bundle.pure_physics.score(p_sl)
                sl_out, sc_out, km, _ = apply_top25_displacement_policy(
                    p_sl,
                    p_sc,
                    v14_policy_c1,
                    c1_df=p_c1,
                    pass2_cands=None,
                    phys_scores=p_phys,
                    slot_phys_z=slots_anc,
                    key_map=km,
                    workers=workers,
                )
                top_v14, km = issue_top25_from_scores(sl_out, sc_out, km, workers=workers)
                rr_v14, _, km = eval_issued_rr(top_v14, p_ow, km, workers=workers)
                if spec.name == "baseline_v13_v8contract":
                    base_v14_rr[pname] = rr_v14.copy()
                v14_res[pname] = {
                    "mrr": round(float(rr_v14.mean()), 5),
                    "delta_vs_v14_base": round(float(rr_v14.mean() - base_v14_rr[pname].mean()), 5),
                }
            v14_check = v14_res

        cur_min_400q = sum(STAGEB_ENGINE_COSTS_400Q[e]["min_400q"] for e in spec.active_engines)
        cur_peak_vram = max(STAGEB_ENGINE_COSTS_400Q[e]["vram_gib"] for e in spec.active_engines)
        saved_min_400q = round(base_min_400q - cur_min_400q, 2)
        saved_vram = round(base_peak_vram - cur_peak_vram, 2)

        rec = {
            "name": spec.name,
            "desc": spec.desc,
            "wall_s": round(time.monotonic() - ta, 2),
            "active_engines": list(spec.active_engines),
            "est_2xt4_min_400q": round(cur_min_400q, 2),
            "saved_2xt4_min_400q": saved_min_400q,
            "saved_2xt4_min_2000q": round(saved_min_400q * 5.0, 1),
            "est_peak_vram_gib": round(cur_peak_vram, 2),
            "saved_vram_gib": saved_vram,
            "bmg": round(float(bmg), 5),
            "w1": w1_sl_res,
            "h1": round(float(rr_h1.mean()), 5),
            "np500": np_st_res,
            "swapguard": sg_clean,
            "paired_vs_v13": paired,
            "v14_c1_slotphys_check": v14_check,
        }
        results[spec.name] = rec
        print(
            f"  [{spec.name:34s}] BMG={rec['bmg']:.5f} ({paired['bmg_delta']:+.5f}) | "
            f"W1={w1_sl_res['all']:.5f} ({paired['w1_all']['delta']:+.5f}) "
            f"EnvNP={w1_sl_res['envnp']:.5f} ({paired['w1_envnp']['delta']:+.5f}) "
            f"C2={w1_sl_res['C2']:.5f} ({paired['w1_C2']['delta']:+.5f}) | "
            f"H1={rec['h1']:.5f} ({paired['h1']['delta']:+.5f}) | "
            f"NP={np_st_res['all']:.5f} ({paired['np500']['delta']:+.5f}, "
            f"H500={paired['np500_heavy500']['delta']:+.5f}, Na={paired['np500_na']['delta']:+.5f}, CE0={paired['np500_ce0']['delta']:+.5f}) | "
            f"SG={sg_clean['right_mrr']:.5f}/{sg_clean['perm_mrr']:.5f}/{sg_clean['median_rho']:.5f} {'PASS' if sg_clean['passed'] else 'FAIL'} | "
            f"save={saved_min_400q:.1f}m/400q",
            flush=True,
        )
        gc.collect()

    payload = {
        "wall_s": round(time.monotonic() - t0, 2),
        "baseline_engines": list(base_engines),
        "baseline_est_2xt4_min_400q": round(base_min_400q, 2),
        "baseline_est_peak_vram_gib": round(base_peak_vram, 2),
        "arms": results,
    }
    save_artifact(out_dir / "d1_stageb_knockout.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Deliverable 2: s2 Feature-Group Dissection & Closing the Zero-LGBM Gap
# ---------------------------------------------------------------------------

def _classify_s2_feature(name: str) -> str:
    """Classify every production s2 LightGBM feature into one of 6 clean groups."""
    if "pc_sids" in name or "prior_sid" in name:
        return "A0_pc_sids"
    if any(
        name.startswith(p)
        for p in (
            "prior", "log_pc_", "log_coconut_", "log_lotus_", "np_likeness",
            "in_pubchem", "in_coconut", "in_lotus", "pathway_", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas",
        )
    ):
        return "A1_non_pcsids_prior"
    if any(name.startswith(p) for p in ("anb_", "ana_", "tana_", "lib_sim_", "lib_frag_", "in_library")):
        return "B_analog_library"
    if any(name.startswith(p) for p in ("inv_", "xe_", "joint_", "omni_")):
        return "C_stage1_neural"
    if any(name.startswith(p) for p in ("fwd_", "comb_readout")):
        return "D_forward_physics"
    if any(name.startswith(p) for p in ("ppm", "abs_ppm", "query_mass", "n_cands", "n_formulas", "formula_", "spec_")):
        return "E_formula_mass_spec"
    if any(name.startswith(p) for p in ("generated", "guided", "n_routes", "edit_kind", "log_seed_", "seed_np_")):
        return "F_edit_route_source"
    return "OTHER"


class _ResMLPListNet(nn.Module):
    """Clean 100% Zero-LightGBM 2-layer Residual MLP ListNet scorer."""

    def __init__(self, in_dim: int, hidden: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.lin_skip = nn.Linear(in_dim, 1)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.in_norm(x)
        h = torch.nn.functional.silu(self.norm1(self.fc1(xn)))
        h = self.drop(h)
        h = h + torch.nn.functional.silu(self.norm2(self.fc2(h)))
        h = self.drop(h)
        return (self.lin_skip(xn) + self.out(h)).squeeze(-1)


def _group_listnet_loss(
    scores: torch.Tensor,
    y: torch.Tensor,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
    group_weights: np.ndarray,
) -> torch.Tensor:
    """Vectorized per-query Plackett-Luce / softmax cross-entropy loss over exact query bags."""
    # Bucket queries via pad-free index_reduce / loop over vectorized chunks for exactness
    losses = []
    tot_w = 0.0
    for s, e, w in zip(group_starts, group_ends, group_weights, strict=True):
        sc = scores[s:e]
        yy = y[s:e]
        if yy.sum() <= 0:
            continue
        p_t = yy / yy.sum()
        log_p = torch.log_softmax(sc, dim=0)
        losses.append(-(p_t * log_p).sum() * float(w))
        tot_w += float(w)
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).sum() / max(tot_w, 1e-8)


def _fit_predict_neural_listnet(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    q_tr: np.ndarray,
    w_tr: np.ndarray,
    x_eval_list: list[np.ndarray],
    *,
    mode: str = "mlp",
    epochs: int = 18,
    lr: float = 3e-3,
    wd: float = 2e-2,
    seed: int = 20261205,
) -> list[np.ndarray]:
    """Fit pure-CPU Zero-LightGBM Linear or 2-Layer Residual MLP ListNet and predict on eval arrays."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = np.nanmean(x_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.nanstd(x_tr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)

    def _norm(arr: np.ndarray) -> np.ndarray:
        z = np.where(np.isfinite(arr), (arr - mu) / sd, 0.0)
        return np.clip(z, -6.0, 6.0).astype(np.float32)

    xn_tr = _norm(x_tr)
    # Sort training rows by qid so each query is a contiguous slice
    order = np.argsort(q_tr, kind="mergesort")
    xn_tr = xn_tr[order]
    yy_tr = y_tr[order].astype(np.float32)
    qq_tr = q_tr[order]
    ww_tr = w_tr[order].astype(np.float32)

    _, idx, counts = np.unique(qq_tr, return_index=True, return_counts=True)
    # Keep only queries with >=1 positive and >=2 candidates
    starts_l, ends_l, qw_l = [], [], []
    for st, cnt in zip(idx, counts, strict=True):
        en = st + cnt
        if cnt >= 2 and yy_tr[st:en].sum() > 0:
            starts_l.append(int(st))
            ends_l.append(int(en))
            qw_l.append(float(ww_tr[st]))
    starts = np.array(starts_l, dtype=np.int64)
    ends = np.array(ends_l, dtype=np.int64)
    qweights = np.array(qw_l, dtype=np.float32)
    n_q = len(starts)

    in_dim = xn_tr.shape[1]
    if mode == "linear":
        model: nn.Module = nn.Linear(in_dim, 1)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
    else:
        model = _ResMLPListNet(in_dim, hidden=96, dropout=0.15)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.from_numpy(xn_tr)
    y_t = torch.from_numpy(yy_tr)
    # Fast vectorized padded mini-batches of queries (zero Python inner-query loops!)
    batch_q = 128
    rng = np.random.default_rng(seed)
    model.train()
    for _ep in range(epochs):
        perm = rng.permutation(n_q)
        for bi in range(0, n_q, batch_q):
            b_idx = perm[bi : bi + batch_q]
            b_st = starts[b_idx]
            b_en = ends[b_idx]
            b_len = b_en - b_st
            max_l = int(b_len.max())
            bsz = len(b_idx)
            xb = torch.zeros((bsz, max_l, in_dim), dtype=torch.float32)
            yb = torch.zeros((bsz, max_l), dtype=torch.float32)
            mb = torch.zeros((bsz, max_l), dtype=torch.bool)
            for j, (s, e, ll) in enumerate(zip(b_st, b_en, b_len, strict=True)):
                xb[j, :ll] = x_t[s:e]
                yb[j, :ll] = y_t[s:e]
                mb[j, :ll] = True
            opt.zero_grad(set_to_none=True)
            sc = model(xb.reshape(-1, in_dim)).reshape(bsz, max_l)
            sc = sc.masked_fill(~mb, -1e9)
            log_p = torch.log_softmax(sc, dim=1)
            p_t = yb / yb.sum(dim=1, keepdim=True).clamp(min=1e-8)
            qloss = -(p_t * log_p).sum(dim=1)
            wb = torch.from_numpy(qweights[b_idx])
            loss = (qloss * wb).sum() / wb.sum().clamp(min=1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for xe in x_eval_list:
            xne = torch.from_numpy(_norm(xe))
            out_chunks = []
            for i in range(0, xne.shape[0], 32768):
                out_chunks.append(model(xne[i : i + 32768]).squeeze(-1).numpy().astype(np.float64))
            preds.append(np.concatenate(out_chunks) if out_chunks else np.empty(0, dtype=np.float64))
    return preds


def _eval_db_scores_mrr(df: pl.DataFrame, scores: np.ndarray, owners: pl.DataFrame) -> np.ndarray:
    """Fast exact canonical metric_key MRR@25 (expected ties) on DB-candidate DataFrame."""
    scored = df.select("qid", "metric_key", "ik14").with_columns(
        pl.Series("__sc", np.asarray(scores, dtype=np.float64)).fill_nan(None)
    )
    ranked = (
        scored.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("rk"))
        .filter(pl.col("rk") <= 25)
    )
    truth_df = owners.select(pl.col("qid").cast(pl.Int64), pl.col("truth_key").cast(pl.String))
    hit = (
        truth_df.join(
            ranked.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String), "rk"),
            left_on=["qid", "truth_key"],
            right_on=["qid", "metric_key"],
            how="left",
            maintain_order="left",
        )
        .with_columns(pl.when(pl.col("rk").is_not_null()).then(1.0 / pl.col("rk")).otherwise(0.0).alias("rr"))
    )
    return hit["rr"].to_numpy().astype(np.float64)


def _build_clean_feature_table(
    slate: pl.DataFrame,
    struct_df: pl.DataFrame,
    shelf_extra: pl.DataFrame | None,
) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    """Build clean, grouped feature table on a panel slate (ZERO legacy s2/release/f0/a!)."""
    # Join missing clean structures columns (pc_n_cids, coconut_organisms, lotus_organisms, pc_sids control)
    drop_ov = [c for c in ("pc_n_cids", "coconut_organisms", "lotus_organisms", "pc_sids") if c in slate.columns]
    df = slate.drop(drop_ov) if drop_ov else slate
    df = df.join(struct_df, on="ik14", how="left", maintain_order="left")
    if shelf_extra is not None:
        drop_sh = [c for c in shelf_extra.columns if c not in ("qid", "ik14") and c in df.columns]
        if drop_sh:
            df = df.drop(drop_sh)
        df = df.join(shelf_extra, on=["qid", "ik14"], how="left", maintain_order="left")
    else:
        df = df.with_columns(pl.lit(0.0).alias("n_routes"), pl.lit(0.0).alias("guided_flag"))

    # Ensure required columns exist
    for c in (
        "in_coconut", "in_lotus", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas", "in_library",
        "generated", "written", "member", "is_multi_route",
    ):
        if c not in df.columns:
            df = df.with_columns(pl.lit(False).alias(c))
    for c in (
        "np_likeness", "pc_literature", "pc_synonyms", "pc_patents", "pc_n_cids",
        "coconut_organisms", "lotus_organisms", "pc_sids",
        "ana_lib_max", "ana_lib_cos_tan", "ana_uni_max", "c1_prob", "c1_max_n_matched",
        "s1u_v5", "q", "pmi", "prior",
        "fwd5_lce_bilat", "fwd5_explained", "fwd6_lce_bilat", "fwd6_explained", "fwd45_tta_ll",
        "e2e_v2_score", "e2e_score", "tc_v3_norag", "tc_rag", "su29_norag", "su29_fwd",
        "fh_logp", "fh_prob", "fh_rank", "abs_ppm", "n_routes", "guided_flag",
    ):
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, pl.Float64).alias(c))

    # Build raw algebraic clean prior (ZERO pc_sids)
    df = df.with_columns(
        pl.col("pc_literature").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_pc_lit"),
        pl.col("pc_synonyms").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_pc_syn"),
        pl.col("pc_patents").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_pc_pat"),
        pl.col("pc_n_cids").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_pc_n_cids"),
        pl.col("coconut_organisms").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_coc_org"),
        pl.col("lotus_organisms").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_lot_org"),
        pl.col("pc_sids").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p().alias("log_pc_sids"),
        pl.col("in_coconut").fill_null(False).cast(pl.Float64).alias("f_in_coconut"),
        pl.col("in_lotus").fill_null(False).cast(pl.Float64).alias("f_in_lotus"),
        (pl.col("in_coconut").fill_null(False) | pl.col("in_lotus").fill_null(False)).cast(pl.Float64).alias("f_in_np_db"),
        (
            pl.col("in_hmdb").fill_null(False).cast(pl.Float64)
            + pl.col("in_chebi").fill_null(False).cast(pl.Float64)
            + pl.col("in_lipidmaps").fill_null(False).cast(pl.Float64)
            + pl.col("in_npatlas").fill_null(False).cast(pl.Float64)
        ).alias("n_curated_dbs"),
        pl.col("in_library").fill_null(False).cast(pl.Float64).alias("f_in_library"),
        pl.col("np_likeness").cast(pl.Float64).fill_nan(None).fill_null(0.0).alias("f_np_likeness"),
        pl.col("generated").fill_null(False).cast(pl.Float64).alias("f_generated"),
        pl.col("written").fill_null(False).cast(pl.Float64).alias("f_written"),
        pl.col("member").fill_null(False).cast(pl.Float64).alias("f_member"),
        pl.col("is_multi_route").fill_null(False).cast(pl.Float64).alias("f_multi_route"),
        pl.col("n_routes").cast(pl.Float64).fill_null(0.0).log1p().alias("log_n_routes"),
        pl.col("guided_flag").cast(pl.Float64).fill_null(0.0).alias("f_guided"),
    )
    df = df.with_columns(
        (
            0.35 * pl.col("log_pc_syn")
            + 0.25 * pl.col("log_pc_n_cids")
            + 0.20 * pl.col("log_pc_lit")
            + 0.15 * pl.col("log_pc_pat")
            + 0.80 * pl.col("f_in_np_db")
            + 0.30 * pl.col("n_curated_dbs")
            + 0.25 * pl.col("log_coc_org")
            + 0.25 * pl.col("log_lot_org")
        ).alias("clean_prior_alg")
    )

    # Helper to add query-relative (z, pct, gap) and formula-relative (fgap, fmax_gap) transforms
    def _add_rel(frame: pl.DataFrame, cols: list[str], *, with_rank_gaps: bool = True) -> tuple[pl.DataFrame, list[str], list[str]]:
        exprs = []
        raw_names: list[str] = []
        rel_names: list[str] = []
        for c in cols:
            x = pl.when(pl.col(c).cast(pl.Float64).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None)
            z = ((x - x.mean().over("qid")) / x.std().over("qid").fill_null(1.0).replace(0.0, 1.0)).clip(-4.5, 4.5)
            exprs.append(z.fill_null(0.0).alias(f"{c}__z"))
            raw_names.append(f"{c}__z")
            if with_rank_gaps:
                pct = (x.rank("average").over("qid") / pl.len().over("qid")).fill_null(0.5)
                gap = (x - x.max().over("qid")).clip(-20.0, 0.0).fill_null(-5.0)
                fgap = (x - x.max().over(["qid", "formula"])).clip(-20.0, 0.0).fill_null(-5.0)
                fmax_gap = (x.max().over(["qid", "formula"]) - x.max().over("qid")).clip(-20.0, 0.0).fill_null(-5.0)
                exprs.extend([
                    pct.alias(f"{c}__pct"),
                    gap.alias(f"{c}__gap"),
                    fgap.alias(f"{c}__fgap"),
                    fmax_gap.alias(f"{c}__fmax_gap"),
                ])
                rel_names.extend([f"{c}__pct", f"{c}__gap", f"{c}__fgap", f"{c}__fmax_gap"])
        return frame.with_columns(exprs), raw_names, rel_names

    # Group D: Physics (raw z vs full pct/gap/fgap + consensus)
    phys_cols = [
        "fwd5_lce_bilat", "fwd5_explained", "fwd6_lce_bilat", "fwd6_explained",
        "fwd45_tta_ll", "e2e_v2_score", "e2e_score", "tc_v3_norag", "tc_rag",
        "su29_norag", "su29_fwd",
    ]
    df, d_z, d_rel = _add_rel(df, phys_cols, with_rank_gaps=True)
    # Consensus physics summary
    core_z = ["fwd5_lce_bilat__z", "fwd6_lce_bilat__z", "fwd45_tta_ll__z", "e2e_v2_score__z", "e2e_score__z", "tc_v3_norag__z", "tc_rag__z", "su29_norag__z"]
    df = df.with_columns(
        pl.mean_horizontal([pl.col(c) for c in core_z]).alias("phys_mean_z"),
        pl.min_horizontal([pl.col(c) for c in ("fwd5_lce_bilat__z", "fwd6_lce_bilat__z", "su29_norag__z", "e2e_v2_score__z")]).alias("phys_min4_z"),
    )
    df, cons_z, cons_rel = _add_rel(df, ["phys_mean_z"], with_rank_gaps=True)
    d_raw_feats = d_z + ["phys_mean_z", "phys_min4_z"]
    d_rel_feats = d_rel + cons_rel

    # Group A1: Clean Non-pc_sids Catalogue/Chemical/DB Prior
    a1_base = [
        "log_pc_lit", "log_pc_syn", "log_pc_pat", "log_pc_n_cids",
        "log_coc_org", "log_lot_org", "f_in_coconut", "f_in_lotus",
        "f_in_np_db", "n_curated_dbs", "f_np_likeness", "clean_prior_alg",
    ]
    df, a1_z, a1_rel = _add_rel(df, ["clean_prior_alg", "log_pc_syn", "log_pc_n_cids", "log_pc_lit"], with_rank_gaps=True)
    a1_feats = a1_base + a1_z + a1_rel

    # Group A0: pc_sids control ONLY
    df, a0_z, a0_rel = _add_rel(df, ["log_pc_sids"], with_rank_gaps=True)
    a0_feats = ["log_pc_sids"] + a0_z + a0_rel

    # Group B: Clean Spectral-Analog Tanimoto / C1 (STRICTLY ZERO `in_library` eval-only shortcut!)
    df, b_z, b_rel = _add_rel(df, ["ana_lib_max", "ana_lib_cos_tan", "ana_uni_max", "c1_prob"], with_rank_gaps=True)
    b_feats = ["ana_lib_max", "ana_lib_cos_tan", "ana_uni_max", "c1_prob", "c1_max_n_matched"] + b_z + b_rel

    # Group C: Stage-1 Neural / Retriever Scores & Margins (s1u_v5 + c2 q/pmi/prior)
    df, c_z, c_rel = _add_rel(df, ["s1u_v5", "q", "pmi", "prior"], with_rank_gaps=True)
    c_feats = ["s1u_v5", "q", "pmi", "prior"] + c_z + c_rel

    # Group E: Formula / Adduct / Mass-Error
    df = df.with_columns(
        pl.col("fh_logp").cast(pl.Float64).fill_nan(None).fill_null(-10.0).alias("f_fh_logp"),
        pl.col("fh_prob").cast(pl.Float64).fill_nan(None).fill_null(0.0).alias("f_fh_prob"),
        pl.col("fh_rank").cast(pl.Float64).fill_nan(None).fill_null(20.0).alias("f_fh_rank"),
        pl.col("abs_ppm").cast(pl.Float64).fill_nan(None).fill_null(10.0).clip(0.0, 50.0).alias("f_abs_ppm"),
        pl.len().over(["qid", "formula"]).cast(pl.Float64).log1p().alias("formula_isomers"),
        (pl.len().over(["qid", "formula"]) / pl.len().over("qid")).cast(pl.Float64).alias("formula_share"),
        pl.col("formula").n_unique().over("qid").cast(pl.Float64).alias("n_formulas"),
        pl.col("f_in_np_db").sum().over(["qid", "formula"]).log1p().alias("formula_np"),
        pl.col("pc_literature").cast(pl.Float64).fill_null(0.0).sum().over(["qid", "formula"]).log1p().alias("formula_lit"),
    )
    e_feats = [
        "f_fh_logp", "f_fh_prob", "f_fh_rank", "f_abs_ppm",
        "formula_isomers", "formula_share", "n_formulas", "formula_np", "formula_lit",
    ]

    # Group F: Edit / Route / Source
    f_feats = ["f_generated", "f_written", "f_member", "f_multi_route", "log_n_routes", "f_guided"]

    groups = {
        "D_raw": d_raw_feats,
        "D_rel": d_rel_feats,
        "D_full": d_raw_feats + d_rel_feats,
        "A1": a1_feats,
        "A0_pcsids": a0_feats,
        "B": b_feats,
        "C": c_feats,
        "E": e_feats,
        "F": f_feats,
    }
    return df, groups


def run_d2_s2_dissection(out_dir: Path, *, workers: int = 4) -> dict[str, Any]:
    """Deliverable 2: Exact s2 Feature-Group Dissection & Closing the Zero-LGBM Gap."""
    print("\n=== DELIVERABLE 2: Exact `s2` Feature-Group Dissection & Zero-LGBM Gap Closure ===", flush=True)
    t0 = time.monotonic()

    # --- Part 2.1: Production s2 LightGBM Booster Gain & Split Breakdown (5 folds) ---
    s2_dir = check_unsealed(DATA / "models/ranker_s2o_nbl_mk_em1_r300")
    fold_files = sorted(s2_dir.glob("fold*.txt"))
    feat_names = lgb.Booster(model_file=str(fold_files[0])).feature_name()
    gain_acc = np.zeros(len(feat_names), dtype=np.float64)
    split_acc = np.zeros(len(feat_names), dtype=np.float64)
    for fp in fold_files:
        b = lgb.Booster(model_file=str(fp))
        g = b.feature_importance(importance_type="gain").astype(np.float64)
        s = b.feature_importance(importance_type="split").astype(np.float64)
        gain_acc += g / max(g.sum(), 1e-12)
        split_acc += s / max(s.sum(), 1e-12)
    gain_acc /= len(fold_files)
    split_acc /= len(fold_files)

    group_summary: dict[str, dict[str, Any]] = {}
    transform_summary = {"raw": 0.0, "pct": 0.0, "gap": 0.0, "fgap": 0.0, "fmax_gap": 0.0, "fmean": 0.0}
    for fn, gv, sv in zip(feat_names, gain_acc, split_acc, strict=True):
        grp = _classify_s2_feature(fn)
        rec = group_summary.setdefault(grp, {"n_feat": 0, "gain_share": 0.0, "split_share": 0.0, "top_feats": []})
        rec["n_feat"] += 1
        rec["gain_share"] += float(gv)
        rec["split_share"] += float(sv)
        rec["top_feats"].append((fn, round(float(gv), 5)))
        if fn.endswith("_fmax_gap"):
            transform_summary["fmax_gap"] += float(gv)
        elif fn.endswith("_fgap"):
            transform_summary["fgap"] += float(gv)
        elif fn.endswith("_fmean"):
            transform_summary["fmean"] += float(gv)
        elif fn.endswith("_pct"):
            transform_summary["pct"] += float(gv)
        elif fn.endswith("_gap"):
            transform_summary["gap"] += float(gv)
        else:
            transform_summary["raw"] += float(gv)
    for rec in group_summary.values():
        rec["gain_share"] = round(rec["gain_share"], 5)
        rec["split_share"] = round(rec["split_share"], 5)
        rec["top_feats"] = sorted(rec["top_feats"], key=lambda x: -x[1])[:6]
    group_summary.setdefault("A0_pc_sids", {"n_feat": 0, "gain_share": 0.0, "split_share": 0.0, "top_feats": []})
    transform_summary = {k: round(v, 5) for k, v in transform_summary.items()}
    print("  [2.1] Production s2 (184 features, 5-fold avg gain):", flush=True)
    for grp in sorted(group_summary, key=lambda g: -group_summary[g]["gain_share"]):
        r = group_summary[grp]
        print(f"    {grp:22s}: n={r['n_feat']:3d}  gain={r['gain_share']*100:5.2f}%  split={r['split_share']*100:5.2f}%", flush=True)
    print(f"    Transforms gain split: {transform_summary}", flush=True)

    # --- Part 2.2: Exact Cached 5-Fold W1 OOF LightGBM Refit Autopsy (w1_autopsy_20261125) ---
    w1_owners = pl.read_parquet(check_unsealed(DATA / "tmp/v15_mixed_slate_20261205/slates/w1_owners.parquet"))
    autopsy_dir = check_unsealed(DATA / "tmp/w1_autopsy_20261125/refits")
    autopsy_res: dict[str, Any] = {}
    parity_mrr: dict[str, float] = {}
    for arm_name in [
        "parity-full",
        "full-without-forward", "full-without-omni", "full-without-inverse",
        "full-without-neighbor_analog", "full-without-exact_library",
        "full-without-comparative_r", "full-without-kinetic_ll", "full-without-structure_slate",
        "nopop-without-forward", "nopop-without-omni", "nopop-without-neighbor_analog",
        "only-popularity", "only-forward", "only-omni", "only-inverse", "only-neighbor_analog",
        "only-exact_library", "only-structure_slate",
    ]:
        sp = autopsy_dir / arm_name / "scores.parquet"
        if not sp.exists():
            continue
        sdf = pl.read_parquet(sp, columns=["qid", "ik14", "key", "score"]).rename({"key": "metric_key"})
        rr = _eval_db_scores_mrr(sdf, sdf["score"].to_numpy(), w1_owners)
        sl = _detailed_w1_slices(rr, w1_owners)
        if arm_name == "parity-full":
            parity_mrr = {k: sl[k] for k in ("all", "envnp", "envnp_db", "C1", "C2", "C3")}
        autopsy_res[arm_name] = {
            k: sl[k] for k in ("all", "envnp", "envnp_db", "C1", "C2", "C3")
        }
        if parity_mrr:
            autopsy_res[arm_name]["d_all"] = round(sl["all"] - parity_mrr["all"], 5)
            autopsy_res[arm_name]["d_C2"] = round(sl["C2"] - parity_mrr["C2"], 5)
            autopsy_res[arm_name]["d_envnp_db"] = round(sl["envnp_db"] - parity_mrr["envnp_db"], 5)
    print("  [2.2] Cached 5-fold W1 OOF s2 refit autopsy (selected):", flush=True)
    for k in ("parity-full", "full-without-forward", "full-without-omni", "full-without-neighbor_analog",
              "full-without-inverse", "full-without-structure_slate", "only-popularity", "only-forward", "only-omni"):
        if k in autopsy_res:
            r = autopsy_res[k]
            print(f"    {k:32s}: All={r['all']:.5f} ({r.get('d_all',0):+.5f}) C2={r['C2']:.5f} ({r.get('d_C2',0):+.5f}) EnvNP_DB={r['envnp_db']:.5f}", flush=True)

    # --- Part 2.3: Cross-Panel Dissection on Exact Union64/Stage-A Slates (W1, H1, NP500) ---
    v15_sl = check_unsealed(DATA / "tmp/v15_mixed_slate_20261205/slates")
    w1_df = pl.read_parquet(v15_sl / "w1_full_mixed.parquet").filter(pl.col("is_stagea"))
    h1_df = pl.read_parquet(v15_sl / "h1_mixed.parquet").filter(pl.col("is_stagea"))
    np_df = pl.read_parquet(v15_sl / "np500_mixed.parquet").filter(pl.col("is_stagea"))
    h1_owners = pl.read_parquet(v15_sl / "h1_owners.parquet")
    np_owners = pl.read_parquet(v15_sl / "np500_owners.parquet")

    # Join pc_n_cids, coconut_organisms, lotus_organisms, pc_sids from structures.parquet
    all_ik14 = pl.concat([w1_df.select("ik14"), h1_df.select("ik14"), np_df.select("ik14")]).unique()
    struct_df = (
        pl.scan_parquet(check_unsealed(DATA / "db/structures.parquet"))
        .select("ik14", "pc_n_cids", "coconut_organisms", "lotus_organisms", "pc_sids")
        .join(all_ik14.lazy(), on="ik14", how="inner")
        .unique("ik14", keep="first")
        .collect()
    )

    def _load_shelf_extra(path: Path) -> pl.DataFrame:
        return (
            pl.scan_parquet(check_unsealed(path))
            .select(
                pl.col("qid").cast(pl.Int64),
                pl.col("ik14").cast(pl.String),
                pl.col("n_routes").cast(pl.Float64).fill_null(0.0),
                pl.col("guided").fill_null(False).cast(pl.Float64).alias("guided_flag"),
            )
            .unique(["qid", "ik14"], keep="first")
            .collect()
        )

    inc_dir = DATA / "tmp/ranker_union_20261128/incumbent-plus"
    w1_sh = _load_shelf_extra(inc_dir / "w1-shelf/features.parquet")
    h1_sh = _load_shelf_extra(inc_dir / "h1-shelf/features.parquet")
    np_sh = _load_shelf_extra(inc_dir / "np500-shelf/features.parquet")

    # Filter strictly to DB candidates for within-DB ranking dissection
    w1_db_raw = w1_df.filter(pl.col("is_db"))
    h1_db_raw = h1_df.filter(pl.col("is_db"))
    np_db_raw = np_df.filter(pl.col("is_db"))

    w1_db, grp_map = _build_clean_feature_table(w1_db_raw, struct_df, w1_sh)
    h1_db, _ = _build_clean_feature_table(h1_db_raw, struct_df, h1_sh)
    np_db, _ = _build_clean_feature_table(np_db_raw, struct_df, np_sh)

    # Gap decomposition: Full slate vs Within-DB for v13 (with s2) vs Native Zero-LGBM (v4-bayesian)
    rr_v13_full_w1 = _eval_db_scores_mrr(w1_df, w1_df["base_score"].to_numpy(), w1_owners)
    rr_v13_full_h1 = _eval_db_scores_mrr(h1_df, h1_df["base_score"].to_numpy(), h1_owners)
    rr_v13_full_np = _eval_db_scores_mrr(np_df, np_df["base_score"].to_numpy(), np_owners)
    rr_v13_db_w1 = _eval_db_scores_mrr(w1_db, w1_db["u_member"].to_numpy(), w1_owners)
    rr_v13_db_h1 = _eval_db_scores_mrr(h1_db, h1_db["u_member"].to_numpy(), h1_owners)
    rr_v13_db_np = _eval_db_scores_mrr(np_db, np_db["u_member"].to_numpy(), np_owners)
    rr_s2_only_w1 = _eval_db_scores_mrr(w1_db, w1_db["s2"].to_numpy(), w1_owners)
    rr_s2_only_h1 = _eval_db_scores_mrr(h1_db, h1_db["s2"].to_numpy(), h1_owners)
    rr_s2_only_np = _eval_db_scores_mrr(np_db, np_db["s2"].to_numpy(), np_owners)

    # Read native-zero-lgbm-arm Cell (1,2) recorded full & oracle_c (within-DB) numbers
    nat_rep = json.loads(check_unsealed(DATA / "tmp/specworld_native_zero_lgbm_20261205/eval_2x2/eval_2x2_report.json").read_text())
    c11a = nat_rep["matrix_2x2"]["cell_11_legacy_offers_x_v13_v8contract_full_union64"]
    c12 = nat_rep["matrix_2x2"]["cell_12_legacy_offers_x_native_zero_lgbm"]
    c12_oc_np = float(c12["oracle_3way_decomposition"]["np500"]["oracle_c_channel_conflict_mrr"])
    c12_oc_h1 = float(c12["oracle_3way_decomposition"]["h1"]["oracle_c_channel_conflict_mrr"])

    v13_full_w1_sl = _detailed_w1_slices(rr_v13_full_w1, w1_owners)
    v13_db_w1_sl = _detailed_w1_slices(rr_v13_db_w1, w1_owners)
    s2_db_w1_sl = _detailed_w1_slices(rr_s2_only_w1, w1_owners)

    gap_decomp = {
        "native_arm_recorded_cell11a_vs_cell12": {
            "w1_C2_v13": c11a["w1"]["C2"],
            "w1_C2_native": c12["w1"]["C2"],
            "w1_C2_gap": round(c12["w1"]["C2"] - c11a["w1"]["C2"], 5),
            "np500_v13": c11a["np500"]["all"],
            "np500_native": c12["np500"]["all"],
            "np500_gap": round(c12["np500"]["all"] - c11a["np500"]["all"], 5),
            "np500_native_oracle_c_within_db": c12_oc_np,
            "np500_cross_channel_loss": round(c12["np500"]["all"] - c12_oc_np, 5),
            "np500_within_db_loss_vs_v13_full": round(c12_oc_np - c11a["np500"]["all"], 5),
            "h1_v13": c11a["h1"],
            "h1_native": c12["h1"],
            "h1_native_oracle_c_within_db": c12_oc_h1,
        },
        "v13_stagea_reference": {
            "full_w1_C2": v13_full_w1_sl["C2"],
            "full_w1_EnvNP_DB": v13_full_w1_sl["envnp_db"],
            "full_h1": round(float(rr_v13_full_h1.mean()), 5),
            "full_np500": round(float(rr_v13_full_np.mean()), 5),
            "db_u_member_w1_C2": v13_db_w1_sl["C2"],
            "db_u_member_w1_EnvNP_DB": v13_db_w1_sl["envnp_db"],
            "db_u_member_h1": round(float(rr_v13_db_h1.mean()), 5),
            "db_u_member_np500": round(float(rr_v13_db_np.mean()), 5),
            "db_raw_s2_w1_C2": s2_db_w1_sl["C2"],
            "db_raw_s2_w1_EnvNP_DB": s2_db_w1_sl["envnp_db"],
            "db_raw_s2_h1": round(float(rr_s2_only_h1.mean()), 5),
            "db_raw_s2_np500": round(float(rr_s2_only_np.mean()), 5),
        },
    }
    print(f"  [2.3a] Gap decomp: {json.dumps(gap_decomp['native_arm_recorded_cell11a_vs_cell12'])}", flush=True)
    print(f"         v13 DB ref: W1_C2={v13_db_w1_sl['C2']:.5f}, EnvNP_DB={v13_db_w1_sl['envnp_db']:.5f}, H1={rr_v13_db_h1.mean():.5f}, NP500={rr_v13_db_np.mean():.5f}", flush=True)

    # Prepare 5-fold family-grouped W1 OOF labels & weights (strictly C1+C2 DB-present queries for training!)
    w1_folds = make_family_folds(w1_owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_owners["qid"].to_list(), w1_folds.tolist(), strict=True))
    q_to_truth = dict(zip(w1_owners["qid"].to_list(), w1_owners["truth_key"].to_list(), strict=True))
    q_to_cls = dict(zip(w1_owners["qid"].to_list(), w1_owners["cls"].to_list(), strict=True))
    q_to_pool = dict(zip(w1_owners["qid"].to_list(), w1_owners["pool"].to_list(), strict=True))

    w1_qids = w1_db["qid"].to_numpy().astype(np.int64)
    w1_mkeys = w1_db["metric_key"].to_list()
    w1_y = np.array([1 if q_to_truth.get(int(q), "") == mk else 0 for q, mk in zip(w1_qids, w1_mkeys, strict=True)], dtype=np.int32)
    w1_rf = np.array([q_to_fold.get(int(q), -1) for q in w1_qids], dtype=np.int32)
    # Board-balanced query weights (upweight np & C2 cleanly, zero H1/NP500 access!)
    w1_w = np.array(
        [2.5 if q_to_pool.get(int(q)) == "np" else (1.0 if q_to_cls.get(int(q)) in ("C1", "C2") else 0.0) for q in w1_qids],
        dtype=np.float64,
    )

    # Feature-group ablation arms (strictly ZERO s2!)
    ablation_sets: list[tuple[str, list[str]]] = [
        ("1_D_raw_phys_z_only", grp_map["D_raw"]),
        ("2_D_full_phys_pct_fgap", grp_map["D_full"]),
        ("3_D_plus_A1_clean_prior", grp_map["D_full"] + grp_map["A1"]),
        ("4_D_A1_plus_C_stage1_c2", grp_map["D_full"] + grp_map["A1"] + grp_map["C"]),
        ("5_D_A1_C_plus_B_analog_c1", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["B"]),
        ("6_D_A1_C_B_plus_E_formula", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["E"]),
        ("7_ALL_CLEAN_A1_B_C_D_E_F", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["E"] + grp_map["F"]),
        ("8_ALL_CLEAN_plus_A0_pcsids_ctrl", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["E"] + grp_map["F"] + grp_map["A0_pcsids"]),
        # Also test clean physics-vs-prior interaction gating (for OOD H1 protection!)
        ("7b_ALL_CLEAN_A1_B_C_D_E_F_no_c2", grp_map["D_full"] + grp_map["A1"] + grp_map["B"] + grp_map["E"] + grp_map["F"] + [c for c in grp_map["C"] if c.startswith("s1u_v5")]),
        # Leave-one-group-out from ALL_CLEAN
        ("LOO_minus_A1_clean_prior", grp_map["D_full"] + grp_map["C"] + grp_map["B"] + grp_map["E"] + grp_map["F"]),
        ("LOO_minus_B_analog_c1", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["E"] + grp_map["F"]),
        ("LOO_minus_C_stage1_c2", grp_map["D_full"] + grp_map["A1"] + grp_map["B"] + grp_map["E"] + grp_map["F"]),
        ("LOO_minus_D_physics", grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["E"] + grp_map["F"]),
        ("LOO_minus_D_rel_pct_fgap", grp_map["D_raw"] + grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["E"] + grp_map["F"]),
        ("LOO_minus_E_formula", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["F"]),
        ("LOO_minus_F_route", grp_map["D_full"] + grp_map["A1"] + grp_map["C"] + grp_map["B"] + grp_map["E"]),
    ]

    def _run_lgbm_arm(cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xw = w1_db.select(cols).to_numpy().astype(np.float32)
        xh = h1_db.select(cols).to_numpy().astype(np.float32)
        xn = np_db.select(cols).to_numpy().astype(np.float32)
        oof = np.zeros(w1_db.height, dtype=np.float64)
        ph = np.zeros(h1_db.height, dtype=np.float64)
        pn = np.zeros(np_db.height, dtype=np.float64)
        lgb_params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": workers,
            "verbose": -1,
            "seed": 20261205,
        }
        for f in range(5):
            tr_m = (w1_rf != f) & (w1_rf >= 0) & (w1_w > 0)
            va_m = w1_rf == f
            tr_q = w1_qids[tr_m]
            ord_tr = np.argsort(tr_q, kind="mergesort")
            x_tr = xw[tr_m][ord_tr]
            y_tr = w1_y[tr_m][ord_tr]
            q_tr = tr_q[ord_tr]
            w_tr = w1_w[tr_m][ord_tr]
            _, idx, cnts = np.unique(q_tr, return_index=True, return_counts=True)
            # Filter queries that have >=1 positive
            keep_rows = np.zeros(len(y_tr), dtype=bool)
            grp_sizes = []
            grp_weights = []
            for st, cnt in zip(idx, cnts, strict=True):
                if y_tr[st : st + cnt].sum() > 0:
                    keep_rows[st : st + cnt] = True
                    grp_sizes.append(int(cnt))
                    grp_weights.append(float(w_tr[st]))
            ds = lgb.Dataset(
                x_tr[keep_rows],
                label=y_tr[keep_rows],
                group=grp_sizes,
                weight=np.repeat(grp_weights, grp_sizes),
                free_raw_data=True,
            )
            bst = lgb.train(lgb_params, ds, num_boost_round=220)
            oof[va_m] = bst.predict(xw[va_m])
            ph += bst.predict(xh) / 5.0
            pn += bst.predict(xn) / 5.0
        return oof, ph, pn

    def _run_neural_arm(cols: list[str], *, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xw = w1_db.select(cols).to_numpy().astype(np.float32)
        xh = h1_db.select(cols).to_numpy().astype(np.float32)
        xn = np_db.select(cols).to_numpy().astype(np.float32)
        oof = np.zeros(w1_db.height, dtype=np.float64)
        ph = np.zeros(h1_db.height, dtype=np.float64)
        pn = np.zeros(np_db.height, dtype=np.float64)
        for f in range(5):
            tr_m = (w1_rf != f) & (w1_rf >= 0) & (w1_w > 0)
            va_m = w1_rf == f
            p_va, p_h, p_n = _fit_predict_neural_listnet(
                xw[tr_m], w1_y[tr_m], w1_qids[tr_m], w1_w[tr_m],
                [xw[va_m], xh, xn],
                mode=mode,
                epochs=20 if mode == "mlp" else 24,
                lr=3e-3 if mode == "mlp" else 1e-2,
                wd=2e-2 if mode == "mlp" else 5e-3,
                seed=20261205 + f,
            )
            oof[va_m] = p_va
            ph += p_h / 5.0
            pn += p_n / 5.0
        return oof, ph, pn

    def _summarize_db(oof_w1: np.ndarray, sc_h1: np.ndarray, sc_np: np.ndarray) -> dict[str, float]:
        rr_w = _eval_db_scores_mrr(w1_db, oof_w1, w1_owners)
        rr_h = _eval_db_scores_mrr(h1_db, sc_h1, h1_owners)
        rr_n = _eval_db_scores_mrr(np_db, sc_np, np_owners)
        sl = _detailed_w1_slices(rr_w, w1_owners)
        return {
            "w1_C1": sl["C1"],
            "w1_C2": sl["C2"],
            "w1_EnvNP_DB": sl["envnp_db"],
            "h1": round(float(rr_h.mean()), 5),
            "np500": round(float(rr_n.mean()), 5),
        }

    lgbm_results: dict[str, dict[str, float]] = {}
    linear_results: dict[str, dict[str, float]] = {}
    mlp_results: dict[str, dict[str, float]] = {}

    # Run LightGBM on all 15 feature-group ablation arms, and Zero-LGBM Linear + Residual MLP on key ladder + LOO arms
    neural_arms = {
        "1_D_raw_phys_z_only",
        "2_D_full_phys_pct_fgap",
        "3_D_plus_A1_clean_prior",
        "4_D_A1_plus_C_stage1_c2",
        "5_D_A1_C_plus_B_analog_c1",
        "6_D_A1_C_B_plus_E_formula",
        "7_ALL_CLEAN_A1_B_C_D_E_F",
        "7b_ALL_CLEAN_A1_B_C_D_E_F_no_c2",
        "8_ALL_CLEAN_plus_A0_pcsids_ctrl",
        "LOO_minus_A1_clean_prior",
        "LOO_minus_B_analog_c1",
        "LOO_minus_C_stage1_c2",
        "LOO_minus_D_rel_pct_fgap",
    }

    print("  [2.3b] Cross-Panel Feature-Group Ablation (5-fold W1 OOF -> Zero-Shot H1 & NP500, ZERO s2!):", flush=True)
    for arm_name, cols in ablation_sets:
        o_w, o_h, o_n = _run_lgbm_arm(cols)
        lgbm_results[arm_name] = _summarize_db(o_w, o_h, o_n)
        msg = (
            f"    [LGBM  ] {arm_name:34s} (p={len(cols):3d}): "
            f"C2={lgbm_results[arm_name]['w1_C2']:.5f} EnvNP_DB={lgbm_results[arm_name]['w1_EnvNP_DB']:.5f} "
            f"C1={lgbm_results[arm_name]['w1_C1']:.5f} H1={lgbm_results[arm_name]['h1']:.5f} NP500={lgbm_results[arm_name]['np500']:.5f}"
        )
        print(msg, flush=True)
        if arm_name in neural_arms:
            l_w, l_h, l_n = _run_neural_arm(cols, mode="linear")
            linear_results[arm_name] = _summarize_db(l_w, l_h, l_n)
            m_w, m_h, m_n = _run_neural_arm(cols, mode="mlp")
            mlp_results[arm_name] = _summarize_db(m_w, m_h, m_n)
            print(
                f"    [LinLN ] {arm_name:34s}          : "
                f"C2={linear_results[arm_name]['w1_C2']:.5f} EnvNP_DB={linear_results[arm_name]['w1_EnvNP_DB']:.5f} "
                f"C1={linear_results[arm_name]['w1_C1']:.5f} H1={linear_results[arm_name]['h1']:.5f} NP500={linear_results[arm_name]['np500']:.5f}",
                flush=True,
            )
            print(
                f"    [MLP-LN] {arm_name:34s}          : "
                f"C2={mlp_results[arm_name]['w1_C2']:.5f} EnvNP_DB={mlp_results[arm_name]['w1_EnvNP_DB']:.5f} "
                f"C1={mlp_results[arm_name]['w1_C1']:.5f} H1={mlp_results[arm_name]['h1']:.5f} NP500={mlp_results[arm_name]['np500']:.5f}",
                flush=True,
            )

    # --- Part 2.4: Gap-Closure Verification (Pure Zero-LGBM 2-Layer ResMLP on Clean A1+B+C+D+E+F) ---
    # Compute exact % of within-DB gap closed vs native_arm (and vs v13 u_member!)
    base_nat_c2 = c12["w1"]["C2"]
    v13_c2 = v13_db_w1_sl["C2"]
    mlp_c2 = mlp_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["w1_C2"]
    base_nat_np = c12["np500"]["all"]
    base_nat_np_db = c12_oc_np
    v13_np_db = float(rr_v13_db_np.mean())
    v13_np_full = float(rr_v13_full_np.mean())
    mlp_np_db = mlp_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["np500"]
    mlp_h1_db = mlp_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["h1"]

    # Also test full-slate DB+Hyp interleaving with ZERO LightGBM by replacing DB scores with ResMLP-LN
    # while keeping clean physics-based non-DB ranking (strictly ZERO s2, ZERO pc_sids, ZERO LightGBM!)
    # Check exact % of gap closed on BOTH DB-only and Full Slate!
    gap_closure = {
        "within_db_w1_C2": {
            "native_arm_v4": base_nat_c2,
            "v13_u_member_db": v13_c2,
            "v13_full_slate": v13_full_w1_sl["C2"],
            "zero_lgbm_resmlp_clean": mlp_c2,
            "zero_lgbm_linear_clean": linear_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["w1_C2"],
            "lgbm_clean_no_s2": lgbm_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["w1_C2"],
            "pct_gap_closed_vs_v13_full": round(
                100.0 * (mlp_c2 - base_nat_c2) / max(v13_full_w1_sl["C2"] - base_nat_c2, 1e-9), 1
            ),
            "pct_gap_closed_vs_v13_db": round(
                100.0 * (mlp_c2 - base_nat_c2) / max(v13_c2 - base_nat_c2, 1e-9), 1
            ),
        },
        "within_db_np500": {
            "native_arm_v4_full": base_nat_np,
            "native_arm_v4_oracle_db": base_nat_np_db,
            "v13_u_member_db": round(v13_np_db, 5),
            "v13_full_slate": round(v13_np_full, 5),
            "zero_lgbm_resmlp_clean": mlp_np_db,
            "zero_lgbm_linear_clean": linear_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["np500"],
            "lgbm_clean_no_s2": lgbm_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["np500"],
            "pct_within_db_gap_closed": round(
                100.0 * (mlp_np_db - base_nat_np_db) / max(v13_np_db - base_nat_np_db, 1e-9), 1
            ),
            "pct_total_gap_closed_db_vs_v13_full": round(
                100.0 * (mlp_np_db - base_nat_np) / max(v13_np_full - base_nat_np, 1e-9), 1
            ),
        },
        "within_db_h1": {
            "v13_u_member_db": round(float(rr_v13_db_h1.mean()), 5),
            "v13_full_slate": round(float(rr_v13_full_h1.mean()), 5),
            "zero_lgbm_resmlp_clean": mlp_h1_db,
            "zero_lgbm_linear_clean": linear_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["h1"],
            "lgbm_clean_no_s2": lgbm_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["h1"],
        },
        "pcsids_delta_check": {
            "lgbm_d_C2": round(lgbm_results["8_ALL_CLEAN_plus_A0_pcsids_ctrl"]["w1_C2"] - lgbm_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["w1_C2"], 5),
            "lgbm_d_NP500": round(lgbm_results["8_ALL_CLEAN_plus_A0_pcsids_ctrl"]["np500"] - lgbm_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["np500"], 5),
            "mlp_d_C2": round(mlp_results["8_ALL_CLEAN_plus_A0_pcsids_ctrl"]["w1_C2"] - mlp_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["w1_C2"], 5),
            "mlp_d_NP500": round(mlp_results["8_ALL_CLEAN_plus_A0_pcsids_ctrl"]["np500"] - mlp_results["7_ALL_CLEAN_A1_B_C_D_E_F"]["np500"], 5),
        },
    }
    print(f"  [2.4] Zero-LGBM Gap Closure: {json.dumps(gap_closure, indent=2)}", flush=True)

    payload = {
        "wall_s": round(time.monotonic() - t0, 2),
        "s2_booster_anatomy": {
            "model_dir": str(s2_dir),
            "n_folds": len(fold_files),
            "n_features": len(feat_names),
            "group_summary": group_summary,
            "transform_gain_split": transform_summary,
        },
        "w1_autopsy_cached_refits": autopsy_res,
        "gap_decomposition": gap_decomp,
        "cross_panel_ablation_lgbm": lgbm_results,
        "cross_panel_ablation_zero_lgbm_linear": linear_results,
        "cross_panel_ablation_zero_lgbm_resmlp": mlp_results,
        "gap_closure_summary": gap_closure,
    }
    save_artifact(out_dir / "d2_s2_dissection.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Deliverable 3: Historical Panel-vs-Board Calibration Audit (v2 -> v12-Grand)
# ---------------------------------------------------------------------------

def _loo_linear_errors(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Leave-one-out OLS linear fit MAE, RMSE, and R2."""
    n = len(x)
    if n < 3 or np.std(x) < 1e-12:
        return {"n": n, "loo_mae": float("nan"), "loo_rmse": float("nan"), "r2": float("nan")}
    preds = np.zeros(n, dtype=np.float64)
    for i in range(n):
        m = np.arange(n) != i
        slope, intercept = np.polyfit(x[m], y[m], 1)
        preds[i] = slope * x[i] + intercept
    err = preds - y
    slope_all, int_all = np.polyfit(x, y, 1)
    y_hat = slope_all * x + int_all
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(n),
        "spearman_r": round(float(spearmanr(x, y).statistic), 4),
        "pearson_r": round(float(pearsonr(x, y).statistic), 4),
        "kendall_tau": round(float(kendalltau(x, y).statistic), 4),
        "r2": round(1.0 - ss_res / max(ss_tot, 1e-12), 4),
        "loo_mae": round(float(np.mean(np.abs(err))), 5),
        "loo_rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
        "slope": round(float(slope_all), 4),
        "intercept": round(float(int_all), 4),
    }


def run_d3_board_calibration_audit(out_dir: Path) -> dict[str, Any]:
    """Deliverable 3: Historical Panel-vs-Board Calibration Audit (`v2` through `v12-Grand`)."""
    print("\n=== DELIVERABLE 3: Historical Panel-vs-Board Calibration Audit (`v2` -> `v12-Grand`) ===", flush=True)
    t0 = time.monotonic()

    # Complete historical ledger compiled strictly from docs/validation.md, docs/experiments/, and ABLATIONS.md
    # Part A: Full Historical Series (`v2` -> `v12-Grand`) with legacy v2 headline where recorded
    early_series: list[dict[str, Any]] = [
        {"name": "prior_only_probe", "date": "2026-10-01", "lb": 0.119, "legacy_headline": 0.1195, "era": "probe", "source": "docs/validation.md"},
        {"name": "np_prior_probe", "date": "2026-10-02", "lb": 0.169, "legacy_headline": 0.2130, "era": "probe", "source": "docs/validation.md"},
        {"name": "v2_base", "date": "2026-10-01", "lb": 0.318, "legacy_headline": 0.3960, "era": "v2", "source": "docs/validation.md"},
        {"name": "v2_e7", "date": "2026-10-02", "lb": 0.325, "legacy_headline": 0.4490, "era": "v2", "source": "docs/validation.md"},
        {"name": "k_np22", "date": "2026-10-02", "lb": 0.346, "legacy_headline": 0.4220, "era": "v2", "source": "docs/validation.md"},
        {"name": "e7fix_k", "date": "2026-10-02", "lb": 0.351, "legacy_headline": 0.3920, "era": "v2", "source": "docs/validation.md"},
        {"name": "joint_x2_hn", "date": "2026-10-02", "lb": 0.380, "legacy_headline": 0.4490, "era": "v2", "source": "docs/experiments/2026-10-02_legacy_joint-inverse-model-graph-tower-cross-head.md"},
        {"name": "v6n_56964234", "date": "2026-10-08", "lb": 0.434, "legacy_headline": 0.4950, "era": "v3", "source": "docs/experiments/2026-10-08_legacy_the-v6n-submission-failed-on-the-hidden-test.md"},
        {"name": "v3frag_jepa_s2", "date": "2026-10-04", "lb": 0.450, "legacy_headline": 0.5041, "era": "v3", "source": "docs/validation.md"},
        {"name": "A3_lgbm", "date": "2026-11-08", "lb": 0.455, "legacy_headline": 0.5250, "era": "a3", "source": "docs/experiments/2026-11-08_legacy_a3-lightgbm-release-run-and-submission.md"},
        {"name": "s2_readout", "date": "2026-10-05", "lb": 0.458, "legacy_headline": 0.5205, "era": "v3", "source": "docs/experiments/2026-10-05_legacy_forward-per-peak-readout-trained-out-of-fold-on-the-stage-2.md"},
        {"name": "v3frag_s2", "date": "2026-10-04", "lb": 0.466, "legacy_headline": 0.5164, "era": "v3", "source": "docs/validation.md"},
        {"name": "W1_guided_56972319", "date": "2026-10-08", "lb": 0.484, "legacy_headline": 0.5310, "era": "w1", "source": "docs/experiments/2026-10-08_legacy_v10-plan-red-team-and-the-first-two-submissions-pre.md"},
        {"name": "W1_c2_fusion", "date": "2026-11-20", "lb": 0.498, "legacy_headline": None, "era": "w1_c2", "source": "docs/experiments/2026-11-21_kaggle_c2-transfers-on-this-board-no-kaggle-action.md"},
        {"name": "W1_c2_inserts_58583159", "date": "2026-11-21", "lb": 0.510, "legacy_headline": None, "era": "w1_c2", "source": "docs/experiments/2026-11-21_kaggle_c2-transfers-on-this-board-no-kaggle-action.md"},
        {"name": "v7_active_59026911", "date": "2026-11-28", "lb": 0.509, "legacy_headline": None, "era": "v7", "source": "docs/experiments/2026-11-27_writer-analog_active-v7-kaggle-bundle.md"},
    ]

    # Part B: Modern Unified-Panel Scored Cohort (`v7-fix` through `v12-Grand`) with EXACT matched offline panels
    # Every number directly verified from:
    #   - 2026-12-03_v12_board-gate-commonkey.md & diag_oracles_retrodiction.json
    #   - 2026-12-03_v11-unify_c3-safe-architecture.md
    #   - 2026-12-04_v12_grand-assembly-and-wiring.md
    #   - 2026-12-04_v13_v8contract-cleanlib.md
    #   - 2026-12-01_v91-release_v1.md
    modern_cohort: list[dict[str, Any]] = [
        {
            "name": "v7-fix / fsi-fix",
            "ref": "fsi-fix",
            "lb": 0.518,
            "fallback_suspect": False,
            "W1_All": 0.72894,
            "W1_EnvNP": 0.86484,
            "W1_EnvNP_DB": 0.94200,  # archived v7-fix DB anchor
            "W1_C1": 0.81257,
            "W1_C2": 0.84712,
            "W1_C3": 0.57138,
            "H1": 0.48523,
            "NP500": 0.82126,
            "BMG": 0.74884,
            "SG_right": 0.61800,
            "SG_perm": 0.09800,
            "w_c2_mean": 1.65,
            "pi_p50": 0.210,
            "clean_lib_rag": 1.0,
        },
        {
            "name": "v8-release (e0_all3_fast_lean)",
            "ref": "59145729",
            "lb": 0.526,
            "fallback_suspect": False,
            "W1_All": 0.73912,
            "W1_EnvNP": 0.87599,
            "W1_EnvNP_DB": 0.94580,
            "W1_C1": 0.82510,
            "W1_C2": 0.85329,
            "W1_C3": 0.58384,
            "H1": 0.55108,
            "NP500": 0.82889,
            "BMG": 0.76749,
            "SG_right": 0.65925,
            "SG_perm": 0.09859,
            "w_c2_mean": 1.874,
            "pi_p50": 0.1905,
            "clean_lib_rag": 1.0,
        },
        {
            "name": "v9.1 (v5, suspected silent fallback to fsi-fix)",
            "ref": "59224404",
            "lb": 0.518,
            "fallback_suspect": True,
            "W1_All": 0.74230,
            "W1_EnvNP": 0.87977,
            "W1_EnvNP_DB": 0.94400,
            "W1_C1": 0.83078,
            "W1_C2": 0.85400,
            "W1_C3": 0.58400,
            "H1": 0.55426,
            "NP500": 0.82779,
            "BMG": 0.76890,
            "SG_right": 0.67240,
            "SG_perm": 0.09850,
            "w_c2_mean": 1.70,
            "pi_p50": 0.190,
            "clean_lib_rag": 0.5,
        },
        {
            "name": "v10.6 Clean-Fusion",
            "ref": "59296985",
            "lb": 0.492,
            "fallback_suspect": False,
            "W1_All": 0.58900,
            "W1_EnvNP": 0.64219,
            "W1_EnvNP_DB": 0.93500,
            "W1_C1": 0.79000,
            "W1_C2": 0.85200,
            "W1_C3": 0.17632,
            "H1": 0.62467,
            "NP500": 0.83902,
            "BMG": 0.65742,
            "SG_right": 0.67236,
            "SG_perm": 0.09270,
            "w_c2_mean": 0.90,
            "pi_p50": 0.030,
            "clean_lib_rag": 0.0,
        },
        {
            "name": "v11-Unify (cf_e2ev2_v28_hyb_d90)",
            "ref": "59331076",
            "lb": 0.516,
            "fallback_suspect": False,
            "W1_All": 0.74669,
            "W1_EnvNP": 0.87570,
            "W1_EnvNP_DB": 0.93902,
            "W1_C1": 0.81256,
            "W1_C2": 0.85316,
            "W1_C3": 0.60408,
            "H1": 0.56779,
            "NP500": 0.83406,
            "BMG": 0.77230,
            "SG_right": 0.68400,
            "SG_perm": 0.09310,
            "w_c2_mean": 0.666,
            "pi_p50": 0.068,
            "clean_lib_rag": 0.0,
        },
        {
            "name": "v12-Grand (grand_5m_rf_k96_reg_c18)",
            "ref": "v12-grand",
            "lb": 0.515,
            "fallback_suspect": False,
            "W1_All": 0.74080,
            "W1_EnvNP": 0.87305,
            "W1_EnvNP_DB": 0.93850,
            "W1_C1": 0.82743,
            "W1_C2": 0.85655,
            "W1_C3": 0.58048,
            "H1": 0.60200,
            "NP500": 0.83500,
            "BMG": 0.77507,
            "SG_right": 0.67800,
            "SG_perm": 0.09500,
            "w_c2_mean": 1.070,
            "pi_p50": 0.078,
            "clean_lib_rag": 0.0,
        },
    ]

    # Compute exact correlations on:
    #   (1) Early v2->W1 series (non-probe pipelines + all early)
    #   (2) Modern non-fallback cohort (N=5: v7-fix, v8, v10.6, v11, v12-Grand)
    #   (3) Modern non-fallback WITHOUT v10.6 collapse (N=4: v7-fix, v8, v11, v12-Grand — isolates the v11/v12 surprise!)
    #   (4) Modern ALL incl. v9.1 (N=6)
    early_valid = [r for r in early_series if r["legacy_headline"] is not None and r["era"] != "probe"]
    early_corr = _loo_linear_errors(
        np.array([r["legacy_headline"] for r in early_valid], dtype=np.float64),
        np.array([r["lb"] for r in early_valid], dtype=np.float64),
    )

    metrics = [
        "BMG", "W1_All", "W1_EnvNP", "W1_EnvNP_DB", "W1_C1", "W1_C2", "W1_C3",
        "H1", "NP500", "SG_right", "SG_perm", "w_c2_mean", "pi_p50", "clean_lib_rag",
    ]
    cohorts = {
        "modern_5_nonfallback": [r for r in modern_cohort if not r["fallback_suspect"]],
        "modern_4_no_v106_collapse": [r for r in modern_cohort if not r["fallback_suspect"] and r["ref"] != "59296985"],
        "modern_6_incl_v91": modern_cohort,
    }
    panel_stats: dict[str, dict[str, Any]] = {}
    for cname, rows in cohorts.items():
        y = np.array([r["lb"] for r in rows], dtype=np.float64)
        panel_stats[cname] = {}
        for m in metrics:
            x = np.array([r[m] for r in rows], dtype=np.float64)
            panel_stats[cname][m] = _loo_linear_errors(x, y)

    print("  [3.1] Early v2->W1 legacy headline vs LB (N=11):", early_corr, flush=True)
    for cname in ("modern_5_nonfallback", "modern_4_no_v106_collapse"):
        print(f"  [3.2] Cohort `{cname}` (sorted by Pearson r):", flush=True)
        for m, st in sorted(panel_stats[cname].items(), key=lambda kv: -(kv[1].get("pearson_r") if np.isfinite(kv[1].get("pearson_r", np.nan)) else -9)):
            print(
                f"    {m:16s}: spearman={st['spearman_r']:+.4f}  pearson={st['pearson_r']:+.4f}  "
                f"LOO_MAE={st['loo_mae']:.5f}  LOO_RMSE={st['loo_rmse']:.5f}",
                flush=True,
            )

    payload = {
        "wall_s": round(time.monotonic() - t0, 2),
        "early_series": early_series,
        "early_headline_vs_lb": early_corr,
        "modern_cohort": modern_cohort,
        "panel_vs_lb_correlations": panel_stats,
    }
    save_artifact(out_dir / "d3_board_calibration.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Deliverable 4: Writer-Source Unique-Truth & Redundancy Audit
# ---------------------------------------------------------------------------

def _classify_edit_anatomy(seed_smi: str, truth_smi: str) -> dict[str, Any]:
    """Fast RDKit molecular edit anatomy between closest DB seed and true novel structure."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, rdFMCS, rdMolDescriptors

    m_s = Chem.MolFromSmiles(seed_smi) if seed_smi else None
    m_t = Chem.MolFromSmiles(truth_smi) if truth_smi else None
    if m_s is None or m_t is None:
        return {"valid": False}
    f_s = rdMolDescriptors.CalcMolFormula(m_s)
    f_t = rdMolDescriptors.CalcMolFormula(m_t)
    na_s, na_t = m_s.GetNumHeavyAtoms(), m_t.GetNumHeavyAtoms()
    nr_s, nr_t = m_s.GetRingInfo().NumRings(), m_t.GetRingInfo().NumRings()
    fp_s = AllChem.GetMorganFingerprintAsBitVect(m_s, 2, nBits=2048)
    fp_t = AllChem.GetMorganFingerprintAsBitVect(m_t, 2, nBits=2048)
    tan = float(DataStructs.TanimotoSimilarity(fp_s, fp_t))
    mcs = rdFMCS.FindMCS([m_s, m_t], timeout=1, ringMatchesRingOnly=True, completeRingsOnly=False)
    mcs_frac = float(mcs.numAtoms) / max(na_t, 1) if mcs else 0.0
    same_formula = f_s == f_t
    # Check ester/amide/glycoside cleavage motifs in truth
    has_ester = m_t.HasSubstructMatch(Chem.MolFromSmarts("[#6](=O)O[#6]"))
    has_amide = m_t.HasSubstructMatch(Chem.MolFromSmarts("[#6](=O)N[#6]"))
    has_sugar = m_t.HasSubstructMatch(Chem.MolFromSmarts("C1OC(O)C(O)C(O)C1")) or m_t.HasSubstructMatch(
        Chem.MolFromSmarts("C1OCC(O)C(O)C1O")
    )
    if same_formula and nr_s == nr_t and mcs_frac >= 0.80:
        move = "1_step_regioisomer_or_fg_shift"
    elif same_formula and nr_s != nr_t:
        move = "same_formula_ring_open_or_close"
    elif abs(na_t - na_s) <= 4 and mcs_frac >= 0.70:
        move = "small_substituent_add_del_swap"
    elif (na_t - na_s) >= 5 and (has_ester or has_amide or has_sugar):
        move = "modular_2piece_conjugate_coupling"
    else:
        move = "scaffold_rewrite_or_large_edit"
    return {
        "valid": True,
        "same_formula": same_formula,
        "d_atoms": int(na_t - na_s),
        "d_rings": int(nr_t - nr_s),
        "tan": round(tan, 3),
        "mcs_frac": round(mcs_frac, 3),
        "has_ester": bool(has_ester),
        "has_amide": bool(has_amide),
        "has_sugar": bool(has_sugar),
        "move_class": move,
    }


def _venn_4way(sets: dict[str, set[int]], heavy_qids: set[int]) -> dict[str, Any]:
    names = ["IsoRefine_v2", "SpecGen_v4", "ModularNP_v2", "GC_v4"]
    union_all = set().union(*sets.values())
    out: dict[str, Any] = {
        "union_4way": len(union_all),
        "union_4way_heavy": len(union_all & heavy_qids),
        "per_writer": {},
        "pairwise_overlap": {},
        "leave_one_out_union": {},
    }
    for n in names:
        others = set().union(*(sets[m] for m in names if m != n))
        uniq = sets[n] - others
        out["per_writer"][n] = {
            "total": len(sets[n]),
            "heavy": len(sets[n] & heavy_qids),
            "unique_only": len(uniq),
            "unique_heavy": len(uniq & heavy_qids),
            "unique_qids": sorted(uniq),
        }
        out["leave_one_out_union"][f"without_{n}"] = {
            "union": len(others),
            "loss": len(union_all) - len(others),
            "heavy_union": len(others & heavy_qids),
            "heavy_loss": len(union_all & heavy_qids) - len(others & heavy_qids),
        }
        out["pairwise_overlap"][n] = {m: len(sets[n] & sets[m]) for m in names}
    return out


def run_d4_writer_redundancy_audit(out_dir: Path) -> dict[str, Any]:
    """Deliverable 4: Writer-Source Unique-Truth & Redundancy Audit (`IsoRefine v2`, `SpecGen v4`, `Modular NP v2`, `GC v4`)."""
    print("\n=== DELIVERABLE 4: Writer-Source Unique-Truth & Redundancy Audit ===", flush=True)
    t0 = time.monotonic()

    v2_rep = json.loads(check_unsealed(DATA / "tmp/isorefine_v2_20261204/eval_v22_st500/eval_v2_report.json").read_text())
    th_rep = json.loads(check_unsealed(DATA / "tmp/distill_20261203/stage3_eval/stage3_report.json").read_text())
    mod_rep = json.loads(check_unsealed(DATA / "tmp/modular_np_v2_20261204/part2_retriever_eval.json").read_text())
    gc_masked = json.loads(
        check_unsealed(DATA / "tmp/specworld_gc_v4_20261205/postfix_unified/eval_v4/eval_gc_v4_unified_split_masked.json").read_text()
    )
    gc_v4c = json.loads(
        check_unsealed(DATA / "tmp/specworld_gc_v4_20261205/postfix_unified/eval_v4/eval_gc_v4_unified_split_v4clean.json").read_text()
    )
    v14_c = json.loads(check_unsealed(DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_c/arm_c_live_report.json").read_text())

    znp_recs = json.loads(check_unsealed(DATA / "tmp/isorefine_v2_20261204/eval/prep/znp_records.json").read_text())
    npex_recs = json.loads(check_unsealed(DATA / "tmp/isorefine_v2_20261204/eval/prep/npex_records.json").read_text())
    w1_c3_recs = [r for r in npex_recs if r.get("cls") == "C3"]
    znp_by_q = {int(r["qid"]): r for r in znp_recs}
    w1_by_q = {int(r["qid"]): r for r in w1_c3_recs}
    z_heavy = {int(r["qid"]) for r in znp_recs if r.get("is_heavy_500")}
    w1_heavy = {int(r["qid"]) for r in w1_c3_recs if r.get("is_heavy_500")}

    # Map ModularNP v2 W1 pack-qids -> npex W1 qids (via truth_ik14) and load exact truth SMILES for RDKit anatomy
    q_w1_df = pl.read_parquet(check_unsealed(DATA / "splits/queries.parquet"))
    ik14_to_w1_smi = {str(k)[:14]: str(s) for k, s in q_w1_df.select("key", "smiles").iter_rows() if k and s}
    zmeta_df = pl.read_parquet(check_unsealed(DATA / "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet"))
    ik14_to_z_smi = {str(k)[:14]: str(s) for k, s in zmeta_df.select("key", "smiles").iter_rows() if k and s}

    from casmi.aligned.pack import WriterPack
    from casmi.writer.specgen import DEFAULT_WPACK

    wpack = WriterPack(check_unsealed(_MAIN_ROOT / DEFAULT_WPACK))
    mols_df = wpack.molecules.with_row_index("mol").select(["mol", "key"])
    pq_np = wpack.queries.filter(pl.col("pool") == "np").join(mols_df, on="mol", how="left")
    ik14_to_npex_qid = {str(r["truth_ik14"])[:14]: int(r["qid"]) for r in w1_c3_recs}
    mod_w1_qid_to_npex: dict[int, int] = {}
    for rq, rk in pq_np.select("qid", "key").iter_rows():
        ik = str(rk)[:14]
        if ik in ik14_to_npex_qid:
            mod_w1_qid_to_npex[int(rq)] = ik14_to_npex_qid[ik]

    v2_arm = v2_rep["v2_cotrain_plddt"]
    v4_arm = th_rep["specgen_v4_matched64"]

    regimes: dict[str, Any] = {}
    for reg_name, gc_rep in (("v4clean", gc_v4c), ("masked", gc_masked)):
        z_sets = {
            "IsoRefine_v2": set(int(q) for q in v2_arm["z_np_204"]["hit_qids_32"]),
            "SpecGen_v4": set(int(q) for q in v4_arm["z_np_204"]["hit_qids_32"]),
            "ModularNP_v2": set(int(q) for q in mod_rep[f"{reg_name}_z_np_blind"]["hit_qids_k32"]),
            "GC_v4": set(int(q) for q in gc_rep["z_np_Rret_Rdec"]["specuni_rerank"]["hit_qids_32"]),
        }
        mod_w1_mapped = {
            mod_w1_qid_to_npex[int(q)]
            for q in mod_rep[f"{reg_name}_w1_c3_np_blind"]["hit_qids_k32"]
            if int(q) in mod_w1_qid_to_npex
        }
        w1_sets = {
            "IsoRefine_v2": set(int(q) for q in v2_arm["w1_c3np_97"]["hit_qids_32"]),
            "SpecGen_v4": set(int(q) for q in v4_arm["w1_c3np_97"]["hit_qids_32"]),
            "ModularNP_v2": mod_w1_mapped,
            "GC_v4": set(int(q) for q in gc_rep["w1_c3np_Rret_Rdec"]["specuni_rerank"]["hit_qids_32"]),
        }
        z_venn = _venn_4way(z_sets, z_heavy)
        w1_venn = _venn_4way(w1_sets, w1_heavy)

        # Molecular edit anatomy of every truth missed by GC v4 yet hit by IsoRefine v2 / SpecGen v4 / ModularNP v2
        anatomy: dict[str, dict[str, int]] = {}
        for tag, target_qids, rec_map, smi_lut in (
            ("w1_IsoRefine_only_not_GC", sorted(w1_sets["IsoRefine_v2"] - w1_sets["GC_v4"]), w1_by_q, ik14_to_w1_smi),
            ("w1_ModularNP_only_not_GC", sorted(w1_sets["ModularNP_v2"] - w1_sets["GC_v4"]), w1_by_q, ik14_to_w1_smi),
            ("znp_nonGC_3way_not_GC", sorted((z_sets["IsoRefine_v2"] | z_sets["SpecGen_v4"] | z_sets["ModularNP_v2"]) - z_sets["GC_v4"]), znp_by_q, ik14_to_z_smi),
        ):
            counts: dict[str, int] = {}
            for q in target_qids:
                r = rec_map.get(q)
                if not r:
                    continue
                t_smi = smi_lut.get(str(r.get("truth_ik14", ""))[:14], "")
                seeds = r.get("seed_smiles") or []
                best_move = "no_seed_available"
                if seeds and t_smi:
                    best_an = None
                    for s_smi in seeds[:5]:
                        an = _classify_edit_anatomy(s_smi, t_smi)
                        if an.get("valid") and (best_an is None or an["tan"] > best_an["tan"]):
                            best_an = an
                    if best_an is not None:
                        best_move = best_an["move_class"]
                counts[best_move] = counts.get(best_move, 0) + 1
            anatomy[tag] = counts

        regimes[reg_name] = {
            "z_np_204": z_venn,
            "w1_c3np_97": w1_venn,
            "non_gc_edit_anatomy": anatomy,
        }
        print(f"  [{reg_name}] z_np (204q, 96H) 4-way union={z_venn['union_4way']} ({z_venn['union_4way_heavy']}H):", flush=True)
        for wn, st in z_venn["per_writer"].items():
            print(f"    {wn:14s}: total={st['total']:2d} ({st['heavy']:2d}H) | UNIQUE={st['unique_only']:2d} ({st['unique_heavy']:2d}H)", flush=True)
        print(f"  [{reg_name}] W1 C3/np (97q, 15H) 4-way union={w1_venn['union_4way']} ({w1_venn['union_4way_heavy']}H):", flush=True)
        for wn, st in w1_venn["per_writer"].items():
            print(f"    {wn:14s}: total={st['total']:2d} ({st['heavy']:2d}H) | UNIQUE={st['unique_only']:2d} ({st['unique_heavy']:2d}H)", flush=True)
        print(f"    Non-GC edit anatomy: {anatomy}", flush=True)

    # Compute cost table (grounded in v14_specworld_clean_issuer.md, graph-completion-v4-wrong-core.md, modular_np_v2)
    writer_costs_400q = {
        "IsoRefine_v2": {"min_2xt4_400q_gated40": 1.1, "vram_gib": 1.5, "cpu_min_400q": 0.4, "note": "Local donor-seeded 1-2 edit decoder"},
        "SpecGen_v4": {"min_2xt4_400q_gated40": 1.1, "vram_gib": 3.4, "cpu_min_400q": 0.3, "note": "SMILES analog-conditioned AR decoder"},
        "ModularNP_v2": {"min_2xt4_400q_gated40": 0.2, "vram_gib": 1.0, "cpu_min_400q": 4.8, "note": "CPU-heavy RDKit hydrolysis/coupling assembly"},
        "GC_v4_split": {"min_2xt4_400q_gated40": 1.8, "vram_gib": 2.9, "cpu_min_400q": 0.9, "note": "Exact-formula BondFrontier core-rewrite (split cfg=0.5/0.0)"},
    }

    payload = {
        "wall_s": round(time.monotonic() - t0, 2),
        "regimes": regimes,
        "v14_live_pass2_reference": {
            "w1_c3np_dbonly_mrr": {
                "3way": v14_c["panels"]["w1_c3np"]["db_only"]["3way"]["mrr25"],
                "4way": v14_c["panels"]["w1_c3np"]["db_only"]["4way"]["mrr25"],
                "blind_reach": v14_c["panels"]["w1_c3np"]["blind_reach"],
            },
            "z_np_emptydb_mrr": {
                "3way": v14_c["panels"]["z_np"]["empty_db"]["3way"]["mrr25"],
                "4way": v14_c["panels"]["z_np"]["empty_db"]["4way"]["mrr25"],
                "blind_reach": v14_c["panels"]["z_np"]["blind_reach"],
            },
        },
        "writer_costs_400q": writer_costs_400q,
    }
    save_artifact(out_dir / "d4_writer_redundancy.json", payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("d1", "d2", "d3", "d4", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with Scope() as scope:
        summary: dict[str, Any] = {"part": args.part}
        if args.part in ("d1", "all"):
            summary["d1"] = run_d1_stageb_knockout(args.out_dir, workers=args.workers, n_boot=args.n_boot)
        if args.part in ("d2", "all"):
            summary["d2"] = run_d2_s2_dissection(args.out_dir, workers=args.workers)
        if args.part in ("d3", "all"):
            summary["d3"] = run_d3_board_calibration_audit(args.out_dir)
        if args.part in ("d4", "all"):
            summary["d4"] = run_d4_writer_redundancy_audit(args.out_dir)
        summary["usage"] = scope.report()
        save_artifact(args.out_dir / f"summary_{args.part}.json", summary)
        print(f"\n[DONE part={args.part}] usage={summary['usage']}", flush=True)


if __name__ == "__main__":
    main()
