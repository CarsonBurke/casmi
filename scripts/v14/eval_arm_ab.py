"""Paired 5-Fold W1 OOF + Zero-Shot H1 / NP500 / SwapGuard Evaluation for Arm A (`+C1v4`) & Arm B (`+Fwd6b`).

Evaluates every arm cleanly against `v13-v8contract` (`configs/v13_v8contract_cleanlib_bundle.json`) as the exact
paired baseline, logging full auditable displacement telemetry (`pi_p50`, `mean@25`, `wri@1`, `old_writer_retention`,
`c1_displacements`), 5,000-draw paired family-clustered 95% CIs, and R:H win/loss counts on every stratum.

100% CPU (`scripts/host/cpujob --mem 12G --threads 4`). ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/library_open_v2").exists() else _REPO_ROOT.parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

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
    PurePhysicsModel,
    UnifiedBundle,
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.displacement import (  # noqa: E402
    Top25DisplacementConfig,
    apply_top25_displacement_policy,
)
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
    DATA,
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _np500_strata_mrr,
    _splice_e2e_stepped,
)
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _forensic_slice_scores,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    _attach_fwd_lce_col,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r3 import _avg_bundle_r3  # noqa: E402

C1_OPEN2_DIR = DATA / "tmp/c1_bag_graph_v4_20261205"
C1_CORPUS_DIR = DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_a"


def _rh_counts(rr_arm: np.ndarray, rr_base: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is not None:
        a = rr_arm[mask]
        b = rr_base[mask]
    else:
        a = rr_arm
        b = rr_base
    diff = a - b
    return {
        "arm": round(float(a.mean()), 5) if len(a) else 0.0,
        "base": round(float(b.mean()), 5) if len(b) else 0.0,
        "delta": round(float(diff.mean()), 5) if len(a) else 0.0,
        "rescues": int((diff > 1e-9).sum()),
        "harms": int((diff < -1e-9).sum()),
        "head_gained": int(((a >= 0.999) & (b < 0.999)).sum()),
        "head_lost": int(((b >= 0.999) & (a < 0.999)).sum()),
        "n": int(len(a)),
    }


def _fit_v13_oof_scores(
    w1_u64: pl.DataFrame,
    h1_u64: pl.DataFrame,
    np_u64: pl.DataFrame,
    w1_truth: np.ndarray,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    row_folds: np.ndarray,
    sf_w: slotfill.Weights,
    v8_arm2_clean,
    *,
    engine_cols: tuple[str, ...],
    fixed_weights: tuple[float, ...],
    version: str,
) -> tuple[UnifiedBundle, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """5-fold W1 OOF Arm1 + frozen v8 Arm2, returning bundle, final scores, pure-phys scores, and diags."""
    oof_sc = np.full(w1_u64.height, np.nan, dtype=np.float64)
    oof_phys = np.full(w1_u64.height, np.nan, dtype=np.float64)
    oof_pi: list[float] = []
    oof_wc2: list[float] = []
    fold_phys: list[PurePhysicsModel] = []
    fold_a1: list[Arm1WithinFormulaModel] = []
    fold_a2 = []

    for f in range(5):
        tr_r = (row_folds != f) & (row_folds >= 0)
        va_r = row_folds == f
        tr_ow = w1_owners.filter(pl.Series(w1_folds != f))
        tr_sl = w1_u64.filter(pl.Series(tr_r))
        va_sl = w1_u64.filter(pl.Series(va_r))
        pm = PurePhysicsModel(
            engine_cols=engine_cols,
            weights=fixed_weights,
            alpha_bilat=1.0,
            w_su_inv_ortho=0.0,
            align_partial_coverage=True,
        )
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
        fold_phys.append(pm)
        fold_a1.append(a1)
        fold_a2.append(v8_arm2_clean)
        va_mod, va_1b, va_m, va_diag = a1.apply_to_slots(
            va_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
        )
        va_sc, va_qpi = v8_arm2_clean.score(va_mod, va_1b, va_m)
        oof_sc[va_r] = va_sc
        oof_phys[va_r] = pm.score(va_sl)
        oof_pi.append(float(va_qpi["pi"].quantile(0.50)))
        oof_wc2.append(float(va_diag["w_c2_mean"]))

    bundle = _avg_bundle_r3(fold_phys, fold_a1, fold_a2, version=version)
    sc_h1, diag_h1 = score_bundle(h1_u64, bundle, sf_w, arm="arm2")
    sc_np, diag_np = score_bundle(np_u64, bundle, sf_w, arm="arm2")
    phys_h1 = bundle.pure_physics.score(h1_u64)
    phys_np = bundle.pure_physics.score(np_u64)
    return (
        bundle,
        {"w1": oof_sc, "h1": sc_h1, "np500": sc_np},
        {"w1": oof_phys, "h1": phys_h1, "np500": phys_np},
        {
            "w1": {"pi_p50": float(np.median(oof_pi)), "w_c2_mean": float(np.mean(oof_wc2))},
            "h1": diag_h1,
            "np500": diag_np,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_ab")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/4] Loading W1, H1, NP500, SwapGuard & C1v4 score caches...", flush=True)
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

        km: dict[str, str] = {}
        f_masks, km = _compute_forensic_masks(w1_p.owners, w1_p.slots, lib_keys, km, args.workers)
        w1_truth, km = _build_truth_mask(w1_p.slots, w1_p.owners, km, workers=args.workers)
        w1_folds = make_family_folds(w1_p.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        q_to_fold = dict(zip(w1_p.owners["qid"].to_list(), w1_folds.tolist(), strict=True))
        row_folds = np.array([q_to_fold.get(int(q), -1) for q in w1_p.slots["qid"].to_list()], dtype=np.int32)
        w1_fams = w1_p.owners["family"].to_numpy()
        h1_fams = h1_p.owners["family"].to_numpy()
        np_fams = np_p.owners["family"].to_numpy()

        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        v8_arm2_clean = replace(v8_bundle.arm2_cross_channel, e2e_only_p_absent=True)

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
        del w1_sl, h1_sl, np_sl
        gc.collect()

        # Load SwapGuard tables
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

        # Load C1v4 score parquets (library_open_v2 vs data/corpus)
        c1_open2 = {
            "w1": pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "w1_open2_xpol_v4_c1_scores.parquet")),
            "h1": pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "h1_open2_v4_c1_scores.parquet")),
            "np500": pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "np500_open2_v4_c1_scores.parquet")),
        }
        c1_corpus = {
            "w1": pl.read_parquet(check_unsealed(C1_CORPUS_DIR / "w1_corpus_xpol_v4_c1_scores.parquet")),
            "h1": pl.read_parquet(check_unsealed(C1_CORPUS_DIR / "h1_corpus_v4_c1_scores.parquet")),
            "np500": pl.read_parquet(check_unsealed(C1_CORPUS_DIR / "np500_corpus_v4_c1_scores.parquet")),
        }

        print("[2/4] Fitting exact paired `v13-v8contract` (`fwd_v13_family`) and Arm B control (`fwd_v11_family`, no Fwd6b)...", flush=True)
        b_v13, sc_v13, phys_v13, diag_v13 = _fit_v13_oof_scores(
            w1_u64, h1_u64, np_u64, w1_truth, w1_p.owners, w1_folds, row_folds, sf_w, v8_arm2_clean,
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
            fixed_weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            version="v13-v8contract-ref",
        )
        b_nofwd6, sc_nofwd6, phys_nofwd6, diag_nofwd6 = _fit_v13_oof_scores(
            w1_u64, h1_u64, np_u64, w1_truth, w1_p.owners, w1_folds, row_folds, sf_w, v8_arm2_clean,
            engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v11_family"),
            fixed_weights=(0.22, 0.18, 0.12, 0.08, 0.40),
            version="v14-armB-nofwd6",
        )

        def _full_w1_slices(rr: np.ndarray) -> dict[str, float]:
            sl = _detailed_w1_slices(rr, w1_p.owners)
            fsc = _forensic_slice_scores(rr, f_masks)
            is_d = w1_p.owners["is_disjoint"].fill_null(False).to_numpy().astype(bool)
            return {
                "all": sl["all"],
                "disj": round(float(rr[is_d].mean()), 5),
                "envnp": sl["envnp"],
                "envnp_db": sl["envnp_db"],
                "C1": sl["C1"],
                "C2": sl["C2"],
                "C3": sl["C3"],
                "C3_np": sl["C3_np"],
                "C3_lib": fsc["c3_top_mem_in_lib"],
                "C1_disj": fsc["c1_disjoint"],
                "C2_disj": fsc["c2_disjoint"],
                "bw": sl["bw"],
            }

        def _eval_config(
            name: str,
            bundle: UnifiedBundle,
            sc_map: dict[str, np.ndarray],
            phys_map: dict[str, np.ndarray],
            diag_map: dict[str, dict],
            policy: Top25DisplacementConfig,
            c1_map_panels: dict[str, pl.DataFrame] | None,
        ) -> tuple[dict, dict[str, np.ndarray]]:
            nonlocal km
            rr_out: dict[str, np.ndarray] = {}
            audits: dict[str, dict] = {}
            for pname, sl_df, ow_df in (("w1", w1_u64, w1_p.owners), ("h1", h1_u64, h1_p.owners), ("np500", np_u64, np_p.owners)):
                c1_cur = c1_map_panels[pname] if c1_map_panels is not None else None
                out_sl, out_sc, km, aud = apply_top25_displacement_policy(
                    sl_df,
                    sc_map[pname],
                    policy,
                    base_diag=diag_map[pname],
                    c1_df=c1_cur,
                    phys_scores=phys_map[pname],
                    key_map=km,
                    workers=args.workers,
                )
                top25, km = issue_top25_from_scores(out_sl, out_sc, km, workers=args.workers)
                rr, _, km = eval_issued_rr(top25, ow_df, km, workers=args.workers)
                rr_out[pname] = rr
                audits[pname] = aud

            # Also run 400q W1 C2/C3 live-parity proxy displacement audit
            c23_q400 = w1_p.owners.filter(pl.col("cls").is_in(["C2", "C3"]))["qid"].sort().head(400).to_list()
            m400 = w1_u64["qid"].is_in(c23_q400).to_numpy()
            c1_400 = c1_map_panels["w1"].filter(pl.col("bag_id").is_in(c23_q400)) if c1_map_panels is not None else None
            _, _, km, aud400 = apply_top25_displacement_policy(
                w1_u64.filter(pl.Series(m400)),
                sc_map["w1"][m400],
                policy,
                base_diag=diag_map["w1"],
                c1_df=c1_400,
                phys_scores=phys_map["w1"][m400],
                key_map=km,
                workers=args.workers,
            )
            audits["proxy400_c23"] = aud400

            w1_sl_res = _full_w1_slices(rr_out["w1"])
            np_st_res = _np500_strata_mrr(rr_out["np500"], np_strata)
            bmg = compute_bmg_scalar(
                w1_rr=rr_out["w1"], w1_owners=w1_p.owners, h1_rr=rr_out["h1"], np500_rr=rr_out["np500"], protocol_meta=proto, cfg=bcfg
            )["bmg"]
            sg = evaluate_swapguard(sg_r, sg_p, sg_q, bundle.pure_physics.score(sg_r), bundle.pure_physics.score(sg_p))
            rec = {
                "name": name,
                "bmg": round(float(bmg), 5),
                "w1_slices": w1_sl_res,
                "h1": round(float(rr_out["h1"].mean()), 5),
                "np500": np_st_res,
                "swapguard": {
                    "right_mrr": round(float(sg["right_mrr"]), 5),
                    "perm_mrr": round(float(sg["perm_mrr"]), 5),
                    "median_rho": round(float(sg["median_rho"]), 5),
                    "gate_pass": bool(sg["passed"]),
                },
                "displacement_audit": audits,
            }
            return rec, rr_out

        print("[3/4] Running Arm B + Arm A displacement sweep...", flush=True)
        arms_cfg = [
            ("v13_v8contract_base", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=False), None),
            ("armB_nofwd6_fwd5only", b_nofwd6, sc_nofwd6, phys_nofwd6, diag_nofwd6, Top25DisplacementConfig(enabled=False), None),
            # Arm A: data/corpus C1v4
            ("armA_corpus_r1_080", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.80, c1_slot2_thresh=1.0), c1_corpus),
            ("armA_corpus_t1_080_t2_065", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.80, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=-1.0), c1_corpus),
            # Arm A: library_open_v2 C1v4 (decoupled C1 on library_open_v2 + clean data/corpus RAG)
            ("armA_open2_r1_085", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.85, c1_slot2_thresh=1.0), c1_open2),
            ("armA_open2_r1_080", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.80, c1_slot2_thresh=1.0), c1_open2),
            ("armA_open2_r1_075", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.75, c1_slot2_thresh=1.0), c1_open2),
            ("armA_open2_t1_085_t2_070", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.85, c1_slot2_thresh=0.70, c1_slot2_min_phys_z=-0.5), c1_open2),
            ("armA_open2_t1_080_t2_065", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.80, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=-1.0), c1_open2),
            ("armA_open2_t1_080_t2_065_p0", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.80, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=0.0), c1_open2),
            ("armA_open2_t1_085_t2_065_p0", b_v13, sc_v13, phys_v13, diag_v13, Top25DisplacementConfig(enabled=True, c1_enabled=True, pass2_enabled=False, c1_rank1_thresh=0.85, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=0.0), c1_open2),
        ]

        results: dict[str, dict] = {}
        rr_store: dict[str, dict[str, np.ndarray]] = {}
        for aname, bnd, scm, phm, dgm, pol, c1m in arms_cfg:
            rec, rrs = _eval_config(aname, bnd, scm, phm, dgm, pol, c1m)
            results[aname] = rec
            rr_store[aname] = rrs
            aud_w1 = rec["displacement_audit"]["w1"]
            print(
                f"  {aname:28s} | BMG={rec['bmg']:.5f} W1={rec['w1_slices']['all']:.5f} "
                f"C1={rec['w1_slices']['C1']:.5f} C1d={rec['w1_slices']['C1_disj']:.5f} "
                f"EnvNP_DB={rec['w1_slices']['envnp_db']:.5f} C2={rec['w1_slices']['C2']:.5f} "
                f"C3_lib={rec['w1_slices']['C3_lib']:.5f} H1={rec['h1']:.5f} NP500={rec['np500']['all']:.5f} "
                f"| pi50={aud_w1['pi_p50']:.4f} wriRet1={aud_w1['old_writer_retention']['top1']:.4f}",
                flush=True,
            )

        print("\n[4/4] Computing paired 5,000-draw family-cluster 95% CIs & R:H vs `v13_v8contract_base`...", flush=True)
        base_rr = rr_store["v13_v8contract_base"]
        w1_cls = w1_p.owners["cls"].to_numpy()
        w1_pool = w1_p.owners["pool"].to_numpy()
        c1_m = w1_cls == "C1"
        c2_m = w1_cls == "C2"
        c3_m = w1_cls == "C3"
        c1d_m = f_masks["c1_disjoint"]
        envnp_db_m = (w1_pool == "np") & (w1_cls != "C3")

        for aname, rec in results.items():
            if aname == "v13_v8contract_base":
                continue
            rr = rr_store[aname]
            b_w1 = paired_family_bootstrap(base_rr["w1"], rr["w1"], w1_fams, draws=args.n_boot)
            b_c1 = paired_family_bootstrap(base_rr["w1"][c1_m], rr["w1"][c1_m], w1_fams[c1_m], draws=args.n_boot)
            b_c1d = paired_family_bootstrap(base_rr["w1"][c1d_m], rr["w1"][c1d_m], w1_fams[c1d_m], draws=args.n_boot)
            b_h1 = paired_family_bootstrap(base_rr["h1"], rr["h1"], h1_fams, draws=args.n_boot)
            b_np = paired_family_bootstrap(base_rr["np500"], rr["np500"], np_fams, draws=args.n_boot)
            rec["vs_v13_base"] = {
                "dBMG": round(rec["bmg"] - results["v13_v8contract_base"]["bmg"], 5),
                "w1": b_w1,
                "w1_C1": b_c1,
                "w1_C1_disj": b_c1d,
                "w1_EnvNP_DB": _rh_counts(rr["w1"], base_rr["w1"], envnp_db_m),
                "w1_C2": _rh_counts(rr["w1"], base_rr["w1"], c2_m),
                "w1_C3": _rh_counts(rr["w1"], base_rr["w1"], c3_m),
                "h1": b_h1,
                "np500": b_np,
            }
            print(
                f"  {aname:28s} vs v13 | dBMG={rec['vs_v13_base']['dBMG']:+.5f} "
                f"| W1={b_w1['delta']:+.5f} [{b_w1['ci95'][0]:+.5f},{b_w1['ci95'][1]:+.5f}] ({b_w1['rescues']}:{b_w1['harms']}) "
                f"| C1={b_c1['delta']:+.5f} ({b_c1['rescues']}:{b_c1['harms']}) "
                f"| C1d={b_c1d['delta']:+.5f} ({b_c1d['rescues']}:{b_c1d['harms']}) "
                f"| H1={b_h1['delta']:+.5f} ({b_h1['rescues']}:{b_h1['harms']}) "
                f"| NP500={b_np['delta']:+.5f} ({b_np['rescues']}:{b_np['harms']})",
                flush=True,
            )

        # Explicitly log Arm B: `fwd_v13_family (Fwd5+Fwd6b)` vs `fwd_v11_family (Fwd5-only)`!
        rr_nf = rr_store["armB_nofwd6_fwd5only"]
        arm_b_paired = {
            "dBMG_fwd6b": round(results["v13_v8contract_base"]["bmg"] - results["armB_nofwd6_fwd5only"]["bmg"], 5),
            "w1": paired_family_bootstrap(rr_nf["w1"], base_rr["w1"], w1_fams, draws=args.n_boot),
            "w1_EnvNP_DB": _rh_counts(base_rr["w1"], rr_nf["w1"], envnp_db_m),
            "w1_C2": _rh_counts(base_rr["w1"], rr_nf["w1"], c2_m),
            "h1": paired_family_bootstrap(rr_nf["h1"], base_rr["h1"], h1_fams, draws=args.n_boot),
            "np500": paired_family_bootstrap(rr_nf["np500"], base_rr["np500"], np_fams, draws=args.n_boot),
            "pi_p50_delta": {
                "w1": round(diag_v13["w1"]["pi_p50"] - diag_nofwd6["w1"]["pi_p50"], 5),
                "h1": round(diag_v13["h1"]["pi_p50"] - diag_nofwd6["h1"]["pi_p50"], 5),
                "np500": round(diag_v13["np500"]["pi_p50"] - diag_nofwd6["np500"]["pi_p50"], 5),
            },
            "swapguard_fwd6b": results["v13_v8contract_base"]["swapguard"],
            "swapguard_nofwd6": results["armB_nofwd6_fwd5only"]["swapguard"],
        }
        print(f"\n[Arm B Paired: +Fwd6b 50/50 blend vs Fwd5-only] dBMG={arm_b_paired['dBMG_fwd6b']:+.5f} "
              f"W1={arm_b_paired['w1']['delta']:+.5f} EnvNP_DB={arm_b_paired['w1_EnvNP_DB']['delta']:+.5f} "
              f"C2={arm_b_paired['w1_C2']['delta']:+.5f} H1={arm_b_paired['h1']['delta']:+.5f} "
              f"NP500={arm_b_paired['np500']['delta']:+.5f} pi_delta={arm_b_paired['pi_p50_delta']}", flush=True)

        out = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "arm_b_fwd6b_paired": arm_b_paired,
            "arms": results,
        }
        out_p = args.out_dir / "arm_ab_report.json"
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nSaved {out_p} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
