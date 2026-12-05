"""Exact 5-Fold W1 OOF + Zero-Shot H1 / NP500 / Champion SwapGuard DB-Reader Diagnostic inside `v13-v8contract`.

NOTE on scope (Union64 DB-Reader Diagnostic): `_mask_scores_to_union64` masks written hypothesis rows
(`score_written_hyp_phys=False` in `v13-v8contract`), so this evaluates `SpecUni v30 NoRAG` strictly as a
listed-DB physics reader inside `full5_22_18_12_8_40_v8arm2` (`BMG = 0.77262`, `W1 = 0.74076`, `H1 = 0.55767`,
`NP500 = 0.83368`, exact champion `evaluate_swapguard = 0.67161 / 0.09691 / 0.12816 PASS`).
  1. `v13_zerosu_base` (`full5_22_18_12_8_40_v8arm2`: `e2e_score, e2e_v2_score, tc_rag, tc_v3_norag, fwd_v13_family`)
  2. `v13_plus_v29_w15` (`+ SpecUni v29 NoRAG` at `0.15`)
  3. `v13_plus_v30_w10` (`+ SpecUni v30 NoRAG` at `0.10`)
  4. `v13_plus_v30_w15` (`+ SpecUni v30 NoRAG` at `0.15`)
  5. `v13_plus_v30_oof` (`+ SpecUni v30 NoRAG` OOF-fitted physics weights)
  6. `v13_plus_v29_v30_w15` (`+ 50/50 (v29 + v30) NoRAG` at `0.15`)

100% CPU (`scripts/host/cpujob --mem 14G --threads 4`). ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`.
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


def _attach_su_export(df: pl.DataFrame, pq_path: Path, col_out: str, src_col: str = "specuni_v2_norag") -> pl.DataFrame:
    src = pl.read_parquet(check_unsealed(pq_path))
    sub = (
        src.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col(src_col).cast(pl.Float64).alias(col_out),
        )
        .group_by(["qid", "ik14"])
        .agg(pl.col(col_out).max())
    )
    base = df.drop([col_out]) if col_out in df.columns else df
    return base.join(sub, on=["qid", "ik14"], how="left", maintain_order="left")


def _add_blend_col(df: pl.DataFrame, col_a: str, col_b: str, out_col: str) -> pl.DataFrame:
    za = (pl.col(col_a) - pl.col(col_a).mean().over("qid")) / pl.col(col_a).std().over("qid").clip(lower_bound=1e-6)
    zb = (pl.col(col_b) - pl.col(col_b).mean().over("qid")) / pl.col(col_b).std().over("qid").clip(lower_bound=1e-6)
    return df.with_columns((0.5 * za + 0.5 * zb).alias(out_col))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v30-export-dir", type=Path, required=True)
    ap.add_argument("--v29-export-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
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
        disj_qids = set(w1_p.owners.filter("is_disjoint")["qid"].to_list())
        is_disj_row = np.array([int(q) in disj_qids for q in w1_p.slots["qid"].to_list()], dtype=bool)
        is_listed_row = (~w1_p.slots["written"]).to_numpy()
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

        # Attach v29 & v30 NoRAG exports + 50/50 blend BEFORE union64 masking
        w1_sl = _attach_su_export(w1_sl, args.v29_export_dir / "w1.parquet", "su_v29_norag")
        h1_sl = _attach_su_export(h1_sl, args.v29_export_dir / "h1.parquet", "su_v29_norag")
        np_sl = _attach_su_export(np_sl, args.v29_export_dir / "np500.parquet", "su_v29_norag")
        w1_sl = _attach_su_export(w1_sl, args.v30_export_dir / "w1.parquet", "su_v30_norag")
        h1_sl = _attach_su_export(h1_sl, args.v30_export_dir / "h1.parquet", "su_v30_norag")
        np_sl = _attach_su_export(np_sl, args.v30_export_dir / "np500.parquet", "su_v30_norag")
        w1_sl = _add_blend_col(w1_sl, "su_v29_norag", "su_v30_norag", "su_v29_v30_norag")
        h1_sl = _add_blend_col(h1_sl, "su_v29_norag", "su_v30_norag", "su_v29_v30_norag")
        np_sl = _add_blend_col(np_sl, "su_v29_norag", "su_v30_norag", "su_v29_v30_norag")

        stage_b_cols = [
            "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
            "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
            "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
            "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
            "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
            "su_v29_norag", "su_v30_norag", "su_v29_v30_norag",
        ]
        w1_u64 = _mask_scores_to_union64(w1_sl, stage_b_cols)
        h1_u64 = _mask_scores_to_union64(h1_sl, stage_b_cols)
        np_u64 = _mask_scores_to_union64(np_sl, stage_b_cols)

        # SwapGuard tables (exact match to select_v13_v8contract_champion.py)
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
        sg_r = _attach_su_export(sg_r, args.v29_export_dir / "sg_right.parquet", "su_v29_norag")
        sg_p = _attach_su_export(sg_p, args.v29_export_dir / "sg_perm.parquet", "su_v29_norag")
        sg_r = _attach_su_export(sg_r, args.v30_export_dir / "sg_right.parquet", "su_v30_norag")
        sg_p = _attach_su_export(sg_p, args.v30_export_dir / "sg_perm.parquet", "su_v30_norag")
        sg_r = _add_blend_col(sg_r, "su_v29_norag", "su_v30_norag", "su_v29_v30_norag")
        sg_p = _add_blend_col(sg_p, "su_v29_norag", "su_v30_norag", "su_v29_v30_norag")
        for c in ("fwd44_ll",):
            if c in sg_r.columns:
                sg_r = sg_r.drop(c)
            if c in sg_p.columns:
                sg_p = sg_p.drop(c)

        base_cols = ("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family")
        base_w = (0.22, 0.18, 0.12, 0.08, 0.40)

        arm_specs = [
            ("v13_zerosu_base", base_cols, base_w),
            ("v13_plus_v29_w15", base_cols + ("su_v29_norag",), tuple(x * 0.85 for x in base_w) + (0.15,)),
            ("v13_plus_v30_w10", base_cols + ("su_v30_norag",), tuple(x * 0.90 for x in base_w) + (0.10,)),
            ("v13_plus_v30_w15", base_cols + ("su_v30_norag",), tuple(x * 0.85 for x in base_w) + (0.15,)),
            ("v13_plus_v30_oof", base_cols + ("su_v30_norag",), None),
            ("v13_plus_v29_v30_w15", base_cols + ("su_v29_v30_norag",), tuple(x * 0.85 for x in base_w) + (0.15,)),
        ]

        out_arms: dict = {}
        rr_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for aname, ecols, fw in arm_specs:
            oof_sc = np.full(w1_u64.height, np.nan, dtype=np.float64)
            f_phys, f_a1, f_a2 = [], [], []
            for f in range(5):
                tr_r = (row_folds != f) & (row_folds >= 0)
                va_r = row_folds == f
                tr_ow = w1_p.owners.filter(pl.Series(w1_folds != f))
                tr_sl = w1_u64.filter(pl.Series(tr_r))
                va_sl = w1_u64.filter(pl.Series(va_r))
                if fw is not None:
                    pm = PurePhysicsModel(
                        engine_cols=ecols,
                        weights=fw,
                        alpha_bilat=1.0,
                        w_su_inv_ortho=0.0,
                        align_partial_coverage=True,
                    )
                else:
                    pm_mask = tr_r & is_disj_row & is_listed_row
                    pm = PurePhysicsModel.fit(
                        w1_u64.filter(pl.Series(pm_mask)),
                        w1_truth[pm_mask],
                        engine_cols=ecols,
                        group=("qid", "formula"),
                        alpha_bilat=1.0,
                        l2=0.35,
                        min_weight_share=0.06,
                    )
                    pm = replace(pm, align_partial_coverage=True)
                f_phys.append(pm)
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
                f_a1.append(a1)
                a2 = v8_arm2_clean
                f_a2.append(a2)
                va_mod, va_1b, va_m, _ = a1.apply_to_slots(
                    va_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                )
                va_sc, _ = a2.score(va_mod, va_1b, va_m)
                oof_sc[va_r] = va_sc

            bundle: UnifiedBundle = _avg_bundle_r3(f_phys, f_a1, f_a2, version=f"v13-v8contract-{aname}")
            top_w1, km = issue_top25_from_scores(w1_u64, oof_sc, km, workers=args.workers)
            rr_w1, _, km = eval_issued_rr(top_w1, w1_p.owners, km, workers=args.workers)
            sc_h1, _ = score_bundle(h1_u64, bundle, sf_w, arm="arm2")
            sc_np, _ = score_bundle(np_u64, bundle, sf_w, arm="arm2")
            top_h1, km = issue_top25_from_scores(h1_u64, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_u64, sc_np, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_p.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_p.owners, km, workers=args.workers)

            sl_w1 = _detailed_w1_slices(rr_w1, w1_p.owners)
            fsc = _forensic_slice_scores(rr_w1, f_masks)
            np_st = _np500_strata_mrr(rr_np, np_strata)
            bmg = compute_bmg_scalar(
                w1_rr=rr_w1, w1_owners=w1_p.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
            )["bmg"]
            sg_raw = evaluate_swapguard(sg_r, sg_p, sg_q, bundle.pure_physics.score(sg_r), bundle.pure_physics.score(sg_p))
            sg = {
                "right_mrr": round(float(sg_raw["right_mrr"]), 5),
                "perm_mrr": round(float(sg_raw["perm_mrr"]), 5),
                "median_rho": round(float(sg_raw["median_rho"]), 5),
                "gate_pass": bool(sg_raw["passed"]),
            }
            rr_cache[aname] = (rr_w1, rr_h1, rr_np)
            out_arms[aname] = {
                "bmg": round(float(bmg), 5),
                "w1_all": sl_w1["all"],
                "w1_envnp": sl_w1["envnp"],
                "w1_envnp_db": sl_w1["envnp_db"],
                "w1_C1": sl_w1["C1"],
                "w1_C1_disj": fsc["c1_disjoint"],
                "w1_C2": sl_w1["C2"],
                "w1_C3": sl_w1["C3"],
                "h1": round(float(rr_h1.mean()), 5),
                "np500": np_st,
                "swapguard": sg,
                "phys_weights": dict(
                    zip(bundle.pure_physics.engine_cols, [round(w, 4) for w in bundle.pure_physics.weights], strict=True)
                ),
            }
            print(
                f"[{aname:22s}] BMG={bmg:.5f} | W1={sl_w1['all']:.5f} EnvNP={sl_w1['envnp']:.5f} "
                f"H1={rr_h1.mean():.5f} NP500={np_st['all']:.5f} | "
                f"SG={sg['right_mrr']:.4f}/{sg['perm_mrr']:.4f}/{sg['median_rho']:.4f} {'PASS' if sg['gate_pass'] else 'FAIL'}",
                flush=True,
            )

        # Paired bootstraps vs v13_zerosu_base AND vs v13_plus_v29_w15
        paired: dict = {}
        bw1, bh1, bnp = rr_cache["v13_zerosu_base"]
        for aname in out_arms:
            if aname == "v13_zerosu_base":
                continue
            aw1, ah1, anp = rr_cache[aname]
            paired[f"{aname}_vs_base"] = {
                "d_bmg": round(out_arms[aname]["bmg"] - out_arms["v13_zerosu_base"]["bmg"], 5),
                "w1": paired_family_bootstrap(bw1, aw1, w1_fams, draws=args.n_boot),
                "h1": paired_family_bootstrap(bh1, ah1, h1_fams, draws=args.n_boot),
                "np500": paired_family_bootstrap(bnp, anp, np_fams, draws=args.n_boot),
            }
        v29w1, v29h1, v29np = rr_cache["v13_plus_v29_w15"]
        v30w1, v30h1, v30np = rr_cache["v13_plus_v30_w15"]
        paired["v30_w15_vs_v29_w15"] = {
            "d_bmg": round(out_arms["v13_plus_v30_w15"]["bmg"] - out_arms["v13_plus_v29_w15"]["bmg"], 5),
            "w1": paired_family_bootstrap(v29w1, v30w1, w1_fams, draws=args.n_boot),
            "h1": paired_family_bootstrap(v29h1, v30h1, h1_fams, draws=args.n_boot),
            "np500": paired_family_bootstrap(v29np, v30np, np_fams, draws=args.n_boot),
        }

        rep = {
            "scope": "v13_v8contract_union64_db_reader_diagnostic",
            "written_rows_masked": True,
            "swapguard_evaluator": "casmi.v8_unify.replay.evaluate_swapguard",
            "arms": out_arms,
            "paired": paired,
            "wall_s": round(time.monotonic() - t0, 1),
            "usage": scope.report(),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"[v13_v8contract] saved {args.out_json} in {rep['wall_s']}s", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
