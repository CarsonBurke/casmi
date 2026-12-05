"""Round-2 Factorial 5-Fold W1 OOF + Zero-Shot H1/NP500/SwapGuard Selection for `v13-v8contract-cleanlib`.

Round 1 proved the exact root cause of why naive engine replacement regressed `W1 C2`:
  - `E2E-v10.2 TTA` (clean `data/corpus` Flash RAG, already in `casmi-package-v7`) beats `E2E-v2`
    within-formula on `W1 C2_disjoint` by `+0.00271`, whereas `E2E-v2` & `Fwd5+Fwd6b` & `SpecUni 5m NoRAG`
    surge on `H1`, `NP500`, `W1 C1`, and `W1 EnvNP_DB`!
  - Swapping ONLY `Forward -> fwd_v13_family` (`50/50 Fwd5-LCE + Fwd6b-LCE` @ 0.65 + `Fwd4.5` @ 0.35)
    inside `v8-release` IMMEDIATELY lifted `W1 C2` (`+0.00090`), `W1 C2_disj` (`+0.00099`), and
    `W1 EnvNP_DB` (`+0.00845`)!

Round 2 tests clean, zero-`library_open_v2`, literal-`v8`-contract combinations combining `v8`'s
clean-corpus `E2E-v10.2 TTA` + `TC-v7b TTA` with our upgraded pure-physics engines (`Fwd5-LCE`,
`Fwd6b-LCE`, `Fwd4.5`, `E2E-v2 stepped-CE`, `TC-v3 NoRAG`, `SpecUni 5m NoRAG`, `IsoDiff-v2 ep1`)
and enforces the MANDATORY ALL-SLICE DOMINANCE & CHANNEL-PARITY GATE vs `v8-release` (`0.526` LB).

STRICT COMPLIANCE: ZERO sealed H2 (`check_unsealed`), ZERO NIST, ZERO `pc_sids`,
strict 5-fold family-grouped OOF CV on W1, zero tuning on H1 or NP500.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass, replace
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
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    UnifiedBundle,
    load_bundle,
    make_family_folds,
    save_artifact,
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
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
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
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    V8_PI_FEATURES,
    _apply_within_channel_isodiff,
    _attach_fwd_lce_col,
    _attach_isodiff_ik14,
    _avg_bundle,
    _channel_mix_stats,
    _eval_swapguard_phys,
    _mask_scores_to_union64,
)


@dataclass(frozen=True)
class R2ArmSpec:
    name: str
    desc: str
    engine_cols: tuple[str, ...]
    fixed_weights: tuple[float, ...] | None = None
    w_su_inv_ortho: float = 0.0
    additive_phys: bool = False
    use_su: bool = False
    post_isodiff_wc: bool = False
    min_weight_share: float = 0.10


def _v8_w1_plugins() -> list[EnginePlugin]:
    return [
        EnginePlugin(
            "fwd40_tta",
            (DATA / "tmp/v8_release_20261129/export/forward_tta/v40/w1.parquet",),
            {"fwd40_tta_ll": "fwd40_tta_ll", "fwd40_stock_ll": "fwd40_stock_ll", "fwd40_unm_sum": "fwd40_unm_sum"},
            replace_existing=True,
        ),
        EnginePlugin(
            "fwd45_tta",
            (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/w1.parquet",),
            {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"},
            replace_existing=True,
        ),
        EnginePlugin(
            "e2e_tta",
            (DATA / "tmp/e2e_tta_20261129/export/e2e_tta/w1.parquet",),
            {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock", "e2e_p_absent": "e2e_p_absent"},
            replace_existing=True,
        ),
        EnginePlugin(
            "tc_tta",
            (DATA / "tmp/e2e_tta_20261129/export/treecross_tta/w1.parquet",),
            {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"},
            replace_existing=True,
        ),
    ]


def _attach_extra_upgraded(
    df: pl.DataFrame,
    *,
    e2ev2_path: Path,
    e2ev2_step_path: Path | None,
    tcv3_path: Path,
    fwd5_path: Path,
    fwd6_path: Path,
    iso_path: Path,
) -> pl.DataFrame:
    """Attach upgraded pure-physics engines cleanly ALONGSIDE v8 clean-corpus engines (never overwriting e2e_score or tc_rag!)."""
    out = apply_plugins(
        df,
        [
            EnginePlugin(
                "e2ev2",
                (check_unsealed(e2ev2_path),),
                {"e2e_v2_score": "e2e_v2_score"},
                replace_existing=True,
            ),
            EnginePlugin(
                "tcv3",
                (check_unsealed(tcv3_path),),
                {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"},
                replace_existing=True,
            ),
        ],
    )[0]
    if e2ev2_step_path is not None and e2ev2_step_path.is_file():
        out, _ = _splice_e2e_stepped(out, e2ev2_step_path, target_col="e2e_v2_score")
    out = _attach_fwd_lce_col(out, fwd5_path, dst_prefix="fwd5")
    out = _attach_fwd_lce_col(out, fwd6_path, dst_prefix="fwd6")
    out = _attach_isodiff_ik14(out, iso_path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v13_v8contract_cleanlib_20261204/r2")
    ap.add_argument("--export-bundle", type=Path, default=_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/4] Loading W1, H1, NP500 with clean-corpus v8 + upgraded pure-physics engines...", flush=True)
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

        # Arm 0: Exact deployed v8-release (0.526 LB)
        v8_bundle = load_bundle(check_unsealed(V8_E0_DIR / "model_bundle.json"))
        w1_v8_arch = pl.read_parquet(check_unsealed(V8_E0_DIR / "w1_paired_rr.parquet")).sort("qid")
        rr_w1_v8 = (
            w1_p.owners.select("qid")
            .join(w1_v8_arch, on="qid", how="left", validate="1:1", maintain_order="left")["candidate_rr"]
            .to_numpy()
            .astype(np.float64)
        )
        sc_w1_v8, diag_w1_v8 = score_bundle(w1_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_h1_v8, diag_h1_v8 = score_bundle(h1_p.slots, v8_bundle, sf_w, arm="arm2")
        sc_np_v8, diag_np_v8 = score_bundle(np_p.slots, v8_bundle, sf_w, arm="arm2")
        top_w1_v8, km = issue_top25_from_scores(w1_p.slots, sc_w1_v8, km, workers=args.workers)
        top_h1_v8, km = issue_top25_from_scores(h1_p.slots, sc_h1_v8, km, workers=args.workers)
        top_np_v8, km = issue_top25_from_scores(np_p.slots, sc_np_v8, km, workers=args.workers)
        rr_h1_v8, _, km = eval_issued_rr(top_h1_v8, h1_p.owners, km, workers=args.workers)
        rr_np_v8, _, km = eval_issued_rr(top_np_v8, np_p.owners, km, workers=args.workers)
        ch_w1_v8 = _channel_mix_stats(w1_p.slots, sc_w1_v8, top_w1_v8, km)
        ch_h1_v8 = _channel_mix_stats(h1_p.slots, sc_h1_v8, top_h1_v8, km)
        ch_np_v8 = _channel_mix_stats(np_p.slots, sc_np_v8, top_np_v8, km)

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

        v8_w1_sl = _full_w1_slices(rr_w1_v8)
        v8_np_st = _np500_strata_mrr(rr_np_v8, np_strata)
        v8_bmg = compute_bmg_scalar(
            w1_rr=rr_w1_v8, w1_owners=w1_p.owners, h1_rr=rr_h1_v8, np500_rr=rr_np_v8, protocol_meta=proto, cfg=bcfg
        )["bmg"]
        print(
            f"  [ARM 0 v8-release (0.526 LB)] BMG={v8_bmg:.5f} | W1={v8_w1_sl['all']:.5f} "
            f"(EnvNP={v8_w1_sl['envnp']:.5f} DB={v8_w1_sl['envnp_db']:.5f} C1={v8_w1_sl['C1']:.5f} "
            f"C2={v8_w1_sl['C2']:.5f} C3={v8_w1_sl['C3']:.5f} C3np={v8_w1_sl['C3_np']:.5f} C3lib={v8_w1_sl['C3_lib']:.5f}) | "
            f"H1={rr_h1_v8.mean():.5f} | NP500={v8_np_st['all']:.5f} "
            f"(Na={v8_np_st['has_na']:.5f} Neg={v8_np_st['has_neg']:.5f} CE0={v8_np_st['ce_absent']:.5f})",
            flush=True,
        )

        # Attach upgraded engines ALONGSIDE v8 clean-corpus engines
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

        # SpecUni 5m NoRAG ONLY (100% RAG-free, NEVER specuni_p_absent!)
        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_norag", "specuni_fwd"
        )
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_norag", "specuni_fwd"
        )
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES).select(
            "qid", "ik14", "specuni_norag", "specuni_fwd"
        )
        w1_sl_su = w1_sl.join(su_w1, on=["qid", "ik14"], how="left", maintain_order="left")
        h1_sl_su = h1_sl.join(su_h1, on=["qid", "ik14"], how="left", maintain_order="left")
        np_sl_su = np_sl.join(su_np, on=["qid", "ik14"], how="left", maintain_order="left")
        del w1_keys, w1_pm, h1_keys, h1_pm, np_keys, np_pm, su_w1, su_h1, su_np
        gc.collect()

        # SwapGuard tables with BOTH v8 clean engines AND upgraded pure-physics engines!
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, _ = load_swapguard_tables(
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
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)
        sg_r = sg_r.join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left")

        arms: list[R2ArmSpec] = [
            # R1: Ultra-lean ZeroSU — v8 clean-corpus E2E-v10.2 + TC-v7b + upgraded Dual-Forward (Fwd5-LCE + Fwd6b-LCE + Fwd4.5)
            R2ArmSpec(
                name="r1a_v8clean_fwd13",
                desc="ZeroSU Ultra-Lean: v8 clean-corpus E2E-v10.2 + TC-v7b + Dual-Forward (50/50 Fwd5+Fwd6b + Fwd4.5), resid",
                engine_cols=("e2e_score", "tc_rag", "fwd_v13_family"),
                min_weight_share=0.15,
            ),
            R2ArmSpec(
                name="r1b_v8clean_fwd13_add",
                desc="ZeroSU Ultra-Lean: v8 clean-corpus E2E-v10.2 + TC-v7b + Dual-Forward (50/50 Fwd5+Fwd6b + Fwd4.5), additive_phys",
                engine_cols=("e2e_score", "tc_rag", "fwd_v13_family"),
                additive_phys=True,
                min_weight_share=0.15,
            ),
            R2ArmSpec(
                name="r1c_v8clean_fwdall4",
                desc="ZeroSU Quad-Forward: v8 clean-corpus E2E-v10.2 + TC-v7b + Quad-Forward (Fwd4.0+Fwd5+Fwd6b+Fwd4.5), resid",
                engine_cols=("e2e_score", "tc_rag", "fwd_v13_all4_family"),
                min_weight_share=0.15,
            ),
            R2ArmSpec(
                name="r1d_v8clean_fwdall4_add",
                desc="ZeroSU Quad-Forward: v8 clean-corpus E2E-v10.2 + TC-v7b + Quad-Forward (Fwd4.0+Fwd5+Fwd6b+Fwd4.5), additive_phys",
                engine_cols=("e2e_score", "tc_rag", "fwd_v13_all4_family"),
                additive_phys=True,
                min_weight_share=0.15,
            ),
            # R2: Dual-E2E ZeroSU — add ZeroCE E2E-v2 stepped-CE alongside v8 clean-corpus E2E-v10.2 + TC-v7b + Dual-Forward
            R2ArmSpec(
                name="r2a_duale2e_fwd13",
                desc="ZeroSU Dual-E2E: E2E-v10.2 + E2E-v2 stepped + TC-v7b + Dual-Forward (Fwd5+Fwd6b+Fwd4.5), resid",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
                min_weight_share=0.12,
            ),
            R2ArmSpec(
                name="r2b_duale2e_fwd13_add",
                desc="ZeroSU Dual-E2E: E2E-v10.2 + E2E-v2 stepped + TC-v7b + Dual-Forward (Fwd5+Fwd6b+Fwd4.5), additive_phys",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
                additive_phys=True,
                min_weight_share=0.12,
            ),
            R2ArmSpec(
                name="r2c_duale2e_fwdall4_add",
                desc="ZeroSU Dual-E2E + Quad-Forward: E2E-v10.2 + E2E-v2 stepped + TC-v7b + Fwd4.0/5/6b/4.5, additive_phys",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_all4_family"),
                additive_phys=True,
                min_weight_share=0.12,
            ),
            # R3: Dual-E2E + TC-v3 NoRAG ZeroSU
            R2ArmSpec(
                name="r3a_duale2e_tcv3nr_fwd13_add",
                desc="ZeroSU Full-PurePhys: E2E-v10.2 + E2E-v2 stepped + TC-v7b + TC-v3 NoRAG + Dual-Forward, additive_phys",
                engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
                additive_phys=True,
                min_weight_share=0.08,
            ),
            # R4: v8 clean-corpus + Dual-Forward + SpecUni 5m NoRAG (100% RAG-free SpecUni!)
            R2ArmSpec(
                name="r4a_v8clean_fwd13_su5nr",
                desc="CleanLib + SpecUni 5m NoRAG: E2E-v10.2 + TC-v7b + Dual-Forward + SpecUni 5m NoRAG (+w_su_inv=0.05), resid",
                engine_cols=("specuni_norag", "e2e_score", "tc_rag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                use_su=True,
                min_weight_share=0.10,
            ),
            R2ArmSpec(
                name="r4b_v8clean_fwd13_su5nr_add",
                desc="CleanLib + SpecUni 5m NoRAG: E2E-v10.2 + TC-v7b + Dual-Forward + SpecUni 5m NoRAG (+w_su_inv=0.05), additive_phys",
                engine_cols=("specuni_norag", "e2e_score", "tc_rag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=True,
                use_su=True,
                min_weight_share=0.10,
            ),
            R2ArmSpec(
                name="r4c_v8clean_fwdall4_su5nr_add",
                desc="CleanLib + Quad-Fwd + SpecUni 5m NoRAG: E2E-v10.2 + TC-v7b + Fwd4.0/5/6b/4.5 + SpecUni 5m NoRAG, additive_phys",
                engine_cols=("specuni_norag", "e2e_score", "tc_rag", "fwd_v13_all4_family"),
                w_su_inv_ortho=0.05,
                additive_phys=True,
                use_su=True,
                min_weight_share=0.10,
            ),
            # R5: Full CleanLib + Dual-E2E + Dual-Forward + SpecUni 5m NoRAG
            R2ArmSpec(
                name="r5a_duale2e_fwd13_su5nr_add",
                desc="Full CleanLib + SpecUni 5m NoRAG: E2E-v10.2 + E2E-v2 stepped + TC-v7b + Dual-Fwd + SpecUni 5m NoRAG, additive_phys",
                engine_cols=("specuni_norag", "e2e_score", "e2e_v2_score", "tc_rag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=True,
                use_su=True,
                min_weight_share=0.08,
            ),
            # R6: IsoDiff-v2 ep1 strictly within-channel on top of ZeroSU and +SU5m NoRAG
            R2ArmSpec(
                name="r6a_v8clean_fwd13_add_iso",
                desc="ZeroSU Ultra-Lean (r1b) + IsoDiff-v2 ep1 strictly within-channel Top-8 (OOF alpha)",
                engine_cols=("e2e_score", "tc_rag", "fwd_v13_family"),
                additive_phys=True,
                min_weight_share=0.15,
                post_isodiff_wc=True,
            ),
            R2ArmSpec(
                name="r6b_v8clean_fwd13_su5nr_add_iso",
                desc="CleanLib + SpecUni 5m NoRAG (r4b) + IsoDiff-v2 ep1 strictly within-channel Top-8 (OOF alpha)",
                engine_cols=("specuni_norag", "e2e_score", "tc_rag", "fwd_v13_family"),
                w_su_inv_ortho=0.05,
                additive_phys=True,
                use_su=True,
                min_weight_share=0.10,
                post_isodiff_wc=True,
            ),
        ]

        print(f"\n[2/4] Evaluating {len(arms)} Round-2 arms (strict 5-fold W1 OOF + zero-shot H1/NP500/SG)...", flush=True)
        results: dict[str, dict] = {}
        bundles: dict[str, UnifiedBundle] = {}
        iso_alphas: dict[str, float] = {}

        def _run_arm(
            spec: R2ArmSpec,
            w1_df: pl.DataFrame,
            h1_df: pl.DataFrame,
            np_df: pl.DataFrame,
            *,
            tag: str | None = None,
            pretrained: UnifiedBundle | None = None,
            pretrained_iso: float = 0.0,
        ) -> tuple[dict, UnifiedBundle, float]:
            nonlocal km
            arm_name = tag or spec.name
            ta = time.monotonic()
            if pretrained is None:
                oof_sc = np.full(w1_df.height, np.nan, dtype=np.float64)
                oof_pi_vals: list[float] = []
                oof_wc2_vals: list[float] = []
                fold_phys: list[PurePhysicsModel] = []
                fold_a1: list[Arm1WithinFormulaModel] = []
                fold_a2: list[Arm2CrossChannelInterleave] = []
                fold_iso: list[float] = []

                for f in range(5):
                    tr_r = (row_folds != f) & (row_folds >= 0)
                    va_r = row_folds == f
                    tr_ow = w1_p.owners.filter(pl.Series(w1_folds != f))
                    tr_sl = w1_df.filter(pl.Series(tr_r))
                    va_sl = w1_df.filter(pl.Series(va_r))

                    if spec.fixed_weights is not None:
                        pm = PurePhysicsModel(
                            engine_cols=spec.engine_cols,
                            weights=spec.fixed_weights,
                            alpha_bilat=1.0,
                            w_su_inv_ortho=spec.w_su_inv_ortho,
                            align_partial_coverage=True,
                        )
                    else:
                        pm_mask = tr_r & is_disj_row & is_listed_row
                        pm = PurePhysicsModel.fit(
                            w1_df.filter(pl.Series(pm_mask)),
                            w1_truth[pm_mask],
                            engine_cols=spec.engine_cols,
                            group=("qid", "formula"),
                            alpha_bilat=1.0,
                            l2=0.35,
                            min_weight_share=spec.min_weight_share,
                            w_su_inv_ortho=spec.w_su_inv_ortho,
                        )
                        pm = replace(pm, align_partial_coverage=True)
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
                        use_class_weights=True,
                        fit_hyp_upgrade=True,
                        cross_formula_member=False,
                        additive_phys=spec.additive_phys,
                        score_written_hyp_phys=False,
                        null_safe_f0=False,
                        fit_hyp_fh=False,
                    )
                    fold_a1.append(a1)

                    tr_mod, tr_1b, tr_m, _ = a1.apply_to_slots(
                        tr_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                    )
                    a2 = Arm2CrossChannelInterleave.fit(
                        tr_mod,
                        tr_1b,
                        tr_m,
                        w1_truth[tr_r],
                        tr_ow,
                        c3_absence_damping=1.0,
                        pi_feature_names=V8_PI_FEATURES,
                        e2e_only_p_absent=True,
                    )
                    fold_a2.append(a2)

                    va_mod, va_1b, va_m, va_diag = a1.apply_to_slots(
                        va_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
                    )
                    va_sc, va_qpi = a2.score(va_mod, va_1b, va_m)

                    if spec.post_isodiff_wc:
                        tr_sc, _ = a2.score(tr_mod, tr_1b, tr_m)
                        best_a, best_m = 0.0, -1.0
                        for cand_a in (0.0, 0.08, 0.15, 0.25, 0.35):
                            sc_try = _apply_within_channel_isodiff(tr_mod, tr_sc, cand_a)
                            top_try, km = issue_top25_from_scores(tr_mod, sc_try, km, workers=args.workers)
                            rr_try, _, km = eval_issued_rr(top_try, tr_ow, km, workers=args.workers)
                            if float(rr_try.mean()) > best_m:
                                best_m = float(rr_try.mean())
                                best_a = cand_a
                        fold_iso.append(best_a)
                        va_sc = _apply_within_channel_isodiff(va_mod, va_sc, best_a)

                    oof_sc[va_r] = va_sc
                    oof_pi_vals.append(float(va_qpi["pi"].quantile(0.50)))
                    oof_wc2_vals.append(float(va_diag["w_c2_mean"]))

                bundle = _avg_bundle(fold_phys, fold_a1, fold_a2, version=f"v13-v8contract-{arm_name}")
                sel_iso = float(np.median(fold_iso)) if fold_iso else 0.0
                w1_diag = {"w_c2_mean": round(float(np.mean(oof_wc2_vals)), 4), "pi_p50": round(float(np.mean(oof_pi_vals)), 4)}
            else:
                bundle = pretrained
                sel_iso = pretrained_iso
                oof_sc, wd = score_bundle(w1_df, bundle, sf_w, arm="arm2")
                if sel_iso > 0.0:
                    oof_sc = _apply_within_channel_isodiff(w1_df, oof_sc, sel_iso)
                w1_diag = {"w_c2_mean": round(float(wd["w_c2_mean"]), 4), "pi_p50": round(float(wd["pi_p50"]), 4)}

            top_w1, km = issue_top25_from_scores(w1_df, oof_sc, km, workers=args.workers)
            rr_w1, _, km = eval_issued_rr(top_w1, w1_p.owners, km, workers=args.workers)
            ch_w1 = _channel_mix_stats(w1_df, oof_sc, top_w1, km)

            sc_h1, diag_h1 = score_bundle(h1_df, bundle, sf_w, arm="arm2")
            sc_np, diag_np = score_bundle(np_df, bundle, sf_w, arm="arm2")
            if sel_iso > 0.0:
                sc_h1 = _apply_within_channel_isodiff(h1_df, sc_h1, sel_iso)
                sc_np = _apply_within_channel_isodiff(np_df, sc_np, sel_iso)
            top_h1, km = issue_top25_from_scores(h1_df, sc_h1, km, workers=args.workers)
            top_np, km = issue_top25_from_scores(np_df, sc_np, km, workers=args.workers)
            rr_h1, _, km = eval_issued_rr(top_h1, h1_p.owners, km, workers=args.workers)
            rr_np, _, km = eval_issued_rr(top_np, np_p.owners, km, workers=args.workers)
            ch_h1 = _channel_mix_stats(h1_df, sc_h1, top_h1, km)
            ch_np = _channel_mix_stats(np_df, sc_np, top_np, km)

            w1_sl_res = _full_w1_slices(rr_w1)
            np_st_res = _np500_strata_mrr(rr_np, np_strata)
            bmg = compute_bmg_scalar(
                w1_rr=rr_w1, w1_owners=w1_p.owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg
            )["bmg"]
            sg = _eval_swapguard_phys(bundle.pure_physics, sg_r, sg_p)

            b_w1 = paired_family_bootstrap(rr_w1_v8, rr_w1, w1_fams, draws=args.n_boot)
            b_h1 = paired_family_bootstrap(rr_h1_v8, rr_h1, h1_fams, draws=args.n_boot)
            b_np = paired_family_bootstrap(rr_np_v8, rr_np, np_fams, draws=args.n_boot)

            req_w1 = ("all", "envnp", "envnp_db", "C1", "C2", "C3", "C3_np", "C3_lib")
            w1_deltas = {k: round(w1_sl_res[k] - v8_w1_sl[k], 5) for k in req_w1}
            all_w1_pos = all(w1_sl_res[k] >= v8_w1_sl[k] - 1e-9 for k in req_w1)
            h1_delta = round(float(rr_h1.mean() - rr_h1_v8.mean()), 5)
            np_deltas = {k: round(np_st_res[k] - v8_np_st[k], 5) for k in ("all", "has_na", "has_neg", "ce_absent")}
            all_np_pos = all(np_st_res[k] >= v8_np_st[k] - 1e-9 for k in ("all", "has_na", "has_neg", "ce_absent"))
            dominates_v8 = bool(all_w1_pos and (h1_delta > 0.0) and all_np_pos and sg["gate_pass"])

            rec = {
                "name": arm_name,
                "desc": spec.desc,
                "wall_s": round(time.monotonic() - ta, 2),
                "bmg": round(float(bmg), 5),
                "bmg_vs_v8": round(float(bmg - v8_bmg), 5),
                "w1_slices": w1_sl_res,
                "w1_vs_v8": w1_deltas,
                "w1_boot_vs_v8": b_w1,
                "h1": round(float(rr_h1.mean()), 5),
                "h1_vs_v8": h1_delta,
                "h1_boot_vs_v8": b_h1,
                "np500": np_st_res,
                "np500_vs_v8": np_deltas,
                "np500_boot_vs_v8": b_np,
                "swapguard": sg,
                "dominates_v8": dominates_v8,
                "all_w1_pos": all_w1_pos,
                "all_np_pos": all_np_pos,
                "iso_alpha": sel_iso,
                "params": {
                    "phys_weights": dict(zip(bundle.pure_physics.engine_cols, [round(w, 4) for w in bundle.pure_physics.weights], strict=True)),
                    "w_c2_lo": round(bundle.arm1_within_formula.w_c2_lo, 4),
                    "w_c2_hi": round(bundle.arm1_within_formula.w_c2_hi, 4),
                    "w_phys": round(bundle.arm1_within_formula.w_phys, 4),
                    "hyp_phys_weight": round(bundle.arm1_within_formula.hyp_phys_weight, 4),
                    "w_s2_gap_z": round(bundle.arm1_within_formula.w_s2_gap_z, 4),
                },
                "channel_mix": {
                    "w1": {**w1_diag, **ch_w1},
                    "h1": {"w_c2_mean": round(float(diag_h1["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1["pi_p50"]), 4), **ch_h1},
                    "np500": {"w_c2_mean": round(float(diag_np["w_c2_mean"]), 4), "pi_p50": round(float(diag_np["pi_p50"]), 4), **ch_np},
                },
            }
            dom_tag = (
                "*** DOMINATES-v8 ***"
                if dominates_v8
                else f"REG(w1={[k for k, v in w1_deltas.items() if v < 0]}, np={[k for k, v in np_deltas.items() if v < 0]}, sg={sg['gate_pass']})"
            )
            print(
                f"  [{arm_name:32s}] BMG={rec['bmg']:.5f} ({rec['bmg_vs_v8']:+.5f}) | "
                f"W1={w1_sl_res['all']:.5f} ({w1_deltas['all']:+.5f}) "
                f"EnvNP={w1_deltas['envnp']:+.5f} DB={w1_deltas['envnp_db']:+.5f} "
                f"C1={w1_deltas['C1']:+.5f} C2={w1_deltas['C2']:+.5f} C3={w1_deltas['C3']:+.5f} "
                f"C3np={w1_deltas['C3_np']:+.5f} C3lib={w1_deltas['C3_lib']:+.5f} | "
                f"H1={rec['h1']:.5f} ({h1_delta:+.5f}) | NP={np_st_res['all']:.5f} ({np_deltas['all']:+.5f}, "
                f"Na={np_deltas['has_na']:+.5f} Neg={np_deltas['has_neg']:+.5f} CE0={np_deltas['ce_absent']:+.5f}) | "
                f"SG={sg['right_mrr']:.4f}/{sg['perm_mrr']:.4f}/{sg['median_rho']:.4f} | {dom_tag}",
                flush=True,
            )
            print(
                f"    params={rec['params']['phys_weights']} w_c2=[{rec['params']['w_c2_lo']},{rec['params']['w_c2_hi']}] "
                f"w_phys={rec['params']['w_phys']} hyp_phys={rec['params']['hyp_phys_weight']} iso_a={sel_iso} | "
                f"W1 ch: w_c2={rec['channel_mix']['w1']['w_c2_mean']:.3f} pi50={rec['channel_mix']['w1']['pi_p50']:.4f} "
                f"hyp@1={ch_w1['hyp_at_1']:.4f} mem25={ch_w1['mean25_mem']:.2f} | "
                f"H1 ch: pi50={rec['channel_mix']['h1']['pi_p50']:.4f} hyp@1={ch_h1['hyp_at_1']:.4f} mem25={ch_h1['mean25_mem']:.2f}",
                flush=True,
            )
            return rec, bundle, sel_iso

        for spec in arms:
            w1_d, h1_d, np_d = (w1_sl_su, h1_sl_su, np_sl_su) if spec.use_su else (w1_sl, h1_sl, np_sl)
            rec, bnd, iso_a = _run_arm(spec, w1_d, h1_d, np_d)
            results[spec.name] = rec
            bundles[spec.name] = bnd
            iso_alphas[spec.name] = iso_a
            gc.collect()

        # Arm 4: Union(Top-64 release, Top-64 s2) live slate parity on best ZeroSU and best +SU
        print("\n[3/4] Arm 4 — Exact `Union(Top-64 release, Top-64 s2)` Live Slate Parity Check...", flush=True)
        stage_b_cols = [
            "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
            "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
            "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
            "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
            "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
            "specuni_norag", "specuni_fwd",
            "iso_delta", "iso_gate", "iso_gate_delta",
        ]
        zerosu_cands = [a.name for a in arms if not a.use_su and not a.post_isodiff_wc]
        su_cands = [a.name for a in arms if a.use_su and not a.post_isodiff_wc]
        best_zerosu = max(zerosu_cands, key=lambda n: (results[n]["dominates_v8"], results[n]["bmg"]))
        best_su = max(su_cands, key=lambda n: (results[n]["dominates_v8"], results[n]["bmg"]))
        spec_by_name = {a.name: a for a in arms}
        for cname in (best_zerosu, best_su):
            sp = spec_by_name[cname]
            w1_d, h1_d, np_d = (w1_sl_su, h1_sl_su, np_sl_su) if sp.use_su else (w1_sl, h1_sl, np_sl)
            w1_u64 = _mask_scores_to_union64(w1_d, stage_b_cols)
            h1_u64 = _mask_scores_to_union64(h1_d, stage_b_cols)
            np_u64 = _mask_scores_to_union64(np_d, stage_b_cols)
            rec_z, _, _ = _run_arm(
                sp, w1_u64, h1_u64, np_u64,
                tag=f"u64_transfer_{cname}",
                pretrained=bundles[cname],
                pretrained_iso=iso_alphas[cname],
            )
            results[rec_z["name"]] = rec_z
            del w1_u64, h1_u64, np_u64
            gc.collect()

        # Save all candidate bundles cleanly (convert Path -> str!)
        print("\n[4/4] Saving bundles & full Round-2 report...", flush=True)
        bnd_dir = args.out_dir / "bundles"
        bnd_dir.mkdir(parents=True, exist_ok=True)
        for nm, bnd in bundles.items():
            payload = {
                "version": str(bnd.version),
                "slot_fill_weights": str(bnd.slot_fill_weights_rel),
                "pure_physics": bnd.pure_physics.to_dict(),
                "arm1_within_formula": bnd.arm1_within_formula.to_dict(),
                "arm2_cross_channel": bnd.arm2_cross_channel.to_dict(),
            }
            save_artifact(bnd_dir / f"{nm}.json", payload)

        dom_arms = [n for n, r in results.items() if r["dominates_v8"] and not n.startswith("u64_transfer_")]
        best_overall = max(dom_arms, key=lambda n: results[n]["bmg"]) if dom_arms else best_su

        report = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "arm0_v8_release": {
                "bmg": round(float(v8_bmg), 5),
                "w1_slices": v8_w1_sl,
                "h1": round(float(rr_h1_v8.mean()), 5),
                "np500": v8_np_st,
                "channel_mix": {
                    "w1": {"w_c2_mean": round(float(diag_w1_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_w1_v8["pi_p50"]), 4), **ch_w1_v8},
                    "h1": {"w_c2_mean": round(float(diag_h1_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_h1_v8["pi_p50"]), 4), **ch_h1_v8},
                    "np500": {"w_c2_mean": round(float(diag_np_v8["w_c2_mean"]), 4), "pi_p50": round(float(diag_np_v8["pi_p50"]), 4), **ch_np_v8},
                },
            },
            "best_zerosu": best_zerosu,
            "best_su": best_su,
            "best_overall": best_overall,
            "dominating_arms": dom_arms,
            "arms": results,
        }
        rep_p = args.out_dir / "v13_v8contract_r2_report.json"
        save_artifact(rep_p, report)
        print(
            f"\nCOMPLETE in {report['wall_s']}s | dominating_arms={dom_arms} | "
            f"best_zerosu={best_zerosu} | best_su={best_su} | best_overall={best_overall}",
            flush=True,
        )
        print(f"Report saved to {rep_p}", flush=True)


if __name__ == "__main__":
    main()
