"""Evaluate IsoDiff-v3 (and IsoDiff-v2 Ep1 baseline) stacked WITHIN-CHANNEL (channel_factored=True)
on the exported `v12-Grand` Champion (`configs/v12_grand_bundle.json`, strict 5-fold family-grouped OOF W1
+ zero-shot H1, NP500, SwapGuard, BMG, and 5,000-draw paired family-cluster bootstraps; ZERO sealed H2).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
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
    IsoDiffArbitrationConfig,
    apply_isodiff_v2_arbitration,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
    extract_query_acquisition_features,
    make_family_folds,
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
    _eval_swapguard,
    _load_np500_strata,
    _v11_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
    _eval_swapguard_with_isodiff,
    _np500_strata_mrr,
)
from scripts.v12_grand.fit_select_v12_grand_final import _exact_k96_w1_plugins  # noqa: E402
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
    _load_swapguard_specuni_v12,
)


def _zero_ce_mask(owners: pl.DataFrame, qdf: pl.DataFrame, st: SpectrumStore) -> np.ndarray:
    ce = st.ce
    has_ce_sc = (np.isfinite(ce) & (ce > 0.0)).any(axis=-1)
    q_to_sps = {int(q): [int(s) for s in (sps or ())] for q, sps in qdf.iter_rows()}
    m = np.zeros(owners.height, dtype=bool)
    for i, q in enumerate(owners["qid"].to_list()):
        sps = q_to_sps.get(int(q), [])
        m[i] = (len(sps) > 0) and (not any(bool(has_ce_sc[s]) for s in sps if 0 <= s < len(has_ce_sc)))
    return m


def _eval_one_isodiff_arm(
    name: str,
    eval_dir: Path,
    bundle: CommonKeyBundle,
    base_lps: dict[str, np.ndarray],
    base_rrs: dict[str, np.ndarray],
    w1_c: pl.DataFrame,
    w1_owners: pl.DataFrame,
    w1_folds: np.ndarray,
    w1_0ce: np.ndarray,
    h1_c: pl.DataFrame,
    h1_owners: pl.DataFrame,
    np_c: pl.DataFrame,
    np_owners: pl.DataFrame,
    np_strata: dict[str, np.ndarray],
    sg_r: pl.DataFrame,
    sg_p: pl.DataFrame,
    proto: pl.DataFrame,
    bcfg: BoardGateConfig,
    km: dict[str, str],
    workers: int,
    *,
    channel_factored: bool = True,
    c1_min_prob: float = 0.80,
    c1_grid: tuple[float, ...] | None = None,
    score_col: str = "iso_gate_delta",
    alpha_grid: tuple[float, ...] = (0.0, 0.10, 0.18, 0.25, 0.35, 0.50),
    n_boot: int = 5000,
) -> tuple[dict, dict[str, str]]:
    w1_iso, cov_w1 = _attach_isodiff_scores(w1_c, check_unsealed(eval_dir / "w1_isodiff.parquet"))
    h1_iso, cov_h1 = _attach_isodiff_scores(h1_c, check_unsealed(eval_dir / "h1_isodiff.parquet"))
    np_iso, cov_np = _attach_isodiff_scores(np_c, check_unsealed(eval_dir / "np500_isodiff.parquet"))

    w1_bw = compute_board_w1_weights(w1_owners, proto, cfg=bcfg)
    c1_vals = tuple(float(c) for c in c1_grid) if c1_grid is not None else (float(c1_min_prob),)
    grid_pairs: list[tuple[float, float]] = [(0.0, c1_vals[0])] + [
        (float(a), float(c)) for a in alpha_grid if float(a) > 0.0 for c in c1_vals
    ]
    rr_by_ac: dict[tuple[float, float], np.ndarray] = {}
    for a, c_min in grid_pairs:
        cfg_a = IsoDiffArbitrationConfig(
            enabled=(a > 0.0),
            alpha=float(a),
            mode="bayes_renorm",
            score_col=score_col,
            top_k=8,
            protect_c1=True,
            c1_min_prob=float(c_min),
            channel_factored=bool(channel_factored),
        )
        lp_a, _ = apply_isodiff_v2_arbitration(w1_iso, base_lps["w1"], cfg_a)
        top_a, km = issue_top25_from_scores(w1_iso, lp_a, km, workers=workers)
        rr_a, _, km = eval_issued_rr(top_a, w1_owners, km, workers=workers)
        rr_by_ac[(a, c_min)] = rr_a

    oof_rr = np.zeros(w1_owners.height, dtype=np.float64)
    fold_as: list[float] = []
    fold_c1s: list[float] = []
    for f in range(5):
        tr_q, va_q = w1_folds != f, w1_folds == f
        best_a, best_c = max(grid_pairs, key=lambda ac: float(np.sum(w1_bw[tr_q] * rr_by_ac[ac][tr_q])))
        fold_as.append(float(best_a))
        fold_c1s.append(float(best_c))
        oof_rr[va_q] = rr_by_ac[(best_a, best_c)][va_q]

    full_a, full_c1 = max(grid_pairs, key=lambda ac: float(np.sum(w1_bw * rr_by_ac[ac])))
    # Also evaluate fixed alpha=0.15/0.25/0.35 and full_a on H1, NP500, SwapGuard!
    cfg_full = IsoDiffArbitrationConfig(
        enabled=(full_a > 0.0),
        alpha=float(full_a),
        mode="bayes_renorm",
        score_col=score_col,
        top_k=8,
        protect_c1=True,
        c1_min_prob=float(full_c1),
        channel_factored=bool(channel_factored),
    )
    lp_h1, d_h1 = apply_isodiff_v2_arbitration(h1_iso, base_lps["h1"], cfg_full)
    lp_np, d_np = apply_isodiff_v2_arbitration(np_iso, base_lps["np500"], cfg_full)
    top_h1, km = issue_top25_from_scores(h1_iso, lp_h1, km, workers=workers)
    top_np, km = issue_top25_from_scores(np_iso, lp_np, km, workers=workers)
    rr_h1, _, km = eval_issued_rr(top_h1, h1_owners, km, workers=workers)
    rr_np, _, km = eval_issued_rr(top_np, np_owners, km, workers=workers)

    sg_res = _eval_swapguard_with_isodiff(
        bundle.pure_physics,
        sg_r,
        sg_p,
        check_unsealed(eval_dir / "sg_right_isodiff.parquet"),
        check_unsealed(eval_dir / "sg_perm_isodiff.parquet"),
        alpha=float(full_a),
        score_col=score_col,
    )
    bmg = compute_bmg_scalar(w1_rr=oof_rr, w1_owners=w1_owners, h1_rr=rr_h1, np500_rr=rr_np, protocol_meta=proto, cfg=bcfg)
    gate_vs_base = evaluate_board_matched_gate(
        w1_rr=oof_rr, w1_owners=w1_owners,
        h1_rr=rr_h1, h1_owners=h1_owners,
        np500_rr=rr_np, np500_owners=np_owners,
        swapguard=sg_res,
        baseline=base_rrs,
        protocol_meta=proto, cfg=bcfg, draws=n_boot,
    )
    w1_fam = w1_owners["family"].to_numpy()
    h1_fam = h1_owners["family"].to_numpy()
    np_fam = np_owners["family"].to_numpy()
    c3_m = (w1_owners["cls"] == "C3").to_numpy()
    env_m = (w1_owners["pool"] == "np").to_numpy()

    # Fixed alpha sweep on H1 & W1 & NP500 for transparency
    fixed_sweep = {}
    for a_fix in (0.15, 0.25, 0.35):
        cfg_x = IsoDiffArbitrationConfig(
            enabled=True, alpha=a_fix, mode="bayes_renorm", score_col=score_col,
            top_k=8, protect_c1=True, c1_min_prob=float(full_c1), channel_factored=bool(channel_factored),
        )
        lp_hx, _ = apply_isodiff_v2_arbitration(h1_iso, base_lps["h1"], cfg_x)
        lp_nx, _ = apply_isodiff_v2_arbitration(np_iso, base_lps["np500"], cfg_x)
        lp_wx, _ = apply_isodiff_v2_arbitration(w1_iso, base_lps["w1"], cfg_x)
        th, km = issue_top25_from_scores(h1_iso, lp_hx, km, workers=workers)
        tn, km = issue_top25_from_scores(np_iso, lp_nx, km, workers=workers)
        tw, km = issue_top25_from_scores(w1_iso, lp_wx, km, workers=workers)
        rh, _, km = eval_issued_rr(th, h1_owners, km, workers=workers)
        rn, _, km = eval_issued_rr(tn, np_owners, km, workers=workers)
        rw, _, km = eval_issued_rr(tw, w1_owners, km, workers=workers)
        bx = compute_bmg_scalar(w1_rr=rw, w1_owners=w1_owners, h1_rr=rh, np500_rr=rn, protocol_meta=proto, cfg=bcfg)
        fixed_sweep[str(a_fix)] = {
            "bmg": round(float(bx["bmg"]), 5),
            "w1_all_boot": paired_family_bootstrap(base_rrs["w1"], rw, w1_fam, draws=n_boot, seed=100),
            "w1_c3_boot": paired_family_bootstrap(base_rrs["w1"][c3_m], rw[c3_m], w1_fam[c3_m], draws=n_boot, seed=101),
            "w1_0ce_boot": paired_family_bootstrap(base_rrs["w1"][w1_0ce], rw[w1_0ce], w1_fam[w1_0ce], draws=n_boot, seed=102),
            "w1_envnp_boot": paired_family_bootstrap(base_rrs["w1"][env_m], rw[env_m], w1_fam[env_m], draws=n_boot, seed=103),
            "h1_boot": paired_family_bootstrap(base_rrs["h1"], rh, h1_fam, draws=n_boot, seed=104),
            "np500_boot": paired_family_bootstrap(base_rrs["np500"], rn, np_fam, draws=n_boot, seed=105),
        }

    rec = {
        "arm": name,
        "channel_factored": bool(channel_factored),
        "c1_min_prob": float(full_c1),
        "fold_c1_min_probs": fold_c1s,
        "score_col": score_col,
        "fold_alphas": fold_as,
        "full_alpha": float(full_a),
        "coverage": {"w1": cov_w1, "h1": cov_h1, "np500": cov_np},
        "diag": {"h1": d_h1, "np500": d_np},
        "bmg": bmg,
        "w1_slices": _detailed_w1_slices(oof_rr, w1_owners),
        "w1_0ce_boot": paired_family_bootstrap(base_rrs["w1"][w1_0ce], oof_rr[w1_0ce], w1_fam[w1_0ce], draws=n_boot, seed=11),
        "w1_c3_boot": paired_family_bootstrap(base_rrs["w1"][c3_m], oof_rr[c3_m], w1_fam[c3_m], draws=n_boot, seed=12),
        "w1_envnp_boot": paired_family_bootstrap(base_rrs["w1"][env_m], oof_rr[env_m], w1_fam[env_m], draws=n_boot, seed=13),
        "h1_boot": paired_family_bootstrap(base_rrs["h1"], rr_h1, h1_fam, draws=n_boot, seed=14),
        "np500_boot": paired_family_bootstrap(base_rrs["np500"], rr_np, np_fam, draws=n_boot, seed=15),
        "np500_strata": _np500_strata_mrr(rr_np, np_strata),
        "swapguard": sg_res,
        "gate_vs_v12_grand": gate_vs_base,
        "fixed_alpha_sweep": fixed_sweep,
    }
    return rec, km


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=_REPO_ROOT / "configs/v12_grand_bundle.json")
    ap.add_argument("--v3-eval-dirs", nargs="+", required=True, help="Pairs of name=dir (e.g. v3_ep1=/path/to/eval)")
    ap.add_argument("--include-v2-ep1", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()
    bundle = CommonKeyBundle.load(check_unsealed(args.bundle))

    with Scope() as scope:
        print(f"[v12-Grand Stack] Loading bundle {bundle.version} + unsealed panels (ZERO H2)...", flush=True)
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
        sgp_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))

        w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
        h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
        np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
        w1_0ce = _zero_ce_mask(w1_base.owners, w1_qdf, w1_st)

        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        sgp_acq = extract_query_acquisition_features(sgp_qdf, np_st)
        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        # Build exact K=96 W1 + H1 + NP500 + SwapGuard panels matching v12-Grand champion
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r_base, sg_p_base, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (V11_CACHE / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"phys_e2e_tta": "e2e_score", "score_fast": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_f_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_f_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_su_r = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "right", include_v29=False)
        sg_su_p = _load_swapguard_specuni_v12(V11_CACHE, V12_CACHE, "perm", include_v29=False)
        sg_r = _attach_fwd5_lce(
            _attach_acq_features(sg_r_base.join(sg_f_r, on=["qid", "ik14"], how="left", maintain_order="left"), np_acq)
            .join(sg_su_r, on=["qid", "ik14"], how="left", maintain_order="left"),
            V12_CACHE / "fwd5_lce_sg_right.parquet",
        )
        sg_p = _attach_fwd5_lce(
            _attach_acq_features(sg_p_base.join(sg_f_p, on=["qid", "ik14"], how="left", maintain_order="left"), sgp_acq)
            .join(sg_su_p, on=["qid", "ik14"], how="left", maintain_order="left"),
            V12_CACHE / "fwd5_lce_sg_perm.parquet",
        )

        w1_plug, _ = apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))
        h1_plug, _ = apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))
        np_plug, _ = apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))
        w1_plug = _attach_acq_features(w1_plug, w1_acq)
        h1_plug = _attach_acq_features(h1_plug, h1_acq)
        np_plug = _attach_acq_features(np_plug, np_acq)

        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)

        w1_s = _attach_fwd5_lce(_attach_fh_su_basin(w1_plug, V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
        h1_s = _attach_fwd5_lce(_attach_fh_su_basin(h1_plug, V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
        np_s = _attach_fwd5_lce(_attach_fh_su_basin(np_plug, V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")

        km: dict[str, str] = {}
        w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
        h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
        np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
        w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)

        # Score exact exported v12-Grand champion bundle baseline
        lp_w1, _, _ = bundle.common_key_posterior.score(w1_c, bundle.arm1_within_formula, sf_w, bundle.novelty_model, query_meta=w1_qmeta)
        lp_h1, _, _ = bundle.common_key_posterior.score(h1_c, bundle.arm1_within_formula, sf_w, bundle.novelty_model, query_meta=h1_qmeta)
        lp_np, _, _ = bundle.common_key_posterior.score(np_c, bundle.arm1_within_formula, sf_w, bundle.novelty_model, query_meta=np_qmeta)
        top_w1, km = issue_top25_from_scores(w1_c, lp_w1, km, workers=args.workers)
        top_h1, km = issue_top25_from_scores(h1_c, lp_h1, km, workers=args.workers)
        top_np, km = issue_top25_from_scores(np_c, lp_np, km, workers=args.workers)
        rr_w1_b, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
        rr_h1_b, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
        rr_np_b, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
        bmg_b = compute_bmg_scalar(w1_rr=rr_w1_b, w1_owners=w1_base.owners, h1_rr=rr_h1_b, np500_rr=rr_np_b, protocol_meta=proto, cfg=bcfg)
        sg_b = _eval_swapguard(bundle.pure_physics, sg_r, sg_p)

        base_lps = {"w1": lp_w1, "h1": lp_h1, "np500": lp_np}
        base_rrs = {"w1": rr_w1_b, "h1": rr_h1_b, "np500": rr_np_b}
        base_rec = {
            "version": bundle.version,
            "bmg": bmg_b,
            "w1_slices": _detailed_w1_slices(rr_w1_b, w1_base.owners),
            "w1_0ce_mrr": round(float(rr_w1_b[w1_0ce].mean()), 5),
            "h1_mrr": round(float(rr_h1_b.mean()), 5),
            "np500_strata": _np500_strata_mrr(rr_np_b, np_strata),
            "swapguard": sg_b,
        }
        print(
            f"  [BASE v12-Grand] BMG={bmg_b['bmg']:.5f} W1_C3={base_rec['w1_slices']['C3']:.5f} "
            f"W1_0CE={base_rec['w1_0ce_mrr']:.5f} EnvNP={base_rec['w1_slices']['envnp']:.5f} "
            f"H1={base_rec['h1_mrr']:.5f} NP500={base_rec['np500_strata']['all']:.5f} "
            f"SG={sg_b['perm_mrr']:.4f}/{sg_b['median_rho']:.4f}",
            flush=True,
        )

        arm_specs: list[tuple[str, Path]] = []
        if args.include_v2_ep1:
            arm_specs.append(("isodiff_v2_ep1", DATA / "tmp/isodiff_v2_20261203/run_v1/eval_ep1_full"))
        for item in args.v3_eval_dirs:
            nm, p_str = item.split("=", 1)
            arm_specs.append((nm, Path(p_str)))

        arms_out = {}
        for nm, edir in arm_specs:
            mode_specs: list[tuple[str, bool, float, tuple[float, ...] | None]] = [
                ("within_ch", True, 0.80, None),
                ("within_ch_c1oof", True, 0.80, (0.35, 0.50, 0.80)),
                ("joint_ch", False, 0.80, None),
            ]
            for suffix, cf_mode, c1_p, c1_g in mode_specs:
                tag = f"{nm}_{suffix}"
                rec, km = _eval_one_isodiff_arm(
                    tag, edir, bundle, base_lps, base_rrs,
                    w1_c, w1_base.owners, w1_folds, w1_0ce,
                    h1_c, h1_base.owners,
                    np_c, np_base.owners, np_strata,
                    sg_r, sg_p, proto, bcfg, km, args.workers,
                    channel_factored=cf_mode,
                    c1_min_prob=c1_p,
                    c1_grid=c1_g,
                    n_boot=args.n_boot,
                )
                arms_out[tag] = rec
                print(
                    f"  [{tag:30s}] a={rec['full_alpha']:.2f} c1={rec['c1_min_prob']:.2f} | BMG={rec['bmg']['bmg']:.5f} ({rec['bmg']['bmg']-bmg_b['bmg']:+.5f}) "
                    f"C1={rec['w1_slices']['C1']:.5f} C3={rec['w1_slices']['C3']:.5f} ({rec['w1_c3_boot']['delta']:+.5f}) "
                    f"W1_0CE={rec['w1_0ce_boot']['delta']:+.5f} "
                    f"EnvNP={rec['w1_slices']['envnp']:.5f} "
                    f"H1={rec['h1_boot']['arm']:.5f} ({rec['h1_boot']['delta']:+.5f}) "
                    f"NP500={rec['np500_boot']['arm']:.5f} ({rec['np500_boot']['delta']:+.5f}) "
                    f"| SG={'PASS' if rec['swapguard']['gate_pass'] else 'FAIL'} ({rec['swapguard']['perm_mrr']:.4f}/{rec['swapguard']['median_rho']:.4f})",
                    flush=True,
                )

        rep = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "baseline_v12_grand": base_rec,
            "arms": arms_out,
        }
        (out_dir / "v12_grand_stack_report.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(f"Saved {out_dir / 'v12_grand_stack_report.json'} in {rep['wall_s']}s", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
