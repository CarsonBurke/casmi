"""Fit strictly W1 5-fold family-grouped OOF `C3GateDBModel` & `Pass2DisplacementModel` for `v14-specworld-clean-issuer`.

Uses ONLY `v13-v8contract`'s scale-invariant RAG-free DB features + pairwise `anchor_pass2_pure_physics`
(`Fwd5-LCE + Fwd6b-LCE + Fwd4.5`) + `C1BagGraphMatcher v4` (`library_open_v2`). ZERO H1/NP500/z_np/H2 fitting!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT if (_REPO_ROOT / "data/library_open_v2").exists() else _REPO_ROOT.parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.board_gate import BoardGateConfig, load_w1_protocol_meta  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.displacement import (  # noqa: E402
    DEFAULT_C3_GATE_FEATURES,
    DEFAULT_P2_DISP_FEATURES,
    Top25DisplacementConfig,
    compute_clean_c3_gate_features,
    fit_clean_c3_gate_model,
    fit_pass2_displacement_model,
    predict_clean_c3_gate,
)
from casmi.v8_unify.pass2_clean import anchor_pass2_pure_physics  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    _build_truth_mask,
    _v8_e0_plugins,
)
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    DEFAULT_STEPPED_DIR,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
)
from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import (  # noqa: E402
    FWD6B_DIR,
    _mask_scores_to_union64,
)
from scripts.v13_gate.fit_eval_v13_v8contract_r2 import (  # noqa: E402
    _attach_extra_upgraded,
    _v8_w1_plugins,
)

C1_OPEN2_DIR = DATA / "tmp/c1_bag_graph_v4_20261205"


def _attach_fh_gap(slots: pl.DataFrame, fh_path: Path) -> pl.DataFrame:
    if not fh_path.is_file():
        return slots.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("fh_gap"))
    fh = pl.read_parquet(check_unsealed(fh_path)).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("formula").cast(pl.String),
        pl.col("fh_logp").cast(pl.Float64).fill_nan(None),
    )
    top_fh = fh.group_by("qid").agg(pl.col("fh_logp").max().alias("__fh_top"))
    fh_g = (
        fh.join(top_fh, on="qid", how="left")
        .with_columns((pl.col("fh_logp") - pl.col("__fh_top")).clip(-4.0, 0.0).fill_null(-4.0).alias("fh_gap"))
        .group_by(["qid", "formula"])
        .agg(pl.col("fh_gap").max())
    )
    out = slots.with_columns(pl.col("qid").cast(pl.Int64)).join(
        fh_g, on=["qid", "formula"], how="left", maintain_order="left"
    )
    return out.with_columns(pl.col("fh_gap").fill_null(-2.0).cast(pl.Float64))


def _build_q_p2_features(
    slots: pl.DataFrame,
    base_sc: np.ndarray,
    u_mem_sc: np.ndarray,
    c1_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build both DB-only gate features and simulated Pass-2 features using exact `anchor_pass2_pure_physics`."""
    is_mem = (slots["member"].fill_null(False) & ~slots["written"].fill_null(False)).to_numpy()
    db_df = slots.filter(pl.Series(is_mem))
    hyp_df = slots.filter(pl.Series(~is_mem))
    db_anc, hyp_anc = anchor_pass2_pure_physics(db_df, hyp_df)

    # Map anchored p2_phys_score back to full slots array
    full_phys = np.full(slots.height, np.nan, dtype=np.float64)
    full_phys[is_mem] = db_anc["p2_phys_score"].to_numpy()
    full_phys[~is_mem] = hyp_anc["p2_phys_score"].to_numpy()

    q_db = compute_clean_c3_gate_features(
        slots,
        base_sc,
        c1_df=c1_df,
        phys_scores=full_phys,
        u_member_scores=u_mem_sc,
        c1_min_peaks=2,
    )

    # Top-1 and Top-2 scored hypotheses per query (simulating Stage-B-scored Pass-2 written candidates!)
    hyp_fin = hyp_anc.filter(pl.col("p2_phys_score").is_finite())
    if "fh_gap" not in hyp_fin.columns:
        hyp_fin = hyp_fin.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("fh_gap"))
    hyp_fin = hyp_fin.with_columns(
        (pl.col("p2_phys_score") + 0.25 * pl.col("fh_gap").fill_null(0.0)).alias("__rscore")
    ).sort(["qid", "__rscore", "ik14"], descending=[False, True, False], nulls_last=True)

    h_stats = hyp_fin.group_by("qid").agg(
        h1_phys=pl.col("p2_phys_score").first(),
        h2_phys=pl.col("p2_phys_score").slice(1, 1).first(),
        h1_fh_gap=pl.col("fh_gap").first(),
    )
    q_p2 = (
        q_db.join(h_stats, on="qid", how="inner")
        .with_columns(
            # `p2_phys_score` is already EB-shrunk DB sigma units — NEVER divide by `m_sd_phys` a second time!
            h1_vs_mmax_phys=(pl.col("h1_phys") - pl.col("m_max_phys")).clip(-4.0, 4.0).fill_null(0.0),
            h1_margin_phys=(pl.col("h1_phys") - pl.col("h2_phys").fill_null(pl.col("h1_phys") - 1.0))
            .clip(0.0, 4.0)
            .fill_null(0.0),
            h1_fh_gap=pl.col("h1_fh_gap").clip(-4.0, 4.0).fill_null(0.0),
        )
    )
    return q_db, q_p2, hyp_fin


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_c")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()
    v13_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"))

    with Scope() as scope:
        w1_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
        h1_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        np_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        for _p in (w1_p, h1_p, np_p):
            drop_v8 = [c for c in ("w5_q", "fwd44_ll") if c in _p.slots.columns]
            if drop_v8:
                _p.slots = _p.slots.drop(drop_v8)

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
        # Attach SpecUni v29 norag (100% RAG-free pairwise!) to W1 BEFORE union64 masking so coverage matches Forward!
        su_dir = check_unsealed(V12_CACHE / "su1m_v29/w1_k96")
        su_keys = pl.read_parquet(su_dir / "cands_keys.parquet").select(pl.col("qid").cast(pl.Int64), "ik14")
        su_npz = np.load(su_dir / "per_model.npz", allow_pickle=True)
        su_w1_df = (
            su_keys.with_columns(pl.Series("su29_norag", su_npz["m0__norag"].astype(np.float64)))
            .group_by(["qid", "ik14"])
            .agg(pl.col("su29_norag").max())
        )
        w1_sl = w1_sl.with_columns(pl.col("qid").cast(pl.Int64)).join(
            su_w1_df, on=["qid", "ik14"], how="left", maintain_order="left"
        )
        del su_keys, su_npz, su_w1_df

        stage_b_cols = [
            "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
            "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
            "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
            "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
            "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
            "su29_norag",
        ]
        w1_u64 = _attach_fh_gap(_mask_scores_to_union64(w1_sl, stage_b_cols), V11_CACHE / "fh_w1.parquet")
        h1_u64 = _attach_fh_gap(_mask_scores_to_union64(h1_sl, stage_b_cols), V11_CACHE / "fh_h1.parquet")
        np_u64 = _attach_fh_gap(_mask_scores_to_union64(np_sl, stage_b_cols), V11_CACHE / "fh_np500.parquet")
        del w1_sl, h1_sl, np_sl
        gc.collect()

        c1_w1 = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "w1_open2_xpol_v4_c1_scores.parquet"))
        c1_h1 = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "h1_open2_v4_c1_scores.parquet"))
        c1_np = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "np500_open2_v4_c1_scores.parquet"))

        # Compute base_scores and Arm1 u_member on W1, H1, NP500
        def _score_u(df_sl: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            sc, _ = score_bundle(df_sl, v13_bundle, sf_w, arm="arm2")
            mod, sc1b, _, _ = v13_bundle.arm1_within_formula.apply_to_slots(
                df_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
            )
            u_m = mod["__u_member"].fill_null(0.0).to_numpy() if "__u_member" in mod.columns else sc1b
            return sc, u_m

        sc_w1, um_w1 = _score_u(w1_u64)
        sc_h1, um_h1 = _score_u(h1_u64)
        sc_np, um_np = _score_u(np_u64)

        qdb_w1, qp2_w1, hyp_fin_w1 = _build_q_p2_features(w1_u64, sc_w1, um_w1, c1_w1)
        qdb_h1, _, _ = _build_q_p2_features(h1_u64, sc_h1, um_h1, c1_h1)
        qdb_np, _, _ = _build_q_p2_features(np_u64, sc_np, um_np, c1_np)

        # Strict 5-fold family-grouped OOF evaluation of C3GateDBModel & Pass2DisplacementModel on W1
        w1_folds = make_family_folds(w1_p.owners["family"].to_numpy(), n_folds=5, seed=20261129)
        oof_gate_p = np.zeros(w1_p.owners.height, dtype=np.float64)
        fold_gate_b, fold_gate_w = [], []
        fold_p2_b, fold_p2_w, fold_tau_h = [], [], []
        active_g = DEFAULT_C3_GATE_FEATURES
        active_p2 = DEFAULT_P2_DISP_FEATURES

        # Identify C3 queries where a scored hypothesis IS the truth (so p2_disp calibrates on genuine Pass-2 hits!)
        km: dict[str, str] = {}
        w1_truth, km = _build_truth_mask(w1_u64, w1_p.owners, km, workers=args.workers)
        is_h_hit = (~(w1_u64["member"].fill_null(False) & ~w1_u64["written"].fill_null(False)).to_numpy()) & w1_truth
        hit_c3_qids = set(w1_u64.filter(pl.Series(is_h_hit))["qid"].unique().to_list())
        tk_w1 = dict(w1_p.owners.select("qid", "truth_key").iter_rows())

        # Pre-group C3 hit hypothesis score vectors for per-fold NLL-optimal tau_h fitting
        c3_groups_by_q: dict[int, tuple[np.ndarray, int]] = {}
        for qv, dfq in hyp_fin_w1.filter(pl.col("qid").is_in(sorted(hit_c3_qids))).group_by("qid"):
            qi = int(qv[0])
            tk = tk_w1.get(qi)
            if not tk:
                continue
            dfq_d = (
                dfq.with_columns(
                    pl.Series("__mk", [km.get(str(s), str(ik)) for s, ik in zip(dfq["smiles"].to_list(), dfq["ik14"].to_list(), strict=True)])
                )
                .group_by("__mk")
                .agg(pl.col("__rscore").max())
                .sort("__rscore", descending=True)
                .head(25)
            )
            mks = dfq_d["__mk"].to_list()
            if tk in mks:
                c3_groups_by_q[qi] = (dfq_d["__rscore"].to_numpy(), mks.index(tk))

        for f in range(5):
            tr_ow = w1_p.owners.filter(pl.Series(w1_folds != f))
            va_ow = w1_p.owners.filter(pl.Series(w1_folds == f))
            gb, gw, active_g = fit_clean_c3_gate_model(
                qdb_w1, tr_ow, protocol_meta=proto, feature_names=DEFAULT_C3_GATE_FEATURES, board_cfg=bcfg, l2=0.0005
            )
            fold_gate_b.append(gb)
            fold_gate_w.append(gw)
            # OOF gate predictions
            va_cfg = Top25DisplacementConfig(c3_gate_features=active_g, c3_gate_bias=gb, c3_gate_weights=gw)
            _, gdf_va, _ = predict_clean_c3_gate(
                qdb_w1.filter(pl.col("qid").is_in(va_ow["qid"].to_list())),
                va_cfg,
                all_qids=va_ow["qid"].to_list(),
            )
            g_map = dict(gdf_va.select("qid", "p_absent_db").iter_rows())
            va_idx = np.flatnonzero(w1_folds == f)
            for idx_i in va_idx:
                oof_gate_p[idx_i] = g_map[int(w1_p.owners["qid"][int(idx_i)])]

            # Fit Pass2DisplacementModel on non-C3 + hit-C3 queries of training folds (`c3_slate_prior=0.184`)
            tr_p2_ow = tr_ow.filter((pl.col("cls") != "C3") | pl.col("qid").is_in(sorted(hit_c3_qids)))
            pb, pw, active_p2 = fit_pass2_displacement_model(
                qp2_w1,
                tr_p2_ow,
                protocol_meta=proto,
                feature_names=DEFAULT_P2_DISP_FEATURES,
                board_cfg=bcfg,
                l2=0.0005,
                c3_prior_scale=0.736,
            )
            fold_p2_b.append(pb)
            fold_p2_w.append(pw)

            tr_qset = set(tr_ow["qid"].to_list())
            tr_grps = [v for q_k, v in c3_groups_by_q.items() if q_k in tr_qset]
            if tr_grps:
                res_t = minimize_scalar(
                    lambda tau, _g=tr_grps: float(
                        np.mean(
                            [
                                -(
                                    (u - u.max())[ti] / tau
                                    - np.log(np.sum(np.exp(np.clip((u - u.max()) / tau, -40.0, 0.0))))
                                )
                                for u, ti in _g
                            ]
                        )
                    ),
                    bounds=(0.10, 1.50),
                    method="bounded",
                )
                fold_tau_h.append(float(res_t.x))

        gate_b = float(np.mean(fold_gate_b))
        gate_w = tuple(float(np.mean([w[i] for w in fold_gate_w])) for i in range(len(active_g)))
        p2_b = float(np.mean(fold_p2_b))
        p2_w = tuple(float(np.mean([w[i] for w in fold_p2_w])) for i in range(len(active_p2)))
        p2_tau_h = float(np.mean(fold_tau_h)) if fold_tau_h else 0.383

        y_w1_c3 = (w1_p.owners["cls"] == "C3").to_numpy().astype(int)
        oof_auroc = float(roc_auc_score(y_w1_c3, oof_gate_p))

        # Zero-shot AUROC of C3GateDBModel: W1 C3/np vs H1 and W1 C3/np vs NP500!
        cal_cfg = Top25DisplacementConfig(
            c3_gate_features=active_g,
            c3_gate_bias=gate_b,
            c3_gate_weights=gate_w,
            c3_gate_min_prob=0.22,
            c3_gate_max_frac=0.40,
            p2_merge_mode="bayes",
            p2_feature_names=active_p2,
            p2_bias=p2_b,
            p2_weights=p2_w,
            p2_tau_h=round(p2_tau_h, 4),
            p2_p_in_h=0.65,
            p2_min_h1_vs_mmax=-0.50,
            p2_cand_min_vs_mmax=-1.25,
            p2_rank1_thresh=0.67,
            p2_rank1_min_margin=0.65,
            p2_top3_thresh=0.45,
            p2_top3_min_margin=0.25,
            p2_insert_thresh=0.25,
            p2_max_slots_db_present=10,
            p2_min_start_rank_mid=8,
        )
        c3np_q = w1_p.owners.filter((pl.col("cls") == "C3") & (pl.col("pool") == "np"))["qid"].to_list()
        _, gdf_c3np, tel_c3np = predict_clean_c3_gate(qdb_w1.filter(pl.col("qid").is_in(c3np_q)), cal_cfg, all_qids=c3np_q, max_frac_override=1.0)
        _, gdf_h1, tel_h1 = predict_clean_c3_gate(qdb_h1, cal_cfg, all_qids=h1_p.owners["qid"].to_list(), max_frac_override=0.40)
        _, gdf_np, tel_np = predict_clean_c3_gate(qdb_np, cal_cfg, all_qids=np_p.owners["qid"].to_list(), max_frac_override=0.40)

        p_c3np = gdf_c3np["p_absent_db"].to_numpy()
        p_h1 = gdf_h1["p_absent_db"].to_numpy()
        p_np = gdf_np["p_absent_db"].to_numpy()
        auroc_c3np_h1 = float(roc_auc_score(np.concatenate([np.ones(len(p_c3np)), np.zeros(len(p_h1))]), np.concatenate([p_c3np, p_h1])))
        auroc_c3np_np = float(roc_auc_score(np.concatenate([np.ones(len(p_c3np)), np.zeros(len(p_np))]), np.concatenate([p_c3np, p_np])))

        out = {
            "wall_s": round(time.monotonic() - t0, 2),
            "usage": scope.report(),
            "c3_gate": {
                "features": list(active_g),
                "bias": round(gate_b, 5),
                "weights": [round(x, 5) for x in gate_w],
                "w1_5fold_oof_auroc": round(oof_auroc, 4),
                "zero_shot_auroc_c3np_vs_h1": round(auroc_c3np_h1, 4),
                "zero_shot_auroc_c3np_vs_np500": round(auroc_c3np_np, 4),
                "w1_c3np_gated_cap1": tel_c3np,
                "h1_gated_cap040": tel_h1,
                "np500_gated_cap040": tel_np,
            },
            "pass2_displacement": {
                "features": list(active_p2),
                "bias": round(p2_b, 5),
                "weights": [round(x, 5) for x in p2_w],
                "tau_h_w1_nll_opt": round(p2_tau_h, 4),
                "p_in_h": 0.65,
                "n_hit_c3_fit": len(hit_c3_qids),
            },
            "displacement_config": cal_cfg.to_dict(),
        }
        out_p = args.out_dir / "arm_c_calibrators.json"
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out["c3_gate"], indent=2), flush=True)
        print(json.dumps(out["pass2_displacement"], indent=2), flush=True)
        print(f"Saved {out_p} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
