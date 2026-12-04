"""3-minute factorial attribution of the 3 changes between `task-431` (BMG 0.77921, H1 0.60888)
and `task-542` (BMG 0.77290, H1 0.57750) on `lowsu12 + Fwd5-LCE` (`c3p=0.20` & `c3p=0.14`):
  Factor A: `rag_free_novelty` (Smoking Gun #1)
  Factor B: `exact_k96_w1` (Smoking Gun #2)
  Factor C: `true_wf_arm1` (Smoking Gun #3)
Also exports the winning 4-fix-compliant `v12_grand_bundle.json` if `--export-arm` is given.
"""
from __future__ import annotations

import argparse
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
from casmi.v8_unify.board_gate import BoardGateConfig, compute_bmg_scalar, load_w1_protocol_meta  # noqa: E402
from casmi.v8_unify.common_key import (  # noqa: E402
    DEFAULT_CONFORMAL_SIGNALS,
    DEFAULT_NOVELTY_FEATURES,
    RAG_FREE_CONFORMAL_SIGNALS,
    RAG_FREE_NOVELTY_FEATURES,
    CommonKeyBundle,
    CommonKeyPosteriorModel,
    ConformalNoveltyModel,
    _compute_route_tables,
    dedupe_to_common_keys,
    extract_query_meta_from_store,
)
from casmi.v8_unify.decision import (  # noqa: E402
    PurePhysicsModel,
    extract_query_acquisition_features,
    make_family_folds,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    SEV2_5M_V28_NAMES,
    _build_truth_mask,
    _v11_plugins,
)
from scripts.v12_commonkey.fit_eval_v12_commonkey import _fit_arm1_wf  # noqa: E402
from scripts.v12_grand.eval_no_specuni_and_v8_gate import WEIGHTS_LOWSU_4, _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import DATA, V11_CACHE, V12_CACHE  # noqa: E402
from scripts.v12_grand.fit_select_v12_grand_final import (  # noqa: E402
    _compute_forensic_masks,
    _exact_k96_w1_plugins,
    _fit_arm1_true_wf,
    _forensic_slice_scores,
    _hyp_at_1_rate,
)
from scripts.v12_unify.fit_eval_regime_trust import (  # noqa: E402
    ENGINES_4,
    _attach_acq_features,
    _attach_fh_su_basin,
    _attach_fwd5_lce,
    _build_specuni_df_with_basin_std,
    _load_per_model_with_v29,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.monotonic()

    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()
    lib_keys = set(
        pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])["key"].drop_nulls().to_list()
    )

    w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
    h1_base = load_h1_panel(DATA, include_archived_plugins=False)
    np_base = load_np500_panel(DATA, include_archived_plugins=False)
    km: dict[str, str] = {}
    f_masks, km = _compute_forensic_masks(w1_base.owners, w1_base.slots, lib_keys, km, args.workers)
    w1_folds = make_family_folds(w1_base.owners["family"].to_numpy(), n_folds=5, seed=20261129)
    q_to_fold = dict(zip(w1_base.owners["qid"].to_list(), w1_folds.tolist(), strict=True))

    w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet"), columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    w1_st = SpectrumStore(check_unsealed(DATA / "corpus/spectra_store"))
    h1_st = SpectrumStore(check_unsealed(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store"))
    np_st = SpectrumStore(check_unsealed(DATA / "bench/np-series/input-v1/input/spectra_store"))
    w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
    h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
    np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

    w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
    h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
    np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
    su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
    su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
    su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)

    # Build BOTH W1 panels (legacy union vs exact K=96)
    h1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], extract_query_acquisition_features(h1_qdf, h1_st)), V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
    np_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], extract_query_acquisition_features(np_qdf, np_st)), V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")
    h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
    np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)

    w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
    w1_leg_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _v11_plugins(V11_CACHE, "w1"))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
    w1_k96_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
    w1_leg_c, km = dedupe_to_common_keys(w1_leg_s, km, workers=args.workers)
    w1_k96_c, km = dedupe_to_common_keys(w1_k96_s, km, workers=args.workers)
    t_leg, km = _build_truth_mask(w1_leg_c, w1_base.owners, km, args.workers)
    t_k96, km = _build_truth_mask(w1_k96_c, w1_base.owners, km, args.workers)

    phys = PurePhysicsModel(engine_cols=ENGINES_4, weights=WEIGHTS_LOWSU_4, alpha_bilat=1.0, w_su_inv_ortho=0.05, align_partial_coverage=True)

    rows_cfg = [
        ("A_base_t431", False, False, False, 0.20),
        ("B_ragfree_only", True, False, False, 0.20),
        ("C_k96_only", False, True, False, 0.20),
        ("D_truewf_only", False, False, True, 0.20),
        ("E_rf_k96_oldwf", True, True, False, 0.20),
        ("F_rf_k96_truewf_c14", True, True, True, 0.14),
        ("G_rf_k96_oldwf_c16", True, True, False, 0.16),
    ]
    out_rows = {}
    for name, rf, k96, twf, c3p in rows_cfg:
        w1_c, w1_t = (w1_k96_c, t_k96) if k96 else (w1_leg_c, t_leg)
        sigs = RAG_FREE_CONFORMAL_SIGNALS if rf else DEFAULT_CONFORMAL_SIGNALS
        feats = RAG_FREE_NOVELTY_FEATURES if rf else DEFAULT_NOVELTY_FEATURES
        rfolds = np.array([q_to_fold[int(q)] for q in w1_c["qid"].to_list()], dtype=np.int32)
        oof_lp = np.full(w1_c.height, -1e6, dtype=np.float64)
        for f in range(5):
            tr_r, va_r = rfolds != f, rfolds == f
            tr_sl, va_sl = w1_c.filter(pl.Series(tr_r)), w1_c.filter(pl.Series(va_r))
            tr_ow = w1_base.owners.filter(pl.Series(w1_folds != f))
            a1_f = _fit_arm1_true_wf(tr_sl, w1_t[tr_r], tr_ow, phys, sf_w) if twf else _fit_arm1_wf(tr_sl, w1_t[tr_r], tr_ow, phys, sf_w)
            q_tr, r_tr, _ = _compute_route_tables(tr_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
            q_va, r_va, _ = _compute_route_tables(va_sl, a1_f, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
            nov_f = ConformalNoveltyModel.fit(q_tr, tr_ow, protocol_meta=proto, signals=sigs, feature_names=feats, board_cfg=bcfg)
            ck_f = CommonKeyPosteriorModel.fit_from_tables(q_tr, r_tr, w1_t[tr_r], tr_ow, nov_f, protocol_meta=proto, board_cfg=bcfg, c3_slate_prior=c3p, gamma_h_floor=0.60, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
            oof_lp[va_r], _ = ck_f.score_from_tables(va_sl, q_va, r_va, nov_f)

        a1_full = _fit_arm1_true_wf(w1_c, w1_t, w1_base.owners, phys, sf_w) if twf else _fit_arm1_wf(w1_c, w1_t, w1_base.owners, phys, sf_w)
        q_w1, r_w1, _ = _compute_route_tables(w1_c, a1_full, sf_w, query_meta=w1_qmeta, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
        q_h1, r_h1, _ = _compute_route_tables(h1_c, a1_full, sf_w, query_meta=h1_qmeta, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
        q_np, r_np, _ = _compute_route_tables(np_c, a1_full, sf_w, query_meta=np_qmeta, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
        nov_full = ConformalNoveltyModel.fit(q_w1, w1_base.owners, protocol_meta=proto, signals=sigs, feature_names=feats, board_cfg=bcfg)
        ck_full = CommonKeyPosteriorModel.fit_from_tables(q_w1, r_w1, w1_t, w1_base.owners, nov_full, protocol_meta=proto, board_cfg=bcfg, c3_slate_prior=c3p, gamma_h_floor=0.60, w_fh_member=0.15, w_phys_q_gap=0.36, w_fh_gap=0.281, rag_free_novelty=rf)
        sc_h1, q_h1_p = ck_full.score_from_tables(h1_c, q_h1, r_h1, nov_full)
        sc_np, _ = ck_full.score_from_tables(np_c, q_np, r_np, nov_full)

        top_w1, km = issue_top25_from_scores(w1_c, oof_lp, km, workers=args.workers)
        top_h1, km = issue_top25_from_scores(h1_c, sc_h1, km, workers=args.workers)
        top_np, km = issue_top25_from_scores(np_c, sc_np, km, workers=args.workers)
        rr_w, _, km = eval_issued_rr(top_w1, w1_base.owners, km, workers=args.workers)
        rr_h, _, km = eval_issued_rr(top_h1, h1_base.owners, km, workers=args.workers)
        rr_n, _, km = eval_issued_rr(top_np, np_base.owners, km, workers=args.workers)
        bmg = compute_bmg_scalar(w1_rr=rr_w, w1_owners=w1_base.owners, h1_rr=rr_h, np500_rr=rr_n, protocol_meta=proto, cfg=bcfg)
        sl = _detailed_w1_slices(rr_w, w1_base.owners)
        fsc = _forensic_slice_scores(rr_w, f_masks)
        h1_hyp1 = _hyp_at_1_rate(top_h1, h1_c, km)
        print(
            f"  {name:20s} (rf={int(rf)} k96={int(k96)} twf={int(twf)} c3p={c3p:.2f}) | "
            f"BMG={bmg['bmg']:.5f} C1={sl['C1']:.5f} C2={sl['C2']:.5f} EnvNP={sl['envnp']:.5f} C3={sl['C3']:.5f} "
            f"H1={rr_h.mean():.5f}(hyp1={h1_hyp1:.3f}) NP={rr_n.mean():.5f} | C2d={fsc['c2_disjoint']:.5f} C1d={fsc['c1_disjoint']:.5f} C3lib={fsc['c3_top_mem_in_lib']:.5f}",
            flush=True,
        )
        out_rows[name] = {"bmg": bmg["bmg"], "sl": sl, "fsc": fsc, "h1": float(rr_h.mean()), "np500": float(rr_n.mean()), "h1_hyp1": h1_hyp1}
        if name == "E_rf_k96_oldwf":
            CommonKeyBundle("v12-grand-E", phys, a1_full, nov_full, ck_full, str(SLOT_WEIGHTS_REL)).save(
                DATA / "tmp/v12_grand_20261204/offline_final_4fixes_v2/bundle_E.json"
            )
    (DATA / "tmp/v12_grand_20261204/offline_final_4fixes_v2/factorial_4fixes.json").write_text(json.dumps(out_rows, indent=2) + "\n")
    print(f"Done in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
