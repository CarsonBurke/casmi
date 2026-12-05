"""Full-Stack 5-Fold Family-Grouped OOF Integration Lift for C1BagGraphMatcher (v4) vs C1PeakFormer v3.

Evaluates exact paired lift on `v13_hyb_ep1` (`W1 C1`, `W1 C1_disjoint`, `W1 EnvNP`, `W1 C2`, `W1 C3`,
zero-shot `H1`, zero-shot `NP500`, and `BMG`) with 5,000-draw paired family-cluster 95% CIs!
100% CPU (run via `scripts/host/cpujob --mem 12G --threads 4`). ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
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
    evaluate_board_matched_gate,
    load_w1_protocol_meta,
)
from casmi.v8_unify.common_key import (  # noqa: E402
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
    _load_np500_strata,
    _v11_plugins,
)
from scripts.v12_grand.eval_no_specuni_and_v8_gate import _detailed_w1_slices  # noqa: E402
from scripts.v12_grand.fit_eval_v12_grand import (  # noqa: E402
    DATA,
    ISODIFF_DIR,
    V11_CACHE,
    V12_CACHE,
    _attach_isodiff_scores,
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
)
from scripts.v13_gate.eval_v13_isodiff_and_c1_gate import (  # noqa: E402
    _fit_commonkey_oof_and_full,
    _rescues_harms,
)


def _attach_c1_scores(df_c: pl.DataFrame, score_path: Path) -> pl.DataFrame:
    """Replace `c1_prob` & `c1_max_n_matched` on `df_c` by joining `(qid, key)` from `score_path`."""
    sc = pl.read_parquet(check_unsealed(score_path))
    id_c = "bag_id" if "bag_id" in sc.columns else "qid"
    k_c = "key" if "key" in sc.columns else "ik14"
    agg = (
        sc.select(
            pl.col(id_c).cast(pl.Int64).alias("qid"),
            pl.col(k_c).cast(pl.String).alias("__c1_k"),
            pl.col("c1_prob").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("__p"),
            pl.col("c1_max_n_matched").cast(pl.Int32).fill_null(0).alias("__nm"),
        )
        .group_by(["qid", "__c1_k"])
        .agg(pl.col("__p").max(), pl.col("__nm").max())
    )
    j_mk = df_c.select("qid", pl.col("metric_key").cast(pl.String).alias("__c1_k")).join(
        agg, on=["qid", "__c1_k"], how="left", maintain_order="left"
    )
    j_ik = df_c.select("qid", pl.col("ik14").cast(pl.String).alias("__c1_k")).join(
        agg, on=["qid", "__c1_k"], how="left", maintain_order="left"
    )
    p_col = pl.DataFrame({"a": j_mk["__p"], "b": j_ik["__p"]}).select(
        pl.coalesce("a", "b").fill_null(0.0).cast(pl.Float64).alias("c1_prob")
    )["c1_prob"]
    nm_col = pl.DataFrame({"a": j_mk["__nm"], "b": j_ik["__nm"]}).select(
        pl.coalesce("a", "b").fill_null(0).cast(pl.Int32).alias("c1_max_n_matched")
    )["c1_max_n_matched"]
    drop_cols = [c for c in ("c1_prob", "c1_max_n_matched") if c in df_c.columns]
    base = df_c.drop(drop_cols) if drop_cols else df_c
    return base.with_columns(p_col, nm_col)


def _apply_c1_member_boost(df_c: pl.DataFrame, lp: np.ndarray, *, prob_thresh: float, weight: float, min_peaks: int = 2) -> np.ndarray:
    if weight <= 0.0:
        return lp
    p = df_c["c1_prob"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
    nm = df_c["c1_max_n_matched"].cast(pl.Int32).fill_null(0).to_numpy()
    is_mem = df_c["member"].cast(pl.Boolean).fill_null(False).to_numpy() if "member" in df_c.columns else np.ones(df_c.height, dtype=bool)
    ok = is_mem & (nm >= min_peaks) & (p >= prob_thresh)
    boost = np.where(ok, (p - prob_thresh) * weight, 0.0)
    return lp + boost


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    t0 = time.monotonic()
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    proto = load_w1_protocol_meta(DATA)
    bcfg = BoardGateConfig()

    with Scope() as scope:
        print("[1/3] Loading unsealed W1/H1/NP500 panels & v13_hyb_ep1 engines...", flush=True)
        lib_structs = pl.read_parquet(check_unsealed(DATA / "library_open_v2/structures.parquet"), columns=["key"])
        lib_keys = set(lib_structs["key"].drop_nulls().to_list())
        w1_base = load_w1_held_panel(DATA, include_archived_plugins=False)
        h1_base = load_h1_panel(DATA, include_archived_plugins=False)
        np_base = load_np500_panel(DATA, include_archived_plugins=False)
        np_strata = _load_np500_strata(np_base.owners)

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

        w1_acq = extract_query_acquisition_features(w1_qdf, w1_st)
        h1_acq = extract_query_acquisition_features(h1_qdf, h1_st)
        np_acq = extract_query_acquisition_features(np_qdf, np_st)
        w1_qmeta = proto.select("qid", "query_mass", "median_peaks", "scans")
        h1_qmeta = extract_query_meta_from_store(h1_qdf, h1_st)
        np_qmeta = extract_query_meta_from_store(np_qdf, np_st)

        w1_keys, w1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "w1")
        h1_keys, h1_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "h1")
        np_keys, np_pm = _load_per_model_with_v29(V11_CACHE, V12_CACHE, "np500")
        su_w1 = _build_specuni_df_with_basin_std(w1_keys, w1_pm, SEV2_5M_V28_NAMES)
        su_h1 = _build_specuni_df_with_basin_std(h1_keys, h1_pm, SEV2_5M_V28_NAMES)
        su_np = _build_specuni_df_with_basin_std(np_keys, np_pm, SEV2_5M_V28_NAMES)

        w1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(w1_base.slots, _exact_k96_w1_plugins(V11_CACHE))[0], w1_acq), V11_CACHE / "fh_w1.parquet", su_w1), V12_CACHE / "fwd5_lce_w1_k96.parquet")
        h1_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(h1_base.slots, _v11_plugins(V11_CACHE, "h1"))[0], h1_acq), V11_CACHE / "fh_h1.parquet", su_h1), V12_CACHE / "fwd5_lce_h1.parquet")
        np_s = _attach_fwd5_lce(_attach_fh_su_basin(_attach_acq_features(apply_plugins(np_base.slots, _v11_plugins(V11_CACHE, "np500"))[0], np_acq), V11_CACHE / "fh_np500.parquet", su_np), V12_CACHE / "fwd5_lce_np500.parquet")

        w1_c, km = dedupe_to_common_keys(w1_s, km, workers=args.workers)
        h1_c, km = dedupe_to_common_keys(h1_s, km, workers=args.workers)
        np_c, km = dedupe_to_common_keys(np_s, km, workers=args.workers)
        del w1_s, h1_s, np_s
        gc.collect()

        ev_dir = check_unsealed(ISODIFF_DIR / "eval_ep1_full")
        w1_iso, _ = _attach_isodiff_scores(w1_c, ev_dir / "w1_isodiff.parquet")
        h1_iso, _ = _attach_isodiff_scores(h1_c, ev_dir / "h1_isodiff.parquet")
        np_iso, _ = _attach_isodiff_scores(np_c, ev_dir / "np500_isodiff.parquet")
        w1_truth, km = _build_truth_mask(w1_iso, w1_base.owners, km, args.workers)
        row_folds = np.array([q_to_fold[int(q)] for q in w1_iso["qid"].to_list()], dtype=np.int32)
        w1_cls = w1_base.owners["cls"].to_numpy()
        c1_disj_mask = f_masks["c1_disjoint"]

        # Exact v13_hyb_ep1 IsoDiff config
        iso_cfg = IsoDiffArbitrationConfig(
            enabled=True, alpha=0.40, mode="bayes_renorm", score_col="iso_gate_delta", top_k=8,
            protect_c1=True, c1_min_prob=0.35, ckpt_tag="ep1_v4clean",
            within_channel=True, cross_channel_min_pi=0.50, cross_channel_min_gate=0.85, ce0_scale=0.33,
        )

        # Build v3-matched and v4-matched panel frames
        sd = check_unsealed(args.scores_dir)
        w1_v3 = _attach_c1_scores(w1_iso, sd / "w1_open2_xpol_v3_c1_scores.parquet")
        h1_v3 = _attach_c1_scores(h1_iso, sd / "h1_open2_v3_c1_scores.parquet")
        np_v3 = _attach_c1_scores(np_iso, sd / "np500_open2_v3_c1_scores.parquet")

        w1_v4 = _attach_c1_scores(w1_iso, sd / "w1_open2_xpol_v4_c1_scores.parquet")
        h1_v4 = _attach_c1_scores(h1_iso, sd / "h1_open2_v4_c1_scores.parquet")
        np_v4 = _attach_c1_scores(np_iso, sd / "np500_open2_v4_c1_scores.parquet")

        print("[2/3] Running 5-fold OOF v13_hyb_ep1 CommonKey comparisons (v3 vs v4 + boost sweeps)...", flush=True)
        arms_spec = [
            ("v3_base_p080", w1_v3, h1_v3, np_v3, 0.80, 0.0, 0.80),
            ("v3_boost_p080_w20", w1_v3, h1_v3, np_v3, 0.80, 20.0, 0.80),
            ("v3_boost_p065_w15", w1_v3, h1_v3, np_v3, 0.80, 15.0, 0.65),
            ("v4_base_p080", w1_v4, h1_v4, np_v4, 0.80, 0.0, 0.80),
            ("v4_boost_p080_w20", w1_v4, h1_v4, np_v4, 0.80, 20.0, 0.80),
            ("v4_boost_p070_w18", w1_v4, h1_v4, np_v4, 0.70, 18.0, 0.70),
            ("v4_boost_p065_w15", w1_v4, h1_v4, np_v4, 0.65, 15.0, 0.65),
            ("v4_boost_p055_w12", w1_v4, h1_v4, np_v4, 0.55, 12.0, 0.55),
        ]

        # Cache OOF fits by (tag_data, ck_min_prob)
        fit_cache: dict[tuple[str, float], tuple[dict[str, np.ndarray], dict[str, pl.DataFrame]]] = {}
        rr_by_arm: dict[str, dict[str, np.ndarray]] = {}
        out_arms: dict[str, dict] = {}

        for aname, dw, dh, dn, ck_p, bw, bthr in arms_spec:
            dtag = "v3" if aname.startswith("v3") else "v4"
            fkey = (dtag, ck_p)
            if fkey not in fit_cache:
                _, lps, qps, _ = _fit_commonkey_oof_and_full(
                    dw, w1_truth, w1_base.owners, w1_folds, row_folds, w1_qmeta,
                    dh, h1_qmeta, dn, np_qmeta, sf_w, proto, bcfg,
                    c1_min_prob=ck_p, version=f"v13-{dtag}-p{ck_p:.2f}",
                )
                lp_w1, _ = apply_isodiff_v2_arbitration(dw, lps["w1"], iso_cfg, q_pred=qps["w1"])
                lp_h1, _ = apply_isodiff_v2_arbitration(dh, lps["h1"], iso_cfg, q_pred=qps["h1"])
                lp_np, _ = apply_isodiff_v2_arbitration(dn, lps["np500"], iso_cfg, q_pred=qps["np500"])
                fit_cache[fkey] = ({"w1": lp_w1, "h1": lp_h1, "np500": lp_np}, qps)

            lps_iso, _ = fit_cache[fkey]
            sw = _apply_c1_member_boost(dw, lps_iso["w1"], prob_thresh=bthr, weight=bw)
            sh = _apply_c1_member_boost(dh, lps_iso["h1"], prob_thresh=bthr, weight=bw)
            sn = _apply_c1_member_boost(dn, lps_iso["np500"], prob_thresh=bthr, weight=bw)

            tw, km = issue_top25_from_scores(dw, sw, km, workers=args.workers)
            th, km = issue_top25_from_scores(dh, sh, km, workers=args.workers)
            tn, km = issue_top25_from_scores(dn, sn, km, workers=args.workers)
            rw, _, km = eval_issued_rr(tw, w1_base.owners, km, workers=args.workers)
            rh, _, km = eval_issued_rr(th, h1_base.owners, km, workers=args.workers)
            rn, _, km = eval_issued_rr(tn, np_base.owners, km, workers=args.workers)
            rr_by_arm[aname] = {"w1": rw, "h1": rh, "np500": rn}

            bmg = compute_bmg_scalar(w1_rr=rw, w1_owners=w1_base.owners, h1_rr=rh, np500_rr=rn, protocol_meta=proto, cfg=bcfg)
            sl = _detailed_w1_slices(rw, w1_base.owners)
            fsc = _forensic_slice_scores(rw, f_masks)
            np_st_m = _np500_strata_mrr(rn, np_strata)
            out_arms[aname] = {
                "bmg": bmg,
                "w1_slices": sl,
                "forensic_slices": fsc,
                "h1_mrr": round(float(rh.mean()), 5),
                "np500_strata": np_st_m,
            }
            print(
                f"  {aname:20s} | BMG={bmg['bmg']:.5f} C1={sl['C1']:.5f} C1_disj={fsc['c1_disjoint']:.5f} "
                f"EnvNP={sl['envnp']:.5f} C2={sl['C2']:.5f} C3={sl['C3']:.5f} "
                f"H1={rh.mean():.5f} NP500={np_st_m['all']:.5f}",
                flush=True,
            )

        print("[3/3] Paired 5,000-draw family-cluster bootstraps vs v3_base_p080...", flush=True)
        base_rr = rr_by_arm["v3_base_p080"]
        dummy_sg = {"gate_pass": True, "perm_mrr": 0.0950, "median_rho": 0.1429}
        for aname, rec in out_arms.items():
            rr = rr_by_arm[aname]
            gate = evaluate_board_matched_gate(
                w1_rr=rr["w1"], w1_owners=w1_base.owners,
                h1_rr=rr["h1"], h1_owners=h1_base.owners,
                np500_rr=rr["np500"], np500_owners=np_base.owners,
                swapguard=dummy_sg, baseline=base_rr, protocol_meta=proto, cfg=bcfg, draws=args.n_boot,
            )
            rec["vs_v3_base"] = gate["paired_vs_base"]
            rec["vs_v3_rh"] = {
                "w1_c1": _rescues_harms(rr["w1"], base_rr["w1"], w1_cls == "C1"),
                "w1_c1_disj": _rescues_harms(rr["w1"], base_rr["w1"], c1_disj_mask),
                "w1_c2": _rescues_harms(rr["w1"], base_rr["w1"], w1_cls == "C2"),
                "w1_c3": _rescues_harms(rr["w1"], base_rr["w1"], w1_cls == "C3"),
                "h1": _rescues_harms(rr["h1"], base_rr["h1"]),
                "np500": _rescues_harms(rr["np500"], base_rr["np500"]),
            }
            pb = gate["paired_vs_base"]
            print(
                f"  {aname:20s} | dBMG={pb['bmg']['delta']:+.5f} [{pb['bmg']['ci95'][0]:+.5f},{pb['bmg']['ci95'][1]:+.5f}] "
                f"| dC1={rec['vs_v3_rh']['w1_c1']['delta']:+.5f} ({rec['vs_v3_rh']['w1_c1']['rescues']}:{rec['vs_v3_rh']['w1_c1']['harms']}) "
                f"| dC1d={rec['vs_v3_rh']['w1_c1_disj']['delta']:+.5f} ({rec['vs_v3_rh']['w1_c1_disj']['rescues']}:{rec['vs_v3_rh']['w1_c1_disj']['harms']}) "
                f"| dC2={rec['vs_v3_rh']['w1_c2']['delta']:+.5f} | dC3={rec['vs_v3_rh']['w1_c3']['delta']:+.5f} "
                f"| dH1={rec['vs_v3_rh']['h1']['delta']:+.5f} | dNP={rec['vs_v3_rh']['np500']['delta']:+.5f}",
                flush=True,
            )

        out = {"wall_s": round(time.monotonic() - t0, 2), "usage": scope.report(), "arms": out_arms}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nSaved {args.out_json} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
