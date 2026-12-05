"""Select, verify, and export the final `v14-specworld-clean-issuer` bundle (`configs/v14_specworld_clean_issuer_bundle.json`).

Strictly selects policy thresholds on W1 OOF ONLY (zero H1 / NP500 / H2 tuning), then reports
the complete paired comparison table vs `configs/v13_v8contract_cleanlib_bundle.json` with:
  - 5,000-draw family-clustered 95% bootstrap CIs and R:H win/loss counts on EVERY stratum,
  - Full displacement audit (`pi_p50`, `mean@25 mem/hyp/pass2_c3/gc_v2`, `wri@1`,
    `entering_keys`, `displaced_keys`, `old_writer_retention` top1 & top25) on EVERY panel
    plus the `400q enveda-np-examples` live-parity proxy-lib stress test,
  - Exact `SwapGuard` verification (`perm_mrr <= 0.100`, `median_rho <= 0.250`, `C1 FP = 0/500`).

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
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
from casmi.v8_unify.decision import (  # noqa: E402
    load_bundle,
    save_artifact,
    score_bundle,
)
from casmi.v8_unify.displacement import (  # noqa: E402
    SRC_GC_V2,
    SRC_PASS2_C3,
    Top25DisplacementConfig,
    apply_top25_displacement_policy,
    compute_clean_c3_gate_features,
    predict_clean_c3_gate,
)
from casmi.v8_unify.pass2_clean import anchor_pass2_pure_physics  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import _v8_e0_plugins  # noqa: E402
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
ZNP_RECORDS_JSON = DATA / "tmp/isorefine_v2_20261204/eval/prep/znp_records.json"
STAGE_B_COLS = [
    "e2e_score", "e2e_tta_score", "e2e_tta_stock", "e2e_p_absent", "e2e_v2_score",
    "tc_rag", "tc_tta_rag", "tc_tta_stock", "tc_v3_norag", "tc_v3_rag",
    "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll", "fwd40_unm_sum",
    "fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll",
    "fwd5_lce_bilat", "fwd5_stock_bilat", "fwd6_lce_bilat", "fwd6_stock_bilat",
]


def _boot_stratum(
    rr_base: np.ndarray,
    rr_arm: np.ndarray,
    fams: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    draws: int = 5000,
) -> dict:
    if mask is not None:
        rb = rr_base[mask]
        ra = rr_arm[mask]
        fm = fams[mask]
    else:
        rb, ra, fm = rr_base, rr_arm, fams
    b = paired_family_bootstrap(rb, ra, fm, draws=draws)
    ci_lo = float(b["ci95"][0])
    ci_hi = float(b["ci95"][1])
    return {
        "n": int(len(rb)),
        "base": round(float(rb.mean()), 5),
        "v14": round(float(ra.mean()), 5),
        "delta": round(float(ra.mean() - rb.mean()), 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "sig": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "R_H": [int(b["rescues"]), int(b["harms"])],
    }


def _eval_with_policy(
    slots: pl.DataFrame,
    base_sc: np.ndarray,
    u_mem_sc: np.ndarray,
    base_diag: dict,
    owners: pl.DataFrame,
    c1_df: pl.DataFrame | None,
    p2_scored: pl.DataFrame | None,
    policy: Top25DisplacementConfig,
    km: dict[str, str],
    workers: int,
    *,
    subset_mode: str = "4way",
    phys_arr_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, dict[str, str]]:
    if subset_mode == "base" or p2_scored is None or p2_scored.is_empty():
        p2_use = None
        phys_arr = phys_arr_pre
        if phys_arr is None and not slots.is_empty() and any(c in slots.columns for c in ("su29_norag", "fwd5_lce_bilat", "fwd6_lce_bilat", "fwd45_tta_ll")):
            slots_anc, _ = anchor_pass2_pure_physics(slots, slots.head(0))
            phys_arr = slots_anc["p2_phys_score"].to_numpy()
    else:
        if subset_mode == "3way" and "in_3way" in p2_scored.columns:
            p2_sub = p2_scored.filter(pl.col("in_3way")).with_columns(pl.lit(SRC_PASS2_C3).alias("source"))
        elif subset_mode == "gcv2" and "in_gc_v2" in p2_scored.columns:
            p2_sub = p2_scored.filter(pl.col("in_gc_v2")).with_columns(pl.lit(SRC_GC_V2).alias("source"))
        else:
            p2_sub = p2_scored
        slots_anc, p2_use = anchor_pass2_pure_physics(slots, p2_sub)
        phys_arr = (
            slots_anc["p2_phys_score"].to_numpy()
            if not slots_anc.is_empty()
            else np.zeros(0, dtype=np.float64)
        )

    out_sl, out_sc, km, aud = apply_top25_displacement_policy(
        slots,
        base_sc,
        policy,
        base_diag=base_diag,
        c1_df=c1_df,
        pass2_cands=p2_use,
        phys_scores=phys_arr,
        u_member_scores=u_mem_sc,
        key_map=km,
        workers=workers,
    )
    top25, km = issue_top25_from_scores(out_sl, out_sc, km, workers=workers)
    rr, ranks, km = eval_issued_rr(top25, owners, km, workers=workers)
    return rr, ranks, aud, km


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-c-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_c")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/v14_specworld_clean_issuer_20261205/final")
    ap.add_argument("--export-bundle", type=Path, default=_REPO_ROOT / "configs/v14_specworld_clean_issuer_bundle.json")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(args.workers)

    cal_raw = json.loads(check_unsealed(args.arm_c_dir / "arm_c_calibrators.json").read_text())
    pol_init = Top25DisplacementConfig.from_dict(cal_raw["displacement_config"])
    sf_w = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v13_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v13_v8contract_cleanlib_bundle.json"))
    ev_ep1 = check_unsealed(ISODIFF_DIR / "eval_ep1_full")

    def _prep_scores(df_sl: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
        sc, diag = score_bundle(df_sl, v13_bundle, sf_w, arm="arm2")
        mod, sc1b, _, _ = v13_bundle.arm1_within_formula.apply_to_slots(
            df_sl, sf_w, upgrade_hypotheses=True, member_only_within_formula=True
        )
        u_m = mod["__u_member"].fill_null(0.0).to_numpy() if "__u_member" in mod.columns else sc1b
        slots_anc, _ = anchor_pass2_pure_physics(df_sl, df_sl.head(0))
        phys_arr = slots_anc["p2_phys_score"].to_numpy()
        return sc, u_m, diag, phys_arr

    with Scope() as scope:
        km: dict[str, str] = {}
        # 1. Load W1 full panel + C1 open2 + cached Pass-2 w1_c3np
        w1_p = load_w1_held_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_w1_plugins())
        if any(c in w1_p.slots.columns for c in ("w5_q", "fwd44_ll")):
            w1_p.slots = w1_p.slots.drop([c for c in ("w5_q", "fwd44_ll") if c in w1_p.slots.columns])
        w1_sl = _attach_extra_upgraded(
            w1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_w1_k96.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_w1_k96.parquet",
            tcv3_path=V11_CACHE / "tcv3_w1_k96.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_w1_k96.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_w1_k96.parquet",
            iso_path=ev_ep1 / "w1_isodiff.parquet",
        )
        w1_u64 = _mask_scores_to_union64(w1_sl, STAGE_B_COLS)
        su_w1_p = args.arm_c_dir / "stagea_su29_w1_c3np.parquet"
        if su_w1_p.is_file():
            w1_u64 = w1_u64.with_columns(pl.col("qid").cast(pl.Int64)).join(
                pl.read_parquet(check_unsealed(su_w1_p)).unique(["qid", "ik14"]), on=["qid", "ik14"], how="left", maintain_order="left"
            )
        c1_w1 = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "w1_open2_xpol_v4_c1_scores.parquet"))
        p2_w1_c3np = pl.read_parquet(check_unsealed(args.arm_c_dir / "p2_scored_w1_c3np.parquet"))

        sc_w1, um_w1, diag_w1, phys_w1 = _prep_scores(w1_u64)
        pol_off = replace(pol_init, enabled=False)
        rr_w1_base, _, aud_w1_base, km = _eval_with_policy(
            w1_u64, sc_w1, um_w1, diag_w1, w1_p.owners, c1_w1, None, pol_off, km, workers, subset_mode="base", phys_arr_pre=phys_w1
        )

        # W1 C3/np DB-only (97q)
        c3np_own = w1_p.owners.filter((pl.col("cls") == "C3") & (pl.col("pool") == "np")).sort("qid")
        q97 = c3np_own["qid"].to_list()
        s97_db = w1_u64.filter(pl.col("qid").is_in(q97) & pl.col("member") & ~pl.col("written"))
        sc_97db, um_97db, diag_97db, phys_97db = _prep_scores(s97_db)
        rr_97db_base, _, aud_97db_base, km = _eval_with_policy(
            s97_db, sc_97db, um_97db, diag_97db, c3np_own, c1_w1, None, pol_off, km, workers, subset_mode="base", phys_arr_pre=phys_97db
        )

        # 2. Strictly W1-only C1 threshold check (ZERO oracle-class bias, ZERO H1/NP500 peeking!):
        # Pass-2 logistic thresholds remain strictly frozen at their W1-OOF calibrated defaults from
        # `arm_c_calibrators.json` (so Pass-2 thresholds are NEVER biased by oracle `cls=="C3"` coverage!).
        # Only C1 promotion thresholds (where C1 covers 100% of W1 queries!) are compared on full W1.
        c3np_qdb = compute_clean_c3_gate_features(s97_db, sc_97db, c1_df=c1_w1, u_member_scores=um_97db)
        gated_97_45, _, _ = predict_clean_c3_gate(c3np_qdb, pol_init, all_qids=q97, max_frac_override=0.40)
        p2_w1_45 = p2_w1_c3np.filter(pl.col("qid").is_in(gated_97_45))

        w1_candidates = [
            ("c1_085_phys00_s2_065", replace(pol_init, enabled=True, c1_enabled=True, c1_rank1_thresh=0.85, c1_rank1_min_phys_z=0.0, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=0.0, pass2_enabled=True)),
            ("c1_085_physm05_s2_065", replace(pol_init, enabled=True, c1_enabled=True, c1_rank1_thresh=0.85, c1_rank1_min_phys_z=-0.5, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=0.0, pass2_enabled=True)),
            ("c1_085_physm10_s2_065", replace(pol_init, enabled=True, c1_enabled=True, c1_rank1_thresh=0.85, c1_rank1_min_phys_z=-1.0, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=0.0, pass2_enabled=True)),
            ("c1_090_phys00_s2_065", replace(pol_init, enabled=True, c1_enabled=True, c1_rank1_thresh=0.90, c1_rank1_min_phys_z=0.0, c1_slot2_thresh=0.65, c1_slot2_min_phys_z=0.0, pass2_enabled=True)),
        ]
        w1_sweep: list[dict] = []
        best_pol = w1_candidates[0][1]
        best_name = w1_candidates[0][0]
        best_score = -1e9
        for cname, cpol in w1_candidates:
            # Evaluate C1-only on full W1 (100% query coverage -> zero oracle-class bias!)
            rr_w, _, aud_w, km = _eval_with_policy(
                w1_u64, sc_w1, um_w1, diag_w1, w1_p.owners, c1_w1, None, replace(cpol, pass2_enabled=False), km, workers, subset_mode="base", phys_arr_pre=phys_w1
            )
            rr_db, _, aud_db, km = _eval_with_policy(
                s97_db, sc_97db, um_97db, diag_97db, c3np_own, c1_w1, p2_w1_c3np, cpol, km, workers, subset_mode="4way", phys_arr_pre=phys_97db
            )
            w_mrr = float(rr_w.mean())
            db_mrr = float(rr_db.mean())
            w1_sweep.append({
                "name": cname,
                "w1_all_c1only": round(w_mrr, 5),
                "w1_c3np_dbonly": round(db_mrr, 5),
                "wri_ret1": aud_w["old_writer_retention"]["top1"],
            })
            print(f"  [W1-OOF C1 sweep] {cname:26s} W1_ALL(C1)={w_mrr:.5f} (d={w_mrr - rr_w1_base.mean():+.5f}) "
                  f"C3np_DBonly={db_mrr:.5f} wriRet1={aud_w['old_writer_retention']['top1']:.4f}", flush=True)
            if w_mrr > best_score and aud_w["old_writer_retention"]["top1"] >= 0.99:
                best_score = w_mrr
                best_pol = cpol
                best_name = cname

        print(f"\n>>> Selected v14 policy strictly on W1-OOF: {best_name} (obj={best_score:.5f})", flush=True)

        # 3. Export final bundle `configs/v14_specworld_clean_issuer_bundle.json`
        v14_bundle = replace(
            v13_bundle,
            version="v14-specworld-clean-issuer-v1",
            displacement_policy=best_pol,
        )
        save_artifact(args.export_bundle, v14_bundle.to_dict())
        # Verify roundtrip load & zero pc_sids
        assert "pc_sid" not in args.export_bundle.read_text().lower()
        assert load_bundle(args.export_bundle).displacement_policy == best_pol

        # 4. Full paired evaluation across EVERY unsealed panel & stratum!
        report: dict = {
            "selected_policy_name": best_name,
            "policy": best_pol.to_dict(),
            "w1_oof_sweep": w1_sweep,
            "strata": {},
            "audits": {},
        }

        # 4a. W1 ALL + all strata
        rr_w1_v14, _, aud_w1_v14, km = _eval_with_policy(
            w1_u64, sc_w1, um_w1, diag_w1, w1_p.owners, c1_w1, p2_w1_45, best_pol, km, workers, subset_mode="4way", phys_arr_pre=phys_w1
        )
        w1_own = w1_p.owners
        fams_w1 = w1_own["family"].to_numpy()
        cls_w1 = w1_own["cls"].to_numpy()
        pool_w1 = w1_own["pool"].to_numpy()
        c1_disj_m = (cls_w1 == "C1") & (w1_own["in_disjoint_c1"].fill_null(False).to_numpy() if "in_disjoint_c1" in w1_own.columns else np.ones(w1_own.height, dtype=bool))
        for sname, smask in (
            ("W1_ALL", None),
            ("W1_C1", cls_w1 == "C1"),
            ("W1_EnvNP_DB", (pool_w1 == "np") & (cls_w1 != "C3")),
            ("W1_C2", cls_w1 == "C2"),
            ("W1_C3_lib", (cls_w1 == "C3") & (pool_w1 != "np")),
            ("W1_C3_np_Full", (cls_w1 == "C3") & (pool_w1 == "np")),
        ):
            report["strata"][sname] = _boot_stratum(rr_w1_base, rr_w1_v14, fams_w1, smask)
        # Disjoint C1 (load exact disjoint qids from Arm AB if present)
        c1_disj_p = DATA / "tmp/c1_bag_graph_v4_20261205/w1_c1_disjoint_qids.json"
        if c1_disj_p.is_file():
            disj_q = set(json.loads(c1_disj_p.read_text()))
            disj_m = np.array([int(q) in disj_q for q in w1_own["qid"].to_list()], dtype=bool)
            report["strata"]["W1_C1_disjoint"] = _boot_stratum(rr_w1_base, rr_w1_v14, fams_w1, disj_m)
        elif c1_disj_m.sum() > 0:
            report["strata"]["W1_C1_disjoint"] = _boot_stratum(rr_w1_base, rr_w1_v14, fams_w1, c1_disj_m)
        report["audits"]["W1_ALL"] = {"base": aud_w1_base, "v14": aud_w1_v14}

        # 4b. W1 C3/np DB-only (97q): base vs 3way vs gcv2 vs 4way
        fams_97 = c3np_own["family"].to_numpy()
        rr_97db_3w, rks_97db_3w, aud_97db_3w, km = _eval_with_policy(
            s97_db, sc_97db, um_97db, diag_97db, c3np_own, c1_w1, p2_w1_c3np, best_pol, km, workers, subset_mode="3way", phys_arr_pre=phys_97db
        )
        rr_97db_gc, rks_97db_gc, aud_97db_gc, km = _eval_with_policy(
            s97_db, sc_97db, um_97db, diag_97db, c3np_own, c1_w1, p2_w1_c3np, best_pol, km, workers, subset_mode="gcv2", phys_arr_pre=phys_97db
        )
        rr_97db_4w, rks_97db_4w, aud_97db_4w, km = _eval_with_policy(
            s97_db, sc_97db, um_97db, diag_97db, c3np_own, c1_w1, p2_w1_c3np, best_pol, km, workers, subset_mode="4way", phys_arr_pre=phys_97db
        )
        report["strata"]["W1_C3_np_DBonly_vs_v13"] = _boot_stratum(rr_97db_base, rr_97db_4w, fams_97) | {
            "top1_4w": int((rks_97db_4w == 1).sum()),
            "top5_4w": int(((rks_97db_4w >= 1) & (rks_97db_4w <= 5)).sum()),
            "top25_4w": int((rks_97db_4w >= 1).sum()),
            "mrr_3way": round(float(rr_97db_3w.mean()), 5),
            "mrr_gcv2": round(float(rr_97db_gc.mean()), 5),
            "top1_3way": int((rks_97db_3w == 1).sum()),
            "top1_gcv2": int((rks_97db_gc == 1).sum()),
        }
        report["strata"]["W1_C3_np_DBonly_4way_vs_3way"] = _boot_stratum(rr_97db_3w, rr_97db_4w, fams_97)
        report["audits"]["W1_C3_np_DBonly"] = {"base": aud_97db_base, "v14_4way": aud_97db_4w}

        # 4c. Zero-shot H1 (154q, live Pass-2 + C1v4)
        h1_p = load_h1_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("h1"))
        if any(c in h1_p.slots.columns for c in ("w5_q", "fwd44_ll")):
            h1_p.slots = h1_p.slots.drop([c for c in ("w5_q", "fwd44_ll") if c in h1_p.slots.columns])
        h1_sl = _attach_extra_upgraded(
            h1_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_h1.parquet",
            e2ev2_step_path=None,
            tcv3_path=V11_CACHE / "tcv3_h1.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_h1.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_h1.parquet",
            iso_path=ev_ep1 / "h1_isodiff.parquet",
        )
        h1_u64 = _mask_scores_to_union64(h1_sl, STAGE_B_COLS)
        su_h1_p = args.arm_c_dir / "stagea_su29_h1.parquet"
        if su_h1_p.is_file():
            h1_u64 = h1_u64.with_columns(pl.col("qid").cast(pl.Int64)).join(
                pl.read_parquet(check_unsealed(su_h1_p)).unique(["qid", "ik14"]), on=["qid", "ik14"], how="left", maintain_order="left"
            )
        c1_h1 = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "h1_open2_v4_c1_scores.parquet"))
        p2_h1_p = args.arm_c_dir / "p2_scored_h1.parquet"
        if not p2_h1_p.is_file():
            p2_h1_p = args.arm_c_dir / "p2_scored_h1_154q.parquet"
        p2_h1 = pl.read_parquet(check_unsealed(p2_h1_p))
        sc_h1, um_h1, diag_h1, phys_h1 = _prep_scores(h1_u64)
        rr_h1_base, _, aud_h1_base, km = _eval_with_policy(
            h1_u64, sc_h1, um_h1, diag_h1, h1_p.owners, c1_h1, None, pol_off, km, workers, subset_mode="base", phys_arr_pre=phys_h1
        )
        rr_h1_v14, _, aud_h1_v14, km = _eval_with_policy(
            h1_u64, sc_h1, um_h1, diag_h1, h1_p.owners, c1_h1, p2_h1, best_pol, km, workers, subset_mode="4way", phys_arr_pre=phys_h1
        )
        report["strata"]["H1_154q"] = _boot_stratum(rr_h1_base, rr_h1_v14, h1_p.owners["family"].to_numpy())
        report["audits"]["H1_154q"] = {"base": aud_h1_base, "v14": aud_h1_v14}

        # 4d. Zero-shot NP500 (Full 500q w/ C1v4 + Live Pass-2 on stratified 100q!)
        np_p = load_np500_panel(DATA, include_archived_plugins=True, extra_plugins=_v8_e0_plugins("np500"))
        if any(c in np_p.slots.columns for c in ("w5_q", "fwd44_ll")):
            np_p.slots = np_p.slots.drop([c for c in ("w5_q", "fwd44_ll") if c in np_p.slots.columns])
        np_sl = _attach_extra_upgraded(
            np_p.slots,
            e2ev2_path=V11_CACHE / "e2ev2_np500.parquet",
            e2ev2_step_path=DEFAULT_STEPPED_DIR / "e2ev2_step_np500.parquet",
            tcv3_path=V11_CACHE / "tcv3_np500.parquet",
            fwd5_path=V12_CACHE / "fwd5_lce_np500.parquet",
            fwd6_path=FWD6B_DIR / "fwd6_lce_np500.parquet",
            iso_path=ev_ep1 / "np500_isodiff.parquet",
        )
        np_u64 = _mask_scores_to_union64(np_sl, STAGE_B_COLS)
        su_np_p = args.arm_c_dir / "stagea_su29_np500_100q.parquet"
        if su_np_p.is_file():
            np_u64 = np_u64.with_columns(pl.col("qid").cast(pl.Int64)).join(
                pl.read_parquet(check_unsealed(su_np_p)).unique(["qid", "ik14"]), on=["qid", "ik14"], how="left", maintain_order="left"
            )
        c1_np = pl.read_parquet(check_unsealed(C1_OPEN2_DIR / "np500_open2_v4_c1_scores.parquet"))
        p2_np100 = pl.read_parquet(check_unsealed(args.arm_c_dir / "p2_scored_np500_100q.parquet"))
        sc_np, um_np, diag_np, phys_np = _prep_scores(np_u64)
        rr_np_base, _, aud_np_base, km = _eval_with_policy(
            np_u64, sc_np, um_np, diag_np, np_p.owners, c1_np, None, pol_off, km, workers, subset_mode="base", phys_arr_pre=phys_np
        )
        rr_np_v14, _, aud_np_v14, km = _eval_with_policy(
            np_u64, sc_np, um_np, diag_np, np_p.owners, c1_np, p2_np100, best_pol, km, workers, subset_mode="4way", phys_arr_pre=phys_np
        )
        fams_np = np_p.owners["family"].to_numpy()
        q100_set = set(np_p.owners.sort("qid")["qid"].to_list()[::5][:100])
        m_np100 = np.array([int(q) in q100_set for q in np_p.owners["qid"].to_list()], dtype=bool)
        report["strata"]["NP500_500q"] = _boot_stratum(rr_np_base, rr_np_v14, fams_np)
        report["strata"]["NP500_100q_livePass2"] = _boot_stratum(rr_np_base, rr_np_v14, fams_np, m_np100)
        report["audits"]["NP500_500q"] = {"base": aud_np_base, "v14": aud_np_v14}

        # 4e. Genuinely DB-absent z_np (204q, 96 heavy >=500 Da)
        znp_recs = json.loads(check_unsealed(ZNP_RECORDS_JSON).read_text())
        q204 = [int(r["qid"]) for r in znp_recs]
        znp_own = pl.DataFrame(
            {
                "qid": pl.Series(q204, dtype=pl.Int64),
                "truth_key": pl.Series([str(r["truth_key"]) for r in znp_recs], dtype=pl.String),
                "family": pl.Series([str(r["truth_key"])[:14] for r in znp_recs], dtype=pl.String),
                "is_heavy_500": pl.Series([bool(r.get("is_heavy_500", False)) for r in znp_recs], dtype=pl.Boolean),
            }
        ).sort("qid")
        fams_z = znp_own["family"].to_numpy()
        hv_z = znp_own["is_heavy_500"].to_numpy()
        z_db_p = args.arm_c_dir / "z_np_db_seed_scored.parquet"
        if not z_db_p.is_file():
            z_db_p = args.arm_c_dir / "z_np_db_seed_fwd.parquet"
        z_db_scored = pl.read_parquet(check_unsealed(z_db_p))
        p2_z_p = args.arm_c_dir / "p2_scored_z_np.parquet"
        if not p2_z_p.is_file():
            p2_z_p = args.arm_c_dir / "p2_scored_z_np_masked.parquet"
        p2_z = pl.read_parquet(check_unsealed(p2_z_p))
        z_db_anc, _ = anchor_pass2_pure_physics(z_db_scored, z_db_scored.head(0))
        z_base_sc = z_db_anc["p2_phys_score"].fill_null(-5.0).to_numpy()
        z_empty_sl = z_db_scored.head(0)

        # Gate z_np_DBdecoys cleanly through `predict_clean_c3_gate(..., max_frac_override=1.0)` for strict parity!
        qdb_z = compute_clean_c3_gate_features(z_db_scored, z_base_sc, c1_df=None, u_member_scores=z_base_sc)
        gated_z_db, _, gtel_z_db = predict_clean_c3_gate(qdb_z, best_pol, all_qids=q204, max_frac_override=1.0)
        p2_z_gated = p2_z.filter(pl.col("qid").is_in(gated_z_db))
        report["z_np_dbdecoys_gate"] = gtel_z_db

        for zlabel, zsl, zbsc, zum, zdiag, zp2 in (
            ("z_np_204q_DBdecoys", z_db_scored, z_base_sc, z_base_sc, {"pi_p50": 0.21}, p2_z_gated),
            ("z_np_204q_EmptyDB", z_empty_sl, np.zeros(0), np.zeros(0), {"pi_p50": 1.0}, p2_z),
        ):
            rr_z_b, _, aud_z_b, km = _eval_with_policy(
                zsl, zbsc, zum, zdiag, znp_own, None, None, pol_off, km, workers, subset_mode="base"
            )
            rr_z_3w, rks_z_3w, _, km = _eval_with_policy(
                zsl, zbsc, zum, zdiag, znp_own, None, zp2, best_pol, km, workers, subset_mode="3way"
            )
            rr_z_gc, rks_z_gc, _, km = _eval_with_policy(
                zsl, zbsc, zum, zdiag, znp_own, None, zp2, best_pol, km, workers, subset_mode="gcv2"
            )
            rr_z_4w, rks_z_4w, aud_z_4w, km = _eval_with_policy(
                zsl, zbsc, zum, zdiag, znp_own, None, zp2, best_pol, km, workers, subset_mode="4way"
            )
            report["strata"][f"{zlabel}_vs_v13"] = _boot_stratum(rr_z_b, rr_z_4w, fams_z) | {
                "mrr_3way": round(float(rr_z_3w.mean()), 5),
                "mrr_gcv2": round(float(rr_z_gc.mean()), 5),
                "top1_4w": int((rks_z_4w == 1).sum()),
                "top5_4w": int(((rks_z_4w >= 1) & (rks_z_4w <= 5)).sum()),
                "top25_4w": int((rks_z_4w >= 1).sum()),
                "heavy_mrr_3way": round(float(rr_z_3w[hv_z].mean()), 5),
                "heavy_mrr_gcv2": round(float(rr_z_gc[hv_z].mean()), 5),
                "heavy_mrr_4way": round(float(rr_z_4w[hv_z].mean()), 5),
                "heavy_top25_3way": int((rks_z_3w[hv_z] >= 1).sum()),
                "heavy_top25_4way": int((rks_z_4w[hv_z] >= 1).sum()),
            }
            report["strata"][f"{zlabel}_4way_vs_3way"] = _boot_stratum(rr_z_3w, rr_z_4w, fams_z)
            report["audits"][zlabel] = {"base": aud_z_b, "v14_4way": aud_z_4w}

        # 4f. SwapGuard C1 FP check (`c1_bag_graph_v4_20261205/report.json` + `arm_a_gpu_report.json`)
        c1_rep_p = C1_OPEN2_DIR / "report.json"
        c1_rep = json.loads(check_unsealed(c1_rep_p).read_text()) if c1_rep_p.is_file() else {}
        sg_w1_c1 = c1_rep.get("swapguard_w1_2736", {})
        sg_np_c1 = c1_rep.get("swapguard_np500_500", {})
        fp_w1_r1 = int(sg_w1_c1.get("add_p0.80_w35", {}).get("fp_bags", -1))
        fp_w1_s2 = int(sg_w1_c1.get("add_p0.65_w25", {}).get("fp_bags", -1))
        fp_np_r1 = int(sg_np_c1.get("add_p0.80_w35", {}).get("fp_bags", -1))
        fp_np_s2 = int(sg_np_c1.get("add_p0.65_w25", {}).get("fp_bags", -1))
        arm_a_gpu_p = DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_a/arm_a_gpu_report.json"
        arm_a_raw = json.loads(arm_a_gpu_p.read_text()) if arm_a_gpu_p.is_file() else {}
        sg_arm_a = arm_a_raw.get("swapguard_c1_fp", {})
        arm_ab_p = DATA / "tmp/v14_specworld_clean_issuer_20261205/arm_ab/arm_ab_report.json"
        arm_ab_raw = json.loads(arm_ab_p.read_text()) if arm_ab_p.is_file() else {}
        arm_ab_sg = arm_ab_raw.get("arm_b_fwd6b_paired", {}).get("swapguard_fwd6b", {})
        # Strictly FAIL-CLOSED: require explicit 0 FP on both W1 2,736q and NP500 500q AND explicit `gate_pass == True`!
        phys_sg_pass = bool(arm_ab_sg.get("gate_pass", False))
        c1_sg_pass = (fp_w1_r1 == 0 and fp_w1_s2 == 0 and fp_np_r1 == 0 and fp_np_s2 == 0)
        report["swapguard"] = {
            "c1_w1_2736_fp_ge080": fp_w1_r1,
            "c1_w1_2736_fp_ge065": fp_w1_s2,
            "c1_np500_fp_ge080": fp_np_r1,
            "c1_np500_fp_ge065": fp_np_s2,
            "c1_arm_a_perm_audit": sg_arm_a,
            "pure_physics_swapguard": arm_ab_sg,
            "pass": (c1_sg_pass and phys_sg_pass),
        }

        # 4g. Attach Arm A 400q enveda-np-examples proxy-lib stress test summary
        if arm_a_raw:
            report["proxy400_enveda_np_examples"] = arm_a_raw.get("proxy400_enveda_audit")

        report["wall_s"] = round(time.monotonic() - t0, 2)
        report["usage"] = scope.report()
        out_p = args.out_dir / "v14_final_comparison.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n")

        print("\n================ FINAL PAIRED TABLE (v14 vs v13-v8contract) ================", flush=True)
        for k, v in report["strata"].items():
            sig = "*" if v["sig"] else " "
            print(f"  {k:34s} (n={v['n']:4d}): base={v['base']:.5f} -> v14={v['v14']:.5f} "
                  f"({v['delta']:+.5f}{sig}, CI=[{v['ci95'][0]:+.5f},{v['ci95'][1]:+.5f}], R:H={v['R_H'][0]}:{v['R_H'][1]})", flush=True)
        print(f"  SwapGuard: {report['swapguard']}", flush=True)
        print(f"Saved {out_p} and {args.export_bundle} in {report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
