from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import lb_calibrate, panel, roster

HELD = panel.RUNS / "heldout"
OUT = HELD / "lb_calibrate.json"
_judge_issued = lb_calibrate.judge_issued
_load_rr = lb_calibrate.load_rr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=HELD / "public.json")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--ridge", type=float, default=lb_calibrate.DEFAULT_RIDGE)
    parser.add_argument("--slack", type=float, default=lb_calibrate.DEFAULT_SLACK)
    parser.add_argument("--c1-fame-reweight", action="store_true")
    parser.add_argument("--include-bad-mass", action="store_true")
    parser.add_argument("--align-fold", type=int, default=-1)
    parser.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"), default=[])
    args = parser.parse_args()

    public = json.loads(args.public.read_text())
    for ep in args.extra:
        public.update(json.loads(ep.read_text()))

    table = roster.load()
    panel_bags_all = panel.bags(table)
    annotated = lb_calibrate.annotate_panel(panel_bags=panel_bags_all, table=table, mass_ok_only=not args.include_bad_mass)
    rr_dir = HELD / "rr/all"
    align_fold = None if args.align_fold < 0 else int(args.align_fold)

    system_summaries: dict[str, dict[str, dict]] = {"timstof_primary": {}, "inst_adjusted": {}}
    loaded_rr: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    fold0_check: dict[str, dict] = {}
    ann_bags = annotated.select("bag")
    for name, entry in public.items():
        rr_cls, rr_all = _load_rr(rr_dir, name, entry, table, panel_bags_all)
        if rr_cls is None or rr_all is None:
            continue
        loaded_rr[name] = (rr_cls, rr_all)
        raw_fold = entry.get("fold")
        fold_arg = align_fold if (align_fold is not None and raw_fold is None) else raw_fold
        for mode in ("timstof_primary", "inst_adjusted"):
            system_summaries[mode][name] = lb_calibrate.summarize_system(
                annotated,
                rr_cls,
                rr_all,
                mode=mode,
                fold=fold_arg,
                draws=args.draws,
                c1_fame_reweight=args.c1_fame_reweight,
            )
        if raw_fold is None and rr_cls.join(ann_bags, on="bag", how="inner").height == annotated.height:
            full = lb_calibrate.summarize_system(
                annotated,
                rr_cls,
                rr_all,
                mode="timstof_primary",
                fold=None,
                draws=0,
                c1_fame_reweight=args.c1_fame_reweight,
            )
            f0 = lb_calibrate.summarize_system(
                annotated,
                rr_cls,
                rr_all,
                mode="timstof_primary",
                fold=0,
                draws=0,
                c1_fame_reweight=args.c1_fame_reweight,
            )
            diff = np.abs(np.array(f0["vector"]) - np.array(full["vector"]))
            finite = diff[np.isfinite(diff)]
            fold0_check[name] = {
                "full_vector": full["vector"],
                "fold0_vector": f0["vector"],
                "max_abs_diff": float(finite.max()) if finite.size else float("nan"),
            }

    scores = {n: float(public[n]["score"]) for n in public if public[n].get("score") is not None}
    families = {n: str(public[n].get("family", n)) for n in public}
    learned = {n: bool(public[n].get("learned", public[n].get("fold") is not None)) for n in public}
    probe_cons = lb_calibrate.default_probe_constraints()
    tight_cons = lb_calibrate.tight_probe_constraints()

    results = {
        "panel": panel.PANEL.name,
        "align_fold": align_fold,
        "strata": list(lb_calibrate.STRATA),
        "constraints": list(probe_cons.labels),
        "systems_loaded": sorted(system_summaries["timstof_primary"]),
        "scored_with_lb": sorted(n for n in system_summaries["timstof_primary"] if n in scores),
        "unsubmitted": sorted(n for n in system_summaries["timstof_primary"] if n not in scores),
        "summaries": system_summaries,
        "fold0_vs_full_check": fold0_check,
        "calibrations": {},
        "discounted_tight": {},
        "predictions_unsubmitted": {},
        "comparisons": {},
    }

    for mode in ("timstof_primary", "inst_adjusted"):
        vecs = {n: d["vector"] for n, d in system_summaries[mode].items()}
        ses = {n: d["se_vector"] for n, d in system_summaries[mode].items()}
        results["discounted_tight"][mode] = lb_calibrate.evaluate_discounted_calibration(
            vecs, scores, learned, constraints=tight_cons, ridge=args.ridge
        )
        for tag, cons in (("unconstrained", None), ("probe_constrained", probe_cons)):
            key = f"{mode}|{tag}"
            cal = lb_calibrate.evaluate_calibration(
                vecs,
                scores,
                families,
                se_vectors=ses,
                constraints=cons,
                ridge=args.ridge,
                slack=args.slack,
            )
            results["calibrations"][key] = cal
            if "weights" in cal:
                fit_names = cal["systems"]
                a_fit = np.array([vecs[n] for n in fit_names], dtype=np.float64)
                y_fit = np.array([scores[n] for n in fit_names], dtype=np.float64)
                w_fit = np.array([cal["weights"][s] for s in lb_calibrate.STRATA], dtype=np.float64)
                preds = {}
                for u in results["unsubmitted"]:
                    row = np.array(vecs[u], dtype=np.float64)
                    if not np.all(np.isfinite(row)):
                        continue
                    lo, hi = lb_calibrate.admissible_interval(
                        a_fit,
                        y_fit,
                        row,
                        slack=cal["effective_slack"],
                        constraints=cons,
                    )
                    pred = float(row @ w_fit)
                    pse = float(np.sqrt(np.sum((w_fit * np.array(ses[u], dtype=np.float64)) ** 2)))
                    preds[u] = {"predicted": pred, "panel_se_indep": pse, "admissible": [lo, hi], "width": float(hi - lo)}
                if preds:
                    results["predictions_unsubmitted"][key] = preds

    if args.compare:
        cal_ref = results["calibrations"].get("timstof_primary|probe_constrained")
        if cal_ref and "weights" in cal_ref:
            vecs_t = {n: d["vector"] for n, d in system_summaries["timstof_primary"].items()}
            fit_names = cal_ref["systems"]
            a_fit = np.array([vecs_t[n] for n in fit_names], dtype=np.float64)
            y_fit = np.array([scores[n] for n in fit_names], dtype=np.float64)
            for name_a, name_b in args.compare:
                if name_a not in loaded_rr or name_b not in loaded_rr:
                    continue
                cmp_res = lb_calibrate.compare_systems(
                    annotated,
                    loaded_rr[name_a][0],
                    loaded_rr[name_a][1],
                    loaded_rr[name_b][0],
                    loaded_rr[name_b][1],
                    cal_ref["weights"],
                    a_fit=a_fit,
                    y_fit=y_fit,
                    slack=cal_ref["effective_slack"],
                    constraints=probe_cons,
                    draws=args.draws,
                    c1_fame_reweight=args.c1_fame_reweight,
                )
                results["comparisons"][f"{name_b} - {name_a}"] = cmp_res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    for key, cal in results["calibrations"].items():
        if "loo" not in cal:
            print(key, cal)
            continue
        loo = cal["loo"]
        lofo = cal["lofo"]
        lofo_str = f"LOFO R2={lofo['r2']:.4f} RMSE={lofo['rmse']:.4f}" if "r2" in lofo else "LOFO skipped"
        print(f"{key:34s} n={loo['n']} LOO R2={loo['r2']:.4f} RMSE={loo['rmse']:.4f} pair={loo['pairwise_accuracy']:.3f} | {lofo_str}")
        print("  weights:", {k: round(v, 4) for k, v in cal["weights"].items()})
        if key in results["predictions_unsubmitted"]:
            print("  unsubmitted:", results["predictions_unsubmitted"][key])
    for mode, dt in results["discounted_tight"].items():
        if "best_alpha" in dt:
            print(
                f"discounted_tight|{mode:15s} alpha={dt['best_alpha']:.2f} s_min={dt['min_feasible_slack']:.4f} "
                f"in_sample R2={dt['in_sample']['r2']:.4f} LOO R2={dt['loo']['r2']:.4f} RMSE={dt['loo']['rmse']:.4f}"
            )
    for label, cmp_res in results["comparisons"].items():
        print(
            f"COMPARE {label}: delta={cmp_res['delta']:+.4f} +/-{cmp_res['se']:.4f} "
            f"CI95=[{cmp_res['ci95'][0]:+.4f}, {cmp_res['ci95'][1]:+.4f}] "
            f"c12={cmp_res['delta_c12']:+.4f} [{cmp_res['ci95_c12'][0]:+.4f}, {cmp_res['ci95_c12'][1]:+.4f}] "
            f"adm=[{cmp_res['admissible_delta'][0]:+.4f}, {cmp_res['admissible_delta'][1]:+.4f}] "
            f"tims_vs_pub_c2={cmp_res['timstof_vs_pub_c2_gap']:+.4f}"
        )


if __name__ == "__main__":
    main()
