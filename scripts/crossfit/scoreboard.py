from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.pipeline.crossfit import lb_calibrate, panel, roster
from scripts.crossfit.lb_calibrate import HELD, _load_rr

SHOW_STRATA = ("c1_np", "c1_other", "c2_np_lowlit", "c2_np_not_pc", "c2_other_lowlit", "c3_np", "c3_other")


def _default_registry() -> dict[str, dict]:
    reg: dict[str, dict] = {}
    cand = {
        "v3_spectral": ("bag_v3_f0", "inverse_bag_v3_f0/spectral"),
        "v3_full": ("bag_v3_f0", "inverse_bag_v3_f0/full"),
        "v4_spectral": ("bag_v4_f0", "inverse_bag_v4_f0/spectral"),
        "v4_full": ("bag_v4_f0", "inverse_bag_v4_f0/full"),
        "anchor4_v3_iso_gated": ("anchor4_v3_iso_gated_s2_f0", "anchor4_v3_isophys/v3_spec+iso4+prior+c1gate"),
    }
    for name, (fam, prefix) in cand.items():
        p_cls = panel.RUNS / f"{prefix}__class.parquet"
        p_all = panel.RUNS / f"{prefix}__all.parquet"
        if p_cls.is_file() and p_all.is_file():
            reg[name] = {
                "family": fam,
                "fold": 0,
                "score": None,
                "panel_issued": {"class": str(p_cls), "all": str(p_all)},
            }
    return reg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=HELD / "public.json")
    parser.add_argument("--anchors", type=Path, default=HELD / "anchors_s2_f0.json")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--arm", nargs=3, action="append", metavar=("NAME", "CLASS_PQ", "ALL_PQ"), default=[])
    parser.add_argument("--baseline", default="anchor4_v3_iso_gated")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--include-bad-mass", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    entries = json.loads(args.public.read_text())
    if args.anchors.is_file():
        entries.update(json.loads(args.anchors.read_text()))
    for k, v in _default_registry().items():
        entries.setdefault(k, v)
    for ep in args.extra:
        entries.update(json.loads(ep.read_text()))
    for name, cls_p, all_p in args.arm:
        entries[name] = {
            "family": name,
            "fold": 0,
            "score": None,
            "panel_issued": {"class": cls_p, "all": all_p},
        }

    table = roster.load()
    panel_bags_all = panel.bags(table)
    annotated = lb_calibrate.annotate_panel(panel_bags=panel_bags_all, table=table, mass_ok_only=not args.include_bad_mass)
    rr_dir = HELD / "rr/all"

    summaries: dict[str, dict[str, dict]] = {"timstof_primary": {}, "inst_adjusted": {}}
    loaded_rr: dict[str, tuple] = {}
    for name, entry in entries.items():
        rr_cls, rr_all = _load_rr(rr_dir, name, entry, table, panel_bags_all)
        if rr_cls is None or rr_all is None:
            continue
        loaded_rr[name] = (rr_cls, rr_all)
        fold_arg = entry.get("fold")
        for mode in ("timstof_primary", "inst_adjusted"):
            summaries[mode][name] = lb_calibrate.summarize_system(
                annotated,
                rr_cls,
                rr_all,
                mode=mode,
                fold=fold_arg,
                draws=args.draws,
                seed=20261213,
            )

    scores = {k: float(entries[k]["score"]) for k in loaded_rr if entries[k].get("score") is not None}
    families = {k: str(entries[k].get("family", k)) for k in loaded_rr}
    cons = lb_calibrate.default_probe_constraints()

    cals: dict[str, dict] = {}
    mats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mode in ("timstof_primary", "inst_adjusted"):
        vecs = {k: [summaries[mode][k]["strata"][s]["rr"] for s in lb_calibrate.STRATA] for k in loaded_rr}
        ses = {k: [summaries[mode][k]["strata"][s]["se"] for s in lb_calibrate.STRATA] for k in loaded_rr}
        cals[mode] = lb_calibrate.evaluate_calibration(vecs, scores, families, se_vectors=ses, constraints=cons)
        scored_names = cals[mode]["systems"]
        a = np.array([vecs[k] for k in scored_names], dtype=np.float64)
        y = np.array([scores[k] for k in scored_names], dtype=np.float64)
        mats[mode] = (a, y)

    w_inst = cals["inst_adjusted"]["weights"]
    w_tims = cals["timstof_primary"]["weights"]
    a_inst, y_inst = mats["inst_adjusted"]
    eff_slack = float(cals["inst_adjusted"]["effective_slack"])

    f0_names = [k for k in loaded_rr if entries[k].get("fold") == 0]
    rows_out: list[dict] = []
    for name in f0_names:
        v_inst = np.array([summaries["inst_adjusted"][name]["strata"][s]["rr"] for s in lb_calibrate.STRATA], dtype=np.float64)
        v_tims = np.array([summaries["timstof_primary"][name]["strata"][s]["rr"] for s in lb_calibrate.STRATA], dtype=np.float64)
        p_inst = float(v_inst @ np.array([w_inst[s] for s in lb_calibrate.STRATA]))
        p_tims = float(v_tims @ np.array([w_tims[s] for s in lb_calibrate.STRATA]))
        adm = lb_calibrate.admissible_interval(a_inst, y_inst, v_inst, slack=eff_slack, constraints=cons)
        comp = None
        if args.baseline in loaded_rr and name != args.baseline:
            r_ac, r_aa = loaded_rr[args.baseline]
            r_bc, r_ba = loaded_rr[name]
            comp = lb_calibrate.compare_systems(
                annotated,
                r_ac,
                r_aa,
                r_bc,
                r_ba,
                w_inst,
                draws=args.draws,
                seed=20261213,
                a_fit=a_inst,
                y_fit=y_inst,
                slack=eff_slack,
                constraints=cons,
                fold=0,
            )
        rows_out.append({
            "name": name,
            "lb_true": scores.get(name),
            "strata_inst": {s: round(float(summaries["inst_adjusted"][name]["strata"][s]["rr"]), 4) for s in SHOW_STRATA},
            "pred_inst": round(p_inst, 4),
            "adm_inst": [round(float(adm[0]), 4), round(float(adm[1]), 4)],
            "pred_tims": round(p_tims, 4),
            "vs_baseline": comp,
        })

    rows_out.sort(key=lambda r: r["pred_inst"], reverse=True)
    hdr = f"{'system':24s} | {'c1_np':>6s} {'c1_oth':>6s} {'c2_nlo':>6s} {'c2_npc':>6s} {'c2_olo':>6s} {'c3_np':>6s} {'c3_oth':>6s} | {'inst':>6s} {'[adm]':>13s} {'tims':>6s} | {'dLB vs ' + args.baseline}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows_out:
        st = r["strata_inst"]
        lb_tag = f"*{r['lb_true']:.3f}" if r["lb_true"] is not None else f" {r['pred_inst']:.4f}"
        comp = r["vs_baseline"]
        if comp is not None:
            ci = comp["ci95"]
            d_str = f"{comp['delta']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]"
        else:
            d_str = "(baseline)" if r["name"] == args.baseline else "-"
        print(
            f"{r['name']:24s} | {st['c1_np']:6.3f} {st['c1_other']:6.3f} {st['c2_np_lowlit']:6.3f} "
            f"{st['c2_np_not_pc']:6.3f} {st['c2_other_lowlit']:6.3f} {st['c3_np']:6.3f} {st['c3_other']:6.3f} | "
            f"{lb_tag:>6s} [{r['adm_inst'][0]:.3f},{r['adm_inst'][1]:.3f}] {r['pred_tims']:6.4f} | {d_str}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"rows": rows_out, "calibrations": cals}, indent=2) + "\n")


if __name__ == "__main__":
    main()
