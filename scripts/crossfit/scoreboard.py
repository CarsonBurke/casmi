from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import lb_calibrate, panel, roster

HELD = panel.RUNS / "heldout"


def _resolve_path(raw: str) -> str:
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    if p.exists():
        return str(p.resolve())
    return str(panel.RUNS / p)


def _default_registry() -> dict[str, dict]:
    reg: dict[str, dict] = {}
    cand = {
        "v3_spectral": ("bag_v3_f0", "inverse_bag_v3_f0/spectral"),
        "v3_full": ("bag_v3_f0", "inverse_bag_v3_f0/full"),
        "v3_gated": ("bag_v3_f0_gated", "c1_gate/inverse_bag_v3_f0_gated"),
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


def audit_issued_files(entry: dict, wanted_mols: set[str]) -> list[str]:
    extra = entry.get("panel_issued")
    if not extra or "class" not in extra or "all" not in extra:
        return []
    flags: list[str] = []
    for arm in ("class", "all"):
        p = Path(extra[arm])
        if not p.is_absolute():
            p = panel.RUNS / p
        if not p.is_file():
            continue
        df = pl.read_parquet(p, columns=["molecule_id", "rank", "key"])
        n_total = df.height
        n_uniq = df.unique(["molecule_id", "key"]).height
        if n_uniq < n_total:
            flags.append(f"{arm}:dup_keys={n_total - n_uniq}")
        seen = set(df["molecule_id"].unique().to_list())
        cov = len(seen & wanted_mols) / max(len(wanted_mols), 1)
        if cov < 0.95:
            flags.append(f"{arm}:cov={cov:.2f}")
    return flags


def build_scoreboard(
    entries: dict[str, dict],
    *,
    baseline: str = "anchor4_v3_iso_gated",
    draws: int = 1000,
    mass_ok_only: bool = True,
    seed: int = 20261213,
) -> tuple[list[dict], dict[str, dict]]:
    table = roster.load()
    panel_bags_all = panel.bags(table)
    annotated = lb_calibrate.annotate_panel(panel_bags=panel_bags_all, table=table, mass_ok_only=mass_ok_only)
    rr_dir = HELD / "rr/all"
    f0_mols = set(annotated.filter(pl.col("fold") == 0)["molecule_id"].to_list())

    summaries: dict[str, dict[str, dict]] = {"timstof_primary": {}, "inst_adjusted": {}}
    loaded_rr: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    hygiene: dict[str, list[str]] = {}
    for name, entry in entries.items():
        rr_cls, rr_all = lb_calibrate.load_rr(rr_dir, name, entry, table, panel_bags_all)
        if rr_cls is None or rr_all is None:
            continue
        loaded_rr[name] = (rr_cls, rr_all)
        fold_arg = entry.get("fold")
        if fold_arg == 0:
            hygiene[name] = audit_issued_files(entry, f0_mols)
        for mode in ("timstof_primary", "inst_adjusted"):
            summaries[mode][name] = lb_calibrate.summarize_system(
                annotated,
                rr_cls,
                rr_all,
                mode=mode,
                fold=fold_arg,
                draws=draws,
                seed=seed,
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

    w_tims = cals["timstof_primary"]["weights"]
    w_tims_vec = np.array([w_tims[s] for s in lb_calibrate.STRATA], dtype=np.float64)
    c12_mask = np.array([s in lb_calibrate.C12_STRATA for s in lb_calibrate.STRATA], dtype=bool)
    a_tims, y_tims = mats["timstof_primary"]
    eff_slack = float(cals["timstof_primary"]["effective_slack"])

    f0_names = [k for k in loaded_rr if entries[k].get("fold") == 0]
    rows_out: list[dict] = []
    for name in f0_names:
        st_obj = summaries["timstof_primary"][name]
        st = st_obj["strata"]
        rw = st_obj["raw"]
        v_tims = np.array([st[s]["rr"] for s in lb_calibrate.STRATA], dtype=np.float64)
        p_tot = float(v_tims @ w_tims_vec)
        p_c12 = float((v_tims * c12_mask) @ w_tims_vec)
        adm = lb_calibrate.admissible_interval(a_tims, y_tims, v_tims, slack=eff_slack, constraints=cons)
        comp = None
        if baseline in loaded_rr and name != baseline:
            r_ac, r_aa = loaded_rr[baseline]
            r_bc, r_ba = loaded_rr[name]
            comp = lb_calibrate.compare_systems(
                annotated,
                r_ac,
                r_aa,
                r_bc,
                r_ba,
                w_tims,
                draws=draws,
                seed=seed,
                a_fit=a_tims,
                y_fit=y_tims,
                slack=eff_slack,
                constraints=cons,
                fold=0,
            )
        flags = list(hygiene.get(name, []))
        if comp is not None and comp["delta_c12"] < -0.005 and comp["delta"] > 0.0:
            flags.append("C3_SLACK_ONLY:dC12<0")
        rows_out.append({
            "name": name,
            "lb_true": scores.get(name),
            "pareto": {
                "c1_np": round(float(st["c1_np"]["rr"]), 4),
                "c1_o_in": round(float(rw["c1_other_in_cat"]["rr"]), 4),
                "c1_o_ab": round(float(rw["c1_other_absent"]["rr"]), 4),
                "c2_n_hi": round(float(st["c2_np_highlit"]["rr"]), 4),
                "c2_n_md": round(float(st["c2_np_modlit"]["rr"]), 4),
                "c2_n_lo": round(float(st["c2_np_lowlit"]["rr"]), 4),
                "c2_npc": round(float(st["c2_np_not_pc"]["rr"]), 4),
                "c2_o_lo": round(float(st["c2_other_lowlit"]["rr"]), 4),
                "c3_np": round(float(st["c3_np"]["rr"]), 4),
                "c3_oth": round(float(st["c3_other"]["rr"]), 4),
            },
            "pred_c12": round(p_c12, 4),
            "pred_tims": round(p_tot, 4),
            "adm_tims": [round(float(adm[0]), 4), round(float(adm[1]), 4)],
            "vs_baseline": comp,
            "flags": flags,
        })

    rows_out.sort(key=lambda r: (r["pred_c12"], r["pred_tims"]), reverse=True)
    return rows_out, cals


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
            "panel_issued": {"class": _resolve_path(cls_p), "all": _resolve_path(all_p)},
        }

    rows_out, cals = build_scoreboard(
        entries,
        baseline=args.baseline,
        draws=args.draws,
        mass_ok_only=not args.include_bad_mass,
    )

    hdr = (
        f"{'system':24s} | {'c1_np':>5s} {'c1_in':>5s} {'c1_ab':>5s} | "
        f"{'n_hi':>5s} {'n_md':>5s} {'n_lo':>5s} {'n_npc':>5s} {'o_lo':>5s} | "
        f"{'c3_np':>5s} {'c3_ot':>5s} | {'c12':>6s} {'tot':>6s} {'[adm]':>13s} | "
        f"{'dC12 vs ' + args.baseline}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows_out:
        p = r["pareto"]
        tot_tag = f"*{r['lb_true']:.3f}" if r["lb_true"] is not None else f" {r['pred_tims']:.4f}"
        comp = r["vs_baseline"]
        if comp is not None:
            ci = comp["ci95_c12"]
            d_str = f"{comp['delta_c12']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]"
            if abs(comp["delta"] - comp["delta_c12"]) > 1e-4:
                d_str += f" (tot {comp['delta']:+.4f})"
        else:
            d_str = "(baseline)" if r["name"] == args.baseline else "-"
        if r["flags"]:
            d_str += " [" + ",".join(r["flags"]) + "]"
        print(
            f"{r['name']:24s} | {p['c1_np']:5.3f} {p['c1_o_in']:5.3f} {p['c1_o_ab']:5.3f} | "
            f"{p['c2_n_hi']:5.3f} {p['c2_n_md']:5.3f} {p['c2_n_lo']:5.3f} {p['c2_npc']:5.3f} {p['c2_o_lo']:5.3f} | "
            f"{p['c3_np']:5.3f} {p['c3_oth']:5.3f} | "
            f"{r['pred_c12']:6.4f} {tot_tag:>6s} [{r['adm_tims'][0]:.3f},{r['adm_tims'][1]:.3f}] | {d_str}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"rows": rows_out, "calibrations": cals}, indent=2) + "\n")


if __name__ == "__main__":
    main()
