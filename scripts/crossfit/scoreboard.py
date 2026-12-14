from __future__ import annotations

import argparse
import json
from pathlib import Path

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
        "v4_1_spectral": ("bag_v4_1_f0", "inverse_bag_v4_1_f0/spectral"),
        "v4_1_full": ("bag_v4_1_f0", "inverse_bag_v4_1_f0/full"),
        "anchor4_v3_iso_gated": ("anchor4_v3_iso_gated_s2_f0", "anchor4_v3_isophys/v3_spec+iso4+prior+c1gate"),
    }
    for name, (fam, prefix) in cand.items():
        p_cls = panel.RUNS / f"{prefix}__class.parquet"
        p_all = panel.RUNS / f"{prefix}__all.parquet"
        if p_cls.is_file() and p_all.is_file():
            reg[name] = {
                "family": fam,
                "fold": 0,
                "learned": True,
                "score": None,
                "panel_issued": {"class": str(p_cls), "all": str(p_all)},
            }
    return reg


def audit_issued_files(entry: dict, wanted_mols: set[str]) -> list[str]:
    extra = entry.get("panel_issued")
    if not extra or "class" not in extra or "all" not in extra:
        return []
    flags: list[str] = []
    dfs: dict[str, pl.DataFrame] = {}
    for arm in ("class", "all"):
        p = Path(extra[arm])
        if not p.is_absolute():
            p = panel.RUNS / p
        if not p.is_file():
            continue
        df = pl.read_parquet(p, columns=["molecule_id", "rank", "key"])
        dfs[arm] = df
        n_total = df.height
        n_uniq = df.unique(["molecule_id", "key"]).height
        if n_uniq < n_total:
            flags.append(f"{arm}:dup_keys={n_total - n_uniq}")
        seen = set(df["molecule_id"].unique().to_list())
        cov = len(seen & wanted_mols) / max(len(wanted_mols), 1)
        if cov < 0.95:
            flags.append(f"{arm}:cov={cov:.2f}")
    if "class" in dfs and "all" in dfs and dfs["class"].height == dfs["all"].height:
        c0 = dfs["class"].filter(pl.col("rank") == 0).sort("molecule_id")
        a0 = dfs["all"].filter(pl.col("rank") == 0).sort("molecule_id")
        if c0.height == a0.height and c0["key"].to_list() == a0["key"].to_list():
            flags.append("class_eq_all")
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
    f0_absent_c1_bags = set(
        annotated.filter((pl.col("fold") == 0) & (pl.col("class") == 1) & pl.col("absent"))["bag"].to_list()
    )

    summaries_f0: dict[str, dict] = {}
    loaded_rr: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    hygiene: dict[str, list[str]] = {}
    for name, entry in entries.items():
        rr_cls, rr_all = lb_calibrate.load_rr(rr_dir, name, entry, table, panel_bags_all)
        if rr_cls is None or rr_all is None:
            continue
        loaded_rr[name] = (rr_cls, rr_all)
        if entry.get("fold") == 0:
            hygiene[name] = audit_issued_files(entry, f0_mols)
        summaries_f0[name] = lb_calibrate.summarize_system(
            annotated,
            rr_cls,
            rr_all,
            mode="timstof_primary",
            fold=entry.get("fold"),
            draws=draws,
            seed=seed,
        )

    scores = {k: float(entries[k]["score"]) for k in loaded_rr if entries[k].get("score") is not None}
    families = {k: str(entries[k].get("family", k)) for k in loaded_rr}
    learned = {k: bool(entries[k].get("learned", entries[k].get("fold") is not None)) for k in loaded_rr}
    cons = lb_calibrate.default_probe_constraints()
    tight_cons = lb_calibrate.tight_probe_constraints()
    vecs = {k: summaries_f0[k]["vector"] for k in loaded_rr}
    ses = {k: summaries_f0[k]["se_vector"] for k in loaded_rr}
    cal_diag = {
        "timstof_primary": lb_calibrate.evaluate_calibration(vecs, scores, families, se_vectors=ses, constraints=cons),
        "discounted_tight": lb_calibrate.evaluate_discounted_calibration(vecs, scores, learned, constraints=tight_cons),
    }

    f0_names = [k for k in loaded_rr if entries[k].get("fold") == 0]
    rows_out: list[dict] = []
    for name in f0_names:
        rc, ra = loaded_rr[name]
        st_obj = summaries_f0[name]
        st = st_obj["strata"]
        rw = st_obj["raw"]
        sp = lb_calibrate.score_sensitivity_priors(annotated, rc, ra, fold=0)
        sp_st = sp["strata"]
        comp = None
        if baseline in loaded_rr and name != baseline:
            r_ac, r_aa = loaded_rr[baseline]
            comp = lb_calibrate.compare_sensitivity_priors(
                annotated,
                r_ac,
                r_aa,
                rc,
                ra,
                fold=0,
                draws=draws,
                seed=seed,
            )
        flags = list(hygiene.get(name, []))
        c3_np_rr = float(st["c3_np"]["rr"])
        c3_ot_rr = float(st["c3_other"]["rr"])
        if f0_absent_c1_bags:
            leak_all = float(ra.filter(pl.col("bag").is_in(list(f0_absent_c1_bags)))["rr"].max() or 0.0)
            if leak_all > 0.0:
                flags.append("ALL_ARM_ABSENT_LEAK" if (c3_np_rr == 0.0 and c3_ot_rr == 0.0) else "ALL_ARM_ABSENT_HIT(c3)")
        if comp is not None and (c3_np_rr > 0.0 or c3_ot_rr > 0.0) and comp["min_delta"] < -0.005:
            flags.append("C3_TAXES_C12")
        if comp is not None and comp.get("fame_driven"):
            flags.append("FAME_DRIVEN")
        rows_out.append({
            "name": name,
            "lb_true": scores.get(name),
            "pareto": {
                "c1_np": round(float(st["c1_np"]["rr"]), 4),
                "c1_o_in": round(float(rw["c1_other_in_cat"]["rr"]), 4),
                "c1_o_ab": round(float(rw["c1_other_absent"]["rr"]), 4),
                "n_hi": round(float(sp_st["c2_np_highlit_pool"]["rr"]), 4),
                "n_md": round(float(sp_st["c2_np_modlit_pool"]["rr"]), 4),
                "n_lo": round(float(sp_st["c2_np_lowlit_pool"]["rr"]), 4),
                "n_npc": round(float(sp_st["c2_np_not_pc"]["rr"]), 4),
                "o_hi": round(float(sp_st["c2_other_highlit"]["rr"]), 4),
                "o_lo": round(float(sp_st["c2_other_lowlit"]["rr"]), 4),
                "c3_np": round(c3_np_rr, 4),
                "c3_ot": round(c3_ot_rr, 4),
            },
            "priors": {k: round(float(v), 4) for k, v in sp["scores"].items()},
            "fame_immune": round(float(sp["fame_immune"]), 4),
            "min_prior": round(float(sp["min_score"]), 4),
            "vs_baseline": comp,
            "flags": flags,
        })

    rows_out.sort(key=lambda r: (r["min_prior"], r["priors"]["balanced"]), reverse=True)
    return rows_out, cal_diag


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
            "learned": True,
            "score": None,
            "panel_issued": {"class": _resolve_path(cls_p), "all": _resolve_path(all_p)},
        }

    rows_out, cal_diag = build_scoreboard(
        entries,
        baseline=args.baseline,
        draws=args.draws,
        mass_ok_only=not args.include_bad_mass,
    )

    hdr = (
        f"{'system':24s} | {'c1_np':>5s} {'c1_in':>5s} {'c1_ab':>5s} | "
        f"{'n_hi':>5s} {'n_md':>5s} {'n_lo':>5s} {'n_npc':>5s} {'o_hi':>5s} {'o_lo':>5s} | "
        f"{'c3_np':>5s} {'c3_ot':>5s} | {'npHvy':>5s} {'Bal':>5s} {'FmLo':>5s} {'FmImm':>5s} | "
        f"{'minD [minLo] (dFmImm) vs ' + args.baseline}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows_out:
        p = r["pareto"]
        pr = r["priors"]
        comp = r["vs_baseline"]
        if comp is not None:
            tag = " PASS" if comp["passes_gate"] else ""
            fi_d = comp["fame_immune"]["delta"]
            d_str = f"{comp['min_delta']:+.4f} [{comp['min_ci95_lo']:+.4f}] ({fi_d:+.3f}){tag}"
        else:
            d_str = "(baseline)" if r["name"] == args.baseline else "-"
        if r["lb_true"] is not None:
            d_str += f" (*LB {r['lb_true']:.3f})"
        if r["flags"]:
            d_str += " [" + ",".join(r["flags"]) + "]"
        print(
            f"{r['name']:24s} | {p['c1_np']:5.3f} {p['c1_o_in']:5.3f} {p['c1_o_ab']:5.3f} | "
            f"{p['n_hi']:5.3f} {p['n_md']:5.3f} {p['n_lo']:5.3f} {p['n_npc']:5.3f} {p['o_hi']:5.3f} {p['o_lo']:5.3f} | "
            f"{p['c3_np']:5.3f} {p['c3_ot']:5.3f} | "
            f"{pr['np_heavy']:5.3f} {pr['balanced']:5.3f} {pr['fame_low']:5.3f} {r['fame_immune']:5.3f} | {d_str}"
        )

    dt = cal_diag["discounted_tight"]
    if "best_alpha" in dt:
        print(
            f"\nLB-anchor diagnostic (5-fold weight-free + f0 learned, tight bounds): "
            f"alpha={dt['best_alpha']:.2f} s_min={dt['min_feasible_slack']:.4f} "
            f"in_sample R2={dt['in_sample']['r2']:.4f} LOO R2={dt['loo']['r2']:.4f} RMSE={dt['loo']['rmse']:.4f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"rows": rows_out, "calibrations": cal_diag}, indent=2) + "\n")


if __name__ == "__main__":
    main()
