from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import lb_calibrate, panel, roster

HELD = panel.RUNS / "heldout"
OUT = HELD / "lb_calibrate.json"


def _judge_issued(issued: pl.DataFrame, table: pl.DataFrame, panel_bags: pl.DataFrame) -> pl.DataFrame:
    from casmi.core.metric import MAX_RANK

    truth = panel_bags.select("bag", "molecule_id").join(table.select("bag", truth=pl.col("key")), on="bag")
    ranked = issued.with_columns(place=pl.col("rank").rank("dense").over("molecule_id") - 1).filter(pl.col("place") < MAX_RANK)
    hit = ranked.join(truth, on="molecule_id").filter(pl.col("key") == pl.col("truth")).group_by("bag").agg(pl.col("place").min())
    return truth.join(hit, on="bag", how="left").select(
        "bag",
        rr=pl.when(pl.col("place").is_null()).then(0.0).otherwise(1.0 / (pl.col("place") + 1)),
    )


def _load_rr(
    rr_dir: Path,
    name: str,
    entry: dict,
    table: pl.DataFrame,
    panel_bags: pl.DataFrame,
) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    p_cls = rr_dir / f"{name}__class.parquet"
    p_all = rr_dir / f"{name}__all.parquet"
    if p_cls.exists() and p_all.exists():
        return pl.read_parquet(p_cls), pl.read_parquet(p_all)
    extra = entry.get("panel_issued")
    if not extra:
        return None, None
    out = {}
    for arm in ("class", "all"):
        p = Path(extra[arm])
        if not p.is_absolute():
            p = panel.RUNS / p
        if not p.exists():
            return None, None
        issued = pl.read_parquet(p).select("molecule_id", "rank", "key")
        present_ids = issued["molecule_id"].unique()
        wanted = panel_bags.filter(pl.col("molecule_id").is_in(present_ids.implode()))
        out[arm] = _judge_issued(issued, table, wanted)
    return out["class"], out["all"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=HELD / "public.json")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--ridge", type=float, default=lb_calibrate.DEFAULT_RIDGE)
    parser.add_argument("--slack", type=float, default=lb_calibrate.DEFAULT_SLACK)
    args = parser.parse_args()

    public = json.loads(args.public.read_text())
    for ep in args.extra:
        public.update(json.loads(ep.read_text()))

    table = roster.load()
    annotated = lb_calibrate.annotate_panel(table=table)
    rr_dir = HELD / "rr/all"

    system_summaries: dict[str, dict[str, dict]] = {"timstof_primary": {}, "pooled_inst_adj": {}}
    fold0_check: dict[str, dict] = {}
    for name, entry in public.items():
        rr_cls, rr_all = _load_rr(rr_dir, name, entry, table, annotated)
        if rr_cls is None or rr_all is None:
            continue
        fold_arg = entry.get("fold")
        for mode in ("timstof_primary", "pooled_inst_adj"):
            system_summaries[mode][name] = lb_calibrate.summarize_system(
                annotated,
                rr_cls,
                rr_all,
                mode=mode,
                fold=fold_arg,
                draws=args.draws,
            )
        if fold_arg is None:
            f0 = lb_calibrate.summarize_system(annotated, rr_cls, rr_all, mode="pooled_inst_adj", fold=0, draws=args.draws)
            full = system_summaries["pooled_inst_adj"][name]
            fold0_check[name] = {
                "full_vector": full["vector"],
                "fold0_vector": f0["vector"],
                "max_abs_diff": float(np.nanmax(np.abs(np.array(f0["vector"]) - np.array(full["vector"])))),
            }

    scores = {n: float(public[n]["score"]) for n in public if public[n].get("score") is not None}
    families = {n: str(public[n].get("family", n)) for n in public}
    probe_cons = lb_calibrate.default_probe_constraints()

    results = {
        "panel": panel.PANEL.name,
        "strata": list(lb_calibrate.STRATA),
        "constraints": list(probe_cons.labels),
        "systems_loaded": sorted(system_summaries["pooled_inst_adj"]),
        "scored_with_lb": sorted(n for n in system_summaries["pooled_inst_adj"] if n in scores),
        "unsubmitted": sorted(n for n in system_summaries["pooled_inst_adj"] if n not in scores),
        "summaries": system_summaries,
        "fold0_vs_full_check": fold0_check,
        "calibrations": {},
        "predictions_unsubmitted": {},
    }

    for mode in ("timstof_primary", "pooled_inst_adj"):
        vecs = {n: d["vector"] for n, d in system_summaries[mode].items()}
        ses = {n: d["se_vector"] for n, d in system_summaries[mode].items()}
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
                    preds[u] = {"predicted": pred, "panel_se": pse, "admissible": [lo, hi], "width": float(hi - lo)}
                if preds:
                    results["predictions_unsubmitted"][key] = preds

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
        print("  weights:", cal["weights"])
        if key in results["predictions_unsubmitted"]:
            print("  unsubmitted:", results["predictions_unsubmitted"][key])


if __name__ == "__main__":
    main()
