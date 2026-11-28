"""Matched Stage2-v5.3, TreeCross-v8b, and centered-consensus refits on fixed shelves."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl

from casmi import compile_cache, receipt, usage
from casmi.stage2_v5.features import GRAPH_PREFIX
from scripts.compset_align.read import _rhos
from scripts.four_engine_regime.fusion import PERM_CAP, RHO_CAP
from scripts.frontier_autopsy.ranking import Layout
from scripts.iso_unified.evaluate import paired
from scripts.stage2_v5.features import ARMS, PanelFeatureCache, SpreadFloors, fit_spread_floors
from scripts.stage2_v5.panels import DEFAULT_FWD_DIR, DEFAULT_TC_DIR, DEFAULT_WRITER_V5_DIR, load_panels
from scripts.stage2_v5.train_eval import fit_oof_panel, predict_zero_shot

STUDY = Path("tmp/stage2_v6_20261127")
W1_LANES = ("w1-disjoint", "w1-strict")


def _target_floors(fitted: SpreadFloors, target: SpreadFloors) -> SpreadFloors:
    """Replay legacy target engine calibration while keeping trained graph floors."""
    return SpreadFloors(fitted.cols, np.array([
        fitted.floor_for(col) if col.startswith(GRAPH_PREFIX) else target.floor_for(col)
        for col in fitted.cols
    ]))


def _write_scores(path: Path, rows: pl.DataFrame, scores: np.ndarray) -> None:
    rows.select("qid", "ik14").with_columns(score=scores).write_parquet(path)


def _record_rr(
    out: Path, lane: str, queries: pl.DataFrame, rr: dict[str, np.ndarray],
) -> None:
    meta = [col for col in ("qid", "family", "pool", "physical_neutral_mass", "is_disjoint") if col in queries.columns]
    queries.select(*meta).with_columns(pl.Series(name, v) for name, v in rr.items()).write_parquet(out / f"rr-{lane}.parquet")
    print(lane, {k: round(float(v.mean()), 6) for k, v in rr.items()}, flush=True)


def _fit(rows, queries, cache, arm, *, threads, shelf_min=None, swap_clean=False):
    return fit_oof_panel(
        rows, queries, arm=arm, include_s1=not swap_clean, include_shelf_flag=shelf_min is not None,
        rounds=300, num_leaves=31, min_child_samples=shelf_min or 50, lr=.04, threads=threads,
        non_np_share=0. if arm == "noprov" else .45, writer_drop_share=0. if swap_clean else .50,
        swap_clean=swap_clean, cache=cache,
    )


def run(data: Path, out: Path, tc_dir: Path, *, consensus: bool) -> None:
    start = monotonic()
    out.mkdir(parents=True, exist_ok=True)
    threads = min(compile_cache.grant(), 4)
    with usage.Scope() as scope:
        panels = load_panels(
            data, e2e_dir=data / "tmp/e2e_v10_2_20261127/eval", fwd_dir=data / DEFAULT_FWD_DIR,
            tc_dir=tc_dir, writer_v5_dir=data / DEFAULT_WRITER_V5_DIR,
        )
        if consensus:
            from scripts.stage2_v6.graph import attach_panel_graphs
            panels, graph_report = attach_panel_graphs(panels, data, tc_dir)
        else:
            graph_report = {}
        print(f"Loaded panels in {monotonic() - start:.1f}s", flush=True)
        provenance = {k: p.provenance for k, p in panels.items()}
        w1 = panels["w1-disjoint"]
        clean_panel = panels.pop("w1-disjoint-swap-clean", w1)
        clean_cache = PanelFeatureCache.from_panel(clean_panel.rows, w1.queries)
        clean = _fit(clean_panel.rows, w1.queries, clean_cache, "noprov", threads=threads, swap_clean=True)
        del clean_cache, clean_panel
        _write_scores(out / "w1-disjoint.parquet", w1.rows, clean["scores"])
        _record_rr(out, "w1-disjoint-clean-k128", w1.queries, {"noprov": clean["rr"]})

        right = panels.pop("np500-table")
        perm = panels.pop("np500-table_perm")
        right_cache = PanelFeatureCache.from_panel(right.rows, right.queries)
        target = fit_spread_floors(right.rows, right.queries, np.ones(len(right.queries), dtype=bool), cache=right_cache)
        calibration = [_target_floors(floor, target) for floor in clean["floors"]]
        zs = {}
        for p, cache in ((right, right_cache), (perm, PanelFeatureCache.from_panel(perm.rows, perm.queries))):
            score = predict_zero_shot(
                clean["boosters"], calibration, p.rows, p.queries,
                arm="noprov", include_s1=False, include_shelf_flag=False, swap_clean=True, cache=cache,
            )
            zs[p.name] = p.rows.select("qid", "ik14", "key").with_columns(score=score)
            _write_scores(out / f"{p.name}.parquet", p.rows, score)
            rr = Layout.from_rows(p.rows, p.queries).rr(score)
            _record_rr(out, p.name, p.queries, {"zs_w1d_noprov": rr})
            if p is perm:
                perm_mrr = float(rr.mean())
        rho = _rhos(zs[right.name], zs[perm.name], ("score",), right.queries)[0]["score"]["median_rho"]
        gate = {"perm_mrr": perm_mrr, "median_rho": rho,
                "passed": bool(perm_mrr <= PERM_CAP and rho is not None and rho <= RHO_CAP)}
        receipt.write(out / "swapguard.json", gate)
        print("SwapGuard", gate, flush=True)
        del right, perm, right_cache, zs, clean, cache, p

        h1 = panels.pop("h1-k128")
        h1_cache = PanelFeatureCache.from_panel(h1.rows, h1.queries)
        w1_cache = PanelFeatureCache.from_panel(w1.rows, w1.queries)
        h1_layout = Layout.from_rows(h1.rows, h1.queries)
        h1_rr = {"stage2_score": h1_layout.rr(h1.rows["stage2_score"].to_numpy())}
        for arm in ARMS:
            model = _fit(w1.rows, w1.queries, w1_cache, arm, threads=threads)
            score = predict_zero_shot(
                model["boosters"], model["floors"], h1.rows, h1.queries,
                arm=arm, include_s1=True, include_shelf_flag=False, cache=h1_cache,
            )
            h1_rr[arm] = h1_layout.rr(score)
        _record_rr(out, h1.name, h1.queries, h1_rr)
        del h1, h1_cache, h1_layout, w1_cache, w1, model

        for name, min_child in zip(W1_LANES, (80, 100), strict=True):
            p = panels.pop(name)
            rows, queries = p.shelf, p.queries
            cache = PanelFeatureCache.from_panel(rows, queries)
            rr_by_arm = {}
            for arm in ARMS:
                model = _fit(rows, queries, cache, arm, threads=threads, shelf_min=min_child)
                rr_by_arm[arm] = model["rr"]
                print(f"{name} shelf +S1 {arm} {model['mrr']:.6f} non-NP {model.get('non_np_mrr')}", flush=True)
            _record_rr(out, name + "-shelf", queries, rr_by_arm)
            del p, rows, queries, cache, model

    receipt.write(out / "run.json", {
        "consensus": consensus, "threads": threads, "provenance": provenance,
        "graphs": graph_report, "gate": gate, "usage": scope.report(), "wall_s": monotonic() - start,
    })


def compare(candidate: Path, control: Path, out: Path, *, allow_partial: bool = False) -> None:
    complete = all((p / "run.json").is_file() for p in (candidate, control))
    candidate_lanes = {p.name for p in candidate.glob("rr-*.parquet")}
    control_lanes = {p.name for p in control.glob("rr-*.parquet")}
    if not allow_partial and (not complete or candidate_lanes != control_lanes):
        raise ValueError("paired comparison needs two completed refits with identical report lanes")
    common = candidate_lanes & control_lanes
    if not common:
        raise ValueError("paired comparison has no shared reciprocal-rank ledgers")
    results = {}
    for name in sorted(common):
        path = candidate / name
        after = pl.read_parquet(path)
        before = pl.read_parquet(control / path.name)
        arms = [col for col in after.columns if col in {*ARMS, "zs_w1d_noprov", "stage2_score"}]
        if not after.drop(arms).equals(before.drop(arms)):
            raise ValueError(f"unpaired query metadata in {path.name}")
        masks = {"all": np.ones(len(after), dtype=bool)}
        if "physical_neutral_mass" in after.columns:
            masks["heavy_550"] = (after["physical_neutral_mass"] >= 550.).fill_null(False).to_numpy()
        if "pool" in after.columns:
            for pool in after["pool"].drop_nulls().unique().sort():
                masks[f"pool/{pool}"] = (after["pool"] == pool).fill_null(False).to_numpy()
        if "is_disjoint" in after.columns:
            masks["disjoint"] = after["is_disjoint"].fill_null(False).to_numpy()
            masks["donor_overlap"] = ~masks["disjoint"]
        families = after["family"].to_numpy()
        results[path.stem.removeprefix("rr-")] = {
            tag: {arm: {"n": int(mask.sum()), "control": float(before[arm].to_numpy()[mask].mean()),
                        "candidate": float(after[arm].to_numpy()[mask].mean()),
                        **paired((after[arm].to_numpy() - before[arm].to_numpy())[mask], families[mask])}
                  for arm in arms if arm != "stage2_score"}
            for tag, mask in masks.items() if mask.any()
        }
    if allow_partial:
        results["partial"] = {
            "both_runs_complete": complete,
            "candidate_only": sorted(candidate_lanes - control_lanes),
            "control_only": sorted(control_lanes - candidate_lanes),
        }
    receipt.write(out, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("control", "a", "b", "compare"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Compare saved lanes after early termination")
    args = parser.parse_args()
    if args.variant == "compare":
        compare(args.candidate, args.control, args.out, allow_partial=args.allow_partial)
    else:
        tc = args.data / DEFAULT_TC_DIR if args.variant == "control" else args.runs / "treecross/v8b-rag/eval"
        run(args.data, args.out or args.data / STUDY / args.variant, tc, consensus=args.variant == "b")


if __name__ == "__main__":
    main()
