"""Read frozen candidate-set peak contrast, without training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.compset_align.contrast import ppm_evidence, score_scan
from scripts.compset_align.geometry import PeakAxis, TwoCut, neutral_formula_mass
from scripts.multistep_tic.inputs import geometry, lanes
from scripts.multistep_tic.run import prepare_scans

ROOT = Path("tmp/codex_compset_align_20261126")
FRONTIER = Path("tmp/codex_frontier_autopsy_20261126")
PANELS = ("np500-table", "np500-table_perm", "w1-disjoint", "h1-k128")
ARMS = (
    "tight_raw", "continuous_raw", "spread_raw", "odds_raw", "competitive_raw", "minority_raw",
    "tight_corrected", "continuous_corrected", "spread_corrected", "odds_corrected",
    "competitive_corrected", "minority_corrected", "tight_linear_raw",
)
INPUT_ID = ["qid", "ik14"]
COMPARISONS = (
    ("tight_raw", "continuous_raw"),
    ("tight_raw", "tight_linear_raw"),
    ("continuous_raw", "competitive_raw"),
    ("continuous_raw", "minority_raw"),
    ("continuous_raw", "continuous_corrected"),
    ("continuous_corrected", "competitive_corrected"),
    ("continuous_corrected", "minority_corrected"),
)
FUSION_ARMS = (
    "tight_raw", "continuous_raw", "spread_raw", "odds_raw", "competitive_raw", "minority_raw",
    "continuous_corrected", "competitive_corrected", "minority_corrected",
)


def evidence_group(scans, position: np.ndarray, molecules: list, keys: np.ndarray, formula: str | None):
    mass = neutral_formula_mass(formula)
    recipes = {}
    view_keys = keys[position]
    totals = np.zeros((len(position), len(ARMS)))
    eligibility = []
    for scan in scans:
        # One native ion mass list per drawing/ion when the bag has
        # many CE repeats. Acquisitions keep the physical peak order.
        if scan.ion not in recipes:
            recipes[scan.ion] = [molecules[i].ions(scan.ion) for i in position]
        axis = PeakAxis.from_scan(scan, mass)
        matches = [axis.measure(lattice) for lattice in recipes[scan.ion]]
        raw = ppm_evidence(np.stack([m.raw_da for m in matches]) * 1.e6 / axis.mz, axis.mz)
        intensity = scan.intensity[scan.keep]
        pointwise = score_scan(raw, intensity, view_keys)
        if axis.calibrated_mz is axis.mz:
            corrected = pointwise
        else:
            reanchored = ppm_evidence(np.stack([m.corrected_da for m in matches]) * 1.e6 / axis.calibrated_mz, axis.calibrated_mz)
            corrected = score_scan(reanchored, intensity, view_keys)
        for start, scores in ((0, pointwise), (6, corrected)):
            static, base, spread, odds = (scores[name] for name in ("binary_tight", "pointwise", "set_spread", "set_odds"))
            totals[:, start:start + 6] += np.column_stack((static, base, spread, odds, base + spread, base + odds))
        totals[:, -1] += score_scan(raw, intensity, view_keys, intensity_power=1.)["binary_tight"]
        if axis.precursor_ppm is not None:
            eligibility.append(axis.precursor_ppm)
    return totals / len(scans), eligibility


def full_scores(lane) -> tuple[pl.DataFrame, dict]:
    rows = lane.panel.rows.sort(INPUT_ID)
    queries = dict(lane.panel.queries.select("qid", "spectra").iter_rows())
    score = np.full((len(rows), len(ARMS)), np.nan)
    mass_rows = Counter()
    anchor = []
    bag_covered = set()
    scan_covered = set()
    anchor_scans = 0
    bag_candidates = rows.select(*INPUT_ID, "key", "row", "formula", "ok").with_row_index("_pos")
    for bag in bag_candidates.partition_by("qid", maintain_order=True):
        qid = bag["qid"][0]
        scans = prepare_scans(lane, queries[qid])
        usable = bag.filter(pl.col("ok") & (pl.col("row") >= 0))
        if not scans or not usable.height:
            continue
        keys = usable.select(pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14"))).to_series().to_numpy()
        molecules = [TwoCut.from_store(lane.pack, row) for row in usable["row"]]
        bag_covered.add(qid)
        scan_covered.update(s.index for s in scans)
        base = usable.with_row_index("_local")
        for (formula,), group in base.partition_by("formula", as_dict=True).items():
            pos = group["_local"].to_numpy()
            ids = group["_pos"].to_numpy()
            values, eligible = evidence_group(scans, pos, molecules, keys, formula)
            score[ids] = values
            group_size = len(np.unique(keys[pos]))
            mass_rows["formula_groups"] += 1
            mass_rows["competing_formula_groups"] += group_size > 1
            mass_rows["competing_candidate_rows"] += len(pos) if group_size > 1 else 0
            mass_rows["formula_scan_pairs"] += len(scans)
            anchor_scans += len(eligible)
            anchor.extend(eligible)
        if len(bag_covered) % 500 == 0:
            print(f"{lane.panel.name}: {len(bag_covered)} covered bags", flush=True)
    outputs = rows.select(INPUT_ID).with_columns(*(pl.Series(name, v) for name, v in zip(ARMS, score.T, strict=True)))
    stats = {
        "rows": len(rows), "finite_candidates": int(np.isfinite(score[:, 0]).sum()), "queries": len(queries),
        "scored_queries": len(bag_covered), "distinct_scored_physical_scans": len(scan_covered),
        "formula_precursor_compatible_pairs": anchor_scans,
        "formula_precursor_abs_ppm_quantiles": np.quantile(np.abs(anchor), [0., .25, .5, .75, 1.]).tolist() if anchor else None,
        **mass_rows,
    }
    return outputs, stats


def stage(data: Path, out: Path, names: set[str]):
    stats = {}
    script_paths = [Path(__file__), *(Path(__file__).with_name(n) for n in ("geometry.py", "contrast.py"))]
    for panel in lanes(data, names):
        lane = geometry(panel, data)
        scores, counts = full_scores(lane)
        target = out / f"{panel.name}-scores.parquet"
        scores.write_parquet(target)
        cfg = {"panel": panel.name, "coverage": counts, "arrays": lane.arrays}
        seal = receipt.receipt({"source": sorted(set(lane.manifest)), "scripts": script_paths, "scores": target}, cfg)
        receipt.write(out / f"{panel.name}.json", seal)
        stats[panel.name] = counts
        print(f"{panel.name} written {counts}", flush=True)
    if set(stats) != names:
        raise ValueError("geometry pass did not visit every registered lane")
    return stats


def read(data: Path, out: Path):
    from scripts.compset_align.read import evaluate
    from scripts.frontier_autopsy.run import quarantine
    from scripts.frontier_autopsy.sources import panels

    input_dir = out.parent / "geometry"
    mask_path = data / FRONTIER / "treecross-copy-veto.json"
    eligibility = json.loads(mask_path.read_text())["config"]
    frontier_path = data / FRONTIER / "copy-qualified" / "report.json"
    archived = json.loads(frontier_path.read_text())["panels"]
    work = iter(panels(data))
    right, perm = next(work), next(work)
    if (right.name, perm.name) != PANELS[:2]:
        raise ValueError("unexpected held panel order")
    right, perm = quarantine(right, mask_path, eligibility), quarantine(perm, mask_path, eligibility, right)

    def scores(panel):
        proof = input_dir / f"{panel.name}.json"
        seal = json.loads(proof.read_text())
        if seal["config"]["panel"] != panel.name:
            raise ValueError("peak score receipt points to different panel")
        table = signed(input_dir / f"{panel.name}-scores.parquet", seal["inputs"]["scores"])
        return pl.read_parquet(table), [proof, table]

    reports = {}
    for panel in chain((right,), (quarantine(p, mask_path, eligibility) for p in work)):
        own, paths = scores(panel)
        swap = None
        if panel.name == right.name:
            other, sources = scores(perm)
            swap = (perm, other)
            paths.extend([*sources, *perm.inputs])
        old = frontier_path.with_name(f"{panel.name}.json")
        archive_seal = json.loads(old.read_text())
        old_queries = signed(old.with_name(f"{panel.name}-queries.parquet"), archive_seal["inputs"]["outputs"][0])
        paths.extend((old, old_queries))
        result, queries = evaluate(
            panel, own, ARMS, swap=swap, four_archive=archived[panel.name],
            four_rr=pl.read_parquet(old_queries, columns=["qid", "four_engine_oof"]),
            fusion_signals=FUSION_ARMS, comparisons=COMPARISONS,
        )
        query_path = out / f"{panel.name}-queries.parquet"
        queries.write_parquet(query_path)
        reports[panel.name] = result
        seal = receipt.receipt({
            "inputs": sorted(set([*panel.inputs, *paths, frontier_path, mask_path])),
            "scores": query_path, "scripts": [Path(__file__), Path(__file__).with_name("read.py")],
        }, {"panel": panel.name, "report": result})
        receipt.write(out / f"{panel.name}.json", seal)
        print(f"{panel.name} read written", flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "read"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--panel", choices=PANELS, action="append")
    args = parser.parse_args()
    if args.mode == "read" and args.panel:
        parser.error("read requires all geometry lanes")
    data = args.data.resolve()
    out = data / ROOT / args.mode
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as measured:
        result = stage(data, out, set(args.panel or PANELS)) if args.mode == "geometry" else read(data, out)
    tag = "run-" + "-".join(args.panel) if args.panel else "report"
    receipt.write(out / f"{tag}.json", {"panels": result, "usage": measured.report()})


if __name__ == "__main__":
    main()
