"""Attribute frozen frontier product TIC and score the historical NP500 slates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.frontier_autopsy.ranking import Layout
from scripts.iso_unified.evaluate import paired
from scripts.multistep_tic.attribution import CASE_FIELDS, WINDOW_LABELS, compare_scan, reduce_scans, summarize
from scripts.multistep_tic.inputs import ROOT, cases, geometry, lanes
from scripts.multistep_tic.support import Products, Scan, measure
from scripts.multistep_tic.topology import OverflowLookup

NP = {"np500-table", "np500-table_perm"}
PAIRS = {"h1-k128", "np500-table", "w1-disjoint"}
TOLERANCE = 2.e-10


def prepare_scans(lane, ordinals) -> list[Scan]:
    if len(set(ordinals)) != len(ordinals) or any(i < 0 or i >= len(lane.raw) for i in ordinals):
        raise ValueError("invalid physical acquisition ordinals")
    return [s for i in ordinals if (s := Scan.from_lane(lane, i)) is not None]


def _lookup(lane, data: Path, rows):
    fallback = {smiles for row, smiles in rows if lane.pack.status[row] == 1 and smiles}
    return OverflowLookup(sorted(fallback), cache=data / "cache")


def _products(lane, lookup, row: int, smiles: str, formula: str) -> Products:
    record = lane.pack.record(row)
    return Products.build(record, formula, lookup.row(smiles, record))


def scan_scores(products: Products, scans: list[Scan], *, diagnose: bool):
    recipes = {}
    for scan in scans:
        if scan.ion not in recipes:
            recipes[scan.ion] = products.conditions(scan.ion)
        yield measure(scan, recipes[scan.ion], products.parent, diagnose=diagnose)


def pair_lane(lane, data: Path, out: Path):
    targets, paths = cases(lane, data)
    candidate = [(row[f"{side}_row"], row[f"{side}_smiles"])
                 for row in targets.iter_rows(named=True) for side in ("t", "r")]
    suffix = _lookup(lane, data, candidate)
    observed = []
    carrier = []
    baseline_error = 0.
    for row in targets.iter_rows(named=True):
        t, r = (_products(lane, suffix, row[f"{side}_row"], row[f"{side}_smiles"], row[f"{side}_formula"])
                for side in ("t", "r"))
        scans = prepare_scans(lane, row["spectra"])
        if len(scans) != row["n_physics_scans"]:
            raise ValueError(f'{lane.panel.name} q{row["qid"]}: different physics scan population')
        details = []
        for scan, a, b in zip(scans, scan_scores(t, scans, diagnose=True), scan_scores(r, scans, diagnose=True),
                             strict=True):
            details.extend(compare_scan(scan, a, b))
        table = pl.DataFrame(details).with_columns(
            *(pl.lit(row[field]).alias(field) for field in CASE_FIELDS
              if field not in ("truth_origin", "blocker_origin")),
            truth_origin=pl.lit(t.origin), blocker_origin=pl.lit(r.origin),
        )
        pair = reduce_scans(table)
        base = pair.filter(operator="native").sort("window")
        expected = np.array([
            [row["unexplained_tic"], row["unexplained_raw_tic"]],
            [row["tight_unexplained_tic"], row["tight_unexplained_raw_tic"]],
        ])
        actual = base.select("base_leftover", "raw_base_leftover").to_numpy()
        err = float(np.max(np.abs(actual - expected)))
        baseline_error = max(baseline_error, err)
        if err > TOLERANCE:
            raise ValueError(f'{lane.panel.name} q{row["qid"]}: native TIC parity error {err}')
        observed.append(pair)
        carrier.append(reduce_scans(table, stratify_carrier=True))
    pairs = pl.concat(observed)
    carriers = pl.concat(carrier)
    fields = ["qid", "winner_ik14", "winner_key", "t_row", "r_row", "t_formula", "r_formula"]
    endpoint = targets.select(fields)
    stem = lane.panel.name
    tables = [out / f"{stem}-attribution.parquet", out / f"{stem}-carriers.parquet"]
    pairs.join(endpoint, on="qid", validate="m:1").write_parquet(tables[0])
    carriers.join(endpoint, on="qid", validate="m:1").write_parquet(tables[1])
    prep = {"baseline_max_abs_error": baseline_error, "array_binding": lane.arrays}
    suffix.verify()
    prep["overflow_binding"] = suffix.metadata
    return summarize(pairs, carriers) | {"binding": prep}, [*lane.manifest, *paths], tables


def _candidate_scores(p: Products, scans: list[Scan]) -> dict[str, float]:
    n = len(scans)
    rows = {}
    for scan, support in zip(scans, scan_scores(p, scans, diagnose=False), strict=True):
        intensity = scan.intensity * scan.keep
        wt = intensity / intensity.sum() / n
        base = support["native"]
        recipes = {"native": base, "two_cut": support["two_cut"]}
        for name, operation in support.items():
            if name not in {"native", "two_cut"}:
                recipes[f"plus_{name}"] = base | operation
                recipes[f"only_{name}"] = operation
                recipes[f"new_{name}"] = operation & ~base
        for name, score in recipes.items():
            for window, val in zip(WINDOW_LABELS, score @ wt, strict=True):
                label = f"{window}_{name}"
                rows[label] = rows.get(label, 0.) + float(val)
    return rows


def np_lane(lane, data: Path, out: Path):
    queries = lane.panel.queries.sort("qid")
    rows = lane.panel.rows.sort("qid", "ik14")
    src = rows.select("qid", "ik14", "key", "row", "smiles", "formula", "ok", "is_true")
    suffix = _lookup(lane, data, src.select("row", "smiles").iter_rows())
    scans_by_qid = dict(queries.select("qid", "spectra").iter_rows())
    outputs = []
    for bag_ix, group in enumerate(src.partition_by("qid", maintain_order=True)):
        qid = group["qid"][0]
        scans = prepare_scans(lane, scans_by_qid[qid])
        for item in group.iter_rows(named=True):
            scored = {}
            origin = "unscored"
            if item["ok"] and scans:
                products = _products(lane, suffix, item["row"], item["smiles"], item["formula"])
                scored = _candidate_scores(products, scans)
                origin = products.origin
            outputs.append({"qid": qid, "ik14": item["ik14"], "origin": origin, **scored})
        if bag_ix % 100 == 99:
            print(f"{lane.panel.name}: {bag_ix + 1} / {len(queries)} bags", flush=True)
    scores = pl.DataFrame(outputs, infer_schema_length=None)
    keys = ["qid", "ik14"]
    if not scores.select(keys).equals(rows.select(keys)):
        raise ValueError("rank scores escaped their frozen physical order")
    rank = Layout.from_rows(rows, queries)
    rr = {name: rank.rr(scores[name].to_numpy()) for name in scores.columns if name not in (*keys, "origin")}
    family = queries["family"].to_numpy()
    result = {
        name: {"mrr": float(x.mean()), "delta_native": paired(x - rr[name.split("_")[0] + "_native"], family)}
        for name, x in rr.items()
    }
    paths = [out / f"{lane.panel.name}-scores.parquet", out / f"{lane.panel.name}-rr.parquet"]
    scores.write_parquet(paths[0])
    queries.select("qid", "family").with_columns(*(pl.Series(c, v) for c, v in rr.items())).write_parquet(paths[1])
    prep = {"array_binding": lane.arrays, "origins": dict(scores.group_by("origin").len().iter_rows()),
            "queries": len(queries), "candidates": len(rows)}
    suffix.verify()
    prep["overflow_binding"] = suffix.metadata
    return {"metrics": result, "binding": prep}, lane.manifest, paths


def campaign(data: Path, out: Path, mode: str, restrict: set[str] | None):
    output = {}
    evaluator = pair_lane if mode == "pairs" else np_lane
    roster = PAIRS if mode == "pairs" else NP
    scripts = sorted(Path(__file__).parent.glob("*.py"))
    for panel in lanes(data, roster if restrict is None else roster & restrict):
        lane = geometry(panel, data)
        result, paths, tables = evaluator(lane, data, out)
        config = {"mode": mode, "panel": panel.name, "result": result}
        receipt.write(out / f"{panel.name}.json", receipt.receipt({
            "signed_inputs": sorted(set(paths)), "outputs": tables, "scripts": scripts,
        }, config))
        output[panel.name] = result
        print(f"{panel.name} written", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pairs", "permutation"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--panel", choices=sorted(PAIRS | NP), action="append")
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.out or data / ROOT / args.mode
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as measured:
        report = campaign(data, out, args.mode, set(args.panel) if args.panel else None)
    receipt.write(out / "report.json", {"panels": report, "usage": measured.report()})


if __name__ == "__main__":
    main()
