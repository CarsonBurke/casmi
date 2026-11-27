"""Qualify the remaining frontier intensity with exact isotope feasibility."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.multistep_tic.attribution import WINDOW_LABELS
from scripts.multistep_tic.inputs import ROOT, cases, geometry, lanes
from scripts.multistep_tic.isotope_box import isotope_box_support
from scripts.multistep_tic.run import PAIRS, _lookup, _products, prepare_scans, scan_scores
from scripts.multistep_tic.support import WINDOWS


def update(scan, left: dict, right: dict, parent: np.ndarray):
    excluded = ("native", "structural_union", "isotope_extended", "bare_carrier", "formula_box")
    none = ~np.logical_or.reduce([side[feature] for side in (left, right) for feature in excluded])
    retained = scan.intensity * scan.keep
    weights = (retained / retained.sum(), scan.intensity / scan.intensity.sum())
    for window, (ppm, absolute) in enumerate(WINDOWS):
        keep = none[window]
        shifted = isotope_box_support(parent, scan.mz[keep], scan.precursor, scan.ion.charge,
                                      scan.ion.native_mass, scan.ion.carrier_h, ppm, absolute,
                                      carrier_delta=scan.ion.composition)
        residual_weight, raw_residual = (w[keep] for w in weights)
        yield {
            "window": WINDOW_LABELS[window], "previous_unassignable": float(residual_weight.sum()),
            "isotope_compatible": float(residual_weight[shifted].sum()),
            "no_formula_through_order2": float(residual_weight[~shifted].sum()),
            "raw_previous_unassignable": float(raw_residual.sum()),
            "raw_isotope_compatible": float(raw_residual[shifted].sum()),
            "raw_no_formula_through_order2": float(raw_residual[~shifted].sum()),
        }


FIELDS = (
    "previous_unassignable", "isotope_compatible", "no_formula_through_order2", "raw_previous_unassignable",
    "raw_isotope_compatible", "raw_no_formula_through_order2",
)


def read_lane(lane, data: Path, out: Path):
    targets, paths = cases(lane, data)
    targets = targets.filter("same_formula")
    prior = out.parent / "pairs" / f"{lane.panel.name}.json"
    snapshot = json.loads(prior.read_text())
    previous_table = signed(prior.with_name(f"{lane.panel.name}-attribution.parquet"),
                            snapshot["inputs"]["outputs"][0])
    previous = (pl.scan_parquet(previous_table).filter(pl.col("operator") == "partition_no_mono_subformula")
                .select("qid", "window", previous="recovered", previous_raw="raw_recovered").collect())
    slots = [(row[f"{side}_row"], row[f"{side}_smiles"])
             for row in targets.iter_rows(named=True) for side in ("t", "r")]
    suffix = _lookup(lane, data, slots)
    output = []
    for row in targets.iter_rows(named=True):
        t, r = (_products(lane, suffix, row[f"{side}_row"], row[f"{side}_smiles"], row[f"{side}_formula"])
                for side in ("t", "r"))
        if not np.array_equal(t.parent, r.parent):
            raise ValueError("formula-bound pair does not agree in elemental counts")
        scans = prepare_scans(lane, row["spectra"])
        for scan, a, b in zip(scans, scan_scores(t, scans, diagnose=True), scan_scores(r, scans, diagnose=True),
                             strict=True):
            for values in update(scan, a, b, t.parent):
                output.append({"qid": row["qid"], "severe": row["shared_miss_5"], "heavy": row["heavy"],
                               "scan": scan.index, "high_res": bool(lane.raw.high_res[scan.index]), **values})
    table = pl.DataFrame(output)
    core = ["qid", "severe", "heavy", "window"]
    agg = [pl.col(c).mean() for c in FIELDS]
    pairs = table.group_by(core).agg(pl.len().alias("n_scans"), *agg)
    resolution = table.group_by(*core, "high_res").agg(pl.len().alias("n_scans"), *agg)
    parity = pairs.join(previous, on=["qid", "window"], how="left", validate="1:1")
    max_error = parity.select(
        pl.max_horizontal((pl.col("previous_unassignable") - pl.col("previous")).abs(),
                          (pl.col("raw_previous_unassignable") - pl.col("previous_raw")).abs()).max(),
    ).item()
    if parity["previous"].null_count() or max_error > 2.e-10:
        raise ValueError("isotope witness changed the frozen denominator from the previous attribution")
    names = [out / f"{lane.panel.name}-isotope.parquet", out / f"{lane.panel.name}-resolution.parquet"]
    pairs.sort("qid", "window").write_parquet(names[0])
    resolution.sort("qid", "window", "high_res").write_parquet(names[1])

    def summary(frame, keys):
        return [
            row for row in frame.group_by(keys).agg(pl.len().alias("queries"), pl.col("n_scans").sum(), *agg)
            .sort(keys).iter_rows(named=True)
        ]
    suffix.verify()
    values = {"overall": summary(pairs, ["window", "severe"]),
              "by_mass": summary(pairs, ["window", "severe", "heavy"]),
              "by_resolution": summary(resolution, ["window", "severe", "high_res"]),
              "max_parity_error": max_error, "overflow_binding": suffix.metadata, "array_binding": lane.arrays}
    return values, [*lane.manifest, *paths, prior, previous_table], names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    data = args.data.resolve()
    out = data / ROOT / "isotope"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with usage.Scope() as measured:
        for panel in lanes(data, PAIRS):
            result, paths, outputs = read_lane(geometry(panel, data), data, out)
            receipt.write(out / f"{panel.name}.json", receipt.receipt({
                "signed_inputs": sorted(set(paths)), "outputs": outputs,
                "scripts": sorted(Path(__file__).parent.glob("*.py")),
            }, result))
            report[panel.name] = result
            print(f"{panel.name} written", flush=True)
    receipt.write(out / "report.json", {"panels": report, "usage": measured.report()})


if __name__ == "__main__":
    main()
