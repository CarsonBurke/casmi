"""Construct matched-formula pretraining lists on an exact synth2 drawing binding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from scripts.physics.matched_panel import KG, S2
from scripts.physics.own_negatives import PROTECTED


def make_lists(drawings, present, queries, rivals):
    """One positive per list, with distinct same-formula database identities as negatives."""
    if drawings["prior_row"].is_duplicated().any():
        raise ValueError("Duplicate simulated prior-row drawing")
    if not len(drawings):
        raise ValueError("No registered synth2 drawings on eligible formulas")
    identity = "identity_row" if "identity_row" in drawings.columns else "metric_key"
    bound = drawings.sort("formula", "prior_row").unique(["formula", identity], keep="first", maintain_order=True)
    formula = bound["formula"].to_numpy()
    row = bound["row"].to_numpy()
    prior = bound["prior_row"].to_numpy()
    if prior.min() < 0 or prior.max() >= len(present):
        raise ValueError("A drawing references a row outside synth2")
    start = np.r_[0, np.flatnonzero(formula[1:] != formula[:-1]) + 1, len(formula)]
    groups = np.repeat(np.arange(len(start) - 1), np.diff(start))
    eligible = bound.with_row_index("drawing_id").with_columns(
        eligible=pl.Series((np.diff(start)[groups] > 1) & present[prior].any(1)))
    pos = (eligible.filter("eligible").with_columns(h=pl.col("prior_row").hash(17))
           .sort("h", "prior_row").head(queries)["drawing_id"].to_numpy().astype(np.int64))
    n_conditions = present.shape[1]
    width = np.minimum(np.diff(start)[groups[pos]], rivals + 1)
    query = np.repeat(np.arange(len(pos)), width)
    local = np.arange(len(query)) - np.repeat(np.cumsum(width) - width, width)
    first = start[groups[pos]][query]
    size = np.diff(start)[groups[pos]][query]
    drawing = first + (pos[query] - first + local) % size
    slots = present[prior[pos]].argmax(1)
    scan = prior[pos] * n_conditions + slots
    roster = pl.DataFrame({
        "qid": query, "drawing_id": drawing, "row": row[drawing], "fragment_status": bound["fragment_status"].to_numpy()[drawing],
        "spectrum_row": scan[query], "is_true": local == 0, "formula": formula[pos][query],
    })
    return roster.with_columns(spectrum_rows=pl.concat_list("spectrum_row")).drop("spectrum_row")


def run(drawings_path, synth, out, queries, rivals, control=None):
    source_path = drawings_path.with_name("binding.json")
    source = json.loads(source_path.read_text())
    binding = {"kind": "synth2", "build": file_digest(synth / "build.json")}
    cache = mol_cache()
    if source["drawings"] != file_digest(drawings_path) or source["spectra_namespace"] != binding:
        raise ValueError("The draw table is not bound to these exact simulated acquisitions")
    if (source["fragment_cache"], source["cache_generation"]) != (cache.root.name, cache.generation()):
        raise ValueError("The draw table was bound to another shared fragment generation")
    s2 = pl.read_parquet(S2, columns=["group"])["group"].unique().implode()
    held = (pl.scan_parquet(KG / "members.parquet").filter(pl.col("group").is_in(s2))
            .select("formula").unique().collect()["formula"])
    eval_lists = pl.read_parquet(PROTECTED[0], columns=["formula", "w1_formula"])
    formula_parts = [held, eval_lists["formula"], eval_lists["w1_formula"],
                     *(pl.read_parquet(p, columns=["formula"])["formula"] for p in PROTECTED[1:])]
    extra_inputs = ()
    if control is not None:
        seal = control.with_name("split.json")
        receipt = json.loads(seal.read_text())
        if receipt["outputs"][control.stem] != file_digest(control):
            raise ValueError("The formula holdout differs from the signed independent control")
        formula_parts.append(pl.read_parquet(control, columns=["formula"])["formula"])
        extra_inputs = control, seal
    formulas = pl.concat(formula_parts)
    columns = ["prior_row", "row", "metric_key", "formula", "identity_row"]
    allowed = (pl.scan_parquet(drawings_path).select(columns).drop_nulls()
               .filter(~pl.col("formula").is_in(formulas.drop_nulls().unique().implode())).collect(engine="streaming"))
    cache_row = allowed["row"].to_numpy()
    status = cache.columns()["status"]
    if len(cache_row) and (cache_row.min() < 0 or cache_row.max() >= len(status)):
        raise ValueError("An exact simulated drawing references an invalid molstore row")
    allowed = allowed.with_columns(fragment_status=pl.Series(status[cache_row])).filter(pl.col("fragment_status").is_in([0, 1]))
    present = np.load(synth / "present.npy", mmap_mode="r")
    roster = make_lists(allowed, present, queries, rivals)
    if roster.is_empty():
        raise ValueError("No matched-formula simulated list on the eligible drawings")
    roster.write_parquet(out / "roster.parquet")
    return {
        "fragment_cache": cache.root.name, "cache_generation": cache.generation(), "spectra_namespace": binding,
        "queries": roster["qid"].n_unique(), "pairs": len(roster), "rivals_per_query_max": rivals,
        "inputs": {str(p): file_digest(p) for p in (source_path, S2, *PROTECTED, *extra_inputs)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drawings", type=Path, help="Bound (prior_row, row, metric_key, formula) table from the simulator")
    parser.add_argument("synth2", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--queries", type=int, required=True)
    parser.add_argument("--rivals", type=int, required=True)
    parser.add_argument("--control", type=Path, help="Signed independent control manifest whose formulas are excluded")
    args = parser.parse_args()
    if args.queries < 1 or args.rivals < 1:
        parser.error("queries and rivals must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    with usage.Scope() as scope:
        report = run(args.drawings, args.synth2, args.out, args.queries, args.rivals, args.control)
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
