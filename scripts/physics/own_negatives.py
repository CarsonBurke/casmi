"""Select held-out-safe own-spectrum proposals from published hard-negative rounds.

This is the placement arm's data binding. Writer scores and ranks do not enter
the model. The published registry preserves their diagnostic provenance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.data.mirrors import Mirrors
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from scripts.physics.matched_panel import KG, S2

PROTECTED = (
    Path("data/eval_lists/v1/queries.parquet"),
    Path("data/splits/panel_policy_fresh.parquet"),
    Path("data/splits/panel_gnps_fresh.parquet"),
)
ID = ["bag_id", "metric_key"]


def own_lists(bags, observations, protected_formulas, protected_scans, *, primary, independent, limit):
    """Use actual negative observations on each immutable native bag.

    Writer precedence applies only to duplicate training identities. Separate
    writer rows survive in the returned provenance table.
    """
    if limit < 1 or not primary or primary in independent or len(set(independent)) != len(independent):
        raise ValueError("Choose a primary writer, distinct independent writers and a positive limit")
    if primary != "c2" and not primary.startswith("c2:"):
        raise ValueError("The required primary producer must be the c2 writer")
    if bags["bag_id"].is_duplicated().any():
        raise ValueError("The hard-negative registry has ambiguous native bags")
    blocked = (bags.select("bag_id", "spectra").explode("spectra", empty_as_null=False)
               .filter(pl.col("spectra").is_in(protected_scans)).select("bag_id").unique())
    eligible = (bags.filter(~pl.col("formula").is_in(protected_formulas)).join(blocked, on="bag_id", how="anti"))
    writers = [primary, *independent]
    with_bags = (observations.filter(pl.col("source") == "own_write", pl.col("producer").is_in(writers))
                 .join(eligible.select("bag_id", "truth_key", "formula"), on="bag_id", how="inner", validate="m:1"))
    own = (with_bags.filter(
        (pl.col("metric_key") != pl.col("truth_key")) &
        (pl.col("candidate_formula") == pl.col("formula")) &
        (pl.col("native_hypothesis_formula") == pl.col("formula")))
        .sort("bag_id", "producer", "rank", "metric_key", "smiles")
        .unique(["bag_id", "producer", "metric_key"], keep="first", maintain_order=True)
        .group_by("bag_id", "producer", maintain_order=True).head(limit))
    if own.filter(pl.col("producer") == primary).is_empty():
        raise ValueError(f"No own-spectrum negatives from required producer {primary!r} on eligible training bags")
    for producer in independent:
        if own.filter(pl.col("producer") == producer).is_empty():
            raise ValueError(f"No own-spectrum negatives from requested independent producer {producer!r}")
    physical = own.with_columns(
        _primary=pl.col("producer") == primary,
    ).sort(["bag_id", "metric_key", "_primary", "rank", "producer", "smiles"],
           descending=[False, False, True, False, False, False]).unique(ID, keep="first")
    winners = eligible.join(physical.select("bag_id").unique(), on="bag_id", how="semi")
    candidates = pl.concat([
        winners.select("bag_id", metric_key="truth_key", smiles="truth_smiles", is_true=pl.lit(True),
                       producer=pl.lit(None, dtype=pl.String)),
        physical.select(*ID, "smiles", is_true=pl.lit(False), producer="producer"),
    ]).sort(["bag_id", "is_true", "metric_key"], descending=[False, True, False])
    return winners.sort("bag_id"), candidates, own.select(*ID, "producer", "rank", "smiles").sort(*ID, "producer")


def protected_eval(bags):
    keys = pl.read_parquet(S2, columns=["mol_id", "group"])
    members = (pl.scan_parquet(KG / "members.parquet").select("mol_id", "group", "formula", "spectra")
               .join(keys.lazy(), on=["mol_id", "group"], how="semi").collect())
    formulas = pl.concat([members["formula"], *(pl.read_parquet(p, columns=["formula"])["formula"] for p in PROTECTED)])
    mirrors = Mirrors.open().group
    scans = members["spectra"].explode(empty_as_null=False).to_numpy()
    bound = np.unique(bags["spectra"].explode(empty_as_null=False).to_numpy())
    blocked = bound[np.isin(mirrors[bound], np.unique(mirrors[scans]))]
    return formulas.drop_nulls().unique().implode(), pl.Series(blocked).implode()



def bind_roster(bags, candidates):
    """Use the same physical roster schema as the independent placement scorer."""
    cache = mol_cache()
    drawings = candidates.select("smiles").unique().sort("smiles").with_row_index("drawing_id")
    found = drawings.join(cache.found(drawings["smiles"]), on="smiles", how="left", validate="1:1")
    ids = found["row"].fill_null(-1).to_numpy()
    ok = ids >= 0
    states = np.full(len(ids), -1, np.int8)
    states[ok] = cache.columns()["status"][ids[ok]]
    drawings = found.with_columns(fragment_status=pl.Series(states))
    source = bags.select("bag_id", "formula", spectrum_rows="spectra").sort("bag_id").with_row_index("qid")
    rows = (candidates.join(source, on="bag_id", validate="m:1")
            .join(drawings, on="smiles", validate="m:1").drop("smiles").sort("qid", "drawing_id"))
    return rows, {"fragment_cache": cache.root.name, "cache_generation": cache.generation()}


def run(root, rounds, out, primary, independent, limit):
    # Use the registry reader so a half-published round or changed split seal cannot enter the fit.
    from casmi import hardneg

    bags = hardneg.training_bags(root, iterations=rounds).collect()
    if bags.is_empty():
        raise ValueError("The requested hard-negative registry snapshot has no published training bags")
    observations = (hardneg.observations(root, iterations=rounds)
                    .filter(pl.col("source") == "own_write", pl.col("producer").is_in([primary, *independent]))
                    .collect(engine="streaming"))
    formulas, scans = protected_eval(bags)
    bags, candidates, provenance = own_lists(bags, observations, formulas, scans, primary=primary,
                                             independent=independent, limit=limit)
    roster, fragment_basis = bind_roster(bags, candidates)
    coverage = roster.group_by("producer", "fragment_status").len().to_dicts()
    complete = roster.filter(pl.col("fragment_status") == 0)
    admitted = complete.group_by("qid").agg(pl.col("is_true").sum().alias("positives"), pl.len().alias("candidates"))
    roster = complete.join(admitted.filter(pl.col("positives") == 1, pl.col("candidates") >= 2).select("qid"), on="qid", how="semi")
    absent = {primary, *independent} - set(roster["producer"].drop_nulls())
    if absent:
        raise ValueError(f"No complete fragment-backed training negatives for {sorted(absent)}")
    tables = {"bags": bags, "candidates": candidates, "provenance": provenance, "roster": roster}
    for name, table in tables.items():
        table.write_parquet(out / f"{name}.parquet")
    return {
        **fragment_basis, "rounds": rounds, "root": str(root.resolve()), "primary": primary, "independent": independent,
        "limit_per_writer": limit, "bags": len(bags), "candidates": len(candidates),
        "provenance": provenance.group_by("producer").agg(pl.len(), bags=pl.col("bag_id").n_unique()).to_dicts(),
        "fragment_coverage": coverage, "fragment_bound_bags": roster["qid"].n_unique(),
        "fragment_bound_candidates": roster.height,
        "protected": {str(path): file_digest(path) for path in (S2, KG / "members.parquet", *PROTECTED)},
        "outputs": {name: file_digest(out / f"{name}.parquet") for name in tables},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--round", type=int, action="append", required=True)
    parser.add_argument("--primary", required=True, help="Exact c2 writer producer from the published registry")
    parser.add_argument("--independent", action="append", default=[])
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory so failed reads cannot leave an older binding receipt")
    with usage.Scope() as scope:
        report = run(args.registry, args.round, args.out, args.primary, args.independent, args.limit)
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
