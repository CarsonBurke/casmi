"""Bind a signed Astra training side to the shared fragment bank and spelling store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.receipt import file_digest
from casmi.structure.graph import graph_cache
from scripts.physics.own_negatives import admit_lists, fragment_rows

CANDIDATE_FILES = ("cands.parquet", "c_sp.npy", "sp_off.npy", "sp_tok.npy", "vocab.json")


def side_manifest(side):
    if (side / "RETIRED.json").exists():
        raise ValueError("The candidate side was retired by its publisher")
    return json.loads((side / "side.json").read_text())


def assert_guarded(rows, spellings, manifest):
    guards = {name: Path(path) for name, path in manifest["guard_files"].items()}
    for name, path in guards.items():
        if file_digest(path) != manifest["inputs"][name]:
            raise ValueError(f"The signed candidate side's embargo changed at {name}")
    keys, scans = json.loads(guards["ledger_exclusions"].read_text())
    keys = sorted(set(keys) | set(pl.read_parquet(guards["protected_keys"], columns=["key"])["key"]))
    if len(keys) != manifest["guard_counts"]["union_keys"]:
        raise ValueError("Protected candidate union disagrees with the signed count")
    if rows["metric_key"].is_in(keys).any() or spellings["metric_key"].is_in(keys).any():
        raise ValueError("A protected metric key is present in the measured side")
    if rows["spectrum_rows"].explode(empty_as_null=False).is_in(scans).any():
        raise ValueError("An embargoed physical scan is present in the measured side")


def bind_physical(bags, pairs, spellings, role):
    if pairs.select("bag", "metric_key").is_duplicated().any():
        raise ValueError("A signed bag contains duplicate metric identities")
    physical = pairs.join(
        spellings.select("smiles", "metric_key", "canonical").with_row_index("c"),
        on=["c", "smiles", "metric_key"], how="left", validate="m:1",
    )
    if not physical["canonical"].fill_null(False).all() or not (physical["c"] == physical["spelling"]).all():
        raise ValueError("Candidate rows do not match the exact canonical spellings")
    owner = bags.select(
        "bag", "bag_id", "formula", "truth_key", "role", "external_split", spectrum_rows="spectra",
    )
    physical = physical.join(owner, on=["bag", "bag_id", "formula"], how="left", validate="m:1")
    if physical["spectrum_rows"].null_count() or physical.filter(
        pl.col("is_true") != (pl.col("metric_key") == pl.col("truth_key"))
    ).height:
        raise ValueError("Candidate labels or native acquisitions disagree with the signed bag")
    return physical.filter(
        pl.col("external_split") == "TRAIN", pl.col("role") == role, pl.col("graph_available"),
        pl.col("candidate_formula") == pl.col("formula"),
        (pl.col("source") != "own_write").fill_null(True)
        | (pl.col("native_hypothesis_formula") == pl.col("formula")),
    ).with_columns(source=pl.col("source").fill_null("truth")).rename({"bag": "qid", "c": "drawing_id"})


def run(side, out, role, primary, minimum):
    files = side_manifest(side)
    required = ("bags.parquet", "pairs.parquet", *(f"cands/{name}" for name in CANDIDATE_FILES))
    for name in required:
        if file_digest(side / name) != files["files"][name]:
            raise ValueError(f"The sealed side changed at {name}")
    graph = graph_cache()
    if (graph.root.name, graph.generation()) != (files["graph_cache"], files["graph_generation"]):
        raise ValueError("Astra's side uses a different drawn graph generation")
    bags, pairs, spellings = (pl.read_parquet(side / name) for name in required[:3])
    physical = bind_physical(bags, pairs, spellings, role)
    drawings = physical.select("smiles", "drawing_id", "graph_sid").unique()
    exact = drawings.join(graph.found(drawings["smiles"]), on="smiles", how="left", validate="m:1")
    if not (exact["row"] == exact["graph_sid"]).fill_null(False).all():
        raise ValueError("A physical spelling disagrees with its signed graph ID")
    mapped, cache = fragment_rows(drawings.select("smiles", "drawing_id").unique())
    roster = physical.join(mapped.drop("smiles"), on="drawing_id", validate="m:1").with_columns(
        candidate_row=pl.col("drawing_id"),
    ).select("qid", "drawing_id", "candidate_row", "feature_row", "bag_id", "row", "fragment_status",
             "spectrum_rows", "is_true", "source", "producer", "formula", "metric_key", "graph_sid", "fold")
    coverage = roster.group_by("source", "producer", "fragment_status").len().sort(
        "source", "producer", "fragment_status",
    )
    coverage.write_csv(out / "coverage.tsv", separator="\t")
    report = {
        **cache, "side": file_digest(side / "side.json"), "role": role, "primary": primary,
        "candidate_files": {name: files["files"][f"cands/{name}"] for name in CANDIDATE_FILES},
        "min_c2_per_bag": minimum, "input_bags": physical["qid"].n_unique(),
        "input_pairs": roster.height, "input_drawings": mapped.height,
    }
    if primary is None:
        return report
    roster = admit_lists(roster, primary, minimum).sort("qid", "drawing_id")
    if roster.is_empty():
        raise ValueError("No bags retain the required number of fragment-complete c2 own writes")
    roster.write_parquet(out / "roster.parquet")
    views = roster.select("row", "spectrum_rows").explode("spectrum_rows", empty_as_null=False).unique()
    return {
        **report, "admitted_bags": roster["qid"].n_unique(), "admitted_pairs": roster.height,
        "unique_drawings": roster["drawing_id"].n_unique(), "unique_scans": views["spectrum_rows"].n_unique(),
        "unique_views": views.height, "outputs": {"roster": file_digest(out / "roster.parquet")},
    }


def bind_prefix(prefix, side, out, primary, minimum):
    """Reuse Astra's physical selection and its joint candidate spelling store."""
    receipt = json.loads((prefix / "usage.json").read_text())
    manifest = side_manifest(side)
    directory = side / "joint/cands"
    candidate_files = {name: manifest["files"][f"joint/cands/{name}"] for name in CANDIDATE_FILES}
    for name, digest in candidate_files.items():
        if file_digest(directory / name) != digest:
            raise ValueError(f"The sealed joint spelling store changed at {name}")
    roster_path = prefix / "roster.parquet"
    if file_digest(roster_path) != receipt["outputs"]["roster"]:
        raise ValueError("The curated native roster changed after publication")
    certified = json.loads((prefix.parent / "binding.json").read_text())
    for path in (roster_path, prefix / "usage.json"):
        if file_digest(path) != certified["files"][f"{prefix.name}/{path.name}"]:
            raise ValueError("The curated prefix disagrees with its canonical publication")
    rows = pl.read_parquet(roster_path)
    keys = ["smiles", "metric_key"]
    spellings = pl.read_parquet(directory / "cands.parquet", columns=[*keys, "canonical"]).with_row_index("candidate_row")
    assert_guarded(rows, spellings, manifest)
    bound = rows.join(spellings.filter("canonical").select(*keys, "candidate_row"), on=keys,
                      how="left", validate="m:1", maintain_order="left")
    missing = bound.filter(pl.col("candidate_row").is_null())
    roster = admit_lists(bound.drop_nulls("candidate_row"), primary, minimum).sort("qid", "drawing_id")
    if roster.is_empty() or not roster["is_true"].sum():
        raise ValueError("No curated native bags retain their target and required c2 spellings")
    roster.write_parquet(out / "roster.parquet")
    views = roster.select("row", "spectrum_rows").explode("spectrum_rows", empty_as_null=False).unique()
    return {
        **receipt, "upstream": file_digest(prefix / "usage.json"), "side": file_digest(side / "side.json"),
        "candidate_files": candidate_files, "primary": primary, "min_c2_per_bag": minimum,
        "missing_spellings": missing.group_by("channel").len().sort("channel").to_dicts(),
        "admitted_bags": roster["qid"].n_unique(), "admitted_pairs": roster.height,
        "unique_drawings": roster["drawing_id"].n_unique(), "unique_scans": views["spectrum_rows"].n_unique(),
        "unique_views": views.height, "outputs": {"roster": file_digest(out / "roster.parquet")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role", default="fit")
    parser.add_argument("--prefix", type=Path, help="Astra's sealed physical candidate selection")
    parser.add_argument("--primary", help="Production c2 ID. Omit to inventory coverage only.")
    parser.add_argument("--min-c2-per-bag", type=int, default=2)
    args = parser.parse_args()
    if args.min_c2_per_bag < 1 or (args.primary and not args.primary.startswith("c2:")):
        parser.error("Require a positive quota and the exact signed c2 producer ID")
    if args.prefix and not args.primary:
        parser.error("A curated training prefix requires the signed primary producer")
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        if args.prefix:
            report = bind_prefix(args.prefix, args.side, args.out, args.primary, args.min_c2_per_bag)
        else:
            report = run(args.side, args.out, args.role, args.primary, args.min_c2_per_bag)
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
