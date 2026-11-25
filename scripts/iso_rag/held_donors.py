"""Retrieve blind fit-only references for the independent Stage 3 held lanes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analogs import _published
from casmi.compile_cache import grant
from casmi.omni.evaluate import readable_spectra
from casmi.spectra import SpectrumStore
from scripts.iso_rag import c1_census as source
from scripts.iso_rag.pack import FORMAT, MAX_DONORS, STORE_FILES
from scripts.iso_rag.reference_guard import copy_components
from scripts.iso_rag.retrieve import donor_width_fields, extend_donors, retrieve_donors
from scripts.iso_rag.stage_fit import INDEX, SEARCH_DEPTH, choose_pivots

ROOT = Path("tmp/iso_rag_20261124")
REFERENCE_FORMAT = "iso-rag-held-references-v1"
LANES = {"selection", "calibration"}


def verify_queries(roster: pl.DataFrame, decisions: pl.DataFrame, physical: pl.DataFrame) -> None:
    scans = (roster.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=False)
             .rename({"spectra": "spec_row"}).cast({"mol_id": pl.Int64, "spec_row": pl.Int64}))
    admitted = decisions.filter("kept_for_lane").select("spec_row", "mol_id", "spec_id")
    bound = scans.join(admitted, on=("mol_id", "spec_row"), how="inner", validate="1:1")
    if (any(roster[name].n_unique() != roster.height or roster[name].null_count() for name in
            ("qid", "mol_id", "metric_key"))
            or roster.filter(pl.col("spectra").is_null() | (pl.col("spectra").list.len() == 0)).height
            or scans["spec_row"].null_count() or scans["spec_row"].n_unique() != scans.height
            or bound.height != scans.height
            or bound.join(physical, on=("spec_row", "mol_id", "spec_id"), how="anti").height):
        raise ValueError("held queries address unadmitted or misbound physical acquisitions")
    for name in ("formula", "component"):
        if roster.group_by(name).agg(pl.col("lane").n_unique().alias("lanes")).filter(pl.col("lanes") != 1).height:
            raise ValueError(f"held {name} crosses selection and calibration lanes")


def eligible_fit_rows(physical: pl.DataFrame, fit: pl.DataFrame, measured: pl.DataFrame, owners: pl.DataFrame,
                      blocked_keys: pl.Series, components: np.ndarray, blocked_rows: np.ndarray) -> np.ndarray:
    """Intersect independently signed fit roles before applying held owner and copy vetoes."""
    allowed = (fit.select("mol_id", "spectra").explode("spectra", empty_as_null=False)
               .rename({"spectra": "spec_row"}).cast({"mol_id": pl.Int64, "spec_row": pl.Int64}))
    fields = ["mol_id", "spec_row"]
    if (allowed.null_count().sum_horizontal().item()
            or allowed.join(physical.select(fields).cast(allowed.schema), on=fields, how="anti").height
            or not np.array_equal(physical["spec_row"].to_numpy(), np.arange(len(components)))
            or (len(blocked_rows) and (blocked_rows.min() < 0 or blocked_rows.max() >= len(components)))):
        raise ValueError("fit acquisitions or copy components address another physical store")
    keys = owners.filter(~pl.col("metric_key").is_in(blocked_keys.implode()))
    rows = source._rows(allowed.join(measured.select(fields).cast(allowed.schema), on=fields, how="semi")
                        .join(keys, on="mol_id", how="semi"), "spec_row")
    return rows[~np.isin(components[rows], np.unique(components[blocked_rows]))]


def reference_population(data, selection_dir, selected, fit_dir, known_fit, meta, owners, guard, analog) -> tuple:
    fit_path = source.checked(data / source.OMNI_FIT / "manifest.json", selected["inputs"]["fit"])
    fit = source.read(fit_path)
    member_path = source.output(fit_path.parent, fit, "members.parquet")
    source.checked(member_path, known_fit["inputs"]["fit_members"])
    pop_path = source.checked(data / source.POPULATION / "population.json", known_fit["inputs"]["population"])
    pop = source.read(pop_path)
    if (fit["inputs"]["guard"] != selected["inputs"]["guard"] or pop["guard"] != selected["inputs"]["guard"]
            or known_fit["inputs"]["positive"] != selected["inputs"]["fit"]):
        raise ValueError("held selection and reference fit roles bind different guards")
    members = pl.read_parquet(member_path, columns=["mol_id", "spectra"])
    measured = pl.read_parquet(source.output(pop_path.parent, pop, "fit.parquet"), columns=["mol_id", "spec_row"])

    key_paths = (
        source.output(selection_dir, selected, "reserved-keys.parquet"),
        source.output(selection_dir, selected, "inherited-veto-keys.parquet"),
        source.output(fit_path.parent, fit, "blocked-keys.parquet"),
        source.output(data / source.GUARD, guard, "outer-keys.parquet"),
        source.output(data / source.GUARD, guard, "synthetic-excluded-keys.parquet"),
    )
    blocked_keys = pl.concat([pl.read_parquet(path, columns=["metric_key"])["metric_key"]
                              for path in key_paths]).drop_nulls().unique()

    exact, registered, registry = source.source_snapshots(data, meta, analog["guard"]["mirrors"])
    if registry != selected["inputs"]["registry"] or registry != known_fit["inputs"]["registered_processed"]:
        raise ValueError("held and fit selection certify different acquisition-copy registries")
    edge_paths = (source.output(selection_dir, selected, "copy-witnesses.parquet"),
                  source.output(fit_dir, known_fit, "fit-copy-witnesses.parquet"))
    edge_columns = ["query_row", "reference_row"]
    edges = np.concatenate([registered, *(pl.read_parquet(path, columns=edge_columns).to_numpy()
                                          for path in edge_paths)], axis=0)
    if len(edges) and (edges.min() < 0 or edges.max() >= meta.height):
        raise ValueError("a contained copy witness addresses another physical store")
    components = copy_components(exact, edges)
    reserved_rows = np.load(source.output(selection_dir, selected, "reserved-copy-rows.npy"), allow_pickle=False)
    outer_path = source.output(fit_dir, known_fit, "held-copy-witnesses.parquet")
    outer_rows = source._rows(pl.read_parquet(outer_path, columns=["fit_row"]), "fit_row")
    legacy_path = source.checked(data / source.HISTORICAL_PROCESSED, analog["guard"]["processed_copy_input"])
    legacy_rows = source._rows(pl.read_parquet(legacy_path, columns=["kind", "row"]).filter(kind="processed"), "row")
    veto = np.unique(np.concatenate([reserved_rows, outer_rows, legacy_rows]))
    return eligible_fit_rows(meta, members, measured, owners, blocked_keys, components, veto), {
        "fit": selected["inputs"]["fit"], "fit_members": known_fit["inputs"]["fit_members"],
        "population": known_fit["inputs"]["population"], "registered_processed": registry,
        "reference_key_veto": {path.name: receipt.file_digest(path) for path in key_paths},
        "reference_copy_veto_rows": len(veto),
    }


def bind_stores(data: Path, selection: dict, known_fit: dict, analog: dict) -> tuple:
    raw = {}
    for role, directory in (("query_store", data / source.META.parent), ("reference_store", data / source.LIBRARY)):
        binding = known_fit["stores"][role]
        if Path(binding["path"]).resolve() != directory.resolve():
            raise ValueError(f"the signed fit uses another {role} namespace")
        for name in STORE_FILES:
            source.checked(directory / name, binding["files"][name])
        raw[role] = SpectrumStore(directory)
    index_file = source.checked(data / INDEX / "index.json", selection["inputs"]["replay"]["index"])
    source.checked(index_file, analog["index"])
    description, index = _published(index_file.parent)
    for stamps in (description["definition"]["inputs"], selection["inputs"]["replay"]["raw_arrays"]):
        if any(known_fit["stores"]["reference_store"]["files"].get(name) != signed
               for name, signed in stamps.items()):
            raise ValueError("published index and copy replay address different raw reference bytes")
    return raw["query_store"], raw["reference_store"], index


def retrieve(data: Path, out: Path, *, donor_width: int = MAX_DONORS) -> dict:
    width_fields = donor_width_fields(donor_width)
    selection_dir, fit_dir, impact_dir = [data / ROOT / d for d in ("selection", "fit-input", "fit-impact")]
    selection_path, fit_path, impact_path = selection_dir / "manifest.json", fit_dir / "input.json", impact_dir / "manifest.json"
    selected, known_fit, impact = [source.read(path) for path in (selection_path, fit_path, impact_path)]
    source.checked(selection_path, impact["inputs"]["selection"])
    source.checked(fit_path, impact["inputs"]["fit"])
    if (selected["format"] != "iso-rag-selection-v1" or known_fit["format"] != FORMAT
            or known_fit["lane"] != "fit" or impact["format"] != "iso-rag-fit-impact-v1"
            or impact["counts"]["selection_issued_witnesses"]):
        raise ValueError("certified fit, independent selection, and zero issued reserve-copy overlap are required")
    analog_path = source.checked(data / source.ANALOG, selected["inputs"]["analog_index"])
    analog = source.read(analog_path)
    guard = source.read(source.checked(data / source.GUARD / "manifest.json", selected["inputs"]["guard"]))
    atlas_path = source.checked(data / source.ATLAS, guard["inputs"][str(source.ATLAS)])
    atlas = pl.read_parquet(atlas_path, columns=["mol_id", "metric_key", "formula", "smiles"]).cast({"mol_id": pl.Int64})
    roster = pl.read_parquet(source.output(selection_dir, selected, "roster.parquet"))
    lanes = (roster.group_by("lane").agg(pl.len().alias("queries"), pl.col("formula").n_unique().alias("formulas"),
                                        pl.col("spectra").list.len().sum().alias("scans")).sort("lane").to_dicts())
    if lanes != selected["lanes"] or set(roster["lane"]) != LANES:
        raise ValueError("the signed selection/calibration lane counts changed")

    qstore, rstore, index = bind_stores(data, selected, known_fit, analog)
    meta, known_owners = source.metadata(data, guard, analog["guard"]["mirrors"])
    verify_queries(roster, pl.read_parquet(source.output(selection_dir, selected, "scan-decisions.parquet")),
                   meta.select("spec_row", "mol_id", "spec_id").cast({"mol_id": pl.Int64}))
    owners = atlas.join(known_owners.cast({"mol_id": pl.Int64}), left_on=("mol_id", "metric_key"),
                        right_on=("mol_id", "key"), how="semi")
    allowed, checks = reference_population(data, selection_dir, selected, fit_dir, known_fit, meta, owners, guard, analog)
    del meta, known_owners, atlas
    if not len(allowed):
        raise ValueError("no independently admitted fit references remain")
    issued = source._rows(roster.explode("spectra", empty_as_null=False), "spectra")
    if np.intersect1d(allowed, issued, assume_unique=True).size:
        raise ValueError("a certified held query acquisition remains in the reference universe")
    readable = readable_spectra(qstore, high_res_only=True) & (np.diff(qstore.peak_off) > 0)
    active = [[scan for scan in scans if readable[scan]] for scans in roster["spectra"].to_list()]
    queries = (roster.select("qid", "spectra", "lane").rename({"spectra": "source_spectra"})
               .with_columns(pl.Series("spectra", active, dtype=pl.List(pl.Int64))).sort("qid"))
    pivots = choose_pivots(queries.select(bag_id="qid", spectra="spectra"), np.diff(qstore.peak_off))
    veto = pivots.select("bag_id").with_columns(exclude_spectra=pl.lit([], dtype=pl.List(pl.Int64)))
    donors = retrieve_donors(pivots, veto, qstore, rstore, index, owners,
                            allowed_rows=allowed, exact_rows=[], width=donor_width,
                            search_depth=max(SEARCH_DEPTH, 2 * donor_width), workers=min(4, grant()),
                            prefix_depth=SEARCH_DEPTH if width_fields else None,
                            ).rename({"bag_id": "qid"})
    if width_fields:
        prefix = donors.filter(pl.col("in_prefix") & (pl.col("rank") < MAX_DONORS)).drop("in_prefix")
        donors = extend_donors(prefix, donors, donor_width, group="qid", key="key")
    if donors["exact_eligible"].any():
        raise ValueError("held calibration donor features may never carry a candidate identity bit")
    ref_rows = source._rows(donors, "lib_row")
    structures = owners.filter(pl.col("mol_id").is_in(pl.Series(rstore.mol_id[ref_rows].astype(np.int64)).implode()))
    for name, frame in (("queries", queries), ("donors", donors), ("reference_structures", structures)):
        frame.write_parquet(out / f"{name}.parquet")
    return {
        "format": REFERENCE_FORMAT, **width_fields,
        "inputs": {"selection": receipt.file_digest(selection_path), "selection_roster": selected["outputs"]["roster.parquet"],
                   "known_fit": receipt.file_digest(fit_path), "fit_impact": receipt.file_digest(impact_path),
                   "index": selected["inputs"]["replay"]["index"], "index_generation": index.path.name,
                   "reference_atlas": receipt.file_digest(atlas_path), **checks},
        "stores": {role: known_fit["stores"][role] for role in ("query_store", "reference_store")},
        "outputs": {path.name: receipt.file_digest(path) for path in sorted(out.glob("*.parquet"))},
        "counts": {"queries": queries.height, "issued_scans": int(queries["source_spectra"].list.len().sum()),
                   "native_scans": int(queries["spectra"].list.len().sum()),
                   "pivots": pivots.filter(pl.col("spectra").list.len() > 0).height,
                   "donors": donors.height, "reference_scans": len(ref_rows),
                   "admitted_reference_scans": len(allowed), "supported_queries": donors["qid"].n_unique()},
    }


def attach_donors(bags: pl.DataFrame, queries: pl.DataFrame, donors: pl.DataFrame) -> pl.DataFrame:
    queries = queries.select("qid", "spectra", "lane")
    anchors = bags.select("qid", "spectra", "lane").unique().sort("qid").cast(queries.schema)
    twice = bags.group_by("qid").len()["len"]
    if (bags["bag_id"].n_unique() != bags.height or (twice != 2).any()
            or not anchors.equals(queries.sort("qid"))):
        raise ValueError("held native twins do not bind the signed acquisition and lane roster")
    scope = donors.join(queries.select("qid", "spectra").cast({"qid": donors.schema["qid"]}), on="qid",
                        how="left", validate="m:1")
    if (donors["exact_eligible"].any() or donors.select("qid", "rank").is_duplicated().any()
            or donors.select("qid", "key").is_duplicated().any()
            or not scope.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item()):
        raise ValueError("held donor slot has an identity shortcut, duplicate, or foreign query acquisition")
    return (bags.select("bag_id", "qid").cast({"qid": donors.schema["qid"]})
            .join(donors, on="qid", how="inner", validate="m:m").drop("qid").sort("bag_id", "rank"))


def attach(reference: Path, native: Path, out: Path) -> dict:
    refs = source.read(reference / "manifest.json")
    geometry = source.read(native / "manifest.json")
    if refs["format"] != REFERENCE_FORMAT:
        raise ValueError("the donor ledger does not bind a certified held lane")
    width_fields = donor_width_fields(refs.get("donor_width", MAX_DONORS))
    if {name: refs[name] for name in ("donor_width", "peak_width") if name in refs} != width_fields:
        raise ValueError("held donor and peak widths are inconsistent")
    if any(geometry["inputs"].get(key) != refs["inputs"][key] for key in ("selection", "fit_impact")):
        raise ValueError("native geometry and reference retrieval have different held-lane ancestry")
    if geometry["stores"]["query_store"] != refs["stores"]["query_store"]:
        raise ValueError("native packed query spectra originate from a different physical corpus")
    paths = {role: source.output(native, geometry, file) for role, file in (
        ("bags", "bags.parquet"), ("candidates", "lists_s3.parquet"), ("drawings", "drawings.parquet"),
    )}
    donors = attach_donors(pl.read_parquet(paths["bags"], columns=["bag_id", "qid", "spectra", "lane"]),
                           pl.read_parquet(source.output(reference, refs, "queries.parquet")),
                           pl.read_parquet(source.output(reference, refs, "donors.parquet")))
    paths["donors"] = out / "donors.parquet"
    paths["reference_structures"] = source.output(reference, refs, "reference_structures.parquet")
    donors.write_parquet(paths["donors"])
    return {
        "format": FORMAT, **width_fields,
        "tables": {role: {"path": str(path.resolve()) if path.parent != out else path.name,
                          "digest": receipt.file_digest(path)} for role, path in paths.items()},
        "stores": geometry["stores"] | {"reference_store": refs["stores"]["reference_store"]},
        "inputs": {"held_reference": receipt.file_digest(reference / "manifest.json"),
                   "native_geometry": receipt.file_digest(native / "manifest.json")},
        "counts": {"donor_slots": donors.height, "supported_bags": donors["bag_id"].n_unique()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    run = phases.add_parser("retrieve")
    run.add_argument("--data", type=Path, default=Path("data"))
    run.add_argument("--donor-width", type=int, default=MAX_DONORS)
    bind = phases.add_parser("attach")
    bind.add_argument("--reference", type=Path, required=True)
    bind.add_argument("--native", type=Path, required=True)
    for phase in (run, bind):
        phase.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".held-donors-", dir=args.out.parent) as scratch:
        target = Path(scratch) / "data"
        target.mkdir()
        with usage.Scope() as scope:
            if args.phase == "retrieve":
                result = retrieve(args.data.resolve(), target, donor_width=args.donor_width)
                name = "manifest.json"
            else:
                result = attach(args.reference.resolve(), args.native.resolve(), target)
                name = "input.json"
        result["usage"] = scope.report()
        receipt.write(target / name, result | {"source": receipt.source_digests()})
        target.rename(args.out)
    print(json.dumps({"counts": result["counts"], "usage": result["usage"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
