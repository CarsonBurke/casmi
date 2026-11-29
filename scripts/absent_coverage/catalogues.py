"""Read allowed source identities and count intrinsic reach and same-formula additions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import skeletons
from casmi.compile_cache import grant
from casmi.e2s.isomers import RADICAL, IsomerStore
from scripts.absent_coverage.audit import COL, NATIVE, SOURCES, add_metric, matched_positions, seal_inputs
from scripts.editsearch.c3_open_catalogue_audit import _fill_missing_formulas, _normalize
from scripts.iso_rag.c1_census import output, read
from scripts.iso_rag.source_audit import exact_hits

IDENTITY = ("source", "smiles", "ik14", "metric_key", "formula")
CATALOGUE = {
    "coconut-2026-10": "coconut", "coconut-2026-11": "coconut",
    "massspecgym_v1": "massspecgym", "massspecgym_v1_5": "massspecgym",
}


def source_rows(data, workers):
    base = data / SOURCES
    folder = base / "source-structures"
    manifest = folder / "manifest.json"
    path = output(folder, read(manifest), "source_structures.parquet")
    paths = [manifest, path]
    source = (pl.scan_parquet(path).filter("admissible").select(IDENTITY).unique()
              .collect(engine="streaming"))
    spectral = []
    for scope, releases in {
        "source-spectra-fast": ("massspecgym_v1", "massspecgym_v1_5", "gnps_nist14_matches", "lipidmaps_standards"),
        "source-spectra-hmdb": ("hmdb_experimental",),
    }.items():
        folder = base / scope
        manifest = folder / "manifest.json"
        paths.append(manifest)
        meta = read(manifest)
        for release in releases:
            path = output(folder, meta, release + ".parquet")
            paths.append(path)
            rows = pl.scan_parquet(path).filter(COL("smiles").is_not_null())
            if release == "gnps_nist14_matches":
                rows = rows.filter("admissible_ms2")
            spectral.append(rows.select(IDENTITY).unique().collect(engine="streaming"))
    spectra = _fill_missing_formulas(pl.concat(spectral), workers)
    paths.append(data / "db/drawing_variants.parquet")
    variants = pl.read_parquet(paths[-1], columns=["smiles", "source_ik14", "formula", "provenance"])
    variants = (variants.explode("provenance", empty_as_null=True).unnest("provenance").select(
        source=COL("source") + pl.lit("_variant"), smiles="smiles", ik14="source_ik14",
        formula="formula", metric_key=pl.lit(None, pl.String)).select(IDENTITY).unique())
    rows = pl.concat([_normalize(source, require_admission=False), _normalize(spectra, require_admission=True),
                      _normalize(variants, require_admission=False)])
    rows = rows.with_columns(source=COL("source").replace(CATALOGUE))
    return rows.select("source", "smiles", "metric_key", "formula").unique(), paths


def per_formula(store, formulae, external, omitted, workers):
    """Read native buckets once and key only drawings that could duplicate an addition."""
    omitted = omitted.filter(COL("formula").is_in(formulae)).with_columns(metric_key=pl.lit(None, pl.String))
    omitted = add_metric(omitted, workers).filter(COL("metric_key").str.len_bytes() == 14)
    columns = ["formula", "smiles", "metric_key"]
    pairs = pl.concat([external.select(columns), omitted.select(columns)]).unique()
    pairs = pairs.with_columns(skel=pl.Series(skeletons(pairs["smiles"].to_list(), workers)))
    probes = {formula: part["skel"].to_numpy() for (formula,), part in pairs.group_by("formula")}
    base = []
    matched = []
    for formula in formulae:
        try:
            if "+" in formula or "-" in formula:
                raise KeyError(formula)
            group = store.group(formula)
        except KeyError:
            base.append((formula, 0, 0, 0, 0))
            continue
        lo, hi = group.start, group.stop
        reps = lo + np.flatnonzero((store.ident[lo:hi] == np.arange(lo, hi)) & ((store.flags[lo:hi] & RADICAL) == 0))
        bits = store.flags[reps]
        base.append((formula, len(reps), *(int(np.count_nonzero(bits & bit)) for bit in NATIVE.values())))
        if (probe := probes.get(formula)) is None:
            continue
        needles = np.unique(probe[probe != 0])
        rows = lo + matched_positions(store.skel[lo:hi], needles)
        rows = rows[(store.flags[rows] & RADICAL) == 0]
        if len(rows):
            matched.append(pl.DataFrame({"formula": [formula] * len(rows), "row": rows}))
    found = pl.DataFrame(schema={"formula": pl.String, "metric_key": pl.String})
    if matched:
        matches = pl.concat(matched)
        found = matches.select("formula", metric_key=pl.Series(
            store.metric_keys(matches["row"].to_numpy(), workers).astype(str))).unique()
    # A keyable exceptional drawing can still duplicate an indexed key in its formula.
    omitted = omitted.join(found, on=["formula", "metric_key"], how="anti")
    omitted_counts = omitted.group_by("formula").agg(
        COL("metric_key").n_unique().alias("omitted"),
        *(COL("metric_key").filter(name).n_unique().alias("extra_" + name)
          for name in ("in_pubchem", "in_coconut", "in_lotus")))
    size = pl.DataFrame(base, schema=["formula", "primary", "pubchem", "primary_coconut", "primary_lotus"],
                        orient="row").join(omitted_counts, on="formula", how="left").with_columns(
        primary=COL("primary") + COL("omitted").fill_null(0),
        pubchem=COL("pubchem") + COL("extra_in_pubchem").fill_null(0),
        primary_coconut=COL("primary_coconut") + COL("extra_in_coconut").fill_null(0),
        primary_lotus=COL("primary_lotus") + COL("extra_in_lotus").fill_null(0),
    ).select("formula", "primary", "pubchem", "primary_coconut", "primary_lotus")
    return size, pl.concat([found, omitted.select(found.columns)]).unique()


def run(data, out, workers):
    native = read(out / "native.json")
    absent = pl.read_parquet(output(out, native, "absent.parquet"))
    omitted = pl.read_parquet(output(out, native, "omitted.parquet"))
    formulae = absent["formula"].drop_nulls().unique().sort().to_list()
    source, paths = source_rows(data, workers)
    targets = absent.select(truth_key="metric_key", truth_smiles="smiles").unique()
    print(f"source catalogue: {source.height:,} distinct drawing records", flush=True)
    in_formula = source.filter(COL("formula").is_in(formulae))
    print(f"formula bags: {in_formula.height:,} drawings before key collapse", flush=True)
    in_formula = add_metric(in_formula, workers).filter(COL("metric_key").str.len_bytes() == 14)
    # A match outside the exact-formula bag still counts as intrinsic catalogue membership.
    hits = pl.concat([
        in_formula.join(targets, left_on="metric_key", right_on="truth_key", how="semi"),
        exact_hits(source.filter(~COL("formula").is_in(formulae).fill_null(False)), targets, workers),
    ]).select("source", "metric_key", "formula").unique()
    print(f"exact source witnesses: {hits.height:,}, before source or formula deduplication", flush=True)
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    if native["inputs"]["isomers"] != receipt.file_digest(store.path / "meta.json"):
        raise ValueError("formula buckets and native membership use different index builds")
    base_size, base_pairs = per_formula(store, formulae, in_formula, omitted, workers)
    pairs = in_formula.select("source", "formula", "metric_key").unique()
    new_pairs = pairs.join(base_pairs, on=["formula", "metric_key"], how="anti")
    base_size.write_parquet(out / "primary-bags.parquet")
    pairs.write_parquet(out / "source-pairs.parquet")
    new_pairs.write_parquet(out / "added-pairs.parquet")
    hits.write_parquet(out / "source-hits.parquet")
    files = ("primary-bags.parquet", "source-pairs.parquet", "added-pairs.parquet", "source-hits.parquet")
    receipt.write(out / "catalogues.json", {
        "inputs": seal_inputs(data, list(dict.fromkeys(paths))) | {"native": receipt.file_digest(out / "native.json")},
        "outputs": {name: receipt.file_digest(out / name) for name in files},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.data.resolve(), args.out.resolve(), grant())
    print(scope.report(), flush=True)


if __name__ == "__main__":
    main()
