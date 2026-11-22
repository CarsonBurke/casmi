"""Count occurrence records, guarded measured donors and same-formula support."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.data.held_panels import CLEAN_SERIES, exclusion
from casmi.data.mirrors import MIRRORS, Mirrors
from casmi.e2s.isomers import RADICAL, IsomerStore, _vector
from casmi.roster import TRAIN_EXCLUDE

LOTUS = "raw/lotus/260413_frozen_metadata.csv.gz"
ROSTER = "roster/v2"
SPECTRA = "corpus/spectra_store/meta.parquet"
LIBRARY = "library/spectra_store/meta.parquet"
# Source labels retained for attribution. Catalogue support is counted before
# deciding which public-source populations are a suitable proxy.
CURATED_MEASUREMENTS = ("massbank", "riken", "enveda-180")


@njit(cache=True)
def eligible_counts(groups, offsets, reps, roles, flags):
    result = np.empty(len(groups), dtype=np.int32)
    for i, group in enumerate(groups):
        start = offsets[group]
        n = 0
        for row in range(start, start + reps[group]):
            n += (roles[row] & TRAIN_EXCLUDE == 0) and (flags[row] & RADICAL == 0)
        result[i] = n
    return result


def occurrence(path: Path):
    kingdom = "organism_taxonomy_02kingdom"
    phylum = "organism_taxonomy_03phylum"
    tax_class = "organism_taxonomy_04class"
    fields = [
        "structure_inchikey", "structure_molecular_formula",
        kingdom, phylum, "organism_wikidata", "organism_taxonomy_ncbiid",
        "organism_taxonomy_gbifid", "organism_taxonomy_ottid", "organism_taxonomy_09species",
        "reference_wikidata", "reference_doi",
    ]
    land_phyla = {"tracheophyta", "magnoliophyta", "spermatophyta", "bryophyta", "marchantiophyta",
                  "anthocerotophyta", "polypodiophyta", "lycopodiophyta", "pinophyta"}
    # The LOTUS release classifies vascular plants and algae together
    # under Streptophyta. Require a specific land-plant class there.
    land_classes = {
        "magnoliopsida", "liliopsida", "pinopsida", "gnetopsida", "cycadopsida", "ginkgoopsida",
        "polypodiopsida", "lycopodiopsida", "equisetopsida", "psilotopsida", "marattiopsida",
        "marchantiopsida", "jungermanniopsida", "haplomitriopsida", "bryopsida",
        "sphagnopsida", "andreaeopsida", "polytrichopsida", "tetraphidopsida", "takakiopsida",
        "anthocerotopsida", "leiosporocerotopsida",
    }
    lineages = Counter()
    parts, batch = [], []
    with gzip.open(path, "rt", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        projection = [header.index(name) for name in fields]
        taxonomy = [header.index(name) for name in (kingdom, phylum, tax_class)]
        for row in reader:
            lineage = tuple(row[column] for column in taxonomy)
            lineages[lineage] += 1
            division, class_name = (name.strip().lower() for name in lineage[1:])
            if division in land_phyla or (division == "streptophyta" and class_name in land_classes):
                batch.append(tuple(row[column] or None for column in projection))
                if len(batch) == 1 << 15:
                    parts.append(pl.DataFrame(batch, schema=dict.fromkeys(fields, pl.String), orient="row"))
                    batch.clear()
    if batch:
        parts.append(pl.DataFrame(batch, schema=dict.fromkeys(fields, pl.String), orient="row"))
    selected = pl.concat(parts)
    selected = selected.with_columns(
        doi=pl.col("reference_doi").str.strip_chars().str.to_lowercase()
        .str.replace(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", ""),
        ref=pl.col("reference_wikidata").str.extract(r"(Q[0-9]+)$"),
        ik14=pl.col("structure_inchikey").str.extract(r"^([A-Z]{14})"),
        formula=pl.col("structure_molecular_formula"),
        species=pl.col("organism_taxonomy_09species").str.strip_chars().str.to_lowercase().replace("", None),
    ).with_columns(
        pl.when(pl.col("doi").str.contains(r"^10\.\d{4,9}/\S+$")).then("doi").alias("doi"),
        taxon=pl.coalesce(
            "species",
            pl.col("organism_wikidata").str.extract(r"(Q[0-9]+)$"),
            pl.concat_str(pl.lit("ncbi:"), pl.col("organism_taxonomy_ncbiid")),
            pl.concat_str(pl.lit("gbif:"), pl.col("organism_taxonomy_gbifid")),
            pl.concat_str(pl.lit("ott:"), pl.col("organism_taxonomy_ottid")),
        ),
    )

    # A Wikidata work ID can unify a DOI-free copy only when its nonempty
    # DOI witnesses all agree. Conflicting IDs remain separate DOI sources.
    doi_map = (selected.drop_nulls(["ref", "doi"]).group_by("ref")
               .agg(pl.col("doi").n_unique().alias("n"), pl.col("doi").first().alias("witness"))
               .filter(pl.col("n") == 1).drop("n"))
    records = (selected.join(doi_map, on="ref", how="left", validate="m:1")
               .select("ik14", "formula", "taxon",
                       pl.coalesce("doi", "witness", "ref").alias("reference"))
               .drop_nulls())
    distinct = records.unique().sort("ik14", "formula", "taxon", "reference")
    return distinct, {
        "raw_records": lineages.total(), "land_plant_rows": len(selected),
        "fully_linked_rows": len(records), "distinct_reports": len(distinct),
        "dominant_lineages": lineages.most_common(30),
    }


def measured(data, manifest, guard, roles, flags):
    path = data / ROSTER / "queries.parquet"
    if receipt.file_digest(path) != manifest["outputs"]["queries.parquet"]:
        raise ValueError("roster queries changed")
    queries = pl.read_parquet(path, columns=["pop", "mol_id", "key", "formula", "tgroup", "truth_row",
                                            "lib", "scans", "legacy_heldout"]).filter(pl.col("pop") == "train")
    meta = pl.read_parquet(data / SPECTRA, columns=["spec_id", "mol_id", "lib"])
    if receipt.file_digest(data / SPECTRA) != manifest["inputs"][SPECTRA]:
        raise ValueError("roster corpus spectrum metadata changed")
    library = pl.read_parquet(data / LIBRARY, columns=meta.columns)
    if not library.head(len(meta)).equals(meta):
        raise ValueError("mirror groups do not cover the corpus in physical row order")
    mirrors = Mirrors.open(data / "library/spectra_store", data / "library" / MIRRORS.name)
    if len(mirrors.group) != len(library):
        raise ValueError("mirror map does not match the serving library")
    accepted = queries.filter(
        ~pl.col("legacy_heldout") & ~pl.col("key").is_in(guard.keys.implode()) & (pl.col("truth_row") >= 0)
    )
    ids = accepted["truth_row"].to_numpy()
    accepted = accepted.filter(pl.Series(((roles[ids] & TRAIN_EXCLUDE) == 0) & ((flags[ids] & RADICAL) == 0)))
    scan_rows = accepted.explode("scans", empty_as_null=False)["scans"].to_numpy()
    if not len(scan_rows) or guard.spectra[scan_rows].any():
        raise ValueError("roster selection includes a held scan or is empty")

    group_a, group_b = mirrors.copy_pairs()
    conflicting = ((library["lib"][group_a] != library["lib"][group_b])
                   | (library["mol_id"][group_a] != library["mol_id"][group_b])).to_numpy()
    ambiguous = np.zeros(len(library), dtype=bool)
    ambiguous[mirrors.group[group_a[conflicting]]] = True
    exploded = accepted.explode("scans", empty_as_null=False)
    independent = (exploded.filter(pl.Series(~ambiguous[mirrors.group[scan_rows]]))
                   .select("mol_id", "key", "formula", "tgroup", "truth_row", "lib").unique())
    sources = (
        accepted.group_by("lib").agg(pl.col("key").n_unique().alias("before_copy_keys"))
        .join(independent.group_by("lib").agg(pl.col("key").n_unique().alias("after_copy_keys"),
                                             pl.col("tgroup").n_unique().alias("formula_groups")),
              on="lib", how="left", validate="1:1").fill_null(0).sort("lib")
    )
    kept = independent.filter(pl.col("lib").is_in(CURATED_MEASUREMENTS)).sort("lib", "key")
    return kept, sources.to_dicts()


def formula_groups(records, store):
    formulas = records["formula"].unique().sort()
    vectors, values = [], []
    for formula in formulas:
        vector = _vector(formula)
        if vector is not None:
            vectors.append(vector)
            values.append(formula)
    groups = store.groups_of(np.stack(vectors))
    return pl.DataFrame({"formula": values, "tgroup": groups}).filter(pl.col("tgroup") >= 0)


def build(data, out):
    inputs = {}
    for name in (LOTUS, f"{ROSTER}/manifest.json", "e2s/isomers/meta.json", "corpus/structures.parquet", LIBRARY):
        inputs[name] = receipt.file_digest(data / name)
    header = json.loads((data / ROSTER / "manifest.json").read_text())
    if header["guard"] != list(CLEAN_SERIES):
        raise ValueError("the roster does not bind the whole-source series guard")
    guard = exclusion(CLEAN_SERIES, data / "corpus", bench=data / "bench")
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    if header["isomer_build"] != store.meta["build"]:
        raise ValueError("roster and catalogue builds disagree")
    role_path = f"{ROSTER}/roles.npy"
    inputs[role_path] = receipt.file_digest(data / role_path)
    if inputs[role_path] != header["outputs"]["roles.npy"]:
        raise ValueError("roster role mask changed")
    roles = np.load(data / role_path, mmap_mode="r")
    if roles.shape != store.flags.shape:
        raise ValueError("roster role mask must cover the entire isomer store")

    cases, sources = measured(data, header, guard, roles, store.flags)
    records, lotus_counts = occurrence(data / LOTUS)
    supported = records.join(formula_groups(records, store), on="formula", validate="m:1")
    lotus_counts["distinct_raw_ik14"] = records["ik14"].n_unique()
    del records

    owners = pl.read_parquet(data / "corpus/structures.parquet", columns=["key", "train_ik14s"])
    aliases = (owners.with_columns(ik14=pl.concat_list("key", "train_ik14s"))
               .select("key", "ik14").explode("ik14", empty_as_null=False).drop_nulls()
               .with_columns(series_veto=pl.col("key").is_in(guard.keys.implode()))
               .select("ik14", "series_veto").unique())
    overlap = (supported.select("ik14").unique().join(aliases, on="ik14")
               .group_by("ik14").agg(pl.col("series_veto").any()))
    lotus_counts.update({
        "distinct_supported_formula_ik14": supported["ik14"].n_unique(),
        "formula_groups": supported["tgroup"].n_unique(),
        "matched_corpus_standard_keys": len(overlap),
        "matched_clean_series_veto": int(overlap["series_veto"].sum()),
    })
    groups = np.union1d(cases["tgroup"].to_numpy(), supported["tgroup"].to_numpy())
    counts = eligible_counts(groups, store.group_off, store.group_rep, roles, store.flags)
    support = pl.DataFrame({"tgroup": groups, "catalogue_rows_upper_bound": counts})
    out.mkdir(exist_ok=True)
    tables = {"lotus-census.parquet": supported, "measurement-census.parquet": cases, "formula-support.parquet": support}
    for name, table in tables.items():
        table.write_parquet(out / name)
    return {
        "lotus": lotus_counts, "measured_by_source": sources, "curated_sources": CURATED_MEASUREMENTS,
        "curated_measurement_keys": cases["key"].n_unique(), "curated_measurement_pairs": len(cases),
        "formula_groups": len(groups), "nonempty_formula_groups": int((counts > 0).sum()),
        "catalogue_rows_upper_bound": int(counts.sum()), "formula_support_percentiles": np.quantile(counts, [.1, .5, .9, .99]).tolist(),
        "inputs": inputs, "outputs": {name: receipt.file_digest(out / name) for name in tables},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope(whole=True, interval=.05) as scope:
        result = build(args.data.resolve(), args.out)
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    receipt.write(args.out / "census.json", result | {
        "source": receipt.file_digest(Path(__file__)), "scope": scope.report(), "process": usage.process(),
        "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
    })


if __name__ == "__main__":
    main()
