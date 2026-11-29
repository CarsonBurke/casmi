"""Summarize signed catalogue coverage by instrument and evaluation stratum."""
from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.iso_rag.c1_census import output, read

FOUR = ("chebi", "hmdb", "lipidmaps", "npatlas")
CORE = ("coconut", "lotus", *FOUR, "coconut_variant", "chebi_variant", "lipidmaps-2026-11-24")
ALL = (*CORE, "massspecgym", "gnps_nist14_matches", "hmdb_experimental", "lipidmaps_standards")
COL = pl.col


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    a = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / a
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / a
    return [max(0.0, centre - radius), min(1.0, centre + radius)]


def summary(rows, field):
    n, k = rows.height, rows[field].sum()
    return {"n": n, "k": k, "ci": wilson(k, n)}


def counts(rows, col):
    return {
        "mean": rows[col].mean(),
        "p50": rows[col].quantile(.50, interpolation="nearest"),
        "p95": rows[col].quantile(.95, interpolation="nearest"),
        "max": rows[col].max(),
    }


def run(data, out):
    native = read(out / "native.json")
    sources = read(out / "catalogues.json")
    if sources["inputs"]["native"] != receipt.file_digest(out / "native.json"):
        raise ValueError("source membership addresses a different native census")
    absent = pl.read_parquet(output(out, native, "absent.parquet"))
    roster = pl.read_parquet(output(out, native, "roster.parquet"))
    bags = pl.read_parquet(output(out, sources, "primary-bags.parquet"))
    hits = pl.read_parquet(output(out, sources, "source-hits.parquet"))
    pairs = pl.read_parquet(output(out, sources, "source-pairs.parquet"))
    new = pl.read_parquet(output(out, sources, "added-pairs.parquet"))
    structure_path = data / "corpus/structures.parquet"
    descriptors = pl.read_parquet(structure_path, columns=["mol_id", "n_heavy", "charge"])
    absent = (absent.join(bags, on="formula", how="left", suffix="_bag", validate="m:1")
              .join(descriptors.with_columns(COL("mol_id").cast(pl.Int64)), on="mol_id", validate="m:1"))
    for name, members in {
        **{source: (source,) for source in ALL},
        "coconut_all": ("coconut", "coconut_variant"),
        "chebi_all": ("chebi", "chebi_variant"),
        "variants": ("coconut_variant", "chebi_variant"),
        "four_curated": FOUR,
        "hmdb_all": ("hmdb", "hmdb_experimental"),
        "lipidmaps_all": ("lipidmaps", "lipidmaps-2026-11-24", "lipidmaps_standards"),
        "structural_union": CORE,
        "all_sources": ALL,
    }.items():
        latter = hits.filter(COL("source").is_in(members)).select("metric_key", "formula").unique()
        observed = COL("metric_key").is_in(latter["metric_key"].implode())
        raw = pairs.filter(COL("source").is_in(members)).group_by("formula").agg(
            COL("metric_key").n_unique().alias(f"{name}_bag"))
        growth = new.filter(COL("source").is_in(members)).group_by("formula").agg(
            COL("metric_key").n_unique().alias(f"{name}_add"))
        exact_same_formula = new.filter(COL("source").is_in(members)).select(
            "formula", "metric_key").unique().with_columns(pl.lit(True).alias(f"{name}_new_same"))
        absent = (absent.with_columns(observed.alias(f"{name}_exact"))
                  .join(raw, on="formula", how="left", validate="m:1")
                  .join(growth, on="formula", how="left", validate="m:1")
                  .join(exact_same_formula, on=["formula", "metric_key"], how="left", validate="m:1")
                  .with_columns(COL(f"{name}_bag", f"{name}_add").fill_null(0),
                                COL(f"{name}_new_same").fill_null(False))
                  .with_columns(
                      ((~COL("primary")) & COL(f"{name}_exact")).alias(f"{name}_new_exact"),
                      (COL(f"{name}_bag") > 0).alias(f"{name}_formula"),
                  ))
    absent = absent.with_columns(
        structural=(COL("structural_union_exact") | COL("primary")),
        union=(COL("all_sources_exact") | COL("primary")),
        outside_union=~(COL("all_sources_exact") | COL("primary")),
        primary_formula=COL("primary_bag") > 0,
        pubchem_formula=COL("pubchem_bag") > 0,
    )
    groups = {}
    for (domain,), rows in absent.group_by("domain"):
        for slice_name, sub in {
            "all": rows,
            "family_unseen": rows.filter(COL("family_seen") == False),  # noqa: E712
            "family_seen": rows.filter("family_seen"),
            "cell_r": rows.filter("cell_r"),
            "neutral": rows.filter(COL("charge") == 0),
            "w1": rows.filter(COL("cls").is_not_null()),
            "z_np": rows.filter(z_pool="z_np"),
            "z_other": rows.filter(z_pool="z_other"),
        }.items():
            rates = {field: summary(sub, field) for field, dtype in absent.schema.items()
                     if dtype == pl.Boolean and (field in ("primary", "structural", "union", "outside_union")
                                                or field.endswith(("_exact", "_formula", "_same")))}
            ordering = {field: counts(sub, field) for field in absent.columns if field.endswith(("_add", "_bag"))}
            groups[f"{domain}/{slice_name}"] = {
                "rates": rates, "ordering": ordering,
                "known_families": sub.filter(COL("scaffold").str.len_bytes() > 0)["scaffold"].n_unique(),
                "unknown_family": sub["family_seen"].null_count(),
                "heavy_count_ceiling": {h: int((sub["n_heavy"] <= h).sum()) for h in (13, 17, 20, 29)},
                "libraries": sub.explode("libraries", empty_as_null=False).group_by("libraries").len().sort("libraries").to_dicts(),
            }
    absent.write_parquet(out / "coverage.parquet")
    receipt.write(out / "coverage.json", {
        "eligible_by_instrument": roster.group_by("domain").len().sort("domain").to_dicts(),
        "groups": groups,
        "inputs": {name: receipt.file_digest(out / name) for name in ("native.json", "catalogues.json")}
        | {"corpus_structures": receipt.file_digest(structure_path)},
        "output": receipt.file_digest(out / "coverage.parquet"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
