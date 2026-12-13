from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.data import mirrors
from casmi.core.spectra import SpectrumStore
from casmi.pipeline.crossfit import OUT, ROOT, roster

SHARED = ROOT / "data/tmp/v13_crossfit_20261212/staged_bags.parquet"
PANEL = OUT / "panel_20261212"
TIMSTOF = "timsTOF"


def molecule_keys() -> pl.DataFrame:
    s = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "train_ik14s"])
    return s.select("mol_id", pl.concat_list("key", "train_ik14s").list.unique().alias("k")).explode("k")


def removal(bags: pl.DataFrame, table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    keys = molecule_keys()
    own = bags.select("bag", "mol_id").join(keys, on="mol_id").select("bag", "k").unique()
    partners = own.join(keys, on="k").group_by("bag").agg(pl.col("mol_id").unique().sort().alias("molecules"))
    train = (pl.scan_parquet(ROOT / "data/raw/competition/train.parquet").select("inchikey14", "instrument_type")
             .with_row_index("spec_id").filter(pl.col("inchikey14").is_in(own["k"].unique().implode())).collect())
    rows = own.join(train, left_on="k", right_on="inchikey14")
    per = rows.group_by("bag").agg(
        pl.col("spec_id").filter(pl.col("instrument_type") == TIMSTOF).unique().sort().alias("timstof_rows"),
        pl.col("spec_id").filter(pl.col("instrument_type") != TIMSTOF).unique().sort().alias("reference_rows"))
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    spec_of = store.meta["spec_id"].to_numpy()
    mol_of = store.meta["mol_id"].to_numpy()
    scans = table.select("bag", "scans", "domain", "absent")[bags["bag"].to_numpy()]
    query = scans.explode("scans")
    copies = []
    for scan, bag in zip(query["scans"].to_numpy().tolist(), query["bag"].to_numpy().tolist(), strict=True):
        found = mirrors.copies_of(store, np.array([scan]))
        copies.append({"bag": bag, "copy_rows": spec_of[found].tolist(), "copy_molecules": np.unique(mol_of[found]).tolist()})
    copies = (pl.DataFrame(copies, schema={"bag": pl.UInt32, "copy_rows": pl.List(pl.UInt32), "copy_molecules": pl.List(pl.UInt32)})
              .group_by("bag").agg(pl.col("copy_rows").flatten().unique().sort(), pl.col("copy_molecules").flatten().unique().sort()))
    out = (scans.join(partners, on="bag", how="left").join(per, on="bag", how="left").join(copies, on="bag", how="left")
           .with_columns(pl.col("timstof_rows", "reference_rows", "copy_rows", "copy_molecules").fill_null([]))
           .with_columns(query_rows=pl.col("scans").map_elements(lambda s: spec_of[np.asarray(s, np.int64)].tolist(), return_dtype=pl.List(pl.UInt32))))
    paired = (pl.col("domain") == "timstof") & (pl.col("reference_rows").list.len() > 0)
    cls = pl.when(paired).then(1).when("absent").then(3).otherwise(2).cast(pl.Int8)
    both = pl.concat_list("timstof_rows", "reference_rows")
    return out.with_columns(**{"class": cls}).with_columns(
        remove_rows=pl.when(pl.col("class") == 1).then(pl.col("timstof_rows")).otherwise(both).list.set_union("copy_rows").list.sort(),
        remove_rows_all=both.list.set_union("copy_rows").list.sort(),
        remove_molecules=pl.when(pl.col("class") == 1).then(pl.lit([], dtype=pl.List(pl.UInt32))).otherwise(pl.col("molecules")),
    ).select("bag", "class", "domain", "absent", "molecules", "query_rows", "timstof_rows", "reference_rows", "copy_rows", "copy_molecules",
             "remove_rows", "remove_rows_all", "remove_molecules")


def batch_union(labelled: pl.DataFrame, batch: pl.Series) -> pl.DataFrame:
    return labelled.with_columns(batch=batch).group_by("batch").agg(
        pl.col("remove_rows").flatten().unique().sort(), pl.col("remove_rows_all").flatten().unique().sort(),
        pl.col("remove_molecules").flatten().unique().sort(), pl.col("molecules").flatten().unique().sort().alias("remove_molecules_all")).sort("batch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=Path, default=SHARED)
    parser.add_argument("--out", type=Path, default=PANEL)
    args = parser.parse_args()
    bags = pl.read_parquet(args.bags)
    table = roster.load()
    labelled = removal(bags, table)
    assert labelled["bag"].to_list() == bags["bag"].to_list()
    args.out.mkdir(parents=True, exist_ok=True)
    full = labelled.with_columns(bags["cell"], bags["batch"], bags["mol_id"], bags["molecule_id"])
    full.write_parquet(args.out / "removal.parquet")
    union = batch_union(labelled, bags["batch"])
    union.write_parquet(args.out / "removal_by_batch.parquet")
    kind = pl.col("cell").str.split("|").list.get(1)
    counts = full.group_by(pl.col("class"), kind.alias("kind"), "domain").agg(pl.len().alias("bags")).sort("class", "kind", "domain")
    summary = {"bags": full.height, "by_class": counts.to_dicts(),
               "bags_with_copies": int((full["copy_rows"].list.len() > 0).sum()), "copy_rows": int(full["copy_rows"].list.len().sum()),
               "copies_under_other_molecules": int(full.select((pl.col("copy_molecules").list.set_difference("molecules").list.len() > 0).sum()).item()),
               "alias_bags": int((full["molecules"].list.len() > 1).sum()),
               "batch_rows": dict(zip(union["batch"].to_list(), union["remove_rows"].list.len().to_list(), strict=True))}
    (args.out / "removal.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
