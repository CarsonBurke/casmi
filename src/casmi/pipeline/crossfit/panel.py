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
    return s.select("mol_id", pl.concat_list("key", "train_ik14s").list.unique().alias("k")).explode("k", keep_nulls=False, empty_as_null=False)


def split_rows(rows: pl.DataFrame) -> pl.DataFrame:
    timstof = pl.col("instrument_type").eq_missing(TIMSTOF)
    return rows.group_by("bag").agg(pl.col("spec_id").filter(timstof).unique().sort().alias("timstof_rows"),
                                    pl.col("spec_id").filter(~timstof).unique().sort().alias("reference_rows"))


def removal(bags: pl.DataFrame, table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    keys = molecule_keys()
    own = bags.select("bag", "mol_id").join(keys, on="mol_id").select("bag", "k").unique()
    partners = own.join(keys, on="k").group_by("bag").agg(pl.col("mol_id").unique().sort().alias("molecules"))
    train = (pl.scan_parquet(ROOT / "data/raw/competition/train.parquet").select("inchikey14", "instrument_type")
             .with_row_index("spec_id").filter(pl.col("inchikey14").is_in(own["k"].unique().implode())).collect())
    rows = own.join(train, left_on="k", right_on="inchikey14")
    per = split_rows(rows)
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    spec_of = store.meta["spec_id"].to_numpy()
    mol_of = store.meta["mol_id"].to_numpy()
    scans = table.select("bag", "scans", "domain", "absent")[bags["bag"].to_numpy()]
    query = scans.explode("scans", keep_nulls=False, empty_as_null=False)
    rows_q = query["scans"].to_numpy().astype(np.int64)
    bag_q = query["bag"].to_numpy()
    filled = np.diff(store.peak_off)[rows_q] > 0
    rows_q, bag_q = rows_q[filled], bag_q[filled]
    starts, stops = store.peak_off[rows_q], store.peak_off[rows_q + 1]
    take = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)])
    off = np.concatenate([[0], np.cumsum(stops - starts)]).astype(np.int64)
    pairs = mirrors.pairs_with(store, np.asarray(store.mz[take], np.float64), np.asarray(store.intensity[take], np.float32), off,
                               store.precursor_mz[rows_q], store.meta["mode"].to_numpy()[rows_q])
    hit = mirrors.is_copy(pairs) & (pairs["a"] < len(store)) & (pairs["a"] != rows_q[pairs["b"] - len(store)])
    found, owner = pairs["a"][hit], bag_q[pairs["b"][hit] - len(store)]
    copies = [{"bag": int(g), "copy_rows": spec_of[found[owner == g]].tolist(), "copy_molecules": np.unique(mol_of[found[owner == g]]).tolist()}
              for g in np.unique(owner)]
    copies = (pl.DataFrame(copies, schema={"bag": pl.UInt32, "copy_rows": pl.List(pl.UInt32), "copy_molecules": pl.List(pl.UInt32)})
              .group_by("bag").agg(pl.col("copy_rows").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(), pl.col("copy_molecules").list.explode(keep_nulls=False, empty_as_null=False).unique().sort()))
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
        pl.col("remove_rows").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(), pl.col("remove_rows_all").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(),
        pl.col("remove_molecules").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(), pl.col("molecules").list.explode(keep_nulls=False, empty_as_null=False).unique().sort().alias("remove_molecules_all")).sort("batch")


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
