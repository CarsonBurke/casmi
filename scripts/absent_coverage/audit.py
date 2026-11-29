"""Copy-closed coverage of locally staged catalogues for measured PubChem absences."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import metric_keys, skeletons
from casmi.compile_cache import grant
from casmi.e2s.isomers import COCONUT, LOTUS, PUBCHEM, IsomerStore
from scripts.iso_rag.c1_census import output, read
from scripts.iso_rag.source_audit import take_database_rows
from scripts.omni_np.reclose_v3 import registered_copy_components

V4 = Path("tmp/omni_np_v4_20261125/corpus")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
NOVEL = Path("tmp/aligned_20261116/agents/novel-eval")
SOURCES = Path("tmp/iso_rag_20261124")
W1 = Path("tmp/board_transfer_20261128/catalogue-certified-owners.parquet")
Z = Path("tmp/c3_search_20261124/inputs")
NATIVE = {"pubchem": PUBCHEM, "primary_coconut": COCONUT, "primary_lotus": LOTUS}
COL = pl.col


def seal_inputs(data, paths):
    return {str(path.relative_to(data)): receipt.file_digest(path) for path in paths}


def roster(data):
    v4 = data / V4
    manifest = read(v4 / "manifest.json")
    members_path = output(v4, manifest, "members.parquet")
    blocked_path = output(v4, manifest, "blocked-keys.parquet")
    veto_path = output(v4, manifest, "blocked-copy-scans.npy")
    components_path = output(v4, manifest, "copy-components.npz")
    members = pl.read_parquet(members_path, columns=["mol_id", "spectra"]).filter(COL("spectra").list.len() > 0)
    atlas = pl.read_parquet(data / ATLAS).with_columns(COL("mol_id").cast(pl.Int64))
    active = atlas.join(members.select("mol_id"), on="mol_id", how="semi")
    seen = pl.concat([active["key"], active["metric_key"].rename("key")]).drop_nulls().unique()
    eligible = (
        atlas.join(pl.read_parquet(blocked_path), on="metric_key", how="semi")
        .filter(~COL("metric_key").is_in(seen.implode()), ~COL("key").is_in(seen.implode()))
    )
    veto = np.load(veto_path, allow_pickle=False)
    meta_path = data / "corpus/spectra_store/meta.parquet"
    library_path = data / "library/spectra_store/meta.parquet"
    fields = ["spec_id", "mol_id", "domain", "lib", "high_res", "n_peaks"]
    meta = pl.read_parquet(meta_path, columns=fields)
    lib = pl.read_parquet(library_path, columns=fields)
    if not lib.head(meta.height).equals(meta):
        raise ValueError("V4 copy ordinals are not aligned with the corpus")
    roots, _, _, _, _, copy_paths = registered_copy_components(data)
    with np.load(components_path, allow_pickle=False) as saved:
        if not np.array_equal(roots[saved["scan"]], saved["root"]):
            raise ValueError("reconstructed roots differ from V4")
        if np.isin(roots[veto], saved["root"]).any():
            raise ValueError("V4 veto includes a fit acquisition component")
    scans = (
        meta.with_row_index("scan").filter(COL("high_res"), COL("n_peaks") >= 8, COL("domain").is_in(["timstof", "qtof"]),
                                         COL("scan").is_in(pl.Series(veto, dtype=pl.Int64).implode()))
        .with_columns(COL("mol_id").cast(pl.Int64))
        .join(eligible.select("mol_id", "metric_key"), on="mol_id", how="inner", validate="m:1")
    )
    scopes = np.unique(roots[scans["scan"].to_numpy()])
    linked = np.flatnonzero(np.isin(roots, scopes))
    labels = (
        lib[linked].select(COL("mol_id").cast(pl.Int64)).with_columns(root=pl.Series(roots[linked]))
        .join(atlas.select("mol_id", "metric_key"), on="mol_id", how="left", validate="m:1")
    )
    # Appended library identities with unknown corrected labels are conservatively quarantined.
    ambiguous = (
        labels.group_by("root").agg(COL("metric_key").n_unique().alias("n"), COL("metric_key").null_count().alias("unknown"))
        .filter((COL("n") > 1) | (COL("unknown") > 0))["root"]
    )
    raw_scans = scans.height
    scans = (scans.with_columns(root=pl.Series(roots[scans["scan"].to_numpy()]))
             .filter(~COL("root").is_in(ambiguous.implode())))
    families = pl.read_parquet(data / NOVEL / "corpus_murcko.parquet").select(
        COL("mol_id").cast(pl.Int64), "scaffold")
    fit_families = families.join(active.select("mol_id"), on="mol_id", how="semi")["scaffold"].drop_nulls().unique()
    real = pl.read_parquet(data / NOVEL / "cells/real.parquet").select(
        COL("mol_id").cast(pl.Int64), "cell_np", "cell_z", "series_train")
    w1 = pl.read_parquet(data / W1).select(COL("mol_id").cast(pl.Int64), "cls", "pc_true", "catalogue_true")
    z = (pl.read_parquet(data / Z / "truths.parquet").filter(panel="clean_z").select(
        COL("mkey").alias("metric_key"), COL("pool").alias("z_pool")).unique("metric_key"))
    owners = (
        scans.sort("scan").group_by("metric_key", "domain").agg(
            COL("mol_id").first(), COL("lib").unique().sort().alias("libraries"),
            COL("scan").unique().sort().alias("scans"), COL("root").unique().sort().alias("roots"))
        .join(eligible.select("mol_id", "smiles", "formula"), on="mol_id", validate="m:1")
        .join(families, on="mol_id", how="left", validate="m:1")
        .with_columns(family_seen=pl.when(COL("scaffold").str.len_bytes() > 0).then(
            COL("scaffold").is_in(fit_families.implode())))
        .join(real.with_columns(cell_r=pl.lit(True)), on="mol_id", how="left", validate="m:1")
        .join(w1, on="mol_id", how="left", validate="m:1")
        .join(z, on="metric_key", how="left", validate="m:1")
        .sort("domain", "metric_key")
    )
    print(f"roster {owners.height:,} instrument-key rows, {scans.height:,} scans; "
          f"{raw_scans-scans.height} scans quarantined", flush=True)
    inputs = [v4 / "manifest.json", members_path, blocked_path, veto_path, components_path, data / ATLAS,
              meta_path, library_path, data / NOVEL / "corpus_murcko.parquet", data / NOVEL / "cells/real.parquet",
              data / W1, data / Z / "truths.parquet", *copy_paths]
    return owners, seal_inputs(data, inputs)


def matched_positions(values, needles):
    if not len(needles):
        return np.empty(0, np.int64)
    at = np.minimum(np.searchsorted(needles, values), len(needles) - 1)
    return np.flatnonzero(needles[at] == values)


def indexed_matches(store, targets, workers):
    """Exact key match across formulas after the necessary heavy-skeleton screen."""
    needles = np.unique(targets["skel"].to_numpy())
    needles = needles[needles != 0]
    blocks = []
    for start in range(0, len(store), 1 << 20):
        local = matched_positions(store.skel[start:start + (1 << 20)], needles)
        if len(local):
            blocks.append(start + local)
    rows = np.concatenate(blocks) if blocks else np.empty(0, np.int64)
    print(f"native index: {len(rows):,} skeleton-compatible drawings", flush=True)
    keys = store.metric_keys(rows, workers).astype(str)
    return (pl.DataFrame({"row": rows, "skel": store.skel[rows], "metric_key": keys, "bits": store.flags[rows]})
            .join(targets.select("skel", "metric_key").unique(), on=["skel", "metric_key"], how="semi"))


def add_metric(rows, workers):
    missing = rows.filter(COL("metric_key").is_null()).select("smiles").drop_nulls().unique()
    calculated = missing.with_columns(computed=pl.Series(metric_keys(missing["smiles"].to_list(), workers).astype(str)))
    return (rows.join(calculated, on="smiles", how="left", validate="m:1")
            .with_columns(metric_key=pl.coalesce("metric_key", "computed")).drop("computed"))


def native(data, out, workers):
    owners, inputs = roster(data)
    db = data / "db/structures.parquet"
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    digest = receipt.file_digest(db)
    if any(store.meta["database"][k] != v for k, v in digest.items()):
        raise ValueError("raw and indexed catalogue snapshots differ")
    targets = owners.select("metric_key", "smiles").unique()
    targets = targets.with_columns(skel=pl.Series(skeletons(targets["smiles"].to_list(), workers)))
    if targets["skel"].min() == 0:
        raise ValueError("a labelled query lacks a skeleton")
    matches = indexed_matches(store, targets, workers)
    # Only omitted rows can supply primary identities that the indexed pass missed.
    idx = np.load(store.path / "db_to_row.npy", mmap_mode="r", allow_pickle=False)
    omitted = take_database_rows(db, np.flatnonzero(idx < 0),
                                 columns=("smiles", "formula", "in_pubchem", "in_lotus", "in_coconut"))
    omitted = omitted.with_columns(skel=pl.Series(skeletons(omitted["smiles"].to_list(), workers)))
    hit = add_metric(omitted.join(targets.select("skel").unique(), on="skel", how="semi")
                     .with_columns(metric_key=pl.lit(None, pl.String)), workers)
    hit = (hit.join(targets.select("skel", "metric_key").unique(), on=["skel", "metric_key"], how="semi")
           .select("metric_key", bits=COL("in_pubchem").cast(pl.UInt8) * PUBCHEM
                   + COL("in_coconut").cast(pl.UInt8) * COCONUT + COL("in_lotus").cast(pl.UInt8) * LOTUS))
    flags = pl.concat([matches.select("metric_key", "bits"), hit]).group_by("metric_key").agg(
        [((COL("bits") & bit) != 0).any().alias(name) for name, bit in NATIVE.items()])
    absent = (owners.join(flags.with_columns(primary=pl.lit(True)), on="metric_key", how="left", validate="m:1")
              .with_columns(COL("primary", *NATIVE).fill_null(False))
              .filter(~COL("pubchem")))
    print(f"native: {matches.height:,} exact indexed matches, {hit.height} exceptional witnesses, "
          f"{absent.height:,} PubChem-absent instrument-key rows", flush=True)
    owners.write_parquet(out / "roster.parquet")
    absent.write_parquet(out / "absent.parquet")
    omitted.drop("skel").write_parquet(out / "omitted.parquet")
    receipt.write(out / "native.json", {"inputs": inputs | {"database": digest,
                  "isomers": receipt.file_digest(store.path / "meta.json")},
                  "outputs": {name: receipt.file_digest(out / name)
                              for name in ("roster.parquet", "absent.parquet", "omitted.parquet")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        native(args.data.resolve(), args.out.resolve(), grant())
    print(scope.report(), flush=True)


if __name__ == "__main__":
    main()
