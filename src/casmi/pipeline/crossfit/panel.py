from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.core.chem import metric_keys
from casmi.core.data import mirrors
from casmi.core.spectra import SpectrumStore
from casmi.pipeline.crossfit import OUT, ROOT, folds, roster

PANEL = OUT / "panel_s2"
QUERIES = PANEL.with_name(PANEL.name + "_queries")
RUNS = ROOT / "runs/crossfit" / PANEL.name
TRAIN = ROOT / "data/raw/competition/train.parquet"
TIMSTOF = "timsTOF"
PAIRED_OTHER = "other instrument of a class 1 np timstof molecule"
NOT_PUBCHEM = "np not in PubChem"
ARMS = {"served": None, "class": "remove_rows", "all": "remove_rows_all", "keep_timstof": "remove_rows_keep_timstof", "keep_other": "remove_rows_keep_other_instruments"}
MOLECULE_ARMS = {"served": None, "class": "remove_molecules", "all": "remove_molecules_all"}
QUERY_COLUMNS = ("ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
                 "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units")


class StalePanel(ValueError):
    pass


def bags(table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    built = json.loads((PANEL / "summary.json").read_text())["fold_generation"]
    if built != folds.generation():
        raise StalePanel(f"{PANEL.name} was staged under fold generation {built!r}, active generation is {folds.generation()!r}")
    staged = pl.read_parquet(PANEL / "staged_bags.parquet", columns=["bag", "mol_id", "domain", "key", "cell", "paired", "stratum", "design_weight", "population",
                                                                     "timstof_bag", "molecule_id", "batch"])
    now = table.select("bag", "mol_id", "domain", "key", "cluster", "fold", "buffer")[staged["bag"].to_numpy()]
    if not all(now[c].equals(staged[c]) for c in ("bag", "mol_id", "domain", "key")):
        raise StalePanel(f"{PANEL.name} bag ids do not index the active roster")
    labels = pl.read_parquet(PANEL / "removal.parquet", columns=["bag", "class"])
    out = staged.with_columns(now["cluster"], now["fold"], now["buffer"]).join(labels, on="bag", validate="1:1")
    if out.height != staged.height:
        raise StalePanel(f"{PANEL.name}: {staged.height - out.height} staged bags have no removal row")
    return out


def removed(batch: int, arm: str) -> np.ndarray:
    column = ARMS[arm]
    if column is None:
        return np.zeros(0, np.int64)
    name = "removal_mirror_by_batch.parquet" if arm.startswith("keep_") else "removal_by_batch.parquet"
    rows = pl.read_parquet(PANEL / name).filter(pl.col("batch") == batch)
    if rows.height != 1:
        raise KeyError(f"batch {batch} has no {arm} removal list")
    return np.asarray(rows[column][0], np.int64)


def arm_batches(arm: str) -> list[int]:
    name = "removal_mirror_by_batch.parquet" if arm.startswith("keep_") else "removal_by_batch.parquet"
    return sorted(pl.read_parquet(PANEL / name, columns=["batch"])["batch"].to_list())


def stage_queries(out: Path = QUERIES, table: pl.DataFrame | None = None) -> dict:
    b = bags(table)
    rows = pl.read_parquet(PANEL / "removal.parquet", columns=["bag", "query_rows"]).join(b.select("bag", "molecule_id", "batch"), on="bag").explode(
        "query_rows", keep_nulls=False, empty_as_null=False).rename({"query_rows": "spec_id"})
    salt = hashlib.sha256(f"{PANEL.name}-{folds.generation()}-queries".encode()).digest()[:16]
    raw = pq.ParquetFile(TRAIN)
    want = np.unique(rows["spec_id"].to_numpy().astype(np.int64))
    got, base = [], 0
    for g in range(raw.num_row_groups):
        n = raw.metadata.row_group(g).num_rows
        sel = want[(want >= base) & (want < base + n)]
        if len(sel):
            got.append(pl.from_arrow(raw.read_row_group(g, columns=[*QUERY_COLUMNS, "inchikey14"]))[sel - base].with_columns(spec_id=pl.Series(sel.astype(np.uint32))))
        base += n
    spectra = pl.concat(got).join(rows, on="spec_id", validate="1:m").with_columns(
        spectrum_id=pl.col("spec_id").map_elements(lambda s: "s_" + hashlib.sha256(salt + int(s).to_bytes(8, "little")).hexdigest()[:10], return_dtype=pl.String))
    assert spectra.height == rows.height, f"{rows.height - spectra.height} query rows were not read from the training file"
    keys = molecule_keys()
    own = spectra.select("bag", "inchikey14").unique().join(b.select("bag", "mol_id"), on="bag").join(keys, left_on=["mol_id", "inchikey14"], right_on=["mol_id", "k"], how="anti")
    assert own.is_empty(), f"{own.height} query spectra carry a key that is not their bag's molecule"
    assert spectra.select("batch", "spectrum_id").is_unique().all()
    out.mkdir(parents=True, exist_ok=True)
    for batch in sorted(b["batch"].unique().to_list()):
        d = out / f"batch{batch:02d}"
        d.mkdir(exist_ok=True)
        s = spectra.filter(pl.col("batch") == batch).sort("molecule_id", "spectrum_id").select("molecule_id", "spectrum_id", *QUERY_COLUMNS)
        ids = b.filter(pl.col("batch") == batch)["molecule_id"].sort()
        assert s["molecule_id"].unique().sort().equals(ids), f"batch {batch}: bags without a staged spectrum"
        s.write_parquet(d / "test.parquet")
        pl.DataFrame({"molecule_id": ids, "smiles": [";".join(["CCO"] * 25)] * len(ids)}).write_csv(d / "sample_submission.csv")
    done = {"panel": PANEL.name, "fold_generation": folds.generation(), "bags": b.height, "spectra": spectra.height,
            "batches": {str(k): v for k, v in spectra.group_by("batch").len().sort("batch").iter_rows()},
            "removal_sha256": hashlib.sha256((PANEL / "removal.parquet").read_bytes()).hexdigest()}
    (out / "staged.json").write_text(json.dumps(done, indent=1))
    return done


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
    train = (pl.scan_parquet(TRAIN).select("inchikey14", "instrument_type")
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
        remove_molecules=pl.when(pl.col("class") == 1).then(pl.col("copy_molecules").list.set_difference("molecules")).otherwise(pl.col("molecules").list.set_union("copy_molecules")).list.sort(),
    ).select("bag", "class", "domain", "absent", "molecules", "query_rows", "timstof_rows", "reference_rows", "copy_rows", "copy_molecules",
             "remove_rows", "remove_rows_all", "remove_molecules")


def batch_union(labelled: pl.DataFrame, batch: pl.Series) -> pl.DataFrame:
    all_mols = (
        pl.concat_list("molecules", "copy_molecules")
        if "copy_molecules" in labelled.columns
        else pl.col("molecules")
    )
    return labelled.with_columns(batch=batch).group_by("batch").agg(
        pl.col("remove_rows").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(), pl.col("remove_rows_all").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(),
        pl.col("remove_molecules").list.explode(keep_nulls=False, empty_as_null=False).unique().sort(), all_mols.list.explode(keep_nulls=False, empty_as_null=False).unique().sort().alias("remove_molecules_all")).sort("batch")


def verify(full: pl.DataFrame, union: pl.DataFrame, table: pl.DataFrame | None = None) -> dict:
    table = roster.load() if table is None else table
    judged = full.group_by("batch", "mol_id").agg(pl.col("class").max(), pl.col("class").n_unique().alias("classes"))
    meta = pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet", columns=["spec_id", "mol_id", "domain"])
    train = pl.scan_parquet(TRAIN).select("normalized_smiles", "instrument_type").with_row_index("spec_id").collect()
    smiles = train["normalized_smiles"].unique().drop_nulls().to_list()
    keyed = pl.DataFrame({"normalized_smiles": smiles, "key": [k.decode() or None for k in metric_keys(smiles, 4)]}, schema={"normalized_smiles": pl.String, "key": pl.String})
    truth = judged.join(table.select("mol_id", "key").unique("mol_id"), on="mol_id")
    sources = {"store": meta.join(judged, on="mol_id").with_columns(timstof=pl.col("domain") == "timstof"),
               "train": train.join(keyed, on="normalized_smiles").join(truth, on="key").with_columns(timstof=pl.col("instrument_type").eq_missing(TIMSTOF))}
    out = {"molecules_with_two_classes_in_a_batch": int((judged["classes"] > 1).sum())}
    for source, rows in sources.items():
        for arm, column in (("class", "remove_rows"), ("all", "remove_rows_all")):
            gone = union.select("batch", pl.col(column).alias("spec_id")).explode("spec_id", keep_nulls=False, empty_as_null=False).with_columns(gone=pl.lit(True))
            seen = rows.join(gone, on=["batch", "spec_id"], how="left").with_columns(pl.col("gone").fill_null(False))
            allowed = ((pl.col("class") == 1) & ~pl.col("timstof")) if arm == "class" else pl.lit(False)
            out[f"{source}|{arm}"] = {"survivors_not_allowed": seen.filter(~pl.col("gone") & ~allowed).height,
                                      "allowed_but_removed": seen.filter(pl.col("gone") & allowed).height,
                                      "survivors": seen.filter(~pl.col("gone")).height}
    out["ok"] = all(v["survivors_not_allowed"] == 0 for k, v in out.items() if "|" in k)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["queries", "verify"])
    args = parser.parse_args()
    if args.command == "queries":
        print(json.dumps(stage_queries()))
        return
    check = verify(pl.read_parquet(PANEL / "removal.parquet"), pl.read_parquet(PANEL / "removal_by_batch.parquet"))
    print(json.dumps(check))
    assert check["ok"], check


if __name__ == "__main__":
    main()
