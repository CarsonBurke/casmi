"""Held-out evaluation queries and the matching training exclusions.

Pools (molecule-level, by metric key):
  np    every enveda-np-examples structure, queried with its timsTOF spectra
  e180  random enveda-180-only structures, queried with timsTOF spectra. enveda-180 is a synthetic
        screening library (~0.03% COCONUT/LOTUS members), so this pool matches the test instrument
        and pipeline but not its chemistry; it is reported separately.
  pub   natural products (COCONUT/LOTUS members) measured only outside the Enveda libraries, queried
        with one library's high-resolution spectra: the test's chemistry on other instruments.

Simulated classes:
  C1  only the query spectra are withheld; the structure's other spectra stay in training and library
  C2  every spectrum of the structure is withheld; the structure stays in the candidate databases
  C3  as C2, and the structure is also removed from candidate retrieval (done by the eval harness)

Model selection uses separate validation structures: natural products from the non-Enveda libraries
and enveda-180 structures, disjoint from every query, held out of training (never the eval queries,
which would leak model selection into the eval).

Query spectra are subsampled to the test's spectra-per-molecule distribution (`subsample_spectra`).
Each query records `nn_lib`, its structure's library coverage (`casmi.eval.coverage`), which the
headline reweights by (`casmi.eval.report`).

Outputs (data/splits/): queries.parquet; train_excluded_mols.npy (C2/C3 query and validation
structures); train_excluded_spectra.npy (C1 query spectra and their mirrors, the same measurement
deposited in another library; `casmi.eval.library.c1_mirrors`); val_spectra.npy (the validation
structures' spectra).

    uv run python -m casmi.data.splits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import TEST_ADDUCTS
from casmi.eval.coverage import library_coverage
from casmi.eval.library import c1_mirrors
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
CORPUS = ROOT / "data/corpus"
RAW = ROOT / "data/raw"
OUT = ROOT / "data/splits"

ENVEDA = ("enveda-180", "enveda-np-examples")
# Spectra per molecule in the competition test file (the visible placeholder: 400 molecules, 1,213 spectra),
# assumed to match the hidden test; key 7 pools 7-9.
TEST_SPECTRA_COUNTS = {1: 55, 2: 97, 3: 99, 4: 106, 5: 24, 6: 14, 7: 5}
SUBSAMPLE_SEED = 20261002
CLASS_MIX = {"C1": 0.16, "C2": 0.45, "C3": 0.39}


def np_keys() -> set[str]:
    """Standard InChIKey14s of COCONUT and LOTUS structures."""
    coconut = pl.scan_csv(RAW / "coconut/coconut_csv-10-2026.csv", infer_schema=False).select(
        pl.col("standard_inchi_key").str.slice(0, 14)
    )
    lotus = pl.scan_csv(RAW / "lotus/260413_frozen_metadata.csv.gz", infer_schema=False).select(
        pl.col("structure_inchikey").str.slice(0, 14).alias("standard_inchi_key")
    )
    keys = pl.concat([coconut, lotus]).unique().collect()["standard_inchi_key"]
    return set(keys.drop_nulls().to_list())


def assign(rng: np.random.Generator, n: int, mix: dict[str, float]) -> np.ndarray:
    """Exact-proportion class labels in random order."""
    counts = np.floor(np.array(list(mix.values())) * n / sum(mix.values())).astype(int)
    counts[np.argmax(counts)] += n - counts.sum()
    labels = np.repeat(list(mix), counts)
    return rng.permutation(labels)


def subsample_spectra(queries: pl.DataFrame, seed: int = SUBSAMPLE_SEED) -> pl.DataFrame:
    """Each query keeps a random subset of its spectra, of a size drawn from `TEST_SPECTRA_COUNTS`
    (all of them when it has fewer). The pools hold 4.7 (`np`, `e180`) and 10.7 (`pub`, up to 24 at the
    90th percentile) spectra per query against 3.0 in the test, and more spectra make the inverse
    mean and analog search stronger. Exclusions are computed from the full lists: a query's other
    spectra are the same measurement."""
    rng = np.random.default_rng(seed)
    sizes, counts = zip(*TEST_SPECTRA_COUNTS.items(), strict=True)
    k = rng.choice(sizes, size=queries.height, p=np.array(counts) / sum(counts))
    kept = [sorted(rng.choice(sp, size=min(n, len(sp)), replace=False).tolist())
            for sp, n in zip(queries["spectra"].to_list(), k.tolist(), strict=True)]
    return queries.with_columns(pl.Series("spectra", kept, pl.List(pl.Int64)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e180", type=int, default=1000)
    ap.add_argument("--pub", type=int, default=1500)
    ap.add_argument("--val-pub", type=int, default=600, help="validation natural products (other libraries)")
    ap.add_argument("--val-e180", type=int, default=300, help="validation enveda-180 structures")
    ap.add_argument("--seed", type=int, default=20261001)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    spectra = pl.read_parquet(
        CORPUS / "spectra.parquet", columns=["spec_id", "mol_id", "lib", "domain", "high_res", "adduct"]
    ).with_row_index("idx")
    structures = pl.read_parquet(CORPUS / "structures.parquet")
    natural = np_keys()
    is_np = structures.select(
        "mol_id", pl.col("train_ik14s").list.eval(pl.element().is_in(list(natural))).list.any().alias("is_np")
    )
    usable = spectra.filter(pl.col("adduct").is_in(TEST_ADDUCTS))
    libs = spectra.group_by("mol_id").agg(pl.col("lib").unique().alias("libs"))
    mols = (
        structures.select("mol_id", "key", "n_heavy", "mass")
        .join(is_np, on="mol_id")
        .join(libs, on="mol_id")
        .filter(pl.col("mass").is_between(100, 1500))
    )

    rows: list[dict] = []

    def add(pool: str, mol_ids: np.ndarray, classes: np.ndarray, query_filter: pl.Expr) -> None:
        q = usable.filter(pl.col("mol_id").is_in(mol_ids.tolist()) & query_filter)
        by_mol = dict(q.group_by("mol_id").agg(pl.col("idx")).iter_rows())
        for m, c in zip(mol_ids.tolist(), classes.tolist(), strict=True):
            if m in by_mol:
                rows.append({"mol_id": m, "pool": pool, "cls": c, "spectra": sorted(by_mol[m])})

    # np: every structure; all three classes with the test mix.
    np_mols = (
        mols.filter(pl.col("libs").list.contains("enveda-np-examples"))
        .join(usable.filter(pl.col("lib") == "enveda-np-examples").select("mol_id").unique(), on="mol_id")
        .sort("mol_id")["mol_id"]
        .to_numpy()
    )
    add("np", np_mols, assign(rng, len(np_mols), CLASS_MIX), pl.col("lib") == "enveda-np-examples")
    taken = set(np_mols.tolist())

    # e180: structures measured only by Enveda (C2/C3; a C1 simulation would leave same-instrument
    # spectra of the same compound in the library, which test class 1 does not have).
    e180_pool = (
        mols.filter(
            pl.col("libs").list.eval(pl.element().is_in(ENVEDA)).list.all()
            & pl.col("libs").list.contains("enveda-180")
            & ~pl.col("mol_id").is_in(list(taken))
        )
        .join(usable.filter(pl.col("lib") == "enveda-180").select("mol_id").unique(), on="mol_id")
        .sort("mol_id")["mol_id"]
        .to_numpy()
    )
    e180 = rng.choice(e180_pool, min(args.e180, len(e180_pool)), replace=False)
    add("e180", e180, assign(rng, len(e180), {"C2": CLASS_MIX["C2"], "C3": CLASS_MIX["C3"]}), pl.col("lib") == "enveda-180")
    taken |= set(e180.tolist())

    # pub: natural products outside the Enveda libraries with high-resolution spectra. A C1 query uses one
    # library's spectra while the structure keeps spectra from another library.
    hr = usable.filter(pl.col("high_res") & ~pl.col("lib").is_in(ENVEDA))
    hr_libs = hr.group_by("mol_id").agg(pl.col("lib").unique().sort().alias("hr_libs"))
    pub_pool = (
        mols.filter(
            pl.col("is_np")
            & ~pl.col("libs").list.eval(pl.element().is_in(ENVEDA)).list.any()
            & ~pl.col("mol_id").is_in(list(taken))
        )
        .join(hr_libs, on="mol_id")
        .sort("mol_id")
    )
    pub_ids = rng.choice(pub_pool["mol_id"].to_numpy(), min(args.pub, pub_pool.height), replace=False)
    pub = pub_pool.filter(pl.col("mol_id").is_in(pub_ids.tolist())).sort("mol_id")
    classes = assign(rng, pub.height, CLASS_MIX)
    multi = pub["libs"].list.len().to_numpy() >= 2
    # C1 needs a second library to remain; demote single-library C1 draws to C2.
    classes = np.where((classes == "C1") & ~multi, "C2", classes)
    query_lib = np.array([rng.choice(ls) for ls in pub["hr_libs"].to_list()])
    for m, c, lib in zip(pub["mol_id"].to_list(), classes.tolist(), query_lib.tolist(), strict=True):
        idx = hr.filter((pl.col("mol_id") == m) & (pl.col("lib") == lib))["idx"].to_list()
        rows.append({"mol_id": m, "pool": "pub", "cls": c, "spectra": sorted(idx)})

    queries = pl.DataFrame(rows).join(structures.select("mol_id", "key", "smiles", "formula", "mass"), on="mol_id")
    queries = queries.with_columns(
        pl.Series("nn_lib", library_coverage(queries["smiles"].to_list(), queries["key"].to_list())))

    # Validation structures, drawn after every query so the queries do not depend on them.
    taken |= set(pub_ids.tolist())
    val_pub = rng.choice(pub_pool.filter(~pl.col("mol_id").is_in(list(taken)))["mol_id"].to_numpy(), args.val_pub, replace=False)
    val_e180 = rng.choice(e180_pool[~np.isin(e180_pool, list(taken))], args.val_e180, replace=False)
    val_mols = np.concatenate([val_pub, val_e180])
    val = usable.filter(pl.col("mol_id").is_in(val_mols.tolist()))["idx"]
    np.save(OUT / "val_spectra.npy", np.sort(val.to_numpy()).astype(np.int64))

    unseen = queries.filter(pl.col("cls") != "C1")["mol_id"].to_numpy()
    np.save(OUT / "train_excluded_mols.npy", np.sort(np.concatenate([unseen, val_mols])).astype(np.int64))
    c1 = queries.filter(pl.col("cls") == "C1")["spectra"].explode(empty_as_null=True).drop_nulls().to_numpy()
    store = SpectrumStore()
    candidates = np.ones(len(store), bool)
    candidates[c1] = False
    mirrors = c1_mirrors(store, queries, candidates)
    np.save(OUT / "train_excluded_spectra.npy", np.sort(np.concatenate([c1, mirrors])).astype(np.int64))
    queries = subsample_spectra(queries)
    queries.write_parquet(OUT / "queries.parquet")
    print(f"validation: {len(val_pub)} + {len(val_e180)} structures, {len(val)} spectra; "
          f"C1 mirrors withheld: {len(mirrors)}")
    print(queries.group_by("pool", "cls").agg(pl.len().alias("mols"), pl.col("spectra").list.len().sum().alias("spectra"))
          .sort("pool", "cls"))


if __name__ == "__main__":
    main()
