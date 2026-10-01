"""Candidate retrieval: every database structure within a ppm window of each query's neutral mass.

Queries come from the eval splits (or the test set). The query mass is the median neutral mass
implied by its spectra's precursor m/z and adducts. Candidates from PubChem ∪ COCONUT ∪ LOTUS and
the training library are deduplicated by the competition's metric key, which is computed for every
retrieved structure (cached across runs).

    uv run python -m casmi.eval.candidates --queries data/splits/queries.parquet --out data/eval/candidates.parquet
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from tqdm import tqdm

from casmi.chem import metric_key, parse_adduct

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data/db/structures.parquet"
KEY_CACHE = ROOT / "data/cache/metric_keys.parquet"


def query_masses(queries: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """Median neutral mass per query from its spectra (`spectra` holds spectrum-store row indices)."""
    adducts = {a: parse_adduct(a) for a in meta["adduct"].unique().to_list()}
    rows = queries.select("qid", "spectra").explode("spectra").rename({"spectra": "idx"})
    sel = meta.with_row_index("idx").join(rows, on="idx").select("qid", "adduct", "precursor_mz")
    neutral = [adducts[a].neutral_mass(mz) for a, mz in zip(sel["adduct"].to_list(), sel["precursor_mz"].to_list(), strict=True)]
    return (
        sel.with_columns(pl.Series("neutral", neutral))
        .group_by("qid")
        .agg(pl.col("neutral").median().alias("query_mass"))
    )


def _keys(smiles: list[str]) -> list[str | None]:
    return [metric_key(s) for s in smiles]


def metric_keys(smiles: list[str], workers: int) -> pl.DataFrame:
    """Metric keys for SMILES, reusing and extending the on-disk cache."""
    cache = pl.read_parquet(KEY_CACHE) if KEY_CACHE.exists() else pl.DataFrame(schema={"smiles": pl.String, "key": pl.String})
    todo = sorted(set(smiles) - set(cache["smiles"].to_list()))
    if todo:
        chunks = [todo[i : i + 512] for i in range(0, len(todo), 512)]
        with mp.get_context("forkserver").Pool(workers) as pool:
            keys = [k for part in tqdm(pool.imap(_keys, chunks), total=len(chunks), desc="metric keys") for k in part]
        cache = pl.concat([cache, pl.DataFrame({"smiles": todo, "key": keys}, schema=cache.schema)])
        KEY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        cache.write_parquet(KEY_CACHE)
    return cache


def retrieve(
    masses: pl.DataFrame, ppm: float, library: pl.DataFrame, threads: int = 16
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """DB rows (one per query × ik14) and library rows within `ppm` of each query mass."""
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.register("q", masses.with_columns(
        lo=pl.col("query_mass") * (1 - ppm * 1e-6), hi=pl.col("query_mass") * (1 + ppm * 1e-6)
    ).to_arrow())
    con.register("lib", library.to_arrow())
    db = con.execute(f"""
        SELECT q.qid, d.*
        FROM q JOIN read_parquet('{DB}') d ON d.mono BETWEEN q.lo AND q.hi
    """).pl()
    lib = con.execute("""
        SELECT q.qid, l.smiles, l.formula, l.mono, l.lib_mol_id
        FROM q JOIN lib l ON l.mono BETWEEN q.lo AND q.hi
    """).pl()
    return db, lib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = pl.read_parquet(args.queries).with_row_index("qid")
    meta = pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet", columns=["adduct", "precursor_mz"])
    masses = query_masses(queries, meta)

    # Training-library structures, minus those whose spectra are withheld (C2/C3 held-out molecules):
    # in the test, class-2/3 structures reach the candidate list only through the databases.
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "formula", "mass"])
    withheld = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    library = structures.filter(~pl.col("mol_id").is_in(withheld.tolist())).select(
        "smiles", "formula", pl.col("mass").alias("mono"), pl.col("mol_id").alias("lib_mol_id")
    )
    db, lib = retrieve(masses, args.ppm, library)
    print(f"retrieved: db {db.height} rows, library {lib.height} rows")

    keys = metric_keys(list(set(db["smiles"].to_list()) | set(lib["smiles"].to_list())), args.workers)
    db = db.join(keys, on="smiles", how="left")
    lib = lib.join(keys, on="smiles", how="left")

    # One row per (query, metric key): database priors aggregated over every ik14 that shares the key.
    agg_db = db.filter(pl.col("key").is_not_null()).group_by("qid", "key").agg(
        pl.col("smiles").sort_by("pc_literature", descending=True, nulls_last=True).first(),
        pl.col("formula").first(),
        pl.col("mono").first(),
        pl.len().alias("n_ik14"),
        pl.col("in_pubchem").any(),
        pl.col("in_coconut").any(),
        pl.col("in_lotus").any(),
        pl.col("pc_n_cids").sum(),
        pl.col("pc_literature").sum(),
        pl.col("pc_patents").sum(),
        pl.col("pc_synonyms").max(),
        pl.col("np_likeness").max(),
        pl.col("coconut_organisms").max(),
        pl.col("lotus_organisms").max(),
        pl.col("np_pathway").drop_nulls().first(),
        pl.col("np_superclass").drop_nulls().first(),
    )
    agg_lib = lib.filter(pl.col("key").is_not_null()).group_by("qid", "key").agg(
        pl.col("smiles").first().alias("lib_smiles"),
        pl.col("formula").first().alias("lib_formula"),
        pl.col("mono").first().alias("lib_mono"),
        pl.col("lib_mol_id").first(),
    )
    cands = (
        agg_db.join(agg_lib, on=["qid", "key"], how="full", coalesce=True)
        .with_columns(
            pl.coalesce("smiles", "lib_smiles").alias("smiles"),
            pl.coalesce("formula", "lib_formula").alias("formula"),
            pl.coalesce("mono", "lib_mono").alias("mono"),
            pl.col("lib_mol_id").is_not_null().alias("in_library"),
        )
        .drop("lib_smiles", "lib_formula", "lib_mono")
        .with_columns(pl.col(c).fill_null(False) for c in ("in_pubchem", "in_coconut", "in_lotus"))
        .with_columns(pl.col(c).fill_null(0) for c in ("n_ik14", "pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms"))
    )
    q = queries.select("qid", pl.col("key").alias("true_key"), "cls").join(masses, on="qid")
    cands = cands.join(q, on="qid").with_columns(is_true=pl.col("key") == pl.col("true_key"))
    # C3: the true structure is absent from every database and the library.
    cands = cands.filter(~((pl.col("cls") == "C3") & pl.col("is_true"))).drop("true_key", "cls")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cands.sort("qid", "key").write_parquet(args.out)

    per_q = cands.group_by("qid").agg(pl.len().alias("n"), pl.col("is_true").any().alias("hit"))
    summary = queries.select("qid", "pool", "cls").join(per_q, on="qid", how="left").with_columns(
        pl.col("n").fill_null(0), pl.col("hit").fill_null(False)
    )
    print(summary.group_by("pool", "cls").agg(
        pl.len().alias("queries"), pl.col("hit").mean().alias("recall"),
        pl.col("n").median().alias("median_cands"), pl.col("n").max().alias("max_cands"),
    ).sort("pool", "cls"))


if __name__ == "__main__":
    main()
