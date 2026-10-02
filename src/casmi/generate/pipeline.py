"""Generate class-3 candidates for queries by editing natural-product seeds.

Seeds are COCONUT/LOTUS structures (and library structures) whose mass is one edit away from the
query mass; every edit product is kept with its seed's provenance. Products are deduplicated by
canonical SMILES per query; database-scale dedup and the metric key are left to the scoring stage,
which only needs keys for the products it keeps.

    uv run python -m casmi.generate.pipeline --queries data/splits/queries.parquet --out data/eval/generated.parquet
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from tqdm import tqdm

from casmi.eval.candidates import BUCKET, query_masses, window_buckets
from casmi.generate.edits import EDITS, apply_edit

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data/db/structures.parquet"


def _work(task: tuple[str, int]) -> tuple[int, list[str] | None]:
    """Products of one (seed, edit); None when RDKit rejects the seed (counted and reported)."""
    smiles, e = task
    try:
        return e, sorted(apply_edit(smiles, EDITS[e]))
    except (RuntimeError, ValueError):
        return e, None


def _identity(smiles: str) -> tuple[str | None, str | None, float | None]:
    """(standard ik14, formula, monoisotopic mass) of a product."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None
    key = Chem.MolToInchiKey(mol)
    return (key[:14] if key else None), CalcMolFormula(mol), ExactMolWt(mol)


def find_seeds(masses: pl.DataFrame, ppm: float, threads: int = 16) -> pl.DataFrame:
    """(qid, edit index, seed) for every NP database structure at query mass minus an edit's mass."""
    edits = pl.DataFrame({"edit": np.arange(len(EDITS)), "edit_mass": [e.mass for e in EDITS]})
    windows = masses.join(edits, how="cross").with_columns(
        target=pl.col("query_mass") - pl.col("edit_mass"),
        tol=pl.col("query_mass") * ppm * 1e-6,
    ).with_columns(lo=pl.col("target") - pl.col("tol"), hi=pl.col("target") + pl.col("tol"))
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.register("w", window_buckets(windows.select("qid", "edit", "lo", "hi")).to_arrow())
    return con.execute(f"""
        SELECT w.qid, w.edit, d.ik14 AS seed_ik14, d.smiles AS seed_smiles,
               d.in_coconut AS seed_coconut, d.in_lotus AS seed_lotus, d.np_likeness AS seed_np_likeness,
               greatest(coalesce(d.coconut_organisms, 0), coalesce(d.lotus_organisms, 0)) AS seed_organisms,
               coalesce(d.pc_literature, 0) AS seed_literature
        FROM read_parquet('{DB}') d JOIN w ON CAST(floor(d.mono * {BUCKET}) AS BIGINT) = w.bucket
        WHERE (d.in_coconut OR d.in_lotus) AND d.mono BETWEEN w.lo AND w.hi
    """).pl()


def generate(masses: pl.DataFrame, ppm: float, workers: int, exclude_seeds: pl.DataFrame | None = None) -> pl.DataFrame:
    """Edit products for every query of `masses` (qid, query_mass), one row per (qid, product), with
    seed provenance, standard ik14, formula and mass. `exclude_seeds` (qid, seed_ik14) are never used
    as seeds (the eval's C3 simulation)."""
    seeds = find_seeds(masses, ppm)
    if exclude_seeds is not None:
        seeds = seeds.join(exclude_seeds, on=["qid", "seed_ik14"], how="anti")
    print(f"seeds: {seeds.height} (qid, edit, seed) rows over {seeds['qid'].n_unique()} queries", flush=True)

    tasks = seeds.select("seed_smiles", "edit").unique()
    with mp.Pool(workers) as pool:
        results = list(tqdm(pool.imap(_work, tasks.iter_rows(), chunksize=64), total=tasks.height, desc="edits"))
    failed = sum(p is None for _, p in results)
    print(f"edits: {tasks.height} (seed, edit) tasks, {failed} rejected by RDKit", flush=True)
    results = [(e, p or []) for e, p in results]
    products = pl.DataFrame(
        {"seed_smiles": [s for s, _ in tasks.iter_rows()], "edit": [e for e, _ in results], "smiles": [p for _, p in results]},
        schema={"seed_smiles": pl.String, "edit": pl.Int64, "smiles": pl.List(pl.String)},
    ).explode("smiles").drop_nulls("smiles")
    names = pl.DataFrame({"edit": np.arange(len(EDITS)), "edit_name": [e.name for e in EDITS]})
    gen = seeds.join(products, on=["seed_smiles", "edit"]).join(names, on="edit")
    # One row per (query, product); keep the most natural-product-like provenance.
    gen = gen.sort("seed_organisms", "seed_literature", descending=True).group_by("qid", "smiles", maintain_order=True).agg(
        pl.col("edit_name").first(), pl.col("seed_ik14").first(), pl.col("seed_np_likeness").first(),
        pl.col("seed_organisms").first(), pl.col("seed_literature").first(), pl.len().alias("n_routes"),
    )
    uniq = gen.select("smiles").unique()["smiles"].to_list()
    with mp.Pool(workers) as pool:
        ids = list(tqdm(pool.imap(_identity, uniq, chunksize=256), total=len(uniq), desc="inchikeys"))
    ident = pl.DataFrame(
        {"smiles": uniq, "ik14": [i[0] for i in ids], "formula": [i[1] for i in ids], "mono": [i[2] for i in ids]},
        schema={"smiles": pl.String, "ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
    )
    gen = gen.join(ident, on="smiles").filter(pl.col("ik14").is_not_null()).sort("qid")
    per_q = gen.group_by("qid").len()["len"]
    print(f"generated {gen.height} products, {len(uniq)} unique; per query median {per_q.median()} max {per_q.max()}",
          flush=True)
    return gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra-meta", type=Path, default=ROOT / "data/corpus/spectra_store/meta.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/generated.parquet")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = pl.read_parquet(args.queries)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    meta = pl.read_parquet(args.spectra_meta, columns=["adduct", "precursor_mz"])
    exclude = None
    if "key" in queries.columns and "cls" in queries.columns:
        # C3 simulation: the true structure is absent from every database, so it cannot be a seed.
        truth = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
        c3 = queries.filter(pl.col("cls") == "C3").select("qid", "key").join(truth, on="key").explode("train_ik14s")
        exclude = c3.select("qid", pl.col("train_ik14s").alias("seed_ik14"))
    gen = generate(query_masses(queries, meta), args.ppm, args.workers, exclude)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gen.write_parquet(args.out)
    if "key" in queries.columns:
        truth = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
        t = queries.select("qid", "pool", "cls", "key").join(truth, on="key").explode("train_ik14s")
        hit = gen.join(t.select("qid", pl.col("train_ik14s").alias("ik14")), on=["qid", "ik14"]).select("qid").unique()
        rec = queries.select("qid", "pool", "cls").with_columns(pl.col("qid").is_in(hit["qid"].to_list()).alias("generated"))
        print(rec.group_by("pool", "cls").agg(pl.col("generated").mean()).sort("pool", "cls"))


if __name__ == "__main__":
    main()
