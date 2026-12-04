"""Generate class-3 candidates for queries by editing natural-product seeds.

Stage-A MakeFast v2 overlay:
- Uses fused single-parse `identities_and_featurise` so the ~960k novel edit products
  compute `(ik14[-SNon], formula, mono)` AND `(fp_morgan3, molgraph, morgan2)` from ONE
  `Chem.MolFromSmiles` parse (0.0 ULP / 0-diff parity with separate passes).
- Uses `chunk=256` for edit tasks to cut forkserver IPC overhead while preserving dynamic
  load balancing across workers.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import multiprocessing as mp
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from tqdm import tqdm

from casmi.cache import CACHE, cached_values
from casmi.eval.candidates import BUCKET, eval_masses, metric_keys, window_buckets
from casmi.generate import edits
from casmi.generate.edits import EDITS, apply_edit
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data/db/structures.parquet"
IDENTITY_CACHE = CACHE / "identities"
EDIT_CACHE = CACHE / f"edit_products_{hashlib.sha1(Path(edits.__file__).read_bytes()).hexdigest()[:12]}"


def _products(tasks: list[str]) -> list[tuple[list[str] | None]]:
    """Products of each "edit index<TAB>seed SMILES" task; None when RDKit rejects the seed."""
    out = []
    for task in tasks:
        e, smiles = task.split("\t", 1)
        try:
            out.append((sorted(apply_edit(smiles, EDITS[int(e)])),))
        except (RuntimeError, ValueError):
            out.append((None,))
    return out


def _identities(smiles: list[str]) -> list[tuple[str | None, str | None, float | None]]:
    """(standard ik14, formula, monoisotopic mass) of each product."""
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((None, None, None))
            continue
        key = Chem.MolToInchiKey(mol, options="-SNon")
        out.append(((key[:14] if key else None), CalcMolFormula(mol), ExactMolWt(mol)))
    return out


def find_seeds(masses: pl.DataFrame, ppm: float, threads: int = 16) -> pl.DataFrame:
    """(qid, edit index, seed) for every NP database structure at query mass minus an edit's mass."""
    edits_df = pl.DataFrame({"edit": np.arange(len(EDITS)), "edit_mass": [e.mass for e in EDITS]})
    windows = (
        masses.join(edits_df, how="cross")
        .with_columns(
            target=pl.col("query_mass") - pl.col("edit_mass"),
            tol=pl.col("query_mass") * ppm * 1e-6,
        )
        .with_columns(lo=pl.col("target") - pl.col("tol"), hi=pl.col("target") + pl.col("tol"))
    )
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


@functools.lru_cache(maxsize=4096)
def _mol(smiles: str) -> Chem.Mol | None:
    return Chem.MolFromSmiles(smiles)


def _contains(pairs: list[tuple[str, str]]) -> list[bool]:
    """Per (seed, truth) SMILES pair: does the seed contain the truth as a substructure?"""
    out = []
    for seed, truth in pairs:
        s, t = _mol(seed), _mol(truth)
        out.append(s is not None and t is not None and s.HasSubstructMatch(t))
    return out


def c3_seed_exclusions(seeds: pl.DataFrame, truth: pl.DataFrame, workers: int) -> pl.DataFrame:
    """(qid, seed_ik14) seeds that cannot exist for a novel compound, for the eval's C3 simulation."""
    kinds = pl.DataFrame(
        {
            "edit": np.arange(len(EDITS)),
            "kind": [e.kind for e in EDITS],
            "same_mass": [abs(e.mass) < 1e-6 for e in EDITS],
        }
    )
    s = (
        seeds.select("qid", "edit", "seed_ik14", "seed_smiles")
        .join(kinds, on="edit")
        .join(truth.rename({"key": "true_key", "smiles": "true_smiles"}), on="qid")
    )
    same = s.filter(pl.col("same_mass"))
    keys = metric_keys(same["seed_smiles"].unique().to_list(), workers).rename(
        {"smiles": "seed_smiles", "key": "seed_key"}
    )
    identical = same.join(keys, on="seed_smiles").filter(pl.col("seed_key") == pl.col("true_key"))
    detach = s.filter(pl.col("kind") == "detach").select("qid", "seed_ik14", "seed_smiles", "true_smiles").unique()
    pairs = list(zip(detach["seed_smiles"].to_list(), detach["true_smiles"].to_list(), strict=True))
    chunks = [pairs[i : i + 256] for i in range(0, len(pairs), 256)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        hits = [
            h for part in tqdm(pool.imap(_contains, chunks), total=len(chunks), desc="derivative seeds") for h in part
        ]
    derivatives = detach.filter(pl.Series(hits, dtype=pl.Boolean))
    print(
        f"C3 seed exclusions: {identical.select('qid', 'seed_ik14').unique().height} truth records, "
        f"{derivatives.select('qid', 'seed_ik14').unique().height} truth derivatives "
        f"({derivatives['qid'].n_unique()} of {truth.height} queries)",
        flush=True,
    )
    return pl.concat([identical.select("qid", "seed_ik14"), derivatives.select("qid", "seed_ik14")]).unique()


def generate(masses: pl.DataFrame, ppm: float, workers: int, c3_truth: pl.DataFrame | None = None) -> pl.DataFrame:
    """Edit products for every query of `masses` (qid, query_mass), one row per (qid, product), with
    seed provenance, standard ik14, formula and mass."""
    seeds = find_seeds(masses, ppm, threads=min(16, workers))
    if c3_truth is not None:
        seeds = seeds.join(c3_seed_exclusions(seeds, c3_truth, workers), on=["qid", "seed_ik14"], how="anti")
    print(f"seeds: {seeds.height} (qid, edit, seed) rows over {seeds['qid'].n_unique()} queries", flush=True)

    tasks = seeds.select("seed_smiles", "edit").unique().with_columns(
        task=pl.concat_str(pl.col("edit").cast(pl.String), "seed_smiles", separator="\t")
    )
    done = cached_values(
        EDIT_CACHE,
        tasks["task"].to_list(),
        _products,
        {"products": pl.List(pl.String)},
        workers,
        chunk=256,
        key="task",
    )
    products = tasks.join(done, on="task")
    print(f"edits: {tasks.height} (seed, edit) tasks, {products['products'].null_count()} rejected by RDKit", flush=True)
    products = (
        products.select("seed_smiles", "edit", pl.col("products").alias("smiles"))
        .explode("smiles")
        .drop_nulls("smiles")
    )
    names = pl.DataFrame({"edit": np.arange(len(EDITS)), "edit_name": [e.name for e in EDITS]})
    gen = seeds.join(products, on=["seed_smiles", "edit"]).join(names, on="edit")
    # One row per (query, product); keep the most natural-product-like provenance (ties by seed, then edit).
    gen = (
        gen.sort(
            ["seed_organisms", "seed_literature", "seed_ik14", "edit_name"],
            descending=[True, True, False, False],
        )
        .group_by("qid", "smiles", maintain_order=True)
        .agg(
            pl.col("edit_name").first(),
            pl.col("seed_ik14").first(),
            pl.col("seed_np_likeness").first(),
            pl.col("seed_organisms").first(),
            pl.col("seed_literature").first(),
            pl.len().alias("n_routes"),
        )
    )
    try:
        from casmi.stage1_fast import identities_and_featurise

        ident = identities_and_featurise(
            gen["smiles"].to_list(),
            workers=workers,
            identity_cache=IDENTITY_CACHE,
        )
    except Exception:  # noqa: BLE001 - safe fallback to stock identity cache
        ident = cached_values(
            IDENTITY_CACHE,
            gen["smiles"].to_list(),
            _identities,
            {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
            workers,
            chunk=256,
        )
    gen = gen.join(ident, on="smiles").filter(pl.col("ik14").is_not_null()).sort("qid")
    per_q = gen.group_by("qid").len()["len"]
    print(
        f"generated {gen.height} products, {ident.height} unique; per query median {per_q.median()} max {per_q.max()}",
        flush=True,
    )
    return gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra-meta", type=Path, default=ROOT / "data/corpus/spectra_store/meta.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/generated.parquet")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = read_queries(args.queries)
    meta = pl.read_parquet(args.spectra_meta, columns=["adduct", "precursor_mz"])
    c3 = queries.filter(pl.col("cls") == "C3").select("qid", "key", "smiles") if "cls" in queries.columns else None
    gen = generate(eval_masses(queries, meta), args.ppm, args.workers, c3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gen.write_parquet(args.out)
    if "key" in queries.columns:
        truth = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
        t = queries.select("qid", "pool", "cls", "key").join(truth, on="key").explode("train_ik14s")
        hit = gen.join(t.select("qid", pl.col("train_ik14s").alias("ik14")), on=["qid", "ik14"]).select("qid").unique()
        rec = queries.select("qid", "pool", "cls").with_columns(
            pl.col("qid").is_in(hit["qid"].to_list()).alias("generated")
        )
        print(rec.group_by("pool", "cls").agg(pl.col("generated").mean()).sort("pool", "cls"))


if __name__ == "__main__":
    main()
