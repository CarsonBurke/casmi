"""Measure competition-key service on missing full C2 W1-formula drawings."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import process_time_ns

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.structure.graph import graph_cache

QUERIES = Path("eval_lists/v1/queries.parquet")
POOL = Path("eval_v2g/pool.parquet")
ISOMERS = Path("e2s/isomers")
HASH_SAMPLE = 1024
BASE_COLUMNS = ("parse", "stereo", "tautomer", "inchi")


def legacy_key_lookup(root: Path, schema: dict, key: str, want: pl.Series) -> pl.DataFrame:
    """The rows of the legacy parquet key cache at `root` (`casmi.eval.candidates.LEGACY_KEY_CACHE`'s layout, which
    `casmi.chem.MetricKeys` superseded; the bench's measurements read and recorded it) whose `key` is in `want`, one
    a key, from the oldest part holding it. Read one record batch at a time, so the peak is one batch plus the found
    rows; membership is the wanted keys' sorted 64-bit hashes, binary-searched per batch, collisions removed by one
    exact `is_in` over the found rows."""
    hashes = np.unique(want.hash().to_numpy())
    found = []
    if not len(hashes):
        return pl.DataFrame(schema=schema)
    for path in sorted(root.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=list(schema), batch_size=1 << 18):
            h = pl.from_arrow(batch.column(key)).hash().to_numpy()
            at = np.minimum(np.searchsorted(hashes, h), len(hashes) - 1)
            hit = np.flatnonzero(hashes[at] == h)
            if len(hit):
                found.append(pl.from_arrow(batch.take(pa.array(hit))).select(list(schema)).cast(schema))
    if not found:
        return pl.DataFrame(schema=schema)
    return pl.concat(found).filter(pl.col(key).is_in(want.implode())).unique(key, keep="first", maintain_order=True)


def sample(data: Path) -> tuple[pl.DataFrame, dict]:
    q = pl.read_parquet(data / QUERIES, columns=["qid", "cls", "w1_formula"]).filter(
        pl.col("cls") == "C2"
    ).select("qid", "w1_formula")
    flags = ("in_pubchem", "in_coconut", "in_lotus")
    pool = pq.ParquetFile(data / POOL)
    selected = []
    for block in pool.iter_batches(batch_size=1 << 18, columns=["qid", "smiles", "formula", "ik14", *flags],
                                   use_threads=False):
        picked = pl.from_arrow(block).filter((pl.col("smiles").hash() % HASH_SAMPLE) == 0)
        selected.append(
            picked.join(q, on="qid", how="inner", validate="m:1")
            .filter(pl.col("formula") == pl.col("w1_formula"))
            .select("smiles", "ik14", catalogue=pl.any_horizontal(*flags).fill_null(False))
        )
    rows = (
        pl.concat(selected)
        .group_by("smiles")
        .agg(pl.col("catalogue").any(), pl.col("ik14").drop_nulls().n_unique().alias("native_keys"),
             pl.col("ik14").min())
        .sort("smiles")
    )
    cache = data / "cache" / CACHE.name / "metric_keys_nostereo"
    cached = legacy_key_lookup(cache, {"smiles": pl.String, "key": pl.String}, "smiles", rows["smiles"])
    missed = rows.join(cached.select("smiles"), on="smiles", how="anti", maintain_order="left")
    graph = graph_cache(data / "cache")
    catalogue = missed.filter("catalogue")
    db_rows = graph.found(catalogue["smiles"])
    key_rows = np.load(data / ISOMERS / "key_rows.npy", mmap_mode="r")
    idx = db_rows["row"].to_numpy()
    match = np.minimum(np.searchsorted(key_rows, idx), len(key_rows) - 1)
    known = db_rows.select("smiles").filter(pl.Series(key_rows[match] == idx))
    missed = missed.join(known, on="smiles", how="anti", maintain_order="left")
    return missed, {
        "sampled": len(rows), "literal_cached": len(cached), "sparse_keys": len(known), "missing": len(missed),
        "matching_graphs": len(db_rows), "hash_divisor": HASH_SAMPLE,
    }


def profile(rows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    enumerator = rdMolStandardize.TautomerEnumerator()
    times = defaultdict(list)
    keys, atoms = [], []
    for smiles in rows["smiles"]:
        start = process_time_ns()
        mol = Chem.MolFromSmiles(smiles)
        parsed = process_time_ns()
        if mol is None:
            stereo = tautomer = end = parsed
            key, n_atoms = None, 0
        else:
            Chem.RemoveStereochemistry(mol)
            stereo = process_time_ns()
            n_atoms = mol.GetNumAtoms()
            try:
                canonical = enumerator.Canonicalize(mol)
                tautomer = process_time_ns()
                key = Chem.MolToInchiKey(canonical)[:14] or None
            except (ValueError, RuntimeError):
                tautomer = process_time_ns()
                key = None
            end = process_time_ns()
        for name, elapsed in zip(BASE_COLUMNS, (parsed - start, stereo - parsed, tautomer - stereo, end - tautomer),
                                 strict=True):
            times[name].append(elapsed)
        keys.append(key)
        atoms.append(n_atoms)
    values = rows.with_columns(key=pl.Series(keys), atoms=pl.Series(atoms),
                               **{f"{name}_ns": pl.Series(ts) for name, ts in times.items()})
    per_source = []
    for (catalogue,), part in values.group_by("catalogue"):
        entries = part.select([f"{name}_ns" for name in BASE_COLUMNS]).to_numpy() / 1e6
        per_source.append({
            "catalogue": catalogue, "drawings": len(part), "failures": part["key"].null_count(),
            "native_key_agreement": (part["key"] == part["ik14"]).mean(),
            "median_atoms": part["atoms"].median(),
            "stage_mean_ms": dict(zip(BASE_COLUMNS, entries.mean(axis=0).tolist(), strict=True)),
            "total_ms": dict(zip(("mean", "median", "p95", "p99", "max"),
                                 [entries.sum(axis=1).mean(), *np.quantile(entries.sum(axis=1), (.5, .95, .99, 1))],
                                 strict=True)),
        })
    return values, {"by_source": per_source}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", type=Path, help="reuse a frozen sample (before this profile)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        if a.sample:
            rows = pl.read_parquet(a.sample)
            plan = {"sample": receipt.file_digest(a.sample)}
        else:
            rows, plan = sample(a.data)
            rows.write_parquet(a.out / "sample.parquet")
        values, result = profile(rows)
        values.write_parquet(a.out / "baseline.parquet")
        result.update(plan=plan, usage=scope.report(), process=usage.process(),
                      output=receipt.file_digest(a.out / "baseline.parquet"), source=receipt.source_digests())
        receipt.write(a.out / "baseline.json", result)
    print(json.dumps(result["by_source"], indent=2))


if __name__ == "__main__":
    main()
