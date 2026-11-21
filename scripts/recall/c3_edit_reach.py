"""Reach of roster v2's served one-edit generation on the eval C3 bags, beside where W1's pipeline held each truth
(CPU; needs the roster branch's `casmi.roster` on the path).

Per C3 bag: how many distinct generated structures (InChIKey14) roster v2's edits give it, whether one of them is
the truth by the roster's `is_truth` (catalogue row, or InChIKey14 for an uncatalogued truth; the C3 seed exclusions
applied as served) and by the served rule (`reached_metric`: a product of the truth's isomer group whose metric key,
stereo-free and tautomer-canonical, is the truth's, as `casmi.eval.candidates.label_truth` labels generated rows;
the tautomer canonicalisation only on products whose stereo-free element graph is the truth's, which a tautomer
keeps: all 913 of W1's eval pool truth rows under another InChIKey14 share it),
and the truth's route provenance (edit, seed organisms/literature, routes) under the served rule. `TRACE` is `c3_trace_bench_v3.parquet` (per bench v3 dev C3 query: `bench`, where
the truth sits among bench rows: W1's stage-1 shortlist, c2-written only, or none; `in_v2g_pool`, in W1's pool
`data/eval_v2g/pool.parquet`). Bench `qid` is the roster eval bag's `local`.

    PYTHONPATH=.worktrees/roster/src c3_edit_reach.py TRACE OUT.parquet
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import rdMolHash

from casmi.chem import metric_key
from casmi.roster import ROOT, Roster

BATCH = 32  # bags per route table: a few million routes
WORKERS = 4


def skeleton(smiles: str) -> str | None:
    """The stereo-free element graph (heavy atoms and their connections, no bond orders or hydrogens)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)


def main(trace: Path, out: Path) -> None:
    roster = Roster.open()
    bags = roster.queries("eval").filter(pl.col("cls") == "C3").select(
        "qid", pl.col("local").cast(pl.Int64), "mol_id", "truth_row", "key", "tgroup")
    truth = pl.scan_parquet(ROOT / "data/corpus/structures.parquet").select(
        pl.col("mol_id").cast(bags["mol_id"].dtype), "smiles").filter(pl.col("mol_id").is_in(bags["mol_id"].implode())).collect()
    if truth["mol_id"].n_unique() != bags["mol_id"].n_unique():
        raise ValueError("a C3 truth has no corpus structure")
    pool = ProcessPoolExecutor(WORKERS)
    truth = truth.with_columns(truth_skeleton=pl.Series(list(pool.map(skeleton, truth["smiles"].to_list(), chunksize=64))))
    bags = bags.join(truth.select("mol_id", "truth_skeleton"), on="mol_id", how="left")
    parts = []
    for s in range(0, bags.height, BATCH):
        qids = bags["qid"][s : s + BATCH].to_numpy()
        r = roster.edit_routes_many(qids, smiles=False)
        per = r.group_by("qid").agg(
            generated=pl.col("ik14").n_unique(),
            routes=pl.len(),
            reached=pl.col("is_truth").any(),
        )
        # The served rule, on the products of the truth's isomer group (its formula) only.
        same = r.join(bags.select("qid", "key", "tgroup", "truth_skeleton"), on="qid").filter(
            (pl.col("tgroup") >= 0) & (pl.col("group") == pl.col("tgroup")))  # uncatalogued truths: no group
        smiles = roster.product_smiles(np.unique(same["product"].to_numpy()))
        smiles = smiles.with_columns(skeleton=pl.Series(
            list(pool.map(skeleton, smiles["smiles"].to_list(), chunksize=256)), dtype=pl.String))
        same = same.join(smiles, on="product", how="left")
        near = same.filter(pl.col("skeleton") == pl.col("truth_skeleton")).select("product", "smiles").unique()
        keys = near.with_columns(metric_key=pl.Series(list(pool.map(metric_key, near["smiles"].to_list(), chunksize=16)),
                                                      dtype=pl.String))
        same = same.join(keys.select("product", "metric_key"), on="product", how="left").with_columns(
            truth=(pl.col("metric_key") == pl.col("key")).fill_null(False))
        t = (
            same.filter("truth")
            .sort(["seed_organisms", "seed_literature"], descending=True)
            .group_by("qid")
            .agg(
                truth_routes=pl.len(),
                truth_seeds=pl.col("seed").n_unique(),
                truth_products=pl.col("product").n_unique(),
                truth_edit=pl.col("edit_name").first(),
                truth_seed_organisms=pl.col("seed_organisms").first(),
                truth_seed_literature=pl.col("seed_literature").first(),
            )
        )
        per = per.join(same.group_by("qid").agg(same_formula=pl.col("product").n_unique()), on="qid", how="left")
        parts.append(per.join(t, on="qid", how="left"))
        print(f"{min(s + BATCH, bags.height)}/{bags.height} bags, {r.height} routes, {smiles.height} same-formula "
              f"products, {near.height} same-skeleton", flush=True)
    reach = pl.concat(parts)
    res = (
        bags.join(reach, on="qid", how="left")
        .with_columns(pl.col("reached").fill_null(False), pl.col("generated", "routes", "same_formula").fill_null(0),
                      reached_metric=pl.col("truth_routes").is_not_null())
        .join(pl.read_parquet(trace).select(pl.col("qid").cast(pl.Int64).alias("local"), pl.exclude("qid")), on="local",
              how="left")
    )
    res.write_parquet(out)
    with pl.Config(tbl_rows=60, tbl_cols=12):
        print(res.group_by("pool").agg(pl.len(), pl.col("reached", "reached_metric", "in_v2g_pool").mean(),
                                       pl.col("generated", "same_formula").median()).sort("pool"))
        print(res.group_by("pool", "bench", "in_v2g_pool", "reached_metric").len().sort(
            "pool", "bench", "in_v2g_pool", "reached_metric"))
        print("roster is_truth without the served rule:", int((res["reached"] & ~res["reached_metric"]).sum()))
    print("bags with no routes", int((res["routes"] == 0).sum()), "median routes", float(np.median(res["routes"])))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
