"""Reach ceiling: which proposal source puts a catalogue-absent truth within k samples or k structural edits.

A proposal source is a ranked list of structures per query (`Seeds`: qid, source, rank, smiles). For each source and
each truth the read records the best (lowest) rank at which the truth is

- `direct`: the seed itself (same ik14),
- `edit1`: one product of one edit of the seed (`casmi.generate.edits.EDITS`: attach/detach of 14 groups, 4 redox
  moves, 6 positional moves),
- `edit2`: two edits away, read as N1(seed) ∩ N1(truth). The edit set is closed under inversion (attach/detach of
  one group, the redox pairs, moves are their own inverse), so a shared product is a two-step path seed -> x ->
  truth up to the applicability of the reverse step (a detach needs the exact group; an attach needs a free H).

Matching is by standard ik14 (the shared identity cache's key); every one-edit hit is re-checked against the
competition metric key. A one-edit hit by detach from a seed that contains the truth is flagged `derivative`: a
genuinely novel compound has no catalogued or measured derivative (`casmi.generate.pipeline.c3_seed_exclusions`).

Products and identities go through the shared caches (`pipeline.EDIT_CACHE`, `pipeline.IDENTITY_CACHE`), so a seed is edited once
ever. Queries are processed in blocks so the exploded products never sit in memory whole.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.cache import cached_values
from casmi.chem import metric_key
from casmi.generate import pipeline
from casmi.generate.edits import EDITS
from casmi.generate.pipeline import _identities, _products

SEEDS_SCHEMA = {"qid": pl.UInt32, "source": pl.String, "rank": pl.UInt32, "smiles": pl.String}
EDIT_NAMES = pl.DataFrame({"edit": np.arange(len(EDITS), dtype=np.int64), "edit_name": [e.name for e in EDITS]})


@dataclass(frozen=True)
class Truths:
    """One row per query: qid, smiles, key (metric key), ik14, plus any stratum columns."""

    frame: pl.DataFrame


def ik14s(smiles: list[str], workers: int) -> pl.DataFrame:
    """(smiles, ik14) through the shared identity cache."""
    ident = cached_values(pipeline.IDENTITY_CACHE, smiles, _identities,
                          {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers, chunk=256)
    return ident.select("smiles", "ik14")


def neighbours(smiles: list[str], workers: int) -> pl.DataFrame:
    """(smiles, edit, ik14) for every product of every edit of each structure, through the shared caches."""
    seeds = pl.DataFrame({"smiles": smiles}).unique()
    tasks = seeds.join(EDIT_NAMES.select("edit"), how="cross").with_columns(
        task=pl.concat_str(pl.col("edit").cast(pl.String), "smiles", separator="\t"))
    done = cached_values(pipeline.EDIT_CACHE, tasks["task"].to_list(), _products, {"products": pl.List(pl.String)}, workers,
                         chunk=64, key="task")
    prods = (tasks.join(done, on="task").select("smiles", "edit", product="products")
             .explode("product", empty_as_null=True).drop_nulls("product"))
    ident = ik14s(prods["product"].unique().to_list(), workers).rename({"smiles": "product"})
    return (prods.join(ident, on="product").drop_nulls("ik14")
            .select("smiles", "edit", "ik14", "product").unique(["smiles", "edit", "ik14"]))


def _contains_truth(pairs: list[tuple[str, str]]) -> list[bool]:
    RDLogger.DisableLog("rdApp.*")
    out = []
    for seed, truth in pairs:
        s, t = Chem.MolFromSmiles(seed), Chem.MolFromSmiles(truth)
        out.append(bool(s is not None and t is not None and s.HasSubstructMatch(t)))
    return out


def _metric_keys(smiles: list[str]) -> list[str | None]:
    RDLogger.DisableLog("rdApp.*")
    return [metric_key(s) for s in smiles]


def block_reach(seeds: pl.DataFrame, truths: pl.DataFrame, edit_k: dict[str, int], workers: int) -> pl.DataFrame:
    """Per (qid, source): best rank for direct, one-edit and two-edit reach, with the one-edit hit's edit and
    product. Every seed counts for direct reach; a source's seeds up to rank `edit_k[source]` are edited.
    `truths` (qid, smiles, ik14) covers the block's queries."""
    seed_ik = ik14s(seeds["smiles"].unique().to_list(), workers)
    s = seeds.join(seed_ik, on="smiles", how="left").join(truths.select("qid", t_ik="ik14"), on="qid")
    direct = (s.filter(pl.col("ik14") == pl.col("t_ik")).group_by("qid", "source").agg(direct=pl.col("rank").min()))

    limit = pl.col("source").replace_strict(edit_k, default=0, return_dtype=pl.UInt32)
    edited = s.filter(pl.col("rank") <= limit)
    prods = neighbours(edited["smiles"].unique().to_list(), workers)
    tn = neighbours(truths["smiles"].to_list(), workers)
    tn = truths.select("qid", "smiles").join(tn, on="smiles").select("qid", "ik14").unique()
    e = edited.select("qid", "source", "rank", "smiles", "t_ik").join(prods, on="smiles")
    one = (e.filter(pl.col("ik14") == pl.col("t_ik")).sort("rank", "edit")
           .group_by("qid", "source", maintain_order=True)
           .agg(edit1=pl.col("rank").first(), edit1_edit=pl.col("edit").first(),
                edit1_seed=pl.col("smiles").first(), edit1_product=pl.col("product").first()))
    two = (e.select("qid", "source", "rank", "ik14").join(tn, on=["qid", "ik14"])
           .group_by("qid", "source").agg(edit2=pl.col("rank").min()))
    out = (direct.join(one, on=["qid", "source"], how="full", coalesce=True)
           .join(two, on=["qid", "source"], how="full", coalesce=True))
    return out


def reach(seeds: pl.DataFrame, truths: Truths, edit_k: dict[str, int], workers: int, block: int = 128) -> pl.DataFrame:
    """`block_reach` over all queries, then the metric-key re-check and the derivative flag on one-edit hits."""
    t = truths.frame
    qids = t["qid"].unique().sort().to_numpy()
    parts = []
    for i in range(0, len(qids), block):
        q = pl.Series(qids[i:i + block])
        sb = seeds.filter(pl.col("qid").is_in(q.implode()))
        if sb.height:
            parts.append(block_reach(sb, t.filter(pl.col("qid").is_in(q.implode())), edit_k, workers))
        print(f"reach: {min(i + block, len(qids))}/{len(qids)} queries", flush=True)
    out = pl.concat(parts, how="diagonal_relaxed")
    hits = out.filter(pl.col("edit1").is_not_null()).join(t.select("qid", truth="smiles", key="key"), on="qid")
    with mp.get_context("forkserver").Pool(workers) as pool:
        prods = hits["edit1_product"].to_list()
        keys = [k for part in pool.map(_metric_keys, [prods[i:i + 64] for i in range(0, len(prods), 64)])
                for k in part]
        pairs = list(zip(hits["edit1_seed"].to_list(), hits["truth"].to_list(), strict=True))
        contains = [c for part in pool.map(_contains_truth, [pairs[i:i + 64] for i in range(0, len(pairs), 64)])
                    for c in part]
    kinds = np.array([e.kind for e in EDITS])
    flags = hits.select("qid", "source").with_columns(
        edit1_key_ok=pl.Series(keys, dtype=pl.String) == hits["key"],
        derivative=pl.Series(contains) & pl.Series(kinds[hits["edit1_edit"].to_numpy()] == "detach"))
    return (out.join(flags, on=["qid", "source"], how="left")
            .join(EDIT_NAMES.rename({"edit": "edit1_edit", "edit_name": "edit1_name"}), on="edit1_edit", how="left"))
