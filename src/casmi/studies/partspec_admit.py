"""Measured-part recombinations (`casmi.generate.partspec`) on the eval: rows for W1's pipeline and the composed
cosine as a feature of served rows.

Work directory `data/tmp/partspec/admit_work/` (`--work`). The index (`partspec build`) holds no eval molecule.

    rows        each query's best `--k` recombined molecules at its target formulas' masses (the formulas of
                `casmi.studies.parts_coupling targets`), identity and truth labelled, those not in W1's guided pool
                as pool rows of the guided encoding `casmi.studies.parts_coupling rows` uses
                (`admit/new_rows.parquet`, for `scripts/parts_coupling/admit.py --work`), and every generated
                (qid, ik14) with its part-spectrum columns (`generated.parquet`)
    feature     `partspec` of W1's stage-2 shortlist rows (`PartSpectra.score_smiles`) -> `shortlist_partspec.parquet`
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import cached_values
from casmi.chem import formula_mass, morgan_fingerprints, parse_formula, tanimoto
from casmi.eval.candidates import label_truth
from casmi.generate import partspec as ps
from casmi.generate import pipeline
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.studies.parts_coupling import QUERIES, E, eval_truths, reference_fps

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data/tmp/partspec/admit_work"
TARGETS = ROOT / "data/tmp/parts_20261109/targets.parquet"
SHORTLIST = E / "shortlist_v3_frag_nosid_f.parquet"
KEYS = ["qid", "ik14"]
PART_COLUMNS = ["partspec", "bound", "n_pairs", "n_cuts", "part_rank"]


def rows(a) -> None:
    out_dir = a.work / "admit"
    out_dir.mkdir(parents=True, exist_ok=True)
    index, store = ps.PartSpectra.load(a.index), SpectrumStore()
    targets = pl.read_parquet(TARGETS).select("qid", masses=pl.col("formulas").map_elements(
        lambda fs: sorted({formula_mass(parse_formula(f)) for f in fs}), return_dtype=pl.List(pl.Float64)))
    queries = read_queries(QUERIES).join(targets, on="qid", how="left")
    t0 = time.perf_counter()
    gen = ps.candidate_rows(index, queries, store, a.k, a.ppm, a.workers).with_columns(pl.col("qid").cast(pl.UInt32))
    print(f"{gen.height} molecules for {gen['qid'].n_unique()} queries, {time.perf_counter() - t0:.0f} s", flush=True)
    ident = cached_values(pipeline.IDENTITY_CACHE, gen["smiles"].unique().to_list(), pipeline._identities,
                          {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, a.workers, chunk=256)
    gen = (gen.with_columns(part_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid"))
           .join(ident, on="smiles").drop_nulls("ik14").sort("qid", "part_rank").unique(KEYS, keep="first", maintain_order=True))
    truth = eval_truths().select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                                 pl.col("smiles").alias("true_smiles"))
    gen = gen.with_columns(label_truth(gen, truth, a.workers))
    pool = pl.scan_parquet(E / "pool.parquet")
    inpool = (pool.select(*KEYS, pl.col("is_true").alias("is_true_pool"))
              .join(gen.lazy().select(KEYS), on=KEYS, how="semi").collect())
    gen = gen.join(inpool.select(*KEYS, in_pool=pl.lit(True)), on=KEYS, how="left").with_columns(pl.col("in_pool").fill_null(False))
    gen.select(*KEYS, "smiles", "is_true", "in_pool", *PART_COLUMNS).write_parquet(a.work / "generated.parquet")

    qmass = pool.group_by("qid").agg(pl.col("query_mass").first()).collect()
    new = gen.filter(~pl.col("in_pool")).join(qmass, on="qid").sort(KEYS)
    ppm = (new["mono"] - new["query_mass"]) / new["query_mass"] * 1e6
    new = new.filter(ppm.abs() <= 10)  # the pool's mass window; a wrong target formula can fall outside it
    rq, rfp = reference_fps(new["qid"].unique().sort().to_list(), 5, a.workers)
    fp = morgan_fingerprints(new["smiles"].to_list(), a.workers)
    nq = new["qid"].to_numpy()
    sim = np.zeros(new.height, np.float32)
    for q in np.unique(nq):
        m, r = nq == q, rq == q
        if r.any():
            sim[m] = tanimoto(fp[m], rfp[r]).max(1)
    schema = pl.read_parquet_schema(E / "pool.parquet")
    fill = {"in_pubchem": False, "in_coconut": False, "in_lotus": False, "in_library": False, "pc_n_cids": 0,
            "pc_literature": 0.0, "pc_patents": 0.0, "pc_synonyms": 0, "pc_sids": 0, "n_routes": 0,
            "generated": False, "guided": True, "guided_seed_literature": 0.0}
    out = new.select(*KEYS, "smiles", "formula", "mono", "is_true", "query_mass",
                     pl.col("n_cuts").alias("guided_routes")).with_columns(guided_sim=pl.Series(sim))
    out = out.with_columns(*(pl.lit(fill.get(c), dtype=dt).alias(c) for c, dt in schema.items() if c not in out.columns)
                           ).select([pl.col(c).cast(dt) for c, dt in schema.items()])
    out.write_parquet(out_dir / "new_rows.parquet")
    q = eval_truths()
    per = (gen.group_by("qid").agg(pl.len().alias("rows"), (~pl.col("in_pool")).sum().alias("new_rows"),
                                   pl.col("is_true").any().alias("truth"),
                                   (pl.col("is_true") & ~pl.col("in_pool")).any().alias("new_truth"),
                                   pl.col("part_rank").filter("is_true").min().alias("truth_rank"))
           .join(q.select("qid", "pool", "cls"), on="qid", how="right"))
    summary = {
        "generated": gen.height, "already_in_pool": inpool.height, "already_in_pool_true": int(inpool["is_true_pool"].sum()),
        "label_disagreement_in_pool": int(gen.join(inpool, on=KEYS).filter(pl.col("is_true") != pl.col("is_true_pool")).height),
        "new_rows": out.height, "new_true_rows": int(out["is_true"].sum()),
        "cells": per.group_by("pool", "cls").agg(
            pl.len().alias("n"), pl.col("rows").is_not_null().mean().alias("with_rows"),
            pl.col("truth").fill_null(False).mean().alias("truth"), pl.col("new_truth").fill_null(False).mean().alias("new_truth"),
            (pl.col("truth_rank") <= 25).fill_null(False).mean().alias("truth_top25"),
            (pl.col("truth_rank") <= 1).fill_null(False).mean().alias("truth_top1"),
            pl.col("new_rows").fill_null(0).mean().alias("mean_new_rows")).sort("pool", "cls").to_dicts()}
    (out_dir / "rows.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


_SHARED: tuple[ps.PartSpectra, SpectrumStore] | None = None


def _feature_one(task: tuple[int, int, list[int], list[str]]) -> tuple[int, np.ndarray]:
    index, store = _SHARED
    qid, mol_id, spectra, smiles = task
    query = ps.Query.of(store, spectra)
    if not query.dense:
        return qid, np.full(len(smiles), np.nan, np.float32)
    return qid, index.score_smiles(query, smiles, index.withheld([mol_id]))


def _share(index: Path) -> None:
    global _SHARED
    _SHARED = (ps.PartSpectra.load(index), SpectrumStore())


def feature(a) -> None:
    rows = pl.read_parquet(SHORTLIST, columns=[*KEYS, "smiles"]).sort(KEYS)
    per = rows.group_by("qid", maintain_order=True).agg("ik14", "smiles")
    queries = read_queries(QUERIES).join(per, on="qid").sort("qid")
    tasks = list(zip(queries["qid"], queries["mol_id"], queries["spectra"].to_list(), queries["smiles_right"].to_list(), strict=True))
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(a.workers, _share, (a.index,)) as pool:
        scores = dict(pool.imap_unordered(_feature_one, tasks, chunksize=2))
    out = rows.select(KEYS).with_columns(partspec=pl.Series(np.concatenate([scores[q] for q in queries["qid"]]), dtype=pl.Float32))
    out.write_parquet(a.work / "shortlist_partspec.parquet")
    print(f"{out.height} rows, {int((out['partspec'].is_not_nan() & (out['partspec'] > 0)).sum())} with an indexed cut, "
          f"{int(out['partspec'].is_nan().sum())} of queries without an {ps.ADDUCT} spectrum, {time.perf_counter() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("rows", "feature"))
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--index", type=Path, default=ROOT / "data/tmp/partspec/index")
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--ppm", type=float, default=1.0, help="a pair's mass against a target formula's")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    {"rows": rows, "feature": feature}[a.step](a)


if __name__ == "__main__":
    main()
