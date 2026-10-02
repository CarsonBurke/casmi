"""Test-time prediction: candidates for the competition test queries, ranked and written as a submission.

The test spectra are first converted by `casmi.data.test_set`. Candidate retrieval is the eval's
(`casmi.eval.candidates.build_candidates`), with the whole training library as reference.

Modes:

* `ranker`: the stage-1 pipeline. Retrieved candidates plus generated class-3 analogs
  (`casmi.generate.pipeline`), scored by the inverse model, library matches and spectral analogs
  (`casmi.analogs`), and ranked by the saved fold boosters of `casmi.rank`.
* `prior`: database popularity only (`casmi.eval.report.prior_score`), a leaderboard calibration probe. Its
  score measures how well studied the hidden test's class-2 structures are, which sets the eval's
  C2 obscurity weight (`casmi.eval.report`).

`--gate-library T` leaves queries whose best library spectral similarity is >= T (likely class 1)
without an answer, so the probe's score comes from classes 2 and 3 only.

    uv run python -m casmi.submit --mode ranker --out data/submissions/ranker.csv
    uv run python -m casmi.submit --mode prior --gate-library 0.7 --out data/submissions/prior_gated.csv
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.analogs import analog_features, build_index, index_ready, search_analogs
from casmi.eval.candidates import build_candidates, dedupe_tautomers, library_structures, query_masses
from casmi.eval.library import library_features
from casmi.eval.pool import merge_generated
from casmi.eval.report import prior_score
from casmi.generate.pipeline import generate
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.rank import predict
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
FALLBACK = "CCO"  # an answer for queries without candidates; scores nothing


def best_library_similarity(cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore,
                            lstore: SpectrumStore) -> pl.DataFrame:
    """(qid, lib_best): best entropy similarity of any query spectrum to a library spectrum of any
    candidate structure (all within the mass window); 0 without library candidates."""
    lib = library_features(cands.filter(pl.col("in_library")), queries, qstore, lstore, np.ones(len(lstore), bool))
    best = lib.group_by("qid").agg(pl.col("lib_sim_max").max().alias("lib_best"))
    return queries.select("qid").join(best, on="qid", how="left").with_columns(pl.col("lib_best").fill_null(0.0))


def ranker_scores(queries: pl.DataFrame, qstore: SpectrumStore, cands: pl.DataFrame, inverse_ckpt: Path,
                  ranker: Path, work: Path, workers: int, ppm: float) -> pl.DataFrame:
    """The candidate pool with every stage-1 evidence column and the ranker's `score`."""
    import torch

    from casmi.inverse.score import load_inverse, score_candidates

    t0 = time.time()

    def done(stage: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {stage}", flush=True)

    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    gen = generate(masses, ppm, workers)
    pool = merge_generated(cands.with_columns(is_true=pl.lit(False)), gen, None, workers)
    done(f"pool: {pool.height} rows ({pool['generated'].sum()} generated)")

    device = torch.device("cuda")
    model, cfg = load_inverse(inverse_ckpt, device)
    inv = score_candidates(model, cfg, pool.select("qid", "ik14", "smiles"), queries, qstore, work / "pool_fp", device)
    del model
    done("inverse scores")

    corpus = SpectrumStore()
    everything = np.ones(len(corpus), bool)
    lib = library_features(pool.filter(pl.col("in_library")).select("qid", "ik14", "lib_mol_id"), queries, qstore, corpus,
                           everything)
    done("library features")
    index = work / "analog_index"
    if not index_ready(index, everything):
        build_index(corpus, everything, index, workers)
    analogs = search_analogs(queries.select("qid", "spectra"), qstore, index, workers)
    mol_smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    ana = analog_features(pool.select("qid", "ik14", "smiles"), analogs, mol_smiles.cast({"mol_id": pl.Int64}), workers)
    done("analog features")

    for scores in (inv, lib, ana):
        pool = pool.join(scores, on=["qid", "ik14"], how="left")
    pool = pool.sort("qid", "ik14").with_columns(pl.Series("score", predict(ranker, pool)))
    done("ranked")
    return pool


def top_answers(cands: pl.DataFrame, score: str, workers: int, shortlist: int = 4 * MAX_RANK) -> pl.DataFrame:
    """(qid, smiles list): the best MAX_RANK distinct metric keys per query, best first.

    Ties are broken by ik14 so the output is deterministic."""
    short = (cands.sort("qid", score, "ik14", descending=[False, True, False], nulls_last=True)
             .group_by("qid", maintain_order=True).head(shortlist))
    ranked = dedupe_tautomers(short, score, workers)
    return ranked.group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK))


def write_submission(answers: pl.DataFrame, queries: pl.DataFrame, sample: Path, out: Path) -> None:
    """Rows in `sample`'s order; `answers` has qid and a smiles list, `queries` qid and molecule_id."""
    order = pl.read_csv(sample, columns=["molecule_id"])
    sub = (order.join(queries.select("qid", "molecule_id"), on="molecule_id", how="left")
           .join(answers, on="qid", how="left")
           .select("molecule_id", pl.col("smiles").list.join(";").fill_null(FALLBACK)))
    assert sub.height == order.height
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(out)
    print(f"wrote {out}: {sub.height} rows, {(sub['smiles'] == FALLBACK).sum()} without an answer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ranker", "prior"], required=True)
    ap.add_argument("--test", type=Path, default=ROOT / "data/test", help="output of casmi.data.test_set")
    ap.add_argument("--sample", type=Path, default=ROOT / "data/raw/competition/sample_submission.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--gate-library", type=float, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--inverse", type=Path, default=ROOT / "data/models/inverse.pt")
    ap.add_argument("--ranker", type=Path, default=ROOT / "data/models/ranker_stage1")
    ap.add_argument("--work", type=Path, default=ROOT / "data/test/work", help="intermediate files")
    args = ap.parse_args()

    queries = read_queries(args.test / "queries.parquet")
    qstore = SpectrumStore(args.test / "spectra_store")
    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    cands = build_candidates(masses, library_structures(), args.ppm)
    print(f"candidates: {cands.height} rows for {cands['qid'].n_unique()} of {queries.height} queries")
    if args.mode == "ranker":
        cands = ranker_scores(queries, qstore, cands, args.inverse, args.ranker, args.work, args.workers, args.ppm)
    else:
        cands = cands.with_columns(prior_score().alias("score"))
    if args.gate_library is not None:
        lib = best_library_similarity(cands, queries, qstore, SpectrumStore())
        gated = lib.filter(pl.col("lib_best") >= args.gate_library)["qid"]
        print(f"library gate {args.gate_library}: {gated.len()} queries left unanswered")
        cands = cands.filter(~pl.col("qid").is_in(gated.implode()))
    write_submission(top_answers(cands, "score", args.workers), queries, args.sample, args.out)


if __name__ == "__main__":
    main()
