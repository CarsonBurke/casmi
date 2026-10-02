"""Test-time prediction: candidates for the competition test queries, ranked and written as a submission.

The test spectra are first converted by `casmi.data.test_set`. Candidate retrieval is the eval's
(`casmi.eval.candidates.build_candidates`), with the whole training library as reference.

Modes:

* `prior`: database popularity only (`casmi.rank.prior_score`), a leaderboard calibration probe. Its
  score measures how well studied the hidden test's class-2 structures are, which sets the eval's
  C2 obscurity weight (`casmi.eval.report`).

`--gate-library T` leaves queries whose best library spectral similarity is >= T (likely class 1)
without an answer, so the probe's score comes from classes 2 and 3 only.

    uv run python -m casmi.submit --mode prior --gate-library 0.7 --out data/submissions/prior_gated.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.candidates import build_candidates, dedupe_tautomers, library_structures, query_masses
from casmi.eval.library import library_features
from casmi.metric import MAX_RANK
from casmi.rank import prior_score
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
FALLBACK = "CCO"  # an answer for queries without candidates; scores nothing


def best_library_similarity(cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore,
                            lstore: SpectrumStore) -> pl.DataFrame:
    """(qid, lib_best): best entropy similarity of any query spectrum to a library spectrum of any
    candidate structure (all within the mass window); 0 without library candidates."""
    none = np.empty(0, np.int64)
    lib = library_features(cands.filter(pl.col("in_library")), queries, qstore, lstore, none, none)
    best = lib.group_by("qid").agg(pl.col("lib_sim_max").max().alias("lib_best"))
    return queries.select("qid").join(best, on="qid", how="left").with_columns(pl.col("lib_best").fill_null(0.0))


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
    ap.add_argument("--mode", choices=["prior"], required=True)
    ap.add_argument("--test", type=Path, default=ROOT / "data/test", help="output of casmi.data.test_set")
    ap.add_argument("--sample", type=Path, default=ROOT / "data/raw/competition/sample_submission.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--gate-library", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    queries = pl.read_parquet(args.test / "queries.parquet").with_row_index("qid")
    qstore = SpectrumStore(args.test / "spectra_store")
    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    cands = build_candidates(masses, library_structures(), args.ppm)
    print(f"candidates: {cands.height} rows for {cands['qid'].n_unique()} of {queries.height} queries")
    cands = cands.with_columns(prior_score().alias("score"))
    if args.gate_library is not None:
        lib = best_library_similarity(cands, queries, qstore, SpectrumStore())
        gated = lib.filter(pl.col("lib_best") >= args.gate_library)["qid"]
        print(f"library gate {args.gate_library}: {gated.len()} queries left unanswered")
        cands = cands.filter(~pl.col("qid").is_in(gated.implode()))
    write_submission(top_answers(cands, "score", args.workers), queries, args.sample, args.out)


if __name__ == "__main__":
    main()
