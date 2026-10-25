"""Test-time prediction: candidates for the competition test queries, ranked and written as a submission.

The test spectra are first converted by `casmi.data.test_set`. Candidate retrieval is the eval's
(`casmi.eval.candidates.build_candidates`), with the whole training library as reference.

Modes:

* `ranker`: the two-stage pipeline. Stage 1: retrieved candidates plus generated class-3 analogs
  (`casmi.generate.pipeline`), scored by the inverse model, library matches and spectral analogs
  (`casmi.analogs`), and ranked by the saved fold boosters of `casmi.rank`. Stage 2, when a forward model
  is present (`--forward`): each query's stage-1 top `--top` scored by the forward model
  (`casmi.forward.score`), ranked again by the stage-2 boosters (`casmi.rank --rerank`), and placed
  above the rest.
* `prior`: database popularity only (`casmi.eval.report.prior_score`), a leaderboard calibration probe. Its
  score measures how well studied the hidden test's class-2 structures are, which sets the eval's
  obscurity weight (`casmi.eval.report`).
* `np-prior`: COCONUT/LOTUS members first, each group by popularity, a probe of how many hidden class-1/2
  structures are natural-product database members. Every eval C2 truth is one (the `pub` pool is drawn
  from them), the ranker relies on it (`np_likeness`, `in_coconut`), and the `prior` probe cannot see it.
* `np-last`: the reverse, members last. Its score comes from truths outside both databases; a popular
  one scores about 0.74 in class 1 and 0.08 in class 2, so with the other two probes it separates
  popular from unpopular non-members and places them by class (`NON_NP_SHARE` in `casmi.eval.report`).

`--gate-library T` leaves queries whose best library spectral similarity is >= T (likely class 1)
without an answer, so the probe's score comes from classes 2 and 3 only.

    uv run python -m casmi.submit --mode ranker --out data/submissions/ranker.csv
    uv run python -m casmi.submit --mode prior --gate-library 0.7 --out data/submissions/prior_gated.csv
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.analogs import analog_features, build_index, search_analogs
from casmi.eval.candidates import build_candidates, dedupe_tautomers, library_structures, query_masses
from casmi.eval.library import library_features
from casmi.eval.pool import merge_generated
from casmi.eval.report import prior_score
from casmi.generate.pipeline import generate
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.rank import above_shortlist, named_scores, predict, shortlist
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


def inverse_models(specs: list[str] | None) -> dict[str | None, Path]:
    """Inverse checkpoints by ensemble name (`casmi.rank.named_scores`) from `name=path` or `path` (unnamed)
    specs; by default `data/models/inverse.pt` (unnamed) and every `data/models/inverse_<name>.pt`."""
    if specs is None:
        models = ROOT / "data/models"
        return {None: models / "inverse.pt"} | {p.stem.removeprefix("inverse_"): p for p in sorted(models.glob("inverse_*.pt"))}
    models = {}
    for specification in specs:
        label, separator, path = specification.rpartition("=")
        name = label if separator else None
        if not path or (name is not None and (not name or "/" in name or "\\" in name or name in {".", ".."})):
            raise ValueError(f"invalid inverse specification {specification!r}: use path or label=path without label separators")
        if name in models:
            raise ValueError(f"duplicate inverse ensemble name: {name or 'primary'}")
        models[name] = Path(path)
    return models


def ranker_scores(queries: pl.DataFrame, qstore: SpectrumStore, cands: pl.DataFrame, inverse: dict[str | None, Path],
                  unseen_lib: str, ranker: Path, work: Path, workers: int, ppm: float) -> pl.DataFrame:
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
    invs = []
    for name, ckpt in inverse.items():
        model, cfg = load_inverse(ckpt, device, unseen_lib)
        invs.append(named_scores(score_candidates(model, cfg, pool.select("qid", "ik14", "smiles", "formula"), queries,
                                                  qstore, device, workers=workers), name))
        del model
        torch.cuda.empty_cache()
        done(f"inverse scores ({name or 'primary'}: {ckpt.name})")

    corpus = SpectrumStore()
    everything = np.ones(len(corpus), bool)
    lib = library_features(pool.filter(pl.col("in_library")).select("qid", "ik14", "lib_mol_id"), queries, qstore, corpus,
                           everything)
    done("library features")
    index = build_index(corpus, everything, work / "analog_index", workers)
    analogs = search_analogs(queries.select("qid", "spectra"), qstore, index, workers)
    mol_smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    ana = analog_features(pool.select("qid", "ik14", "smiles"), analogs, mol_smiles.cast({"mol_id": pl.Int64}), workers)
    done("analog features")

    for scores in (*invs, lib, ana):
        pool = pool.join(scores, on=["qid", "ik14"], how="left")
    pool = pool.sort("qid", "ik14").with_columns(pl.Series("score", predict(ranker, pool)))
    done("ranked")
    return pool


def rerank(pool: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, forward: Path, ranker: Path, top: int,
           workers: int) -> pl.DataFrame:
    """`pool` (sorted by qid, ik14, with the stage-1 `score`) with stage 2's score on each query's top `top`,
    above the rest (`casmi.rank.above_shortlist`)."""
    from casmi.forward.score import forward_scores

    t0 = time.time()
    short = pool.select(shortlist(top, "score"))["score"].to_numpy()
    sub = pool.filter(pl.Series(short))
    fwd = forward_scores(forward, sub.select("qid", "ik14", "smiles"), dict(queries.select("qid", "spectra").iter_rows()),
                         qstore, workers)
    sub = sub.join(fwd, on=["qid", "ik14"], how="left", maintain_order="left")
    print(f"[{time.time() - t0:7.0f}s] forward scores: {sub.height} candidates, {fwd['fwd_ll'].is_nan().sum()} unscored",
          flush=True)
    score = above_shortlist(pool["score"].to_numpy(), short, predict(ranker, sub))
    print(f"[{time.time() - t0:7.0f}s] reranked", flush=True)
    return pool.with_columns(pl.Series("score", score))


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
    for frame, column, label in ((order, "molecule_id", "sample"), (queries, "molecule_id", "queries"),
                                 (queries, "qid", "queries"), (answers, "qid", "answers")):
        if frame[column].null_count() or frame[column].n_unique() != frame.height:
            raise ValueError(f"{label}.{column} must be unique and non-null")
    # Test preparation intentionally omits molecules without readable spectra; those receive FALLBACK.
    if set(queries["molecule_id"]) - set(order["molecule_id"]):
        raise ValueError("queries contain molecule IDs absent from the sample")
    if set(answers["qid"]) - set(queries["qid"]):
        raise ValueError("answers contain unknown query IDs")
    sub = (order.join(queries.select("qid", "molecule_id"), on="molecule_id", how="left",
                      maintain_order="left", validate="1:1")
           .join(answers.select("qid", "smiles"), on="qid", how="left", maintain_order="left", validate="1:1")
           .select("molecule_id", pl.when(pl.col("smiles").list.len() > 0)
                   .then(pl.col("smiles").list.join(";")).otherwise(pl.lit(FALLBACK)).alias("smiles")))
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            sub.write_csv(stream)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(out)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f"wrote {out}: {sub.height} rows, {(sub['smiles'] == FALLBACK).sum()} without an answer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ranker", "prior", "np-prior", "np-last"], required=True)
    ap.add_argument("--test", type=Path, default=ROOT / "data/test", help="output of casmi.data.test_set")
    ap.add_argument("--sample", type=Path, default=ROOT / "data/raw/competition/sample_submission.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--gate-library", type=float, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--inverse", nargs="+", default=None,
                    help="inverse checkpoints as path (primary) or name=path (an ensemble's further models); "
                         "default: data/models/inverse.pt and every data/models/inverse_<name>.pt")
    ap.add_argument("--unseen-lib", default="unknown",
                    help="inverse model: library to condition the test spectra as (they come from no training library)")
    ap.add_argument("--ranker", type=Path, default=ROOT / "data/models/ranker")
    ap.add_argument("--forward", type=Path, default=ROOT / "data/models/forward.pt",
                    help="forward checkpoint; stage 2 runs when it exists")
    ap.add_argument("--ranker-s2", type=Path, default=ROOT / "data/models/ranker_s2", help="stage-2 fold boosters")
    ap.add_argument("--top", type=int, default=500, help="stage-2 shortlist size per query (as trained)")
    ap.add_argument("--work", type=Path, default=ROOT / "data/test/work", help="intermediate files")
    args = ap.parse_args()

    if args.mode == "ranker":
        assert not args.forward.exists() or sorted(args.ranker_s2.glob("fold*.txt")), f"no stage-2 boosters in {args.ranker_s2}"
        from casmi.cuda_graph import use_expandable_segments

        use_expandable_segments()
    queries = read_queries(args.test / "queries.parquet")
    qstore = SpectrumStore(args.test / "spectra_store")
    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    cands = build_candidates(masses, library_structures(), args.ppm)
    print(f"candidates: {cands.height} rows for {cands['qid'].n_unique()} of {queries.height} queries")
    if args.mode == "ranker":
        cands = ranker_scores(queries, qstore, cands, inverse_models(args.inverse), args.unseen_lib, args.ranker, args.work, args.workers, args.ppm)
        if args.forward.exists():
            cands = rerank(cands, queries, qstore, args.forward, args.ranker_s2, args.top, args.workers)
        else:
            print(f"no forward model at {args.forward}: stage 1 only", flush=True)
    elif args.mode == "prior":
        cands = cands.with_columns(prior_score().alias("score"))
    else:
        member = (pl.col("in_coconut") | pl.col("in_lotus")).cast(pl.Float64)
        sign = 1 if args.mode == "np-prior" else -1
        cands = cands.with_columns((sign * 100 * member + prior_score()).alias("score"))
    if args.gate_library is not None:
        lib = best_library_similarity(cands, queries, qstore, SpectrumStore())
        gated = lib.filter(pl.col("lib_best") >= args.gate_library)["qid"]
        print(f"library gate {args.gate_library}: {gated.len()} queries left unanswered")
        cands = cands.filter(~pl.col("qid").is_in(gated.implode()))
    write_submission(top_answers(cands, "score", args.workers), queries, args.sample, args.out)


if __name__ == "__main__":
    main()
