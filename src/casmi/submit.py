"""Test-time prediction: candidates for the competition test queries, ranked and written as a submission.

The test spectra are first converted by `casmi.data.test_set`. Candidate retrieval is the eval's
(`casmi.eval.candidates.build_candidates`), with the whole reference library (`casmi.data.library`: the training
corpus plus MassBank spectra it lacks) as reference.

Modes:

* `ranker`: the two-stage pipeline. Stage 1: retrieved candidates plus generated analogs
  (`casmi.generate.pipeline`), scored by the inverse model, library matches and spectral analogs
  (`casmi.analogs`), and ranked by the saved fold boosters of `casmi.rank`. Optional `--ranker-guided`
  restores W1's guided pass, reusing evidence for existing candidates. Stage 2, when a forward model
  is present (`--forward`): each query's stage-1 top `--top` scored by the forward model
  (`casmi.forward.score`), ranked by the requested `--stage2-backend` and placed above the rest.
  New PoE releases explicitly select `poe` and carry a portable five-fold artifact. `lightgbm`
  retains the existing benchmark. `--readout` and `--envprior` supply the trained evidence a
  selected artifact requires; missing required evidence fails before inference. `--prior-shift` (a
  `casmi.prior_shift` artifact calibrated on the selected combiner's held-out scores) re-estimates the truths'
  prior over candidate patterns on all served queries at once, without labels, and ranks the shortlist by the
  adapted posterior. `--writer RUN` then fuses the writer's likelihood into the final ranking's shortlist, one
  formula group at a time (`casmi.aligned.serve`), with `--writer-weight`.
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
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import polars as pl

from casmi import compile_cache
from casmi.analogs import analog_features, build_index, search_analogs
from casmi.data import curated
from casmi.data.library import reference_store, reference_structures
from casmi.eval.candidates import (
    build_candidates,
    dedupe_tautomers,
    drawing_variants,
    library_structures,
    query_masses,
)
from casmi.eval.extend import extend
from casmi.eval.library import library_features
from casmi.eval.pool import merge_generated, merge_guided
from casmi.eval.report import prior_score
from casmi.exclusions import Exclusions
from casmi.generate.pipeline import generate
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.rank import above_shortlist, aligned, named_scores, predict, shortlist
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
FALLBACK = "CCO"  # an answer for queries without candidates; scores nothing


def best_library_similarity(cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore,
                            lstore: SpectrumStore, exclusions: Exclusions | None = None) -> pl.DataFrame:
    """(qid, lib_best): best entropy similarity of any query spectrum to a library spectrum of any
    candidate structure (all within the mass window); 0 without library candidates. `cands` must have been
    retrieved under `exclusions`, whose withheld spectra are never matched."""
    lib = library_features(cands.filter(pl.col("in_library")), queries, qstore, lstore, np.ones(len(lstore), bool),
                           None if exclusions is None else exclusions.spectra)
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


def stage1_evidence(pool: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore,
                    inverse: dict[str | None, Path], unseen_lib: str, work: Path, workers: int,
                    done: Callable[[str], None], analogs: pl.DataFrame | None = None,
                    exclusions: Exclusions | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score candidate-local evidence; reuse the same analog search for guided additions. With `exclusions`,
    a query's withheld library spectra and structures are neither library matches nor analogs."""
    import torch

    from casmi.inverse.score import load_inverse, score_candidates

    device = torch.device("cuda")
    invs = []
    for name, ckpt in inverse.items():
        model, cfg = load_inverse(ckpt, device, unseen_lib)
        invs.append(named_scores(score_candidates(model, cfg, pool.select("qid", "ik14", "smiles", "formula"), queries,
                                                  qstore, device, workers=workers), name))
        del model
        torch.cuda.empty_cache()
        done(f"inverse scores ({name or 'primary'}: {ckpt.name})")

    reference = reference_store()
    everything = np.ones(len(reference), bool)
    lib = library_features(pool.filter(pl.col("in_library")).select("qid", "ik14", "lib_mol_id"), queries, qstore,
                           reference, everything, None if exclusions is None else exclusions.spectra)
    done("library features")
    if analogs is None:
        index = build_index(reference, everything, work / "analog_index", workers)
        searched = queries.select("qid", "spectra") if exclusions is None else exclusions.analog_queries(queries)
        analogs = search_analogs(searched, qstore, index, workers, rows=True)
        work.mkdir(parents=True, exist_ok=True)
        analogs.write_parquet(work / "analogs.parquet")
    mol_smiles = reference_structures(["mol_id", "smiles"])
    ana = analog_features(pool.select("qid", "ik14", "smiles"), analogs, mol_smiles.cast({"mol_id": pl.Int64}), workers)
    done("analog features")

    evidence = pool.select("qid", "ik14")
    for scores in (*invs, lib, ana):
        evidence = evidence.join(scores, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
    return evidence, analogs


def held_out(exclusions: Exclusions | None, qid: pl.Series) -> np.ndarray | None:
    """Per row, the fold whose ensemble members never trained on its query (`Exclusions.held_out`); None for
    test queries, which every member scores."""
    return None if exclusions is None else exclusions.held_out(qid)


def poe_scores(model, sub: pl.DataFrame, folds: np.ndarray | None) -> pl.DataFrame:
    """The PoE `model`'s scores of complete candidate sets, each query by its held-out fold if it has one."""
    if folds is None:
        return model.score_candidates(sub)
    return pl.concat([model.score_candidates(sub.filter(pl.Series(folds == fold)), fold=None if fold < 0 else int(fold))
                      for fold in np.unique(folds)], how="vertical_relaxed")


def ranker_scores(queries: pl.DataFrame, qstore: SpectrumStore, cands: pl.DataFrame,
                  inverse: dict[str | None, Path], unseen_lib: str, ranker: Path, work: Path,
                  workers: int, ppm: float, *, guided_ranker: Path | None = None,
                  guided_k: int = 20, guided_refs: int = 5, exclusions: Exclusions | None = None) -> pl.DataFrame:
    """Existing LightGBM Stage 1, optionally followed by the W1 guided pass. `exclusions` withholds what each
    held-out query must not see (`casmi.exclusions`); `cands` must have been retrieved under them."""
    t0 = time.time()

    def done(stage: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {stage}", flush=True)

    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    absent = None if exclusions is None else exclusions.seed_truth(masses["qid"].dtype)
    gen = generate(masses, ppm, workers, c3_truth=absent)
    pool = merge_generated(cands.with_columns(is_true=pl.lit(False)), gen, None, workers)
    done(f"pool: {pool.height} rows ({pool['generated'].sum()} generated)")
    evidence, analogs = stage1_evidence(pool, queries, qstore, inverse, unseen_lib, work, workers, done,
                                        exclusions=exclusions)
    ranked = aligned(pool, evidence)
    threads = min(max(workers, 1), 8)
    scores = predict(ranker, ranked, held_out(exclusions, ranked["qid"]), num_threads=threads)
    ranked = ranked.with_columns(pl.Series("score", scores))
    done("ranked")
    if guided_ranker is None:
        return ranked
    from casmi.generate.guided import guided, reference_smiles

    refs = reference_smiles(ranked.lazy(), ranked.lazy(), guided_refs, "score")
    pool_masses = pool.group_by("qid").agg(pl.col("query_mass").first()).sort("qid")
    grown = merge_guided(pool, guided(pool_masses, refs, guided_k, ppm, workers, c3_truth=absent), None, workers)
    new = grown.join(pool.select("qid", "ik14"), on=["qid", "ik14"], how="anti").sort("qid", "ik14")
    if new.height:
        additional, _ = stage1_evidence(new, queries, qstore, inverse, unseen_lib, work, workers, done, analogs,
                                        exclusions=exclusions)
        evidence = extend(grown.select("qid", "ik14"), [evidence, additional])
    ranked = aligned(grown, evidence)
    done(f"guided pool: {grown.height} rows ({new.height} newly scored)")
    scores = predict(guided_ranker, ranked, held_out(exclusions, ranked["qid"]), num_threads=threads)
    return ranked.with_columns(pl.Series("score", scores))


ENV_COLUMNS = {"env_ratio", "env_np", "env_np_min", "env_seen"}
FORWARD_COLUMNS = {"fwd_ll", "fwd_explained", "fwd_readout"}
CURATED_COLUMNS = curated.COLUMNS


def stage2_model(backend: str, ranker: Path, forward: Path, readout: Path | None,
                 envprior: Path | None, *, inverse_names: Iterable[str | None] = (None,)):
    """Admit the requested backend and its required assets before neural inference."""
    if backend not in {"lightgbm", "poe"}:
        raise ValueError(f"unknown Stage-2 backend: {backend}")
    for name, path in (("readout", readout), ("envprior", envprior)):
        if path is not None and not path.is_file():
            raise ValueError(f"missing {name} asset: {path}")
    if backend == "lightgbm":
        if forward.exists() and not sorted(ranker.glob("fold*.txt")):
            raise ValueError(f"no Stage-2 LightGBM boosters in {ranker}")
        if not forward.exists() and (readout is not None or envprior is not None):
            raise ValueError("Stage-2 evidence assets require a forward checkpoint")
        return None
    from casmi.analogs import FEATURES as ANALOG_COLUMNS
    from casmi.poe import FLAGS, KINDS, LOG_COUNTS, PLAIN, load_ranker

    model = load_ranker(ranker)
    if not forward.is_file():
        raise ValueError(f"PoE Stage 2 requires its forward checkpoint: {forward}")
    required = set(model.required_columns)
    # These are the actual producers in this submission path. Study-only
    # feature artifacts need a corresponding serving producer before admission.
    inverse_columns = {"inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max"}
    inverse_evidence = {column if name is None else f"{name}.{column}"
                        for name in inverse_names for column in inverse_columns}
    supported = (set(LOG_COUNTS) | set(PLAIN) | set(FLAGS) | set(KINDS)
                 | {"qid", "ik14", "formula", "mono", "query_mass",
                    "lib_sim_max", "lib_sim_mean", "lib_frag_max"}
                 | inverse_evidence | set(ANALOG_COLUMNS) | FORWARD_COLUMNS | ENV_COLUMNS | CURATED_COLUMNS)
    unavailable = required - supported
    if unavailable:
        raise ValueError(f"PoE artifact requires unavailable candidate evidence: {sorted(unavailable)}")
    if "fwd_readout" in required and readout is None:
        raise ValueError("PoE artifact requires --readout; missing evidence cannot be substituted")
    if required & ENV_COLUMNS and envprior is None:
        raise ValueError("PoE artifact requires --envprior; missing evidence cannot be substituted")
    if required & CURATED_COLUMNS:
        from casmi.poe import file_hash

        if not curated.TABLE.is_file():
            raise ValueError(f"PoE artifact requires the curated membership table: {curated.TABLE}")
        if model.recipe.get("curated_table_sha256") != file_hash(curated.TABLE):
            raise ValueError("curated membership table differs from the one the PoE artifact was trained on")
    return model


def join_stage2_evidence(candidates: pl.DataFrame, evidence: pl.DataFrame) -> pl.DataFrame:
    """Attach a complete keyed producer output without changing candidate membership or order."""
    keys = ["qid", "ik14"]
    if evidence.select(pl.struct(keys).is_duplicated().any()).item() or evidence.select(keys).null_count().row(0) != (0, 0):
        raise ValueError("Stage-2 evidence has null or duplicate candidate keys")
    if evidence.height != candidates.height or candidates.select(keys).join(
        evidence.select(keys), on=keys, how="anti"
    ).height:
        raise ValueError("Stage-2 evidence must cover every shortlisted candidate exactly")
    columns = [c for c in evidence.columns if c not in keys]
    existing = set(columns) & set(candidates.columns)
    if existing:
        raise ValueError(f"Stage-2 producer repeats existing evidence columns: {sorted(existing)}")
    return candidates.join(evidence, on=keys, how="left", validate="1:1", maintain_order="left")


def rerank(pool: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, forward: Path, ranker: Path, top: int,
           workers: int, *, backend: str = "lightgbm", readout: Path | None = None,
           envprior: Path | None = None, work: Path | None = None, poe_ranker=None,
           exclusions: Exclusions | None = None, prior_shift=None) -> pl.DataFrame:
    """Rank a complete Stage-1 shortlist with the selected evidence combiner, above its tail. With `exclusions`,
    a query's absent structures are members of no curated database either, and an eval query is scored by the
    combiner and readout members that held it out. With `prior_shift` (`casmi.prior_shift.PriorShift`), the
    combiner's scores are adapted to the served queries' estimated prior over candidate patterns."""
    from casmi.forward.score import forward_scores

    if top < MAX_RANK or workers < 1:
        raise ValueError(f"Stage 2 requires top >= {MAX_RANK} and workers >= 1")
    if backend not in {"lightgbm", "poe"}:
        raise ValueError(f"unknown Stage-2 backend: {backend}")
    if backend == "poe" and poe_ranker is None:
        poe_ranker = stage2_model(backend, ranker, forward, readout, envprior)
    t0 = time.time()
    short = pool.select(shortlist(top, "score"))["score"].to_numpy()
    sub = pool.filter(pl.Series(short))
    if sub.is_empty():
        return pool
    if prior_shift is not None:
        # Attributes this rerank still produces: environment scores from --envprior, and unguided inference's
        # explicit guided provenance (no guided routes) below. `PriorShift.adapt` rechecks the final rows.
        coming = (ENV_COLUMNS if envprior is not None else set()) | ({"guided_routes"} if "guided" not in sub.columns
                                                                     else set())
        if absent := set(prior_shift.required_columns) - set(sub.columns) - coming:
            raise ValueError(f"prior shift requires unavailable candidate attributes: {sorted(absent)}")
    if prior_shift is not None and prior_shift.top not in (None, top):
        raise ValueError(f"prior shift was calibrated on {prior_shift.top}-candidate shortlists, not {top}")
    # Unguided inference has known, explicitly absent guided provenance. These
    # columns describe that policy; required spectral evidence is never filled.
    if "guided" not in sub.columns:
        sub = sub.with_columns(guided=pl.lit(False), guided_kind=pl.lit(None, pl.String),
                               guided_sim=pl.lit(None, pl.Float32),
                               guided_seed_literature=pl.lit(None, pl.UInt32),
                               guided_routes=pl.lit(0, pl.UInt32))
    required = set(poe_ranker.required_columns) if backend == "poe" else set()
    producible = FORWARD_COLUMNS | ENV_COLUMNS | (CURATED_COLUMNS - set(sub.columns))
    missing = required - set(sub.columns) - producible
    if missing:
        raise ValueError(f"PoE artifact requires unavailable candidate evidence: {sorted(missing)}")
    if required & ENV_COLUMNS and envprior is None:
        raise ValueError("PoE artifact requires --envprior")
    if "fwd_readout" in required and readout is None:
        raise ValueError("PoE artifact requires --readout")
    if backend == "poe":
        poe_ranker.validate_candidates(sub, pending_columns=required & producible)
    if wanted := sorted(required & producible & CURATED_COLUMNS):
        sub = join_stage2_evidence(sub, curated.flags(sub).select("qid", "ik14", *wanted))
        if exclusions is not None:
            sub = exclusions.without_absent(sub, wanted, workers)
    if envprior is not None:
        from casmi.envprior import EnvCounts, env_scores

        sub = join_stage2_evidence(sub, env_scores(sub.select("qid", "ik14", "smiles"),
                                                  EnvCounts.load(envprior), workers))
    spectra = dict(queries.select("qid", "spectra").iter_rows())
    if readout is not None:
        if work is None:
            raise ValueError("a work directory is required for forward peak/readout evidence")
        from casmi.forward.predict import forward_scores_with_peaks
        from casmi.forward.readout import readout_scores

        peaks = work / "forward_peaks"
        fwd = forward_scores_with_peaks(forward, sub.select("qid", "ik14", "smiles"), spectra,
                                        qstore, workers, peaks=peaks)
        sub = join_stage2_evidence(sub, fwd)
        sub = join_stage2_evidence(sub, readout_scores(readout, peaks, fwd, held_out=held_out(exclusions, fwd["qid"])))
    else:
        fwd = forward_scores(forward, sub.select("qid", "ik14", "smiles"), spectra, qstore, workers)
        sub = join_stage2_evidence(sub, fwd)
    print(f"[{time.time() - t0:7.0f}s] forward scores: {sub.height} candidates, {fwd['fwd_ll'].is_nan().sum()} unscored",
          flush=True)
    if backend == "poe":
        scored = poe_scores(poe_ranker, sub, held_out(exclusions, sub["qid"]))
        checked = join_stage2_evidence(sub, scored.select("qid", "ik14", "poe_score"))
        ranked = checked["poe_score"].to_numpy()
    else:
        ranked = predict(ranker, sub, held_out(exclusions, sub["qid"]), num_threads=min(max(workers, 1), 8))
    if len(ranked) != sub.height or not np.isfinite(ranked).all():
        raise ValueError("Stage-2 combiner produced missing or nonfinite scores")
    if prior_shift is not None:
        ranked, shift = prior_shift.adapt(sub, ranked)
        described = prior_shift.describe(shift)
        print(f"[{time.time() - t0:7.0f}s] prior shift: {json.dumps(described)}", flush=True)
        if work is not None:
            work.mkdir(parents=True, exist_ok=True)
            (work / "prior_shift_estimate.json").write_text(json.dumps(described, indent=1))
    score = above_shortlist(pool["score"].to_numpy(), short, ranked)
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
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes; default CASMI_THREADS (cpujob's --threads), else the job's CPU grant "
                         "(casmi.compile_cache.grant: mlq's --cpus, else the CPUs the process may run on)")
    ap.add_argument("--inverse", nargs="+", default=None,
                    help="inverse checkpoints as path (primary) or name=path (an ensemble's further models); "
                         "default: data/models/inverse.pt and every data/models/inverse_<name>.pt")
    ap.add_argument("--unseen-lib", default="unknown",
                    help="inverse model: library to condition the test spectra as (they come from no training library)")
    ap.add_argument("--ranker", type=Path, default=ROOT / "data/models/ranker")
    ap.add_argument("--ranker-guided", type=Path, default=None, help="optional existing guided Stage-1 boosters")
    ap.add_argument("--guided-k", type=int, default=20)
    ap.add_argument("--guided-refs", type=int, default=5)
    ap.add_argument("--forward", type=Path, default=ROOT / "data/models/forward.pt",
                    help="forward checkpoint; stage 2 runs when it exists")
    ap.add_argument("--ranker-s2", type=Path, default=ROOT / "data/models/ranker_s2",
                    help="PoE artifact directory/JSON, or benchmark LightGBM fold directory")
    ap.add_argument("--stage2-backend", choices=["poe", "lightgbm"], default="lightgbm",
                    help="new PoE releases explicitly select poe; historical invocations retain lightgbm")
    ap.add_argument("--readout", type=Path, default=None, help="five-head forward peak-readout checkpoint")
    ap.add_argument("--envprior", type=Path, default=None, help="allowed-structure environment counts")
    ap.add_argument("--prior-shift", type=Path, default=None,
                    help="casmi.prior_shift artifact: adapt Stage 2 to the served queries' estimated candidate prior")
    ap.add_argument("--top", type=int, default=500, help="stage-2 shortlist size per query (as trained)")
    ap.add_argument("--writer", type=Path, default=None,
                    help="a writer run directory (`casmi.aligned.wtrain`): reorder each formula group of the shortlist by "
                         "the served score fused with the writer's likelihood")
    ap.add_argument("--writer-weight", type=float, default=None,
                    help="the writer's weight in that fusion (z-scores within a formula group); required with --writer")
    companion = ap.add_mutually_exclusive_group()
    companion.add_argument("--drawing-variants", type=Path, help="signed alternate drawing catalogue")
    companion.add_argument("--no-drawing-variants", action="store_true", help="replay the primary catalogue only")
    ap.add_argument("--work", type=Path, default=ROOT / "data/test/work", help="intermediate files")
    ap.add_argument("--exclusions", type=Path, default=None,
                    help="held-out rehearsal only: what each query must not see (casmi.exclusions)")
    ap.add_argument("--formula-rescue", action="store_true",
                    help="enable FormulaHead +-20ppm Stage-1 window rescue for top-K high-prob missing formulas")
    ap.add_argument("--formula-rescue-writer", type=Path, default=None,
                    help="analog_v5_24k writer checkpoint carrying FormulaHead (required with --formula-rescue)")
    ap.add_argument("--formula-rescue-index", type=Path, default=None,
                    help="FormulaIndex directory containing group_mass.npy & group_formula.npy")
    ap.add_argument("--formula-rescue-ppm", type=float, default=20.0)
    ap.add_argument("--formula-rescue-top-k", type=int, default=3)
    ap.add_argument("--formula-rescue-min-prob", type=float, default=0.05)
    args = ap.parse_args()
    if args.workers is None:
        args.workers = int(os.environ.get("CASMI_THREADS") or compile_cache.grant())

    if min(args.workers, args.guided_k, args.guided_refs) < 1:
        ap.error("workers and guided budgets must be positive")
    if args.writer is not None and (args.mode != "ranker" or args.writer_weight is None or not args.forward.exists()):
        ap.error("--writer reorders Stage 2's shortlist: it needs --mode ranker, a forward model and --writer-weight")
    poe_ranker = None
    prior_shift = None
    if args.prior_shift is not None:
        if args.mode != "ranker" or not args.forward.exists():
            ap.error("--prior-shift adapts Stage 2: it needs --mode ranker and a forward model")
        from casmi.prior_shift import PriorShift

        prior_shift = PriorShift.load(args.prior_shift)
    if args.mode == "ranker":
        inverse = inverse_models(args.inverse)
        poe_ranker = stage2_model(args.stage2_backend, args.ranker_s2, args.forward,
                                  args.readout, args.envprior, inverse_names=inverse)
        from casmi.cuda_graph import use_expandable_segments

        use_expandable_segments()
    queries = read_queries(args.test / "queries.parquet")
    qstore = SpectrumStore(args.test / "spectra_store")
    exclusions = None if args.exclusions is None else Exclusions.read(args.exclusions, queries)
    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    variants = None if args.no_drawing_variants else drawing_variants(args.drawing_variants)
    lib_structs = library_structures()
    cands = build_candidates(masses, lib_structs, args.ppm, threads=args.workers, exclusions=exclusions, variants=variants)
    if args.formula_rescue:
        if args.formula_rescue_writer is None or args.formula_rescue_index is None:
            ap.error("--formula-rescue requires --formula-rescue-writer and --formula-rescue-index")
        from casmi.v8_unify.formula_recall import rescue_candidates_with_formula_head

        cands, resc_rep = rescue_candidates_with_formula_head(
            cands,
            queries,
            qstore,
            masses,
            lib_structs,
            writer_ckpt=args.formula_rescue_writer,
            formula_index_dir=args.formula_rescue_index,
            tol_ppm=args.formula_rescue_ppm,
            top_k=args.formula_rescue_top_k,
            min_prob=args.formula_rescue_min_prob,
            threads=args.workers,
            exclusions=exclusions,
            variants=variants,
        )
        print(f"formula rescue: {resc_rep}", flush=True)
    print(f"candidates: {cands.height} rows for {cands['qid'].n_unique()} of {queries.height} queries")
    if args.mode == "ranker":
        cands = ranker_scores(queries, qstore, cands, inverse, args.unseen_lib,
                             args.ranker, args.work, args.workers, args.ppm,
                             guided_ranker=args.ranker_guided, guided_k=args.guided_k,
                             guided_refs=args.guided_refs, exclusions=exclusions)
        if args.forward.exists():
            cands = rerank(cands, queries, qstore, args.forward, args.ranker_s2, args.top, args.workers,
                           backend=args.stage2_backend, readout=args.readout, envprior=args.envprior,
                           work=args.work / "stage2", poe_ranker=poe_ranker, exclusions=exclusions,
                           prior_shift=prior_shift)
            if args.writer is not None:
                from casmi.aligned.serve import writer_fused

                cands, _ = writer_fused(cands, queries, qstore, args.writer, args.writer_weight, args.top,
                                        args.work / "writer", min(args.workers, 8))
        else:
            print(f"no forward model at {args.forward}: stage 1 only", flush=True)
    elif args.mode == "prior":
        cands = cands.with_columns(prior_score().alias("score"))
    else:
        member = (pl.col("in_coconut") | pl.col("in_lotus")).cast(pl.Float64)
        sign = 1 if args.mode == "np-prior" else -1
        cands = cands.with_columns((sign * 100 * member + prior_score()).alias("score"))
    if args.gate_library is not None:
        lib = best_library_similarity(cands, queries, qstore, reference_store(), exclusions)
        gated = lib.filter(pl.col("lib_best") >= args.gate_library)["qid"]
        print(f"library gate {args.gate_library}: {gated.len()} queries left unanswered")
        cands = cands.filter(~pl.col("qid").is_in(gated.implode()))
    write_submission(top_answers(cands, "score", args.workers), queries, args.sample, args.out)


if __name__ == "__main__":
    main()
