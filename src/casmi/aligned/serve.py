"""The writer in a served ranking: each same-formula group of a ranking's shortlist reordered by the ranking's own
score fused with the writer's likelihood of the group's structures (`casmi.fusion`; ABLATIONS.md 2026-11-17), and
the structures the writer writes itself.

    python -m casmi.aligned.serve --ranked RANKED.parquet --test data/test --run runs/aligned/NAME --weight 2 \
        --policy fused|written|interleave --out ANSWERS.parquet

`casmi.submit --writer RUN` calls `writer_fused` on its own ranking; the command is the stage over a ranking some
other process wrote (the frozen W1 release in the competition kernel, `kaggle/writer`), and returns the ranking the
answers are taken from (qid, ik14, smiles, score), by `--policy` (`POLICIES`):

* `fused`: the ranking, its shortlist fused.
* `written`: the writer's own structures alone, a probe. Per query the writer is sampled under the formula of the
  ranking's best row (`written`), and its structures the ranking's pool lacks are the answers, best 25 by likelihood.
* `interleave`: the fused ranking with the writer's structures placed in it (`answers_insert`): each of a query's
  first `--insert` written structures that are no shortlist row takes a score in the units of its formula group's
  fused score (`INSERT`, a rule over what the writer alone knows of it) and sits below the group's rows scoring at
  least that.
* `tail`: a probe of where truths the ranking misses sit. The rows of the best row's formula below the ranking's
  best 25 that are none of its answers by the scorer's key, ordered by the writer's likelihood alone (`answers_tail`).

A ranking is (qid, ik14, smiles, formula, score), higher better. Its shortlist is each query's best `top` rows (the
rows stage 2 reranked: it lifts them above the rest, so they are the best `top` of the served score). The writer
gives log p(canonical spelling | the query's spectra, formula) for every shortlist row whose (query, formula) group
has a rival to be ordered against, each group read under its own formula: the query's spectra are annotated with
that formula's subformulas (`casmi.aligned.wdata.annotate`), as every hypothesis is in training. A group's rows then
take the group's scores again in the order of z(score) + weight x z(writer), z within the group, so every group keeps
its places in the query's order and only rows of one formula change places.

Unread rows: a structure without a canonical spelling in the vocabulary, a formula outside the writer's elements, a
query without a spectrum of a known adduct. Such a row counts as its group's mean writer score, and a group without
a read row keeps its order. The evaluation that chose the weight reads exactly this (`casmi.fusion.fused`): there
only the truth's formula group of each query was scored, which gives the truth the same rank as scoring every
group, since no group's reordering moves another group's rows.

A written structure is scored as a row is: the distinct structures of a query's samples (by InChIKey-14) are each
read once, teacher-forced on the canonical spelling, under the formula they were written under. So one number orders
rows and written structures alike; the summed probability of whichever spellings were sampled orders nothing by
itself (it is one of the insert rule's columns, with the structure's place by it among the query's).

Queries are read from a spectrum store as the writer's pack reads its own (`casmi.aligned.pack.Acquired`): the
spectra of a known adduct in the query's order, the first `config.spectra` of them, their `PEAKS` heaviest peaks.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.fusion import GROUP, fused, z
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

KEYS = ["qid", "ik14"]
RANKING = (*KEYS, "smiles", "formula", "score")


def shortlisted(ranked: pl.DataFrame, top: int) -> pl.Series:
    """Which rows of a ranking are its shortlist: each query's best `top` by score."""
    if ranked["score"].null_count() or not ranked["score"].is_finite().all():
        raise ValueError("a served ranking has a missing or non-finite score")
    return ranked.select(pl.col("score").rank("ordinal", descending=True).over("qid") <= top).to_series()


def query_rows(queries: pl.DataFrame, spectra: SpectrumStore) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """The store's spectra the writer reads (a known adduct), and per query its own among them as positions in
    that selection, in the query's order."""
    known = spectra.adduct_id >= 0
    own = {int(q): np.asarray([s for s in sp if known[s]], np.int64) for q, sp in queries.select("qid", "spectra").iter_rows()}
    rows = np.concatenate([*own.values(), np.zeros(0, np.int64)])
    edges = np.cumsum([0, *(len(x) for x in own.values())])
    return rows, {q: np.arange(a, b) for q, a, b in zip(own, edges[:-1], edges[1:], strict=True)}


def contested(short: pl.DataFrame, also: pl.DataFrame | None = None) -> pl.DataFrame:
    """The shortlist rows a within-group order can move: those of a (query, formula) group of several rows, grouped
    by query. And every row of the groups `also` (qid, formula), which written structures are measured against."""
    several = pl.len().over(GROUP) > 1
    if also is not None:
        asked = short.join(also.select(GROUP, asked=pl.lit(True)), on=GROUP, how="left", maintain_order="left")["asked"]
        several = several | asked.fill_null(False)
    return short.filter(several).sort("qid", maintain_order=True)


@dataclass
class Served:
    """A writer run on the GPU and the queries it serves, read as its pack's are."""

    model: object  # casmi.aligned.writer.Writer
    vocab: object  # casmi.denovo.tokens.Vocab
    device: object
    step: int
    acquired: object  # casmi.aligned.pack.Acquired of every readable spectrum
    own: dict[int, np.ndarray]  # per query its spectra's rows of `acquired`

    @classmethod
    def load(cls, run: Path, queries: pl.DataFrame, spectra: SpectrumStore) -> Served:
        from casmi.aligned.pack import Acquired
        from casmi.aligned.score import _cuda
        from casmi.denovo.tokens import Vocab

        model, state, device = _cuda(Path(run))
        vocab = Vocab(tuple(state["vocab"]))
        rows, own = query_rows(queries, spectra)
        return cls(model, vocab, device, int(state["step"]), Acquired.of(spectra, rows, vocab), own)


def likelihoods(served: Served, rows: pl.DataFrame, work: Path, workers: int, spelled: bool = False,
                prior: bool = False) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, writer): the writer's log likelihood of the canonical spelling of each of `rows` (qid, ik14,
    smiles, formula; grouped by query) given its query's spectra and its own formula; null where unread. `spelled`:
    the rows' SMILES are canonical spellings already. `prior`: also `prior`, the same under the formula alone (a
    second pass). And what was read, with its cost."""
    import torch

    from casmi import usage
    from casmi.aligned.score import Candidates, ListReader, plan, write_candidates
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    t = rows.select(*KEYS, "smiles", "formula")
    report: dict = {"rows": t.height, "queries": t["qid"].n_unique()}
    columns = {"writer": "writer_canon"} | ({"prior": "writer_prior"} if prior else {})
    empty = t.select(*KEYS, *(pl.lit(None, pl.Float64).alias(c) for c in columns))
    if t.is_empty():
        return empty, report | {"read_rows": 0}
    report["candidates"] = write_candidates(work, t, served.vocab.tokens, 0, workers, spelled=spelled)
    report["spell_s"] = time.monotonic() - start
    store = Candidates(work)
    formula = formula_counts(t["formula"].to_list())
    readable = (formula.sum(1) > 0) & store.canonical[store.rows(t["ik14"])]
    t, formula = t.filter(pl.Series(readable)), formula[readable]
    if t.is_empty():
        return empty, report | {"read_rows": 0}
    qid = t["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    reader = ListReader(served.model, served.device, prior=prior)
    report["precision"] = str(reader.steps[0].dtype).removeprefix("torch.")
    tic = time.monotonic()
    with torch.inference_mode():
        scores = reader.read(plan(served.acquired, served.model.config, store, store.rows(t["ik14"]), bounds,
                                  [served.own.get(int(q)) for q in qid[bounds[:-1]]], formula, random=False),
                             log=lambda m: print(f"writer: {m}, {time.monotonic() - start:.0f}s", flush=True))
    out = t.select(*KEYS, *(pl.Series(c, scores[name]).fill_nan(None) for c, name in columns.items()))
    report |= {"read_rows": out.height - out["writer"].null_count(), "batches": reader.batches, "gpu_s": reader.gpu_s,
               "read_s": time.monotonic() - tic, "seconds": time.monotonic() - start,
               "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "main": usage.process()}
    return empty.select(KEYS).join(out, on=KEYS, how="left", maintain_order="left"), report


def top_formulas(ranked: pl.DataFrame) -> pl.DataFrame:
    """(qid, formula): the formula of each query's best row (`best`'s order)."""
    return (ranked.sort("qid", "score", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True)
            .agg(pl.col("formula").first()))


def _keyed(task: tuple) -> tuple[int, list[tuple[str, str, float, int]], int, int, int, dict]:
    """A query's samples as its distinct structures: (InChIKey-14, canonical SMILES, sampled score, place by it
    among the query's structures, from 1), a key once (its most sampled structure); and the counts of structures and
    of distinct and valid spellings."""
    from rdkit import Chem

    from casmi import usage
    from casmi.aligned.reach import structures

    qid, ids, scores, done, formula = task
    ordered, spelled, valid = structures(ids, scores, done, formula)
    out: dict[str, tuple[str, str, float, int]] = {}
    for place, (score, smiles) in enumerate(ordered, 1):
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]
        if key:
            out.setdefault(key, (key, smiles, score, place))
    return qid, list(out.values()), len(ordered), spelled, valid, usage.process()


def written(served: Served, formulas: pl.DataFrame, draws: int, work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, smiles, formula, sampled, place, distinct, writer, prior): the distinct structures the writer
    writes for each query of `formulas` (qid, formula) in `draws` samples under that formula
    (`casmi.aligned.reach.Decoder`), by InChIKey-14, each with the log of its sampled spellings' summed probability,
    its place by that among the query's `distinct` structures (as `casmi.aligned.reach` ranks them: by canonical
    SMILES), and its likelihood as a row has one, with and without the spectra (`likelihoods`). A query without a
    readable spectrum or with a formula outside the writer's elements writes nothing."""
    import torch

    from casmi import usage
    from casmi.aligned.reach import Decoder, _init
    from casmi.aligned.wdata import hypothesis_rows
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    schema = {"qid": formulas.schema["qid"], "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "sampled": pl.Float64,
              "place": pl.Int32, "distinct": pl.Int32}
    counts = formula_counts(formulas["formula"].to_list())
    qids, names = formulas["qid"].to_list(), formulas["formula"].to_list()
    spectra = [served.own.get(int(q), np.zeros(0, np.int64)) for q in qids]
    todo = np.flatnonzero((counts.sum(1) > 0) & np.array([len(s) > 0 for s in spectra], bool))
    decoder = Decoder(served.model, served.vocab)
    records, pool_usage, spellings, valid = [], usage.Workers(), 0, 0
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), _init, (served.vocab.tokens,)) as pool, torch.inference_mode():
        samples = decoder.read(counts, lambda part: hypothesis_rows(served.acquired, served.model.config,
                                                                    [spectra[i] for i in part], counts[part]), draws, todo)
        jobs = []
        for n, (i, ids, scores, done) in enumerate(samples):
            jobs.append(pool.submit(_keyed, (qids[i], ids, scores, done, names[i])))
            if n % 64 == 0:
                print(f"writer: wrote for {n}/{len(todo)} queries, {time.monotonic() - start:.0f}s", flush=True)
        decode_s = time.monotonic() - start
        for job in jobs:
            qid, rows, distinct, a, b, used = job.result()
            records += [(qid, *row, distinct) for row in rows]
            spellings, valid = spellings + a, valid + b
            pool_usage.add(used)
    t = pl.DataFrame(records, schema=[c for c in schema if c != "formula"], orient="row", schema_overrides=schema)
    t = t.join(formulas.select("qid", "formula"), on="qid", how="left", maintain_order="left")
    t = t.select(list(schema)).sort("qid", maintain_order=True)
    scores, read = likelihoods(served, t, work, workers, spelled=True, prior=True)
    out = t.join(scores, on=KEYS, how="left", maintain_order="left", validate="1:1")
    report = {"queries": len(qids), "decoded_queries": len(todo), "draws": -(-draws // decoder.width) * decoder.width,
              "precision": str(decoder.dtype).removeprefix("torch."), "distinct_spellings": spellings, "valid_spellings": valid,
              "structures": out.height, "structures_per_decoded_query": out.height / max(len(todo), 1),
              "decode_gpu_s": decoder.seconds, "decode_gpu_s_per_query": decoder.seconds / max(len(todo), 1),
              "decode_wall_s": decode_s, "seconds": time.monotonic() - start, "keying": pool_usage.report(), "likelihoods": read}
    return out, report


def best(rows: pl.DataFrame, n: int) -> pl.DataFrame:
    """(qid, ik14 list): each query's best `n` rows by score, ties by ik14 (`casmi.submit.top_answers`' order)."""
    return (rows.sort("qid", "score", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True)
            .agg(pl.col("ik14").head(n)))


def fuse(short: pl.DataFrame, scores: pl.DataFrame, weight: float) -> tuple[pl.DataFrame, dict]:
    """A shortlist (qid, ik14, formula, score) with its score fused with the writer's (`scores`: qid, ik14, writer;
    `casmi.fusion.fused` within (query, formula)), and how much of it the writer read and moved."""
    t = short.join(scores, on=KEYS, how="left", maintain_order="left", validate="1:1")
    out = fused(t, "writer", weight, ("score",))
    read = pl.col("writer").is_not_null()
    several = pl.len().over(GROUP) > 1
    counts = t.select(rows=pl.len(), contested_rows=several.sum(), read_rows=(read & several).sum(),
                      groups=pl.struct(GROUP).n_unique(), contested_groups=pl.struct(GROUP).filter(several).n_unique(),
                      read_groups=pl.struct(GROUP).filter(read).n_unique(), queries=pl.col("qid").n_unique(),
                      read_queries=pl.col("qid").filter(read).n_unique()).row(0, named=True)
    before, after = best(t, MAX_RANK), best(out, MAX_RANK)
    moved = before.join(after, on="qid", suffix="_fused").select(
        top1=pl.col("ik14").list.first() != pl.col("ik14_fused").list.first(), order=pl.col("ik14") != pl.col("ik14_fused"),
        members=pl.col("ik14").list.set_difference("ik14_fused").list.len())
    report = counts | {"weight": weight, "read_share_of_contested_rows": counts["read_rows"] / max(counts["contested_rows"], 1),
                       "read_share_of_queries": counts["read_queries"] / max(counts["queries"], 1),
                       "top1_changed": float(moved["top1"].mean()), f"top{MAX_RANK}_order_changed": float(moved["order"].mean()),
                       f"top{MAX_RANK}_rows_replaced_mean": float(moved["members"].mean())}
    return out.drop("writer"), report


@dataclass(frozen=True)
class Stage:
    """What a policy takes a ranking's answers from."""

    ranked: pl.DataFrame  # the ranking (`RANKING`), its shortlist fused
    made: pl.DataFrame | None = None  # `written`'s structures; `row`: the ranking has it, `listed`: its shortlist has it
    # (qid, ik14, writer, b, rank): the shortlist rows of each query's formula (its best row's: what it is written
    # under), with the fused score at weight 1 and the row's place in the query before any fusion
    group: pl.DataFrame | None = None
    insert: int = 0
    bias: float = 0.0


def answers_fused(stage: Stage) -> pl.DataFrame:
    return stage.ranked.select(ANSWERS)


def answers_written(stage: Stage) -> pl.DataFrame:
    new = stage.made.filter(~pl.col("row") & pl.col("writer").is_not_null())
    return (new.sort("qid", "writer", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True)
            .head(MAX_RANK).select(*KEYS, "smiles", score="writer"))


# The insert rule: a written structure's score in the units of b, its group's fused score at weight 1 (z(ranking) +
# z(writer)), from what the writer alone knows of it. Fitted listwise on c2's 512-draw lists of the evaluation
# queries under the true formula, the bias by a rule fixed beforehand (ABLATIONS.md 2026-11-17, "a writer-only
# insert"; data/tmp/aligned_20261116/agents/open-set/followup.py). The place, the count and the sampled score move
# with the number of draws, so the rule is that decode's: 512 draws at temperature 1.
INTERCEPT, BIAS = 3.7737586981521156, -0.5
INSERT = {"wc_gap": 0.13478697270282972, "pmi": -0.01987577647756663, "wl": 0.5922097994390323, "ln_rank": -0.09615821821573287,
          "margin": -0.07138574764891861, "ln_n": -0.2615642470798772, "top_row": -0.48780848281353933, "bmax": 0.7310908970016654,
          "no_wc": -0.20862852148318814}
WITHIN = 100  # a structure to insert is among the query's first written ones


def insert_columns(made: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """`made` with the insert rule's columns (`INSERT`), `group` being the rows its structures are measured against:
    wc_gap  its likelihood less the best of the group's rows (-30 where either is unread)
    pmi     what the spectra add to its likelihood (0 where unread)
    wl, ln_rank, margin   its sampled score (clipped to [-15, 0]), the log of its place by it, and that score less the query's best
    ln_n    the log of the query's count of written structures
    top_row the writer's first structure is a shortlist row
    bmax    the group's best fused score at weight 1 (0 without a group)
    no_wc   it has no likelihood"""
    over = pl.col("writer").max().alias("row_best"), pl.col("b").max().alias("bmax")
    t = made.join(group.group_by("qid").agg(over), on="qid", how="left", maintain_order="left")
    return t.with_columns(
        wc_gap=(pl.col("writer") - pl.col("row_best")).fill_null(-30.0), pmi=(pl.col("writer") - pl.col("prior")).fill_null(0.0),
        wl=pl.col("sampled").clip(-15.0, 0.0), ln_rank=pl.col("place").cast(pl.Float64).log(),
        margin=pl.col("sampled") - pl.col("sampled").max().over("qid"), ln_n=pl.col("distinct").cast(pl.Float64).log(),
        top_row=(pl.col("listed") & (pl.col("place") == 1)).any().over("qid").cast(pl.Float64),
        bmax=pl.col("bmax").fill_null(0.0), no_wc=pl.col("writer").is_null().cast(pl.Float64)).drop("row_best")


def answers_insert(stage: Stage) -> pl.DataFrame:
    """The ranking with written structures placed in it. A query's candidates are its first `insert` written
    structures (by place, within `WITHIN`) that are no shortlist row. Each scores `INTERCEPT` + `INSERT` x its
    columns + `bias`, and with k rows of its group having a b of at least that, it goes just above the group's row
    k + 1 in the ranking's order (below the ranking's last row when the group has no such row). The rows keep their
    order; at weight 1, where a group is in b's order, a structure sits below exactly the group's rows that score at
    least it. A row beyond the shortlist that the writer wrote is such a structure, and leaves its place for the one
    it is given. A query without a group has nothing placed."""
    place = (pl.int_range(pl.len()).over("qid") + 1).cast(pl.Float64)
    rows = stage.ranked.sort("qid", "score", "ik14", descending=[False, True, False]).select(*KEYS, "smiles", at=place)
    cand = insert_columns(stage.made, stage.group).filter(~pl.col("listed") & (pl.col("place") <= WITHIN))
    cand = cand.sort("qid", "place").filter(pl.int_range(pl.len()).over("qid") < stage.insert)
    cand = cand.with_columns(s=pl.sum_horizontal([weight * pl.col(c) for c, weight in INSERT.items()]) + INTERCEPT + stage.bias)
    if not (cand["s"].is_finite().all() and stage.group["b"].is_finite().all()):
        raise ValueError("a written structure or a group row has a score that is not finite: it would be placed by accident")
    group = stage.group.join(rows.select(*KEYS, "at"), on=KEYS, how="left", validate="1:1")
    group = group.group_by("qid").agg(pl.col("b").sort(), pl.col("at").sort())
    cand = cand.join(group, on="qid", how="inner", maintain_order="left").join(rows.group_by("qid").agg(end=pl.col("at").max()), on="qid")
    at = []
    for s, b, ats, end in zip(cand["s"].to_list(), cand["b"].to_list(), cand["at"].to_list(), cand["end"].to_list(), strict=True):
        k = len(b) - int(np.searchsorted(b, s, side="left"))
        at.append(ats[k] - 0.5 if k < len(ats) else end + 1.0)
    cand = cand.select(*KEYS, "smiles", "s", at=pl.Series(at, dtype=pl.Float64))
    rows = rows.join(cand, on=KEYS, how="anti", maintain_order="left").with_columns(s=pl.lit(0.0))
    out = pl.concat([rows, cand.select(rows.columns)]).sort("qid", "at", "s", "ik14", descending=[False, False, True, False])
    return out.select(*KEYS, "smiles", score=-place)


def answers_tail(stage: Stage) -> pl.DataFrame:
    """The group's rows the ranking places below its best `MAX_RANK` of the query and does not answer with, by the
    writer's likelihood (an unread row at the median of the query's read ones; ties in the ranking's order). A row is
    answered when it carries the scorer's key of one of the ranking's own answers (`answered`): the ranking's
    answers are its first `MAX_RANK` distinct keys, which reach below its best `MAX_RANK` rows past a tautomer pair,
    and a tautomer of an answer would score as that answer."""
    tail = stage.group.filter((pl.col("rank") > MAX_RANK) & ~pl.col("answered"))
    tail = tail.with_columns(pl.col("writer").fill_null(pl.col("writer").median().over("qid")))
    tail = tail.sort("qid", "writer", "rank", descending=[False, True, False], nulls_last=True)
    tail = tail.with_columns(score=-(pl.int_range(pl.len()).over("qid") + 1).cast(pl.Float64))
    return tail.join(stage.ranked.select(*KEYS, "smiles"), on=KEYS, how="left", maintain_order="left").select(ANSWERS)


def _scorer_keys(smiles: list[str]) -> list[str | None]:
    from rdkit import RDLogger

    from casmi.chem import scorer_key

    RDLogger.DisableLog("rdApp.*")
    return [scorer_key(s) for s in smiles]


def scorer_keys(smiles: list[str], workers: int, chunk: int = 512) -> pl.DataFrame:
    """(smiles, key): the scorer's key of each SMILES (`casmi.chem.scorer_key`; null where RDKit cannot read it)."""
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
        keys = [k for part in pool.map(_scorer_keys, [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]) for k in part]
    return pl.DataFrame({"smiles": smiles, "key": keys}, schema={"smiles": pl.String, "key": pl.String})


def answered(ranked: pl.DataFrame, rows: pl.DataFrame, workers: int) -> pl.DataFrame:
    """(qid, ik14, answered) of `rows` (qid, ik14, smiles): whether a row carries the scorer's key of one of the
    ranking's answers as the frozen `casmi.submit.top_answers` takes them, its first `MAX_RANK` distinct keys among
    each query's best 4 x `MAX_RANK` rows (ties by ik14; a row without a key takes no place)."""
    best_rows = (ranked.sort("qid", "score", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True)
                 .head(4 * MAX_RANK).select(*KEYS, "smiles"))
    keys = scorer_keys(pl.concat([best_rows["smiles"], rows["smiles"]]).drop_nulls().unique().sort().to_list(), workers)
    own = (best_rows.join(keys, on="smiles", how="left", maintain_order="left").drop_nulls("key")
           .unique(["qid", "key"], keep="first", maintain_order=True).group_by("qid", maintain_order=True).head(MAX_RANK)
           .select("qid", "key", answered=pl.lit(True)))
    return (rows.join(keys, on="smiles", how="left", maintain_order="left").join(own, on=["qid", "key"], how="left", maintain_order="left")
            .select(*KEYS, pl.col("answered").fill_null(False)))


# What the answers are taken from, by name: `Stage` -> (qid, ik14, smiles, score), higher better. A query's answers
# are its best rows of that table; a query absent from it has none.
POLICIES: dict[str, Callable[[Stage], pl.DataFrame]] = {"fused": answers_fused, "written": answers_written,
                                                        "interleave": answers_insert, "tail": answers_tail}
WRITES = ("written", "interleave")  # the policies that read what the writer writes
ANSWERS = (*KEYS, "smiles", "score")


def served_answers(ranked: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, run: Path, policy: str, weight: float,
                   top: int, draws: int, insert: int, bias: float, work: Path, workers: int,
                   formulas: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict]:
    """The table a served ranking's answers are taken from under `policy` (`POLICIES`), and the stage's report
    (also `work`/report.json): the fusion's (`fuse`), and with a writing policy what was written (`written`) and how
    much of it the ranking lacks. `work` keeps the tables a policy reads: rows.parquet (the shortlist's likelihoods)
    and written.parquet. `formulas` (qid, formula): what each query is written under where that is known (an
    evaluation's truth), in place of its best row's formula."""
    if ranked.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("a served ranking repeats a candidate")
    work.mkdir(parents=True, exist_ok=True)
    plain = ranked  # as given, before any fusion
    served = Served.load(run, queries, spectra)
    report: dict = {"policy": policy, "run": str(Path(run).resolve()), "step": served.step, "top": top}
    short = ranked.filter(shortlisted(ranked, top)).select(RANKING)
    formulas = top_formulas(ranked) if formulas is None else formulas.select(pl.col("qid").cast(ranked.schema["qid"]), "formula")
    made = group = None
    if policy != "written":  # the probe's answers are the written structures alone
        scores, read = likelihoods(served, contested(short, None if policy == "fused" else formulas), work / "cands", workers)
        scores.write_parquet(work / "rows.parquet")
        fused_short, moved = fuse(short.drop("smiles"), scores, weight)
        ranked = ranked.update(fused_short.select(*KEYS, "score"), on=KEYS)
        report |= {**moved, "writer": read}
        group = (short.join(scores, on=KEYS, how="left", maintain_order="left", validate="1:1")
                 .with_columns(b=z("score") + z("writer"), rank=pl.col("score").rank("ordinal", descending=True).over("qid"))
                 .join(formulas, on=list(GROUP), how="semi").select(*KEYS, "writer", "b", "rank"))
        if policy == "tail":
            below = short.join(group.filter(pl.col("rank") > MAX_RANK), on=KEYS, how="semi")  # what the tail lists from
            group = (group.join(answered(plain, below, workers), on=KEYS, how="left", maintain_order="left", validate="1:1")
                     .with_columns(pl.col("answered").fill_null(False)))
            report["tail"] = {"group_rows": group.height, "below_best": int((group["rank"] > MAX_RANK).sum()),
                              "below_best_answered": int(((group["rank"] > MAX_RANK) & group["answered"]).sum())}
    if policy in WRITES:
        made, wrote = written(served, formulas, draws, work / "written", workers)
        for flag, table in (("row", ranked), ("listed", short)):
            made = made.join(table.select(*KEYS, pl.lit(True).alias(flag)), on=KEYS, how="left", maintain_order="left").with_columns(
                pl.col(flag).fill_null(False))
        made.write_parquet(work / "written.parquet")
        report["written"] = wrote | {"rows_of_the_ranking": int(made["row"].sum()), "rows_of_the_shortlist": int(made["listed"].sum()),
                                     "queries_with_new": made.filter(~pl.col("row"))["qid"].n_unique(), "insert": insert, "bias": bias}
    out = POLICIES[policy](Stage(ranked, made, group, insert, bias)).select(ANSWERS)
    if out.select(pl.struct(KEYS).is_duplicated().any()).item() or not out["score"].is_finite().all():
        raise ValueError("the answers' table repeats a candidate or has a score that is not finite")
    if made is not None:
        report["written"] |= placed(out, made)
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("writer stage:", json.dumps({k: v for k, v in report.items() if k not in ("writer", "written")}), flush=True)
    return out, report


def placed(answers: pl.DataFrame, made: pl.DataFrame) -> dict:
    """How much of each query's best `MAX_RANK` answers the writer wrote and the shortlist lacks."""
    new = made.filter(~pl.col("listed")).select(*KEYS, new=pl.lit(True))
    top = best(answers, MAX_RANK).explode("ik14").join(new, on=KEYS, how="left", maintain_order="left")
    per = top.group_by("qid", maintain_order=True).agg(first=pl.col("new").first().fill_null(False), n=pl.col("new").sum())
    return {"queries_answered": per.height, "best_answer_written": float(per["first"].mean() or 0.0),
            f"written_in_best_{MAX_RANK}_mean": float(per["n"].mean() or 0.0)}


def writer_fused(ranked: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, run: Path, weight: float, top: int,
                 work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """A served ranking (`RANKING` and any other columns; rows keep their order) with its shortlist's score fused with
    writer `run`'s likelihood, and the stage's report (also written to `work`/report.json)."""
    fused_rows, report = served_answers(ranked.select(RANKING), queries, spectra, run, "fused", weight, top, 0, 0, 0.0, work, workers)
    return ranked.update(fused_rows.select(*KEYS, "score"), on=KEYS), report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranked", type=Path, required=True, help="the served ranking: qid, ik14, smiles, formula, score")
    ap.add_argument("--test", type=Path, required=True, help="the queries' directory: queries.parquet, spectra_store")
    ap.add_argument("--run", type=Path, required=True, help="the writer's run directory (its best.pt)")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="fused")
    ap.add_argument("--weight", type=float, required=True, help="the writer's weight beside the ranking's own score")
    ap.add_argument("--top", type=int, default=500, help="the ranking's shortlist per query (stage 2's)")
    ap.add_argument("--draws", type=int, default=512, help="samples per query of a writing policy (whole widths of 512)")
    ap.add_argument("--insert", type=int, default=50, help="interleave: written structures considered per query")
    ap.add_argument("--bias", type=float, default=BIAS, help="interleave: added to a written structure's score")
    ap.add_argument("--work", type=Path, required=True, help="intermediate files and report.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True, help="the answers' table: qid, ik14, smiles, score")
    args = ap.parse_args()
    ranked = pl.read_parquet(args.ranked, columns=list(RANKING))
    out, _ = served_answers(ranked, read_queries(args.test / "queries.parquet"), SpectrumStore(args.test / "spectra_store"),
                            args.run, args.policy, args.weight, args.top, args.draws, args.insert, args.bias, args.work,
                            min(args.workers, 8))
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
