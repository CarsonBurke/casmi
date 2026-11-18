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
* `interleave`: the fused ranking with the best `--insert` such structures placed after its row `--after`.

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
rows and written structures alike; the summed probability of whichever spellings were sampled orders nothing.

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

from casmi.fusion import GROUP, fused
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


def contested(short: pl.DataFrame) -> pl.DataFrame:
    """The shortlist rows a within-group order can move: those of a (query, formula) group of several rows, grouped
    by query."""
    return short.filter(pl.len().over(GROUP) > 1).sort("qid", maintain_order=True)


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


def likelihoods(served: Served, rows: pl.DataFrame, work: Path, workers: int, spelled: bool = False) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, writer): the writer's log likelihood of the canonical spelling of each of `rows` (qid, ik14,
    smiles, formula; grouped by query) given its query's spectra and its own formula; null where unread. `spelled`:
    the rows' SMILES are canonical spellings already. And what was read, with its cost."""
    import torch

    from casmi import usage
    from casmi.aligned.score import Candidates, ListReader, plan, write_candidates
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    t = rows.select(*KEYS, "smiles", "formula")
    report: dict = {"rows": t.height, "queries": t["qid"].n_unique()}
    empty = t.select(*KEYS, writer=pl.lit(None, pl.Float64))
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
    reader = ListReader(served.model, served.device, prior=False)
    report["precision"] = str(reader.steps[0].dtype).removeprefix("torch.")
    tic = time.monotonic()
    with torch.inference_mode():
        scores = reader.read(plan(served.acquired, served.model.config, store, store.rows(t["ik14"]), bounds,
                                  [served.own.get(int(q)) for q in qid[bounds[:-1]]], formula, random=False),
                             log=lambda m: print(f"writer: {m}, {time.monotonic() - start:.0f}s", flush=True))
    out = t.select(*KEYS, writer=pl.Series(scores["writer_canon"]).fill_nan(None))
    report |= {"read_rows": out.height - out["writer"].null_count(), "batches": reader.batches, "gpu_s": reader.gpu_s,
               "read_s": time.monotonic() - tic, "seconds": time.monotonic() - start,
               "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "main": usage.process()}
    return empty.select(KEYS).join(out, on=KEYS, how="left", maintain_order="left"), report


def top_formulas(ranked: pl.DataFrame) -> pl.DataFrame:
    """(qid, formula): the formula of each query's best row (`best`'s order)."""
    return (ranked.sort("qid", "score", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True)
            .agg(pl.col("formula").first()))


def _keyed(task: tuple) -> tuple[int, list[tuple[str, str, float]], int, int, dict]:
    """A query's samples as its distinct structures: (InChIKey-14, canonical SMILES, sampled score), a key once (its
    most sampled structure); and the counts of distinct and valid spellings."""
    from rdkit import Chem

    from casmi import usage
    from casmi.aligned.reach import structures

    qid, ids, scores, done, formula = task
    ordered, spelled, valid = structures(ids, scores, done, formula)
    out: dict[str, tuple[str, str, float]] = {}
    for score, smiles in ordered:
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]
        if key:
            out.setdefault(key, (key, smiles, score))
    return qid, list(out.values()), spelled, valid, usage.process()


def written(served: Served, formulas: pl.DataFrame, draws: int, work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, smiles, formula, sampled, writer): the distinct structures the writer writes for each query of
    `formulas` (qid, formula) in `draws` samples under that formula (`casmi.aligned.reach.Decoder`), by InChIKey-14,
    each with the log of its sampled spellings' summed probability and its likelihood as a row has one (`likelihoods`).
    A query without a readable spectrum or with a formula outside the writer's elements writes nothing."""
    import torch

    from casmi import usage
    from casmi.aligned.reach import Decoder, _init
    from casmi.aligned.wdata import hypothesis_rows
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    schema = {"qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "sampled": pl.Float64}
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
            qid, rows, a, b, used = job.result()
            records += [(qid, key, smiles, score) for key, smiles, score in rows]
            spellings, valid = spellings + a, valid + b
            pool_usage.add(used)
    t = pl.DataFrame(records, schema=["qid", "ik14", "smiles", "sampled"], orient="row", schema_overrides=schema)
    t = t.join(formulas.select(pl.col("qid").cast(pl.UInt32), "formula"), on="qid", how="left", maintain_order="left")
    t = t.select(list(schema)).sort("qid", maintain_order=True)
    scores, read = likelihoods(served, t, work, workers, spelled=True)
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
    counts = t.select(rows=pl.len(), contested_rows=several.sum(), read_rows=read.sum(),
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


def answers_fused(ranked: pl.DataFrame, new: pl.DataFrame, insert: int, after: int) -> pl.DataFrame:
    return ranked.select(ANSWERS)


def answers_written(ranked: pl.DataFrame, new: pl.DataFrame, insert: int, after: int) -> pl.DataFrame:
    return (new.sort("qid", "writer", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True)
            .head(MAX_RANK).select(*KEYS, "smiles", score="writer"))


def answers_interleave(ranked: pl.DataFrame, new: pl.DataFrame, insert: int, after: int) -> pl.DataFrame:
    place = pl.int_range(pl.len()).over("qid") + 1  # of rows sorted best first
    rows = ranked.sort("qid", "score", "ik14", descending=[False, True, False]).select(*KEYS, "smiles", score=-place.cast(pl.Float64))
    added = (new.sort("qid", "writer", "ik14", descending=[False, True, False]).group_by("qid", maintain_order=True).head(insert)
             .select(*KEYS, "smiles", score=-(after + place / (insert + 1))))
    return pl.concat([rows, added])


# What the answers are taken from, by name: (the ranking with its shortlist fused, the written structures its pool
# lacks that have a likelihood (`written`'s columns), --insert, --after) -> (qid, ik14, smiles, score), higher better.
# A query's answers are its best rows of that table; a query absent from it has none.
POLICIES: dict[str, Callable[[pl.DataFrame, pl.DataFrame, int, int], pl.DataFrame]] = {
    "fused": answers_fused, "written": answers_written, "interleave": answers_interleave}
ANSWERS = (*KEYS, "smiles", "score")


def served_answers(ranked: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, run: Path, policy: str, weight: float,
                   top: int, draws: int, insert: int, after: int, work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """The table a served ranking's answers are taken from under `policy` (`POLICIES`), and the stage's report
    (also `work`/report.json): the fusion's (`fuse`), and with a writing policy what was written (`written`) and how
    much of it the ranking's pool lacks."""
    if ranked.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("a served ranking repeats a candidate")
    work.mkdir(parents=True, exist_ok=True)
    served = Served.load(run, queries, spectra)
    report: dict = {"policy": policy, "run": str(Path(run).resolve()), "step": served.step, "top": top}
    new = None
    if policy != "written":  # the probe's answers are the written structures alone
        short = ranked.filter(shortlisted(ranked, top)).select(RANKING)
        scores, read = likelihoods(served, contested(short), work / "cands", workers)
        fused_short, moved = fuse(short.drop("smiles"), scores, weight)
        ranked = ranked.update(fused_short.select(*KEYS, "score"), on=KEYS)
        report |= {**moved, "writer": read}
    if policy != "fused":
        made, wrote = written(served, top_formulas(ranked), draws, work / "written", workers)
        made = made.join(ranked.select(*KEYS, row=pl.lit(True)), on=KEYS, how="left", maintain_order="left").with_columns(
            pl.col("row").fill_null(False))
        made.write_parquet(work / "written.parquet")
        new = made.filter(~pl.col("row") & pl.col("writer").is_not_null())
        report["written"] = wrote | {"rows_of_the_pool": int(made["row"].sum()), "new": new.height,
                                     "queries_with_new": new["qid"].n_unique(), "insert": insert, "after": after}
    out = POLICIES[policy](ranked, new, insert, after).select(ANSWERS)
    if out.select(pl.struct(KEYS).is_duplicated().any()).item() or not out["score"].is_finite().all():
        raise ValueError("the answers' table repeats a candidate or has a score that is not finite")
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("writer stage:", json.dumps({k: v for k, v in report.items() if k not in ("writer", "written")}), flush=True)
    return out, report


def writer_fused(ranked: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, run: Path, weight: float, top: int,
                 work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """A served ranking (`RANKING` and any other columns; rows keep their order) with its shortlist's score fused with
    writer `run`'s likelihood, and the stage's report (also written to `work`/report.json)."""
    fused_rows, report = served_answers(ranked.select(RANKING), queries, spectra, run, "fused", weight, top, 0, 0, 0, work, workers)
    return ranked.update(fused_rows.select(*KEYS, "score"), on=KEYS), report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranked", type=Path, required=True, help="the served ranking: qid, ik14, smiles, formula, score")
    ap.add_argument("--test", type=Path, required=True, help="the queries' directory: queries.parquet, spectra_store")
    ap.add_argument("--run", type=Path, required=True, help="the writer's run directory (its best.pt)")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="fused")
    ap.add_argument("--weight", type=float, required=True, help="the writer's weight beside the ranking's own score")
    ap.add_argument("--top", type=int, default=500, help="the ranking's shortlist per query (stage 2's)")
    ap.add_argument("--draws", type=int, default=256, help="samples per query of a writing policy (whole widths of 512)")
    ap.add_argument("--insert", type=int, default=5, help="interleave: written structures placed per query")
    ap.add_argument("--after", type=int, default=1, help="interleave: the ranking's row they follow (0: before all)")
    ap.add_argument("--work", type=Path, required=True, help="intermediate files and report.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True, help="the answers' table: qid, ik14, smiles, score")
    args = ap.parse_args()
    ranked = pl.read_parquet(args.ranked, columns=list(RANKING))
    out, _ = served_answers(ranked, read_queries(args.test / "queries.parquet"), SpectrumStore(args.test / "spectra_store"),
                            args.run, args.policy, args.weight, args.top, args.draws, args.insert, args.after, args.work,
                            min(args.workers, 8))
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
