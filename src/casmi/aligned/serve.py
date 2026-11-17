"""The writer in a served ranking: each same-formula group of a ranking's shortlist reordered by the ranking's own
score fused with the writer's likelihood of the group's structures (`casmi.fusion`; ABLATIONS.md 2026-11-17).

    python -m casmi.aligned.serve --ranked RANKED.parquet --test data/test --run runs/aligned/NAME --out FUSED.parquet

`casmi.submit --writer RUN` calls `writer_fused` on its own ranking; the command is the same stage over a ranking
some other process wrote (the frozen W1 release in the competition kernel, `kaggle/writer`).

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

Queries are read from a spectrum store as the writer's pack reads its own (`casmi.aligned.pack.Acquired`): the
spectra of a known adduct in the query's order, the first `config.spectra` of them, their `PEAKS` heaviest peaks.
"""

from __future__ import annotations

import argparse
import json
import time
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


def writer_scores(short: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, run: Path, work: Path,
                  workers: int) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, writer): `run`'s log likelihood of the canonical spelling of each `contested` row of a shortlist
    (qid, ik14, smiles, formula) given its query's spectra and its own formula; null where unread. And what was
    read, with the stage's cost."""
    import torch

    from casmi import usage
    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan, write_candidates
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    t = contested(short).select(*KEYS, "smiles", "formula")
    report: dict = {"run": str(Path(run).resolve()), "rows": t.height, "queries": t["qid"].n_unique()}
    empty = t.select(*KEYS, writer=pl.lit(None, pl.Float64))
    if t.is_empty():
        return empty, report | {"read_rows": 0}
    model, state, device = _cuda(Path(run))
    vocab = Vocab(tuple(state["vocab"]))
    report |= {"step": state["step"], "device": torch.cuda.get_device_name(device)}
    report["candidates"] = write_candidates(work / "cands", t, vocab.tokens, 0, workers)
    report["spell_s"] = time.monotonic() - start
    store = Candidates(work / "cands")
    formula = formula_counts(t["formula"].to_list())
    rows, own = query_rows(queries, spectra)
    acquired = Acquired.of(spectra, rows, vocab)
    readable = (formula.sum(1) > 0) & store.canonical[store.rows(t["ik14"])]
    t, formula = t.filter(pl.Series(readable)), formula[readable]
    if t.is_empty():
        return empty, report | {"read_rows": 0}
    qid = t["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    reader = ListReader(model, device, prior=False)
    report["precision"] = str(reader.steps[0].dtype).removeprefix("torch.")
    tic = time.monotonic()
    with torch.inference_mode():
        scores = reader.read(plan(acquired, model.config, store, store.rows(t["ik14"]), bounds,
                                  [own.get(int(q)) for q in qid[bounds[:-1]]], formula, random=False),
                             log=lambda m: print(f"writer: {m}, {time.monotonic() - start:.0f}s", flush=True))
    out = t.select(*KEYS, writer=pl.Series(scores["writer_canon"]).fill_nan(None))
    report |= {"read_rows": out.height - out["writer"].null_count(), "batches": reader.batches, "gpu_s": reader.gpu_s,
               "read_s": time.monotonic() - tic, "seconds": time.monotonic() - start,
               "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "main": usage.process()}
    return empty.select(KEYS).join(out, on=KEYS, how="left", maintain_order="left"), report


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


def writer_fused(ranked: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, run: Path, weight: float, top: int,
                 work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """A served ranking (`RANKING` and any other columns; rows keep their order) with its shortlist's score fused with
    writer `run`'s likelihood, and the stage's report (also written to `work`/report.json)."""
    if ranked.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("a served ranking repeats a candidate")
    work.mkdir(parents=True, exist_ok=True)
    short = ranked.filter(shortlisted(ranked, top)).select(RANKING)
    scores, read = writer_scores(short, queries, spectra, run, work, workers)
    new, report = fuse(short.drop("smiles"), scores, weight)
    report = {"top": top, **report, "writer": read}
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("writer fusion:", json.dumps({k: v for k, v in report.items() if k != "writer"}), flush=True)
    return ranked.update(new.select(*KEYS, "score"), on=KEYS), report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranked", type=Path, required=True, help="the served ranking: qid, ik14, smiles, formula, score")
    ap.add_argument("--test", type=Path, required=True, help="the queries' directory: queries.parquet, spectra_store")
    ap.add_argument("--run", type=Path, required=True, help="the writer's run directory (its best.pt)")
    ap.add_argument("--weight", type=float, required=True, help="the writer's weight beside the ranking's own score")
    ap.add_argument("--top", type=int, default=500, help="the ranking's shortlist per query (stage 2's)")
    ap.add_argument("--work", type=Path, required=True, help="intermediate files and report.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True, help="the ranking's rows again (qid, ik14, score), fused")
    args = ap.parse_args()
    ranked = pl.read_parquet(args.ranked, columns=list(RANKING))
    out, _ = writer_fused(ranked, read_queries(args.test / "queries.parquet"), SpectrumStore(args.test / "spectra_store"),
                          args.run, args.weight, args.top, args.work, args.workers)
    out.select(*KEYS, "score").write_parquet(args.out)


if __name__ == "__main__":
    main()
