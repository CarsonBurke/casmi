"""The writer as a scorer: its likelihood of each same-formula candidate of a query's list.

    python -m casmi.aligned.score cands --lists w1|s1                     # CPU, once each: the candidates' spellings
    python -m casmi.aligned.score dev --run runs/aligned/NAME              # GPU: the development read of best.pt
    python -m casmi.aligned.score run --run runs/aligned/NAME [--out DIR]  # GPU (through mlq): W1's shortlist
    python -m casmi.aligned.score cands --lists w1_all                     # CPU, once: W1's whole shortlist
    python -m casmi.aligned.score system --run runs/aligned/NAME           # GPU: the judge as W1's stage 2
    python -m casmi.omni.evaluate report --out DIR --name writer --name writer_pmi ...   # CPU: more readings

Two lists. `s1`: the development queries' lists omni's `val/sel` reads (`data/e2s/ksel/lists.parquet`), their rows
of the truth's formula (the truth and the `slice` decoys; `window` rows are other formulas and `generated` rows have
no database structure, and the writer's p(structure | spectra, formula) orders neither against the rest). The
trainer reads these at every development read (`ListReader`, `s1_read`) into TensorBoard's `val/`. `w1`: below; `run`
writes its cells into the run's TensorBoard under `w1/`, beside `fwd_readout`'s on the same rows.

Rows: `casmi.omni.evaluate`'s table (`data/e2s/omni/w1/table.parquet`): per evaluation query the rows of W1's
stage-2 shortlist that share the truth's formula, so every row of a query is a structure of one formula and the
writer's p(structure | spectra, formula) orders them without a formula term. A query is read through the pack's
spectra of it (its first `config.spectra`); one the pack has no spectrum of is unscored.

Spellings (`cands`, `CANDS`): each distinct candidate's canonical spelling and `RANDOM` random ones, RDKit once per
structure. The writer is trained on canonical and random spellings of measured structures and on canonical
spellings of prior structures, so:

  writer        log of the summed probability of the candidate's spellings, with spectra
  writer_canon  log probability of its canonical spelling, with spectra
  writer_prior  log probability of its canonical spelling under the formula alone (the structure prior the writer
                learned; no spectrum enters)
  writer_pmi    writer_canon - writer_prior: what the spectra add
  judge         the judge head's score of its canonical spelling (`casmi.aligned.writer.Writer.judge_score`, trained
                listwise against rivals; a writer without the head: writer_canon)

each to DIR/scores/<name>.parquet (qid, ik14, score; null where unscored), the layout `casmi.omni.evaluate report`
reads beside `fwd_readout`, the forward score W1's stage 2 holds.

The read: a query's memory is encoded once and every spelling of its candidates decoded against it (`Scorer`), with
spectra and with the formula token alone, one CUDA graph per length bucket.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from torch import nn

from casmi import usage
from casmi.aligned.pack import MAX_LEN, WriterPack, _init_spell, _spell
from casmi.aligned.pack import OUT as PACK
from casmi.aligned.wdata import Bucket, _acquired, annotate, bucket_of, copy_peaks
from casmi.aligned.writer import ABSENT, EVIDENCE, Writer, WriterConfig, teacher_sums
from casmi.batchbuf import layout, views
from casmi.cuda_graph import GraphedStep, StaticBatch, compiled, use_expandable_segments
from casmi.denovo.tokens import Vocab

CANDS = {"w1": PACK.parent / "cands_w1", "s1": PACK.parent / "cands_s1", "w1_all": PACK.parent / "cands_w1_all"}
KSEL = PACK.parents[1] / "e2s/ksel"
TABLE = PACK.parents[1] / "e2s/omni/w1/table.parquet"
RANDOM = {"w1": 2, "s1": 2, "w1_all": 0}  # random spellings per candidate beside the canonical one
SLOTS = 64  # hypotheses (a query's spectra under one formula) a batch can hold
SCORES = ("writer", "writer_canon", "writer_prior", "writer_pmi", "judge")


@dataclass(frozen=True)
class ScoreBucket:
    length: int  # tokens, BOS and EOS included
    rows: int  # spellings

    def fields(self, c: WriterConfig) -> dict:
        return Bucket(self.length, SLOTS, 0).fields(c) | {"tokens": (np.uint8, (self.rows, self.length)),
                                                         "owner": (np.uint8, (self.rows,))}


# Two decoder passes a row: half the training buckets' token mass each.
BUCKETS = (ScoreBucket(56, 512), ScoreBucket(88, 320), ScoreBucket(MAX_LEN, 176))


@dataclass(frozen=True)
class ScoreShape:
    bucket: ScoreBucket
    config: WriterConfig

    def layout(self):
        return layout(self.bucket.fields(self.config))

    def views(self, buf):
        return views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
        return buf, v


class Scorer(nn.Module):
    """Per spelling (N, L) of a structure of hypothesis `owner`: its summed next-token negative log likelihood with the
    hypothesis's evidence and with its formula alone, its token count, and its judge score (`Writer.judge_score`;
    a writer without the head: its log likelihood with spectra), (N, 4) fp32. The hypotheses (`SLOTS` rows of
    formula and evidence: a query's spectra annotated under one formula) are encoded once."""

    def __init__(self, model: Writer, prior: bool = True):
        super().__init__()
        self.model, self.prior = model, prior

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.model
        owner, tokens = owner.long(), tokens.long()
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        memory, mask = m.encode(formula, **evidence)
        with_spectra, judge = m.read(tokens, owner, formula, memory, mask)
        if self.prior:
            alone, alone_mask = m.encode_formula(formula)
            remaining = m.heavy(formula)[owner][:, None] - m.token_atoms[inputs].cumsum(1)
            formula_only = teacher_sums(m.decode(inputs, remaining, alone[owner], alone_mask[owner]), targets, m.config.pad)[:, 0]
        else:  # the formula-only pass left out: its column is not a number
            formula_only = torch.full_like(with_spectra[:, 0], torch.nan)
        return torch.stack([with_spectra[:, 0], formula_only, with_spectra[:, 1],
                            -with_spectra[:, 0] if judge is None else judge], 1)


class ScoreStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward = forward
        self.out = torch.zeros(shape.bucket.rows, 4, device=device)

    def _body(self) -> None:
        v = self.batch.views
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.out.copy_(self.forward(v["tokens"], v["owner"], v["formula"], {k: v[k] for k in EVIDENCE}))


@njit(cache=True, nogil=True)
def fill_tokens(tokens, owner, start, slot, sp_tok, sp_off, spellings):
    """Batch rows from `start` on: the given spellings (ranges of `sp_tok`), each owned by query slot `slot`."""
    for j in range(len(spellings)):
        a, b = sp_off[spellings[j]], sp_off[spellings[j] + 1]
        tokens[start + j, :b - a] = sp_tok[a:b]
        owner[start + j] = slot


class Candidates:
    """A list's candidates and their spellings (`cands`): `ik14` in row order, a candidate's spellings
    `sp[c]..sp[c + 1]` (each `tok[off[s]:off[s + 1]]`), the canonical one first where `canonical[c]`; `formula`
    their element counts where the list's rows are of several formulas (`w1_all`)."""

    def __init__(self, path: Path):
        t = pl.read_parquet(path / "cands.parquet")
        self.ik14, self.canonical = t["ik14"], t["canonical"].to_numpy()
        self.tok = np.load(path / "sp_tok.npy", mmap_mode="r")
        self.off, self.sp = np.load(path / "sp_off.npy"), np.load(path / "c_sp.npy")
        self.vocab = tuple(json.loads((path / "vocab.json").read_text())["tokens"])
        self.formula = np.load(path / "c_formula.npy") if (path / "c_formula.npy").exists() else None

    def rows(self, ik14: pl.Series) -> np.ndarray:
        """Each key's candidate row."""
        c = pl.DataFrame({"ik14": ik14}).join(pl.DataFrame({"ik14": self.ik14, "c": np.arange(len(self.ik14))}),
                                              on="ik14", how="left", maintain_order="left")["c"]
        assert c.null_count() == 0, "a list row outside the candidates' store: rerun `cands`"
        return c.to_numpy()


def s1_table() -> pl.DataFrame:
    """The development lists' same-formula rows (qid, ik14, is_true, smiles), grouped by query: the truth and the
    `slice` rows, a structure once a query. SMILES are the database's; a truth it lacks takes the corpus's."""
    from casmi.aligned.pack import STRUCTURES

    rows = pl.read_parquet(KSEL / "lists.parquet").filter(pl.col("kind").is_in(["truth", "slice"]))
    rows = rows.group_by("qid", "ik14", maintain_order=True).agg(is_true=pl.col("is_true").any())
    db = pl.scan_parquet(PACK.parents[1] / "db/structures.parquet").select("ik14", "smiles").join(
        rows.select("ik14").unique().lazy(), on="ik14", how="semi").collect()
    truth = pl.read_parquet(KSEL / "queries.parquet", columns=["qid", "mol_id"]).join(
        pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).select(pl.col("mol_id").cast(pl.Int64), truth="smiles"), on="mol_id")
    t = rows.join(db, on="ik14", how="left", maintain_order="left").join(truth.select("qid", "truth"), on="qid", how="left",
                                                                         maintain_order="left")
    t = t.with_columns(smiles=pl.when(pl.col("smiles").is_null() & pl.col("is_true")).then("truth").otherwise("smiles")).drop("truth")
    assert t["smiles"].null_count() == 0, "a development list row without a structure"
    return t


def _digest(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def cands(lists: str, workers: int) -> None:
    """Spell every distinct structure of a list's table; `s1` also writes its table (qid, ik14, is_true)."""
    from casmi.aligned.pack import vocab

    start = time.monotonic()
    out = CANDS[lists]
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        if lists == "w1":
            from casmi.omni.evaluate import table

            rows = table()
        elif lists == "w1_all":
            from casmi.e2s.evaluate import W1_SHORT

            rows = pl.read_parquet(W1_SHORT)
        else:
            rows = s1_table()
            rows.select("qid", "ik14", "is_true").write_parquet(out / "table.parquet")
        t = rows.unique("ik14", keep="first", maintain_order=True)
        tokens = vocab().tokens
        spelled: dict[int, tuple[list[np.ndarray], bool]] = {}
        pool_usage = usage.Workers()
        tasks = [(i, smiles, RANDOM[lists]) for i, smiles in enumerate(t["smiles"].to_list())]
        with mp.get_context("forkserver").Pool(workers, _init_spell, (tokens,)) as pool:
            for i, ids, canonical, used in pool.imap_unordered(_spell, tasks, chunksize=512):
                spelled[i] = (ids, canonical)
                pool_usage.add(used)
        counts = np.array([len(spelled[i][0]) for i in range(len(t))])
        flat = [ids for i in range(len(t)) for ids in spelled[i][0]]
        np.save(out / "sp_tok.npy", np.concatenate(flat))
        np.save(out / "sp_off.npy", np.concatenate([[0], np.cumsum([len(x) for x in flat])]).astype(np.int64))
        np.save(out / "c_sp.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
        (out / "vocab.json").write_text(json.dumps({"tokens": tokens}) + "\n")
        if lists == "w1_all":
            from casmi.inverse.annotate import formula_counts

            np.save(out / "c_formula.npy", formula_counts(t["formula"].to_list()))
        t.select("ik14", spellings=pl.Series(counts.astype(np.int32)),
                 canonical=pl.Series([spelled[i][1] for i in range(len(t))])).write_parquet(out / "cands.parquet")
        report = {"lists": lists, "lists_sha256": _digest(KSEL / "lists.parquet") if lists == "s1" else None, "rows": len(rows), "queries": rows["qid"].n_unique(), "candidates": len(t),
                  "spelled": int((counts > 0).sum()), "spellings": int(counts.sum()),
                  "canonical": int(sum(spelled[i][1] for i in range(len(t)))), "random": RANDOM[lists], "workers": workers,
                  "seconds": time.monotonic() - start, "main": usage.process(), "pool": pool_usage.report()}
    report["scope"] = scope.report()
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def aggregate(table_row: np.ndarray, first: np.ndarray, nll: np.ndarray, rows: int) -> dict[str, np.ndarray]:
    """`SCORES` per table row (NaN: unscored) from per-spelling records: the table row each belongs to, whether it is
    the row's canonical spelling, and (n, 3): negative log likelihoods with spectra and with the formula alone, and
    the judge score."""
    out = {k: np.full(rows, np.nan) for k in SCORES}
    total = np.full(rows, -np.inf)
    np.logaddexp.at(total, table_row, -nll[:, 0])
    out["writer"] = np.where(np.isfinite(total), total, np.nan)
    out["writer_canon"][table_row[first]] = -nll[first, 0]
    out["writer_prior"][table_row[first]] = -nll[first, 1]
    out["writer_pmi"] = out["writer_canon"] - out["writer_prior"]
    out["judge"][table_row[first]] = nll[first, 2]
    return out


@dataclass
class Plan:
    """Lists packed for `ListReader.read`: per spelling record its list row and whether it is the row's canonical
    spelling, and the batches (bucket, buffer, the records of its rows in order)."""

    rows: int
    table_row: np.ndarray
    first: np.ndarray
    batches: Iterable[tuple[int, torch.Tensor, np.ndarray]]


def plan(pack: WriterPack, config: WriterConfig, store: Candidates, cand: np.ndarray, bounds: np.ndarray,
         spectra: list[np.ndarray | None], formula: np.ndarray, random: bool) -> Plan:
    """Rows bounds[g]:bounds[g + 1] are query g's, each row candidate `cand[row]` of `store` read under the
    hypothesis `formula[row]` (element counts); spectra[g] the query's pack spectrum rows (None or empty: its rows
    stay unscored). Without `random` only canonical spellings are read (`writer` is then `writer_canon`). The
    batches are packed as they are drawn."""
    assert store.vocab == pack.vocab.tokens, "the candidates and the pack disagree on the vocabulary"
    counts = store.sp[cand + 1] - store.sp[cand] if random else store.canonical[cand].astype(np.int64)
    ends = np.cumsum(counts)
    start = np.repeat(store.sp[cand], counts)
    spellings = start + np.arange(ends[-1]) - np.repeat(ends - counts, counts)
    first = (spellings == start) & np.repeat(store.canonical[cand], counts)
    edges = np.concatenate([[0], ends])[bounds]
    hypothesis = np.unique(formula, axis=0, return_inverse=True)
    return Plan(len(cand), np.repeat(np.arange(len(cand)), counts), first,
                _pack(pack, config, store, spellings, edges, spectra, hypothesis[0], np.repeat(hypothesis[1].ravel(), counts)))


def _pack(pack: WriterPack, config: WriterConfig, store: Candidates, spellings: np.ndarray, edges: np.ndarray,
          spectra: list, formulas: np.ndarray, hypothesis: np.ndarray) -> Iterator:
    """A slot is a query's spectra annotated under one formula (`formulas[hypothesis[record]]`), online, as the
    training lists' hypotheses are (`casmi.aligned.wdata.Lists`): no hypothesis is told by its annotation."""
    shapes, pad = [ScoreShape(b, config) for b in BUCKETS], pack.vocab.pad
    acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
    deltas = np.asarray(pack.adduct_deltas)
    bucket = bucket_of(np.diff(store.off)[spellings], BUCKETS)
    open_ = [s.empty(pad) for s in shapes]
    slots: list[dict[tuple[int, int], int]] = [{} for _ in shapes]
    held: list[list[np.ndarray]] = [[] for _ in shapes]  # the records of each open batch's rows, in order
    filled = [0] * len(shapes)

    def close(b: int) -> tuple[int, torch.Tensor, np.ndarray]:
        out = b, torch.from_numpy(open_[b][0]), np.concatenate(held[b])
        open_[b], slots[b], held[b], filled[b] = shapes[b].empty(pad), {}, [], 0
        return out

    for g, rows in enumerate(spectra):
        if rows is None or len(rows) == 0:
            continue
        rows = np.asarray(rows, np.int64)[: config.spectra]
        at = np.arange(edges[g], edges[g + 1])
        order = np.lexsort((hypothesis[at], bucket[at]))  # a bucket's records hypothesis by hypothesis
        at = at[order]
        cuts = np.flatnonzero(np.r_[True, (bucket[at][1:] != bucket[at][:-1]) | (hypothesis[at][1:] != hypothesis[at][:-1]), True])
        for a, z in zip(cuts[:-1], cuts[1:], strict=True):
            where, b, f = at[a:z], int(bucket[at[a]]), int(hypothesis[at[a]])
            if b == len(BUCKETS):
                continue
            while len(where):
                if (g, f) not in slots[b]:
                    if len(slots[b]) == SLOTS:
                        yield close(b)
                    slot = slots[b][g, f] = len(slots[b])
                    v = open_[b][1]
                    v["formula"][slot] = formulas[f]
                    copy_peaks(slot, rows, config.peaks // len(rows), *acquired, *_acquired(v))
                    annotate(v, slot, formulas[f], deltas)
                v = open_[b][1]
                take = min(len(where), BUCKETS[b].rows - filled[b])
                fill_tokens(v["tokens"], v["owner"], filled[b], slots[b][g, f], store.tok, store.off, spellings[where[:take]])
                held[b].append(where[:take])
                filled[b] += take
                where = where[take:]
                if filled[b] == BUCKETS[b].rows:
                    yield close(b)
    for b in range(len(BUCKETS)):
        if filled[b]:
            yield close(b)


class ListReader:
    """The writer's scores of lists' rows: one compiled `Scorer` and a CUDA graph per length bucket (into `pool()`),
    reused across reads (a trainer reads under its averaged weights: the graphs hold the parameters by reference).
    Without `prior` the formula-only pass is left out (`writer_prior` and `writer_pmi` are then unscored)."""

    def __init__(self, model: Writer, device: torch.device, pool=lambda: None, prior: bool = True):
        forward = compiled(Scorer(model, prior), variants=len(BUCKETS))
        self.steps = [ScoreStep(forward, ScoreShape(b, model.config), device, pool) for b in BUCKETS]
        self.judge = model.config.judge
        self.gpu_s, self.batches = 0.0, 0

    def read(self, plan: Plan, log=None) -> dict[str, np.ndarray]:
        """`SCORES` per list row (NaN: unscored)."""
        nll = np.full((len(plan.table_row), 3), np.nan)
        for i, (b, buf, records) in enumerate(plan.batches):
            tic = time.perf_counter()
            self.steps[b](buf)
            nll[records] = self.steps[b].out[: len(records), [0, 1, 3]].double().cpu().numpy()
            self.gpu_s += time.perf_counter() - tic
            self.batches += 1
            if log is not None and i % 500 == 0:
                log(f"{i} batches, {int(np.isfinite(nll[:, 0]).sum())}/{len(nll)} spellings")
        scored = np.isfinite(nll[:, 0])
        return aggregate(plan.table_row[scored], plan.first[scored], nll[scored], plan.rows)


# The development read's scores, under the tags omni's reads of the same rows carry (`casmi.e2s.kread`'s `slice`
# rivals, `casmi.tb.flat_tag`: read/s1_slice_own_rr_sel ...), so the two overlay in TensorBoard.
S1_SCORES = {"own": ("writer_canon", "log p(canonical spelling | spectra, formula)"),
             "pmi": ("writer_pmi", "what the spectra add: log p(structure | spectra, formula) - log p(structure | formula)"),
             "prior": ("writer_prior", "log p(structure | formula), no spectrum: the learned structure prior's ranking"),
             "judge": ("judge", "the judge head's score (trained listwise against rivals; runs with the head only)")}
S1_ROWS = ("Development lists (data/e2s/ksel, the queries omni's val/ reads), each truth against the database structures "
           "of its formula (kread's `slice` rivals: identical rows and metric to omni's tag of this name). {what} of "
           "{score}. sel = mean of the Enveda-180 queries' and the others' means. A rival the writer cannot spell (37 rows) "
           "ranks above the truth; a query without a read scores 0.")


def slice_read(score: np.ndarray, q: np.ndarray, is_true: np.ndarray, e180: np.ndarray) -> dict:
    """RR@25 and P(rank 1) of each query's truth among its other rows (`casmi.e2s.kread.ranks`), split as
    `kread.split` does. An unscored row (no spelling: 37 of the S1 rivals) is ranked above the truth and a query
    whose truth is unscored scores 0, so what the writer cannot read never flatters it."""
    from casmi.e2s.kread import ranks, rr_top1, split

    score = np.where(np.isnan(score) & ~is_true, np.inf, score)
    better, tied, ok = ranks(score, q, is_true, ~is_true, len(e180))
    rr, top1 = rr_top1(better, tied)
    return {"rr": split(np.where(ok, rr, 0.0), e180), "top1": split(np.where(ok, top1, 0.0), e180)}


class S1Read:
    """The trainer's ranking read on the development lists (`s1_table`): per `S1_SCORES` name, RR@25 and top1 split as
    `casmi.e2s.kread.split` does."""

    def __init__(self, reader: ListReader, pack: WriterPack, config: WriterConfig):
        self.reader, store = reader, Candidates(CANDS["s1"])
        t = pl.read_parquet(CANDS["s1"] / "table.parquet")
        qid = t["qid"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
        assert len(bounds) - 1 == t["qid"].n_unique(), "the table's rows are not grouped by query"
        built = json.loads((CANDS["s1"] / "build.json").read_text())["lists_sha256"]
        assert built == _digest(KSEL / "lists.parquet"), "the development lists changed: rerun `score cands --lists s1`"
        s1 = {int(q): (int(mol), np.asarray(rows, np.int64), pool == "e180") for q, mol, rows, pool in
              pack.queries.filter(set="s1").select("qid", "mol", "spectra", "pool").iter_rows()}
        heads = [s1[int(q)] for q in qid[bounds[:-1]]]
        self.q, self.is_true = np.repeat(np.arange(len(heads)), np.diff(bounds)), t["is_true"].to_numpy()
        self.e180 = np.array([h[2] for h in heads])
        formula = np.asarray(pack.m_formula)[[h[0] for h in heads]][self.q]  # every row is of its truth's formula
        self.plan = plan(pack, config, store, store.rows(t["ik14"]), bounds, [h[1] for h in heads], formula, random=False)
        self.plan.batches = list(self.plan.batches)

    def warm(self) -> list[tuple[ScoreStep, torch.Tensor]]:
        """A batch per bucket, for `casmi.cuda_graph.prewarm`."""
        return [(self.reader.steps[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(self.plan.batches)}.items()]

    def __call__(self) -> dict:
        scores = self.reader.read(self.plan)
        return {name: slice_read(scores[key], self.q, self.is_true, self.e180) for name, (key, _) in S1_SCORES.items()
                if name != "judge" or self.reader.judge}


def log_s1(writer, read: dict, step: int) -> None:
    """A development ranking read (`S1Read`) into TensorBoard: read/s1_slice_<score>_<rr|top1>_<part>, and the own
    score's headline again under val/."""
    for name, by_what in read.items():
        score = S1_SCORES[name][1]
        for what, by in by_what.items():
            for part, x in by.items():
                writer.add_scalar(f"read/s1/slice/{name}/{what}/{part}", x, step,
                                  description=S1_ROWS.format(what={"rr": "RR@25", "top1": "P(rank 1)"}[what], score=score))
    own = read.get("judge", read["own"])
    for tag, x in (("sel_slice", own["rr"]["sel"]), ("rr_slice_e180", own["rr"]["e180"]),
                   ("rr_slice_other", own["rr"]["other"]), ("top1_slice", own["top1"]["all"])):
        writer.add_scalar(f"val/{tag}", x, step, description="The read/s1_slice_judge_* value of this name (a run without the judge head: "
                          "read/s1_slice_own_*). omni's val/sel also ranks other-formula and generated rows: compare with "
                          "omni on read/s1_slice_own_rr_sel.")


def dev(args: argparse.Namespace) -> None:
    """A finished or running run's best.pt read on the development lists, into its TensorBoard at its step (the
    trainer writes the same at every read; this is for a finished run trained before it did: a second event file in
    a live run's tb/ hides the trainer's later points unless TensorBoard runs with --reload_multifile=true)."""
    from casmi.tb import SummaryWriter

    model, state, device = _cuda(args.run)
    pack = WriterPack(args.pack)
    with torch.inference_mode():
        read = S1Read(ListReader(model, device), pack, model.config)()
    writer = SummaryWriter(args.run / "tb")
    log_s1(writer, read, state["step"])
    writer.close()
    print(json.dumps({"run": str(args.run), "step": state["step"], "s1": {"slice": read}}, indent=1))


def _cuda(run: Path) -> tuple[Writer, dict, torch.device]:
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native bf16 CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    return *load(run, device), device


def load(run: Path, device: torch.device) -> tuple[Writer, dict]:
    """A run's best.pt as an evaluation model, and its state."""
    state = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = Writer(WriterConfig(**state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state


def board(out: Path, report: dict, step: int, tb: Path) -> None:
    """The W1 report's cells into the run's TensorBoard: `w1/<score>_<cell>` same-formula RR@25 (and `fwd_readout`'s
    on the same rows), `w1_headline/...` W1's headline with the score's same-formula order in place of W1's."""
    from casmi.tb import SummaryWriter

    writer = SummaryWriter(tb)
    same = report["same_formula"]
    for name in same:
        cells = same[name]["all"]["cells"]
        for score, label in (("score", name), ("fwd_readout", "fwd_readout")):
            for cell, v in cells[score].items():
                if v.get("rr25") is not None:
                    writer.add_scalar(f"w1/{label}_{cell.replace('/', '_').replace(' ', '_')}", v["rr25"], step,
                                      description="Same-formula RR@25 on W1's evaluation shortlist rows (casmi.omni.evaluate), "
                                                  "the code and rows omni-full2's W1 report uses.")
    for definition, by in report["headline"]["headline"].items():
        for name, v in by.items():
            writer.add_scalar(f"w1_headline/{definition}_{name}".replace(" ", "_"), v, step)
    writer.close()


def run(args: argparse.Namespace) -> None:
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.omni.evaluate import report as w1_report
    from casmi.omni.evaluate import show
    from casmi.queries import read_queries

    start = time.monotonic()
    out: Path = args.out or args.run / "w1"
    (out / "scores").mkdir(parents=True, exist_ok=True)
    if not (out / "table.parquet").exists():
        (out / "table.parquet").symlink_to(TABLE.resolve())
    model, state, device = _cuda(args.run)
    pack, store = WriterPack(args.pack), Candidates(CANDS["w1"])
    assert pack.vocab.tokens == tuple(state["vocab"]), "the run and the pack disagree on the vocabulary"
    t = pl.read_parquet(TABLE, columns=["qid", "ik14"])
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    assert len(bounds) - 1 == t["qid"].n_unique(), "the table's rows are not grouped by query"
    mol_id = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol = {int(m): (int(mol), np.asarray(rows, np.int64)) for m, mol, rows in
              pack.queries.filter(set="eval").select("mol_id", "mol", "spectra").iter_rows()}
    queries = [by_mol.get(int(mol_id[int(q)])) for q in qid[bounds[:-1]]]
    formula = np.zeros((len(t), pack.m_formula.shape[1]), np.int16)  # every row is of its query's truth's formula
    for g, query in enumerate(queries):
        if query is not None:
            formula[bounds[g]:bounds[g + 1]] = pack.m_formula[query[0]]
    reader = ListReader(model, device)  # a pool each: first batches come in any order
    with usage.Scope() as scope, torch.inference_mode():
        scores = reader.read(plan(pack, model.config, store, cand, bounds, [q and q[1] for q in queries], formula, random=True),
                             log=lambda m: print(f"{m}, {time.monotonic() - start:.0f}s", flush=True))
    for name, x in scores.items():
        t.with_columns(score=pl.Series(x).fill_nan(None)).write_parquet(out / "scores" / f"{name}.parquet")
    record = {"run": str(args.run.resolve()), "step": state["step"], "rows": len(t), "queries": len(queries),
              "queries_unscored": sum(q is None or len(q[1]) == 0 for q in queries), "batches": reader.batches,
              "scored_rows": {k: int(np.isfinite(x).sum()) for k, x in scores.items()}, "gpu_s": reader.gpu_s,
              "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "main": usage.process(), "scope": scope.report()}
    (out / "scores" / "writer.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    result = w1_report(out, [k for k in SCORES if k != "judge" or reader.judge], None)
    (out / "report_writer.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)
    board(out, result, state["step"], args.run / "tb")


def system(args: argparse.Namespace) -> None:
    """W1 with the judge as its stage 2: every row of W1's evaluation shortlist (about 500 a query, of every formula
    stage 1 kept) scored by the judge under its own formula's reading of the query's spectra, and W1's headline
    recomputed with that order (`casmi.e2s.evaluate.replacement`), into OUT and the run's TensorBoard (`w1_system/`).
    The truth's formula is no input. A writer without the head ranks by its likelihood, which is not comparable
    between formulas."""
    from casmi.e2s import evaluate as e2s_eval
    from casmi.queries import read_queries
    from casmi.tb import SummaryWriter

    start = time.monotonic()
    out: Path = args.out or args.run / "w1_all"
    (out / "scores").mkdir(parents=True, exist_ok=True)
    model, state, device = _cuda(args.run)
    pack, store = WriterPack(args.pack), Candidates(CANDS["w1_all"])
    t = pl.read_parquet(e2s_eval.W1_SHORT, columns=["qid", "ik14"]).sort("qid", maintain_order=True)
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    mol_id = dict(read_queries(e2s_eval.SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol = {int(m): np.asarray(rows, np.int64) for m, rows in pack.queries.filter(set="eval").select("mol_id", "spectra").iter_rows()}
    spectra = [by_mol.get(int(mol_id[int(q)])) for q in qid[bounds[:-1]]]
    reader = ListReader(model, device, prior=False)
    with usage.Scope() as scope, torch.inference_mode():
        judge = reader.read(plan(pack, model.config, store, cand, bounds, spectra, store.formula[cand], random=False),
                            log=lambda m: print(f"{m}, {time.monotonic() - start:.0f}s", flush=True))["judge"]
    score = pl.Series(judge).fill_nan(None)
    scores = t.with_columns(score=score, score_non_np=score)
    scores.write_parquet(out / "scores" / "judge.parquet")
    result = e2s_eval.replacement(scores)
    record = {"run": str(args.run.resolve()), "step": state["step"], "judge_head": reader.judge, "rows": len(t),
              "queries": len(spectra), "queries_unscored": sum(q is None or len(q) == 0 for q in spectra),
              "scored_rows": int(np.isfinite(judge).sum()), "batches": reader.batches, "gpu_s": reader.gpu_s,
              "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "main": usage.process(), "scope": scope.report()}
    (out / "report_system.json").write_text(json.dumps(result | {"read": record}, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    print(json.dumps(result["headline"], indent=1))
    with pl.Config(tbl_rows=20, tbl_cols=12):
        print(pl.DataFrame(result["cells"]["rows"]))
    writer = SummaryWriter(args.run / "tb")
    what = ("W1 with the judge as its stage 2: every row of W1's evaluation shortlist (every formula) reordered by the "
            "judge's score, the truth's formula no input (casmi.aligned.score system). `W1` is W1 as served.")
    for definition, by in result["headline"].items():
        for name, x in by.items():
            writer.add_scalar(f"w1_system/{definition}_{'judge' if name == 'new' else name}".replace(" ", "_"), x, state["step"],
                              description=what)
    for row in result["cells"]["rows"]:
        for column, name in (("mrr_w", "judge"), ("mrr_w_W1", "W1")):
            if row[column] is not None:
                writer.add_scalar(f"w1_system_cells/mrr_w_{row['pool']}_{row['cls']}_{name}", row[column], state["step"],
                                  description=what + " Weighted MRR@25 of the cell.")
    writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("cands", "dev", "run", "system"))
    ap.add_argument("--lists", choices=tuple(CANDS), default="w1", help="cands: which lists' candidates")
    ap.add_argument("--run", type=Path, help="run: the writer's run directory (its best.pt)")
    ap.add_argument("--out", type=Path, help="run: where scores/ go (default RUN/w1)")
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "cands":
        cands(args.lists, min(args.workers, 8))
    else:
        {"dev": dev, "run": run, "system": system}[args.stage](args)


if __name__ == "__main__":
    main()
