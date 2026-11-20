"""The writer as a scorer: its likelihood of each same-formula candidate of a query's list.

    python -m casmi.aligned.score cands --lists w1|s1                     # CPU, once each: the candidates' spellings
    python -m casmi.aligned.score dev --run runs/aligned/NAME              # GPU: the development read of best.pt
    python -m casmi.aligned.score run --run runs/aligned/NAME [--out DIR]  # GPU (through mlq): W1's shortlist
    python -m casmi.aligned.score cands --lists w1_all                     # CPU, once: W1's whole shortlist
    python -m casmi.omni.evaluate report --out DIR --name writer --name writer_pmi ...   # CPU: more readings
    python -m casmi.aligned.score cands --lists bucket                     # CPU, once: whole same-formula buckets
    python -m casmi.aligned.score run --run runs/aligned/NAME --lists bucket   # GPU (through mlq): RUN/bucket/scores

Three lists. `s1`: the development queries' lists omni's `val/sel` reads (`data/e2s/ksel/lists.parquet`), their rows
of the truth's formula (the truth and the `slice` decoys; `window` rows are other formulas and `generated` rows have
no database structure, and the writer's p(structure | spectra, formula) orders neither against the rest). The
trainer reads these at every development read (`ListReader`, `S1Read`) into TensorBoard's `val/`; a network with a
board (`WriterConfig.board`) also answers each with the list it emits by playing the guessing game (`BoardRead`).
`w1`: below; `run` writes its cells into the run's TensorBoard under `w1/`, beside `fwd_readout`'s on the same rows.
`bucket`: no retrieval in front of the writer. For a fixed draw of evaluation queries (`BUCKET_DRAW`) every identity
the structure database holds of the truth's formula (`casmi.e2s.isomers`' representatives: `bucket` rows), the
truth where the database lacks it, and W1's shortlist rows of that formula that are not among them (generated
structures, tautomeric duplicates), so a query's whole bucket and its shortlist are read in one pass. `run` reads
canonical spellings with spectra only (`writer_canon`) and writes no W1 report: `table.parquet` (qid, ik14, is_true,
row, member, bucket, w1) holds what a reading of the scores needs.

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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from torch import nn

from casmi import usage
from casmi.aligned.pack import MAX_LEN, Acquired, WriterPack, _encode, _init_spell, _spell
from casmi.aligned.pack import OUT as PACK
from casmi.aligned.wdata import Bucket, _acquired, annotate, bucket_of, copy_peaks
from casmi.aligned.writer import ABSENT, EVIDENCE, Writer, WriterConfig, config_of, teacher_sums, token_nll
from casmi.batchbuf import layout, views
from casmi.cuda_graph import GraphedStep, StaticBatch, compiled, use_expandable_segments
from casmi.denovo.tokens import Vocab
from casmi.device import amp_dtype

CANDS = {"w1": PACK.parent / "cands_w1", "s1": PACK.parent / "cands_s1", "w1_all": PACK.parent / "cands_w1_all",
         "bucket": PACK.parent / "cands_bucket"}
KSEL = PACK.parents[1] / "e2s/ksel"
TABLE = PACK.parents[1] / "e2s/omni/w1/table.parquet"
RANDOM = {"w1": 2, "s1": 2, "w1_all": 0, "bucket": 0}  # random spellings per candidate beside the canonical one
# The evaluation queries whose whole buckets are read, per (pool, class): all of them, or a fixed draw of so many.
BUCKET_DRAW = {("np", "C1"): None, ("np", "C2"): None, ("np", "C3"): None, ("pub", "C2"): 300, ("e180", "C2"): 150}
BUCKET_SEED = 0
SLOTS = 64  # hypotheses (a query's spectra under one formula) a batch can hold
SCORES = ("writer", "writer_canon", "writer_prior", "writer_pmi")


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
    hypothesis's evidence and with its formula alone, and its token count, (N, 3) fp32. The hypotheses (`SLOTS` rows
    of formula and evidence: a query's spectra annotated under one formula) are encoded once, with an empty board."""

    def __init__(self, model: Writer, prior: bool = True):
        super().__init__()
        self.model, self.prior = model, prior

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.model
        owner, tokens = owner.long(), tokens.long()
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        memory, mask = m.encode(formula, **evidence)
        with_spectra = m.read(tokens, owner, formula, memory, mask)
        if self.prior:
            alone, alone_mask = m.encode_formula(formula)
            remaining = m.heavy(formula)[owner][:, None] - m.token_atoms[inputs].cumsum(1)
            formula_only = teacher_sums(m.decode(inputs, remaining, alone[owner], alone_mask[owner]), targets, m.config.pad)[:, 0]
        else:  # the formula-only pass left out: its column is not a number
            formula_only = torch.full_like(with_spectra[:, 0], torch.nan)
        return torch.stack([with_spectra[:, 0], formula_only, with_spectra[:, 1]], 1)


class ScoreStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward, self.dtype = forward, amp_dtype(device)
        self.out = torch.zeros(shape.bucket.rows, 3, device=device)

    def _body(self) -> None:
        v = self.batch.views
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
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


def bucket_queries(queries: pl.DataFrame) -> pl.DataFrame:
    """The queries of `BUCKET_DRAW` (rows of `queries` in its order): a cell's draw is a seeded sample of its rows."""
    kept = []
    for (pool, cls), n in BUCKET_DRAW.items():
        cell = queries.filter((pl.col("pool") == pool) & (pl.col("cls") == cls))
        kept.append(cell if n is None or n >= len(cell) else cell.sample(n, seed=BUCKET_SEED))
    return pl.concat(kept).sort("qid")


def bucket_table(queries: pl.DataFrame, store, shortlist: pl.DataFrame, workers: int = 1) -> pl.DataFrame:
    """Per query (qid, key, smiles, formula) its rows, grouped by query: every identity `store`
    (`casmi.e2s.isomers.IsomerStore`) holds of the truth's formula (`bucket`; `row` its representative row, `member`
    whether a natural-product catalogue lists it, `is_true` whether it is the truth under the metric:
    `IsomerStore.rows_of`), then the truth itself where the store lacks it (the query's SMILES, `row` -1), then the
    rows of `shortlist` (qid, ik14, is_true, smiles: one formula a query) whose key is none of those. `w1`: the key is
    on the shortlist. SMILES are the database's as drawn."""
    from casmi.e2s.isomers import COCONUT, LOTUS, _vector

    own = store.rows_of(queries["smiles"].to_list(), workers)
    parts = []
    for q, truth in zip(queries.iter_rows(named=True), own.tolist(), strict=True):
        vector = _vector(q["formula"])
        g = int(store.groups_of(vector)[0]) if vector is not None else -1
        rows = np.arange(store.group_off[g], store.group_off[g] + store.group_rep[g], dtype=np.int64) if g >= 0 else np.zeros(0, np.int64)
        assert truth < 0 or truth in rows, "the truth's database row is outside its formula's bucket"
        part = pl.DataFrame({"ik14": np.asarray(store.ik14[rows]).astype(str), "is_true": rows == truth,
                             "smiles": store.smiles(rows), "row": rows,
                             "member": (np.asarray(store.flags[rows]) & (COCONUT | LOTUS)) != 0},
                            schema_overrides={"ik14": pl.String, "smiles": pl.String})
        if truth < 0:
            assert q["key"][:14] not in part["ik14"], "a database row carries the key of a truth the database lacks"
            part = pl.concat([part, pl.DataFrame({"ik14": [q["key"][:14]], "is_true": [True], "smiles": [q["smiles"]],
                                                  "row": [-1], "member": [False]}, schema=part.schema)])
        parts.append(part.select(pl.lit(q["qid"], pl.UInt32).alias("qid"), pl.all(), bucket=pl.col("row") >= 0))
    held = pl.concat(parts)
    listed = shortlist.select(pl.col("qid").cast(pl.UInt32), "ik14", "is_true", "smiles").join(
        queries.select(pl.col("qid").cast(pl.UInt32)), on="qid", how="semi").unique(["qid", "ik14"], keep="first", maintain_order=True)
    beside = listed.join(held, on=["qid", "ik14"], how="anti").with_columns(
        row=pl.lit(-1, pl.Int64), member=pl.lit(False), bucket=pl.lit(False))
    on_list = listed.select("qid", "ik14", w1=pl.lit(True))
    return pl.concat([held, beside.select(held.columns)]).join(on_list, on=["qid", "ik14"], how="left", maintain_order="left").with_columns(
        pl.col("w1").fill_null(False)).sort("qid", maintain_order=True)


def _digest(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_candidates(out: Path, rows: pl.DataFrame, tokens: tuple[str, ...], random: int, workers: int,
                     formulas: bool = False, spelled: bool = False) -> dict:
    """A candidate store (`Candidates`) at `out` of the distinct structures of `rows` (ik14, smiles; a key's first
    row gives its SMILES): each one's canonical spelling and `random` random ones in the vocabulary `tokens`, RDKit
    once per structure. `formulas`: also each structure's element counts from the rows' `formula`. `spelled`: the
    rows' SMILES are canonical spellings already (no RDKit, no random ones). Returns the store's counts and the
    workers' usage."""
    assert not (spelled and random), "structures given as spellings have no molecule to respell"
    out.mkdir(parents=True, exist_ok=True)
    t = rows.unique("ik14", keep="first", maintain_order=True)
    got: dict[int, tuple[list[np.ndarray], bool]] = {}
    pool_usage = usage.Workers()
    tasks = [(i, smiles, random) for i, smiles in enumerate(t["smiles"].to_list())]
    with mp.get_context("forkserver").Pool(workers, _init_spell, (tokens,)) as pool:
        for i, ids, canonical, used in pool.imap_unordered(_encode if spelled else _spell, tasks, chunksize=512):
            got[i] = (ids, canonical)
            pool_usage.add(used)
    counts = np.array([len(got[i][0]) for i in range(len(t))], np.int64)
    flat = [ids for i in range(len(t)) for ids in got[i][0]]
    np.save(out / "sp_tok.npy", np.concatenate(flat) if flat else np.zeros(0, np.uint8))
    np.save(out / "sp_off.npy", np.concatenate([[0], np.cumsum([len(x) for x in flat])]).astype(np.int64))
    np.save(out / "c_sp.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    (out / "vocab.json").write_text(json.dumps({"tokens": tokens}) + "\n")
    if formulas:
        from casmi.inverse.annotate import formula_counts

        np.save(out / "c_formula.npy", formula_counts(t["formula"].to_list()))
    t.select("ik14", spellings=pl.Series(counts.astype(np.int32)),
             canonical=pl.Series([got[i][1] for i in range(len(t))], dtype=pl.Boolean)).write_parquet(out / "cands.parquet")
    return {"rows": len(rows), "candidates": len(t), "spelled": int((counts > 0).sum()), "spellings": int(counts.sum()),
            "canonical": int(sum(got[i][1] for i in range(len(t)))), "random": random, "workers": workers,
            "pool": pool_usage.report()}


def cands(lists: str, workers: int) -> None:
    """Spell every distinct structure of a list's table; `s1` and `bucket` also write their tables (`s1`: qid, ik14,
    is_true; `bucket`: `bucket_table`'s columns without the SMILES)."""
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
        elif lists == "bucket":
            from casmi.e2s.evaluate import SPLIT_QUERIES
            from casmi.e2s.isomers import IsomerStore
            from casmi.omni.evaluate import table
            from casmi.queries import read_queries

            rows = bucket_table(bucket_queries(read_queries(SPLIT_QUERIES)), IsomerStore.open(unmasked=True), table(), workers)
            rows.drop("smiles").write_parquet(out / "table.parquet")
        else:
            rows = s1_table()
            rows.select("qid", "ik14", "is_true").write_parquet(out / "table.parquet")
        written = write_candidates(out, rows, vocab().tokens, RANDOM[lists], workers, formulas=lists == "w1_all")
        report = {"lists": lists, "lists_sha256": _digest(KSEL / "lists.parquet") if lists == "s1" else None,
                  "queries": rows["qid"].n_unique(), **written, "seconds": time.monotonic() - start, "main": usage.process()}
    report["scope"] = scope.report()
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def aggregate(table_row: np.ndarray, first: np.ndarray, nll: np.ndarray, rows: int) -> dict[str, np.ndarray]:
    """`SCORES` per table row (NaN: unscored) from per-spelling records: the table row each belongs to, whether it is
    the row's canonical spelling, and (n, 2): negative log likelihoods with spectra and with the formula alone."""
    out = {k: np.full(rows, np.nan) for k in SCORES}
    total = np.full(rows, -np.inf)
    np.logaddexp.at(total, table_row, -nll[:, 0])
    out["writer"] = np.where(np.isfinite(total), total, np.nan)
    out["writer_canon"][table_row[first]] = -nll[first, 0]
    out["writer_prior"][table_row[first]] = -nll[first, 1]
    out["writer_pmi"] = out["writer_canon"] - out["writer_prior"]
    return out


@dataclass
class Plan:
    """Lists packed for `ListReader.read`: per spelling record its list row, whether it is the row's canonical
    spelling and its spelling (a row of the store's `off`), and the batches (bucket, buffer, the records of its rows
    in order)."""

    rows: int
    table_row: np.ndarray
    first: np.ndarray
    batches: Iterable[tuple[int, torch.Tensor, np.ndarray]]
    spelling: np.ndarray


def plan(pack: WriterPack | Acquired, config: WriterConfig, store: Candidates, cand: np.ndarray, bounds: np.ndarray,
         spectra: list[np.ndarray | None], formula: np.ndarray, random: bool) -> Plan:
    """Rows bounds[g]:bounds[g + 1] are query g's, each row candidate `cand[row]` of `store` read under the
    hypothesis `formula[row]` (element counts); spectra[g] the query's spectrum rows of `pack` (the store, or any
    spectra selected as it selects its own: `Acquired`; None or empty: the query's rows stay unscored). Without
    `random` only canonical spellings are read (`writer` is then `writer_canon`). The batches are packed as they
    are drawn."""
    assert store.vocab == pack.vocab.tokens, "the candidates and the pack disagree on the vocabulary"
    counts = store.sp[cand + 1] - store.sp[cand] if random else store.canonical[cand].astype(np.int64)
    ends = np.cumsum(counts)
    start = np.repeat(store.sp[cand], counts)
    spellings = start + np.arange(ends[-1]) - np.repeat(ends - counts, counts)
    first = (spellings == start) & np.repeat(store.canonical[cand], counts)
    edges = np.concatenate([[0], ends])[bounds]
    hypothesis = np.unique(formula, axis=0, return_inverse=True)
    return Plan(len(cand), np.repeat(np.arange(len(cand)), counts), first,
                _pack(pack, config, store, spellings, edges, spectra, hypothesis[0], np.repeat(hypothesis[1].ravel(), counts)),
                spellings)


def _pack(pack: WriterPack | Acquired, config: WriterConfig, store: Candidates, spellings: np.ndarray, edges: np.ndarray,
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
        if not len(at):  # a query none of whose candidates has a spelling to read
            continue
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
        self.gpu_s, self.batches = 0.0, 0

    def read(self, plan: Plan, log=None) -> dict[str, np.ndarray]:
        """`SCORES` per list row (NaN: unscored)."""
        nll = np.full((len(plan.table_row), 2), np.nan)
        for i, (b, buf, records) in enumerate(plan.batches):
            tic = time.perf_counter()
            self.steps[b](buf)
            nll[records] = self.steps[b].out[: len(records), :2].double().cpu().numpy()
            self.gpu_s += time.perf_counter() - tic
            self.batches += 1
            if log is not None and i % 500 == 0:
                log(f"{i} batches, {int(np.isfinite(nll[:, 0]).sum())}/{len(nll)} spellings")
        scored = np.isfinite(nll[:, 0])
        return aggregate(plan.table_row[scored], plan.first[scored], nll[scored], plan.rows)


class TokenScorer(nn.Module):
    """`Scorer`'s two passes kept per token: for each spelling (N, L) of hypothesis `owner`, each target token's
    negative log likelihood with the hypothesis's evidence and with its formula alone, (N, L - 1, 2) fp32 (0 past
    the spelling's end). Their sums are `Scorer`'s first two columns; the per-token split is what a listwise head
    reads (which tokens the spectra support beyond the formula)."""

    def __init__(self, model: Writer):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.model
        owner, tokens = owner.long(), tokens.long()
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        remaining = m.heavy(formula)[owner][:, None] - m.token_atoms[inputs].cumsum(1)
        memory, mask = m.encode(formula, **evidence)
        cond = token_nll(m.decode(inputs, remaining, memory[owner], mask[owner]), targets, m.config.pad)
        alone, alone_mask = m.encode_formula(formula)
        prior = token_nll(m.decode(inputs, remaining, alone[owner], alone_mask[owner]), targets, m.config.pad)
        return torch.stack([cond, prior], -1)


class TokenStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None, *, output_dtype=torch.float32):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward, self.dtype = forward, amp_dtype(device)
        self.out = torch.zeros(shape.bucket.rows, shape.bucket.length - 1, 2, device=device, dtype=output_dtype)

    def _body(self) -> None:
        v = self.batch.views
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            self.out.copy_(self.forward(v["tokens"], v["owner"], v["formula"], {k: v[k] for k in EVIDENCE}))


def _prefetch_token_batches(batches, executor):
    """Prepare one pinned input ahead in the original plan order."""
    batches = iter(batches)

    def prepare():
        batch = next(batches, None)
        if batch is not None:
            bucket, wire, records = batch
            return bucket, wire.pin_memory(), records
        return None

    future = executor.submit(prepare)
    while (batch := future.result()) is not None:
        future = executor.submit(prepare)
        yield batch


def _scatter_tokens(out, off, lengths, records, got):
    positions = np.arange(got.shape[1])
    held = positions < lengths[records][:, None]
    out[(off[records][:, None] + positions)[held]] = got[held]


class TokenReader:
    """Per-token negative log likelihoods of lists' spellings (`TokenScorer`), one compiled module and a CUDA graph per
    length bucket. `read` returns them flat, (targets, 2) fp16 (with the spectra, with the formula alone), and the
    offsets of each spelling record's targets (`off[r]:off[r + 1]`, a spelling of L tokens has L - 1); a record the
    plan leaves unread (its query has no spectra, or its spelling no bucket) keeps NaN."""

    def __init__(self, model: Writer, device: torch.device, pool=lambda: None, *, overlap: bool = True):
        forward = compiled(TokenScorer(model), variants=len(BUCKETS))
        dtype = torch.float16 if overlap else torch.float32
        self.steps = [TokenStep(forward, ScoreShape(b, model.config), device, pool, output_dtype=dtype)
                      for b in BUCKETS]
        self.overlap = overlap
        self.gpu_s, self.batches = 0.0, 0

    def read(self, plan: Plan, store: Candidates, log=None, *, profile=None) -> tuple[np.ndarray, np.ndarray]:
        lengths = np.diff(store.off)[plan.spelling] - 1
        off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        out = np.full((off[-1], 2), np.nan, np.float16)
        buckets = [dict(batches=0, target_slots=0, input_wait_s=0., warm_s=0., capture_s=0., steady_s=0.,
                        output_wait_s=0., scatter_s=0.) for _ in BUCKETS] if profile is not None else None
        stamps = []
        pending = None
        if self.overlap:
            size = max(step.out.numel() for step in self.steps)
            buffers = [(torch.empty(size, dtype=torch.float16, pin_memory=True), torch.cuda.Event())
                       for _ in range(2)]

        def retire(bucket, records, values, event=None):
            before = time.perf_counter()
            if event is not None:
                event.synchronize()
            copied = time.perf_counter()
            _scatter_tokens(out, off, lengths, records, values.numpy())
            after = time.perf_counter()
            if buckets is not None:
                buckets[bucket]["output_wait_s"] += copied - before
                buckets[bucket]["scatter_s"] += after - copied
            return after

        context = ThreadPoolExecutor(max_workers=1) if self.overlap else nullcontext()
        with context as executor:
            batches = _prefetch_token_batches(plan.batches, executor) if executor is not None else plan.batches
            after = time.perf_counter()
            for i, (b, buf, records) in enumerate(batches):
                tic = time.perf_counter()
                step = self.steps[b]
                sample = False
                if buckets is not None:
                    stats = buckets[b]
                    stats["input_wait_s"] += tic - after
                    stats["batches"] += 1
                    stats["target_slots"] += step.out.numel() // 2
                    phase = "steady_s" if step.graph is not None else "warm_s" if step.calls == 0 else "capture_s"
                    sample = phase == "steady_s" and stats["batches"] % 16 == 0
                    if sample:
                        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        begin.record()
                        stamps.append((b, begin, end))
                step(buf)
                if sample:
                    end.record()
                if buckets is not None and phase != "steady_s":
                    torch.cuda.current_stream().synchronize()
                ready = time.perf_counter()
                result = step.out[: len(records)]
                if self.overlap:
                    host, event = buffers[i % len(buffers)]
                    view = host[: result.numel()].view(result.shape)
                    # Same stream as replay. The next replay cannot overwrite the source
                    # until this copy is complete. Retire the previous slot after enqueueing.
                    view.copy_(result, non_blocking=True)
                    event.record()
                    if pending is not None:
                        retire(*pending)
                    pending = b, records, view, event
                else:
                    host = result.half().cpu()
                    if buckets is not None:
                        buckets[b]["output_wait_s"] += time.perf_counter() - ready
                    retire(b, records, host)
                after = time.perf_counter()
                self.gpu_s += after - tic
                if buckets is not None:
                    stats[phase] += (after if phase == "steady_s" else ready) - tic
                self.batches += 1
                if log is not None and i % 500 == 0:
                    log(f"{i} batches")
        if pending is not None:
            tic = time.perf_counter()
            self.gpu_s += retire(*pending) - tic
        if profile is not None:
            for b, stats in enumerate(buckets):
                gpu_ms = [a.elapsed_time(z) for k, a, z in stamps if k == b]
                stats["sampled_replay_ms"] = float(np.median(gpu_ms)) if gpu_ms else None
                stats["sampled_batches"] = len(gpu_ms)
            profile["estimated_device_s"] = sum(
                (stats["sampled_replay_ms"] or 0) * stats["batches"] / 1000 for stats in buckets
            )
            profile["buckets"] = buckets
        return out, off


POOL = 16  # a query's candidates the game is played over: its best by the empty-board likelihood
TURNS = 5  # guesses played out (ranks 1-5 hold most of a reciprocal rank); the rest follow in the last turn's order


@dataclass(frozen=True)
class GameBucket:
    length: int  # tokens, BOS and EOS included
    queries: int

    def fields(self, c: WriterConfig) -> dict:
        return Bucket(self.length, self.queries, 0).fields(c) | {
            "tokens": (np.uint8, (self.queries, POOL, self.length)), "slot": (np.uint8, (self.queries, c.board)),
            "ruled": (np.uint8, (self.queries, c.board))}


GAME_BUCKETS = (GameBucket(56, 64), GameBucket(88, 40), GameBucket(MAX_LEN, 20))


class Turn(nn.Module):
    """A turn's reading: each pool entry's log likelihood given the query's spectra and a board. tokens (Q, `POOL`, L)
    canonical spellings (an all-padding row: no entry; its number means nothing); `slot` (Q, G) the pool entries on
    the board and `ruled` (Q, G) whether each was ruled out. (Q, `POOL`) fp32."""

    def __init__(self, model: Writer):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, formula: torch.Tensor, evidence: dict[str, torch.Tensor], slot: torch.Tensor,
                ruled: torch.Tensor) -> torch.Tensor:
        m = self.model
        queries, pool, length = tokens.shape
        tokens = tokens.long()
        board = tokens.gather(1, slot.long()[..., None].expand(-1, -1, length))
        memory, mask = m.encode(formula, **evidence, board=board, ruled=ruled)
        own = torch.arange(queries, device=tokens.device).repeat_interleave(pool)
        return -m.read(tokens.flatten(0, 1), own, formula, memory, mask)[:, 0].view(queries, pool)


class TurnStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward, self.dtype = forward, amp_dtype(device)
        self.out = torch.zeros(shape.bucket.queries, POOL, device=device)

    def _body(self) -> None:
        v = self.batch.views
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            self.out.copy_(self.forward(v["tokens"], v["formula"], {k: v[k] for k in EVIDENCE}, v["slot"], v["ruled"]))


def play(turn, real: np.ndarray, board: int, turns: int = TURNS) -> tuple[np.ndarray, np.ndarray]:
    """The guessing game over pools given in the order of their empty-board likelihood. `real` (Q, P): the entries
    that exist; `turn(slot, ruled)` -> (Q, P) scores given boards holding pool entries `slot` (Q, `board`), those of
    `ruled` ruled out. The board starts as the pool's first `board` entries, all open. Each turn's guess is the
    best-scored entry not yet guessed; it is then ruled out on the board, taking the last open slot (the open entry
    the empty-board reading liked least) if it was not there. After `turns` guesses the rest follow in the last turn's
    order. Returns each entry's place in the emitted list (0 first) and the first turn's scores (-inf: no entry)."""
    q, p = real.shape
    assert turns <= board <= p, "every guess must fit the board"
    rows, slots = np.arange(q), np.arange(board)
    slot, ruled = np.tile(slots, (q, 1)), np.zeros((q, board), bool)
    made, place = ~real, np.full((q, p), p)
    for t in range(turns):
        score = np.where(made, -np.inf, turn(slot, ruled))
        if t == 0:
            first = score
        g = score.argmax(1)
        live = ~made[rows, g]  # an entry was left to guess
        place[rows[live], g[live]] = t
        made[rows[live], g[live]] = True
        swap = live & ~(slot == g[:, None]).any(1)
        slot[rows[swap], np.where(ruled, -1, slots).max(1)[swap]] = g[swap]
        ruled |= (slot == g[:, None]) & live[:, None]
    rest = np.argsort(np.where(made, np.inf, -score), axis=1, kind="stable")
    after = np.empty_like(rest)
    after[rows[:, None], rest] = np.arange(p)
    return np.where(place < p, place, turns + after), first


class BoardRead:
    """The list a network with a board emits for each query of given lists, by playing the guessing game (`play`)
    over the query's `POOL` best candidates under the empty board; candidates outside the pool keep their
    empty-board order below it. One compiled `Turn` and a CUDA graph per `GAME_BUCKETS` shape (into `pool()`)."""

    def __init__(self, model: Writer, device: torch.device, pool=lambda: None):
        assert model.config.board >= TURNS, "the network has no board to play on"
        forward = compiled(Turn(model), variants=len(GAME_BUCKETS))
        self.config = model.config
        self.shapes = [ScoreShape(b, model.config) for b in GAME_BUCKETS]
        self.steps = [TurnStep(forward, s, device, pool) for s in self.shapes]

    def batches(self, pack: WriterPack, store: Candidates, pools: list[np.ndarray], spectra: list[np.ndarray],
                formula: np.ndarray) -> Iterator[tuple[int, np.ndarray, dict, np.ndarray]]:
        """(bucket, buffer, its views, the queries of its rows) over queries with pools: `pools[g]` query g's
        candidate rows of `store` (canonically spelled) in the order of their empty-board likelihood, at most `POOL`;
        `spectra[g]` its pack spectrum rows, `formula[g]` its element counts."""
        acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
        deltas, lengths = np.asarray(pack.adduct_deltas), np.diff(store.off)
        longest = np.array([lengths[store.sp[c]].max() if len(c) else 0 for c in pools])
        bucket = bucket_of(longest, GAME_BUCKETS)
        for b, shape in enumerate(self.shapes):
            mine = np.flatnonzero((bucket == b) & (longest > 0))
            for a in range(0, len(mine), GAME_BUCKETS[b].queries):
                part = mine[a:a + GAME_BUCKETS[b].queries]
                buf, v = shape.empty(pack.vocab.pad)
                for i, g in enumerate(part):
                    rows = np.asarray(spectra[g], np.int64)[: self.config.spectra]
                    v["formula"][i] = formula[g]
                    copy_peaks(i, rows, self.config.peaks // len(rows), *acquired, *_acquired(v))
                    annotate(v, i, formula[g], deltas)
                    for j, s in enumerate(store.sp[pools[g]]):
                        v["tokens"][i, j, :lengths[s]] = store.tok[store.off[s]:store.off[s + 1]]
                yield b, buf, v, part

    def read(self, pack: WriterPack, store: Candidates, pools: list[np.ndarray], spectra: list[np.ndarray],
             formula: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Per query: each pool entry's place in the emitted list (0 first), and its first-turn score (the pool read
        once, against a board of its best `config.board`, all open)."""
        place, first = [np.arange(len(c)) for c in pools], [np.zeros(len(c)) for c in pools]
        for b, buf, v, part in self.batches(pack, store, pools, spectra, formula):
            step, host = self.steps[b], torch.from_numpy(buf)

            def turn(slot: np.ndarray, ruled: np.ndarray) -> np.ndarray:
                v["slot"][:], v["ruled"][:] = slot, ruled  # noqa: B023 (called within this iteration)
                step(host)  # noqa: B023
                return step.out.double().cpu().numpy()  # noqa: B023

            placed, score = play(turn, v["tokens"][:, :, 0] != pack.vocab.pad, self.config.board)
            for i, g in enumerate(part):
                place[g], first[g] = placed[i, :len(pools[g])], score[i, :len(pools[g])]
        return place, first

    def warm(self, pack: WriterPack, store: Candidates, pools: list[np.ndarray], spectra: list[np.ndarray],
             formula: np.ndarray) -> list[tuple[TurnStep, torch.Tensor]]:
        """A batch per bucket, for `casmi.cuda_graph.prewarm`: queries whose pools fit the shortest bucket fit all."""
        lengths = np.diff(store.off)
        short = [g for g, c in enumerate(pools) if len(c) and lengths[store.sp[c]].max() <= GAME_BUCKETS[0].length]
        assert short, "no query's pool fits the shortest bucket"
        _, buf, v, _ = next(self.batches(pack, store, [pools[g] for g in short], [spectra[g] for g in short], formula[short]))
        out = []
        for step, shape in zip(self.steps, self.shapes, strict=True):
            wide, w = shape.empty(pack.vocab.pad)
            n = min(len(v["formula"]), len(w["formula"]))
            for k in w:
                if k == "tokens":
                    w[k][:n, :, :v[k].shape[2]] = v[k][:n]
                elif k != "slot":
                    w[k][:n] = v[k][:n]
            w["slot"][:] = np.arange(self.config.board)
            out.append((step, torch.from_numpy(wide)))
        return out


# The development read's scores, under the tags omni's reads of the same rows carry (`casmi.e2s.kread`'s `slice`
# rivals, `casmi.tb.flat_tag`: read/s1_slice_own_rr_sel ...), so the two overlay in TensorBoard.
S1_SCORES = {"own": "log p(canonical spelling | spectra, formula)",
             "pmi": "what the spectra add: log p(structure | spectra, formula) - log p(structure | formula)",
             "prior": "log p(structure | formula), no spectrum: the learned structure prior's ranking",
             "board": f"log p(structure | spectra, formula, a board of the query's best {{board}} candidates by `own`, all "
                      f"open), over its best {POOL} by `own`; the rest keep `own`'s order below (runs with a board only)",
             "seq": f"the list the network emits by playing the guessing game over its best {POOL} candidates by `own`: "
                    f"each of {TURNS} guesses its likeliest structure given the board, then ruled out; the rest in the last "
                    f"turn's order, then `own`'s (runs with a board only)"}
S1_KEYS = {"own": "writer_canon", "pmi": "writer_pmi", "prior": "writer_prior"}
S1_ROWS = ("Development lists (data/e2s/ksel, the queries omni's val/ reads), each truth against the database structures "
           "of its formula (kread's `slice` rivals: identical rows and metric to omni's tag of this name). {what} of "
           "{score}. sel = mean of the Enveda-180 queries' and the others' means. A rival the writer cannot spell (37 rows) "
           "ranks above the truth; a query without a read scores 0.")


def slice_ranks(score: np.ndarray, q: np.ndarray, is_true: np.ndarray, queries: int) -> dict[str, np.ndarray]:
    """Per query, RR@25 and P(rank 1) of its truth among its other rows (`casmi.e2s.kread.ranks`). An unscored row
    (no spelling: 37 of the S1 rivals) is ranked above the truth and a query whose truth is unscored scores 0, so
    what the writer cannot read never flatters it."""
    from casmi.e2s.kread import ranks, rr_top1

    score = np.where(np.isnan(score) & ~is_true, np.inf, score)
    better, tied, ok = ranks(score, q, is_true, ~is_true, queries)
    rr, top1 = rr_top1(better, tied)
    return {"rr": np.where(ok, rr, 0.0), "top1": np.where(ok, top1, 0.0)}


def split_ranks(ranks: dict[str, np.ndarray], e180: np.ndarray) -> dict:
    """Per-query reads as `kread.split` means them."""
    from casmi.e2s.kread import split

    return {k: split(x, e180) for k, x in ranks.items()}


def slice_read(score: np.ndarray, q: np.ndarray, is_true: np.ndarray, e180: np.ndarray) -> dict:
    return split_ranks(slice_ranks(score, q, is_true, len(e180)), e180)


def pools_of(score: np.ndarray, bounds: np.ndarray, size: int = POOL) -> list[np.ndarray]:
    """Per query (rows bounds[g]:bounds[g + 1]): its `size` best scored rows, best first."""
    out = []
    for a, z in zip(bounds[:-1], bounds[1:], strict=True):
        at = a + np.flatnonzero(np.isfinite(score[a:z]))
        out.append(at[np.argsort(-score[at], kind="stable")[:size]])
    return out


def listed(score: np.ndarray, pools: list[np.ndarray], place: list[np.ndarray]) -> np.ndarray:
    """A score per row that orders each query's rows as its emitted list does: the pool's rows by `place`, above every
    other row, which keep `score`'s order. Unscored rows stay unscored."""
    out = score.copy()
    for at, where in zip(pools, place, strict=True):
        if len(at):
            out[at] = score[at[0]] + 1.0 + len(at) - where  # the pool is in `score`'s order: at[0] is the query's best
    return out


class S1Read:
    """The trainer's ranking read on the development lists (`s1_table`): per `S1_SCORES` name, RR@25 and top1 split as
    `casmi.e2s.kread.split` does. With `game` (a network with a board) also the list it emits."""

    def __init__(self, reader: ListReader, pack: WriterPack, config: WriterConfig, game: BoardRead | None = None):
        self.reader, self.game, self.pack, self.store = reader, game, pack, Candidates(CANDS["s1"])
        t = pl.read_parquet(CANDS["s1"] / "table.parquet")
        qid = t["qid"].to_numpy()
        self.bounds = bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
        assert len(bounds) - 1 == t["qid"].n_unique(), "the table's rows are not grouped by query"
        built = json.loads((CANDS["s1"] / "build.json").read_text())["lists_sha256"]
        assert built == _digest(KSEL / "lists.parquet"), "the development lists changed: rerun `score cands --lists s1`"
        s1 = {int(q): (int(mol), np.asarray(rows, np.int64), pool == "e180") for q, mol, rows, pool in
              pack.queries.filter(set="s1").select("qid", "mol", "spectra", "pool").iter_rows()}
        heads = [s1[int(q)] for q in qid[bounds[:-1]]]
        self.q, self.is_true = np.repeat(np.arange(len(heads)), np.diff(bounds)), t["is_true"].to_numpy()
        self.e180 = np.array([h[2] for h in heads])
        self.qid = qid[bounds[:-1]]
        self.cand, self.spectra = self.store.rows(t["ik14"]), [h[1] for h in heads]
        self.formula = np.asarray(pack.m_formula)[[h[0] for h in heads]]  # every row is of its truth's formula
        self.plan = plan(pack, config, self.store, self.cand, bounds, self.spectra, self.formula[self.q], random=False)
        self.plan.batches = list(self.plan.batches)

    def _pools(self, score: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Each read query's pool as table rows and as candidates of the store."""
        rows = [at if len(sp) else at[:0] for at, sp in zip(pools_of(score, self.bounds), self.spectra, strict=True)]
        return rows, [self.cand[at] for at in rows]

    def warm(self) -> list[tuple[GraphedStep, torch.Tensor]]:
        """A batch per bucket, for `casmi.cuda_graph.prewarm`."""
        out = [(self.reader.steps[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(self.plan.batches)}.items()]
        if self.game is not None:  # any pools warm the game's graphs: here each query's first scoreable rows
            canonical = np.where(self.store.canonical[self.cand], 0.0, np.nan)
            out += self.game.warm(self.pack, self.store, self._pools(canonical)[1], self.spectra, self.formula)
        return out

    def per_query(self) -> dict[str, dict[str, np.ndarray]]:
        """Per score name, each query's RR@25 and P(rank 1) (`slice_ranks`): what a paired comparison of two reads needs."""
        scores = self.reader.read(self.plan)
        scores = {name: scores[key] for name, key in S1_KEYS.items()}
        if self.game is not None:
            rows, pools = self._pools(scores["own"])
            place, first = self.game.read(self.pack, self.store, pools, self.spectra, self.formula)
            scores["seq"] = listed(scores["own"], rows, place)
            scores["board"] = listed(scores["own"], rows, [np.argsort(np.argsort(-x, kind="stable"), kind="stable") for x in first])
        return {name: slice_ranks(x, self.q, self.is_true, len(self.e180)) for name, x in scores.items()}

    def __call__(self) -> dict:
        return {name: split_ranks(read, self.e180) for name, read in self.per_query().items()}


def log_s1(writer, read: dict, step: int, board: int = 0) -> None:
    """A development ranking read (`S1Read`) into TensorBoard: read/s1_slice_<score>_<rr|top1>_<part>, and under val/
    the headline again: the emitted list's (`seq`) for a network with a board, else the own score's."""
    for name, by_what in read.items():
        score = S1_SCORES[name].format(board=board)
        for what, by in by_what.items():
            for part, x in by.items():
                writer.add_scalar(f"read/s1/slice/{name}/{what}/{part}", x, step,
                                  description=S1_ROWS.format(what={"rr": "RR@25", "top1": "P(rank 1)"}[what], score=score))
    own = read.get("seq", read["own"])
    for tag, x in (("sel_slice", own["rr"]["sel"]), ("rr_slice_e180", own["rr"]["e180"]),
                   ("rr_slice_other", own["rr"]["other"]), ("top1_slice", own["top1"]["all"])):
        writer.add_scalar(f"val/{tag}", x, step, description="The read/s1_slice_seq_* value of this name (a run without a board: "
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
        read = S1Read(ListReader(model, device), pack, model.config, BoardRead(model, device) if model.config.board else None)()
    writer = SummaryWriter(args.run / "tb")
    log_s1(writer, read, state["step"], model.config.board)
    writer.close()
    print(json.dumps({"run": str(args.run), "step": state["step"], "s1": {"slice": read}}, indent=1))


def _cuda(run: Path) -> tuple[Writer, dict, torch.device]:
    """A run's best.pt on the GPU, read in `casmi.device.amp_dtype`'s precision: bf16 as trained, fp16 on a GPU
    without native bf16 (the competition's T4; ABLATIONS.md 2026-11-17 for the difference)."""
    use_expandable_segments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    return *load(run, device), device


def load(run: Path, device: torch.device) -> tuple[Writer, dict]:
    """A run's best.pt as an evaluation model, and its state."""
    state = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state


def board(out: Path, report: dict, step: int, tb: Path) -> None:
    """The W1 report's cells into the run's TensorBoard: `w1/<score>_<cell>` same-formula RR@25 (and `fwd_readout`'s
    on the same rows), `w1_headline/...` W1's headline with the score's same-formula order in place of W1's."""
    from casmi.tb import SummaryWriter

    writer = SummaryWriter(tb)
    same = report["same_formula"]
    for name in SCORES:  # `same` also holds the paired comparisons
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
    lists: str = args.lists
    assert lists in ("w1", "bucket"), "run reads W1's truth-formula shortlist rows (w1) or whole buckets (bucket)"
    table = TABLE if lists == "w1" else CANDS[lists] / "table.parquet"
    out: Path = args.out or args.run / lists
    (out / "scores").mkdir(parents=True, exist_ok=True)
    if not (out / "table.parquet").exists():
        (out / "table.parquet").symlink_to(table.resolve())
    model, state, device = _cuda(args.run)
    pack, store = WriterPack(args.pack), Candidates(CANDS[lists])
    assert pack.vocab.tokens == tuple(state["vocab"]), "the run and the pack disagree on the vocabulary"
    t = pl.read_parquet(table, columns=["qid", "ik14"])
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
    whole = lists == "bucket"  # canonical spellings with spectra, one decoder pass a row: the ranking score alone
    reader = ListReader(model, device, prior=not whole)  # a pool each: first batches come in any order
    with usage.Scope() as scope, torch.inference_mode():
        scores = reader.read(plan(pack, model.config, store, cand, bounds, [q and q[1] for q in queries], formula,
                                  random=RANDOM[lists] > 0),
                             log=lambda m: print(f"{m}, {time.monotonic() - start:.0f}s", flush=True))
    if whole:
        scores = {"writer_canon": scores["writer_canon"]}
    for name, x in scores.items():
        t.with_columns(score=pl.Series(x).fill_nan(None)).write_parquet(out / "scores" / f"{name}.parquet")
    record = {"run": str(args.run.resolve()), "step": state["step"], "lists": lists, "rows": len(t), "queries": len(queries),
              "queries_unscored": sum(q is None or len(q[1]) == 0 for q in queries), "batches": reader.batches,
              "scored_rows": {k: int(np.isfinite(x).sum()) for k, x in scores.items()}, "gpu_s": reader.gpu_s,
              "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "main": usage.process(), "scope": scope.report()}
    (out / "scores" / "writer.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    if whole:
        return
    result = w1_report(out, list(SCORES), None)
    (out / "report_writer.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)
    board(out, result, state["step"], args.run / "tb")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("cands", "dev", "run"))
    ap.add_argument("--lists", choices=tuple(CANDS), default="w1", help="cands: which lists' candidates; run: w1 or bucket")
    ap.add_argument("--run", type=Path, help="run: the writer's run directory (its best.pt)")
    ap.add_argument("--out", type=Path, help="run: where scores/ go (default RUN/<lists>)")
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "cands":
        cands(args.lists, min(args.workers, 8))
    else:
        {"dev": dev, "run": run}[args.stage](args)


if __name__ == "__main__":
    main()
