"""The writer as a scorer: its likelihood of each candidate of W1's evaluation shortlist, read by W1's own report.

    python -m casmi.aligned.score cands                                   # CPU, once: the candidates' spellings
    python -m casmi.aligned.score run --run runs/aligned/NAME [--out DIR]  # GPU (through mlq)
    python -m casmi.omni.evaluate report --out DIR --name writer --name writer_pmi ...   # CPU: the readings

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
from casmi.aligned.wdata import Bucket, _evidence, _targets, bucket_of, fill_query
from casmi.aligned.writer import ABSENT, EVIDENCE, Writer, WriterConfig, teacher_sums
from casmi.batchbuf import layout, views
from casmi.cuda_graph import GraphedStep, StaticBatch, compiled, use_expandable_segments
from casmi.denovo.tokens import Vocab

CANDS = PACK.parent / "cands_w1"
TABLE = PACK.parents[1] / "e2s/omni/w1/table.parquet"
RANDOM = 2  # random spellings per candidate beside the canonical one
SLOTS = 8  # queries a batch can hold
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
    """Per spelling (N, L) of a structure of query `owner`: its summed next-token negative log likelihood with the
    query's spectra and with its formula alone, and its token count, (N, 3) fp32. The queries (`SLOTS` rows of
    formula and evidence) are encoded once."""

    def __init__(self, model: Writer):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.model
        owner, tokens = owner.long(), tokens.long()
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        memory, mask = m.encode(formula, **evidence)
        alone, alone_mask = m.encode_formula(formula)
        remaining = m.heavy(formula)[owner][:, None] - m.token_atoms[inputs].cumsum(1)
        pad = m.config.pad
        with_spectra = teacher_sums(m.decode(inputs, remaining, memory[owner], mask[owner]), targets, pad)
        formula_only = teacher_sums(m.decode(inputs, remaining, alone[owner], alone_mask[owner]), targets, pad)
        return torch.stack([with_spectra[:, 0], formula_only[:, 0], with_spectra[:, 1]], 1)


class ScoreStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device):
        super().__init__(StaticBatch(shape, device), warmup=1)
        self.forward = forward
        self.out = torch.zeros(shape.bucket.rows, 3, device=device)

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
    """The candidates' spellings (`cands`): `ik14` in row order, a candidate's spellings `sp[c]..sp[c + 1]` (each
    `tok[off[s]:off[s + 1]]`), the canonical one first where `canonical[c]`."""

    def __init__(self, path: Path = CANDS):
        t = pl.read_parquet(path / "cands.parquet")
        self.ik14, self.canonical = t["ik14"], t["canonical"].to_numpy()
        self.tok = np.load(path / "sp_tok.npy", mmap_mode="r")
        self.off, self.sp = np.load(path / "sp_off.npy"), np.load(path / "c_sp.npy")


def cands(out: Path, workers: int) -> None:
    """Spell every distinct structure of the table."""
    from casmi.aligned.pack import vocab
    from casmi.omni.evaluate import table

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        t = table().select("ik14", "smiles").unique("ik14", keep="first", maintain_order=True)
        tokens = vocab().tokens
        spelled: dict[int, tuple[list[np.ndarray], bool]] = {}
        pool_usage = usage.Workers()
        tasks = [(i, smiles, RANDOM) for i, smiles in enumerate(t["smiles"].to_list())]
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
        t.select("ik14", spellings=pl.Series(counts.astype(np.int32)),
                 canonical=pl.Series([spelled[i][1] for i in range(len(t))])).write_parquet(out / "cands.parquet")
        report = {"candidates": len(t), "spelled": int((counts > 0).sum()), "spellings": int(counts.sum()),
                  "canonical": int(sum(spelled[i][1] for i in range(len(t)))), "random": RANDOM, "workers": workers,
                  "seconds": time.monotonic() - start, "main": usage.process(), "pool": pool_usage.report()}
    report["scope"] = scope.report()
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def aggregate(table_row: np.ndarray, first: np.ndarray, nll: np.ndarray, rows: int) -> dict[str, np.ndarray]:
    """`SCORES` per table row (NaN: unscored) from per-spelling records: the table row each belongs to, whether it is
    the row's canonical spelling, and (n, 2) negative log likelihoods with spectra and with the formula alone."""
    out = {k: np.full(rows, np.nan) for k in SCORES}
    total = np.full(rows, -np.inf)
    np.logaddexp.at(total, table_row, -nll[:, 0])
    out["writer"] = np.where(np.isfinite(total), total, np.nan)
    out["writer_canon"][table_row[first]] = -nll[first, 0]
    out["writer_prior"][table_row[first]] = -nll[first, 1]
    out["writer_pmi"] = out["writer_canon"] - out["writer_prior"]
    return out


def run(args: argparse.Namespace) -> None:
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.queries import read_queries

    start = time.monotonic()
    out: Path = args.out or args.run / "w1"
    (out / "scores").mkdir(parents=True, exist_ok=True)
    if not (out / "table.parquet").exists():
        (out / "table.parquet").symlink_to(TABLE.resolve())
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native bf16 CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    state = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
    vocab = Vocab(tuple(state["vocab"]))
    config = WriterConfig(**state["config"])
    model = Writer(config, vocab).to(device).eval()
    model.load_state_dict(state["model"])
    pack, store = WriterPack(args.pack), Candidates(args.cands)
    assert pack.vocab == vocab, "the run and the pack disagree on the vocabulary"
    assert json.loads((args.cands / "vocab.json").read_text())["tokens"] == list(vocab.tokens), "the candidates' vocabulary"

    t = pl.read_parquet(TABLE, columns=["qid", "ik14"])
    cand = t.join(pl.DataFrame({"ik14": store.ik14, "c": np.arange(len(store.ik14))}), on="ik14", how="left",
                  maintain_order="left")["c"]
    assert cand.null_count() == 0, "a table row outside the candidates' store: rerun `cands`"
    cand = cand.to_numpy()
    mol_id = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    queries = {int(m): (int(mol), np.asarray(rows, np.int64)[: config.spectra]) for m, mol, rows in
               pack.queries.filter(set="eval").select("mol_id", "mol", "spectra").iter_rows()}
    qid = t["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    assert len(bounds) - 1 == t["qid"].n_unique(), "the table's rows are not grouped by query"

    shapes = [ScoreShape(b, config) for b in BUCKETS]
    forward = compiled(Scorer(model), variants=len(shapes))
    steps = [ScoreStep(forward, s, device) for s in shapes]  # a pool each: the buckets' first batches come in any order
    evidence = _evidence(pack)
    lengths = np.diff(store.off)
    n_spellings = int((store.sp[cand + 1] - store.sp[cand]).sum())
    table_row, first = np.zeros(n_spellings, np.int64), np.zeros(n_spellings, bool)
    nll = np.full((n_spellings, 2), np.nan)
    open_ = [s.empty(vocab.pad) for s in shapes]
    slots: list[dict[int, int]] = [{} for _ in shapes]
    held: list[list[np.ndarray]] = [[] for _ in shapes]  # record positions of each open batch's rows, in row order
    filled = [0] * len(shapes)
    gpu_s, batches, unscored, n = 0.0, 0, 0, 0

    def flush(b: int) -> None:
        nonlocal gpu_s, batches
        if filled[b] == 0:
            return
        tic = time.perf_counter()
        steps[b](torch.from_numpy(open_[b][0]))
        sums = steps[b].out[: filled[b], :2].double().cpu().numpy()
        gpu_s += time.perf_counter() - tic
        nll[np.concatenate(held[b])] = sums
        batches += 1
        open_[b], slots[b], held[b], filled[b] = shapes[b].empty(vocab.pad), {}, [], 0

    with usage.Scope() as scope:
        for g in range(len(bounds) - 1):
            a, z = int(bounds[g]), int(bounds[g + 1])
            query = queries.get(int(mol_id[int(qid[a])]))
            c = cand[a:z]
            counts = store.sp[c + 1] - store.sp[c]
            spellings = np.repeat(store.sp[c], counts) + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
            at = np.arange(n, n + len(spellings))
            table_row[at] = np.repeat(np.arange(a, z), counts)
            first[at] = (spellings == np.repeat(store.sp[c], counts)) & np.repeat(store.canonical[c], counts)
            n += len(spellings)
            if query is None or len(query[1]) == 0:
                unscored += 1
                continue
            mol, spectra = query
            bucket = bucket_of(lengths[spellings], BUCKETS)
            for b in range(len(BUCKETS)):
                todo, where = spellings[bucket == b], at[bucket == b]
                while len(todo):
                    if g not in slots[b]:
                        if len(slots[b]) == SLOTS:
                            flush(b)
                        slot = slots[b][g] = len(slots[b])
                        v = open_[b][1]
                        v["formula"][slot] = pack.m_formula[mol]
                        fill_query(slot, spectra, config.peaks // len(spectra), *evidence, *_targets(v))
                    v = open_[b][1]
                    take = min(len(todo), BUCKETS[b].rows - filled[b])
                    fill_tokens(v["tokens"], v["owner"], filled[b], slots[b][g], store.tok, store.off, todo[:take])
                    held[b].append(where[:take])
                    filled[b] += take
                    todo, where = todo[take:], where[take:]
                    if filled[b] == BUCKETS[b].rows:
                        flush(b)
            if g % 200 == 0:
                print(f"{g}/{len(bounds) - 1} queries, {batches} batches, {time.monotonic() - start:.0f}s", flush=True)
        for b in range(len(BUCKETS)):
            flush(b)
    assert n == n_spellings
    scored = np.isfinite(nll[:, 0])
    scores = aggregate(table_row[scored], first[scored], nll[scored], len(t))
    for name, x in scores.items():
        t.with_columns(score=pl.Series(x).fill_nan(None)).write_parquet(out / "scores" / f"{name}.parquet")
    report = {"run": str(args.run), "step": state["step"], "rows": len(t), "spellings": n_spellings,
              "queries": len(bounds) - 1, "queries_unscored": unscored, "batches": batches,
              "scored_rows": {k: int(np.isfinite(x).sum()) for k, x in scores.items()}, "gpu_s": gpu_s,
              "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "main": usage.process(), "scope": scope.report()}
    (out / "scores" / "writer.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("cands", "run"))
    ap.add_argument("--run", type=Path, help="run: the writer's run directory (its best.pt)")
    ap.add_argument("--out", type=Path, help="run: where scores/ go (default RUN/w1)")
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--cands", type=Path, default=CANDS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "cands":
        cands(args.cands, min(args.workers, 8))
    else:
        run(args)


if __name__ == "__main__":
    main()
