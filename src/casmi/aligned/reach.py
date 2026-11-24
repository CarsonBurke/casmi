"""Reach of the writer: does it write a held-out query's structure, and at what rank (invoke through mlq).

    python -m casmi.aligned.reach --run runs/aligned/NAME --set eval|s1 --out DIR [--formula-only] [--draws 1024]
    python -m casmi.aligned.reach --run runs/aligned/NAME --set holdout [--holdout FILE] --out DIR   # a hold-out's read

Per query, under its true formula: `draws` formula-constrained samples at temperature 1 from the query's memory (its
first `config.spectra` spectra; with `--formula-only` the formula token alone, the control that reads what the
structure prior reaches without spectra). A structure's score is the log of the summed probability of its distinct
sampled spellings. Its rank is its place among the distinct valid structures (RDKit parses it, its formula is the
query's) by score; the truth's is found by metric key, computed only for structures sharing the truth's skeleton.
Tautomers of one metric key above the truth each take a rank, so ranks are slightly pessimistic.

An invocation decodes for `--minutes` and keeps its queries' records (OUT/parts: NNN.parquet, and NNN.json, the
checkpoint step, hold-out and draws it was read under, which every later invocation must share); the same command
resumes, and the last one writes the outputs.

Reach@k is the share of queries whose truth has rank <= k, per pool and class; a query the pack has no spectrum for
counts as unreached in the spectral arm.

Outputs (OUT): rows.parquet (per query: qid, pool, cls, rank (null: not written), complete, valid, distinct, and the
`KEEP` best structures with scores), report.json (reach per cell, decode seconds, CPU); for the evaluation queries
also `casmi.aligned.reads`' tables, and those into the run's TensorBoard (`reads.board`: reach/, reach_outside_w1/ ...).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.holdout import NOVEL_Z, digest, queries
from casmi.aligned.pack import OUT as PACK
from casmi.aligned.pack import STRUCTURES, WriterPack
from casmi.aligned.wdata import evidence_rows
from casmi.aligned.writer import Writer, config_of, evidence_fields
from casmi.cuda_graph import compiled
from casmi.denovo.fast_decode import DecodeWorkspace
from casmi.denovo.tokens import Vocab
from casmi.device import inference_autocast_dtype, require_fp32_matmul

KS = (1, 10, 128, 1000)
KEEP = 256  # structures kept per query for later scoring
CHUNK = 23  # decode steps per graph replay; 161 = 7 x 23 steps cover the longest structure
ENCODE = 64  # queries encoded at a time


def _init(tokens: tuple[str, ...]) -> None:
    global _VOCAB
    _VOCAB = Vocab(tokens)


def structures(ids: np.ndarray, scores: np.ndarray, done: np.ndarray, formula: str) -> tuple[list[tuple[float, str]], int, int]:
    """A query's samples (`Decoder.read`) as its distinct valid structures, best first: (score, canonical SMILES) of
    each one RDKit parses with the formula `formula`, the score the log of the summed probability of its distinct
    sampled spellings. And the counts of distinct ended spellings and of the valid ones. Needs `_init`."""
    from casmi.chem import parse_formula
    from casmi.denovo.chemistry import _canonical_formula

    expected = tuple(sorted(parse_formula(formula).items()))
    spelled: dict[bytes, float] = {}
    for row, score, ok in zip(ids, scores.tolist(), done.tolist(), strict=True):
        if ok:  # up to its end token: what follows depends on when the round stopped
            spelled[row[: int((row == _VOCAB.eos).argmax()) + 1].tobytes()] = score
    total: dict[str, list[float]] = {}
    valid = 0
    for raw, score in spelled.items():
        chemistry = _canonical_formula(_VOCAB.decode(np.frombuffer(raw, np.uint8)))
        if chemistry is not None and chemistry[1] == expected:
            valid += 1
            total.setdefault(chemistry[0], []).append(score)
    ordered = sorted(((float(np.logaddexp.reduce(s)), smiles) for smiles, s in total.items()), reverse=True)
    return ordered, len(spelled), valid


def rank_truth(task: tuple) -> dict:
    """One query's samples to its record. task: qid, ids (draws, L) uint8, scores (draws,), done (draws,), formula,
    truth SMILES, truth metric key."""
    from casmi.chem import metric_key
    from casmi.structure.skeleton import skeleton_digest

    qid, ids, scores, done, formula, truth, key = task
    ordered, spelled, valid = structures(ids, scores, done, formula)
    skeleton = skeleton_digest(truth)
    rank = next((i + 1 for i, (_, smiles) in enumerate(ordered)
                 if skeleton_digest(smiles) == skeleton and metric_key(smiles) == key), None)
    return {"qid": qid, "rank": rank, "complete": int(done.sum()), "distinct_spellings": spelled,
            "valid_spellings": valid, "distinct": len(ordered), "smiles": [s for _, s in ordered[:KEEP]],
            "score": [x for x, _ in ordered[:KEEP]], "usage": usage.process()}


def sample(ws: DecodeWorkspace, heavy: torch.Tensor, rounds: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`rounds` widths of samples under heavy-atom counts `heavy` from the workspace's current memory: token ids,
    log probabilities, and whether each sequence ended. A round stops once every sequence has ended."""
    ws.capture(heavy)
    ids, scores, done = [], [], []
    for _ in range(rounds):
        ws.reset(heavy)
        for _ in range((ws.length - 1) // ws.graph_chunk):
            ws.graph.replay()
            if bool(ws.done.all()):
                break
        ids.append(ws.ids.to(torch.uint8).cpu().numpy())
        scores.append(ws.score.cpu().numpy())
        done.append(ws.done.cpu().numpy())
    return np.concatenate(ids), np.concatenate(scores), np.concatenate(done)


class Decoder:
    """A writer's formula-constrained samples, a query at a time on one decode workspace (one compiled graph for
    every query; the sampling stream is seeded once, so a run's samples follow from its queries' order).

    `read` yields, for each query of `todo` in order, (query, token ids (draws, L) uint8, log probabilities (draws,),
    ended (draws,)): `draws` rounded up to whole widths of samples at temperature 1 under the query's formula, from
    its memory. Autocast is the device's (`casmi.device.amp_dtype`); call under `torch.inference_mode`."""

    def __init__(self, model: Writer, vocab: Vocab, width: int = 512, formula_only: bool = False, *,
                 fp32: bool = False):
        self.model, self.vocab, self.width, self.formula_only = model, vocab, width, formula_only
        self.device = next(model.parameters()).device
        self.fp32 = fp32
        self.dtype = inference_autocast_dtype(self.device, fp32=fp32)
        self.encode = compiled(model.encode_formula if formula_only else model.encode, variants=8, fullgraph=True,
                               dynamic=None)  # automatic dynamic over the formulas' lengths
        self.ws: DecodeWorkspace | None = None
        self.seconds = 0.0  # in the decode itself

    def read(self, formula: np.ndarray, evidence: Callable[[np.ndarray], dict[str, np.ndarray]] | None, draws: int,
             todo: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """formula: (n, E) element counts, a query a row; evidence(queries): the `EVIDENCE` arrays of those queries
        (unused when the decoder reads the formula alone)."""
        model = self.model
        counts = torch.as_tensor(formula, device=self.device)
        heavy = model.heavy(counts)
        rounds = -(-draws // self.width)
        for a in range(0, len(todo), ENCODE):
            part = np.asarray(todo[a:a + ENCODE])
            if self.fp32:
                require_fp32_matmul(self.device)
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None):
                if self.formula_only:
                    memory, mask = self.encode(counts[part])
                else:
                    rows = evidence(part)
                    memory, mask = self.encode(counts[part], **{k: torch.as_tensor(rows[k], device=self.device) for k in evidence_fields(model.config)})
            memory, mask = memory.clone(), mask.clone()
            for j, i in enumerate(part.tolist()):
                if self.ws is None:
                    self.ws = DecodeWorkspace(model, self.vocab, memory[j:j + 1], mask[j:j + 1], model.token_atoms, self.width,
                                              model.config.max_len, "sample", graph_chunk=CHUNK, fp32=self.fp32)
                    self.ws.rng.manual_seed(0)
                else:
                    self.ws.update_memory(memory[j:j + 1], mask[j:j + 1])
                t = time.perf_counter()
                out = sample(self.ws, heavy[i:i + 1], rounds)
                self.seconds += time.perf_counter() - t
                yield i, *out


def summarise(rows: pl.DataFrame) -> dict:
    out = {}
    cells = rows.with_columns(cell=pl.col("pool") + pl.lit(" ") + pl.col("cls")).partition_by("cell", as_dict=True)
    for (cell,), part in sorted(cells.items()):
        rank = part["rank"].fill_null(1 << 30).to_numpy()
        out[cell] = {"n": len(part), **{f"reach@{k}": float((rank <= k).mean()) for k in KS},
                     "distinct": float(part["distinct"].mean()), "valid_share": float(part["valid_spellings"].sum() / max(1, part["distinct_spellings"].sum())),
                     "complete_share": float(part["complete"].sum() / max(1, part["draws"].sum()))}
    return out


def run(args: argparse.Namespace) -> None:
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_float32_matmul_precision("high")
    state = torch.load(args.run / "best.pt", map_location="cuda", weights_only=False)
    vocab = Vocab(tuple(state["vocab"]))
    config = config_of(state["config"])
    model = Writer(config, vocab).cuda().eval()
    model.load_state_dict(state["model"])
    pack = WriterPack(args.pack)
    assert pack.vocab == vocab, "the run and the pack disagree on the vocabulary"
    # a hold-out's read: its absent structures, read from the pack's spectra of them
    q = queries(pack, args.holdout) if args.set == "holdout" else pack.queries.filter(set=args.set)
    if args.limit:
        q = q.sample(args.limit, seed=0)
    truths = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles", "key", "formula"]).join(
        q.select(pl.col("mol_id").cast(pl.UInt32)), on="mol_id", how="right", maintain_order="right")
    spectra = [np.asarray(x, np.int64)[: config.spectra] for x in q["spectra"].to_list()]
    read = np.array([args.formula_only or len(s) > 0 for s in spectra])
    from casmi.inverse.annotate import formula_counts

    formula = formula_counts(truths["formula"].to_list())
    assert bool((formula.sum(1) > 0).all()), "a query formula outside the elements"
    decoder = Decoder(model, vocab, args.width, args.formula_only)
    draws = -(-args.draws // args.width) * args.width
    records, pending = [], []
    parts = args.out / "parts"  # a part per invocation: the same command resumes with the queries no part holds
    parts.mkdir(exist_ok=True)
    held = sorted(parts.glob("*.parquet"))
    # what a part was read from (each part's .json): parts of another checkpoint, hold-out or draw count never merge
    source = {"step": state["step"], "trained_holdout": state.get("holdout"), "set": args.set, "draws": draws,
              "formula_only": args.formula_only, "holdout_sha256": digest(args.holdout) if args.set == "holdout" else None}
    for f in held:
        assert json.loads(f.with_suffix(".json").read_text()) == source, f"{f}: a part read from another checkpoint or set"
    before = pl.concat([pl.read_parquet(f) for f in held]) if held else pl.DataFrame(schema={"qid": pl.Int64})
    deadline = start + 60 * args.minutes
    workers = usage.Workers()

    def collect(block: bool) -> None:
        for job in [j for j in pending if block or j.done()]:
            rec = job.result()  # a dead worker raises here (BrokenProcessPool) instead of hanging the job
            workers.add(rec.pop("usage"))
            records.append(rec)
            pending.remove(job)

    with usage.Scope() as scope, ProcessPoolExecutor(args.workers, mp.get_context("forkserver"), _init, (vocab.tokens,)) as pool, \
            torch.inference_mode():
        todo = np.flatnonzero(read & ~np.isin(q["qid"].to_numpy(), before["qid"].to_numpy()))
        samples = decoder.read(formula, lambda part: evidence_rows(pack, config, [spectra[i] for i in part]), args.draws, todo)
        for n in range(len(todo)):
            if n % ENCODE == 0:  # a block of queries is encoded at once: the budget is read between blocks
                if n:
                    print(f"decoded {n}/{len(todo)} queries, {time.monotonic() - start:.0f}s", flush=True)
                if time.monotonic() > deadline:
                    break
            i, ids, scores, done = next(samples)
            pending.append(pool.submit(rank_truth, (int(q["qid"][i]), ids, scores, done, truths["formula"][i],
                                                    truths["smiles"][i], truths["key"][i])))
            while len(pending) > 4 * args.workers:
                collect(block=False)
                time.sleep(0.002)
        collect(block=True)
    if records:
        new = pl.DataFrame(records, schema_overrides={"rank": pl.Int64, "qid": pl.Int64})
        (parts / f"{len(held):03d}.json").write_text(json.dumps(source) + "\n")
        new.write_parquet(parts / f"{len(held):03d}.parquet")
        before = pl.concat([before, new], how="diagonal_relaxed") if len(before) else new
    left = int((read & ~np.isin(q["qid"].to_numpy(), before["qid"].to_numpy())).sum())
    print(json.dumps({"decoded_now": len(records), "left": left, "decode_s": decoder.seconds,
                      "seconds": time.monotonic() - start}), flush=True)
    if left:
        return
    done = before if len(before) else None
    rows = q.select("qid", "pool", "cls", "mol_id").with_columns(draws=pl.lit(draws))
    rows = rows.join(done, on="qid", how="left") if done is not None else rows
    rows = rows.with_columns(pl.col("complete", "distinct_spellings", "valid_spellings", "distinct").fill_null(0))
    rows.write_parquet(args.out / "rows.parquet")
    report = {"run": str(args.run.resolve()), "step": state["step"], "set": args.set, "formula_only": args.formula_only,
              "trained_holdout": source["trained_holdout"],  # the digest of the hold-out best.pt trained under (None: none)
              "holdout_sha256": source["holdout_sha256"], "parts": len(held) + bool(records),
              "draws": draws, "queries": len(q), "without_spectra": int((~read).sum()),
              "cells": summarise(rows), "invocations": len(held) + bool(records), "decode_s_last": decoder.seconds,
              "precision": str(decoder.dtype).removeprefix("torch."),
              "seconds_last": time.monotonic() - start,
              "workers": workers.report(), "main": usage.process(),
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}
    report["scope"] = scope.report()
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if args.set == "eval" and not args.limit:
        from casmi.aligned.reads import board, tables

        board(args.run / "tb", tables(args.out), state["step"], args.formula_only)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--set", choices=("eval", "s1", "holdout"), required=True)
    ap.add_argument("--holdout", type=Path, default=None, help="--set holdout: the hold-out file (default casmi.aligned.holdout.NOVEL_Z)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--formula-only", action="store_true")
    ap.add_argument("--draws", type=int, default=1024)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=11.0,
                    help="wall budget of this invocation; the same command resumes (a job stays inside the queue's 15 minutes)")
    ap.add_argument("--limit", type=int, default=0, help="profile: this many queries, sampled")
    args = ap.parse_args()
    args.workers = min(args.workers, 8)
    if args.set == "holdout" and args.holdout is None:
        args.holdout = NOVEL_Z
    run(args)


if __name__ == "__main__":
    main()
