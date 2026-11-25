"""Prepare or score the target-formula C3 slate with the guarded forward model and writer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.spectra import SpectrumStore
from scripts.editsearch.c3_beam import _write
from scripts.editsearch.c3_inputs import PANELS, ROOT, paths, spectra_path

KEY = ("panel", "qid", "ik14")


def prepare(a) -> None:
    from casmi.aligned.score import write_candidates
    from casmi.forward.score import candidate_store

    p = paths(a.data)
    qs = pl.read_parquet(a.inputs / "queries.parquet", columns=["panel", "qid", "formula"])
    tables = [pl.read_parquet(path, columns=[*KEY, "smiles", "formula", "source", "depth"]) for path in a.rounds]
    rows = (pl.concat(tables).join(qs.rename({"formula": "target"}), on=["panel", "qid"], validate="m:1")
            .filter(pl.col("formula") == pl.col("target"))
            .with_columns(guided=(pl.col("source") == "writer_guided") & (pl.col("depth") == 0))
            .sort("guided", "depth", maintain_order=True).unique(KEY, maintain_order=True)
            .drop("target", "guided").sort("panel", "qid", "ik14"))
    vocab = p.pack / "vocab.json"
    tokens = tuple(json.loads(vocab.read_text())["tokens"])
    dest = a.out / "candidates.parquet"
    _write(dest, rows)
    with usage.Scope() as scope:
        spell = rows.select(pl.col("smiles").alias("ik14"), "smiles")
        written = write_candidates(a.out / "writer", spell, tokens, random=0, workers=grant())
        forward, indices = candidate_store(rows["smiles"].to_list(), grant())
        supported = int((forward.status[indices] != 2).sum())
    report = {"rows": rows.height, "writer": written, "forward_supported": supported, "scope": scope.report()}
    receipt.write(a.out / "prepare.json", receipt.receipt({"rounds": a.rounds, "vocab": vocab,
                  "queries": a.inputs / "queries.parquet"}, {"result": report, "candidates": receipt.file_digest(dest)}))
    print(report, flush=True)


def _panels(a):
    p = paths(a.data)
    cands_path = a.prepared / "candidates.parquet"
    prep = json.loads((a.prepared / "prepare.json").read_text())
    if prep["config"]["candidates"] != receipt.file_digest(cands_path):
        raise ValueError("candidate table changed after CPU preparation")
    if prep["inputs"]["queries"] != receipt.file_digest(a.inputs / "queries.parquet"):
        raise ValueError("query table changed after CPU preparation")
    queries = pl.read_parquet(a.inputs / "queries.parquet")
    candidates = pl.read_parquet(cands_path)
    for panel in PANELS:
        store = SpectrumStore(spectra_path(p, panel))
        qs = queries.filter(panel=panel).select("qid", "spectra")
        bags = {q: [r for r in scans if store.adduct_id[r] >= 0] for q, scans in qs.iter_rows()}
        bags = {q: bag for q, bag in bags.items() if bag}
        rows = candidates.filter(panel=panel).filter(pl.col("qid").is_in(list(bags)))
        if len(rows):
            yield panel, rows, bags, store


def forward(a) -> None:
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.score import forward_scores

    use_expandable_segments()
    frames = []
    with usage.Scope() as scope:
        for panel, rows, bags, spectra in _panels(a):
            frame = forward_scores(a.ckpt, rows, bags, spectra, workers=grant(), pair_budget=a.pair_budget)
            frames.append(frame.with_columns(panel=pl.lit(panel)))
    _write(a.out, pl.concat(frames))
    _score_receipt(a, a.ckpt, scope, frames, pair_budget=a.pair_budget)


def omni(a) -> None:
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.omni.serve import OmniServer

    use_expandable_segments()
    with usage.Scope() as scope:
        for panel, rows, bags, spectra in _panels(a):
            if panel != "np500":
                continue
            qs = pl.DataFrame({"qid": list(bags), "spectra": list(bags.values())})
            server = OmniServer(a.ckpt, spectra.path, amp=torch.float16, workers=2, table=False)
            values = server.score(rows, qs, a.out.parent / "omni_work")
            frame = values.select("qid", "ik14", omni=pl.col("score")).with_columns(panel=pl.lit(panel))
            _write(a.out, frame)
            _score_receipt(a, a.ckpt, scope, [frame], records=server.last["records"], timing=server.last["seconds"])
            return
    raise ValueError("no np500 rows to score with guarded Omni")


def writer(a) -> None:
    import torch

    from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts

    frames = []
    with usage.Scope() as scope:
        model, state, device = _cuda(a.run)
        if not model.config.lossless or model.config.board:
            raise ValueError("expected a lossless writer without board context")
        pool = torch.cuda.graph_pool_handle()
        w = ListReader(model, device, lambda: pool, prior=True)
        store = Candidates(a.prepared / "writer")
        vocab = Vocab(tuple(state["vocab"]))
        if store.vocab != tuple(state["vocab"]):
            raise ValueError("writer vocabulary differs from the spellings' vocabulary")
        for _, rows, bags, spectra in _panels(a):
            qids = rows["qid"].to_numpy()
            bounds = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1], True])
            physical = [np.asarray(bags[q], np.int64)[:model.config.spectra] for q in qids[bounds[:-1]]]
            used = np.unique(np.concatenate(physical))
            acquired = Acquired.of(spectra, used, vocab, peaks=PEAKS_LOSSLESS)
            mapped = [np.searchsorted(used, scans) for scans in physical]
            prepared = plan(acquired, model.config, store, store.rows(rows["smiles"]), bounds, mapped,
                            formula_counts(rows["formula"].to_list()), random=False)
            values = w.read(prepared)
            frames.append(rows.select(*KEY).with_columns(
                *(pl.Series(name, values[name], nan_to_null=True) for name in ("writer_pmi", "writer_canon", "writer_prior"))
            ))
    _write(a.out, pl.concat(frames))
    _score_receipt(a, a.run / "best.pt", scope, frames)


def _score_receipt(a, checkpoint, scope, frames, **settings) -> None:
    result = {"scope": scope.report(), "scored_rows": sum(len(frame) for frame in frames), **settings}
    receipt.write(a.out.with_suffix(".json"), receipt.receipt({"checkpoint": checkpoint,
                  "preparation": a.prepared / "prepare.json", "queries": a.inputs / "queries.parquet"}, result))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(required=True)
    for name, run in [("prepare", prepare), ("forward", forward), ("omni", omni), ("writer", writer)]:
        sub = subs.add_parser(name)
        sub.set_defaults(run_stage=run)
        sub.add_argument("--inputs", type=Path, required=True)
        sub.add_argument("--data", type=Path, default=ROOT / "data")
        sub.add_argument("--out", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--rounds", type=Path, nargs="+", required=True)
        else:
            sub.add_argument("--prepared", type=Path, required=True)
            sub.add_argument("--run" if name == "writer" else "--ckpt", type=Path, required=True)
            if name == "forward":
                sub.add_argument("--pair-budget", type=int, default=950_000)
    args = ap.parse_args()
    (args.out if args.run_stage is prepare else args.out.parent).mkdir(parents=True, exist_ok=True)
    args.run_stage(args)


if __name__ == "__main__":
    main()
