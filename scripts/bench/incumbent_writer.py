"""Separate native writer host inputs, CUDA scoring and issuing."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

KEYS = ("qid", "ik14")


def environment():
    import torch

    import casmi.device

    casmi.device.amp_dtype = lambda *args, **kwargs: torch.float16


def release(runtime: Path):
    header = json.loads((runtime / "casmi-writer.json").read_text())
    arg = header["arguments"]
    rule = {"weight": float(arg["weight"]), "top": int(arg["top"]), "policy": arg["policy"],
            "draws": int(arg["draws"]), "insert": int(arg["insert"]), "bias": float(arg["bias"])}
    return int(header["step"]), rule


def metadata(runtime: Path):
    import torch

    from casmi.aligned.writer import config_of
    from casmi.denovo.tokens import Vocab

    step, rule = release(runtime)
    state = torch.load(runtime / "run/best.pt", mmap=True, map_location="cpu", weights_only=False)
    if int(state["step"]) != step:
        raise ValueError("the served writer checkpoint step changed")
    return config_of(state["config"]), Vocab(tuple(state["vocab"])), step, rule


def score_batch(path: Path, expected: dict):
    import torch

    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
        raise ValueError(f"teacher-forcing buffer changed after signing: {path}")
    return torch.load(path, weights_only=True, mmap=True)


def writer_context(runtime, q, spectra):
    from casmi.aligned.pack import Acquired
    from casmi.aligned.serve import query_rows

    config, vocab, step, rule = metadata(runtime)
    rows, own = query_rows(q, spectra)
    return config, vocab, step, rule, Acquired.of(spectra, rows, vocab), own


def stage_teacher(out, rows, config, vocab, acquired, own, workers, previous=None, spelled=False):
    import torch
    from incumbent_blocks import save_block

    from casmi.aligned import score
    from casmi.inverse.annotate import formula_counts

    requested = rows.select(KEYS)
    requested.write_parquet(out / "requests.parquet")
    fresh = rows.select("ik14", "smiles").unique("ik14", maintain_order=True)
    spelling = fresh if previous is None else pl.concat([pl.read_parquet(previous), fresh]).unique(
        "ik14", maintain_order=True,
    )
    spelling.write_parquet(out / "drawings.parquet")
    rows = rows.drop("smiles").join(spelling, on="ik14", validate="m:1", maintain_order="left")
    readable = rows.head(0).select(KEYS)
    leaves, spelling_stats = [], {}
    (out / "teacher").mkdir()
    if rows.height:
        spelling_stats = score.write_candidates(out / "candidate-store", rows, vocab.tokens, 0, workers, spelled=spelled)
        store = score.Candidates(out / "candidate-store")
        counts = formula_counts(rows["formula"].to_list())
        addresses = store.rows(rows["ik14"])
        keep = (counts.sum(1) > 0) & store.canonical[addresses]
        ready = rows.filter(pl.Series(keep))
        readable = ready.select(KEYS)
        canonical = {key: vocab.decode(store.tok[store.off[i]:store.off[i + 1]])
                     for key, i, first in zip(store.ik14, store.sp[:-1], store.canonical, strict=True) if first}
        rows.select(*KEYS, "formula", "smiles").with_columns(
            spelling=pl.col("ik14").replace_strict(canonical, default=None, return_dtype=pl.String),
        ).write_parquet(out / "scored-drawings.parquet")
        if ready.height:
            qid = ready["qid"].to_numpy()
            bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
            plan = score.plan(acquired, config, store, addresses[keep], bounds,
                              [own.get(int(q)) for q in qid[bounds[:-1]]], counts[keep], random=False)
            np.save(out / "table-row.npy", plan.table_row)
            np.save(out / "first.npy", plan.first)
            for i, (bucket, buf, records) in enumerate(plan.batches):
                leaf = save_block({"bucket": int(bucket), "buf": buf, "records": torch.from_numpy(records)},
                                  out / "teacher" / f"{i:06d}.pt")
                leaves.append(leaf)
    else:
        rows.select(*KEYS, "formula", "smiles", pl.lit(None, pl.String).alias("spelling")).write_parquet(
            out / "scored-drawings.parquet",
        )
    readable.write_parquet(out / "readable.parquet")
    (out / "teacher-plan.json").write_text(json.dumps({"blocks": leaves}, indent=2) + "\n")
    return {"requests": requested.height, "readable": readable.height, "blocks": len(leaves),
            "bytes": sum(x["bytes"] for x in leaves), "spellings": spelling_stats}


def read_teacher(root: Path, out: Path, model, device):
    import torch

    from casmi.aligned import score

    leaves = json.loads((root / "teacher-plan.json").read_text())["blocks"]
    row_map = root / "table-row.npy"
    count = len(np.load(row_map, mmap_mode="r")) if row_map.is_file() else 0
    nll = np.full((count, 2), np.nan)
    if leaves and device.type == "cuda":
        reader = score.ListReader(model, device, prior=True)
    elif leaves:
        shapes = [score.ScoreShape(bucket, model.config) for bucket in score.BUCKETS]
        eager = score.Scorer(model, prior=True)
    elapsed = 0.0
    with torch.inference_mode():
        for i, leaf in enumerate(leaves):
            batch = score_batch(root / "teacher" / f"{i:06d}.pt", leaf)
            bucket, buf, records = batch["bucket"], batch["buf"], batch["records"].numpy()
            tick = time.perf_counter()
            if device.type == "cuda":
                step = reader.steps[bucket]
                step(buf)
                result = step.out
            else:
                views = shapes[bucket].views(buf)
                result = eager(views["tokens"], views["owner"], views["formula"],
                               {key: views[key] for key in score.EVIDENCE})
            nll[records] = result[:len(records), :2].double().cpu().numpy()
            elapsed += time.perf_counter() - tick
            if i % 100 == 0:
                print(f"c2 teacher: {i + 1}/{len(leaves)} batches", flush=True)
    np.save(out / "raw-nll.npy", nll)
    return {"requested_spellings": count, "raw_scored": int(np.isfinite(nll[:, 0]).sum()),
            "batches": len(leaves), "score_s": elapsed}


def post_teacher(root: Path, raw: Path, out: Path):
    from casmi.aligned import score

    requested = pl.read_parquet(root / "requests.parquet")
    ready = pl.read_parquet(root / "readable.parquet")
    nll = np.load(raw / "raw-nll.npy", mmap_mode="r")
    if ready.height:
        table_row = np.load(root / "table-row.npy", mmap_mode="r")
        first = np.load(root / "first.npy", mmap_mode="r")
        if nll.shape != (len(table_row), 2):
            raise ValueError("teacher raw rows and spelling offsets disagree")
        keep = np.isfinite(nll[:, 0])
        values = score.aggregate(table_row[keep], first[keep], nll[keep], len(ready))
        scores = ready.with_columns(pl.Series("writer", values["writer_canon"]).fill_nan(None),
                                    pl.Series("prior", values["writer_prior"]).fill_nan(None))
        table = requested.join(scores, on=KEYS, how="left", validate="1:1", maintain_order="left")
    else:
        table = requested.with_columns(pl.lit(None, pl.Float64).alias("writer"), pl.lit(None, pl.Float64).alias("prior"))
    table.write_parquet(out / "rows.parquet")
    return {"read_rows": table.height - table["writer"].null_count(),
            "prior_read_rows": table.height - table["prior"].null_count()}


def prepare(args, out, q, spectra):
    from casmi.aligned import reach, serve
    from casmi.aligned.wdata import hypothesis_rows
    from casmi.inverse.annotate import formula_counts

    config, vocab, step, rule, acquired, own = writer_context(args.writer, q, spectra)
    ranked = pl.read_parquet(args.work / "rank-stage2/stage2.parquet", columns=list(serve.RANKING))
    short = ranked.filter(serve.shortlisted(ranked, rule["top"]))
    formulas = serve.top_formulas(ranked)
    formulas.write_parquet(out / "formulas.parquet")
    rows = serve.contested(short, formulas)
    parent = args.writer_rng.parent / "cands-drawings.parquet" if args.writer_rng else None
    teacher = stage_teacher(out, rows, config, vocab, acquired, own, args.workers, previous=parent)
    counts = formula_counts(formulas["formula"].to_list())
    specs = [own.get(int(qid), np.zeros(0, np.int64)) for qid in formulas["qid"]]
    todo = np.flatnonzero((counts.sum(1) > 0) & np.array([len(s) > 0 for s in specs], bool))
    for i, start in enumerate(range(0, len(todo), reach.ENCODE)):
        part = todo[start:start + reach.ENCODE]
        evidence = hypothesis_rows(acquired, config, [specs[j] for j in part], counts[part])
        np.savez(out / f"generation-{i:04d}.npz", part=part, **evidence)
    np.save(out / "generation-counts.npy", counts)
    np.save(out / "generation-todo.npy", todo)
    return {"step": step, "teacher": teacher, "generation_queries": len(todo), "draws": rule["draws"]}


def read_shortlist(args, out):
    from casmi.aligned import score

    model, saved, device = score._cuda(args.writer / "run")
    step, _ = release(args.writer)
    if int(saved["step"]) != step:
        raise ValueError("the staged shortlist writer step changed between CPU and CUDA")
    return read_teacher(args.work / "writer-pack", out, model, device)


def decode(args, out):
    import torch

    from casmi.aligned import reach, score
    from casmi.denovo.tokens import Vocab

    root = args.work / "writer-pack"
    model, saved, device = score._cuda(args.writer / "run")
    step, rule = release(args.writer)
    if int(saved["step"]) != step:
        raise ValueError("the staged writer step changed between CPU and CUDA")
    vocab = Vocab(tuple(saved["vocab"]))
    counts = np.load(root / "generation-counts.npy")
    todo = np.load(root / "generation-todo.npy")
    native_sample = reach.sample
    rng = np.load(args.writer_rng, allow_pickle=False) if args.writer_rng else None
    inherit = rng
    last = None
    batch_index = 0

    def evidence(indices):
        nonlocal batch_index
        with np.load(root / f"generation-{batch_index:04d}.npz") as cached:
            if not np.array_equal(indices, cached["part"]):
                raise ValueError("writer spectrum evidence belongs to different formula hypotheses")
            batch_index += 1
            return {name: cached[name] for name in cached.files if name != "part"}

    def sample(workspace, *values, **opts):
        nonlocal rng, last
        if rng is not None and rng.size:
            workspace.rng.set_state(torch.from_numpy(rng))
        rng = None
        last = workspace
        return native_sample(workspace, *values, **opts)

    reach.sample = sample
    decoder = reach.Decoder(model, vocab)
    began = time.monotonic()
    with torch.inference_mode():
        draws = list(decoder.read(counts, evidence, rule["draws"], todo))
    if draws:
        idx, ids, log_scores, ended = zip(*draws, strict=True)
        np.savez(out / "draws.npz", index=np.asarray(idx), ids=np.stack(ids), scores=np.stack(log_scores), ended=np.stack(ended))
    else:
        np.savez(out / "draws.npz", index=np.empty(0, np.int64), ids=np.empty(0), scores=np.empty(0), ended=np.empty(0))
    state = last.rng.get_state().numpy() if last is not None else inherit
    np.save(out / "writer-rng.npy", np.empty(0, np.uint8) if state is None else state)
    return {"decode_queries": len(draws), "decode_gpu_s": decoder.seconds, "decode_seconds": time.monotonic() - began}


def pack_written(args, out, q, spectra):
    from casmi import usage
    from casmi.aligned import reach, serve

    config, vocab, _, _, acquired, own = writer_context(args.writer, q, spectra)
    formulas = pl.read_parquet(args.work / "writer-pack/formulas.parquet")
    schema = {"qid": formulas.schema["qid"], "ik14": pl.String, "smiles": pl.String,
              "sampled": pl.Float64, "place": pl.Int32, "distinct": pl.Int32}
    resources = usage.Workers()
    keyed = []
    n_spellings = n_valid = 0
    with np.load(args.work / "writer-decode/draws.npz") as d:
        native = list(formulas.iter_rows())
        args_list = ((native[int(i)][0], ids, scores, done, native[int(i)][1])
                     for i, ids, scores, done in zip(d["index"], d["ids"], d["scores"], d["ended"], strict=True))
        with ProcessPoolExecutor(args.workers, mp.get_context("forkserver"), reach._init, (vocab.tokens,)) as pool:
            for qid, rows, distinct, spelled, valid, used in pool.map(serve._keyed, args_list, chunksize=1):
                keyed.extend((qid, *row, distinct) for row in rows)
                n_spellings += spelled
                n_valid += valid
                resources.add(used)
    candidates = pl.DataFrame(keyed, schema=schema, orient="row").join(
        formulas, on="qid", validate="m:1", maintain_order="left",
    ).sort("qid", maintain_order=True)
    candidates.write_parquet(out / "drawn.parquet")
    parent = args.writer_rng.parent / "written-drawings.parquet" if args.writer_rng else None
    summary = stage_teacher(out, candidates, config, vocab, acquired, own, args.workers, previous=parent, spelled=True)
    return {"sampled_rows": len(candidates), "distinct_spellings": n_spellings, "valid_spellings": n_valid,
            "workers": resources.report(), "teacher": summary}


def read_written(args, out):
    from casmi.aligned import score

    model, _, device = score._cuda(args.writer / "run")
    return read_teacher(args.work / "writer-written-pack", out, model, device)


def issue(args, out, q, spectra):
    from casmi.aligned import serve

    root = args.work
    step, rule = release(args.writer)
    read_report = json.loads((root / "writer-read-post/complete.json").read_text())["metrics"]
    decode_report = json.loads((root / "writer-decode/complete.json").read_text())["metrics"]
    ranked = pl.read_parquet(root / "rank-stage2/stage2.parquet", columns=list(serve.RANKING))
    native_fuse = serve.fuse

    def fuse(short, scores, weight):
        fused, details = native_fuse(short, scores, weight)
        fused.select(*KEYS, "score").write_parquet(out / "fused-shortlist.parquet")
        return fused, details

    def likelihoods(*unused):
        table = pl.read_parquet(root / "writer-read-post/rows.parquet")
        return table, read_report

    def written(*unused):
        candidates = pl.read_parquet(root / "writer-written-pack/drawn.parquet")
        scores = pl.read_parquet(root / "writer-written-post/rows.parquet")
        table = candidates.join(scores, on=KEYS, how="left", validate="1:1", maintain_order="left")
        return table, {"structures": table.height, "decoded_queries": decode_report["decode_queries"]}

    serve.Served.load = lambda *args, **kwargs: SimpleNamespace(step=step)
    serve.fuse = fuse
    serve.likelihoods = likelihoods
    serve.written = written
    answers, report = serve.served_answers(ranked, q, spectra, args.writer / "run", work=out, workers=args.workers, **rule)
    read_share = min(report["read_share_of_queries"], decode_report["decode_queries"] / ranked["qid"].n_unique())
    if read_share < .5 or answers.is_empty():
        raise ValueError(f"served writer coverage fell below the frozen release threshold: {read_share:.3f}")
    answers.sort("qid", "score", "ik14", descending=[False, True, False], nulls_last=True).group_by(
        "qid", maintain_order=True,
    ).head(100).write_parquet(out / "issuer-input.parquet")
    for name, phase in (("cands", "writer-pack"), ("written", "writer-written-pack")):
        os.link(root / phase / "drawings.parquet", out / f"{name}-drawings.parquet")
        os.link(root / phase / "scored-drawings.parquet", out / f"{name}-scored-drawings.parquet")
    os.link(root / "writer-decode/writer-rng.npy", out / "writer-rng.npy")
    return {"queries": len(q), "shortlist_q": report["writer"]["read_rows"],
            "shortlist_reader": report["writer"], "writes": report.get("written"), "read_share": read_share}
