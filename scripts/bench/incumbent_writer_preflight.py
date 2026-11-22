"""Exercise the writer's complete output path on one real staged panel bag on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl


def main() -> None:
    import incumbent_writer as writer
    import torch
    from incumbent_replay import issue_answers

    writer.environment()
    from casmi import usage
    from casmi.aligned import reach, score, serve
    from casmi.inverse.annotate import formula_counts
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "test", "shortlist", "rank-scores", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--qid", type=int)
    parser.add_argument("--required-ik14")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "runtime"
    fixture.mkdir()
    (fixture / "run").symlink_to((args.runtime / "run").resolve())
    header = json.loads((args.runtime / "casmi-writer.json").read_text())
    header["arguments"]["draws"] = "8"
    (fixture / "casmi-writer.json").write_text(json.dumps(header) + "\n")
    args.writer, args.work, args.workers, args.writer_rng = fixture, args.out, 2, None
    score.SLOTS = 1
    score.BUCKETS = tuple(score.ScoreBucket(bucket.length, 1) for bucket in score.BUCKETS)
    torch.compile = lambda model, *args, **kwargs: model
    native_attention = torch.nn.functional.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, **kwargs):
        # The eager CPU kernel requires a query-axis broadcast on the released decode mask.
        if attn_mask is not None and attn_mask.ndim == 1:
            attn_mask = attn_mask[None, :]
        return native_attention(query, key, value, attn_mask=attn_mask, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = attention
    native_decoder = reach.Decoder
    reach.Decoder = lambda model, vocab: native_decoder(model, vocab, width=8)

    def capture(workspace, heavy):
        def replay():
            for _ in range(workspace.graph_chunk):
                workspace._body()

        workspace.graph = SimpleNamespace(replay=replay)

    reach.DecodeWorkspace.capture = capture
    reports = {}

    def execute(phase, action, *values):
        path = args.work / phase
        path.mkdir()
        metrics = action(args, path, *values)
        (path / "complete.json").write_text(json.dumps({"metrics": metrics}, indent=2) + "\n")
        reports[phase] = metrics

    with usage.Scope(whole=True) as scope:
        model, state = score.load(fixture / "run", torch.device("cpu"))
        score._cuda = lambda _run: (model, state, torch.device("cpu"))
        shortlist = pl.read_parquet(args.shortlist, columns=[*serve.KEYS, "formula", "smiles"])
        ranks = pl.read_parquet(args.rank_scores).rename({"stage2": "score"})
        ranked = shortlist.join(ranks, on=serve.KEYS, validate="1:1", maintain_order="left")
        if args.qid is not None:
            ranked = ranked.filter(pl.col("qid") == args.qid)
        formulas = serve.top_formulas(ranked)
        size = formula_counts(formulas["formula"].to_list()).sum(1)
        eligible = formulas.with_columns(pl.Series("size", size)).filter(pl.col("size") > 0).sort("size", "qid")
        peers = ranked.filter(serve.shortlisted(ranked, 500)).join(eligible, on=["qid", "formula"], how="inner")
        peers = peers.filter(pl.len().over("qid") >= 2).sort("size", "qid", "score", descending=[False, False, True])
        qid = int(peers["qid"][0])
        peers = peers.filter(pl.col("qid") == qid).select(serve.RANKING)
        if args.required_ik14 is None:
            subset = peers.head(4)
        else:
            target = peers.filter(pl.col("ik14") == args.required_ik14)
            if target.height != 1:
                raise ValueError("required catalogue drawing is outside the tiny fixture")
            subset = pl.concat([peers.head(3), target]).unique("ik14", maintain_order=True)
        root = args.work / "rank-stage2"
        root.mkdir()
        subset.write_parquet(root / "stage2.parquet")
        q = read_queries(args.test / "queries.parquet").filter(pl.col("qid") == qid)
        spectra = SpectrumStore(args.test / "spectra_store")
        execute("writer-pack", writer.prepare, q, spectra)
        execute("writer-read", writer.read_shortlist)
        execute("writer-read-post", lambda a, p: writer.post_teacher(a.work / "writer-pack", a.work / "writer-read", p))
        execute("writer-decode", writer.decode)
        execute("writer-written-pack", writer.pack_written, q, spectra)
        if not reports["writer-written-pack"]["sampled_rows"]:
            raise ValueError("the real CPU draw fixture did not exercise the generated scoring path")
        execute("writer-written-read", writer.read_written)
        execute("writer-written-post", lambda a, p: writer.post_teacher(
            a.work / "writer-written-pack", a.work / "writer-written-read", p,
        ))
        execute("writer", writer.issue, q, spectra)
        with_prior = pl.read_parquet(args.work / "writer/rows.parquet").filter(pl.col("writer").is_finite())
        if not with_prior.height or not with_prior["prior"].is_finite().fill_null(False).all():
            raise ValueError("real preflight did not exercise the paired scores")
        reports["issue"] = issue_answers(pl.read_parquet(args.work / "writer/issuer-input.parquet"), q, args.workers, args.work)
        issued = pl.read_parquet(args.work / "issued.parquet")
        if issued["qid"].to_list() != [qid] or not issued["smiles"].list.len().min():
            raise ValueError("real preflight did not publish the expected nonempty bag")
        if not np.isfinite(np.load(args.work / "writer-read/raw-nll.npy")).all():
            raise ValueError("real preflight raw teacher scores were incomplete")
    print(json.dumps({"qid": qid, "stages": reports, "scope": scope.report()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
