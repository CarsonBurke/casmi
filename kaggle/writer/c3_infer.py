"""Decode formula-constrained C3 draws and score them on the live writer gauge."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage

if __package__:
    from .c3_analog import META, AnalogBank, acquired_bags
else:
    from c3_analog import META, AnalogBank, acquired_bags

DRAWS = 16
FORMULAS = 5
BATCH = 32
OUT_SCHEMA = {
    "qid": pl.UInt32, "key": pl.String, "smiles": pl.String,
    "p_absent": pl.Float64, "formula_posterior": pl.Float64, "draw_count": pl.UInt32,
    "draw_share": pl.Float64, "formula_draw_share": pl.Float64, "draw_entropy": pl.Float64,
    "formula_draw_entropy": pl.Float64, "writer_canon": pl.Float64, "writer_prior": pl.Float64,
    "writer_pmi": pl.Float64, "top1_db_writer": pl.Float64, "writer_canon_gap": pl.Float64,
}
DRAW_SCHEMA = {"qid": pl.UInt32, "formula_order": pl.UInt32, "draw_idx": pl.UInt32,
               "smiles": pl.String, "q": pl.Float64, "tokens_to_eos": pl.UInt32}


def inputs(test: Path, route: Path, formulas: Path, ranked: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    # The converted workload is the authority for scan ordinals, independent from numeric qids in the supplied plan.
    queries = pl.read_parquet(test / "queries.parquet")
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    q = pl.read_parquet(route).select(pl.col("qid").cast(pl.UInt32), "spectra", pl.col("p_absent").cast(pl.Float64))
    if (q["qid"].n_unique() != len(q) or q["spectra"].null_count()
            or not q["p_absent"].is_between(0., 1.).fill_null(False).all()):
        raise ValueError("malformed C3 request roster")
    def mismatched(source: pl.DataFrame) -> pl.DataFrame:
        checked = q.join(source.select(pl.col("qid").cast(pl.UInt32), pl.col("spectra").alias("live_spectra")),
                         on="qid", how="left", validate="1:1", maintain_order="left")
        return checked.filter((pl.col("spectra") != pl.col("live_spectra")).fill_null(True))

    if mismatched(queries).height:
        from casmi.omni.serve import readable_queries
        from casmi.spectra import SpectrumStore

        normalized = readable_queries(queries.with_columns(pl.col("qid").cast(pl.UInt32)).join(q.select("qid"), on="qid", how="semi"),
                                      SpectrumStore(test / "spectra_store"), pl.UInt32)
        if mismatched(normalized).height:
            raise ValueError("C3 router queries do not match the native acquired scan list")
    p = (pl.scan_parquet(formulas).select(pl.col("qid").cast(pl.UInt32), "formula",
                                         pl.col("rank").cast(pl.UInt32).alias("formula_order"),
                                         pl.col("posterior").cast(pl.Float64).alias("formula_posterior"))
         .filter(pl.col("formula_order") <= FORMULAS)
         .join(q.select("qid").lazy(), on="qid", how="semi").collect().sort("qid", "formula_order"))
    if (p.select("qid", "formula_order").is_duplicated().any()
            or p.select("qid", "formula").is_duplicated().any() or p["formula"].null_count()
            or not p["formula_order"].is_between(1, FORMULAS).all()
            or not p["formula_posterior"].is_between(0.0, 1.0, closed="right").fill_null(False).all()
            or p.group_by("qid").agg(pl.col("formula_order").min().alias("first")).filter(pl.col("first") != 1).height):
        raise ValueError("invalid formula posterior menu")
    sch = pl.read_parquet_schema(ranked)
    fields = ["qid", "ik14", "smiles", "formula", "score"] + [k for k in ("mkey",) if k in sch]
    parent = (pl.scan_parquet(ranked).select(fields).with_columns(pl.col("qid").cast(pl.UInt32))
              .join(q.select("qid").lazy(), on="qid", how="semi").collect())
    if parent.select("qid", "ik14").is_duplicated().any():
        raise ValueError("full incumbent shelf has duplicate drawing IDs")
    return q.sort("qid"), p, parent


def spell_draws(plan: pl.DataFrame, tape: Path, vocab) -> pl.DataFrame:
    from rdkit import RDLogger

    from casmi.chem import parse_formula
    from casmi.denovo.chemistry import formula_drawing

    RDLogger.DisableLog("rdApp.*")
    with np.load(tape, allow_pickle=False) as raw:
        ids, scores, done = (raw[name] for name in ("ids", "score_cond", "done"))
        if (not np.array_equal(raw["qids"], plan["qid"].to_numpy())
                or done.shape != (len(plan), DRAWS) or scores.shape != done.shape
                or ids.shape[:2] != done.shape):
            raise ValueError("C3 token tape does not match its physical prompt plan")
    parsed = {f: tuple(sorted(parse_formula(f).items())) for f in plan["formula"].unique()}
    draws = []
    for i, (qid, order, formula) in enumerate(plan.select("qid", "formula_order", "formula").iter_rows()):
        for j in np.flatnonzero(done[i] & np.isfinite(scores[i])):
            tokens = ids[i, j]
            eos = np.flatnonzero(tokens == vocab.eos)
            if len(eos) == 0:
                raise ValueError("completed draw without EOS")
            k, smiles = formula_drawing(vocab.decode(tokens[:eos[0] + 1]), parsed[formula])
            if k == "valid":
                draws.append((qid, order, (order - 1) * DRAWS + j, smiles, float(scores[i, j]), int(eos[0])))
    return pl.DataFrame(draws, schema=DRAW_SCHEMA, orient="row")


def candidates(draws: pl.DataFrame, posterior: pl.DataFrame, query: pl.DataFrame, parent: pl.DataFrame,
               workers: int) -> pl.DataFrame:
    from casmi.aligned.c3_features import feature_table
    from casmi.chem import keys_sharing, metric_keys

    distinct = draws["smiles"].unique(maintain_order=True)
    mapped = metric_keys(distinct.to_list(), workers=workers).astype(str)
    keyed = draws.join(pl.DataFrame({"smiles": distinct, "key": mapped}), on="smiles", validate="m:1",
                       maintain_order="left")
    targets = keyed.filter(pl.col("key").str.len_chars() == 14).select("qid", "smiles").unique()
    if "mkey" in parent.columns:
        parent = parent.with_columns(pl.col("mkey").cast(pl.String))
        complete = (pl.col("mkey").str.len_chars() == 14).fill_null(False)
        pending = parent.filter(~complete)
        known = parent.filter(complete).select("qid", key=pl.col("mkey"))
    else:
        pending = parent
        known = pl.DataFrame(schema={"qid": pl.UInt32, "key": pl.String})
    resolved = keys_sharing(pending["smiles"].to_list(), targets["smiles"].to_list(), workers=workers,
                            groups=pending["qid"].to_numpy(), target_groups=targets["qid"].to_numpy()).astype(str)
    known = pl.concat([known, pending.select("qid", key=pl.Series(resolved))]).filter(pl.col("key") != "").unique()
    return feature_table(keyed, posterior, query, known)


def _generated_pack(shelf: pl.DataFrame, vocab, out: Path) -> np.ndarray:
    """One canonical-only token stream for exact generated spellings."""
    import json

    from casmi.aligned.pack import MAX_LEN
    from casmi.inverse.annotate import formula_counts

    distinct = shelf.select("smiles", "formula").unique(maintain_order=True).with_row_index("candidate")
    if distinct["smiles"].is_duplicated().any():
        raise ValueError("one canonical generated spelling has multiple formulas")
    encoded = []
    lengths = []
    for smi in distinct["smiles"]:
        tok = vocab.encode(smi)
        length = len(tok) if tok is not None and len(tok) <= MAX_LEN else 0
        lengths.append(length)
        if length:
            encoded.append(tok.astype(np.uint8))
    sizes = np.array(lengths, dtype=np.int64)
    valid = sizes > 0
    out.mkdir(parents=True)
    np.save(out / "sp_tok.npy", np.concatenate(encoded) if encoded else np.empty(0, np.uint8), allow_pickle=False)
    np.save(out / "sp_off.npy", np.r_[0, np.cumsum(sizes[valid])], allow_pickle=False)
    np.save(out / "c_sp.npy", np.r_[0, np.cumsum(valid, dtype=np.int64)], allow_pickle=False)
    np.save(out / "c_formula.npy", formula_counts(distinct["formula"].to_list()), allow_pickle=False)
    pl.DataFrame({"ik14": distinct["candidate"].cast(pl.String), "canonical": valid}).write_parquet(out / "cands.parquet")
    (out / "vocab.json").write_text(json.dumps({"tokens": vocab.tokens}) + "\n")
    return shelf.join(distinct, on=["smiles", "formula"], validate="m:1", maintain_order="left")["candidate"].to_numpy()


def score(model, device, acquired, own, context, analog, vocab, gen, parent, out: Path, workers: int) -> pl.DataFrame:
    import torch

    from casmi.aligned.score import Candidates, ListReader, plan, write_candidates

    pool = torch.cuda.graph_pool_handle()
    reader = ListReader(model, device, lambda: pool, prior=True, overlap=True)
    reference = (parent.filter(pl.col("score").is_finite())
                 .sort("qid", "score", "ik14", descending=[False, True, False])
                 .unique("qid", keep="first", maintain_order=True)
                 .join(gen.select("qid").unique(), on="qid", how="semi"))
    gen = gen.sort("qid", "key")
    reference = reference.sort("qid")
    store1, store2 = out / "gen-tokens", out / "db-tokens"
    rows = _generated_pack(gen, vocab, store1)

    def read(shelf: pl.DataFrame, packed: Candidates, ix: np.ndarray) -> dict:
        qi = shelf["qid"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, qi[1:] != qi[:-1], True])
        qs = qi[bounds[:-1]]
        analogs = None if analog is None else (analog, [context["neighbors"][q] for q in qs], context["pack"])
        batches = plan(acquired, model.config, packed, ix, bounds, [own[q] for q in qs], packed.formula[ix],
                       random=False, analogs=analogs)
        return reader.read(batches, log=lambda msg: print(msg, flush=True))

    got = read(gen, Candidates(store1), rows)
    scored = gen.with_columns(pl.Series(col, got[col]).fill_nan(None)
                              for col in ("writer_canon", "writer_prior", "writer_pmi"))
    if not reference.is_empty():
        write_candidates(store2, reference, vocab.tokens, 0, workers, formulas=True)
        packed = Candidates(store2)
        db = read(reference, packed, packed.rows(reference["ik14"]))
        top = reference.select("qid").with_columns(top1_db_writer=pl.Series(db["writer_canon"]).fill_nan(None))
        scored = scored.join(top, on="qid", how="left", validate="m:1", maintain_order="left")
    else:
        scored = scored.with_columns(top1_db_writer=pl.lit(None, pl.Float64))
    return scored.with_columns(writer_canon_gap=pl.col("writer_canon") - pl.col("top1_db_writer"))


def infer(test: Path, route: Path, formulas: Path, ranked: Path, run: Path, bank: Path, out: Path,
          mode: str, workers: int, force_fp16: bool = False, allocator_gib: float = 13.5) -> None:
    import json

    import torch

    import casmi.device as precision
    from casmi.aligned.score import _cuda
    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore
    from scripts.aligned.stage1_guided_decode import decode_panel

    if force_fp16:
        # Local non-T4 proxy. SM75 selects FP16 naturally.
        precision.amp_dtype = lambda _device: torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    started = time.monotonic()
    out.mkdir(parents=True)
    with usage.Scope() as scope, torch.inference_mode():
        query, plan, parent = inputs(test, route, formulas, ranked)
        result = pl.DataFrame(schema=OUT_SCHEMA)
        stats = {"queries": len(query), "prompts": len(plan), "mode": mode}
        if len(plan):
            use_expandable_segments()
            actual = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., allocator_gib * 2**30 / actual))
            model, state, device = _cuda(run)
            digest = state["holdout"]
            analog_bank = AnalogBank(bank, digest)
            vocab = analog_bank.vocab
            if (not model.config.context_v2 or not model.config.lossless or vocab.tokens != tuple(state["vocab"])):
                raise ValueError("writer is outside the guarded v4 context model")
            sp = SpectrumStore(test / "spectra_store")
            acquired, positions = acquired_bags(sp, query["spectra"].to_list(), vocab)
            own = dict(zip(query["qid"], positions, strict=True))
            context = None
            analog = None
            if mode == "mixed":
                ids, sims = analog_bank.retrieve(acquired, positions, sp.adducts.names, threads=workers)
                context = {"pack": analog_bank.pack, "neighbors": dict(zip(query["qid"], zip(ids, sims, strict=True), strict=True))}
                analog = analog_bank.context(sp)
                stats["analog_covered"] = int((ids >= 0).any(axis=1).sum())
            usable = [qid for qid, scans in own.items() if len(scans)]
            plan = plan.filter(pl.col("qid").is_in(usable))
            if len(plan):
                qids = plan["qid"].to_numpy()
                counts = formula_counts(plan["formula"].to_list())
                ws = {}
                stats["decode"] = decode_panel(
                    model, vocab, acquired, analog_bank.pack, qids, counts, [own[q] for q in qids],
                    [0.0], DRAWS, DRAWS, BATCH, out, mode, ws, an_store=analog,
                    an_list=[context["neighbors"][q] for q in qids] if context else None,
                )
                for key in list(ws):
                    if isinstance(key, tuple) and key[0] == "gws":
                        ws.pop(key).close()
                ws.clear()
                gc.collect()
                torch.cuda.empty_cache()
                draws = spell_draws(plan, out / f"{mode}_w0p00.npz", vocab)
                draws.write_parquet(out / "draws.parquet")
                gen = candidates(draws, plan, query, parent, workers) if len(draws) else pl.DataFrame()
                if len(gen):
                    result = score(model, device, acquired, own, context, analog, vocab, gen, parent, out, workers)
                stats.update({"valid": len(draws), "novel": len(gen), "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                              "dtype": str(precision.inference_autocast_dtype(device, fp32=False))})
        result.write_parquet(out / "features.parquet")
    paths = {"route": route, "formulas": formulas, "ranked": ranked, "checkpoint": run / "best.pt",
             "bank": bank / META, "queries": test / "queries.parquet", "code": Path(__file__)}
    # The converted store carries only public/blind measured inputs, so bind every persisted array.
    paths.update({f"store/{f.name}": f for f in (test / "spectra_store").iterdir() if f.is_file()})
    meta = receipt.receipt(paths, stats | {"wall_s": time.monotonic() - started, "usage": scope.report()})
    meta["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    receipt.write(out / "writer-inference.json", meta)
    print(json.dumps(meta["config"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("test", "route", "formulas", "ranked", "run", "bank", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mode", choices=("mixed", "blind"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force-fp16", action="store_true")
    parser.add_argument("--allocator-gib", type=float, default=13.5)
    infer(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
