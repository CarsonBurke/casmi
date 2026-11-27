"""Teacher-force both W1 writer channels over frozen blind C3 proposals and their DB top-one references."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.aligned.w1_c3_writer import (
    ANALOG,
    DATA,
    PACK,
    RUN,
    SPECTRA,
    TMP,
    analogs,
    read,
    seal,
    signed,
)
from scripts.aligned.w1_c3_writer import (
    OUT as WRITER_OUT,
)
from scripts.editsearch.c3_w1_writer_issue import ID, requests, sources
from scripts.iso_unified.evaluate import apply_2q, read_oof

OQ = TMP / "c3_open_20261126/oof_q"
FEATURE = TMP / "c3_open_20261126/oof_features"
ARCHIVE = TMP / "writer_analog_20261124/eval/analog_v4_24k/analog_mixed/w1_all_q.parquet"
NATIVE = DATA / "aligned/cands_w1_all"
MODEL = RUN / "best.pt"
ROUTE_META = WRITER_OUT / "route/route.json"
DECODE_META = WRITER_OUT / "decode/decode.json"
PARTS = ("sp_tok.npy", "sp_off.npy", "c_sp.npy", "c_formula.npy", "cands.parquet", "vocab.json")


def incumbent(paths: dict[str, Path], route: pl.DataFrame) -> pl.DataFrame:
    rows = pl.read_parquet(paths["rows"], columns=[*ID, "formula"])
    q = pl.read_parquet(paths["legacy"], columns=[*ID, "c2_q"])
    if rows.height != 1_371_319 or not rows.select(ID).equals(q.select(ID)):
        raise ValueError("frozen legacy scores lost their full-shelf row order")
    base = read_oof(rows, paths["fit"].parent, "e-m1:mk", "base")
    rows = rows.with_columns(base, q["c2_q"]).join(route.select("qid"), on="qid", how="semi")
    winner = (
        rows.with_columns(apply_2q(rows, "base", "c2_q", "legacy_2q"))
        .filter(pl.col("legacy_2q").is_finite())
        .sort(["qid", "legacy_2q", "ik14"], descending=[False, True, False])
        .unique("qid", keep="first", maintain_order=True)
        .select("qid", "ik14")
    )
    q_archive = pl.scan_parquet(ARCHIVE).join(winner.lazy(), on=ID, how="semi").collect()
    return winner.join(q_archive.select(*ID, pl.col("q").alias("archive_db_writer")), on=ID, how="left",
                       validate="1:1")


def write_compact(gen: pl.DataFrame, db: pl.DataFrame, dest: Path) -> pl.DataFrame:
    from casmi.aligned.pack import MAX_LEN
    from casmi.aligned.score import Candidates
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts

    bank = Candidates(NATIVE)
    tokens = Vocab(bank.vocab)
    distinct = gen.select("smiles", "formula").unique(maintain_order=True).with_row_index("row")
    c_db = db.select("ik14").unique().sort("ik14").with_row_index("row", offset=len(distinct))
    db_rows = bank.rows(c_db["ik14"])
    vocab_file = NATIVE / "vocab.json"
    (dest / vocab_file.name).write_bytes(vocab_file.read_bytes())

    def spelling(smi: str) -> np.ndarray:
        ids = tokens.encode(smi)
        if ids is None or len(ids) > MAX_LEN:
            return np.empty(0, np.uint8)
        return ids.astype(np.uint8)

    edits = [spelling(smi) for smi in distinct["smiles"]]
    for i in db_rows:
        at = bank.sp[i]
        edits.append(bank.tok[bank.off[at]:bank.off[at + 1]] if bank.canonical[i] else np.empty(0, np.uint8))
    lengths = np.array([len(tok) for tok in edits], dtype=np.int64)
    ok = lengths > 0
    np.save(dest / "sp_tok.npy", np.concatenate(edits), allow_pickle=False)
    np.save(dest / "sp_off.npy", np.r_[0, np.cumsum(lengths[ok])], allow_pickle=False)
    np.save(dest / "c_sp.npy", np.r_[0, np.cumsum(ok, dtype=np.int64)], allow_pickle=False)
    np.save(dest / "c_formula.npy", np.concatenate([formula_counts(distinct["formula"].to_list()),
                                                   bank.formula[db_rows]]), allow_pickle=False)
    pl.DataFrame({"ik14": [f"gen:{i}" for i in range(len(distinct))] + c_db["ik14"].to_list(),
                  "canonical": ok}).write_parquet(dest / "cands.parquet")
    return pl.concat([
        gen.join(distinct, on=["smiles", "formula"], validate="m:1")
        .with_columns(ik14=pl.lit(None, pl.String), archive_db_writer=pl.lit(None, pl.Float64))
        .select("qid", "row", "smiles", "ik14", "archive_db_writer"),
        db.join(c_db, on="ik14", validate="m:1").with_columns(smiles=pl.lit(None, pl.String))
        .select("qid", "row", "smiles", "ik14", pl.col("archive_db_writer").cast(pl.Float64)),
    ]).sort("qid", "row")


def prepare(out: Path, features: Path) -> None:
    pred = features / "features.json"
    cand_path = signed(features / "candidates.parquet", read(pred)["outputs"]["candidates.parquet"])
    blind = WRITER_OUT / "plans/blind.parquet"
    plan_meta = WRITER_OUT / "plans/blind.json"
    signed(blind, read(plan_meta)["outputs"][blind.name])
    route_file = signed(ROUTE_META.with_name("queries.parquet"), read(ROUTE_META)["outputs"]["queries.parquet"])
    with usage.Scope() as scope:
        paths, _ = sources(DATA)
        route = requests(paths).select("qid", "spectra").sort("qid")
        if not route.equals(pl.read_parquet(route_file).sort("qid")):
            raise ValueError("feature comparator route differs from signed decode acquisitions")
        gen = pl.read_parquet(cand_path, columns=["qid", "smiles", "formula_order"])
        prompts = pl.read_parquet(blind, columns=["qid", "formula_order", "formula"])
        gen = gen.join(prompts, on=["qid", "formula_order"], how="left", validate="m:1")
        if gen["formula"].null_count():
            raise ValueError("generated candidate without a signed formula prompt")
        if gen.select("qid", "smiles").is_duplicated().any():
            raise ValueError("multiple metric-key rows for one candidate spelling")
        db = incumbent(paths, route)
        out.mkdir(parents=True)
        work = write_compact(gen, db, out)
        work.write_parquet(out / "rows.parquet")
        route.write_parquet(out / "route.parquet")
        data = {"generated_rows": len(gen), "db_top1_rows": len(db), "scope": scope.report(),
                "valid_tokens": int(len(np.load(out / "sp_tok.npy", mmap_mode="r")))}
        print(data, flush=True)
    seal(out, paths | {"code": Path(__file__), "decode": DECODE_META, "features": pred,
                       "candidates": cand_path, "route": ROUTE_META, "plan": plan_meta,
                       "db_token_store": NATIVE / "build.json", "archive_top1": ARCHIVE},
         data, "inputs.json")


def score(out: Path) -> None:
    import torch

    from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired, WriterPack
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan
    from casmi.spectra import SpectrumStore

    meta = read(out / "inputs.json")
    for name in (*PARTS, "rows.parquet", "route.parquet"):
        signed(out / name, meta["outputs"][name])
    bind = read(signed(DECODE_META, meta["inputs"]["decode"]))["inputs"]
    signed(MODEL, bind["checkpoint"])
    signed(PACK / "fit_guard.json", bind["pack"])
    signed(ANALOG / "eval_analogs/eval.parquet", bind["analogs"])
    signed(ANALOG / "meta.json", bind["analog_meta"])
    with usage.Scope() as scope, torch.inference_mode():
        pack = WriterPack(PACK)
        model, state, device = _cuda(RUN)
        if (not model.config.context_v2 or not model.config.lossless
                or state["holdout"] != pack.guard["cohort_sha256"]
                or pack.vocab.tokens != tuple(state["vocab"])):
            raise ValueError("writer is not the guarded v4 checkpoint")
        rows = pl.read_parquet(out / "rows.parquet")
        route = dict(pl.read_parquet(out / "route.parquet").iter_rows())
        qids = rows["qid"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1], True])
        query = qids[bounds[:-1]]
        sp = SpectrumStore(SPECTRA)
        known = sp.adduct_id >= 0
        store, contexts = analogs(pack, route, known)
        raw = [[s for s in route[q] if known[s]][:model.config.spectra] for q in query]
        flat = np.unique([s for scans in raw for s in scans])
        acq = Acquired.of(sp, flat, pack.vocab, peaks=PEAKS_LOSSLESS)
        cand = Candidates(out)
        ids = rows["row"].to_numpy().astype(np.int64)
        p = plan(acq, model.config, cand, ids, bounds, [np.searchsorted(flat, scans) for scans in raw],
                 cand.formula[ids], random=False, analogs=(store, [contexts[q] for q in query], pack))
        graph_pool = torch.cuda.graph_pool_handle()
        reader = ListReader(model, device, lambda: graph_pool, prior=True, overlap=True)
        start = time.monotonic()
        got = reader.read(p, log=lambda msg: print(msg, flush=True))
        scored = rows.with_columns(pl.Series(name, got[name]).fill_nan(None)
                                   for name in ("writer_canon", "writer_prior", "writer_pmi"))
        db = scored.filter(pl.col("ik14").is_not_null()).select(
            "qid", "ik14", "archive_db_writer", pl.col("writer_canon").alias("top1_db_writer")
        )
        gen = scored.filter(pl.col("smiles").is_not_null()).select(
            "qid", "smiles", "writer_canon", "writer_prior", "writer_pmi"
        ).join(db.select("qid", "top1_db_writer"), on="qid", how="left", validate="m:1").with_columns(
            writer_canon_gap=pl.col("writer_canon") - pl.col("top1_db_writer")
        )
        diff = db.select((pl.col("top1_db_writer") - pl.col("archive_db_writer")).abs()).to_series().drop_nulls()
        parity = {"paired": len(diff), "median_abs": diff.median(),
                  "p95_abs": diff.quantile(.95), "max_abs": diff.max()}
        stats = {"wall_s": time.monotonic() - start, "batches": reader.batches, "gpu_s": reader.gpu_s,
                 "vram_peak": torch.cuda.max_memory_reserved(), "parity": parity,
                 "finite_gen": gen["writer_pmi"].count(), "finite_gaps": gen["writer_canon_gap"].count(),
                 "scope": scope.report()}
        gen.write_parquet(out / "scores.parquet")
        db.write_parquet(out / "db_top1.parquet")
        print(stats, flush=True)
    seal(out, {"prepare": out / "inputs.json", "checkpoint": MODEL, "decode": DECODE_META, "code": Path(__file__)},
         stats, "scores.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "score"])
    p.add_argument("--out", type=Path, default=OQ / "read")
    p.add_argument("--features", type=Path, default=FEATURE)
    args = p.parse_args()
    if args.phase == "prepare":
        prepare(args.out, args.features)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
