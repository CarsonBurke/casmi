"""Decode the complete label-free ABSENT suffix and nominate novel W1 metric keys."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.queries import read_queries
from scripts.c3_rerank import w1
from scripts.c3_rerank.pool import NSCANS, WRITER
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_w1_writer_issue import read, signed, sources

WORK = Path("tmp/writer_analog_20261124")
RUN = WORK / "runs/analog_v4_24k"
CONTEXT = WORK / "analog_store_v4_clean"
FRONTIER = Path("tmp/lead_ideas_20261126/frontier_w1_rows.parquet")
WIDTH, DEPTH, DRAWS = 16, 64, 512
PREFIX, CUT = 550, 1375


def requests(data: Path, out: Path) -> None:
    from casmi.spectra import SpectrumStore

    paths, _ = sources(data)
    old, archive, _, _ = w1._archives(data)
    roster = signed(data / w1.LABELS, archive["inputs"]["labels"])
    prefix = old / "oof_final/writer-multi-guarded.parquet"
    signed(prefix, archive["outputs"][prefix.name])
    gate = pl.read_parquet(paths["gate_rows"], columns=["qid", "p_absent"])
    ranked = (gate.filter(pl.col("p_absent").is_finite())
              .sort("p_absent", "qid", descending=[True, False])
              .with_row_index("route_rank", offset=1))
    eligible = pl.read_parquet(roster, columns=["qid", "guarded"]).filter("guarded").select("qid")
    strict = ranked.head(CUT).join(eligible, on="qid", how="semi", maintain_order="left")
    expected_prefix = pl.read_parquet(prefix, columns=["qid"])
    if (gate.height != 2750 or ranked.height != 2749 or strict.height != 1371
            or not strict.filter(pl.col("route_rank") <= PREFIX).select("qid").sort("qid")
            .equals(expected_prefix.select("qid").sort("qid"))):
        raise ValueError("widening changed the signed ABSENT route or the original strict prefix")

    wr = data / WRITER
    guard_path = wr / "fit_guard.json"
    guard = read(guard_path)
    query_path = signed(wr / "queries.parquet", guard["overlays"]["queries.parquet"])
    scans_path = wr / "spectra.parquet"
    split_path = data / "splits/queries.parquet"
    split = read_queries(split_path).select("qid", "mol_id")
    acquisitions = pl.read_parquet(query_path).filter(set="eval").select(
        "mol_id", pl.col("qid").alias("pack_qid"), pl.col("spectra").list.head(NSCANS).alias("pack_scans"),
    )
    q = (strict.filter(pl.col("route_rank") > PREFIX)
         .join(split, on="qid", how="left", validate="1:1")
         .join(acquisitions, on="mol_id", how="left", validate="m:1", maintain_order="left"))
    if q.height != 822 or q["pack_scans"].null_count() or q["pack_scans"].list.len().min() < 1:
        raise ValueError("the widened strict routes lack exact writer acquisitions")
    pack_to_raw = pl.read_parquet(scans_path, columns=["spec_id"])["spec_id"].to_numpy()
    scans = [pack_to_raw[np.asarray(x, np.int64)].tolist() for x in q["pack_scans"]]
    spectrum_path = data / "corpus/spectra_store"
    spectra = SpectrumStore(spectrum_path)
    for mol, rows in zip(q["mol_id"], scans, strict=True):
        if len(set(rows)) != len(rows) or not np.all(spectra.mol_id[rows] == mol):
            raise ValueError("writer scan owner or physical acquisition changed")
    q = q.with_columns(panel=pl.lit("w1"), spectra=pl.Series(scans, dtype=pl.List(pl.Int64)))

    # Only blind columns enter formula and structural seed nomination.
    frontier = data / FRONTIER
    f = (pl.scan_parquet(frontier).select("qid", "ik14", "formula", "full_analog_mixed")
         .join(q.select("qid").lazy(), on="qid", how="semi")
         .filter(pl.col("formula").is_not_null() & pl.col("full_analog_mixed").is_finite())
         .collect().sort("qid", "full_analog_mixed", "formula", "ik14",
                         descending=[False, True, False, False]))
    formulas = f.group_by("qid", maintain_order=True).head(1).select("qid", "formula")
    seeds = (f.join(formulas, on=["qid", "formula"], how="semi", maintain_order="left")
             .group_by("qid", maintain_order=True).agg(pl.col("ik14").unique(maintain_order=True).head(4).alias("seeds")))
    q = q.join(formulas, on="qid", how="left", validate="1:1").join(seeds, on="qid", how="left", validate="1:1")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        q.write_parquet(dest / "requests.parquet")
        meta = receipt.receipt({
            "gate": paths["gate"], "gate_rows": paths["gate_rows"], "roster": roster, "prefix": prefix,
            "split": split_path, "formula_and_seeds": frontier, "fit_guard": guard_path,
            "writer_acquisitions": query_path, "writer_scan_ids": scans_path,
            "physical_meta": spectrum_path / "meta.parquet",
        }, {"format": "w1-score-only-suffix-v1", "cuts": [PREFIX, 962, CUT],
            "strict_requests": q.height, "with_formula": q["formula"].len() - q["formula"].null_count(),
            "draws_per_formula": DRAWS})
        meta["outputs"] = {"requests.parquet": receipt.file_digest(dest / "requests.parquet")}
        receipt.write(dest / "requests.json", meta)
    print(meta["config"], flush=True)


def decode(data: Path, plan: Path, out: Path) -> None:
    import torch

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import CANDS, Candidates, _cuda
    from casmi.cuda_graph import use_expandable_segments
    from casmi.device import inference_autocast_dtype
    from casmi.inverse.annotate import formula_counts
    from scripts.aligned import w1_c3_rescue as recipe
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16, _simulate_db_seed_bank

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("the writer requires the scheduled GPU lease")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    plan_meta = plan / "requests.json"
    binding = read(plan_meta)
    plan_path = signed(plan / "requests.parquet", binding["outputs"]["requests.parquet"])
    q = pl.read_parquet(plan_path).filter(pl.col("formula").is_not_null()).sort("route_rank")
    if not q.height or q.height != binding["config"]["with_formula"] or q["seeds"].null_count():
        raise ValueError("invalid blind formula or seed roster")
    writer_path = data / RUN
    writer_proof = writer_path / "training_receipt.json"
    signed(writer_path / "best.pt", read(writer_proof)["completion"]["best_pt"])
    wr = data / WRITER
    guard_path = signed(wr / "fit_guard.json", binding["inputs"]["fit_guard"])
    pack = WriterPack(wr)
    analog = data / CONTEXT
    neighbors = recipe._load_analog_list(analog, "eval", "mixed", q["pack_qid"].to_numpy())
    if neighbors is None or len(neighbors) != q.height:
        raise ValueError("guarded analog inputs do not bind to the requested writer rows")
    ckpt = recipe.DEFAULT_TEACHER_CKPT
    candidates = Candidates(CANDS["w1_all"])
    seed_lists = q["seeds"].to_list()
    unique = sorted({seed for seeds in seed_lists for seed in seeds})
    seed_ids = {seed: i for i, seed in enumerate(unique)}
    owner_ids = [[seed_ids[k] for k in seeds] for seeds in seed_lists]
    formulas = formula_counts(q["formula"].to_list())
    kinds = [recipe.SLICE_SPEC[i][2] for i in recipe.TOP1_SLICES]
    spectra = [np.asarray(s, np.int64) for s in q["pack_scans"]]
    with _sealed_directory(out) as dest, usage.Scope() as scope, torch.inference_mode():
        start = time.monotonic()
        bank = _simulate_db_seed_bank(unique, {}, candidates, ckpt, torch.device("cuda"))
        model, state, device = _cuda(writer_path)
        dtype = inference_autocast_dtype(device, fp32=False)
        if dtype is not None:
            _cast_decoder_bf16(model, dtype)
        ids, scores, done, times = recipe._decode_slices(
            model, pack.vocab, pack, q["qid"].to_numpy(), spectra, AnalogStore(analog), neighbors,
            [formulas] * len(kinds), kinds, [owner_ids] * len(kinds), bank, candidates,
            DEPTH, 32, "w1_widen_blind_top1",
        )
        if ids.shape[:2] != (q.height, DRAWS):
            raise ValueError("writer changed the frozen per-query draw budget")
        tape = dest / "draws.npz"
        np.savez(tape, qids=q["qid"].to_numpy(), ids=ids, scores=scores, done=done)
        meta = receipt.receipt({
            "plan": plan_meta, "requests": plan_path, "writer": writer_path / "best.pt",
            "writer_proof": writer_proof, "writer_guard": guard_path, "synthetic_teacher": ckpt,
        }, {
            "format": "w1-widened-blind-top1-v1", "step": int(state["step"]), "slots": kinds,
            "draws": q.height * DRAWS, "with_formula": q.height, "unique_seeds": len(unique),
            "memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "seconds": time.monotonic() - start, "main": times, "usage": scope.report(),
        })
        meta["outputs"] = {"draws.npz": receipt.file_digest(tape)}
        receipt.write(dest / "decode.json", meta)
    print(meta["config"], flush=True)


def spellings(qids, ids, scores, valid, vocab) -> pl.DataFrame:
    """Collapse identical token sequences without asking RDKit to enumerate tautomers."""
    rows = []
    decoded = {}
    for query, tokens, logits, done in zip(qids, ids, scores, valid, strict=True):
        for tok, value in zip(tokens[done], logits[done], strict=True):
            fingerprint = tok.tobytes()
            if fingerprint not in decoded:
                decoded[fingerprint] = vocab.decode(tok)
            if draw := decoded[fingerprint]:
                rows.append((int(query), draw, float(value)))
    return (pl.DataFrame(rows, schema={"qid": pl.UInt32, "smiles": pl.String, "writer": pl.Float64}, orient="row")
            .group_by("qid", "smiles").agg(pl.col("writer").max(), pl.len().alias("draw_count"))
            .sort("qid", "writer", "smiles", descending=[False, True, False]))


def exact_prefix(raw: pl.DataFrame, q: pl.DataFrame, incumbent: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, int]:
    """Resolve ordered spellings only until the 16th novel metric key is proven."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import keys_sharing, metric_keys

    RDLogger.DisableLog("rdApp.*")
    pending = (raw.join(q.select("qid", "formula").rename({"formula": "blind_formula"}), on="qid", validate="m:1",
                        maintain_order="left").with_row_index("draw_row"))
    output = pending.head(0).with_columns(key=pl.lit(None, pl.String), formula=pl.lit(None, pl.String))
    formulas = {}
    seen = 0
    while pending.height:
        batch = pending.group_by("qid", maintain_order=True).head(24)
        new = batch.filter(~pl.col("smiles").is_in(list(formulas))).get_column("smiles").unique()
        for smiles in new:
            mol = Chem.MolFromSmiles(smiles)
            formulas[smiles] = None if mol is None else CalcMolFormula(mol)
        tested = batch.with_columns(formula=pl.col("smiles").replace_strict(formulas, return_dtype=pl.String))
        tested = tested.filter(pl.col("formula") == pl.col("blind_formula"))
        keys = metric_keys(tested["smiles"].to_list(), workers=workers)
        tested = tested.with_columns(key=pl.Series(keys.astype(str)))
        seen += len(tested)
        output = (pl.concat([output, tested.select(output.columns)])
                  .filter(pl.col("key").str.contains(r"^[A-Z]{14}$"))
                  .join(incumbent, on=["qid", "key"], how="anti", maintain_order="left")
                  .sort("qid", "writer", "draw_row", descending=[False, True, False])
                  .unique(["qid", "key"], keep="first", maintain_order=True)
                  .group_by("qid", maintain_order=True).head(WIDTH))
        complete = output.group_by("qid").len().filter(pl.col("len") == WIDTH).select("qid")
        pending = (pending.join(batch.select("draw_row"), on="draw_row", how="anti", maintain_order="left")
                   .join(complete, on="qid", how="anti", maintain_order="left"))
    if output.is_empty():
        raise ValueError("no exact-formula novel nominations")
    output = output.with_columns(writer_rank=pl.col("key").cum_count().over("qid"))
    # Same-key mass includes all spellings that could belong to a nominated key.
    keyed = keys_sharing(raw["smiles"], output["smiles"], workers, groups=raw["qid"], target_groups=output["qid"])
    exact_draws = (raw.select("qid", "draw_count").with_columns(key=pl.Series(keyed.astype(str)))
                   .join(output.select("qid", "key"), on=["qid", "key"], how="semi")
                   .group_by("qid", "key").agg(pl.col("draw_count").sum()))
    return (output.drop("draw_count", "blind_formula", "draw_row")
            .join(exact_draws, on=["qid", "key"], validate="1:1", maintain_order="left")), seen


def prepare(data: Path, plan: Path, decoded: Path, out: Path) -> None:
    from casmi.aligned.pack import WriterPack

    path, dec = plan / "requests.json", decoded / "decode.json"
    qpath = signed(plan / "requests.parquet", read(path)["outputs"]["requests.parquet"])
    q = pl.read_parquet(qpath).sort("route_rank")
    meta = read(dec)
    signed(path, meta["inputs"]["plan"])
    tape = signed(decoded / "draws.npz", meta["outputs"]["draws.npz"])
    paths, _ = sources(data)
    wr = WriterPack(data / WRITER)
    with usage.Scope() as scope, np.load(tape, allow_pickle=False) as arrays:
        qids = arrays["qids"]
        if not np.array_equal(qids, q.filter(pl.col("formula").is_not_null())["qid"].to_numpy()):
            raise ValueError("blind decode output has different routed queries")
        ids, scores, done = (arrays[k] for k in ("ids", "scores", "done"))
        valid = done & np.isfinite(scores)
        raw = spellings(qids, ids, scores, valid, wr.vocab)
        incumbent = (pl.scan_parquet(paths["rows"]).select("qid", key=pl.col("mkey").cast(pl.String))
                     .join(q.select("qid").lazy(), on="qid", how="semi").unique().collect())
        novel, keyed_count = exact_prefix(raw, q, incumbent, grant())
        pool = novel.with_columns(panel=pl.lit("w1"), ik14=pl.col("key"))
        with _sealed_directory(out) as dest:
            pool.write_parquet(dest / "pool.parquet")
            q.select("panel", "qid", "spectra", "route_rank", "p_absent", "formula").write_parquet(dest / "queries.parquet")
            novel.select("qid", "key", "writer_rank").write_parquet(dest / "novel-ranks.parquet")
            raw.select("qid", "smiles").write_parquet(dest / "raw-spellings.parquet")
            proof = receipt.receipt({
                "plan": path, "decode": dec, "tape": tape, "full_incumbent": paths["rows"],
            }, {
                "format": "frozen-c3-proposals-v1", "lane": "w1-widen-score-only", "width": WIDTH,
                "queries": q.height, "rows": pool.height, "geometry_queries": pool["qid"].n_unique(),
                "finished_draws": int(valid.sum()), "ordered_rows_keyed": keyed_count,
                "distinct_query_spellings": raw.height, "usage": scope.report(),
            })
            proof["outputs"] = {f.name: receipt.file_digest(f) for f in dest.iterdir()}
            receipt.write(dest / "pool.json", proof)
    print(proof["config"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("requests", "decode", "prepare"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    plan = args.root / "plan"
    decoded = args.root / "decoded"
    if args.mode == "requests":
        requests(args.data, plan)
    elif args.mode == "decode":
        decode(args.data, plan, decoded)
    else:
        prepare(args.data, plan, decoded, args.root / "pool")


if __name__ == "__main__":
    main()
