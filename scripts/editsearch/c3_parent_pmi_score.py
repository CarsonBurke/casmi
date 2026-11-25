"""Stage and score native, clean C3 catalogue parent ranks on signed acquisitions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.pack import PEAKS_LOSSLESS, ROLE_TRAIN, WriterPack
from casmi.aligned.score import BUCKETS, SLOTS, Plan, ScoreShape, fill_tokens
from casmi.aligned.wdata import bucket_of, hypothesis_rows
from casmi.aligned.writer import LOSSLESS_PEAKS, WriterConfig, config_of, evidence_fields
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore
from casmi.inverse.annotate import formula_counts
from casmi.spectra import MAX_CE_VALUES
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_mixed_pack import CATALOGUE, ISOMERS, WIDTH
from scripts.editsearch.c3_mixed_pack import FORMAT as MIXED_FORMAT
from scripts.editsearch.c3_parent_pmi_inputs import FORMAT
from scripts.editsearch.c3_parent_pmi_inputs import RANK_FIELDS as RANK_SCHEMA
from scripts.editsearch.c3_preference_pack import (
    _encode_drawing,
    array_identity,
    c3_key_scan_inputs,
    output_path,
    read_admission,
    wpack_scans,
)

INPUT_FORMAT = "c3-parent-pmi-input-v1"
CATALOGUE_FIELDS = ("isomer_row", "formula", "metric_key", "smiles")
GEOMETRY = ("lossless", "sources", "context", "board", "spectra", "peaks", "energies", "alts", "vocab", "pad", "adducts", "max_len")
SPECTRAL_ARRAYS = ("peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "adduct_deltas", "s_mol")
EVIDENCE_CHUNK = 256


def _digest_only(digest: dict) -> dict:
    return {key: digest[key] for key in ("sha256", "bytes")}


def _product(directory: Path, metadata: dict, name: str) -> Path:
    return require_digest(directory / name, metadata["outputs"][name])


def _inputs(data: Path, mixed: Path, c3: Path, context: Path, pack: Path):
    mixed_meta = mixed / "meta.json"
    fit = read_json(mixed_meta)
    p = c3 / "panels.json"
    held = c3 / "manifest.json"
    registered = read_json(held)
    if (fit["format"] != MIXED_FORMAT or fit["config"]["db_source"] != "catalogue-order"
            or fit["inputs"]["c3"] != receipt.file_digest(p)
            or registered["inputs"][str(p.resolve())] != receipt.file_digest(p)):
        raise ValueError("The recipient tape and held C3 panel must be the signed copy-closed inputs")
    panel = read_json(p)
    held_q = require_digest(c3 / "queries.parquet", _digest_only(panel["outputs"]["queries.parquet"]))
    fit_q = pl.read_parquet(_product(mixed, fit, "queries.parquet")).sort("qid")
    held_rows = (pl.scan_parquet(held_q).filter(panel="clean_z")
                 .select("panel", "qid", "formula", "spectra").sort("qid").collect())
    if (len(fit_q) != fit["counts"]["fit_train_queries"] + fit["counts"]["fit_dev_queries"]
            or fit_q["qid"].n_unique() != len(fit_q) or len(held_rows) != 738 or held_rows["qid"].n_unique() != 738):
        raise ValueError("Incomplete or duplicate recipient queries")
    require_digest(pack / "fit_guard.json", fit["inputs"]["fit_guard"])
    require_digest(pack / "vocab.json", fit["inputs"]["vocab"])
    require_digest(pack / "spectra.parquet", fit["inputs"]["pack_spectra"])
    require_digest(pack / "s_role.npy", fit["inputs"]["roles"])
    _, _, veto, _, _, _, guards = read_admission(data, p, c3_key_scan_inputs(p))
    if any(fit["inputs"][name] != digest for name, digest in guards.items()):
        raise ValueError("Catalogue vetos do not bind the recipient guard")
    if fit["inputs"]["copy_closure"]["c3_queries"] != receipt.file_digest(held_q):
        raise ValueError("Recipient copy closure addresses another held scan roster")
    dev = fit_q.filter("fit_dev")["metric_key"]
    veto = pl.concat([veto, dev]).unique().sort()

    base_path = context / "context.json"
    base = read_json(base_path)
    if (base["inputs"]["c3"] != receipt.file_digest(held) or base["inputs"]["queries"] != receipt.file_digest(held_q)
            or base["inputs"]["vocab"] != fit["inputs"]["vocab"]):
        raise ValueError("Held writer context addresses another acquired C3 cohort or vocabulary")
    raw = require_digest(context / "context.npz", base["config"]["output"])
    bindings = {
        "mixed": mixed_meta, "c3": held, "held_context": base_path, "held_evidence": raw,
        "fit_spectra": pack / "spectra.parquet", "fit_guard": pack / "fit_guard.json", "catalogue": data / CATALOGUE,
        "physical_catalogue": data / CATALOGUE.parent / "np-catalogue.parquet", "isomer_store": data / ISOMERS / "meta.json",
    }
    return fit, fit_q, held_rows, raw, veto, bindings


def _physical_catalogue(data: Path, expected: dict, queries: pl.DataFrame, veto: pl.Series) -> pl.DataFrame:
    source = data / CATALOGUE
    manifest = read_json(require_digest(source, expected["receipt"]))
    catalogue = require_digest(data / CATALOGUE.parent / "np-catalogue.parquet", expected["physical_rows"])
    store_meta = require_digest(data / ISOMERS / "meta.json", expected["isomer_store"])
    if output_path(source, manifest, catalogue.name) != catalogue or manifest["catalogue"] != read_json(store_meta)["build"]:
        raise ValueError("The natural-product catalogue was signed for another physical isomer generation")
    rows = (pl.scan_parquet(catalogue).select(*CATALOGUE_FIELDS, "flags")
            .join(queries.select("formula").unique().lazy(), on="formula", how="semi")
            .filter(~pl.col("metric_key").is_in(veto.implode()))
            .with_columns(pl.col("isomer_row").cast(pl.Int64)).sort("formula", "isomer_row")
            .unique(["formula", "metric_key"], keep="first", maintain_order=True).collect())
    store = IsomerStore.open(data / ISOMERS, unmasked=True)
    at = rows["isomer_row"].to_numpy()
    if (not len(at) or at.min() < 0 or at.max() >= len(store) or len(np.unique(at)) != len(at)
            or not np.array_equal(store.ident[at], at) or not np.array_equal(store.flags[at], rows["flags"])
            or not ((store.flags[at] & (COCONUT | LOTUS)) != 0).all()
            or not np.array_equal(store.smiles(at), rows["smiles"])
            or not np.array_equal(store.group_formula[store.group_of(at)], formula_counts(rows["formula"].to_list()))
            or not rows["metric_key"].str.contains(r"^[A-Z]{14}$").all()):
        raise ValueError("Natural-product candidate rows do not match their physical representatives")
    return rows.select(*CATALOGUE_FIELDS)


def _encode_catalogue(rows: pl.DataFrame, mixed: Path, fit: dict, vocab: Vocab, max_len: int,
                      workers: int) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, int]:
    names = ("db_catalogue_row.npy", "db_off.npy", "db_tok.npy")
    old_rows, old_off, old_tokens = (np.load(_product(mixed, fit, name), mmap_mode="r", allow_pickle=False) for name in names)
    physical = rows["isomer_row"].to_numpy()
    reuse = np.zeros(len(rows), dtype=bool)
    if len(old_rows):
        order = np.argsort(old_rows)
        positions = np.searchsorted(old_rows, physical, sorter=order)
        positions = order[positions.clip(max=len(order) - 1)]
        lengths = np.diff(old_off)[positions]
        reuse = (old_rows[positions] == physical) & (lengths > 0) & (lengths <= max_len)
    tokens: list[np.ndarray | None] = [None] * len(rows)
    for i in np.flatnonzero(reuse):
        a, b = old_off[positions[i]:positions[i] + 2]
        tokens[i] = old_tokens[a:b]
    pending = rows["smiles"].filter(pl.Series(~reuse)).to_list()
    encoder = partial(_encode_drawing, vocab=vocab, max_len=max_len)
    if workers > 1 and len(pending) > 256:
        with get_context("forkserver").Pool(workers) as pool:
            returns = list(pool.imap(encoder, pending, chunksize=64))
    else:
        returns = list(map(encoder, pending))
    for i, (_, formula, tok) in zip(np.flatnonzero(~reuse), returns, strict=True):
        if formula == rows["formula"][int(i)]:
            tokens[i] = tok
    usable = [tok is not None for tok in tokens]
    flat = [tok for tok in tokens if tok is not None]
    if not flat:
        raise ValueError("No physical catalogue representative can be spelled by the native parent writer")
    return rows.filter(pl.Series(usable)), np.concatenate(flat).astype(np.uint8, copy=False), np.r_[
        0, np.cumsum([len(tok) for tok in flat], dtype=np.int64)], int(reuse.sum())


def pair_candidates(queries: pl.DataFrame, catalogue: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compact row map for same-formula, nonself pairs; empty query bags retain offsets."""
    indexed = catalogue.select("formula", "metric_key").with_row_index("candidate")
    pairs = (queries.with_row_index("bag").select("bag", "formula", "own_key", "readable")
             .filter("readable").join(indexed, on="formula", how="inner")
             .filter((pl.col("own_key").is_null()) | (pl.col("own_key") != pl.col("metric_key")))
             .sort("bag", "candidate"))
    off = np.r_[0, np.cumsum(np.bincount(pairs["bag"].to_numpy(), minlength=len(queries)), dtype=np.int64)]
    return pairs["candidate"].to_numpy(), off


def _held_encoder(path: Path, queries: pl.DataFrame, config: WriterConfig, formulas: np.ndarray):
    with np.load(path, allow_pickle=False) as bank:
        slots = bank["spectra"]
        if (not np.array_equal(bank["qids"], queries["qid"].to_numpy()) or not np.array_equal(bank["formula"], formulas)
                or slots.shape != (len(queries), config.spectra)
                or any(not _ordered_subset(present[present >= 0], raw[:config.spectra])
                       for present, raw in zip(slots, queries["spectra"], strict=True))):
            raise ValueError("Held evidence changed the signed query, formula or acquisition order")
        evidence = {name: bank[name] for name in evidence_fields(config)}
        if evidence["source"].any():
            raise ValueError("Held parent ranking requires measured-only evidence")
    return (slots >= 0).any(1), evidence


def _ordered_subset(selected: np.ndarray, registered) -> bool:
    at = iter(registered)
    return all(any(want == actual for actual in at) for want in selected)


def _fit_scans(pack: Path, fit: pl.DataFrame, role: np.ndarray) -> list[np.ndarray]:
    physical = fit["spectra"].explode(empty_as_null=False).to_numpy()
    scan_map = (wpack_scans(pack, role, "spectra", pl.Series(np.unique(physical)))
                .filter((pl.col("role") & ROLE_TRAIN) > 0).select("pack_mol", "spectra", "pack_row"))
    wanted = (fit.select("pack_mol", "spectra", "wpack_rows").explode("spectra", "wpack_rows", empty_as_null=False)
              .join(scan_map, on=["pack_mol", "spectra"], how="left", validate="1:1"))
    if len(wanted) != len(physical) or wanted["pack_row"].null_count() or (wanted["wpack_rows"] != wanted["pack_row"]).any():
        raise ValueError("Fit query context does not address the signed physical writer acquisitions")
    return [np.asarray(s, dtype=np.int64) for s in fit["wpack_rows"]]


def _write_evidence(out: Path, pack: WriterPack, config: WriterConfig, fit: list[np.ndarray],
                    formulas: np.ndarray, held: dict[str, np.ndarray], bounds: np.ndarray) -> None:
    n = len(formulas)
    expected_fields = ScoreShape(BUCKETS[0], config).bucket.fields(config)
    files = {}
    for field, array in held.items():
        dtype, shape = expected_fields[field]
        if array.dtype != dtype or array.shape[1:] != shape[1:]:
            raise ValueError(f"Prepared {field} differs from native lossless scoring geometry")
        files[field] = np.lib.format.open_memmap(out / f"{field}.npy", mode="w+", dtype=dtype, shape=(n, *shape[1:]))
    fit_scored = np.flatnonzero(np.diff(bounds[:len(fit) + 1]) > 0)

    def write_fit(batch: np.ndarray) -> None:
        evidence = hypothesis_rows(pack, config, [fit[i] for i in batch], formulas[batch])
        for field, file in files.items():
            file[batch] = evidence[field]

    # Warm the registered native annotator before dispatch. Each worker writes disjoint hypothesis rows.
    if len(fit_scored):
        write_fit(fit_scored[:EVIDENCE_CHUNK])
        with ThreadPoolExecutor(max_workers=grant()) as writer:
            rest = (fit_scored[a:a + EVIDENCE_CHUNK] for a in range(EVIDENCE_CHUNK, len(fit_scored), EVIDENCE_CHUNK))
            list(writer.map(write_fit, rest))
    for name, file in files.items():
        file[len(fit):] = held[name]
        file.flush()


def prepare(data: Path, mixed: Path, c3: Path, context: Path, pack: Path, out: Path) -> None:
    data, mixed, c3, context, pack = (path.resolve() for path in (data, mixed, c3, context, pack))
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(out) as dest:
        manifest, fit, held, raw, veto, inputs = _inputs(data, mixed, c3, context, pack)
        writer = WriterPack(pack)
        config = WriterConfig(vocab=len(writer.vocab.tokens), pad=writer.vocab.pad, adducts=len(writer.adduct_deltas),
                              lossless=True, energies=MAX_CE_VALUES, peaks=LOSSLESS_PEAKS)
        if writer.build.get("peaks_kept", 0) != PEAKS_LOSSLESS or not writer.build.get("isotopes"):
            raise ValueError("Fit parent ranking requires the registered lossless writer pack")
        physical = array_identity(pack, SPECTRAL_ARRAYS)
        fit_scans = _fit_scans(pack, fit, writer.s_role)
        q = pl.concat([
            fit.select(pl.lit("fit").alias("panel"), "qid", "formula", "spectra", own_key="metric_key"),
            held.with_columns(pl.lit(None, dtype=pl.String).alias("own_key")),
        ])
        formulas = formula_counts(q["formula"].to_list())
        has_held, held_encoded = _held_encoder(raw, held, config, formulas[len(fit):])
        q = q.with_columns(pl.Series("readable", np.r_[[bool(len(s)) for s in fit_scans], has_held]))
        catalogue = _physical_catalogue(data, manifest["inputs"]["db"], q, veto)
        selected, tok, off, reuse = _encode_catalogue(catalogue, mixed, manifest, writer.vocab,
                                                      manifest["config"]["max_parent_tokens"], min(grant(), 8))
        rows, bounds = pair_candidates(q, selected)
        _write_evidence(dest, writer, config, fit_scans, formulas, held_encoded, bounds)
        if physical != array_identity(pack, SPECTRAL_ARRAYS):
            raise ValueError("The physical fit spectrum arrays changed during CPU staging")
        for name, a in (("formula", formulas), ("bounds", bounds), ("candidates", rows), ("tokens", tok), ("token_off", off)):
            np.save(dest / f"{name}.npy", a, allow_pickle=False)
        q.drop("own_key").write_parquet(dest / "queries.parquet")
        selected.write_parquet(dest / "catalogue.parquet")
        stats = q.select("panel", pl.Series("candidate_n", np.diff(bounds))).group_by("panel").agg(
            queries=pl.len(), pairs=pl.col("candidate_n").sum(), scored_queries=(pl.col("candidate_n") > 0).sum()).sort("panel").to_dicts()
        meta = receipt.receipt(inputs, {"format": INPUT_FORMAT, "writer": asdict(config), "vocab": writer.vocab.tokens,
                                        "source_arrays": physical, "copy_closure": manifest["inputs"]["copy_closure"],
                                        "panels": stats, "distinct_candidates": len(selected), "spellings_reused": reuse})
        meta["paths"] = {k: str(p.resolve(strict=True)) for k, p in inputs.items()}
        meta["outputs"] = {p.name: receipt.file_digest(p) for p in dest.iterdir()}
        meta["scope"] = scope.report()
        receipt.write(dest / "meta.json", meta)
    print(f"Prepared {stats}, {len(selected):,} distinct candidates, {reuse:,} cached spellings reused", flush=True)


def _native_batches(config: WriterConfig, formulas: np.ndarray, arrays: dict[str, np.ndarray], boundaries: np.ndarray,
                    candidate: np.ndarray, token_off: np.ndarray, tokens: np.ndarray):
    """Pack the native reader's slots from CPU-annotated query rows, reusing each exact hypothesis."""
    import torch

    lengths = np.diff(token_off)[candidate]
    buckets = bucket_of(lengths, BUCKETS)
    for b, shape in enumerate(ScoreShape(bucket, config) for bucket in BUCKETS):
        capacity = shape.bucket.rows
        payload, v = shape.empty(config.pad)
        size, slot, pending = 0, 0, []
        for i in np.flatnonzero(np.diff(boundaries) > 0):
            a, z = boundaries[i:i + 2]
            members = np.flatnonzero(buckets[a:z] == b) + a
            while len(members):
                if slot == SLOTS or size == capacity:
                    yield b, torch.from_numpy(payload), np.concatenate(pending)
                    payload, v = shape.empty(config.pad)
                    size, slot, pending = 0, 0, []
                v["formula"][slot] = formulas[i]
                for name, evidence in arrays.items():
                    v[name][slot] = evidence[i]
                take = min(len(members), capacity - size)
                records, members = members[:take], members[take:]
                fill_tokens(v["tokens"], v["owner"], size, slot, tokens, token_off, candidate[records].astype(np.int64))
                pending.append(records)
                size += take
                slot += 1
        if size:
            yield b, torch.from_numpy(payload), np.concatenate(pending)


def rank_top(queries: pl.DataFrame, catalogue: pl.DataFrame, bounds: np.ndarray,
             candidate: np.ndarray, scores: np.ndarray) -> pl.DataFrame:
    """Assign slots after dropping unscored nominees, tie-breaking by the physical catalogue ordinal."""
    q = np.repeat(np.arange(len(queries), dtype=np.uint32), np.diff(bounds))
    if scores.shape != q.shape or len(candidate) != len(q):
        raise ValueError("Native PMI scores no longer address all staged candidate pairs")
    finite = np.isfinite(scores)
    ranks = (pl.DataFrame({"bag": q[finite], "candidate": candidate[finite], "score": scores[finite]})
             .join(catalogue.select("isomer_row").with_row_index("candidate"), on="candidate", validate="m:1")
             .sort(["bag", "score", "isomer_row"], descending=[False, True, False])
             .group_by("bag", maintain_order=True).head(WIDTH)
             .with_columns(slot=pl.int_range(pl.len()).over("bag").cast(pl.UInt8)))
    return (ranks.join(queries.select("panel", "qid").with_row_index("bag"), on="bag", validate="m:1")
            .join(catalogue.with_row_index("candidate").drop("isomer_row"), on="candidate", validate="m:1")
            .select(pl.col(name).cast(dtype) for name, dtype in RANK_SCHEMA.items()).sort("panel", "qid", "slot"))


def score(prepared: Path, release: Path, checkpoint: Path | None, out: Path) -> None:
    import os

    import torch

    from casmi.aligned.retriever_fit import check_checkpoint, verify_release
    from casmi.aligned.score import ListReader
    from casmi.aligned.writer import Writer
    from casmi.cuda_graph import use_expandable_segments

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Native parent PMI scoring requires a queued CUDA lease")
    admitted = verify_release(release)
    path = Path(admitted["checkpoint"])
    if checkpoint is not None and checkpoint.resolve() != path.resolve():
        raise ValueError("The requested checkpoint differs from the admitted final writer")
    seal = prepared / "meta.json"
    meta = read_json(seal)
    if (meta["config"]["format"] != INPUT_FORMAT
            or admitted["fit_recipients_sha256"] != meta["inputs"]["mixed"]["sha256"]):
        raise ValueError("The parent checkpoint does not withhold these signed fit recipients")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    check_checkpoint(state, admitted["binding"], admitted["manifest"]["config"]["cohort_sha256"])
    if (
        state["pmi_retriever"]["copy_closure_sha256"] != meta["config"]["copy_closure"]["v3_proof"]["sha256"]
        or tuple(state["vocab"]) != tuple(meta["config"]["vocab"])
    ):
        raise ValueError("The admitted retriever uses another physical copy closure or vocabulary")
    config = config_of(state["config"])
    if any(getattr(config, k) != meta["config"]["writer"][k] for k in GEOMETRY):
        raise ValueError("The admitted retriever differs from the staged native score geometry")

    def read(name):
        return np.load(_product(prepared, meta, f"{name}.npy"), mmap_mode="r", allow_pickle=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(out) as dest, torch.inference_mode():
        queries = pl.read_parquet(_product(prepared, meta, "queries.parquet"))
        catalogue = pl.read_parquet(_product(prepared, meta, "catalogue.parquet"))
        formulas, bounds, candidate, tok, off = (read(n) for n in ("formula", "bounds", "candidates", "tokens", "token_off"))
        arrays = {name: read(name) for name in evidence_fields(config)}
        use_expandable_segments()
        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
        model = Writer(config, Vocab(tuple(state["vocab"]))).to(device).eval()
        model.load_state_dict(state["model"])
        pool = torch.cuda.graph_pool_handle()
        reader = ListReader(model, device, pool=lambda: pool, prior=True, overlap=True)
        size = len(candidate)
        records = np.arange(size, dtype=np.int64)
        batches = _native_batches(config, formulas, arrays, bounds, candidate, off, tok)
        scored = reader.read(Plan(size, records, np.ones(size, bool), batches, candidate),
                             log=lambda m: print(m, flush=True))["writer_pmi"]
        ranks = rank_top(queries, catalogue, bounds, candidate, scored)
        output = dest / "ranks.parquet"
        ranks.write_parquet(output)
        stamp = receipt.receipt({"prepared": seal, "release": release, "checkpoint": path}, {
            "score": "canonical conditional log probability minus canonical formula-only log probability",
            "panels": meta["config"]["panels"], "rank_rows": len(ranks), "checkpoint_step": state["step"],
            "finite_pairs": int(np.isfinite(scored).sum()), "score_batches": reader.batches,
            "gpu_wall_s": reader.gpu_s, "gpu_peak_bytes": torch.cuda.max_memory_allocated(device), "scope": scope.report(),
        })
        stamp["format"] = FORMAT
        stamp["inputs"].update({k: meta["inputs"][k] for k in ("mixed", "c3")})
        stamp["inputs"]["queries"] = meta["outputs"]["queries.parquet"]
        stamp["paths"] = {k: str(p.resolve(strict=True)) for k, p in {
            "prepared": seal, "queries": prepared / "queries.parquet", "release": release, "checkpoint": path,
            "mixed": Path(meta["paths"]["mixed"]), "c3": Path(meta["paths"]["c3"]),
        }.items()}
        stamp["outputs"] = {output.name: receipt.file_digest(output)}
        receipt.write(dest / "meta.json", stamp)
    print(f"Signed {len(ranks):,} ranked native parent slots", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("data", "mixed", "c3", "context", "pack", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    s = sub.add_parser("score")
    for name in ("prepared", "release", "out"):
        s.add_argument(f"--{name}", type=Path, required=True)
    s.add_argument("--checkpoint", type=Path)
    a = ap.parse_args()
    if a.command == "prepare":
        prepare(a.data, a.mixed, a.c3, a.context, a.pack, a.out)
    else:
        score(a.prepared, a.release, a.checkpoint, a.out)


if __name__ == "__main__":
    main()
