"""Issue the clean Writer V5 blind K16 prefix on an arbitrary physical query tape.

The input query file supplies only query IDs and ordered spectrum-store rows.
The portable bundle contains the plateau checkpoint and the exact V4 donor,
formula, and context inputs from the qualified blind evaluator.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage

FORMAT = "casmi-clean-v5-serving-bundle-v1"
OFFER_CAP = 16
DRAW_WIDTH = 64
CONTEXT_ARRAYS = ("adduct_deltas", "m_formula", "m_sp", "sp_off", "sp_tok")
SPECTRUM_FILES = ("adducts.txt", "meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy", "ce.npy")


def _queries(path: Path) -> pl.DataFrame:
    columns = pl.read_parquet_schema(path)
    names = ["qid", "spectra"]
    if "bag_id" in columns:
        names.append("bag_id")
    if ("qid" not in columns or not columns["qid"].is_integer()
            or not isinstance(columns.get("spectra"), pl.List) or not columns["spectra"].inner.is_integer()
            or ("bag_id" in columns and not columns["bag_id"].is_integer())):
        raise ValueError("clean Writer V5 requires integer query IDs, bag IDs, and lists of scan indices")
    queries = pl.read_parquet(path, columns=names).cast({"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    if queries.is_empty() or queries["qid"].n_unique() != queries.height:
        raise ValueError("clean Writer V5 requires one row per requested query")
    if "bag_id" not in queries.columns:
        queries = queries.with_columns(bag_id=pl.col("qid"))
    queries = queries.cast({"bag_id": pl.Int64})
    if (queries.select("qid", "bag_id", "spectra").null_count().row(0) != (0, 0, 0)
            or queries.filter((pl.col("qid") < 0) | (pl.col("bag_id") < 0)).height
            or queries.filter(pl.col("spectra").list.eval(pl.element().is_null()).list.any()).height):
        raise ValueError("query and bag IDs must be nonnegative and scan indices must be non-null")
    return queries.select("qid", "bag_id", "spectra").sort("qid")


def _bundle(root: Path, expected_sha256: str | None, analog_files: tuple[str, ...]) -> tuple[dict, dict]:
    manifest_path = root / "bundle.json"
    signature = receipt.file_digest(manifest_path)
    if expected_sha256 is not None and signature["sha256"] != expected_sha256:
        raise ValueError("clean writer bundle manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError("expected the portable clean Writer V5 serving bundle")
    files = manifest["files"]
    analog = [f"guard/analog/{name}" for name in analog_files]
    required = {
        "adducts.txt", "context/vocab.json", "context/fit_guard.json", "fit/best.pt", "fit/fit.json",
        "guard/roles.json", "guard/analog/meta.json", "formulas/f_mass.npy", "formulas/f_formula.npy",
        *(f"context/{name}.npy" for name in CONTEXT_ARRAYS), *analog,
    }
    for name in sorted(required):
        if receipt.file_digest(root / name) != files.get(name):
            raise ValueError(f"missing or changed clean writer input: {name}")
    fit = json.loads((root / "fit/fit.json").read_text())
    if (fit.get("format") != "casmi-writer-v5-v4-fit-v1" or fit.get("plateau_reached") is not True
            or fit["outputs"]["generator_checkpoint"] != files["fit/best.pt"]
            or fit["inputs"]["roles"] != files["guard/roles.json"]
            or fit["inputs"]["analog"] != files["guard/analog/meta.json"]
            or fit["inputs"]["writer_pack"] != files["context/fit_guard.json"]):
        raise ValueError("checkpoint, fit guard, and donor bank must match the clean plateau receipt")
    bank = json.loads((root / "guard/analog/meta.json").read_text())
    roles = json.loads((root / "guard/roles.json").read_text())
    guard = json.loads((root / "context/fit_guard.json").read_text())
    if (roles["zero_exposure"] is not True or bank["roles"] != files["guard/roles.json"]
            or bank["pack_cohort_sha256"] != roles["cohort_sha256"]
            or roles["cohort_sha256"] != guard["cohort_sha256"]
            or any(bank["outputs"][Path(name).name] != files[name] for name in analog)):
        raise ValueError("clean analog arrays and context roles do not match their release provenance")
    return signature, files["fit/best.pt"]


def _map(root: Path, name: str) -> np.ndarray:
    return np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def _decode_and_issue(model, vocab, source, context, spectra, queries, prompts, bank, donors, device,
                      work: Path, query_batch: int, workers: int):
    import torch

    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.stage1_guided_decode import decode_panel
    from scripts.specworld.evaluate_clean_writer import (
        DrawResolver, ROUTE_DRAWS, ROUTE_NAMES, TOTAL_DRAWS, _rank_queries,
    )

    qids = prompts.filter(route=0)["qid"].to_numpy()
    if not len(qids):
        empty = np.empty((0, TOTAL_DRAWS))
        offers, chemistry, _ = _rank_queries(qids, None, empty.astype(bool), empty, [], None)
        return offers, chemistry, [], 0.0, 0.0

    positions = {qid: i for i, qid in enumerate(queries["qid"])}
    take = [positions[qid] for qid in qids]
    workspaces, stages, formulas = {}, [], []
    started = perf_counter()
    try:
        for i, (name, draws) in enumerate(zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True)):
            route = prompts.filter(route=i)
            if not np.array_equal(route["qid"].to_numpy(), qids):
                raise ValueError("a formula route changed the ordered live query IDs")
            text = route["formula"].to_list()
            formulas.append(text)
            stages.append(decode_panel(
                model, vocab, source, context, qids, formula_counts(text), [spectra[j] for j in take], [0.0],
                draws, DRAW_WIDTH, query_batch, work, name, workspaces,
                an_store=bank, an_list=[donors[j] for j in take], seed=173 + i, grouped_cross=True,
            ))
    finally:
        for key in [k for k in workspaces if isinstance(k, tuple) and k[0] == "gws"]:
            workspaces.pop(key).close()
    torch.cuda.synchronize(device)
    decode_s = perf_counter() - started

    started = perf_counter()
    ids = np.empty((len(qids), TOTAL_DRAWS, model.config.max_len), np.uint8)
    done = np.empty((len(qids), TOTAL_DRAWS), bool)
    scores = np.empty((len(qids), TOTAL_DRAWS), np.float32)
    off = 0
    for name, draws in zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True):
        dest = slice(off, off + draws)
        with np.load(work / f"{name}_w0p00.npz", allow_pickle=False) as tape:
            if not np.array_equal(tape["qids"], qids):
                raise ValueError("the clean Writer token tape changed the query order")
            ids[:, dest], done[:, dest], scores[:, dest] = tape["ids"], tape["done"], tape["score_cond"]
        off += draws
    chemistry_workers = (ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"))
                         if workers > 1 else nullcontext())
    with chemistry_workers as pool:
        resolver = DrawResolver(vocab, pool)
        offers, chemistry, _ = _rank_queries(qids, ids, done, scores, list(zip(*formulas, strict=True)), resolver)
    resolver.publish_cache()
    return offers, chemistry, stages, decode_s, perf_counter() - started


def infer_v5(
    *, bundle: Path, queries: Path, query_store: Path, out: Path, query_batch: int = 32, workers: int = 4,
    force_fp16: bool = False, allocator_gib: float = 13.0, bundle_sha256: str | None = None,
    queries_sha256: str | None = None,
) -> dict:
    """Run the guarded clean neural writer and publish an exact-key candidate tape."""
    import torch

    import casmi.device as precision
    from casmi.cuda_graph import use_expandable_segments

    if workers < 1 or query_batch < 1 or not np.isfinite(allocator_gib) or allocator_gib <= 0:
        raise ValueError("workers, query batch, and allocator size must be positive")
    use_expandable_segments()
    if force_fp16:
        precision.amp_dtype = lambda _device="cuda": torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import adduct_deltas
    from casmi.aligned.score import _cuda
    from casmi.compile_cache import grant
    from casmi.denovo.tokens import Vocab
    from casmi.spectra import AdductVocab
    from casmi.specworld.data import check_unsealed
    from numba import config, set_num_threads
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.writer_v5_v4_analogs import INDEX, LIBRARY, OUTPUTS, AnalogIndex
    from scripts.specworld.evaluate_clean_writer import QUERY_SCHEMA, TOTAL_DRAWS, _acquire, _formulas, _prompt_routes

    started = perf_counter()
    bundle, queries, query_store, out = map(check_unsealed, (bundle, queries, query_store, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    query_digest = receipt.file_digest(queries)
    if queries_sha256 is not None and query_digest["sha256"] != queries_sha256:
        raise ValueError("query tape digest mismatch")
    roster = _queries(queries)
    proof, checkpoint = _bundle(bundle, bundle_sha256, tuple(name for name in OUTPUTS if name.endswith(".npy")))
    raw = {name: receipt.file_digest(query_store / name) for name in SPECTRUM_FILES}
    bindings_s = perf_counter() - started

    with usage.Scope() as scope, TemporaryDirectory(prefix=".clean-v5-", dir=out.parent) as staging:
        staging = Path(staging)
        stage = staging / "result"
        stage.mkdir()
        setup = perf_counter()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Writer V5")
        properties = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1.0, allocator_gib * 2**30 / properties.total_memory))
        model, state, device = _cuda(bundle / "fit")
        model_config = model.config
        context_dir = bundle / "context"
        guard = json.loads((context_dir / "fit_guard.json").read_text())
        vocab = Vocab(tuple(json.loads((context_dir / "vocab.json").read_text())["tokens"]))
        names = (bundle / "adducts.txt").read_text().split("\n")
        context = SimpleNamespace(**{name: _map(context_dir, name) for name in CONTEXT_ARRAYS})
        if (not model_config.context_v2 or not model_config.lossless or model_config.context != 4
                or not model_config.formula_head or tuple(state["vocab"]) != vocab.tokens
                or state["holdout"] != guard["cohort_sha256"] or len(names) != model_config.adducts
                or not np.array_equal(context.adduct_deltas, adduct_deltas(AdductVocab(names)), equal_nan=True)):
            raise ValueError("the clean Writer checkpoint and blind context ABI disagree")
        del state
        dtype = precision.inference_autocast_dtype(device, fp32=False)
        _cast_decoder_bf16(model, dtype)
        workers = min(workers, grant(), config.NUMBA_NUM_THREADS)
        set_num_threads(workers)
        analog = bundle / "guard/analog"
        index = AnalogIndex(analog, tuple(_map(analog, x) for x in INDEX), tuple(_map(analog, x) for x in LIBRARY),
                            threads=workers)
        bank = AnalogStore(analog)
        formulas = bundle / "formulas"
        mass, formula = _map(formulas, "f_mass"), _map(formulas, "f_formula")
        if (mass.ndim != 1 or formula.ndim != 2 or not len(mass) or len(mass) != len(formula)
                or not np.isfinite(mass).all() or np.any(mass[1:] < mass[:-1])):
            raise ValueError("the neutral formula mass and count indexes disagree")
        physical = [np.asarray(rows, np.int64) for rows in roster["spectra"].to_list()]
        source, spectra, raw_scans = _acquire(query_store, physical, names, context.adduct_deltas, vocab, model_config)
        setup_s = perf_counter() - setup

        t = perf_counter()
        donor_ids, donor_scores = index.retrieve(raw_scans, owners=None)
        donors = list(zip(donor_ids, donor_scores, strict=True))
        analog_s = perf_counter() - t

        with torch.inference_mode():
            t = perf_counter()
            menus, fallback = _formulas(model, source, context, spectra, mass, formula, bank, donors)
            prompts = _prompt_routes(roster, menus, fallback)
            torch.cuda.synchronize(device)
            formula_s = perf_counter() - t
            offers, chemistry, stages, decode_s, chemistry_s = _decode_and_issue(
                model, vocab, source, context, spectra, roster, prompts, bank, donors, device,
                staging, query_batch, workers,
            )

        t = perf_counter()
        offers = offers.filter(pl.col("source_rank") <= OFFER_CAP)
        all_queries = (roster.select("qid", "bag_id").join(chemistry, on="qid", how="left", validate="1:1")
                       .with_columns(pl.col([name for name in QUERY_SCHEMA if name != "qid"]).fill_null(0))
                       .with_columns(issued=pl.col("offered").clip(upper_bound=OFFER_CAP)))
        outputs = {
            "offers.parquet": offers, "queries.parquet": all_queries, "prompts.parquet": prompts,
            "donors.parquet": pl.DataFrame({"qid": roster["qid"], "donor_owner": donor_ids.tolist(),
                                          "scores": donor_scores.tolist()}),
        }
        for name, frame in outputs.items():
            frame.write_parquet(stage / name)
        digests = {name: receipt.file_digest(stage / name) for name in outputs}
        timing = {
            "bindings_s": bindings_s, "setup_s": setup_s, "analog_s": analog_s, "formula_head_s": formula_s,
            "decode_s": decode_s, "chemistry_s": chemistry_s, "publication_s": perf_counter() - t,
        }
        result = {
            "format": "casmi-clean-v5-issue-v1", "inputs": {
                "bundle": proof, "queries": query_digest, "checkpoint": checkpoint, "spectra_store": raw,
            },
            "source": receipt.file_digest(Path(__file__)), "outputs": digests,
            "config": {
                "queries": roster.height, "queries_with_prompts": prompts["qid"].n_unique(),
                "queries_with_offers": offers["qid"].n_unique(), "rows": offers.height, "cap": OFFER_CAP,
                "draws": int(prompts["planned_draws"].sum()), "planned_draws": TOTAL_DRAWS * roster.height,
                "complete_draws": int(all_queries["complete"].sum()), "force_fp16": force_fp16,
                "dtype": str(dtype), "query_batch": query_batch, "draw_width": DRAW_WIDTH, "workers": workers,
                "allocator_peak_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                "gpu": properties.name, "timings": timing, "stages": stages, "wall_s": perf_counter() - started,
                "usage": scope.report(),
            },
        }
        receipt.write(stage / "writer-inference.json", result)
        stage.rename(out)
    return result["config"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("bundle", "queries", "query-store", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--queries-sha256")
    parser.add_argument("--query-batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force-fp16", action="store_true")
    parser.add_argument("--allocator-gib", type=float, default=13.0)
    print(json.dumps(infer_v5(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
