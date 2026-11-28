"""Score the exact guarded Clean Writer V5 K16 issue with its canonical reader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from kaggle.writer.clean_v5_issuance import CONTEXT_ARRAYS, OFFER_CAP, SPECTRUM_FILES, _bundle, _map, _queries

FORMAT = "casmi-clean-v5-canonical-v1"
CHANNELS = ("writer_canon", "writer_prior", "writer_pmi")


def _issue_inputs(issue: Path, expected_sha256: str | None, *, inputs: dict, roster: pl.DataFrame):
    from scripts.specworld.evaluate_clean_writer import OFFER_SCHEMA

    metadata = issue / "writer-inference.json"
    proof = receipt.file_digest(metadata)
    issue_stamp = json.loads(metadata.read_text())
    if (expected_sha256 is not None and proof["sha256"] != expected_sha256
            or issue_stamp["format"] != "casmi-clean-v5-issue-v1"
            or issue_stamp["inputs"] != inputs
            or issue_stamp["config"]["cap"] != OFFER_CAP
            or issue_stamp["config"]["queries"] != roster.height):
        raise ValueError("Writer issue does not bind the supplied physical inputs and K16 policy")

    def load(name: str, columns: list[str] | None = None) -> pl.DataFrame:
        path = issue / f"{name}.parquet"
        if receipt.file_digest(path) != issue_stamp["outputs"][path.name]:
            raise ValueError(f"Writer issue artifact changed: {path.name}")
        return pl.read_parquet(path, columns=columns)

    owners = load("queries", ["qid", "bag_id", "issued"])
    donor = load("donors", ["qid", "donor_owner", "scores"])
    rows = load("offers").sort("qid", "source_rank")
    if (not owners.select("qid", "bag_id").equals(roster.select("qid", "bag_id"))
            or not donor["qid"].equals(roster["qid"])
            or rows.schema != OFFER_SCHEMA
            or rows.height != issue_stamp["config"]["rows"]
            or rows.select("qid", "metric_key").is_duplicated().any()
            or sum(rows.null_count().row(0))
            or rows.filter(
                ~pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
                | (pl.col("smiles").str.len_bytes() == 0)
                | (pl.col("formula").str.len_bytes() == 0)
                | ~pl.col("gen_score").is_finite()
                | ~pl.col("source_rank").is_between(1, OFFER_CAP)
                | (pl.col("source_rank") != pl.col("source_rank").cum_count().over("qid"))
            ).height):
        raise ValueError("Writer owners, offers, or donor slots differ from the signed K16 issue")
    counts = rows.group_by("qid").len(name="actual")
    observed = owners.join(counts, on="qid", how="full", coalesce=True, validate="1:1")
    if observed.filter((pl.col("issued") != pl.col("actual").fill_null(0)).fill_null(True)).height:
        raise ValueError("Writer issue is missing or adding K16 offers")
    return rows, donor, proof, issue_stamp["outputs"]


def _contexts(donor: pl.DataFrame, clean_lib: np.ndarray) -> dict:
    contexts = {}
    for qid, ids, similarities in donor.iter_rows():
        owners = np.asarray(ids, np.int64)
        scores = np.asarray(similarities, np.float32)
        active = owners >= 0
        if (owners.ndim != 1 or scores.shape != (len(owners), 2) or (owners < -1).any()
                or (owners[active] >= len(clean_lib)).any() or not clean_lib[owners[active]].all()
                or not np.isfinite(scores[active]).all()):
            raise ValueError("canonical reader requires the signed copy-closed analog donor slots")
        contexts[qid] = (owners, scores)
    return contexts


def _read_scores(
    rows: pl.DataFrame, donor: pl.DataFrame, roster: pl.DataFrame, bundle: Path, query_store: Path,
    work: Path, workers: int, force_fp16: bool, allocator_gib: float,
) -> tuple[pl.DataFrame, dict]:
    import torch

    import casmi.device as precision
    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments

    if force_fp16:
        precision.amp_dtype = lambda _device="cuda": torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    use_expandable_segments()
    use_blocking_sync()

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import adduct_deltas
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan, write_candidates
    from casmi.compile_cache import grant
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import AdductVocab
    from scripts.specworld.evaluate_clean_writer import _acquire

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the clean Writer canonical read")
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, allocator_gib * 2**30 / properties.total_memory))
    model, state, device = _cuda(bundle / "fit")
    cfg = model.config
    ref = bundle / "context"
    guard = json.loads((ref / "fit_guard.json").read_text())
    vocab = Vocab(tuple(json.loads((ref / "vocab.json").read_text())["tokens"]))
    names = (bundle / "adducts.txt").read_text().split("\n")
    context = SimpleNamespace(**{name: _map(ref, name) for name in CONTEXT_ARRAYS})
    if (not cfg.context_v2 or not cfg.lossless or cfg.context != 4 or not cfg.formula_head
            or tuple(state["vocab"]) != vocab.tokens or state["holdout"] != guard["cohort_sha256"]
            or len(names) != cfg.adducts
            or not np.array_equal(context.adduct_deltas, adduct_deltas(AdductVocab(names)), equal_nan=True)):
        raise ValueError("Writer checkpoint and canonical reader context have different bindings")
    del state
    bank = AnalogStore(bundle / "guard/analog")
    contexts = _contexts(donor, bank.clean_lib)
    physical = [np.asarray(scan_ids, np.int64) for scan_ids in roster["spectra"]]
    acquired, spectra, _ = _acquire(query_store, physical, names, context.adduct_deltas, vocab, cfg)
    acquired_by_owner = dict(zip(roster["qid"], spectra, strict=True))

    work.mkdir()
    keys = rows.select("smiles").unique(maintain_order=True).with_row_index("ik14").with_columns(
        pl.col("ik14").cast(pl.String),
    )
    workers = min(workers, grant())
    spelling = write_candidates(work, keys, vocab.tokens, random=0, workers=workers, spelled=True)
    store = Candidates(work)
    candidates = store.rows(rows.join(keys, on="smiles", validate="m:1", maintain_order="left")["ik14"])
    ids = rows["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    order = ids[bounds[:-1]]
    formula = formula_counts(rows["formula"].to_list())
    if not formula.sum(axis=1).all():
        raise ValueError("an issued drawing lacks formula counts in the Writer vocabulary")
    pool = torch.cuda.graph_pool_handle()
    reader = ListReader(model, device, lambda: pool, prior=True, overlap=workers > 1)
    planned = plan(acquired, cfg, store, candidates, bounds, [acquired_by_owner[q] for q in order], formula,
                   random=False, analogs=(bank, [contexts[q] for q in order], context))
    started = perf_counter()
    with torch.inference_mode():
        scores = reader.read(planned, log=lambda message: print(f"writer: {message}", flush=True))
    read_wall = perf_counter() - started
    canon, prior, pmi = (scores[name] for name in CHANNELS)
    finite = np.isfinite(canon)
    if (any(np.isinf(values).any() for values in (canon, prior, pmi))
            or not np.array_equal(finite, np.isfinite(prior)) or not np.array_equal(finite, np.isfinite(pmi))
            or not np.array_equal(pmi[finite], canon[finite] - prior[finite])):
        raise ValueError("canonical and prior coverage or PMI differ")
    rows = rows.with_columns(*(pl.Series(name, scores[name]).fill_nan(None) for name in CHANNELS))
    return rows, {
        "scored": int(finite.sum()), "spelling": spelling, "read_wall_s": read_wall,
        "read_seconds_including_sync": reader.gpu_s, "batches": reader.batches,
        "dtype": str(reader.steps[0].dtype), "gpu": properties.name,
        "allocator_peak_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def score(
    *, bundle: Path, queries: Path, query_store: Path, issue: Path, out: Path, workers: int = 4,
    force_fp16: bool = False, allocator_gib: float = 13, bundle_sha256: str | None = None,
    issue_sha256: str | None = None,
) -> dict:
    """Read evidence only on the exact drawings published by the bound issuer."""
    from casmi.specworld.data import check_unsealed
    from scripts.aligned.writer_v5_v4_analogs import OUTPUTS

    if workers < 1 or not np.isfinite(allocator_gib) or allocator_gib <= 0:
        raise ValueError("workers and allocator size must be positive")
    start = perf_counter()
    bundle, queries, query_store, issue, out = map(check_unsealed, (bundle, queries, query_store, issue, out))
    if out.exists():
        raise FileExistsError(out)
    proof, checkpoint = _bundle(bundle, bundle_sha256, tuple(name for name in OUTPUTS if name.endswith(".npy")))
    bindings = {
        "bundle": proof, "checkpoint": checkpoint, "queries": receipt.file_digest(queries),
        "spectra_store": {name: receipt.file_digest(query_store / name) for name in SPECTRUM_FILES},
    }
    roster = _queries(queries)
    rows, donor, issue_proof, issue_outputs = _issue_inputs(issue, issue_sha256, inputs=bindings, roster=roster)
    out.parent.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope, TemporaryDirectory(prefix=".clean-v5-canonical-", dir=out.parent) as temporary:
        scratch = Path(temporary)
        stage = scratch / "result"
        stage.mkdir()
        if rows.height:
            rows, stats = _read_scores(rows, donor, roster, bundle, query_store, scratch / "spellings",
                                       workers, force_fp16, allocator_gib)
        else:
            rows = rows.with_columns(*(pl.lit(None, dtype=pl.Float64).alias(name) for name in CHANNELS))
            stats = {"scored": 0, "batches": 0}
        tape = stage / "scores.parquet"
        rows.write_parquet(tape)
        result = {
            "format": FORMAT, "queries": roster.height, "rows": rows.height, "cap": OFFER_CAP,
            "inputs": {**bindings, "issue": issue_proof, "issue_outputs": issue_outputs},
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {tape.name: receipt.file_digest(tape)},
            **stats, "wall_s": perf_counter() - start, "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "queries", "query-store", "issue", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--issue-sha256")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force-fp16", action="store_true")
    parser.add_argument("--allocator-gib", type=float, default=13)
    print(json.dumps(score(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
