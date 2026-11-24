"""Stage the released forward loader's exact CPU batches before a GPU lease."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl


class Prepared(Exception):
    pass


def stage(out: Path, checkpoint: Path, candidates, spectra, query_spectra: dict, workers: int) -> dict:
    import torch
    from incumbent_blocks import save_block
    from torch.utils.data import DataLoader, IterableDataset

    from casmi import usage
    from casmi.forward import score

    root = out / "blocks"
    root.mkdir()
    original_store, original_load = score.candidate_store, score.load_model
    header = {}
    usable = None

    def candidate_store(smiles, workers):
        nonlocal usable
        store, rows = original_store(smiles, workers)
        usable = store.status[rows] != 2
        np.save(out / "mol-rows.npy", rows)
        header["store_generation"] = score.mol_cache().generation()
        header["candidate_rows"] = len(rows)
        return store, rows

    class Metered(IterableDataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __iter__(self):
            for batch in self.dataset:
                yield batch | {"usage": usage.process()}

    def record(model, store, spectra, items, cfg, workers, fingerprints, fp_row, peaks):
        start = time.monotonic()
        # Keep the native host constructor and skip all CUDA graph construction in this phase.
        scorer = score.ItemScorer(model, None, store, spectra, items, cfg, score.amp_dtype(),
                                  workers, fingerprints, fp_row, peaks=peaks)
        collator = scorer.ds.collator
        shape = collator.shape
        np.save(out / "n-spec.npy", scorer.n_spec.numpy())
        np.save(out / "peak-off.npy", scorer.peak_off)
        layout = out / "features"
        layout.mkdir()
        (layout / "max_peaks.txt").write_text(str(collator.max_peaks))
        off = np.full(len(candidates), -1, np.int64)
        sizes = np.zeros(len(candidates), np.int64)
        off[usable], sizes[usable] = scorer.peak_off[:-1], np.diff(scorer.peak_off)
        candidates.select("qid", "ik14").with_columns(peak_off=pl.Series(off), n_peaks=pl.Series(sizes)).with_columns(
            pl.when(pl.col("n_peaks") > 0).then(pl.col(c)).alias(c) for c in ("peak_off", "n_peaks")
        ).write_parquet(layout / "cands.parquet")
        used = candidates["qid"].unique().sort().to_list()
        queries, descriptions, weights = score.query_peaks(collator, {q: query_spectra[q] for q in used})
        query_peaks = dict(queries.select("qid", "n_peaks").iter_rows())
        if any(n != query_peaks[q] for q, n in zip(candidates["qid"].to_numpy()[usable], sizes[usable], strict=True)):
            raise ValueError("prepacked forward peaks differ from the query layout")
        queries.write_parquet(layout / "queries.parquet")
        np.save(layout / "desc.npy", descriptions)
        np.save(layout / "w.npy", weights)
        header.update({"shape": {name: int(n) for name, n in asdict(shape).items()},
                       "collation": {"max_peaks": int(collator.max_peaks), "intensity_power": float(collator.power),
                                     "tol_ppm": float(collator.tol_ppm), "tol_abs": float(collator.tol_abs)},
                       "plan_s": time.monotonic() - start, "native_groups": len(scorer.ds),
                       "item_batch_bytes": int(shape.layout()[1]), "items": len(items)})
        print(json.dumps(header), flush=True)
        costs = usage.Workers()
        leaves = []
        loader = DataLoader(Metered(scorer.ds), batch_size=None, num_workers=workers, prefetch_factor=1,
                            multiprocessing_context="fork")
        for i, batch in enumerate(loader):
            costs.add(batch.pop("usage"))
            batch["n_spectra"] = int(batch["n_spectra"])
            leaves.append(save_block(batch, root / f"{i:06d}.pt") | {"spectra": batch["n_spectra"]})
            if i == 0 or (i + 1) % 100 == 0:
                print(f"forward CPU batches {i + 1} after {time.monotonic() - start:.1f}s", flush=True)
        if sum(leaf["spectra"] for leaf in leaves) != int(scorer.n_spec.sum()):
            raise ValueError("forward staging changed the candidate–scan count")
        (out / "blocks.json").write_text(json.dumps(header | {"blocks": leaves}, indent=2) + "\n")
        header.update({"blocks": len(leaves), "bytes": sum(r["bytes"] for r in leaves),
                       "candidate_scan_pairs": sum(r["spectra"] for r in leaves), "workers": costs.report()})
        raise Prepared

    score.candidate_store = candidate_store
    score.load_model = lambda path, _device: original_load(path, torch.device("cpu"))
    score.GraphedForward = score.StaticBatch = lambda *args, **kwargs: None
    score.score_items = record
    try:
        score.forward_scores(checkpoint, candidates, query_spectra, spectra, workers, lib_as={}, peaks=out / "unused")
    except Prepared:
        return header
    raise RuntimeError("the native forward scorer did not stage a batch plan")


def bind(root: Path) -> dict:
    import torch

    from casmi.forward import score

    saved = json.loads((root / "blocks.json").read_text())
    mol_rows = np.load(root / "mol-rows.npy", mmap_mode="r")
    n_spec = np.load(root / "n-spec.npy", mmap_mode="c")
    peak_off = np.load(root / "peak-off.npy", mmap_mode="r")
    cache = score.mol_cache()
    profile = {}
    edges = []
    if cache.generation() != saved["store_generation"]:
        raise ValueError("the staged forward molecule cache was replaced")

    def candidate_store(smiles, _workers):
        if len(smiles) != saved["candidate_rows"]:
            raise ValueError("the forward shortlist differs from the staged rows")
        return score.MolStore(cache), mol_rows

    def batches(device):
        for i, expected in enumerate(saved["blocks"]):
            path = root / "blocks" / f"{i:06d}.pt"
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
                raise ValueError(f"forward block {i} changed after signing")
            batch = torch.load(path, weights_only=True, mmap=True)
            if device.type != "cuda":
                yield batch
                continue
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield batch
            end.record()
            edges.append((start, end))

    def score_items(model, store, spectra, items, cfg, workers, fingerprints, fp_row, peaks):
        if not peaks or len(items) != saved["items"] or not np.array_equal(n_spec, [len(sp) for _, sp in items]):
            raise ValueError("forward items or acquisition spans changed")
        shape = score.BatchShape(**saved["shape"])
        scorer = score.ItemScorer.__new__(score.ItemScorer)
        scorer.device = next(model.parameters()).device
        scorer.n_items = len(items)
        scorer.n_spec = torch.from_numpy(n_spec).to(scorer.device)
        scorer.peak_off = peak_off
        scorer.detail = model.peak_detail
        scorer.ds = SimpleNamespace(collator=score.Collator(spectra, replace(shape, fp_dim=0), **saved["collation"]))
        scorer.batches = batches(scorer.device)
        if scorer.device.type == "cuda":
            scorer.forward = score.GraphedForward(model, score.compile_static(model, cfg.compile_mode),
                                                   score.StaticBatch(shape, scorer.device), score.amp_dtype())
        else:
            class EagerForward:
                batch = SimpleNamespace()

                def __call__(self, buf):
                    self.batch.views = shape.views(buf)
                    return model(self.batch.views)

            scorer.forward = EagerForward()
        print(f"forward unpacked {len(saved['blocks'])} staged native batches", flush=True)
        result = tuple(t.cpu().numpy() for t in scorer())
        block_times = [a.elapsed_time(b) / 1000 for a, b in edges]
        profile["staged_wait_s"] = scorer.waited
        if block_times:
            profile.update({"first_batch_s": block_times[0], "median_batch_s": float(np.median(block_times)),
                            "timed_batch_s": sum(block_times)})
        print(f"forward staged-input wait {scorer.waited:.3f}s", flush=True)
        return (*result, scorer)

    score.candidate_store = candidate_store
    # Fingerprints, where needed, are already in the staged model buffers.
    score.reads_fingerprints = lambda _model: False
    score.score_items = score_items

    def write_raw_peaks(out, scorer, _cands, _usable, _queries):
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "dens.npy", scorer.dens[:-1].cpu().numpy())

    score.write_peaks = write_raw_peaks
    return profile


# Dead: casmi.forward.readout no longer defines peak_rows, PeakTable or predict; kept as bench's incumbent reference.
def prepare_readout(out: Path, source: Path, packed: Path | None = None) -> dict:
    from casmi.forward.readout import KEYS, peak_rows

    forward = pl.read_parquet(source / "forward.parquet")
    qids = forward["qid"].unique().sort()
    cands = forward.select(KEYS).with_columns(is_true=pl.lit(False)).join(
        pl.DataFrame({"qid": qids, "q": np.arange(len(qids))}), on="qid",
    )
    peaks = source / "features"
    if packed is not None:
        layout = (packed if (packed / "features/cands.parquet").is_file() else source) / "features"
        peaks = out / "features"
        peaks.mkdir()
        os.link(source / "features/dens.npy", peaks / "dens.npy")
        for name in ("max_peaks.txt", "cands.parquet", "queries.parquet", "desc.npy", "w.npy"):
            os.link(layout / name, peaks / name)
    cands, scored = peak_rows(cands, forward, peaks)
    cands.select(KEYS).write_parquet(out / "keys.parquet")
    scored.write_parquet(out / "scored.parquet")
    return {"rows": len(cands), "scored": len(scored), "queries": len(qids)}


# Dead: casmi.forward.readout no longer defines peak_rows, PeakTable or predict; kept as bench's incumbent reference.
def readout(out: Path, source: Path, packed: Path, model: Path, device_name: str = "cuda") -> dict:
    import torch

    from casmi.forward.readout import KEYS, PeakTable, load_readouts, predict

    start = time.monotonic()
    device = torch.device(device_name)
    keys = pl.read_parquet(packed / "keys.parquet")
    scored = pl.read_parquet(packed / "scored.parquet")
    queries = keys["qid"].n_unique()
    peaks = (packed if (packed / "features").is_dir() else source) / "features"
    table = PeakTable(peaks, scored, queries, device)
    values = torch.full((len(scored),), torch.nan, device=device)
    predict(load_readouts(model, device), table, np.arange(queries), values)
    values = values.cpu().numpy()
    if np.isnan(values).any():
        raise ValueError("a staged forward readout row was unscored")
    scores = scored.select(*KEYS, pl.Series("fwd_readout", values))
    keys.join(scores, on=KEYS, how="left", validate="1:1", maintain_order="left").write_parquet(out / "forward-readout.parquet")
    return {"rows": len(keys), "scored": len(scored), "forward_readout_s": time.monotonic() - start}
