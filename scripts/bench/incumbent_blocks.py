"""Stage native inverse batches on disk before leasing CUDA."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl

WORKER_ARRAYS = ("fp_row", "graph_row", "order", "spec_lo", "spec_hi", "spec_deltas", "query_mz", "query_n",
                 "formula_id", "key_code")
_dataset = None
_root = None


def native_blocks(score, cands, queries, spectra, config, max_peaks):
    import torch

    from casmi.inverse.data import cross_top, spectrum_peaks

    q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
    ids = q["spectra"].to_numpy()
    spans = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
    spans = cands.select("qid").join(spans, on="qid", how="left", maintain_order="left")
    if spans["lo"].null_count():
        raise ValueError("an inverse candidate has no spectral bag")
    adducts = spectra.adducts
    native_adducts = spectra.adduct_id[ids]
    if (native_adducts < 0).any():
        raise ValueError("unknown spectral adduct")
    deltas = np.stack([score.ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a])) for a in native_adducts])
    mz = []
    for s in ids:
        mass, intensity = spectrum_peaks(spectra, int(s), max_peaks)
        mz.append(mass[cross_top(intensity, config.cross_peaks)])
    block = max(1, score.MOL_CACHE_BYTES // score.mol_cache_bytes(config, torch.float16))
    blocks = score.JointBlocks(cands, spans["lo"].to_numpy(), spans["hi"].to_numpy(), mz, deltas,
                               spectra.precursor_mz[ids], config.cross_peaks, config.fragment_cuts, block)
    return blocks, block


def init_worker(root: Path, header: dict):
    from casmi.cache import random_access, read_ahead
    from casmi.inverse import score

    global _dataset, _root
    _root = root
    _dataset = score.JointBlocks.__new__(score.JointBlocks)
    for name in WORKER_ARRAYS:
        setattr(_dataset, name, np.load(root / f"{name}.npy", mmap_mode="r"))
    caches = {"fp": score.fp_cache(), "graph": score.graph_cache()}
    if any(cache.generation() != header["generations"][name] for name, cache in caches.items()):
        _dataset = None
        return
    class PrefetchedFingerprintStore(score.FingerprintStore):
        def lengths(self, rows):
            read_ahead(self.off, rows, rows + 2)
            starts, stops = self.off[rows], self.off[rows + 1]
            read_ahead(self.idx, starts, stops)
            read_ahead(self.val, starts, stops)
            return stops - starts

    _dataset.fps = PrefetchedFingerprintStore.cached(caches["fp"])
    for column in (_dataset.fps.idx, _dataset.fps.val, _dataset.fps.off):
        random_access(column)
    _dataset.graphs = score.GraphStore.cached(caches["graph"])
    _dataset.shape = score.tower_shape()
    _dataset.blocks = [(i, min(i + header["block_rows"], header["rows"]))
                       for i in range(0, header["rows"], header["block_rows"])]
    for k in ("cross_peaks", "fragment_cuts", "n_formulas"):
        setattr(_dataset, k, header[k])


def save_block(item: dict, path: Path) -> dict:
    import torch

    content = hashlib.sha256()
    with path.open("wb") as stream:
        class Writer:
            def write(self, data):
                content.update(data)
                return stream.write(data)

            def flush(self):
                stream.flush()

        torch.save(item, Writer())
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": content.hexdigest()}


def write_block(i: int) -> dict:
    from casmi import usage

    if _dataset is None:
        raise ValueError("the packed block worker opened a different cache generation")
    start = time.monotonic()
    item = _dataset[i]
    item["chunks"] = [(buf, int(count)) for buf, count in item["chunks"]]
    prepared = time.monotonic()
    path = _root / "blocks" / f"{i:06d}.pt"
    sized = save_block(item, path)
    return {"block": i, "rows": len(item["cand"]), "pairs": len(item["pair_cand"]), **sized,
            "prepare_wall_s": prepared - start, "write_wall_s": time.monotonic() - prepared, "worker": usage.process()}


def write_blocks(out: Path, blocks, limit: int, workers: int, generations: dict) -> dict:
    from casmi import usage

    header = {"rows": len(blocks.order), "block_rows": limit, "cross_peaks": blocks.cross_peaks,
              "fragment_cuts": blocks.fragment_cuts, "n_formulas": blocks.n_formulas, "generations": generations}
    for name in (*WORKER_ARRAYS, "ann"):
        np.save(out / f"{name}.npy", getattr(blocks, name))
    (out / "blocks").mkdir()
    timings, resources = [], usage.Workers()
    with mp.get_context("forkserver").Pool(workers, initializer=init_worker, initargs=(out, header)) as pool:
        for item in pool.imap_unordered(write_block, range(len(blocks)), chunksize=1):
            resources.add(item.pop("worker"))
            timings.append(item)
            if len(timings) == 1 or len(timings) % 20 == 0:
                print(json.dumps({"finished": len(timings), "total": len(blocks), **item}), flush=True)
    timings.sort(key=lambda row: row["block"])
    (out / "blocks.json").write_text(json.dumps(header | {"blocks": timings}, indent=2) + "\n")
    return header | {"blocks": len(timings), "candidate_scan_pairs": sum(r["pairs"] for r in timings),
                     "bytes": sum(r["bytes"] for r in timings), "worker_usage": resources.report()}


def packed_reader(root: Path, tower_shape):
    import torch

    header = json.loads((root / "blocks.json").read_text())

    class PackedBlocks:
        def __init__(self, candidates, spec_lo, spec_hi, spec_mz, spec_deltas, spec_prec,
                     cross_peaks, fragment_cuts=0, block=16384):
            def array(name):
                return np.load(root / f"{name}.npy", mmap_mode="c")

            if (len(candidates), block, cross_peaks, fragment_cuts) != (
                header["rows"], header["block_rows"], header["cross_peaks"], header["fragment_cuts"]
            ):
                raise ValueError("inverse block shapes changed")
            query_mz = array("query_mz")
            query_n = array("query_n")
            if (not np.array_equal(spec_lo, array("spec_lo")) or not np.array_equal(spec_hi, array("spec_hi"))
                    or not np.array_equal(spec_deltas, array("spec_deltas"), equal_nan=True)
                    or not np.array_equal(spec_prec, query_mz[:, 0])
                    or not all(len(mz) + 1 == n and np.array_equal(mz, row[1:n])
                               for mz, row, n in zip(spec_mz, query_mz, query_n, strict=True))):
                raise ValueError("inverse block acquisition inputs changed")
            self.shape = tower_shape()
            self.ann = array("ann")

        def __len__(self):
            return len(header["blocks"])

        def __getitem__(self, i):
            record = header["blocks"][i]
            path = root / "blocks" / f"{i:06d}.pt"
            observed = path.stat()
            if observed.st_size != record["bytes"] or observed.st_mtime_ns != record["mtime_ns"]:
                raise ValueError(f"inverse block {i} changed after signing")
            # The first pack predates count normalization, so allow its NumPy int64 scalar.
            with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Int64DType]):
                return torch.load(path, weights_only=True, mmap=True)

    return PackedBlocks
