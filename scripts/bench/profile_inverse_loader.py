"""Profile guard-bound inverse training input and native CPU batch delivery at a durable cursor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from time import perf_counter, process_time, sleep
from unittest.mock import patch

import numpy as np
import polars as pl
import pyarrow as pa
import torch
from torch.utils.data import DataLoader, get_worker_info

from casmi import receipt, usage
from casmi.cache import random_access, read_ahead
from casmi.config import parse_config
from casmi.inverse import data
from casmi.inverse import train as native
from scripts.bench.refit_inverse import check_prepared

RESIDENT_S = .17046


def low_priority(_worker: int = 0) -> None:
    """The host's Python niceness rules can otherwise override a launcher during startup."""
    for thread in Path("/proc/self/task").iterdir():
        with suppress(ProcessLookupError):
            os.setpriority(os.PRIO_PROCESS, int(thread.name), 19)


def snapshot(prepared: Path) -> tuple[native.ContrastiveBatches, dict]:
    if Path(native.__file__).resolve().parents[2] != prepared / "runtime/src":
        raise ValueError("profiling requires the sealed native runtime on PYTHONPATH")
    phase = {}
    wall, cpu = perf_counter(), process_time()

    def timed(name: str) -> None:
        nonlocal wall, cpu
        end, used = perf_counter(), process_time()
        phase[name] = {"wall_s": end - wall, "cpu_s": used - cpu}
        wall, cpu = end, used

    info = check_prepared(prepared, require_whole_source=True)
    cfg = parse_config(native.InverseTrainConfig(), ["--config", str(prepared / "config.json")])
    native.validate_objective_config(cfg)
    if cfg.objective != "contrastive":
        raise ValueError("choose audited contrastive inputs")
    ckpt = Path(info["run"]) / "last.pt"
    signed = receipt.file_digest(ckpt)
    state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    cursor = {key: state[key] for key in ("step", "epoch", "in_epoch", "attempt")}
    shape_record = state["shape"]
    saved_config, binding = state["config"], state["split_binding"]
    del state
    timed("verify_prepared_and_cursor")
    spectra, mols, train, val = native.training_input(cfg)
    cfg.model.n_adducts = len(spectra.adducts)
    previous = native.canonical_objective_config(saved_config)
    if info.get("implementation", {}).get("loader_workers") == cfg.workers and previous is not None:
        # The alternate native restore excludes the delivery recipe from the objective.
        previous["workers"] = cfg.workers
        if hasattr(cfg, "staged_batches"):
            previous["staged_batches"] = cfg.staged_batches
    if previous != asdict(cfg):
        raise ValueError("the durable checkpoint uses another signed training recipe")
    if native.kept_from(cfg) != binding:
        raise ValueError("the durable checkpoint uses other physical training inputs")
    timed("native_training_inputs")
    groups = native.group_by_mol(np.flatnonzero(train), spectra.mol_id)
    libs = pl.read_parquet(native.ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    downsampled = libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy()
    ds = native.ContrastiveBatches(groups, mols, spectra, cfg, cfg.seed, downsampled=downsampled)
    timed("group_and_dataset")
    ds.shape = native.make_shape(cfg, *native.fit_capacity(ds))
    if ds.shape.record() != shape_record:
        raise ValueError("the native capacity fit differs from the durable batch shape")
    timed("native_capacity_fit")
    ds.epoch, ds.skip = cursor["epoch"], cursor["in_epoch"]
    if ds.skip == len(ds):
        ds.epoch, ds.skip = ds.epoch + 1, 0
    if ds.skip < 0 or ds.skip >= len(ds) or cursor["step"] != ds.epoch * len(ds) + ds.skip:
        raise ValueError("invalid durable inverse cursor")
    fields, nbytes = ds.shape.layout()
    return ds, {
        "prepared": receipt.file_digest(prepared / "manifest.json"), "checkpoint": signed,
        "checkpoint_path": str(ckpt), "original_workers": cfg.workers, "cursor": cursor,
        "profile_epoch": ds.epoch, "first_batch": ds.skip, "epoch_batches": len(ds),
        "train_scans": int(train.sum()), "train_owners": len(groups), "eligible_validation_scans": len(val),
        "shape": shape_record, "batch_bytes": nbytes,
        "bytes_by_field": {name: int(np.prod(shape)) * dtype.itemsize for name, (dtype, shape, _) in fields.items()},
        "phases": phase, "affinity": sorted(os.sched_getaffinity(0)),
    }


@contextmanager
def operators() -> dict:
    parts = defaultdict(list)

    def timed(name, fn):
        @wraps(fn)
        def measure(*args, **kwargs):
            wall, cpu = perf_counter(), process_time()
            result = fn(*args, **kwargs)
            parts[name].append((perf_counter() - wall, process_time() - cpu))
            return result
        return measure

    with ExitStack() as stack:
        for owner, names in (
            (native.ContrastiveBatches, ("plan", "build")),
            (native.MoleculeData, ("batch", "fp_lengths", "formula_of")),
            (data.InverseShape, ("collate", "_cross_queries", "_fragments")),
            (data, ("pack_spectra", "pack_graphs", "annotate_spectrum", "molecule_fragments", "match_fragments",
                    "unpack_atoms", "_scatter_fragment_atoms")),
            (native.GraphStore, ("gather",)),
        ):
            for name in names:
                if hasattr(owner, name):
                    label = f"{owner.__name__.split('.')[-1]}.{name}"
                    stack.enter_context(patch.object(owner, name, timed(label, getattr(owner, name))))
        yield parts


def direct_profile(ds: native.ContrastiveBatches, steps: int) -> dict:
    # Separate one full first-build/JIT observation from the steady-state operator breakdown.
    with operators() as cold:
        ds.build(*ds.plan(ds.skip))
    with operators() as warm:
        for index in range(ds.skip + 1, ds.skip + steps + 1):
            ds.build(*ds.plan(index))

    def summarize(values, batches):
        return {name: {"calls": len(samples),
                       "wall_ms_per_batch": sum(wall for wall, _ in samples) * 1000 / batches,
                       "cpu_ms_per_batch": sum(cpu for _, cpu in samples) * 1000 / batches}
                for name, samples in values.items()}

    return {"warm_batches": steps, "cold": summarize(cold, 1), "steady": summarize(warm, steps),
            "inclusive_timings": True}


def mmap_of(array: np.ndarray) -> np.memmap:
    while isinstance(array, np.ndarray) and not isinstance(array, np.memmap):
        array = array.base
    if not isinstance(array, np.memmap):
        raise ValueError("a native random-access buffer lost its mmap")
    return array


def advise_random_mmaps(ds: native.ContrastiveBatches) -> dict:
    arrays = {"spectra.mz": ds.spectra.mz, "spectra.intensity": ds.spectra.intensity,
              "graphs.data": ds.mols.graphs.data}
    for source, fp in enumerate(ds.mols.fps):
        if fp.idx.size:
            arrays[f"fingerprints.{source}.idx"] = fp.idx
            arrays[f"fingerprints.{source}.val"] = fp.val
    advised = {}
    for name, array in arrays.items():
        array = mmap_of(array)
        random_access(array)
        advised[name] = {"file": str(array.filename), "bytes": array.nbytes}
    return advised


def fitted_indices(ds: native.ContrastiveBatches, src: np.ndarray, rows: np.ndarray) -> np.ndarray:
    order = np.argsort(src != native.OWNER, kind="stable")
    fit = np.cumsum(ds.mols.fp_lengths(src[order], rows[order])) <= ds.shape.entries
    return np.sort(order[fit])


def graph_visits(ds: native.ContrastiveBatches, steps: int, op_steps: int) -> dict:
    planned = []
    for index in range(ds.skip, ds.skip + max(steps, op_steps + 1)):
        _, _, src, rows, _, _ = ds.plan(index)
        keep = fitted_indices(ds, src, rows)
        planned.append(ds.mols._per_source(ds.mols.graph_rows, src[keep], rows[keep]))

    def summarize(groups: list[np.ndarray]) -> dict:
        seen = np.concatenate(groups)
        return {"batches": len(groups), "visits": len(seen), "unique": int(np.unique(seen).size),
                "sum_unique_within_batch": sum(np.unique(g).size for g in groups)}

    return {"operators": summarize(planned[1:op_steps + 1]), "delivery": summarize(planned[:steps])}


def advise_selected(ds: native.ContrastiveBatches, plan: tuple) -> None:
    """Request selected spectra and fitting molecular records using the registered range coalescer."""
    _, spec, src, rows, _, _ = plan

    def ranges(array, offsets, ids):
        read_ahead(mmap_of(array), offsets[ids], offsets[ids + 1])

    spectra, mols = ds.spectra, ds.mols
    spec = np.unique(spec)
    for array in (spectra.mz, spectra.intensity):
        ranges(array, spectra.peak_off, spec)
    keep = fitted_indices(ds, src, rows)
    src, rows = src[keep], rows[keep]
    for source, fp in enumerate(mols.fps):
        requested = np.unique(rows[src == source])
        if requested.size:
            for array in (fp.idx, fp.val):
                ranges(array, fp.off, requested)
    graph_ids = np.unique(mols._per_source(mols.graph_rows, src, rows))
    ranges(mols.graphs.data, mols.graphs.off, graph_ids)


def prefetch_one(ds: native.ContrastiveBatches):
    """Use the same independent per-batch plan/bytes; issue one native worker's next plan early."""
    info = get_worker_info()
    first, stride = (ds.skip, 1) if info is None else (ds.skip + info.id, info.num_workers)
    stop = len(ds) if ds.stop is None else ds.stop
    if first >= stop:
        return
    current = ds.plan(first)
    advise_selected(ds, current)
    for index in range(first, stop, stride):
        following = None
        if index + stride < stop:
            following = ds.plan(index + stride)
            advise_selected(ds, following)
        yield {"index": index, "buf": ds.build(*current)}
        current = following


def counters() -> dict:
    scope = usage.cgroup()
    if scope is None:
        return {}
    fields = {"cpu.stat": ("usage_usec", "user_usec", "system_usec"),
              "memory.stat": ("pgmajfault", "pswpin", "pswpout", "workingset_refault_file")}
    values = {}
    for name, keys in fields.items():
        table = dict(line.split() for line in (scope / name).read_text().splitlines())
        values.update({key: int(table[key]) for key in keys if key in table})
    for line in (scope / "io.stat").read_text().splitlines():
        device, *items = line.split()
        values.update({f"{device}/{name}": int(val) for name, val in (item.split("=") for item in items)})
    return values


def compression_probe(samples: list[tuple[int, torch.Tensor]]) -> list[dict]:
    """Measure temporary lossless compression of buffers the actual loader already produced."""
    results = []
    for index, tensor in samples:
        raw = pa.py_buffer(tensor.numpy())
        for name, level in (("zstd", 1), ("lz4", None)):
            codec = pa.Codec(name, compression_level=level)
            start, cpu = perf_counter(), process_time()
            compressed = codec.compress(raw)
            cw, cc = perf_counter() - start, process_time() - cpu
            start, cpu = perf_counter(), process_time()
            recovered = codec.decompress(compressed, raw.size)
            dw, dc = perf_counter() - start, process_time() - cpu
            if not recovered.equals(raw):
                raise ValueError(f"{name} did not reproduce the exact batch bytes at {index}")
            results.append({"index": index, "codec": name, "level": level, "bytes": raw.size,
                            "compressed_bytes": compressed.size, "ratio": raw.size / compressed.size,
                            "compress_wall_s": cw, "compress_cpu_s": cc, "decompress_wall_s": dw,
                            "decompress_cpu_s": dc})
    return results


def throughput(ds: native.ContrastiveBatches, workers: int, steps: int, warmup: int, reference: dict | None,
               out: Path, compress_samples: bool = False, pace: float | None = None) -> dict:
    started = perf_counter()
    if ds.staged is None:
        loader = DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=False, prefetch_factor=2,
                            worker_init_fn=low_priority)
    else:
        start = ds.epoch * len(ds) + ds.skip
        loader = ds.staged.batches(start, start + steps, workers)
    worker_hashes = {}
    parity_indices = (set(np.linspace(ds.skip, ds.skip + steps - 1, min(16, steps), dtype=int))
                      if reference is None else {int(k) for k in reference if ds.skip <= int(k) < ds.skip + steps})
    if not parity_indices:
        raise ValueError("the parity receipt covers none of the selected physical window")
    buffer_bytes = ds.shape.layout()[1]
    compression_offsets = set(np.linspace(warmup, steps - 1, min(2, steps - warmup), dtype=int)) if compress_samples else set()
    samples = []
    waits = []
    overruns = []
    with usage.Scope() as scope:
        before_iter = perf_counter()
        iterator = iter(loader)
        pids = [worker.pid for worker in iterator._workers] if ds.staged is None else []
        iter_s = perf_counter() - before_iter
        for i in range(steps):
            if pace is not None and i >= warmup:
                due = steady_start + (i - warmup) * pace
                sleep(max(0.0, due - perf_counter()))
            wait = perf_counter()
            item = next(iterator)
            waits.append(perf_counter() - wait)
            if pace is not None and i >= warmup:
                overruns.append(max(0.0, perf_counter() - due - pace))
            index, buf = item["index"], item["buf"]
            if index != ds.skip + i or buf.device.type != "cpu" or buf.dtype != torch.uint8 or buf.numel() != buffer_bytes:
                raise ValueError("native DataLoader produced a different ordinal or buffer layout")
            if index in parity_indices:
                key = str(index)
                worker_hashes[key] = hashlib.sha256(memoryview(buf.numpy())).hexdigest()
                if reference is not None and worker_hashes[key] != reference[key]:
                    raise ValueError(f"native batch bytes changed with {workers} workers at batch {index}")
            if i in compression_offsets:
                samples.append((index, buf))
            if i == 0:
                first_delivery = perf_counter() - started
            if i + 1 == warmup:
                if ds.staged is not None:
                    pids = [int(thread.name) for thread in Path("/proc/self/task").iterdir()]
                worker_nice = {pid: os.getpriority(os.PRIO_PROCESS, pid) for pid in pids}
                if set(worker_nice.values()) != {19}:
                    raise ValueError(f"unexpected native loader worker priority: {worker_nice}")
                resource_start = counters()
                steady_start = perf_counter()
            elif i + 1 > warmup and ((i + 1) % 32 == 0 or i + 1 == steps):
                elapsed = perf_counter() - steady_start
                receipt.write(out / "live.json", {"workers": workers, "delivered": i + 1, "steps": steps,
                                                   "settled_batches_per_s": (i + 1 - warmup) / elapsed,
                                                   "scope": scope.report()})
        duration = perf_counter() - steady_start
        resources = {key: value - resource_start.get(key, 0) for key, value in counters().items()}
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            raise ValueError("native DataLoader emitted outside the selected cursor interval")
    rate = (steps - warmup) / duration
    return {"workers": workers, "worker_nice": worker_nice, "steps": steps, "warmup": warmup,
            "iterator_s": iter_s, "first_delivery_s": first_delivery, "steady_s": duration,
            "batches_per_s": rate, "fraction_resident_rate": rate * RESIDENT_S,
            "median_next_wait_s": statistics.median(waits[warmup:]),
            "p95_next_wait_s": float(np.quantile(waits[warmup:], .95)), "buffer_sha256": worker_hashes,
            "pace_s": pace, "missed_deadlines": sum(overrun > 0 for overrun in overruns),
            "max_overrun_s": max(overruns, default=0.0),
            "steady_resources": resources, "phase_scope": scope.report(), "codec_samples": compression_probe(samples)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=224)
    p.add_argument("--operator-steps", type=int, default=12)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--workers", nargs="+", type=int, choices=(1, 2, 4), default=(1, 2))
    p.add_argument("--matched-baseline", type=Path, help="rerun the published baseline counts with inherited MADV_RANDOM")
    p.add_argument("--baseline-prepared", type=Path, help="signed original runtime for an alternate implementation")
    p.add_argument("--selected-span-readahead", action="store_true", help="also prefetch the next worker batch's exact pages")
    p.add_argument("--compress-samples", action="store_true", help="round-trip two already delivered buffers in memory")
    p.add_argument("--staged-inputs", type=Path, help="profile native delivery from signed LZ4 buffers")
    p.add_argument("--pace-resident", action="store_true", help="pace staged delivery at the resident GPU step rate")
    a = p.parse_args()
    low_priority()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("set CUDA_VISIBLE_DEVICES to the empty string for this CPU-only profile")
    if not 1 <= a.warmup < a.steps or a.operator_steps < 1:
        p.error("choose positive warm-up and operator counts below the run length")
    if a.selected_span_readahead and (not a.matched_baseline or a.staged_inputs):
        p.error("selected-span comparisons require the original baseline")
    if a.staged_inputs and not a.matched_baseline:
        p.error("staged delivery needs the exact native baseline hashes")
    if a.pace_resident and not a.staged_inputs:
        p.error("resident pacing is for the staged delivery check")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        ds, setup = snapshot(a.prepared.resolve())
        counts = dict.fromkeys(a.workers, a.steps)
        outputs = ["setup.json"]
        controls, baseline = None, None
        if a.matched_baseline:
            home = a.matched_baseline
            first = home / "workers-1.json"
            second = home / "early-workers-2.json"
            original = json.loads((home / "setup.json").read_text())
            if any(original[key] != setup[key] for key in ("checkpoint", "cursor", "shape", "affinity",
                                                          "train_scans", "train_owners")):
                raise ValueError("the matched baseline uses different physical inputs or CPU lanes")
            if original["prepared"] != setup["prepared"]:
                if a.baseline_prepared is None or receipt.file_digest(a.baseline_prepared / "manifest.json") != original["prepared"]:
                    raise ValueError("provide the signed prepared baseline for an alternate native implementation")
                earlier = check_prepared(a.baseline_prepared, require_whole_source=True)
                current = check_prepared(a.prepared, require_whole_source=True)
                if any(earlier[key] != current[key] for key in ("data", "data_inputs", "recipe", "run", "protected", "negative")):
                    raise ValueError("an alternate runtime must preserve the recipe and signed training data")
            completed, partial = json.loads(first.read_text()), json.loads(second.read_text())
            if not set(a.workers) <= {1, 2} or completed["warmup"] != a.warmup or partial["workers"] != 2:
                raise ValueError("the matched baseline requires its original one/two-worker comparison")
            controls = completed["buffer_sha256"]
            baseline = {path.name: receipt.file_digest(path) for path in (first, second, home / "setup.json")}
            if a.staged_inputs:
                stage = a.staged_inputs.resolve()
                ds.staged = native.StagedContrastiveInputs(stage, ds.cfg, ds.shape, native.kept_from(ds.cfg), len(ds))
                if (ds.staged.start, ds.staged.stop) != (setup["cursor"]["step"], setup["cursor"]["step"] + a.steps):
                    raise ValueError("staged inputs do not match the selected CPU profiling window")
                setup["staged_inputs"] = receipt.file_digest(stage / "manifest.json")
            else:
                counts = {w: {1: completed["steps"], 2: partial["delivered"]}[w] for w in a.workers}
                setup["madv_random"] = advise_random_mmaps(ds)
                setup["selected_span_readahead"] = a.selected_span_readahead
        if ds.skip + max(*counts.values(), a.operator_steps + 1) > len(ds):
            raise ValueError("the sampled window crosses an epoch boundary")
        receipt.write(a.out / "setup.json", setup)
        print(f"durable cursor {setup['cursor']}; production buffer {setup['batch_bytes']} bytes", flush=True)
        if baseline is None:
            receipt.write(a.out / "operators.json", direct_profile(ds, a.operator_steps))
            outputs.append("operators.json")
            print("parent operator timing complete", flush=True)
        elif not (a.selected_span_readahead or a.staged_inputs):
            receipt.write(a.out / "graph-visits.json", graph_visits(ds, max(counts.values()), a.operator_steps))
            outputs.append("graph-visits.json")
        rates = []
        with ExitStack() as delivery:
            if a.selected_span_readahead:
                delivery.enter_context(patch.object(native.ContrastiveBatches, "__iter__", prefetch_one))
            for workers in a.workers:
                ds.stop = ds.skip + counts[workers]
                found = throughput(ds, workers, counts[workers], a.warmup, controls, a.out, a.compress_samples,
                                   RESIDENT_S if a.pace_resident else None)
                name = f"workers-{workers}.json"
                receipt.write(a.out / name, found)
                outputs.append(name)
                controls = found["buffer_sha256"] if controls is None else controls
                rates.append({"workers": workers, "batches_per_s": found["batches_per_s"]})
                print(f"{workers} loader worker(s): {found['batches_per_s']:.3f} delivered batches/s", flush=True)
        if receipt.file_digest(Path(setup["checkpoint_path"])) != setup["checkpoint"]:
            raise ValueError("the durable checkpoint changed during the CPU profile")
    receipt.write(a.out / "manifest.json", {
        "command": sys.argv, "source": receipt.file_digest(Path(__file__)),
        "native_source": receipt.file_digest(Path(native.__file__)), "scope": scope.report(),
        "resident_s_per_step": RESIDENT_S, "minimum_batches_per_s": 1 / RESIDENT_S, "delivery": rates,
        "matched_baseline": baseline, "outputs": {name: receipt.file_digest(a.out / name) for name in outputs},
    })


if __name__ == "__main__":
    main()
