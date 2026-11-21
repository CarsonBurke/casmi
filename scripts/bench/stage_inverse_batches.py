"""Stage exact native inverse training buffers for a short CPU delivery qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import pyarrow as pa
import torch

from casmi import receipt, usage
from casmi.inverse import train as native
from casmi.inverse.provenance import file_stat
from scripts.bench.profile_inverse_loader import low_priority, snapshot

CODEC = "lz4"
_WRITER: dict = {}


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def baseline_controls(baseline: Path, prepared: Path, setup: dict, start: int, stop: int) -> tuple[dict[int, str], dict]:
    manifest_path = baseline / "manifest.json"
    baseline_info = read_json(manifest_path)
    files = {name: baseline / name for name in ("setup.json", "workers-1.json")}
    signatures = {name: receipt.file_digest(path) for name, path in files.items()}
    if any(signature != baseline_info["outputs"][name] for name, signature in signatures.items()):
        raise ValueError("the staged qualification baseline changed after signing")
    earlier = read_json(files["setup.json"])
    actual = read_json(prepared / "manifest.json")
    if earlier["prepared"] not in (setup["prepared"], actual["implementation"].get("base")):
        raise ValueError("the alternate prepared runtime does not extend the signed baseline")
    shared = ("checkpoint", "cursor", "profile_epoch", "first_batch", "epoch_batches", "shape", "batch_bytes",
              "train_scans", "train_owners")
    if any(earlier[key] != setup[key] for key in shared):
        raise ValueError("staging and baseline bind different physical training data or cursor")
    saved = read_json(files["workers-1.json"])["buffer_sha256"]
    offset = setup["profile_epoch"] * setup["epoch_batches"]
    controls = {int(index) + offset: digest for index, digest in saved.items() if start <= int(index) + offset < stop}
    if not {start, stop - 1} <= controls.keys():
        raise ValueError("the comparison must bind native byte controls at both interval endpoints")
    return controls, {"manifest": receipt.file_digest(manifest_path), "files": signatures}


def init_worker(ds, stage: Path, setup: dict, controls: dict[int, str], start: int, stop: int) -> None:
    low_priority()
    _WRITER.update(dataset=ds, stage=stage, setup=setup, controls=controls,
                   codec=pa.Codec(CODEC), round_trips={start, stop - 1})


def stage_one(step: int) -> tuple[str, dict, dict, dict]:
    ds, setup = _WRITER["dataset"], _WRITER["setup"]
    codec, trusted = _WRITER["codec"], _WRITER["controls"]
    if os.getpriority(os.PRIO_PROCESS, 0) != 19:
        raise ValueError("native staging worker lost nice19")
    epoch, batch = divmod(step, setup["epoch_batches"])
    if epoch != ds.epoch:
        raise ValueError("staging attempts to cross its selected native epoch")
    wall, cpu = perf_counter(), process_time()
    buffer = ds.build(*ds.plan(batch))
    if buffer.device.type != "cpu" or buffer.dtype != torch.uint8 or not buffer.is_contiguous():
        raise ValueError("unsupported native staging buffer")
    raw = pa.py_buffer(buffer.numpy())
    if raw.size != setup["batch_bytes"]:
        raise ValueError("native staging changed the signed buffer layout")
    build = (perf_counter() - wall, process_time() - cpu)
    extra = {}
    if step in trusted:
        raw_key = hashlib.sha256(raw).hexdigest()
        if raw_key != trusted[step]:
            raise ValueError(f"native packed bytes disagree with baseline at update {step}")
        extra["raw_sha256"] = raw_key
    wall, cpu = perf_counter(), process_time()
    compressed = codec.compress(raw)
    packing = (perf_counter() - wall, process_time() - cpu)
    if step in _WRITER["round_trips"]:
        if not codec.decompress(compressed, raw.size).equals(raw):
            raise ValueError(f"lossless packed archive round trip failed at update {step}")
        extra["round_trip"] = True
    name = f"{step:08d}.{CODEC}"
    path = _WRITER["stage"] / name
    wall, cpu = perf_counter(), process_time()
    with path.open("xb") as stream:
        if stream.write(compressed) != compressed.size:
            raise OSError(f"partial update write: {path}")
        stream.flush()
        os.fdatasync(stream.fileno())
    signature = {"bytes": compressed.size, "sha256": hashlib.sha256(compressed).hexdigest(),
                 "stat": file_stat(path), **extra}
    persist = (perf_counter() - wall, process_time() - cpu)
    times = {name: {"wall_s": secs[0], "cpu_s": secs[1]}
             for name, secs in (("native_build", build), ("compress", packing), ("persist", persist))}
    return name, signature, times, usage.process()


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stage_batches(a, directory: Path) -> dict:
    ds, setup = snapshot(a.prepared)
    start, stop = a.start_step, a.start_step + a.steps
    if setup["cursor"]["step"] != start or ds.skip + a.steps > len(ds):
        raise ValueError("staging must cover a contiguous interval starting at the durable checkpoint")
    controls, baseline = baseline_controls(a.baseline, a.prepared, setup, start, stop)
    cfg = asdict(ds.cfg)
    for field in ("workers", "staged_batches"):
        cfg.pop(field, None)
    binding = native.kept_from(ds.cfg)
    outputs, totals = {}, {}
    workers = usage.Workers()
    running_bytes = 0
    with mp.get_context("fork").Pool(a.workers, init_worker, (ds, directory, setup, controls, start, stop)) as pool:
        for name, signed, times, use in pool.imap_unordered(stage_one, range(start, stop), chunksize=1):
            if name in outputs:
                raise ValueError(f"native staging emitted a duplicate update: {name}")
            outputs[name] = signed
            running_bytes += signed["bytes"]
            workers.add(use)
            for key, result in times.items():
                phase = totals.setdefault(key, {"wall_s_sum": 0.0, "cpu_s": 0.0})
                phase["wall_s_sum"] += result["wall_s"]
                phase["cpu_s"] += result["cpu_s"]
            if len(outputs) == 1 or len(outputs) % 32 == 0 or len(outputs) == a.steps:
                print(f"staged {len(outputs)}/{a.steps} updates, {running_bytes / 1e6:.1f} MB", flush=True)
        pool.close()
        pool.join()
    expected = {f"{step:08d}.{CODEC}" for step in range(start, stop)}
    if outputs.keys() != expected or {p.name for p in directory.iterdir()} != expected:
        raise ValueError("the staged namespace does not cover the exact global update interval")
    for name, signed in outputs.items():
        path = directory / name
        if file_stat(path) != signed["stat"] or receipt.file_digest(path) != {
            key: signed[key] for key in ("bytes", "sha256")
        }:
            raise ValueError(f"staged update changed during publication: {name}")
    if receipt.file_digest(Path(setup["checkpoint_path"])) != setup["checkpoint"]:
        raise ValueError("the durable checkpoint changed during CPU staging")
    return {
        "format": 1, "codec": CODEC, "start_step": start, "stop_step": stop, "steps_per_epoch": len(ds),
        "shape": setup["shape"], "batch_bytes": setup["batch_bytes"], "binding": binding, "recipe": cfg,
        "prepared": setup["prepared"], "prepared_path": str(a.prepared), "checkpoint": setup["checkpoint"],
        "cursor": setup["cursor"], "baseline": baseline, "outputs": outputs, "total_bytes": running_bytes,
        "native_setup": setup["phases"], "worker_phases": totals, "worker_usage": workers.report(),
        "source": receipt.file_digest(Path(__file__)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "baseline", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--start-step", type=int, required=True)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    a = p.parse_args()
    low_priority()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("set CUDA_VISIBLE_DEVICES to the empty string for this CPU-only build")
    if a.start_step < 0 or a.steps < 1:
        p.error("provide a nonnegative update start and a positive batch count")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a.prepared, a.baseline, a.out = a.prepared.resolve(), a.baseline.resolve(), a.out.resolve()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as tmp:
        stage = Path(tmp)
        with usage.Scope(whole=True, interval=.05) as scope:
            result = stage_batches(a, stage)
        manifest = stage / "manifest.json"
        receipt.write(manifest, result | {"scope": scope.report()})
        with manifest.open("rb") as stream:
            os.fsync(stream.fileno())
        sync_directory(stage)
        stage.rename(a.out)
        sync_directory(a.out.parent)


if __name__ == "__main__":
    main()
