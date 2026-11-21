"""Stage exact native inverse training buffers for a short CPU delivery qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter, process_time

import numpy as np
import polars as pl
import pyarrow as pa
import torch

from casmi import receipt, usage
from casmi.cache import locked
from casmi.config import parse_config
from casmi.inverse import train as native
from casmi.inverse.provenance import file_stat
from scripts.bench.profile_inverse_loader import low_priority, snapshot
from scripts.bench.refit_inverse import check_prepared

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


def init_worker(ds, setup: dict, controls: dict[int, str]) -> None:
    low_priority()
    _WRITER.update(dataset=ds, setup=setup, controls=controls, codec=pa.Codec(CODEC))


def stage_one(task: tuple[int, Path, bool]) -> tuple[str, dict, dict, dict]:
    step, directory, round_trip = task
    ds, setup = _WRITER["dataset"], _WRITER["setup"]
    codec, trusted = _WRITER["codec"], _WRITER["controls"]
    if os.getpriority(os.PRIO_PROCESS, 0) != 19:
        raise ValueError("native staging worker lost nice19")
    wall, cpu = perf_counter(), process_time()
    if setup.get("selection"):
        buffer = ds[step]["buf"]
    else:
        ds.epoch, batch = divmod(step, setup["epoch_batches"])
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
    if round_trip:
        if not codec.decompress(compressed, raw.size).equals(raw):
            raise ValueError(f"lossless packed archive round trip failed at update {step}")
        extra |= {"round_trip": True, "raw_sha256": hashlib.sha256(raw).hexdigest()}
    name = f"{step:08d}.{CODEC}"
    path = directory / name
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


def batch_recipe(cfg) -> dict:
    recipe = asdict(cfg)
    for field in ("workers", "staged_batches", "staged_selection_sha256", "staged_ema_epochs"):
        recipe.pop(field, None)
    return recipe


def expected_names(start: int, stop: int) -> set[str]:
    return {f"{step:08d}.{CODEC}" for step in range(start, stop)}


def collect_batches(pool, directory: Path, start: int, stop: int, *, verify_digest: bool, controls: int = 2) -> dict:
    outputs, totals = {}, {}
    workers = usage.Workers()
    running_bytes = 0
    checks = set(np.linspace(start, stop - 1, min(controls, stop - start), dtype=int))
    tasks = ((step, directory, step in checks) for step in range(start, stop))
    for name, signed, times, use in pool.imap_unordered(stage_one, tasks, chunksize=1):
        if name in outputs:
            raise ValueError(f"native staging emitted a duplicate update: {name}")
        outputs[name] = signed
        running_bytes += signed["bytes"]
        workers.add(use)
        for key, result in times.items():
            phase = totals.setdefault(key, {"wall_s_sum": 0.0, "cpu_s": 0.0})
            phase["wall_s_sum"] += result["wall_s"]
            phase["cpu_s"] += result["cpu_s"]
        if len(outputs) == 1 or len(outputs) % 64 == 0 or len(outputs) == stop - start:
            print(f"part {start}:{stop}: {len(outputs)}/{stop - start} updates, {running_bytes / 1e6:.1f} MB",
                  flush=True)
    expected = expected_names(start, stop)
    if outputs.keys() != expected or {p.name for p in directory.iterdir()} != expected:
        raise ValueError("the staged namespace does not cover the exact global update interval")
    for name, signed in outputs.items():
        path = directory / name
        if file_stat(path) != signed["stat"] or (verify_digest and receipt.file_digest(path) != {
            key: signed[key] for key in ("bytes", "sha256")
        }):
            raise ValueError(f"staged update changed during publication: {name}")
    return {"outputs": outputs, "total_bytes": running_bytes, "worker_phases": totals,
            "workers_observed": workers.report()["workers"]}


def native_selection(a) -> tuple:
    info = check_prepared(a.prepared, require_whole_source=True)
    if (native.ROOT / "data").resolve() != Path(info["data"]):
        raise ValueError("selection must use the native runtime linked to the signed data root")
    spool = read_json(a.selection_spool / "manifest.json")
    base = receipt.file_digest(a.prepared / "manifest.json")
    if base != spool["prepared"]:
        raise ValueError("selection needs the prepared native spool parent")
    for module in ("data", "provenance"):
        path = f"casmi/inverse/{module}.py"
        current = Path(native.__file__).resolve().parents[2] / path
        if receipt.file_digest(current) != info["files"][f"runtime/src/{path}"]:
            raise ValueError(f"selection collation changed {module}")
    cfg = parse_config(native.InverseTrainConfig(), ["--config", str(a.prepared / "config.json")])
    if cfg.ranking_manifest or cfg.npx_spectra_per_mol:
        raise ValueError("staged selection supports only the native isomer read")
    spectra, mols, _, val = native.training_input(cfg)
    cfg.model.n_adducts = len(spectra.adducts)
    split = native.kept_from(cfg)
    if split != spool["binding"] or batch_recipe(cfg) != spool["recipe"]:
        raise ValueError("selection does not bind the native training split and recipe")
    shape = native.InverseShape(**spool["shape"])
    selection = native.IsomerEval(val, spectra.mol_id, mols, spectra, shape, cfg.val_spectra_per_mol, a.workers)
    binding = selection.staged_binding(split)
    return selection, cfg, binding, spool, base


def verify_selection(a) -> dict:
    selection, cfg, binding, _, base = native_selection(a)
    source = a.selection_spool / "selection"
    manifest = read_json(source / "manifest.json")
    staged = native.StagedContrastiveInputs(source, cfg, selection.shape, binding, len(selection))
    recorded = {name: value["raw_sha256"] for name, value in manifest["outputs"].items() if value.get("round_trip")}
    if len(recorded) != min(16, len(selection)):
        raise ValueError("the selection manifest lost native buffer controls")
    for name, digest in recorded.items():
        index = int(Path(name).stem)
        native_bytes = selection[index]["buf"]
        unpacked = staged.read(index)
        if hashlib.sha256(native_bytes.numpy()).hexdigest() != digest or not torch.equal(native_bytes, unpacked):
            raise ValueError(f"staged selection changes native buffer {index}")
    return {"prepared": base, "native_reader": receipt.file_digest(Path(native.__file__)),
            "selection_manifest": receipt.file_digest(source / "manifest.json"), "controls": recorded}


def stage_selection(a, directory: Path) -> dict:
    selection, _, binding, spool, base = native_selection(a)
    count = len(selection)
    print(f"selection has {len(selection.specs)} spectra, {len(selection.cand_row)} candidates, {count} batches",
          flush=True)
    setup = {"selection": True, "batch_bytes": spool["batch_bytes"]}
    with mp.get_context("fork").Pool(a.workers, init_worker, (selection, setup, {})) as pool:
        result = collect_batches(pool, directory, 0, count, verify_digest=True, controls=16)
        pool.close()
        pool.join()
    return {"format": 1, "codec": CODEC, "start_step": 0, "stop_step": count, "steps_per_epoch": count,
            "shape": spool["shape"], "batch_bytes": spool["batch_bytes"],
            "binding": binding, "recipe": spool["recipe"], "prepared": base,
            "selection_spectra": len(selection.specs), "selection_candidates": len(selection.cand_row),
            "collation_source": receipt.file_digest(Path(native.__file__)), **result}


def stage_batches(a, directory: Path) -> dict:
    ds, setup = snapshot(a.prepared)
    start, stop = a.start_step, a.start_step + a.steps
    if setup["cursor"]["step"] != start or ds.skip + a.steps > len(ds):
        raise ValueError("qualification must cover one contiguous interval from the durable checkpoint")
    controls, baseline = baseline_controls(a.baseline, a.prepared, setup, start, stop)
    binding = native.kept_from(ds.cfg)
    with mp.get_context("fork").Pool(a.workers, init_worker, (ds, setup, controls)) as pool:
        result = collect_batches(pool, directory, start, stop, verify_digest=True)
        pool.close()
        pool.join()
    if receipt.file_digest(Path(setup["checkpoint_path"])) != setup["checkpoint"]:
        raise ValueError("the durable checkpoint changed during CPU staging")
    return {
        "format": 1, "codec": CODEC, "start_step": start, "stop_step": stop, "steps_per_epoch": len(ds),
        "shape": setup["shape"], "batch_bytes": setup["batch_bytes"], "binding": binding, "recipe": batch_recipe(ds.cfg),
        "prepared": setup["prepared"], "prepared_path": str(a.prepared), "checkpoint": setup["checkpoint"],
        "cursor": setup["cursor"], "baseline": baseline, "native_setup": setup["phases"],
        "source": receipt.file_digest(Path(__file__)), **result,
    }


def write_durable(path: Path, value: dict) -> None:
    receipt.write(path, value)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def spool_dataset(prepared: Path, origin: dict):
    """Reopen the qualified deterministic sampler even if weights advance during production."""
    if Path(native.__file__).resolve().parents[2] != prepared / "runtime/src":
        raise ValueError("spooling requires the qualified native runtime on PYTHONPATH")
    check_prepared(prepared, require_whole_source=True)
    cfg = parse_config(native.InverseTrainConfig(), ["--config", str(prepared / "config.json")])
    native.validate_objective_config(cfg)
    if cfg.objective != "contrastive":
        raise ValueError("the epoch/index spool requires the independent native contrastive stream")
    spectra, mols, train, _ = native.training_input(cfg)
    cfg.model.n_adducts = len(spectra.adducts)
    groups = native.group_by_mol(np.flatnonzero(train), spectra.mol_id)
    libs = pl.read_parquet(native.ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    ds = native.ContrastiveBatches(
        groups, mols, spectra, cfg, cfg.seed, downsampled=libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy(),
    )
    ds.shape = native.InverseShape(**origin["shape"])
    if (batch_recipe(cfg) != origin["recipe"] or native.kept_from(cfg) != origin["binding"]
            or len(ds) != origin["steps_per_epoch"] or ds.shape.layout()[1] != origin["batch_bytes"]):
        raise ValueError("the reopened native sampler differs from the signed qualification")
    return ds


def part_directory(root: Path, start: int, stop: int) -> Path:
    return root / "parts" / f"{start:08d}-{stop:08d}"


def commit_part(staging: Path, part: Path, report: dict) -> None:
    write_durable(staging / "manifest.json", report)
    staging.rename(part)
    sync_directory(part.parent)


def check_part(path: Path, origin: dict, start: int, stop: int) -> dict:
    info = read_json(path / "manifest.json")
    expected = expected_names(start, stop)
    if (info["qualification"] != origin["qualification"] or info["start_step"] != start
            or info["stop_step"] != stop or info["batch_count"] != stop - start
            or info["outputs"].keys() != expected
            or {p.name for p in path.iterdir()} != expected | {"manifest.json"}):
        raise ValueError(f"part does not represent the requested contiguous interval: {path}")
    if sum(record["bytes"] for record in info["outputs"].values()) != info["total_bytes"]:
        raise ValueError(f"inconsistent compressed part byte count: {path}")
    for name, entry in info["outputs"].items():
        if file_stat(path / name) != entry["stat"] or entry["bytes"] != entry["stat"]["size"]:
            raise ValueError(f"staged part changed: {path / name}")
    return info


def extend_prefix(state: dict, root: Path, path: Path, stop: int) -> None:
    start = state["stop_step"]
    part = check_part(path, state, start, stop)
    chunk_manifest = path / "manifest.json"
    state["chunks"].append({
        "start_step": start, "stop_step": stop, "path": str(chunk_manifest.relative_to(root)),
        **receipt.file_digest(chunk_manifest),
    })
    for name, entry in part["outputs"].items():
        state["outputs"][name] = entry | {"path": str((path / name).relative_to(root))}
    state["stop_step"] = stop
    state["batch_count"] = stop - state["start_step"]
    state["total_bytes"] += part["total_bytes"]


def publish_prefix(state: dict, root: Path) -> None:
    frozen = root / "snapshots" / f"{state['stop_step']:08d}.json"
    if frozen.exists():
        if read_json(frozen) != state:
            raise ValueError(f"an immutable prefix already has different contents: {frozen}")
    else:
        write_durable(frozen, state)
    write_durable(root / "manifest.json", state)
    print(f"published [{state['start_step']}, {state['stop_step']}) with {state['batch_count']} updates "
          f"and {state['total_bytes'] / 1e9:.3f} GB", flush=True)


def produce_spool(a) -> None:
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    for name in ("parts", "snapshots"):
        (root / name).mkdir(exist_ok=True)
    with locked(root / "producer.lock"):
        produce_locked(a)


def produce_locked(a) -> None:
    root = a.out
    qualification = a.reuse_qualification
    origin_path = qualification / "manifest.json"
    with usage.Scope(whole=True, interval=.1) as meter:
        qualified = read_json(origin_path)
        if (qualified["format"], qualified["codec"], qualified["start_step"]) != (1, CODEC, a.start_step):
            raise ValueError("the qualification does not bind this spool's starting cursor")
        if (qualified["prepared"] != receipt.file_digest(a.prepared / "manifest.json")
                or qualified["baseline"]["manifest"] != receipt.file_digest(a.baseline / "manifest.json")):
            raise ValueError("the qualification used different sealed inputs or byte controls")
        target = int(qualified["recipe"]["epochs"] * qualified["steps_per_epoch"])
        if not a.start_step < qualified["stop_step"] <= target or (
                a.stop_step is not None and a.stop_step != target):
            raise ValueError("the requested full stop differs from the qualified native update count")
        fields = ("format", "codec", "start_step", "steps_per_epoch", "shape", "batch_bytes", "binding",
                  "recipe", "prepared", "prepared_path", "checkpoint", "cursor", "baseline")
        state = {key: qualified[key] for key in fields}
        state |= {"qualification": receipt.file_digest(origin_path), "target_stop_step": target,
                  "stop_step": a.start_step, "batch_count": 0, "total_bytes": 0, "chunks": [], "outputs": {}}
        previous = root / "manifest.json"
        if previous.exists():
            old = read_json(previous)
            for part in old["chunks"]:
                start, stop = state["stop_step"], part["stop_step"]
                if not start < stop <= target:
                    raise ValueError("published spool is not a contiguous prefix")
                extend_prefix(state, root, part_directory(root, start, stop), stop)
            if state != old:
                raise ValueError("published spool does not agree with its immutable parts")
        else:
            start, stop = a.start_step, qualified["stop_step"]
            part = part_directory(root, start, stop)
            if not part.exists():
                staging = Path(mkdtemp(prefix=f".{part.name}-", dir=part.parent))
                if qualified["outputs"].keys() != expected_names(start, stop):
                    raise ValueError("qualification has missing or extra global updates")
                for name, entry in qualified["outputs"].items():
                    source = qualification / name
                    if file_stat(source) != entry["stat"]:
                        raise ValueError(f"qualified file changed before reuse: {source}")
                    os.link(source, staging / name)
                commit_part(staging, part, {
                    "format": 1, "codec": CODEC, "qualification": state["qualification"],
                    "start_step": start, "stop_step": stop, "batch_count": stop - start,
                    "outputs": qualified["outputs"], "total_bytes": qualified["total_bytes"],
                    "reused_qualification": True,
                })
            extend_prefix(state, root, part, stop)
            publish_prefix(state, root)
        if state["stop_step"] < target:
            ds = spool_dataset(a.prepared, state)
            setup = {"epoch_batches": state["steps_per_epoch"], "batch_bytes": state["batch_bytes"]}
            source = receipt.file_digest(Path(__file__))
            with mp.get_context("fork").Pool(a.workers, init_worker, (ds, setup, {})) as pool:
                while state["stop_step"] < target:
                    start = state["stop_step"]
                    stop = min(target, start + a.part_size)
                    part = part_directory(root, start, stop)
                    if not part.exists():
                        staging = Path(mkdtemp(prefix=f".{part.name}-", dir=part.parent))
                        with usage.Scope(interval=.1) as group:
                            result = collect_batches(pool, staging, start, stop, verify_digest=False)
                        commit_part(staging, part, {
                            "format": 1, "codec": CODEC, "qualification": state["qualification"],
                            "start_step": start, "stop_step": stop, "batch_count": stop - start,
                            "source": source, "scope": group.report(), **result,
                        })
                    extend_prefix(state, root, part, stop)
                    publish_prefix(state, root)
                pool.close()
                pool.join()
    complete = root / "producer-complete.json"
    final = {
        "manifest": receipt.file_digest(root / "manifest.json"), "batch_count": state["batch_count"],
        "total_bytes": state["total_bytes"],
    }
    if complete.exists():
        signed = read_json(complete)
        if any(signed.get(key) != value for key, value in final.items()):
            raise ValueError("the existing completion receipt binds a different spool")
    else:
        write_durable(complete, final | {"scope": meter.report()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--start-step", type=int)
    p.add_argument("--selection-spool", type=Path, help="stage the fixed native selection batches for a training spool")
    p.add_argument("--verify-selection", action="store_true", help="compare the staged controls with native collation")
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--reuse-qualification", type=Path, help="grow the full run from the immutable qualification")
    p.add_argument("--part-size", type=int, default=512)
    p.add_argument("--stop-step", type=int, help="optional assertion of the exclusive planned native end")
    a = p.parse_args()
    low_priority()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("set CUDA_VISIBLE_DEVICES to the empty string for this CPU-only build")
    if a.selection_spool is None and (a.baseline is None or a.start_step is None or a.start_step < 0
                                      or a.steps < 1 or a.part_size < 1):
        p.error("training staging needs the baseline, a nonnegative start and a positive batch count")
    if a.selection_spool is not None and (a.reuse_qualification is not None or a.start_step is not None):
        p.error("selection stages the entire native read independently of the update cursor")
    if a.verify_selection and a.selection_spool is None:
        p.error("selection verification needs the training spool")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a.prepared, a.out = a.prepared.resolve(), a.out.resolve()
    if a.baseline is not None:
        a.baseline = a.baseline.resolve()
    if a.reuse_qualification is not None:
        a.reuse_qualification = a.reuse_qualification.resolve()
        produce_spool(a)
        return
    if a.selection_spool is None and (a.workers > 2 or a.stop_step is not None):
        p.error("qualification uses at most two workers and an explicit batch count")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as tmp:
        stage = Path(tmp)
        with usage.Scope(whole=True, interval=.05) as scope:
            if a.verify_selection:
                result = verify_selection(a)
            elif a.selection_spool:
                result = stage_selection(a, stage)
            else:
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
