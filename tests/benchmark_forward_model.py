"""Full-production-shape FCP compute feasibility; run exclusively through mlq.

Use a separate process per arm/mode to isolate CUDA allocator and compiler state:
  python tests/benchmark_forward_model.py --arm control --mode train --out ...
This changes disposable random weights during profiling and supplies no quality evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import triton

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.data import Collator
from casmi.forward.graph import TrainStep
from casmi.forward.model import ForwardModel
from casmi.forward.train import (
    ROOT,
    MoleculeBatchSampler,
    TrainConfig,
    fit_shape,
    hidden_matrices,
    make_loader,
)
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore
from casmi.training import EMA, eligible_spectra, ema_decay, group_by_mol, make_optimizers, set_lr_scale


def file_stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def freeze_data_inputs(cfg: TrainConfig) -> dict:
    inputs = {}
    folders = (ROOT / cfg.molstore, ROOT / "data/corpus/spectra_store")
    files = [(path, False) for folder in folders for path in sorted(folder.rglob("*")) if path.is_file()]
    files += [(ROOT / cfg.splits / name, True) for name in
              ("train_excluded_mols.npy", "train_excluded_spectra.npy", "val_spectra.npy", "queries.parquet")]
    for path, small in files:
        before = file_stat(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if file_stat(path) != before:
            raise RuntimeError(f"training input changed while hashing: {path}")
        inputs[str(path.relative_to(ROOT))] = {"sha256": digest.hexdigest(), "stat": before,
                                              "verify_hash_each_session": small}
    return inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "runs/forward/v2/config.json")
    parser.add_argument("--arm", choices=("control", "query"), required=True)
    parser.add_argument("--mode", choices=("train", "eval"), required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--held-batches", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ranking-manifest", type=Path, help="profile ranking graphs resident alongside training")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 10 or args.held_batches < 1:
        raise ValueError("profile requires at least 10 iterations and one held batch")
    source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for folder in (ROOT / "src", ROOT / "scripts")
                     for path in sorted(folder.rglob("*"))
                     if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"}
    benchmark_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    use_expandable_segments()
    cfg = TrainConfig()
    values = json.loads(args.config.read_text())
    values.pop("shape", None)
    apply_overrides(cfg, values)
    cfg.model.fragment_query_pooling = args.arm == "query"
    torch.manual_seed(cfg.seed)
    data_inputs = freeze_data_inputs(cfg)
    spectra, store = SpectrumStore(ROOT / "data/corpus/spectra_store"), MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = len(spectra.adducts)
    ok = eligible_spectra(spectra, store, cfg)
    splits = ROOT / cfg.splits
    ok[np.isin(spectra.mol_id, np.load(splits / "train_excluded_mols.npy"))] = False
    ok[np.load(splits / "train_excluded_spectra.npy")] = False
    groups = group_by_mol(np.flatnonzero(ok), spectra.mol_id)
    sampler = MoleculeBatchSampler(groups, store, np.diff(spectra.peak_off), cfg, cfg.seed)
    shape = fit_shape(sampler, cfg)
    sampler.limits = shape.limits()
    batches = sampler.batches()
    steps_per_epoch = len(batches)
    normalizer = sum(len(specs) for b in batches for _, specs in b) / steps_per_epoch
    collator = Collator(spectra, shape, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    loader = make_loader(sampler, store, collator, args.workers)
    iterator = iter(loader)
    held = [part for _ in range(args.held_batches) for part in next(iterator)["parts"]]
    del iterator, loader
    device = torch.device("cuda")
    model = ForwardModel(cfg.model).to(device)
    torch.manual_seed(cfg.seed)
    forward = compile_static(model, cfg.compile_mode)
    static = StaticBatch(shape, device)
    ema = None
    if args.mode == "train":
        opts = make_optimizers(model, hidden_matrices(model), cfg)
        set_lr_scale(opts, 0.1)
        ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch)) if cfg.ema_epochs > 0 else None
        runner = TrainStep(model, forward, opts, ema, static, normalizer)
    else:
        runner = GraphedForward(model, forward, static, torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i in range(runner.warmup + 1):
        runner(held[i % len(held)]["buf"])
    torch.cuda.synchronize()
    warmup_seconds = time.monotonic() - start
    warmup_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(args.iterations)]
    start = time.monotonic()
    for i, (begin, end) in enumerate(events):
        begin.record()
        runner(held[i % len(held)]["buf"])
        end.record()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    times = np.asarray([begin.elapsed_time(end) for begin, end in events])
    count = sum(held[i % len(held)]["n_spectra"] for i in range(args.iterations))
    actual_mols = [int((shape.views(part["buf"])["mol_atoms"] > 0).sum()) for part in held]
    result = {
        "arm": args.arm, "mode": args.mode, "shape": asdict(shape), "config": asdict(cfg),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "source_hashes": source_hashes, "benchmark_sha256": benchmark_sha256,
        "data_inputs": data_inputs,
        "runtime_versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__},
        "gpu_name": torch.cuda.get_device_name(),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "warmup_capture_seconds": warmup_seconds, "warmup_peak_allocated_bytes": warmup_peak,
        "held_parts": len(held), "held_spectra": [part["n_spectra"] for part in held],
        "held_molecules": actual_mols, "iterations": args.iterations,
        "copy_and_replay_ms_median": float(np.median(times)),
        "copy_and_replay_ms_p95": float(np.quantile(times, .95)),
        "wall_ms_per_step": elapsed * 1000 / args.iterations,
        "spectra_per_second": count / elapsed,
        "molecules_per_second": sum(actual_mols[i % len(held)] for i in range(args.iterations)) / elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "finite_parameters": all(bool(torch.isfinite(p).all()) for p in model.parameters()),
        "finite_gradients": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
        "evidence_scope": "compute feasibility only; real training batches, fresh disposable weights",
    }
    if args.ranking_manifest:
        from casmi.forward.ranking import RankingEvaluator

        # Likelihood validation shares the training graph pool in the actual trainer.
        # Keep it and the independent ranking graph resident to expose coexistence OOMs.
        validation = None
        torch.cuda.reset_peak_memory_stats()
        if args.mode == "train":
            validation = GraphedForward(model, forward, static, torch.bfloat16, pool=runner.graph_pool)
            for i in range(validation.warmup + 1):
                validation(held[i % len(held)]["buf"])
        init_start = time.monotonic()
        ranking = RankingEvaluator(args.ranking_manifest, cfg, spectra=spectra, device=device)
        result["ranking_init_seconds"] = time.monotonic() - init_start
        first = ranking.evaluate(model)
        result["ranking_first_raw_seconds"] = first["ranking_seconds"]
        repeat = ranking.evaluate(model)
        result["ranking_steady_raw_seconds"] = repeat["ranking_seconds"]
        result["ranking_candidates_per_second"] = repeat["ranking_candidates_per_second"]
        if ema is not None:
            with ema.applied():
                averaged = ranking.evaluate(model)
            result["ranking_steady_ema_seconds"] = averaged["ranking_seconds"]
        result["ranking_coexist_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["ranking_coexist_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["ranking_manifest_sha256"] = hashlib.sha256(args.ranking_manifest.read_bytes()).hexdigest()
        # Replay training after validation/ranking and EMA weight swaps, with every
        # graph still alive, then repeat the throughput measurement in this state.
        resident_events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                           for _ in range(args.iterations)]
        start = time.monotonic()
        for i, (begin, end) in enumerate(resident_events):
            begin.record()
            runner(held[i % len(held)]["buf"])
            end.record()
        torch.cuda.synchronize()
        result["resident_wall_ms_per_step"] = (time.monotonic() - start) * 1000 / args.iterations
        resident_times = np.asarray([begin.elapsed_time(end) for begin, end in resident_events])
        result["resident_copy_and_replay_ms_median"] = float(np.median(resident_times))
        result["resident_copy_and_replay_ms_p95"] = float(np.quantile(resident_times, .95))
        result["resident_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["resident_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["resident_finite_parameters"] = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        result["resident_finite_gradients"] = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                                                for p in model.parameters())
        if validation is not None:
            result["resident_finite_validation_ll"] = bool(torch.isfinite(validation(held[0]["buf"])["spec_ll"]).all())
    for relative, expected in source_hashes.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"executing source changed during profile: {relative}")
    for relative, entry in data_inputs.items():
        if file_stat(ROOT / relative) != entry["stat"]:
            raise RuntimeError(f"training input changed during profile: {relative}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
