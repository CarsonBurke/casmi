"""Forward-training throughput, split into its two halves: batch collation (CPU) and the train step (GPU).

  collate  single-process collation of real training batches (run under py-spy for a profile)
  loader   the training DataLoader with its worker count, batches/s
  step     the captured train step on pinned host batches (copy + graph replay, as in training), with
           peak memory; with --profile, the CUDA time per kernel over 20 steps

Steps/s of the training run is min(loader, step) when the machine is otherwise idle.

    uv run python -m casmi.forward.bench collate|loader|step [--batches N] [--config run.json] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from casmi.config import parse_config
from casmi.cuda_graph import StaticBatch, compile_static, use_expandable_segments
from casmi.forward.data import COSTS
from casmi.forward.graph import TrainStep
from casmi.forward.train import (
    ROOT,
    MoleculeBatchSampler,
    StoreCollator,
    TrainConfig,
    build_model,
    fit_shape,
    hidden_matrices,
    make_collator,
    make_loader,
)
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore
from casmi.training import EMA, eligible_spectra, ema_decay, group_by_mol, make_optimizers, set_lr_scale


def setup(cfg: TrainConfig):
    spectra = SpectrumStore()
    store = MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = cfg.local.n_adducts = len(spectra.adducts)
    ok = eligible_spectra(spectra, store, cfg)
    groups = group_by_mol(np.nonzero(ok)[0], spectra.mol_id)
    sampler = MoleculeBatchSampler(groups, store, np.diff(spectra.peak_off), cfg, cfg.seed)
    shape = fit_shape(sampler, cfg)
    sampler.limits = shape.limits()
    collator = make_collator(spectra, shape, cfg)
    return spectra, store, sampler, collator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collate", "loader", "step"])
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--profile", action="store_true", help="step: profile 20 steps with torch.profiler")
    ap.add_argument("--config", default=None, help="a training config to start from (as casmi.forward.train)")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = parse_config(TrainConfig(), [*(["--config", args.config] if args.config else []),
                                       *(["--set", *args.set] if args.set else [])])
    use_expandable_segments()
    spectra, store, sampler, collator = setup(cfg)
    shape = collator.shape
    batches = sampler.batches()
    totals = np.stack([sampler.costs(b).sum(0) for b in batches[:-1]])
    print(shape)
    print("real totals per batch: mean, and as a fraction of the limit")
    for name, t, lim in zip(COSTS, totals.mean(0), shape.limits(), strict=True):
        print(f"  {name:10s} {t:12.0f}  {t / lim:6.1%}")
    print(f"{len(batches)} batches/epoch, {shape.layout()[1] / 2**20:.1f} MiB per batch buffer")
    batches = list(enumerate(batches[: args.batches]))
    fn = StoreCollator(store, collator)

    if args.mode == "collate":
        fn([batches[0]])
        t = time.perf_counter()
        parts = sum(len(fn([b])["parts"]) for b in batches[1:])
        dt = (time.perf_counter() - t) / (len(batches) - 1)
        print(f"collate: {1e3 * dt:.1f} ms/batch in one process ({1 / dt:.1f} batches/s/worker), "
              f"{parts - (len(batches) - 1)} extra parts from splits")
        return

    loader = make_loader(sampler, store, collator, cfg.workers)
    if args.mode == "loader":
        it = iter(loader)
        for _ in range(20):  # worker start-up
            next(it)
        t = time.perf_counter()
        for _ in range(args.batches):
            next(it)
        dt = time.perf_counter() - t
        print(f"loader: {args.batches / dt:.1f} batches/s with {cfg.workers} workers")
        return

    device = torch.device("cuda")
    it = iter(loader)
    held = [p for _ in range(16) for p in next(it)["parts"]]
    model = build_model(cfg).to(device)
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    set_lr_scale(opts, 0.1)
    ema = EMA(list(model.parameters()), ema_decay(cfg, len(sampler.batches()))) if cfg.ema_epochs > 0 else None
    fwd = compile_static(model, cfg.compile_mode)
    step = TrainStep(model, fwd, opts, ema, StaticBatch(shape, device), float(np.mean([p["n_spectra"] for p in held])))
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for p in held[: step.warmup + 1]:
        step(p["buf"])
    torch.cuda.synchronize()
    print(f"warm-up and capture: {time.perf_counter() - t:.0f} s; peak allocated "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB")

    t = time.perf_counter()
    for i in range(args.batches):
        step(held[i % len(held)]["buf"])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    n = sum(held[i % len(held)]["n_spectra"] for i in range(args.batches))
    pairs = totals[:, COSTS.index("pairs")].mean()
    print(f"step: {args.batches / dt:.1f} steps/s ({1e3 * dt / args.batches:.1f} ms), {n / dt:.0f} spectra/s, "
          f"{pairs * args.batches / dt / 1e6:.2f}M pairs/s (copy + replay)")
    t = time.perf_counter()
    for _ in range(args.batches):
        step.graph.replay()
    torch.cuda.synchronize()
    print(f"replay alone: {1e3 * (time.perf_counter() - t) / args.batches:.1f} ms/step")
    print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, peak reserved "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB, reserved now {torch.cuda.memory_reserved() / 2**30:.2f} GiB")
    if args.profile:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            for i in range(20):
                step(held[i % len(held)]["buf"])
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=40, max_name_column_width=90))


if __name__ == "__main__":
    main()
