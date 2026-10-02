"""Forward-training throughput, split into its two halves: batch collation (CPU) and the train step (GPU).

  collate  single-process collation of real training batches (run under py-spy for a profile)
  loader   the training DataLoader with its worker count, batches/s
  step     the compiled train step (forward, backward, clip, optimizers, EMA) on batches held on the GPU;
           with --profile, also the CUDA time per kernel and per phase, and the GPU's busy fraction

Steps/s of the training run is min(loader, step) when the machine is otherwise idle.

    uv run python -m casmi.forward.bench collate|loader|step [--batches N] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from casmi.config import parse_config
from casmi.device import compile_dynamic
from casmi.forward.data import Collator
from casmi.forward.model import ForwardModel
from casmi.forward.train import (
    EMA,
    ROOT,
    MoleculeBatchSampler,
    StoreCollator,
    TrainConfig,
    eligible_spectra,
    group_by_mol,
    make_loader,
    make_optimizers,
    to_device,
)
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore


def setup(cfg: TrainConfig):
    spectra = SpectrumStore()
    store = MolStore(ROOT / cfg.molstore)
    cfg.model.n_adducts = len(spectra.adducts)
    ok = eligible_spectra(spectra, store, cfg)
    groups = group_by_mol(np.nonzero(ok)[0], spectra.mol_id)
    sampler = MoleculeBatchSampler(groups, np.diff(store.frag_off), cfg, cfg.seed)
    collator = Collator(spectra, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    return spectra, store, sampler, collator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collate", "loader", "step"])
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--profile", action="store_true", help="step: profile 20 steps with torch.profiler")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = parse_config(TrainConfig(), ["--set", *args.set] if args.set else [])
    spectra, store, sampler, collator = setup(cfg)
    batches = sampler.batches()[: args.batches]

    if args.mode == "collate":
        fn = StoreCollator(store, collator)
        fn([batches[0]])
        t = time.perf_counter()
        for b in batches[1:]:
            fn([b])
        dt = (time.perf_counter() - t) / (len(batches) - 1)
        print(f"collate: {1e3 * dt:.1f} ms/batch in one process ({1 / dt:.1f} batches/s/worker)")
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
    torch.backends.cuda.matmul.allow_tf32 = True
    it = iter(loader)
    held = [to_device(next(it), device) for _ in range(min(args.batches, 64))]
    model = ForwardModel(cfg.model).to(device)
    opts = make_optimizers(model, cfg)
    ema = EMA(list(model.parameters()), cfg.ema_decay) if cfg.ema_decay > 0 else None
    fwd = compile_dynamic(model)

    def train_step(batch):
        with torch.profiler.record_function("forward"), torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(batch)
        loss = -out["spec_ll"].sum() / 482.0
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        with torch.profiler.record_function("backward"):
            loss.backward()
        with torch.profiler.record_function("clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            with torch.profiler.record_function(type(opt).__name__):
                opt.step()
        if ema is not None:
            with torch.profiler.record_function("ema"):
                ema.update()

    for b in held:  # compile and warm up every shape bucket once
        train_step(b)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(args.batches):
        train_step(held[i % len(held)])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    n = sum(len(held[i % len(held)]["spec_mol"]) for i in range(args.batches))
    print(f"step: {args.batches / dt:.1f} steps/s, {n / dt:.0f} spectra/s on the GPU alone")
    if args.profile:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            t = time.perf_counter()
            for i in range(20):
                train_step(held[i % len(held)])
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
        events = prof.key_averages()
        busy = sum(e.self_device_time_total for e in events) / 1e6
        print(f"GPU busy {busy / wall:.0%} of {wall / 20 * 1e3:.1f} ms/step")
        phases = [e for e in events if e.key in ("forward", "backward", "clip", "ema", *(type(o).__name__ for o in opts))]
        for e in sorted(phases, key=lambda e: -e.device_time_total):
            print(f"  {e.key:10s} CUDA {e.device_time_total / 20e3:7.2f} ms/step  CPU {e.cpu_time_total / 20e3:7.2f} ms/step")
        print(events.table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=70))


if __name__ == "__main__":
    main()
