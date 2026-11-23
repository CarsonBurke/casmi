"""Inverse-training throughput, split into batch collation and the train step (GPU), on the batch stores
(`casmi.inverse.store`, built beforehand).

  collate  real training batches planned on the host and collated on the device (`casmi.inverse.collate`): host
           ms per batch and device ms per batch
  step     the captured train step on device batches (copy + graph replay, as in training), with
           peak memory; with --profile, the CUDA time per kernel over 20 steps
  pipeline as training runs: fresh batches planned and collated on the device, two in flight, each fed to the
           captured step; wall and host CPU per step, against the step on resident batches
  memory   the tensors one eager forward saves for backward, by module (where activation memory goes),
           and the parameter and optimizer state

    uv run python -m casmi.inverse.bench collate|step|memory|pipeline [--batches N] [--profile] [--config run.json] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import resource
import time
from functools import partial

import torch

from casmi.cuda_graph import (
    GraphedForward,
    StaticBatch,
    compile_static,
    compiled,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.inverse.collate import DeviceBatch, DeviceCollator
from casmi.inverse.model import InverseModel, hidden_matrices
from casmi.inverse.train import (
    ContrastiveStep,
    InverseTrainConfig,
    acquisition_population,
    batch_stores,
    contrastive_batches,
    contrastive_loss,
    populations,
    run_config,
    stats_names,
)
from casmi.spectra import SpectrumStore
from casmi.training import EMA, ema_decay, make_optimizers, set_lr_scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collate", "step", "memory", "pipeline"])
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--profile", action="store_true", help="step: profile 20 steps with torch.profiler")
    ap.add_argument("--config", help="a training config (json), as casmi.inverse.train reads it")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg, _ = run_config([*(["--config", args.config] if args.config else []), *(["--set", *args.set] if args.set else [])])
    use_expandable_segments()
    use_blocking_sync()
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    spectra = SpectrumStore()
    cfg.model.n_adducts = len(spectra.adducts)
    device = torch.device("cuda")
    mols, pop = populations(cfg, spectra)
    side, store = batch_stores(cfg, spectra, mols, pop, device)
    ds = contrastive_batches(cfg, mols, pop, lambda ids, drop=None: side.sizes(ids, cfg.max_peaks, drop),
                             acquisition_population(spectra))
    shape = ds.shape
    collator = DeviceCollator(shape, spectra, side, store, device)
    print(f"{shape}; {len(ds)} batches/epoch, {shape.layout()[1] / 2**20:.1f} MiB per batch buffer")

    if args.mode == "collate":
        ds.build(collator, *ds.plan(0))
        torch.cuda.synchronize()
        host = 0.0
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(collator.stream)
        t = time.perf_counter()
        batches = ds.batches(collator, 1, args.batches + 1)
        for _ in range(args.batches):
            t0 = time.perf_counter()
            _, batch = next(batches)
            host += time.perf_counter() - t0
            batch.free.record(torch.cuda.current_stream())
        end.record(collator.stream)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) / args.batches
        print(f"collate: host {1e3 * host / args.batches:.1f} ms/batch, device {start.elapsed_time(end) / args.batches:.2f} "
              f"ms/batch (collation stream), wall {1e3 * wall:.1f} ms/batch")
        return

    def held_batch(b: int) -> DeviceBatch:
        batch = ds.build(collator, *ds.plan(b))
        batch.ready.synchronize()
        return DeviceBatch(batch.buf.clone(), None, None)

    held = [held_batch(b) for b in range(16)]
    model = InverseModel(cfg.model).to(device)
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    if args.mode == "memory":
        saved_memory(model, opts, cfg, shape, held[0], device)
        return
    set_lr_scale(opts, 0.1)
    ema = EMA(list(model.parameters()), ema_decay(cfg, len(ds))) if cfg.ema_epochs > 0 else None
    loss_fn = compiled(partial(contrastive_loss, cross_weight=cfg.cross_weight), variants=2)
    fwd = compile_static(model, cfg.compile_mode)
    step = ContrastiveStep(model, fwd, loss_fn, opts, ema, StaticBatch(shape, device),
                           len(stats_names(cfg.model.cross_layers > 0)), cfg.max_grad_norm)
    # The validation forward, captured into the step's memory pool and warmed up first, as training does.
    forward = GraphedForward(model, fwd, step.batch, torch.bfloat16, pool=step.graph_pool)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    forward(held[0])
    torch.cuda.empty_cache()
    memory("evaluation warm-up")
    for i, buf in enumerate(held[: step.warmup + 1]):
        step(buf)
        memory(f"train call {i}")
    torch.cuda.synchronize()
    print(f"warm-up and capture: {time.perf_counter() - t:.0f} s")
    t = time.perf_counter()
    for i in range(args.batches):
        step(held[i % len(held)])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    print(f"step: {args.batches / dt:.1f} steps/s ({1e3 * dt / args.batches:.1f} ms), "
          f"{args.batches * cfg.batch_mols / dt:.0f} spectra/s (copy + replay)")
    t = time.perf_counter()
    for _ in range(args.batches):
        step.graph.replay()
    torch.cuda.synchronize()
    print(f"replay alone: {1e3 * (time.perf_counter() - t) / args.batches:.1f} ms/step")
    if args.mode == "pipeline":
        start = 16
        step(ds.build(collator, *ds.plan(start)))  # the collator's first fresh batch: its stream and kernels warm
        torch.cuda.synchronize()
        parts = dict.fromkeys(("plan", "collator.plan", "issue", "step"), 0.0)
        faults = resource.getrusage(resource.RUSAGE_SELF)
        upcoming = ds.plan(start + 1)
        collator.read_ahead(upcoming[1], upcoming[2:4])
        cpu, main_cpu, t = time.process_time(), time.thread_time(), time.perf_counter()
        for b in range(start + 1, start + 1 + args.batches):
            t0 = time.perf_counter()
            # As training plans them (`ContrastiveBatches.batches`): the next batch planned and announced first.
            planned, upcoming = upcoming, ds.plan(b + 1)
            collator.read_ahead(upcoming[1], upcoming[2:4])
            request = ds.request(*planned)
            t1 = time.perf_counter()
            plan = collator.plan(**request)
            t2 = time.perf_counter()
            batch = collator.issue(plan)
            t3 = time.perf_counter()
            step(batch)
            t4 = time.perf_counter()
            for k, dt in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3), strict=True):
                parts[k] += dt
        torch.cuda.synchronize()
        dt, cpu, main_cpu = time.perf_counter() - t, time.process_time() - cpu, time.thread_time() - main_cpu
        n = args.batches
        after = resource.getrusage(resource.RUSAGE_SELF)
        print(f"page faults per step: {(after.ru_majflt - faults.ru_majflt) / n:.1f} major, "
              f"{(after.ru_minflt - faults.ru_minflt) / n:.0f} minor")
        print(f"pipeline: {1e3 * dt / n:.1f} ms/step wall, {1e3 * cpu / n:.1f} ms/step host CPU (all threads), "
              f"{1e3 * main_cpu / n:.1f} of it the main thread's, {dt / n * 1000:.0f} GPU-s per 1k steps; main thread "
              f"wall per step: " + ", ".join(f"{k} {1e3 * v / n:.1f} ms" for k, v in parts.items()))
    print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, peak reserved "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    forward(held[1])
    memory("evaluation capture")
    torch.cuda.synchronize()
    print(f"with the evaluation forward: peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    if args.profile:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            for i in range(20):
                step(held[i % len(held)])
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=30, max_name_column_width=90))


def memory(stage: str) -> None:
    torch.cuda.synchronize()
    gib = 2**30
    print(f"  {stage}: allocated {torch.cuda.memory_allocated() / gib:.2f} GiB, reserved "
          f"{torch.cuda.memory_reserved() / gib:.2f} GiB, peak allocated {torch.cuda.max_memory_allocated() / gib:.2f} GiB, "
          f"peak reserved {torch.cuda.max_memory_reserved() / gib:.2f} GiB")


def saved_memory(model: InverseModel, opts: list[torch.optim.Optimizer], cfg: InverseTrainConfig, shape, buf: torch.Tensor,
                 device: torch.device) -> None:
    """Bytes of the tensors an eager forward and loss save for backward, by the innermost module saving
    them (distinct storages counted once), then one optimizer step's state."""
    batch = StaticBatch(shape, device)
    batch.load(buf)
    stack, by_module, seen = ["(top)"], {}, set()
    names = {m: n or "(model)" for n, m in model.named_modules()}

    def enter(m: torch.nn.Module, _) -> None:
        stack.append(names[m])

    def leave(*_) -> None:
        stack.pop()

    hooks = [m.register_forward_pre_hook(enter) for m in model.modules()]
    hooks += [m.register_forward_hook(leave) for m in model.modules()]

    def pack(t: torch.Tensor) -> torch.Tensor:
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if t.device.type == "cuda" and key not in seen:
            seen.add(key)
            by_module[stack[-1]] = by_module.get(stack[-1], 0) + key[1]
        return t

    model.train()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = model(batch.views)
        loss, _ = contrastive_loss(out, model.scale(), batch.views, cross_weight=cfg.cross_weight)
    torch.cuda.synchronize()
    print(f"after the forward: {(torch.cuda.memory_allocated() - base) / 2**30:.2f} GiB held, "
          f"peak {(torch.cuda.max_memory_allocated() - base) / 2**30:.2f} GiB above the batch and parameters")
    for h in hooks:
        h.remove()
    total = sum(by_module.values())
    print(f"saved for backward: {total / 2**30:.2f} GiB")
    for name, n in sorted(by_module.items(), key=lambda kv: -kv[1])[:40]:
        print(f"  {n / 2**20:9.1f} MiB  {name}")
    loss.backward()
    for opt in opts:
        opt.step()
    torch.cuda.synchronize()
    params = sum(p.numel() * p.element_size() for p in model.parameters())
    state = sum(t.numel() * t.element_size() for opt in opts for s in opt.state.values() for t in s.values()
                if isinstance(t, torch.Tensor))
    print(f"parameters {params / 2**20:.0f} MiB, optimizer state {state / 2**20:.0f} MiB, "
          f"eager peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
