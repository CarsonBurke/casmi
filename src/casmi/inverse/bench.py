"""Inverse-training throughput, split into batch collation (CPU), the loader, and the train step (GPU).

  collate  single-process collation of real training batches
  loader   the training DataLoader with its worker count, batches/s
  step     the captured train step on pinned host batches (copy + graph replay, as in training), with
           peak memory; with --profile, the CUDA time per kernel over 20 steps
  memory   the tensors one eager forward saves for backward, by module (where activation memory goes),
           and the parameter and optimizer state

    uv run python -m casmi.inverse.bench collate|loader|step|memory [--batches N] [--profile] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi.config import parse_config
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.inverse.model import InverseModel, hidden_matrices
from casmi.inverse.train import (
    OWNER,
    ContrastiveBatches,
    ContrastiveStep,
    InverseTrainConfig,
    MoleculeData,
    contrastive_loss,
    fit_capacity,
    make_shape,
    stats_names,
)
from casmi.spectra import SpectrumStore
from casmi.training import EMA, eligible_spectra, ema_decay, group_by_mol, make_optimizers, set_lr_scale

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collate", "loader", "step", "memory"])
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--profile", action="store_true", help="step: profile 20 steps with torch.profiler")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = parse_config(InverseTrainConfig(), ["--set", *args.set] if args.set else [])
    use_expandable_segments()
    torch._functorch.config.activation_memory_budget = cfg.activation_memory_budget
    spectra = SpectrumStore()
    cfg.model.n_adducts = len(spectra.adducts)
    held_out = np.load(ROOT / cfg.splits / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=cfg.model.mol_tower == "graph")
    ok = eligible_spectra(spectra, None, cfg) & ((mols.hi > mols.lo) & mols.usable[OWNER])[spectra.mol_id]
    ok &= ~np.isin(spectra.mol_id, held_out)
    ds = ContrastiveBatches(group_by_mol(np.nonzero(ok)[0], spectra.mol_id), mols, spectra, cfg, cfg.seed)
    shape = ds.shape = make_shape(cfg, *fit_capacity(ds))
    print(f"{shape}; {len(ds)} batches/epoch, {shape.layout()[1] / 2**20:.1f} MiB per batch buffer")

    if args.mode == "collate":
        ds.build(*ds.plan(0))
        t = time.perf_counter()
        for b in range(1, args.batches + 1):
            ds.build(*ds.plan(b))
        dt = (time.perf_counter() - t) / args.batches
        print(f"collate: {1e3 * dt:.1f} ms/batch in one process ({1 / dt:.1f} batches/s/worker)")
        return

    loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, pin_memory=True, prefetch_factor=4)
    it = iter(loader)
    if args.mode == "loader":
        for _ in range(20):  # worker start-up
            next(it)
        t = time.perf_counter()
        for _ in range(args.batches):
            next(it)
        print(f"loader: {args.batches / (time.perf_counter() - t):.1f} batches/s with {cfg.workers} workers")
        return

    device = torch.device("cuda")
    held = [next(it)["buf"] for _ in range(16)]
    model = InverseModel(cfg.model).to(device)
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    if args.mode == "memory":
        saved_memory(model, opts, cfg, shape, held[0], device)
        return
    set_lr_scale(opts, 0.1)
    ema = EMA(list(model.parameters()), ema_decay(cfg, len(ds))) if cfg.ema_epochs > 0 else None
    loss_fn = torch.compile(partial(contrastive_loss, cross_weight=cfg.cross_weight), dynamic=False)
    fwd = compile_static(model, cfg.compile_mode)
    step = ContrastiveStep(model, fwd, loss_fn, opts, ema, StaticBatch(shape, device),
                           len(stats_names(cfg.model.cross_layers > 0)))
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
