"""Forward-training throughput, split into its two halves: batch collation (CPU) and the train step (GPU).

  collate  single-process collation of real training batches (run under py-spy for a profile)
  loader   the training DataLoader with its worker count, batches/s
  step     the compiled train step (forward, backward, clip, optimizers, EMA) on batches held on the GPU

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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(batch)
        loss = -out["spec_ll"].sum() / 482.0
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        if ema is not None:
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


if __name__ == "__main__":
    main()
