"""Where an E2S training step's GPU time goes: profile_step.py RUN_DIR OUT.json

One real training batch per shape of RUN_DIR's configuration; forward + backward in bf16, eager. Reports the
step time (eager and compiled), the forward time of each kind of submodule (synchronised hooks), and the
kernels' self CUDA time by operator.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from casmi.config import apply_overrides
from casmi.cuda_graph import compile_static
from casmi.e2s.data import ROOT, Molecules, TrainBatches, training_spectra
from casmi.e2s.flow import Regions
from casmi.e2s.model import E2SModel, load_trunk, trunk_config
from casmi.e2s.train import E2STrainConfig, flow_stats, shapes
from casmi.spectra import SpectrumStore
from casmi.training import group_by_mol

run, out = Path(sys.argv[1]), Path(sys.argv[2])
record = json.loads((run / "config.json").read_text())
cfg = E2STrainConfig()
apply_overrides(cfg, {k: v for k, v in record.items() if k != "shapes"} | {
    "model": {k: v for k, v in record["model"].items() if k != "trunk_model"}})
trunk = torch.load(ROOT / cfg.model.trunk_ckpt, map_location="cpu", weights_only=False)
cfg.model.trunk_model = trunk_config(trunk)
spectra, mols, batch_shapes = SpectrumStore(), Molecules(ROOT / cfg.splits), shapes(cfg)
usable = training_spectra(spectra, cfg)
usable &= (mols.atoms[spectra.mol_id] >= 2) & (mols.atoms[spectra.mol_id] <= batch_shapes[-1].atoms)
usable &= ~mols.held_out[spectra.mol_id]
ds = TrainBatches(group_by_mol(np.flatnonzero(usable), spectra.mol_id), mols, spectra, Regions(ROOT / cfg.regions),
                  batch_shapes, cfg.flow, cfg.twins, cfg.e180_share, cfg.seed)
device = torch.device("cuda")
model = E2SModel(cfg.model).to(device)
load_trunk(model, trunk)
batches = {}
for i in range(len(ds)):
    bucket, buf = ds.build(i)
    if bucket not in batches:
        batches[bucket] = batch_shapes[bucket].views(torch.from_numpy(buf.copy()).to(device))
    if len(batches) == len(batch_shapes):
        break


def step(fwd, batch):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        o = fwd(batch)
    flow_stats(o, batch, cfg.node_weight)[0].backward()


def timed(fwd, batch, n=20):
    for _ in range(5):
        step(fwd, batch)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        step(fwd, batch)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def module_times(batch, n=10):
    """Forward milliseconds inside the trunk, each kind of block submodule and the whole candidate module."""
    spent, starts, names = defaultdict(float), {}, {id(model.trunk): "trunk", id(model.candidate): "candidate"}
    for name, m in model.candidate.blocks.named_modules():
        if name.count(".") == 1:
            names[id(m)] = f"block.{name.split('.')[1]}"

    def before(m, _):
        torch.cuda.synchronize()
        starts[id(m)] = time.perf_counter()

    def after(m, *_):
        torch.cuda.synchronize()
        spent[names[id(m)]] += time.perf_counter() - starts[id(m)]

    hooks = [h for m in model.modules() if id(m) in names
             for h in (m.register_forward_pre_hook(before), m.register_forward_hook(after))]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for _ in range(n):
            model(batch)
    for h in hooks:
        h.remove()
    return {k: v / n * 1e3 for k, v in sorted(spent.items(), key=lambda kv: -kv[1])}


result = {}
compiled = compile_static(model, cfg.compile_mode)
for bucket, batch in sorted(batches.items()):
    r = result[str(batch_shapes[bucket].atoms)] = {"eager_ms": timed(model, batch)}
    r["forward_ms"] = module_times(batch)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            step(model, batch)
        torch.cuda.synchronize()
    events = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)[:40]
    r["kernels_ms"] = {e.key: e.self_device_time_total / 5 / 1e3 for e in events}
    r["compiled_ms"] = timed(compiled, batch)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            step(compiled, batch)
        torch.cuda.synchronize()
    events = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)[:25]
    r["compiled_kernels_ms"] = {e.key[:120]: e.self_device_time_total / 5 / 1e3 for e in events}
    r["gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(json.dumps(r, indent=1), flush=True)
out.write_text(json.dumps(result, indent=1) + "\n")
