"""The edge count's throughput on real kgroups instances, under the kinetics emission's isotope rows; run through mlq
only (GPU). Instances are a contiguous run of rung 2's counted keys (`OConfig.edges_dir`/kgroups.npz, counted by the
previous eager window-gather count at 32 hits), so every count is checked against that file exactly.

Per pair budget (`count_pairs`):
  gpu        `gpumatch.EdgeCount` (compiled, one CUDA graph a batch) on pre-collated pinned buffers: device rate,
             and the compiled body's kernels (one uncaptured call, torch.profiler)
  loader     the DataLoader alone (collation, `--workers`): host rate
  pass       `ktrain.count_pass` end to end, with peak device memory
and `eager_gather` at 500k pairs or under: the previous count's form (expand eagerly, gather 32 candidates per window), as
the baseline. Rates in instances/s.

  python tests/benchmark_omni_count.py --out data/tmp/omni_count_20261115/bench.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader

from casmi.cuda_graph import use_expandable_segments
from casmi.e2s import ktrain
from casmi.e2s.gpumatch import EdgeCount, _windows, expand
from casmi.e2s.kpack import Costs, PackedSpectra, PackedStore, RaggedCollator, RaggedShape, pack_instances
from casmi.e2s.ktrain import CountBatches
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.omni.train import OConfig, isotope_counter


def loader_of(i_mol, i_spec, ends, store, spectra, shape, workers):
    return DataLoader(CountBatches(i_mol, i_spec, ends, RaggedCollator(store, spectra, shape)), batch_size=None,
                      num_workers=workers, pin_memory=True, prefetch_factor=4 if workers else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--instances", type=int, default=400_000)
    ap.add_argument("--pairs", type=lambda s: [int(x) for x in s.split(",")], default=[500_000, 1_000_000, 2_000_000, 4_000_000])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpu-batches", type=int, default=40)
    args = ap.parse_args()
    use_expandable_segments()
    cfg = OConfig()
    groups = Path(cfg.groups)
    store, spectra = PackedStore(groups / "packed"), PackedSpectra.load(groups / "spectra")
    ref = np.load(Path(cfg.edges_dir) / "kgroups.npz")
    start = np.random.default_rng(0).integers(0, len(ref["keys"]) - args.instances)
    keys, want = ref["keys"][start:start + args.instances], ref["edges"][start:start + args.instances]
    i_mol, i_spec = keys >> 32, keys & 0xFFFFFFFF
    costs = Costs.of(store, spectra, i_mol, i_spec)
    dev = torch.device("cuda")
    iso = isotope_counter(dev)
    res = {"instances": len(keys), "workers": args.workers, "reference": str(Path(cfg.edges_dir) / "kgroups.npz"),
           "universe_instances": 36_589_960}
    log = lambda m: print(m, flush=True)  # noqa: E731
    for pairs in args.pairs:
        shape = RaggedShape.fit(costs, pairs, 1.0, cfg.row_len, cfg.chunk_len)
        ends = pack_instances(costs, shape)
        starts = np.r_[0, ends[:-1]]
        r = {"batches": len(ends), "instances_per_batch": len(keys) / len(ends)}
        # Device rate: pinned pre-collated buffers, replayed.
        collate = RaggedCollator(store, spectra, shape)
        nb = min(args.gpu_batches, len(ends))
        bufs = [collate(i_mol[a:e], i_spec[a:e])["buf"].pin_memory() for a, e in zip(starts[:nb], ends[:nb], strict=True)]
        torch.cuda.reset_peak_memory_stats()
        counter = EdgeCount(shape, dev, lambda v: iso)
        for buf in bufs[:3]:  # warm-up and capture
            counter(buf)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for buf in bufs:
            counter(buf)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        r["gpu"] = {"ms_per_batch": 1e3 * dt / nb, "instances_per_s": (ends[nb - 1]) / dt,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
            counter.fn(counter.batch.views)  # the compiled body, uncaptured: kernel by kernel
            torch.cuda.synchronize()
        ks = sorted((e for e in prof.key_averages() if e.device_time_total > 0), key=lambda e: -e.device_time_total)
        r["kernels_ms"] = {e.key[:100]: round(e.device_time_total / 1e3, 3) for e in ks[:15]}
        r["kernels_ms"]["total"] = round(sum(e.device_time_total for e in ks) / 1e3, 3)
        if pairs <= 500_000:  # the old form holds a (peaks, items, 32) gather: out of memory far above that
            t0 = time.perf_counter()
            with torch.no_grad():
                for buf in bufs:
                    v = shape.views(buf.to(dev, non_blocking=True))
                    b, x = expand(v, shape)
                    bx = (b | x) | iso(b | x)
                    ok = _windows(bx, 32, MATCH_PPM, MATCH_ABS)[4]
                    torch.zeros(shape.spectra, dtype=torch.int64, device=dev).index_add_(0, b["peak_spec"].long(), ok.sum((1, 2)))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            r["eager_gather"] = {"ms_per_batch": 1e3 * dt / nb, "instances_per_s": ends[nb - 1] / dt}
        del bufs, counter
        # Host rate: the loader alone.
        t = time.perf_counter()
        n = 0
        for _, e, _ in loader_of(i_mol, i_spec, ends, store, spectra, shape, args.workers):
            n = int(e)
        dt = time.perf_counter() - t
        r["loader"] = {"instances_per_s": n / dt, "seconds": dt}
        # End to end, checked against the reference counts.
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        edges, widest = ktrain.count_pass(shape, loader_of(i_mol, i_spec, ends, store, spectra, shape, args.workers),
                                          len(keys), log, f"pairs {pairs}", lambda v: iso)
        dt = time.perf_counter() - t
        r["pass"] = {"instances_per_s": len(keys) / dt, "seconds": dt, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                     "universe_minutes": 36_589_960 / (len(keys) / dt) / 60, "widest": widest,
                     "mismatches": int((edges != want).sum()), "reference_widest": int(ref["widest"])}
        res[str(pairs)] = r
        log(json.dumps({pairs: r}, default=float))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
