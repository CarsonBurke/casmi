"""Profile the frozen F spectrum generator on the registered A-prime workload."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from casmi import usage
from casmi.aligned import synth
from casmi.one import fread, fsynth, ftrain

ROOT = fsynth.ROOT
RUN = ROOT / "runs/one/forward/f0/step4737"
SOURCE = ROOT / "data/aligned/synth2"
ROWS = ROOT / "data/tmp/basin_20261119/a1/candidates.npy"


def profile(rows, out, workers):
    host = defaultdict(float)
    counts = defaultdict(int)
    events = defaultdict(list)
    loader_type = torch.utils.data.DataLoader

    def timed(label, fn):
        def call(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            host[label] += time.perf_counter() - start
            return result
        return call

    def device(label, fn, *args):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn(*args)
        stop.record()
        events[label].append((start, stop))
        return result

    @torch.no_grad()
    def ions(model, batch, top_items, k):
        def items():
            return model.f.items(model.states(batch), batch)

        n = batch["spec_row"].shape[0]
        counts[str(n)] += 1
        logp, mz, _ = device("items", items)
        slot = torch.arange(n, device=logp.device)
        owner = torch.where(batch["spec_valid"], slot, n)
        return device("select", synth.select_ions, logp.float(), mz.double(), owner, n, top_items, k)[:2]

    class Loader(loader_type):
        def __iter__(self):
            iterator = timed("loader_launch", super().__iter__)()
            while True:
                start = time.perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration:
                    host["loader_wait"] += time.perf_counter() - start
                    return
                host["loader_wait"] += time.perf_counter() - start
                yield batch

    start = time.perf_counter()
    with (
        usage.Scope(whole=True) as scope,
        patch.object(fsynth, "copy_store", timed("reflink", fsynth.copy_store)),
        patch.object(fsynth, "ion_cosine", timed("ion_cosine", fsynth.ion_cosine)),
        patch.object(fsynth, "ions", ions),
        patch.object(synth, "prior_graph_rows", timed("prior_binding", synth.prior_graph_rows)),
        patch.object(fread, "load", timed("model_load", fread.load)),
        patch.object(ftrain, "to_device", timed("transfer_submit", ftrain.to_device)),
        patch.object(torch.utils.data, "DataLoader", Loader),
    ):
        read = fsynth.resynth(RUN, rows, SOURCE, out, fsynth.PACK, workers)
    result = {
        "wall_s": time.perf_counter() - start, "host_s": dict(host), "batches_by_slots": dict(counts),
        "sampled_gpu_s": {k: sum(a.elapsed_time(b) for a, b in v) / 1000 for k, v in events.items()},
        "read": read, "scope": scope.report(),
    }
    (out / "profile.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", default=ROWS, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    profile(np.load(args.rows), args.out, args.workers)
