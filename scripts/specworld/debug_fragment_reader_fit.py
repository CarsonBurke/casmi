"""Exercise fold 0 optimizer, EMA, and current-model mining on signed legacy tiles."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from casmi import receipt, usage
from casmi.cuda_graph import StaticBatch, compiled
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import FragmentReader
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.forward_v3.train import verify_update_counts
from scripts.specworld.profile_fragment_reader import objective, open_profile_tiles, reader_config

PASSES = 4


def run(source: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("fold 0 update debugging requires mlq and gpuscope")
    device = training_device()
    manifest, shape, tiles = open_profile_tiles(source)
    if manifest["swaps"]["fold"] != 0 or len(tiles) != 2:
        raise ValueError("the debug driver requires exactly the two signed fold 0 profile tiles")

    torch.manual_seed(2603)
    model = FragmentReader(reader_config()).to(device).train()
    params = list(model.parameters())
    initial = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=torch.tensor(3e-4, device=device), fused=True, capturable=True, weight_decay=0.)
    ema = EMA(params, decay=.99, fused=True)
    flag = manifest.get("proposal_source_flag", 1)
    if not 0 < flag < 8:
        raise ValueError("unrecognized debug proposal source")
    active = int(flag).bit_count()
    quota = 1 if active > 1 else min(2, shape.width - 1)
    limits = tuple(quota if flag & (1 << i) else 0 for i in range(3))
    if active > 1 and not shape.with_source_flags:
        raise ValueError("mixed debug requires source flags in the sealed tile")
    sources = None if shape.with_source_flags else torch.full(
        (shape.owners, shape.width), flag, device=device, dtype=torch.int32,
    )
    metrics = torch.empty(4, device=device)
    kernel = compiled(
        lambda views: objective(model, shape, views, mining=(sources, limits), expected_rivals=sum(limits)),
        variants=1, fullgraph=True,
    )
    step = BucketStep(StaticBatch(shape, device), kernel, opt, metrics, clip=1., ema=ema)

    warm = []
    with FitThroughput() as throughput, usage.Scope() as scope:
        for _ in range(PASSES):
            for tile in tiles:
                captured = step.graph is not None
                start = time.monotonic()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                step(tile)
                end.record()
                end.synchronize()
                if captured:
                    warm.append((start, time.monotonic() - start, 1, begin.elapsed_time(end)))
        expected = PASSES * len(tiles)
        updated = verify_update_counts(opt, ema, params, expected)
        if step.graph is None or not bool(metrics.isfinite().all()):
            raise RuntimeError("fold 0 debug did not reach a finite captured optimizer step")
        with torch.no_grad():
            if not all(p.isfinite().all() for p in (*params, *ema.avg)):
                raise RuntimeError("fold 0 debug produced nonfinite parameters or EMA")
            if not all(any(not torch.equal(now, old) for now, old in zip(group, initial, strict=True))
                       for group in (params, ema.avg)):
                raise RuntimeError("fold 0 debug optimizer never changed the model")
        receipt.write(out, {
            "format": "casmi-specreader-frag-fold0-debug-v1", "code": receipt.file_digest(Path(__file__)),
            "source": receipt.file_digest(source / "manifest.json"), "updates": updated,
            "owners": manifest["owners"], "proposal_source_flag": flag, "profile_tile_passes": PASSES, "v4_epochs": 0,
            "throughput": throughput.packed_report(warm), "usage": scope.report(),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(check_unsealed(args.source), check_unsealed(args.out))


if __name__ == "__main__":
    main()
