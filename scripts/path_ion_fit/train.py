"""Fit and profile fresh PathIon on the signed, guarded V4 crossed-slate archive."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import StaticBatch, use_expandable_segments
from casmi.training import EMA
from scripts.path_ion_fit.guard import open_fit
from scripts.path_ion_fit.network import PathIonScorer, PathIonStep
from scripts.path_ion_fit.replay import replay_buffers

FORMAT = "guarded-path-ion-v1"
RECIPES = {"v1": 3000, "v2": 5176}
WINDOW = 64
SEED = 20261126
HITS = 32


def train(guard: Path, out: Path, workers: int, recipe: str):
    total = RECIPES[recipe]
    plan, steps = open_fit(guard)
    guard_digest = receipt.file_digest(guard)
    if steps.first != 0 or steps.stop < total:
        raise ValueError("incomplete guarded fit schedule")
    out.mkdir(parents=True, exist_ok=False)
    adducts = tuple(Path("data/corpus/spectra_store/adducts.txt").read_text().splitlines())
    if not adducts or len(set(adducts)) != len(adducts):
        raise ValueError("invalid physical adduct vocabulary")
    config = {
        "format": FORMAT, "guard": guard_digest, "initializer": None, "fixed_steps": total, "recipe": recipe,
        "adducts": adducts, "hits": HITS, "seed": SEED, "lr": 6e-4 if recipe == "v2" else 8e-4,
        "ce_missing": .35,
    }
    receipt.write(out / "config.json", config)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    use_expandable_segments()
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")
    net = PathIonScorer(len(adducts), recipe).to(device).train()
    params = list(net.parameters())
    lr = torch.tensor(config["lr"], device=device)
    optimizer = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.01)
    ema = EMA(params, decay=.994, fused=True)
    shapes = plan.comb_shapes
    batches = [StaticBatch(shape, device) for shape in shapes]
    calls = [torch.compile(PathIonStep(net, shape, HITS), dynamic=False, fullgraph=True) for shape in shapes]
    data = replay_buffers(steps, total, workers)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(WINDOW)]
    seen = set()
    steady = []
    start = time.monotonic()
    window_start = start
    sum_metrics = torch.zeros(8, device=device)
    index, mask = 0, []
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log:
        for expected, (step, bucket, buffer) in enumerate(data):
            if step != expected:
                raise RuntimeError("signed optimizer batches arrived out of order")
            if bucket not in seen:
                print(f"first shape {bucket} at step {step}", flush=True)
                seen.add(bucket)
            batch = batches[bucket]
            batch.load(buffer)
            decay = .1 + .9 * (1 + math.cos(math.pi * step / total)) / 2
            lr.fill_(config["lr"] * min(1., (step + 1) / 120) * decay)
            ce_missing = torch.rand(shapes[bucket].uspectra, device=device) < config["ce_missing"]
            optimizer.zero_grad(set_to_none=True)
            begin, end = events[index]
            begin.record()
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss, metrics = calls[bucket](batch.views, ce_missing)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, max_norm=3., foreach=True)
            optimizer.step()
            ema.update()
            end.record()
            mask.append(step in (0, 1, 2) or len(seen) < len(shapes))
            with torch.no_grad():
                sum_metrics.add_(torch.cat((metrics, (~torch.isfinite(grad)).reshape(1))))
            index += 1
            finished = step + 1
            if index == WINDOW or finished == total:
                values = sum_metrics.tolist()
                if not all(math.isfinite(v) for v in values) or any(values[5:]):
                    raise RuntimeError(f"nonfinite training or geometry overflow at update {finished}: {values}")
                milliseconds = [a.elapsed_time(b) for (a, b), cold in zip(events[:index], mask, strict=True)
                                if not cold]
                if finished > 2 * WINDOW:
                    steady.extend(milliseconds)
                measure = {
                    "step": finished, "loss": values[0] / index, "nll": values[1] / index,
                    "ce": values[2] / index, "qce": values[3] / index, "raw_top1": values[4] / index,
                    "cuda_p50_ms": float(np.median(milliseconds)) if milliseconds else None,
                    "seconds": time.monotonic() - window_start,
                    "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                }
                text = json.dumps(measure)
                print(text, flush=True)
                log.write(text + "\n")
                log.flush()
                index, mask = 0, []
                sum_metrics.zero_()
                window_start = time.monotonic()
        if finished != total or not steady:
            raise RuntimeError("fixed signed training did not finish")
        with ema.applied():
            save_atomic({"config": config, "step": total, "weights": to_cpu(net.state_dict())}, out / "ema_fixed.pt")
        result = {
            "step": total, "initializer": None, "guard": guard_digest, "recipe": recipe,
            "checkpoint": receipt.file_digest(out / "ema_fixed.pt"),
            "wall_s": time.monotonic() - start, "cuda_p50_ms": float(np.median(steady)),
            "cuda_p90_ms": float(np.quantile(steady, .9)),
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "usage": scope.report(),
        }
        receipt.write(out / "result.json", result)
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--recipe", choices=RECIPES, default="v1")
    args = parser.parse_args()
    train(args.guard, args.out, args.workers, args.recipe)


if __name__ == "__main__":
    main()
