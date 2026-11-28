"""Profile and train NeuralMS on the signed V4 measured corpus."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import use_expandable_segments
from casmi.neuralms.model import NeuralMS, alignment_loss
from casmi.training import EMA, lr_at, param_groups
from scripts.neuralms.fitdata import SEED, FitData

FORMAT = "casmi-neuralms-direct-v1"
PROFILE_STEPS = 20
WARM_STEPS = 6


def masked_variance(x, valid):
    count = valid.sum(-1).clamp_min(1)
    mean = (x * valid).sum(-1) / count
    return ((x - mean[:, None]).square() * valid).sum(-1) / count


class Objective(nn.Module):
    def __init__(self, model, lambda_perm):
        super().__init__()
        self.model = model
        self.lambda_perm = lambda_perm

    def forward(self, atoms, pair, atom_mask, graph_index, scan_index, rank_valid, wrong_valid,
                real_pos, score_pos, score_ion, score_scan, truth_ion,
                masses, weight, ce, noise, adduct, charge, carrier, drop_ce):
        primary = scan_index[:, 0]
        g = graph_index.flatten()[real_pos]
        source = primary[real_pos // graph_index.shape[1]]
        graph = self.model.encode(atoms, pair, atom_mask).take(g)
        ions = self.model.emit(graph, adduct[source], charge[source], carrier[source])
        use_ce = torch.where(drop_ce, torch.nan, ce)
        scores = self.model.score(ions.take(score_ion), masses[score_scan], weight[score_scan],
                                  use_ce[score_scan], noise[score_scan])
        full = scores.new_zeros((2 * graph_index.numel(),)).scatter(0, score_pos, scores)
        real, wrong = full.view(2, *graph_index.shape).unbind(0)
        scaled = real * self.model.log_temp.exp()
        rank = -F.log_softmax(scaled.masked_fill(~rank_valid, -torch.inf), -1)[:, 0].mean()
        real_var = masked_variance(real.detach(), rank_valid)
        wrong_var = masked_variance(wrong, wrong_valid)
        matched = wrong_valid.sum(-1) > 1
        anti = (torch.log1p(wrong_var / real_var.clamp_min(.25)) * matched).sum() / matched.sum().clamp_min(1)
        align = alignment_loss(ions.take(truth_ion), masses[primary], weight[primary]).mean()
        # Subtract the constant full-background reference for legible training logs.
        reference = (noise[primary].clamp_min(1e-25).log() * weight[primary]).sum(-1)
        nll = (reference - real[:, 0]).mean()
        loss = rank + .5 * nll + self.lambda_perm * anti + .5 * align
        return loss, torch.stack((rank, nll, anti, align, matched.float().mean())).detach()


def batches_with_prefetch(stream):
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, stream, None)
        while (batch := pending.result()) is not None:
            pending = pool.submit(next, stream, None)
            yield batch


def compact_roles(batch):
    """Index scored occurrences without computing masked rivals or null views."""
    width = batch.graph_index.shape[1]
    real = np.flatnonzero(batch.rank_valid)
    active_wrong = batch.wrong_valid & (batch.wrong_valid.sum(-1, keepdims=True) > 1)
    wrong = np.flatnonzero(active_wrong)
    ion_pos = np.r_[np.arange(len(real)), np.searchsorted(real, wrong)]
    score_pos = np.r_[real, wrong + batch.graph_index.size]
    scans = np.r_[batch.scan_index[real // width, 0], batch.scan_index[wrong // width, 1]]
    truth = np.searchsorted(real, np.arange(0, batch.graph_index.size, width))
    return real, score_pos, ion_pos, scans, truth


def gpu_batch(batch, generator):
    fields = (*batch[:7], *compact_roles(batch), *batch[7:])
    values = tuple(torch.as_tensor(a).pin_memory().to("cuda", non_blocking=True) for a in fields)
    # Mask a whole acquisition rather than changing a ramp's mixture.
    drop_ce = torch.rand((len(batch.ce), 1), device="cuda", generator=generator) < .35
    inputs = (*values, drop_ce)
    axes = ((0, 1), (0, 1, 2), (0, 1), *((0,),) * 9,
            (0, 1), (0, 1), (0,), (0, 1), (0,), (0,), (0,), (0,))
    for tensor, dynamic in zip(inputs, axes, strict=True):
        torch._dynamo.mark_dynamic(tensor, list(dynamic))
    return inputs


def encoder_flops(atom_count, pair_count, d, layers):
    """Forward and both adjoints of the transformer projection and attention matmuls."""
    return 6 * layers * (12 * d * d * atom_count + 2 * d * pair_count)


def train(args, scope):
    use_expandable_segments()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("NeuralMS requires a native BF16 GPU under mlq and gpuscope")
    if args.steps < 1 or args.batch_size < 2 or args.rivals < 0:
        raise ValueError("expected a positive fit budget, at least two owners, and nonnegative rival count")
    torch.manual_seed(SEED)
    started = time.perf_counter()
    data = FitData()
    print(json.dumps({"fit_binding": data.binding, "startup_s": time.perf_counter() - started}), flush=True)
    model = NeuralMS().cuda()
    opt = torch.optim.AdamW(param_groups(list(model.parameters()), model, .02), lr=args.lr, fused=True)
    ema = EMA(list(model.parameters()), .996)
    objective = torch.compile(Objective(model, args.lambda_perm), dynamic=True, fullgraph=True)
    rng = torch.Generator(device="cuda").manual_seed(SEED + 1)
    total = WARM_STEPS + PROFILE_STEPS if args.profile else args.steps
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=.1)
    stream = batches_with_prefetch(iter(data.batches(args.batch_size, args.rivals, total)))
    metrics = []
    torch.cuda.reset_peak_memory_stats()
    step = 0
    while step < total:
        wake = time.perf_counter()
        batch = next(stream)
        wait_ms = 1e3 * (time.perf_counter() - wake)
        inputs = gpu_batch(batch, rng)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.steps, max(1, int(args.steps * .04)), schedule)
        profile_step = args.profile and step >= WARM_STEPS
        if profile_step:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, values = objective(*inputs)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(model.parameters()), 4., foreach=True)
        opt.step()
        ema.update()
        step += 1
        if profile_step:
            end.record()
            end.synchronize()
            sizes = batch.atom_mask.sum(axis=-1)
            flops = encoder_flops(int(sizes.sum()), int((sizes**2).sum()), model.d, len(model.layers))
            padded = encoder_flops(batch.atom_mask.size, batch.pair_code.size, model.d, len(model.layers))
            metrics.append({"step": step, "gpu_ms": begin.elapsed_time(end), "loader_ms": wait_ms,
                            "wall_ms": 1e3 * (time.perf_counter() - wake),
                            "encoder_gflops": flops / 1e9, "padded_encoder_gflops": padded / 1e9,
                            "unique_graphs": len(sizes), "emissions": inputs[7].numel(),
                            "score_views": inputs[8].numel(), "peak_width": batch.mz.shape[1]})
        if step == 1 or step % (5 if args.profile else 100) == 0 or step == total:
            print(json.dumps({"step": step, "seconds": time.perf_counter() - started, "loss": loss.item(),
                              "gradient": grad.item(), "rank_nll_anti_align_matched": values.tolist(),
                              "graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"],
                              "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                              "reserved_gib": torch.cuda.max_memory_reserved() / 2**30}), flush=True)
            if not torch.isfinite(grad).item():
                raise ValueError("nonfinite training gradient")
    summary = {
        "fit_binding": data.binding, "steps": total, "wall_s": time.perf_counter() - started,
        "compiled_graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"],
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "usage": scope.report(),
        "source": receipt.source_digests(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if args.profile:
        summary["measurements"] = metrics
        summary["median"] = {key: statistics.median(m[key] for m in metrics) for key in metrics[0] if key != "step"}
    else:
        config = {k: v for k, v in vars(args).items() if k != "out"}
        with ema.applied():
            save_atomic({"format": FORMAT, "model": model.state_dict(), "binding": data.binding,
                         "config": config, "steps": step}, args.out / "ema.pt")
        summary["checkpoint"] = receipt.file_digest(args.out / "ema.pt")
    path = args.out / ("profile.json" if args.profile else "fit.json")
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "measurements"}), flush=True)
    if summary["compiled_graphs"] != 1:
        raise ValueError(f"training used {summary['compiled_graphs']} compiled graphs instead of one")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--steps", type=int, default=45078)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--rivals", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-perm", type=float, default=.5)
    args = p.parse_args()
    with usage.Scope() as scope:
        train(args, scope)


if __name__ == "__main__":
    main()
