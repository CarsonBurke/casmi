"""Fit the SpecWorld Bernoulli bit readout on signed measured V4 owners."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import torch

from casmi.checkpoint import save_atomic
from casmi.cuda_graph import use_expandable_segments
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, acquisition_features, unpack_bits
from casmi.specworld.training import FitThroughput
from casmi.training import EMA, lr_at, param_groups
from scripts.neuralms.fitdata import SEED
from scripts.neuralms.train import batches_with_prefetch, encoder_flops
from scripts.specworld.substructure_data import PositiveData
from scripts.specworld.train_stage1 import to_cuda

FORMAT = "casmi-specworld-substructure-v1"


def logits(model, formula, donor_packed, *arrays):
    *spectra, adduct = arrays
    spec = SpecAnalogBatch(*spectra, analog_adduct=adduct)
    _, prior, residual = model(spec, formula, unpack_bits(donor_packed))
    return prior, residual, acquisition_features(formula, spec, model.n_adducts)


@torch.inference_mode()
def calibrate(model, batches, count, audit_count):
    """Fit a query-logit offset on signed acquisitions independent of held panels."""
    run = torch.compile(lambda *xs: logits(model, *xs), dynamic=True, fullgraph=True)
    gram = cross = None
    owners = 0
    model.eval()
    for batch in islice(batches, count):
        formula, _, donors, *spectra = to_cuda(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, residual, x = run(formula, donors, *spectra)
        x, residual = x.double(), residual.double()
        if gram is None:
            gram, cross = x.T @ x, x.T @ residual
        else:
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, residual)
        owners += len(batch[0])
    gram, cross = gram.cpu(), cross.cpu()
    penalty = torch.eye(gram.size(0), dtype=gram.dtype) * 2
    penalty[0, 0] = 0
    coefficient = torch.linalg.solve(gram + penalty, cross).float().cuda()
    # Independent prefix of the same signed permutation, after the ridge fit rows.
    tally = torch.zeros(5, device="cuda", dtype=torch.float64)
    audit = 0
    for batch in islice(batches, audit_count):
        formula, target, donors, *spectra = to_cuda(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prior, residual, x = run(formula, donors, *spectra)
        y = unpack_bits(target).float()
        fitted = x @ coefficient
        posterior = prior + residual
        values = (
            torch.nn.functional.binary_cross_entropy_with_logits(prior, y),
            torch.nn.functional.binary_cross_entropy_with_logits(posterior, y),
            (posterior.sigmoid() - y).square().mean(),
            residual.square().mean(),
            (residual - fitted).square().mean(),
        )
        tally += torch.stack(values) * len(batch[0])
        audit += len(batch[0])
    metrics = dict(zip(("prior_bce", "posterior_bce", "posterior_brier", "residual_ms",
                        "centered_residual_ms"), (tally / audit).tolist(), strict=True))
    return coefficient.cpu(), {"calibration_owners": owners, "audit_owners": audit, **metrics}


def fit(args):
    with FitThroughput() as throughput:
        return _fit(args, throughput)


def _fit(args, throughput):
    torch.manual_seed(SEED)
    started = time.perf_counter()
    data = PositiveData(args.max_scans, args.max_peaks, args.analog_peaks)
    cfg = SpecWorldConfig()
    full = math.ceil(len(data.owners) / args.batch_size) * args.passes
    budget = args.profile_steps or full
    print(json.dumps({"fit_binding": data.binding, "steps": budget, "schedule_steps": full}), flush=True)
    model = SubstructureTrunk(cfg, n_adducts=len(data.vocab)).cuda()
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups(params, model, .02), lr=args.lr, fused=True)
    ema = EMA(params, .996, fused=True) if args.profile_steps == 0 else None
    objective = torch.compile(model.objective, fullgraph=True, dynamic=True)
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=.1)
    stream = batches_with_prefetch(data.batches(args.batch_size, args.passes))
    rows, seen, analogs = [], 0, 0
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    tick = time.perf_counter()
    for step, batch in enumerate(islice(stream, budget), start=1):
        started_step = time.perf_counter()
        tensors = to_cuda(batch)
        seen += len(batch[0])
        analogs += int(batch[-2].any(-1).sum())
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, full, 150, schedule)
        optimizer.zero_grad(set_to_none=True)
        log = step == 1 or step % (8 if args.profile_steps else 250) == 0 or step == budget
        if log:
            graphs_before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            begin.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prior, posterior = objective(*tensors)
            loss = prior + posterior
        torch._assert_async(torch.isfinite(loss), "nonfinite Bernoulli loss")
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update()
        if log:
            end.record()
            end.synchronize()
            if step > 5 and torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs_before:
                throughput.record(tick, begin, end)
            peak_counts = batch[6].sum(-1)
            flops = encoder_flops(peak_counts.sum(), (peak_counts ** 2).sum(), cfg.d_model, cfg.spec_layers)
            row = {"step": step, "owner_visits": seen, "analog_visits": analogs,
                   "prior_bce": float(prior.detach()), "posterior_bce": float(posterior.detach()),
                   "wall_s": time.perf_counter() - started, "step_ms": (time.perf_counter() - started_step) * 1000,
                   "device_ms": begin.elapsed_time(end), "encoder_flops": int(flops)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        tick = time.perf_counter()
    stream.close()
    report = {"format": FORMAT, "config": asdict(cfg), "adduct_vocab": data.vocab, "fit_binding": data.binding,
              "max_scans": args.max_scans, "max_peaks": args.max_peaks, "analog_peaks": args.analog_peaks,
              "steps": budget, "owner_visits": seen, "metrics": rows, "fit_wall_s": time.perf_counter() - started}
    args.out.mkdir(parents=True, exist_ok=True)
    if ema is not None:
        if seen != len(data.owners) * args.passes:
            raise ValueError("fit did not traverse every signed owner once per pass")
        with ema.applied():
            calibration = batches_with_prefetch(data.batches(args.batch_size, 1, calibration=True))
            coef, audit = calibrate(model, calibration, 256, 48)
            calibration.close()
            report["calibration"] = audit
            save_atomic({**report, "model": model.state_dict(), "calibration_coef": coef}, args.out / "ema.pt")
            print(json.dumps({"calibration": audit}), flush=True)
    report["throughput"] = throughput.report(
        seen, len(data.owners), profile=bool(args.profile_steps), completed_v4_epoch=seen >= len(data.owners),
    )
    print(json.dumps({"throughput": report["throughput"]}), flush=True)
    (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-scans", type=int, default=3)
    parser.add_argument("--max-peaks", type=int, default=64)
    parser.add_argument("--analog-peaks", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--profile-steps", type=int, default=0)
    args = parser.parse_args()
    args.out = check_unsealed(args.out)
    use_expandable_segments()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("SpecWorld substructure fitting requires native BF16 under mlq")
    fit(args)


if __name__ == "__main__":
    main()
