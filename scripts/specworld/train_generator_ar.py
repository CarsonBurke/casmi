"""Profile or fit the SpecWorld AR decoder on signed measured V4 owners."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import compiled, use_expandable_segments
from casmi.specworld.data import check_unsealed
from casmi.specworld.generator_ar import AutoregressiveGenerator
from casmi.training import EMA, param_groups
from scripts.specworld.generator_ar_data import GeneratorARData, load_conditioner

FORMAT = "casmi-specworld-ar-v1"
SEED = 260327
WARMUP = 120
LR = 3e-4
PROFILE_STEPS = 32
PLATEAU_REL = .005
PLATEAU_PATIENCE = 3
MIN_EPOCHS = 4


def _kernel_metrics(profiler, trace, count, wall):
    profiler.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    kernels = sorted((e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "kernel")
    if not kernels:
        raise RuntimeError("training profiler captured no CUDA kernels")
    active, last = 0., kernels[0][0]
    for start, end in kernels:
        active += max(0., end - max(start, last))
        last = max(last, end)
    trace.unlink()
    return {"profile_steps": count, "wall_ms": 1000 * wall / count,
            "kernel_active_ms": active / (1000 * count), "gpu_busy_pct": 100 * active / (wall * 1e6)}


def _predict(model, visit, condition):
    return model(visit.tokens, visit.offsets, visit.formulas, *condition)


def _held(data, conditioner, objective, batch_size):
    combined = torch.zeros((), device=data.device)
    targets = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for item in data.batches(batch_size, split="selection"):
            visit = data.visit(*item)
            condition = data.condition(conditioner, visit)
            weight = item[2] - len(visit.owners)
            combined += _predict(objective, visit, condition) * weight
            targets += weight
    return float(combined) / targets


def run(args, scope):
    out = check_unsealed(args.out)
    out.mkdir(parents=True, exist_ok=args.resume)
    data = GeneratorARData(check_unsealed(args.roles))
    conditioner_path = check_unsealed(args.conditioner)
    conditioner = load_conditioner(conditioner_path, data)
    conditioner_proof = {"path": str(conditioner_path), "digest": receipt.file_digest(conditioner_path),
                         "roles": str(check_unsealed(args.roles)),
                         "roles_digest": receipt.file_digest(check_unsealed(args.roles) / "roles.json")}
    decoder = {"input_width": conditioner.cfg.d_model, "analog_width": data.analog_width}
    model = AutoregressiveGenerator(**decoder).cuda()
    objective = compiled(model.objective, variants=12, dynamic=True, fullgraph=True)
    optimizer = torch.optim.AdamW(param_groups(list(model.parameters()), model, .01), lr=LR, fused=True)
    ema = EMA(list(model.parameters()), .995, fused=True)
    report = {"format": FORMAT, "fit_binding": data.binding, "conditioner": conditioner_proof,
              "decoder": decoder, "batch_size": args.batch_size, "validation": [], "profiles": [],
              "plateau_reached": False, "fit_owners": len(data.targets)}
    step, start_epoch, stale, best_loss, plateau_base = 0, 0, 0, float("inf"), float("inf")
    last_path = out / "last.pt"
    best_path = out / "best.pt"
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if any(report[key] != state["report"][key] for key in ("fit_binding", "conditioner", "decoder", "batch_size")):
            raise ValueError("resumed training inputs differ from the signed fit")
        if state["report"]["plateau_reached"]:
            raise ValueError("the fit has already reached the registered plateau")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        report = state["report"]
        step, start_epoch, stale = state["step"], state["epoch"], state["stale"]
        best_loss, plateau_base = state["best_loss"], state["plateau_base"]
        torch.cuda.set_rng_state(state["cuda_rng"])
    torch.cuda.reset_peak_memory_stats()
    records = max(args.max_epochs, start_epoch + 1)

    def step_update(item):
        visit = data.visit(*item)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                condition = data.condition(conditioner, visit, modality_dropout=True)
            loss = _predict(objective, visit, condition)
        torch._assert_async(torch.isfinite(loss), "nonfinite autoregressive training loss")
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update()
        return loss.detach()

    timings = [torch.cuda.Event(enable_timing=True) for _ in range(2 * PROFILE_STEPS)]
    for epoch in range(start_epoch, records):
        steps = data.batches(args.batch_size, split="fit", epoch=epoch)
        cumulative = torch.zeros((), device=data.device)
        tokens = owners = updates = 0
        torch.cuda.synchronize()
        began = time.perf_counter()

        def update(item, cumulative=cumulative):
            nonlocal step, updates, tokens, owners
            step += 1
            updates += 1
            tokens += item[2] - len(item[0])
            owners += len(item[0])
            for group in optimizer.param_groups:
                group["lr"] = LR * min(1., step / WARMUP)
            cumulative.add_(step_update(item) * (item[2] - len(item[0])))

        # Warm the actual signed workload before measuring. In fit mode these
        # updates count toward the full epoch.
        for _ in range(WARMUP):
            update(next(steps))
        torch.cuda.synchronize()
        uninstrumented_start = time.perf_counter()
        for i in range(PROFILE_STEPS):
            timings[2 * i].record()
            update(next(steps))
            timings[2 * i + 1].record()
        torch.cuda.synchronize()
        warm_wall = time.perf_counter() - uninstrumented_start

        # CUPTI measures the union of this process’s kernels independently of other jobs.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=False) as profiler:
            profiled_start = time.perf_counter()
            for _ in range(PROFILE_STEPS):
                update(next(steps))
            torch.cuda.synchronize()
            profiled_wall = time.perf_counter() - profiled_start
        profile = _kernel_metrics(profiler, out / "profile.trace.json", PROFILE_STEPS, profiled_wall)
        profile["ordinary_wall_ms"] = warm_wall * 1000 / PROFILE_STEPS
        profile["cuda_ms"] = statistics.median(timings[i].elapsed_time(timings[i + 1])
                                                for i in range(0, len(timings), 2))
        profile["epoch"] = epoch + 1
        profile["estimated_epoch_s"] = warm_wall / PROFILE_STEPS * int(np.ceil(len(data.targets) / args.batch_size))
        report["profiles"].append(profile)
        print(json.dumps(profile), flush=True)
        if args.profile:
            report["profile_updates"] = updates
            report["epochs_reached"] = owners / len(data.targets)
            break

        for item in steps:
            update(item)
        torch.cuda.synchronize()
        wall = time.perf_counter() - began
        if owners != len(data.targets):
            raise ValueError("epoch did not visit the full eligible signed fit denominator")
        with ema.applied():
            held = _held(data, conditioner, objective, args.batch_size)
            if not np.isfinite(held):
                raise ValueError("held token loss is nonfinite")
            if held < best_loss:
                best_loss = held
                save_atomic({"model": to_cpu(model.state_dict()), "decoder": decoder,
                             "conditioner": conditioner_proof, "fit_binding": data.binding,
                             "max_scans": data.flow.max_scans, "format": FORMAT}, best_path)
        if held <= plateau_base * (1 - PLATEAU_REL):
            stale, plateau_base = 0, held
        else:
            stale += 1
        report["validation"].append({"epoch": epoch + 1, "updates": updates, "total_steps": step,
                                     "owners": owners, "tokens": tokens, "wall_s": wall,
                                     "train_token_nll": float(cumulative) / tokens, "selection_token_nll": held,
                                     "stale_epochs": stale})
        report["plateau_reached"] = stale >= PLATEAU_PATIENCE and epoch + 1 >= MIN_EPOCHS
        report["epochs_reached"] = epoch + 1
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                 "report": report, "step": step, "epoch": epoch + 1, "stale": stale,
                 "plateau_base": plateau_base, "best_loss": best_loss, "cuda_rng": torch.cuda.get_rng_state()}
        save_atomic(to_cpu(state), last_path)
        print(json.dumps(report["validation"][-1]), flush=True)
        if report["plateau_reached"]:
            report["outputs"] = {"generator_checkpoint": receipt.file_digest(best_path)}
            break

    report["cuda_peak_reserved"] = torch.cuda.max_memory_reserved()
    report["scope"] = scope.report()
    receipt.write(out / "train.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--conditioner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.max_epochs) < 1:
        parser.error("positive --batch-size and --max-epochs required")
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("training requires mlq admission")
    use_expandable_segments()
    torch.manual_seed(SEED)
    with usage.Scope() as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
