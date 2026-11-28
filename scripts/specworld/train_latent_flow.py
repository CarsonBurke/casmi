"""Fit and distill a signed, spectrum-conditioned flow over frozen molecular latents."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from contextlib import closing
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.latent_flow import LatentFlow
from casmi.specworld.trunk import SpecAnalogTrunk
from casmi.training import EMA, param_groups
from scripts.neuralms.train import batches_with_prefetch, encoder_flops
from scripts.specworld.flow_latent_cache import LatentStore
from scripts.specworld.train_stage1 import to_cuda

FORMAT = "casmi-specworld-latent-flow-v1"
SOURCES = ("casmi.specworld.latent_flow", "casmi.specworld.trunk")
SEED = 2603
TEACHER_STEPS = 4
SPECTRUM_FIELDS = tuple(field.name for field in fields(SpecAnalogBatch))


class ConditionedFlow(nn.Module):
    def __init__(self, n_adducts: int):
        super().__init__()
        cfg = SpecWorldConfig()
        self.trunk = SpecAnalogTrunk(cfg, n_adducts=n_adducts)
        self.flow = LatentFlow(spec_dim=cfg.d_model)

    def condition(self, elements, formulas, batch, modes):
        """Mode 0 uses formula, mode 1 adds spectra, mode 2 adds signed analogs."""
        analog_valid = batch.analog_valid & modes[:, None].eq(2) if batch.analog_valid is not None else None
        spec = self.trunk(replace(batch, analog_valid=analog_valid))
        return self.flow.condition(elements, formulas, spec, modes.ne(0))


class FlowObjective(nn.Module):
    def __init__(self, model, teacher=None):
        super().__init__()
        self.model = model
        self.teacher = teacher

    def forward(self, elements, formulas, targets, spectra, modes, noise, times):
        if self.teacher is None:
            condition = self.model.condition(elements, formulas, spectra, modes)
            return self.model.flow.objective(targets, noise, times, condition)
        analog_valid = spectra.analog_valid
        if analog_valid is not None:
            analog_valid = analog_valid & modes[:, None].eq(2)
        with torch.no_grad():
            spec = self.model.trunk(replace(spectra, analog_valid=analog_valid))
            teacher_condition = self.teacher.condition(elements, formulas, spec, modes.ne(0))
            endpoint = self.teacher.integrate(noise, teacher_condition, steps=TEACHER_STEPS)
        condition = self.model.flow.condition(elements, formulas, spec, modes.ne(0))
        return self.model.flow.distill_objective(noise, endpoint, condition)


def _header(data, store):
    sources = receipt.source_digests()
    return {
        "format": FORMAT, "flow_binding": data.binding, "latent_binding": receipt.file_digest(store.receipt_path),
        "vocab": data.vocab, "source": {name: sources[name] for name in SOURCES}, "seed": SEED,
    }


def open_flow_checkpoint(path, data, store):
    path = check_unsealed(path)
    report = json.loads(check_unsealed(path.with_name("train.json")).read_text())
    digest = receipt.file_digest(path)
    if digest != report["outputs"]["flow_checkpoint"]:
        raise ValueError("flow weights differ from their fit receipt")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    expected = _header(data, store)
    if any(payload.get(key) != expected[key] or report.get(key) != expected[key] for key in expected):
        raise ValueError("flow checkpoint changed source, roles, or frozen latents")
    selected = min(report["held"], key=lambda row: row["held_loss"])
    if payload["step"] != selected["step"] or payload["step"] != report["best_step"]:
        raise ValueError("flow checkpoint differs from the registered selection")
    model = ConditionedFlow(len(data.vocab))
    model.load_state_dict(payload["model"])
    return model.cuda().eval(), payload


def _tensors(item, store, rng=None):
    elements, targets = store.collate(item.indices)
    elements, formulas, targets = to_cuda((elements, item.formulas, targets))
    device = targets.device
    modes = torch.randint(0, 3, (len(item.indices),), device=device, generator=rng)
    noise = torch.randn(targets.shape, device=device, generator=rng)
    times = torch.rand((len(item.indices),), device=device, generator=rng)
    return elements.long(), formulas, targets, item.spec_batch(device=device), modes, noise, times


@torch.no_grad()
def _held(model, data, store, batch_size):
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(SEED + 1)
    count = 0
    total = torch.zeros((), device="cuda")
    stream = batches_with_prefetch(data.batches(batch_size, split="selection"))
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        for item in stream:
            total += model(*_tensors(item, store, rng)).float() * len(item.indices)
            count += len(item.indices)
    model.train()
    if model.teacher is not None:
        model.teacher.eval()
        model.model.trunk.eval()
    return float(total) / count


def _matrix_work(tensors, item, data, model):
    elements, _, _, spectra, *_ = tensors
    a, p = elements.shape[1], spectra.peak_mz.shape[1]
    b = elements.shape[0]
    width = model.model.flow.width
    layers = len(model.model.flow.blocks)
    cfg = model.model.trunk.cfg

    def floor(atoms, peaks):
        field = int(encoder_flops(atoms.sum(), (atoms**2).sum(), width, layers))
        trunk = int(encoder_flops(peaks.sum(), (peaks**2).sum(), cfg.d_model, cfg.spec_layers))
        return field + trunk if model.teacher is None else field + (trunk + TEACHER_STEPS * field) // 3

    return {
        "owners": b, "atom_width": a, "peak_width": p,
        "matrix_floor_flops": floor(data.graph_data.atom_counts[item.indices].astype(np.int64),
                                    item.spectra[3].sum(axis=-1)),
        "padded_matmul_flops": floor(np.full(b, a), np.full(b, p)),
    }


def run(args, scope):
    from scripts.specworld.flow_data import FlowData

    torch.manual_seed(SEED)
    data = FlowData()
    store = LatentStore(args.latents, data.graph_data.binding)
    header = _header(data, store)
    model = ConditionedFlow(len(data.vocab)).cuda()
    teacher = None
    if args.teacher is not None:
        pretrained, source = open_flow_checkpoint(args.teacher, data, store)
        if source["distilled"]:
            raise ValueError("distillation requires the original rectified-flow teacher")
        model.load_state_dict(pretrained.state_dict())
        model.trunk.eval().requires_grad_(False)
        teacher = pretrained.flow.requires_grad_(False)
        del pretrained
        header["teacher"] = receipt.file_digest(check_unsealed(args.teacher))
    fit = FlowObjective(model, teacher)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(param_groups(parameters, model, .02), lr=args.lr, fused=True)
    ema = EMA(parameters, .995)
    compiled = torch.compile(fit, dynamic=True, fullgraph=True)
    training = args.mode == "train"
    steps = args.steps if training else args.warm + args.measure
    header |= {
        "batch_size": args.batch_size, "distilled": teacher is not None,
        "objective": "four-step teacher endpoint" if teacher is not None else "masked conditional rectified flow",
        "selection": "minimum fixed held objective", "parameter_state_floor_bytes": 20 * sum(p.numel() for p in parameters),
    }
    print(json.dumps(header), flush=True)
    args.out.mkdir(parents=True)
    checkpoint = args.out / "flow.pt"
    metrics, held = [], []
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    best, meaningful, stale, best_step, visits = float("inf"), float("inf"), 0, 0, 0
    stream = batches_with_prefetch(data.batches(args.batch_size, split="fit"))
    with closing(stream), (args.out / "log.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            wall = time.perf_counter()
            item = next(stream)
            loaded = time.perf_counter()
            batch = _tensors(item, store)
            elements, formulas, target, spectra, modes, noise, times = batch
            spectral_tensors = (getattr(spectra, name) for name in SPECTRUM_FIELDS)
            for tensor in (elements, formulas, target, modes, noise, times, *spectral_tensors):
                if tensor is not None:
                    torch._dynamo.maybe_mark_dynamic(tensor, 0)
            for tensor in (elements, noise, target):
                torch._dynamo.maybe_mark_dynamic(tensor, 1)
            visits += len(item.indices)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1., step / 400)
            optimizer.zero_grad(set_to_none=True)
            measure = not training or step % 200 == 0 or step == steps
            if measure:
                start.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = compiled(*batch)
            torch._assert_async(torch.isfinite(loss), "nonfinite latent flow objective")
            loss.backward()
            optimizer.step()
            ema.update()
            if measure:
                stop.record()
                stop.synchronize()
                row = {"step": step, "wall_ms": (time.perf_counter() - wall) * 1000,
                       "device_ms": start.elapsed_time(stop), "loader_ms": (loaded - wall) * 1000,
                       "loss": float(loss.detach()), **_matrix_work(batch, item, data, fit)}
                if training or step > args.warm:
                    metrics.append(row)
                print(json.dumps(row), file=log, flush=True)
            if training and (step % args.eval_every == 0 or step == steps):
                with ema.applied():
                    score = _held(fit, data, store, args.batch_size)
                    if not np.isfinite(score):
                        raise ValueError("nonfinite held flow objective")
                    if score < best:
                        best, best_step = score, step
                        save_atomic({**header, "step": step, "held_loss": score, "model": to_cpu(model.state_dict())},
                                    checkpoint)
                if score < meaningful * .998:
                    meaningful, stale = score, 0
                else:
                    stale += 1
                row = {"step": step, "held_loss": score, "stale": stale}
                held.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)
                if step >= args.min_steps and stale >= 4:
                    break
    result = {
        **header, "steps": step, "owner_visits": visits, "best_step": best_step, "held": held, "metrics": metrics,
        "plateau_reached": stale >= 4, "wall_s": time.perf_counter() - began,
        "warm_device_ms": statistics.median(row["device_ms"] for row in metrics),
        "warm_wall_ms": statistics.median(row["wall_ms"] for row in metrics),
        "peak_vram_reserved": torch.cuda.max_memory_reserved(), "scope": scope.report(),
    }
    if training:
        result["outputs"] = {"flow_checkpoint": receipt.file_digest(checkpoint)}
    receipt.write(args.out / f"{args.mode}.json", result)
    print(json.dumps({key: result[key] for key in ("steps", "best_step", "warm_device_ms", "warm_wall_ms")}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train"))
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--min-steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=800)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--warm", type=int, default=12)
    parser.add_argument("--measure", type=int, default=20)
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("signed latent flow requires an admitted native BF16 GPU")
    if (min(args.batch_size, args.steps, args.eval_every, args.measure, args.lr) <= 0
            or not 0 < args.min_steps <= args.steps or args.warm < 0):
        parser.error("invalid flow fit budget")
    args.out = check_unsealed(args.out)
    with usage.Scope(whole=True) as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
