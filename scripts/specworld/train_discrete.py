"""Fit and read the signed V4 analog-bridged discrete molecular generator."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi import batchbuf, receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.compile_cache import grant
from casmi.cuda_graph import StaticBatch, use_expandable_segments
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA, device_lrs, param_groups
from scripts.neuralms.train import batches_with_prefetch
from scripts.specworld.evaluate_latent_flow import _bind_roles, _gate_panel, _panel_digest
from scripts.specworld.train_graph_autoencoder import OracleGraphData
from scripts.specworld.train_stage1 import to_cuda

FORMAT = "casmi-specworld-discrete-bridge-v3"
TAPE_FORMAT = FORMAT + "-locked-logits"
RESUME_FORMAT = FORMAT + "-resume"
SEED = 2613
DRAWS = 16
STEPS = 3
ARMS = ("formula", "spectrum", "spectrum_substructure", "spectrum_substructure_analog_graph")
MODE_CDF = (.08, .18, .32)
SPECTRUM_FIELDS = tuple(field.name for field in fields(SpecAnalogBatch))
CORE = "casmi.specworld.discrete_generator"


class GraphInputs(NamedTuple):
    elements: torch.Tensor
    formulas: torch.Tensor
    bonds: torch.Tensor | None
    charges: torch.Tensor | None
    valid: torch.Tensor | None
    donor_elements: torch.Tensor
    donor_bonds: torch.Tensor
    donor_charges: torch.Tensor
    donor_hydrogens: torch.Tensor
    donor_to_query: torch.Tensor
    bridge_bonds: torch.Tensor
    bridge_charges: torch.Tensor


def _cast_graph(values):
    return GraphInputs(*(
        None if value is None else (value.bool() if name == "valid" else value.long())
        for name, value in zip(GraphInputs._fields, values, strict=True)
    ))


def _cuda_graph(item):
    arrays = tuple(None if name == "valid" and item.bonds is None else getattr(item, name)
                   for name in GraphInputs._fields)
    tensors = iter(to_cuda(tuple(array for array in arrays if array is not None)))
    return _cast_graph(next(tensors) if array is not None else None for array in arrays)


def _mark_dynamic(graph, spectra, modes):
    for tensor in (*graph, modes, *(getattr(spectra, name) for name in SPECTRUM_FIELDS)):
        if tensor is not None:
            torch._dynamo.maybe_mark_dynamic(tensor, 0)
    for tensor in (graph.elements, graph.bonds, graph.charges, graph.bridge_bonds, graph.bridge_charges):
        torch._dynamo.maybe_mark_dynamic(tensor, 1)
    for tensor in (graph.bonds, graph.bridge_bonds):
        torch._dynamo.maybe_mark_dynamic(tensor, 2)
    for tensor in (graph.donor_elements, graph.donor_bonds, graph.donor_charges,
                   graph.donor_hydrogens, graph.donor_to_query):
        torch._dynamo.maybe_mark_dynamic(tensor, 2)
    torch._dynamo.maybe_mark_dynamic(graph.donor_bonds, 3)
    for tensor in (spectra.peak_mz, spectra.peak_intensity, spectra.peak_scan_id, spectra.peak_valid):
        torch._dynamo.maybe_mark_dynamic(tensor, 1)


def _condition(model, graph, spec, posterior, modes, *, for_fit):
    elements = graph.elements.masked_fill(~graph.valid[:, None], 0) if for_fit else graph.elements
    return model.condition(
        elements, graph.formulas, spec=spec, posterior=posterior,
        donor_elements=graph.donor_elements, donor_bonds=graph.donor_bonds,
        donor_charges=graph.donor_charges, donor_hydrogens=graph.donor_hydrogens,
        donor_to_query=graph.donor_to_query, bridge_bonds=graph.bridge_bonds,
        bridge_charges=graph.bridge_charges,
        spectrum_valid=modes.gt(0), posterior_valid=modes.ge(2), analog_valid=modes.eq(3),
    )


class DiscreteObjective(nn.Module):
    def __init__(self, model, posterior):
        super().__init__()
        self.model = model
        self.posterior = posterior

    def forward(self, graph, spectra, modes):
        with torch.no_grad():
            spec, probability = self.posterior(spectra, graph.formulas, with_analog=True)
        condition = _condition(self.model, graph, spec, probability, modes, for_fit=True)
        return self.model.objective(graph.bonds, graph.charges, condition)


def _header(data, posterior_path):
    from scripts.specworld import discrete_data, discrete_posterior, flow_data
    from scripts.specworld.discrete_posterior import FIT_RECEIPT, WEIGHTS

    sources = receipt.source_digests()
    return {
        "format": FORMAT, "snapshot": data.binding, "kekule_labels": data.kekule_binding,
        "posterior_checkpoint": receipt.file_digest(posterior_path / WEIGHTS),
        "posterior_receipt": receipt.file_digest(posterior_path / FIT_RECEIPT),
        "source": {key: sources[key] for key in (CORE, "casmi.specworld.trunk", "casmi.specworld.substructure")} | {
            module.__name__: receipt.file_digest(Path(module.__file__))
            for module in (discrete_data, discrete_posterior, flow_data)
        },
        "seed": SEED,
        "draws": DRAWS, "field_steps": STEPS, "training_mode_cdf": list(MODE_CDF),
    }


def _open_inputs(args):
    from casmi.specworld.discrete_generator import DiscretePairformer
    from scripts.specworld.discrete_data import DiscreteData
    from scripts.specworld.discrete_posterior import open_posterior

    data = DiscreteData(check_unsealed(args.kekule))
    path = check_unsealed(args.posterior)
    posterior = open_posterior(path, data.flow).cuda().eval().requires_grad_(False)
    return data, DiscretePairformer().cuda(), posterior, _header(data, path)


def _load_checkpoint(path, model, header):
    path = check_unsealed(path)
    summary_path = check_unsealed(path.with_name("train.json"))
    summary = json.loads(summary_path.read_text())
    digest = receipt.file_digest(path)
    if digest != summary["outputs"]["generator_checkpoint"]:
        raise ValueError("discrete checkpoint differs from the registered fit")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if any(checkpoint.get(key) != expected or summary.get(key) != expected for key, expected in header.items()):
        raise ValueError("discrete checkpoint changed source, posterior or V4 roles")
    best = min(summary["held"], key=lambda row: row["held_loss"])
    if checkpoint["step"] != summary["best_step"] or checkpoint["step"] != best["step"]:
        raise ValueError("checkpoint changed the registered held selection")
    model.load_state_dict(checkpoint["model"])
    return {"generator_checkpoint": digest, "generator_train_receipt": receipt.file_digest(summary_path)}


def _modes(n, device):
    draw = torch.rand(n, device=device)
    return sum((draw >= boundary).long() for boundary in MODE_CDF)


@torch.no_grad()
def _held(objective, data, batch_size):
    objective.eval()
    # Same held key order, modes and corruption on each checkpoint look.
    score = torch.zeros((), device="cuda")
    count = 0
    stream = batches_with_prefetch(data.batches(batch_size, split="selection"))
    with closing(stream), torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.autocast(
        "cuda", dtype=torch.bfloat16
    ):
        torch.manual_seed(SEED + 1)
        for item in stream:
            graph, spec = _cuda_graph(item), item.spec_batch()
            modes = _modes(len(item.indices), graph.elements.device)
            count += len(item.indices)
            score += objective(graph, spec, modes).float() * len(item.indices)
    objective.train()
    objective.posterior.eval()
    if not count:
        raise ValueError("empty held checkpoint-selection roster")
    return float(score) / count, count


def _dose(item, counts, model, trunk):
    b, a = item.elements.shape
    peak_counts = item.spectra[3].sum(axis=1)
    width, pair, rank = model.width, model.pair_width, model.triangle_rank
    depth, heads = len(model.blocks), model.blocks[0].heads
    # Matmuls only. The training count includes forward and two gradient matmuls.
    atom_linear = 12 * width**2 + 2 * width * pair
    pair_linear = pair * (heads + 5 * rank + 5 * pair)
    spectral_width = trunk.cfg.d_model
    spectrum_layers = len(trunk.blocks)

    def flops(atoms, peaks):
        pair_net = 6 * depth * np.sum(
            atom_linear * atoms + (pair_linear + 2 * width) * atoms**2 + rank * atoms**3
        )
        spectrum = 2 * spectrum_layers * np.sum(12 * spectral_width**2 * peaks + 2 * spectral_width * peaks**2)
        bit_head = 4 * b * spectral_width * (spectral_width + trunk.bit_predictor[-1].out_features)
        return int(pair_net + spectrum + bit_head)

    return {
        "owners": b, "atom_width": a, "atom_tokens": int(counts.sum()), "peak_tokens": int(peak_counts.sum()),
        "real_pairs": int((counts**2).sum()), "padded_pairs": b * a**2,
        "real_triangle_positions": int((counts**3).sum()), "padded_triangle_positions": b * a**3,
        "valid_targets": int(item.valid.sum()),
        "unpadded_gradient_matmul_flops_floor": flops(counts, peak_counts),
        "padded_gradient_matmul_flops_floor": flops(np.full(b, a), np.full(b, item.spectra[3].shape[1])),
    }


def _compile_blocks(model):
    for block in model.blocks:
        block.forward = torch.compile(block.forward, dynamic=True, fullgraph=True)


def _packed_arrays(item):
    values = {name: getattr(item, name) for name in GraphInputs._fields}
    values |= {f"spec_{name}": array for name, array in zip(SPECTRUM_FIELDS[:12], item.spectra, strict=True)}
    values["spec_analog_adduct"] = item.analog_adduct
    return values


def _batch_geometry(item):
    b, atoms = item.elements.shape
    return b, atoms, item.spectra[0].shape[1], item.donor_elements.shape[-1]


# The single B64 capture admitted by the paired profile. Every other shape uses
# the dynamic compiled-block path, including all short final batches.
REPLAY_GEOMETRY = (64, 24, 144, 32)


class ReplayShape:
    def __init__(self, arrays):
        specs = {name: (array.dtype if array.dtype in batchbuf.TORCH_DTYPES else np.int64, array.shape)
                 for name, array in arrays.items()}
        self.geometry, self.nbytes = batchbuf.layout(specs)

    def layout(self):
        return self.geometry, self.nbytes

    def views(self, buf):
        views = batchbuf.views(buf, self.geometry)
        return GraphInputs(*(views[name] for name in GraphInputs._fields)), SpecAnalogBatch(
            **{name.removeprefix("spec_"): values for name, values in views.items() if name.startswith("spec_")}
        )

    def pack(self, arrays):
        buf = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=True)
        for name, view in batchbuf.views(buf.numpy(), self.geometry).items():
            np.copyto(view, arrays[name])
        return buf


def _static_step(shape, objective, optimizer, ema, device):
    def loss(views):
        graph, spectra = views
        graph = _cast_graph(graph)
        value = objective(graph, spectra, _modes(len(graph.valid), device))
        return value, value.detach()

    static = StaticBatch(shape, device)
    return BucketStep(static, loss, optimizer, torch.zeros((), device=device), clip=None, ema=ema)


def profile_replay(args, scope):
    """Compare ordinary updates and CUDA replay on a common physical fit bucket."""
    torch.manual_seed(SEED)
    data, model, posterior, header = _open_inputs(args)
    _compile_blocks(model)
    objective = DiscreteObjective(model, posterior)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups(parameters, model, .02), lr=args.lr, fused=True, capturable=True)
    device_lrs([optimizer])
    ema = EMA(parameters, .995, fused=True)
    candidates = {}
    start_collation = time.perf_counter()
    with closing(data.batches(args.batch_size, split="fit")) as stream:
        for _ in range(24):
            item = next(stream)
            if len(item.indices) == args.batch_size:
                arrays = _packed_arrays(item)
                candidates.setdefault(tuple(array.shape for array in arrays.values()), []).append(item)
    collation_ms = 1000 * (time.perf_counter() - start_collation) / 24
    selected = max(candidates.values(), key=len)
    shape = ReplayShape(_packed_arrays(selected[0]))
    started_pack = time.perf_counter()
    buffers = [shape.pack(_packed_arrays(item)) for item in selected]
    pack_ms = 1000 * (time.perf_counter() - started_pack) / len(selected)
    device = parameters[0].device
    step = _static_step(shape, objective, optimizer, ema, device)

    def ordinary(i):
        item = selected[i % len(selected)]
        graph, spectra = _cuda_graph(item), item.spec_batch()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            value = objective(graph, spectra, _modes(len(graph.valid), device))
        torch._assert_async(torch.isfinite(value), "nonfinite ordinary update")
        value.backward()
        optimizer.step()
        ema.update()

    def replay(i):
        step(buffers[i % len(buffers)])

    torch.cuda.reset_peak_memory_stats()
    for at in range(3):
        ordinary(at)
    for at in range(4):
        replay(at)
    if step.graph is None:
        raise RuntimeError("the replay window never captured the update")
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    windows = []
    with FitThroughput() as throughput:
        for arm, run in (("ordinary", ordinary), ("replay", replay), ("replay", replay), ("ordinary", ordinary)):
            torch.cuda.synchronize()
            n = len(throughput.busy)
            wall = time.perf_counter()
            begin.record()
            for at in range(args.measure):
                run(at)
            end.record()
            end.synchronize()
            windows.append({"arm": arm, "updates": args.measure,
                            "wall_ms": 1000 * (time.perf_counter() - wall) / args.measure,
                            "cuda_span_ms": begin.elapsed_time(end) / args.measure,
                            "gpu_busy_samples": list(throughput.busy[n:])})
    receipt.write(args.out / "replay-profile.json", {
        **header, "shape": {name: dimensions for name, (_, dimensions, _) in shape.geometry.items()},
        "fixed_bytes": shape.nbytes, "signed_b64_shape_occurrences": len(selected), "survey_batches": 24,
        "survey_collation_wall_ms": collation_ms, "extra_host_pack_ms": pack_ms, "windows": windows,
        "peak_vram_reserved": torch.cuda.max_memory_reserved(), "scope": scope.report(),
    })
    print(json.dumps({"windows": windows, "extra_host_pack_ms": pack_ms}), flush=True)


def _resume_recipe(header):
    schedule = {name: value for name, value in header["fit_budget"].items() if name != "maximum_updates"}
    return header | {"fit_budget": schedule}


def _restore_fit(path, header, model, optimizer, ema):
    path = check_unsealed(path)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    digest = receipt.file_digest(path)
    proof = check_unsealed(path.with_name("train.json"))
    if proof.exists() and json.loads(proof.read_text())["outputs"]["generator_resume"] != digest:
        raise ValueError("resume state differs from its completed fit receipt")
    if (payload["format"] != RESUME_FORMAT or payload["recipe"] != _resume_recipe(header)
            or not 0 < payload["step"] < header["fit_budget"]["maximum_updates"]):
        raise ValueError("resume requires the same signed roles, source and optimization with a larger update cap")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    ema.load_state_dict({"avg": [tensor.to(ema.params[0].device) for tensor in payload["ema"]["avg"]],
                         "n": payload["ema"]["n"]})
    torch.random.set_rng_state(payload["cpu_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"])
    return payload, digest


def fit(args, scope):
    torch.manual_seed(SEED)
    data, model, posterior, header = _open_inputs(args)
    objective = DiscreteObjective(model, posterior)
    if args.compile_scope == "full":
        compiled = torch.compile(objective, dynamic=True, fullgraph=True)
    else:
        _compile_blocks(model)
        compiled = objective
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups(parameters, model, .02), lr=args.lr, fused=True,
                                  capturable=args.replay_common)
    if args.replay_common:
        device_lrs([optimizer])
    ema = EMA(parameters, .995, fused=True)
    training = args.mode == "train"
    steps = args.steps if training else args.warm + args.measure
    metrics, held = [], []
    best_checkpoint = None
    best, meaningful, stale, best_step, visits, valid_visits = float("inf"), float("inf"), 0, 0, 0, 0
    roster = len(data.flow._population("fit"))
    header |= {
        "batch_size": args.batch_size, "gradient_roster_owners": roster,
        "parameter_state_floor_bytes": 20 * sum(parameter.numel() for parameter in parameters),
        "selection": "minimum fixed held denoising objective",
        "fit_budget": {"maximum_updates": args.steps, "minimum_updates": args.min_steps, "held_every": args.eval_every,
                       "relative_plateau_delta": .002, "plateau_looks": 4, "learning_rate": args.lr,
                       "compile_scope": args.compile_scope,
                       "replay_geometry": list(REPLAY_GEOMETRY) if args.replay_common else None},
    }
    print(json.dumps(header), flush=True)
    checkpoint_path = args.out / "discrete.pt"
    resume_path = args.out / "last.pt"
    resume_digest = None
    start_step, prior_visits = 0, 0
    if args.resume is not None:
        restored, resume_digest = _restore_fit(args.resume, header, model, optimizer, ema)
        if args.replay_common:
            device_lrs([optimizer])
        start_step = restored["step"]
        visits = prior_visits = restored["owner_visits"]
        valid_visits, held = restored["valid_target_visits"], restored["held"]
        meaningful, stale = restored["meaningful_held_loss"], restored["stale"]
        best_checkpoint = restored["best_checkpoint"] | {"fit_budget": header["fit_budget"]}
        best, best_step = best_checkpoint["held_loss"], best_checkpoint["step"]
        save_atomic(best_checkpoint, checkpoint_path)
        del restored
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    device = parameters[0].device
    shape, replay_step = None, None
    geometry_counts = {}
    total_pack_bytes, total_pack_ms = 0, 0.
    stream = batches_with_prefetch(data.batches(args.batch_size, split="fit", skip_batches=start_step))
    with closing(stream), (args.out / "log.jsonl").open("w") as log, FitThroughput() as throughput:
        for step in range(start_step + 1, steps + 1):
            wall = time.perf_counter()
            item = next(stream)
            loaded = time.perf_counter()
            geometry = _batch_geometry(item)
            stats = geometry_counts.setdefault(geometry, {"batches": 0, "packed_batches": 0, "replayed_batches": 0})
            stats["batches"] += 1
            packed = None
            pack_ms = 0.
            if args.replay_common and geometry == REPLAY_GEOMETRY:
                arrays = _packed_arrays(item)
                pack_start = time.perf_counter()
                if shape is None:
                    shape = ReplayShape(arrays)
                    replay_step = _static_step(shape, objective, optimizer, ema, device)
                packed = shape.pack(arrays)
                pack_ms = 1000 * (time.perf_counter() - pack_start)
                total_pack_bytes += packed.numel()
                total_pack_ms += pack_ms
                stats["packed_batches"] += 1
            else:
                graph, spectra = _cuda_graph(item), item.spec_batch()
                modes = _modes(len(item.indices), device)
                if args.compile_scope == "full":
                    _mark_dynamic(graph, spectra, modes)
            visits += len(item.indices)
            valid_visits += int(item.valid.sum())
            for group in optimizer.param_groups:
                lr = args.lr * min(1., step / 400)
                if args.replay_common:
                    group["lr"].fill_(lr)
                else:
                    group["lr"] = lr
            measured = not training or step % 200 == 0 or step == steps
            if measured:
                start.record()
            replayed = False
            if packed is not None:
                replay_step(packed)
                loss = replay_step.metrics
                replayed = replay_step.graph is not None
                stats["replayed_batches"] += int(replayed)
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = compiled(graph, spectra, modes)
                torch._assert_async(torch.isfinite(loss), "nonfinite discrete bridge loss")
                loss.backward()
                optimizer.step()
                ema.update()
            if measured:
                end.record()
                end.synchronize()
                row = {"step": step, "wall_ms": (time.perf_counter() - wall) * 1000,
                       "loader_wait_ms": (loaded - wall) * 1000,
                       "host_pack_ms": pack_ms, "replayed": replayed,
                       "device_ms": start.elapsed_time(end), "loss": float(loss.detach()),
                       **_dose(item, data.graph_data.atom_counts[item.indices].astype(np.int64), model, posterior)}
                graph_count = torch._dynamo.utils.counters["stats"]["unique_graphs"] + int(
                    replay_step is not None and replay_step.graph is not None
                )
                row["compiled_graphs"] = graph_count
                throughput.record(step, start, end, warmup=start_step + args.warm, graphs=graph_count)
                if training or step > args.warm:
                    metrics.append(row)
                elif step == args.warm:
                    throughput.busy.clear()
                print(json.dumps(row), file=log, flush=True)
            del loss
            if training and (step == steps or step % args.eval_every == 0):
                with ema.applied():
                    score, count = _held(objective, data, args.batch_size)
                    if not np.isfinite(score):
                        raise ValueError("nonfinite held bridge score")
                    if score < best:
                        best, best_step = score, step
                        best_checkpoint = {**header, "step": step, "held_loss": score,
                                           "model": to_cpu(model.state_dict())}
                        save_atomic(best_checkpoint, checkpoint_path)
                if score < meaningful * .998:
                    meaningful, stale = score, 0
                else:
                    stale += 1
                row = {"step": step, "held_loss": score, "owners": count, "stale": stale}
                held.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)
                save_atomic({
                    "format": RESUME_FORMAT, "recipe": _resume_recipe(header), "step": step,
                    "owner_visits": visits, "valid_target_visits": valid_visits, "held": held,
                    "meaningful_held_loss": meaningful, "stale": stale, "best_checkpoint": best_checkpoint,
                    "model": to_cpu(model.state_dict()), "optimizer": to_cpu(optimizer.state_dict()),
                    "ema": to_cpu(ema.state_dict()), "cpu_rng": torch.random.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                }, resume_path)
                if step >= args.min_steps and stale >= 4:
                    break
    if not metrics:
        raise ValueError("no measured bridge updates")
    elapsed = time.perf_counter() - began
    segment_visits, segment_steps = visits - prior_visits, step - start_step
    throughput_metrics = throughput.report(segment_visits, roster, profile=not training)
    warm_wall = throughput_metrics["warm_wall_ms"]
    warm_epoch_seconds = None if warm_wall is None else warm_wall / 1000 * roster * segment_steps / segment_visits
    busy = throughput_metrics["gpu_busy_pct"]
    result = {
        **header, "steps": step, "owner_visits": visits, "valid_target_visits": valid_visits,
        "owner_passes": visits / roster, "best_step": best_step, "held": held, "metrics": metrics,
        "resume_step": start_step, "resume_input": resume_digest, "segment_owner_visits": segment_visits,
        "fit_driver": receipt.file_digest(Path(__file__)),
        "wall_s": elapsed, "mean_fit_wall_ms": 1000 * elapsed / segment_steps,
        "projected_wall_seconds_per_owner_pass": elapsed / (segment_visits / roster),
        "warm_device_ms": throughput_metrics["warm_cuda_ms"],
        "warm_wall_ms": warm_wall,
        "warm_loader_wait_ms": statistics.median(row["loader_wait_ms"] for row in metrics),
        "warm_projected_wall_seconds_per_owner_pass": warm_epoch_seconds,
        "gpu_busy_pct": busy, "gpu_busy_samples": throughput_metrics["gpu_busy_samples"],
        "warm_timing_intervals": throughput_metrics["warm_timing_intervals"],
        "total_pinned_pack_bytes": total_pack_bytes, "total_host_pack_ms": total_pack_ms,
        "geometry_counts": [{"geometry": geometry, **counts} for geometry, counts in sorted(geometry_counts.items())],
        "warm_throughput_target_met": (
            busy is not None and busy >= 70 and warm_epoch_seconds is not None and warm_epoch_seconds <= 720
        ),
        "peak_vram_reserved": torch.cuda.max_memory_reserved(), "scope": scope.report(),
        "plateau_reached": stale >= 4,
    }
    if training:
        result["outputs"] = {"generator_checkpoint": receipt.file_digest(checkpoint_path),
                             "generator_resume": receipt.file_digest(resume_path)}
    receipt.write(args.out / f"{args.mode}.json", result)
    print(json.dumps({key: result[key] for key in ("steps", "best_step", "warm_device_ms", "warm_wall_ms",
                                                   "owner_passes", "warm_projected_wall_seconds_per_owner_pass",
                                                   "gpu_busy_pct", "gpu_busy_samples")}),
          flush=True)


def _tape_len(n):
    return 5 * n + 4 * n * n


def _write_draws(tape, offset, charges, bonds, atom_counts):
    for q, n in enumerate(atom_counts):
        for draw in range(DRAWS):
            for part in (charges[q, draw, :n], bonds[q, draw, :n, :n]):
                size = part.size
                tape[offset:offset + size] = part.reshape(-1)
                offset += size


def _timed_collation(batches):
    while True:
        start = time.perf_counter()
        item = next(batches, None)
        if item is None:
            return
        yield item, 1000 * (time.perf_counter() - start)


@torch.inference_mode()
def decode(args, scope):
    data, model, posterior, header = _open_inputs(args)
    inputs = _load_checkpoint(args.checkpoint, model, header)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model.eval()
    if args.compile_scope == "full":
        model.forward = torch.compile(model.forward, dynamic=True, fullgraph=True)
    else:
        _compile_blocks(model)
    panel, gate_inputs = _gate_panel(args.gate, data.graph_data)
    positions = _bind_roles(panel, data.graph_data)
    panel_digest = _panel_digest(panel)
    panels = {row["owner"]: row for row in panel.iter_rows(named=True)}
    extent = sum(map(_tape_len, panel["heavy_atoms"])) * DRAWS
    files = {arm: args.out / f"{arm}.npy" for arm in ARMS}
    tapes = {arm: np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(extent,))
             for arm, path in files.items()}
    owners = data.graph_data.source.members["mol_id"].to_numpy()
    roles, timing = [], []
    cursor = 0
    warm = set()
    kwargs = {"split": "locked", "owner_indices": positions, "include_targets": False}
    with closing(data.batches(args.batch_size, **kwargs)) as warm_data:
        next(warm_data)
    stream = data.batches(args.batch_size, **kwargs)
    with closing(stream), torch.autocast("cuda", dtype=dtype):
        for batch_id, (item, collation_ms) in enumerate(_timed_collation(stream)):
            if not len(item.indices):
                raise ValueError("empty locked bridge batch")
            input_start = time.perf_counter()
            graph, spectra = _cuda_graph(item), item.spec_batch()
            torch.cuda.synchronize()
            upload_ms = (time.perf_counter() - input_start) * 1000
            start = time.perf_counter()
            spec, probability = posterior(spectra, graph.formulas, with_analog=True)
            torch.cuda.synchronize()
            evidence_ms = (time.perf_counter() - start) * 1000
            counts = np.count_nonzero(item.elements, axis=1)
            seed = SEED + batch_id
            shape = tuple(tensor.shape for tensor in graph if tensor is not None)
            costs = {}
            for mode, arm in enumerate(ARMS):
                modes = torch.full((len(counts),), mode, device=graph.elements.device)
                if shape not in warm:
                    condition = _condition(model, graph, spec, probability, modes, for_fit=False)
                    model.sample(condition, draws=DRAWS, steps=STEPS,
                                 generator=torch.Generator(device="cuda").manual_seed(seed))
                    torch.cuda.synchronize()
                    warm.add(shape)
                start = time.perf_counter()
                condition = _condition(model, graph, spec, probability, modes, for_fit=False)
                charges, bonds = model.sample(condition, draws=DRAWS, steps=STEPS,
                                               generator=torch.Generator(device="cuda").manual_seed(seed))
                charges, bonds = (tensor.float().cpu().numpy() for tensor in (charges, bonds))
                costs[arm] = (time.perf_counter() - start) * 1000 + upload_ms + (evidence_ms if mode else 0.)
                _write_draws(tapes[arm], cursor * DRAWS, charges, bonds, counts)
            for q, idx in enumerate(item.indices):
                n = int(counts[q])
                owner = int(owners[idx])
                next_role = panels.pop(owner)
                roles.append(next_role | {
                    "offset": cursor, "batch": batch_id, "atoms": item.elements[q, :n].tolist(),
                    "formula": item.formulas[q].tolist(), "donors": int(item.donor_elements[q].any(-1).sum()),
                    "query_scans": item.query_scans[q].tolist(),
                    "donor_scans": item.donor_scans[q].tolist(),
                    "target_supported": bool(item.valid[q]),
                })
                cursor += _tape_len(n)
            timing.append({"batch": batch_id, "owners": len(counts), "neural_ms": costs,
                           "frozen_evidence_ms": evidence_ms, "upload_ms": upload_ms, "collation_ms": collation_ms})
    if panels or cursor * DRAWS != extent:
        raise ValueError("bridge decode did not cover every locked query and draw")
    for tape in tapes.values():
        tape.flush()
    role_path = args.out / "roles.parquet"
    pl.DataFrame(roles).write_parquet(role_path)
    manifest = {
        "format": TAPE_FORMAT, "recipe": header, "graph_binding": data.graph_data.binding,
        "panel_digest": panel_digest, "inputs": inputs | gate_inputs, "seed": SEED,
        "steps": STEPS, "draws": DRAWS, "timing": timing, "gpu": torch.cuda.get_device_name(),
        "compile_scope": args.compile_scope, "amp_dtype": str(dtype),
        "outputs": {"roles": receipt.file_digest(role_path),
                    **{arm: receipt.file_digest(path) for arm, path in files.items()}},
        "scope": scope.report(),
    }
    receipt.write(args.out / "decode.json", manifest)
    print(json.dumps({"owners": len(roles), "steps": STEPS, "draws": DRAWS}), flush=True)


_WORKER = {}


def _worker_init(paths):
    from rdkit import rdBase

    from casmi.chem import ELEMENT_INDEX, ELEMENTS
    from casmi.specworld.discrete_projection import discrete_graph_readout

    _WORKER.update(tapes={arm: np.load(path, mmap_mode="r", allow_pickle=False) for arm, path in paths.items()},
                   quiet=rdBase.BlockLogs())
    # Reuse the readonly mmap signatures in each worker before measuring any draw.
    charge = np.zeros((2, 5), np.float32)
    bond = np.zeros((2, 2, 4), np.float32)
    charge.setflags(write=False)
    bond.setflags(write=False)
    formula = [0] * len(ELEMENTS)
    formula[ELEMENT_INDEX["C"]], formula[ELEMENT_INDEX["H"]] = 2, 6
    warmup = discrete_graph_readout((6, 6), formula, charge, bond)
    if warmup.status != "projected":
        raise RuntimeError("chemistry worker could not initialize its raw and projected kernels")


def _project(role):
    from casmi.specworld.discrete_projection import discrete_graph_readout

    atoms, formula = tuple(role["atoms"]), tuple(role["formula"])
    n = len(atoms)
    start, width, pair_at = role["offset"] * DRAWS, _tape_len(n), n * 5
    records = {}
    for arm, tape in _WORKER["tapes"].items():
        entries = tape[start:start + width * DRAWS].reshape(DRAWS, width)
        rows = []
        for logits in entries:
            candidate = discrete_graph_readout(atoms, formula, logits[:pair_at].reshape(n, 5),
                                               logits[pair_at:].reshape(n, n, 4))
            rows.append((candidate.raw, candidate.projected, candidate.status,
                         candidate.raw_status, candidate.projection_failure,
                         float(candidate.raw_ms), float(candidate.projection_ms)))
        records[arm] = rows
    return role["owner"], records, usage.process()


def _verify_bundle(args):
    graph = OracleGraphData()
    panel, sources = _gate_panel(args.gate, graph)
    tape = check_unsealed(args.tape)
    manifest_path = check_unsealed(tape / "decode.json")
    manifest = json.loads(manifest_path.read_text())
    if (manifest["format"] != TAPE_FORMAT or manifest["panel_digest"] != _panel_digest(panel)
            or manifest["graph_binding"] != graph.binding
            or manifest["draws"] != DRAWS or manifest["steps"] != STEPS
            or any(manifest["inputs"].get(key) != value for key, value in sources.items())):
        raise ValueError("bridge decode bundle changed the signed development dose")
    files = {arm: check_unsealed(tape / f"{arm}.npy") for arm in ARMS}
    roles_path = check_unsealed(tape / "roles.parquet")
    for name, path in (("roles", roles_path), *files.items()):
        if receipt.file_digest(path) != manifest["outputs"][name]:
            raise ValueError(f"bridge decode artifact changed: {name}")
    roles = pl.read_parquet(roles_path).sort("offset")
    if not roles.select(panel.columns).cast(panel.schema).sort("owner").equals(panel):
        raise ValueError("decoded owners differ from the registered panel")
    indices = _bind_roles(roles, graph)
    extent = 0
    for row, idx in zip(roles.iter_rows(named=True), indices, strict=True):
        n = row["heavy_atoms"]
        if (row["offset"] != extent or len(row["atoms"]) != n
                or row["formula"] != graph.counts[idx].tolist()):
            raise ValueError("decoded query metadata changed its atom slots or formula")
        extent += _tape_len(n)
    for path in files.values():
        tape_values = np.load(path, mmap_mode="r", allow_pickle=False)
        if tape_values.dtype != np.float32 or tape_values.shape != (extent * DRAWS,):
            raise ValueError("bridge decode tape has the wrong compact extent")
    return manifest, receipt.file_digest(manifest_path), panel, roles, files


def _summarize(query):
    owners = query.height
    if not owners:
        return {"owners": 0, "attempted_draws": 0}
    return {
        "owners": owners, "attempted_draws": owners * DRAWS,
        "raw_exact": int(query["raw_hit"].sum()), "projected_exact": int(query["projected_hit"].sum()),
        "raw_valid_fraction": float(query["raw_valid"].sum() / (owners * DRAWS)),
        "projected_valid_fraction": float(query["projected_valid"].sum() / (owners * DRAWS)),
        "raw_mean_unique": float(query["raw_unique"].mean()),
        "projected_mean_unique": float(query["projected_unique"].mean()),
        "raw_connected_fraction": float(query["raw_connected"].sum() / (owners * DRAWS)),
        "neural_ms": float(query["neural_ms"].mean()),
        "collation_ms": float(query["collation_ms"].mean()),
        "raw_certification_ms": float(query["raw_certification_ms"].mean()),
        "incremental_projection_ms": float(query["incremental_projection_ms"].mean()),
        "raw_ms": float(query["raw_full_ms"].mean()), "projected_ms": float(query["projected_full_ms"].mean()),
        "raw_p95_ms": float(query["raw_full_ms"].quantile(.95)),
        "projected_p95_ms": float(query["projected_full_ms"].quantile(.95)),
    }


def _paired(query, begin, end):
    baseline = query.filter(pl.col("arm") == begin)
    variant = query.filter(pl.col("arm") == end)
    if not baseline["owner"].equals(variant["owner"]):
        raise ValueError("unpaired locked development rows")
    output = {"owners": baseline.height}
    for name in ("raw", "projected"):
        a, b = baseline[f"{name}_hit"].to_numpy(), variant[f"{name}_hit"].to_numpy()
        output[name] = {"rescued": int((b & ~a).sum()), "lost": int((a & ~b).sum())}
    return output


def evaluate(args, scope):
    from casmi.specworld import discrete_projection, graph_projection

    manifest, digest, panel, roles, files = _verify_bundle(args)
    role_map = {row["owner"]: row for row in roles.iter_rows(named=True)}
    timings = manifest["timing"]
    counts = roles.group_by("batch").len().sort("batch")
    if (counts.height != len(timings)
            or any(row["batch"] != i or row["owners"] != count[1] or set(row["neural_ms"]) != set(ARMS)
                   for i, (row, count) in enumerate(zip(timings, counts.iter_rows(), strict=True)))):
        raise ValueError("neural timing batches do not cover the frozen row mapping")
    per_owner, all_draws = [], []
    workers = min(args.workers, grant())
    worker_stats = usage.Workers()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver"),
                             initializer=_worker_init, initargs=(files,)) as executor:
        for owner, result, process in executor.map(_project, role_map.values()):
            worker_stats.add(process)
            role = role_map[owner]
            batch = timings[role["batch"]]
            for arm, draws in result.items():
                raw_graphs, projected_graphs, status, raw_status, failure, raw_ms, projection_ms = zip(
                    *draws, strict=True
                )
                raw = tuple(candidate[2] for candidate in raw_graphs)
                projected = tuple(candidate[2] for candidate in projected_graphs)
                raw_unique, projected_unique = set(raw) - {""}, set(projected) - {""}
                neural_ms = batch["neural_ms"][arm] / batch["owners"]
                collation_ms = batch["collation_ms"] / batch["owners"]
                raw_certification_ms, incremental_projection_ms = sum(raw_ms), sum(projection_ms)
                raw_full_ms = collation_ms + neural_ms + raw_certification_ms
                per_owner.append({
                    **{name: role[name] for name in panel.columns if name != "key"},
                    "arm": arm, "donors": role["donors"], "target_supported": role["target_supported"],
                    "raw_hit": role["key"] in raw_unique, "projected_hit": role["key"] in projected_unique,
                    "raw_valid": sum(bool(key) for key in raw), "projected_valid": sum(bool(key) for key in projected),
                    "raw_connected": sum(state in ("valid", "chemistry_failed") for state in raw_status),
                    "raw_unique": len(raw_unique), "projected_unique": len(projected_unique), "neural_ms": neural_ms,
                    "collation_ms": collation_ms, "raw_certification_ms": raw_certification_ms,
                    "incremental_projection_ms": incremental_projection_ms, "raw_full_ms": raw_full_ms,
                    "projected_full_ms": raw_full_ms + incremental_projection_ms,
                })
                all_draws.extend({
                    "owner": owner, "arm": arm, "draw": i, "raw_smiles": a[0], "raw_ik14": a[1], "raw_key": a[2],
                    "projected_smiles": b[0], "projected_ik14": b[1], "projected_key": b[2],
                    "status": state, "raw_status": raw_state, "projection_failure": why,
                    "raw_ms": before, "projection_ms": after,
                } for i, (a, b, state, raw_state, why, before, after) in enumerate(
                    zip(raw_graphs, projected_graphs, status, raw_status, failure, raw_ms, projection_ms, strict=True)
                ))
    query = pl.DataFrame(per_owner).sort("arm", "owner")
    draws = pl.DataFrame(all_draws).sort("arm", "owner", "draw")
    if query.height != len(role_map) * len(ARMS) or draws.height != query.height * DRAWS:
        raise ValueError("missing chemistry rows on the signed locked panel")
    summary = {arm: _summarize(query.filter(pl.col("arm") == arm)) for arm in ARMS}
    covered = query.filter(pl.col("donors") > 0)
    paired = {f"{begin}_to_{end}": _paired(query, begin, end)
              for begin, end in zip(ARMS[:-1], ARMS[1:], strict=True)}
    files_out = {"queries": args.out / "queries.parquet", "draws": args.out / "draws.parquet"}
    query.write_parquet(files_out["queries"])
    draws.write_parquet(files_out["draws"])
    report = {
        "format": FORMAT + "-locked-report", "inputs": manifest["inputs"] | {"decode_receipt": digest},
        "outputs": {name: receipt.file_digest(path) for name, path in files_out.items()},
        "panel_digest": manifest["panel_digest"], "steps": STEPS, "draws": DRAWS,
        "inference_compile_scope": manifest["compile_scope"],
        "inference_gpu": manifest["gpu"], "inference_amp_dtype": manifest["amp_dtype"],
        "results": summary, "paired": paired, "scope": scope.report(), "workers": worker_stats.report(),
        "chemistry_statuses": draws.group_by("arm", "raw_status", "status", "projection_failure").len()
        .sort("arm", "raw_status", "status", "projection_failure").to_dicts(),
        "donor_covered_results": {arm: _summarize(covered.filter(pl.col("arm") == arm)) for arm in ARMS},
        "donor_covered_paired_analog_effect": _paired(covered, *ARMS[-2:]),
        "timing_scope": "warm signed input collation, upload, shared evidence, sampling, download and serial chemistry",
        "projection_source": {module.__name__: receipt.file_digest(Path(module.__file__))
                              for module in (discrete_projection, graph_projection)},
        "source": receipt.source_digests(),
    }
    receipt.write(args.out / "development.json", report)
    print(json.dumps(summary), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "profile-replay", "train", "decode", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kekule", type=Path)
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steps", type=int, default=15200)
    parser.add_argument("--min-steps", type=int, default=4000)
    parser.add_argument("--eval-every", type=int, default=800)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--compile-scope", choices=("full", "blocks"), default="blocks")
    parser.add_argument("--replay-common", action="store_true",
                        help="capture the profiled B64 geometry and use compiled blocks otherwise")
    parser.add_argument("--warm", type=int, default=12)
    parser.add_argument("--measure", type=int, default=60)
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 8 if args.mode == "decode" else 64
    if min(args.batch_size, args.workers, args.steps, args.eval_every, args.measure, args.lr) <= 0:
        parser.error("positive fit and evaluation budgets required")
    if not 0 < args.min_steps <= args.steps or args.warm < 0:
        parser.error("invalid fit update counts")
    if args.mode == "evaluate":
        if args.gate is None or args.tape is None:
            parser.error("evaluate needs --gate and --tape")
    elif args.kekule is None or args.posterior is None:
        parser.error("profile, train and decode need --kekule and --posterior")
    if args.mode == "decode" and (args.checkpoint is None or args.gate is None):
        parser.error("decode needs --checkpoint and --gate")
    if args.resume is not None and args.mode != "train":
        parser.error("--resume is only available for training")
    if args.replay_common and (args.mode not in ("profile", "train") or args.compile_scope != "blocks"
                               or args.batch_size != REPLAY_GEOMETRY[0]):
        parser.error("--replay-common needs B64 profile/train with compiled blocks")
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("use gpuscope for GPU work or cpujob for the chemistry read")
    if args.mode in ("profile", "profile-replay", "train"):
        training_device()
    elif args.mode == "decode":
        use_expandable_segments()
        if not torch.cuda.is_available():
            raise RuntimeError("neural decode requires CUDA")
    args.out = check_unsealed(args.out)
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        {"profile": fit, "profile-replay": profile_replay, "train": fit,
         "decode": decode, "evaluate": evaluate}[args.mode](args, scope)


if __name__ == "__main__":
    main()
