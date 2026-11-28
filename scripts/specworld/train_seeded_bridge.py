"""Train the SpecWorld seeded graph bridge on verified V4 owner and seed roles."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from casmi import batchbuf, receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import StaticBatch
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA, device_lrs, param_groups
from scripts.neuralms.train import batches_with_prefetch
from scripts.specworld.discrete_posterior import FIT_RECEIPT, WEIGHTS, open_posterior

FORMAT = "casmi-specworld-seeded-bridge-v1"
RESUME_FORMAT = FORMAT + "-resume"
SEED = 2623
FIT_OWNERS = 236_586
SELECTION_OWNERS = 967
PLATEAU_DELTA = .002
PLATEAU_LOOKS = 4
METRIC_NAMES = ("loss", "bond_nll", "charge_nll", "changed_nll", "copy_nll")
CASE_NAMES = ("identity", "masked", "switched", "admitted_analog", "qualified_engine")
_SPECTRUM_FIELDS = tuple(field.name for field in fields(SpecAnalogBatch))


class SeededBridgeBatch(NamedTuple):
    """A collated signed visit. Graph arrays share the seed-defined target slots."""

    indices: np.ndarray
    elements: np.ndarray
    formulas: np.ndarray
    target_bonds: np.ndarray
    target_charges: np.ndarray
    target_hydrogens: np.ndarray
    seed_elements: np.ndarray
    seed_bonds: np.ndarray
    seed_charges: np.ndarray
    seed_hydrogens: np.ndarray
    observed_pairs: np.ndarray
    observed_atoms: np.ndarray
    peak_residual: np.ndarray | None
    spectra: tuple[np.ndarray, ...]
    analog_adduct: np.ndarray | None
    case: np.ndarray
    distance: np.ndarray
    seed_atom_residual: np.ndarray | None = None
    seed_missing_mass: np.ndarray | None = None
    residual_valid: np.ndarray | None = None


_LABEL_FIELDS = ("target_bonds", "target_charges")
_CONDITION_FIELDS = (
    "seed_elements", "seed_bonds", "seed_charges", "seed_hydrogens",
    "observed_pairs", "observed_atoms", "peak_residual",
    "seed_atom_residual", "seed_missing_mass", "residual_valid",
)
_MODEL_SOURCE = ("casmi.specworld.seeded_bridge", "casmi.specworld.discrete_generator",
                 "casmi.specworld.trunk", "casmi.specworld.substructure")


def _model_arrays(item):
    graph = {name: getattr(item, name) for name in ("elements", "formulas", *_LABEL_FIELDS, *_CONDITION_FIELDS)}
    spectrum = dict(zip(_SPECTRUM_FIELDS[:len(item.spectra)], item.spectra, strict=True))
    spectrum["analog_adduct"] = item.analog_adduct
    return {name: value for name, value in graph.items() if value is not None} | {
        f"spec_{name}": value for name, value in spectrum.items() if value is not None
    }


class SeededObjective(nn.Module):
    def __init__(self, model, posterior):
        super().__init__()
        self.model = model
        self.posterior = posterior

    def train(self, mode=True):
        super().train(mode)
        self.posterior.eval()
        return self

    def forward(self, arrays):
        spectra = SpecAnalogBatch(**{k.removeprefix("spec_"): v for k, v in arrays.items() if k.startswith("spec_")})
        elements, formulas = arrays["elements"].long(), arrays["formulas"]
        with torch.no_grad():
            spec, posterior = self.posterior(spectra, formulas, with_analog=True)
        seed = {name: arrays.get(name) for name in _CONDITION_FIELDS}
        for name in ("seed_elements", "seed_bonds", "seed_charges", "seed_hydrogens"):
            seed[name] = seed[name].long()
        condition = self.model.condition(elements, formulas, spec=spec, posterior=posterior, **seed)
        loss, metrics = self.model.training_loss(arrays["target_bonds"].long(), arrays["target_charges"].long(),
                                                 condition)
        return loss, torch.stack((loss.detach(), *metrics)).float()


def _upload(arrays, device, *, dynamic=False):
    views = {name: torch.from_numpy(np.ascontiguousarray(value)).pin_memory().to(device, non_blocking=True)
             for name, value in arrays.items()}
    if dynamic:
        _mark_batch(views)
    return views


def _mark_batch(views):
    # Batch is independent of atom and peak counts, including B=A buckets.
    for value in views.values():
        torch._dynamo.maybe_mark_dynamic(value, 0)


class _ReplayLayout:
    def __init__(self, arrays):
        self.specs = {name: (a.dtype, a.shape) for name, a in arrays.items()}
        self.geometry, self.nbytes = batchbuf.layout(self.specs)

    def layout(self):
        return self.geometry, self.nbytes

    def views(self, buffer):
        return batchbuf.views(buffer, self.geometry)

    def pack(self, arrays):
        if self.specs != {name: (a.dtype, a.shape) for name, a in arrays.items()}:
            raise ValueError("seeded bridge replay input layout changed")
        buffer = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=True)
        for name, view in self.views(buffer.numpy()).items():
            np.copyto(view, arrays[name])
        return buffer


def _geometry(item):
    return (*item.elements.shape, item.spectra[0].shape[1], item.spectra[4].shape[1])


def _admit(item, eligible, seen):
    indices = item.indices
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
            or (indices < 0).any() or (indices >= len(eligible)).any()
            or not eligible[indices].all() or seen[indices].any() or len(np.unique(indices)) != len(indices)):
        raise ValueError("seeded bridge batch repeats a visit or leaves the signed owner role")
    seen[indices] = True


def _fit_visits(data, batch_size, epoch, skip_batches):
    while True:
        emitted = False
        for batch, item in enumerate(data.batches(batch_size, split="fit", epoch=epoch, skip_batches=skip_batches),
                                     start=skip_batches):
            emitted = True
            yield item, epoch, batch + 1
        if not emitted and not skip_batches:
            raise ValueError("seeded bridge adapter produced an empty fit epoch")
        epoch += 1
        skip_batches = 0


@torch.no_grad()
def _held(objective, data, batch_size, eligible, device):
    objective.eval()
    total = torch.zeros(5, device=device)
    seen = np.zeros_like(eligible)
    proof = hashlib.sha256()
    stream = batches_with_prefetch(data.batches(batch_size, split="selection", epoch=0))
    with closing(stream), torch.random.fork_rng(devices=[device.index]), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(SEED + 1)
        for item in stream:
            _admit(item, eligible, seen)
            arrays = _model_arrays(item)
            for name, value in {"indices": item.indices, "case": item.case, "distance": item.distance, **arrays}.items():
                a = np.ascontiguousarray(value)
                proof.update(name.encode())
                proof.update(str((a.dtype.str, a.shape)).encode())
                proof.update(memoryview(a).cast("B"))
            _, metrics = objective(_upload(arrays, device))
            total += metrics * len(item.indices)
    objective.train()
    if not np.array_equal(seen, eligible):
        raise ValueError("checkpoint selection changed the signed held roster")
    values = (total / seen.sum()).tolist()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite seeded bridge held loss")
    return values, proof.hexdigest()


def _recipe(header):
    return header | {"budget": {k: v for k, v in header["budget"].items() if k != "maximum_updates"}}


def _resume(path, header, model, optimizer, ema):
    path = check_unsealed(path)
    digest = receipt.file_digest(path)
    proof = check_unsealed(path.with_name("train.json"))
    if proof.exists() and json.loads(proof.read_text())["outputs"]["resume"] != digest:
        raise ValueError("bridge optimizer state differs from its training receipt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    budget = header["budget"]
    if (saved["format"] != RESUME_FORMAT or saved["recipe"] != _recipe(header)
            or not 0 < saved["step"] < budget["maximum_updates"]
            or (saved["step"] >= budget["minimum_updates"] and saved["stale"] >= PLATEAU_LOOKS)):
        raise ValueError("bridge resume requires the same unfinished fit recipe and a larger update budget")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    ema.load_state_dict({"avg": [value.to(ema.params[0].device) for value in saved["ema"]["avg"]],
                         "n": saved["ema"]["n"]})
    torch.random.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved, digest


def _inputs(args, device):
    from casmi.specworld.seeded_bridge import SeededBridge
    from scripts.specworld import seeded_bridge_data

    plan = check_unsealed(args.data_plan)
    data = seeded_bridge_data.open_data(plan)
    flow = data.flow
    if len(flow.fit) != FIT_OWNERS or flow.binding["flow_gradient_owners"] != FIT_OWNERS:
        raise ValueError("seeded bridge requires the exact signed V4 gradient roster")
    if len(flow.selection) != SELECTION_OWNERS or np.intersect1d(flow.fit, flow.selection).size:
        raise ValueError("seeded bridge requires independent signed selection roles")
    supported = data.base.kekule.member_supported
    unsupported = {split: int((~supported[members]).sum())
                   for split, members in (("fit", flow.fit), ("selection", flow.selection))}
    if any(unsupported.values()):
        raise ValueError(f"unsupported signed seeded bridge target labels: {unsupported}")
    posterior_path = check_unsealed(args.posterior)
    posterior = open_posterior(posterior_path, flow).to(device)
    model = SeededBridge().to(device)
    code = receipt.source_digests()
    header = {
        "format": FORMAT, "data_plan": receipt.file_digest(plan), "data": data.binding, "flow": flow.binding,
        "kekule_labels": data.base.kekule_binding, "unsupported_targets": unsupported,
        "posterior_checkpoint": receipt.file_digest(posterior_path / WEIGHTS),
        "posterior_receipt": receipt.file_digest(posterior_path / FIT_RECEIPT),
        "source": {name: code[name] for name in _MODEL_SOURCE}
        | {"data_driver": receipt.file_digest(Path(seeded_bridge_data.__file__)),
           "fit_driver": receipt.file_digest(Path(__file__))},
        "budget": {
            "maximum_updates": args.steps, "minimum_updates": args.min_steps, "held_every": args.eval_every,
            "relative_delta": PLATEAU_DELTA, "plateau_looks": PLATEAU_LOOKS, "seed": SEED,
            "batch_size": args.batch_size, "learning_rate": args.lr, "warmup_updates": args.lr_warmup,
            "compile_mode": args.compile_mode, "replay_geometry": args.replay,
        },
    }
    return data, model, posterior, header


def open_evaluation(args):
    """Open the held-selected bridge with its exact frozen chemistry and posterior bindings."""
    from casmi.specworld.seeded_bridge import SeededBridge
    from scripts.specworld.discrete_data import DiscreteData

    path = check_unsealed(args.checkpoint)
    report_path = check_unsealed(path.with_name("train.json"))
    report = json.loads(report_path.read_text())
    digest = receipt.file_digest(path)
    if (report.get("format") != FORMAT or report.get("plateau_reached") is not True
            or report.get("outputs", {}).get("generator_checkpoint") != digest):
        raise ValueError("seeded bridge evaluation requires the signed plateau-selected checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    best = min(report["held"], key=lambda row: row["held_loss"])
    if (saved.get("step") != best["step"] or saved["step"] != report["best_step"]
            or saved.get("held_loss") != best["held_loss"] or saved.get("held_digest") != report["held_digest"]):
        raise ValueError("seeded bridge checkpoint differs from minimum independent held loss")

    data = DiscreteData(check_unsealed(args.kekule))
    posterior_path = check_unsealed(args.posterior)
    bindings = {
        "generator_checkpoint": digest, "generator_train_receipt": receipt.file_digest(report_path),
        "data_plan": receipt.file_digest(check_unsealed(args.data_plan)),
        "posterior_checkpoint": receipt.file_digest(posterior_path / WEIGHTS),
        "posterior_receipt": receipt.file_digest(posterior_path / FIT_RECEIPT),
    }
    expected = {
        "format": FORMAT, "flow": data.flow.binding, "kekule_labels": data.kekule_binding,
        "data_plan": bindings["data_plan"],
        **{key: value for key, value in bindings.items() if key.startswith("posterior_")},
    }
    code = receipt.source_digests()
    if (any(saved.get(key) != value or report.get(key) != value for key, value in expected.items())
            or saved["data"] != report["data"]
            or saved["source"] != report["source"]
            or any(saved["source"].get(name) != code[name] for name in _MODEL_SOURCE)):
        raise ValueError("seeded bridge evaluation changed the model source, signed data or frozen posterior")
    model = SeededBridge()
    model.load_state_dict(saved["model"])
    return data, model.cuda().eval(), open_posterior(posterior_path, data.flow).cuda(), bindings


def _update(optimizer, ema, objective, views):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        loss, metrics = objective(views)
    torch._assert_async(loss.isfinite(), "nonfinite seeded bridge fit loss")
    loss.backward()
    optimizer.step()
    ema.update()
    return metrics


def _census(item, model, posterior, supported):
    atoms = (item.elements != 0).sum(1)
    peaks = item.spectra[3].sum(1)
    case, counts = np.unique(item.case, return_counts=True)
    distance, distance_counts = np.unique(item.distance, return_counts=True)
    width, pair, rank = model.width, model.pair_width, model.triangle_rank
    depth, heads = len(model.blocks), model.blocks[0].heads
    trunk_d, trunk_layers = posterior.cfg.d_model, len(posterior.blocks)

    def matmuls(atom, peak):
        atom_linear = 12 * width**2 + 2 * width * pair
        pair_linear = pair * (heads + 5 * rank + 5 * pair)
        fields = 6 * depth * np.sum(atom_linear * atom + (pair_linear + 2 * width) * atom**2 + rank * atom**3)
        frozen = 2 * trunk_layers * np.sum(12 * trunk_d**2 * peak + 2 * trunk_d * peak**2)
        frozen += 4 * len(atom) * trunk_d * (trunk_d + posterior.bit_predictor[-1].out_features)
        return int(fields + frozen)

    return {
        "owners": len(atoms), "atom_tokens": int(atoms.sum()), "peak_tokens": int(peaks.sum()),
        "unsupported_targets": int((~supported[item.indices]).sum()),
        "pair_positions": int((atoms**2).sum()), "triangle_positions": int((atoms**3).sum()),
        "unpadded_matmul_flops_floor": matmuls(atoms, peaks),
        "padded_matmul_flops_floor": matmuls(np.full_like(atoms, item.elements.shape[1]),
                                            np.full_like(peaks, item.spectra[3].shape[1])),
        "case": {CASE_NAMES[i]: int(n) for i, n in zip(case, counts, strict=True)},
        "distance": {str(i): int(n) for i, n in zip(distance, distance_counts, strict=True)},
    }


def run(args, scope):
    device = training_device()
    torch.manual_seed(SEED)
    data, model, posterior, header = _inputs(args, device)
    objective = SeededObjective(model, posterior)
    if args.compile_mode == "blocks":
        for block in model.blocks:
            block.forward = torch.compile(block.forward, dynamic=True, fullgraph=True)
        compiled = objective
    else:
        compiled = torch.compile(objective, dynamic=True, fullgraph=True)

    params = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups(params, model, .02), lr=args.lr, fused=True,
                                  capturable=args.replay is not None)
    ema = EMA(params, .995, fused=True)
    fit_eligible, held_eligible = (np.isin(np.arange(len(data.flow.owners)), members)
                                   for members in (data.flow.fit, data.flow.selection))
    training = args.mode == "train"
    stop_at = args.steps if training else args.warm + args.measure
    output = check_unsealed(args.out)
    checkpoint, resume_path = output / "bridge.pt", output / "last.pt"
    output.mkdir(parents=True, exist_ok=True)
    start_step = epoch = skip_batches = visits = best_step = stale = 0
    best = significant = float("inf")
    previous = previous_digest = held_digest = None
    history, metrics, seen = [], [], np.zeros_like(fit_eligible)
    case_visits, distance_visits = np.zeros(len(CASE_NAMES), np.int64), np.zeros(9, np.int64)
    if args.resume is not None:
        previous, previous_digest = _resume(args.resume, header, model, optimizer, ema)
        start_step, epoch, skip_batches, visits = (previous[k] for k in ("step", "epoch", "next_batch", "owner_visits"))
        best, best_step, significant, stale = (previous[k] for k in ("best", "best_step", "significant", "stale"))
        history, held_digest = previous["held"], previous["held_digest"]
        seen = previous["seen"].numpy().copy()
        case_visits[:] = previous["case_visits"]
        distance_visits[:] = previous["distance_visits"]
    if args.replay is not None:
        device_lrs([optimizer])
    selected = None if previous is None else previous["selected"] | {"budget": header["budget"]}
    if selected is not None:
        save_atomic(selected, checkpoint)
    prior_visits = visits
    del previous
    stream = batches_with_prefetch(_fit_visits(data, args.batch_size, epoch, skip_batches))
    shape = replay_step = None
    replayed = 0
    previous_graphs = None
    warm_windows = []
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    with closing(stream), (output / "log.jsonl").open("w") as log, FitThroughput() as throughput:
        for step in range(start_step + 1, stop_at + 1):
            wall = time.perf_counter()
            profile_started = time.monotonic() if not training else 0.
            item, item_epoch, next_batch = next(stream)
            if item_epoch != epoch:
                if item_epoch != epoch + 1 or not np.array_equal(seen, fit_eligible):
                    raise ValueError("seeded bridge epoch did not visit the entire signed gradient roster")
                seen.fill(False)
                epoch = item_epoch
            _admit(item, fit_eligible, seen)
            case_visits += np.bincount(item.case, minlength=len(case_visits))
            distance_visits += np.bincount(item.distance, minlength=len(distance_visits))
            loaded = time.perf_counter()
            arrays = _model_arrays(item)
            use_replay = args.replay is not None and _geometry(item) == tuple(args.replay)
            if use_replay and shape is None:
                shape = _ReplayLayout(arrays)
                static = StaticBatch(shape, device)
                if args.compile_mode == "full":
                    _mark_batch(static.views)
                replay_step = BucketStep(static, compiled, optimizer,
                                         torch.zeros(5, device=device), clip=None, ema=ema)
            lr = args.lr * min(1., step / args.lr_warmup)
            for group in optimizer.param_groups:
                if args.replay is None:
                    group["lr"] = lr
                else:
                    group["lr"].fill_(lr)
            visits += len(item.indices)
            measure = not training or step == start_step + 1 or step % 200 == 0 or step == stop_at
            if measure:
                begin.record()
            if use_replay:
                replay_step(shape.pack(arrays))
                value = replay_step.metrics
                replayed += int(replay_step.graph is not None)
            else:
                value = _update(optimizer, ema, compiled, _upload(arrays, device, dynamic=args.compile_mode == "full"))
            if measure:
                end.record()
                end.synchronize()
                graph_count = torch._dynamo.utils.counters["stats"]["unique_graphs"] + int(
                    replay_step is not None and replay_step.graph is not None
                )
                throughput.record(step, begin, end, warmup=start_step + args.warm, graphs=graph_count)
                cuda_ms = begin.elapsed_time(end)
                if not training and step > args.warm and previous_graphs == graph_count:
                    warm_windows.append((profile_started, time.monotonic() - profile_started, 1, cuda_ms))
                previous_graphs = graph_count
                row = {
                    "step": step, "wall_ms": 1000 * (time.perf_counter() - wall),
                    "loader_ms": 1000 * (loaded - wall), "cuda_ms": cuda_ms,
                    "values": value.tolist(), "geometry": _geometry(item), "replay": use_replay,
                    "compiled_graphs": graph_count, **_census(item, model, posterior, data.base.kekule.member_supported),
                }
                if training or step > args.warm:
                    metrics.append(row)
                print(json.dumps(row), file=log, flush=True)
            if training and (step % args.eval_every == 0 or step == stop_at):
                with ema.applied():
                    values, digest = _held(objective, data, args.batch_size, held_eligible, device)
                    if held_digest is not None and digest != held_digest:
                        raise ValueError("seeded bridge held seed and spectrum tape changed between looks")
                    held_digest = digest
                    score = values[0]
                    if score < best:
                        best, best_step = score, step
                        selected = {**header, "step": step, "held_loss": score, "held_digest": held_digest,
                                    "model": to_cpu(model.state_dict())}
                        save_atomic(selected, checkpoint)
                if score < significant * (1 - PLATEAU_DELTA):
                    significant, stale = score, 0
                else:
                    stale += 1
                row = {"step": step, "held_loss": score, "held_values": values, "stale": stale}
                history.append(row)
                pass_complete = np.array_equal(seen, fit_eligible)
                cursor = {
                    "epoch": epoch + int(pass_complete), "next_batch": 0 if pass_complete else next_batch,
                    "seen": torch.from_numpy(np.zeros_like(seen) if pass_complete else seen.copy()),
                }
                save_atomic({
                    "format": RESUME_FORMAT, "recipe": _recipe(header), "step": step, "owner_visits": visits,
                    **cursor,
                    "best": best, "best_step": best_step, "significant": significant, "stale": stale,
                    "case_visits": case_visits.tolist(), "distance_visits": distance_visits.tolist(),
                    "held": history, "held_digest": held_digest, "selected": selected,
                    "model": to_cpu(model.state_dict()), "optimizer": to_cpu(optimizer.state_dict()),
                    "ema": to_cpu(ema.state_dict()), "cpu_rng": torch.random.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                }, resume_path)
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)
                throughput.observation = None
                if step >= args.min_steps and stale >= PLATEAU_LOOKS:
                    break

    segment_visits = visits - prior_visits
    performance = throughput.report(segment_visits, FIT_OWNERS, profile=not training)
    if not training:
        performance["steady_profile"] = throughput.packed_report(warm_windows)
        performance["warm_sample_p95_ms"] = {
            field: float(np.percentile([row[field] for row in metrics], 95))
            for field in ("wall_ms", "cuda_ms", "loader_ms")
        }
    warm = performance["warm_wall_ms"]
    report = {
        **header, **performance, "steps": step, "owner_visits": visits, "segment_owner_visits": segment_visits,
        "best_step": best_step, "held": history, "metric_names": METRIC_NAMES,
        "source_visits": dict(zip(CASE_NAMES, case_visits.tolist(), strict=True)),
        "distance_visits": distance_visits.tolist(),
        "held_digest": held_digest, "resume_input": previous_digest, "replayed_updates": replayed,
        "metrics": metrics, "parameter_state_floor_bytes": 20 * sum(p.numel() for p in params),
        "posterior_weight_bytes": sum(p.numel() * p.element_size() for p in posterior.parameters()),
        "plateau_reached": training and step >= args.min_steps and stale >= PLATEAU_LOOKS,
        "scope": scope.report(),
        "warm_seconds_per_signed_pass": None if warm is None else warm / 1000 * FIT_OWNERS * (step - start_step) / segment_visits,
        "median_sampled_loader_ms": statistics.median(row["loader_ms"] for row in metrics),
    }
    if training:
        report["outputs"] = {"generator_checkpoint": receipt.file_digest(checkpoint), "resume": receipt.file_digest(resume_path)}
    receipt.write(output / f"{args.mode}.json", report)
    print(json.dumps({k: report[k] for k in ("steps", "owner_visits", "best_step", "plateau_reached",
                                            "warm_wall_ms", "warm_cuda_ms", "peak_vram_gib")}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train"))
    parser.add_argument("--data-plan", type=Path, required=True)
    parser.add_argument("--posterior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=24_000)
    parser.add_argument("--min-steps", type=int, default=3200)
    parser.add_argument("--eval-every", type=int, default=800)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--lr-warmup", type=int, default=400)
    parser.add_argument("--warm", type=int, default=12)
    parser.add_argument("--measure", type=int, default=60)
    parser.add_argument("--compile-mode", choices=("blocks", "full"), default="blocks")
    parser.add_argument("--replay", nargs=4, type=int, metavar=("BATCH", "ATOMS", "PEAKS", "SCANS"))
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.steps, args.min_steps, args.eval_every, args.lr_warmup, args.measure) < 1
            or args.steps < args.min_steps or args.warm < 0 or not np.isfinite(args.lr) or args.lr <= 0
            or (args.resume is not None and args.mode != "train")
            or (args.replay is not None and (min(args.replay) < 1 or args.replay[0] != args.batch_size))):
        parser.error("invalid seeded bridge budget or replay geometry")
    with usage.Scope(whole=True) as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
