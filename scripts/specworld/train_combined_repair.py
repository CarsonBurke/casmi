"""Fit and open the signed combined seed-preservation and sampled-repair model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import StaticBatch
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA, device_lrs, param_groups
from scripts.neuralms.train import batches_with_prefetch
from scripts.specworld.train_fixed_point_bridge import _condition, _identity, _spectra
from scripts.specworld.train_seeded_bridge import (
    FIT_OWNERS,
    METRIC_NAMES,
    PLATEAU_DELTA,
    PLATEAU_LOOKS,
    SEED,
    SELECTION_OWNERS,
    SeededObjective,
    _admit,
    _fit_visits,
    _geometry,
    _held,
    _model_arrays,
    _recipe,
    _ReplayLayout,
    _update,
    _upload,
)
from scripts.specworld.train_seeded_bridge import open_evaluation as open_parent

FORMAT = "casmi-specworld-combined-repair-v1"
RESUME = FORMAT + "-resume"
CALIBRATION = FORMAT + "-keep-calibration"
RETENTION = .98


def _parent_arguments(args):
    return SimpleNamespace(
        checkpoint=args.parent_checkpoint, data_plan=args.parent_plan,
        posterior=args.posterior, kekule=args.kekule,
    )


def _open(args):
    from casmi.specworld import combined_repair
    from scripts.specworld import combined_repair_data

    parent_data, parent, posterior, upstream = open_parent(_parent_arguments(args))
    plan = check_unsealed(args.data_plan)
    profile = check_unsealed(args.corruption_profile)
    data = combined_repair_data.open_data(plan, profile)
    flow = data.flow
    if (flow.binding != parent_data.flow.binding or data.base.kekule_binding != parent_data.kekule_binding
            or len(flow.fit) != FIT_OWNERS or len(flow.selection) != SELECTION_OWNERS
            or np.intersect1d(flow.fit, flow.selection).size):
        raise ValueError("combined repair changed the signed gradient, selection or graph roles")
    supported = data.base.kekule.member_supported
    unsupported = {name: int((~supported[index]).sum())
                   for name, index in (("fit", flow.fit), ("selection", flow.selection))}
    if any(unsupported.values()):
        raise ValueError(f"unsupported target labels in combined repair: {unsupported}")
    model = combined_repair.CombinedRepair(parent).to(next(parent.parameters()).device)
    source = {
        "driver": receipt.file_digest(Path(__file__)),
        "adapter": receipt.file_digest(Path(combined_repair_data.__file__)),
        "model": receipt.file_digest(Path(combined_repair.__file__)),
        "seeded_driver": receipt.file_digest(Path(open_parent.__code__.co_filename)),
        "identity_transform": receipt.file_digest(Path(_identity.__code__.co_filename)),
    }
    binding = {
        "format": FORMAT, "parent": upstream, "data_plan": receipt.file_digest(plan),
        "corruption_profile": receipt.file_digest(profile), "data": json.loads(json.dumps(data.binding)),
        "flow": flow.binding, "labels": data.base.kekule_binding, "source": source,
        "unsupported_targets": unsupported,
    }
    return data, parent, posterior, model, binding, tuple(combined_repair_data.CASE_NAMES)


@torch.no_grad()
def _calibrate(model, posterior, data, batch_size, eligible, device, checkpoint):
    model.eval()
    proof = hashlib.sha256()
    seen = np.zeros_like(eligible)
    scores = []
    stream = batches_with_prefetch(data.batches(batch_size, split="selection", epoch=0))
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for item in stream:
            _admit(item, eligible, seen)
            identity = _identity(item, np.ones(len(item.indices), bool), data.adduct)
            arrays = _model_arrays(identity)
            for key, a in {"owners": data.flow.owners[item.indices], **arrays}.items():
                values = np.ascontiguousarray(a)
                proof.update(key.encode())
                proof.update(str((values.dtype.str, values.shape)).encode())
                proof.update(memoryview(values).cast("B"))
            tensors = _upload(arrays, device)
            spec, bits = _spectra(tensors, posterior)
            condition = _condition(model, tensors, spec, bits)
            keep = model.keep_score(condition).float()
            if keep.shape != (len(item.indices),):
                raise ValueError("combined keep score must give one scalar per identity owner")
            scores.append(keep.cpu().numpy())
    if not np.array_equal(seen, eligible):
        raise ValueError("calibration changed the signed selection owner roles")
    values = np.concatenate(scores)
    if len(values) != SELECTION_OWNERS or not np.isfinite(values).all():
        raise ValueError("complete signed identities must admit a finite keep score")
    expected = math.ceil(len(values) * RETENTION)
    bound = np.sort(values)[expected - 1]
    threshold = float(np.nextafter(bound, np.float32(np.inf)))
    retained = int((values <= threshold).sum())
    if retained < expected:
        raise ValueError("common owner threshold missed the registered calibration count")
    return {
        "format": CALIBRATION, "generator_checkpoint": receipt.file_digest(checkpoint),
        "retention_target": RETENTION, "threshold": threshold, "owners": len(values),
        "kept_by_owner_gate": retained, "ineligible": 0, "identity_tape_sha256": proof.hexdigest(),
        "keep_scores_sha256": hashlib.sha256(values.astype("<f4").tobytes()).hexdigest(),
    }


def open_evaluation(args):
    """Open the selected calibrated repair model and recheck its historical parent source."""
    data, _, posterior, model, binding, _ = _open(args)
    path = check_unsealed(args.checkpoint)
    report_path = check_unsealed(path.with_name("train.json"))
    report = json.loads(report_path.read_text())
    if (report.get("plateau_reached") is not True or any(report.get(k) != v for k, v in binding.items())):
        raise ValueError("combined repair evaluation requires a matching signed plateau fit")
    signed(path, report["outputs"]["generator_checkpoint"])
    calibration_path = signed(check_unsealed(path.with_name("calibration.json")), report["outputs"]["calibration"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    calibration = json.loads(calibration_path.read_text())
    best = min(report["held"], key=lambda row: row["held_loss"])
    if (any(saved.get(k) != v for k, v in binding.items())
            or saved["step"] != report["best_step"] or saved["step"] != best["step"]
            or saved["held_loss"] != best["held_loss"] or saved["held_digest"] != report["held_digest"]
            or calibration.get("format") != CALIBRATION
            or calibration.get("generator_checkpoint") != report["outputs"]["generator_checkpoint"]
            or calibration.get("owners") != SELECTION_OWNERS or calibration.get("retention_target") != RETENTION
            or calibration.get("kept_by_owner_gate", 0) < math.ceil(SELECTION_OWNERS * RETENTION)
            or calibration.get("ineligible") != 0 or not math.isfinite(calibration["threshold"])):
        raise ValueError("combined checkpoint or common keep threshold changed after held selection")
    model.load_state_dict(saved["model"])
    return data.base, model.eval(), posterior, calibration, {
        "generator_checkpoint": receipt.file_digest(path), "generator_train_receipt": receipt.file_digest(report_path),
        "calibration": receipt.file_digest(calibration_path), "parent": binding["parent"],
        "data_plan": binding["data_plan"], "corruption_profile": binding["corruption_profile"],
    }


def _restore(path, header, model, optimizer, ema):
    path = check_unsealed(path)
    digest = receipt.file_digest(path)
    proof = check_unsealed(path.with_name("train.json"))
    if proof.exists() and json.loads(proof.read_text())["outputs"]["resume"] != digest:
        raise ValueError("combined repair resume changed after fit publication")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    budget = header["budget"]
    if (saved["format"] != RESUME or saved["recipe"] != _recipe(header)
            or not 0 < saved["step"] < budget["maximum_updates"]
            or (saved["step"] >= budget["minimum_updates"] and saved["stale"] >= PLATEAU_LOOKS)):
        raise ValueError("combined repair resume requires the same unfinished signed recipe and a larger cap")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    ema.load_state_dict({"avg": [x.to(ema.params[0].device) for x in saved["ema"]["avg"]], "n": saved["ema"]["n"]})
    torch.random.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved, digest


def _matmul_floor(parent, posterior, atoms, peaks):
    width, pair, rank = parent.width, parent.pair_width, parent.triangle_rank
    atom_linear = 12 * width**2 + 2 * width * pair
    pair_linear = pair * (parent.blocks[0].heads + 5 * rank + 5 * pair)
    # Two detached forwards plus the final forward with both adjoint matmuls.
    field = 10 * len(parent.blocks) * np.sum(
        atom_linear * atoms + (pair_linear + 2 * width) * atoms**2 + rank * atoms**3
    )
    d = posterior.cfg.d_model
    frozen = 2 * len(posterior.blocks) * np.sum(12 * d**2 * peaks + 2 * d * peaks**2)
    return int(field + frozen + 4 * len(atoms) * d * (d + posterior.bit_predictor[-1].out_features))


def run(args, scope):
    device = training_device()
    torch.manual_seed(SEED)
    data, parent, posterior, model, header, case_names = _open(args)
    objective = SeededObjective(model, posterior)
    for block in parent.blocks:
        block.forward = torch.compile(block.forward, dynamic=True, fullgraph=True)
    objective.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups(params, model, .02), lr=args.lr, fused=True,
                                  capturable=args.replay is not None)
    ema = EMA(params, .995, fused=True)
    header["budget"] = {
        "maximum_updates": args.steps, "minimum_updates": args.min_steps, "held_every": args.eval_every,
        "relative_delta": PLATEAU_DELTA, "plateau_looks": PLATEAU_LOOKS, "seed": SEED,
        "batch_size": args.batch_size, "learning_rate": args.lr, "warmup_updates": args.lr_warmup,
        "replay_geometry": args.replay,
    }
    ids = np.arange(len(data.flow.owners))
    fit_eligible, held_eligible = (np.isin(ids, active) for active in (data.flow.fit, data.flow.selection))
    output = check_unsealed(args.out)
    checkpoint, resume_path = output / "repair.pt", output / "last.pt"
    output.mkdir(parents=True, exist_ok=False)
    training = args.mode == "train"
    stop = args.steps if training else args.warm + args.measure
    start_step = epoch = skip = visits = stale = 0
    significant = float("inf")
    held, measured = [], []
    fit_cases, distances = np.zeros(len(case_names), np.int64), np.zeros(9, np.int64)
    selected = held_digest = resume_digest = None
    seen = np.zeros_like(fit_eligible)
    if args.resume is not None:
        previous, resume_digest = _restore(args.resume, header, model, optimizer, ema)
        start_step, epoch, skip, visits, stale, significant = (
            previous[k] for k in ("step", "epoch", "skip", "owner_visits", "stale", "significant")
        )
        held, held_digest = previous["held"], previous["held_digest"]
        seen = previous["seen"].numpy().copy()
        fit_cases[:] = previous["fit_cases"]
        distances[:] = previous["distances"]
        selected = previous["selected"] | {"budget": header["budget"]}
        save_atomic(selected, checkpoint)
        del previous
    if args.replay is not None:
        device_lrs([optimizer])
    base_visits = visits
    replayed = 0
    replay_layout = replay_step = None
    previous_graph_count = None
    warm_windows = []
    retained = None
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    stream = batches_with_prefetch(_fit_visits(data, args.batch_size, epoch, skip))
    with closing(stream), (output / "log.jsonl").open("w") as log, FitThroughput() as timing:
        for step in range(start_step + 1, stop + 1):
            began = time.monotonic()
            item, item_epoch, next_batch = next(stream)
            loader_ms = (time.monotonic() - began) * 1000
            if epoch != item_epoch:
                if item_epoch != epoch + 1 or not np.array_equal(seen, fit_eligible):
                    raise ValueError("combined repair epoch did not cover the signed gradient role")
                seen.fill(False)
                epoch = item_epoch
            _admit(item, fit_eligible, seen)
            fit_cases += np.bincount(item.case, minlength=len(case_names))
            distances += np.bincount(item.distance, minlength=len(distances))
            visits += len(item.indices)
            arrays = _model_arrays(item)
            geometry = _geometry(item)
            replay = args.replay is not None and geometry == tuple(args.replay)
            if replay and replay_layout is None:
                replay_layout = _ReplayLayout(arrays)
                replay_step = BucketStep(StaticBatch(replay_layout, device), objective, optimizer,
                                         torch.zeros(len(METRIC_NAMES), device=device), clip=None, ema=ema)
            for group in optimizer.param_groups:
                scale = min(1., step / args.lr_warmup)
                if args.replay is None:
                    group["lr"] = args.lr * scale
                else:
                    group["lr"].fill_(args.lr * scale)
            sample = not training or step in (start_step + 1, stop) or step % 200 == 0
            if sample:
                begin.record()
            if replay:
                replay_step(replay_layout.pack(arrays))
                values = replay_step.metrics
                replayed += int(replay_step.graph is not None)
            else:
                values = _update(optimizer, ema, objective, _upload(arrays, device))
            if sample:
                end.record()
                end.synchronize()
                graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"] + int(
                    replay_step is not None and replay_step.graph is not None
                )
                timing.record(step, begin, end, warmup=start_step + args.warm, graphs=graphs)
                cuda_ms, wall = begin.elapsed_time(end), time.monotonic() - began
                if not training and step > args.warm and graphs == previous_graph_count:
                    warm_windows.append((began, wall, 1, cuda_ms))
                previous_graph_count = graphs
                atoms = (item.elements > 0).sum(1)
                peaks = item.spectra[3].sum(1)
                row = {
                    "step": step, "wall_ms": wall * 1000, "cuda_ms": cuda_ms, "loader_ms": loader_ms,
                    "values": values.tolist(), "geometry": geometry, "replay": replay, "compiled_graphs": graphs,
                    "atom_tokens": int(atoms.sum()), "pair_positions": int((atoms**2).sum()),
                    "triangle_positions": int((atoms**3).sum()), "peak_tokens": int(peaks.sum()),
                    "unpadded_matmul_flops_floor": _matmul_floor(parent, posterior, atoms, peaks),
                    "padded_matmul_flops_floor": _matmul_floor(parent, posterior, np.full_like(atoms, geometry[1]),
                                                               np.full_like(peaks, geometry[2])),
                }
                if training or step > args.warm:
                    measured.append(row)
                print(json.dumps(row), file=log, flush=True)
            if training and (step % args.eval_every == 0 or step == stop):
                with ema.applied():
                    val, proof = _held(objective, data, args.batch_size, held_eligible, device)
                    if held_digest is not None and proof != held_digest:
                        raise ValueError("combined repair held acquisition or intervention tape changed")
                    held_digest = proof
                    if selected is None or val[0] < selected["held_loss"]:
                        selected = {**header, "step": step, "held_loss": val[0], "held_digest": held_digest,
                                    "model": to_cpu(model.state_dict())}
                        save_atomic(selected, checkpoint)
                if val[0] < significant * (1 - PLATEAU_DELTA):
                    significant, stale = val[0], 0
                else:
                    stale += 1
                row = {"step": step, "held_loss": val[0], "values": val, "stale": stale}
                held.append(row)
                complete = np.array_equal(seen, fit_eligible)
                save_atomic({
                    "format": RESUME, "recipe": _recipe(header), "step": step, "owner_visits": visits,
                    "epoch": epoch + int(complete), "skip": 0 if complete else next_batch,
                    "seen": torch.from_numpy(np.zeros_like(seen) if complete else seen.copy()),
                    "held": held, "held_digest": held_digest, "significant": significant, "stale": stale,
                    "fit_cases": fit_cases.tolist(), "distances": distances.tolist(), "selected": selected,
                    "model": to_cpu(model.state_dict()), "optimizer": to_cpu(optimizer.state_dict()),
                    "ema": to_cpu(ema.state_dict()), "cpu_rng": torch.random.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                }, resume_path)
                print(json.dumps(row), flush=True)
                print(json.dumps(row), file=log, flush=True)
                timing.observation = None
                if step >= args.min_steps and stale >= PLATEAU_LOOKS:
                    break

    segment = visits - base_visits
    performance = timing.report(segment, FIT_OWNERS, profile=not training)
    if not training:
        performance["steady_profile"] = timing.packed_report(warm_windows)
    warm = performance["warm_wall_ms"]
    plateau = training and step >= args.min_steps and stale >= PLATEAU_LOOKS
    report = {
        **header, **performance, "steps": step, "best_step": selected["step"] if selected is not None else None,
        "plateau_reached": plateau, "owner_visits": visits, "segment_owner_visits": segment,
        "source_visits": dict(zip(case_names, fit_cases.tolist(), strict=True)), "distance_visits": distances.tolist(),
        "resume_input": resume_digest, "held": held, "held_digest": held_digest,
        "replayed_updates": replayed, "metrics": measured, "metric_names": METRIC_NAMES,
        "trainable_state_floor_bytes": 20 * sum(p.numel() for p in params),
        "warm_seconds_per_signed_pass": warm / 1000 * FIT_OWNERS * (step - start_step) / segment if warm else None,
        "warm_sample_p95_ms": {
            key: float(np.percentile([r[key] for r in measured if r["step"] > start_step + args.warm], 95))
            for key in ("wall_ms", "cuda_ms", "loader_ms")
        } if any(r["step"] > start_step + args.warm for r in measured) else {},
    }
    if training:
        report["outputs"] = {"generator_checkpoint": receipt.file_digest(checkpoint), "resume": receipt.file_digest(resume_path)}
    if plateau:
        calibration_started = time.perf_counter()
        model.load_state_dict(selected["model"])
        calibration = _calibrate(model, posterior, data, args.batch_size, held_eligible, device, checkpoint)
        calibration_path = output / "calibration.json"
        receipt.write(calibration_path, calibration)
        report["outputs"]["calibration"] = receipt.file_digest(calibration_path)
        report["calibration_wall_s"] = time.perf_counter() - calibration_started
        retained = calibration["kept_by_owner_gate"]
    report["scope"] = scope.report()
    receipt.write(output / f"{args.mode}.json", report)
    print(json.dumps({k: report[k] for k in (
        "steps", "best_step", "plateau_reached", "warm_wall_ms", "warm_cuda_ms", "peak_vram_gib"
    )} | {"selection_identities_kept": retained}), flush=True)


def main(argv=None):
    from scripts.specworld.discrete_data import DEFAULT_KEKULE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train"))
    for name in ("parent-checkpoint", "parent-plan", "posterior", "data-plan", "corruption-profile", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kekule", type=Path, default=DEFAULT_KEKULE)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=15200)
    parser.add_argument("--min-steps", type=int, default=4000)
    parser.add_argument("--eval-every", type=int, default=800)
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--lr-warmup", type=int, default=400)
    parser.add_argument("--warm", type=int, default=12)
    parser.add_argument("--measure", type=int, default=60)
    parser.add_argument("--replay", type=int, nargs=4, metavar=("BATCH", "ATOMS", "PEAKS", "SCANS"))
    args = parser.parse_args(argv)
    if (not os.getenv("MLQ_JOB_ID")
            or min(args.batch_size, args.steps, args.min_steps, args.eval_every, args.lr_warmup, args.measure) < 1
            or args.steps < args.min_steps or args.warm < 0 or not math.isfinite(args.lr) or args.lr <= 0
            or (args.resume is not None and args.mode != "train")
            or (args.replay is not None and (min(args.replay) < 1 or args.replay[0] != args.batch_size))):
        parser.error("use the admitted combined repair path and its registered fit budget")
    with usage.Scope(whole=True) as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
