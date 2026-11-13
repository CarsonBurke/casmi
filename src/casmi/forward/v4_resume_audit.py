"""Short compiled-CUDA session-boundary qualification, never a quality experiment."""
from __future__ import annotations

import gc
import hashlib
import math
import os
import pickle
from contextlib import closing
from dataclasses import asdict

import numpy as np
import torch

from casmi.checkpoint import save_atomic, to_cpu
from casmi.forward.train import hidden_matrices
from casmi.training import EMA, device_lrs, ema_decay, lr_at, make_optimizers, set_lr_scale

ABS_TOLERANCE = 1e-6
REL_TOLERANCE = 1e-5


def tensor_comparison(reference, actual) -> dict:
    """Exhaustive max/envelope check; fixed-stride sampled p99.9 is labeled."""
    summary = {"elements": 0, "violating_elements": 0, "nonfinite_elements": 0, "max_abs": 0.0, "max_rel": 0.0,
               "max_scaled_error": 0.0, "nonfloat_equal": True}
    squared, sampled = 0.0, []

    def compare(left, right):
        nonlocal squared
        if isinstance(left, dict):
            if left.keys() != right.keys():
                raise AssertionError("resume state dictionary keys changed")
            for key in left:
                compare(left[key], right[key])
        elif isinstance(left, list | tuple):
            if len(left) != len(right):
                raise AssertionError("resume state sequence length changed")
            for a, b in zip(left, right, strict=True):
                compare(a, b)
        elif isinstance(left, torch.Tensor):
            if left.shape != right.shape or left.dtype != right.dtype:
                raise AssertionError("resume tensor shape/dtype changed")
            if not left.is_floating_point():
                summary["nonfloat_equal"] &= torch.equal(left, right)
                return
            a, b = left.detach().cpu().double(), right.detach().cpu().double()
            error = (a - b).abs()
            bound = ABS_TOLERANCE + REL_TOLERANCE * a.abs()
            summary["elements"] += error.numel()
            summary["violating_elements"] += int((~torch.isfinite(error) | (error > bound)).sum())
            summary["nonfinite_elements"] += int((~torch.isfinite(error)).sum())
            error = torch.where(torch.isfinite(error), error, 0.0)
            if error.numel():
                summary["max_abs"] = max(summary["max_abs"], float(error.max()))
                summary["max_rel"] = max(summary["max_rel"], float((error / a.abs().clamp_min(1e-12)).max()))
                summary["max_scaled_error"] = max(summary["max_scaled_error"], float((error / bound).max()))
                squared += float(error.square().sum())
                stride = max(1, math.ceil(error.numel() / 4096))
                sampled.append(error.flatten()[::stride].numpy())
        else:
            summary["nonfloat_equal"] &= left == right

    compare(reference, actual)
    summary["rms_abs"] = math.sqrt(squared / max(1, summary["elements"]))
    summary["sampled_abs_p99p9"] = float(np.quantile(np.concatenate(sampled), .999)) if sampled else 0.0
    summary["error_statistics_scope"] = "finite differences; nonfinite differences counted separately and fail"
    summary["passed"] = summary["violating_elements"] == 0 and summary["nonfloat_equal"]
    return summary


def audit(model, cfg, components, denominator: float, exposure: dict, run, binding: dict) -> dict:
    """Two leases: baseline8/checkpoint3, then a fresh process executes5 more."""
    from casmi.forward.v4_train import V4TrainStep, immutable_config, restore_rng, rng_state

    binding = binding | {"train_config": immutable_config(cfg), "v4_policy": asdict(model.v4_cfg)}
    initial = {"model": to_cpu(model.state_dict()), "rng": rng_state()}
    model.train()
    owners_per_epoch = int(exposure["eligible_owners"])
    total = int(exposure["total_positive_exposure"])
    steps_per_epoch = int(exposure["batches_per_epoch"])
    warmup = int(exposure.get("warmup_positive", owners_per_epoch))

    def execute(count, state=None):
        model.load_state_dict(initial["model"] if state is None else state["model"], strict=True)
        opts = make_optimizers(model, [p for p in hidden_matrices(model) if p.requires_grad], cfg)
        ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch))
        cursor = {"epoch": 0, "in_epoch": 0, "positive_exposure": 0, "updates": 0}
        restore_rng(initial["rng"] if state is None else state["rng"])
        if state is not None:
            for opt, saved in zip(opts, state["opt"], strict=True):
                opt.load_state_dict(saved)
            device_lrs(opts)
            ema.load_state_dict(state["ema"])
            cursor = dict(state["cursor"])
        step = V4TrainStep(model, cfg, components["shape"], denominator, opts, ema)
        stream = []
        remaining = count
        while remaining:
            with closing(components["batches"](cursor["epoch"], cursor["in_epoch"])) as batches:
                for batch in batches:
                    views = components["shape"].views(batch["buf"].numpy())
                    mask = hashlib.sha256(views["library_drop"].tobytes()).hexdigest()
                    stream.append({"owners": batch["owner_ids"], "library_drop": mask,
                                   "collated_buffer": hashlib.sha256(batch["buf"].numpy()).hexdigest()})
                    set_lr_scale(opts, lr_at(cursor["positive_exposure"], total, warmup, cfg) / cfg.lr)
                    step(batch["buf"])
                    cursor["updates"] += 1
                    cursor["in_epoch"] += 1
                    cursor["positive_exposure"] += batch["n_groups"]
                    remaining -= 1
                    if remaining == 0:
                        break
                else:
                    cursor["epoch"] += 1
                    cursor["in_epoch"] = 0
        torch.cuda.synchronize()
        state = to_cpu({"model": model.state_dict(), "opt": [o.state_dict() for o in opts],
                        "ema": ema.state_dict(), "rng": rng_state(), "cursor": cursor})
        captured = step.graph is not None
        for parameter in model.parameters():
            parameter.grad = None  # release graph-pool gradient ownership before destroying the step
        del step, opts, ema
        gc.collect()
        torch.cuda.empty_cache()
        return state, stream, captured

    stage_path = run / "resume_audit_stage.pt"
    if not stage_path.exists():
        uninterrupted, full_stream, captured_full = execute(8)
        boundary, first_stream, _ = execute(3)
        save_atomic(uninterrupted, run / "resume_audit_reference.pt")
        save_atomic(boundary, run / "resume_audit_boundary.pt")
        save_atomic({"stage": "pending_fresh_process", "binding": binding, "process_id": os.getpid(),
                     "full_stream": full_stream, "first_stream": first_stream, "captured_full": captured_full}, stage_path)
        return {"scope": "functional session-boundary qualification; no quality inference", "pending": True,
                "passed": None, "next_action": "invoke the same command in a fresh <=15-minute lease",
                "stage1_process_id": os.getpid(), "binding": binding, "split": [3, 5]}
    stage = torch.load(stage_path, map_location="cpu", weights_only=False)
    if stage["binding"] != binding:
        raise ValueError("resume audit source/manifest/parent/numerics changed between leases")
    if stage["stage"] == "complete":
        return stage["report"]
    if stage["process_id"] == os.getpid():
        raise RuntimeError("resume qualification requires a new process/session")
    uninterrupted = torch.load(run / "resume_audit_reference.pt", map_location="cpu", weights_only=False)
    restored = torch.load(run / "resume_audit_boundary.pt", map_location="cuda", weights_only=False)
    resumed, next_stream, captured_resume = execute(5, restored)
    rng_equal = {"cpu": torch.equal(uninterrupted["rng"]["cpu"], resumed["rng"]["cpu"]),
                 "cuda": torch.equal(uninterrupted["rng"]["cuda"], resumed["rng"]["cuda"]),
                 "numpy": pickle.dumps(uninterrupted["rng"]["numpy"]) == pickle.dumps(resumed["rng"]["numpy"]),
                 "python": uninterrupted["rng"]["python"] == resumed["rng"]["python"]}
    report = {"scope": "8-update compiled CUDA functional qualification; no quality inference",
              "split": [3, 5], "absolute_tolerance": ABS_TOLERANCE, "relative_tolerance": REL_TOLERANCE,
              "model": tensor_comparison(uninterrupted["model"], resumed["model"]),
              "optimizer": tensor_comparison(uninterrupted["opt"], resumed["opt"]),
              "ema": tensor_comparison(uninterrupted["ema"], resumed["ema"]),
              "stream_equal": stage["full_stream"] == stage["first_stream"] + next_stream,
              "stream_scope": "owner IDs, group library masks, and complete collated buffers",
              "cursor_equal": uninterrupted["cursor"] == resumed["cursor"], "rng_equal": rng_equal,
              "uninterrupted_captured": stage["captured_full"], "resumed_captured": captured_resume,
              "fresh_process": True, "stage1_process_id": stage["process_id"], "stage2_process_id": os.getpid(),
              "binding": binding, "pending": False,
              "numerics": {"matmul_precision": torch.get_float32_matmul_precision(),
                           "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}}
    report["passed"] = (all(report[key]["passed"] for key in ("model", "optimizer", "ema"))
                        and report["stream_equal"] and report["cursor_equal"] and all(rng_equal.values())
                        and stage["captured_full"] and captured_resume)
    stage.update(stage="complete", report=report)
    save_atomic(stage, stage_path)
    return report
