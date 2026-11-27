"""Fit the frozen-observation Forward-v3.1 drawing by weighting comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from scripts.forward_v3.score import checked_endpoint as checked_parent
from scripts.forward_v3.train import CE_MISSING, SEED, ce_drop_mask, check_admission, order_for, run_resident
from scripts.omni_np.fitrows import SCAN_META
from scripts.path_ion_full.audit import open_audit

FORMAT = "forward-v31-frozen-observation-factorial-v1"
EPOCHS, LR = 3, 1e-4
CHECKPOINT = "7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca"
PARENT = Path("runs/forward/v31-peak-long")
AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
FEATURES = Path("data/tmp/forward_v3_20261126/fit-peak-features")
ADMISSION = Path("data/tmp/forward_v3_20261126/admission/receipt.json")
COMPARISON = Path("data/tmp/codex_fwd_gap_20261126/drawing-fit")
DRAWINGS = {"native": "canonical", "original": "corpus"}
WEIGHTING = ("scan", "owner")
OBSERVATION_KERNEL = {"offset_ppm", "log_sigma_ppm", "log_sigma_abs"}


def byte_sha(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def frozen_observation(weights):
    """The peak gate reuses cond, so exact gate freezing requires both modules."""
    names = sorted(name for name in weights if name in OBSERVATION_KERNEL or name.startswith(("cond.", "peak_noise.")))
    if (not OBSERVATION_KERNEL.issubset(names) or not any(n.startswith("cond.") for n in names)
            or not any(n.startswith("peak_noise.") for n in names)):
        raise ValueError("checkpoint is missing a learned acquisition or measurement parameter")
    result = {}
    for name in names:
        value = weights[name]
        result[name] = {"dtype": str(value.dtype), "shape": list(value.shape),
                        "sha256": byte_sha(value.detach().reshape(-1).view(torch.uint8).numpy())}
    return result


def fit_weights(owners, weighting):
    """Give every fit owner equal total mass while preserving every scan exactly once."""
    if weighting == "scan":
        return np.ones(len(owners), dtype=np.float32)
    if weighting != "owner":
        raise ValueError("unknown fit weighting")
    _, inverse, counts = np.unique(owners, return_inverse=True, return_counts=True)
    weights = ((len(owners) / len(counts)) / counts[inverse]).astype(np.float32)
    if not np.isclose(weights.sum(dtype=np.float64), len(owners), rtol=1e-7, atol=0):
        raise ValueError("owner weighting changed the positive corpus total loss mass")
    return weights


def prepare(comparison, audit, drawing, weighting):
    from scripts.fwd_gap.draw_fit import open_drawing_fit

    guard = open_audit(audit)
    original_path = Path(guard["epoch"]["path"])
    base, per_epoch, scans, sidecar = check_admission(audit, original_path, FEATURES, ADMISSION)
    lanes = open_drawing_fit(comparison, audit)
    alternatives = [lanes[name] for name in DRAWINGS.values()]
    if (not np.array_equal(alternatives[0].roster, base.roster)
            or any(not (np.array_equal(lane.roster[:, 1], base.roster[:, 1])
                        and np.array_equal(lane.step_scan_count, base.step_scan_count)
                        and np.array_equal(lane.steps.bucket, base.steps.bucket)
                        and lane.adducts == base.adducts
                        and lane.shapes == alternatives[0].shapes and lane.hits == alternatives[0].hits)
                   for lane in alternatives)):
        raise ValueError("factorial lanes do not preserve the common scan slots, step order and layout")
    epoch = lanes[DRAWINGS[drawing]]
    saved, baseline = checked_parent(PARENT, audit)
    parent = saved["config"]
    if (baseline["checkpoint"]["sha256"] != CHECKPOINT or parent["fit_peak_features"] != sidecar.digest
            or parent["epoch_tape"] != base.receipt or parent["endpoint_admission"] != receipt.file_digest(ADMISSION)
            or parent["model"]["noise_gate"] != "peak"):
        raise ValueError("factorial initializer differs from the sealed v3.1 peak endpoint")
    scan_path = Path("data") / SCAN_META
    scan_receipt = receipt.file_digest(scan_path)
    if scan_receipt != guard["inputs"][str(scan_path)]:
        raise ValueError("owner weighting does not bind exact guarded physical scan metadata")
    physical = epoch.roster[:, 1]
    source = pl.read_parquet(scan_path, columns=["mol_id"])["mol_id"].to_numpy()
    owners = source[physical]
    n_owners = int(np.unique(owners).size)
    if (n_owners != guard["fit_binding"]["inventory_owners"]
            or not np.array_equal(owners, lanes["corpus"].roster[:, 0])):
        raise ValueError("drawing and weighting lanes lost a physical owner")
    weights = fit_weights(owners, weighting)
    offset = (parent["initializer"]["prior_updates"] + saved["step"]) // per_epoch
    schedule = np.stack([order_for(base, e, offset=offset) for e in range(EPOCHS)])
    shared = {
        "physical_scans": byte_sha(physical), "physical_owners": byte_sha(owners),
        "step_scan_counts": byte_sha(epoch.step_scan_count), "bucket_assignments": byte_sha(epoch.steps.bucket),
        "scan_metadata": scan_receipt, "owners": n_owners,
        "ce_drop_by_scan": [byte_sha(np.packbits(ce_drop_mask(physical, e))) for e in range(EPOCHS)],
        "schedule": byte_sha(schedule), "schedule_offset": offset,
    }
    frozen = frozen_observation(saved["weights"])
    config = {
        "format": FORMAT, "axis": {"drawing": drawing, "weighting": weighting}, "model": parent["model"],
        "adducts": list(epoch.adducts), "epoch_tape": epoch.receipt, "guard": parent["guard"],
        "endpoint_admission": parent["endpoint_admission"], "fit_peak_features": sidecar.digest,
        "comparison": receipt.file_digest(comparison / "admission.json"), "comparison_dir": str(comparison.resolve()),
        "initializer": {"run": str(PARENT.resolve()), "checkpoint": baseline["checkpoint"],
                        "result": receipt.file_digest(PARENT / "result.json"), "prior_updates": saved["step"]},
        "epochs": EPOCHS, "steps_per_epoch": per_epoch, "fixed_steps": EPOCHS * per_epoch, "fit_scans": scans,
        "seed": SEED, "lr": LR, "ce_missing": CE_MISSING, "peak_features": "native14",
        "shared": shared, "weights": {"sha256": byte_sha(weights), "min": float(weights.min()),
                                       "max": float(weights.max()), "sum": float(weights.sum(dtype=np.float64))},
        "frozen": frozen, "trainable": sorted(set(saved["weights"]) - frozen.keys()),
    }
    return config, epoch, sidecar, saved, schedule, weights


def checked_endpoint(run: Path, audit: Path) -> tuple[dict, dict]:
    """Release only a complete, signed factorial endpoint with unchanged observation tensors."""
    filename = run / "ema_fixed.pt"
    finish = json.loads((run / "result.json").read_text())
    if (finish["format"] != FORMAT or finish["profile"] or finish["checkpoint"] != receipt.file_digest(filename)
            or finish["guard"] != receipt.file_digest(audit)
            or finish["schedule"] != receipt.file_digest(run / "schedule.npy")):
        raise ValueError("factorial checkpoint has no complete sealed training receipt")
    saved = torch.load(filename, map_location="cpu", weights_only=True)
    config = saved["config"]
    axis = config["axis"]
    if axis["drawing"] not in DRAWINGS or axis["weighting"] not in WEIGHTING:
        raise ValueError("factorial checkpoint has invalid treatment axes")
    declared, _, _, _, schedule, _ = prepare(
        Path(config["comparison_dir"]), audit, axis["drawing"], axis["weighting"],
    )
    if (config != declared or config != json.loads((run / "config.json").read_text())
            or not np.array_equal(np.load(run / "schedule.npy", allow_pickle=False), schedule)
            or not saved["step"] == finish["step"] == config["fixed_steps"]
            or finish["epoch_draws"] != [config["fit_scans"]] * EPOCHS
            or finish["distinct_scans"] != config["fit_scans"] or finish["epoch_tape"] != config["epoch_tape"]
            or finish["updates"]["adamw"] != finish["step"] or finish["updates"]["ema"] != finish["step"]
            or finish["updates"]["parameters"] != len(config["trainable"])
            or finish["frozen"] != config["frozen"] or frozen_observation(saved["weights"]) != config["frozen"]):
        raise ValueError("factorial checkpoint changed a sealed observation, schedule or treatment")
    return saved, finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--drawing", choices=DRAWINGS, required=True)
    parser.add_argument("--weighting", choices=WEIGHTING, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not args.check and args.out is None:
        parser.error("training requires an output directory")
    config, epoch, sidecar, saved, schedule, weights = prepare(args.comparison, args.audit, args.drawing, args.weighting)
    if args.check:
        print(json.dumps(config, sort_keys=True))
        return
    run_resident(epoch, sidecar, args.out, args.workers, args.profile, config, schedule, saved=saved,
                 scan_weights=weights, freeze=tuple(config["frozen"]))


if __name__ == "__main__":
    main()
