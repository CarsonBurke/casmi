"""Profile and fit the native Writer V5 on verified V4 roles and clean simulated spectra."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from casmi import receipt, usage
from casmi.aligned.wtrain import Recipe, SignedFit, run
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed

ROOT = Path("data/tmp/writer_v5_v4_20261128")
FORMAT = "casmi-writer-v5-v4-fit-v1"
MAX_UPDATES = 48_000
PROFILE_STEPS = 128


def v5_recipe(roles: Path, synth: Path, synth_analog: Path, workers: int) -> Recipe:
    return Recipe(
        steps=24_000, schedule="wsd", warmup=500, decay=6_000, ema_steps=500,
        eval_every=1_000, cull_warmup=20, cull_patience=4, cull_min_delta=.002,
        workers=workers, lossless=True, energies=True, context=4, context_v2=True,
        formula_head=True, formula_loss_weight=.15, analog_store=str(roles / "analog"),
        synth=str(synth), synth_analog=str(synth_analog),
        synth_focus=str(synth / "heavy_np_focus_rows.npy"), synth_focus_share=.45,
        np_share=.50, public_templates=True, ce_drop_p=.35, single_scan_p=.15,
        min_bucket2_p=.12, heavy_synth_buckets=True, aug_rate=.65,
    )


def _source_inputs(roles: Path, synth: Path, synth_analog: Path) -> dict:
    from scripts.specworld.build_clean_writer_synth import open_synth_analog

    open_synth_analog(roles, synth, synth_analog)
    paths = {
        "roles": roles / "roles.json",
        "writer_pack": roles / "pack/fit_guard.json",
        "analog": roles / "analog/meta.json",
        "held_analogs": roles / "analog/eval_analogs/s1.parquet",
        "synthetic_peaks": synth / "build.json",
        "synthetic_analogs": synth_analog / "meta.json",
    }
    return {key: receipt.file_digest(path) for key, path in paths.items()}


def _state(out: Path, binding: dict) -> dict:
    path = out / "last.pt"
    if not path.is_file():
        return {}
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if saved.get("writer_v5_v4") != binding or saved["step"] != saved["cursor"]:
        raise ValueError("durable Writer state has another fit binding or owner cursor")
    return {name: saved[name] for name in ("step", "selected_step", "culled", "best", "holdout",
                                           "training_owner_count", "unsupported_owners", "steps_per_epoch",
                                           "measured_owner_visits")}


def _committed_reads(out: Path, step: int) -> list[dict]:
    path = out / "dev.jsonl"
    if not path.is_file():
        return []
    lines = path.read_text().splitlines()
    committed = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row["step"] > step:
            break
        if committed and row["step"] <= committed[-1]["step"]:
            raise ValueError("committed Writer selection reads are not strictly ordered")
        committed.append(row)
    if len(committed) != len(lines):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(x + "\n" for x in lines[:len(committed)]))
        tmp.replace(path)
    return committed


def _publish(out: Path, profile: Path, identity: dict, state: dict, recipe: Recipe) -> dict:
    binding = identity["inputs"]
    stop = state["step"]
    reads = _committed_reads(out, stop)
    if not (state["culled"] and stop >= recipe.steps and reads and reads[-1]["step"] == stop and
            reads[-1]["stale_looks"] == recipe.cull_patience):
        raise RuntimeError("selected Writer V5 did not close the held-loss plateau")
    best = min(reads, key=lambda row: row["held_loss"])
    selected = out / "selected" / f"{best['step']:06d}.pt"
    header = torch.load(selected, map_location="cpu", weights_only=False, mmap=True)
    if (state["selected_step"] != best["step"] or state["best"] != best["held_loss"]
            or header["step"] != header["cursor"] or header["step"] != best["step"]
            or header["dev"]["held_loss"] != best["held_loss"] or header.get("writer_v5_v4") != binding
            or header["holdout"] != state["holdout"]):
        raise ValueError("selected checkpoint does not bind the winning held read and resumed state")

    paths = sorted((out / "segments").glob("*.json"))
    active = [json.loads(path.read_text()) for path in paths]
    missing = []
    cursor = 0
    for part in active:
        start, end = part["starting_update"], part["step"]
        if part["inputs"] != binding or not cursor <= start < end <= stop:
            raise ValueError("Writer V5 timing segments overlap or bind another checkpoint lineage")
        if start > cursor:
            missing.append([cursor, start])
        cursor = end
    if cursor < stop:
        missing.append([cursor, stop])
    checkpoint = out / "best.pt"
    temporary = checkpoint.with_suffix(".link")
    temporary.unlink(missing_ok=True)
    temporary.hardlink_to(selected)
    temporary.replace(checkpoint)
    busy_samples = sum(part["warm_gpu_busy_samples"] for part in active)
    warm_steps = sum(part["warm_window_steps"] for part in active)
    report = identity | {
        "profile": False, "plateau_reached": True, "step": stop, "best_step": best["step"],
        "held_loss": best["held_loss"], "measured_epochs_completed": stop // state["steps_per_epoch"],
        "measured_owner_visits": state["measured_owner_visits"], "steps_per_epoch": state["steps_per_epoch"],
        "training_owner_count": state["training_owner_count"], "unsupported_owners": state["unsupported_owners"],
        "outputs": {"generator_checkpoint": receipt.file_digest(checkpoint),
                    "held_loss": receipt.file_digest(out / "dev.jsonl")},
        "warm_profile": receipt.file_digest(profile),
        "segments": [receipt.file_digest(path) for path in paths],
        "timing_gaps": missing,
        "recorded_fit_wall_s": sum(part["fit_wall_s"] for part in active),
        "peak_vram_gib": max((part["peak_vram_gib"] for part in active), default=None),
        "peak_anon_gib": max((part["scope"]["anon_peak_gb"] for part in active), default=None),
        "warm_gpu_busy_pct": (sum(part["warm_gpu_busy_pct"] * part["warm_gpu_busy_samples"]
                                  for part in active if part["warm_gpu_busy_samples"]) / busy_samples
                              if busy_samples else None),
        "warm_wall_ms_per_step": (sum(part["warm_wall_ms_per_step"] * part["warm_window_steps"]
                                     for part in active if part["warm_window_steps"]) / warm_steps
                                 if warm_steps else None),
        "warm_cuda_ms_per_step": (sum(part["warm_cuda_ms_per_step"] * part["warm_window_steps"]
                                     for part in active if part["warm_window_steps"]) / warm_steps
                                 if warm_steps else None),
    }
    receipt.write(out / "fit.json", report)
    for path in (out / "selected").glob("*.pt"):
        path.unlink()
    return report


def _fit_job(args, scope):
    source = _source_inputs(args.roles, args.synth, args.synth_analog)
    recipe = v5_recipe(args.roles, args.synth, args.synth_analog, args.workers)
    config = asdict(recipe)
    profile = args.mode == "profile"
    binding = source | {"recipe": config, "source": receipt.source_digests(),
               "launcher": receipt.file_digest(Path(__file__)), "maximum_updates": MAX_UPDATES}
    identity = {"format": FORMAT, "inputs": binding}
    if not profile:
        prior = json.loads(args.profile.read_text())
        if not (prior.get("format") == FORMAT and prior.get("inputs") == binding and
                prior.get("profile") is True and prior["step"] == PROFILE_STEPS and prior["warm_window_steps"]):
            raise ValueError("fit requires the completed warm profile on the exact bound inputs and recipe")
        if (args.out / "fit.json").exists():
            proof = json.loads((args.out / "fit.json").read_text())
            if (proof.get("inputs") != binding or not proof.get("plateau_reached") or
                    proof["outputs"]["generator_checkpoint"] != receipt.file_digest(args.out / "best.pt")):
                raise ValueError("existing Writer V5 release does not bind this fit and checkpoint")
            return proof
        saved = _state(args.out, binding)
        _committed_reads(args.out, saved.get("step", 0))
        if saved.get("culled"):
            return _publish(args.out, args.profile, identity, saved, recipe)

    options = argparse.Namespace(pack=args.roles / "pack", out=args.out, minutes=args.minutes,
                                 recipe=json.dumps(config), config=None, steps=0, until=args.until)
    report = run(options, signed=SignedFit(binding, MAX_UPDATES, PROFILE_STEPS if profile else 0))
    if report is None:
        return
    report = identity | report | {"profile": profile, "scope": scope.report()}
    if profile:
        receipt.write(args.out / "profile.json", report)
        return report

    segments = args.out / "segments"
    segments.mkdir(exist_ok=True)
    start, stop = report["starting_update"], report["step"]
    if stop <= start:
        raise RuntimeError("signed Writer fit did not advance")
    receipt.write(segments / f"{start:06d}-{stop:06d}.json", report)
    if not report["plateau_reached"]:
        if stop == MAX_UPDATES:
            raise RuntimeError("Writer V5 reached its preregistered limit while the held loss was improving")
        return report
    return _publish(args.out, args.profile, identity, _state(args.out, binding), recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "fit"))
    parser.add_argument("--roles", type=Path, default=ROOT / "roles-wide")
    parser.add_argument("--synth", type=Path, default=ROOT / "synth")
    parser.add_argument("--synth-analog", type=Path, default=ROOT / "synth-analog")
    parser.add_argument("--profile", type=Path, default=ROOT / "profile/profile.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--until", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if (not os.getenv("MLQ_JOB_ID") or not 0 < args.workers < grant() or args.minutes <= 0 or
            args.until < 0 or args.mode == "profile" and args.until):
        parser.error("use the admitted GPU job with one granted CPU besides the worker pool")
    for name in ("roles", "synth", "synth_analog", "profile", "out"):
        setattr(args, name, check_unsealed(getattr(args, name)))
    args.out.mkdir(parents=True, exist_ok=args.mode == "fit")
    with (args.out / ".lease").open("a") as lease, usage.Scope(whole=True) as scope:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = _fit_job(args, scope)
    if result is not None:
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
