"""Fit a copy-closed Omni backbone over a signed native step store."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from casmi import receipt
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.omni import startup, train
from scripts.omni_np.assemble import recipe
from scripts.omni_np.v4_likelihood import FORMAT as LIKELIHOOD_FORMAT
from scripts.omni_np.v4_likelihood import MIN_PUBLIC, MIN_SCANS, MIN_STEPS, PLAN_FORMAT
from scripts.omni_np.v4_plan_audit import JOINT_OVERLAP

POSITIVE_OVERLAP = dict.fromkeys(("final_owner_mirror_scans", "held_actual_packed_drawings", "held_owner_acquisitions",
                                  "non_fit_scans", "registry_scans", "s2_members", "wrong_positive_key"), 0)


def validate_parent(checkpoint: Path | None, proof_path: Path | None, plan_path: Path | None,
                    fit_manifest: dict) -> dict | None:
    """Bind a V4 warm start to a completed initializer-free run on its exact sealed corpus."""
    expected = fit_manifest.get("likelihood_parent")
    if expected is None and checkpoint is None and proof_path is None and plan_path is None:
        return None
    if expected is None or checkpoint is None or proof_path is None or plan_path is None:
        raise ValueError("the registered likelihood parent requires its checkpoint, proof and signed plan")
    proof = json.loads(proof_path.read_text())
    checkpoint_id = receipt.file_digest(checkpoint)
    roles = ("corpus", "copy_closure")
    if (proof.get("format") != LIKELIHOOD_FORMAT or proof.get("stage_complete") is not True
            or proof.get("initializer", False) is not None or proof.get("checkpoint") != checkpoint_id
            or expected != {role: proof.get(role) for role in roles}):
        raise ValueError("the likelihood initializer does not complete the registered clean corpus fit")
    audit = proof["audit"]
    dose = audit["fixed_schedule"]
    step = proof["step"]
    if (audit["overlap"] != POSITIVE_OVERLAP or not audit["final_owner_mirror_closure"]
            or type(step) is not int or step < MIN_STEPS
            or type(dose["scans"]) is not int or dose["scans"] < MIN_SCANS
            or type(dose["public_scans"]) is not int or dose["public_scans"] < MIN_PUBLIC):
        raise ValueError("the likelihood initializer misses its audited exposure or training dose")
    ck = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    binding, config = ck["fit_binding"], ck["config"]
    plan = json.loads(plan_path.read_text())
    plan_id = receipt.file_digest(plan_path)
    plan_binding = plan["fit_binding"]
    if (ck["weights"] != "ema" or ck["step"] != step or proof["schedule"] != step or config["steps"] != step
            or config.get("neutral_domain") is not True or config.get("initializer", False) is not None
            or binding != proof["fit_binding"] or binding.get("format") != LIKELIHOOD_FORMAT
            or binding.get("initializer", False) is not None or binding.get("steps") != step
            or expected != {role: binding.get(role) for role in roles}
            or plan.get("format") != PLAN_FORMAT or plan.get("steps") != step or binding.get("plan") != plan_id
            or binding["phase_boundary"] != plan["phase_boundary"]
            or any(binding.get(role) != plan_binding.get(role) for role in (*roles, "members"))
            or plan_binding["overlap"] != POSITIVE_OVERLAP
            or audit["final_owner_mirror_closure"] != plan_binding["final_owner_mirror_closure"]
            or plan["audit"]["fixed_schedule"] != dose
            or not binding["tape"]["bytes"] > 0 or len(binding["tape"]["sha256"]) != 64):
        raise ValueError("the likelihood initializer metadata differs from the completion proof")
    rates = train.kinetics_rates(config, plan["plan_info"]["nll"]["steps_per_epoch_a"], step)
    if not all(math.isfinite(value) and value > 0 for value in rates.values()):
        raise ValueError("the likelihood initializer has invalid terminal learning rates")
    return {"checkpoint": checkpoint_id, "proof": receipt.file_digest(proof_path), "plan": plan_id, "rates": rates}


def validate_joint_plan(proof_path: Path | None, archive: dict, fit: dict,
                        parent_corpus: dict | None, steps: int) -> dict | None:
    if parent_corpus is None and proof_path is None:
        return None
    if parent_corpus is None or proof_path is None:
        raise ValueError("the warm joint fit requires its realized role audit")
    proof = json.loads(proof_path.read_text())
    if (proof.get("format") != "omni-v4-joint-plan-v1" or proof.get("archive") != archive
            or proof.get("fit_binding") != fit or proof.get("parent_corpus") != parent_corpus
            or proof.get("overlap") != JOINT_OVERLAP or proof.get("steps") != steps):
        raise ValueError("the joint optimizer archive does not match its zero-exposure role audit")
    return receipt.file_digest(proof_path)


def profile(state: train.Run, start: int) -> None:
    """Time the real signed warm-start trajectory without advancing its fit cursor."""
    windows = []

    def window(_step, rec, totals, _wait, _norms):
        if totals["edge_overflow"] or totals["hit_overflow"] or totals["nonfinite"]:
            raise ValueError("the warm-start profile encountered a nonfinite update or matching overflow")
        windows.append(rec)

    state.steps("A", start, start + 50, True, window, schedule_offset=-start)
    steady = windows[1:]
    duration = sum(w["steps"] * w["ms_per_step"] for w in steady)
    busy = (1.0 - sum(w["gpu_idle"] * w["steps"] * w["ms_per_step"] for w in steady) / duration
            if duration > 0 else float("nan"))
    print(json.dumps({"profile": windows, "steady_gpu_busy": busy}), flush=True)
    if sum(w["steps"] for w in windows) != 50 or not math.isfinite(busy) or busy < .8:
        raise ValueError("the warm-start native profile missed its update or GPU-busy gate")


def run(args: argparse.Namespace) -> None:
    cfg = recipe(args.recipe, workers=min(4, grant()))
    cfg = replace(cfg, unit_pair_budget=cfg.unit_pair_budget or cfg.rank_pairs, rank_pairs=args.pack_pairs)
    cache = startup.Cache(args.cache, cfg)
    path = cache.path / "manifest.json"
    archive = receipt.file_digest(path)
    if archive["sha256"] != args.archive_sha:
        raise ValueError("the staged plan is not the registered copy-closed archive")
    if not cfg.sealed_fit:
        raise ValueError("a copy-closed initializer-free fit is required")
    fit_path = Path(cfg.sealed_fit)
    fit_manifest = json.loads(fit_path.read_text())
    proof_path = fit_path.with_name("copy-closure.json")
    if receipt.file_digest(proof_path) != fit_manifest.get("new_acquisition_components"):
        raise ValueError("fresh coverage fitting requires the containment-closed acquisition receipt")
    proof = json.loads(proof_path.read_text())
    blocked = fit_path.with_name("blocked-copy-scans.npy")
    if receipt.file_digest(blocked) != proof["blocked"]:
        raise ValueError("the signed containment scan roster changed")
    parent = validate_parent(args.parent, args.parent_proof, args.parent_plan, fit_manifest)
    inp = train.inputs(cfg, cache=cache)
    forbidden = np.load(blocked, allow_pickle=False)
    if any(np.isin(spec, forbidden).any() for spec in (inp.g.spec, inp.plan.nll.spec, inp.plan.rank.spec)):
        raise ValueError("a planned training acquisition belongs to a held copy component")
    cfg = inp.cfg
    held = cache.open_steps(0)
    held.check(inp.plan, cfg)
    joint_proof = validate_joint_plan(args.plan_proof, archive, receipt.file_digest(fit_path),
                                    fit_manifest.get("likelihood_parent", {}).get("corpus"), cfg.steps)
    if cfg.boundary != cfg.steps or cfg.arm != "full" or cfg.init:
        raise ValueError("archive must hold a one-phase from-scratch unit fit")
    stamp = {"archive": archive, "cycle_steps": cfg.steps, "schedule_steps": args.updates,
             "fit_binding": inp.fit, "new_acquisition_components": fit_manifest["new_acquisition_components"]}
    if parent is not None:
        stamp["parent"] = parent
        stamp["joint_plan_proof"] = joint_proof
    print(json.dumps(stamp), flush=True)
    if args.check:
        return
    use_expandable_segments()
    use_blocking_sync()
    train._Bypasses.installed()
    started = time.monotonic()
    state = train.Run(cfg, inp, torch.device("cuda"), held, sealed_parent=args.parent,
                      sealed_parent_lr=parent["rates"] if parent else None)
    state.schedule_steps = args.updates
    state.schedule.decay = train.decay_steps(replace(cfg, steps=args.updates))
    if args.profile_start is not None:
        start = args.profile_start
        if (start < 0 or start + 50 > cfg.steps
                or len(np.unique(inp.plan.comb_bucket[start:start + 50])) != len(inp.plan.comb_shapes)):
            raise ValueError("the registered profile window must cover every native training shape")
        print(json.dumps({"prewarm": state.prewarm(state.phases()) | {"compile": train.compile_record()}}), flush=True)
        profile(state, start)
        return
    live = args.run_dir / "ckpt.pt"
    done = 0
    if args.resume:
        saved = torch.load(live, map_location=state.device, weights_only=False)
        if saved["fresh"] != stamp:
            raise ValueError("resume requires the same archive, holdout and fixed training schedule")
        progress = state.load(saved)
        done = int(progress["step"])
        if not 0 < done < args.updates:
            raise ValueError("live state cursor is outside the unfinished schedule")
        state.gauge_weight.fill_(progress["gauge_weight"])
        state.gauge_sized = True
        train.truncate_jsonl(args.run_dir / "log.jsonl", done)
        del saved
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        receipt.write(args.run_dir / "fresh.json", stamp)
    initial = done
    end = min(done + args.slice_updates, args.updates)
    print(json.dumps({"prewarm": state.prewarm(state.phases()) | {"compile": train.compile_record()}}), flush=True)
    with (args.run_dir / "log.jsonl").open("a") as log:
        while done < end:
            begin = done % cfg.steps
            count = min(cfg.steps - begin, end - done, args.every - done % args.every)

            def window(step, rec, tot, _wait, _norms, schedule_offset=done - begin):
                current = schedule_offset + step + 1
                if tot["edge_overflow"] or tot["hit_overflow"] or tot["nonfinite"]:
                    raise RuntimeError(f"failed native matching or finite-gradient invariant at {current}")
                log.write(json.dumps(rec | {"step": current}) + "\n")
                log.flush()

            state.steps("A", begin, begin + count, True, window, schedule_offset=done - begin)
            done += count
            if done % args.every and done != end:
                continue
            if done % args.every == 0 or done == args.updates:
                with ExitStack() as applied:
                    for ema in state.emas.values():
                        applied.enter_context(ema.applied())
                    train.save_atomic({"model": {k: v.detach().cpu() for k, v in state.net.state_dict().items()},
                                       "weights": "ema", "step": done, "config": asdict(cfg),
                                       "model_config": asdict(inp.model_cfg), "omni": train._omni_record(inp.omni_cfg),
                                       "fit_binding": inp.fit, "fresh": stamp}, args.run_dir / f"ema_{done}.pt")
            progress = {"step": done, "gauge_weight": float(state.gauge_weight)}
            train.save_atomic(state.checkpoint(progress) | {"fresh": stamp, "fit_binding": inp.fit}, live)
    receipt.write(args.run_dir / "result.json", {"status": "done" if done == args.updates else "paused",
                                                 "slice": [initial, done], "step": done, "seconds": time.monotonic() - started,
                                                 **stamp})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--pack-pairs", type=int, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--archive-sha", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, required=True)
    ap.add_argument("--slice-updates", type=int, required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--parent", type=Path)
    ap.add_argument("--parent-proof", type=Path)
    ap.add_argument("--parent-plan", type=Path)
    ap.add_argument("--plan-proof", type=Path)
    ap.add_argument("--profile-start", type=int)
    args = ap.parse_args()
    if min(args.pack_pairs, args.updates, args.slice_updates, args.every) <= 0:
        ap.error("batch cap, total updates, slice updates and checkpoint interval must be positive")
    if args.resume and args.profile_start is not None:
        ap.error("the profile starts at fresh warm weights")
    run(args)


if __name__ == "__main__":
    main()
