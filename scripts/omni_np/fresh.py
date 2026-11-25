"""Fit a copy-closed Omni backbone from scratch over a repeated, signed native step store."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from casmi import receipt
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.omni import startup, train
from scripts.omni_np.assemble import recipe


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
    inp = train.inputs(cfg, cache=cache)
    forbidden = np.load(blocked, allow_pickle=False)
    if any(np.isin(spec, forbidden).any() for spec in (inp.g.spec, inp.plan.nll.spec, inp.plan.rank.spec)):
        raise ValueError("a planned training acquisition belongs to a held copy component")
    cfg = inp.cfg
    held = cache.open_steps(0)
    held.check(inp.plan, cfg)
    if cfg.boundary != cfg.steps or cfg.arm != "full" or cfg.init:
        raise ValueError("archive must hold a one-phase from-scratch unit fit")
    stamp = {"archive": archive, "cycle_steps": cfg.steps, "schedule_steps": args.updates,
             "fit_binding": inp.fit, "new_acquisition_components": fit_manifest["new_acquisition_components"]}
    print(json.dumps(stamp), flush=True)
    if args.check:
        return
    use_expandable_segments()
    use_blocking_sync()
    train._Bypasses.installed()
    started = time.monotonic()
    state = train.Run(cfg, inp, torch.device("cuda"), held)
    state.schedule_steps = args.updates
    state.schedule.decay = max(1, round(cfg.decay_share * args.updates))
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

            def window(step, rec, tot, _wait, _norms):
                current = done + step - begin + 1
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
    args = ap.parse_args()
    if min(args.pack_pairs, args.updates, args.slice_updates, args.every) <= 0:
        ap.error("batch cap, total updates, slice updates and checkpoint interval must be positive")
    run(args)


if __name__ == "__main__":
    main()
