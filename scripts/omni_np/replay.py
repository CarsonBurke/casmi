"""Continue a sealed native Omni fit using a signed, already-collated update stream."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import torch

from casmi import receipt
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.omni import startup, train
from scripts.omni_np.assemble import recipe

# The archived V1 plan predates a new reader-only slot return, a validity
# tensor consumed by IsoFormer, and a forward-inference-only budget argument.
V1_SOURCE_CHANGES = frozenset({"omni/data.py", "e2s/gpumatch.py", "forward/score.py"})


def verified_archive(path: Path, cfg: train.OConfig, digest: str) -> startup.Cache:
    manifest = path / "manifest.json"
    if receipt.file_digest(manifest)["sha256"] != digest:
        raise ValueError("expected the exact registered archive manifest")
    saved = json.loads(manifest.read_text())["binding"]
    cache = startup.Cache(path.parent, cfg)
    now = cache.binding
    if any(now[key] != saved[key] for key in now if key != "source"):
        raise ValueError("the archive recipe, bound training inputs or runtime versions changed")
    changed = {p for p in now["source"].keys() | saved["source"].keys()
               if now["source"].get(p) != saved["source"].get(p)}
    if changed - V1_SOURCE_CHANGES:
        raise ValueError(f"unreviewed changes to archived training sources: {sorted(changed)}")
    cache.path, cache.binding = path, saved
    return cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--pack-pairs", type=int, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--archive-sha", required=True)
    ap.add_argument("--live", type=Path, required=True)
    ap.add_argument("--live-sha", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--rate-scale", type=float, required=True)
    ap.add_argument("--check", action="store_true", help="verify the archive and parent on the CPU")
    args = ap.parse_args()
    if args.updates <= 0 or args.every <= 0 or not 0 < args.rate_scale <= 1 or args.pack_pairs <= 0:
        ap.error("require positive update counts and batch budget, with rate-scale in (0, 1]")

    cfg = recipe(args.recipe, workers=min(4, grant()))
    cfg = replace(cfg, unit_pair_budget=cfg.unit_pair_budget or cfg.rank_pairs, rank_pairs=args.pack_pairs)
    cache = verified_archive(args.archive, cfg, args.archive_sha)
    inp = train.inputs(cfg, cache=cache)
    cfg = inp.cfg
    stored = cache.open_steps(0)
    stored.check(inp.plan, cfg)
    if not cfg.sealed_fit or cfg.boundary != cfg.steps or cfg.arm != "full":
        raise ValueError("replay requires a one-phase sealed group-unit fit")

    parent = receipt.file_digest(args.live)
    if parent["sha256"] != args.live_sha:
        raise ValueError("expected the registered sealed live parent")
    ck = torch.load(args.live, map_location="cpu", mmap=True, weights_only=False)
    state = ck["state"]
    original = train.OConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["config"].items()})
    if (ck.get("fit_binding") != inp.fit or original.sealed_fit != cfg.sealed_fit or
            cfg.omni(inp.model_cfg, inp.omni_cfg.adducts) != original.omni(inp.model_cfg, inp.omni_cfg.adducts)):
        raise ValueError("live parent does not address the same audited fit and native model")
    if state["step"] <= 0 or not math.isfinite(state["gauge_weight"]) or state["gauge_weight"] <= 0:
        raise ValueError("the live parent lacks a fitted gauge and update count")
    stamp = {"parent": parent, "parent_step": int(state["step"]), "archive": receipt.file_digest(cache.path / "manifest.json"),
             "fit_binding": inp.fit, "updates": args.updates, "cycle_steps": cfg.steps,
             "rate_scale": args.rate_scale, "gauge_weight": float(state["gauge_weight"])}
    print(json.dumps(stamp), flush=True)
    if args.check:
        return

    use_expandable_segments()
    use_blocking_sync()
    train._Bypasses.installed()
    start = time.monotonic()
    run = train.Run(cfg, inp, torch.device("cuda"), stored)
    del ck
    run.load(torch.load(args.live, map_location=run.device, weights_only=False))
    run.gauge_weight.fill_(stamp["gauge_weight"])
    run.gauge_sized = True
    run.alpha.fill_(cfg.alphas[state["alpha_i"]])
    # A single rate for the entire replay. The registered optimizer state and EMA
    # continue in place. Warmup and decay from V1's completed schedule stay off.
    run.warmup = 0
    run.schedule.min_lr_frac = 1.
    run.schedule.lr *= args.rate_scale
    for opt in run.all_opts:
        for g in opt.param_groups:
            g["base_lr"] *= args.rate_scale
    args.run_dir.mkdir(parents=True, exist_ok=False)
    receipt.write(args.run_dir / "replay.json", stamp)
    print(json.dumps({"prewarm": run.prewarm(run.phases()) | {"compile": train.compile_record()}}), flush=True)

    with (args.run_dir / "log.jsonl").open("w") as log:
        done = 0
        while done < args.updates:
            begin = done % cfg.steps
            count = min(cfg.steps - begin, args.updates - done, args.every - done % args.every)
            # Run.steps numbers data and callbacks by the already staged cycle.
            def window(step, rec, tot, _wait, _norms):
                advanced = done + step - begin + 1
                if tot["edge_overflow"] or tot["hit_overflow"] or tot["nonfinite"]:
                    raise RuntimeError(f"failed native matching or finite-loss invariant at {advanced}")
                log.write(json.dumps(rec | {"step": stamp["parent_step"] + advanced, "replay_step": advanced}) + "\n")
                log.flush()

            run.steps("A", begin, begin + count, True, window)
            done += count
            if done % args.every and done < args.updates:
                continue
            step = stamp["parent_step"] + done
            with ExitStack() as applied:
                for ema in run.emas.values():
                    applied.enter_context(ema.applied())
                train.save_atomic({"model": {k: v.detach().cpu() for k, v in run.net.state_dict().items()},
                                   "weights": "ema", "step": step, "config": asdict(cfg),
                                   "model_config": asdict(inp.model_cfg), "omni": train._omni_record(inp.omni_cfg),
                                   "fit_binding": inp.fit, "replay": stamp}, args.run_dir / f"ema_{step}.pt")
    receipt.write(args.run_dir / "result.json", {"status": "done", "step": stamp["parent_step"] + done,
                                                 "seconds": time.monotonic() - start, **stamp})


if __name__ == "__main__":
    main()
