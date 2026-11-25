"""Prepare, profile, or train the sealed Omni NP recipe through native entry points."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from casmi import receipt
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.omni import startup, train
from scripts.omni_np.assemble import recipe

PROFILE_STEPS = 50


def record_profile_plan(cfg, cache_path: Path, start: int) -> None:
    cache = startup.Cache(cache_path, cfg)
    plan = cache.load_plan()
    spec = np.r_[plan.nll.spec, plan.rank.spec]
    codes = np.load(Path(cfg.groups) / "spectra/adduct_id.npy", mmap_mode="r", allow_pickle=False)[spec]
    vocab = train.corpus_adducts()
    if np.any(codes < 0) or np.any(codes >= len(vocab)):
        raise ValueError("a planned optimization spectrum lacks a valid adduct")
    counts = np.bincount(codes, minlength=len(vocab))
    staged = cache.open_steps(start, stop=start + PROFILE_STEPS)
    receipt.write(cache_path / "profile-plan.json", {
        "plan": cache.path.name, "steps": len(plan.nll.ends),
        "profile": [start, start + PROFILE_STEPS], "stored_bytes": (staged.path / "steps.bin").stat().st_size,
        "shape_counts": np.bincount(plan.comb_bucket).tolist(),
        "shapes": [asdict(s) for s in plan.comb_shapes], "train_adduct_draws": dict(zip(vocab, counts.tolist(), strict=True)),
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("stage-profile", "stage-fit", "profile", "fit"))
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--profile-start", type=int, default=0)
    ap.add_argument("--pack-pairs", type=int, help="change the batch cap while retaining the sealed unit draws")
    ap.add_argument("--stop-after", type=float, default=0)
    args = ap.parse_args()
    if (args.stage == "fit" or args.resume) and not args.run_dir:
        ap.error("fit and resume require --run-dir")
    cfg = recipe(args.recipe, workers=min(4, grant()), resume=args.resume,
                 run_dir=str(args.run_dir or ""), stop_after=args.stop_after)
    if args.pack_pairs is not None:
        if args.pack_pairs <= 0:
            ap.error("--pack-pairs must be positive")
        cfg = replace(cfg, unit_pair_budget=cfg.unit_pair_budget or cfg.rank_pairs, rank_pairs=args.pack_pairs)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.stage.startswith("stage"):
        profile = args.stage == "stage-profile"
        train.prepare_startup(cfg, args.cache, cursor=args.profile_start if profile else None,
                              stop=args.profile_start + PROFILE_STEPS if profile else None)
        if profile:
            record_profile_plan(cfg, args.cache, args.profile_start)
        return
    use_expandable_segments()
    use_blocking_sync()
    if args.stage == "profile":
        result = train.bench(cfg, args.profile_start, PROFILE_STEPS, profile_steps=0, reads=False,
                             startup_cache=args.cache)
        windows, steady = result["windows"], result["steady"]
        if (sum(w["steps"] for w in windows) != PROFILE_STEPS or
                any(w["edge_overflow"] or w["hit_overflow"] or not math.isfinite(w["nll"]) for w in windows) or
                not math.isfinite(steady["gpu_idle"]) or steady["gpu_idle"] > .2):
            raise SystemExit("the audited profile missed the 50-update, zero-overflow, 80%-busy gate")
        return
    outcome = train.train(cfg, startup_cache=args.cache)
    if outcome["status"] not in ("done", "paused"):
        raise SystemExit(train.EXIT_KILLED)


if __name__ == "__main__":
    main()
