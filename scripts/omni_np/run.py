"""Prepare, profile, or train the sealed Omni NP recipe through native entry points."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.omni import train
from scripts.omni_np.assemble import recipe

PROFILE_STEPS = 50


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("stage-profile", "stage-fit", "profile", "fit"))
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--profile-start", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0)
    args = ap.parse_args()
    if (args.stage == "fit" or args.resume) and not args.run_dir:
        ap.error("fit and resume require --run-dir")
    cfg = recipe(args.recipe, workers=min(4, grant()), resume=args.resume,
                 run_dir=str(args.run_dir or ""), stop_after=args.stop_after)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.stage.startswith("stage"):
        profile = args.stage == "stage-profile"
        train.prepare_startup(cfg, args.cache, cursor=args.profile_start if profile else None,
                              stop=args.profile_start + PROFILE_STEPS if profile else None)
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
