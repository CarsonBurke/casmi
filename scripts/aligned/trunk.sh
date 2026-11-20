#!/usr/bin/env bash
# trunk.sh OUT [RECIPE_OVERRIDES_JSON [WTRAIN_ARGS ...]]: one slice (<= 12.5 min) of a from-scratch WSD writer trunk; the same command
# resumes it. Recipe: c5's data recipe (wpack2 + synth2, np_share .85, NorMuon + AdamW, wd .01 / .05, c5's writer
# configuration = the default) at the from-scratch rates of w0/ws0 (3e-4 / .005, warmup 500), constant after the
# warm-up (the nominal decay at 60k is never reached), state kept every 3,000 steps for branches.
set -euo pipefail
py=/home/marvin/Documents/repositories/casmi/.venv/bin/python
recipe=$($py - "${2:-}" <<'P'
import json, sys
r = {"steps": 60000, "schedule": "wsd", "decay": 3000, "min_lr_frac": 0.0, "lr": 3e-4, "muon_lr": 0.005, "warmup": 500,
     "weight_decay": 0.01, "muon_wd": 0.05, "optimizer": "normuon", "ema_steps": 1000, "eval_every": 3000,
     "keep_every": 3000, "log_every": 100, "workers": 4, "synth": "data/aligned/synth2", "np_share": 0.85, "seed": 0,
     "cull_patience": 1000}
print(json.dumps(r | json.loads(sys.argv[1] or "{}")))
P
)
echo "recipe: $recipe"
exec $py -m casmi.aligned.wtrain --out "$1" --minutes 12.5 --recipe "$recipe" "${@:3}"
