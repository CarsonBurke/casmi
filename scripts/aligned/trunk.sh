#!/usr/bin/env bash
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
