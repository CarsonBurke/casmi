#!/usr/bin/env bash
# branch.sh OUT TRUNK_STATE [RECIPE_OVERRIDES_JSON]: an anneal branch: the trunk's kept state (runs/aligned/trunk/
# step<N>.pt) continued for DECAY (default 3,000) steps under a 1 - sqrt decay to 0, EMA 300, read at its start and
# end; the overrides are the treatment (the control passes none). Exit 75 if the slice paused before the end.
set -euo pipefail
py=/home/marvin/Documents/repositories/casmi/.venv/bin/python
recipe=$($py - "$2" "${3:-}" <<'P'
import json, re, sys
step = int(re.search(r"step(\d+)\.pt$", sys.argv[1]).group(1))
over = json.loads(sys.argv[2] or "{}")
decay = over.pop("decay", 3000)
print(json.dumps({"branch": sys.argv[1], "steps": step + decay, "decay": decay, "min_lr_frac": 0.0, "ema_steps": 300,
                  "eval_every": decay} | over))
P
)
echo "recipe: $recipe"
$py -m casmi.aligned.wtrain --out "$1" --minutes 12.5 --recipe "$recipe"
grep -q '"done": true' "$1/status.json" || { echo "paused before the decay's end: the same command resumes"; exit 75; }
