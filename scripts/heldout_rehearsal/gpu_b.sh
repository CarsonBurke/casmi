#!/usr/bin/env bash
# GPU run B of the held-out rehearsal: every guided-evidence shard of the guided plan, the guided-evidence merge,
# then the panel's Stage-2 evidence (held-out ranker_guided, top-500, forward, readout) in the composed runtime.
set -euo pipefail
R=/home/marvin/Documents/repositories/casmi
D=$R/data/tmp/heldout_rehearsal_20261108
H=$R/scripts/heldout_rehearsal
shards=$("$R/.venv/bin/python" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["shards"]))' "$D/phases/guided-plan/plan.json")
for ((i = 0; i < shards; i++)); do "$H/rehearse.sh" guided-evidence-shard --shard "$i"; done
"$H/rehearse.sh" guided-evidence
cd "$D/runtime"
PYTHONPATH=$D/runtime/src POLARS_MAX_THREADS=16 TMPDIR=/var/tmp exec "$R/.venv/bin/python" "$H/panel.py" evidence \
  --population "$D" --phases "$D/phases" --release "$D/runtime" --out "$D/panel" \
  --curated "$R/data/db/curated_flags.parquet"
