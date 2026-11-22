#!/usr/bin/env bash
# S2-ft: train the 11 arms in sequence in one job (one store load per arm, one warm compile cache), each checked by
# arm_check.py against its config before the next starts. An arm whose checkpoint fails the check stops the job, so
# nothing downstream reads it. A finished, checked arm is skipped on a rerun.
# usage: run_arms.sh CONFIG_DIR STEPS [ARM ...]   (default: every arm, control first)
set -euo pipefail
configs=$1 steps=$2
shift 2
arms=("$@")
((${#arms[@]})) || arms=(control f0 f1 f2 f3 f4 r1-f0 r1-f1 r1-f2 r1-f3 r1-f4)
here=$(cd "$(dirname "$0")" && pwd)
# the trainer of the tree this script is in (release, release_per_batch), whatever casmi the environment installs
export CASMI_SRC=$(cd "$here/../../../src" && pwd)
python -c 'import casmi, sys; from casmi.inverse.train import InverseTrainConfig as C
assert casmi.__file__.startswith(sys.argv[1]), casmi.__file__
assert hasattr(C(), "release") and hasattr(C(), "release_per_batch")
print("trainer", casmi.__file__)' "$CASMI_SRC"
for arm in "${arms[@]}"; do
    config=$configs/$arm.json
    run=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_dir"])' "$config")
    if [[ -f $run/ARM_CHECK_OK ]]; then
        echo "== $arm: checked earlier, skipped"
        continue
    fi
    echo "== $arm: $(date -Is)"
    python -m casmi.inverse.train --config "$config"
    python "$here/arm_check.py" "$run" "$config" "$steps"
    touch "$run/ARM_CHECK_OK"
done
echo "== all arms checked: $(date -Is)"
