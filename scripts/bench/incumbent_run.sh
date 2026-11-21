#!/usr/bin/env bash
# Run one CPU stage or queue one capped GPU stage of the frozen replay.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]
then
    printf 'usage: %s ARM BEGIN END PHASE [GPU-LIMIT-SECONDS]\n' "$0" >&2
    exit 2
fi
arm=$1
start=$2
stop=$3
phase=$4
workers=${CASMI_BENCH_WORKERS:-4}
here=$(cd -- "$(dirname -- "$0")" && pwd)
worktree=$(git -C "$here" rev-parse --show-toplevel)
git_dir=$(git -C "$worktree" rev-parse --path-format=absolute --git-common-dir)
repo=$(dirname -- "$git_dir")
data="$repo/data"
trial="$data/tmp/bench_20261120"
replay="$trial/incumbent/$arm"
printf -v part '%05d-%05d' "$start" "$stop"
w1="$trial/incumbent/runtime-w1"
writer="$trial/incumbent/runtime-c2"
source="$w1/src"
if [[ "$phase" == writer* ]]
then
    source="$writer/src"
fi
if [[ "$phase" == catalogue-q ]]
then
    source="$worktree/src"
fi
work="$replay/$part"
mkdir -p "$work" "$trial/incumbent/compiler"
runtime=(env "PYTHONPATH=$source" PYTHONDONTWRITEBYTECODE=1
    POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    TORCHINDUCTOR_COMPILE_THREADS=2 PYTHONUNBUFFERED=1
    "NUMBA_CACHE_DIR=$trial/incumbent/compiler/numba"
    "TORCHINDUCTOR_CACHE_DIR=$trial/incumbent/compiler/inductor"
    "TRITON_CACHE_DIR=$trial/incumbent/compiler/triton"
    "$repo/.venv/bin/python" "$here/run_priority.py")
command=("$repo/.venv/bin/python" "$here/incumbent_replay.py" "$phase"
    --test "$data/bench/$arm/input-v1/input"
    --reference "$trial/incumbent-reference-v1"
    --hits "$replay/analog-hits"
    --w1 "$w1" --writer "$writer" --work "$work" --start "$start" --stop "$stop"
    --workers "$workers")
if [[ "$phase" == guide ]]
then
    command+=(--guide-isomers "$data/e2s/isomers")
fi
if [[ "$phase" == writer* && "$start" -gt 0 ]]
then
    previous=$(find "$replay" -maxdepth 1 -type d -name "*-${part%-*}" -print)
    if [[ -z "$previous" || ! -f "$previous/writer/writer-rng.npy" ]]
    then
        printf '%s\n' 'Previous tranche writer state is required.' >&2
        exit 1
    fi
    command+=(--writer-rng "$previous/writer/writer-rng.npy")
fi
case "$phase" in
    prepare|bind-base|pack-base|base-cpu|guide|bind-guided|pack-guided|shortlist|pack-forward|readout-pack|rank-stage2|writer-pack|writer-read-post|writer-written-pack|writer-written-post|writer|issue|compare|catalogue-q)
        exec systemd-run --user --scope --property=CPUWeight=idle --property=IOWeight=1 \
            --property="MemoryMax=${CASMI_BENCH_MEMORY_MAX:-6G}" --property=MemorySwapMax=0 \
            "${runtime[@]}" 19 "${command[@]}"
        ;;
    inverse-base|inverse-guided|stage2|readout|writer-read|writer-decode|writer-written-read)
        limit=${5:?GPU phases require a projected lease limit}
        if ((limit < 1 || limit > 900))
        then
            printf '%s\n' 'GPU stage limits must be in 1–900 seconds.' >&2
            exit 2
        fi
        uid=$(id -u)
        parallel=2
        if [[ "$phase" == readout ]]
        then
            parallel=3
        fi
        export PYTHONPATH="$worktree/src"
        exec "$repo/.venv/bin/python" "$here/incumbent_budget.py" \
            --ledger "$trial/incumbent/gpu-leases.json" --name "casmi-bench-$arm-$part-$phase" --limit "$limit" \
            -- --max-parallel-runs "$parallel" --priority 2 --cwd "$worktree" \
            --env "XDG_RUNTIME_DIR=/run/user/$uid" --env "DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus" \
            -- systemd-run --user --scope "${runtime[@]}" 10 "${command[@]}"
        ;;
    *)
        printf 'unknown phase %s\n' "$phase" >&2
        exit 2
        ;;
esac
