#!/usr/bin/env bash
# Resume the exact registered C3 PMI recipe only after its production slice qualifies.
set -euo pipefail
if (( $# != 3 )); then
    printf 'Usage: %s EXPERIMENT_ROOT FIRST_JOB TRAIN_SNAPSHOT\n' "$0" >&2
    exit 2
fi
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=$(realpath -- "$1")
first=$2
train_snapshot=$3
cd "$tree"
data=$(realpath data)
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p "$out/jobs"
exec 9>"$out/.pipeline.lock"
flock -n 9
recipe='{"steps":9000,"warmup":500,"ema_steps":500,"eval_every":3000,"log_every":100,"workers":3,"lossless":true}'
benchmark_env=()
if [[ -v TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER ]]; then
    benchmark_env=(--env "TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER=$TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER")
fi

follow() {
    local code
    until mlq follow --no-hooks --timeout 50m "$1"; do
        code=$?
        [[ $code == 124 ]] || return "$code"
    done
}

submit() {
    local name=$1 budget=$2 memory=$3 vram=$4 snapshot=$5
    shift 5
    local ticket="$out/jobs/$name" response
    if [[ ! -s "$ticket" ]]; then
        response=$("$py" scripts/omni/snap_submit.py "$name" "$budget" --line c3-iterate --priority 2 \
            --cpus 4 --compile-threads 3 --memory-max "$memory" --vram "$vram" --snapshot "$snapshot" \
            "${benchmark_env[@]}" -- python "$@")
        jq -er '.job' <<< "$response" > "$ticket.tmp"
        mv "$ticket.tmp" "$ticket"
    fi
    cat "$ticket"
}

qualified_resources() {
    local job=$1 next=$2
    jq -ser --arg job "$job" --argjson next "$next" '
        map(select(.exit == 0 and ((.scope.cgroup // "") | contains("mlq-"+$job+"-"))))[-1]
        | select(.gpu_busy_share >= 0.8 and .vram_peak_gib > 0 and .scope.anon_peak_gb > 0)
        | [((.scope.anon_peak_gb*5|ceil)/4), ((.vram_peak_gib*5|ceil)/4), $next]
        | select(.[0] < 18 and .[1] <= 23.5)
        | @tsv' "$tree/.snap/rss.jsonl"
}

previous=$first
for next in 6000 9000; do
    follow "$previous"
    if ! resources=$(qualified_resources "$previous" "$next"); then
        printf 'Training job %s lacks a successful >=80%% busy profile within reservation limits.\n' "$previous" >&2
        exit 1
    fi
    read -r memory vram update <<< "$resources"
    printf -v name 'pmi-retriever-fit%02d' "$((update / 3000))"
    if [[ ! -s "$out/jobs/$name" ]]; then
        jq -e --argjson step "$((update - 3000))" '.step == $step and .steps == 9000 and .culled == false' \
            "$out/run/status.json" > /dev/null
    fi
    previous=$(submit "$name" 20m "${memory}G" "$vram" "$train_snapshot" \
        -m casmi.aligned.wtrain --pack "$out/fit" --out "$out/run" --recipe "$recipe" --until "$update" --minutes 17)
done
follow "$previous"
qualified_resources "$previous" 9000 > /dev/null

# The scorer is frozen separately from the original training snapshot.
if [[ ! -s "$out/jobs/score-snapshot" ]]; then
    "$py" -c 'from scripts.omni.snap_submit import snapshot; print(snapshot().name)' > "$out/jobs/score-snapshot"
fi
score_snapshot=$(<"$out/jobs/score-snapshot")
cpu() {
    local name=$1 cap=$2 artifact=$3
    shift 3
    if [[ ! -s "$artifact" ]]; then
        (
            cd "$tree/.snap/$score_snapshot"
            scripts/host/cpujob --mem "$cap" --threads 4 --name "c3-iterate-$name" --time-limit 5m \
                -- env CUDA_VISIBLE_DEVICES= CASMI_SRC="$PWD/src" "$py" "$@"
        )
    fi
}
cpu pmi-retriever-release 3.5G "$out/release.json" \
    -m scripts.editsearch.c3_parent_pmi_fit seal --pack "$out/fit" --run "$out/run" --out "$out/release.json"
if [[ ! -s "$out/ranks/meta.json" ]]; then
    score_job=$(submit pmi-parent-rank 6m 4G 5 "$score_snapshot" \
        -m scripts.editsearch.c3_parent_pmi_score score --prepared "$out/score-inputs" \
        --release "$out/release.json" --out "$out/ranks")
    follow "$score_job"
fi

c3="$data/tmp/c3_search_20261124/inputs"
base="$data/tmp/writer_analog_20261124"
cpu pmi-parent-fit-tape 3.5G "$out/fit-pmi/meta.json" \
    -m scripts.editsearch.c3_mixed_pack --data "$data" --pack "$base/wpack2_p128_guarded" --c3 "$c3/panels.json" \
    --analog "$base/analog_store_v4_clean/meta.json" --db-source pmi --rank-archive "$out/ranks" --out "$out/fit-pmi"
cpu pmi-parent-held-tape 3.5G "$out/held-clean-pmi/meta.json" \
    -m scripts.editsearch.c3_mixed_held --data "$data" --c3 "$c3" --iso "$data/tmp/iso_rag_20261124" \
    --context "$data/tmp/c3_iterate_20261124/measured-context" --db-source clean-pmi --rank-archive "$out/ranks" \
    --out "$out/held-clean-pmi"
printf '%s\n' "$out/fit-pmi/meta.json" "$out/held-clean-pmi/meta.json"
