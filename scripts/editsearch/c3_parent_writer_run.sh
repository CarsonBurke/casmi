#!/usr/bin/env bash
# Launch the preregistered matched C3 parent writer fit when the native PMI tapes exist.
set -euo pipefail
if (( $# != 4 )); then
    printf 'Usage: %s PMI_DIR OUT_DIR SNAPSHOT PMI_SERVICE\n' "$0" >&2
    exit 2
fi
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
pmi=$(realpath -m -- "$1")
out=$(realpath -m -- "$2")
snapshot=$3
producer=$4
cd "$tree"
py="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python"
base="$(realpath data/tmp/writer_analog_20261124)"
mkdir -p "$out/jobs"
exec 9>"$out/.run.lock"
flock -n 9

fit="$pmi/fit-pmi/meta.json"
held="$pmi/held-clean-pmi/meta.json"
release="$pmi/release.json"
while [[ ! -s "$fit" || ! -s "$held" || ! -s "$release" ]]; do
    if ! systemctl --user is-active --quiet "$producer"; then
        printf 'The native PMI producer stopped before sealing the paired prompt tapes.\n' >&2
        exit 1
    fi
    sleep 30
done

fit_sha=$(sha256sum "$fit" | cut -d ' ' -f 1)
pmi_release_sha=$(sha256sum "$release" | cut -d ' ' -f 1)
jq -e --arg sha "$pmi_release_sha" '.config.db_source=="pmi" and .inputs.db.pmi.release.sha256==$sha' "$fit" >/dev/null
jq -e --arg sha "$pmi_release_sha" '.config.db_source=="clean-pmi" and .config.db_proof.pmi.release.sha256==$sha' "$held" >/dev/null

follow() {
    local code
    until mlq follow --no-hooks --timeout 50m "$1"; do
        code=$?
        [[ $code == 124 ]] || return "$code"
    done
}

next_resources() {
    jq -ser --arg job "$1" '
      map(select(.exit == 0 and ((.scope.cgroup // "") | contains("mlq-"+$job+"-"))))[-1]
      | select(.gpu_busy_share >= 0.8 and .vram_peak_gib > 0 and .scope.anon_peak_gb > 0)
      | [((.scope.anon_peak_gb*5|ceil)/4), ((.vram_peak_gib*5|ceil)/4)]
      | select(.[0] < 18 and .[1] <= 23.5) | @tsv' "$tree/.snap/rss.jsonl"
}

memory=8
vram=17.5
for arm in mixed measured db; do
    recipe=$(jq -cn --arg arm "$arm" --arg fit "$pmi/fit-pmi" --arg sha "$fit_sha" --arg release "$release" \
        --arg analog "$base/analog_store_v4_clean" '
        {steps:6000,warmup:400,ema_steps:500,eval_every:3000,log_every:100,workers:3,lossless:true,context:4,
         parent_arm:$arm,parent_store:$fit,parent_store_sha256:$sha,parent_initializer:$release,analog_store:$analog}')
    for update in 3000 6000; do
        name="clean-pmi-writer-$arm-$update"
        ticket="$out/jobs/$name"
        if [[ ! -s "$ticket" ]]; then
            response=$("$py" scripts/omni/snap_submit.py "$name" 24m --line c3-iterate --priority 2 \
                --cpus 4 --compile-threads 3 --memory-max "${memory}G" --vram "$vram" --snapshot "$snapshot" -- \
                python -m casmi.aligned.wtrain --pack "$base/wpack2_p128_guarded" --out "$out/$arm" \
                --recipe "$recipe" --until "$update" --minutes 21)
            jq -er '.job' <<< "$response" > "$ticket.tmp"
            mv "$ticket.tmp" "$ticket"
        fi
        job=$(<"$ticket")
        follow "$job"
        if [[ $update == 3000 && ! -s "$out/jobs/clean-pmi-writer-$arm-6000" ]]; then
            jq -e '.steps == 6000 and .step == 3000 and .culled == false' "$out/$arm/status.json" >/dev/null
        fi
        if ! resources=$(next_resources "$job"); then
            printf 'Mixed-parent job %s did not meet the GPU duty cycle or admission envelope.\n' "$job" >&2
            exit 1
        fi
        read -r memory vram <<< "$resources"
    done
    jq -e '.steps == 6000 and .step == 6000 and .done == true and .culled == false' "$out/$arm/status.json" >/dev/null
    [[ -s "$out/$arm/final.pt" ]]
done

cpu() {
    local name=$1 limit=$2 cap=$3 artifact=$4
    shift 4
    if [[ ! -s "$artifact" ]]; then
        (
            cd "$tree/.snap/$snapshot"
            scripts/host/cpujob --mem "$cap" --threads 4 --name "c3-parent-$name" --time-limit "$limit" \
                -- env CUDA_VISIBLE_DEVICES= CASMI_SRC="$PWD/src" "$py" -m scripts.editsearch.c3_parent_writer_eval "$@"
        )
    fi
}

data=$(realpath data)
check="$out/eval-admission.json"
cpu eval-admission 5m 4G "$check" check --fit "$pmi/fit-pmi" \
    --context "$data/tmp/c3_iterate_20261124/measured-context" --held "$pmi/held-clean-pmi" \
    --inputs "$data/tmp/c3_search_20261124/inputs" --retriever-release "$release" --steps 6000 \
    --run "mixed=$out/mixed" --run "measured=$out/measured" --run "db=$out/db" --out "$check"

memory=6
vram=7.5
for arm in mixed measured db; do
    name="clean-pmi-writer-decode-$arm"
    ticket="$out/jobs/$name"
    if [[ ! -s "$ticket" ]]; then
        response=$("$py" scripts/omni/snap_submit.py "$name" 15m --line c3-iterate --priority 2 \
            --cpus 3 --compile-threads 2 --memory-max "${memory}G" --vram "$vram" --snapshot "$snapshot" -- \
            python -m scripts.editsearch.c3_parent_writer_eval decode --check "$check" --arm "$arm" --out "$out/tape-$arm")
        jq -er '.job' <<< "$response" > "$ticket.tmp"
        mv "$ticket.tmp" "$ticket"
    fi
    job=$(<"$ticket")
    follow "$job"
    if [[ $arm != db ]]; then
        if ! resources=$(next_resources "$job"); then
            printf 'Fixed-budget decode %s needs a duty-cycle or admission correction before the next arm.\n' "$job" >&2
            exit 1
        fi
        read -r memory vram <<< "$resources"
    fi
done

cpu eval-chemistry 12m 5G "$out/decoded/meta.json" stage --check "$check" --tape "mixed=$out/tape-mixed" \
    --tape "measured=$out/tape-measured" --tape "db=$out/tape-db" --out "$out/decoded"
cpu eval-late-read 3m 3G "$out/held-read/read.json" read --stage "$out/decoded" --out "$out/held-read"
