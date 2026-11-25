#!/usr/bin/env bash
# Run the registered neighbor-beam comparison from one frozen source tree.
set -euo pipefail
if (( $# != 2 )); then
    printf 'Usage: %s SEALED_SLATES EXPERIMENT_OUTPUT\n' "$0" >&2
    exit 2
fi
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
slates=$(realpath -- "$1")
out=$(realpath -m -- "$2")
cd "$tree"
data=$(realpath data)
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.runner.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

fingerprint=$(sha256sum "$slates/slates.json")
if [[ -e "$out/jobs/inputs.sha256" ]] && [[ $(<"$out/jobs/inputs.sha256") != "$fingerprint" ]]; then
    printf 'The signed source slates changed. Use another output directory.\n' >&2
    exit 1
fi
printf '%s\n' "$fingerprint" > "$out/jobs/inputs.sha256"
source "$tree/scripts/editsearch/c3_feedback_jobs.sh"

beam=(-m scripts.editsearch.c3_neighbor_beam --data "$data" --slates "$slates")
verifier=(-m scripts.editsearch.c3_feedback_verify)

cpu neighbor-first 19m 4.5G "$out/first/draws.json" "${beam[@]}" --out "$out/first" generate
cpu neighbor-first-read 100s 1G "$out/first-read/read.json" "${beam[@]}" --out "$out/first-read" \
    read --ledger "$out/first"
cpu neighbor-first-stage 10m 6G "$out/first-stage/stage.json" "${verifier[@]}" \
    stage-neighbor --data "$data" --ledger "$out/first" --out "$out/first-stage"
gpu neighbor-first-score 15m 5G 11.5 "$out/first-score/scores.json" "${verifier[@]}" \
    score --data "$data" --stage "$out/first-stage" --out "$out/first-score"

proxy_args=()
if [[ -s "$out/proxy/draws.json" ]]; then
    proxy_args=(--proxy "$out/proxy")
fi
cpu neighbor-second 14m 4.5G "$out/second/draws.json" "${beam[@]}" --out "$out/second" \
    generate --first "$out/first" --scores "$out/first-score" "${proxy_args[@]}"
cpu neighbor-second-stage 16m 8G "$out/second-stage/stage.json" "${verifier[@]}" \
    stage-neighbor --data "$data" --ledger "$out/second" --out "$out/second-stage" --reuse "$out/first-score"
gpu neighbor-second-score 24m 6G 11.5 "$out/second-score/scores.json" "${verifier[@]}" \
    score --data "$data" --stage "$out/second-stage" --out "$out/second-score"
cpu neighbor-read 100s 1G "$out/read/read.json" "${beam[@]}" --out "$out/read" \
    read --ledger "$out/second" --first "$out/first" --scores "$out/second-score"
printf '%s\n' "$out/read/read.json"
