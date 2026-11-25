#!/usr/bin/env bash
# Read the direct comparison, then score changed writer bags against it.
set -euo pipefail
if (( $# != 4 )); then
    printf 'Usage: %s BASE_SCORE_JOB WRITER_SERVICE CHECKPOINT PORTFOLIO_ROOT\n' "$0" >&2
    exit 2
fi

tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$tree"
initial_job=$1
writer_service=$2
checkpoint=$(realpath -- "$3")
root=$(realpath -- "$4")
out="$root/writer-verify"
data=$(realpath data)
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.verify-run.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

source "$tree/scripts/editsearch/c3_feedback_jobs.sh"

wait_for_job "$initial_job"
score=(-m scripts.editsearch.c3_neural_score)
input=(--data "$data" --portfolio "$root/portfolio")
cpu neural-isoformer-read 100s 2400M "$root/native-read/read.json" "${score[@]}" read "${input[@]}" \
    --geometry "$root/geometry" --scores "$root/native" --out "$root/native-read"

while [[ ! -s "$root/writer/ledger.json" ]]; do
    if ! systemctl --user is-active --quiet "$writer_service"; then
        [[ -s "$root/writer/ledger.json" ]] && break
        exit 1
    fi
    touch -- "$snapshot"
    sleep 5
done

input+=(--writer "$root/writer")
cpu neural-expanded-geometry 8m 5G "$out/geometry/geometry.json" "${score[@]}" prepare "${input[@]}" \
    --reuse "$root/geometry" "$root/native" --out "$out/geometry"
gpu neural-expanded-score 12m 5.5G 17.5 "$out/native/native.json" "${score[@]}" score --geometry "$out/geometry" \
    --checkpoint "$checkpoint" --admission "$root/e2e-perm.json" --out "$out/native"
cpu neural-expanded-read 120s 2800M "$out/read/read.json" "${score[@]}" read "${input[@]}" \
    --geometry "$out/geometry" --scores "$out/native" --out "$out/read"
printf '%s\n' "$out/read/read.json"
