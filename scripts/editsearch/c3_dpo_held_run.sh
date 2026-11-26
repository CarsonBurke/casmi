#!/usr/bin/env bash
# Compare held policy draws with the untouched writer and shuffled DPO.
set -euo pipefail
if (( $# != 2 )); then
    printf 'Usage: %s WRITER_RELEASE DISPATCH_ROOT\n' "$0" >&2
    exit 2
fi
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$tree"
release=$(realpath -- "$1")
dispatch=$(realpath -- "$2")
data=$(realpath data)
inputs="$data/tmp/c3_search_20261124/inputs"
context="$dispatch/guarded-context"
reference="$dispatch/held-v3"
pref="$dispatch/preference"
out="$dispatch/dpo-held"
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.held.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")
source "$tree/scripts/editsearch/c3_feedback_jobs.sh"

held=(-m scripts.editsearch.c3_dpo_held)
loop=(-m scripts.editsearch.c3_feedback_loop)
score=(-m scripts.editsearch.c3_feedback_verify)
admission="$out/admission"
cpu dpo-held-admit 80s 2800M "$admission/admission.json" "${held[@]}" admit \
    --data "$data" --inputs "$inputs" --context "$context" --release "$release" --preference "$pref" \
    --baseline "$reference/round1" --prior "$reference/r1" --out "$admission"
for arm in dpo dpo-shuffle; do
    gpu "$arm-held-decode" 7m 3200M 2.75 "$out/$arm/draws.json" "${loop[@]}" decode \
        --inputs "$inputs" --context "$context" --release "$admission/$arm.json" --pool z_np \
        --lane round1 --draws 256 --out "$out/$arm"
done
cpu dpo-held-ledger 18m 5G "$out/ledger/draws.json" "${held[@]}" ledger --admission "$admission" \
    --dpo "$out/dpo" --shuffle "$out/dpo-shuffle" --out "$out/ledger"
cpu dpo-held-geometry 8m 6G "$out/stage/stage.json" "${score[@]}" stage --ledger "$out/ledger" \
    --reuse "$reference/all-scores" --out "$out/stage"
gpu dpo-held-score 8m 6G 10.3 "$out/scores/scores.json" "${score[@]}" score --stage "$out/stage" --out "$out/scores"
cpu dpo-held-read 100s 2600M "$out/read/read.json" "${held[@]}" read --inputs "$inputs" --ledger "$out/ledger" \
    --scores "$out/scores" --out "$out/read"
printf '%s\n' "$out/read/read.json"
