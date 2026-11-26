#!/usr/bin/env bash
# Compare the sealed synthetic writer against the archival measured prompt tape.
set -euo pipefail
if (( $# != 6 )); then
    printf 'Usage: %s SYNTH_RELEASE SHA256 V2_RELEASE PORTFOLIO_ROOT VERIFIER_CHECKPOINT OUTPUT\n' "$0" >&2
    exit 2
fi

tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$tree"
release=$(realpath -- "$1")
expected=$2
baseline=$(realpath -- "$3")
control=$(realpath -- "$4")
checkpoint=$(realpath -- "$5")
out=$(realpath -m -- "$6")
data=$(realpath data)
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.synth-run.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

source "$tree/scripts/editsearch/c3_feedback_jobs.sh"

pair=(-m scripts.editsearch.c3_neural_synth)
writer=(-m scripts.editsearch.c3_neural_writer)
score=(-m scripts.editsearch.c3_neural_score)
admission="$out/admission.json"
cpu synth-admit 80s 2200M "$admission" "${pair[@]}" admit --path "$release" --expected "$expected" \
    --baseline "$baseline" --root "${data%/data}" --out "$admission"
actual_release=$(sha256sum -- "$release")
actual_baseline=$(sha256sum -- "$baseline")
[[ ${actual_release%% *} == "$expected" ]] || { printf 'Unexpected synthetic release digest.\n' >&2; exit 1; }
jq -e --arg release "$expected" --arg baseline "${actual_baseline%% *}" \
    '.inputs.release.sha256 == $release and .inputs.baseline.sha256 == $baseline' "$admission" >/dev/null
prompt=(--prompts "$control/prompts" --release "$release")
load=(--data "$data" --synth-admission "$admission" "${prompt[@]}")
profile="$out/profile.json"
parts="$out/parts"
gpu synth-writer-profile 3m 3900M 13.25 "$profile" -m scripts.editsearch.c3_neural_writer_profile \
    "${load[@]}" --out "$profile"
jq -e '.config.pass' "$profile" >/dev/null || { printf 'Synthetic writer missed decoder qualification.\n' >&2; exit 1; }
full_vram=$(jq -er '.config.full_vram' "$profile")
gpu synth-writer-decode 6m 3900M "$full_vram" "$parts/done.json" "${writer[@]}" decode \
    "${load[@]}" --profile "$profile" --out "$parts"
cpu synth-writer-assemble 75s 1500M "$out/tape/draws.json" "${writer[@]}" assemble \
    "${prompt[@]}" --parts "$parts" --out "$out/tape"
cpu synth-writer-ledger 14m 5200M "$out/writer/ledger.json" "${writer[@]}" ledger \
    --portfolio "$control/portfolio" --prompts "$control/prompts" --tape "$out/tape" \
    --reuse-drawing-keys "$control/writer" --out "$out/writer"

input=(--data "$data" --portfolio "$control/portfolio" --writer "$out/writer")
cpu synth-writer-geometry 5m 5300M "$out/geometry/geometry.json" "${score[@]}" prepare "${input[@]}" \
    --reuse "$control/writer-verify/geometry" "$control/writer-verify/native" --out "$out/geometry"
gpu synth-writer-score 6m 5.5G 6.0 "$out/native/native.json" "${score[@]}" score --geometry "$out/geometry" \
    --checkpoint "$checkpoint" --admission "$control/e2e-perm.json" --out "$out/native"
cpu synth-writer-read 120s 2800M "$out/read/read.json" "${score[@]}" read "${input[@]}" \
    --geometry "$out/geometry" --scores "$out/native" --out "$out/read"
cpu synth-writer-pair 80s 1800M "$out/compare/read.json" "${pair[@]}" compare --data "$data" \
    --baseline "$control" --treatment "$out" --admission "$admission" --out "$out/compare"
printf '%s\n' "$out/compare/read.json"
