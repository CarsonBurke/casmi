#!/usr/bin/env bash
# Run the registered z_np comparison. CPU payload work and GPU stages have separate leases.
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    printf 'Usage: %s WRITER_RELEASE OUTPUT [ALREADY_SIGNED_ROUND1_TAPE]\n' "$0" >&2
    exit 2
fi
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$tree"
release=$(realpath -- "$1")
out=$(realpath -m -- "$2")
inputs=$(realpath data/tmp/c3_search_20261124/inputs)
context=$(realpath data/tmp/c3_iterate_20261124/measured-context)
round1="$out/round1"
tape=()
if (( $# == 3 )); then
    round1=$(realpath -- "$3")
    tape=(--tape "$round1")
fi
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.runner.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

# On resume, refuse mixing runs even if the first completed artifacts exist.
fingerprint=$(sha256sum "$release" "$context/context.json" "$inputs/manifest.json")
if (( ${#tape[@]} )); then
    fingerprint+=$(sha256sum "$round1/draws.json")
fi
if [[ -f "$out/jobs/inputs.sha256" ]]; then
    [[ $(<"$out/jobs/inputs.sha256") == "$fingerprint" ]] || {
        printf 'Writer, prompt or query receipt changed. Use a fresh output directory.\n' >&2
        exit 1
    }
else
    printf '%s\n' "$fingerprint" > "$out/jobs/inputs.sha256"
fi

# Every CPU and GPU payload uses one tree, including on resume.
if [[ -s "$out/jobs/snapshot" ]]; then
    snapshot=$(<"$out/jobs/snapshot")
else
    snapshot=$("$py" -c 'from scripts.omni.snap_submit import snapshot; print(snapshot())')
    printf '%s\n' "$snapshot" > "$out/jobs/snapshot.tmp"
    mv -- "$out/jobs/snapshot.tmp" "$out/jobs/snapshot"
fi
[[ -d "$snapshot" && -f "$snapshot/WORKTREE.json" ]] || {
    printf 'The registered source snapshot no longer exists: %s\n' "$snapshot" >&2
    exit 1
}

cpu() {
    local name=$1 limit=$2 memory=$3 artifact=$4
    shift 4
    if [[ ! -s "$artifact" ]]; then
        (
            cd "$snapshot"
            export CASMI_SRC="$snapshot/src"
            scripts/host/cpujob --vram 0 --name "c3-iterate-$name" --time-limit "$limit" \
                --mem "$memory" --threads 4 -- "$py" "$@"
        )
    fi
}

gpu() {
    local name=$1 limit=$2 memory=$3 vram=$4 artifact=$5
    shift 5
    if [[ -s "$artifact" ]]; then
        return
    fi
    local submission job status ticket="$out/jobs/$name"
    if [[ -s "$ticket" ]]; then
        job=$(<"$ticket")
        status=$(mlq show "$job" | awk '/^  state:/ { print $2 }')
    fi
    case "${status:-}" in
        queued|held|starting|running) ;;
        *)
            submission=$("$py" scripts/omni/snap_submit.py "$name" "$limit" \
                --line c3-iterate --priority 2 --cpus 3 --compile-threads 3 --snapshot "${snapshot##*/}" \
                --memory-max "$memory" --vram "$vram" \
                --env "CASMI_CACHE_ROOT=$CASMI_CACHE_ROOT" -- python "$@")
            job=$(jq -er '.job' <<< "$submission")
            printf '%s\n' "$job" > "$ticket.tmp"
            mv -- "$ticket.tmp" "$ticket"
            ;;
    esac
    mlq follow "$job"
    [[ -s "$artifact" ]] || { printf 'Job %s left no %s\n' "$job" "$artifact" >&2; return 1; }
}

# Check both live releases before taking an inference lease. The writer
# checkpoint path and fit dependencies come from its signed producer release.
cpu release-check 75s 2G "$out/jobs/releases.json" -m scripts.editsearch.c3_feedback_loop \
    check --release "$release" --inputs "$inputs" --context "$context" "${tape[@]}" --out "$out/jobs/releases.json"

loop=(-m scripts.editsearch.c3_feedback_loop)
judge=(-m scripts.editsearch.c3_feedback_verify)
eval=(-m scripts.editsearch.c3_feedback_eval)
prompt=(--inputs "$inputs" --context "$context")
draw=(--release "$release" --pool z_np --draws 256)

gpu r1-decode 9m 4G 5.0 "$round1/draws.json" "${loop[@]}" decode "${prompt[@]}" "${draw[@]}" \
    --lane round1 --out "$round1"
cpu r1-ledger 7m 3G "$out/r1/draws.json" "${loop[@]}" ledger "${prompt[@]}" --tapes "$round1" --out "$out/r1"
cpu r1-score-prep 8m 5G "$out/r1-stage/stage.json" "${judge[@]}" stage --ledger "$out/r1" --out "$out/r1-stage"
gpu r1-score 14m 5G 11.0 "$out/r1-scores/scores.json" "${judge[@]}" score \
    --stage "$out/r1-stage" --out "$out/r1-scores"
cpu parents 40s 2G "$out/parents/parents.json" "${loop[@]}" parents --inputs "$inputs" --release "$release" \
    --ledger "$out/r1" --round1 "$round1" --scores "$out/r1-scores" --out "$out/parents"

tapes=("$round1")
for lane in empty writer verifier; do
    target="$out/r2-$lane"
    gpu "r2-$lane" 9m 4G 5.0 "$target/draws.json" "${loop[@]}" decode "${prompt[@]}" "${draw[@]}" \
        --parents "$out/parents" --lane "$lane" --out "$target"
    tapes+=("$target")
done
cpu all-ledger 11m 3G "$out/all/draws.json" "${loop[@]}" ledger "${prompt[@]}" \
    --parents "$out/parents" --round1-ledger "$out/r1" --tapes "${tapes[@]}" --out "$out/all"
cpu all-score-prep 15m 6G "$out/all-stage/stage.json" "${judge[@]}" stage --ledger "$out/all" \
    --reuse "$out/r1-scores" --out "$out/all-stage"
gpu all-score 20m 6G 11.0 "$out/all-scores/scores.json" "${judge[@]}" score \
    --stage "$out/all-stage" --out "$out/all-scores"
cpu freeze-eval 70s 2G "$out/held-stage/stage.json" "${eval[@]}" stage --inputs "$inputs" \
    --draws "$out/all" --common "$out/all-scores" --out "$out/held-stage"
cpu held-read 80s 2400M "$out/read/read.json" "${eval[@]}" read --inputs "$inputs" \
    --stage "$out/held-stage" --out "$out/read"
printf '%s\n' "$out/read/read.json"
