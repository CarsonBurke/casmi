#!/usr/bin/env bash
# Launch the matched clean-z writer tape after the admitted release arrives.
set -euo pipefail
if (( $# != 3 )); then
    printf 'Usage: %s WRITER_JOB WRITER_RELEASE OUTPUT\n' "$0" >&2
    exit 2
fi

tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$tree"
writer_job=$1
release=$(realpath -m -- "$2")
out=$(realpath -m -- "$3")
data=$(realpath data)
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.writer-run.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

source "$tree/scripts/editsearch/c3_feedback_jobs.sh"

wait_for_job "$writer_job"
while [[ ! -s "$release" ]]; do
    touch -- "$snapshot"
    sleep 5
done

writer=(-m scripts.editsearch.c3_neural_writer)
cpu neural-release 75s 2800M "$out/jobs/writer-released.txt" -c '
import sys
from pathlib import Path
from casmi.aligned.feedback_contract import verify_writer_release
release = Path(sys.argv[1])
fit = verify_writer_release(release)
Path(sys.argv[2]).write_text(str(fit["checkpoint"]) + "\n")
' "$release" "$out/jobs/writer-released.txt"
if [[ ! -s "$out/tape/draws.json" ]]; then
    parts="$out/tape-parts-flash-prefix"
    profile="$out/flash-prefix-profile.json"
    gpu neural-writer-flash-prefix-profile 3m 4600M 11.5 "$profile" -m scripts.editsearch.c3_neural_writer_profile \
        --data "$data" --prompts "$out/prompts" --release "$release" --out "$profile"
    jq -e '.config.pass' "$profile" >/dev/null || { printf 'Flash-prefix writer profile missed its gate.\n' >&2; exit 1; }
    full_vram=$(jq -er '.config.full_vram' "$profile")
    gpu neural-writer-flash-prefix-decode 5m 4600M "$full_vram" "$parts/done.json" "${writer[@]}" decode \
        --data "$data" --prompts "$out/prompts" --release "$release" --out "$parts" --profile "$profile"
    cpu neural-writer-assemble 75s 1500M "$out/tape/draws.json" "${writer[@]}" assemble \
        --prompts "$out/prompts" --release "$release" --parts "$parts" --out "$out/tape"
fi
cpu neural-writer-ledger 6m 3500M "$out/writer/ledger.json" "${writer[@]}" ledger \
    --portfolio "$out/portfolio" --prompts "$out/prompts" --tape "$out/tape" --out "$out/writer"
cpu neural-writer-read 100s 2400M "$out/writer-read/read.json" "${writer[@]}" read \
    --data "$data" --portfolio "$out/portfolio" --ledger "$out/writer" --out "$out/writer-read"
printf '%s\n' "$out/writer-read/read.json"
