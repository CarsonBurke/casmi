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
    parts="$out/tape-parts"
    for ((lease=0; ; lease++)); do
        marker="$parts/lease-$lease.json"
        gpu "neural-writer-decode-$lease" 10m 3200M 2.5 "$marker" "${writer[@]}" decode \
            --data "$data" --prompts "$out/prompts" --release "$release" --out "$parts" --lease "$lease"
        [[ $(jq -r .more "$marker") == true ]] || break
    done
    cpu neural-writer-assemble 75s 1500M "$out/tape/draws.json" "${writer[@]}" assemble \
        --prompts "$out/prompts" --release "$release" --parts "$parts" --out "$out/tape"
fi
cpu neural-writer-ledger 6m 3500M "$out/writer/ledger.json" "${writer[@]}" ledger \
    --portfolio "$out/portfolio" --prompts "$out/prompts" --tape "$out/tape" --out "$out/writer"
cpu neural-writer-read 100s 2400M "$out/writer-read/read.json" "${writer[@]}" read \
    --data "$data" --portfolio "$out/portfolio" --ledger "$out/writer" --out "$out/writer-read"
printf '%s\n' "$out/writer-read/read.json"
