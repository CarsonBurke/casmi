#!/usr/bin/env bash
# Launch the registered offline comparison. Continue each objective after its own CUDA profile passes.
set -euo pipefail
if (( $# != 2 )); then
    printf 'Usage: %s WRITER_RELEASE OUTPUT\n' "$0" >&2
    exit 2
fi
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$tree"
release=$(realpath -- "$1")
out=$(realpath -m -- "$2")
guard=$(jq -er '.paths.fit_guard' "$release")
if [[ $guard != /* ]]; then
    guard="$(dirname "$release")/$guard"
fi
fit_pack=$(dirname "$(realpath -- "$guard")")
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
mkdir -p -- "$out/jobs"
exec 9>"$out/.runner.lock"
flock -n 9
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

fingerprint=$(sha256sum "$release" "$fit_pack/fit_guard.json")
if [[ -f "$out/jobs/inputs.sha256" ]]; then
    [[ $(<"$out/jobs/inputs.sha256") == "$fingerprint" ]] || {
        printf 'Writer release or fit guard changed. Use a fresh output directory.\n' >&2
        exit 1
    }
else
    printf '%s\n' "$fingerprint" > "$out/jobs/inputs.sha256"
fi

source "$tree/scripts/editsearch/c3_feedback_jobs.sh"
pack=(-m scripts.editsearch.c3_preference_pack)
verify=(-m scripts.editsearch.c3_feedback_verify)
train=(-m scripts.editsearch.c3_preference --pack "$out/pack" --release "$release" --steps 400 --save-every 400)

cpu pref-cohort 11m 3G "$out/cohort/fit-cohort.json" "${pack[@]}" stage \
    --pack "$fit_pack" --writer-release "$release" --queries 512 --candidates 24 --out "$out/cohort"
cpu pref-geometry 9m 4G "$out/verifier/stage.json" "${verify[@]}" stage-fit \
    --ledger "$out/cohort" --out "$out/verifier"
gpu pref-rewards 16m 5G 11.0 "$out/rewards/scores.json" "${verify[@]}" score \
    --stage "$out/verifier" --out "$out/rewards"
cpu pref-attach 5m 3G "$out/pack/pack.json" "${pack[@]}" attach --pack "$fit_pack" \
    --writer-release "$release" --cohort "$out/cohort/fit-cohort.json" \
    --verifier "$out/rewards/scores.json" --out "$out/pack"

for objective in rwr dpo; do
    arm="$out/$objective"
    profile="$out/jobs/$objective-profile.json"
    if [[ ! -s "$profile" ]]; then
        ref=()
        if [[ "$objective" == dpo ]]; then
            ref=(--reference "$out/rwr/reference.npz")
        fi
        gpu "pref-$objective-profile" 12m 5G 11.0 "$arm/run.json" "${train[@]}" \
            --objective "$objective" --out "$arm" --profile --until 50 "${ref[@]}"
        jq -e 'select(.step == 50 and .profile.steps == 40)' "$arm/run.json" > "$profile.tmp"
        mv -- "$profile.tmp" "$profile"
    fi
done

failed=0
for objective in rwr dpo; do
    profile="$out/jobs/$objective-profile.json"
    if ! jq -e '.profile.busy_share >= 0.80' "$profile" >/dev/null; then
        printf '%s profile did not meet the 80%% busy gate. Profile retained at %s\n' "$objective" "$profile" >&2
        failed=1
        continue
    fi
    arm="$out/$objective"
    ref=()
    if [[ "$objective" == dpo ]]; then
        ref=(--reference "$out/rwr/reference.npz")
    fi
    gpu "pref-$objective" 17m 5G 11.0 "$arm/best.pt" "${train[@]}" \
        --objective "$objective" --out "$arm" "${ref[@]}"
    gpu "pref-$objective-shuffle" 17m 5G 11.0 "$out/$objective-shuffle/best.pt" "${train[@]}" \
        --objective "$objective" --out "$out/$objective-shuffle" --shuffle-reward --reference "$out/rwr/reference.npz"
done
exit "$failed"
