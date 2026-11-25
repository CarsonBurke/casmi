# Shared submission helpers. The caller supplies tree, out and py and holds its run lock.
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
    local follow_exit
    while true; do
        mlq follow --no-hooks --timeout 55m "$job" && break
        follow_exit=$?
        [[ $follow_exit == 124 ]] || return "$follow_exit"
        case "$(mlq show --json "$job" | jq -er .state)" in
            queued|held|starting|running|yielding) ;;
            *) return "$follow_exit" ;;
        esac
    done
    [[ -s "$artifact" ]] || { printf 'Job %s left no %s\n' "$job" "$artifact" >&2; return 1; }
}
