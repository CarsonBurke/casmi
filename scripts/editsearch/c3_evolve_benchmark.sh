#!/usr/bin/env bash
# Run the registered two-round C3 crossover comparison.
set -euo pipefail

old=$(realpath "${1:?expected the sealed c3-search experiment directory}")
out=$(realpath -m "${2:?expected the c3-evolve output directory}")
selection=${3:-full}
if [[ "$selection" != full && "$selection" != clean-z-round2 ]]; then
    printf 'Expected full or clean-z-round2, got %s\n' "$selection" >&2
    exit 2
fi
inputs="$old/inputs"
mkdir -p "$out/jobs"
py="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

switch=runs/inverse/inverse2-editft-switch/ema-final.pt
cut=runs/forward/simdata-cut-only-v2/best.pt
writer=data/tmp/writer_lossless_20261123/runs/lossless_s0
sha256sum --check <<EOF
3a622517522256b6a05ed14999a6fee80a138c83e2665636fcf3976e90de64ba  $switch
a2cff5bf2f0d326c0e12e022c8b1a3215b8d3e7bb55b46d6581bb8cc89288169  $cut
ecceb49e549c16bc2f3dc5894e2f1a541a003efaf0cad7e6d8e019ee25751bea  $writer/best.pt
EOF

cpu() {
    local name=$1 limit=$2 mem=$3
    shift 3
    scripts/host/cpujob --mem "$mem" --threads 4 --name "c3-evolve-$name" --time-limit "$limit" -- "$py" "$@"
}

gpu() {
    local name=$1 limit=$2 mem=$3 vram=$4
    shift 4
    local submission job details state artifact=${@: -1}
    local ticket="$out/jobs/$name"
    if [[ -s "$ticket" ]]; then
        job=$(<"$ticket")
        details=$(mlq show "$job") || return
        state=$(awk '/^  state:/ {print $2; exit}' <<< "$details")
        case "$state" in
            queued|held|starting|running) printf '%s\n' "$job"; return ;;
            succeeded)
                if [[ -s "$artifact" && -s "${artifact%.parquet}.json" ]]; then
                    printf '%s\n' "$job"
                    return
                fi
                ;;
        esac
    fi
    submission=$("$py" scripts/omni/snap_submit.py "$name" "$limit" --memory-max "$mem" --vram "$vram" \
        --line c3-evolve --cpus 4 --priority 2 --env "CASMI_CACHE_ROOT=$CASMI_CACHE_ROOT" -- python "$@") || return
    printf '%s\n' "$submission" >&2
    job=$(jq -er '.job' <<< "$submission") || return
    printf '%s\n' "$job" > "$ticket.tmp"
    mv -- "$ticket.tmp" "$ticket"
    printf '%s\n' "$job"
}

pointwise() {
    local stage=$1 name=$2 panel=${3:-both}
    local stage_lock
    exec {stage_lock}>"$stage/pointwise.lock"
    flock "$stage_lock"
    if [[ ! -e "$stage/verifier/prepare.json" ]]; then
        cpu "$name-verifier-pack" 10m 5G -m scripts.editsearch.c3_score prepare --inputs "$inputs" \
            --rounds "$stage/new.parquet" --out "$stage/verifier"
    fi
    if [[ "$panel" != np500 ]]; then
        if [[ ! -e "$stage/inverse-pack/prepare.json" ]]; then
            cpu "$name-inverse-pack" 10m 5G -m scripts.editsearch.c3_beam prepare --inputs "$inputs" \
                --candidates "$stage/clean_z.parquet" --ckpt "$switch" --out "$stage/inverse-pack"
        fi
        if [[ ! -s "$stage/switch.parquet" || ! -s "$stage/switch.json" ]]; then
            jobs+=("$(gpu "$name-switch" 7m 5G 7.5 -m scripts.editsearch.c3_beam inverse --inputs "$inputs" \
                --candidates "$stage/clean_z.parquet" --prepared "$stage/inverse-pack" --ckpt "$switch" --out "$stage/switch.parquet")")
        fi
        inverse+=("$stage/switch.parquet")
    fi
    if [[ ! -s "$stage/forward.parquet" || ! -s "$stage/forward.json" ]]; then
        jobs+=("$(gpu "$name-forward" 15m 6G 5 -m scripts.editsearch.c3_score forward --inputs "$inputs" \
            --prepared "$stage/verifier" --ckpt "$cut" --out "$stage/forward.parquet")")
    fi
    forwards+=("$stage/forward.parquet")
    if [[ ! -s "$stage/writer.parquet" || ! -s "$stage/writer.json" ]]; then
        jobs+=("$(gpu "$name-writer" 10m 4G 4 -m scripts.editsearch.c3_score writer --inputs "$inputs" \
            --prepared "$stage/verifier" --run "$writer" --out "$stage/writer.parquet")")
    fi
    writers+=("$stage/writer.parquet")
    exec {stage_lock}>&-
}

clean_stage() {
    local destination="$out/stage2_clean_z" stage_lock
    exec {stage_lock}>"$out/jobs/round2-clean-z-stage.lock"
    flock "$stage_lock"
    cpu round2-clean-z-stage 100s 2G -m scripts.editsearch.c3_evolve scoring-inputs --inputs "$inputs" \
        --reference "$out/reference" --round "$out/round2_clean_z.parquet" --out "$destination" --pointwise-panel clean_z
    exec {stage_lock}>&-
    pointwise "$destination" round2-clean-z clean_z
}

follow_jobs() {
    local job
    for job in "${jobs[@]}"; do
        mlq follow "$job" --no-hooks --timeout 3h
    done
}

if [[ "$selection" == clean-z-round2 ]]; then
    previous=("$out/round1.parquet" "$out/round2_clean_z.parquet")
    if [[ -e "$out/stage2/inputs.json" ]] && ! jq -e '.config.pointwise_panel == "np500"' "$out/stage2/inputs.json" >/dev/null; then
        printf 'Round two already has a shared pointwise preparation. Resume with full.\n' >&2
        exit 2
    fi
    inverse=("$out/stage1/switch.parquet")
    forwards=("$out/stage1/forward.parquet")
    writers=("$out/stage1/writer.parquet")
    jobs=()
    clean_stage
    follow_jobs
    cpu round2-clean-z-scores 120s 3G -m scripts.editsearch.c3_evolve scores --inputs "$inputs" \
        --panel clean_z --reference "$out/reference" --rounds "${previous[@]}" \
        --inverse "${inverse[@]}" --forward "${forwards[@]}" --writer "${writers[@]}" --out "$out/scored2_clean_z.parquet"
    cpu clean-z-read 120s 3G -m scripts.editsearch.c3_evolve_read --inputs "$inputs" --panel clean_z \
        --reference "$out/reference" --scored "$out/scored2_clean_z.parquet" \
        --witnesses "$old"/audit_*/audit.parquet --out "$out/read_clean_z"
    exit
fi

if [[ ! -e "$out/reference/reference.json" ]]; then
    cpu reference 100s 2G -m scripts.editsearch.c3_evolve reference --inputs "$inputs" --archive "$old/benchmark" \
        --out "$out/reference"
fi
previous=()
inverse=()
forwards=()
writers=()
iso_reads=()
for depth in 1 2; do
    rows="$out/round$depth.parquet"
    stage="$out/stage$depth"
    if [[ ! -e "${rows%.parquet}.json" ]]; then
        parent_opts=()
        if (( depth > 1 )); then
            parent_opts=(--previous "${previous[@]}" --scores "$out/scored$((depth - 1)).parquet")
        fi
        held="$out/round${depth}_clean_z.parquet"
        if (( depth > 1 )) && [[ -e "${held%.parquet}.json" ]]; then
            native="$out/round${depth}_np500.parquet"
            if [[ ! -e "${native%.parquet}.json" ]]; then
                cpu "round$depth-np500" 12m 5G -m scripts.editsearch.c3_evolve propose --inputs "$inputs" \
                    --reference "$out/reference" --depth "$depth" --panel np500 --out "$native" "${parent_opts[@]}"
            fi
            cpu "round$depth-merge" 100s 2G -m scripts.editsearch.c3_evolve merge-round --parts "$held" "$native" --out "$rows"
        else
            cpu "round$depth" 18m 5G -m scripts.editsearch.c3_evolve propose --inputs "$inputs" --reference "$out/reference" \
                --depth "$depth" --out "$rows" "${parent_opts[@]}"
        fi
    fi
    previous+=("$rows")
    opts=()
    panel=both
    jobs=()
    if (( depth == 1 )); then
        opts=(--incumbent)
    elif [[ -e "$stage/inputs.json" ]] && jq -e '.config.pointwise_panel == null' "$stage/inputs.json" >/dev/null; then
        panel=both
    elif [[ -e "$out/round${depth}_clean_z.json" ]]; then
        opts=(--pointwise-panel np500)
        panel=np500
        clean_stage
    fi
    cpu "round$depth-stage" 100s 2G -m scripts.editsearch.c3_evolve scoring-inputs --inputs "$inputs" \
        --reference "$out/reference" --round "$rows" --out "$stage" "${opts[@]}"
    pointwise "$stage" "round$depth" "$panel"
    for shard in "$stage"/iso-[0-3].parquet; do
        [[ -e "$shard" ]] || continue
        part=$(basename "$shard" .parquet)
        if [[ ! -e "$stage/$part-pack/prepare.json" ]]; then
            cpu "round$depth-$part-pack" 12m 5G -m scripts.editsearch.c3_evolve_iso prepare --inputs "$inputs" \
                --candidates "$shard" --anchors "$out/reference/iso_anchors.parquet" --out "$stage/$part-pack"
        fi
        if [[ ! -s "$stage/$part-score.parquet" || ! -s "$stage/$part-score.json" ]]; then
            jobs+=("$(gpu "round$depth-$part" 16m 6G 17 -m scripts.editsearch.c3_evolve_iso score \
                --prepared "$stage/$part-pack" --out "$stage/$part-score.parquet")")
        fi
        iso_reads+=("$stage/$part-score.parquet")
    done
    follow_jobs
    cpu "round$depth-scores" 120s 3G -m scripts.editsearch.c3_evolve scores --inputs "$inputs" \
        --reference "$out/reference" \
        --rounds "${previous[@]}" --inverse "${inverse[@]}" --forward "${forwards[@]}" --writer "${writers[@]}" \
        --iso "${iso_reads[@]}" --out "$out/scored$depth.parquet"
done
cpu read 120s 3G -m scripts.editsearch.c3_evolve_read --inputs "$inputs" --reference "$out/reference" \
    --scored "$out/scored2.parquet" --witnesses "$old"/audit_*/audit.parquet --out "$out/read"
