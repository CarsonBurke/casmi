#!/usr/bin/env bash
# Run from the main repository root. Default to printing the exact paired job.
set -euo pipefail
ordered=0
if [[ ${1:-} == --ordered ]]; then
    ordered=1
    shift
fi
mode=${1:---print}
if [[ $# -gt 1 || ( $mode != --print && $mode != --submit ) ]]; then
    printf 'Usage: %s [--ordered] [--print|--submit]\n' "$0" >&2
    exit 2
fi

root=$(git rev-parse --show-toplevel)
cd "$root"
test -x .venv/bin/python || { echo 'Run from the main repository root' >&2; exit 2; }
source_dir="$root/data/tmp/v33_joint_bags_20261211"
live="$root/runs/v33_joint_e2e/arm_a_20261211_live"
bus="/run/user/$(id -u)"
memory=5G
if ((ordered)); then
    pin=6c3e61c52dad3bda3ac6b90e6e6b35e173bc04fe
    name=v33-35964-ordered-pair
    out="$root/data/tmp/v33_ordered_numerics_20261211"
    extra=(--ordered-grid-reductions)
    limit=74s
    vram=8
else
    pin=7530b8520b7f8fba2d1ba5e4e296a855d06ca34b
    name=v33-35964-numerics-pair
    out="$root/data/tmp/v33_matched_numerics_20261211"
    extra=()
    limit=122s
    vram=14
fi
tree="$root/.worktrees/v33-numerics-${pin:0:9}"

# The pinned trainer also verifies the signed-off split SHA and every
# registered input digest, including the development and acquisition shards.
git cat-file -e "$pin^{commit}"
printf '%s  %s\n' \
    4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c "$live/last.pt" \
    65145faa58489a98f76e7733d71253c9740797a42e99e60c5811bb100b610592 "$live/summary.json" \
    6a15a883cf4d652ff1e5e6a7f0548df181304e6f7634121ee1271ac7aee2a368 "$root/data/tmp/v33_blind_20261211/manifest.json" \
    | sha256sum --check --status
checkout=(git worktree add --detach "$tree" "$pin")
command=(
    mlq submit --name "$name" --priority 2 --cwd "$root"
    --idempotency-key "v33-35964-numerics-${pin:0:9}" --max-attempts 1
    --memory "$memory" --cpus 2 --vram "${vram}G" --time-limit "$limit"
    --env "XDG_RUNTIME_DIR=$bus" --env "DBUS_SESSION_BUS_ADDRESS=unix:path=$bus/bus"
    --env "CASMI_SRC=$tree/src" --env "PYTHONPATH=$tree/src:$tree"
    --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1
    -- "$tree/scripts/host/gpuscope" --mem "$memory" --vram "$vram" --time-limit "$limit"
    -- "$root/.venv/bin/python" "$tree/scripts/v33/train_joint_v33.py"
    --device cuda --audit-k-grad-replay-pair --persistent-heavy-overlay "${extra[@]}"
    --init-joint-ckpt "$live/last.pt" --out-dir "$out"
    --forward-ckpt "$root/runs/forward_v10_oof2fold/full/foldA/stage1/ema_best.pt"
    --spectra-store "$source_dir/pretrain_25k/spectra"
    --train-bags "$source_dir/pretrain_25k_fold1_only/train"
    --train-truth-ik14-file "$source_dir/foldA_pretrain_truth_ik14.txt"
    --val-bags "$root/data/tmp/v33_blind_20261211/dev"
)
if [[ $mode == --print ]]; then
    printf '%q ' "${checkout[@]}"
    printf '\n'
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -e $tree/.git ]]; then
    "${checkout[@]}"
fi
if [[ $(git -C "$tree" rev-parse HEAD) != "$pin" || -n $(git -C "$tree" status --porcelain --untracked-files=all) ]]; then
    echo 'Numerics audit source differs from the registered revision' >&2
    exit 1
fi
exec "${command[@]}"
