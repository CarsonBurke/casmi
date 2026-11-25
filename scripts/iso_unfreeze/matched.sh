#!/usr/bin/env bash
# Use one guarded CPU plan for the frozen and kinetic-unfreeze experiments.
set -euo pipefail

stage=${1:?expected plan, profile, or train}
mode=${2:-none}
repo=$(realpath "$(git rev-parse --path-format=absolute --git-common-dir)/..")
python="$repo/.venv/bin/python"
pack="$repo/data/tmp/iso_unified_20261124/lists-s3-strict"
out="$repo/data/tmp/iso_unfreeze_20261124"
checkpoint="$repo/runs/omni/omni-np/sealed-v1/ema_3209.pt"
roster_sha=68ba373a4c60f6c3f67cc4e81f1ed8c681ae01d49ebebf2ad4f615018efb3710
checkpoint_sha=b552bdcee543ce7b3937cf91228d51f153b67b76dd2ff45afd26e9c38bf795eb

case "$mode" in
    none) vram=5.5; memory=5.5G; profile_limit=2m30s ;;
    top-gnn) vram=10; memory=6G; profile_limit=3m ;;
    *) printf 'Expected none or top-gnn, got %s\n' "$mode" >&2; exit 2 ;;
esac

printf '%s  %s\n' "$roster_sha" "$pack/manifest.json" | sha256sum --check --status
opts=(--strict-pack "$pack" --edges-path "$pack/edges.npz" --plan-cache "$out/one-epoch-plan.pt"
      --backbone-ckpt "$checkpoint" --backbone-sha256 "$checkpoint_sha"
      --epochs 1 --n-val-groups 256 --seed 0 --max-units 2 --rank-pairs 850000 --hits 32
      --comparative 1 --d-model 256 --n-heads 8 --cross-heads 8 --p-max 160 --grad-accum 2
      --graph-adapter-layers 2 --graph-adapter-ffn-mult 4 --init-graph-adapter-from-backbone
      --graph-adapter-lr-scale .25 --l2-sp-weight .01 --frag-atom-bind --row-context
      --anchor-bb-log-rho --use-subformula-ann --cand-struct-bias
      --compile --assert-no-edge-overflow)

if [[ "$stage" == plan ]]; then
    exec scripts/host/cpujob --mem 4G --threads 4 --name iso-unfreeze-plan --time-limit 130s -- \
        "$python" -m casmi.isoformer.train plan "${opts[@]}"
fi

runtime=(--unfreeze-backbone-mode "$mode" --backbone-lr-scale .15 --backbone-l2-sp-weight .001)
if [[ "$mode" == top-gnn ]]; then
    runtime+=(--backbone-grad-checkpoint)
fi
queue=()
if [[ -n "${ISO_UNFREEZE_DEPENDENCY:-}" ]]; then
    queue=(--after-success "$ISO_UNFREEZE_DEPENDENCY")
fi
if [[ -n "${ISO_UNFREEZE_SNAPSHOT:-}" ]]; then
    queue+=(--snapshot "$ISO_UNFREEZE_SNAPSHOT")
fi

case "$stage" in
    profile)
        name="profile-$mode"
        limit=$profile_limit
        if [[ -n "${ISO_UNFREEZE_TRACE_OUT:-}" ]]; then
            name="trace-$mode"
            runtime+=(--trace-out "$(realpath -m "$ISO_UNFREEZE_TRACE_OUT")")
        fi
        runtime+=(--steps 50 --run-dir "$out/$name")
        ;;
    train)
        name="fit-$mode"
        limit=24m
        run="$repo/runs/isoformer/iso-unfreeze_20261124/$mode"
        runtime+=(--run-dir "$run" --stop-after-sec 1260 --skip-initial-validation --val-every-steps 100000)
        if [[ -f "$run/ckpt_last.pt" ]]; then
            runtime+=(--resume "$run/ckpt_last.pt")
        fi
        ;;
    *) printf 'Expected plan, profile, or train, got %s\n' "$stage" >&2; exit 2 ;;
esac

exec "$python" scripts/omni/snap_submit.py "$name" "${ISO_UNFREEZE_LIMIT:-$limit}" --line iso-unfreeze \
    --priority 2 --cpus 4 --memory-max "${ISO_UNFREEZE_MEMORY:-$memory}" --vram "${ISO_UNFREEZE_VRAM:-$vram}" \
    "${queue[@]}" -- \
    python -m casmi.isoformer.train "$stage" "${opts[@]}" "${runtime[@]}"
