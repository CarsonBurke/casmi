#!/usr/bin/env bash
set -euo pipefail

stage=${1:?expected profile or train}
mode=${2:?expected none or top-gnn}
repo=$(realpath "$(git rev-parse --path-format=absolute --git-common-dir)/..")
work="$repo/data/tmp/iso_unfreeze_donor_20261125"
clean="$repo/data/tmp/omni_np_v2_20261124/clean-coverage"
layout="$work/exact/layout.json"
checkpoint="$repo/runs/omni/omni-np/v2-clean/ema_9627.pt"
sha=f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea

jq -e '.config.donor_missing == 0 and .config.steps == 3423 and .config.s3_units == 2' "$layout" >/dev/null
hits=$(jq -r '[.config.donor_widest, .config.s3_widest] | max' "$layout")
opts=(--s3-dir "$repo/data/tmp/iso_unified_20261124/lists-s3-strict"
      --backbone-ckpt "$checkpoint" --backbone-sha256 "$sha"
      --groups "$clean/groups" --lists-s2-path "$repo/data/tmp/omni_np_20261124/rivals-v1/lists.parquet"
      --edges-s2-path "$work/count/edges.npz" --plan-s2-cache "$work/exact/donor-plan.pt"
      --donor-plan-receipt "$layout" --strict-split --no-cand-ev
      --fit-exclusions "$repo/data/tmp/iso_rag_20261124/fit-input/blocked-fit-bags.parquet"
      --r-only-weight .5 --epochs 1 --s2-max-units 2 --s3-max-units 2 --fixed-steps 3423
      --p-max 160 --hits "$hits" --workers 2 --unfreeze-backbone-mode "$mode"
      --backbone-lr-scale .15 --backbone-l2-sp-weight .001)

case "$mode" in
    none) ;;
    top-gnn) opts+=(--backbone-grad-checkpoint) ;;
    *) printf 'Unknown donor-fit arm %s\n' "$mode" >&2; exit 2 ;;
esac
case "$stage" in
    profile)
        opts+=(--steps 50 --run-dir "$work/profile-$mode")
        if [[ "${ISO_DONOR_VERIFY_INITIAL:-0}" == 1 ]]; then
            opts+=(--verify-initial-parity)
            stage_name=parity
        fi
        ;;
    train)
        run="$repo/runs/isoformer/iso-unfreeze-donor_20261125/$mode"
        opts+=(--run-dir "$run" --stop-after-sec 1260)
        if [[ -f "$run/ckpt_last.pt" ]]; then
            opts+=(--resume "$run/ckpt_last.pt")
        fi
        ;;
    *) printf 'Unknown donor-fit phase %s\n' "$stage" >&2; exit 2 ;;
esac
queue=()
if [[ -n "${ISO_UNFREEZE_DEPENDENCY:-}" ]]; then
    queue+=(--after-success "$ISO_UNFREEZE_DEPENDENCY")
fi
if [[ -n "${ISO_UNFREEZE_SNAPSHOT:-}" ]]; then
    queue+=(--snapshot "$ISO_UNFREEZE_SNAPSHOT")
fi
exec "$repo/.venv/bin/python" scripts/omni/snap_submit.py "donor-${stage_name:-$stage}-$mode" "${ISO_DONOR_LIMIT:?set the registered limit}" \
    --line iso-unfreeze --priority 2 --cpus 4 --memory-max "${ISO_DONOR_MEMORY:?set host cap}" \
    --vram "${ISO_DONOR_VRAM:?set device declaration}" "${queue[@]}" -- \
    python -m casmi.isoformer.train_s3 "$stage" "${opts[@]}"
