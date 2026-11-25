#!/usr/bin/env bash
# Submit one immutable held-scoring arm. Use the same packing for the paired read.
set -euo pipefail

panel=${1:?expected panel}
part=${2:?expected prepared part}
arm=${3:?expected frozen or unfrozen}
repo=$(realpath "$(git rev-parse --path-format=absolute --git-common-dir)/..")
work="$repo/data/tmp/iso_unfreeze_20261124"
run="$repo/runs/isoformer/iso-unfreeze_20261124"
backbone="$repo/runs/omni/omni-np/sealed-v1/ema_3209.pt"

case "$arm" in
    frozen) mode=none ;;
    unfrozen) mode=top-gnn ;;
    *) printf 'Unknown scoring arm %s\n' "$arm" >&2; exit 2 ;;
esac

case "$panel/$part" in
    np500/right) prepared=np500; units=1; vram=13.5; memory=5.5G; limit=8m ;;
    np500/perm) prepared=np500; units=1; vram=19; memory=5.5G; limit=8m ;;
    h1/h1-*) prepared=h1-formula-sharded; units=2; vram=12.5; memory=4.5G; limit=9m ;;
    w1/w1-0*) prepared=w1-copy-sharded; units=4; vram=12; memory=5G; limit=5m ;;
    w1/w1-rest-00) prepared=w1-copy-sharded; units=4; vram=9.5; memory=5G; limit=7m ;;
    w1/w1-rest-01) prepared=w1-copy-sharded; units=4; vram=6.25; memory=5G; limit=7m ;;
    w1/w1-fix) prepared=w1-copy-sharded; units=4; vram=5.5; memory=4.5G; limit=3m ;;
    clean_z/z-*) prepared=clean_z; units=2; vram=5.1; memory=4G; limit=3m ;;
    *) printf 'Unknown held part %s/%s\n' "$panel" "$part" >&2; exit 2 ;;
esac
prepared="$work/held/$prepared"
jq -e --arg part "$part" '.config.parts | has($part)' "$prepared/manifest.json" >/dev/null
for candidate in none top-gnn; do
    jq -e '.status == "done" and .opt_steps == 3423' "$run/$candidate/result.json" >/dev/null
done

queue=()
if [[ -n "${ISO_UNFREEZE_SNAPSHOT:-}" ]]; then
    queue+=(--snapshot "$ISO_UNFREEZE_SNAPSHOT")
fi
exec "$repo/.venv/bin/python" scripts/omni/snap_submit.py "held-$part-$arm" "${ISO_UNFREEZE_LIMIT:-$limit}" \
    --line iso-unfreeze --priority 2 --cpus 3 \
    --memory-max "${ISO_UNFREEZE_MEMORY:-$memory}" --vram "${ISO_UNFREEZE_VRAM:-$vram}" "${queue[@]}" -- \
    python -m scripts.iso_unfreeze.held score --prepared "$prepared" --part "$part" \
    --checkpoint "$run/$mode/ema_last.pt" --backbone "$backbone" --max-units "$units" \
    --out "$work/scores/$panel/$arm/$part.parquet"
