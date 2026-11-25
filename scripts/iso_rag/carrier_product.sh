#!/usr/bin/env bash
# One signed fit schedule and frozen outer slates for both carrier-product arms.
set -euo pipefail

stage=${1:?expected plan, profile, train, or score}
arm=${2:-carrier}
repo=$(realpath "$(git rev-parse --path-format=absolute --git-common-dir)/..")
python="$repo/.venv/bin/python"
data="$repo/data"
pack="$data/tmp/iso_unified_20261124/lists-s3-strict"
outputs="$data/tmp/iso_rag_20261125/carrier-product"
checkpoint="$repo/runs/omni/omni-np/v2-clean/ema_9627.pt"
excluded="$data/tmp/iso_rag_20261124/fit-input/blocked-fit-bags.parquet"
roster_sha=68ba373a4c60f6c3f67cc4e81f1ed8c681ae01d49ebebf2ad4f615018efb3710
backbone_sha=f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea
exclusions_sha=ed3d8a34d2619d08d942028ae32472c27d2d0a5d327145627b8672184446b579

printf '%s  %s\n' "$roster_sha" "$pack/manifest.json" "$exclusions_sha" "$excluded" | sha256sum --check --status
opts=(--strict-pack "$pack" --edges-path "$pack/edges.npz" --fit-exclusions "$excluded"
      --raw-spectra-store "$data/corpus/spectra_store"
      --plan-cache "$outputs/epoch-plan.pt" --backbone-ckpt "$checkpoint" --backbone-sha256 "$backbone_sha"
      --epochs 1 --n-val-groups 256 --seed 0 --max-units 2 --rank-pairs 850000 --hits 32
      --comparative 1 --d-model 256 --n-heads 8 --cross-heads 8 --p-max 160 --s-max 12 --grad-accum 2
      --graph-adapter-layers 2 --graph-adapter-ffn-mult 4 --init-graph-adapter-from-backbone
      --graph-adapter-lr-scale .25 --l2-sp-weight .01 --frag-atom-bind --row-context
      --anchor-bb-log-rho --use-subformula-ann --cand-struct-bias --r-only-weight .5
      --compile --assert-no-edge-overflow --workers "${ISO_RAG_WORKERS:-2}")
if [[ "$stage" == plan ]]; then
    exec scripts/host/cpujob --mem 3G --threads 3 --vram 0 --name iso-rag-carrier-plan --time-limit 80s -- \
        "$python" -m casmi.isoformer.train plan "${opts[@]}"
fi

case "$arm" in
    control) treatment=() ;;
    carrier) treatment=(--use-carrier-product) ;;
    *) printf 'Expected a control or carrier arm, got %s\n' "$arm" >&2; exit 2 ;;
esac
queue=()
if [[ -n "${ISO_RAG_AFTER_SUCCESS:-}" ]]; then
    queue=(--after-success "$ISO_RAG_AFTER_SUCCESS")
fi
case "$stage" in
    profile)
        name="carrier-product-profile-$arm"
        limit=3m
        vram=${ISO_RAG_VRAM:-6.5}
        memory=${ISO_RAG_MEMORY_MAX:-5.5G}
        command=(python -m casmi.isoformer.train profile "${opts[@]}" "${treatment[@]}"
                 --steps 30 --run-dir "$outputs/profile-$arm")
        ;;
    train)
        name="carrier-product-fit-$arm"
        limit=${ISO_RAG_TIME_LIMIT:?use the registered fit wall limit}
        vram=${ISO_RAG_VRAM:?use the profiled VRAM declaration}
        memory=${ISO_RAG_MEMORY_MAX:?use the profiled host memory declaration}
        run="$outputs/fit-$arm"
        state=()
        if [[ -f "$run/ckpt_last.pt" ]]; then
            state=(--resume "$run/ckpt_last.pt")
        fi
        command=(python -m casmi.isoformer.train train "${opts[@]}" "${treatment[@]}"
                 --run-dir "$run" --stop-after-sec "${ISO_RAG_SLICE_STOP:?register stopping before the lease limit}"
                 --skip-initial-validation --val-every-steps 100000 "${state[@]}")
        ;;
    score)
        panel=${3:?expected h1 or np500}
        part=${4:?expected signed part}
        case "$panel" in
            h1) name_pack=h1-formula-sharded ;;
            np500) name_pack=np500 ;;
            *) printf 'Expected h1 or np500, got %s\n' "$panel" >&2; exit 2 ;;
        esac
        name="carrier-product-$panel-$part-$arm"
        limit=${ISO_RAG_TIME_LIMIT:?use the registered scoring wall limit}
        vram=${ISO_RAG_VRAM:?use the registered scoring VRAM declaration}
        memory=${ISO_RAG_MEMORY_MAX:?use the registered scoring host memory declaration}
        command=(python -m scripts.iso_rag.carrier_product_gate score --arm "$arm"
                 --prepared "$data/tmp/iso_unfreeze_20261124/held/$name_pack" --part "$part"
                 --checkpoint "$outputs/fit-$arm/ema_last.pt" --backbone "$checkpoint"
                 --gate-input "$outputs/gate-input.json"
                 --out "$outputs/scores/$panel/$arm/$part.parquet")
        ;;
    *) printf 'Expected plan, profile, train, or score, got %s\n' "$stage" >&2; exit 2 ;;
esac

exec "$python" scripts/omni/snap_submit.py "$name" "$limit" --line iso-rag --priority 2 --cpus "${ISO_RAG_CPUS:-3}" \
    --memory-max "$memory" --vram "$vram" "${queue[@]}" -- "${command[@]}"
