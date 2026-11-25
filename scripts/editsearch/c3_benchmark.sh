#!/usr/bin/env bash
# Run the registered, formula-conditioned C3 comparison from sealed input slates.
set -euo pipefail

input_root=$(realpath "${1:?expected a sealed c3_inputs output directory}")
output_root=$(realpath -m "${2:?expected a new benchmark output directory}")
if [[ -d "$output_root" && -n $(ls -A "$output_root") ]]; then
    printf 'Use a fresh output directory: %s\n' "$output_root" >&2
    exit 1
fi
mkdir -p "$output_root"

venv_python="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
switch_weights=runs/inverse/inverse2-editft-switch/ema-final.pt
forward_weights=runs/forward/simdata-cut-only-v2/best.pt
omni_weights=runs/omni/ladder/omni-kin2/ema_2822.pt
writer_run=data/tmp/writer_lossless_20261123/runs/lossless_s0
sha256sum --check <<EOF
3a622517522256b6a05ed14999a6fee80a138c83e2665636fcf3976e90de64ba  $switch_weights
a2cff5bf2f0d326c0e12e022c8b1a3215b8d3e7bb55b46d6581bb8cc89288169  $forward_weights
a8080551edb8dbe8f2802fd99456336f1a5f770794d8fd44c3cbda50ebff8b52  $omni_weights
ecceb49e549c16bc2f3dc5894e2f1a541a003efaf0cad7e6d8e019ee25751bea  $writer_run/best.pt
EOF
"$venv_python" - "$input_root" <<'PY'
import json
import sys
from pathlib import Path
from casmi.receipt import file_digest

root = Path(sys.argv[1])
def verify(path, saved):
    current = file_digest(path)
    if current != {k: saved[k] for k in current}:
        raise SystemExit(f"changed sealed input: {path}")

manifest = json.loads((root / "manifest.json").read_text())
for file, saved in manifest["outputs"].items():
    verify(root / file, saved)
panel = json.loads((root / "panels.json").read_text())
for file in ("guard_keys.parquet", "guard_rows.npy"):
    verify(root / file, panel["outputs"][file])
PY

cpu() {
    local name=$1 limit=$2 mem=$3
    shift 3
    scripts/host/cpujob --mem "$mem" --threads 4 --name "c3-search-$name" --time-limit "$limit" -- "$venv_python" "$@"
}

gpu() {
    local name=$1 limit=$2 mem=$3 vram=$4
    shift 4
    local submission job
    submission=$("$venv_python" scripts/omni/snap_submit.py "$name" "$limit" --memory-max "$mem" --vram "$vram" \
        --line c3-search --cpus 4 --priority 2 -- python "$@")
    printf '%s\n' "$submission"
    job=$(jq --raw-output '.job' <<< "$submission")
    mlq follow "$job" --no-hooks
}

beam=scripts/editsearch/c3_beam.py
cpu base 110s 2G "$beam" propose --inputs "$input_root" --depth 0 --out "$output_root/base.parquet"
cpu round1 14m 4G "$beam" propose --inputs "$input_root" --depth 1 --out "$output_root/round1.parquet"
for part in round1 base round2 rewrite; do
    if [[ "$part" == round2 ]]; then
        cpu round2 14m 4G "$beam" propose --inputs "$input_root" --depth 2 \
            --previous "$output_root/round1.parquet" --scores "$output_root/round1_inv.parquet" \
            --seen "$output_root/round1.parquet" --out "$output_root/round2.parquet"
    elif [[ "$part" == rewrite ]]; then
        cpu rewrite 8m 3G "$beam" propose --inputs "$input_root" --depth 3 --rounds 3 --rewrite \
            --previous "$output_root/round2.parquet" --scores "$output_root/round2_inv.parquet" \
            --prior-scores "$output_root/round1_inv.parquet" --beam 3 --child-cap 8 --slate 22 \
            --seen "$output_root"/{round1,round2}.parquet --out "$output_root/rewrite.parquet"
        if ! "$venv_python" -c 'import polars as pl, sys; sys.exit(not pl.scan_parquet(sys.argv[1]).select(pl.len()).collect().item())' \
            "$output_root/rewrite.parquet"; then
            break
        fi
    fi
    cpu "${part}-features" 8m 5G "$beam" prepare --candidates "$output_root/$part.parquet" \
        --out "$output_root/${part}_cache.npz"
    gpu "${part}-inverse" 12m 6G 20 "$beam" inverse --inputs "$input_root" \
        --candidates "$output_root/$part.parquet" --cache-rows "$output_root/${part}_cache.npz" \
        --ckpt "$switch_weights" --out "$output_root/${part}_inv.parquet"
done
rounds=("$output_root"/{base,round1,round2}.parquet)
inverse=("$output_root"/{base,round1,round2}_inv.parquet)
rewrite_args=()
if [[ -f "$output_root/rewrite_inv.parquet" ]]; then
    rounds+=("$output_root/rewrite.parquet")
    inverse+=("$output_root/rewrite_inv.parquet")
    rewrite_args=(--rewrite "$output_root/rewrite.parquet")
fi
cpu final-slate 10m 5G scripts/editsearch/c3_score.py prepare --inputs "$input_root" \
    --rounds "${rounds[@]}" --out "$output_root/final"
gpu final-forward 20m 6G 18 scripts/editsearch/c3_score.py forward --inputs "$input_root" \
    --prepared "$output_root/final" --ckpt "$forward_weights" --out "$output_root/forward.parquet"
gpu final-writer 14m 5G 13 scripts/editsearch/c3_score.py writer --inputs "$input_root" \
    --prepared "$output_root/final" --run "$writer_run" --out "$output_root/writer.parquet"
cpu final-metrics 100s 2G scripts/editsearch/c3_read.py --inputs "$input_root" \
    --edits "$output_root"/{round1,round2}.parquet --inverse "${inverse[@]}" "${rewrite_args[@]}" \
    --writer "$output_root/writer.parquet" --forward "$output_root/forward.parquet" --out "$output_root/read"
gpu final-omni-np500 14m 6G 18 scripts/editsearch/c3_score.py omni --inputs "$input_root" \
    --prepared "$output_root/final" --ckpt "$omni_weights" --out "$output_root/omni_np500.parquet"
cpu omni-metrics 100s 2G scripts/editsearch/c3_read.py --inputs "$input_root" \
    --edits "$output_root"/{round1,round2}.parquet --inverse "${inverse[@]}" "${rewrite_args[@]}" \
    --writer "$output_root/writer.parquet" --forward "$output_root/forward.parquet" \
    --omni "$output_root/omni_np500.parquet" --out "$output_root/read_omni"
