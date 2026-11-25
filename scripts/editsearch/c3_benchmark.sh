#!/usr/bin/env bash
# Run the registered, formula-conditioned C3 comparison from sealed input slates.
set -euo pipefail

input_root=$(realpath "${1:?expected a sealed c3_inputs output directory}")
output_root=$(realpath -m "${2:?expected a new benchmark output directory}")
prebuilt_clean_z=${3:-}
prebuilt_np500=${4:-}
prebuilt_baseline=${5:-}
if [[ -n "$prebuilt_baseline" ]]; then
    prebuilt_baseline=$(realpath "$prebuilt_baseline")
fi
resume=${C3_RESUME:-0}
if [[ "$resume" != 1 && -d "$output_root" && -n $(ls -A "$output_root") ]]; then
    printf 'Use a fresh output directory: %s\n' "$output_root" >&2
    exit 1
fi
mkdir -p "$output_root"
export CASMI_CACHE_ROOT
CASMI_CACHE_ROOT=$(realpath "${CASMI_CACHE_ROOT:-data/cache}")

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

gpu_submit() {
    local name=$1 limit=$2 mem=$3 vram=$4
    shift 4
    local submission
    submission=$("$venv_python" scripts/omni/snap_submit.py "$name" "$limit" --memory-max "$mem" --vram "$vram" \
        --line c3-search --cpus 4 --priority 2 --env "CASMI_CACHE_ROOT=$CASMI_CACHE_ROOT" -- python "$@") || return
    printf '%s\n' "$submission" >&2
    jq --exit-status --raw-output '.job' <<< "$submission"
}

gpu_follow() {
    mlq follow "$1" --no-hooks --timeout 3h
}

beam=scripts.editsearch.c3_beam
if [[ -e "$output_root/base.parquet" && "$resume" == 1 ]]; then
    :
elif [[ -n "$prebuilt_baseline" ]]; then
    for item in base.parquet base.sources.parquet base.json; do
        ln -s "$prebuilt_baseline/$item" "$output_root/$item"
    done
else
    cpu base 110s 2G -m "$beam" propose --inputs "$input_root" --depth 0 --out "$output_root/base.parquet"
fi
if [[ -e "$output_root/round1.parquet" && "$resume" == 1 ]]; then
    :
elif [[ -n "$prebuilt_clean_z" ]]; then
    if [[ -z "$prebuilt_np500" ]]; then
        prebuilt_np500="$output_root/round1_np500.parquet"
        cpu round1-np500 19m 4G -m "$beam" propose --inputs "$input_root" --panel np500 --depth 1 --out "$prebuilt_np500"
    fi
    "$venv_python" - "$input_root" "$prebuilt_clean_z" "$prebuilt_np500" "$output_root" <<'PYTHON'
import json
import sys
from pathlib import Path
import polars as pl
from casmi.receipt import file_digest, write

inputs, clean, np500, output = map(Path, sys.argv[1:])
cl, np = (json.loads(p.with_suffix(".json").read_text()) for p in (clean, np500))
expected = {"queries.parquet": inputs / "queries.parquet", "guard_keys.parquet": inputs / "guard_keys.parquet",
            "db.parquet": inputs / "db.parquet", "analogs.parquet": inputs / "analogs.parquet",
            "clean_z_writer.parquet": inputs / "writer_parts/clean_z_writer.parquet"}
for panel, rec, path in [("clean_z", cl, clean), ("np500", np, np500)]:
    needed = ({"queries.parquet": expected["queries.parquet"], "guard_keys.parquet": expected["guard_keys.parquet"],
              "seeds.parquet": inputs / "seeds.parquet"} if "seeds.parquet" in rec["inputs"] else
              {k.replace("clean_z_writer", f"{panel}_writer"):
               inputs / "writer_parts" / f"{panel}_writer.parquet" if k == "clean_z_writer.parquet" else v
               for k, v in expected.items()})
    if rec["config"]["panel"] != panel or any(rec["inputs"].get(n) != file_digest(x) for n, x in needed.items()):
        raise SystemExit(f"{panel} round one uses different seed or guard inputs")
    actual = file_digest(path)
    if rec["config"].get("output", actual) != actual or pl.read_parquet(path, columns=["panel"])["panel"].unique().to_list() != [panel]:
        raise SystemExit(f"{panel} round one shard changed")
options = ("depth", "rounds", "seed_cap", "beam", "child_cap", "slate", "localize", "rewrite")
if any(cl["config"][k] != np["config"][k] for k in options):
    raise SystemExit("round-one shards have different search options")
rows = pl.concat([pl.read_parquet(clean), pl.read_parquet(np500)]).sort("panel", "qid", "ik14")
if rows.select("panel", "qid", "ik14").is_duplicated().any():
    raise SystemExit("round-one shards overlap")
dest = output / "round1.parquet"
rows.write_parquet(dest.with_suffix(".tmp.parquet"))
dest.with_suffix(".tmp.parquet").replace(dest)
write(dest.with_suffix(".json"), {"clean_z": file_digest(clean), "np500": file_digest(np500),
                                  "options": {k: cl["config"][k] for k in options}})
PYTHON
else
    cpu round1 23m 4G -m "$beam" propose --inputs "$input_root" --depth 1 --out "$output_root/round1.parquet"
fi
for part in round1 base round2 rewrite; do
    if [[ "$part" == round2 && ( "$resume" != 1 || ! -e "$output_root/round2.json" ) ]]; then
        cpu round2 14m 4G -m "$beam" propose --inputs "$input_root" --depth 2 \
            --previous "$output_root/round1.parquet" --scores "$output_root/round1_inv.parquet" \
            --seen "$output_root/round1.parquet" --out "$output_root/round2.parquet"
    elif [[ "$part" == rewrite && ( "$resume" != 1 || ! -e "$output_root/rewrite.json" ) ]]; then
        cpu inverse-metrics 100s 2G -m scripts.editsearch.c3_read --inputs "$input_root" \
            --edits "$output_root"/{round1,round2}.parquet --inverse "$output_root"/{base,round1,round2}_inv.parquet \
            --out "$output_root/read_inverse"
        cpu rewrite 8m 3G -m "$beam" propose --inputs "$input_root" --depth 3 --rounds 3 --rewrite \
            --previous "$output_root/round2.parquet" --scores "$output_root/round2_inv.parquet" \
            --prior-scores "$output_root/round1_inv.parquet" --beam 3 --child-cap 8 --slate 22 \
            --seen "$output_root"/{round1,round2}.parquet --out "$output_root/rewrite.parquet"
    fi
    if [[ "$part" == rewrite ]] && ! "$venv_python" -c         'import polars as pl, sys; sys.exit(not pl.scan_parquet(sys.argv[1]).select(pl.len()).collect().item())' \
        "$output_root/rewrite.parquet"; then
        break
    fi
    if [[ "$resume" == 1 && -e "$output_root/${part}_packed/prepare.json" ]]; then
        :
    elif [[ "$part" == base && -n "$prebuilt_baseline" ]]; then
        test -f "$prebuilt_baseline/base_packed/prepare.json"
        ln -sfn "$prebuilt_baseline/base_packed" "$output_root/base_packed"
    else
        cpu "${part}-inverse-pack" 15m 5G -m "$beam" prepare --inputs "$input_root" --ckpt "$switch_weights" \
            --candidates "$output_root/$part.parquet" --out "$output_root/${part}_packed"
    fi
    if [[ "$resume" == 1 && -e "$output_root/${part}_inv.json" ]]; then
        continue
    fi
    test -f "$output_root/${part}_packed/prepare.json"
    inverse_job=$(gpu_submit "${part}-inverse" 8m 5G 7.5 -m "$beam" inverse --inputs "$input_root" \
        --candidates "$output_root/$part.parquet" --prepared "$output_root/${part}_packed" \
        --ckpt "$switch_weights" --out "$output_root/${part}_inv.parquet")
    gpu_follow "$inverse_job"
done
rounds=("$output_root"/{base,round1,round2}.parquet)
inverse=("$output_root"/{base,round1,round2}_inv.parquet)
rewrite_args=()
if [[ -f "$output_root/rewrite_inv.parquet" ]]; then
    rounds+=("$output_root/rewrite.parquet")
    inverse+=("$output_root/rewrite_inv.parquet")
    rewrite_args=(--rewrite "$output_root/rewrite.parquet")
fi
cpu final-slate 10m 5G -m scripts.editsearch.c3_score prepare --inputs "$input_root" \
    --rounds "${rounds[@]}" --out "$output_root/final"
forward_job=$(gpu_submit final-forward 20m 6G 18 -m scripts.editsearch.c3_score forward --inputs "$input_root" \
    --prepared "$output_root/final" --ckpt "$forward_weights" --out "$output_root/forward.parquet")
writer_job=$(gpu_submit final-writer 14m 5G 13 -m scripts.editsearch.c3_score writer --inputs "$input_root" \
    --prepared "$output_root/final" --run "$writer_run" --out "$output_root/writer.parquet")
omni_job=$(gpu_submit final-omni-np500 14m 6G 18 -m scripts.editsearch.c3_score omni --inputs "$input_root" \
    --prepared "$output_root/final" --ckpt "$omni_weights" --out "$output_root/omni_np500.parquet")
gpu_follow "$forward_job"
gpu_follow "$writer_job"
cpu final-metrics 100s 2G -m scripts.editsearch.c3_read --inputs "$input_root" \
    --edits "$output_root"/{round1,round2}.parquet --inverse "${inverse[@]}" "${rewrite_args[@]}" \
    --writer "$output_root/writer.parquet" --forward "$output_root/forward.parquet" --out "$output_root/read"
gpu_follow "$omni_job"
cpu omni-metrics 100s 2G -m scripts.editsearch.c3_read --inputs "$input_root" \
    --edits "$output_root"/{round1,round2}.parquet --inverse "${inverse[@]}" "${rewrite_args[@]}" \
    --writer "$output_root/writer.parquet" --forward "$output_root/forward.parquet" \
    --omni "$output_root/omni_np500.parquet" --out "$output_root/read_omni"
