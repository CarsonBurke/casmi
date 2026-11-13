#!/usr/bin/env bash
# Inverse timstof-domain remap, end to end (prereg: data/tmp/weight_space_20261108/domain_e2e/prereg.md).
# One mlq job per stage: run.sh STAGE. The chain runs the frozen W1 tree with A3's P1 recipe (threads included:
# boosters depend on threads per fold); the PoE fits and the report run main src, as the controls did.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi
D=$M/data/tmp/weight_space_20261108/domain_e2e
H=$M/scripts/weight_space/domain_e2e
P1=$M/data/tmp/w2_p1_20261022
E=$M/data/eval_v2g
U=$M/data/eval_v2
PY=$M/.venv/bin/python
W1=$M/data/tmp/fcp_transfer_v3/w1_source/src
RANKARGS=(--train-pools np=1 pub=1 --non-np-share 0.22 --hard-neg 500 --hard-by joint_mean)   # A3's (P1 common.sh)
A3_STAGE1=$P1/ranked_mined8x_hn_nosid_g.parquet
A3_S2=$M/data/tmp/a3_artifact_20261025/ranked_mined8x_g_s2_env_fit.parquet
CKPT=runs/inverse/v3_mined8x/best.pt
cd "$M"
mkdir -p "$D"/{scores,models,logs,peaks,checks,poe}
w1() { PYTHONPATH=$W1 POLARS_MAX_THREADS=24 PYTHONDONTWRITEBYTECODE=1 "$PY" "$@"; }
cpu() { CUDA_VISIBLE_DEVICES= w1 "$@"; }
log() { echo "[$(date +%T)] $*"; }
inv() {  # target candidates out
  [ -s "$3" ] && { echo "skip: $3"; return 0; }
  local tmp; tmp="$(dirname "$3")/.$(basename "$3")"
  w1 "$H/inv_swap.py" score --target "$1" -- --ckpt "$CKPT" --candidates "$2" --out "$tmp"
  mv "$tmp" "$3"
}

case "$1" in
  cands)   # CPU: candidate rows of the remapped pools (np, e180)
    cpu "$H/inv_swap.py" candidates "$E/pool.parquet" "$D/cands_np.parquet" --pools np
    cpu "$H/inv_swap.py" candidates "$E/pool.parquet" "$D/cands_e180.parquet" --pools e180 ;;
  inv_np)      inv zero "$D/cands_np.parquet" "$D/scores/inv_remap_np.parquet" ;;     # GPU
  inv_e180)    inv zero "$D/cands_e180.parquet" "$D/scores/inv_remap_e180.parquet" ;;  # GPU
  inv_ctl_np)  inv none "$D/cands_np.parquet" "$D/scores/inv_ctl_np.parquet" ;;     # GPU: rescoring-noise control
  stack)   # CPU
    cpu "$H/chain.py" parity
    cpu "$H/chain.py" stack ;;
  stage1)  # CPU, ~40 GB; resumable across attempts (one 15-min job is too short for the full fit)
    cpu "$H/rank_resumable.py" "$D/models/stage1_folds" -- --pool "$E/pool.parquet" --scores "$D/scores/inv_remap_g.parquet" "$U/scores/library_k.parquet" \
      "$E/scores/analogs_k.parquet" "${RANKARGS[@]}" --out "$D/.stage1.parquet" --model-out "$D/models/ranker_stage1"
    mv "$D/.stage1.parquet" "$D/ranked_remap_stage1.parquet" ;;
  post1)   # CPU: stage-1 validation vs A3, shortlist, rows new to A3's union, env table
    cpu -m casmi.studies.validation --pool "$E/pool.parquet" --ranked "$D/ranked_remap_stage1.parquet" \
      --baseline "$A3_STAGE1" > "$D/logs/stage1_val.log"
    cpu -m casmi.eval.shortlist --ranked "$D/ranked_remap_stage1.parquet" --pool "$E/pool.parquet" \
      --out "$D/shortlist_remap.parquet"
    cpu "$H/chain.py" missing
    cpu "$H/chain.py" env ;;
  fwd)     # GPU: forward v2 on the rows new to A3's union (skipped when there are none)
    if [ "$("$PY" -c "import polars as pl; print(pl.read_parquet('$D/fwd_missing.parquet').height)")" = 0 ]; then
      echo "no missing rows"; exit 0; fi
    rm -rf "$D/peaks/.fwd_missing"
    w1 -m casmi.forward.score --ckpt runs/forward/v2/best.pt --candidates "$D/fwd_missing.parquet" \
      --out "$D/scores/.fwd_missing.parquet" --peaks "$D/peaks/.fwd_missing"
    rm -rf "$D/peaks/fwd_missing"; mv "$D/peaks/.fwd_missing" "$D/peaks/fwd_missing"
    mv "$D/scores/.fwd_missing.parquet" "$D/scores/fwd_missing.parquet" ;;
  merge)   cpu "$H/chain.py" merge ;;   # CPU
  readout) # GPU: forward readout refit on the arm's stage-1 shortlist (P1 05_readout recipe)
    w1 -m casmi.forward.readout --peaks "$D/peaks/fwd_union" --scores "$D/scores/fwd_union.parquet" \
      --pool "$E/pool.parquet" --rerank "$D/ranked_remap_stage1.parquet" --train-pools np=1 pub=1 \
      --out "$D/scores/.readout.parquet" --model-out "$D/models/readout.pt"
    mv "$D/scores/.readout.parquet" "$D/scores/readout.parquet" ;;
  s2)      # CPU: A3 LightGBM stage 2, single fit, A3_SCORES order (a3_artifact_20261025/02_s2.sh)
    cpu "$H/rank_resumable.py" "$D/models/s2_folds" -- --pool "$E/pool.parquet" "${RANKARGS[@]}" --rerank "$D/ranked_remap_stage1.parquet" \
      --scores "$D/scores/inv_remap_g.parquet" "$U/scores/library_k.parquet" "$E/scores/analogs_k.parquet" \
      "$D/scores/fwd_union.parquet" "$D/scores/readout.parquet" "$D/scores/env_union.parquet" \
      --out "$D/.s2.parquet" --model-out "$D/models/ranker_s2"
    mv "$D/.s2.parquet" "$D/ranked_remap_s2_fit.parquet"
    cpu -m casmi.studies.validation --pool "$E/pool.parquet" --ranked "$D/ranked_remap_s2_fit.parquet" \
      --baseline "$A3_S2" > "$D/logs/s2_val.log"
    cpu "$H/chain.py" poe_table ;;
  poe_v2)  # CPU, main src: served P6 recipe (control: data/tmp/poe_20261105/poe_v2_oof_0.03.npy)
    POLARS_MAX_THREADS=8 "$PY" -m casmi.studies.poe --shortlist "$D/poe/remap_short.parquet" --smooth 0.03 \
      --out "$D/poe" --tag poe_v2 ;;
  poe_lme) # CPU, main src: repaired recipe (control: data/tmp/stage2_repair_20261108/full_lme_dppm_oof_0.03.npy)
    POLARS_MAX_THREADS=8 "$PY" -m casmi.studies.poe --shortlist "$D/poe/remap_short.parquet" --smooth 0.03 \
      --train-mix lb --e180 1 --clear members --dppm --out "$D/poe" --tag full_lme_dppm ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
log "stage $1 done"
