#!/usr/bin/env bash
# sf_lists_a through W1's chain (pre-registration A, ABLATIONS.md 2026-11-09). One mlq job per stage:
#   run.sh STAGE [ARM]      ARM = sf  (inverse runs/inverse/sf_lists_a, scored here with main's source)
#                                 ctl  (W1's stored v3_frag inverse table and stored Stage 1; readout and Stage 2 refit)
#                                 ctlj (W1's stored v3_frag inverse table + re-scoring noise, the whole refit path:
#                                       the noise floor of a refit whose inputs moved only by rescoring noise)
# W1's recipe, from its own scripts:
#   Stage 1  data/tmp/guided/chain.sh  casmi.rank --scores INV eval_v2/library_k eval_v2g/analogs_k RANKARGS, all 24 CPUs
#   readout  data/tmp/guided/chain.sh  casmi.forward.readout --train-pools np=1 pub=1 on forward v2 peaks
#   Stage 2  data/tmp/v10_g/fit.sh     casmi.rank --rerank STAGE1 --scores INV library_k analogs_k fwd_v2_pk readout,
#                                      RANKARGS, POLARS_MAX_THREADS=8; one fit
# No env prior, no PoE. Everything but the inverse scoring runs the frozen W1 tree; the inverse (config fields the W1
# tree does not know) runs a frozen copy of main's source taken by `setup`.
set -euo pipefail
M=/home/marvin/Documents/repositories/casmi
D=$M/data/tmp/chain_sf_20261109
H=$M/scripts/chain_sf
E=$M/data/eval_v2g
U=$M/data/eval_v2
PY=$M/.venv/bin/python
W1=$M/data/tmp/fcp_transfer_v3/w1_source/src
MAIN=$D/main_source/src
RESUMABLE=$M/scripts/weight_space/domain_e2e/rank_resumable.py   # W1's casmi.rank, fold boosters saved as they finish
RANKARGS=(--train-pools np=1 pub=1 --non-np-share 0.22 --hard-neg 500 --hard-by joint_mean)
LIB=$U/scores/library_k.parquet
ANA=$E/scores/analogs_k.parquet
W1_STAGE1=$E/ranked_v3_frag_hn_nosid.parquet
W1_S2=$E/ranked_v3frag_g_s2.parquet
STAGE=$1; ARM=${2:-sf}
A=$D/$ARM
case "$ARM" in
  sf)  INV=$D/scores/inv_sf_lists_a_g.parquet ;;
  ctl) INV=$E/scores/inv_v3_frag.parquet ;;
  ctlj) INV=$D/scores/inv_v3_frag_jitter.parquet ;;
  fg)  INV=$D/scores/inv_sf_lists_a_g.parquet ;;   # arm 2: arm 1's Stage 1 and shortlist + fgate scores at Stage 2
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
S=$A; EXTRA=()   # S: the arm whose Stage 1, forward table and readout Stage 2 reads
[ "$ARM" = fg ] && { S=$D/sf; EXTRA=("fg=$A/scores/fgate.parquet"); }
cd "$M"
mkdir -p "$D"/{scores,models,logs,peaks,checks,cands} "$A"/{scores,models,logs,peaks}
w1() { PYTHONPATH=$W1 POLARS_MAX_THREADS=${THREADS:-24} PYTHONDONTWRITEBYTECODE=1 "$PY" "$@"; }
cpu() { CUDA_VISIBLE_DEVICES= w1 "$@"; }
measured() { local label=$1; shift; "$PY" "$H/rss.py" "$ARM/$label" "$D/rss.jsonl" -- "$@"; }   # wall time, peak RSS
log() { echo "[$(date +%T)] $*"; }

case "$STAGE" in
  setup)   # frozen copy of main's source for the inverse scoring (the tree is being edited by other agents)
    [ -d "$MAIN" ] && { echo "exists: $MAIN"; exit 0; }
    mkdir -p "$D/main_source"
    rsync -a --prune-empty-dirs --include='*/' --include='*.py' --exclude='*' "$M/src/" "$D/main_source/.src/"
    ln -sfn "$M/data" "$D/main_source/data"; ln -sfn "$M/runs" "$D/main_source/runs"
    (cd "$D/main_source/.src" && find . -name '*.py' -print0 | sort -z | xargs -0 sha256sum) > "$D/main_source/sha256.txt"
    git -C "$M" rev-parse HEAD > "$D/main_source/git_head.txt"
    mv "$D/main_source/.src" "$MAIN" ;;
  split)   cpu "$H/chain.py" split ;;   # CPU
  inv)     # GPU: run.sh inv sf K  (chunk K of the guided pool, main's source)
    K=$3; out=$D/scores/inv_chunk$K.parquet
    [ -s "$out" ] && { echo "skip: $out"; exit 0; }
    PYTHONPATH=$MAIN PYTHONDONTWRITEBYTECODE=1 measured "inv$K" "$PY" "$H/inv_score.py" \
      --ckpt runs/inverse/sf_lists_a/best.pt --candidates "$D/cands/chunk$K.parquet" --out "$D/scores/.inv_chunk$K.parquet"
    mv "$D/scores/.inv_chunk$K.parquet" "$out" ;;
  jitter)  cpu "$H/chain.py" jitter ;;   # CPU
  link1)   # ctl only: W1's stored Stage 1 stands for its refit. P1's R2 (data/tmp/w2_p1_20261022/checks/
           # stage1_parity.json) refit it in this tree at 24 threads from the same inputs: max deviation 0.
    [ "$ARM" = ctl ] || { echo "link1 is for ctl"; exit 2; }
    ln -sfn "$W1_STAGE1" "$A/ranked_stage1.parquet" ;;
  stack)   measured stack env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W1 PYTHONDONTWRITEBYTECODE=1 "$PY" "$H/chain.py" stack ;;
  stage1)  # CPU, ~40 GB, 24 threads; resumable across attempts (the fit runs past one 15-minute job)
    [ -s "$A/ranked_stage1.parquet" ] && { echo "skip"; exit 0; }
    measured stage1 env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W1 POLARS_MAX_THREADS=24 PYTHONDONTWRITEBYTECODE=1 \
      "$PY" "$RESUMABLE" "$A/models/stage1_folds" -- --pool "$E/pool.parquet" --scores "$INV" "$LIB" "$ANA" \
      "${RANKARGS[@]}" --out "$A/.stage1.parquet" --model-out "$A/models/ranker_stage1"
    mv "$A/.stage1.parquet" "$A/ranked_stage1.parquet" ;;
  post1)   # CPU: Stage-1 validation vs W1's, shortlist 500, rows new to W1's forward table
    cpu -m casmi.studies.validation --pool "$E/pool.parquet" --ranked "$A/ranked_stage1.parquet" \
      --baseline "$W1_STAGE1" > "$A/logs/stage1_val.log"
    cpu -m casmi.eval.shortlist --ranked "$A/ranked_stage1.parquet" --pool "$E/pool.parquet" --out "$A/shortlist.parquet"
    cpu "$H/chain.py" missing "$ARM"
    cpu "$H/chain.py" same "$ARM" ;;
  fwd)     # GPU: forward v2 (+ per-peak dump) on the shortlist rows W1's forward table lacks
    if [ "$("$PY" -c "import polars as pl; print(pl.read_parquet('$A/fwd_missing.parquet').height)")" = 0 ]; then
      echo "no missing rows"; exit 0; fi
    [ -s "$A/scores/fwd_missing.parquet" ] && { echo "skip"; exit 0; }
    rm -rf "$A/peaks/.fwd_missing"
    measured fwd env PYTHONPATH=$W1 PYTHONDONTWRITEBYTECODE=1 "$PY" -m casmi.forward.score --ckpt runs/forward/v2/best.pt \
      --candidates "$A/fwd_missing.parquet" --out "$A/scores/.fwd_missing.parquet" --peaks "$A/peaks/.fwd_missing"
    rm -rf "$A/peaks/fwd_missing"; mv "$A/peaks/.fwd_missing" "$A/peaks/fwd_missing"
    mv "$A/scores/.fwd_missing.parquet" "$A/scores/fwd_missing.parquet" ;;
  merge)   cpu "$H/chain.py" merge "$ARM" ;;   # CPU
  readout) # GPU: per-peak readout refit on the arm's Stage-1 shortlist (W1's recipe)
    [ -s "$A/scores/readout.parquet" ] && { echo "skip"; exit 0; }
    measured readout env PYTHONPATH=$W1 PYTHONDONTWRITEBYTECODE=1 "$PY" -m casmi.forward.readout \
      --peaks "$A/peaks/fwd_union" --scores "$A/scores/fwd_union.parquet" --pool "$E/pool.parquet" \
      --rerank "$A/ranked_stage1.parquet" --train-pools np=1 pub=1 \
      --out "$A/scores/.readout.parquet" --model-out "$A/models/readout.pt" | tee "$A/logs/readout.log"
    mv "$A/scores/.readout.parquet" "$A/scores/readout.parquet" ;;
  s2)      # CPU: W1's Stage 2, one fit (v10_g/fit.sh: 8 threads)
    [ -s "$A/ranked_s2.parquet" ] || {
      measured s2 env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W1 POLARS_MAX_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" "$RESUMABLE" "$A/models/s2_folds" -- --pool "$E/pool.parquet" "${RANKARGS[@]}" \
        --rerank "$S/ranked_stage1.parquet" \
        --scores "$INV" "$LIB" "$ANA" "$S/scores/fwd_union.parquet" "$S/scores/readout.parquet" "${EXTRA[@]}" \
        --out "$A/.s2.parquet" --model-out "$A/models/ranker_s2" | tee "$A/logs/s2_fit.log"
      mv "$A/.s2.parquet" "$A/ranked_s2.parquet"; }
    THREADS=8 cpu -m casmi.studies.validation --pool "$E/pool.parquet" --ranked "$A/ranked_s2.parquet" \
      --baseline "$W1_S2" > "$A/logs/s2_val.log"
    [ "$ARM" = fg ] || THREADS=8 cpu "$H/chain.py" same "$ARM" ;;
  bag)     # CPU, 24 threads: W1's bag8 recipe (P1's s2_bag.py, jitter paired with W1's stored bag by candidate),
           # one fit per job: run.sh bag ARM K ; run.sh bag ARM out (the mean of the saved fits)
    K=$3; BAG=$M/data/tmp/w2_p1_20261022/s2_bag.py
    args=(--rerank "$S/ranked_stage1.parquet" --scores "$INV" "$LIB" "$ANA" "$S/scores/fwd_union.parquet"
          "$S/scores/readout.parquet" --covered "$S/scores/fwd_union.parquet" "$S/scores/readout.parquet"
          --fits-dir "$A/models/bag")
    if [ "$K" = out ]; then
      measured bag_out env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W1 POLARS_MAX_THREADS=24 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" "$BAG" "${args[@]}" --only 99 --out "$A/ranked_s2_bag8.parquet"
    else
      [ -s "$A/models/bag/fit$K.npz" ] && { echo skip; exit 0; }
      measured "bag$K" env CUDA_VISIBLE_DEVICES= PYTHONPATH=$W1 POLARS_MAX_THREADS=24 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" "$BAG" "${args[@]}" --only "$K"
    fi ;;
  fg_split)   cpu "$H/fgate.py" split ;;
  fg_score)   # GPU, main src: run.sh fg_score fg K
    K=$3; [ -s "$A/peaks/part$K/complete.json" ] && { echo "skip"; exit 0; }
    rm -rf "$A/peaks/part$K.partial"
    PYTHONPATH=$MAIN PYTHONDONTWRITEBYTECODE=1 measured "fg_score$K" "$PY" "$H/fgate.py" score "$K" ;;
  fg_union)   CUDA_VISIBLE_DEVICES= PYTHONPATH=$MAIN PYTHONDONTWRITEBYTECODE=1 measured fg_union "$PY" "$H/fgate.py" union ;;
  fg_readout) # GPU, W1 tree
    measured fg_readout env PYTHONPATH=$W1 PYTHONDONTWRITEBYTECODE=1 "$PY" "$H/fgate.py" readout | tee "$A/logs/readout.log" ;;

  repro)   # CPU, main src: this reader on W1's stored tables vs W1's own validation numbers
    POLARS_MAX_THREADS=8 measured repro "$PY" -m scripts.chain_sf.compare repro ;;
  compare) # CPU, main src: whatever pairs exist
    pairs=()
    for arm in sf ctl ctlj; do for st in stage1 s2; do
      w=$W1_S2; [ $st = stage1 ] && w=$W1_STAGE1
      [ -s "$D/$arm/ranked_$st.parquet" ] && [ ! -L "$D/$arm/ranked_$st.parquet" ] && pairs+=("${st}_${arm}_vs_w1=$D/$arm/ranked_$st.parquet:$w")
      [ $arm != sf ] && [ -s "$D/sf/ranked_$st.parquet" ] && [ -s "$D/$arm/ranked_$st.parquet" ] && \
        pairs+=("${st}_sf_vs_${arm}=$D/sf/ranked_$st.parquet:$D/$arm/ranked_$st.parquet")
    done; done
    POLARS_MAX_THREADS=8 measured compare "$PY" -m scripts.chain_sf.compare pairs "${pairs[@]}" --out "$D/compare.json" \
      | tee "$D/logs/compare.log" ;;
  diag)    # CPU, main src: run.sh diag sf {flips|passthrough|rivals}
    POLARS_MAX_THREADS=8 measured "diag_$3" "$PY" -m scripts.chain_sf.diagnose "$3" | tee "$D/logs/diag_$3.log" ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
log "stage $STAGE $ARM done"
